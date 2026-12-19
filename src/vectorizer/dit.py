"""Conditional Set DiT for unordered stroke-set diffusion (§3.1-2, §3.3, §3.4, §3.5).

Key components:
- Conv-Stem ViT-S/16 Image Encoder with CoordConv (256x256 -> 16x16=256 spatial tokens)
- 12-layer Permutation-Equivariant AdaLN-Zero Set DiT with Cross-Attention to image tokens
- Cosine DDPM schedule (1000 steps) with x0-prediction (z_0_hat + exist_logit)
- Exact Per-Sample Hungarian Optimal Transport noise-to-stroke coupling
- Classifier-Free Guidance (CFG) support + 50-step DDIM sampler
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment


def _sinusoidal_timestep_emb(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = t.float()[:, None] * freqs[None, :]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


def _sinusoidal_2d_pe(h: int, w: int, dim: int) -> torch.Tensor:
    assert dim % 4 == 0
    d_half = dim // 2
    y = torch.linspace(-1.0, 1.0, h, dtype=torch.float32)
    x = torch.linspace(-1.0, 1.0, w, dtype=torch.float32)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    freqs = torch.exp(-math.log(100.0) * torch.arange(0, d_half, 2, dtype=torch.float32) / d_half)
    pe_x = torch.cat([torch.sin(xx[..., None] * math.pi * freqs), torch.cos(xx[..., None] * math.pi * freqs)], dim=-1)
    pe_y = torch.cat([torch.sin(yy[..., None] * math.pi * freqs), torch.cos(yy[..., None] * math.pi * freqs)], dim=-1)
    return torch.cat([pe_x, pe_y], dim=-1).reshape(h * w, dim)


class _ConvResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 2) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.skip = (
            nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False)
            if (in_ch != out_ch or stride != 1)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return F.silu(h + self.skip(x))


class _ViTBlock(nn.Module):
    def __init__(self, dim: int, nhead: int = 6, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, nhead, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        x = x + self.mlp(self.norm2(x))
        return x


class ConvViTImageEncoder(nn.Module):
    """CoordConv + 4-stage stride-2 Conv Stem + 6-layer ViT-S/16 encoder (256x256 -> 256 tokens)."""

    def __init__(
        self,
        vit_dim: int = 384,
        out_dim: int = 512,
        vit_layers: int = 6,
        vit_heads: int = 6,
        img_size: int = 256,
    ) -> None:
        super().__init__()
        self.img_size = img_size
        # Input channels: 1 (grayscale line art) + 2 (explicit CoordConv x, y in [-1, 1])
        self.stem = nn.Sequential(
            _ConvResBlock(3, 48, stride=2),          # 128x128
            _ConvResBlock(48, 96, stride=2),         # 64x64
            _ConvResBlock(96, 192, stride=2),        # 32x32
            _ConvResBlock(192, vit_dim, stride=2),   # 16x16
        )
        grid_h = img_size // 16
        self.register_buffer("pe_2d", _sinusoidal_2d_pe(grid_h, grid_h, vit_dim)[None, :, :])
        self.blocks = nn.ModuleList([_ViTBlock(vit_dim, nhead=vit_heads) for _ in range(vit_layers)])
        self.norm = nn.LayerNorm(vit_dim)
        self.proj_tokens = nn.Linear(vit_dim, out_dim)
        self.proj_global = nn.Sequential(
            nn.Linear(vit_dim, out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim),
        )

        # Precompute CoordConv grid
        coords = torch.linspace(-1.0, 1.0, img_size, dtype=torch.float32)
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        self.register_buffer("coord_grid", torch.stack([xx, yy], dim=0)[None, :, :, :])  # (1, 2, H, W)

    def forward(self, img: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """img: (B, 1, 256, 256) in [0, 1] -> (tokens (B, 256, out_dim), global (B, out_dim))."""
        B, _, H, W = img.shape
        x_in = img * 2.0 - 1.0
        if H != self.img_size or W != self.img_size:
            x_in = F.interpolate(x_in, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
        coords = self.coord_grid.expand(B, -1, -1, -1).to(dtype=x_in.dtype)
        feat = self.stem(torch.cat([x_in, coords], dim=1))   # (B, vit_dim, 16, 16)
        tokens = feat.flatten(2).transpose(1, 2) + self.pe_2d
        for blk in self.blocks:
            tokens = blk(tokens)
        tokens = self.norm(tokens)
        return self.proj_tokens(tokens), self.proj_global(tokens.mean(dim=1))


def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale[:, None, :]) + shift[:, None, :]


class _SetDiTBlock(nn.Module):
    """Permutation-equivariant DiT block: AdaLN-Zero Self-Attn + Cross-Attn to image + AdaLN-Zero FFN."""

    def __init__(self, d_model: int = 512, nhead: int = 8, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.self_attn = nn.MultiheadAttention(d_model, nhead, batch_first=True)

        self.norm_x_q = nn.LayerNorm(d_model, eps=1e-6)
        self.norm_x_kv = nn.LayerNorm(d_model, eps=1e-6)
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, batch_first=True)

        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        hidden = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(d_model, hidden), nn.GELU(), nn.Linear(hidden, d_model))

        # AdaLN modulation: 6 vectors (shift1, scale1, gate1, shift2, scale2, gate2) + gate_cross
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 7 * d_model))
        nn.init.zeros_(self.adaLN[-1].weight)
        nn.init.zeros_(self.adaLN[-1].bias)

    def forward(
        self,
        x: torch.Tensor,            # (B, S, D)
        cond_tokens: torch.Tensor,  # (B, P, D)
        c: torch.Tensor,            # (B, D) timestep + global cond
    ) -> torch.Tensor:
        shift1, scale1, gate1, gate_x, shift2, scale2, gate2 = self.adaLN(c).chunk(7, dim=-1)

        # 1. Self-attention among stroke slots (unordered set interaction)
        h1 = _modulate(self.norm1(x), shift1, scale1)
        x = x + gate1[:, None, :] * self.self_attn(h1, h1, h1, need_weights=False)[0]

        # 2. Cross-attention to spatial image tokens
        q = self.norm_x_q(x)
        kv = self.norm_x_kv(cond_tokens)
        x = x + (1.0 + gate_x[:, None, :]) * self.cross_attn(q, kv, kv, need_weights=False)[0]

        # 3. Feedforward
        h2 = _modulate(self.norm2(x), shift2, scale2)
        x = x + gate2[:, None, :] * self.mlp(h2)
        return x


class ConditionalSetDiT(nn.Module):
    """Conditional Set Diffusion Transformer (§3.1-2, §3.3, §3.4, §3.5)."""

    def __init__(
        self,
        latent_dim: int = 32,
        d_model: int = 512,
        nhead: int = 8,
        num_layers: int = 12,
        vit_dim: int = 384,
        vit_layers: int = 6,
        img_size: int = 256,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.state_dim = latent_dim + 1  # z (latent_dim) + continuous existence (1)
        self.d_model = d_model

        self.img_encoder = ConvViTImageEncoder(
            vit_dim=vit_dim,
            out_dim=d_model,
            vit_layers=vit_layers,
            img_size=img_size,
        )
        num_img_tokens = (img_size // 16) ** 2
        self.null_cond_tokens = nn.Parameter(torch.randn(1, num_img_tokens, d_model) * 0.02)
        self.null_cond_global = nn.Parameter(torch.randn(1, d_model) * 0.02)

        self.slot_in = nn.Sequential(
            nn.Linear(self.state_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.t_embed = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

        self.blocks = nn.ModuleList([_SetDiTBlock(d_model, nhead=nhead) for _ in range(num_layers)])

        self.final_norm = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.final_adaLN = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 2 * d_model))
        nn.init.zeros_(self.final_adaLN[-1].weight)
        nn.init.zeros_(self.final_adaLN[-1].bias)

        self.head_z = nn.Linear(d_model, latent_dim)
        self.head_exist = nn.Linear(d_model, 1)

    def encode_condition(
        self,
        img: torch.Tensor | None,
        batch_size: int,
        drop_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if img is None:
            return (
                self.null_cond_tokens.expand(batch_size, -1, -1),
                self.null_cond_global.expand(batch_size, -1),
            )
        cond_tokens, cond_global = self.img_encoder(img)
        if drop_mask is not None and torch.any(drop_mask):
            dm_tok = drop_mask[:, None, None]
            dm_glb = drop_mask[:, None]
            cond_tokens = torch.where(dm_tok, self.null_cond_tokens.expand(batch_size, -1, -1), cond_tokens)
            cond_global = torch.where(dm_glb, self.null_cond_global.expand(batch_size, -1), cond_global)
        return cond_tokens, cond_global

    def forward_with_cond(
        self,
        x_t: torch.Tensor,          # (B, S, latent_dim + 1)
        t: torch.Tensor,            # (B,) int/float in [0, T-1]
        cond_tokens: torch.Tensor,  # (B, P, d_model)
        cond_global: torch.Tensor,  # (B, d_model)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict clean (z_0_hat (B, S, D), exist_logit (B, S))."""
        t_emb = self.t_embed(_sinusoidal_timestep_emb(t, self.d_model))
        c = t_emb + cond_global
        h = self.slot_in(x_t)  # NO slot positional encoding -> permutation equivariant!
        for blk in self.blocks:
            h = blk(h, cond_tokens, c)

        shift, scale = self.final_adaLN(c).chunk(2, dim=-1)
        h = _modulate(self.final_norm(h), shift, scale)
        z_0_hat = self.head_z(h)
        exist_logit = self.head_exist(h).squeeze(-1)
        return z_0_hat, exist_logit

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        img: torch.Tensor | None,
        drop_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cond_tokens, cond_global = self.encode_condition(img, x_t.shape[0], drop_mask=drop_mask)
        return self.forward_with_cond(x_t, t, cond_tokens, cond_global)


class SetDiffusionSchedule:
    """Cosine DDPM noise schedule (1000 steps) + OT Hungarian coupling + 50-step DDIM sampler."""

    def __init__(self, num_timesteps: int = 1000, exist_scale: float = 1.5, device: torch.device | str = "cpu") -> None:
        self.num_timesteps = num_timesteps
        self.exist_scale = exist_scale
        self.device = torch.device(device)

        # Nichol & Dhariwal cosine schedule
        s = 0.008
        steps = torch.linspace(0, num_timesteps, num_timesteps + 1, dtype=torch.float64)
        f = torch.cos(((steps / num_timesteps) + s) / (1.0 + s) * math.pi * 0.5) ** 2
        alpha_bar = (f / f[0])[1:].clamp(min=1e-5, max=0.9999)

        self.alpha_bar = alpha_bar.float().to(self.device)
        self.sqrt_alpha_bar = torch.sqrt(self.alpha_bar)
        self.sqrt_one_minus_alpha_bar = torch.sqrt(1.0 - self.alpha_bar)

    def to(self, device: torch.device | str) -> "SetDiffusionSchedule":
        self.device = torch.device(device)
        self.alpha_bar = self.alpha_bar.to(self.device)
        self.sqrt_alpha_bar = self.sqrt_alpha_bar.to(self.device)
        self.sqrt_one_minus_alpha_bar = self.sqrt_one_minus_alpha_bar.to(self.device)
        return self

    def pack_x0(self, z_0: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Pack scaled latents (B, S, D) + binary mask (B, S) -> x_0 (B, S, D+1)."""
        z_clean = z_0 * mask[:, :, None]
        exist_val = (2.0 * mask - 1.0) * self.exist_scale
        return torch.cat([z_clean, exist_val[:, :, None]], dim=-1)

    @torch.no_grad()
    def ot_couple_batch(
        self,
        z_0: torch.Tensor,    # (B, S, D)
        mask: torch.Tensor,   # (B, S) in {0, 1}
        eps: torch.Tensor,    # (B, S, D+1)
        extra: list[torch.Tensor] | None = None,  # Optional list of (B, S, ...) per-slot attributes to align identically!
    ) -> tuple:
        """Exact per-sample Hungarian OT coupling between noise slots and active strokes/regions.

        Exploits the fact that all (S - K) empty slots share identical x_empty = [0, ..., -exist_scale],
        reducing the SxS LAP to an equivalent KxS rectangular LAP (~0.02 ms/sample).
        Returns (z_0_matched, mask_matched) [or (z_0_matched, mask_matched, extra_matched) if `extra` is given].
        """
        B, S, D = z_0.shape
        device = z_0.device

        eps_z_cpu = eps[:, :, :D].detach().float().cpu().numpy()
        eps_e_cpu = eps[:, :, D].detach().float().cpu().numpy()
        z0_cpu = z_0.detach().float().cpu().numpy()
        mask_cpu = mask.detach().cpu().numpy()

        z_out = np.zeros((B, S, D), dtype=np.float32)
        m_out = np.zeros((B, S), dtype=np.float32)
        extra_out = [torch.zeros_like(ex) for ex in extra] if extra is not None else None

        es = float(self.exist_scale)
        w = np.full((D,), 0.25, dtype=np.float32)
        if D >= 2:
            w[0:2] = 8.0
        if D >= 4:
            w[2:4] = 2.0
        if D >= 6:
            w[4:6] = 1.0
        e_weight = 4.0

        for b in range(B):
            active_idx = np.flatnonzero(mask_cpu[b] > 0.5)
            K = len(active_idx)
            if K == 0:
                continue
            z_act = z0_cpu[b, active_idx]
            ez = eps_z_cpu[b]
            ee = eps_e_cpu[b]

            zw = z_act * w[None, :]
            z_norm2 = np.sum(zw * z_act, axis=1, keepdims=True)
            cost = z_norm2 - 2.0 * (zw @ ez.T) - (4.0 * e_weight * es) * ee[None, :]
            row_ind, col_ind = linear_sum_assignment(cost)
            z_out[b, col_ind] = z_act[row_ind]
            m_out[b, col_ind] = 1.0
            if extra is not None and extra_out is not None:
                src_i = torch.as_tensor(active_idx[row_ind], device=device, dtype=torch.long)
                dst_i = torch.as_tensor(col_ind, device=device, dtype=torch.long)
                for ei, ex in enumerate(extra):
                    extra_out[ei][b, dst_i] = ex[b, src_i]

        res_z = torch.from_numpy(z_out).to(device=device, dtype=z_0.dtype)
        res_m = torch.from_numpy(m_out).to(device=device, dtype=mask.dtype)
        if extra_out is not None:
            return res_z, res_m, extra_out
        return res_z, res_m

    def q_sample(self, x_0: torch.Tensor, t: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
        sa = self.sqrt_alpha_bar[t][:, None, None]
        sb = self.sqrt_one_minus_alpha_bar[t][:, None, None]
        return sa * x_0 + sb * eps

    @torch.no_grad()
    def ddim_sample(
        self,
        model: ConditionalSetDiT,
        img: torch.Tensor,
        num_slots: int = 64,
        num_steps: int = 50,
        cfg_scale: float = 1.5,
        seed: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Deterministic DDIM sampling from pure Gaussian noise -> (z_0_hat, exist_probs)."""
        B = img.shape[0]
        device = img.device

        # Encode image condition ONCE for all 50 DDIM steps!
        cond_tokens, cond_global = model.encode_condition(img, B)
        if cfg_scale != 1.0:
            uncond_tokens, uncond_global = model.encode_condition(None, B)

        gen = torch.Generator(device=device)
        if seed is not None:
            gen.manual_seed(seed)
        x_t = torch.randn((B, num_slots, model.state_dim), device=device, generator=gen)

        timesteps = torch.linspace(self.num_timesteps - 1, 0, num_steps, device=device).long()

        z_0_hat = torch.zeros((B, num_slots, model.latent_dim), device=device)
        exist_logit = torch.zeros((B, num_slots), device=device)

        for idx, t_val in enumerate(timesteps):
            t_batch = torch.full((B,), int(t_val.item()), device=device, dtype=torch.long)
            if cfg_scale != 1.0:
                z_c, e_c = model.forward_with_cond(x_t, t_batch, cond_tokens, cond_global)
                z_u, e_u = model.forward_with_cond(x_t, t_batch, uncond_tokens, uncond_global)
                z_0_hat = z_u + cfg_scale * (z_c - z_u)
                exist_logit = e_u + cfg_scale * (e_c - e_u)
            else:
                z_0_hat, exist_logit = model.forward_with_cond(x_t, t_batch, cond_tokens, cond_global)

            z_0_clamped = z_0_hat.clamp(-6.0, 6.0)
            exist_prob = torch.sigmoid(exist_logit)
            exist_cont = (2.0 * exist_prob - 1.0) * self.exist_scale
            # Zero out predicted latents for clearly inactive slots during trajectory
            x_0_hat = torch.cat([z_0_clamped * exist_prob[:, :, None], exist_cont[:, :, None]], dim=-1)

            if idx == len(timesteps) - 1:
                break

            t_prev = timesteps[idx + 1]
            sa_t = self.sqrt_alpha_bar[t_val]
            sb_t = self.sqrt_one_minus_alpha_bar[t_val]
            sa_prev = self.sqrt_alpha_bar[t_prev]
            sb_prev = self.sqrt_one_minus_alpha_bar[t_prev]

            eps_hat = (x_t - sa_t * x_0_hat) / sb_t.clamp_min(1e-5)
            x_t = sa_prev * x_0_hat + sb_prev * eps_hat

        return z_0_hat, torch.sigmoid(exist_logit)
