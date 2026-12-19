"""Pure-DiT v3 — Variable-Resolution & Arbitrary Aspect-Ratio Vector Stroke DiT (512px..2048px).

Follows the modern FLUX / SD3 / PixArt-Σ Pure-DiT paradigm without any U-Net/FPN pyramid or
fixed-resolution buffers:
1. Pure Conv-Patchify Encoder (`stride=16`, O(H*W) linear — ZERO N_img^2 ViT self-attention, ZERO FPN!):
   - Accepts ANY (H, W) image (512x512, 768x1024, 1024x1024, 1120x2240, 2048x2048).
   - Dynamic isotropic CoordConv: long side L = max(H, W), x in [-W/L, +W/L], y in [-H/L, +H/L].
   - Outputs variable-length patch token sequence `(B, (H/16)*(W/16), D)` + exact 2D patch centers.
2. Continuous 2D RoPE + Linear O(S * N_img) Cross-Attention:
   - Rotates stroke queries Q (at estimated stroke centroid), image patch keys K_img (at patch center),
     and draft stroke keys K_draft (at draft centroid) in a unified continuous isotropic 2D coordinate frame!
   - Uses mixed RoPE/global heads (6 RoPE geometric heads + 2 global content heads out of 8) so slots
     can jump globally on noisy steps AND lock onto precise relative 2D neighborhoods on clean steps.
3. FPN-Free Native 1px Raw-3ch `grid_sample` Refiner (`_RawStrokeRefiner`):
   - Injected after Block 4 and Block 7 (zero-initialized residual).
   - Samples ONLY the native `(H, W, 3)` `[img, self_img, img - self_img]` at 20 curve + tangent-overshoot
     points with `±1.5px` normal flanking offsets (=9ch) — sub-millisecond & zero FPN VRAM even at 2048px!
4. Dynamic Slot Count & Whole-Image Residual Peeling (`peel_sample_v3`):
   - Zero slot positional embeddings -> dynamic S at inference AND seamless multi-pass whole-image
     residual peeling for 1,500+ stroke pages (e.g. 1120x2240 manga pages) with ZERO tiling seams!
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from lineart_stroke_detr.dit import SetDiffusionSchedule, _sinusoidal_timestep_emb
from lineart_stroke_detr.renderer import render_manga_composite, render_strokes_deterministic
from lineart_stroke_detr.tokenizer import _make_dct_basis


def _apply_2d_rope_partial(
    x: torch.Tensor,          # (B, nhead, L, head_dim)
    coords: torch.Tensor,     # (B, L, 2) isotropic 2D coords (x, y)
    freqs: torch.Tensor,      # (n_pairs,) angular frequencies
    rope_heads: int,          # number of leading heads to apply 2D RoPE to
) -> torch.Tensor:
    """Apply continuous 2D Rotary Position Embedding to the first `rope_heads` attention heads."""
    if rope_heads <= 0:
        return x
    B, H, L, D = x.shape
    half = D // 2
    n_pairs = half // 2
    f = freqs[:n_pairs].to(device=x.device, dtype=torch.float32)  # (n_pairs,)

    ang_x = coords[..., 0:1].float() * f[None, None, :]  # (B, L, n_pairs)
    ang_y = coords[..., 1:2].float() * f[None, None, :]
    cos_x, sin_x = torch.cos(ang_x)[:, None, :, :], torch.sin(ang_x)[:, None, :, :]
    cos_y, sin_y = torch.cos(ang_y)[:, None, :, :], torch.sin(ang_y)[:, None, :, :]

    xr = x[:, :rope_heads].float()  # (B, Hr, L, D)
    xx, xy = xr[..., :half], xr[..., half:]
    xx0, xx1 = xx[..., 0::2], xx[..., 1::2]
    xy0, xy1 = xy[..., 0::2], xy[..., 1::2]

    rx = torch.stack([xx0 * cos_x - xx1 * sin_x, xx0 * sin_x + xx1 * cos_x], dim=-1).flatten(-2)
    ry = torch.stack([xy0 * cos_y - xy1 * sin_y, xy0 * sin_y + xy1 * cos_y], dim=-1).flatten(-2)
    x_rot = torch.cat([rx, ry], dim=-1).to(dtype=x.dtype)

    if rope_heads == H:
        return x_rot
    return torch.cat([x_rot, x[:, rope_heads:]], dim=1)


def _apply_2d_rope_multiscale(
    x: torch.Tensor,          # (B, nhead, L, head_dim)
    coords: torch.Tensor,     # (B, L, 2) isotropic 2D coords (x, y)
    freqs_fine: torch.Tensor, # (n_pairs,) high-freq localization band [1pi..24pi]
    freqs_long: torch.Tensor, # (n_pairs,) long-range span band [0.25pi..4pi]
    n_fine: int,
    n_long: int,
) -> torch.Tensor:
    """Apply Multi-Scale Continuous 2D RoPE: Fine heads localize 16px patches, Long heads span full-page strokes."""
    B, H, L, D = x.shape
    half = D // 2
    n_pairs = half // 2

    def _rot_group(xg: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
        f = freqs[:n_pairs].to(device=x.device, dtype=torch.float32)
        ang_x = coords[..., 0:1].float() * f[None, None, :]
        ang_y = coords[..., 1:2].float() * f[None, None, :]
        cos_x, sin_x = torch.cos(ang_x)[:, None, :, :], torch.sin(ang_x)[:, None, :, :]
        cos_y, sin_y = torch.cos(ang_y)[:, None, :, :], torch.sin(ang_y)[:, None, :, :]
        xf = xg.float()
        xx, xy = xf[..., :half], xf[..., half:]
        xx0, xx1 = xx[..., 0::2], xx[..., 1::2]
        xy0, xy1 = xy[..., 0::2], xy[..., 1::2]
        rx = torch.stack([xx0 * cos_x - xx1 * sin_x, xx0 * sin_x + xx1 * cos_x], dim=-1).flatten(-2)
        ry = torch.stack([xy0 * cos_y - xy1 * sin_y, xy0 * sin_y + xy1 * cos_y], dim=-1).flatten(-2)
        return torch.cat([rx, ry], dim=-1).to(dtype=x.dtype)

    parts = []
    idx = 0
    if n_fine > 0:
        parts.append(_rot_group(x[:, idx : idx + n_fine], freqs_fine))
        idx += n_fine
    if n_long > 0:
        parts.append(_rot_group(x[:, idx : idx + n_long], freqs_long))
        idx += n_long
    if idx < H:
        parts.append(x[:, idx:])
    return torch.cat(parts, dim=1)


class _RoPESDPAAttention(nn.Module):
    """Multi-head SDPA attention with Multi-Scale Continuous 2D RoPE (Fine + Long + Global heads)."""

    def __init__(self, d_model: int, nhead: int, rope_heads: int = 6) -> None:
        super().__init__()
        assert d_model % nhead == 0
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.rope_heads = min(rope_heads, nhead)
        # Split rope_heads evenly between Fine Localizer heads and Long-Range Span heads
        self.n_fine = self.rope_heads // 2
        self.n_long = self.rope_heads - self.n_fine
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)

        n_pairs = self.head_dim // 4
        # Fine band: sharp 16px patch localization for Img-Only precision
        freqs_fine = torch.exp(torch.linspace(math.log(math.pi * 1.0), math.log(math.pi * 24.0), n_pairs))
        # Long band: smooth canvas-wide visibility so long straight strokes never fracture
        freqs_long = torch.exp(torch.linspace(math.log(math.pi * 0.25), math.log(math.pi * 4.0), n_pairs))
        self.register_buffer("freqs_fine", freqs_fine, persistent=False)
        self.register_buffer("freqs_long", freqs_long, persistent=False)

    def forward(
        self,
        q: torch.Tensor,                               # (B, Lq, D)
        kv: torch.Tensor,                              # (B, Lkv, D)
        q_coords: torch.Tensor | None = None,          # (B, Lq, 2)
        k_coords: torch.Tensor | None = None,          # (B, Lkv, 2)
        key_valid_mask: torch.Tensor | None = None,    # (B, Lkv) bool
    ) -> torch.Tensor:
        B, Lq, _ = q.shape
        Lkv = kv.shape[1]
        qh = self.q_proj(q).reshape(B, Lq, self.nhead, self.head_dim).transpose(1, 2)
        kh = self.k_proj(kv).reshape(B, Lkv, self.nhead, self.head_dim).transpose(1, 2)
        vh = self.v_proj(kv).reshape(B, Lkv, self.nhead, self.head_dim).transpose(1, 2)

        if q_coords is not None and k_coords is not None and self.rope_heads > 0:
            qh = _apply_2d_rope_multiscale(qh, q_coords, self.freqs_fine, self.freqs_long, self.n_fine, self.n_long)
            kh = _apply_2d_rope_multiscale(kh, k_coords, self.freqs_fine, self.freqs_long, self.n_fine, self.n_long)

        attn_mask = None
        if key_valid_mask is not None:
            attn_mask = key_valid_mask[:, None, None, :].to(dtype=torch.bool)

        out = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=attn_mask)
        return self.o_proj(out.transpose(1, 2).reshape(B, Lq, self.d_model))


def _apply_1d_rope(x: torch.Tensor, pos: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    """Apply continuous 1D RoPE to (N, H, L, D) given 1D coords `pos` (L,) and `freqs` (D//2,)."""
    ang = pos.float()[:, None] * freqs.to(device=x.device, dtype=torch.float32)[None, :]  # (L, D//2)
    cos = torch.cos(ang)[None, None, :, :]
    sin = torch.sin(ang)[None, None, :, :]
    xf = x.float()
    x0, x1 = xf[..., 0::2], xf[..., 1::2]
    out = torch.stack([x0 * cos - x1 * sin, x0 * sin + x1 * cos], dim=-1).flatten(-2)
    return out.to(dtype=x.dtype)


class _Axial2DBlock(nn.Module):
    """Factorized Axial-2D Transformer block (Row-Attn + Col-Attn + FFN) with continuous 1D RoPE.

    Gives 100% full-page global receptive field across ANY (H, W) in 2 layers at O(Gh*Gw*(Gh+Gw))
    (64x cheaper than full ViT at 2048x2048 — pure Transformer, zero U-Net/FPN!).
    """

    def __init__(self, dim: int = 512, nhead: int = 8, mlp_ratio: float = 3.0) -> None:
        super().__init__()
        self.dim = dim
        self.nhead = nhead
        self.head_dim = dim // nhead
        self.norm_r = nn.LayerNorm(dim, eps=1e-6)
        self.qkv_r = nn.Linear(dim, dim * 3)
        self.proj_r = nn.Linear(dim, dim)

        self.norm_c = nn.LayerNorm(dim, eps=1e-6)
        self.qkv_c = nn.Linear(dim, dim * 3)
        self.proj_c = nn.Linear(dim, dim)

        self.norm_m = nn.LayerNorm(dim, eps=1e-6)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
        # LayerScale (0.1 init): preserves sharp local (x, y) patch identity while gradually adding global context!
        self.ls_r = nn.Parameter(torch.full((dim,), 0.1))
        self.ls_c = nn.Parameter(torch.full((dim,), 0.1))
        self.ls_m = nn.Parameter(torch.full((dim,), 0.1))

        freqs = torch.exp(torch.linspace(math.log(math.pi * 0.25), math.log(math.pi * 8.0), self.head_dim // 2))
        self.register_buffer("rope_freqs", freqs, persistent=False)

    def _axis_attn(self, z: torch.Tensor, qkv_lin: nn.Linear, out_lin: nn.Linear, pos: torch.Tensor) -> torch.Tensor:
        N, L, D = z.shape
        qkv = qkv_lin(z).reshape(N, L, 3, self.nhead, self.head_dim).permute(2, 0, 3, 1, 4)
        q = _apply_1d_rope(qkv[0], pos, self.rope_freqs).contiguous()
        k = _apply_1d_rope(qkv[1], pos, self.rope_freqs).contiguous()
        v = qkv[2].contiguous()
        out = F.scaled_dot_product_attention(q, k, v)
        return out_lin(out.transpose(1, 2).reshape(N, L, D))

    def forward(self, x: torch.Tensor, row_pos: torch.Tensor, col_pos: torch.Tensor) -> torch.Tensor:
        # x: (B, Gh, Gw, D)
        B, Gh, Gw, D = x.shape
        xr = self.norm_r(x).reshape(B * Gh, Gw, D)
        x = x + self.ls_r * self._axis_attn(xr, self.qkv_r, self.proj_r, row_pos).reshape(B, Gh, Gw, D)
        xc = self.norm_c(x).transpose(1, 2).reshape(B * Gw, Gh, D)
        x = x + self.ls_c * self._axis_attn(xc, self.qkv_c, self.proj_c, col_pos).reshape(B, Gw, Gh, D).transpose(1, 2)
        x = x + self.ls_m * self.mlp(self.norm_m(x))
        return x


class _ConvResBlockV3(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 2, dilation: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=dilation, dilation=dilation, bias=False)
        self.gn1 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=dilation, dilation=dilation, bias=False)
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


class ConvPatchEncoderV3(nn.Module):
    """Pure Conv-Patchify /16 + Axial-2D Global Transformer Encoder (arbitrary HxW, ZERO FPN / ZERO N^2 ViT).

    Separates `self_img` (current-pass self-conditioning: keep & refine) from `done_img`
    (prior peeling passes: finalized, exclude & peel remaining) to eliminate channel conflict!
    """

    def __init__(self, out_dim: int = 512, patch_stride: int = 16, axial_layers: int = 3) -> None:
        super().__init__()
        assert patch_stride == 16, "ConvPatchEncoderV3 uses 4 stride-2 stages (patch_stride=16)"
        self.patch_stride = patch_stride
        self.out_dim = out_dim

        # 6 input channels: [img, self_img, done_img, resid, iso_x, iso_y]
        self.stem_s2 = _ConvResBlockV3(6, 48, stride=2)              # /2
        self.stem_s4 = _ConvResBlockV3(48, 96, stride=2)             # /4
        self.stem_s8 = _ConvResBlockV3(96, 192, stride=2)            # /8
        self.stem_s16 = _ConvResBlockV3(192, 384, stride=2)          # /16
        self.stem_out = _ConvResBlockV3(384, out_dim, stride=1, dilation=1)
        # Lightweight 1x1 tap on existing /4 stem (NO FPN decoder/upsampling; +0.003M params)
        self.tap4 = nn.Sequential(nn.Conv2d(96, 32, kernel_size=1, bias=False), nn.GroupNorm(8, 32), nn.SiLU())
        self.axial_blocks = nn.ModuleList([_Axial2DBlock(out_dim, nhead=8, mlp_ratio=3.0) for _ in range(axial_layers)])
        self.norm = nn.LayerNorm(out_dim)
        self.coord_mlp = nn.Sequential(
            nn.Linear(2, out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim),
        )
        self.proj_global = nn.Sequential(
            nn.Linear(out_dim * 2, out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim),
        )

    @staticmethod
    def _make_iso_grid(H: int, W: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        L = float(max(H, W))
        step = 2.0 / L
        ax, ay = W / L, H / L
        xs = torch.linspace(-ax + 0.5 * step, ax - 0.5 * step, W, device=device, dtype=dtype)
        ys = torch.linspace(-ay + 0.5 * step, ay - 0.5 * step, H, device=device, dtype=dtype)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        return torch.stack([xx, yy], dim=0)[None]  # (1, 2, H, W)

    def forward(
        self,
        img: torch.Tensor,
        self_img: torch.Tensor | None = None,
        has_self: torch.Tensor | None = None,
        done_img: torch.Tensor | None = None,
        has_done: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, _, H0, W0 = img.shape
        device, dtype = img.device, img.dtype

        pad_h = (self.patch_stride - H0 % self.patch_stride) % self.patch_stride
        pad_w = (self.patch_stride - W0 % self.patch_stride) % self.patch_stride
        img_in = F.pad(img, (0, pad_w, 0, pad_h), value=0.0) if (pad_h > 0 or pad_w > 0) else img
        H, W = img_in.shape[-2], img_in.shape[-1]

        # Channel 1: current-pass self-conditioning (keep & refine)
        if self_img is None:
            raw_s01 = torch.zeros_like(img)
            s_ch = torch.zeros_like(img_in)
        else:
            if self_img.shape[-2:] != (H0, W0):
                self_img = F.interpolate(self_img, size=(H0, W0), mode="bilinear", align_corners=False)
            g_s = has_self[:, None, None, None].to(dtype=dtype) if has_self is not None else 1.0
            raw_s01 = self_img * g_s
            s_pad = F.pad(self_img, (0, pad_w, 0, pad_h), value=0.0) if (pad_h > 0 or pad_w > 0) else self_img
            s_ch = (s_pad * 2.0 - 1.0) * g_s

        # Channel 2: prior-pass finalized peeling strokes (exclude & peel remaining!)
        if done_img is None:
            raw_d01 = torch.zeros_like(img)
            d_ch = torch.zeros_like(img_in)
        else:
            if done_img.shape[-2:] != (H0, W0):
                done_img = F.interpolate(done_img, size=(H0, W0), mode="bilinear", align_corners=False)
            g_d = has_done[:, None, None, None].to(dtype=dtype) if has_done is not None else 1.0
            raw_d01 = done_img * g_d
            d_pad = F.pad(done_img, (0, pad_w, 0, pad_h), value=0.0) if (pad_h > 0 or pad_w > 0) else done_img
            d_ch = (d_pad * 2.0 - 1.0) * g_d

        # Channel 3: uncovered ink residual = img - max(self_img, done_img)
        has_any = None
        if self_img is not None or done_img is not None:
            cov_01 = torch.maximum(raw_s01, raw_d01)
            raw_r = img - cov_01
            # Zero out residual where neither self nor done is active
            act_s = has_self.to(dtype=dtype) if (self_img is not None and has_self is not None) else (torch.ones((B,), device=device, dtype=dtype) if self_img is not None else torch.zeros((B,), device=device, dtype=dtype))
            act_d = has_done.to(dtype=dtype) if (done_img is not None and has_done is not None) else (torch.ones((B,), device=device, dtype=dtype) if done_img is not None else torch.zeros((B,), device=device, dtype=dtype))
            has_any = torch.maximum(act_s, act_d)[:, None, None, None]
            raw_r = raw_r * has_any
            r_ch = F.pad(raw_r, (0, pad_w, 0, pad_h), value=0.0) if (pad_h > 0 or pad_w > 0) else raw_r
        else:
            raw_r = torch.zeros_like(img)
            r_ch = torch.zeros_like(img_in)

        x_in = img_in * 2.0 - 1.0
        coords = self._make_iso_grid(H, W, device, dtype).expand(B, -1, -1, -1)
        f2 = self.stem_s2(torch.cat([x_in, s_ch, d_ch, r_ch, coords], dim=1))
        f4 = self.stem_s4(f2)
        feat_4 = self.tap4(f4)                                # (B, 32, H/4, W/4)
        feat = self.stem_out(self.stem_s16(self.stem_s8(f4))) # (B, D, Gh, Gw)
        Gh, Gw = feat.shape[-2], feat.shape[-1]

        # Exact isotropic 2D centers of each 16x16 patch in the original (H0, W0) isotropic frame
        L0 = float(max(H0, W0))
        px_x = (torch.arange(Gw, device=device, dtype=torch.float32) + 0.5) * self.patch_stride
        px_y = (torch.arange(Gh, device=device, dtype=torch.float32) + 0.5) * self.patch_stride
        cx_p = (px_x - 0.5 * W0) * (2.0 / L0)
        cy_p = (px_y - 0.5 * H0) * (2.0 / L0)
        pyy, pxx = torch.meshgrid(cy_p, cx_p, indexing="ij")
        patch_coords = torch.stack([pxx, pyy], dim=-1).reshape(1, Gh * Gw, 2).expand(B, -1, -1)

        # Pin every patch token to its exact (x, y) coords BEFORE LayerScale Axial-2D global mixing!
        coord_emb = self.coord_mlp(patch_coords.to(dtype=feat.dtype)).reshape(B, Gh, Gw, self.out_dim)
        grid_tok = feat.permute(0, 2, 3, 1) + coord_emb
        for ablk in self.axial_blocks:
            grid_tok = ablk(grid_tok, row_pos=cx_p, col_pos=cy_p)

        tokens = self.norm(grid_tok.reshape(B, Gh * Gw, self.out_dim))
        glb = self.proj_global(torch.cat([tokens.mean(dim=1), tokens.amax(dim=1)], dim=-1))
        raw_full = torch.cat([img, raw_s01, raw_d01, raw_r], dim=1)  # (B, 4, H0, W0)
        return tokens, patch_coords, glb, raw_full, feat_4


def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale[:, None, :]) + shift[:, None, :]


class _SetDiTBlockV3(nn.Module):
    """Permutation-equivariant Pure-DiT block with 2D RoPE self-attention & linear O(S * N_img) cross-attention."""

    def __init__(self, d_model: int = 512, nhead: int = 8, mlp_ratio: float = 4.0, rope_heads: int = 6) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.self_attn = _RoPESDPAAttention(d_model, nhead, rope_heads=rope_heads)

        self.norm_x_q = nn.LayerNorm(d_model, eps=1e-6)
        self.norm_x_kv = nn.LayerNorm(d_model, eps=1e-6)
        self.cross_attn = _RoPESDPAAttention(d_model, nhead, rope_heads=rope_heads)

        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        hidden = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(d_model, hidden), nn.GELU(), nn.Linear(hidden, d_model))

        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 7 * d_model))
        nn.init.zeros_(self.adaLN[-1].weight)
        nn.init.zeros_(self.adaLN[-1].bias)

    def forward(
        self,
        x: torch.Tensor,                               # (B, S, D)
        cond_tokens: torch.Tensor,                     # (B, P_total, D)
        c: torch.Tensor,                               # (B, D)
        slot_coords: torch.Tensor | None = None,       # (B, S, 2)
        cond_coords: torch.Tensor | None = None,       # (B, P_total, 2)
        cond_valid_mask: torch.Tensor | None = None,   # (B, P_total) bool
    ) -> torch.Tensor:
        shift1, scale1, gate1, gate_x, shift2, scale2, gate2 = self.adaLN(c).chunk(7, dim=-1)

        h1 = _modulate(self.norm1(x), shift1, scale1)
        x = x + gate1[:, None, :] * self.self_attn(h1, h1, q_coords=slot_coords, k_coords=slot_coords)

        q = self.norm_x_q(x)
        kv = self.norm_x_kv(cond_tokens)
        x = x + (1.0 + gate_x[:, None, :]) * self.cross_attn(
            q, kv, q_coords=slot_coords, k_coords=cond_coords, key_valid_mask=cond_valid_mask
        )

        h2 = _modulate(self.norm2(x), shift2, scale2)
        x = x + gate2[:, None, :] * self.mlp(h2)
        return x


class _RawStrokeRefiner(nn.Module):
    """FPN-free native 1px raw-image stroke-aligned `grid_sample` refiner with ±1.5px normal flanking probes.

    Works on ANY resolution (512px..2048px) and ANY aspect ratio with ZERO FPN VRAM!
    1. Predicts intermediate `z_probe` -> analytical DCT decode into 32-pt isotropic curve `xy_32`.
    2. Builds 20 curve+tangent-overshoot points AND ±1.5px normal flanking offsets (center, +normal, -normal).
    3. Maps isotropic coords -> `grid_sample` [-1, 1]^2 via `(gx, gy) = (x * L / W, y * L / H)` and samples
       native `(H, W, 3)` `[img, self_img, resid]` -> 9 crisp pixel-level channels per probe point.
    4. Runs compact 1D ConvNet + 6-way pooling -> zero-initialized residual update into `h`, and also
       returns updated stroke 2D centroid `(cx, cy)` to sharpen downstream 2D RoPE attention!
    """

    _BODY_IDX = (0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 31)

    def __init__(self, d_model: int, latent_dim: int, conv_dim: int = 128) -> None:
        super().__init__()
        self.probe_norm = nn.LayerNorm(d_model, eps=1e-6)
        self.probe_head = nn.Linear(d_model, latent_dim)
        # 44 channels = 12 native 1px raw channels (4ch x 3 normal offsets) + 32ch /4 stem tangent features
        self.probe_pos_emb = nn.Parameter(torch.randn(1, 44, 20) * 0.02)
        self.conv1d = nn.Sequential(
            nn.Conv1d(44, conv_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(min(8, conv_dim), conv_dim),
            nn.SiLU(),
            nn.Conv1d(conv_dim, conv_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(min(8, conv_dim), conv_dim),
            nn.SiLU(),
        )
        self.out_proj = nn.Sequential(
            nn.Linear(conv_dim * 6, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        nn.init.zeros_(self.out_proj[-1].weight)
        nn.init.zeros_(self.out_proj[-1].bias)
        self.register_buffer("body_idx", torch.tensor(self._BODY_IDX, dtype=torch.long), persistent=False)

    def forward(
        self,
        h: torch.Tensor,            # (B, S, d_model)
        raw_full: torch.Tensor,     # (B, 4, H, W)
        feat_4: torch.Tensor,       # (B, 32, H_pad/4, W_pad/4)
        has_raw: torch.Tensor,      # (B,) float in {0, 1}
        dct_xy: torch.Tensor,       # (k_xy, n_points)
        z_mean: torch.Tensor,       # (latent_dim,)
        z_std: torch.Tensor,        # (latent_dim,)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, S, _ = h.shape
        H, W = raw_full.shape[-2], raw_full.shape[-1]
        L = float(max(H, W))
        k_xy = dct_xy.shape[0]

        z_probe = self.probe_head(self.probe_norm(h))
        z_unscaled = z_probe.float() * z_std.float()[None, None, :] + z_mean.float()[None, None, :]
        c_xy = z_unscaled[..., : 2 * k_xy].reshape(B, S, k_xy, 2)
        xy_32 = torch.einsum("kn,bskc->bsnc", dct_xy.float(), c_xy)  # (B, S, 32, 2) isotropic

        body_16 = xy_32.index_select(dim=2, index=self.body_idx)  # (B, S, 16, 2)
        p_start, p_end = xy_32[:, :, 0], xy_32[:, :, -1]
        d0 = p_start - xy_32[:, :, 3]
        d1 = p_end - xy_32[:, :, -4]
        n0 = d0.norm(dim=-1, keepdim=True)
        n1 = d1.norm(dim=-1, keepdim=True)
        t0 = torch.where(n0 > 1e-3, d0 / n0.clamp_min(1e-3), torch.zeros_like(d0))
        t1 = torch.where(n1 > 1e-3, d1 / n1.clamp_min(1e-3), torch.zeros_like(d1))

        # Adaptive overshoot distance: scales smoothly with resolution (at least 4px / 10px, capped in canvas coords)
        ext_near = max(0.015, min(0.04, 5.0 * (2.0 / L)))
        ext_far = max(0.040, min(0.10, 13.0 * (2.0 / L)))
        probe_xy = torch.cat(
            [
                (p_start + ext_far * t0)[:, :, None, :],
                (p_start + ext_near * t0)[:, :, None, :],
                body_16,
                (p_end + ext_near * t1)[:, :, None, :],
                (p_end + ext_far * t1)[:, :, None, :],
            ],
            dim=2,
        )  # (B, S, 20, 2)

        # Compute local unit normal along the 20 probe points for ±1.5px transverse edge probing
        tang = torch.zeros_like(probe_xy)
        tang[:, :, 1:-1] = probe_xy[:, :, 2:] - probe_xy[:, :, :-2]
        tang[:, :, 0] = probe_xy[:, :, 1] - probe_xy[:, :, 0]
        tang[:, :, -1] = probe_xy[:, :, -1] - probe_xy[:, :, -2]
        tn = tang.norm(dim=-1, keepdim=True)
        u_tan = torch.where(tn > 1e-4, tang / tn.clamp_min(1e-4), torch.zeros_like(tang))
        u_nrm = torch.stack([-u_tan[..., 1], u_tan[..., 0]], dim=-1)  # perpendicular normal
        flank_step = 1.5 * (2.0 / L)  # exact 1.5 native pixels on ANY resolution (512..2048px)!

        p_c = probe_xy
        p_pos = probe_xy + flank_step * u_nrm
        p_neg = probe_xy - flank_step * u_nrm

        # Convert isotropic coords -> grid_sample [-1, 1]^2 for arbitrary (H, W)
        sx = L / float(W)
        sy = L / float(H)
        scale_vec = torch.tensor([sx, sy], device=h.device, dtype=torch.float32)[None, None, None, :]
        # Stack 3 transverse positions into width dim (20 * 3 = 60) for ONE fused grid_sample call on raw_full!
        grid_all = (torch.cat([p_c, p_pos, p_neg], dim=2) * scale_vec).clamp(-1.25, 1.25).to(dtype=raw_full.dtype)
        sampled = F.grid_sample(raw_full, grid_all, mode="bilinear", padding_mode="zeros", align_corners=False)
        sc, sp, sm = sampled.chunk(3, dim=-1)  # each (B, 4, S, 20)
        # Sample /4 stem tangent/corner features along the 20 center probe points
        H4, W4 = feat_4.shape[-2] * 4, feat_4.shape[-1] * 4
        scale_f4 = torch.tensor([L / float(W4), L / float(H4)], device=h.device, dtype=torch.float32)[None, None, None, :]
        # Shift center slightly if raw was bottom/right padded to multiple of 16
        off_f4 = torch.tensor([(W - W4) / float(W4), (H - H4) / float(H4)], device=h.device, dtype=torch.float32)[None, None, None, :]
        grid_f4 = (p_c * scale_f4 + off_f4).clamp(-1.25, 1.25).to(dtype=feat_4.dtype)
        sf4 = F.grid_sample(feat_4, grid_f4, mode="bilinear", padding_mode="zeros", align_corners=False)  # (B, 32, S, 20)
        f_cat = torch.cat([sc.to(sf4.dtype), sp.to(sf4.dtype), sm.to(sf4.dtype), sf4], dim=1).permute(0, 2, 1, 3).reshape(B * S, 44, 20)
        f_cat = f_cat + self.probe_pos_emb.to(dtype=f_cat.dtype)

        f_conv = self.conv1d(f_cat).reshape(B, S, -1, 20)
        body_f = f_conv[..., 2:18]
        pooled = torch.cat(
            [
                body_f.mean(dim=-1),
                body_f.amax(dim=-1),
                f_conv[..., 2],
                f_conv[..., 17],
                0.5 * (f_conv[..., 0] + f_conv[..., 1]),
                0.5 * (f_conv[..., 18] + f_conv[..., 19]),
            ],
            dim=-1,
        )
        delta_h = self.out_proj(pooled.to(dtype=h.dtype)) * has_raw.to(dtype=h.dtype)[:, None, None]
        centroid_xy = xy_32.mean(dim=2).clamp(-1.25, 1.25)
        return delta_h, z_probe, centroid_xy


class _RawStrokeRefinerV4(nn.Module):
    """Order-preserving, multi-scale (24px funnel) point-displacement raw-pixel refiner (Pure-DiT v3.4).

    Eliminates both failure modes diagnosed in the E18 autopsy:
    1. Multi-scale transverse probing (`0, ±1.5px, ±4.5px, ±12.0px` on 4ch `raw_full` + `feat_4`) gives a
       24px capture funnel that locks onto fine 1-2px manga lines even when intermediate curves are 8px off.
    2. Order-preserving 3-layer 1D ResConv along the 20 ordered stroke points feeds:
       (a) Direct per-point normal/tangent/radius snap `(dn, dt, dr)` projected via exact orthonormal DCT
           into `delta_z_snap` (straightens S-wobbles in a single layer with exact spatial phase!), and
       (b) 4-segment ordered body pyramid (`seg0..seg3` + start/end overshoots) into `delta_h` (no destructive mean!).
    """

    _BODY_IDX = (0, 2, 4, 6, 8, 10, 12, 14, 17, 19, 21, 23, 25, 27, 29, 31)

    def __init__(self, d_model: int, latent_dim: int, conv_dim: int = 128, has_probe_head: bool = True) -> None:
        super().__init__()
        self.has_probe_head = bool(has_probe_head)
        if self.has_probe_head:
            self.probe_norm = nn.LayerNorm(d_model, eps=1e-6)
            self.probe_head = nn.Linear(d_model, latent_dim)
            nn.init.normal_(self.probe_head.weight, std=0.01)
            nn.init.zeros_(self.probe_head.bias)

        # 60 channels = 28 native raw channels (4ch x 7 transverse offsets) + 32ch /4 stem tangent features
        self.probe_pos_emb = nn.Parameter(torch.randn(1, 60, 20) * 0.02)
        self.in_conv = nn.Sequential(
            nn.Conv1d(60, conv_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(min(8, conv_dim), conv_dim),
            nn.SiLU(),
        )
        self.res1 = nn.Sequential(
            nn.Conv1d(conv_dim, conv_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(min(8, conv_dim), conv_dim),
            nn.SiLU(),
            nn.Conv1d(conv_dim, conv_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(min(8, conv_dim), conv_dim),
        )
        self.res2 = nn.Sequential(
            nn.Conv1d(conv_dim, conv_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(min(8, conv_dim), conv_dim),
            nn.SiLU(),
            nn.Conv1d(conv_dim, conv_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(min(8, conv_dim), conv_dim),
        )
        # Slot+timestep FiLM conditioning from h (exact zero-init!) so 1D ResConv knows slot identity,
        # active/empty state, and timestep t when resolving crossing strokes or low-t vs high-t snapping.
        self.h_film = nn.Linear(d_model, conv_dim * 2)
        nn.init.zeros_(self.h_film.weight)
        nn.init.zeros_(self.h_film.bias)

        # Direct per-point (normal_disp, tangent_disp, radius_disp) on the 16 ordered body points (exact zero-init!)
        self.point_disp_head = nn.Conv1d(conv_dim, 3, kernel_size=1)
        nn.init.zeros_(self.point_disp_head.weight)
        nn.init.zeros_(self.point_disp_head.bias)

        # Order-preserving 6-segment pyramid: [seg0, seg1, seg2, seg3, start_ext, end_ext] -> d_model (exact zero-init!)
        self.out_proj = nn.Sequential(
            nn.Linear(conv_dim * 6, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        nn.init.zeros_(self.out_proj[-1].weight)
        nn.init.zeros_(self.out_proj[-1].bias)
        self.register_buffer("body_idx", torch.tensor(self._BODY_IDX, dtype=torch.long), persistent=False)

    def forward(
        self,
        h: torch.Tensor,                      # (B, S, d_model)
        raw_full: torch.Tensor,               # (B, 4, H, W)
        feat_4: torch.Tensor,                 # (B, 32, H_pad/4, W_pad/4)
        has_raw: torch.Tensor,                # (B,) float in {0, 1}
        dct_xy: torch.Tensor,                 # (k_xy, n_points)
        dct_r: torch.Tensor,                  # (k_r, n_points)
        z_mean: torch.Tensor,                 # (latent_dim,)
        z_std: torch.Tensor,                  # (latent_dim,)
        z_cur: torch.Tensor | None = None,    # Optional pre-computed z_0 estimate (for final_refiner)
        z_t: torch.Tensor | None = None,      # For v-pred/EDM intermediate probe
        sa: torch.Tensor | None = None,       # (B, 1, 1)
        sb: torch.Tensor | None = None,       # (B, 1, 1)
        ode_consistent_v: bool = False,       # v3.4b (refiner v5): fold delta_z into v-space (z_ref = z_cur + sb * dz)
        c_skip: torch.Tensor | None = None,   # v3.5 Per-Dim EDM: (B, 1, D)
        c_out: torch.Tensor | None = None,    # v3.5 Per-Dim EDM: (B, 1, D)
        edm_sig: torch.Tensor | None = None,  # v3.5 Per-Dim EDM: (1, 1, D)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, S, _ = h.shape
        H, W = raw_full.shape[-2], raw_full.shape[-1]
        L = float(max(H, W))
        k_xy = dct_xy.shape[0]
        px_unit = 2.0 / L
        use_edm_mode = (c_skip is not None and c_out is not None and edm_sig is not None)

        if z_cur is None:
            raw_pred = self.probe_head(self.probe_norm(h)).float()
            if use_edm_mode and z_t is not None:
                z_cur = c_skip.float() * z_t.float() + c_out.float() * raw_pred
            elif z_t is not None and sa is not None and sb is not None:
                z_cur = sa.float() * z_t.float() - sb.float() * raw_pred
            else:
                z_cur = raw_pred
        else:
            z_cur = z_cur.float()

        z_unscaled = z_cur * z_std.float()[None, None, :] + z_mean.float()[None, None, :]
        c_xy = z_unscaled[..., : 2 * k_xy].reshape(B, S, k_xy, 2)
        xy_32 = torch.einsum("kn,bskc->bsnc", dct_xy.float(), c_xy)  # (B, S, 32, 2)

        body_16 = xy_32.index_select(dim=2, index=self.body_idx)  # (B, S, 16, 2)
        p_start, p_end = xy_32[:, :, 0], xy_32[:, :, -1]
        d0 = p_start - xy_32[:, :, 3]
        d1 = p_end - xy_32[:, :, -4]
        n0 = d0.norm(dim=-1, keepdim=True)
        n1 = d1.norm(dim=-1, keepdim=True)
        t0 = torch.where(n0 > 1e-3, d0 / n0.clamp_min(1e-3), torch.zeros_like(d0))
        t1 = torch.where(n1 > 1e-3, d1 / n1.clamp_min(1e-3), torch.zeros_like(d1))

        ext_near = max(0.012, min(0.04, 5.0 * px_unit))
        ext_far = max(0.035, min(0.10, 14.0 * px_unit))
        probe_xy = torch.cat(
            [
                (p_start + ext_far * t0)[:, :, None, :],
                (p_start + ext_near * t0)[:, :, None, :],
                body_16,
                (p_end + ext_near * t1)[:, :, None, :],
                (p_end + ext_far * t1)[:, :, None, :],
            ],
            dim=2,
        )  # (B, S, 20, 2)

        # Local unit tangent & normal along the 20 ordered points
        tang = torch.zeros_like(probe_xy)
        tang[:, :, 1:-1] = probe_xy[:, :, 2:] - probe_xy[:, :, :-2]
        tang[:, :, 0] = probe_xy[:, :, 1] - probe_xy[:, :, 0]
        tang[:, :, -1] = probe_xy[:, :, -1] - probe_xy[:, :, -2]
        tn = tang.norm(dim=-1, keepdim=True)
        u_tan = torch.where(tn > 1e-4, tang / tn.clamp_min(1e-4), torch.zeros_like(tang))
        u_nrm = torch.stack([-u_tan[..., 1], u_tan[..., 0]], dim=-1)

        # 7-offset 3-scale capture funnel: 0, ±1.5px, ±4.5px, ±12.0px (ONE fused grid_sample call!)
        s1, s2, s3 = 1.5 * px_unit, 4.5 * px_unit, 12.0 * px_unit
        pts_7 = torch.cat(
            [
                probe_xy,
                probe_xy + s1 * u_nrm,
                probe_xy - s1 * u_nrm,
                probe_xy + s2 * u_nrm,
                probe_xy - s2 * u_nrm,
                probe_xy + s3 * u_nrm,
                probe_xy - s3 * u_nrm,
            ],
            dim=2,
        )  # (B, S, 140, 2)

        scale_vec = torch.tensor([L / float(W), L / float(H)], device=h.device, dtype=torch.float32)[None, None, None, :]
        grid_all = (pts_7 * scale_vec).clamp(-1.25, 1.25).to(dtype=raw_full.dtype)
        sampled = F.grid_sample(raw_full, grid_all, mode="bilinear", padding_mode="zeros", align_corners=False)
        # (B, 4, S, 140) -> 7 chunks of (B, 4, S, 20) -> cat along ch -> (B, 28, S, 20)
        s_raw = torch.cat(sampled.chunk(7, dim=-1), dim=1)

        H4, W4 = feat_4.shape[-2] * 4, feat_4.shape[-1] * 4
        scale_f4 = torch.tensor([L / float(W4), L / float(H4)], device=h.device, dtype=torch.float32)[None, None, None, :]
        off_f4 = torch.tensor([(W - W4) / float(W4), (H - H4) / float(H4)], device=h.device, dtype=torch.float32)[None, None, None, :]
        grid_f4 = (probe_xy * scale_f4 + off_f4).clamp(-1.25, 1.25).to(dtype=feat_4.dtype)
        sf4 = F.grid_sample(feat_4, grid_f4, mode="bilinear", padding_mode="zeros", align_corners=False)  # (B, 32, S, 20)

        f_cat = torch.cat([s_raw.to(sf4.dtype), sf4], dim=1).permute(0, 2, 1, 3).reshape(B * S, 60, 20)
        f_cat = f_cat + self.probe_pos_emb.to(dtype=f_cat.dtype)

        f_c = self.in_conv(f_cat)
        h_scale, h_shift = self.h_film(h).reshape(B * S, -1, 1).chunk(2, dim=1)
        f_c = f_c * (1.0 + h_scale.to(dtype=f_c.dtype)) + h_shift.to(dtype=f_c.dtype)
        f_c = F.silu(f_c + self.res1(f_c))
        f_c = F.silu(f_c + self.res2(f_c))  # (B*S, conv_dim, 20)
        f_body = f_c[..., 2:18]             # (B*S, conv_dim, 16)

        # (a) Direct per-point normal/tangent/radius snap projected via exact orthonormal DCT -> delta_z_snap
        disp = self.point_disp_head(f_body).float().transpose(1, 2).reshape(B, S, 16, 3)  # (B, S, 16, 3)
        max_shift = (20.0 if (ode_consistent_v or use_edm_mode) else 16.0) * px_unit
        dn = max_shift * torch.tanh(disp[..., 0])
        dt = max_shift * torch.tanh(disp[..., 1])
        dr_16 = (0.35 if (ode_consistent_v or use_edm_mode) else 0.30) * torch.tanh(disp[..., 2])
        u_nrm_b = u_nrm[:, :, 2:18, :].detach()
        u_tan_b = u_tan[:, :, 2:18, :].detach()
        dxy_16 = dn[..., None] * u_nrm_b + dt[..., None] * u_tan_b  # (B, S, 16, 2)

        # Smooth band-limited upsampling 16 -> 32 along the curve
        dxy_32 = F.interpolate(
            dxy_16.reshape(B * S, 16, 2).transpose(1, 2), size=self.body_idx.shape[0] * 2, mode="linear", align_corners=True
        ).transpose(1, 2).reshape(B, S, 32, 2)
        dr_32 = F.interpolate(
            dr_16.reshape(B * S, 1, 16), size=32, mode="linear", align_corners=True
        ).reshape(B, S, 32)

        dc_xy = torch.einsum("kn,bsnc->bskc", dct_xy.float(), dxy_32).reshape(B, S, 2 * k_xy)
        dc_r = torch.einsum("kn,bsn->bsk", dct_r.float(), dr_32)
        dz_xy = dc_xy / z_std[: 2 * k_xy].float().clamp_min(1e-2)[None, None, :]
        dz_r = dc_r / z_std[2 * k_xy :].float().clamp_min(1e-2)[None, None, :]
        dz_cat = torch.cat([dz_xy, dz_r], dim=-1)
        if use_edm_mode:
            # Map physical displacement into unit-variance EDM F-space; c_out physically caps high-freq wiggle!
            df_raw = dz_cat / edm_sig.float().clamp_min(0.06)
            delta_z_snap = 3.0 * torch.tanh(df_raw / 3.0) * has_raw.float()[:, None, None]
            z_refined = z_cur + c_out.float() * delta_z_snap
            c0_scale = (c_out.float()[..., :2] / edm_sig.float()[..., :2].clamp_min(0.06)).mean(dim=-1, keepdim=True)
            centroid_xy = (xy_32 + c0_scale[..., None] * dxy_32).mean(dim=2).clamp(-1.25, 1.25)
        elif ode_consistent_v and sb is not None:
            delta_z_snap = 3.0 * torch.tanh(dz_cat / 3.0) * has_raw.float()[:, None, None]
            sb_f = sb.float()
            z_refined = z_cur + sb_f * delta_z_snap
            centroid_xy = (xy_32 + sb_f[..., None] * dxy_32).mean(dim=2).clamp(-1.25, 1.25)
        else:
            delta_z_snap = 3.0 * torch.tanh(dz_cat / 3.0) * has_raw.float()[:, None, None]
            z_refined = z_cur + delta_z_snap
            centroid_xy = (xy_32 + dxy_32).mean(dim=2).clamp(-1.25, 1.25)

        # (b) Order-preserving 4-segment body pyramid + start/end overshoots into h
        f_view = f_c.reshape(B, S, -1, 20)
        bf = f_view[..., 2:18]
        seg_pyr = torch.cat(
            [
                bf[..., 0:4].mean(dim=-1),
                bf[..., 4:8].mean(dim=-1),
                bf[..., 8:12].mean(dim=-1),
                bf[..., 12:16].mean(dim=-1),
                0.5 * (f_view[..., 0] + f_view[..., 1]),
                0.5 * (f_view[..., 18] + f_view[..., 19]),
            ],
            dim=-1,
        )
        delta_h = self.out_proj(seg_pyr.to(dtype=h.dtype)) * has_raw.to(dtype=h.dtype)[:, None, None]
        return delta_h, delta_z_snap, z_refined, centroid_xy


class _RegionInteriorProbe(nn.Module):
    """Photometric + geometric interior probe for closed fill regions & boundary strokes.

    Decodes 32-pt polyline directly from `z_out` via DCT, computes the winding-invariant inward normal
    via signed shoelace area, and probes `raw_full` (`[img, self_img, done_img, resid]`) at 6 scales:
      - `p_c` (on perimeter), `p_in2` (+2px inward for thin holes/crevices), `p_in6` (+6px inward),
        `p_in16` (+16px deep interior), `p_out4` (-4px outward), and `p_chord` (opposite-vertex chords).
    Outputs a LayerNorm-calibrated `out_dim` feature vector concatenated directly into the attribute MLP!
    """

    def __init__(self, out_dim: int = 256, latent_dim: int = 38) -> None:
        super().__init__()
        self.out_dim = int(out_dim)
        self.latent_dim = int(latent_dim)
        # 6 probe sets * 4 raw channels * 4 stats (mean, min, max, std) + 4 geometric scalars = 100
        self.mlp = nn.Sequential(
            nn.LayerNorm(100),
            nn.Linear(100, 256),
            nn.SiLU(),
            nn.Linear(256, self.out_dim),
            nn.LayerNorm(self.out_dim),
        )

    def forward(
        self,
        z_scaled: torch.Tensor,   # (B, S, latent_dim)
        raw_full: torch.Tensor,   # (B, 4, H, W)
        has_raw: torch.Tensor,    # (B,)
        dct_xy: torch.Tensor,     # (k_xy, n_points)
        z_mean: torch.Tensor,     # (latent_dim,)
        z_std: torch.Tensor,      # (latent_dim,)
    ) -> torch.Tensor:
        B, S, _ = z_scaled.shape
        _, _, H, W = raw_full.shape
        L = float(max(H, W))
        k_xy = dct_xy.shape[0]

        with torch.no_grad():
            z_raw = z_scaled.float() * z_std[None, None, :].float() + z_mean[None, None, :].float()
            c_xy = z_raw[..., : 2 * k_xy].reshape(B, S, k_xy, 2)
            xy_32 = torch.einsum("kn,bskc->bsnc", dct_xy.float(), c_xy).clamp(-1.25, 1.25)  # (B, S, 32, 2)
            xy_16 = xy_32[:, :, ::2, :]  # (B, S, 16, 2)

            # Winding-invariant inward unit normal via signed shoelace area (screen y-down coords)
            xy_next = torch.roll(xy_16, shifts=-1, dims=2)
            area2 = (xy_16[..., 0] * xy_next[..., 1] - xy_next[..., 0] * xy_16[..., 1]).sum(dim=-1)  # (B, S)
            inward_sign = torch.where(area2 >= 0.0, 1.0, -1.0)

            tang = xy_next - torch.roll(xy_16, shifts=1, dims=2)
            tn = tang.norm(dim=-1, keepdim=True)
            u_tan = torch.where(tn > 1e-4, tang / tn.clamp_min(1e-4), torch.zeros_like(tang))
            u_in = inward_sign[:, :, None, None] * torch.stack([-u_tan[..., 1], u_tan[..., 0]], dim=-1)

            px_unit = 2.0 / L
            p_c = xy_16
            p_in2 = xy_16 + (2.0 * px_unit) * u_in
            p_in6 = xy_16 + (6.0 * px_unit) * u_in
            p_in16 = xy_16 + (16.0 * px_unit) * u_in
            p_out4 = xy_16 - (4.0 * px_unit) * u_in
            p_chord = 0.5 * (xy_16 + torch.roll(xy_16, shifts=8, dims=2))

            scale_vec = torch.tensor([L / float(W), L / float(H)], device=z_scaled.device, dtype=torch.float32)[None, None, None, :]
            grid_all = (torch.cat([p_c, p_in2, p_in6, p_in16, p_out4, p_chord], dim=2) * scale_vec).clamp(-1.25, 1.25).to(dtype=raw_full.dtype)
            sampled = F.grid_sample(raw_full, grid_all, mode="bilinear", padding_mode="zeros", align_corners=False)
            # (B, 4, S, 96) -> (B, S, 4, 6, 16)
            samp = sampled.float().permute(0, 2, 1, 3).reshape(B, S, 4, 6, 16)
            f_mean = samp.mean(dim=-1)
            f_min = samp.amin(dim=-1)
            f_max = samp.amax(dim=-1)
            f_std = samp.std(dim=-1, unbiased=False)
            photo_feat = torch.cat([f_mean, f_min, f_max, f_std], dim=-1).reshape(B, S, 96)

            end_dist = (xy_32[:, :, -1] - xy_32[:, :, 0]).norm(dim=-1, keepdim=True).clamp(0.0, 2.0)
            log_area = torch.log1p(area2.abs() * 50.0).unsqueeze(-1)
            bbox_span = (xy_16.amax(dim=2) - xy_16.amin(dim=2)).amax(dim=-1, keepdim=True).clamp(0.0, 2.5)
            r_dc = z_raw[:, :, 2 * k_xy : 2 * k_xy + 1].clamp(-10.0, 10.0)
            feats = torch.cat([photo_feat, end_dist, log_area, bbox_span, r_dc], dim=-1)  # (B, S, 100)

        return self.mlp(feats.to(dtype=self.mlp[0].weight.dtype)) * has_raw.to(dtype=self.mlp[0].weight.dtype)[:, None, None]


class ConditionalSetDiTV3(nn.Module):
    """Pure-DiT v3 / v3.4: Variable-Resolution (512..2048px) Conv-Patchify /16 + 2D RoPE + Raw-Pixel Refiner."""

    def __init__(
        self,
        latent_dim: int = 38,
        d_model: int = 512,
        nhead: int = 8,
        rope_heads: int = 4,
        num_layers: int = 10,
        patch_stride: int = 16,
        axial_layers: int = 3,
        k_xy: int = 16,
        k_r: int = 6,
        n_points: int = 32,
        enable_region_attrs: bool = False,
        num_prim_types: int = 5,
        use_v_pred: bool = False,
        use_edm: bool = False,
        refiner_version: int = 1,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.state_dim = latent_dim + 1
        self.d_model = d_model
        self.k_xy = int(k_xy)
        self.k_r = int(k_r)
        self.n_points = int(n_points)
        self.enable_region_attrs = bool(enable_region_attrs)
        self.num_prim_types = int(num_prim_types)
        self.use_v_pred = bool(use_v_pred)
        self.use_edm = bool(use_edm)
        self.refiner_version = int(refiner_version)

        self.img_encoder = ConvPatchEncoderV3(out_dim=d_model, patch_stride=patch_stride, axial_layers=axial_layers)
        # Single broadcastable null token (ZERO fixed-size image buffers -> works for ANY HxW!)
        self.null_img_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.null_img_global = nn.Parameter(torch.randn(1, d_model) * 0.02)

        self.img_type_emb = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.draft_type_emb = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        self.draft_proj = nn.Sequential(
            nn.Linear(latent_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.draft_global_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        nn.init.zeros_(self.draft_global_proj[-1].weight)
        nn.init.zeros_(self.draft_global_proj[-1].bias)

        self.slot_in = nn.Sequential(
            nn.Linear(self.state_dim * 2, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.t_embed = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

        self.blocks = nn.ModuleList(
            [_SetDiTBlockV3(d_model, nhead=nhead, rope_heads=rope_heads) for _ in range(num_layers)]
        )

        probe_layers = (max(0, num_layers // 2 - 1), max(1, num_layers - 3))
        self.local_probe_layers = tuple(sorted(set(probe_layers)))
        if self.refiner_version >= 4:
            self.local_refiners = nn.ModuleList(
                [_RawStrokeRefinerV4(d_model, latent_dim, conv_dim=128, has_probe_head=True) for _ in self.local_probe_layers]
            )
            self.final_refiner = _RawStrokeRefinerV4(d_model, latent_dim, conv_dim=128, has_probe_head=False)
            self.final_exist_delta = nn.Linear(d_model, 1)
            # Note: final_refiner.out_proj[-1] is already exact zero-init (so delta_h_f == 0 at Step 0);
            # keep final_exist_delta small-random so it avoids a double-zero gradient saddle!
            nn.init.normal_(self.final_exist_delta.weight, std=0.02)
            nn.init.zeros_(self.final_exist_delta.bias)
        else:
            self.local_refiners = nn.ModuleList(
                [_RawStrokeRefiner(d_model, latent_dim) for _ in self.local_probe_layers]
            )
            self.final_refiner = None
            self.final_exist_delta = None

        self.register_buffer("probe_dct_xy", _make_dct_basis(self.n_points, self.k_xy))
        self.register_buffer("probe_dct_r", _make_dct_basis(self.n_points, self.k_r), persistent=False)
        self.register_buffer("probe_z_mean", torch.zeros(latent_dim, dtype=torch.float32))
        self.register_buffer("probe_z_std", torch.ones(latent_dim, dtype=torch.float32))

        # Exact Nichol-Dhariwal cosine schedule buffers (matches SetDiffusionSchedule bit-for-bit; persistent=False for backward compat)
        _T = 1000
        _s = 0.008
        _steps = torch.linspace(0, _T, _T + 1, dtype=torch.float64)
        _f = torch.cos(((_steps / _T) + _s) / (1.0 + _s) * math.pi * 0.5) ** 2
        _ab = (_f / _f[0])[1:].clamp(min=1e-5, max=0.9999).float()
        self.register_buffer("sched_sa", torch.sqrt(_ab), persistent=False)
        self.register_buffer("sched_sb", torch.sqrt(1.0 - _ab), persistent=False)
        if self.use_edm:
            # Per-dimension empirical RMS sqrt(E[z_0^2]) of active strokes (saved persistently inside v3.5 checkpoints!)
            self.register_buffer("edm_sigma_data", torch.ones(latent_dim, dtype=torch.float32))

        self.final_norm = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.final_adaLN = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 2 * d_model))
        nn.init.zeros_(self.final_adaLN[-1].weight)
        nn.init.zeros_(self.final_adaLN[-1].bias)

        self.head_z = nn.Linear(d_model, latent_dim)
        self.head_exist = nn.Linear(d_model, 1)

        if self.enable_region_attrs:
            # Zero-init ControlNet-style attribute self-conditioning adapter (design-attribute-extensibility.md §2)
            # Input: [prim_type_probs(num_prim_types), fill_gray(1), closed_prob(1)] = num_prim_types + 2
            self.attr_dim = self.num_prim_types + 2
            self.attr_in_proj = nn.Sequential(nn.Linear(self.attr_dim, d_model), nn.SiLU())
            self.attr_in_zero = nn.Linear(d_model, d_model)
            nn.init.zeros_(self.attr_in_zero.weight)
            nn.init.zeros_(self.attr_in_zero.bias)
            # Photometric + geometric interior probe concatenated directly into dedicated attribute MLP
            self.region_probe = _RegionInteriorProbe(out_dim=256, latent_dim=latent_dim)
            self.attr_h_norm = nn.LayerNorm(d_model)
            self.attr_fuse = nn.Sequential(
                nn.Linear(d_model + 256, 256),
                nn.SiLU(),
                nn.Linear(256, 256),
                nn.SiLU(),
            )
            # Side-channel output heads for stroke/region semantic attributes
            self.head_prim_type = nn.Linear(256, self.num_prim_types)
            self.head_fill_gray = nn.Linear(256, 1)
            self.head_closed = nn.Linear(256, 1)

    @staticmethod
    def pack_attr_self(
        prim_type_logits: torch.Tensor,
        fill_gray_logit: torch.Tensor,
        closed_logit: torch.Tensor,
        exist_prob: torch.Tensor,
    ) -> torch.Tensor:
        pt_p = torch.softmax(prim_type_logits.float(), dim=-1)
        fg_p = torch.sigmoid(fill_gray_logit.float()).unsqueeze(-1)
        cl_p = torch.sigmoid(closed_logit.float()).unsqueeze(-1)
        return torch.cat([pt_p, fg_p, cl_p], dim=-1) * exist_prob.float().unsqueeze(-1)

    def set_tokenizer_probe_stats(self, tokenizer: nn.Module) -> None:
        with torch.no_grad():
            self.probe_dct_xy.copy_(tokenizer.dct_xy.detach().to(device=self.probe_dct_xy.device, dtype=torch.float32))
            if hasattr(tokenizer, "dct_r") and tokenizer.dct_r.shape == self.probe_dct_r.shape:
                self.probe_dct_r.copy_(tokenizer.dct_r.detach().to(device=self.probe_dct_r.device, dtype=torch.float32))
            self.probe_z_mean.copy_(tokenizer.z_mean.detach().to(device=self.probe_z_mean.device, dtype=torch.float32))
            self.probe_z_std.copy_(tokenizer.z_std.detach().to(device=self.probe_z_std.device, dtype=torch.float32))

    def set_edm_sigma_data(self, sigma_data: torch.Tensor) -> None:
        if not self.use_edm:
            return
        with torch.no_grad():
            self.edm_sigma_data.copy_(sigma_data.detach().to(device=self.edm_sigma_data.device, dtype=torch.float32).clamp(0.06, 2.5))

    def _edm_coeffs(self, t: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Exact Per-Dimension Karras EDM coefficients (all float32, zero sb division!)."""
        t_idx = t.long().clamp(0, self.sched_sa.shape[0] - 1)
        sa = self.sched_sa[t_idx][:, None, None]              # (B, 1, 1)
        sb = self.sched_sb[t_idx][:, None, None]              # (B, 1, 1)
        sig = self.edm_sigma_data.float()[None, None, :]      # (1, 1, D)
        sig2 = sig * sig
        D2 = ((sa * sa) * sig2 + (sb * sb)).clamp_min(1e-8)
        D = torch.sqrt(D2)
        c_skip = (sa * sig2) / D2
        c_out = (sb * sig) / D
        eps_zt = sb / D2
        eps_f = (sa * sig) / D
        return c_skip, c_out, eps_zt, eps_f, sa, sb, sig, D

    def _latent_centroid_xy(self, z_scaled: torch.Tensor) -> torch.Tensor:
        """Analytically extract exact 2D stroke centroid (cx, cy) from scaled DCT DC mode z[..., 0:2]."""
        dc_scale = float(self.probe_dct_xy[0, 0].item())  # 1 / sqrt(n_points)
        c0 = z_scaled[..., :2].float() * self.probe_z_std[:2].float() + self.probe_z_mean[:2].float()
        return (c0 * dc_scale).clamp(-1.25, 1.25)

    def encode_conditions(
        self,
        batch_size: int,
        device: torch.device,
        img: torch.Tensor | None = None,
        self_img: torch.Tensor | None = None,
        has_self: torch.Tensor | None = None,
        done_img: torch.Tensor | None = None,
        has_done: torch.Tensor | None = None,
        img_drop_mask: torch.Tensor | None = None,
        draft_z: torch.Tensor | None = None,
        draft_mask: torch.Tensor | None = None,
        draft_drop_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, tuple[torch.Tensor, torch.Tensor] | None]:
        """Encode arbitrary-(H, W) image + optional draft strokes into (tokens, coords, global, valid_mask, raw_ctx)."""
        raw_ctx = None
        if img is None:
            img_tok = self.null_img_token.expand(batch_size, 1, -1)
            img_coords = torch.zeros((batch_size, 1, 2), device=device, dtype=torch.float32)
            img_glb = self.null_img_global.expand(batch_size, -1)
        else:
            img_tok, img_coords, img_glb, raw_full, feat_4 = self.img_encoder(
                img, self_img=self_img, has_self=has_self, done_img=done_img, has_done=has_done
            )
            if img_drop_mask is not None and torch.any(img_drop_mask):
                has_raw = (~img_drop_mask).to(dtype=raw_full.dtype)
                raw_full = raw_full * has_raw[:, None, None, None]
                feat_4 = feat_4 * has_raw.to(dtype=feat_4.dtype)[:, None, None, None]
                null_t = self.null_img_token.expand(batch_size, img_tok.shape[1], -1)
                img_tok = torch.where(img_drop_mask[:, None, None], null_t, img_tok)
                img_glb = torch.where(img_drop_mask[:, None], self.null_img_global.expand(batch_size, -1), img_glb)
            else:
                has_raw = torch.ones((batch_size,), device=device, dtype=raw_full.dtype)
            raw_ctx = (raw_full, feat_4, has_raw)

        img_tok = img_tok + self.img_type_emb

        if draft_z is None:
            return img_tok, img_coords, img_glb, None, raw_ctx

        M = draft_z.shape[1]
        d_tok = self.draft_proj(draft_z) + self.draft_type_emb
        d_coords = self._latent_centroid_xy(draft_z)
        d_valid = torch.ones((batch_size, M), device=device, dtype=torch.bool) if draft_mask is None else (draft_mask > 0.5)
        if draft_drop_mask is not None and torch.any(draft_drop_mask):
            d_valid = d_valid & (~draft_drop_mask[:, None])

        d_f = d_valid.to(dtype=d_tok.dtype)
        d_cnt = d_f.sum(dim=1, keepdim=True)
        d_mean = (d_tok * d_f[:, :, None]).sum(dim=1) / d_cnt.clamp_min(1.0)
        has_any_draft = (d_cnt > 0.5).to(dtype=d_tok.dtype)
        glb = img_glb + has_any_draft * self.draft_global_proj(d_mean)

        img_valid = torch.ones((batch_size, img_tok.shape[1]), device=device, dtype=torch.bool)
        cond_tokens = torch.cat([img_tok, d_tok], dim=1)
        cond_coords = torch.cat([img_coords, d_coords], dim=1)
        cond_valid_mask = torch.cat([img_valid, d_valid], dim=1)
        return cond_tokens, cond_coords, glb, cond_valid_mask, raw_ctx

    def forward_with_cond(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        cond_tokens: torch.Tensor,
        cond_coords: torch.Tensor,
        cond_global: torch.Tensor,
        x_self: torch.Tensor | None = None,
        attr_self: torch.Tensor | None = None,
        cond_valid_mask: torch.Tensor | None = None,
        raw_ctx: tuple | None = None,
        return_aux: bool = False,
        return_attrs: bool = False,
        return_v: bool = False,
        probe_z: torch.Tensor | None = None,
    ) -> tuple:
        has_x_self = x_self is not None
        if x_self is None:
            x_self = torch.zeros_like(x_t)

        z_t = x_t[..., :-1].float()
        if self.use_edm:
            c_skip, c_out, _eps_zt, _eps_f, sa, sb, edm_sig, _D = self._edm_coeffs(t)
        elif self.use_v_pred:
            t_idx = t.long().clamp(0, self.sched_sa.shape[0] - 1)
            sa = self.sched_sa[t_idx][:, None, None]
            sb = self.sched_sb[t_idx][:, None, None]
            c_skip = c_out = edm_sig = None
        else:
            sa = sb = c_skip = c_out = edm_sig = None

        # Initial slot 2D RoPE coords: use x_self centroid when self-conditioning, else OT-coupled x_t centroid!
        slot_coords = self._latent_centroid_xy(x_self[..., :-1] if has_x_self else x_t[..., :-1])

        t_emb = self.t_embed(_sinusoidal_timestep_emb(t, self.d_model))
        c = t_emb + cond_global
        h = self.slot_in(torch.cat([x_t, x_self], dim=-1))
        if self.enable_region_attrs and attr_self is not None:
            h = h + self.attr_in_zero(self.attr_in_proj(attr_self.to(dtype=h.dtype)))

        aux_z_list: list[torch.Tensor] = []
        ref_map = {layer_idx: ref_idx for ref_idx, layer_idx in enumerate(self.local_probe_layers)}
        for layer_idx, blk in enumerate(self.blocks):
            h = blk(h, cond_tokens, c, slot_coords=slot_coords, cond_coords=cond_coords, cond_valid_mask=cond_valid_mask)
            if raw_ctx is not None and layer_idx in ref_map:
                ref = self.local_refiners[ref_map[layer_idx]]
                raw_full, feat_4, has_raw = raw_ctx
                if self.refiner_version >= 4:
                    delta_h, _dz_snap, z_probe, new_coords = ref(
                        h, raw_full, feat_4, has_raw,
                        self.probe_dct_xy, self.probe_dct_r, self.probe_z_mean, self.probe_z_std,
                        z_t=z_t if (self.use_v_pred or self.use_edm) else None, sa=sa, sb=sb,
                        ode_consistent_v=(self.refiner_version >= 5 and self.use_v_pred),
                        c_skip=c_skip, c_out=c_out, edm_sig=edm_sig,
                    )
                else:
                    delta_h, z_probe, new_coords = ref(
                        h, raw_full, feat_4, has_raw, self.probe_dct_xy, self.probe_z_mean, self.probe_z_std
                    )
                h = h + delta_h
                # Sharpen downstream 2D RoPE coordinates using intermediate curve centroid!
                slot_coords = new_coords.detach()
                if return_aux:
                    aux_z_list.append(z_probe)

        shift, scale = self.final_adaLN(c).chunk(2, dim=-1)
        h = _modulate(self.final_norm(h), shift, scale)
        raw_z_pred = self.head_z(h)
        e_out = self.head_exist(h).squeeze(-1)

        if self.use_edm:
            f_base = raw_z_pred
            z_0_base = c_skip * z_t + c_out * f_base.float()
            v_out = f_base
        elif self.use_v_pred:
            v_base = raw_z_pred
            z_0_base = sa * z_t - sb * v_base.float()
            v_out = v_base
        else:
            v_base = None
            z_0_base = raw_z_pred
            v_out = None

        if self.refiner_version >= 4 and self.final_refiner is not None and raw_ctx is not None:
            raw_full, feat_4, has_raw = raw_ctx
            ode_v = bool(self.refiner_version >= 5 and self.use_v_pred)
            delta_h_f, delta_z_f, _z_ref_f, _ = self.final_refiner(
                h, raw_full, feat_4, has_raw,
                self.probe_dct_xy, self.probe_dct_r, self.probe_z_mean, self.probe_z_std,
                z_cur=z_0_base.detach(), sb=sb, ode_consistent_v=ode_v,
                c_skip=c_skip, c_out=c_out, edm_sig=edm_sig,
            )
            if self.use_edm:
                # Pure-DiT v3.5 Exact Per-Dim EDM + ODE-Consistent Point-Snap:
                # F_out = F_base + delta_f_snap  <=>  z_out = c_skip * z_t + c_out * F_out
                v_out = f_base.float() + delta_z_f.float()
                z_out = c_skip * z_t + c_out * v_out
                if return_aux:
                    aux_z_list.append(z_0_base)
            elif ode_v:
                v_out = v_base.float() - delta_z_f.float()
                z_out = sa * z_t - sb * v_out
                if return_aux:
                    aux_z_list.append(z_0_base)
            else:
                z_out = z_0_base + delta_z_f.to(dtype=z_0_base.dtype)
                if return_aux and (not self.use_v_pred) and (not self.use_edm):
                    # Pure-DiT v3.6 (x0 + V4): keep standalone z_0_base sharp alongside final_refiner!
                    aux_z_list.append(z_0_base)
            e_out = e_out + self.final_exist_delta(delta_h_f).squeeze(-1)
        else:
            z_out = z_0_base

        attrs_out = None
        if return_attrs and self.enable_region_attrs:
            if raw_ctx is not None:
                raw_full, _, has_raw = raw_ctx
                z_for_probe = probe_z.detach() if probe_z is not None else z_out.detach()
                rp = self.region_probe(
                    z_for_probe, raw_full, has_raw, self.probe_dct_xy, self.probe_z_mean, self.probe_z_std
                ).to(dtype=h.dtype)
            else:
                rp = torch.zeros((h.shape[0], h.shape[1], 256), device=h.device, dtype=h.dtype)
            h_attr = self.attr_fuse(torch.cat([self.attr_h_norm(h), rp], dim=-1))
            attrs_out = {
                "prim_type_logits": self.head_prim_type(h_attr),
                "fill_gray_logit": self.head_fill_gray(h_attr).squeeze(-1),
                "closed_logit": self.head_closed(h_attr).squeeze(-1),
            }

        out: list = [z_out, e_out]
        if return_aux:
            out.append(aux_z_list)
        if return_attrs:
            out.append(attrs_out)
        if return_v:
            out.append(v_out)
        return tuple(out)

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        img: torch.Tensor | None = None,
        x_self: torch.Tensor | None = None,
        attr_self: torch.Tensor | None = None,
        self_img: torch.Tensor | None = None,
        has_self: torch.Tensor | None = None,
        done_img: torch.Tensor | None = None,
        has_done: torch.Tensor | None = None,
        img_drop_mask: torch.Tensor | None = None,
        draft_z: torch.Tensor | None = None,
        draft_mask: torch.Tensor | None = None,
        draft_drop_mask: torch.Tensor | None = None,
        return_aux: bool = False,
        return_attrs: bool = False,
        return_v: bool = False,
        probe_z: torch.Tensor | None = None,
    ) -> tuple:
        ct, cc, cg, cm, raw_ctx = self.encode_conditions(
            batch_size=x_t.shape[0],
            device=x_t.device,
            img=img,
            self_img=self_img,
            has_self=has_self,
            done_img=done_img,
            has_done=has_done,
            img_drop_mask=img_drop_mask,
            draft_z=draft_z,
            draft_mask=draft_mask,
            draft_drop_mask=draft_drop_mask,
        )
        return self.forward_with_cond(
            x_t, t, ct, cc, cg, x_self=x_self, attr_self=attr_self, cond_valid_mask=cm, raw_ctx=raw_ctx,
            return_aux=return_aux, return_attrs=return_attrs, return_v=return_v, probe_z=probe_z,
        )


@torch.no_grad()
def ddim_sample_v3(
    schedule: SetDiffusionSchedule,
    model: ConditionalSetDiTV3,
    tokenizer: nn.Module | None = None,
    img: torch.Tensor | None = None,
    base_done_img: torch.Tensor | None = None,   # Optional pre-drawn whole-image canvas for residual peeling!
    draft_z: torch.Tensor | None = None,
    draft_mask: torch.Tensor | None = None,
    num_slots: int = 256,
    num_steps: int = 50,
    cfg_scale: float = 1.0,
    use_self_cond: bool = True,
    render_self_canvas: bool = True,
    self_render_every: int = 2,
    return_attrs: bool = False,
    seed: int | None = None,
) -> tuple:
    """DDIM sampler for Pure-DiT v3/v3.3 supporting arbitrary (H, W), region attributes, and residual peeling."""
    if img is not None:
        B, _, H, W = img.shape
        device = img.device
    elif draft_z is not None:
        B = draft_z.shape[0]
        device = draft_z.device
        H, W = 512, 512
    else:
        raise ValueError("At least one of img or draft_z must be provided")

    gen = torch.Generator(device=device)
    if seed is not None:
        gen.manual_seed(seed)
    x_t = torch.randn((B, num_slots, model.state_dim), device=device, generator=gen)
    timesteps = torch.linspace(schedule.num_timesteps - 1, 0, num_steps, device=device).long()

    want_attrs = bool(model.enable_region_attrs)
    use_edm = bool(getattr(model, "use_edm", False))
    use_v = bool(getattr(model, "use_v_pred", False))
    need_aux_pred = use_edm or use_v
    static_cond = None
    has_done_ones = torch.ones((B,), device=device) if base_done_img is not None else None
    if not (use_self_cond and render_self_canvas and img is not None and tokenizer is not None):
        static_cond = model.encode_conditions(
            B, device, img=img, done_img=base_done_img, has_done=has_done_ones, draft_z=draft_z, draft_mask=draft_mask
        )
    uncond_cache = model.encode_conditions(B, device, img=None) if cfg_scale != 1.0 else None

    x_self: torch.Tensor | None = None
    attr_self: torch.Tensor | None = None
    self_img: torch.Tensor | None = None
    has_self_ones = torch.ones((B,), device=device)

    z_0_hat = torch.zeros((B, num_slots, model.latent_dim), device=device)
    exist_logit = torch.zeros((B, num_slots), device=device)
    last_attrs: dict[str, torch.Tensor] | None = None

    for idx, t_val in enumerate(timesteps):
        t_batch = torch.full((B,), int(t_val.item()), device=device, dtype=torch.long)

        if static_cond is not None:
            ct, cc, cg, cm, raw_ctx = static_cond
        else:
            ct, cc, cg, cm, raw_ctx = model.encode_conditions(
                B, device, img=img,
                self_img=self_img,
                has_self=has_self_ones if self_img is not None else None,
                done_img=base_done_img,
                has_done=has_done_ones,
                draft_z=draft_z, draft_mask=draft_mask,
            )

        out_c = model.forward_with_cond(
            x_t, t_batch, ct, cc, cg, x_self=x_self, attr_self=attr_self if want_attrs else None,
            cond_valid_mask=cm, raw_ctx=raw_ctx, return_attrs=want_attrs, return_v=need_aux_pred,
        )
        z_c, e_c = out_c[0], out_c[1]
        pos = 2
        if want_attrs:
            last_attrs = out_c[pos]
            pos += 1
        v_c = out_c[pos] if need_aux_pred else None

        if cfg_scale != 1.0 and uncond_cache is not None:
            ut, uc, ug, um, uraw = uncond_cache
            out_u = model.forward_with_cond(
                x_t, t_batch, ut, uc, ug, x_self=x_self, attr_self=attr_self if want_attrs else None,
                cond_valid_mask=um, raw_ctx=uraw, return_v=need_aux_pred,
            )
            z_u, e_u = out_u[0], out_u[1]
            z_0_hat = z_u + cfg_scale * (z_c - z_u)
            exist_logit = e_u + cfg_scale * (e_c - e_u)
            v_hat = (out_u[2] + cfg_scale * (v_c - out_u[2])) if need_aux_pred else None
        else:
            z_0_hat, exist_logit = z_c, e_c
            v_hat = v_c

        z_0_clamped = z_0_hat.clamp(-6.0, 6.0)
        exist_prob = torch.sigmoid(exist_logit)
        exist_cont = (2.0 * exist_prob - 1.0) * schedule.exist_scale
        x_0_hat = torch.cat([z_0_clamped * exist_prob[:, :, None], exist_cont[:, :, None]], dim=-1)

        if use_self_cond:
            x_self = x_0_hat
            if want_attrs and last_attrs is not None:
                attr_self = model.pack_attr_self(
                    last_attrs["prim_type_logits"], last_attrs["fill_gray_logit"], last_attrs["closed_logit"], exist_prob
                )
            if (
                render_self_canvas
                and img is not None
                and tokenizer is not None
                and idx < len(timesteps) - 1
                and (idx % self_render_every == 0 or idx >= len(timesteps) - 5)
            ):
                pts_flat, _ = tokenizer.decode_scaled(z_0_clamped.float().reshape(B * num_slots, -1))
                pts_cur = pts_flat.reshape(B, num_slots, -1, 3)
                act_m = (exist_prob.float() >= 0.45).float()
                if want_attrs and last_attrs is not None:
                    pt_pred = last_attrs["prim_type_logits"].argmax(dim=-1)
                    fg_pred = torch.sigmoid(last_attrs["fill_gray_logit"].float())
                    self_img = render_manga_composite(pts_cur, act_m, pt_pred, fg_pred, hw=(H, W), mode="aa")
                else:
                    self_img = render_strokes_deterministic(
                        pts_cur, act_m, hw=(H, W), mode="aa", stroke_chunk=128, pixel_chunk=16384, point_stride=2, tile_size=128,
                    )

        if idx == len(timesteps) - 1:
            break

        t_prev = timesteps[idx + 1]
        sa_t, sb_t = schedule.sqrt_alpha_bar[t_val], schedule.sqrt_one_minus_alpha_bar[t_val]
        sa_prev, sb_prev = schedule.sqrt_alpha_bar[t_prev], schedule.sqrt_one_minus_alpha_bar[t_prev]
        if use_edm and v_hat is not None:
            # Pure-DiT v3.5 Exact Per-Dim EDM Analytical Zero-Division DDIM Step!
            _, _, eps_zt, eps_f, _, _, _, _ = model._edm_coeffs(t_batch)
            eps_z = eps_zt * x_t[..., :-1].float() - eps_f * v_hat.float()
            z_prev = sa_prev * (z_0_clamped.float() * exist_prob.float()[:, :, None]) + sb_prev * eps_z
            eps_e = (x_t[..., -1:].float() - sa_t * exist_cont.float()[:, :, None]) / sb_t.clamp_min(1e-2)
            e_prev = sa_prev * exist_cont.float()[:, :, None] + sb_prev * eps_e
            x_t = torch.cat([z_prev, e_prev], dim=-1).to(dtype=x_t.dtype)
        elif use_v and v_hat is not None:
            # Zero-division v-prediction DDIM step (eliminates 20x low-t wobble amplification!)
            eps_z = sb_t * x_t[..., :-1].float() + sa_t * v_hat.float()
            z_prev = sa_prev * (z_0_clamped.float() * exist_prob.float()[:, :, None]) + sb_prev * eps_z
            eps_e = (x_t[..., -1:].float() - sa_t * exist_cont.float()[:, :, None]) / sb_t.clamp_min(1e-2)
            e_prev = sa_prev * exist_cont.float()[:, :, None] + sb_prev * eps_e
            x_t = torch.cat([z_prev, e_prev], dim=-1).to(dtype=x_t.dtype)
        else:
            eps_hat = (x_t - sa_t * x_0_hat) / sb_t.clamp_min(1e-5)
            x_t = sa_prev * x_0_hat + sb_prev * eps_hat

    if return_attrs:
        return z_0_hat, torch.sigmoid(exist_logit), last_attrs
    return z_0_hat, torch.sigmoid(exist_logit)


@torch.no_grad()
def peel_sample_v3(
    schedule: SetDiffusionSchedule,
    model: ConditionalSetDiTV3,
    tokenizer: nn.Module,
    img: torch.Tensor,                             # (1, 1, H, W) single arbitrary-size page
    draft_z: torch.Tensor | None = None,           # optional (1, M_draft, D)
    draft_mask: torch.Tensor | None = None,        # optional (1, M_draft)
    slots_per_pass: int = 256,
    max_passes: int = 6,
    num_steps: int = 50,
    exist_thresh: float = 0.5,
    stop_uncovered_ratio: float = 0.04,
    return_attrs: bool = False,
    seed: int = 42,
) -> tuple:
    """Whole-Image Residual Peeling sampler (supports both stroke-only v3.2 and unified stroke+beta+tone v3.3!)."""
    assert img.shape[0] == 1, "peel_sample_v3 operates on a single arbitrary-(H, W) image (B=1)"
    _, _, H, W = img.shape
    device = img.device
    total_ink = float((img > 0.25).float().sum().item())
    if total_ink < 1.0:
        empty_p = torch.zeros((0, int(tokenizer.n_points), 3), device=device)
        if return_attrs:
            return empty_p, [], {"prim_type": torch.zeros((0,), device=device, dtype=torch.long), "fill_gray": torch.zeros((0,), device=device), "closed": torch.zeros((0,), device=device, dtype=torch.bool)}
        return empty_p, []

    want_attrs = bool(model.enable_region_attrs)
    done_img = torch.zeros_like(img)
    collected_pts: list[torch.Tensor] = []
    collected_pt: list[torch.Tensor] = []
    collected_fg: list[torch.Tensor] = []
    collected_cl: list[torch.Tensor] = []
    pass_counts: list[int] = []
    prev_dark_cov = 0.0
    dark_ink_mask = (img > 0.55)
    dark_ink_tot = float(dark_ink_mask.float().sum().item())
    if dark_ink_tot < 16.0:
        dark_ink_mask = (img > 0.25)
        dark_ink_tot = max(float(dark_ink_mask.float().sum().item()), 1.0)

    L = float(max(H, W))
    d_coords_ndc = None
    if draft_z is not None:
        d_xy = model._latent_centroid_xy(draft_z)
        d_coords_ndc = torch.stack([d_xy[..., 0] * (L / W), d_xy[..., 1] * (L / H)], dim=-1)[:, :, None, :]

    for p_idx in range(max_passes):
        cur_d_mask = draft_mask
        if draft_z is not None and p_idx > 0 and d_coords_ndc is not None:
            done_dil = F.max_pool2d(done_img, kernel_size=7, stride=1, padding=3)
            cov = F.grid_sample(done_dil, d_coords_ndc.to(dtype=done_dil.dtype), mode="bilinear", padding_mode="border", align_corners=False)
            uncov = (cov[:, 0, :, 0] < 0.30).float()
            cur_d_mask = uncov if draft_mask is None else (draft_mask * uncov)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            if want_attrs:
                z_hat, e_prob, a_out = ddim_sample_v3(
                    schedule, model, tokenizer=tokenizer, img=img,
                    base_done_img=done_img if p_idx > 0 else None,
                    draft_z=draft_z, draft_mask=cur_d_mask,
                    num_slots=slots_per_pass, num_steps=num_steps, cfg_scale=1.0,
                    use_self_cond=True, render_self_canvas=True, self_render_every=2,
                    return_attrs=True, seed=seed + p_idx * 101,
                )
            else:
                z_hat, e_prob = ddim_sample_v3(
                    schedule, model, tokenizer=tokenizer, img=img,
                    base_done_img=done_img if p_idx > 0 else None,
                    draft_z=draft_z, draft_mask=cur_d_mask,
                    num_slots=slots_per_pass, num_steps=num_steps, cfg_scale=1.0,
                    use_self_cond=True, render_self_canvas=True, self_render_every=2,
                    return_attrs=False, seed=seed + p_idx * 101,
                )
                a_out = None
            pts_flat, _ = tokenizer.decode_scaled(z_hat.float().reshape(slots_per_pass, -1))

        act = e_prob[0].float() >= exist_thresh
        pts_new = pts_flat.float()[act]
        n_new = int(pts_new.shape[0])
        pass_counts.append(n_new)
        if n_new == 0:
            break
        collected_pts.append(pts_new)

        if want_attrs and a_out is not None:
            pt_new = a_out["prim_type_logits"][0].argmax(dim=-1)[act]
            fg_new = torch.sigmoid(a_out["fill_gray_logit"][0].float())[act]
            cl_new = (torch.sigmoid(a_out["closed_logit"][0].float())[act] >= 0.5)
            collected_pt.append(pt_new)
            collected_fg.append(fg_new)
            collected_cl.append(cl_new)
            all_p = torch.cat(collected_pts, dim=0)
            all_t = torch.cat(collected_pt, dim=0)
            all_g = torch.cat(collected_fg, dim=0)
            done_img = render_manga_composite(
                all_p[None], torch.ones((1, len(all_p)), device=device), all_t[None], all_g[None], hw=(H, W), mode="aa",
            )
            # Check remaining uncovered dark ink (strokes + solid beta, >0.55) with 2px dilation
            done_dil = F.max_pool2d(done_img, kernel_size=5, stride=1, padding=2)
            dark_ink = (img > 0.55)
            dark_tot = max(float(dark_ink.float().sum().item()), 1.0)
            uncovered = float((dark_ink & (done_dil < 0.45)).float().sum().item()) / dark_tot
        else:
            new_ren = render_strokes_deterministic(
                pts_new[None], torch.ones((1, n_new), device=device), hw=(H, W), mode="aa",
                stroke_chunk=128, point_stride=2, tile_size=128,
            )
            done_img = torch.maximum(done_img, new_ren)
            done_dil = F.max_pool2d(done_img, kernel_size=5, stride=1, padding=2)
            # Measure coverage strictly on dark line ink (>0.55) so gray screentones never force extra passes!
            dark_cov = float((dark_ink_mask & (done_dil >= 0.30)).float().sum().item()) / dark_ink_tot
            uncovered = 1.0 - dark_cov
            delta_cov = dark_cov - prev_dark_cov
            prev_dark_cov = dark_cov

            if (
                uncovered <= stop_uncovered_ratio
                or n_new < 4
                or (p_idx >= 1 and n_new < 12 and delta_cov < 0.015)
                or (p_idx >= 2 and delta_cov < 0.006)
            ):
                break
            continue

        if uncovered <= stop_uncovered_ratio or n_new < 4:
            break

    all_strokes = torch.cat(collected_pts, dim=0) if collected_pts else torch.zeros((0, int(tokenizer.n_points), 3), device=device)
    if return_attrs:
        attrs_cat = {
            "prim_type": torch.cat(collected_pt, dim=0) if collected_pt else torch.zeros((0,), device=device, dtype=torch.long),
            "fill_gray": torch.cat(collected_fg, dim=0) if collected_fg else torch.zeros((0,), device=device),
            "closed": torch.cat(collected_cl, dim=0) if collected_cl else torch.zeros((0,), device=device, dtype=torch.bool),
        }
        return all_strokes, pass_counts, attrs_cat
    return all_strokes, pass_counts
