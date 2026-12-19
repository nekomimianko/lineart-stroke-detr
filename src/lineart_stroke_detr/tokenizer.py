"""Spectral-Residual Stroke Tokenizer VAE v2 (§3.1-1, §3.5).

Combines an exact orthonormal DCT spectral basis anchor (zero OOD collapse on unseen shapes
and variable-radius calligraphic strokes) with a learned 1D U-Net residual path.

v2 enhancements:
- Configurable radius dynamic range (default r_min=0.0005, r_center=0.012, r_scale=0.012)
  to support fine manga G-pen tapers (0.5px @ 256px) as well as Stage 2 LineArt and Stage 1 icons.
- Configurable k_r (default 6 spectral radius modes) to accurately represent variable-width
  swells & free-end tapers.
- Backward-compatible with Stage 1 checkpoints (k_r=4, r_center=0.04, r_scale=0.03, r_min=0.004).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from lineart_stroke_detr.schema import N_POINTS


def _make_dct_basis(n_points: int, k_modes: int) -> torch.Tensor:
    """Return orthonormal Type-II DCT projection matrix of shape (k_modes, n_points)."""
    n = torch.arange(n_points, dtype=torch.float64)[None, :]
    k = torch.arange(k_modes, dtype=torch.float64)[:, None]
    mat = torch.cos(math.pi * (n + 0.5) * k / n_points)
    mat[0] *= math.sqrt(1.0 / n_points)
    mat[1:] *= math.sqrt(2.0 / n_points)
    return mat.float()


class _ResBlock1d(nn.Module):
    def __init__(self, ch: int, kernel_size: int = 3) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.gn1 = nn.GroupNorm(min(8, ch), ch)
        self.conv1 = nn.Conv1d(ch, ch, kernel_size=kernel_size, padding=pad)
        self.gn2 = nn.GroupNorm(min(8, ch), ch)
        self.conv2 = nn.Conv1d(ch, ch, kernel_size=kernel_size, padding=pad)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.gn1(x)))
        h = self.conv2(F.silu(self.gn2(h)))
        return x + h


class StrokeTokenizerVAE(nn.Module):
    """Spectral-Residual Stroke Tokenizer VAE (~4.3M params)."""

    # Class defaults retained for backward compatibility with Stage 1 checkpoints
    R_CENTER: float = 0.04
    R_SCALE: float = 0.03

    def __init__(
        self,
        n_points: int = N_POINTS,
        k_xy: int = 16,
        k_r: int = 4,
        d_model: int = 128,
        num_layers: int = 2,
        latent_dim: int | None = None,
        r_center: float = 0.04,
        r_scale: float = 0.03,
        r_min: float = 0.004,
    ) -> None:
        super().__init__()
        if latent_dim is not None and latent_dim != 2 * k_xy + k_r:
            k_xy = max(4, (latent_dim - k_r) // 2)
        self.n_points = n_points
        self.k_xy = k_xy
        self.k_r = k_r
        self.latent_dim = 2 * k_xy + k_r
        self.d_model = d_model
        self.low_len = n_points // 8
        self.r_center = float(r_center)
        self.r_scale = float(r_scale)
        self.r_min = float(r_min)

        self.register_buffer("dct_xy", _make_dct_basis(n_points, k_xy))
        self.register_buffer("dct_r", _make_dct_basis(n_points, k_r))

        c1 = d_model
        c2 = int(d_model * 1.5)
        c3 = d_model * 2
        self.c3 = c3

        self.enc_in = nn.Conv1d(6, c1, kernel_size=3, padding=1)
        self.enc_s1 = nn.Sequential(*[_ResBlock1d(c1) for _ in range(num_layers)])
        self.down1 = nn.Conv1d(c1, c2, kernel_size=4, stride=2, padding=1)
        self.enc_s2 = nn.Sequential(*[_ResBlock1d(c2) for _ in range(num_layers)])
        self.down2 = nn.Conv1d(c2, c3, kernel_size=4, stride=2, padding=1)
        self.enc_s3 = nn.Sequential(*[_ResBlock1d(c3) for _ in range(num_layers)])
        self.down3 = nn.Conv1d(c3, c3, kernel_size=4, stride=2, padding=1)
        self.enc_s4 = nn.Sequential(*[_ResBlock1d(c3) for _ in range(num_layers)])
        self.enc_norm = nn.GroupNorm(8, c3)

        flat_dim = c3 * self.low_len
        self.to_delta_mu = nn.Sequential(
            nn.Linear(flat_dim, c3),
            nn.SiLU(),
            nn.Linear(c3, self.latent_dim),
        )
        self.to_logvar = nn.Sequential(
            nn.Linear(flat_dim, c3 // 2),
            nn.SiLU(),
            nn.Linear(c3 // 2, self.latent_dim),
        )
        nn.init.zeros_(self.to_delta_mu[-1].weight)
        nn.init.zeros_(self.to_delta_mu[-1].bias)
        nn.init.zeros_(self.to_logvar[-1].weight)
        nn.init.constant_(self.to_logvar[-1].bias, -8.0)

        self.dec_in = nn.Conv1d(5, c1, kernel_size=3, padding=1)
        self.dec_s1 = nn.Sequential(*[_ResBlock1d(c1) for _ in range(num_layers)])
        self.dec_down = nn.Conv1d(c1, c2, kernel_size=4, stride=2, padding=1)
        self.dec_mid = nn.Sequential(*[_ResBlock1d(c2) for _ in range(num_layers)])
        self.dec_up = nn.Conv1d(c2, c1, kernel_size=3, padding=1)
        self.dec_s2 = nn.Sequential(*[_ResBlock1d(c1) for _ in range(num_layers)])
        self.dec_norm = nn.GroupNorm(8, c1)

        self.head_dxy = nn.Conv1d(c1, 2, kernel_size=1)
        self.head_dr = nn.Conv1d(c1, 1, kernel_size=1)
        nn.init.zeros_(self.head_dxy.weight)
        nn.init.zeros_(self.head_dxy.bias)
        nn.init.zeros_(self.head_dr.weight)
        nn.init.zeros_(self.head_dr.bias)

        self.head_closed = nn.Sequential(
            nn.Linear(c1 * 2, c1),
            nn.SiLU(),
            nn.Linear(c1, 1),
        )

        self.register_buffer("z_mean", torch.zeros(self.latent_dim))
        self.register_buffer("z_std", torch.ones(self.latent_dim))

    def get_config(self) -> dict:
        return {
            "n_points": self.n_points,
            "k_xy": self.k_xy,
            "k_r": self.k_r,
            "d_model": self.d_model,
            "num_layers": len(self.enc_s1),
            "latent_dim": self.latent_dim,
            "r_center": self.r_center,
            "r_scale": self.r_scale,
            "r_min": self.r_min,
        }

    def _spectral_encode(self, points: torch.Tensor) -> torch.Tensor:
        xy = points[..., :2]
        r_norm = (points[..., 2:3] - self.r_center) / self.r_scale
        d_xy = self.dct_xy.to(dtype=xy.dtype)
        d_r = self.dct_r.to(dtype=r_norm.dtype)
        c_xy = torch.einsum("kn,bnc->bkc", d_xy, xy).reshape(points.shape[0], -1)
        c_r = torch.einsum("kn,bnc->bkc", d_r, r_norm).reshape(points.shape[0], -1)
        return torch.cat([c_xy, c_r], dim=-1)

    def _spectral_decode(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B = z.shape[0]
        c_xy = z[:, : 2 * self.k_xy].reshape(B, self.k_xy, 2)
        c_r = z[:, 2 * self.k_xy :].reshape(B, self.k_r, 1)
        d_xy = self.dct_xy.to(dtype=z.dtype)
        d_r = self.dct_r.to(dtype=z.dtype)
        xy_base = torch.einsum("kn,bkc->bnc", d_xy, c_xy)
        r_norm_base = torch.einsum("kn,bkc->bnc", d_r, c_r)
        return xy_base, r_norm_base

    def _build_enc_features(self, points: torch.Tensor, closed: torch.Tensor | None = None) -> torch.Tensor:
        xy = points[..., :2]
        r_norm = (points[..., 2:3] - self.r_center) / self.r_scale
        dxy = torch.zeros_like(xy)
        dxy[:, 1:] = xy[:, 1:] - xy[:, :-1]
        dxy[:, 0] = xy[:, 1] - xy[:, 0]
        if closed is None:
            cl = (torch.norm(xy[:, 0] - xy[:, -1], dim=-1) < 0.02).float()
        else:
            cl = closed.float()
        cl_feat = cl[:, None, None].expand(-1, self.n_points, 1)
        return torch.cat([xy, r_norm, dxy, cl_feat], dim=-1).transpose(1, 2)

    def encode(
        self,
        points: torch.Tensor,
        closed: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z_base = self._spectral_encode(points)
        h = self.enc_in(self._build_enc_features(points, closed))
        h = self.enc_s1(h)
        h = self.enc_s2(self.down1(h))
        h = self.enc_s3(self.down2(h))
        h = self.enc_s4(self.down3(h))
        h = F.silu(self.enc_norm(h)).flatten(1)
        delta_mu = 0.25 * torch.tanh(self.to_delta_mu(h))
        logvar = self.to_logvar(h).clamp(-16.0, -2.0)
        return z_base + delta_mu, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def decode(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        xy_base, r_norm_base = self._spectral_decode(z)

        dxy_base = torch.zeros_like(xy_base)
        dxy_base[:, 1:] = xy_base[:, 1:] - xy_base[:, :-1]
        dxy_base[:, 0] = xy_base[:, 1] - xy_base[:, 0]
        dec_feat = torch.cat([xy_base, r_norm_base, dxy_base], dim=-1).transpose(1, 2)

        h1 = self.dec_s1(self.dec_in(dec_feat))
        h2 = self.dec_mid(self.dec_down(h1))
        h = self.dec_s2(h1 + self.dec_up(F.interpolate(h2, scale_factor=2, mode="nearest")))
        h = F.silu(self.dec_norm(h))

        dxy = 0.20 * torch.tanh(self.head_dxy(h).transpose(1, 2))
        dr = 0.50 * torch.tanh(self.head_dr(h).transpose(1, 2))

        xy = xy_base + dxy
        r = ((r_norm_base + dr) * self.r_scale + self.r_center).clamp(min=self.r_min, max=0.25)
        points = torch.cat([xy, r], dim=-1)

        cl_in = torch.cat([h.mean(dim=-1), h[:, :, 0] - h[:, :, -1]], dim=-1)
        closed_logit = self.head_closed(cl_in).squeeze(-1)
        return points, closed_logit

    def encode_scaled(
        self,
        points: torch.Tensor,
        closed: torch.Tensor | None = None,
    ) -> torch.Tensor:
        mu, _ = self.encode(points, closed)
        return (mu - self.z_mean) / self.z_std.clamp_min(1e-4)

    def decode_scaled(self, z_scaled: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = z_scaled * self.z_std + self.z_mean
        return self.decode(z)

    def forward(
        self,
        points: torch.Tensor,
        closed: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> dict[str, torch.Tensor]:
        mu, logvar = self.encode(points, closed)
        z = mu if deterministic else self.reparameterize(mu, logvar)
        pred_points, closed_logit = self.decode(z)
        return {
            "points": pred_points,
            "closed_logit": closed_logit,
            "mu": mu,
            "logvar": logvar,
            "z": z,
        }


def tokenizer_loss(
    out: dict[str, torch.Tensor],
    gt_points: torch.Tensor,
    gt_closed: torch.Tensor,
    kl_weight: float = 1e-5,
    r_scale: float = 0.015,
) -> dict[str, torch.Tensor]:
    """Geometry + endpoint + corner-sharpness + variable-radius + closed + gentle KL loss."""
    pred_pts = out["points"]
    pred_xy, gt_xy = pred_pts[..., :2], gt_points[..., :2]
    pred_r, gt_r = pred_pts[..., 2], gt_points[..., 2]

    loss_xy = F.l1_loss(pred_xy, gt_xy) + 2.0 * F.mse_loss(pred_xy, gt_xy)
    loss_end = F.l1_loss(pred_xy[:, [0, -1]], gt_xy[:, [0, -1]])
    dp_pred = pred_xy[:, 1:] - pred_xy[:, :-1]
    dp_gt = gt_xy[:, 1:] - gt_xy[:, :-1]
    loss_vel = F.l1_loss(dp_pred, dp_gt)
    loss_acc = F.l1_loss(dp_pred[:, 1:] - dp_pred[:, :-1], dp_gt[:, 1:] - dp_gt[:, :-1])

    # Both absolute-normalized radius error and relative radius error (crucial for fine tips!)
    loss_r = F.l1_loss(pred_r / r_scale, gt_r / r_scale) + 0.5 * F.l1_loss(
        torch.log(pred_r.clamp_min(1e-4)), torch.log(gt_r.clamp_min(1e-4))
    )
    loss_closed = F.binary_cross_entropy_with_logits(out["closed_logit"], gt_closed.float())

    mu, logvar = out["mu"], out["logvar"]
    loss_kl = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())

    total = (
        5.0 * loss_xy
        + 2.0 * loss_end
        + 4.0 * loss_vel
        + 2.0 * loss_acc
        + 2.0 * loss_r
        + 0.1 * loss_closed
        + kl_weight * loss_kl
    )
    return {
        "loss": total,
        "loss_xy": loss_xy,
        "loss_end": loss_end,
        "loss_vel": loss_vel,
        "loss_r": loss_r,
        "loss_closed": loss_closed,
        "loss_kl": loss_kl,
    }


class LearnableSpacingTokenizer(nn.Module):
    """Production Tokenizer (E11): Dense 128-pt input -> loss-driven learnable spacing -> Spectral-Residual VAE.

    Zero hand-crafted curvature heuristics: a lightweight 1D density network (`warp_net`) predicts
    strictly positive interval densities -> monotone CDF -> differentiable inverse-CDF resampling
    via `F.grid_sample` into `n_points` (default 32, extensible to 64) optimal control points.
    Exposes the exact same latent/decoder interface as `StrokeTokenizerVAE` for seamless DiT v2 HR integration.
    """

    def __init__(
        self,
        n_points: int = N_POINTS,
        k_xy: int = 16,
        k_r: int = 6,
        d_model: int = 128,
        num_layers: int = 2,
        r_center: float = 0.012,
        r_scale: float = 0.012,
        r_min: float = 0.0005,
        warp_dim: int = 64,
    ) -> None:
        super().__init__()
        self.vae = StrokeTokenizerVAE(
            n_points=n_points,
            k_xy=k_xy,
            k_r=k_r,
            d_model=d_model,
            num_layers=num_layers,
            r_center=r_center,
            r_scale=r_scale,
            r_min=r_min,
        )
        self.warp_dim = int(warp_dim)
        # 8 raw derivative channels: [xy(2), r_norm(1), d1(2), d2(2), dr(1)]
        self.warp_net = nn.Sequential(
            nn.Conv1d(8, warp_dim, kernel_size=5, padding=2),
            nn.GroupNorm(min(8, warp_dim), warp_dim),
            nn.SiLU(),
            nn.Conv1d(warp_dim, warp_dim, kernel_size=5, padding=2),
            nn.GroupNorm(min(8, warp_dim), warp_dim),
            nn.SiLU(),
            nn.Conv1d(warp_dim, warp_dim, kernel_size=5, padding=2),
            nn.GroupNorm(min(8, warp_dim), warp_dim),
            nn.SiLU(),
            nn.Conv1d(warp_dim, 1, kernel_size=3, padding=1),
        )
        # Zero-init final conv -> step 0 starts at exact uniform arc-length spacing
        nn.init.zeros_(self.warp_net[-1].weight)
        nn.init.zeros_(self.warp_net[-1].bias)
        self.register_buffer("u_targets", torch.linspace(0.0, 1.0, n_points, dtype=torch.float32))

    # Forwarded attributes/buffers for 100% DiT v2 HR compatibility
    @property
    def n_points(self) -> int:
        return self.vae.n_points

    @property
    def k_xy(self) -> int:
        return self.vae.k_xy

    @property
    def k_r(self) -> int:
        return self.vae.k_r

    @property
    def latent_dim(self) -> int:
        return self.vae.latent_dim

    @property
    def dct_xy(self) -> torch.Tensor:
        return self.vae.dct_xy

    @property
    def z_mean(self) -> torch.Tensor:
        return self.vae.z_mean

    @property
    def z_std(self) -> torch.Tensor:
        return self.vae.z_std

    def set_latent_stats(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        with torch.no_grad():
            self.vae.z_mean.copy_(mean.to(device=self.vae.z_mean.device, dtype=self.vae.z_mean.dtype))
            self.vae.z_std.copy_(std.to(device=self.vae.z_std.device, dtype=self.vae.z_std.dtype))

    def predict_sampling_positions(self, pts_dense: torch.Tensor) -> torch.Tensor:
        """Predict strictly monotone learned sample positions s_learned (B, n_points) in [0, 1]."""
        B, M, _ = pts_dense.shape
        xy = pts_dense[..., :2]
        r_norm = (pts_dense[..., 2:3] - self.vae.r_center) / self.vae.r_scale
        d1 = torch.zeros_like(xy)
        d1[:, 1:] = (xy[:, 1:] - xy[:, :-1]) * (M - 1)
        d1[:, 0] = d1[:, 1]
        d2 = torch.zeros_like(xy)
        d2[:, 1:-1] = (xy[:, 2:] - 2.0 * xy[:, 1:-1] + xy[:, :-2]) * (M - 1)
        dr = torch.zeros_like(r_norm)
        dr[:, 1:] = (r_norm[:, 1:] - r_norm[:, :-1]) * (M - 1)

        feat = torch.cat([xy, r_norm, d1, d2, dr], dim=-1).transpose(1, 2)  # (B, 8, M)
        log_rho = self.warp_net(feat).squeeze(1).clamp(-4.0, 4.0)           # (B, M)
        rho = F.softplus(log_rho[:, :-1] + 0.5413) + 0.08
        cdf = torch.zeros((B, M), device=pts_dense.device, dtype=torch.float32)
        cdf[:, 1:] = torch.cumsum(rho.float(), dim=-1)
        cdf = cdf / cdf[:, -1:].clamp_min(1e-6)

        u = self.u_targets.to(device=pts_dense.device, dtype=torch.float32)[None, :].expand(B, -1)
        idx1 = torch.searchsorted(cdf.contiguous(), u.contiguous(), right=False).clamp(1, M - 1)
        idx0 = idx1 - 1
        c0 = torch.gather(cdf, 1, idx0)
        c1 = torch.gather(cdf, 1, idx1)
        frac = ((u - c0) / (c1 - c0).clamp_min(1e-6)).clamp(0.0, 1.0)
        s_learned = (idx0.float() + frac) / float(M - 1)
        s_learned[:, 0] = 0.0
        s_learned[:, -1] = 1.0
        return s_learned

    def sample_curve(self, pts_dense: torch.Tensor, s_learned: torch.Tensor) -> torch.Tensor:
        """Differentiably sample (B, M, 3) dense stroke at s_learned (B, N) in [0, 1]."""
        inp = pts_dense.transpose(1, 2).unsqueeze(2)  # (B, 3, 1, M)
        gx = 2.0 * s_learned - 1.0
        gy = torch.zeros_like(gx)
        grid = torch.stack([gx, gy], dim=-1).unsqueeze(1)  # (B, 1, N, 2)
        out = F.grid_sample(inp, grid, mode="bilinear", padding_mode="border", align_corners=True)
        return out.squeeze(2).transpose(1, 2)

    def encode_dense(
        self,
        pts_dense: torch.Tensor,
        closed: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        s_learned = self.predict_sampling_positions(pts_dense)
        pts_sampled = self.sample_curve(pts_dense, s_learned)
        mu, logvar = self.vae.encode(pts_sampled, closed)
        return mu, logvar, s_learned, pts_sampled

    def encode_dense_scaled(
        self,
        pts_dense: torch.Tensor,
        closed: torch.Tensor | None = None,
    ) -> torch.Tensor:
        mu, _, _, _ = self.encode_dense(pts_dense, closed)
        return (mu - self.vae.z_mean) / self.vae.z_std.clamp_min(1e-4)

    def encode_scaled(
        self,
        points: torch.Tensor,
        closed: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode either dense strokes (M != n_points -> runs warp_net) or pre-sampled n_points strokes."""
        if points.shape[1] != self.vae.n_points:
            return self.encode_dense_scaled(points, closed)
        return self.vae.encode_scaled(points, closed)

    def decode(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.vae.decode(z)

    def decode_scaled(self, z_scaled: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.vae.decode_scaled(z_scaled)

    def forward(
        self,
        points: torch.Tensor,
        closed: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> dict[str, torch.Tensor]:
        if points.shape[1] != self.vae.n_points:
            s_learned = self.predict_sampling_positions(points)
            pts_sampled = self.sample_curve(points, s_learned)
        else:
            s_learned = self.u_targets.to(device=points.device)[None, :].expand(points.shape[0], -1)
            pts_sampled = points
        out = self.vae(pts_sampled, closed, deterministic=deterministic)
        out["s_learned"] = s_learned
        out["pts_sampled"] = pts_sampled
        return out


def point_to_polyline_loss(
    out: dict[str, torch.Tensor],
    gt_dense: torch.Tensor,
    gt_closed: torch.Tensor | None = None,
    kl_weight: float = 1e-5,
    r_scale: float = 0.012,
) -> dict[str, torch.Tensor]:
    """Reparameterization-invariant bidirectional point-to-polyline-segment + Hausdorff max + matched width loss."""
    pred_pts = out["points"]
    a = pred_pts[:, :-1, :2]
    b = pred_pts[:, 1:, :2]
    ra = pred_pts[:, :-1, 2]
    rb = pred_pts[:, 1:, 2]
    ab = b - a
    ab2 = (ab * ab).sum(dim=-1).clamp_min(1e-10)

    q = gt_dense[:, :, :2]
    qr = gt_dense[:, :, 2]
    pa = q[:, :, None, :] - a[:, None, :, :]
    t = ((pa * ab[:, None, :, :]).sum(dim=-1) / ab2[:, None, :]).clamp(0.0, 1.0)
    diff = pa - t[..., None] * ab[:, None, :, :]
    d2 = (diff * diff).sum(dim=-1)
    min_d2, best_seg = d2.min(dim=-1)
    dist_g2p = (min_d2 + 1e-10).sqrt()

    t_best = torch.gather(t, 2, best_seg.unsqueeze(-1)).squeeze(-1)
    ra_best = torch.gather(ra, 1, best_seg)
    rb_best = torch.gather(rb, 1, best_seg)
    r_proj = ra_best + t_best * (rb_best - ra_best)
    loss_r = ((r_proj - qr) / r_scale).abs().mean() + 0.25 * (
        torch.log(r_proj.clamp_min(1e-4)) - torch.log(qr.clamp_min(1e-4))
    ).abs().mean()

    p_xy = pred_pts[:, :, :2]
    dist_p2g = torch.cdist(p_xy, q, p=2.0).amin(dim=-1)
    loss_end = (p_xy[:, [0, -1]] - q[:, [0, -1]]).pow(2).sum(dim=-1).add(1e-10).sqrt().mean()

    mean_g2p = dist_g2p.mean()
    max_g2p = dist_g2p.amax(dim=-1).mean()
    mean_p2g = dist_p2g.mean()

    mu, logvar = out["mu"], out["logvar"]
    loss_kl = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
    loss_closed = (
        F.binary_cross_entropy_with_logits(out["closed_logit"], gt_closed.float())
        if gt_closed is not None
        else torch.tensor(0.0, device=pred_pts.device)
    )

    total = (
        4.0 * mean_g2p
        + 2.5 * max_g2p
        + 2.0 * mean_p2g
        + 2.0 * loss_end
        + 0.40 * loss_r
        + 0.05 * loss_closed
        + kl_weight * loss_kl
    )
    return {
        "loss": total,
        "mean_g2p": mean_g2p,
        "max_g2p": max_g2p,
        "mean_p2g": mean_p2g,
        "loss_end": loss_end,
        "loss_r": loss_r,
        "loss_closed": loss_closed,
        "loss_kl": loss_kl,
    }
