"""Vectorizer v6.2 — Single-Pass Two-Stage Deformable Curve-Query Set Transformer (`DeformableStrokeDETR`).

Upgrades over v6.1 (E37):
1. On-Curve Midpoint-Anchored Scale-Decoupled DCT Codec + Sub-Pixel Corner Residual (`strict fp32`):
   - Parameterizes `anchor_px + delta_center_px` directly at the on-curve midpoint `0.5 * (xy[15] + xy[16])`
     (100% orientation-invariant!) instead of the off-curve centroid `xy.mean()`, eliminating the `138px` reach
     ceiling on large C/U arcs (`LOG_SCALE_MAX = log(2400)`).
   - Final decoder layers add bounded zero-midpoint 32-pt corner residuals (`±2.5px -> ±1.5px`) to eliminate
     DCT Gibbs rounding on sharp (`>=55°`) single-stroke corners.
2. Stage A — `/2` Centerline + Radius + 3-Class Region Head (`paper / solid_beta / screentone`) + Cross-Cell Ridge NMS:
   - Predicts `/2` `region_logit` `(B, 3, H2, W2)` to suppress screentone halftone backgrounds and deep solid-beta
     interiors natively in a single pass.
   - Radius-adaptive cross-cell 2D local-peak NMS eliminates `32k -> 5k` proposal truncation wipeout of `<15px`
     short details AND prevents lateral multi-proposal crowding inside thick (`r >= 2.4px`) strokes.
3. Stage B — Outward Endpoint Extension Probes + 5-Point `/8` Span Context + Anti-Split Existence Calibration:
   - Samples `/1` & `/2` features beyond both endpoints (`-d2, -d1` and `+d1, +d2` along outward tangents) plus
     5-point `[start, q1, mid, q3, end]` `/8` Axial-RoPE context so `200..800px` thick primary contours never
     stop short at their tips.
   - Injects local peak dominance + strong midpoint-anchor tie-breaking (`w_match_anchor=1.15`), calibrated
     `focal_gamma=1.35`, ink-salience weighting for prominent thick/long contours, Hausdorff max-vertex corner
     supervision, and exact curve-tube Noisy-OR clone aggregation (`merge_converged_curve_clusters`).
"""

from __future__ import annotations

import math
from typing import Any

from scipy.optimize import linear_sum_assignment
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from lineart_stroke_detr.dit_v3 import _Axial2DBlock, _ConvResBlockV3, _RoPESDPAAttention, _apply_2d_rope_multiscale
from lineart_stroke_detr.tokenizer import _make_dct_basis


class _FastRoPESDPAAttention(_RoPESDPAAttention):
    """Contiguous-tensor 2D-RoPE SDPA so Memory-Efficient / Flash SDPA kernels always engage."""

    def forward(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        q_coords: torch.Tensor | None = None,
        k_coords: torch.Tensor | None = None,
        key_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, Lq, _ = q.shape
        Lkv = kv.shape[1]
        qh = self.q_proj(q).reshape(B, Lq, self.nhead, self.head_dim).transpose(1, 2)
        kh = self.k_proj(kv).reshape(B, Lkv, self.nhead, self.head_dim).transpose(1, 2)
        vh = self.v_proj(kv).reshape(B, Lkv, self.nhead, self.head_dim).transpose(1, 2).contiguous()

        if q_coords is not None and k_coords is not None and self.rope_heads > 0:
            qh = _apply_2d_rope_multiscale(qh, q_coords, self.freqs_fine, self.freqs_long, self.n_fine, self.n_long)
            kh = _apply_2d_rope_multiscale(kh, k_coords, self.freqs_fine, self.freqs_long, self.n_fine, self.n_long)

        qh = qh.contiguous()
        kh = kh.contiguous()
        attn_mask = key_valid_mask[:, None, None, :].to(dtype=torch.bool) if key_valid_mask is not None else None
        out = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=attn_mask)
        return self.o_proj(out.transpose(1, 2).reshape(B, Lq, self.d_model))


# ---------------------------------------------------------------------------
# 1. On-Curve Midpoint-Anchored Scale-Decoupled Orthonormal DCT Spline Codec
# ---------------------------------------------------------------------------


class ScaleDecoupledDCTCodec(nn.Module):
    """Orthonormal Type-II DCT spline parameterization anchored at the on-curve midpoint (strict `fp32`)."""

    LOG_SCALE_MIN: float = math.log(1.5)
    LOG_SCALE_MAX: float = math.log(2400.0)
    LOG_R_MIN: float = math.log(0.25)
    LOG_R_MAX: float = math.log(24.0)

    def __init__(
        self,
        n_points: int = 32,
        k_xy: int = 28,
        k_r: int = 8,
        midpoint_anchored: bool = True,
    ) -> None:
        super().__init__()
        assert 2 <= k_xy < n_points, f"Expected 2 <= k_xy < {n_points}, got {k_xy}"
        assert 1 <= k_r <= n_points, f"Expected 1 <= k_r <= {n_points}, got {k_r}"
        self.n_points = int(n_points)
        self.k_xy = int(k_xy)
        self.k_r = int(k_r)
        self.midpoint_anchored = bool(midpoint_anchored)

        full_xy = _make_dct_basis(n_points, k_xy + 1)  # (k_xy + 1, N); row 0 is DC, rows 1..k_xy are non-DC
        dct_xy_non_dc = full_xy[1 : k_xy + 1].contiguous()
        dct_r = _make_dct_basis(n_points, k_r).contiguous()
        m0 = n_points // 2 - 1
        m1 = n_points // 2
        dct_mid = (0.5 * (dct_xy_non_dc[:, m0] + dct_xy_non_dc[:, m1])).contiguous()  # (K_xy,) symmetric!

        self.register_buffer("dct_xy", dct_xy_non_dc, persistent=False)  # (K_xy, N)
        self.register_buffer("dct_mid", dct_mid, persistent=False)       # (K_xy,)
        self.register_buffer("dct_r", dct_r, persistent=False)           # (K_r, N)
        self.unit_shape_norm = math.sqrt(float(n_points) / 12.0)

    def normalize_unit_shape(self, unit_shape_dct: torch.Tensor) -> torch.Tensor:
        """Project `unit_shape_dct (..., K_xy, 2)` onto exact Parseval unit-scale sphere `||c||_F = sqrt(N/12)`."""
        sf = unit_shape_dct.float()
        norm = sf.pow(2).sum(dim=(-2, -1), keepdim=True).add(1e-6).sqrt()
        return sf * (self.unit_shape_norm / norm)

    def decode(
        self,
        anchor_px: torch.Tensor,                      # (..., 2) fp32
        delta_center_px: torch.Tensor,                # (..., 2) fp32
        log_scale: torch.Tensor,                      # (...,) or (..., 1) fp32
        unit_shape_dct: torch.Tensor,                 # (..., K_xy, 2) fp32
        log_r_dct: torch.Tensor,                      # (..., K_r) fp32
        corner_res_px: torch.Tensor | None = None,    # (..., N, 2) optional sub-pixel corner residual
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Decode spline parameters into `(xy_px, r_px, pts_px)` in strict `fp32`."""
        anchor_f = anchor_px.float()
        dcenter_f = delta_center_px.float()
        lscale_f = log_scale.float().squeeze(-1) if log_scale.ndim == anchor_px.ndim else log_scale.float()
        shape_f = self.normalize_unit_shape(unit_shape_dct)
        lrdct_f = log_r_dct.float()

        ref_px = anchor_f + dcenter_f  # (..., 2): on-curve midpoint if midpoint_anchored else 2D centroid
        scale_px = torch.exp(lscale_f.clamp(self.LOG_SCALE_MIN, self.LOG_SCALE_MAX))  # (...,)

        basis_xy = self.dct_xy.float()  # (K_xy, N)
        basis_r = self.dct_r.float()    # (K_r, N)

        shape_off = torch.einsum("kn,...kc->...nc", basis_xy, shape_f)  # (..., N, 2)
        if self.midpoint_anchored:
            mid_off = torch.einsum("k,...kc->...c", self.dct_mid.float(), shape_f)  # (..., 2)
            shape_off = shape_off - mid_off.unsqueeze(-2)

        xy_px = ref_px.unsqueeze(-2) + scale_px.unsqueeze(-1).unsqueeze(-1) * shape_off

        if corner_res_px is not None:
            cres = corner_res_px.float()
            m0 = self.n_points // 2 - 1
            m1 = self.n_points // 2
            cres_mid = 0.5 * (cres[..., m0 : m0 + 1, :] + cres[..., m1 : m1 + 1, :])
            xy_px = xy_px + (cres - cres_mid)

        log_r_pts = torch.einsum("kn,...k->...n", basis_r, lrdct_f).clamp(self.LOG_R_MIN, self.LOG_R_MAX)
        r_px = torch.exp(log_r_pts)  # (..., N)
        pts_px = torch.cat([xy_px, r_px.unsqueeze(-1)], dim=-1)
        return xy_px, r_px, pts_px

    def encode(
        self,
        pts_px: torch.Tensor,                   # (..., N, 3) fp32
        anchor_px: torch.Tensor | None = None,  # (..., 2) optional anchor
    ) -> dict[str, torch.Tensor]:
        """Project 32-pt pixel polylines `(..., 32, 3)` onto scale-decoupled orthonormal DCT coefficients."""
        pts_f = pts_px.float()
        xy = pts_f[..., :2]
        r = pts_f[..., 2].clamp(0.25, 24.0)

        mean_px = xy.mean(dim=-2)  # (..., 2) exact DC mean
        m0 = self.n_points // 2 - 1
        m1 = self.n_points // 2
        ref_px = (0.5 * (xy[..., m0, :] + xy[..., m1, :])) if self.midpoint_anchored else mean_px

        anchor_f = ref_px.clone() if anchor_px is None else anchor_px.float()
        delta_center_px = ref_px - anchor_f

        xy_centered = xy - mean_px.unsqueeze(-2)  # (..., N, 2)
        var_xy = (xy_centered * xy_centered).sum(dim=-1).mean(dim=-1)
        scale_px = torch.sqrt(12.0 * var_xy + 1e-8).clamp(1.5, 2400.0)
        log_scale = torch.log(scale_px)

        unit_xy = xy_centered / scale_px.unsqueeze(-1).unsqueeze(-1)
        unit_shape_dct = torch.einsum("kn,...nc->...kc", self.dct_xy.float(), unit_xy)  # (..., K_xy, 2)

        log_r = torch.log(r)
        log_r_dct = torch.einsum("kn,...n->...k", self.dct_r.float(), log_r)            # (..., K_r)

        return {
            "anchor_px": anchor_f,
            "delta_center_px": delta_center_px,
            "log_scale": log_scale,
            "scale_px": scale_px,
            "unit_shape_dct": unit_shape_dct,
            "log_r_dct": log_r_dct,
        }


# ---------------------------------------------------------------------------
# 2. Stage A — Translation-Equivariant Multi-Scale Conv + /8 Axial RoPE + /2 FPN
# ---------------------------------------------------------------------------


class DeformableStageABackbone(nn.Module):
    """Translation-equivariant `/2 -> /4 -> /8` Conv + Axial-2D RoPE + `/2` FPN + Centerline/Radius/Region Head."""

    def __init__(
        self,
        d_model: int = 512,
        fpn_s2_dim: int = 64,
        fpn_s4_dim: int = 128,
        axial_layers: int = 3,
        nhead: int = 8,
        scale_ref: float = 512.0,
        use_region_head: bool = True,
        use_chroma_stem: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.fpn_s2_dim = int(fpn_s2_dim)
        self.scale_ref = float(scale_ref)
        self.use_region_head = bool(use_region_head)
        self.use_chroma_stem = bool(use_chroma_stem)
        self.pad_multiple = 8

        self.stem_s2 = nn.Sequential(
            _ConvResBlockV3(1, 64, stride=2),
            _ConvResBlockV3(64, 64, stride=1),
        )
        if self.use_chroma_stem:
            # Zero-initialized 2-ch opponent-chroma residual stem (`rg = R-G`, `by = B - 0.5*(R+G)`):
            # identically 0.0 on all grayscale images and 0.0 at step-0 warm-start from v6.2!
            self.chroma_s2 = nn.Conv2d(2, 64, kernel_size=3, stride=2, padding=1, bias=False)
            nn.init.zeros_(self.chroma_s2.weight)
        else:
            self.chroma_s2 = None
        self.stem_s4 = nn.Sequential(
            _ConvResBlockV3(64, 128, stride=2),
            _ConvResBlockV3(128, 128, stride=1),
        )
        self.stem_s8 = nn.Sequential(
            _ConvResBlockV3(128, 256, stride=2),
            _ConvResBlockV3(256, d_model, stride=1),
        )

        self.axial_blocks = nn.ModuleList(
            [_Axial2DBlock(dim=d_model, nhead=nhead, mlp_ratio=4.0) for _ in range(axial_layers)]
        )
        self.s8_norm = nn.LayerNorm(d_model, eps=1e-6)

        self.lat_s8 = nn.Conv2d(d_model, fpn_s4_dim, kernel_size=1, bias=False)
        self.lat_s4 = nn.Conv2d(128, fpn_s4_dim, kernel_size=1, bias=False)
        self.fpn_s4 = _ConvResBlockV3(fpn_s4_dim, fpn_s4_dim, stride=1)

        self.up_s2_proj = nn.Conv2d(fpn_s4_dim, fpn_s2_dim, kernel_size=1, bias=False)
        self.lat_s2 = nn.Conv2d(64, fpn_s2_dim, kernel_size=1, bias=False)
        self.fpn_s2 = _ConvResBlockV3(fpn_s2_dim, fpn_s2_dim, stride=1)

        self.dense_trunk = nn.Sequential(
            nn.Conv2d(fpn_s2_dim, fpn_s2_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, fpn_s2_dim),
            nn.SiLU(),
        )
        self.centerline_out = nn.Conv2d(fpn_s2_dim, 1, kernel_size=1)
        self.midpoint_out = nn.Conv2d(fpn_s2_dim, 1, kernel_size=1) if self.use_region_head else None
        self.radius_out = nn.Conv2d(fpn_s2_dim, 1, kernel_size=1)
        nn.init.normal_(self.centerline_out.weight, std=0.01)
        nn.init.constant_(self.centerline_out.bias, -2.94)
        if self.midpoint_out is not None:
            nn.init.normal_(self.midpoint_out.weight, std=0.01)
            nn.init.constant_(self.midpoint_out.bias, -3.40)
        nn.init.normal_(self.radius_out.weight, std=0.01)
        nn.init.constant_(self.radius_out.bias, 0.85)

        if self.use_region_head:
            # 3-class /2 dense region head: 0 = paper/line_bg, 1 = solid_beta_fill, 2 = screentone
            self.region_out = nn.Conv2d(fpn_s2_dim, 3, kernel_size=1)
            nn.init.normal_(self.region_out.weight, std=0.01)
            with torch.no_grad():
                self.region_out.bias.copy_(torch.tensor([1.60, -1.60, -1.60], dtype=torch.float32))
        else:
            self.region_out = None

    def forward(self, img: torch.Tensor) -> dict[str, Any]:
        """Run Stage A on `img (B, 1, H0, W0)` or 3-ch Opponent-Ink `(B, 3, H0, W0)`."""
        B, C_in, H0, W0 = img.shape
        device = img.device

        pad_h = (self.pad_multiple - H0 % self.pad_multiple) % self.pad_multiple
        pad_w = (self.pad_multiple - W0 % self.pad_multiple) % self.pad_multiple
        img_pad = F.pad(img, (0, pad_w, 0, pad_h), value=0.0) if (pad_h > 0 or pad_w > 0) else img
        H_pad, W_pad = img_pad.shape[-2], img_pad.shape[-1]

        img_lum_pad = img_pad[:, 0:1]
        x_in = img_lum_pad * 2.0 - 1.0
        c2 = self.stem_s2(x_in)
        if self.chroma_s2 is not None and C_in >= 3:
            c2 = c2 + self.chroma_s2(img_pad[:, 1:3])
        c4 = self.stem_s4(c2)
        c8 = self.stem_s8(c4)

        H8, W8 = c8.shape[-2], c8.shape[-1]
        cx_hw = 0.5 * float(W0) - 0.5
        cy_hw = 0.5 * float(H0) - 0.5
        xs8_px = torch.arange(W8, device=device, dtype=torch.float32) * 8.0 + 3.5
        ys8_px = torch.arange(H8, device=device, dtype=torch.float32) * 8.0 + 3.5
        row_pos = (xs8_px - cx_hw) / self.scale_ref
        col_pos = (ys8_px - cy_hw) / self.scale_ref

        x8 = c8.permute(0, 2, 3, 1).contiguous()
        do_ax_ckpt = bool(self.training and torch.is_grad_enabled() and (B * H_pad * W_pad >= 768 * 768))
        for blk in self.axial_blocks:
            if do_ax_ckpt:
                x8 = checkpoint(blk, x8, row_pos, col_pos, use_reentrant=False)
            else:
                x8 = blk(x8, row_pos=row_pos, col_pos=col_pos)
        x8_norm = self.s8_norm(x8)
        tokens_s8 = x8_norm.reshape(B, H8 * W8, self.d_model)
        f8_2d = x8_norm.permute(0, 3, 1, 2).contiguous()

        yy8, xx8 = torch.meshgrid(col_pos, row_pos, indexing="ij")
        coords_s8 = torch.stack([xx8, yy8], dim=-1).reshape(1, H8 * W8, 2).expand(B, -1, -1).contiguous()

        p4 = self.fpn_s4(
            self.lat_s4(c4) + F.interpolate(self.lat_s8(f8_2d), size=c4.shape[-2:], mode="bilinear", align_corners=False)
        )
        p2 = self.fpn_s2(
            self.lat_s2(c2) + F.interpolate(self.up_s2_proj(p4), size=c2.shape[-2:], mode="bilinear", align_corners=False)
        )

        with torch.amp.autocast("cuda", enabled=False):
            trunk_f32 = self.dense_trunk(p2).float()
            trunk_nhwc = trunk_f32.permute(0, 2, 3, 1)
            centerline_logit = F.linear(
                trunk_nhwc,
                self.centerline_out.weight.float().squeeze(-1).squeeze(-1),
                self.centerline_out.bias.float(),
            ).permute(0, 3, 1, 2).contiguous()
            raw_rad = F.linear(
                trunk_nhwc,
                self.radius_out.weight.float().squeeze(-1).squeeze(-1),
                self.radius_out.bias.float(),
            ).permute(0, 3, 1, 2)
            radius_s2_px = (F.softplus(raw_rad) + 0.25).contiguous()

            if self.midpoint_out is not None:
                midpoint_logit = F.linear(
                    trunk_nhwc,
                    self.midpoint_out.weight.float().squeeze(-1).squeeze(-1),
                    self.midpoint_out.bias.float(),
                ).permute(0, 3, 1, 2).contiguous()
            else:
                midpoint_logit = None

            if self.region_out is not None:
                region_logit = F.linear(
                    trunk_nhwc,
                    self.region_out.weight.float().squeeze(-1).squeeze(-1),
                    self.region_out.bias.float(),
                ).permute(0, 3, 1, 2).contiguous()
            else:
                region_logit = None

        img_s2 = F.avg_pool2d(img_lum_pad.float(), kernel_size=2, stride=2)
        return {
            "feat_s2": p2,
            "f8_2d": f8_2d,                         # (B, D, H8, W8) for 5-pt curve-span global context
            "img_pad": img_lum_pad.float(),
            "img_s2": img_s2,
            "centerline_logit": centerline_logit,
            "midpoint_logit": midpoint_logit,
            "radius_s2_px": radius_s2_px,
            "region_logit": region_logit,           # (B, 3, H2, W2) fp32 or None
            "tokens_s8": tokens_s8,
            "coords_s8": coords_s8,
            "orig_hw": (H0, W0),
            "pad_hw": (H_pad, W_pad),
        }


# ---------------------------------------------------------------------------
# 3. Cross-Cell Radius-Adaptive Ridge-NMS Proposal Selection (v6.2)
# ---------------------------------------------------------------------------


@torch.no_grad()
def select_sparse_peak_proposals(
    img_s2: torch.Tensor,                      # (B, 1, H2, W2) fp32
    centerline_logit: torch.Tensor,            # (B, 1, H2, W2) fp32
    orig_hw: tuple[int, int],
    m_cell: int = 4,
    max_queries: int = 1536,
    ink_thresh: float = 0.04,
    score_thresh: float = 0.06,
    midpoint_logit: torch.Tensor | None = None,  # (B, 1, H2, W2) fp32
    radius_s2_px: torch.Tensor | None = None,    # (B, 1, H2, W2) fp32
    region_logit: torch.Tensor | None = None,    # (B, 3, H2, W2) fp32
    ink_fallback_weight: float = 0.06,
    cross_cell_nms: bool = True,
    return_slot_ids: bool = False,
):
    """Select clean cross-cell 2D ridge-NMS `/2` proposals without short-detail truncation or thick-tube crowding.

    Returns:
      - `anchor_px`: `(B, S, 2)` float32 pixel coordinates `(ax_px, ay_px)`
      - `anchor_ij2`: `(B, S, 2)` int64 `/2` map indices `(iy2, ix2)`
      - `anchor_score`: `(B, S)` float32 centerline/proposal score
      - `anchor_dom`: `(B, S)` float32 local peak dominance (`score - local_surround`)
      - `query_valid_mask`: `(B, S)` bool mask
    """
    B, _, H2, W2 = img_s2.shape
    H0, W0 = int(orig_hw[0]), int(orig_hw[1])
    device = img_s2.device

    valid_h2 = (H0 + 1) // 2
    valid_w2 = (W0 + 1) // 2
    valid_2d = torch.zeros((1, 1, H2, W2), device=device, dtype=torch.float32)
    valid_2d[:, :, :valid_h2, :valid_w2] = 1.0

    img_clean = img_s2.float() * valid_2d
    deep_fill_s2 = -F.max_pool2d(-img_clean, kernel_size=11, stride=1, padding=5)
    ink_activity = img_clean * (1.0 - (deep_fill_s2 - 0.50).clamp_min(0.0) * 2.0).clamp(0.0, 1.0)

    if region_logit is not None:
        reg_p = F.softmax(region_logit.detach().float(), dim=1)
        beta_p = reg_p[:, 1:2]
        tone_p = reg_p[:, 2:3]
        # Only suppress DEEP solid-beta interior (>3px from boundary) + screentone dots
        beta_inner = -F.max_pool2d(-beta_p, kernel_size=5, stride=1, padding=2)
        region_gate = (1.0 - 0.92 * tone_p) * (1.0 - (beta_inner - 0.45).clamp_min(0.0) * 1.85).clamp(0.0, 1.0)
        ink_activity = ink_activity * region_gate

    cl_prob = torch.sigmoid(centerline_logit.detach().float()) * valid_2d
    # Also softly gate cl_prob only inside high-confidence screentone background when cl_prob is weak
    if region_logit is not None:
        cl_eff = cl_prob * (1.0 - 0.65 * (tone_p > 0.70).float() * (cl_prob < 0.35).float())
    else:
        cl_eff = cl_prob

    if midpoint_logit is not None:
        mid_prob = torch.sigmoid(midpoint_logit.detach().float()) * valid_2d
        if region_logit is not None:
            mid_prob = mid_prob * (1.0 - 0.70 * (tone_p > 0.70).float() * (mid_prob < 0.35).float())
    else:
        mid_prob = cl_eff

    fb_w = float(max(ink_fallback_weight, 0.02))
    score_s2 = torch.maximum(torch.maximum(mid_prob, 0.62 * cl_eff), fb_w * ink_activity) * valid_2d

    if not cross_cell_nms:
        # Legacy v6.1 path kept for exact backward compatibility when loading v6.1 configs
        k1d = torch.tensor([0.25, 0.5, 0.25], device=device, dtype=torch.float32)
        k2d = (k1d[:, None] * k1d[None, :])[None, None, :, :]
        score_smooth = F.conv2d(score_s2, k2d, padding=1) * valid_2d
        dom_map = (score_s2 - F.avg_pool2d(score_s2, kernel_size=5, stride=1, padding=2)).clamp(0.0, 1.0)
        local_max_3x3 = (score_smooth >= F.max_pool2d(score_smooth, kernel_size=3, stride=1, padding=1) - 1e-6).float()
        rank_map = (score_s2 + 0.35 * score_smooth * local_max_3x3) * valid_2d
        keep_2d = (score_s2 > ink_thresh) & (local_max_3x3 > 0.5)
    else:
        # Sharp center-preserving tie-break kernel (0.70 center!) so isolated 1px fine eyelashes lose ZERO rank
        k1d = torch.tensor([0.15, 0.70, 0.15], device=device, dtype=torch.float32)
        k2d = (k1d[:, None] * k1d[None, :])[None, None, :, :]
        score_sm = F.conv2d(score_s2, k2d, padding=1) * valid_2d

        # Deterministic micro tie-breaker prevents flat 2px plateaus from firing both adjacent pixels
        yy2 = torch.arange(H2, device=device, dtype=torch.float32)[:, None]
        xx2 = torch.arange(W2, device=device, dtype=torch.float32)[None, :]
        tie_eps = 1e-5 * (((yy2 * 0.618034 + xx2 * 0.381966) % 1.0)[None, None, :, :])
        score_tie = (0.75 * score_s2 + 0.25 * score_sm + tie_eps) * valid_2d

        # 1) Strict cross-cell 3x3 /2 local peak (enforces >= 2.8px..4px spacing everywhere, including cell borders!)
        is_peak_3 = score_tie >= F.max_pool2d(score_tie, kernel_size=3, stride=1, padding=1)

        # 2) Radius-adaptive lateral/longitudinal NMS ONLY on thick strokes (never suppresses adjacent thin eyelashes!)
        if radius_s2_px is not None:
            rad_d = radius_s2_px.detach().float() * valid_2d
            thick_field = score_tie * (rad_d >= 2.0).float()
            is_peak_5 = thick_field >= F.max_pool2d(thick_field, kernel_size=5, stride=1, padding=2)
            vthick_field = score_tie * (rad_d >= 4.0).float()
            is_peak_7 = vthick_field >= F.max_pool2d(vthick_field, kernel_size=7, stride=1, padding=3)
            rad_ok = torch.where(rad_d >= 4.4, is_peak_7, torch.where(rad_d >= 2.4, is_peak_5, is_peak_3))
        else:
            rad_ok = is_peak_3

        has_signal = (
            (mid_prob > score_thresh)
            | (cl_eff > score_thresh)
            | ((ink_activity > ink_thresh) & (score_s2 > min(score_thresh, fb_w * 0.5)))
        )
        keep_2d = is_peak_3 & rad_ok & has_signal & (valid_2d > 0.5)

        dom_map = (score_s2 - F.avg_pool2d(score_s2, kernel_size=5, stride=1, padding=2)).clamp(0.0, 1.0)
        rank_map = mid_prob + 0.38 * cl_eff + 0.15 * dom_map

    # Detect multi-branch X-crossings / star-hubs via hollow /2 annulus (r_s2 in [2.8, 5.2] => 6..10px radius)
    ann_cl_map: torch.Tensor | None = None
    rad_s2_map: torch.Tensor | None = None
    if return_slot_ids and cross_cell_nms:
        offs = torch.arange(-5, 6, device=device, dtype=torch.float32)
        rr = torch.sqrt(offs[:, None] ** 2 + offs[None, :] ** 2)
        ann_k = ((rr >= 2.8) & (rr <= 5.2)).float()[None, None, :, :]
        cl_bin = ((cl_eff > 0.26) | (img_clean > 0.35)).float() * valid_2d
        ann_cl_map = F.conv2d(cl_bin, ann_k, padding=5) * valid_2d
        rad_s2_map = (radius_s2_px.detach().float() * 0.5).clamp(0.5, 12.0) if radius_s2_px is not None else None

    per_b_ij2: list[torch.Tensor] = []
    per_b_sc: list[torch.Tensor] = []
    per_b_dom: list[torch.Tensor] = []
    per_b_slot: list[torch.Tensor] = []

    twin_budget = min(96, max(24, max_queries // 14)) if (return_slot_ids and cross_cell_nms) else 0
    prim_cap = max(32, max_queries - twin_budget)

    for b in range(B):
        iy2, ix2 = torch.nonzero(keep_2d[b, 0], as_tuple=True)
        if iy2.numel() == 0:
            # Fallback if completely blank or step-0 extreme negative init: pick top few ink pixels
            iy_fb, ix_fb = torch.nonzero((img_clean[b, 0] > ink_thresh), as_tuple=True)
            if iy_fb.numel() == 0:
                per_b_ij2.append(torch.zeros((0, 2), device=device, dtype=torch.long))
                per_b_sc.append(torch.zeros((0,), device=device, dtype=torch.float32))
                per_b_dom.append(torch.zeros((0,), device=device, dtype=torch.float32))
                per_b_slot.append(torch.zeros((0,), device=device, dtype=torch.long))
                continue
            step_fb = max(1, iy_fb.numel() // min(max_queries, 512))
            iy2 = iy_fb[::step_fb]
            ix2 = ix_fb[::step_fb]

        raw_k = score_s2[b, 0, iy2, ix2]
        dom_k = dom_map[b, 0, iy2, ix2]
        rank_k = rank_map[b, 0, iy2, ix2]

        cap_b = prim_cap if (twin_budget > 0 and iy2.numel() > prim_cap) else max_queries
        if iy2.numel() > cap_b:
            _, top_idx = torch.topk(rank_k, k=cap_b, largest=True, sorted=True)
            iy2 = iy2[top_idx]
            ix2 = ix2[top_idx]
            raw_k = raw_k[top_idx]
            dom_k = dom_k[top_idx]

        slot_k = torch.zeros((iy2.numel(),), device=device, dtype=torch.long)

        # Spawn co-located twin slots (slot=1: +60 deg, slot=2: +120 deg) ONLY on multi-branch crossing peaks!
        if twin_budget > 0 and ann_cl_map is not None and iy2.numel() > 0:
            ann_v = ann_cl_map[b, 0, iy2, ix2]
            mid_v = mid_prob[b, 0, iy2, ix2]
            cl_v = cl_eff[b, 0, iy2, ix2]
            rs2_v = rad_s2_map[b, 0, iy2, ix2] if rad_s2_map is not None else torch.ones_like(ann_v)
            single_exp = 6.2 * torch.clamp(0.62 * rs2_v, min=1.0, max=4.2)
            excess = ann_v - single_exp
            is_cross = ((mid_v >= 0.08) | (cl_v >= 0.45)) & (excess >= 3.4)
            if bool(is_cross.any()):
                c_idx = torch.nonzero(is_cross, as_tuple=True)[0]
                c_score = mid_v[c_idx] + 0.06 * excess[c_idx]
                rem_slots = max(0, max_queries - iy2.numel())
                if c_idx.numel() > min(twin_budget, rem_slots):
                    _, tk = torch.topk(c_score, k=min(twin_budget, rem_slots), largest=True, sorted=True)
                    c_idx = c_idx[tk]
                if c_idx.numel() > 0:
                    iy_tw1, ix_tw1 = iy2[c_idx], ix2[c_idx]
                    sc_tw1, dm_tw1 = raw_k[c_idx], dom_k[c_idx]
                    sl_tw1 = torch.ones_like(c_idx)

                    # 3rd co-located slot (+120 deg) for >=3-line star hubs (e.g. hs_grid5x5 center / Asanoha hub!)
                    rem_after_1 = max(0, max_queries - iy2.numel() - c_idx.numel())
                    is_hub = excess[c_idx] >= 8.5
                    if rem_after_1 > 0 and bool(is_hub.any()):
                        h_idx = c_idx[is_hub][: min(rem_after_1, 24)]
                        iy2 = torch.cat([iy2, iy_tw1, iy2[h_idx]], dim=0)
                        ix2 = torch.cat([ix2, ix_tw1, ix2[h_idx]], dim=0)
                        raw_k = torch.cat([raw_k, sc_tw1, raw_k[h_idx]], dim=0)
                        dom_k = torch.cat([dom_k, dm_tw1, dom_k[h_idx]], dim=0)
                        slot_k = torch.cat([slot_k, sl_tw1, torch.full_like(h_idx, 2)], dim=0)
                    else:
                        iy2 = torch.cat([iy2, iy_tw1], dim=0)
                        ix2 = torch.cat([ix2, ix_tw1], dim=0)
                        raw_k = torch.cat([raw_k, sc_tw1], dim=0)
                        dom_k = torch.cat([dom_k, dm_tw1], dim=0)
                        slot_k = torch.cat([slot_k, sl_tw1], dim=0)

        per_b_ij2.append(torch.stack([iy2, ix2], dim=-1))
        per_b_sc.append(raw_k)
        per_b_dom.append(dom_k)
        per_b_slot.append(slot_k)

    S = max(max((t.shape[0] for t in per_b_ij2), default=0), 1)
    anchor_ij2 = torch.zeros((B, S, 2), device=device, dtype=torch.long)
    anchor_sc = torch.zeros((B, S), device=device, dtype=torch.float32)
    anchor_dom = torch.zeros((B, S), device=device, dtype=torch.float32)
    slot_ids = torch.zeros((B, S), device=device, dtype=torch.long)
    valid_mask = torch.zeros((B, S), device=device, dtype=torch.bool)

    for b in range(B):
        nb = per_b_ij2[b].shape[0]
        if nb > 0:
            anchor_ij2[b, :nb] = per_b_ij2[b]
            anchor_sc[b, :nb] = per_b_sc[b]
            anchor_dom[b, :nb] = per_b_dom[b]
            slot_ids[b, :nb] = per_b_slot[b]
            valid_mask[b, :nb] = True

    ax_px = anchor_ij2[:, :, 1].float() * 2.0 + 0.5
    ay_px = anchor_ij2[:, :, 0].float() * 2.0 + 0.5
    anchor_px = torch.stack([ax_px, ay_px], dim=-1)
    if return_slot_ids:
        return anchor_px, anchor_ij2, anchor_sc, anchor_dom, valid_mask, slot_ids
    return anchor_px, anchor_ij2, anchor_sc, anchor_dom, valid_mask


# ---------------------------------------------------------------------------
# 4. Stage B — 6-Layer Iterative Deformable Curve Decoder (v6.2)
# ---------------------------------------------------------------------------


class _SwiGLUFFN(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int) -> None:
        super().__init__()
        self.w12 = nn.Linear(d_model, hidden_dim * 2)
        self.w3 = nn.Linear(hidden_dim, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(x1) * x2)


class DeformableCurveDecoderLayer(nn.Module):
    """Iterative curve refinement layer with outward endpoint probes, 5-pt `/8` span context & corner polish."""

    def __init__(
        self,
        d_model: int = 512,
        nhead: int = 8,
        samp_ch: int = 69,
        conv1d_dim: int = 192,
        ffn_hidden: int = 2048,
        n_points: int = 32,
        k_xy: int = 28,
        k_r: int = 8,
        flank_mult: float = 1.15,
        inner_flank_mult: float = 0.55,
        center_step_px: float = 48.0,
        lscale_step: float = 1.5,
        shape_step: float = 1.5,
        lr_step: float = 1.0,
        corner_step_px: float = 0.0,
        use_endpoint_probes: bool = True,
        scale_ref: float = 512.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_points = int(n_points)
        self.k_xy = int(k_xy)
        self.k_r = int(k_r)
        self.flank_mult = float(flank_mult)
        self.inner_flank_mult = float(inner_flank_mult)
        self.center_step_px = float(center_step_px)
        self.lscale_step = float(lscale_step)
        self.shape_step = float(shape_step)
        self.lr_step = float(lr_step)
        self.corner_step_px = float(corner_step_px)
        self.use_endpoint_probes = bool(use_endpoint_probes)
        self.scale_ref = float(scale_ref)

        # 1. Full 32-pt Curve + Normal-Flanking (/2 features x3 offsets + /1 crisp image x5 offsets) Strip Encoder
        in_strip_ch = samp_ch * 3 + 5
        self.strip_pos_emb = nn.Parameter(torch.randn(1, conv1d_dim, self.n_points) * 0.02)
        self.strip_conv1 = nn.Sequential(
            nn.Conv1d(in_strip_ch, conv1d_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, conv1d_dim),
            nn.SiLU(),
        )
        self.strip_conv2 = nn.Sequential(
            nn.Conv1d(conv1d_dim, conv1d_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, conv1d_dim),
            nn.SiLU(),
        )
        self.strip_conv3 = nn.Sequential(
            nn.Conv1d(conv1d_dim, conv1d_dim, kernel_size=3, padding=2, dilation=2, bias=False),
            nn.GroupNorm(8, conv1d_dim),
            nn.SiLU(),
        )
        self.strip_proj = nn.Sequential(
            nn.Linear(conv1d_dim * 4, d_model),
            nn.LayerNorm(d_model, eps=1e-6),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

        # 1b. Outward Tangent Endpoint Extension Probes (-d2, -d1 past t=0; +d1, +d2 past t=1) + 5-pt /8 Span Context
        if self.use_endpoint_probes:
            ext_in_dim = (samp_ch + 1) * 4
            self.ext_probe_proj = nn.Sequential(
                nn.Linear(ext_in_dim, d_model // 2),
                nn.LayerNorm(d_model // 2, eps=1e-6),
                nn.SiLU(),
                nn.Linear(d_model // 2, d_model),
            )
            nn.init.zeros_(self.ext_probe_proj[-1].weight)
            nn.init.zeros_(self.ext_probe_proj[-1].bias)

            self.span_s8_proj = nn.Sequential(
                nn.LayerNorm(d_model * 3, eps=1e-6),
                nn.Linear(d_model * 3, d_model),
            )
            nn.init.zeros_(self.span_s8_proj[-1].weight)
            nn.init.zeros_(self.span_s8_proj[-1].bias)
            geom_in_dim = 13  # 11 geometric + anchor_sc + anchor_dom
        else:
            self.ext_probe_proj = None
            self.span_s8_proj = None
            geom_in_dim = 11

        # 2. Current geometric + anchor-dominance state injection (breaks symmetric query ties!)
        self.geom_mlp = nn.Sequential(
            nn.Linear(geom_in_dim, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, d_model),
        )

        # 3. Dynamic Midpoint 2D-RoPE Query Self-Attention
        self.norm_sa = nn.LayerNorm(d_model, eps=1e-6)
        self.self_attn = _FastRoPESDPAAttention(d_model=d_model, nhead=nhead, rope_heads=nhead - 2)

        # 4. 2D-RoPE Cross-Attention to /8 global tokens + SwiGLU FFN
        self.norm_ca = nn.LayerNorm(d_model, eps=1e-6)
        self.cross_attn = _FastRoPESDPAAttention(d_model=d_model, nhead=nhead, rope_heads=nhead - 2)

        self.norm_ffn = nn.LayerNorm(d_model, eps=1e-6)
        self.ffn = _SwiGLUFFN(d_model=d_model, hidden_dim=ffn_hidden)

        # 5. Strict fp32 Residual Spline Update + Existence Logit Head (+ optional Corner Polish Head)
        self.out_dim = 2 + 1 + (2 * k_xy) + k_r + 1
        self.head_norm = nn.LayerNorm(d_model, eps=1e-6)
        self.head_mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, self.out_dim),
        )
        nn.init.normal_(self.head_mlp[-1].weight, std=0.01)
        nn.init.zeros_(self.head_mlp[-1].bias)
        with torch.no_grad():
            self.head_mlp[-1].bias[-1] = -1.50

        if self.corner_step_px > 0.0:
            self.corner_head = nn.Linear(d_model, self.n_points * 2)
            nn.init.zeros_(self.corner_head.weight)
            nn.init.zeros_(self.corner_head.bias)
        else:
            self.corner_head = None

    @staticmethod
    def _px_to_s2_grid(xy_px: torch.Tensor, H2: int, W2: int) -> torch.Tensor:
        gx = (xy_px[..., 0] + 0.5) / float(W2) - 1.0
        gy = (xy_px[..., 1] + 0.5) / float(H2) - 1.0
        return torch.stack([gx, gy], dim=-1).clamp(-1.25, 1.25)

    @staticmethod
    def _px_to_s1_grid(xy_px: torch.Tensor, H1: int, W1: int) -> torch.Tensor:
        gx = (2.0 * xy_px[..., 0] + 1.0) / float(W1) - 1.0
        gy = (2.0 * xy_px[..., 1] + 1.0) / float(H1) - 1.0
        return torch.stack([gx, gy], dim=-1).clamp(-1.25, 1.25)

    @staticmethod
    def _px_to_s8_grid(xy_px: torch.Tensor, H8: int, W8: int) -> torch.Tensor:
        gx = (xy_px[..., 0] + 0.5) / (4.0 * float(W8)) - 1.0
        gy = (xy_px[..., 1] + 0.5) / (4.0 * float(H8)) - 1.0
        return torch.stack([gx, gy], dim=-1).clamp(-1.25, 1.25)

    def forward(
        self,
        h: torch.Tensor,                  # (B, S, D)
        anchor_px: torch.Tensor,          # (B, S, 2) fp32
        anchor_prior: torch.Tensor,       # (B, S, 2) fp32 [anchor_sc, anchor_dom]
        delta_center_px: torch.Tensor,    # (B, S, 2) fp32
        log_scale: torch.Tensor,          # (B, S) fp32
        unit_shape_dct: torch.Tensor,     # (B, S, K_xy, 2) fp32
        log_r_dct: torch.Tensor,          # (B, S, K_r) fp32
        corner_res_px: torch.Tensor,      # (B, S, N, 2) fp32
        exist_logit: torch.Tensor,        # (B, S) fp32
        codec: ScaleDecoupledDCTCodec,
        samp_map_s2: torch.Tensor,        # (B, C_samp, H2, W2)
        img_pad_s1: torch.Tensor,         # (B, 1, H_pad, W_pad)
        f8_2d: torch.Tensor,              # (B, D, H8, W8)
        tokens_s8: torch.Tensor,          # (B, L8, D)
        coords_s8: torch.Tensor,          # (B, L8, 2) fp32
        query_valid_mask: torch.Tensor,   # (B, S) bool
        orig_hw: tuple[int, int],
    ) -> dict[str, torch.Tensor]:
        B, S, D = h.shape
        H0, W0 = int(orig_hw[0]), int(orig_hw[1])
        H2, W2 = samp_map_s2.shape[-2], samp_map_s2.shape[-1]
        H1, W1 = img_pad_s1.shape[-2], img_pad_s1.shape[-1]
        H8, W8 = f8_2d.shape[-2], f8_2d.shape[-1]

        ref_dcenter = delta_center_px.detach()
        ref_lscale = log_scale.detach()
        ref_shape = unit_shape_dct.detach()
        ref_lr = log_r_dct.detach()
        ref_corner = corner_res_px.detach()
        ref_exist = exist_logit.detach()

        with torch.amp.autocast("cuda", enabled=False):
            xy_px, r_px, _ = codec.decode(
                anchor_px,
                ref_dcenter,
                ref_lscale,
                ref_shape,
                ref_lr,
                corner_res_px=ref_corner if self.corner_step_px > 0.0 else None,
            )
            N = xy_px.shape[2]

            tang = torch.zeros_like(xy_px)
            tang[:, :, 1:-1] = xy_px[:, :, 2:] - xy_px[:, :, :-2]
            tang[:, :, 0] = xy_px[:, :, 1] - xy_px[:, :, 0]
            tang[:, :, -1] = xy_px[:, :, -1] - xy_px[:, :, -2]
            tn = tang.norm(dim=-1, keepdim=True)
            u_tan = torch.where(tn > 1e-4, tang / tn.clamp_min(1e-4), torch.tensor([1.0, 0.0], device=h.device))
            u_nrm = torch.stack([-u_tan[..., 1], u_tan[..., 0]], dim=-1)

            off_out = (self.flank_mult * r_px).unsqueeze(-1) * u_nrm
            off_in = (self.inner_flank_mult * r_px).unsqueeze(-1) * u_nrm
            pts_c = xy_px
            pts_op = xy_px + off_out
            pts_om = xy_px - off_out
            pts_ip = xy_px + off_in
            pts_im = xy_px - off_in

            pts_s2 = torch.cat([pts_c, pts_op, pts_om], dim=2)
            pts_s1 = torch.cat([pts_c, pts_ip, pts_im, pts_op, pts_om], dim=2)
            grid_s2 = self._px_to_s2_grid(pts_s2, H2, W2)
            grid_s1 = self._px_to_s1_grid(pts_s1, H1, W1)

            scale_px = torch.exp(ref_lscale.clamp(codec.LOG_SCALE_MIN, codec.LOG_SCALE_MAX))

            if self.use_endpoint_probes:
                # Outward endpoint probes (-d2, -d1 before xy[0]; +d1, +d2 past xy[-1]) prevent long-stroke truncation!
                step_near = (0.045 * scale_px).clamp(2.5, 18.0).unsqueeze(-1)  # (B, S, 1)
                step_far = (0.140 * scale_px).clamp(7.0, 54.0).unsqueeze(-1)
                t_out0 = -u_tan[:, :, 0, :]
                t_out1 = u_tan[:, :, -1, :]
                ext_pts = torch.stack(
                    [
                        xy_px[:, :, 0, :] + step_far * t_out0,
                        xy_px[:, :, 0, :] + step_near * t_out0,
                        xy_px[:, :, -1, :] + step_near * t_out1,
                        xy_px[:, :, -1, :] + step_far * t_out1,
                    ],
                    dim=2,
                )  # (B, S, 4, 2)
                grid_ext_s2 = self._px_to_s2_grid(ext_pts, H2, W2)
                grid_ext_s1 = self._px_to_s1_grid(ext_pts, H1, W1)

                # 5-pt curve-span coordinates [0, 8, 16, 23, 31] on /8 global Axial-RoPE feature map
                span_pts = torch.stack(
                    [
                        xy_px[:, :, 0, :],
                        xy_px[:, :, 8, :],
                        0.5 * (xy_px[:, :, 15, :] + xy_px[:, :, 16, :]),
                        xy_px[:, :, 23, :],
                        xy_px[:, :, -1, :],
                    ],
                    dim=2,
                )  # (B, S, 5, 2)
                grid_span_s8 = self._px_to_s8_grid(span_pts, H8, W8)
            else:
                grid_ext_s2 = grid_ext_s1 = grid_span_s8 = None

            mid_px = 0.5 * (xy_px[:, :, 15, :] + xy_px[:, :, 16, :])
            chord = xy_px[:, :, -1, :] - xy_px[:, :, 0, :]
            chord_n = chord.norm(dim=-1).clamp_min(1e-3)
            ux, uy = chord[..., 0] / chord_n, chord[..., 1] / chord_n
            cos_2th = ux * ux - uy * uy
            sin_2th = 2.0 * ux * uy
            ep0_rel = (xy_px[:, :, 0, :] - mid_px) / 64.0
            ep1_rel = (xy_px[:, :, -1, :] - mid_px) / 64.0
            mid_drift = (mid_px - anchor_px) / 32.0
            mean_r = r_px.mean(dim=-1).clamp_min(0.25)

            base_geom = [
                mid_drift,
                cos_2th.unsqueeze(-1),
                sin_2th.unsqueeze(-1),
                ep0_rel,
                ep1_rel,
                (torch.log(scale_px) / 5.0).unsqueeze(-1),
                torch.log(mean_r).unsqueeze(-1),
                torch.sigmoid(ref_exist).unsqueeze(-1),
            ]
            if self.use_endpoint_probes:
                base_geom.append(anchor_prior)
            geom_feat = torch.cat(base_geom, dim=-1)

            center_hw = torch.tensor([0.5 * W0 - 0.5, 0.5 * H0 - 0.5], device=h.device, dtype=torch.float32)
            dyn_q_coords = (mid_px - center_hw[None, None, :]) / self.scale_ref

        # 2. Dual-Resolution 32-pt Deformable Sampling & 1D Strip Conv
        sampled_s2 = F.grid_sample(
            samp_map_s2,
            grid_s2.to(dtype=samp_map_s2.dtype),
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )
        sc, sp, sm = sampled_s2.chunk(3, dim=-1)

        sampled_s1 = F.grid_sample(
            img_pad_s1.to(dtype=samp_map_s2.dtype),
            grid_s1.to(dtype=samp_map_s2.dtype),
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )
        i_c, i_ip, i_im, i_op, i_om = sampled_s1.chunk(5, dim=-1)

        strip_in = torch.cat([sc, sp, sm, i_c, i_ip, i_im, i_op, i_om], dim=1).permute(0, 2, 1, 3).reshape(B * S, -1, N)

        st_h = self.strip_conv1(strip_in)
        st_h = st_h + self.strip_pos_emb.to(dtype=st_h.dtype)
        st_h = st_h + self.strip_conv2(st_h)
        st_h = st_h + self.strip_conv3(st_h)

        st_pool = torch.cat(
            [
                st_h.mean(dim=-1),
                st_h.amax(dim=-1),
                st_h[:, :, 0],
                st_h[:, :, -1],
            ],
            dim=-1,
        ).reshape(B, S, -1)

        h_upd = self.strip_proj(st_pool) + self.geom_mlp(geom_feat.to(dtype=h.dtype))

        if self.use_endpoint_probes and self.ext_probe_proj is not None and self.span_s8_proj is not None:
            assert grid_ext_s2 is not None and grid_ext_s1 is not None and grid_span_s8 is not None
            ext_s2 = F.grid_sample(
                samp_map_s2,
                grid_ext_s2.to(dtype=samp_map_s2.dtype),
                mode="bilinear",
                padding_mode="zeros",
                align_corners=False,
            )  # (B, C_samp, S, 4)
            ext_s1 = F.grid_sample(
                img_pad_s1.to(dtype=samp_map_s2.dtype),
                grid_ext_s1.to(dtype=samp_map_s2.dtype),
                mode="bilinear",
                padding_mode="zeros",
                align_corners=False,
            )  # (B, 1, S, 4)
            ext_feat = torch.cat([ext_s2, ext_s1], dim=1).permute(0, 2, 3, 1).reshape(B, S, -1)
            h_upd = h_upd + self.ext_probe_proj(ext_feat.to(dtype=h.dtype))

            span_s8 = F.grid_sample(
                f8_2d.to(dtype=h.dtype),
                grid_span_s8.to(dtype=h.dtype),
                mode="bilinear",
                padding_mode="zeros",
                align_corners=False,
            ).permute(0, 2, 3, 1)  # (B, S, 5, D)
            # Orientation-invariant symmetric pooling: [0.5*(ep0+ep1), 0.5*(q1+q3), mid]
            s8_ends = 0.5 * (span_s8[:, :, 0, :] + span_s8[:, :, 4, :])
            s8_qtrs = 0.5 * (span_s8[:, :, 1, :] + span_s8[:, :, 3, :])
            s8_mid = span_s8[:, :, 2, :]
            h_upd = h_upd + self.span_s8_proj(torch.cat([s8_ends, s8_qtrs, s8_mid], dim=-1))

        h = h + h_upd

        # 3. Dynamic Midpoint 2D-RoPE Query Self-Attention
        sa_mask = None if bool(query_valid_mask.all()) else query_valid_mask
        h = h + self.self_attn(
            self.norm_sa(h),
            self.norm_sa(h),
            q_coords=dyn_q_coords,
            k_coords=dyn_q_coords,
            key_valid_mask=sa_mask,
        )

        # 4. 2D-RoPE Cross-Attention to /8 global context tokens + SwiGLU FFN
        h = h + self.cross_attn(
            self.norm_ca(h),
            tokens_s8.to(dtype=h.dtype),
            q_coords=dyn_q_coords,
            k_coords=coords_s8,
            key_valid_mask=None,
        )
        h = h + self.ffn(self.norm_ffn(h))
        h = h * query_valid_mask.unsqueeze(-1).to(dtype=h.dtype)

        # 5. Predict smooth bounded residual spline updates + existence logit (+ optional corner polish) in fp32
        with torch.amp.autocast("cuda", enabled=False):
            h_f32 = self.head_norm(h.float())
            w0, b0 = self.head_mlp[0].weight.float(), self.head_mlp[0].bias.float()
            w2, b2 = self.head_mlp[2].weight.float(), self.head_mlp[2].bias.float()
            raw_upd = F.linear(F.silu(F.linear(h_f32, w0, b0)), w2, b2)

            d_center = torch.tanh(raw_upd[..., 0:2]) * self.center_step_px
            d_lscale = torch.tanh(raw_upd[..., 2]) * self.lscale_step
            end_xy = 3 + 2 * self.k_xy
            d_shape = torch.tanh(raw_upd[..., 3:end_xy].reshape(B, S, self.k_xy, 2)) * self.shape_step
            d_lr = torch.tanh(raw_upd[..., end_xy : end_xy + self.k_r]) * self.lr_step
            new_exist_logit = raw_upd[..., -1]

            next_dcenter = (ref_dcenter + d_center).clamp(-384.0, 384.0)
            next_lscale = (ref_lscale + d_lscale).clamp(codec.LOG_SCALE_MIN, codec.LOG_SCALE_MAX)
            next_shape = codec.normalize_unit_shape(ref_shape + d_shape)
            next_lr = (ref_lr + d_lr).clamp(-12.0, 18.0)

            if self.corner_head is not None and self.corner_step_px > 0.0:
                cw = self.corner_head.weight.float()
                cb = self.corner_head.bias.float()
                d_corner = torch.tanh(F.linear(h_f32, cw, cb)).reshape(B, S, self.n_points, 2) * self.corner_step_px
                next_corner = (ref_corner + d_corner).clamp(-3.5, 3.5)
                next_xy, next_r, next_pts = codec.decode(
                    anchor_px, next_dcenter, next_lscale, next_shape, next_lr, corner_res_px=next_corner
                )
            else:
                next_corner = ref_corner
                next_xy, next_r, next_pts = codec.decode(anchor_px, next_dcenter, next_lscale, next_shape, next_lr)

        return {
            "h": h,
            "delta_center_px": next_dcenter,
            "log_scale": next_lscale,
            "unit_shape_dct": next_shape,
            "log_r_dct": next_lr,
            "corner_res_px": next_corner,
            "exist_logit": new_exist_logit,
            "xy_px": next_xy,
            "r_px": next_r,
            "pts_px": next_pts,
        }


# ---------------------------------------------------------------------------
# 5. Curve-Tube Clone Aggregation & Full Single-Pass Model (`DeformableStrokeDETR`)
# ---------------------------------------------------------------------------


def _resample_subpolyline_torch(poly: torch.Tensor, n_points: int = 32) -> torch.Tensor:
    """Arc-length resample `(M, 3)` tensor (`M >= 2`) to `(n_points, 3)` on the same device."""
    diffs = poly[1:, :2] - poly[:-1, :2]
    seg_l = diffs.norm(dim=-1).clamp_min(1e-5)
    cum = torch.cat([torch.zeros((1,), device=poly.device, dtype=poly.dtype), torch.cumsum(seg_l, dim=0)], dim=0)
    tot = cum[-1]
    t_tgt = torch.linspace(0.0, float(tot.item()), n_points, device=poly.device, dtype=poly.dtype)
    idx = torch.searchsorted(cum, t_tgt, right=False).clamp(1, poly.shape[0] - 1)
    c0 = cum[idx - 1]
    c1 = cum[idx]
    alpha = ((t_tgt - c0) / (c1 - c0).clamp_min(1e-5)).clamp(0.0, 1.0).unsqueeze(-1)
    return poly[idx - 1] * (1.0 - alpha) + poly[idx] * alpha


@torch.no_grad()
def _rescue_uncovered_branch_spans(
    primary_pts: torch.Tensor,         # (Kp, N, 3)
    rescue_cands: torch.Tensor,        # (Mr, N, 3) sorted by p_agg descending
    centerline_logit_s2: torch.Tensor, # (H2, W2) or (1, H2, W2)
    region_logit_s2: torch.Tensor | None = None,  # (3, H2, W2)
    min_cl_ridge: float = 0.80,
    min_uncov_px: float = 14.0,
) -> torch.Tensor:
    """Rescue sub-threshold (`0.28..0.50`) T-junction branch queries sitting on uncovered Stage-A ridges, trimming covered tails."""
    if rescue_cands.shape[0] == 0:
        return primary_pts
    N = rescue_cands.shape[1]

    cl2 = centerline_logit_s2.float()
    if cl2.ndim == 3:
        cl2 = cl2[0]
    cl_prob = torch.sigmoid(cl2)
    if region_logit_s2 is not None:
        reg2 = region_logit_s2.float()
        if reg2.ndim == 4:
            reg2 = reg2[0]
        reg_p = torch.softmax(reg2, dim=0)
        beta_inner = -F.max_pool2d(-reg_p[1:2, None], kernel_size=5, stride=1, padding=2)[0, 0]
        cl_eff = cl_prob * (1.0 - 0.85 * beta_inner) * (1.0 - 0.85 * reg_p[2] * (1.0 - cl_prob))
    else:
        cl_eff = cl_prob

    # 3x3 /2 ridge max-pool (+/-2px tolerance in /1 image so thick r=5..7px strokes hit the ridge core reliably)
    cl_ridge = F.max_pool2d(cl_eff[None, None], kernel_size=3, stride=1, padding=1)[0, 0]
    H2, W2 = cl_ridge.shape

    gx = ((rescue_cands[:, :, 0] / 2.0) + 0.25) / max(W2, 1) * 2.0 - 1.0
    gy = ((rescue_cands[:, :, 1] / 2.0) + 0.25) / max(H2, 1) * 2.0 - 1.0
    grid = torch.stack([gx, gy], dim=-1).unsqueeze(0)
    cl_samp = F.grid_sample(cl_ridge[None, None], grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0, 0]

    # Batched GPU pre-filter eliminates >85% of sub-threshold candidates with zero CPU-GPU syncs
    cl_mean_all = cl_samp.mean(dim=-1)
    seg_lens_all = (rescue_cands[:, 1:, :2] - rescue_cands[:, :-1, :2]).norm(dim=-1)
    tot_len_all = seg_lens_all.sum(dim=-1)
    r_mean_all = rescue_cands[:, :, 2].mean(dim=-1)
    req_len_all = torch.clamp(2.5 * r_mean_all, min=min_uncov_px)
    valid_c = torch.nonzero((cl_mean_all >= 0.65) & (tot_len_all >= req_len_all), as_tuple=True)[0]
    if valid_c.numel() == 0:
        return primary_pts

    cands_f = rescue_cands[valid_c]
    cl_f = cl_samp[valid_c]
    segs_f = seg_lens_all[valid_c]
    req_f = req_len_all[valid_c].cpu().tolist()

    acc_t = primary_pts
    if acc_t.shape[0] > 0:
        pads_0 = acc_t[:, :, 2].amax(dim=-1) * 1.15 + 2.5
        acc_bb = torch.stack(
            [
                acc_t[:, :, 0].amin(dim=-1) - pads_0,
                acc_t[:, :, 1].amin(dim=-1) - pads_0,
                acc_t[:, :, 0].amax(dim=-1) + pads_0,
                acc_t[:, :, 1].amax(dim=-1) + pads_0,
            ],
            dim=-1,
        )
    else:
        acc_bb = torch.zeros((0, 4), device=primary_pts.device, dtype=torch.float32)

    any_modified = False
    for ci in range(cands_f.shape[0]):
        poly = cands_f[ci]
        cl_p = cl_f[ci]
        seg_lens = segs_f[ci]
        req_len = float(req_f[ci])
        xy = poly[:, :2]

        if acc_t.shape[0] > 0:
            c_min = xy.amin(dim=0)
            c_max = xy.amax(dim=0)
            bb_hit = (
                (acc_bb[:, 0] <= c_max[0])
                & (acc_bb[:, 2] >= c_min[0])
                & (acc_bb[:, 1] <= c_max[1])
                & (acc_bb[:, 3] >= c_min[1])
            )
            near_t = acc_t[bb_hit]
        else:
            near_t = acc_t[:0]

        if near_t.shape[0] > 0:
            sa = near_t[:, :-1, :2].reshape(-1, 2)     # (S_tot, 2)
            sb = near_t[:, 1:, :2].reshape(-1, 2)      # (S_tot, 2)
            sr = (0.5 * (near_t[:, :-1, 2] + near_t[:, 1:, 2])).reshape(-1)  # (S_tot,)
            ab = sb - sa
            ab2 = (ab * ab).sum(dim=-1).clamp_min(1e-6)
            ap = xy[:, None, :] - sa[None, :, :]       # (N, S_tot, 2)
            t_proj = ((ap * ab[None, :, :]).sum(dim=-1) / ab2[None, :]).clamp(0.0, 1.0)
            proj = sa[None, :, :] + t_proj.unsqueeze(-1) * ab[None, :, :]
            d_mat = (xy[:, None, :] - proj).norm(dim=-1)  # (N, S_tot)
            tube_mat = torch.clamp(1.05 * sr + 1.10, min=1.85)[None, :]
            uncov = (d_mat - tube_mat).amin(dim=-1) > 0.0
        else:
            uncov = torch.ones((N,), device=poly.device, dtype=torch.bool)

        uncov_np = uncov.cpu().numpy()
        if not uncov_np.any():
            continue
        uncov_np = uncov_np.copy()
        for k in range(1, N - 1):
            if (not uncov_np[k]) and uncov_np[k - 1] and uncov_np[k + 1]:
                uncov_np[k] = True

        k = 0
        while k < N:
            if not uncov_np[k]:
                k += 1
                continue
            s_i = k
            while k + 1 < N and uncov_np[k + 1]:
                k += 1
            e_i = k
            k += 1

            if (e_i - s_i + 1) < 4:
                continue
            cl_run = cl_p[s_i : e_i + 1]
            if float(cl_run.mean().item()) < min_cl_ridge or float((cl_run >= 0.55).float().mean().item()) < 0.85:
                continue

            uncov_len = float(seg_lens[s_i:e_i].sum().item()) if e_i > s_i else 0.0
            if uncov_len < req_len:
                continue

            ext_s = max(0, s_i - 1) if s_i > 0 else 0
            ext_e = min(N - 1, e_i + 1) if e_i < N - 1 else N - 1
            sub_poly = poly[ext_s : ext_e + 1]
            resc_stroke = poly if (ext_s == 0 and ext_e == N - 1) else _resample_subpolyline_torch(sub_poly, n_points=N)

            # Canonical In-Place Tangent Weld (fully vectorized over all `Ka` accepted strokes on GPU)
            any_modified = True
            for _w_pass in range(2):
                if acc_t.shape[0] == 0:
                    break
                step_r = min(2, resc_stroke.shape[0] - 1)
                r_ep = torch.stack([resc_stroke[0, :2], resc_stroke[-1, :2]], dim=0)  # (2, 2)
                r_rad = torch.stack([resc_stroke[0, 2], resc_stroke[-1, 2]], dim=0).clamp_min(0.25)  # (2,)
                rt0 = resc_stroke[0, :2] - resc_stroke[step_r, :2]
                rt1 = resc_stroke[-1, :2] - resc_stroke[-1 - step_r, :2]
                r_tan = torch.stack([rt0, rt1], dim=0)
                r_tan = r_tan / r_tan.norm(dim=-1, keepdim=True).clamp_min(1e-5)  # (2, 2)

                step_a = min(2, acc_t.shape[1] - 1)
                a_ep = torch.stack([acc_t[:, 0, :2], acc_t[:, -1, :2]], dim=1)  # (Ka, 2, 2)
                a_rad = torch.stack([acc_t[:, 0, 2], acc_t[:, -1, 2]], dim=1).clamp_min(0.25)  # (Ka, 2)
                at0 = acc_t[:, 0, :2] - acc_t[:, step_a, :2]
                at1 = acc_t[:, -1, :2] - acc_t[:, -1 - step_a, :2]
                a_tan = torch.stack([at0, at1], dim=1)
                a_tan = a_tan / a_tan.norm(dim=-1, keepdim=True).clamp_min(1e-5)  # (Ka, 2, 2)

                # Broadcast across (Ka, ei_a=2, ei_r=2)
                d_ep_w = (a_ep[:, :, None, :] - r_ep[None, None, :, :]).norm(dim=-1)  # (Ka, 2, 2)
                max_rad = torch.maximum(a_rad[:, :, None], r_rad[None, None, :])
                min_rad = torch.minimum(a_rad[:, :, None], r_rad[None, None, :])
                gap_thr = torch.clamp(0.95 * max_rad, min=3.8)
                tdot = (a_tan[:, :, None, :] * r_tan[None, None, :, :]).sum(dim=-1)  # (Ka, 2, 2)

                valid_w = (d_ep_w <= gap_thr) & ((max_rad / min_rad) <= 1.50) & (tdot <= -0.9135)
                if not bool(valid_w.any().item()):
                    break
                sc_w = torch.where(valid_w, d_ep_w + 2.0 * (1.0 + tdot), torch.full_like(d_ep_w, 1e9))
                flat_best = int(torch.argmin(sc_w).item())
                ai = flat_best // 4
                rem = flat_best % 4
                ei_a = rem // 2
                ei_r = rem % 2

                ast = acc_t[ai]
                ca = ast if ei_a == 1 else torch.flip(ast, dims=[0])
                cb = resc_stroke if ei_r == 0 else torch.flip(resc_stroke, dims=[0])
                mid_j = 0.5 * (ca[-1] + cb[0])
                comb = torch.cat([ca[:-1], mid_j.unsqueeze(0), cb[1:]], dim=0)
                c_segs = comb[1:, :2] - comb[:-1, :2]
                c_slen = c_segs.norm(dim=-1)
                c_len = float(c_slen.sum().item())
                c_chord = float((comb[-1, :2] - comb[0, :2]).norm().item())
                u_s = c_segs / c_slen.unsqueeze(-1).clamp_min(1e-5)
                cos_turn = (u_s[1:] * u_s[:-1]).sum(dim=-1).clamp(-1.0, 1.0)
                turn_deg = float(torch.acos(cos_turn).sum().item() * (180.0 / math.pi))
                max_len_ok = 460.0 if c_chord >= 0.94 * c_len else 680.0
                if c_len <= max_len_ok and turn_deg <= 115.0 and c_chord >= 0.62 * c_len:
                    resc_stroke = _resample_subpolyline_torch(comb, n_points=N)
                    if acc_t.shape[0] == 1:
                        acc_t = acc_t[:0]
                        acc_bb = acc_bb[:0]
                    else:
                        keep_m = torch.ones((acc_t.shape[0],), device=acc_t.device, dtype=torch.bool)
                        keep_m[ai] = False
                        acc_t = acc_t[keep_m]
                        acc_bb = acc_bb[keep_m]
                else:
                    break

            pad_n = resc_stroke[:, 2].amax() * 1.15 + 2.5
            new_bb = torch.stack(
                [
                    resc_stroke[:, 0].amin() - pad_n,
                    resc_stroke[:, 1].amin() - pad_n,
                    resc_stroke[:, 0].amax() + pad_n,
                    resc_stroke[:, 1].amax() + pad_n,
                ],
                dim=0,
            ).unsqueeze(0)
            acc_t = torch.cat([acc_t, resc_stroke.unsqueeze(0)], dim=0)
            acc_bb = torch.cat([acc_bb, new_bb], dim=0)

    if not any_modified:
        return primary_pts
    return acc_t


@torch.no_grad()
def merge_converged_curve_clusters(
    pts_px: torch.Tensor,         # (S, N, 3) fp32
    exist_logit: torch.Tensor,    # (S,) fp32
    valid_mask: torch.Tensor,     # (S,) bool
    exist_thresh: float = 0.5,
    pre_thresh: float = 0.18,
    max_cand: int = 3584,
    centerline_logit_s2: torch.Tensor | None = None,
    region_logit_s2: torch.Tensor | None = None,
    rescue_min_prob: float = 0.28,
) -> torch.Tensor:
    """Aggregate exact co-converged clone queries inside the same curve tube via Noisy-OR probability union.

    Eliminates both `p = 0.38 + 0.35 < 0.50` mutual-annihilation dropout on thick/symmetric lines AND
    residual parallel clone duplicates without touching separate adjacent parallel strokes (`> 1.6px` apart).
    """
    probs_all = torch.sigmoid(exist_logit.float())
    cand_mask = valid_mask & (probs_all >= pre_thresh)
    cand_idx = torch.nonzero(cand_mask, as_tuple=True)[0]
    if cand_idx.numel() == 0:
        return pts_px[:0]

    c_probs = probs_all[cand_idx]
    c_pts = pts_px[cand_idx].float()
    if c_probs.numel() > max_cand:
        c_probs, top_k = torch.topk(c_probs, k=max_cand, largest=True, sorted=True)
        c_pts = c_pts[top_k]
    else:
        order = torch.argsort(c_probs, descending=True)
        c_probs = c_probs[order]
        c_pts = c_pts[order]

    M = c_pts.shape[0]
    if M == 1:
        return c_pts if float(c_probs[0].item()) >= exist_thresh else c_pts[:0]

    xy = c_pts[:, :, :2]                      # (M, N, 2)
    xy_rev = torch.flip(xy, dims=[1])
    mean_r = c_pts[:, :, 2].mean(dim=-1)      # (M,)
    arc_len = (xy[:, 1:] - xy[:, :-1]).norm(dim=-1).sum(dim=-1)  # (M,)
    chord_vec = xy[:, -1, :] - xy[:, 0, :]
    chord_len = chord_vec.norm(dim=-1)
    u_chord = chord_vec / chord_len.unsqueeze(-1).clamp_min(1e-4)

    # Chunked pairwise orientation-invariant mean point distance & endpoint distance on GPU (< 1 ms)
    d_mean = torch.empty((M, M), device=pts_px.device, dtype=torch.float32)
    d_ep = torch.empty((M, M), device=pts_px.device, dtype=torch.float32)
    chunk = 256
    for i0 in range(0, M, chunk):
        i1 = min(i0 + chunk, M)
        xi = xy[i0:i1, None, :, :]            # (C, 1, N, 2)
        df_pts = (xi - xy[None]).norm(dim=-1)
        dr_pts = (xi - xy_rev[None]).norm(dim=-1)
        mf = df_pts.mean(dim=-1)
        mr = dr_pts.mean(dim=-1)
        use_r = mr < mf
        d_mean[i0:i1] = torch.where(use_r, mr, mf)
        ep_f = torch.maximum(df_pts[..., 0], df_pts[..., -1])
        ep_r = torch.maximum(dr_pts[..., 0], dr_pts[..., -1])
        d_ep[i0:i1] = torch.where(use_r, ep_r, ep_f)

    # Greedy descending Noisy-OR clone aggregation on CPU arrays (M <= 3584 -> ~0.3 ms)
    d_mean_np = d_mean.cpu().numpy()
    d_ep_np = d_ep.cpu().numpy()
    r_np = mean_r.cpu().numpy()
    len_np = arc_len.cpu().numpy()
    chord_np = chord_len.cpu().numpy()
    u_np = u_chord.cpu().numpy()
    p_np = c_probs.cpu().numpy()

    suppressed = [False] * M
    kept_indices: list[int] = []
    rescue_pairs: list[tuple[float, int]] = []

    for i in range(M):
        if suppressed[i]:
            continue
        ri = float(r_np[i])
        li = float(len_np[i])
        ci = float(chord_np[i])
        ui = u_np[i]
        thr_m = min(5.5, max(1.6, 0.65 * ri, 0.018 * li))
        thr_ep = min(18.0, max(4.0, 1.50 * ri, 0.065 * li))
        not_exist_prod = 1.0 - float(p_np[i])

        row_m = d_mean_np[i]
        row_ep = d_ep_np[i]
        for j in range(i + 1, M):
            if suppressed[j]:
                continue
            if row_m[j] <= thr_m and row_ep[j] <= thr_ep:
                # Never merge two distinct acute-crossing strokes (> 9.5 deg chord difference)
                if ci >= 18.0 and float(chord_np[j]) >= 18.0:
                    if abs(float(ui[0] * u_np[j, 0] + ui[1] * u_np[j, 1])) < 0.986:
                        continue
                suppressed[j] = True
                not_exist_prod *= 1.0 - float(p_np[j])

        p_agg = 1.0 - not_exist_prod
        if p_agg >= exist_thresh:
            kept_indices.append(i)
        elif centerline_logit_s2 is not None and p_agg >= rescue_min_prob:
            rescue_pairs.append((p_agg, i))

    if not kept_indices:
        primary_out = c_pts[:0]
    else:
        keep_t = torch.tensor(kept_indices, device=pts_px.device, dtype=torch.long)
        merged = c_pts[keep_t]
        K = merged.shape[0]
        if K <= 1:
            primary_out = merged
        else:
            # Tube-Containment Sub-Clone Filter: eliminate partial/parallel sub-segments (>=85% buried inside a higher-salience
            # stroke's ink tube with parallel local tangent >=0.94), curing thick-contour multiplicity with zero detail loss!
            m_xy = merged[:, :, :2]
            m_r = merged[:, :, 2].mean(dim=-1)
            m_len = (m_xy[:, 1:] - m_xy[:, :-1]).norm(dim=-1).sum(dim=-1)
            sal_ord = torch.argsort(m_len * m_r, descending=True)
            xy_o = m_xy[sal_ord]
            r_o = m_r[sal_ord]
            len_o = m_len[sal_ord]

            tan_o = torch.zeros_like(xy_o)
            tan_o[:, :-1] = xy_o[:, 1:] - xy_o[:, :-1]
            tan_o[:, -1] = xy_o[:, -1] - xy_o[:, -2]
            tan_o = tan_o / tan_o.norm(dim=-1, keepdim=True).clamp_min(1e-4)

            xmin_o, xmax_o = xy_o[:, :, 0].amin(dim=-1), xy_o[:, :, 0].amax(dim=-1)
            ymin_o, ymax_o = xy_o[:, :, 1].amin(dim=-1), xy_o[:, :, 1].amax(dim=-1)

            keep_sub = torch.ones((K,), device=pts_px.device, dtype=torch.bool)
            for j in range(1, K):
                cand_parents = keep_sub[:j] & (len_o[:j] >= 0.92 * len_o[j]) & (r_o[:j] >= 0.78 * r_o[j])
                if not bool(cand_parents.any().item()):
                    continue
                pad_j = r_o[:j] + 3.0
                bb_hit = (
                    cand_parents
                    & (xmin_o[:j] - pad_j <= xmax_o[j])
                    & (xmax_o[:j] + pad_j >= xmin_o[j])
                    & (ymin_o[:j] - pad_j <= ymax_o[j])
                    & (ymax_o[:j] + pad_j >= ymin_o[j])
                )
                if not bool(bb_hit.any().item()):
                    continue
                k_xy = xy_o[:j][bb_hit]
                k_tan = tan_o[:j][bb_hit]
                k_r = r_o[:j][bb_hit]

                dists = (xy_o[j][None, :, None, :] - k_xy[:, None, :, :]).norm(dim=-1)  # (Mk, N, N)
                min_d, near_idx = dists.min(dim=-1)
                near_tan = torch.gather(k_tan, 1, near_idx.unsqueeze(-1).expand(-1, -1, 2))
                cos_t = (near_tan * tan_o[j][None]).sum(dim=-1).abs()
                tube_thr = torch.clamp(0.75 * k_r, min=1.35)[:, None]
                if bool((((min_d <= tube_thr) & (cos_t >= 0.94)).float().mean(dim=-1) >= 0.85).any().item()):
                    keep_sub[j] = False

            final_keep = torch.zeros((K,), device=pts_px.device, dtype=torch.bool)
            final_keep[sal_ord[keep_sub]] = True
            primary_out = merged[final_keep]

    if centerline_logit_s2 is not None and rescue_pairs:
        rescue_pairs.sort(key=lambda x: x[0], reverse=True)
        rescue_pairs = rescue_pairs[:160]
        r_idx = torch.tensor([idx for _, idx in rescue_pairs], device=pts_px.device, dtype=torch.long)
        return _rescue_uncovered_branch_spans(
            primary_out,
            c_pts[r_idx],
            centerline_logit_s2=centerline_logit_s2,
            region_logit_s2=region_logit_s2,
        )
    return primary_out


class DeformableStrokeDETR(nn.Module):
    """Single-Pass Two-Stage Deformable Curve-Query Set Transformer (v6.2, ~60M params)."""

    def __init__(
        self,
        n_points: int = 32,
        k_xy: int = 28,
        k_r: int = 8,
        d_model: int = 512,
        nhead: int = 8,
        axial_layers: int = 3,
        decoder_layers: int = 6,
        fpn_s2_dim: int = 64,
        fpn_s4_dim: int = 128,
        conv1d_dim: int = 192,
        ffn_hidden: int = 2048,
        m_cell: int = 4,
        max_queries_base: int = 1536,
        max_queries_highres: int = 4096,
        flank_mult: float = 1.15,
        scale_ref: float = 512.0,
        use_grad_checkpoint: bool = True,
        midpoint_anchored: bool = True,
        use_region_head: bool = True,
        use_endpoint_probes: bool = True,
        use_corner_residual: bool = True,
        cross_cell_nms: bool = True,
        use_chroma_stem: bool = False,
    ) -> None:
        super().__init__()
        self.n_points = int(n_points)
        self.k_xy = int(k_xy)
        self.k_r = int(k_r)
        self.d_model = int(d_model)
        self.decoder_layers_count = int(decoder_layers)
        self.m_cell = int(m_cell)
        self.max_queries_base = int(max_queries_base)
        self.max_queries_highres = int(max_queries_highres)
        self.use_grad_checkpoint = bool(use_grad_checkpoint)
        self.midpoint_anchored = bool(midpoint_anchored)
        self.use_region_head = bool(use_region_head)
        self.use_endpoint_probes = bool(use_endpoint_probes)
        self.use_corner_residual = bool(use_corner_residual)
        self.cross_cell_nms = bool(cross_cell_nms)
        self.use_chroma_stem = bool(use_chroma_stem)

        self.codec = ScaleDecoupledDCTCodec(
            n_points=n_points,
            k_xy=k_xy,
            k_r=k_r,
            midpoint_anchored=self.midpoint_anchored,
        )
        self.backbone = DeformableStageABackbone(
            d_model=d_model,
            fpn_s2_dim=fpn_s2_dim,
            fpn_s4_dim=fpn_s4_dim,
            axial_layers=axial_layers,
            nhead=nhead,
            scale_ref=scale_ref,
            use_region_head=self.use_region_head,
            use_chroma_stem=self.use_chroma_stem,
        )

        extra_seed = (1 if self.cross_cell_nms else 0) + (3 if self.use_region_head else 0)
        seed_in_dim = fpn_s2_dim + 3 + extra_seed
        self.seed_embed = nn.Sequential(
            nn.Linear(seed_in_dim, d_model),
            nn.LayerNorm(d_model, eps=1e-6),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        seed_out_dim = 2 + 1 + (2 * k_xy) + k_r + 1
        self.seed_head = nn.Sequential(
            nn.LayerNorm(d_model, eps=1e-6),
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, seed_out_dim),
        )
        nn.init.normal_(self.seed_head[-1].weight, std=0.02)
        nn.init.zeros_(self.seed_head[-1].bias)
        with torch.no_grad():
            self.seed_head[-1].bias[2] = math.log(28.0)
            self.seed_head[-1].bias[-1] = -2.20

        samp_ch = fpn_s2_dim + 3 + (3 if self.use_region_head else 0)
        c2f_schedule = [
            (64.0, 1.65, 1.50, 1.00, 0.0),
            (48.0, 1.35, 1.25, 0.85, 0.0),
            (28.0, 0.90, 0.85, 0.60, 0.0),
            (16.0, 0.55, 0.55, 0.45, 0.0),
            (8.0, 0.30, 0.30, 0.30, 2.2 if self.use_corner_residual else 0.0),
            (4.0, 0.20, 0.18, 0.20, 1.4 if self.use_corner_residual else 0.0),
        ]
        self.decoder_layers = nn.ModuleList(
            [
                DeformableCurveDecoderLayer(
                    d_model=d_model,
                    nhead=nhead,
                    samp_ch=samp_ch,
                    conv1d_dim=conv1d_dim,
                    ffn_hidden=ffn_hidden,
                    n_points=n_points,
                    k_xy=k_xy,
                    k_r=k_r,
                    flank_mult=flank_mult,
                    center_step_px=c2f_schedule[min(li, len(c2f_schedule) - 1)][0],
                    lscale_step=c2f_schedule[min(li, len(c2f_schedule) - 1)][1],
                    shape_step=c2f_schedule[min(li, len(c2f_schedule) - 1)][2],
                    lr_step=c2f_schedule[min(li, len(c2f_schedule) - 1)][3],
                    corner_step_px=c2f_schedule[min(li, len(c2f_schedule) - 1)][4],
                    use_endpoint_probes=self.use_endpoint_probes,
                    scale_ref=scale_ref,
                )
                for li in range(decoder_layers)
            ]
        )

    def forward(
        self,
        img: torch.Tensor,                      # (B, 1, H, W) in [0, 1]
        max_queries: int | None = None,
        ink_fallback_weight: float = 0.06,
    ) -> dict[str, Any]:
        """Run Stage A + Stage B in one deterministic single pass."""
        B, _, H0, W0 = img.shape
        s_cap = (
            int(max_queries)
            if max_queries is not None
            else (self.max_queries_base if max(H0, W0) <= 800 else self.max_queries_highres)
        )

        stage_a = self.backbone(img)
        feat_s2 = stage_a["feat_s2"]
        f8_2d = stage_a["f8_2d"]
        img_pad_s1 = stage_a["img_pad"]
        img_s2 = stage_a["img_s2"]
        centerline_logit = stage_a["centerline_logit"]
        midpoint_logit = stage_a["midpoint_logit"]
        radius_s2_px = stage_a["radius_s2_px"]
        region_logit = stage_a["region_logit"]
        tokens_s8 = stage_a["tokens_s8"]
        coords_s8 = stage_a["coords_s8"]

        anchor_px, anchor_ij2, anchor_sc, anchor_dom, query_valid_mask, slot_ids = select_sparse_peak_proposals(
            img_s2=img_s2,
            centerline_logit=centerline_logit,
            orig_hw=(H0, W0),
            m_cell=self.m_cell,
            max_queries=s_cap,
            midpoint_logit=midpoint_logit,
            radius_s2_px=radius_s2_px if self.cross_cell_nms else None,
            region_logit=region_logit,
            ink_fallback_weight=ink_fallback_weight if self.cross_cell_nms else 0.50,
            cross_cell_nms=self.cross_cell_nms,
            return_slot_ids=True,
        )
        S = anchor_px.shape[1]
        H2, W2 = feat_s2.shape[-2], feat_s2.shape[-1]

        flat_idx = (anchor_ij2[:, :, 0] * W2 + anchor_ij2[:, :, 1]).clamp(0, H2 * W2 - 1)
        feat_flat = feat_s2.reshape(B, feat_s2.shape[1], H2 * W2)
        f_seed = torch.gather(feat_flat, 2, flat_idx.unsqueeze(1).expand(-1, feat_s2.shape[1], -1)).transpose(1, 2)
        img_seed = torch.gather(img_s2.reshape(B, H2 * W2), 1, flat_idx)
        r0_px = torch.gather(radius_s2_px.detach().reshape(B, H2 * W2), 1, flat_idx).clamp(0.25, 24.0)
        log_r0 = torch.log(r0_px)

        seed_parts = [
            f_seed.float(),
            img_seed.unsqueeze(-1),
            anchor_sc.unsqueeze(-1),
            log_r0.unsqueeze(-1),
        ]
        if self.cross_cell_nms:
            seed_parts.append(anchor_dom.unsqueeze(-1))

        if self.use_region_head and region_logit is not None and midpoint_logit is not None:
            mid_s2 = torch.sigmoid(midpoint_logit.detach().float())
            reg_p = F.softmax(region_logit.detach().float(), dim=1)
            beta_s2 = reg_p[:, 1:2]
            tone_s2 = reg_p[:, 2:3]
            mid_seed = torch.gather(mid_s2.reshape(B, H2 * W2), 1, flat_idx).unsqueeze(-1)
            beta_seed = torch.gather(beta_s2.reshape(B, H2 * W2), 1, flat_idx).unsqueeze(-1)
            tone_seed = torch.gather(tone_s2.reshape(B, H2 * W2), 1, flat_idx).unsqueeze(-1)
            seed_parts.extend([mid_seed, beta_seed, tone_seed])
        else:
            mid_s2 = beta_s2 = tone_s2 = None

        seed_cat = torch.cat(seed_parts, dim=-1)
        h = self.seed_embed(seed_cat.to(dtype=feat_s2.dtype)) * query_valid_mask.unsqueeze(-1).to(dtype=feat_s2.dtype)
        anchor_prior = torch.stack([anchor_sc, anchor_dom], dim=-1)

        with torch.amp.autocast("cuda", enabled=False):
            h_seed_f32 = self.seed_head[0](h.float())
            sw1, sb1 = self.seed_head[1].weight.float(), self.seed_head[1].bias.float()
            sw3, sb3 = self.seed_head[3].weight.float(), self.seed_head[3].bias.float()
            seed_raw = F.linear(F.silu(F.linear(h_seed_f32, sw1, sb1)), sw3, sb3)

            delta_center_px = seed_raw[..., 0:2] * 4.0
            log_scale = seed_raw[..., 2].clamp(self.codec.LOG_SCALE_MIN, self.codec.LOG_SCALE_MAX)
            end_xy = 3 + 2 * self.k_xy
            unit_shape_dct = seed_raw[..., 3:end_xy].reshape(B, S, self.k_xy, 2)
            m1 = unit_shape_dct[:, :, 0, :]
            m1_n = m1.norm(dim=-1, keepdim=True)
            unit_shape_dct = unit_shape_dct.clone()
            unit_shape_dct[:, :, 0, :] = torch.where(
                m1_n < 0.05,
                m1 + torch.tensor([0.10, 0.0], device=img.device, dtype=torch.float32),
                m1,
            )
            # Deterministic +60 / +120 deg initial Layer-0 seed rotation for co-located junction twin slots (zero params!)
            if bool((slot_ids > 0).any()):
                rot_ang = slot_ids.float() * (math.pi / 3.0)  # 0, 60 deg, 120 deg
                ca = torch.cos(rot_ang).unsqueeze(-1)
                sa = torch.sin(rot_ang).unsqueeze(-1)
                sx = unit_shape_dct[..., 0]
                sy = unit_shape_dct[..., 1]
                unit_shape_dct = torch.stack([ca * sx - sa * sy, sa * sx + ca * sy], dim=-1)
            unit_shape_dct = self.codec.normalize_unit_shape(unit_shape_dct)

            log_r_dct = seed_raw[..., end_xy : end_xy + self.k_r].clone()
            log_r_dct[:, :, 0] = log_r_dct[:, :, 0] + math.sqrt(float(self.n_points)) * log_r0
            corner_res_px = torch.zeros((B, S, self.n_points, 2), device=img.device, dtype=torch.float32)
            exist_logit = seed_raw[..., -1]

        cl_prob_det = torch.sigmoid(centerline_logit.detach())
        log_r_det = torch.log(radius_s2_px.detach().clamp_min(0.25))
        samp_list = [
            feat_s2,
            img_s2.to(dtype=feat_s2.dtype),
            cl_prob_det.to(dtype=feat_s2.dtype),
            log_r_det.to(dtype=feat_s2.dtype),
        ]
        if self.use_region_head and mid_s2 is not None and beta_s2 is not None and tone_s2 is not None:
            samp_list.extend(
                [mid_s2.to(dtype=feat_s2.dtype), beta_s2.to(dtype=feat_s2.dtype), tone_s2.to(dtype=feat_s2.dtype)]
            )
        samp_map_s2 = torch.cat(samp_list, dim=1)

        do_ckpt = bool(self.use_grad_checkpoint and self.training and torch.is_grad_enabled())
        layer_outputs: list[dict[str, torch.Tensor]] = []
        for layer in self.decoder_layers:
            if do_ckpt:
                step_out = checkpoint(
                    layer,
                    h,
                    anchor_px,
                    anchor_prior,
                    delta_center_px,
                    log_scale,
                    unit_shape_dct,
                    log_r_dct,
                    corner_res_px,
                    exist_logit,
                    self.codec,
                    samp_map_s2,
                    img_pad_s1,
                    f8_2d,
                    tokens_s8,
                    coords_s8,
                    query_valid_mask,
                    (H0, W0),
                    use_reentrant=False,
                )
            else:
                step_out = layer(
                    h=h,
                    anchor_px=anchor_px,
                    anchor_prior=anchor_prior,
                    delta_center_px=delta_center_px,
                    log_scale=log_scale,
                    unit_shape_dct=unit_shape_dct,
                    log_r_dct=log_r_dct,
                    corner_res_px=corner_res_px,
                    exist_logit=exist_logit,
                    codec=self.codec,
                    samp_map_s2=samp_map_s2,
                    img_pad_s1=img_pad_s1,
                    f8_2d=f8_2d,
                    tokens_s8=tokens_s8,
                    coords_s8=coords_s8,
                    query_valid_mask=query_valid_mask,
                    orig_hw=(H0, W0),
                )
            h = step_out["h"]
            delta_center_px = step_out["delta_center_px"]
            log_scale = step_out["log_scale"]
            unit_shape_dct = step_out["unit_shape_dct"]
            log_r_dct = step_out["log_r_dct"]
            corner_res_px = step_out["corner_res_px"]
            exist_logit = step_out["exist_logit"]
            layer_outputs.append(
                {
                    "pts_px": step_out["pts_px"],
                    "xy_px": step_out["xy_px"],
                    "r_px": step_out["r_px"],
                    "exist_logit": exist_logit,
                    "delta_center_px": delta_center_px,
                    "log_scale": log_scale,
                    "unit_shape_dct": unit_shape_dct,
                    "corner_res_px": corner_res_px,
                }
            )

        final = layer_outputs[-1]
        return {
            "pts_px": final["pts_px"],
            "exist_logit": final["exist_logit"],
            "anchor_px": anchor_px,
            "anchor_score": anchor_sc,
            "anchor_dom": anchor_dom,
            "query_valid_mask": query_valid_mask,
            "layer_outputs": layer_outputs,
            "centerline_logit": centerline_logit,
            "midpoint_logit": midpoint_logit,
            "radius_s2_px": radius_s2_px,
            "region_logit": region_logit,
            "orig_hw": (H0, W0),
        }

    @torch.no_grad()
    def predict(
        self,
        img: torch.Tensor,
        exist_thresh: float = 0.5,
        max_queries: int | None = None,
        use_bf16: bool = True,
        cluster_nms: bool = True,
    ) -> list[torch.Tensor]:
        """Single-pass deterministic vectorization returning `[(Kp_b, 32, 3), ...]` in pixel coordinates."""
        was_train = self.training
        self.eval()
        amp_enabled = bool(use_bf16 and img.is_cuda)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            out = self.forward(img, max_queries=max_queries)
        if was_train:
            self.train()

        results: list[torch.Tensor] = []
        for b in range(img.shape[0]):
            if cluster_nms and self.cross_cell_nms:
                pts_b = merge_converged_curve_clusters(
                    out["pts_px"][b],
                    out["exist_logit"][b],
                    out["query_valid_mask"][b],
                    exist_thresh=exist_thresh,
                    centerline_logit_s2=out["centerline_logit"][b, 0],
                    region_logit_s2=out["region_logit"][b] if out.get("region_logit") is not None else None,
                )
            else:
                probs = torch.sigmoid(out["exist_logit"][b])
                keep = out["query_valid_mask"][b] & (probs >= exist_thresh)
                pts_b = out["pts_px"][b, keep]
            results.append(pts_b)
        return results


# ---------------------------------------------------------------------------
# 6. Principled Loss Function (`DeformableStrokeLoss` v6.2)
# ---------------------------------------------------------------------------


@torch.no_grad()
def build_stage_a_s2_targets(
    gt_strokes_list: list[torch.Tensor],
    s2_hw: tuple[int, int],
    orig_hw: tuple[int, int],
    centerline_rad_px: float = 1.5,
    midpoint_sigma_px: float = 2.2,
    sub_per_seg: int = 16,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build exact analytical `/2` GT centerline map, GT midpoint Gaussian map & GT radius map on GPU."""
    H2, W2 = int(s2_hw[0]), int(s2_hw[1])
    H0, W0 = int(orig_hw[0]), int(orig_hw[1])
    B = len(gt_strokes_list)
    dev = device if device is not None else gt_strokes_list[0].device

    cl_target = torch.zeros((B, 1, H2, W2), device=dev, dtype=torch.float32)
    mid_target = torch.zeros((B, 1, H2, W2), device=dev, dtype=torch.float32)
    rad_target = torch.zeros((B, 1, H2, W2), device=dev, dtype=torch.float32)
    valid_mask = torch.zeros((B, 1, H2, W2), device=dev, dtype=torch.float32)
    valid_mask[:, :, : (H0 + 1) // 2, : (W0 + 1) // 2] = 1.0

    t_steps = torch.linspace(0.0, 1.0, sub_per_seg + 1, device=dev, dtype=torch.float32)
    t0 = t_steps[:-1][None, None, :, None]
    t1 = t_steps[1:][None, None, :, None]

    dy3, dx3 = torch.meshgrid(
        torch.tensor([-1, 0, 1], device=dev, dtype=torch.long),
        torch.tensor([-1, 0, 1], device=dev, dtype=torch.long),
        indexing="ij",
    )
    dy9 = dy3.reshape(1, 9)
    dx9 = dx3.reshape(1, 9)

    dy9_m, dx9_m = torch.meshgrid(
        torch.arange(-4, 5, device=dev, dtype=torch.long),
        torch.arange(-4, 5, device=dev, dtype=torch.long),
        indexing="ij",
    )
    dy81 = dy9_m.reshape(1, 81)
    dx81 = dx9_m.reshape(1, 81)

    for b in range(B):
        gt = gt_strokes_list[b].to(device=dev, dtype=torch.float32)
        if gt.shape[0] == 0:
            continue

        m0_i = gt.shape[1] // 2 - 1
        m1_i = gt.shape[1] // 2
        st_mid = 0.5 * (gt[:, m0_i, :2] + gt[:, m1_i, :2])
        st_len = (gt[:, 1:, :2] - gt[:, :-1, :2]).norm(dim=-1).sum(dim=-1)
        sig_i = (0.032 * st_len).clamp(min=midpoint_sigma_px, max=5.2)
        inv_2sig2_i = (0.5 / (sig_i * sig_i)).unsqueeze(1)

        mx2 = torch.round((st_mid[:, 0] - 0.5) * 0.5).long().unsqueeze(1) + dx81
        my2 = torch.round((st_mid[:, 1] - 0.5) * 0.5).long().unsqueeze(1) + dy81
        m_in = (mx2 >= 0) & (mx2 < W2) & (my2 >= 0) & (my2 < H2)
        if bool(m_in.any()):
            mpx_x = mx2.float() * 2.0 + 0.5
            mpx_y = my2.float() * 2.0 + 0.5
            md2 = (mpx_x - st_mid[:, 0:1]) ** 2 + (mpx_y - st_mid[:, 1:2]) ** 2
            mg = torch.exp(-md2 * inv_2sig2_i)
            m_keep = m_in & (mg >= 0.05)
            if bool(m_keep.any()):
                m_flat = (my2[m_keep] * W2 + mx2[m_keep]).long()
                mid_target[b, 0].reshape(-1).scatter_reduce_(0, m_flat, mg[m_keep], reduce="amax", include_self=True)

        p_a = gt[:, :-1, :]
        p_b = gt[:, 1:, :]

        sub_a = p_a.unsqueeze(2) * (1.0 - t0) + p_b.unsqueeze(2) * t0
        sub_b = p_a.unsqueeze(2) * (1.0 - t1) + p_b.unsqueeze(2) * t1
        sa = sub_a.reshape(-1, 3)
        sb = sub_b.reshape(-1, 3)

        swap = (sa[:, 0] > sb[:, 0]) | ((sa[:, 0] == sb[:, 0]) & (sa[:, 1] > sb[:, 1]))
        p0 = torch.where(swap.unsqueeze(1), sb, sa)
        p1 = torch.where(swap.unsqueeze(1), sa, sb)

        mid_xy = 0.5 * (p0[:, :2] + p1[:, :2])
        ix2_c = torch.round((mid_xy[:, 0] - 0.5) * 0.5).long().unsqueeze(1) + dx9
        iy2_c = torch.round((mid_xy[:, 1] - 0.5) * 0.5).long().unsqueeze(1) + dy9

        in_bounds = (ix2_c >= 0) & (ix2_c < W2) & (iy2_c >= 0) & (iy2_c < H2)
        px_x = ix2_c.float() * 2.0 + 0.5
        px_y = iy2_c.float() * 2.0 + 0.5
        q_xy = torch.stack([px_x, px_y], dim=-1)

        ab = p1[:, :2] - p0[:, :2]
        ab_l2 = (ab * ab).sum(dim=-1).clamp_min(1e-10)
        pa = q_xy - p0[:, None, :2]
        t_proj = ((pa * ab[:, None, :]).sum(dim=-1) / ab_l2[:, None]).clamp(0.0, 1.0)
        diff = pa - t_proj.unsqueeze(-1) * ab[:, None, :]
        dist_px = (diff * diff).sum(dim=-1).clamp_min(0.0).sqrt()

        on_cl = in_bounds & (dist_px <= centerline_rad_px)
        if not bool(on_cl.any()):
            continue

        flat_pix = (iy2_c[on_cl] * W2 + ix2_c[on_cl]).long()
        r_interp = (p0[:, 2:3] + t_proj * (p1[:, 2:3] - p0[:, 2:3]))[on_cl].clamp(0.25, 24.0)

        cl_flat = cl_target[b, 0].reshape(-1)
        rad_flat = rad_target[b, 0].reshape(-1)
        cl_flat.scatter_reduce_(0, flat_pix, torch.ones_like(r_interp), reduce="amax", include_self=True)
        rad_flat.scatter_reduce_(0, flat_pix, r_interp, reduce="amax", include_self=True)

    cl_target = cl_target * valid_mask
    mid_target = mid_target * valid_mask
    rad_target = rad_target * valid_mask
    return cl_target, mid_target, rad_target, valid_mask


def _sigmoid_focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    alpha: float = 0.50,
    gamma: float = 1.35,
) -> torch.Tensor:
    """Elementwise sigmoid focal loss in strict `fp32`."""
    logits_f = logits.float()
    targets_f = targets.float()
    p = torch.sigmoid(logits_f)
    ce = F.binary_cross_entropy_with_logits(logits_f, targets_f, reduction="none")
    p_t = p * targets_f + (1.0 - p) * (1.0 - targets_f)
    loss = ce * ((1.0 - p_t) ** gamma)
    alpha_t = alpha * targets_f + (1.0 - alpha) * (1.0 - targets_f)
    return alpha_t * loss


def _unit_segment_tangents(xy: torch.Tensor) -> torch.Tensor:
    seg = xy[..., 1:, :] - xy[..., :-1, :]
    return seg / seg.norm(dim=-1, keepdim=True).clamp_min(1e-5)


class DeformableStrokeLoss(nn.Module):
    """Salience-weighted Hungarian 1-to-1 matching + 6-layer deep supervision + Stage-A `/2` CL/Rad/Region loss."""

    def __init__(
        self,
        focal_alpha: float = 0.50,
        focal_gamma: float = 1.35,
        w_exist: float = 3.0,
        w_abs_xy: float = 3.2,
        w_scale: float = 1.0,
        w_shape: float = 2.0,
        w_tangent: float = 0.75,
        w_radius: float = 1.1,
        w_stage_a_cl: float = 1.5,
        w_stage_a_rad: float = 0.75,
        w_stage_a_region: float = 0.85,
        w_match_anchor: float = 1.15,
        w_match_score: float = 0.18,
        salience_alpha: float = 0.45,
        local_radius_min_px: float = 36.0,
        local_radius_len_frac: float = 0.35,
    ) -> None:
        super().__init__()
        self.focal_alpha = float(focal_alpha)
        self.focal_gamma = float(focal_gamma)
        self.w_exist = float(w_exist)
        self.w_abs_xy = float(w_abs_xy)
        self.w_scale = float(w_scale)
        self.w_shape = float(w_shape)
        self.w_tangent = float(w_tangent)
        self.w_radius = float(w_radius)
        self.w_stage_a_cl = float(w_stage_a_cl)
        self.w_stage_a_rad = float(w_stage_a_rad)
        self.w_stage_a_region = float(w_stage_a_region)
        self.w_match_anchor = float(w_match_anchor)
        self.w_match_score = float(w_match_score)
        self.salience_alpha = float(salience_alpha)
        self.local_radius_min_px = float(local_radius_min_px)
        self.local_radius_len_frac = float(local_radius_len_frac)
        self.w_curv = 0.55
        self.straight_curv_mul = 3.5

        # Orthonormal 32-pt non-DC DCT basis (k = 1..28) & k^0.50 high-frequency weights for scale-invariant anti-waviness
        dct_non_dc = _make_dct_basis(32, 29)[1:29].contiguous()  # (28, 32); index 0 is k=1 linear, 1..27 are k=2..28
        freq_w_hi = torch.arange(2, 29, dtype=torch.float32).pow(0.50)  # (27,) for modes k=2..28
        self.register_buffer("loss_dct_xy", dct_non_dc, persistent=False)
        self.register_buffer("loss_dct_hi_w", freq_w_hi, persistent=False)

    def _compute_gt_salience_weights(self, gt_pts: torch.Tensor) -> torch.Tensor:
        """Gentle ink-salience boost `1 + 0.45 * log(1 + L*r / 30)` in `[1.0, 2.8]` so prominent thick/long
        primary contours never lose priority to thousands of tiny details, while `<15px` lines keep `>=1.0` weight.
        """
        if gt_pts.shape[0] == 0:
            return torch.zeros((0,), device=gt_pts.device, dtype=torch.float32)
        gt_xy = gt_pts[:, :, :2]
        gt_len = (gt_xy[:, 1:, :] - gt_xy[:, :-1, :]).norm(dim=-1).sum(dim=-1)
        gt_r = gt_pts[:, :, 2].mean(dim=-1).clamp_min(0.35)
        w = 1.0 + self.salience_alpha * torch.log1p((gt_len * gt_r) / 30.0)
        return w.clamp(1.0, 2.8)

    @torch.no_grad()
    def _match_layer_single(
        self,
        pred_pts: torch.Tensor,      # (Sv, N, 3) fp32
        exist_logit: torch.Tensor,   # (Sv,) fp32
        anchor_px: torch.Tensor,     # (Sv, 2) fp32
        anchor_sc: torch.Tensor,     # (Sv,) fp32
        gt_pts: torch.Tensor,        # (Kg, N, 3) fp32
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Local radius-bounded orientation-invariant 1-to-1 Hungarian matching with deterministic tie-breaking."""
        device = pred_pts.device
        Sv = pred_pts.shape[0]
        Kg = gt_pts.shape[0]
        if Sv == 0 or Kg == 0:
            return (
                torch.zeros((0,), device=device, dtype=torch.long),
                torch.zeros((0,), device=device, dtype=torch.long),
            )

        gt_xy = gt_pts[:, :, :2]
        m0 = gt_xy.shape[1] // 2 - 1
        m1 = gt_xy.shape[1] // 2
        gt_mid = 0.5 * (gt_xy[:, m0, :] + gt_xy[:, m1, :])
        gt_center = gt_xy.mean(dim=1, keepdim=True)
        gt_shape = gt_xy - gt_center
        gt_len = (gt_xy[:, 1:, :] - gt_xy[:, :-1, :]).norm(dim=-1).sum(dim=-1)
        gt_len_denom = gt_len.clamp_min(6.0)
        gt_log_r = torch.log(gt_pts[:, :, 2].clamp(0.25, 24.0))

        rad_bound = torch.clamp(self.local_radius_len_frac * gt_len, min=self.local_radius_min_px)
        anc_dist = (gt_mid[:, None, :] - anchor_px[None, :, :]).norm(dim=-1)
        in_radius = anc_dist <= rad_bound[:, None]

        no_cand = ~in_radius.any(dim=1)
        if bool(no_cand.any()):
            k_fb = min(4, Sv)
            _, nearest_idx = torch.topk(anc_dist[no_cand], k=k_fb, dim=1, largest=False)
            fb_rows = torch.nonzero(no_cand, as_tuple=True)[0].unsqueeze(1).expand(-1, k_fb)
            in_radius[fb_rows, nearest_idx] = True

        # Prune inactive proposal columns before SciPy Hungarian solver to avoid O(K^3) tie-plateau stalls!
        active_cols = torch.nonzero(in_radius.any(dim=0), as_tuple=True)[0]
        if active_cols.numel() == 0:
            return (
                torch.zeros((0,), device=device, dtype=torch.long),
                torch.zeros((0,), device=device, dtype=torch.long),
            )
        in_rad_sub = in_radius[:, active_cols]

        prob = torch.sigmoid(exist_logit[active_cols]).clamp(1e-6, 1.0 - 1e-6)
        neg_cost = (1.0 - self.focal_alpha) * (prob**self.focal_gamma) * (-torch.log(1.0 - prob))
        pos_cost = self.focal_alpha * ((1.0 - prob) ** self.focal_gamma) * (-torch.log(prob))
        cost_cls = (pos_cost - neg_cost)[None, :] - self.w_match_score * anchor_sc[active_cols][None, :]

        pred_sub = pred_pts[active_cols]
        pred_xy = pred_sub[:, :, :2]
        pred_center = pred_xy.mean(dim=1, keepdim=True)
        pred_shape = pred_xy - pred_center
        pred_log_r = torch.log(pred_sub[:, :, 2].clamp(0.25, 24.0))

        pred_xy_rev = torch.flip(pred_xy, dims=[1])
        pred_shape_rev = torch.flip(pred_shape, dims=[1])
        pred_log_r_rev = torch.flip(pred_log_r, dims=[1])

        anc_dist_sub = anc_dist[:, active_cols]
        anc_norm = torch.clamp(0.12 * gt_len, min=10.0, max=28.0)
        Sv_act = int(active_cols.numel())
        cost_mat = torch.empty((Kg, Sv_act), device=device, dtype=torch.float32)
        g_chunk = 64
        for g0 in range(0, Kg, g_chunk):
            g1 = min(g0 + g_chunk, Kg)
            g_xy_c = gt_xy[g0:g1, None, :, :]
            g_sh_c = gt_shape[g0:g1, None, :, :]
            g_lr_c = gt_log_r[g0:g1, None, :]
            denom_c = gt_len_denom[g0:g1, None]

            abs_f = (g_xy_c - pred_xy[None]).abs().sum(dim=-1).mean(dim=-1) / 16.0
            abs_r = (g_xy_c - pred_xy_rev[None]).abs().sum(dim=-1).mean(dim=-1) / 16.0

            shp_f = (g_sh_c - pred_shape[None]).abs().sum(dim=-1).mean(dim=-1) / denom_c
            shp_r = (g_sh_c - pred_shape_rev[None]).abs().sum(dim=-1).mean(dim=-1) / denom_c

            rad_f = (g_lr_c - pred_log_r[None]).abs().mean(dim=-1)
            rad_r = (g_lr_c - pred_log_r_rev[None]).abs().mean(dim=-1)

            geom_f = self.w_abs_xy * abs_f + self.w_shape * shp_f + self.w_radius * rad_f
            geom_r = self.w_abs_xy * abs_r + self.w_shape * shp_r + self.w_radius * rad_r
            geom_min = torch.minimum(geom_f, geom_r)
            anc_prior = self.w_match_anchor * (anc_dist_sub[g0:g1] / anc_norm[g0:g1, None])
            cost_mat[g0:g1] = self.w_exist * cost_cls + geom_min + anc_prior

        # Distance-sloped out-of-radius penalty (>> max valid cost) prevents O(K^3) flat-plateau stalls in Jonker-Volgenant
        out_of_rad_cost = 1e4 + 0.05 * anc_dist_sub
        gated_cost = torch.where(in_rad_sub, cost_mat, out_of_rad_cost)
        row_ind, col_ind = linear_sum_assignment(gated_cost.cpu().numpy())
        gt_idx = torch.from_numpy(row_ind).to(device=device, dtype=torch.long)
        pr_sub_idx = torch.from_numpy(col_ind).to(device=device, dtype=torch.long)
        valid_match = in_rad_sub[gt_idx, pr_sub_idx]
        return gt_idx[valid_match], active_cols[pr_sub_idx[valid_match]]

    def _matched_stroke_regression_loss(
        self,
        pred_pts: torch.Tensor,                      # (M, N, 3) fp32
        gt_pts: torch.Tensor,                        # (M, N, 3) fp32
        salience_w: torch.Tensor | None = None,      # (M,) fp32
        pred_corner_res: torch.Tensor | None = None, # (M, N, 2) fp32
    ) -> dict[str, torch.Tensor]:
        """Orientation-invariant point/endpoint/Hausdorff + 2nd-diff curvature + E31 4x straight high-DCT suppression."""
        if pred_pts.shape[0] == 0:
            z = pred_pts.sum() * 0.0
            return {
                "loss_abs_xy": z,
                "loss_shape": z,
                "loss_tangent": z,
                "loss_curv": z,
                "loss_radius": z,
                "loss_reg_total": z,
            }

        M, N, _ = gt_pts.shape
        gt_xy = gt_pts[:, :, :2]
        gt_r = gt_pts[:, :, 2].clamp(0.25, 24.0)
        gt_log_r = torch.log(gt_r)
        gt_center = gt_xy.mean(dim=1, keepdim=True)
        gt_rel = gt_xy - gt_center
        gt_scale = torch.sqrt(12.0 * (gt_rel * gt_rel).sum(dim=-1).mean(dim=-1) + 1e-8).clamp(1.5, 2400.0)
        gt_log_scale = torch.log(gt_scale)
        gt_len_denom = (gt_xy[:, 1:, :] - gt_xy[:, :-1, :]).norm(dim=-1).sum(dim=-1).clamp_min(6.0)
        gt_tan = _unit_segment_tangents(gt_xy)

        # Reversal-symmetric straight-GT detection & normal vector (0 <-> N-1 symmetric midpoint origin!)
        g_end_mid = 0.5 * (gt_xy[:, 0:1, :] + gt_xy[:, -1:, :])
        g_chord_vec = gt_xy[:, -1, :] - gt_xy[:, 0, :]
        g_chord_len = g_chord_vec.norm(dim=-1).clamp_min(1e-4)
        g_u = g_chord_vec / g_chord_len.unsqueeze(-1)
        g_n_perp = torch.stack([-g_u[:, 1], g_u[:, 0]], dim=-1)
        g_max_perp = ((gt_xy - g_end_mid) * g_n_perp[:, None, :]).sum(dim=-1).abs().amax(dim=-1)
        is_straight = (
            (g_chord_len >= 10.0) & (g_max_perp <= torch.clamp(0.012 * g_chord_len, min=0.22, max=0.65))
        ).float()
        curv_mul = 1.0 + (self.straight_curv_mul - 1.0) * is_straight  # 4.0x on straight GT, 1.0x on curved/corner GT

        # Raw pixel 2nd finite difference curvature target (NOT divided by stroke length L!)
        gt_d2 = gt_xy[:, 2:, :] - 2.0 * gt_xy[:, 1:-1, :] + gt_xy[:, :-2, :]

        # Orthonormal high-order pixel-DCT target (k = 2..28) when N == 32
        use_dct_sup = N == self.loss_dct_xy.shape[1]
        if use_dct_sup:
            basis_xy = self.loss_dct_xy.to(device=gt_xy.device, dtype=torch.float32)
            hi_w = self.loss_dct_hi_w.to(device=gt_xy.device, dtype=torch.float32)
            gt_dct_hi = torch.einsum("kn,mnc->mkc", basis_xy[1:], gt_rel)  # (M, 27, 2)
        else:
            basis_xy = None
            hi_w = None
            gt_dct_hi = None

        # Reversal-symmetric non-corner vertex mask (0.0 within +-1 vertex of >=16-deg GT bend, 1.0 on smooth/straight)
        cos_turn = (gt_tan[:, 1:, :] * gt_tan[:, :-1, :]).sum(dim=-1)  # (M, N-2)
        is_bend = (cos_turn < 0.961).float()
        corner_vtx = torch.zeros((M, N), device=gt_xy.device, dtype=torch.float32)
        corner_vtx[:, 1:-1] = torch.maximum(corner_vtx[:, 1:-1], is_bend)
        corner_vtx[:, :-2] = torch.maximum(corner_vtx[:, :-2], is_bend)
        corner_vtx[:, 2:] = torch.maximum(corner_vtx[:, 2:], is_bend)
        non_corner_mask = 1.0 - corner_vtx

        def _dir_components(
            p_cur: torch.Tensor,
            cres_cur: torch.Tensor | None,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            p_xy = p_cur[:, :, :2]
            p_r = p_cur[:, :, 2].clamp(0.25, 24.0)
            p_log_r = torch.log(p_r)

            diff_xy = (p_xy - gt_xy).abs()
            pt_l1 = diff_xy.sum(dim=-1).mean(dim=-1) / 8.0
            ep_l1 = 0.5 * (diff_xy[:, 0].sum(dim=-1) + diff_xy[:, -1].sum(dim=-1)) / 8.0
            # Discrete Hausdorff / worst-vertex error directly sharpens >=55-deg corners & tip alignment!
            haus_l1 = (p_xy - gt_xy).norm(dim=-1).amax(dim=-1) / 10.0
            l_abs = 0.55 * pt_l1 + 0.30 * ep_l1 + 0.15 * haus_l1

            p_rel = p_xy - p_xy.mean(dim=1, keepdim=True)
            p_scale = torch.sqrt(12.0 * (p_rel * p_rel).sum(dim=-1).mean(dim=-1) + 1e-8).clamp(1.5, 2400.0)
            l_scl = (torch.log(p_scale) - gt_log_scale).abs()
            l_shp = (p_rel - gt_rel).abs().sum(dim=-1).mean(dim=-1) / gt_len_denom
            p_tan = _unit_segment_tangents(p_xy)
            l_tan = (p_tan - gt_tan).abs().sum(dim=-1).mean(dim=-1)

            # Scale-invariant Smooth-L1 anti-waviness (zero gradient to `log_scale`, and Smooth-L1 beta=0.30px
            # smoothly vanishes once sub-pixel straight so it NEVER starves `grad_clip` or endpoint reach!):
            eff_scale = gt_scale.clamp(max=180.0)
            p_rel_fixed = p_rel * (eff_scale / p_scale).unsqueeze(-1).unsqueeze(-1)
            gt_rel_fixed = gt_rel * (eff_scale / gt_scale).unsqueeze(-1).unsqueeze(-1)
            gt_d2_f = gt_rel_fixed[:, 2:, :] - 2.0 * gt_rel_fixed[:, 1:-1, :] + gt_rel_fixed[:, :-2, :]
            p_d2_f = p_rel_fixed[:, 2:, :] - 2.0 * p_rel_fixed[:, 1:-1, :] + p_rel_fixed[:, :-2, :]
            l_d2 = curv_mul * F.smooth_l1_loss(p_d2_f, gt_d2_f, reduction="none", beta=0.25).sum(dim=-1).mean(dim=-1) / 2.5

            # Self-chord transverse straightness (orthogonal to center, length AND k=1 angle -> zero endpoint shrinkage!)
            pf_mid = 0.5 * (p_rel_fixed[:, 0:1, :] + p_rel_fixed[:, -1:, :])
            pf_ch = (p_rel_fixed[:, -1, :] - p_rel_fixed[:, 0, :]).detach()
            pf_u = pf_ch / pf_ch.norm(dim=-1, keepdim=True).clamp_min(1e-4)
            pf_n = torch.stack([-pf_u[:, 1], pf_u[:, 0]], dim=-1)
            perp_signed = ((p_rel_fixed - pf_mid) * pf_n[:, None, :]).sum(dim=-1)
            perp_huber = F.smooth_l1_loss(perp_signed, torch.zeros_like(perp_signed), reduction="none", beta=0.35)
            l_perp = is_straight * (0.55 * perp_huber.mean(dim=-1) + 0.45 * perp_huber.amax(dim=-1)) / 2.0
            l_curv = l_d2 + l_perp

            if use_dct_sup and basis_xy is not None and hi_w is not None:
                p_dct_hi = torch.einsum("kn,mnc->mkc", basis_xy[1:], p_rel_fixed)
                g_dct_hi = torch.einsum("kn,mnc->mkc", basis_xy[1:], gt_rel_fixed)
                dct_huber = F.smooth_l1_loss(p_dct_hi, g_dct_hi, reduction="none", beta=0.25).sum(dim=-1)
                dct_err = (dct_huber * hi_w[None, :]).mean(dim=-1) / 8.0
                l_curv = l_curv + curv_mul * dct_err

            if cres_cur is not None:
                m0 = N // 2 - 1
                m1 = N // 2
                c_mid = 0.5 * (cres_cur[:, m0 : m0 + 1, :] + cres_cur[:, m1 : m1 + 1, :])
                c_off = cres_cur - c_mid
                l_cres = (c_off.abs().sum(dim=-1) * non_corner_mask).mean(dim=-1) * 0.22
                c_d2 = (c_off[:, 2:, :] - 2.0 * c_off[:, 1:-1, :] + c_off[:, :-2, :]).abs().sum(dim=-1).mean(dim=-1)
                l_curv = l_curv + l_cres + (0.20 * is_straight) * c_d2

            l_rad = 0.5 * (p_r - gt_r).abs().mean(dim=-1) + (p_log_r - gt_log_r).abs().mean(dim=-1)
            return l_abs, l_scl, l_shp, l_tan, l_curv, l_rad

        cres_rev = torch.flip(pred_corner_res, dims=[1]) if pred_corner_res is not None else None
        abs_f, scl_f, shp_f, tan_f, crv_f, rad_f = _dir_components(pred_pts, pred_corner_res)
        abs_r, scl_r, shp_r, tan_r, crv_r, rad_r = _dir_components(torch.flip(pred_pts, dims=[1]), cres_rev)

        tot_f = (
            self.w_abs_xy * abs_f
            + self.w_scale * scl_f
            + self.w_shape * shp_f
            + self.w_tangent * tan_f
            + self.w_curv * crv_f
            + self.w_radius * rad_f
        )
        tot_r = (
            self.w_abs_xy * abs_r
            + self.w_scale * scl_r
            + self.w_shape * shp_r
            + self.w_tangent * tan_r
            + self.w_curv * crv_r
            + self.w_radius * rad_r
        )

        use_rev = tot_r < tot_f
        w_norm = (salience_w / salience_w.mean().clamp_min(1e-4)) if (salience_w is not None and salience_w.numel() > 0) else 1.0
        best_abs = (torch.where(use_rev, abs_r, abs_f) * w_norm).mean()
        best_shp = (torch.where(use_rev, shp_r, shp_f) * w_norm).mean()
        best_tan = (torch.where(use_rev, tan_r, tan_f) * w_norm).mean()
        best_crv = (torch.where(use_rev, crv_r, crv_f) * w_norm).mean()
        best_rad = (torch.where(use_rev, rad_r, rad_f) * w_norm).mean()
        best_tot = (torch.minimum(tot_f, tot_r) * w_norm).mean()

        return {
            "loss_abs_xy": best_abs,
            "loss_shape": best_shp,
            "loss_tangent": best_tan,
            "loss_curv": best_crv,
            "loss_radius": best_rad,
            "loss_reg_total": best_tot,
        }

    def _compute_region_loss(
        self,
        region_logit: torch.Tensor,          # (B, 3, H2, W2) fp32
        s2_valid: torch.Tensor,              # (B, 1, H2, W2) fp32
        gt_beta_full: torch.Tensor | None,   # (B, 1, H, W) fp32 in [0, 1]
        gt_tone_full: torch.Tensor | None,   # (B, 1, H, W) fp32 in [0, 1]
        cl_tgt_s2: torch.Tensor | None = None,  # (B, 1, H2, W2) fp32
    ) -> torch.Tensor:
        """Supervise `/2` 3-class region logits (`0: paper/line`, `1: solid_beta`, `2: screentone`)."""
        B, _, H2, W2 = region_logit.shape
        device = region_logit.device
        beta_s2 = torch.zeros((B, 1, H2, W2), device=device, dtype=torch.float32)
        tone_s2 = torch.zeros((B, 1, H2, W2), device=device, dtype=torch.float32)

        if gt_beta_full is not None:
            ph = H2 * 2 - gt_beta_full.shape[-2]
            pw = W2 * 2 - gt_beta_full.shape[-1]
            bf_p = F.pad(gt_beta_full.float(), (0, max(pw, 0), 0, max(ph, 0)))[:, :, : H2 * 2, : W2 * 2]
            beta_s2 = (F.avg_pool2d(bf_p, kernel_size=2, stride=2) > 0.45).float()

        if gt_tone_full is not None:
            ph = H2 * 2 - gt_tone_full.shape[-2]
            pw = W2 * 2 - gt_tone_full.shape[-1]
            tf_p = F.pad(gt_tone_full.float(), (0, max(pw, 0), 0, max(ph, 0)))[:, :, : H2 * 2, : W2 * 2]
            tone_s2 = (F.avg_pool2d(tf_p, kernel_size=2, stride=2) > 0.30).float() * (1.0 - beta_s2)
            if cl_tgt_s2 is not None:
                # Carve explicit Class-0 (`line`) corridor along all GT strokes so lines drawn on top of
                # screentones / graywashes / 3D shaded surfaces are NEVER labeled as Class-2 (`tone`)!
                cl_corridor = (F.max_pool2d(cl_tgt_s2.float(), kernel_size=3, stride=1, padding=1) > 0.5).float()
                tone_s2 = tone_s2 * (1.0 - cl_corridor)

        # Class 1 (solid_beta) overrides Class 2 (tone); rest is Class 0 (paper/line)
        tgt_cls = torch.zeros((B, H2, W2), device=device, dtype=torch.long)
        tgt_cls = torch.where(tone_s2[:, 0] > 0.5, torch.full_like(tgt_cls, 2), tgt_cls)
        tgt_cls = torch.where(beta_s2[:, 0] > 0.5, torch.ones_like(tgt_cls), tgt_cls)

        ce_map = F.cross_entropy(region_logit, tgt_cls, reduction="none")
        val_2d = s2_valid[:, 0]
        loss_ce = (ce_map * val_2d).sum() / val_2d.sum().clamp_min(16.0)

        probs = F.softmax(region_logit, dim=1) * s2_valid
        dice_loss = torch.zeros((), device=device, dtype=torch.float32)
        for ch_idx, tgt_m in ((1, beta_s2 * s2_valid), (2, tone_s2 * s2_valid)):
            has_m = (tgt_m.sum(dim=(1, 2, 3)) > 1.0).float()
            if bool((has_m > 0.5).any()):
                p_c = probs[:, ch_idx : ch_idx + 1]
                inter = 2.0 * (p_c * tgt_m).sum(dim=(1, 2, 3))
                denom = (p_c + tgt_m).sum(dim=(1, 2, 3)).clamp_min(1.0)
                dice_loss = dice_loss + 0.35 * (((1.0 - inter / denom) * has_m).sum() / has_m.sum().clamp_min(1.0))

        return loss_ce + dice_loss

    def forward(
        self,
        outputs: dict[str, Any],
        gt_strokes_list: list[torch.Tensor],
        gt_beta_mask: torch.Tensor | None = None,
        gt_tone_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute full Stage-A + 6-layer Stage-B deep supervision loss in strict `fp32`."""
        with torch.amp.autocast("cuda", enabled=False):
            cl_logit = outputs["centerline_logit"].float()
            mid_logit = outputs.get("midpoint_logit")
            rad_s2 = outputs["radius_s2_px"].float()
            region_logit = outputs.get("region_logit")
            orig_hw = outputs["orig_hw"]
            anchor_px = outputs["anchor_px"].float()
            anchor_sc = outputs.get("anchor_score", torch.zeros_like(anchor_px[..., 0])).float()
            valid_mask = outputs["query_valid_mask"]
            layer_outputs = outputs["layer_outputs"]
            B = cl_logit.shape[0]
            device = cl_logit.device

            gt_list = [g.to(device=device, dtype=torch.float32) for g in gt_strokes_list]
            sal_list = [self._compute_gt_salience_weights(g) for g in gt_list]
            total_gt = float(sum(g.shape[0] for g in gt_list))
            norm_gt = max(total_gt, float(B))

            cl_tgt, mid_tgt, rad_tgt, s2_valid = build_stage_a_s2_targets(
                gt_list,
                s2_hw=(cl_logit.shape[-2], cl_logit.shape[-1]),
                orig_hw=orig_hw,
                device=device,
            )
            cl_focal_map = _sigmoid_focal_loss(cl_logit, cl_tgt, alpha=self.focal_alpha, gamma=2.0)
            n_pos_s2 = (cl_tgt * s2_valid).sum().clamp_min(16.0)
            loss_cl_focal = (cl_focal_map * s2_valid).sum() / n_pos_s2

            cl_prob = torch.sigmoid(cl_logit) * s2_valid
            dice_inter = 2.0 * (cl_prob * cl_tgt).sum(dim=(1, 2, 3))
            dice_denom = (cl_prob + cl_tgt).sum(dim=(1, 2, 3)).clamp_min(1.0)
            has_cl = (cl_tgt.sum(dim=(1, 2, 3)) > 0.5).float()
            loss_cl_dice = ((1.0 - dice_inter / dice_denom) * has_cl).sum() / has_cl.sum().clamp_min(1.0)
            loss_stage_a_cl = loss_cl_focal + 0.5 * loss_cl_dice

            if mid_logit is not None:
                mid_l_f = mid_logit.float()
                mid_p = torch.sigmoid(mid_l_f).clamp(1e-6, 1.0 - 1e-6)
                is_mp = (mid_tgt >= 0.72).float()
                pos_m = -((1.0 - mid_p) ** 2.0) * torch.log(mid_p) * is_mp
                neg_m = -((1.0 - mid_tgt) ** 3.0) * (mid_p ** 2.0) * torch.log(1.0 - mid_p) * (1.0 - is_mp)
                n_mp = (is_mp * s2_valid).sum().clamp_min(8.0)
                loss_mid_focal = ((pos_m + neg_m) * s2_valid).sum() / n_mp
                mp_masked = mid_p * s2_valid
                m_inter = 2.0 * (mp_masked * mid_tgt).sum(dim=(1, 2, 3))
                m_denom = (mp_masked + mid_tgt).sum(dim=(1, 2, 3)).clamp_min(1.0)
                loss_mid_dice = ((1.0 - m_inter / m_denom) * has_cl).sum() / has_cl.sum().clamp_min(1.0)
                loss_stage_a_cl = loss_stage_a_cl + 0.85 * (loss_mid_focal + 0.4 * loss_mid_dice)

            cl_pos_mask = (cl_tgt > 0.5) & (rad_tgt >= 0.25)
            if bool(cl_pos_mask.any()):
                pr_r_pos = rad_s2[cl_pos_mask].clamp(0.25, 24.0)
                gt_r_pos = rad_tgt[cl_pos_mask].clamp(0.25, 24.0)
                loss_stage_a_rad = 0.5 * (pr_r_pos - gt_r_pos).abs().mean() + (
                    torch.log(pr_r_pos) - torch.log(gt_r_pos)
                ).abs().mean()
            else:
                loss_stage_a_rad = rad_s2.sum() * 0.0

            if region_logit is not None:
                loss_stage_a_reg = self._compute_region_loss(
                    region_logit.float(), s2_valid, gt_beta_mask, gt_tone_mask, cl_tgt_s2=cl_tgt
                )
            else:
                loss_stage_a_reg = cl_logit.sum() * 0.0

            n_layers = len(layer_outputs)
            raw_lw = [0.5 + 1.2 * (float(li) / float(max(n_layers - 1, 1))) for li in range(n_layers)]
            lw_sum = sum(raw_lw)
            layer_weights = [w * float(n_layers) / lw_sum for w in raw_lw]

            acc_exist = torch.zeros((), device=device, dtype=torch.float32)
            acc_reg = torch.zeros((), device=device, dtype=torch.float32)
            last_metrics: dict[str, float] = {}

            for li, l_out in enumerate(layer_outputs):
                lw = layer_weights[li]
                l_pts = l_out["pts_px"].float()
                l_exist = l_out["exist_logit"].float()
                l_cres = l_out.get("corner_res_px")
                l_cres_f = l_cres.float() if l_cres is not None else None

                exist_sum = torch.zeros((), device=device, dtype=torch.float32)
                matched_preds: list[torch.Tensor] = []
                matched_cres: list[torch.Tensor] = []
                matched_gts: list[torch.Tensor] = []
                matched_sals: list[torch.Tensor] = []

                for b in range(B):
                    vm = valid_mask[b]
                    if not bool(vm.any()):
                        exist_sum = exist_sum + l_exist[b].sum() * 0.0
                        continue

                    p_b = l_pts[b, vm]
                    e_b = l_exist[b, vm]
                    a_b = anchor_px[b, vm]
                    sc_b = anchor_sc[b, vm]
                    g_b = gt_list[b]
                    sal_b = sal_list[b]

                    gt_idx, pr_idx = self._match_layer_single(p_b, e_b, a_b, sc_b, g_b)
                    tgt_e = torch.zeros_like(e_b)
                    w_e = torch.ones_like(e_b)
                    if pr_idx.numel() > 0:
                        m_gt = g_b[gt_idx]
                        # Soften negative penalty ONLY on co-converged intra-tube clones (using top-4 curve-distance
                        # disambiguation + chord-angle guard so X-crossing lines at shared midpoints never collide!)
                        with torch.no_grad():
                            p_xy = p_b[:, :, :2]
                            g_xy_m = m_gt[:, :, :2]
                            mid0 = p_xy.shape[1] // 2 - 1
                            mid1 = p_xy.shape[1] // 2
                            p_mid = 0.5 * (p_xy[:, mid0] + p_xy[:, mid1])
                            g_mid = 0.5 * (g_xy_m[:, mid0] + g_xy_m[:, mid1])
                            k_cand = min(4, g_xy_m.shape[0])
                            _, cand_m = torch.topk((p_mid[:, None, :] - g_mid[None, :, :]).norm(dim=-1), k=k_cand, dim=1, largest=False)
                            g_cand = g_xy_m[cand_m]  # (Sv, k_cand, N, 2)
                            df_k = (p_xy[:, None] - g_cand).norm(dim=-1).mean(dim=-1)
                            dr_k = (torch.flip(p_xy, dims=[1])[:, None] - g_cand).norm(dim=-1).mean(dim=-1)
                            best_k = torch.argmin(torch.minimum(df_k, dr_k), dim=1)
                            near_m = cand_m.gather(1, best_k.unsqueeze(1)).squeeze(1)

                            g_near = g_xy_m[near_m]
                            r_near = m_gt[near_m, :, 2].mean(dim=-1)
                            l_near = (g_near[:, 1:] - g_near[:, :-1]).norm(dim=-1).sum(dim=-1)
                            df_c = (p_xy - g_near).norm(dim=-1)
                            dr_c = (torch.flip(p_xy, dims=[1]) - g_near).norm(dim=-1)
                            mf_c, mr_c = df_c.mean(dim=-1), dr_c.mean(dim=-1)
                            dm_c = torch.minimum(mf_c, mr_c)
                            dep_c = torch.where(
                                mr_c < mf_c,
                                torch.maximum(dr_c[:, 0], dr_c[:, -1]),
                                torch.maximum(df_c[:, 0], df_c[:, -1]),
                            )
                            p_ch = p_xy[:, -1] - p_xy[:, 0]
                            g_ch = g_near[:, -1] - g_near[:, 0]
                            p_cl = p_ch.norm(dim=-1)
                            g_cl = g_ch.norm(dim=-1)
                            cos_ch = ((p_ch * g_ch).sum(dim=-1) / (p_cl * g_cl).clamp_min(1e-4)).abs()
                            angle_ok = (p_cl < 18.0) | (g_cl < 18.0) | (cos_ch >= 0.986)

                            thr_mc = torch.clamp(torch.maximum(0.80 * r_near, 0.020 * l_near), min=2.2, max=6.0)
                            thr_epc = torch.clamp(torch.maximum(1.60 * r_near, 0.075 * l_near), min=5.0, max=20.0)
                            is_clone = (dm_c <= thr_mc) & (dep_c <= thr_epc) & angle_ok
                            # With Tube-Containment Sub-Clone Filter active in `merge_converged_curve_clusters`
                            # (`thick_mult = 1.069x`), keep Layer 4..5 clone penalty gentle (0.35..0.45) so 500..600px
                            # thick closed arcs (e.g. b47 cushion, m465 bold hair) stay cleanly above p >= 0.55!
                            clone_sched = (0.15, 0.15, 0.15, 0.25, 0.35, 0.45)
                            clone_w = clone_sched[min(li, len(clone_sched) - 1)]
                            w_e = torch.where(is_clone, torch.full_like(w_e, clone_w), w_e)

                        tgt_e[pr_idx] = 1.0
                        w_e[pr_idx] = sal_b[gt_idx]
                        matched_preds.append(p_b[pr_idx])
                        if l_cres_f is not None:
                            matched_cres.append(l_cres_f[b, vm][pr_idx])
                        matched_gts.append(m_gt)
                        matched_sals.append(sal_b[gt_idx])

                    fl_e = _sigmoid_focal_loss(e_b, tgt_e, alpha=self.focal_alpha, gamma=self.focal_gamma)
                    exist_sum = exist_sum + (fl_e * w_e).sum()

                l_loss_exist = self.w_exist * (exist_sum / norm_gt)
                if matched_preds:
                    reg_dict = self._matched_stroke_regression_loss(
                        torch.cat(matched_preds, dim=0),
                        torch.cat(matched_gts, dim=0),
                        salience_w=torch.cat(matched_sals, dim=0),
                        pred_corner_res=torch.cat(matched_cres, dim=0) if matched_cres else None,
                    )
                else:
                    z = l_pts.sum() * 0.0
                    reg_dict = {
                        "loss_abs_xy": z,
                        "loss_shape": z,
                        "loss_tangent": z,
                        "loss_curv": z,
                        "loss_radius": z,
                        "loss_reg_total": z,
                    }

                acc_exist = acc_exist + lw * l_loss_exist
                acc_reg = acc_reg + lw * reg_dict["loss_reg_total"]

                if li == n_layers - 1:
                    last_metrics = {
                        "exist_final": float(l_loss_exist.detach().item()),
                        "abs_xy_px": float((reg_dict["loss_abs_xy"].detach() * 8.0).item()),
                        "shape_l1": float(reg_dict["loss_shape"].detach().item()),
                        "tangent_l1": float(reg_dict["loss_tangent"].detach().item()),
                        "curv_loss": float(reg_dict["loss_curv"].detach().item()),
                        "radius_loss": float(reg_dict["loss_radius"].detach().item()),
                        "n_matched": int(sum(t.shape[0] for t in matched_preds)),
                    }

            mean_exist = acc_exist / float(n_layers)
            mean_reg = acc_reg / float(n_layers)
            total_loss = (
                mean_exist
                + mean_reg
                + self.w_stage_a_cl * loss_stage_a_cl
                + self.w_stage_a_rad * loss_stage_a_rad
                + self.w_stage_a_region * loss_stage_a_reg
            )

            stats = {
                "loss_total": float(total_loss.detach().item()),
                "loss_exist": float(mean_exist.detach().item()),
                "loss_reg": float(mean_reg.detach().item()),
                "loss_stage_a_cl": float(loss_stage_a_cl.detach().item()),
                "loss_stage_a_rad": float(loss_stage_a_rad.detach().item()),
                "loss_stage_a_reg": float(loss_stage_a_reg.detach().item()),
                **last_metrics,
            }
            return total_loss, stats
