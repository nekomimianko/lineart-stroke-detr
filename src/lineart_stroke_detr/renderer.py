"""GPU-vectorized deterministic and differentiable SDF capsule stroke renderer (§4, v3 arbitrary HxW).

Isotropic Coordinate Convention (v3 Variable Resolution):
- For canvas (H, W) with long side L = max(H, W), pixel size dx = 2.0 / L:
  - x spans [-W/L, +W/L], y spans [-H/L, +H/L] (when H == W, identical to [-1, 1]^2!).
  - Stroke radius r is relative to long side L (geometric radius = 2.0 * r, pixel radius = r * L).
- Supports fast GPU AABB tile-culling at high resolutions (512px..2048px) and optional local
  crop-box differentiable rendering for native 1024px-2048px Soft-IoU supervision.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import torch.utils.checkpoint


def _make_grid(
    resolution: int,
    device: torch.device,
    dtype: torch.dtype,
    hw: tuple[int, int] | None = None,
    crop_box: tuple[float, float, float, float] | None = None,  # (x0, x1, y0, y1) in isotropic coords
) -> torch.Tensor:
    """Return pixel center grid of shape (H, W, 2) in isotropic coordinates."""
    if crop_box is not None:
        H, W = hw if hw is not None else (resolution, resolution)
        x0, x1, y0, y1 = crop_box
        step_x = (x1 - x0) / W
        step_y = (y1 - y0) / H
        xs = torch.linspace(x0 + 0.5 * step_x, x1 - 0.5 * step_x, W, device=device, dtype=dtype)
        ys = torch.linspace(y0 + 0.5 * step_y, y1 - 0.5 * step_y, H, device=device, dtype=dtype)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        return torch.stack([xx, yy], dim=-1)

    H, W = hw if hw is not None else (resolution, resolution)
    L = float(max(H, W))
    step = 2.0 / L
    ax = W / L
    ay = H / L
    xs = torch.linspace(-ax + 0.5 * step, ax - 0.5 * step, W, device=device, dtype=dtype)
    ys = torch.linspace(-ay + 0.5 * step, ay - 0.5 * step, H, device=device, dtype=dtype)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([xx, yy], dim=-1)


def _capsule_chunk_sdf(
    grid_flat: torch.Tensor,  # (P, 2)
    pts: torch.Tensor,        # (B, C, N, 3)
    min_radius: float = 0.0,  # smooth radius floor in relative-width units (0 = exact)
) -> torch.Tensor:
    """Compute per-stroke minimum signed distance (B, C, P) for a chunk of C strokes."""
    a = pts[:, :, :-1, :2]
    b = pts[:, :, 1:, :2]
    r_raw_a = pts[:, :, :-1, 2].clamp(min=1e-4, max=0.5)
    r_raw_b = pts[:, :, 1:, 2].clamp(min=1e-4, max=0.5)
    if min_radius > 0.0:
        m2 = float(min_radius) ** 2
        r_raw_a = torch.sqrt(r_raw_a * r_raw_a + m2)
        r_raw_b = torch.sqrt(r_raw_b * r_raw_b + m2)
    ra = 2.0 * r_raw_a
    rb = 2.0 * r_raw_b

    ab = b - a
    ab_len2 = (ab * ab).sum(dim=-1).clamp_min(1e-8)

    pa = grid_flat[None, None, None, :, :] - a[:, :, :, None, :]
    t = ((pa * ab[:, :, :, None, :]).sum(dim=-1) / ab_len2[:, :, :, None]).clamp(0.0, 1.0)
    diff = pa - t[..., None] * ab[:, :, :, None, :]
    dist = (diff * diff).sum(dim=-1).clamp_min(1e-10).sqrt()
    r = ra[:, :, :, None] + t * (rb - ra)[:, :, :, None]
    sdf = dist - r
    return sdf.amin(dim=2)


@torch.no_grad()
def _flat_stroke_sdf_to_grid(
    grid_flat: torch.Tensor,   # (P, 2) float32
    pts_flat: torch.Tensor,    # (M_act, N, 3) float32
) -> torch.Tensor:
    """Compute per-stroke min SDF (M_act, P) for a flat chunk of active strokes."""
    a = pts_flat[:, :-1, :2]
    b = pts_flat[:, 1:, :2]
    ra = 2.0 * pts_flat[:, :-1, 2].clamp(min=1e-4, max=0.5)
    rb = 2.0 * pts_flat[:, 1:, 2].clamp(min=1e-4, max=0.5)

    ab = b - a
    ab_len2 = (ab * ab).sum(dim=-1).clamp_min(1e-8)

    pa = grid_flat[None, None, :, :] - a[:, :, None, :]
    t = ((pa * ab[:, :, None, :]).sum(dim=-1) / ab_len2[:, :, None]).clamp(0.0, 1.0)
    diff = pa - t[..., None] * ab[:, :, None, :]
    dist = (diff * diff).sum(dim=-1).clamp_min(1e-10).sqrt()
    r = ra[:, :, None] + t * (rb - ra)[:, :, None]
    return (dist - r).amin(dim=1)


@torch.no_grad()
def render_strokes_deterministic(
    points: torch.Tensor,          # (B, S, N, 3)
    alpha: torch.Tensor | None = None,  # (B, S) in [0, 1]
    resolution: int = 256,
    mode: str = "aa",              # "aa" (anti-aliased [0, 1]) or "hard" (binary {0, 1})
    stroke_chunk: int = 64,
    pixel_chunk: int = 8192,
    point_stride: int = 1,
    hw: tuple[int, int] | None = None,
    tile_size: int = 64,
) -> torch.Tensor:
    """Fast GPU rasterizer supporting arbitrary (H, W) with AABB tile-culling at high resolutions.

    Returns tensor of shape (B, 1, H, W) in [0, 1].
    """
    device = points.device
    dtype = torch.float32
    pts = points.to(dtype)
    if point_stride > 1 and pts.shape[2] > 4:
        idx = list(range(0, pts.shape[2] - 1, point_stride)) + [pts.shape[2] - 1]
        pts = pts[:, :, idx, :]

    H, W = hw if hw is not None else (resolution, resolution)
    B, S, N, _ = pts.shape
    if alpha is None:
        alpha_t = torch.ones((B, S), device=device, dtype=dtype)
    else:
        alpha_t = alpha.to(device=device, dtype=dtype)

    thresh = 0.5 if mode == "hard" else 1e-4
    active_b, active_s = torch.nonzero(alpha_t > thresh, as_tuple=True)
    if len(active_b) == 0:
        return torch.zeros((B, 1, H, W), device=device, dtype=dtype)

    act_pts = pts[active_b, active_s]        # (M_act, N, 3)
    act_alpha = alpha_t[active_b, active_s]  # (M_act,)
    M_act = act_pts.shape[0]

    grid_2d = _make_grid(resolution, device=device, dtype=dtype, hw=(H, W))  # (H, W, 2)
    pixel_size = 2.0 / float(max(H, W))

    # Fast AABB tile-culled path for high resolutions (512px..2048px): 5x-20x faster with identical pixels!
    if H * W > 256 * 256 and tile_size > 0:
        import numpy as np

        margin = 2.0 * act_pts[:, :, 2].amax(dim=1).clamp(min=1e-4, max=0.5) + pixel_size * 1.5
        s_box = torch.stack(
            [
                act_pts[:, :, 0].amin(dim=1) - margin,
                act_pts[:, :, 0].amax(dim=1) + margin,
                act_pts[:, :, 1].amin(dim=1) - margin,
                act_pts[:, :, 1].amax(dim=1) + margin,
            ],
            dim=0,
        ).cpu().numpy()
        s_xmin, s_xmax, s_ymin, s_ymax = s_box[0], s_box[1], s_box[2], s_box[3]

        out_2d = torch.zeros((B, H, W), device=device, dtype=dtype)
        for y0 in range(0, H, tile_size):
            y1 = min(y0 + tile_size, H)
            ty_min = (y0 + 0.5 - 0.5 * H) * pixel_size - pixel_size
            ty_max = (y1 - 0.5 - 0.5 * H) * pixel_size + pixel_size
            y_overlap = (s_ymax >= ty_min) & (s_ymin <= ty_max)
            if not np.any(y_overlap):
                continue
            for x0 in range(0, W, tile_size):
                x1 = min(x0 + tile_size, W)
                tx_min = (x0 + 0.5 - 0.5 * W) * pixel_size - pixel_size
                tx_max = (x1 - 0.5 - 0.5 * W) * pixel_size + pixel_size
                hit_np = np.flatnonzero(y_overlap & (s_xmax >= tx_min) & (s_xmin <= tx_max))
                if len(hit_np) == 0:
                    continue
                hit_idx = torch.from_numpy(hit_np).to(device=device, dtype=torch.long)

                g_tile = grid_2d[y0:y1, x0:x1].reshape(-1, 2)
                Pc = g_tile.shape[0]
                t_pts = act_pts[hit_idx]
                t_alp = act_alpha[hit_idx]
                t_b = active_b[hit_idx]
                Mt = len(hit_idx)

                if mode == "hard":
                    min_sdf = torch.full((B, Pc), 1e6, device=device, dtype=dtype)
                    for m0 in range(0, Mt, stroke_chunk):
                        m1 = min(m0 + stroke_chunk, Mt)
                        sdf = _flat_stroke_sdf_to_grid(g_tile, t_pts[m0:m1])
                        b_idx = t_b[m0:m1][:, None].expand(-1, Pc)
                        min_sdf.scatter_reduce_(0, b_idx, sdf, reduce="amin", include_self=True)
                    out_2d[:, y0:y1, x0:x1] = (min_sdf <= 0.0).to(dtype).reshape(B, y1 - y0, x1 - x0)
                else:
                    max_cov = torch.zeros((B, Pc), device=device, dtype=dtype)
                    for m0 in range(0, Mt, stroke_chunk):
                        m1 = min(m0 + stroke_chunk, Mt)
                        sdf = _flat_stroke_sdf_to_grid(g_tile, t_pts[m0:m1])
                        cov = (0.5 - sdf / pixel_size).clamp(0.0, 1.0) * t_alp[m0:m1, None]
                        b_idx = t_b[m0:m1][:, None].expand(-1, Pc)
                        max_cov.scatter_reduce_(0, b_idx, cov, reduce="amax", include_self=True)
                    out_2d[:, y0:y1, x0:x1] = max_cov.reshape(B, y1 - y0, x1 - x0)

        return out_2d.unsqueeze(1)

    # Standard flat chunked path (256x256 and below)
    grid = grid_2d.reshape(-1, 2)
    P = grid.shape[0]
    out = torch.zeros((B, P), device=device, dtype=dtype)

    for p0 in range(0, P, pixel_chunk):
        p1 = min(p0 + pixel_chunk, P)
        g_chunk = grid[p0:p1]
        Pc = p1 - p0
        if mode == "hard":
            min_sdf = torch.full((B, Pc), 1e6, device=device, dtype=dtype)
            for m0 in range(0, M_act, stroke_chunk):
                m1 = min(m0 + stroke_chunk, M_act)
                sdf = _flat_stroke_sdf_to_grid(g_chunk, act_pts[m0:m1])
                b_idx = active_b[m0:m1][:, None].expand(-1, Pc)
                min_sdf.scatter_reduce_(0, b_idx, sdf, reduce="amin", include_self=True)
            out[:, p0:p1] = (min_sdf <= 0.0).to(dtype)
        else:
            max_cov = torch.zeros((B, Pc), device=device, dtype=dtype)
            for m0 in range(0, M_act, stroke_chunk):
                m1 = min(m0 + stroke_chunk, M_act)
                sdf = _flat_stroke_sdf_to_grid(g_chunk, act_pts[m0:m1])
                cov = (0.5 - sdf / pixel_size).clamp(0.0, 1.0) * act_alpha[m0:m1, None]
                b_idx = active_b[m0:m1][:, None].expand(-1, Pc)
                max_cov.scatter_reduce_(0, b_idx, cov, reduce="amax", include_self=True)
            out[:, p0:p1] = max_cov

    return out.reshape(B, 1, H, W)


def render_strokes_soft(
    points: torch.Tensor,          # (B, S, N, 3)
    alpha: torch.Tensor,           # (B, S) in [0, 1]
    resolution: int = 64,
    softness: float = 1.0,
    min_radius: float = 0.0,       # smooth floor in r_rel units to prevent sub-pixel fine-line collapse
    point_stride: int = 2,
    stroke_chunk: int = 8,
    return_sum_occ: bool = False,
    hw: tuple[int, int] | None = None,
    crop_box: tuple[float, float, float, float] | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Differentiable SDF-based soft stroke renderer supporting arbitrary (H, W) and local crop boxes."""
    device = points.device
    dtype = points.dtype
    pts = points
    if point_stride > 1 and pts.shape[2] > 4:
        idx = list(range(0, pts.shape[2] - 1, point_stride)) + [pts.shape[2] - 1]
        pts = pts[:, :, idx, :]

    H, W = hw if hw is not None else (resolution, resolution)
    B, S, _, _ = pts.shape
    grid_flat = _make_grid(resolution, device=device, dtype=dtype, hw=(H, W), crop_box=crop_box).reshape(-1, 2)
    P = grid_flat.shape[0]
    if crop_box is not None:
        pixel_size = max((crop_box[1] - crop_box[0]) / W, (crop_box[3] - crop_box[2]) / H)
    else:
        pixel_size = 2.0 / float(max(H, W))
    tau = max(softness * pixel_size, 1e-4)

    log_bg = torch.zeros((B, P), device=device, dtype=torch.float32)
    sum_occ = torch.zeros((B, P), device=device, dtype=torch.float32) if return_sum_occ else None
    do_ckpt = torch.is_grad_enabled() and (points.requires_grad or alpha.requires_grad) and (S > stroke_chunk)

    def _chunk_acc(p_sub: torch.Tensor, a_sub: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        sdf = _capsule_chunk_sdf(grid_flat, p_sub, min_radius=min_radius).float()
        cov = torch.sigmoid(-sdf / tau)
        occ = (a_sub.float()[:, :, None] * cov).clamp(0.0, 1.0 - 1e-5)
        return torch.log1p(-occ).sum(dim=1), occ.sum(dim=1)

    for s0 in range(0, S, stroke_chunk):
        s1 = min(s0 + stroke_chunk, S)
        if do_ckpt:
            d_log, d_occ = torch.utils.checkpoint.checkpoint(
                _chunk_acc, pts[:, s0:s1], alpha[:, s0:s1], use_reentrant=False
            )
        else:
            d_log, d_occ = _chunk_acc(pts[:, s0:s1], alpha[:, s0:s1])
        log_bg = log_bg + d_log
        if sum_occ is not None:
            sum_occ = sum_occ + d_occ

    img = (1.0 - torch.exp(log_bg.clamp(min=-30.0))).clamp(0.0, 1.0).reshape(B, 1, H, W)
    if sum_occ is not None:
        return img, sum_occ.reshape(B, 1, H, W)
    return img


def overdraw_penalty_loss(
    sum_occ: torch.Tensor,
    target_img: torch.Tensor,
    gt_sum_occ: torch.Tensor | None = None,
    margin: float = 1.15,
) -> torch.Tensor:
    """Penalize stacking excess duplicate strokes on the same pixels (normalized by target ink area)."""
    if sum_occ.shape[-2:] != target_img.shape[-2:]:
        target_img = F.interpolate(target_img.float(), size=sum_occ.shape[-2:], mode="area")
    if gt_sum_occ is not None:
        ceiling = torch.maximum(gt_sum_occ.detach().float() + 0.12, torch.tensor(margin, device=sum_occ.device))
    else:
        ceiling = margin
    excess = F.relu(sum_occ.float() - ceiling).flatten(1).sum(dim=1)
    ink_area = target_img.float().flatten(1).sum(dim=1).clamp_min(16.0)
    return excess / ink_area


def soft_iou_loss(
    pred_img: torch.Tensor,
    target_img: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Per-sample continuous Tanimoto Soft-IoU + Squared-Dice + L1 loss (unique min=0 at pred==target)."""
    if pred_img.shape[-2:] != target_img.shape[-2:]:
        target_img = F.interpolate(target_img.float(), size=pred_img.shape[-2:], mode="area")
    p = pred_img.float().flatten(1)
    t = target_img.float().flatten(1)

    inter = (p * t).sum(dim=1)
    p2 = (p * p).sum(dim=1)
    t2 = (t * t).sum(dim=1)
    iou = (inter + eps) / (p2 + t2 - inter + eps)

    dice = (2.0 * inter + eps) / (p2 + t2 + eps)
    l1 = (p - t).abs().mean(dim=1)

    return (1.0 - iou) + 0.5 * (1.0 - dice) + 0.5 * l1


@torch.no_grad()
def render_manga_composite(
    points: torch.Tensor,          # (B, S, N, 3) isotropic coords
    mask: torch.Tensor,            # (B, S) float/bool active primitives
    prim_type: torch.Tensor,       # (B, S) long in {0=line, 1=beta_edge, 2=detail, 3=fill_solid, 4=fill_tone}
    fill_gray: torch.Tensor,       # (B, S) float in [0, 1] (0=white hole, 0.1..0.9=tone, 1.0=black fill/ink)
    hw: tuple[int, int] = (1024, 1024),
    mode: str = "aa",
    return_layers: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Composite manga renderer: Tone fills -> Solid black fills -> White holes -> Variable-radius strokes.

    Returns ink intensity tensor `(B, 1, H, W)` in `[0, 1]` (0=white paper, 1=solid black ink), matching
    `pen-trace/docs/schema.md` compositing order!
    """
    import numpy as np
    from PIL import Image, ImageDraw

    B, S, N, _ = points.shape
    H, W = hw
    L = float(max(H, W))
    device = points.device

    # 1. Rasterize fill polygons (tone & solid beta + white holes) via PIL (~2-4ms per image)
    pts_cpu = points.detach().float().cpu().numpy()
    msk_cpu = (mask.detach().float() > 0.5).cpu().numpy()
    pt_cpu = prim_type.detach().long().cpu().numpy()
    fg_cpu = fill_gray.detach().float().clamp(0.0, 1.0).cpu().numpy()

    tone_arr = np.zeros((B, 1, H, W), dtype=np.float32)
    beta_arr = np.zeros((B, 1, H, W), dtype=np.float32)
    fill_arr = np.zeros((B, 1, H, W), dtype=np.float32)

    stride = max(1, N // 32)
    for b in range(B):
        act = np.flatnonzero(msk_cpu[b])
        if len(act) == 0:
            continue
        has_fill = np.any(pt_cpu[b, act] >= 3)
        if not has_fill:
            continue

        im_fill = Image.new("L", (W, H), 0)
        dr_fill = ImageDraw.Draw(im_fill)
        im_tone = Image.new("L", (W, H), 0) if return_layers else None
        dr_tone = ImageDraw.Draw(im_tone) if im_tone is not None else None
        im_beta = Image.new("L", (W, H), 0) if return_layers else None
        dr_beta = ImageDraw.Draw(im_beta) if im_beta is not None else None

        def _poly_px(idx_s: int) -> list[tuple[float, float]]:
            arr = pts_cpu[b, idx_s, ::stride, :2]
            xs = arr[:, 0] * (0.5 * L) + 0.5 * W - 0.5
            ys = arr[:, 1] * (0.5 * L) + 0.5 * H - 0.5
            return [(float(x), float(y)) for x, y in zip(xs, ys)]

        # Order: Tone outer -> Tone holes -> Black solid fills -> Black holes
        tone_ids = act[pt_cpu[b, act] == 4]
        for is_hole in (False, True):
            for s_i in tone_ids:
                g = float(fg_cpu[b, s_i])
                if (g < 0.05) != is_hole:
                    continue
                poly = _poly_px(int(s_i))
                if len(poly) < 3:
                    continue
                val = 0 if is_hole else int(round(g * 255.0))
                dr_fill.polygon(poly, fill=val)
                if dr_tone is not None:
                    dr_tone.polygon(poly, fill=val)

        solid_ids = act[pt_cpu[b, act] == 3]
        for is_hole in (False, True):
            for s_i in solid_ids:
                g = float(fg_cpu[b, s_i])
                if (g < 0.5) != is_hole:
                    continue
                poly = _poly_px(int(s_i))
                if len(poly) < 3:
                    continue
                val = 0 if is_hole else 255
                dr_fill.polygon(poly, fill=val)
                if dr_beta is not None:
                    dr_beta.polygon(poly, fill=val)

        fill_arr[b, 0] = np.asarray(im_fill, dtype=np.float32) / 255.0
        if im_tone is not None:
            tone_arr[b, 0] = np.asarray(im_tone, dtype=np.float32) / 255.0
        if im_beta is not None:
            beta_arr[b, 0] = np.asarray(im_beta, dtype=np.float32) / 255.0

    fill_t = torch.from_numpy(fill_arr).to(device=device, dtype=torch.float32)

    # 2. Variable-radius strokes (prim_type in {0, 1, 2}) rendered on GPU on top of fills
    stroke_msk = mask.float() * (prim_type <= 2).float()
    if float(stroke_msk.sum().item()) > 0.0:
        stroke_t = render_strokes_deterministic(
            points, stroke_msk, hw=(H, W), mode=mode, stroke_chunk=128, point_stride=2, tile_size=128,
        )
    else:
        stroke_t = torch.zeros((B, 1, H, W), device=device, dtype=torch.float32)

    comp_t = torch.maximum(fill_t, stroke_t)
    if return_layers:
        return (
            comp_t,
            stroke_t,
            torch.from_numpy(beta_arr).to(device=device, dtype=torch.float32),
            torch.from_numpy(tone_arr).to(device=device, dtype=torch.float32),
        )
    return comp_t
