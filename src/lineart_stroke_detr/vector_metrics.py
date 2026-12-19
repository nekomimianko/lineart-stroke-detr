"""True Vector-Structure Evaluation Metrics for Vectorizer v6.

Exposes the structural failure modes that dilated pixel F1@2px previously hid:
1. Exact GPU point-to-polyline-segment distances (`gt -> pred` and `pred -> gt`).
2. Multi-scale fine-detail recall stratified by GT stroke arc length:
   - `detail_recall_short` (`L_gt < 15px`): % of GT strokes with >=75% of centerline within 1.5px of pred segments
   - `detail_recall_mid`   (`15px <= L_gt < 60px`)
   - `detail_recall_long`  (`L_gt >= 60px`)
3. Thick-line multiplicity (`r_gt >= 2.2px`):
   - `thick_multiplicity`: ratio of total assigned in-tube predicted strokes to covered thick GT strokes
   - `longitudinal_splits` vs `parallel_overlap_doubles` via projected arc-interval overlap >= 0.35
4. Strict 1-to-1 Hungarian stroke matching (`prec_1to1`, `rec_1to1`, `f1_1to1`, `width_rel_err`)
   requiring orientation-invariant mean point distance <= max(2.0px, 0.6 * r_gt).
5. Pixel-level `strict_iou`, `f1_1px`, `f1_2px` via `render_strokes_deterministic`.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
import torch.nn.functional as F

from lineart_stroke_detr.renderer import render_strokes_deterministic


def pts_px_to_iso_torch(pts_px: torch.Tensor, hw: tuple[int, int]) -> torch.Tensor:
    """Convert pixel-space stroke points `(..., N, 3)` `(x_px, y_px, r_px)` to renderer isotropic coords."""
    H, W = int(hw[0]), int(hw[1])
    L = float(max(H, W))
    x_iso = (pts_px[..., 0] + 0.5 - 0.5 * W) * (2.0 / L)
    y_iso = (pts_px[..., 1] + 0.5 - 0.5 * H) * (2.0 / L)
    r_iso = pts_px[..., 2] / L
    return torch.stack([x_iso, y_iso, r_iso], dim=-1)


def pts_iso_to_px_torch(pts_iso: torch.Tensor, hw: tuple[int, int]) -> torch.Tensor:
    """Convert renderer isotropic stroke points `(..., N, 3)` back to pixel coordinates `(x_px, y_px, r_px)`."""
    H, W = int(hw[0]), int(hw[1])
    L = float(max(H, W))
    x_px = pts_iso[..., 0] * (0.5 * L) + 0.5 * W - 0.5
    y_px = pts_iso[..., 1] * (0.5 * L) + 0.5 * H - 0.5
    r_px = pts_iso[..., 2] * L
    return torch.stack([x_px, y_px, r_px], dim=-1)


def _to_pts_tensor(pts: np.ndarray | torch.Tensor, device: torch.device) -> torch.Tensor:
    if isinstance(pts, np.ndarray):
        t = torch.from_numpy(np.ascontiguousarray(pts, dtype=np.float32)).to(device=device)
    else:
        t = pts.detach().to(device=device, dtype=torch.float32)
    if t.ndim != 3 or t.shape[-1] != 3:
        if t.numel() == 0:
            n_pts = t.shape[1] if (t.ndim == 3 and t.shape[1] > 0) else 32
            return torch.zeros((0, n_pts, 3), device=device, dtype=torch.float32)
        raise ValueError(f"Expected stroke tensor of shape (K, N, 3), got {tuple(t.shape)}")
    return t


@torch.no_grad()
def point_to_polyline_segments_distance(
    query_xy: torch.Tensor,   # (Q, 2) float32
    strokes_xy: torch.Tensor, # (K, N, 2) float32
    q_chunk: int = 1024,
    s_chunk: int = 8192,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact GPU distance from each query point `(Q, 2)` to all polyline segments `(K*(N-1))`.

    Returns:
      - `min_dist`: `(Q,)` float32 exact Euclidean distance in pixels
      - `nearest_stroke_idx`: `(Q,)` int64 index in `[0, K)` (`-1` if `K == 0`)
      - `nearest_arc_s`: `(Q,)` float32 normalized arc-length coordinate in `[0, 1]` along the nearest stroke
    """
    device = query_xy.device
    Q = query_xy.shape[0]
    K = strokes_xy.shape[0]
    if Q == 0:
        return (
            torch.zeros((0,), device=device, dtype=torch.float32),
            torch.zeros((0,), device=device, dtype=torch.long),
            torch.zeros((0,), device=device, dtype=torch.float32),
        )
    if K == 0 or strokes_xy.shape[1] < 2:
        return (
            torch.full((Q,), float("inf"), device=device, dtype=torch.float32),
            torch.full((Q,), -1, device=device, dtype=torch.long),
            torch.zeros((Q,), device=device, dtype=torch.float32),
        )

    N = strokes_xy.shape[1]
    M_seg = N - 1
    seg_a = strokes_xy[:, :-1, :].reshape(-1, 2)  # (S_tot, 2)
    seg_b = strokes_xy[:, 1:, :].reshape(-1, 2)   # (S_tot, 2)
    ab = seg_b - seg_a
    ab_len2 = (ab * ab).sum(dim=-1).clamp_min(1e-10)
    S_tot = seg_a.shape[0]

    # Precompute cumulative normalized arc-length at each vertex for exact projected s in [0, 1]
    seg_lens = (strokes_xy[:, 1:, :] - strokes_xy[:, :-1, :]).norm(dim=-1)  # (K, N-1)
    tot_lens = seg_lens.sum(dim=-1, keepdim=True).clamp_min(1e-6)           # (K, 1)
    cum_s0 = torch.cat([torch.zeros((K, 1), device=device), torch.cumsum(seg_lens, dim=-1)[:, :-1]], dim=-1) / tot_lens
    seg_ds = (seg_lens / tot_lens).reshape(-1)  # (S_tot,)
    seg_s0 = cum_s0.reshape(-1)                 # (S_tot,)

    min_dist2 = torch.full((Q,), float("inf"), device=device, dtype=torch.float32)
    best_seg = torch.zeros((Q,), device=device, dtype=torch.long)
    best_t = torch.zeros((Q,), device=device, dtype=torch.float32)

    for q0 in range(0, Q, q_chunk):
        q1 = min(q0 + q_chunk, Q)
        qc = query_xy[q0:q1]  # (Qc, 2)

        c_d2 = min_dist2[q0:q1]
        c_seg = best_seg[q0:q1]
        c_t = best_t[q0:q1]

        for s0 in range(0, S_tot, s_chunk):
            s1 = min(s0 + s_chunk, S_tot)
            a_sub = seg_a[s0:s1]         # (Sc, 2)
            ab_sub = ab[s0:s1]           # (Sc, 2)
            l2_sub = ab_len2[s0:s1]      # (Sc,)

            pa = qc[:, None, :] - a_sub[None, :, :]  # (Qc, Sc, 2)
            t = ((pa * ab_sub[None, :, :]).sum(dim=-1) / l2_sub[None, :]).clamp(0.0, 1.0)
            diff = pa - t[:, :, None] * ab_sub[None, :, :]
            d2 = (diff * diff).sum(dim=-1)           # (Qc, Sc)

            sub_min_d2, sub_idx = d2.min(dim=1)
            sub_t = t.gather(1, sub_idx[:, None]).squeeze(1)

            improved = sub_min_d2 < c_d2
            c_d2 = torch.where(improved, sub_min_d2, c_d2)
            c_seg = torch.where(improved, sub_idx + s0, c_seg)
            c_t = torch.where(improved, sub_t, c_t)

        min_dist2[q0:q1] = c_d2
        best_seg[q0:q1] = c_seg
        best_t[q0:q1] = c_t

    min_dist = min_dist2.clamp_min(0.0).sqrt()
    nearest_stroke = torch.div(best_seg, M_seg, rounding_mode="floor")
    nearest_arc_s = (seg_s0[best_seg] + best_t * seg_ds[best_seg]).clamp(0.0, 1.0)
    return min_dist, nearest_stroke, nearest_arc_s


def _stroke_unit_tangents(xy: torch.Tensor) -> torch.Tensor:
    """Compute per-vertex unit tangent vectors `(K, N, 2)`."""
    K, N, _ = xy.shape
    if K == 0:
        return torch.zeros_like(xy)
    tang = torch.zeros_like(xy)
    if N >= 3:
        tang[:, 1:-1] = xy[:, 2:] - xy[:, :-2]
    tang[:, 0] = xy[:, 1] - xy[:, 0]
    tang[:, -1] = xy[:, -1] - xy[:, -2]
    norm = tang.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return tang / norm


@torch.no_grad()
def _compute_thick_multiplicity(
    pred_pts: torch.Tensor,  # (Kp, N, 3)
    gt_pts: torch.Tensor,    # (Kg, N, 3)
    thick_r_thresh: float = 2.2,
    in_tube_margin_px: float = 0.75,
    in_tube_frac_thresh: float = 0.70,
    min_tangent_cos: float = 0.50,
    parallel_overlap_thresh: float = 0.35,
) -> dict[str, float | int]:
    """Analyze thick-line (`r_gt >= 2.2px`) stroke multiplicity, longitudinal splits, and parallel doubles."""
    Kp = pred_pts.shape[0]
    Kg = gt_pts.shape[0]
    if Kg == 0:
        return {
            "n_thick_gt": 0,
            "n_thick_covered": 0,
            "n_thick_assigned_pred": 0,
            "thick_multiplicity": 1.0,
            "longitudinal_splits": 0,
            "parallel_overlap_doubles": 0,
        }

    gt_mean_r = gt_pts[:, :, 2].mean(dim=-1)  # (Kg,)
    thick_mask = gt_mean_r >= thick_r_thresh
    n_thick_gt = int(thick_mask.sum().item())
    if n_thick_gt == 0 or Kp == 0:
        return {
            "n_thick_gt": n_thick_gt,
            "n_thick_covered": 0,
            "n_thick_assigned_pred": 0,
            "thick_multiplicity": 1.0,
            "longitudinal_splits": 0,
            "parallel_overlap_doubles": 0,
        }

    N = pred_pts.shape[1]
    pred_xy = pred_pts[:, :, :2]
    gt_xy = gt_pts[:, :, :2]
    pred_tan = _stroke_unit_tangents(pred_xy)  # (Kp, N, 2)
    gt_seg_a = gt_xy[:, :-1, :]                # (Kg, N-1, 2)
    gt_seg_b = gt_xy[:, 1:, :]                 # (Kg, N-1, 2)
    gt_ab = gt_seg_b - gt_seg_a
    gt_ab_len2 = (gt_ab * gt_ab).sum(dim=-1).clamp_min(1e-10)
    gt_ab_len = gt_ab_len2.sqrt()
    gt_seg_tan = gt_ab / gt_ab_len.unsqueeze(-1).clamp_min(1e-6)  # (Kg, N-1, 2)
    gt_tot_len = gt_ab_len.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    gt_cum_s0 = torch.cat(
        [torch.zeros((Kg, 1), device=gt_pts.device), torch.cumsum(gt_ab_len, dim=-1)[:, :-1]], dim=-1
    ) / gt_tot_len
    gt_seg_ds = gt_ab_len / gt_tot_len

    # AABB pre-filter between all pred strokes and all GT strokes (so thin adjacent GT lines claim their own preds)
    gt_max_r = gt_pts[:, :, 2].amax(dim=-1) + in_tube_margin_px + 1.5  # (Kg,)
    p_min = pred_xy.amin(dim=1)  # (Kp, 2)
    p_max = pred_xy.amax(dim=1)
    g_min = gt_xy.amin(dim=1) - gt_max_r[:, None]  # (Kg, 2)
    g_max = gt_xy.amax(dim=1) + gt_max_r[:, None]

    overlap_box = (
        (p_max[:, None, 0] >= g_min[None, :, 0])
        & (p_min[:, None, 0] <= g_max[None, :, 0])
        & (p_max[:, None, 1] >= g_min[None, :, 1])
        & (p_min[:, None, 1] <= g_max[None, :, 1])
    )  # (Kp, Kg)

    cand_p, cand_g = torch.nonzero(overlap_box, as_tuple=True)
    if cand_p.numel() == 0:
        return {
            "n_thick_gt": n_thick_gt,
            "n_thick_covered": 0,
            "n_thick_assigned_pred": 0,
            "thick_multiplicity": 1.0,
            "longitudinal_splits": 0,
            "parallel_overlap_doubles": 0,
        }

    # Evaluate exact projection of all N points of cand_p onto N-1 segments of cand_g in chunks
    M_cand = cand_p.numel()
    pair_in_tube_frac = torch.zeros((M_cand,), device=pred_pts.device, dtype=torch.float32)
    pair_mean_dist = torch.full((M_cand,), 1e6, device=pred_pts.device, dtype=torch.float32)
    pair_tan_cos = torch.zeros((M_cand,), device=pred_pts.device, dtype=torch.float32)
    pair_s_min = torch.zeros((M_cand,), device=pred_pts.device, dtype=torch.float32)
    pair_s_max = torch.zeros((M_cand,), device=pred_pts.device, dtype=torch.float32)

    chunk = 2048
    for c0 in range(0, M_cand, chunk):
        c1 = min(c0 + chunk, M_cand)
        pi = cand_p[c0:c1]
        gi = cand_g[c0:c1]

        q = pred_xy[pi]         # (C, N, 2)
        qt = pred_tan[pi]       # (C, N, 2)
        a = gt_seg_a[gi]        # (C, N-1, 2)
        ab_c = gt_ab[gi]        # (C, N-1, 2)
        l2_c = gt_ab_len2[gi]   # (C, N-1)

        pa = q[:, :, None, :] - a[:, None, :, :]  # (C, N, N-1, 2)
        t = ((pa * ab_c[:, None, :, :]).sum(dim=-1) / l2_c[:, None, :]).clamp(0.0, 1.0)
        diff = pa - t.unsqueeze(-1) * ab_c[:, None, :, :]
        d2 = (diff * diff).sum(dim=-1)  # (C, N, N-1)

        min_d2, seg_idx = d2.min(dim=-1)  # (C, N)
        min_d = min_d2.clamp_min(0.0).sqrt()
        best_t = t.gather(2, seg_idx.unsqueeze(-1)).squeeze(-1)  # (C, N)

        # Interpolate GT radius at projected segment positions
        ra = gt_pts[gi, :-1, 2].gather(1, seg_idx)
        rb = gt_pts[gi, 1:, 2].gather(1, seg_idx)
        r_proj = ra + best_t * (rb - ra)

        tube_rad = torch.clamp(r_proj + in_tube_margin_px, min=1.5)
        in_tube = (min_d <= tube_rad).float()

        # Tangent alignment at projected segments
        gt_t = gt_seg_tan[gi].gather(1, seg_idx.unsqueeze(-1).expand(-1, -1, 2))
        t_cos = (qt * gt_t).sum(dim=-1).abs()  # (C, N)

        # Projected normalized arc-length interval [s_min, s_max] along GT stroke
        s0_proj = gt_cum_s0[gi].gather(1, seg_idx)
        ds_proj = gt_seg_ds[gi].gather(1, seg_idx)
        s_proj = (s0_proj + best_t * ds_proj).clamp(0.0, 1.0)

        pair_in_tube_frac[c0:c1] = in_tube.mean(dim=-1)
        pair_mean_dist[c0:c1] = min_d.mean(dim=-1)
        pair_tan_cos[c0:c1] = t_cos.mean(dim=-1)
        pair_s_min[c0:c1] = s_proj.amin(dim=-1)
        pair_s_max[c0:c1] = s_proj.amax(dim=-1)

    # Filter valid aligned in-tube candidate pairs (across all GT strokes, thick or thin)
    valid_pair = (pair_in_tube_frac >= in_tube_frac_thresh) & (pair_tan_cos >= min_tangent_cos)
    if not bool(valid_pair.any()):
        return {
            "n_thick_gt": n_thick_gt,
            "n_thick_covered": 0,
            "n_thick_assigned_pred": 0,
            "thick_multiplicity": 1.0,
            "longitudinal_splits": 0,
            "parallel_overlap_doubles": 0,
        }

    vp = cand_p[valid_pair].cpu().numpy()
    vg = cand_g[valid_pair].cpu().numpy()
    vd = pair_mean_dist[valid_pair].cpu().numpy()
    vs0 = pair_s_min[valid_pair].cpu().numpy()
    vs1 = pair_s_max[valid_pair].cpu().numpy()
    thick_np = thick_mask.cpu().numpy()
    gt_r_np = gt_mean_r.cpu().numpy()

    # Group valid candidate GT hosts for each predicted stroke p:
    # If p is strictly much closer to an adjacent fine GT line g_thin than to thick GT line g_thick,
    # g_thin claims p; otherwise p is assigned to its best-explaining thick GT host.
    by_pred: dict[int, list[tuple[int, float, float, float]]] = {}
    for p_i, g_i, d_i, s0_i, s1_i in zip(vp, vg, vd, vs0, vs1):
        by_pred.setdefault(int(p_i), []).append((int(g_i), float(d_i), float(s0_i), float(s1_i)))

    assigned_to_thick: dict[int, list[tuple[float, float]]] = {}
    for p_i, hosts in by_pred.items():
        # Pick host with minimum tube-normalized / centerline distance; check if a thin GT line owns it better
        best_any_g, best_any_d, _, _ = min(hosts, key=lambda x: x[1])
        thick_hosts = [h for h in hosts if thick_np[h[0]]]
        if not thick_hosts:
            continue
        # Normalized tube score d / max(r_gt, 1.0) picks the thick trunk whose tube contains p most centrally
        best_tg, best_td, best_s0, best_s1 = min(thick_hosts, key=lambda x: x[1] / max(gt_r_np[x[0]], 1.0))
        if (not thick_np[best_any_g]) and (best_any_d < 0.60 * best_td):
            # Strictly closer to an adjacent separate thin detail line -> not a duplicate of the thick stroke
            continue
        assigned_to_thick.setdefault(best_tg, []).append((best_s0, best_s1))

    n_thick_covered = len(assigned_to_thick)
    if n_thick_covered == 0:
        return {
            "n_thick_gt": n_thick_gt,
            "n_thick_covered": 0,
            "n_thick_assigned_pred": 0,
            "thick_multiplicity": 1.0,
            "longitudinal_splits": 0,
            "parallel_overlap_doubles": 0,
        }

    total_assigned = 0
    longitudinal_splits = 0
    parallel_overlap_doubles = 0

    for g_i, intervals in assigned_to_thick.items():
        total_assigned += len(intervals)
        if len(intervals) <= 1:
            continue
        # Sort by arc span length descending so primary trunk stroke is accepted first
        intervals_sorted = sorted(intervals, key=lambda iv: iv[1] - iv[0], reverse=True)
        accepted = [intervals_sorted[0]]
        for s0_cur, s1_cur in intervals_sorted[1:]:
            len_cur = max(s1_cur - s0_cur, 1e-4)
            max_ov = 0.0
            for s0_prev, s1_prev in accepted:
                inter = max(0.0, min(s1_cur, s1_prev) - max(s0_cur, s0_prev))
                denom = max(min(len_cur, max(s1_prev - s0_prev, 1e-4)), 0.05)
                max_ov = max(max_ov, inter / denom)
            if max_ov >= parallel_overlap_thresh:
                parallel_overlap_doubles += 1
            else:
                longitudinal_splits += 1
            accepted.append((s0_cur, s1_cur))

    thick_mult = float(total_assigned) / float(n_thick_covered)
    return {
        "n_thick_gt": n_thick_gt,
        "n_thick_covered": int(n_thick_covered),
        "n_thick_assigned_pred": int(total_assigned),
        "thick_multiplicity": thick_mult,
        "longitudinal_splits": int(longitudinal_splits),
        "parallel_overlap_doubles": int(parallel_overlap_doubles),
    }


@torch.no_grad()
def _compute_1to1_matching(
    pred_pts: torch.Tensor,  # (Kp, N, 3)
    gt_pts: torch.Tensor,    # (Kg, N, 3)
    min_dist_px: float = 2.0,
    radius_dist_factor: float = 0.6,
    p_chunk: int = 128,
) -> dict[str, float | int]:
    """Strict 1-to-1 Hungarian stroke matching with orientation-invariant point distance."""
    Kp = pred_pts.shape[0]
    Kg = gt_pts.shape[0]
    if Kp == 0 and Kg == 0:
        return {
            "n_match_1to1": 0,
            "prec_1to1": 1.0,
            "rec_1to1": 1.0,
            "f1_1to1": 1.0,
            "width_rel_err": 0.0,
        }
    if Kp == 0 or Kg == 0:
        return {
            "n_match_1to1": 0,
            "prec_1to1": 0.0,
            "rec_1to1": 0.0,
            "f1_1to1": 0.0,
            "width_rel_err": 1.0,
        }

    pred_xy = pred_pts[:, :, :2]
    pred_xy_rev = torch.flip(pred_xy, dims=[1])
    gt_xy = gt_pts[:, :, :2]  # (Kg, N, 2)

    dist_mat = torch.empty((Kp, Kg), device=pred_pts.device, dtype=torch.float32)
    is_rev_mat = torch.empty((Kp, Kg), device=pred_pts.device, dtype=torch.bool)

    for p0 in range(0, Kp, p_chunk):
        p1 = min(p0 + p_chunk, Kp)
        pf = pred_xy[p0:p1, None, :, :]      # (Pc, 1, N, 2)
        pr = pred_xy_rev[p0:p1, None, :, :]  # (Pc, 1, N, 2)
        gx = gt_xy[None, :, :, :]            # (1, Kg, N, 2)

        df = (pf - gx).norm(dim=-1).mean(dim=-1)  # (Pc, Kg)
        dr = (pr - gx).norm(dim=-1).mean(dim=-1)  # (Pc, Kg)
        rev_win = dr < df
        dist_mat[p0:p1] = torch.minimum(df, dr)
        is_rev_mat[p0:p1] = rev_win

    gt_mean_r = gt_pts[:, :, 2].mean(dim=-1)  # (Kg,)
    thresh_g = torch.clamp(radius_dist_factor * gt_mean_r, min=min_dist_px)  # (Kg,)

    # Prune rows/cols with zero valid candidates + slope invalid entries so Jonker-Volgenant never hits O(K^3) flat-tie stalls
    valid_gate = dist_mat <= thresh_g[None, :]
    act_rows = torch.nonzero(valid_gate.any(dim=1), as_tuple=True)[0]
    act_cols = torch.nonzero(valid_gate.any(dim=0), as_tuple=True)[0]

    if act_rows.numel() == 0 or act_cols.numel() == 0:
        n_match = 0
        matched_p = act_rows[:0]
        matched_g = act_cols[:0]
    else:
        sub_valid = valid_gate[act_rows][:, act_cols]
        sub_dist = dist_mat[act_rows][:, act_cols]
        gated_cost = torch.where(sub_valid, sub_dist, 1e6 + 0.01 * sub_dist).cpu().numpy()
        row_ind, col_ind = linear_sum_assignment(gated_cost)
        row_t = torch.from_numpy(row_ind).to(device=pred_pts.device, dtype=torch.long)
        col_t = torch.from_numpy(col_ind).to(device=pred_pts.device, dtype=torch.long)
        keep = sub_valid[row_t, col_t]
        matched_p = act_rows[row_t[keep]]
        matched_g = act_cols[col_t[keep]]
        n_match = int(matched_p.numel())

    prec = float(n_match) / float(Kp)
    rec = float(n_match) / float(Kg)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0

    if n_match > 0:
        use_rev = is_rev_mat[matched_p, matched_g]  # (M,)
        pr_r_fwd = pred_pts[matched_p, :, 2]
        pr_r_rev = torch.flip(pr_r_fwd, dims=[1])
        pr_r = torch.where(use_rev[:, None], pr_r_rev, pr_r_fwd)
        gt_r = gt_pts[matched_g, :, 2]
        width_rel_err = float(((pr_r - gt_r).abs() / gt_r.clamp_min(0.25)).mean().item())
    else:
        width_rel_err = 1.0

    return {
        "n_match_1to1": n_match,
        "prec_1to1": prec,
        "rec_1to1": rec,
        "f1_1to1": f1,
        "width_rel_err": width_rel_err,
    }


@torch.no_grad()
def _compute_pixel_metrics(
    pred_pts: torch.Tensor,  # (Kp, N, 3)
    gt_pts: torch.Tensor,    # (Kg, N, 3)
    hw: tuple[int, int],
) -> dict[str, float]:
    """Render binary masks via `render_strokes_deterministic` and compute `strict_iou`, `f1_1px`, `f1_2px`."""
    H, W = int(hw[0]), int(hw[1])
    device = pred_pts.device

    if pred_pts.shape[0] > 0:
        pred_iso = pts_px_to_iso_torch(pred_pts, (H, W)).unsqueeze(0)
        pr_bin = render_strokes_deterministic(pred_iso, hw=(H, W), mode="hard", stroke_chunk=128, tile_size=128)
    else:
        pr_bin = torch.zeros((1, 1, H, W), device=device, dtype=torch.float32)

    if gt_pts.shape[0] > 0:
        gt_iso = pts_px_to_iso_torch(gt_pts, (H, W)).unsqueeze(0)
        gt_bin = render_strokes_deterministic(gt_iso, hw=(H, W), mode="hard", stroke_chunk=128, tile_size=128)
    else:
        gt_bin = torch.zeros((1, 1, H, W), device=device, dtype=torch.float32)

    p = pr_bin > 0.5
    g = gt_bin > 0.5
    p_sum = float(p.sum().item())
    g_sum = float(g.sum().item())
    if p_sum == 0.0 and g_sum == 0.0:
        return {
            "strict_iou": 1.0,
            "f1_1px": 1.0,
            "f1_2px": 1.0,
            "prec_2px": 1.0,
            "rec_2px": 1.0,
        }

    inter = float((p & g).sum().item())
    union = float((p | g).sum().item())
    strict_iou = inter / max(union, 1.0)

    out: dict[str, float] = {"strict_iou": strict_iou}
    for tol in (1, 2):
        ks = 2 * tol + 1
        pd = F.max_pool2d(p.float(), ks, stride=1, padding=tol) > 0.5
        gd = F.max_pool2d(g.float(), ks, stride=1, padding=tol) > 0.5
        pr = float((p & gd).sum().item()) / max(p_sum, 1.0) if p_sum > 0.0 else 0.0
        rc = float((g & pd).sum().item()) / max(g_sum, 1.0) if g_sum > 0.0 else 0.0
        f1 = (2.0 * pr * rc / (pr + rc)) if (pr + rc) > 0.0 else 0.0
        out[f"f1_{tol}px"] = f1
        if tol == 2:
            out["prec_2px"] = pr
            out["rec_2px"] = rc
    return out


@torch.no_grad()
def evaluate_vector_structure(
    pred_pts_px: np.ndarray | torch.Tensor,  # (Kp, N, 3) in pixel coordinates (x_px, y_px, r_px)
    gt_pts_px: np.ndarray | torch.Tensor,    # (Kg, N, 3) in pixel coordinates (x_px, y_px, r_px)
    hw: tuple[int, int],
    device: torch.device | str | None = None,
    detail_dist_px: float = 1.5,
    detail_cov_frac: float = 0.75,
    thick_r_thresh: float = 2.2,
    parallel_overlap_thresh: float = 0.35,
    include_pixel_metrics: bool = True,
) -> dict[str, Any]:
    """Compute complete Vectorizer v6 vector-structure & pixel evaluation metrics on GPU."""
    if device is None:
        if isinstance(pred_pts_px, torch.Tensor):
            dev = pred_pts_px.device
        elif isinstance(gt_pts_px, torch.Tensor):
            dev = gt_pts_px.device
        else:
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)

    pred = _to_pts_tensor(pred_pts_px, dev)
    gt = _to_pts_tensor(gt_pts_px, dev)
    Kp, Np, _ = pred.shape
    Kg, Ng, _ = gt.shape

    # 1. Exact GPU point-to-polyline-segment distances (gt -> pred and pred -> gt)
    gt_flat_xy = gt[:, :, :2].reshape(-1, 2)
    pred_flat_xy = pred[:, :, :2].reshape(-1, 2)

    d_g2p_flat, _, _ = point_to_polyline_segments_distance(gt_flat_xy, pred[:, :, :2])
    d_p2g_flat, _, _ = point_to_polyline_segments_distance(pred_flat_xy, gt[:, :, :2])

    if Kg > 0 and Kp > 0:
        gt_to_pred_px = float(d_g2p_flat.mean().item())
        pred_to_gt_px = float(d_p2g_flat.mean().item())
        chamfer_seg_px = 0.5 * (gt_to_pred_px + pred_to_gt_px)
    elif Kg == 0 and Kp == 0:
        gt_to_pred_px = 0.0
        pred_to_gt_px = 0.0
        chamfer_seg_px = 0.0
    else:
        diag = float(np.hypot(hw[0], hw[1]))
        gt_to_pred_px = diag if Kg > 0 else 0.0
        pred_to_gt_px = diag if Kp > 0 else 0.0
        chamfer_seg_px = diag

    # 2. Multi-scale fine-detail recall stratified by GT stroke arc length (<15px, 15..60px, >=60px)
    if Kg > 0:
        d_g2p = d_g2p_flat.reshape(Kg, Ng)
        stroke_cov = (d_g2p <= detail_dist_px).float().mean(dim=-1)  # (Kg,)
        stroke_recalled = (stroke_cov >= detail_cov_frac).float()    # (Kg,)
        gt_lens = (gt[:, 1:, :2] - gt[:, :-1, :2]).norm(dim=-1).sum(dim=-1)  # (Kg,)

        m_short = gt_lens < 15.0
        m_mid = (gt_lens >= 15.0) & (gt_lens < 60.0)
        m_long = gt_lens >= 60.0

        n_short = int(m_short.sum().item())
        n_mid = int(m_mid.sum().item())
        n_long = int(m_long.sum().item())

        rec_short = float(stroke_recalled[m_short].mean().item()) if n_short > 0 else 1.0
        rec_mid = float(stroke_recalled[m_mid].mean().item()) if n_mid > 0 else 1.0
        rec_long = float(stroke_recalled[m_long].mean().item()) if n_long > 0 else 1.0
        rec_all = float(stroke_recalled.mean().item())
    else:
        n_short = n_mid = n_long = 0
        rec_short = rec_mid = rec_long = rec_all = 1.0

    # 3. Thick-line multiplicity (r_gt >= 2.2px) & longitudinal_splits vs parallel_overlap_doubles
    thick_stats = _compute_thick_multiplicity(
        pred,
        gt,
        thick_r_thresh=thick_r_thresh,
        parallel_overlap_thresh=parallel_overlap_thresh,
    )

    # 4. Strict 1-to-1 Hungarian stroke matching (prec_1to1, rec_1to1, f1_1to1, width_rel_err)
    match_stats = _compute_1to1_matching(pred, gt)

    res: dict[str, Any] = {
        "pred_k": int(Kp),
        "gt_k": int(Kg),
        "gt_to_pred_px": gt_to_pred_px,
        "pred_to_gt_px": pred_to_gt_px,
        "chamfer_seg_px": chamfer_seg_px,
        "n_gt_short": n_short,
        "n_gt_mid": n_mid,
        "n_gt_long": n_long,
        "detail_recall_short": rec_short,
        "detail_recall_mid": rec_mid,
        "detail_recall_long": rec_long,
        "detail_recall_all": rec_all,
        **thick_stats,
        **match_stats,
    }

    # 5. Pixel-level strict_iou, f1_1px, f1_2px
    if include_pixel_metrics:
        res.update(_compute_pixel_metrics(pred, gt, hw))

    return res
