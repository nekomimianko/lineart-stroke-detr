"""Vector-First Organic Calligraphic, Crossing & Multi-Scale Detail Generator for Vectorizer v6.

Authors continuous ground-truth vector curves `(K, 32, 3)` in pixel coordinates `(x_px, y_px, r_px)`
BEFORE deterministic AA rendering, guaranteeing 100% exact crossing/branching topology with zero
skeletonizer split bias:
  (a) Crossing Hair / Flowing Curve Bundles: smooth G-pen cubic Bézier & Catmull-Rom ribbons
      (`r`: `0.35px` tip -> `1.2..5.5px` belly -> `0.35px` tip) crossing at shallow angles (`8°..40°`)
      and clean T-occlusions where each underlying stroke is ONE unbroken curve.
  (b) Thick Main Contours + Attached Fine Details / Eyelashes / Feathering: bold variable-width
      contours (`r = 2.5..7.5px`) with short fine tapered eyelashes, creases, and cross-hatches
      (`L = 3..22px`, `r = 0.4..1.2px`) branching directly off or running `2.5..6px` parallel to the
      bold contour.
  (c) Crisp Geometric + Smooth Closed/Open Loops + Multi-Scale Small Details: arbitrary-angle grids,
      tiny crisp boxes & sharp 90-deg corners (`L = 4..40px`), and smooth thick/thin closed & open
      arcs (canonically split ONLY on closed loops into 2–4 arcs at axis extrema so open curves of
      any length stay unbroken).
"""

from __future__ import annotations

import math
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path("outputs/.mplcache").resolve()))

import numpy as np
from PIL import Image, ImageDraw

from lineart_stroke_detr.schema import resample_polyline


def canonicalize_open_strokes_v6_px(pts_px: np.ndarray, closed: np.ndarray | None = None) -> np.ndarray:
    """Enforce deterministic endpoint order (`start <= end` lexicographically) on open strokes."""
    if len(pts_px) == 0:
        return pts_px
    out = pts_px.copy()
    p0 = out[:, 0, :2]
    p1 = out[:, -1, :2]
    swap = (p0[:, 0] > p1[:, 0] + 1e-4) | ((np.abs(p0[:, 0] - p1[:, 0]) <= 1e-4) & (p0[:, 1] > p1[:, 1] + 1e-4))
    if closed is not None:
        swap = swap & (closed < 0.5)
    if np.any(swap):
        out[swap] = out[swap, ::-1, :]
    return out


def _polyline_total_turn_deg(xy: np.ndarray) -> float:
    """Compute cumulative unsigned turning angle (in degrees) along a 2D polyline `(M, 2)`."""
    if len(xy) < 3:
        return 0.0
    seg = xy[1:] - xy[:-1]
    nrm = np.linalg.norm(seg, axis=-1)
    keep = nrm > 0.35
    if int(keep.sum()) < 2:
        return 0.0
    u = seg[keep] / nrm[keep, None]
    dots = np.clip((u[:-1] * u[1:]).sum(axis=-1), -1.0, 1.0)
    return float(np.degrees(np.arccos(dots)).sum())


def _find_axis_extrema_cuts(
    dense: np.ndarray,
    min_seg_len: float,
    max_cuts: int = 8,
    min_excursion_px: float = 2.0,
) -> list[int]:
    """Find reversal-symmetric, H/V-flip & 90-deg-rotation equivariant `(dx/ds=0, dy/ds=0)` interior cut indices."""
    dxy = dense[:, :2]
    M = len(dxy)
    if M < 5:
        return [0, M - 1]

    tx = np.gradient(dxy[:, 0])
    ty = np.gradient(dxy[:, 1])
    for _ in range(2):
        tx_mid = 0.25 * tx[:-2] + 0.5 * tx[1:-1] + 0.25 * tx[2:]
        ty_mid = 0.25 * ty[:-2] + 0.5 * ty[1:-1] + 0.25 * ty[2:]
        tx = np.concatenate([[dxy[1, 0] - dxy[0, 0]], tx_mid, [dxy[-1, 0] - dxy[-2, 0]]])
        ty = np.concatenate([[dxy[1, 1] - dxy[0, 1]], ty_mid, [dxy[-1, 1] - dxy[-2, 1]]])

    s_cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(dxy[1:] - dxy[:-1], axis=-1))])
    tot_len = float(s_cum[-1])
    if tot_len <= 1e-4:
        return [0, M - 1]
    eff_min_seg = min(min_seg_len, 0.16 * tot_len)

    # Collect all candidate X/Y tangent sign-change extrema with symmetric prominence scoring
    cands: list[tuple[float, int]] = []
    for idx in range(2, M - 2):
        s_here = float(s_cum[idx])
        if s_here < eff_min_seg or (tot_len - s_here) < eff_min_seg:
            continue

        cross_x = (
            (tx[idx - 1] * tx[idx] <= 0.0)
            and (abs(tx[idx - 1]) + abs(tx[idx]) > 1e-4)
            and (abs(tx[idx - 1] - tx[idx]) > 1e-4)
        )
        cross_y = (
            (ty[idx - 1] * ty[idx] <= 0.0)
            and (abs(ty[idx - 1]) + abs(ty[idx]) > 1e-4)
            and (abs(ty[idx - 1] - ty[idx]) > 1e-4)
        )
        if not (cross_x or cross_y):
            continue

        # Measure true axis reversal excursion relative to neighbors & endpoints (suppresses 1px hand-tremor jitter!)
        win = min(12, idx, M - 1 - idx)
        exc_x = min(abs(float(dxy[idx, 0] - dxy[idx - win, 0])), abs(float(dxy[idx, 0] - dxy[idx + win, 0])))
        exc_y = min(abs(float(dxy[idx, 1] - dxy[idx - win, 1])), abs(float(dxy[idx, 1] - dxy[idx + win, 1])))
        ep_exc_x = min(abs(float(dxy[idx, 0] - dxy[0, 0])), abs(float(dxy[idx, 0] - dxy[-1, 0])))
        ep_exc_y = min(abs(float(dxy[idx, 1] - dxy[0, 1])), abs(float(dxy[idx, 1] - dxy[-1, 1])))

        prom = 0.0
        if cross_x and max(exc_x, ep_exc_x) >= min_excursion_px:
            prom += max(exc_x, ep_exc_x)
        if cross_y and max(exc_y, ep_exc_y) >= min_excursion_px:
            prom += max(exc_y, ep_exc_y)
        if prom > 0.0:
            cands.append((prom, idx))

    if not cands:
        return [0, M - 1]

    # Greedy prominence acceptance is 100% invariant to polyline reversal and D4 flips/rotations!
    cands.sort(key=lambda t: (-round(t[0], 4), abs(float(s_cum[t[1]]) - 0.5 * tot_len)))
    max_inner = max(1, int(max_cuts) - 1)
    chosen_inner: list[int] = []
    for _, idx in cands:
        s_i = float(s_cum[idx])
        if all(abs(s_i - float(s_cum[c])) >= eff_min_seg for c in chosen_inner):
            chosen_inner.append(idx)
            if len(chosen_inner) >= max_inner:
                break

    return [0] + sorted(chosen_inner) + [M - 1]


def _subdivide_long_polyline_equal_arc(
    poly: np.ndarray,
    max_open_len_px: float = 480.0,
    target_sub_len_px: float = 340.0,
    n_points: int = 32,
) -> list[np.ndarray]:
    """Deterministically subdivide an open polyline > `max_open_len_px` into equal-arc-length canonical pieces.

    100% reversal-symmetric (`s -> L - s` preserves exact `k / n_sub` cut stations), D4-equivariant, and idempotent
    (all emitted pieces have length `<= max_open_len_px`, and re-weld losslessly via `weld_tangent_continuous_strokes_px`).
    """
    xy = poly[:, :2]
    arc_len = float(np.linalg.norm(xy[1:] - xy[:-1], axis=-1).sum())
    if arc_len <= max_open_len_px:
        return [resample_polyline(poly, n_points=n_points, closed=False) if len(poly) != n_points else poly.astype(np.float32)]

    n_sub = max(2, int(math.ceil(arc_len / max(target_sub_len_px, 120.0))))
    dense = resample_polyline(poly, n_points=max(128, n_sub * 32 + 1), closed=False)
    n_idx = len(dense) - 1
    pieces: list[np.ndarray] = []
    for k in range(n_sub):
        i0 = int(round(k * n_idx / float(n_sub)))
        i1 = int(round((k + 1) * n_idx / float(n_sub)))
        if i1 > i0:
            pieces.append(resample_polyline(dense[i0 : i1 + 1], n_points=n_points, closed=False))
    return pieces


def split_closed_and_winding_px(
    pts_px: np.ndarray,
    closed: np.ndarray | None = None,
    max_open_turn_deg: float = 115.0,
    max_curved_len_px: float = 680.0,
    max_open_len_px: float = 480.0,
    max_ctr_mid_px: float = 64.0,
    min_seg_len: float = 7.0,
    n_points: int = 32,
) -> np.ndarray:
    """Canonically split ALL closed/nearly-closed loops & winding (`>115°`) arcs into XY-monotone compass arcs.

    Guarantees 100% topological consistency across:
      - `360°` closed circles/ellipses/buttons of ANY diameter (`L >= 10px`), whether `closed=True` or unflagged `chord≈0`,
      - `300°–355°` slightly occluded loops (e.g. `m003` arm badge touched by flower petal, `b47` cushion `1,706px`),
      - `120°–240°` semicircles & U-curves (e.g. `b44` bowl rim/base),
    while keeping straight lines, `<95°` hair curves, eyelashes, and sharp `90°` L-corners 100% unbroken (`0` cuts).
    100% idempotent and equivariant to H-flip, V-flip, 90° rotation, and stroke reversal.
    """
    if len(pts_px) == 0:
        return pts_px

    # Fast vectorized pre-check: only bypass if ALL strokes are tiny (<10px) and unflagged
    if closed is None or not np.any(closed > 0.5):
        xy_all = pts_px[:, :, :2]
        lens_all = np.linalg.norm(xy_all[:, 1:] - xy_all[:, :-1], axis=-1).sum(axis=1)
        if float(lens_all.max()) < 10.0:
            return canonicalize_open_strokes_v6_px(pts_px)

    out_list: list[np.ndarray] = []
    for i in range(len(pts_px)):
        p = pts_px[i]
        xy = p[:, :2]
        seg_d = np.linalg.norm(xy[1:] - xy[:-1], axis=-1)
        arc_len = float(seg_d.sum())
        chord = float(np.linalg.norm(xy[-1] - xy[0]))
        r_mean = float(p[:, 2].mean())

        # Auto-detect unflagged closed loops (e.g. buttons, badge rings, bubbles in pentrace_clean_v2 where closed.npy is absent!)
        is_unflagged_closed = (arc_len >= 10.0) and (chord <= max(3.2, 2.2 * r_mean)) and (chord < 0.22 * arc_len)
        is_cl = bool((closed is not None and closed[i] > 0.5) or is_unflagged_closed)

        if is_cl:
            p_ring = p[:-1] if (len(p) > 4 and chord < 1.5) else p
            dense = resample_polyline(p_ring, n_points=128, closed=True)
            ring = dense[:-1]
            # Roll to canonical topmost (ymin, then xmin) pixel — already an exact dy/ds=0 extremum!
            top_idx = int(np.lexsort((ring[:, 0], ring[:, 1]))[0])
            ring = np.roll(ring, -top_idx, axis=0)
            rx, ry = ring[:, 0], ring[:, 1]
            area2 = float(np.sum(rx * np.roll(ry, -1) - np.roll(rx, -1) * ry))
            if area2 < 0.0:
                ring = np.concatenate([ring[:1], ring[1:][::-1]], axis=0)
            dense = np.concatenate([ring, ring[:1]], axis=0)
            min_exc = min(max(1.2, 0.8 * r_mean), 0.08 * arc_len)
            max_c_cl = max(4, min(8, int(math.ceil(arc_len / 360.0)) + 3))
            cuts = _find_axis_extrema_cuts(
                dense, min_seg_len=min(min_seg_len, 0.16 * arc_len), max_cuts=max_c_cl, min_excursion_px=min_exc
            )
            if len(cuts) < 3:
                q1 = (len(dense) - 1) // 4
                q2 = (len(dense) - 1) // 2
                q3 = (3 * (len(dense) - 1)) // 4
                cuts = [0, q1, q2, q3, len(dense) - 1] if arc_len >= 24.0 else [0, q2, len(dense) - 1]
            for a, b in zip(cuts[:-1], cuts[1:]):
                sub = dense[a : b + 1]
                if len(sub) >= 2:
                    # Keep compass-extrema quadrant arcs intact up to max_curved_len_px (680px) so intrinsic dx=0/dy=0
                    # landmarks on large ovals/circles (e.g. b47 480px cushion quadrant, 565px circles) are never cut mid-arc!
                    out_list.extend(
                        _subdivide_long_polyline_equal_arc(
                            sub, max_open_len_px=max_curved_len_px, target_sub_len_px=480.0, n_points=n_points
                        )
                    )
            continue

        if arc_len < 16.0:
            out_list.append(p)
            continue

        # Fast chord/length filter: nearly straight strokes <= max_open_len_px (440px) need zero turn check;
        # straight lines > 440px have no compass extrema and subdivide cleanly into ~340px canonical spans.
        if chord >= 0.94 * arc_len and arc_len <= max_open_len_px:
            out_list.append(p)
            continue
        if chord >= 0.94 * arc_len and arc_len > max_open_len_px:
            out_list.extend(_subdivide_long_polyline_equal_arc(p, max_open_len_px=max_open_len_px, n_points=n_points))
            continue

        mid_xy = 0.5 * (xy[len(xy) // 2 - 1] + xy[len(xy) // 2])
        ctr_xy = xy.mean(axis=0)
        ctr_mid = float(np.linalg.norm(ctr_xy - mid_xy))
        turn_deg = _polyline_total_turn_deg(xy)

        needs_split = (
            (turn_deg > max_open_turn_deg and chord < 0.88 * arc_len)
            or (chord < 0.62 * arc_len)
            or (ctr_mid > max_ctr_mid_px)
            or (arc_len > max_curved_len_px)
        )
        if not needs_split:
            out_list.append(p)
            continue

        p_can = canonicalize_open_strokes_v6_px(p[None])[0]
        dense_o = resample_polyline(p_can, n_points=128, closed=False)
        min_exc_o = min(max(2.2, 1.1 * r_mean), 0.10 * arc_len)
        # Allow up to 5-8 segments so 300-355 deg occluded circles keep ALL 4 compass extrema cuts!
        max_c = max(5, min(8, int(math.ceil(arc_len / 240.0)) + 3))
        cuts_o = _find_axis_extrema_cuts(
            dense_o,
            min_seg_len=min(max(min_seg_len, 8.0), 0.16 * arc_len),
            max_cuts=max_c,
            min_excursion_px=min_exc_o,
        )
        if len(cuts_o) < 3 and (chord < 0.62 * arc_len or ctr_mid > max_ctr_mid_px):
            cuts_o = [0, (len(dense_o) - 1) // 2, len(dense_o) - 1]

        if len(cuts_o) < 3:
            out_list.extend(
                _subdivide_long_polyline_equal_arc(
                    p_can, max_open_len_px=max_curved_len_px, target_sub_len_px=480.0, n_points=n_points
                )
            )
            continue

        for a, b in zip(cuts_o[:-1], cuts_o[1:]):
            sub = dense_o[a : b + 1]
            if len(sub) >= 2:
                out_list.extend(
                    _subdivide_long_polyline_equal_arc(
                        sub, max_open_len_px=max_curved_len_px, target_sub_len_px=480.0, n_points=n_points
                    )
                )

    arr = np.stack(out_list, axis=0).astype(np.float32)
    return canonicalize_open_strokes_v6_px(arr)


def split_closed_loops_only_px(
    pts_px: np.ndarray,
    closed: np.ndarray | None = None,
    min_seg_len: float = 10.0,
    n_points: int = 32,
) -> np.ndarray:
    """Canonical closed-loop & high-winding (>210 deg) open-loop extrema splitter for v6.2 consistency."""
    return split_closed_and_winding_px(
        pts_px,
        closed=closed,
        min_seg_len=min_seg_len,
        n_points=n_points,
    )


def weld_tangent_continuous_strokes_px(
    pts_px: np.ndarray,
    max_gap_px: float = 3.5,
    max_angle_deg: float = 26.0,
    max_r_ratio: float = 1.50,
) -> tuple[list[np.ndarray], list[bool]]:
    """Deterministically re-weld tangent-continuous split arcs & closed loops for VRS v1 / CSP export."""
    K = len(pts_px)
    if K == 0:
        return [], []

    chains: list[np.ndarray] = [pts_px[i].astype(np.float32).copy() for i in range(K)]
    cos_min = math.cos(math.radians(max_angle_deg))

    def _end_tangent_out(poly: np.ndarray, at_end: bool) -> np.ndarray:
        step = min(2, len(poly) - 1)
        v = (poly[-1, :2] - poly[-1 - step, :2]) if at_end else (poly[0, :2] - poly[step, :2])
        n = float(np.linalg.norm(v))
        return v / max(n, 1e-5)

    endpoints = np.zeros((K, 2, 2), dtype=np.float32)
    radii = np.zeros((K, 2), dtype=np.float32)
    tangs = np.zeros((K, 2, 2), dtype=np.float32)
    for ci, ch in enumerate(chains):
        endpoints[ci, 0] = ch[0, :2]
        endpoints[ci, 1] = ch[-1, :2]
        radii[ci, 0] = max(float(ch[0, 2]), 0.25)
        radii[ci, 1] = max(float(ch[-1, 2]), 0.25)
        tangs[ci, 0] = _end_tangent_out(ch, at_end=False)
        tangs[ci, 1] = _end_tangent_out(ch, at_end=True)

    merged = True
    while merged and len(chains) > 1:
        merged = False
        best_pair: tuple[float, int, int, int, int] | None = None
        n_c = len(chains)

        for i in range(n_c - 1):
            tail_ep = endpoints[i + 1 : n_c]
            for ei in (0, 1):
                pi = endpoints[i, ei]
                ri = float(radii[i, ei])
                eff_gap = max(max_gap_px, 0.85 * ri)
                # Fast axis-aligned L_inf pre-filter eliminates >99.5% of pairs before Euclidean norm
                dx = np.abs(tail_ep[:, :, 0] - pi[0])
                dy = np.abs(tail_ep[:, :, 1] - pi[1])
                cand_js, cand_ejs = np.where((dx <= eff_gap) & (dy <= eff_gap))
                if len(cand_js) == 0:
                    continue
                ti = tangs[i, ei]
                for off_j, ej in zip(cand_js.tolist(), cand_ejs.tolist()):
                    d_ij = float(math.hypot(float(dx[off_j, ej]), float(dy[off_j, ej])))
                    if d_ij > eff_gap:
                        continue
                    j = i + 1 + off_j
                    rj = float(radii[j, ej])
                    if max(ri / rj, rj / ri) > max_r_ratio:
                        continue
                    t_dot = float(ti[0] * tangs[j, ej, 0] + ti[1] * tangs[j, ej, 1])
                    if t_dot > -cos_min:
                        continue
                    score = d_ij + 2.0 * (1.0 + t_dot)
                    if best_pair is None or score < best_pair[0]:
                        best_pair = (score, i, ei, j, ej)

        if best_pair is not None:
            _, i, ei, j, ej = best_pair
            ci_arr = chains[i] if ei == 1 else chains[i][::-1]
            cj_arr = chains[j] if ej == 0 else chains[j][::-1]
            mid_pt = 0.5 * (ci_arr[-1] + cj_arr[0])
            new_ch = np.vstack([ci_arr[:-1], mid_pt[None], cj_arr[1:]])
            chains[i] = new_ch
            chains.pop(j)

            # Incremental O(1) endpoint/tangent update for chain `i` + in-place removal of `j`
            endpoints[i, 0] = new_ch[0, :2]
            endpoints[i, 1] = new_ch[-1, :2]
            radii[i, 0] = max(float(new_ch[0, 2]), 0.25)
            radii[i, 1] = max(float(new_ch[-1, 2]), 0.25)
            tangs[i, 0] = _end_tangent_out(new_ch, at_end=False)
            tangs[i, 1] = _end_tangent_out(new_ch, at_end=True)

            n_after = len(chains)
            if j < n_after:
                endpoints[j:n_after] = endpoints[j + 1 : n_after + 1]
                radii[j:n_after] = radii[j + 1 : n_after + 1]
                tangs[j:n_after] = tangs[j + 1 : n_after + 1]
            merged = True

    closed_flags: list[bool] = []
    final_chains: list[np.ndarray] = []
    for ch in chains:
        gap_self = float(np.linalg.norm(ch[0, :2] - ch[-1, :2]))
        r_end = 0.5 * (float(ch[0, 2]) + float(ch[-1, 2]))
        arc = float(np.linalg.norm(ch[1:, :2] - ch[:-1, :2], axis=-1).sum())
        is_closed = False
        if arc > 20.0 and gap_self <= max(max_gap_px, 0.95 * r_end):
            t0 = _end_tangent_out(ch, at_end=False)
            t1 = _end_tangent_out(ch, at_end=True)
            if float(np.dot(t0, t1)) <= -cos_min:
                is_closed = True
                ch = ch[:-1] if gap_self < 0.5 else ch
        final_chains.append(ch)
        closed_flags.append(is_closed)

    return final_chains, closed_flags


def _gpen_radius_profile(
    n_dense: int,
    r_belly: float,
    r_tip0: float = 0.35,
    r_tip1: float = 0.35,
    skew: float = 1.0,
    power: float = 0.85,
    mode: str = "both_taper",
) -> np.ndarray:
    """Generate smooth organic G-pen calligraphic radius profile along `[0, 1]`."""
    s = np.linspace(0.0, 1.0, n_dense, dtype=np.float32)
    if mode == "flick_out":
        # Bold anchor root tapering smoothly out to fine flick tip (eyelash / hair tip / barb)
        env = np.clip(np.cos(0.5 * math.pi * (s**skew)), 0.0, 1.0) ** power
        r = r_tip1 + (r_belly - r_tip1) * env
    elif mode == "double_swell":
        base_tip = (1.0 - s) * r_tip0 + s * r_tip1
        env = (np.clip(np.sin(math.pi * s), 0.0, 1.0) ** 0.75) * (0.72 + 0.28 * np.sin(3.0 * math.pi * s))
        r = base_tip + (r_belly - base_tip) * np.clip(env, 0.0, 1.15)
    elif mode == "constant":
        r = np.full_like(s, float(r_belly))
    else:
        # Classic G-pen entry -> belly -> exit taper
        s_w = np.clip(s**skew, 0.0, 1.0)
        base_tip = (1.0 - s) * r_tip0 + s * r_tip1
        env = np.clip(np.sin(math.pi * s_w), 0.0, 1.0) ** power
        r = base_tip + (r_belly - base_tip) * env
    return np.clip(r, 0.30, 20.0).astype(np.float32)


def _eval_cubic_bezier_xy(
    p0: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    p3: np.ndarray,
    n_dense: int = 128,
) -> np.ndarray:
    t = np.linspace(0.0, 1.0, n_dense, dtype=np.float32)[:, None]
    u = 1.0 - t
    xy = (u**3) * p0 + 3.0 * (u**2) * t * p1 + 3.0 * u * (t**2) * p2 + (t**3) * p3
    return xy.astype(np.float32)


def _eval_catmull_rom_xy(ctrl_pts: np.ndarray, n_per_seg: int = 48) -> np.ndarray:
    """Centripetal Catmull-Rom spline through `K >= 3` 2D control points (zero overshoot!)."""
    pts = np.asarray(ctrl_pts, dtype=np.float64)
    if len(pts) == 2:
        t = np.linspace(0.0, 1.0, n_per_seg, dtype=np.float64)[:, None]
        return ((1.0 - t) * pts[0] + t * pts[1]).astype(np.float32)

    p_start = 2.0 * pts[0] - pts[1]
    p_end = 2.0 * pts[-1] - pts[-2]
    ext = np.vstack([p_start[None], pts, p_end[None]])

    out_chunks = []
    alpha = 0.5
    for i in range(len(pts) - 1):
        p0, p1, p2, p3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]

        def tj(ti: float, pa: np.ndarray, pb: np.ndarray) -> float:
            d = float(np.linalg.norm(pb - pa))
            return ti + max(d, 1e-3) ** alpha

        t0 = 0.0
        t1 = tj(t0, p0, p1)
        t2 = tj(t1, p1, p2)
        t3 = tj(t2, p2, p3)

        t = np.linspace(t1, t2, n_per_seg, endpoint=(i == len(pts) - 2))[:, None]
        a1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
        a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
        a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
        b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2
        b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
        c = (t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2
        out_chunks.append(c)

    return np.vstack(out_chunks).astype(np.float32)


def _resample_open_curve(
    xy_dense: np.ndarray,
    r_dense: np.ndarray,
    W: int,
    H: int,
    margin: float = 4.0,
    min_len: float = 2.8,
    n_points: int = 32,
) -> np.ndarray | None:
    """Filter to canvas interior and arc-length resample to `(n_points, 3)` without splitting."""
    inside = (
        (xy_dense[:, 0] >= margin)
        & (xy_dense[:, 0] <= W - 1.0 - margin)
        & (xy_dense[:, 1] >= margin)
        & (xy_dense[:, 1] <= H - 1.0 - margin)
    )
    if not np.any(inside):
        return None
    # Keep longest contiguous inside run so edge clipping never connects disjoint boundary exits
    idx = np.flatnonzero(inside)
    splits = np.where(np.diff(idx) > 1)[0] + 1
    runs = np.split(idx, splits)
    best_run = max(runs, key=len)
    if len(best_run) < 2:
        return None
    sub_xy = xy_dense[best_run]
    sub_r = r_dense[best_run]
    arc_len = float(np.linalg.norm(sub_xy[1:] - sub_xy[:-1], axis=-1).sum())
    if arc_len < min_len:
        return None
    pts_raw = np.concatenate([sub_xy, sub_r[:, None]], axis=-1).astype(np.float32)
    return resample_polyline(pts_raw, n_points=n_points, closed=False)


def _line_pts(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    r0: float,
    r1: float | None = None,
    n_points: int = 32,
) -> np.ndarray:
    t = np.linspace(0.0, 1.0, n_points, dtype=np.float32)
    pts = np.zeros((n_points, 3), dtype=np.float32)
    pts[:, 0] = x0 + (x1 - x0) * t
    pts[:, 1] = y0 + (y1 - y0) * t
    pts[:, 2] = float(r0) if r1 is None else (r0 + (r1 - r0) * t)
    return pts


def _clip_line_to_rect(
    x0: float, y0: float, x1: float, y1: float, xmin: float, ymin: float, xmax: float, ymax: float
) -> tuple[float, float, float, float] | None:
    dx, dy = x1 - x0, y1 - y0
    u0, u1 = 0.0, 1.0
    for pi, qi in ((-dx, x0 - xmin), (dx, xmax - x0), (-dy, y0 - ymin), (dy, ymax - y0)):
        if abs(pi) < 1e-8:
            if qi < 0.0:
                return None
        else:
            t = qi / pi
            if pi < 0.0:
                if t > u1:
                    return None
                if t > u0:
                    u0 = t
            else:
                if t < u0:
                    return None
                if t < u1:
                    u1 = t
    if u1 - u0 < 1e-4:
        return None
    return (x0 + u0 * dx, y0 + u0 * dy, x0 + u1 * dx, y0 + u1 * dy)


# ---------------------------------------------------------------------------
# Family (a): Crossing Hair / Flowing G-Pen Curve Bundles & T-Occlusions
# ---------------------------------------------------------------------------


def _build_flowing_ribbon_bundle(
    center_xy: np.ndarray,
    base_angle: float,
    span_len: float,
    n_strands: int,
    spread_px: float,
    r_belly_range: tuple[float, float],
    W: int,
    H: int,
    rng: np.random.Generator,
    n_points: int = 32,
    occluder_xy: np.ndarray | None = None,
    occluder_r: np.ndarray | None = None,
) -> list[np.ndarray]:
    """Build a coherent G-pen hair/drapery curve bundle with optional T-junction occlusion."""
    u = np.array([math.cos(base_angle), math.sin(base_angle)], dtype=np.float32)
    n = np.array([-u[1], u[0]], dtype=np.float32)

    bend1 = float(rng.uniform(-0.22, 0.22)) * span_len
    bend2 = float(rng.uniform(-0.22, 0.22)) * span_len
    pinch_start = float(rng.uniform(0.25, 1.15))
    pinch_end = float(rng.uniform(0.15, 1.25))

    offsets = np.linspace(-0.5 * spread_px, 0.5 * spread_px, max(n_strands, 1), dtype=np.float32)
    if n_strands > 1:
        offsets += rng.normal(0.0, 0.12 * spread_px / n_strands, size=n_strands).astype(np.float32)

    out: list[np.ndarray] = []
    for si in range(n_strands):
        off = float(offsets[si])
        len_jit = span_len * float(rng.uniform(0.80, 1.12))
        s_shift = float(rng.uniform(-0.08, 0.08)) * span_len
        c_loc = center_xy + s_shift * u

        p0 = c_loc - 0.5 * len_jit * u + (off * pinch_start) * n
        p1 = c_loc - 0.17 * len_jit * u + (off * 0.95 + bend1) * n
        p2 = c_loc + 0.17 * len_jit * u + (off * 0.95 + bend2) * n
        p3 = c_loc + 0.5 * len_jit * u + (off * pinch_end) * n

        n_dense = 128
        xy = _eval_cubic_bezier_xy(p0, p1, p2, p3, n_dense=n_dense)
        r_belly = float(rng.uniform(r_belly_range[0], r_belly_range[1]))
        r_tip0 = float(rng.uniform(0.35, max(0.36, min(0.65, r_belly * 0.6))))
        r_tip1 = float(rng.uniform(0.35, max(0.36, min(0.60, r_belly * 0.55))))
        taper_mode = "double_swell" if rng.random() < 0.25 else "both_taper"
        r = _gpen_radius_profile(
            n_dense,
            r_belly=r_belly,
            r_tip0=r_tip0,
            r_tip1=r_tip1,
            skew=float(rng.uniform(0.75, 1.35)),
            power=float(rng.uniform(0.65, 1.15)),
            mode=taper_mode,
        )

        # Optional T-junction occlusion: truncate strand cleanly right where it hits foreground contour!
        if occluder_xy is not None and occluder_r is not None:
            diff = xy[:, None, :] - occluder_xy[None, :, :]
            dists = np.linalg.norm(diff, axis=-1)
            j_near = np.argmin(dists, axis=-1)
            d_min = dists[np.arange(n_dense), j_near]
            hit = np.flatnonzero(d_min <= occluder_r[j_near] * 0.85 + 0.4)
            if len(hit) > 0:
                first_hit = int(hit[0])
                last_hit = int(hit[-1])
                # Keep whichever side before/after the T-occlusion is longer
                if first_hit >= (n_dense - 1 - last_hit) and first_hit >= 10:
                    xy = xy[: first_hit + 1]
                    r = r[: first_hit + 1]
                    # Keep natural non-tapered cut at T-junction end
                    r[-1] = max(float(r[-1]), r_belly * 0.65)
                elif (n_dense - 1 - last_hit) >= 10:
                    xy = xy[last_hit:]
                    r = r[last_hit:]
                    r[0] = max(float(r[0]), r_belly * 0.65)

        st = _resample_open_curve(xy, r, W, H, margin=6.0, min_len=6.0, n_points=n_points)
        if st is not None:
            out.append(st)
    return out


def gen_crossing_hair_bundles_px(
    H: int,
    W: int,
    rng: np.random.Generator,
    n_points: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """(a) Smooth G-pen hair/drapery curve bundles crossing at shallow angles (8°..40°) & T-occlusions."""
    strokes: list[np.ndarray] = []
    min_dim = float(min(H, W))
    n_clusters = int(rng.integers(2, 4))

    for _ in range(n_clusters):
        cx = float(rng.uniform(0.22 * W, 0.78 * W))
        cy = float(rng.uniform(0.22 * H, 0.78 * H))
        center = np.array([cx, cy], dtype=np.float32)

        base_ang = float(rng.uniform(-math.pi, math.pi))
        span = float(rng.uniform(0.42, 0.82)) * min_dim
        n_s1 = int(rng.integers(5, 13))
        spread1 = float(rng.uniform(22.0, 72.0))
        rb_hi = float(rng.uniform(1.8, 5.5))
        rb_lo = float(rng.uniform(1.1, min(2.2, rb_hi)))

        b1 = _build_flowing_ribbon_bundle(
            center, base_ang, span, n_s1, spread1, (rb_lo, rb_hi), W, H, rng, n_points=n_points
        )
        strokes.extend(b1)

        # Second bundle crossing at shallow angle 8°..40° (unbroken underlying curves!)
        delta_deg = float(rng.uniform(8.0, 40.0)) * (1.0 if rng.random() < 0.5 else -1.0)
        ang2 = base_ang + math.radians(delta_deg)
        c2 = center + rng.uniform(-24.0, 24.0, size=2).astype(np.float32)
        n_s2 = int(rng.integers(4, 11))
        spread2 = float(rng.uniform(18.0, 64.0))
        b2 = _build_flowing_ribbon_bundle(
            c2,
            ang2,
            span * float(rng.uniform(0.75, 1.08)),
            n_s2,
            spread2,
            (1.1, float(rng.uniform(2.0, 5.2))),
            W,
            H,
            rng,
            n_points=n_points,
        )
        strokes.extend(b2)

        # Optional 3rd bundle forming T-occlusions against a bold foreground lock stroke
        if len(b1) > 0 and rng.random() < 0.65:
            occ_stroke = b1[len(b1) // 2]
            t_deg = float(rng.uniform(25.0, 78.0)) * (1.0 if rng.random() < 0.5 else -1.0)
            b3 = _build_flowing_ribbon_bundle(
                center,
                base_ang + math.radians(t_deg),
                span * 0.72,
                int(rng.integers(3, 8)),
                float(rng.uniform(18.0, 48.0)),
                (0.9, 2.6),
                W,
                H,
                rng,
                n_points=n_points,
                occluder_xy=occ_stroke[:, :2],
                occluder_r=occ_stroke[:, 2],
            )
            strokes.extend(b3)

        # Fine flyaway single hairs (r = 0.35..0.95px)
        for _ in range(int(rng.integers(2, 6))):
            ang_f = base_ang + math.radians(float(rng.uniform(-28.0, 28.0)))
            cf = center + rng.uniform(-45.0, 45.0, size=2).astype(np.float32)
            bf = _build_flowing_ribbon_bundle(
                cf, ang_f, span * float(rng.uniform(0.35, 0.75)), 1, 2.0, (0.55, 1.25), W, H, rng, n_points=n_points
            )
            strokes.extend(bf)

    if not strokes:
        return np.zeros((0, n_points, 3), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    arr = np.stack(strokes, axis=0).astype(np.float32)
    return arr, np.zeros((len(arr),), dtype=np.float32)


# ---------------------------------------------------------------------------
# Family (b): Thick Main Contours + Attached Fine Eyelashes / Parallel Creases
# ---------------------------------------------------------------------------


def gen_thick_contours_with_fine_details_px(
    H: int,
    W: int,
    rng: np.random.Generator,
    n_points: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """(b) Bold variable-width main curves (r=2.5..7.5px) + attached eyelashes, parallel creases & hatches."""
    strokes: list[np.ndarray] = []
    min_dim = float(min(H, W))
    n_contours = int(rng.integers(3, 7))

    for _ in range(n_contours):
        margin = 36.0
        n_ctrl = int(rng.integers(3, 5))
        cx = float(rng.uniform(margin + 30.0, W - margin - 30.0))
        cy = float(rng.uniform(margin + 30.0, H - margin - 30.0))
        span = float(rng.uniform(0.28, 0.68)) * min_dim
        ang0 = float(rng.uniform(-math.pi, math.pi))
        u = np.array([math.cos(ang0), math.sin(ang0)], dtype=np.float32)
        n_vec = np.array([-u[1], u[0]], dtype=np.float32)

        ts = np.linspace(-0.5, 0.5, n_ctrl, dtype=np.float32)
        arch_amp = float(rng.uniform(0.10, 0.34)) * span * (1.0 if rng.random() < 0.5 else -1.0)
        s_wave = float(rng.uniform(-0.18, 0.18)) * span
        ctrl = []
        for tk in ts:
            lat = arch_amp * (1.0 - 4.0 * tk * tk) + s_wave * math.sin(2.0 * math.pi * float(tk))
            pt = np.array([cx, cy], dtype=np.float32) + (tk * span) * u + lat * n_vec
            pt[0] = np.clip(pt[0], margin, W - margin)
            pt[1] = np.clip(pt[1], margin, H - margin)
            ctrl.append(pt)
        ctrl_arr = np.stack(ctrl, axis=0)

        xy_dense = _eval_catmull_rom_xy(ctrl_arr, n_per_seg=64)
        nd = len(xy_dense)
        r_belly = float(rng.uniform(2.5, 7.5))
        if rng.random() < 0.65:
            r_tip0 = float(rng.uniform(0.55, min(2.2, r_belly * 0.55)))
            r_tip1 = float(rng.uniform(0.45, min(2.0, r_belly * 0.50)))
            r_dense = _gpen_radius_profile(nd, r_belly=r_belly, r_tip0=r_tip0, r_tip1=r_tip1, power=0.65)
        else:
            r_dense = _gpen_radius_profile(nd, r_belly=r_belly, mode="constant")

        main_st = _resample_open_curve(xy_dense, r_dense, W, H, margin=6.0, min_len=24.0, n_points=n_points)
        if main_st is None:
            continue
        strokes.append(main_st)

        # Compute smooth unit tangents & normals along dense curve for exact detail attachment
        tang = np.gradient(xy_dense, axis=0)
        tn = np.linalg.norm(tang, axis=-1, keepdims=True).clip(1e-5, None)
        u_tan = tang / tn
        u_nrm = np.stack([-u_tan[:, 1], u_tan[:, 0]], axis=-1)

        # 1. Attached eyelashes / barbs / feathering branching directly off the bold contour (L=3..22px, r=0.4..1.2px)
        side = 1.0 if rng.random() < 0.5 else -1.0
        n_lashes = int(rng.integers(5, 16))
        s_indices = np.linspace(int(0.10 * nd), int(0.90 * nd), n_lashes, dtype=int)
        for idx in s_indices:
            idx_j = int(np.clip(idx + rng.integers(-2, 3), 1, nd - 2))
            lash_len = float(rng.uniform(3.2, 22.0))
            lash_r0 = float(rng.uniform(0.45, 1.20))
            lash_r1 = float(rng.uniform(0.35, max(0.36, min(0.55, lash_r0))))
            branch_ang = math.radians(float(rng.uniform(22.0, 72.0))) * side
            ca, sa = math.cos(branch_ang), math.sin(branch_ang)
            t_v = u_tan[idx_j]
            dir_v = np.array([ca * t_v[0] - sa * t_v[1], sa * t_v[0] + ca * t_v[1]], dtype=np.float32)
            n_lash = np.array([-dir_v[1], dir_v[0]], dtype=np.float32) * side

            # Root sits right at the bold line's border (0.7..1.0 * r_main) so ink touches directly!
            root = xy_dense[idx_j] + side * u_nrm[idx_j] * (r_dense[idx_j] * float(rng.uniform(0.65, 0.98)))
            curl = lash_len * float(rng.uniform(0.08, 0.28))
            p0 = root
            p1 = root + 0.35 * lash_len * dir_v + 0.25 * curl * n_lash
            p2 = root + 0.70 * lash_len * dir_v + 0.75 * curl * n_lash
            p3 = root + 1.00 * lash_len * dir_v + 1.15 * curl * n_lash

            l_xy = _eval_cubic_bezier_xy(p0, p1, p2, p3, n_dense=48)
            l_r = _gpen_radius_profile(48, r_belly=lash_r0, r_tip1=lash_r1, mode="flick_out", power=0.8)
            l_st = _resample_open_curve(l_xy, l_r, W, H, margin=4.0, min_len=2.8, n_points=n_points)
            if l_st is not None:
                strokes.append(l_st)

        # 2. Close parallel fine crease / eyelid / seam line running 2.5..6.0px off the bold line's edge!
        n_par = int(rng.integers(1, 3))
        for pi in range(n_par):
            p_side = -side if pi == 0 else side
            i0 = int(rng.uniform(0.05, 0.35) * nd)
            i1 = int(rng.uniform(max(0.45, i0 / nd + 0.20), 0.95) * nd)
            if i1 - i0 >= 12:
                gap_px = float(rng.uniform(2.5, 6.0))
                sub_xy = xy_dense[i0:i1] + p_side * u_nrm[i0:i1] * (r_dense[i0:i1, None] + gap_px)
                r_crease = float(rng.uniform(0.45, 1.05))
                sub_r = _gpen_radius_profile(
                    len(sub_xy), r_belly=r_crease, r_tip0=0.35, r_tip1=0.35, power=0.6
                )
                c_st = _resample_open_curve(sub_xy, sub_r, W, H, margin=4.0, min_len=6.0, n_points=n_points)
                if c_st is not None:
                    strokes.append(c_st)

        # 3. Optional short fine cross-hatching block along the inner shadow border (L=4..18px, r=0.4..0.9px)
        if rng.random() < 0.65:
            h_side = -side
            h0 = int(rng.uniform(0.15, 0.40) * nd)
            h1 = min(nd - 2, h0 + int(rng.uniform(0.25, 0.50) * nd))
            n_ticks = int(rng.integers(6, 16))
            for idx in np.linspace(h0, h1, n_ticks, dtype=int):
                h_len = float(rng.uniform(4.0, 18.0))
                h_r = float(rng.uniform(0.40, 0.90))
                h_ang = math.radians(float(rng.uniform(55.0, 88.0))) * h_side
                ca, sa = math.cos(h_ang), math.sin(h_ang)
                tv = u_tan[idx]
                dv = np.array([ca * tv[0] - sa * tv[1], sa * tv[0] + ca * tv[1]], dtype=np.float32)
                p_start = xy_dense[idx] + h_side * u_nrm[idx] * (r_dense[idx] * 0.85)
                p_end = p_start + h_len * dv
                cl = _clip_line_to_rect(p_start[0], p_start[1], p_end[0], p_end[1], 4.0, 4.0, W - 5.0, H - 5.0)
                if cl is not None and math.hypot(cl[2] - cl[0], cl[3] - cl[1]) >= 3.0:
                    strokes.append(_line_pts(cl[0], cl[1], cl[2], cl[3], h_r, r1=0.35, n_points=n_points))

    if not strokes:
        return np.zeros((0, n_points, 3), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    arr = np.stack(strokes, axis=0).astype(np.float32)
    return arr, np.zeros((len(arr),), dtype=np.float32)


# ---------------------------------------------------------------------------
# Family (c): Crisp Geometric + Smooth Closed/Open Loops + Tiny Details (4..40px)
# ---------------------------------------------------------------------------


def _make_closed_ellipse_raw(
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    r_belly: float,
    rot: float = 0.0,
    calligraphic: bool = False,
    n_points: int = 32,
) -> np.ndarray:
    th = np.linspace(0.0, 2.0 * math.pi, 129, dtype=np.float32)
    lx = rx * np.cos(th)
    ly = ry * np.sin(th)
    c, s = math.cos(rot), math.sin(rot)
    pts = np.zeros((129, 3), dtype=np.float32)
    pts[:, 0] = cx + c * lx - s * ly
    pts[:, 1] = cy + s * lx + c * ly
    if calligraphic:
        # Smooth calligraphic pen swell around the loop (periodic!)
        pts[:, 2] = np.clip(r_belly * (0.65 + 0.35 * np.sin(th + 0.6)), 0.40, 12.0)
    else:
        pts[:, 2] = float(r_belly)
    pts[-1] = pts[0]
    return resample_polyline(pts, n_points=n_points, closed=True)


def _make_sharp_corner_stroke(
    cx: float,
    cy: float,
    arm1: float,
    arm2: float,
    rot: float,
    corner_deg: float,
    r_w: float,
    n_points: int = 32,
) -> np.ndarray:
    """Single unbroken 2-segment sharp L-corner / V-notch stroke (`L = 4..40px`)."""
    a1 = rot
    a2 = rot + math.radians(corner_deg)
    p0 = np.array([cx + arm1 * math.cos(a1), cy + arm1 * math.sin(a1)], dtype=np.float32)
    p_v = np.array([cx, cy], dtype=np.float32)
    p1 = np.array([cx + arm2 * math.cos(a2), cy + arm2 * math.sin(a2)], dtype=np.float32)
    raw = np.array(
        [[p0[0], p0[1], r_w], [p_v[0], p_v[1], r_w], [p1[0], p1[1], r_w]],
        dtype=np.float32,
    )
    return resample_polyline(raw, n_points=n_points, closed=False)


def gen_geometric_loops_and_micro_details_px(
    H: int,
    W: int,
    rng: np.random.Generator,
    n_points: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """(c) Arbitrary-angle grids, tiny crisp boxes/corners (L=4..40px), and smooth closed/open arcs."""
    strokes: list[np.ndarray] = []
    closed_flags: list[float] = []

    def add_st(st: np.ndarray, is_closed: bool = False) -> None:
        strokes.append(st)
        closed_flags.append(1.0 if is_closed else 0.0)

    # 1. Arbitrary-angle crisp straight grid block (bold outer border + thin inner lines)
    if rng.random() < 0.75:
        gw = float(rng.uniform(0.32, 0.65)) * W
        gh = float(rng.uniform(0.32, 0.65)) * H
        cx = float(rng.uniform(0.25 * W, 0.75 * W))
        cy = float(rng.uniform(0.25 * H, 0.75 * H))
        ang = float(rng.uniform(-0.65, 0.65))
        ca, sa = math.cos(ang), math.sin(ang)

        def rot_pt(dx: float, dy: float) -> tuple[float, float]:
            return cx + ca * dx - sa * dy, cy + sa * dx + ca * dy

        nx = int(rng.integers(3, 8))
        ny = int(rng.integers(3, 8))
        r_in = float(rng.uniform(0.65, 1.55))
        r_out = float(rng.uniform(2.4, 5.4))
        xs = np.linspace(-0.5 * gw, 0.5 * gw, nx)
        ys = np.linspace(-0.5 * gh, 0.5 * gh, ny)
        for i, xv in enumerate(xs):
            ax, ay = rot_pt(float(xv), -0.5 * gh)
            bx, by = rot_pt(float(xv), 0.5 * gh)
            cl = _clip_line_to_rect(ax, ay, bx, by, 8.0, 8.0, W - 9.0, H - 9.0)
            if cl is not None and math.hypot(cl[2] - cl[0], cl[3] - cl[1]) >= 8.0:
                add_st(_line_pts(cl[0], cl[1], cl[2], cl[3], r_out if i in (0, nx - 1) else r_in, n_points=n_points))
        for j, yv in enumerate(ys):
            ax, ay = rot_pt(-0.5 * gw, float(yv))
            bx, by = rot_pt(0.5 * gw, float(yv))
            cl = _clip_line_to_rect(ax, ay, bx, by, 8.0, 8.0, W - 9.0, H - 9.0)
            if cl is not None and math.hypot(cl[2] - cl[0], cl[3] - cl[1]) >= 8.0:
                add_st(_line_pts(cl[0], cl[1], cl[2], cl[3], r_out if j in (0, ny - 1) else r_in, n_points=n_points))

    # 2. Smooth thick & thin closed loops (canonically split ONLY here) + unbroken open U/S arcs
    n_loops = int(rng.integers(3, 7))
    for _ in range(n_loops):
        rx = float(rng.uniform(14.0, min(115.0, 0.22 * W)))
        ry = float(rng.uniform(10.0, min(105.0, 0.22 * H)))
        m = max(rx, ry) + 14.0
        if W - 2 * m <= 10 or H - 2 * m <= 10:
            continue
        lx = float(rng.uniform(m, W - m))
        ly = float(rng.uniform(m, H - m))
        rot = float(rng.uniform(0.0, math.pi))
        r_loop = float(rng.uniform(2.4, 6.2)) if rng.random() < 0.55 else float(rng.uniform(0.65, 1.8))
        add_st(
            _make_closed_ellipse_raw(
                lx, ly, rx, ry, r_loop, rot=rot, calligraphic=(rng.random() < 0.5), n_points=n_points
            ),
            is_closed=True,
        )
        # Optional inner concentric iris/pupil loop or unbroken open highlight arc!
        if min(rx, ry) >= 22.0 and rng.random() < 0.70:
            if rng.random() < 0.5:
                add_st(
                    _make_closed_ellipse_raw(
                        lx, ly, rx * 0.52, ry * 0.52, max(0.55, r_loop * 0.42), rot=rot, n_points=n_points
                    ),
                    is_closed=True,
                )
            else:
                # Open 240-deg arc kept 100% UNBROKEN even when long!
                a0 = float(rng.uniform(0.0, math.pi))
                a1 = a0 + float(rng.uniform(1.1 * math.pi, 1.55 * math.pi))
                th = np.linspace(a0, a1, 96, dtype=np.float32)
                c, s = math.cos(rot), math.sin(rot)
                ux, uy = rx * 0.62 * np.cos(th), ry * 0.62 * np.sin(th)
                arc_xy = np.stack([lx + c * ux - s * uy, ly + s * ux + c * uy], axis=-1)
                arc_r = _gpen_radius_profile(96, r_belly=max(0.65, r_loop * 0.5), r_tip0=0.35, r_tip1=0.35)
                arc_st = _resample_open_curve(arc_xy, arc_r, W, H, margin=4.0, min_len=5.0, n_points=n_points)
                if arc_st is not None:
                    add_st(arc_st, is_closed=False)

    # 3. Tiny crisp boxes, micro-ticks & single-stroke sharp 90-deg L-corners (L = 4..40px!)
    n_micro = int(rng.integers(10, 26))
    for _ in range(n_micro):
        mx = float(rng.uniform(24.0, W - 24.0))
        my = float(rng.uniform(24.0, H - 24.0))
        rot = float(rng.uniform(-math.pi, math.pi))
        r_m = float(rng.uniform(0.45, 1.35))
        kind = int(rng.integers(0, 3))
        if kind == 0:
            # Tiny 4-edge rotated box (edge length 4..28px)
            bw = float(rng.uniform(4.0, 24.0))
            bh = float(rng.uniform(4.0, 24.0))
            ca, sa = math.cos(rot), math.sin(rot)
            corners = [(-0.5 * bw, -0.5 * bh), (0.5 * bw, -0.5 * bh), (0.5 * bw, 0.5 * bh), (-0.5 * bw, 0.5 * bh)]
            pts_c = [(mx + ca * dx - sa * dy, my + sa * dx + ca * dy) for dx, dy in corners]
            if all(6.0 <= px <= W - 7.0 and 6.0 <= py <= H - 7.0 for px, py in pts_c):
                for k in range(4):
                    x0, y0 = pts_c[k]
                    x1, y1 = pts_c[(k + 1) % 4]
                    add_st(_line_pts(x0, y0, x1, y1, r_m, n_points=n_points), is_closed=False)
        elif kind == 1:
            # Single-stroke sharp 90-deg L-corner (total length 6..36px)
            a1 = float(rng.uniform(3.0, 18.0))
            a2 = float(rng.uniform(3.0, 18.0))
            c_deg = 90.0 if rng.random() < 0.75 else float(rng.uniform(55.0, 125.0))
            st_c = _make_sharp_corner_stroke(mx, my, a1, a2, rot, c_deg, r_m, n_points=n_points)
            if np.all(st_c[:, 0] >= 5.0) and np.all(st_c[:, 0] <= W - 6.0) and np.all(st_c[:, 1] >= 5.0) and np.all(st_c[:, 1] <= H - 6.0):
                add_st(st_c, is_closed=False)
        else:
            # Short fine dash / pupil sparkle / accent stitch (L = 3.5..14px)
            slen = float(rng.uniform(3.5, 14.0))
            dx = 0.5 * slen * math.cos(rot)
            dy = 0.5 * slen * math.sin(rot)
            if 6.0 <= mx - abs(dx) and mx + abs(dx) <= W - 7.0 and 6.0 <= my - abs(dy) and my + abs(dy) <= H - 7.0:
                add_st(_line_pts(mx - dx, my - dy, mx + dx, my + dy, r_m, r1=max(0.35, r_m * 0.5), n_points=n_points))

    if not strokes:
        return np.zeros((0, n_points, 3), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    return np.stack(strokes, axis=0).astype(np.float32), np.asarray(closed_flags, dtype=np.float32)


# ---------------------------------------------------------------------------
# Family (d): Solid-Black (`beta`) Shapes -> Clean Outer/Hole Contours + Tapered Tips
# ---------------------------------------------------------------------------


def gen_solid_beta_shapes_with_contours_px(
    H: int,
    W: int,
    rng: np.random.Generator,
    n_points: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(d) Solid-black (`beta`) filled organic/manga regions whose target vectors are clean outer/hole
    contour strokes (`r ~ 1.15..1.65px`) + single-centerline tapered hair/stroke tips!

    Returns `(strokes_px, closed_flags, beta_fill_u8)` where `beta_fill_u8` is `(H, W)` uint8 2x-AA fill.
    """
    strokes: list[np.ndarray] = []
    closed_flags: list[float] = []
    im_2x = Image.new("L", (W * 2, H * 2), 0)
    draw_2x = ImageDraw.Draw(im_2x)

    min_dim = float(min(H, W))
    n_blobs = int(rng.integers(2, 5))
    placed_centers: list[tuple[float, float, float]] = []

    for _ in range(n_blobs):
        r0 = float(rng.uniform(0.06, 0.16)) * min_dim
        r0 = float(np.clip(r0, 18.0, 88.0))
        margin = r0 * 1.45 + 14.0
        if W - 2.0 * margin < 20.0 or H - 2.0 * margin < 20.0:
            continue

        # Avoid overlapping solid blobs so hole topology stays crystal clear
        cx, cy = 0.5 * W, 0.5 * H
        ok_pos = False
        for _try in range(16):
            cand_x = float(rng.uniform(margin, W - 1.0 - margin))
            cand_y = float(rng.uniform(margin, H - 1.0 - margin))
            if all(math.hypot(cand_x - px, cand_y - py) > (r0 + pr + 18.0) for px, py, pr in placed_centers):
                cx, cy = cand_x, cand_y
                ok_pos = True
                break
        if not ok_pos:
            continue
        placed_centers.append((cx, cy, r0))

        # Span both thin (1.15..1.95px) AND bold half-submerged primary contours (2.0..4.5px, matching m065/b41/m080!)
        r_contour = float(rng.uniform(2.0, 4.5)) if rng.random() < 0.45 else float(rng.uniform(1.15, 1.95))
        inset = min(0.55 * r_contour, 1.65)

        if rng.random() < 0.72:
            # Smooth organic hair-mass / shadow blob with harmonic modulation
            th = np.linspace(0.0, 2.0 * math.pi, 160, endpoint=False, dtype=np.float64)
            a2 = float(rng.uniform(0.06, 0.24))
            a3 = float(rng.uniform(0.03, 0.16))
            p2 = float(rng.uniform(0.0, 2.0 * math.pi))
            p3 = float(rng.uniform(0.0, 2.0 * math.pi))
            sx = float(rng.uniform(0.75, 1.30))
            sy = float(rng.uniform(0.75, 1.30))
            rot = float(rng.uniform(-math.pi, math.pi))
            rad_th = r0 * (1.0 + a2 * np.cos(2.0 * th + p2) + a3 * np.cos(3.0 * th + p3))
            lx = rad_th * np.cos(th) * sx
            ly = rad_th * np.sin(th) * sy
            ux = cx + lx * math.cos(rot) - ly * math.sin(rot)
            uy = cy + lx * math.sin(rot) + ly * math.cos(rot)
            outer_xy = np.stack([ux, uy], axis=-1).astype(np.float32)

            # Render 2x AA fill
            pts_o2 = [((float(p[0]) + 0.5) * 2.0 - 0.5, (float(p[1]) + 0.5) * 2.0 - 0.5) for p in outer_xy]
            draw_2x.polygon(pts_o2, fill=255)

            # Inward normal inset for contour stroke centerline
            t_vec = np.roll(outer_xy, -1, axis=0) - np.roll(outer_xy, 1, axis=0)
            t_u = t_vec / np.maximum(np.linalg.norm(t_vec, axis=-1, keepdims=True), 1e-5)
            # Counter-clockwise parameterization -> inward normal is (-ty, tx)
            nrm_in = np.stack([-t_u[:, 1], t_u[:, 0]], axis=-1)
            c_xy = outer_xy + inset * nrm_in
            c_closed = np.vstack([c_xy, c_xy[:1]])
            c_pts = np.concatenate([c_closed, np.full((len(c_closed), 1), r_contour, dtype=np.float32)], axis=-1)
            strokes.append(resample_polyline(c_pts, n_points=n_points, closed=True))
            closed_flags.append(1.0)

            # Optional tapered single-stroke hair strands emerging smoothly from the solid black perimeter!
            n_tips = int(rng.integers(1, 5)) if rng.random() < 0.70 else 0
            for _t in range(n_tips):
                idx_a = int(rng.integers(0, len(outer_xy)))
                root_pt = outer_xy[idx_a] + 2.5 * nrm_in[idx_a]  # anchored slightly inside black fill
                out_dir = -nrm_in[idx_a]
                tang_dir = t_u[idx_a] * (1.0 if rng.random() < 0.5 else -1.0)
                tip_len = float(rng.uniform(16.0, 56.0))
                p1 = root_pt + out_dir * (0.38 * tip_len) + tang_dir * (0.12 * tip_len)
                p2 = root_pt + out_dir * (0.75 * tip_len) + tang_dir * (0.32 * tip_len)
                p3 = root_pt + out_dir * tip_len + tang_dir * (0.52 * tip_len)
                xy_tip = _eval_cubic_bezier_xy(root_pt, p1, p2, p3, n_dense=64)
                r_tip = _gpen_radius_profile(64, r_belly=float(rng.uniform(2.6, 5.4)), r_tip1=0.38, mode="flick_out")
                st_tip = _resample_open_curve(xy_tip, r_tip, W, H, margin=5.0, min_len=6.0, n_points=n_points)
                if st_tip is not None:
                    strokes.append(st_tip)
                    closed_flags.append(0.0)
        else:
            # Crisp curved/polygonal manga cape/collar block split cleanly at corners into open edge strokes
            n_sides = int(rng.integers(4, 6))
            angs = np.sort(rng.uniform(0.0, 2.0 * math.pi, size=n_sides))
            # Ensure well-separated vertices
            angs = np.linspace(0.0, 2.0 * math.pi, n_sides, endpoint=False) + rng.uniform(-0.22, 0.22, size=n_sides)
            rads = r0 * rng.uniform(0.82, 1.22, size=n_sides)
            verts = np.stack([cx + rads * np.cos(angs), cy + rads * np.sin(angs)], axis=-1).astype(np.float32)
            pts_o2 = [((float(p[0]) + 0.5) * 2.0 - 0.5, (float(p[1]) + 0.5) * 2.0 - 0.5) for p in verts]
            draw_2x.polygon(pts_o2, fill=255)

            center_v = verts.mean(axis=0)
            for si in range(n_sides):
                va = verts[si]
                vb = verts[(si + 1) % n_sides]
                # Inset toward polygon centroid
                ia = va + (center_v - va) / max(float(np.linalg.norm(center_v - va)), 1.0) * inset
                ib = vb + (center_v - vb) / max(float(np.linalg.norm(center_v - vb)), 1.0) * inset
                # Occasional shared artist-drawn thicker border on one side (teaches anti-doubling!)
                r_side = float(rng.uniform(2.2, 3.8)) if (si == 0 and rng.random() < 0.35) else r_contour
                strokes.append(_line_pts(float(ia[0]), float(ia[1]), float(ib[0]), float(ib[1]), r_side, n_points=n_points))
                closed_flags.append(0.0)

        # Optional interior white cutout holes (`beta_hole`: uniform buttons, highlights)
        if r0 >= 28.0 and rng.random() < 0.65:
            n_holes = int(rng.integers(1, 3))
            placed_holes: list[tuple[float, float, float]] = []
            for _h in range(n_holes):
                rh = float(rng.uniform(5.0, min(13.0, 0.26 * r0)))
                hx = cx + float(rng.uniform(-0.30 * r0, 0.30 * r0))
                hy = cy + float(rng.uniform(-0.30 * r0, 0.30 * r0))
                if any(math.hypot(hx - px, hy - py) < (rh + pr + 5.0) for px, py, pr in placed_holes):
                    continue
                placed_holes.append((hx, hy, rh))
                th_h = np.linspace(0.0, 2.0 * math.pi, 72, endpoint=False, dtype=np.float64)
                ex = float(rng.uniform(0.85, 1.18))
                ey = float(rng.uniform(0.85, 1.18))
                h_xy = np.stack([hx + rh * ex * np.cos(th_h), hy + rh * ey * np.sin(th_h)], axis=-1).astype(np.float32)
                pts_h2 = [((float(p[0]) + 0.5) * 2.0 - 0.5, (float(p[1]) + 0.5) * 2.0 - 0.5) for p in h_xy]
                draw_2x.polygon(pts_h2, fill=0)

                # Hole contour stroke sits slightly on the black side (radius + inset outside hole)
                r_hole = float(rng.uniform(1.05, 1.45))
                hc_xy = np.stack(
                    [hx + (rh * ex + 0.65 * r_hole) * np.cos(th_h), hy + (rh * ey + 0.65 * r_hole) * np.sin(th_h)],
                    axis=-1,
                ).astype(np.float32)
                hc_closed = np.vstack([hc_xy, hc_xy[:1]])
                hc_pts = np.concatenate([hc_closed, np.full((len(hc_closed), 1), r_hole, dtype=np.float32)], axis=-1)
                strokes.append(resample_polyline(hc_pts, n_points=n_points, closed=True))
                closed_flags.append(1.0)

    # Also add normal calligraphic strokes / details outside the solid blobs so mixed context is realistic
    extra_pts, extra_cl = gen_thick_contours_with_fine_details_px(H, W, rng, n_points=n_points)
    if len(extra_pts) > 0:
        # Filter out extra strokes whose midpoints land deep inside a placed solid blob
        keep_ex = []
        for idx_e in range(min(len(extra_pts), 24)):
            mid_e = extra_pts[idx_e, 16, :2]
            if all(math.hypot(float(mid_e[0]) - px, float(mid_e[1]) - py) > pr * 1.15 for px, py, pr in placed_centers):
                keep_ex.append(idx_e)
        for idx_e in keep_ex:
            strokes.append(extra_pts[idx_e])
            closed_flags.append(float(extra_cl[idx_e]))

    fill_u8 = np.asarray(im_2x.resize((W, H), resample=Image.Resampling.BOX), dtype=np.uint8)
    if not strokes:
        return np.zeros((0, n_points, 3), dtype=np.float32), np.zeros((0,), dtype=np.float32), fill_u8
    return np.stack(strokes, axis=0).astype(np.float32), np.asarray(closed_flags, dtype=np.float32), fill_u8


# ---------------------------------------------------------------------------
# Public Sampler & 16-Panel Diagnostic Preview
# ---------------------------------------------------------------------------


def sample_calligraphic_scene_with_fill_px(
    H: int,
    W: int,
    rng: np.random.Generator,
    n_points: int = 32,
    family: str | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Sample `(pts_px, beta_fill_u8)` where `beta_fill_u8` is `(H, W)` uint8 AA fill or `None`."""
    if family is None:
        u = float(rng.random())
        if u < 0.22:
            family = "crossing_hair"
        elif u < 0.46:
            family = "thick_eyelash"
        elif u < 0.64:
            family = "geom_loops"
        elif u < 0.84:
            family = "solid_beta"
        else:
            family = "mixed"

    fill_u8: np.ndarray | None = None
    if family == "crossing_hair":
        pts, cl = gen_crossing_hair_bundles_px(H, W, rng, n_points=n_points)
    elif family == "thick_eyelash":
        pts, cl = gen_thick_contours_with_fine_details_px(H, W, rng, n_points=n_points)
    elif family == "geom_loops":
        pts, cl = gen_geometric_loops_and_micro_details_px(H, W, rng, n_points=n_points)
    elif family == "solid_beta":
        pts, cl, fill_u8 = gen_solid_beta_shapes_with_contours_px(H, W, rng, n_points=n_points)
    elif family == "mixed":
        if rng.random() < 0.50:
            p_b, c_b, fill_u8 = gen_solid_beta_shapes_with_contours_px(H, W, rng, n_points=n_points)
        else:
            p_b, c_b = np.zeros((0, n_points, 3), dtype=np.float32), np.zeros((0,), dtype=np.float32)
        p1, c1 = gen_crossing_hair_bundles_px(H, W, rng, n_points=n_points)
        p2, c2 = gen_thick_contours_with_fine_details_px(H, W, rng, n_points=n_points)
        p3, c3 = gen_geometric_loops_and_micro_details_px(H, W, rng, n_points=n_points)
        parts_p, parts_c = [], []
        if len(p_b) > 0:
            parts_p.append(p_b)
            parts_c.append(c_b)
        for pa, ca, cap in ((p3, c3, 22), (p2, c2, 32), (p1, c1, 20)):
            if len(pa) > cap:
                sel = np.sort(rng.choice(len(pa), size=cap, replace=False))
                pa, ca = pa[sel], ca[sel]
            if len(pa) > 0:
                parts_p.append(pa)
                parts_c.append(ca)
        if parts_p:
            pts = np.concatenate(parts_p, axis=0)
            cl = np.concatenate(parts_c, axis=0)
        else:
            pts = np.zeros((0, n_points, 3), dtype=np.float32)
            cl = np.zeros((0,), dtype=np.float32)
    else:
        raise ValueError(f"Unknown synth_calligraphic family: {family!r}")

    if fill_u8 is not None and not np.any(fill_u8):
        fill_u8 = None
    return split_closed_loops_only_px(pts, cl, n_points=n_points), fill_u8


def sample_calligraphic_scene_px(
    H: int,
    W: int,
    rng: np.random.Generator,
    n_points: int = 32,
    family: str | None = None,
) -> np.ndarray:
    """Sample one vector-first organic calligraphic / crossing / multi-scale detail scene `(K, 32, 3)` in px."""
    eff_fam = family
    if eff_fam is None:
        u = float(rng.random())
        eff_fam = "crossing_hair" if u < 0.30 else ("thick_eyelash" if u < 0.60 else ("geom_loops" if u < 0.82 else "mixed"))
    pts, _ = sample_calligraphic_scene_with_fill_px(H, W, rng, n_points=n_points, family=eff_fam)
    return pts


def save_calligraphic_preview_16(
    out_path: str | Path,
    H: int = 512,
    W: int = 512,
    seed: int = 2026,
) -> Path:
    """Render a 16-panel visual preview showing AA raster alongside stroke-colored centerlines."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch

    from lineart_stroke_detr.renderer import render_strokes_deterministic
    from lineart_stroke_detr.vector_metrics import pts_px_to_iso_torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(seed)

    families = [
        "crossing_hair", "crossing_hair", "crossing_hair", "crossing_hair",
        "thick_eyelash", "thick_eyelash", "thick_eyelash", "thick_eyelash",
        "geom_loops", "geom_loops", "geom_loops", "geom_loops",
        "mixed", "mixed", "mixed", "mixed",
    ]

    # 16 panels arranged in 4 rows x 4 scene-pairs (each scene shows [AA Raster | Colored Centerlines])
    fig, axes = plt.subplots(4, 8, figsize=(22.0, 11.5))
    fig.suptitle(
        "Vectorizer v6 — synth_calligraphic.py 16-Scene Preview (Left: Deterministic AA Render | Right: GT Unbroken Vector Centerlines)",
        fontsize=12,
        fontweight="bold",
        y=0.992,
    )
    cmap = plt.get_cmap("tab20")

    for idx, fam in enumerate(families):
        row = idx // 4
        col_pair = (idx % 4) * 2
        pts_px = sample_calligraphic_scene_px(H, W, rng, n_points=32, family=fam)
        K = len(pts_px)

        pts_t = torch.from_numpy(pts_px).to(device=device)
        iso_t = pts_px_to_iso_torch(pts_t, (H, W)).unsqueeze(0)
        aa = render_strokes_deterministic(iso_t, hw=(H, W), mode="aa")[0, 0].cpu().numpy()

        lens = np.linalg.norm(pts_px[:, 1:, :2] - pts_px[:, :-1, :2], axis=-1).sum(axis=-1) if K > 0 else np.zeros((0,))
        mean_r = pts_px[:, :, 2].mean(axis=-1) if K > 0 else np.zeros((0,))
        n_short = int((lens < 15.0).sum())
        n_thick = int((mean_r >= 2.2).sum())

        ax_img = axes[row, col_pair]
        ax_img.imshow(1.0 - aa, cmap="gray", vmin=0.0, vmax=1.0)
        ax_img.set_xticks([])
        ax_img.set_yticks([])
        ax_img.set_title(f"#{idx + 1} {fam} (AA)", fontsize=8)

        ax_vec = axes[row, col_pair + 1]
        # Faint gray ink underlay + vivid per-stroke centerlines & endpoints so unbroken crossings are obvious
        ax_vec.imshow(1.0 - 0.25 * aa, cmap="gray", vmin=0.0, vmax=1.0)
        for k in range(K):
            c = cmap(k % 20)
            ax_vec.plot(pts_px[k, :, 0], pts_px[k, :, 1], color=c, linewidth=1.15, alpha=0.95)
            ax_vec.scatter(
                [pts_px[k, 0, 0], pts_px[k, -1, 0]],
                [pts_px[k, 0, 1], pts_px[k, -1, 1]],
                color=c,
                s=4.5,
                zorder=4,
            )
        ax_vec.set_xlim(0, W)
        ax_vec.set_ylim(H, 0)
        ax_vec.set_xticks([])
        ax_vec.set_yticks([])
        ax_vec.set_title(f"K={K} (<15px:{n_short}, r>=2.2:{n_thick})", fontsize=8)

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.975])
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_p, dpi=140)
    plt.close(fig)
    return out_p


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out",
        type=Path,
        default=Path(
            r"C:\Users\ich\.gemini\antigravity\brain\94f88b04-d923-49a9-bda1-8df0ddc3be33\scratch\synth_calligraphic_preview.png"
        ),
    )
    args = ap.parse_args()
    saved = save_calligraphic_preview_16(args.out)
    print(f"Saved 16-panel preview to {saved}")
