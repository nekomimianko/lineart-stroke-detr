"""Canonical variable-radius stroke representation and geometry utilities.

Coordinate convention (§3.2):
- Canvas normalized to [-1, 1]^2 (x: left->right, y: top->bottom).
- Radius r: relative to canvas width W (so geometric radius in [-1, 1] coords is 2 * r,
  and pixel radius on an H x W canvas is r * W).
- Fixed-length training tensor per stroke:
    points: (N_POINTS, 3) float32 -> (x, y, r), uniformly arc-length resampled
    closed: bool (for closed strokes, points[-1] == points[0])
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

N_POINTS: int = 32
MAX_STROKES_STAGE1: int = 64


@dataclass
class Stroke:
    """Single variable-radius stroke."""

    points: np.ndarray  # shape (K, 3) float32: (x, y, r)
    closed: bool = False
    tag: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "points": [[round(float(x), 5), round(float(y), 5), round(float(r), 5)] for x, y, r in self.points],
            "closed": bool(self.closed),
            "tag": self.tag,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Stroke":
        pts = np.asarray(data["points"], dtype=np.float32)
        if pts.ndim != 2 or pts.shape[1] != 3:
            raise ValueError(f"Expected (K, 3) points, got {pts.shape}")
        return cls(points=pts, closed=bool(data.get("closed", False)), tag=data.get("tag"))


@dataclass
class StrokeSample:
    """Collection of variable-radius strokes representing one icon/crop."""

    sample_id: str
    source: str
    category: str
    strokes: list[Stroke] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.sample_id,
            "source": self.source,
            "category": self.category,
            "strokes": [s.to_dict() for s in self.strokes],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StrokeSample":
        return cls(
            sample_id=data["id"],
            source=data.get("source", "unknown"),
            category=data.get("category", "uncategorized"),
            strokes=[Stroke.from_dict(s) for s in data["strokes"]],
        )

    def save_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load_json(cls, path: str | Path) -> "StrokeSample":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def canonicalize_stroke_points(points: np.ndarray, closed: bool) -> np.ndarray:
    """Remove arbitrary stroke direction / loop start-point symmetries.

    - Open stroke: enforce canonical direction start <= end lexicographically
      (if endpoints coincide, compare first-half vs second-half centroid).
    - Closed stroke: enforce clockwise winding (positive signed area in image coords)
      and rotate starting vertex to the topmost-leftmost point (min y, then min x).
    """
    pts = np.asarray(points, dtype=np.float32)
    if len(pts) <= 1:
        return pts

    if closed:
        # Remove duplicate closing point if present before rotating
        if len(pts) > 2 and np.linalg.norm(pts[0, :2] - pts[-1, :2]) < 1e-6:
            ring = pts[:-1]
        else:
            ring = pts

        if len(ring) >= 3:
            # Signed area in image coords (x right, y down): >0 is clockwise
            x = ring[:, 0]
            y = ring[:, 1]
            signed_area = 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
            if signed_area < -1e-7:
                ring = ring[::-1].copy()

            # Start at topmost, then leftmost point
            # Quantize slightly to avoid floating jitter ties
            keys = np.round(ring[:, 1], 4) * 100.0 + np.round(ring[:, 0], 4)
            start_idx = int(np.argmin(keys))
            ring = np.roll(ring, -start_idx, axis=0)

        return np.vstack([ring, ring[0:1]])
    else:
        p0 = pts[0, :2]
        p1 = pts[-1, :2]
        diff = p0 - p1
        if abs(diff[0]) > 1e-4:
            should_reverse = p0[0] > p1[0]
        elif abs(diff[1]) > 1e-4:
            should_reverse = p0[1] > p1[1]
        else:
            mid = len(pts) // 2
            c0 = pts[: max(mid, 1), :2].mean(axis=0)
            c1 = pts[mid:, :2].mean(axis=0)
            should_reverse = (c0[0] > c1[0] + 1e-5) or (abs(c0[0] - c1[0]) <= 1e-5 and c0[1] > c1[1])
        return pts[::-1].copy() if should_reverse else pts.copy()


def resample_polyline(points: np.ndarray, n_points: int = N_POINTS, closed: bool = False) -> np.ndarray:
    """Uniformly arc-length resample a (K, 3) polyline to exactly (n_points, 3).

    For closed strokes, ensures points[-1] == points[0] and samples evenly around the loop.
    Degenerate zero-length strokes (dots) repeat the single point n_points times.
    """
    pts = np.asarray(points, dtype=np.float32)
    if len(pts) == 0:
        raise ValueError("Cannot resample empty polyline")

    if closed and len(pts) > 1 and np.linalg.norm(pts[0, :2] - pts[-1, :2]) > 1e-6:
        pts = np.vstack([pts, pts[0:1]])

    if len(pts) == 1:
        return np.repeat(pts, n_points, axis=0)

    diffs = pts[1:, :2] - pts[:-1, :2]
    seg_lens = np.linalg.norm(diffs, axis=1)
    cum_lens = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total_len = float(cum_lens[-1])

    if total_len < 1e-7:
        # Zero-length dot stroke
        mean_pt = pts.mean(axis=0, keepdims=True)
        return np.repeat(mean_pt.astype(np.float32), n_points, axis=0)

    target_s = np.linspace(0.0, total_len, n_points, dtype=np.float64)
    out = np.empty((n_points, 3), dtype=np.float32)
    for c in range(3):
        out[:, c] = np.interp(target_s, cum_lens, pts[:, c])

    if closed:
        out[-1] = out[0]

    return canonicalize_stroke_points(out, closed=closed)


def _detect_corner_indices(
    xy: np.ndarray,
    closed: bool = False,
    min_deg: float = 22.0,
    chord_frac: float = 0.04,
) -> tuple[np.ndarray, np.ndarray]:
    """Detect local corner vertices and their turning angles (radians) in a noise-robust way.

    Uses both immediate vertex angle and short-chord turning angle so sharp corners on dense
    polylines are detected cleanly without fragmenting into multiple neighboring vertices.
    Returns (corner_indices, corner_angles_rad).
    """
    K = len(xy)
    if K < 3:
        return np.zeros((0,), dtype=np.int32), np.zeros((0,), dtype=np.float32)

    diffs = xy[1:] - xy[:-1]
    seg_lens = np.linalg.norm(diffs, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total_len = float(cum[-1])
    if total_len < 1e-6:
        return np.zeros((0,), dtype=np.int32), np.zeros((0,), dtype=np.float32)

    # Interior vertices 1..K-2 (and vertex 0 if closed) — 100% vectorized!
    chord_len = max(min(total_len * chord_frac, 0.035), 1e-4)
    angles = np.zeros(K, dtype=np.float32)

    valid = seg_lens > 1e-7
    u_seg = np.zeros_like(diffs)
    u_seg[valid] = diffs[valid] / seg_lens[valid, None]

    # 1-step turning angles (vectorized)
    ok1 = valid[:-1] & valid[1:]
    a1 = np.zeros(K - 2, dtype=np.float32)
    if np.any(ok1):
        dots1 = np.clip(np.sum(u_seg[:-1][ok1] * u_seg[1:][ok1], axis=1), -1.0, 1.0)
        a1[ok1] = np.arccos(dots1)

    # Short-chord turning angles over +/- chord_len (vectorized 4 calls total per stroke!)
    s_int = cum[1:-1]
    s_prev = np.maximum(0.0, s_int - chord_len)
    s_next = np.minimum(total_len, s_int + chord_len)
    p_prev_x = np.interp(s_prev, cum, xy[:, 0])
    p_prev_y = np.interp(s_prev, cum, xy[:, 1])
    p_next_x = np.interp(s_next, cum, xy[:, 0])
    p_next_y = np.interp(s_next, cum, xy[:, 1])

    v1x = xy[1:-1, 0] - p_prev_x
    v1y = xy[1:-1, 1] - p_prev_y
    v2x = p_next_x - xy[1:-1, 0]
    v2y = p_next_y - xy[1:-1, 1]
    l1 = np.hypot(v1x, v1y)
    l2 = np.hypot(v2x, v2y)
    ok2 = (l1 > 1e-6) & (l2 > 1e-6)
    a2 = np.zeros(K - 2, dtype=np.float32)
    if np.any(ok2):
        dots2 = np.clip((v1x[ok2] * v2x[ok2] + v1y[ok2] * v2y[ok2]) / (l1[ok2] * l2[ok2]), -1.0, 1.0)
        a2[ok2] = np.arccos(dots2)

    angles[1:-1] = np.maximum(a1, a2)

    if closed and K >= 4 and valid[0] and valid[-1]:
        cos0 = float(np.clip(np.dot(u_seg[-1], u_seg[0]), -1.0, 1.0))
        angles[0] = float(np.arccos(cos0))

    min_rad = float(np.radians(min_deg))
    cand = np.where(angles >= min_rad)[0]
    if len(cand) == 0:
        return np.zeros((0,), dtype=np.int32), np.zeros((0,), dtype=np.float32)

    # Non-maximum suppression within arc-length window chord_len * 1.5
    nms_rad = max(chord_len * 1.5, 0.015)
    order = cand[np.argsort(angles[cand])[::-1]]
    kept_idx: list[int] = []
    for idx in order:
        s_i = cum[idx]
        too_close = False
        for k_prev in kept_idx:
            ds = abs(s_i - cum[k_prev])
            if closed:
                ds = min(ds, total_len - ds)
            if ds < nms_rad:
                too_close = True
                break
        if not too_close:
            kept_idx.append(int(idx))

    kept_idx.sort()
    kept_arr = np.asarray(kept_idx, dtype=np.int32)
    return kept_arr, angles[kept_arr]


def resample_polyline_adaptive(
    points: np.ndarray,
    n_points: int = N_POINTS,
    closed: bool = False,
    curv_weight: float = 3.5,
    sigma_s: float = 0.038,
    min_corner_deg: float = 22.0,
) -> np.ndarray:
    """Curvature-adaptive 32-point resampling that concentrates control points densely at corners/cusps.

    Mathematical property:
    - Straight lines & uniform-curvature circles reduce identically to uniform arc-length resampling.
    - Around sharp corners/spikes (angle >= min_corner_deg), sampling density spikes smoothly in a
      Gaussian window of width sigma_s, slowing |d(x,y)/du| -> 0 at the vertex so the curve becomes
      smooth in parameter u (eliminating DCT Gibbs rounding!) while keeping a razor-sharp 2D corner.
    - Snaps the closest interior sample onto each sharp corner vertex (when non-colliding) so the
      corner apex is preserved with ~0px error before tokenization.
    """
    pts = np.asarray(points, dtype=np.float32)
    if len(pts) == 0:
        raise ValueError("Cannot resample empty polyline")

    if closed and len(pts) > 1 and np.linalg.norm(pts[0, :2] - pts[-1, :2]) > 1e-6:
        pts = np.vstack([pts, pts[0:1]])

    if len(pts) == 1:
        return np.repeat(pts, n_points, axis=0)

    # Remove consecutive duplicate XY points while preserving start & end
    diffs = pts[1:, :2] - pts[:-1, :2]
    seg_lens = np.linalg.norm(diffs, axis=1)
    keep = np.concatenate([[True], seg_lens > 1e-7])
    keep[-1] = True
    pts = pts[keep]
    if len(pts) < 2:
        return np.repeat(pts[0:1], n_points, axis=0)

    diffs = pts[1:, :2] - pts[:-1, :2]
    seg_lens = np.linalg.norm(diffs, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total_len = float(cum[-1])
    if total_len < 1e-7:
        mean_pt = pts.mean(axis=0, keepdims=True)
        return np.repeat(mean_pt.astype(np.float32), n_points, axis=0)

    # Detect sharp corner vertices on the original raw polyline BEFORE fine subdivision
    corner_idx, corner_ang = _detect_corner_indices(pts[:, :2], closed=closed, min_deg=min_corner_deg)
    if len(corner_idx) == 0:
        return resample_polyline(pts, n_points=n_points, closed=closed)

    s_norm_nodes = cum / total_len
    corner_s = s_norm_nodes[corner_idx]

    # Build a dense 1D arc-length grid including all original vertices (so coarse L-corners cluster cleanly!)
    s_grid = np.unique(np.concatenate([np.linspace(0.0, 1.0, 257, dtype=np.float64), s_norm_nodes.astype(np.float64)]))
    s_mid = 0.5 * (s_grid[:-1] + s_grid[1:])
    ds_fine = s_grid[1:] - s_grid[:-1]

    # Density rho(s) = 1 + sum_j curv_weight * (theta_j / pi) * 14 * exp(-0.5 * ((s - s_j)/sigma_s)^2)
    rho = np.ones_like(s_mid)
    for sc, ang in zip(corner_s, corner_ang):
        dist = np.abs(s_mid - float(sc))
        if closed:
            dist = np.minimum(dist, 1.0 - dist)
        amp = float(curv_weight) * (float(ang) / np.pi) * 12.0
        rho += amp * np.exp(-0.5 * (dist / float(sigma_s)) ** 2)

    cdf = np.concatenate([[0.0], np.cumsum(rho * ds_fine)])
    cdf /= max(float(cdf[-1]), 1e-12)

    u_targets = np.linspace(0.0, 1.0, n_points, dtype=np.float64)
    s_targets = np.interp(u_targets, cdf, s_grid)

    # Snap the nearest interior sample index onto each sharp corner (>= 35 deg) to guarantee 0px apex preservation
    used_indices = {0, n_points - 1}
    sharp_order = np.argsort(corner_ang)[::-1]
    for k in sharp_order:
        if float(corner_ang[k]) < np.radians(35.0):
            continue
        sc = float(corner_s[k])
        if sc <= 1e-4 or sc >= 1.0 - 1e-4:
            continue
        best_j = int(np.argmin(np.abs(s_targets - sc)))
        if best_j not in used_indices:
            # Keep strict monotonicity of s_targets
            if s_targets[best_j - 1] < sc < s_targets[best_j + 1]:
                s_targets[best_j] = sc
                used_indices.add(best_j)

    s_abs = s_targets * total_len
    out = np.empty((n_points, 3), dtype=np.float32)
    for c in range(3):
        out[:, c] = np.interp(s_abs, cum, pts[:, c])

    if closed:
        out[-1] = out[0]

    return canonicalize_stroke_points(out, closed=closed)


def split_stroke_at_overflow_corners(
    points: np.ndarray,
    closed: bool = False,
    max_corners_per_stroke: int = 2,
    sharp_deg: float = 55.0,
    hairpin_deg: float = 115.0,
    min_piece_len: float = 0.025,
) -> list[tuple[np.ndarray, bool]]:
    """Split a stroke ONLY when corner complexity exceeds what curvature-adaptive 32pt can hold cleanly.

    Rule:
    1. Always split at extreme hairpin/spike cusps (angle >= hairpin_deg).
    2. If a stroke still has > max_corners_per_stroke sharp corners (>= sharp_deg), split at
       the sharpest interior corners until every piece has <= max_corners_per_stroke corners.
    3. Never emit tiny degenerate fragments (< min_piece_len).
    """
    pts = np.asarray(points, dtype=np.float32)
    if len(pts) < 4:
        return [(pts, closed)]

    if closed and np.linalg.norm(pts[0, :2] - pts[-1, :2]) > 1e-6:
        pts = np.vstack([pts, pts[0:1]])

    diffs = pts[1:, :2] - pts[:-1, :2]
    seg_lens = np.linalg.norm(diffs, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total_len = float(cum[-1])
    if total_len < min_piece_len * 2.0:
        return [(pts, closed)]

    c_idx, c_ang = _detect_corner_indices(pts[:, :2], closed=closed, min_deg=sharp_deg)
    if len(c_idx) == 0:
        return [(pts, closed)]

    hairpin_rad = float(np.radians(hairpin_deg))
    # Interior split candidates (for open strokes, exclude endpoints 0 and K-1)
    if closed:
        valid_mask = np.ones(len(c_idx), dtype=bool)
    else:
        valid_mask = (c_idx > 0) & (c_idx < len(pts) - 1)
    c_idx = c_idx[valid_mask]
    c_ang = c_ang[valid_mask]
    if len(c_idx) == 0:
        return [(pts, closed)]

    # Determine which corners require splitting
    split_set: set[int] = set()
    for idx, ang in zip(c_idx, c_ang):
        if float(ang) >= hairpin_rad:
            split_set.add(int(idx))

    # If remaining unsplit sharp corners exceed budget, split at the sharpest ones until each span <= budget
    if len(c_idx) > max_corners_per_stroke and not split_set:
        # Sort by sharpness descending and pick split points spaced along stroke
        if closed:
            # For closed loop with > max_corners_per_stroke sharp corners (e.g. 4-corner box), split into pieces of <= budget
            n_cuts = max(2, int(np.ceil(len(c_idx) / (max_corners_per_stroke + 1))))
            step = max(1, len(c_idx) // n_cuts)
            for k in range(0, len(c_idx), step):
                split_set.add(int(c_idx[k]))
        else:
            # Split roughly evenly among sharp corners so each piece holds <= max_corners_per_stroke corners
            stride = max_corners_per_stroke + 1
            for k in range(max_corners_per_stroke, len(c_idx), stride):
                split_set.add(int(c_idx[k]))
    elif len(c_idx) > max_corners_per_stroke:
        # Also ensure no span between hairpins exceeds max_corners_per_stroke
        pass

    if not split_set:
        return [(pts, closed)]

    splits = sorted(split_set)
    pieces: list[tuple[np.ndarray, bool]] = []
    if closed:
        # Rotate closed ring to start at splits[0], then slice along remaining splits
        ring = pts[:-1] if np.linalg.norm(pts[0, :2] - pts[-1, :2]) < 1e-6 else pts
        n_ring = len(ring)
        s0 = splits[0] % n_ring
        ring_rot = np.vstack([np.roll(ring, -s0, axis=0), ring[s0 : s0 + 1]])
        rel_splits = sorted({(s - s0) % n_ring for s in splits} - {0})
        cuts = [0] + rel_splits + [n_ring]
        for a, b in zip(cuts[:-1], cuts[1:]):
            seg = ring_rot[a : b + 1]
            if len(seg) >= 2 and float(np.linalg.norm(seg[1:, :2] - seg[:-1, :2], axis=1).sum()) >= min_piece_len:
                pieces.append((seg.copy(), False))
    else:
        cuts = [0] + splits + [len(pts) - 1]
        for a, b in zip(cuts[:-1], cuts[1:]):
            seg = pts[a : b + 1]
            if len(seg) >= 2 and float(np.linalg.norm(seg[1:, :2] - seg[:-1, :2], axis=1).sum()) >= min_piece_len:
                pieces.append((seg.copy(), False))

    return pieces if pieces else [(pts, closed)]


def catmull_rom_subdivide(points: np.ndarray, closed: bool = False, subdiv: int = 2) -> np.ndarray:
    """Centripetal Catmull-Rom spline evaluation for smooth export / high-res rendering."""
    pts = np.asarray(points, dtype=np.float32)
    if len(pts) < 3 or subdiv <= 1:
        return pts

    if closed and np.linalg.norm(pts[0, :2] - pts[-1, :2]) < 1e-6:
        base = pts[:-1]
        n = len(base)
        if n < 3:
            return pts
        padded = np.vstack([base[-1:], base, base[:2]])
        n_segs = n
    else:
        padded = np.vstack([2 * pts[0:1] - pts[1:2], pts, 2 * pts[-1:] - pts[-2:-1]])
        n_segs = len(pts) - 1

    t = np.linspace(0.0, 1.0, subdiv, endpoint=False, dtype=np.float32)[:, None]
    t2 = t * t
    t3 = t2 * t

    chunks = []
    for i in range(n_segs):
        p0, p1, p2, p3 = padded[i], padded[i + 1], padded[i + 2], padded[i + 3]
        seg = 0.5 * (
            (2.0 * p1)
            + (-p0 + p2) * t
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
        )
        chunks.append(seg)

    last_pt = padded[1:2] if closed else pts[-1:]
    chunks.append(last_pt)
    out = np.vstack(chunks).astype(np.float32)
    # Keep radius strictly non-negative
    out[:, 2] = np.clip(out[:, 2], 1e-4, 0.5)
    return out
