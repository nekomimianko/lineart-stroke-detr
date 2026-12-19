"""Zero-Heuristic Trainer for Vectorizer v6.2 (`DeformableStrokeDETR` + Raw-Raster/Screentone Domain + 2048px).

Integrates Phase 1 + Phase 2 upgrades:
  1. Consistent canonical winding/closed-loop extrema splitting (`split_closed_and_winding_px`) across all banks.
  2. Multi-source curriculum mixing `data/pentrace_clean_v2` + `data/synth_geom_v1` (grids, parallel lines,
     asanoha/seigaiha) + `synth_calligraphic` (`solid_beta`, crossings, eyelashes) + optional 3D clean line views.
  3. True native resolution full-page training (`512..2048px`, fixing the v6.1 `1536px` clamp & page-mismatch bug)
     plus expanded `512..1024px` multi-aspect crop buckets.
  4. 100%-GPU On-the-Fly Raw-Raster & Screentone Domain Randomization (`render_clean_batch_gpu`):
     - Overlays 2D rotated dot-grid halftones, stochastic sand tones, and gradient/flat gray washes while keeping
       target vector strokes unchanged and supervising Stage-A `/2` 3-class `region_logit` (`paper / beta / tone`).
     - Randomizes ink darkness (`0.68..1.00`), solid-beta interior hair sheen/highlights, edge blur/unsharp
       profiles, gamma, and off-white paper floor so untouched `orig.png` inputs trace cleanly in one pass.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import copy
import io
import json
import math
import os
from pathlib import Path
import time
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", str(Path("outputs/.mplcache").resolve()))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

from lineart_stroke_detr.deform_stroke_detr import (
    DeformableStrokeDETR,
    DeformableStrokeLoss,
    merge_converged_curve_clusters,
)
from lineart_stroke_detr.metrics import _make_error_overlay
from lineart_stroke_detr.renderer import render_strokes_deterministic
from lineart_stroke_detr.schema import resample_polyline
from lineart_stroke_detr.synth_calligraphic import (
    canonicalize_open_strokes_v6_px,
    sample_calligraphic_scene_with_fill_px,
    split_closed_and_winding_px,
)
from lineart_stroke_detr.vector_metrics import (
    evaluate_vector_structure,
    pts_iso_to_px_torch,
    pts_px_to_iso_torch,
)
from lineart_stroke_detr.vrs_io import _clip_polyline_to_box

CROP_BUCKETS_V6: list[tuple[int, int]] = [
    (512, 512),
    (512, 640),
    (640, 512),
    (640, 640),
    (512, 768),
    (768, 512),
    (768, 768),
    (768, 1024),
    (1024, 768),
    (1024, 1024),
]

MAX_TRAIN_FULLPAGE_SIDE: int = 2048
MAX_TRAIN_FULLPAGE_STROKES: int = 2600


def compute_vector_composite_score(metrics: dict[str, Any]) -> float:
    """True vector-structure composite score for `best.pt` selection."""
    f1_1to1 = float(metrics.get("f1_1to1", 0.0))
    strict_iou = float(metrics.get("strict_iou", 0.0))
    rec_short = float(metrics.get("detail_recall_short", 0.0))
    thick_mult = float(metrics.get("thick_multiplicity", 1.0))
    mult_term = max(0.0, 1.0 - abs(thick_mult - 1.0))
    return 0.35 * f1_1to1 + 0.30 * strict_iou + 0.20 * rec_short + 0.15 * mult_term


# ---------------------------------------------------------------------------
# 1. Data Banks (`CleanLineV6Bank` & Optional `Clean3DV6Bank`)
# ---------------------------------------------------------------------------


class CleanLineV6Bank:
    """In-memory / mmap bank `(K, 32, 3)` in pixel coordinates with canonical winding/closed-loop splitting."""

    def __init__(self, data_dir: Path, split_id: int, apply_winding_split: bool = True) -> None:
        self.data_dir = data_dir
        self.split_id = int(split_id)
        meta_path = data_dir / "metadata.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Dataset metadata not found: {meta_path}")

        meta_doc = json.loads(meta_path.read_text(encoding="utf-8"))
        samples_meta = meta_doc["samples"]
        offsets = np.load(data_dir / "offsets.npy")
        shapes = np.load(data_dir / "shapes.npy")
        splits = np.load(data_dir / "splits.npy")
        cache_dir = data_dir / "clean_gt_aa_cache"
        beta_cache_dir = data_dir / "beta_fill_cache"

        px_path = data_dir / "points_px.npy"
        iso_path = data_dir / "points.npy"
        cl_file = data_dir / "closed.npy"
        cl_mmap = np.load(cl_file, mmap_mode="r") if cl_file.is_file() else None
        if px_path.is_file():
            pts_mmap = np.load(px_path, mmap_mode="r")
            is_px = True
        elif iso_path.is_file():
            pts_mmap = np.load(iso_path, mmap_mode="r")
            is_px = False
        else:
            raise FileNotFoundError(f"Neither points_px.npy nor points.npy found in {data_dir}")

        self.pages: list[dict[str, Any]] = []
        self.by_id: dict[str, dict[str, Any]] = {}
        self.by_hw: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)

        for vi in np.where(splits == split_id)[0]:
            vi_i = int(vi)
            a, b = int(offsets[vi_i]), int(offsets[vi_i + 1])
            H, W = int(shapes[vi_i, 0]), int(shapes[vi_i, 1])
            s_meta = samples_meta[vi_i]
            pid = str(s_meta["id"])
            cl = np.array(cl_mmap[a:b], dtype=np.float32) if cl_mmap is not None else None

            if is_px:
                pts_px = np.array(pts_mmap[a:b], dtype=np.float32)
            else:
                raw_iso = np.array(pts_mmap[a:b], dtype=np.float32)
                if raw_iso.shape[1] == 128:
                    raw_iso = raw_iso[:, ::4, :]
                pts_px = pts_iso_to_px_torch(torch.from_numpy(raw_iso), (H, W)).numpy()

            if apply_winding_split and len(pts_px) > 0:
                pts_px = split_closed_and_winding_px(pts_px, cl, n_points=32)

            lens = (
                np.linalg.norm(pts_px[:, 1:, :2] - pts_px[:, :-1, :2], axis=-1).sum(axis=1)
                if len(pts_px) > 0
                else np.zeros((0,))
            )
            r_mean = pts_px[:, :, 2].mean(axis=1) if len(pts_px) > 0 else np.zeros((0,))

            aa_path = cache_dir / f"{pid}.png"
            bf_path = beta_cache_dir / f"{pid}.png"
            bf_bytes = bf_path.read_bytes() if bf_path.is_file() else None
            rec = {
                "id": pid,
                "H": H,
                "W": W,
                "pts_px": pts_px,
                "aa_path": aa_path if aa_path.is_file() else None,
                "beta_fill_bytes": bf_bytes,
                "n_strokes": len(pts_px),
                "n_thick": int((r_mean >= 2.2).sum()),
                "n_short": int((lens < 15.0).sum()),
            }
            self.pages.append(rec)
            self.by_id[pid] = rec
            self.by_hw[(H, W)].append(rec)

    def __len__(self) -> int:
        return len(self.pages)


def get_page_beta_fill_u8(pg: dict[str, Any]) -> np.ndarray | None:
    if pg.get("fill_u8") is not None:
        return pg["fill_u8"]
    bf_bytes = pg.get("beta_fill_bytes")
    if bf_bytes is None:
        return None
    return np.asarray(Image.open(io.BytesIO(bf_bytes)).convert("L"), dtype=np.uint8)


def get_page_clean_aa_u8(pg: dict[str, Any]) -> np.ndarray | None:
    aa_path = pg.get("aa_path")
    if aa_path is None or not Path(aa_path).is_file():
        return None
    return np.asarray(Image.open(aa_path).convert("L"), dtype=np.uint8)


class Clean3DV6Bank:
    """Optional mmap bank over `data/pretrain_v3_dense128` 3D clean vector line views."""

    def __init__(self, data_dir: Path, split_id: int = 0) -> None:
        cands = sorted(data_dir.glob("tok_sampled_32_*.npy"))
        if not cands:
            raise FileNotFoundError(f"No tok_sampled_32_*.npy in {data_dir}")
        self.pts_all = np.load(cands[0], mmap_mode="r")
        self.closed_all = np.load(data_dir / "closed.npy", mmap_mode="r")
        self.offsets = np.load(data_dir / "offsets.npy")
        splits = np.load(data_dir / "splits.npy")
        self.indices = np.where(splits == split_id)[0].astype(np.int64)

    def __len__(self) -> int:
        return len(self.indices)

    def sample_px(self, H: int, W: int, rng: np.random.Generator) -> np.ndarray:
        vi = int(self.indices[int(rng.integers(0, len(self.indices)))])
        a, b = int(self.offsets[vi]), int(self.offsets[vi + 1])
        pts_iso = np.array(self.pts_all[a:b], dtype=np.float32)
        cl = np.array(self.closed_all[a:b], dtype=np.float32)
        if len(pts_iso) == 0:
            return np.zeros((0, 32, 3), dtype=np.float32)

        L = float(max(H, W))
        pts_px = np.empty_like(pts_iso, dtype=np.float32)
        pts_px[..., 0] = pts_iso[..., 0] * (0.5 * L) + 0.5 * W - 0.5
        pts_px[..., 1] = pts_iso[..., 1] * (0.5 * L) + 0.5 * H - 0.5
        pts_px[..., 2] = np.clip(pts_iso[..., 2] * L, 0.35, 12.0)

        in_x = (pts_px[:, :, 0].max(axis=1) >= 2.0) & (pts_px[:, :, 0].min(axis=1) <= W - 3.0)
        in_y = (pts_px[:, :, 1].max(axis=1) >= 2.0) & (pts_px[:, :, 1].min(axis=1) <= H - 3.0)
        pts_px = pts_px[in_x & in_y]
        cl = cl[in_x & in_y]
        if len(pts_px) == 0:
            return np.zeros((0, 32, 3), dtype=np.float32)
        pts_px[:, :, 0] = np.clip(pts_px[:, :, 0], 0.0, float(W - 1))
        pts_px[:, :, 1] = np.clip(pts_px[:, :, 1], 0.0, float(H - 1))
        return split_closed_and_winding_px(pts_px, cl, n_points=32)


# ---------------------------------------------------------------------------
# 2. Vector Crop Extraction, Symmetry Co-Augmentation & GPU Tone/Raw Synthesis
# ---------------------------------------------------------------------------


def extract_crop_strokes_and_fill_px(
    pts_px: np.ndarray,
    fill_u8: np.ndarray | None,
    H: int,
    W: int,
    Hc: int,
    Wc: int,
    rng: np.random.Generator,
    n_points: int = 32,
) -> tuple[np.ndarray, np.ndarray | None, int, int]:
    """Extract an ink-centered `(Hc, Wc)` crop from `(H, W)` page, clipping straddling strokes & fill mask."""
    if H == Hc and W == Wc:
        return pts_px.copy(), (fill_u8.copy() if fill_u8 is not None else None), Hc, Wc

    eff_h = min(H, Hc)
    eff_w = min(W, Wc)
    max_x0 = max(0, W - eff_w)
    max_y0 = max(0, H - eff_h)

    if len(pts_px) > 0 and (max_x0 > 0 or max_y0 > 0) and rng.random() < 0.85:
        anchor_st = pts_px[int(rng.integers(0, len(pts_px)))]
        anchor_pt = anchor_st[int(rng.integers(0, len(anchor_st))), :2]
        jit_x = float(rng.uniform(-0.35 * eff_w, 0.35 * eff_w))
        jit_y = float(rng.uniform(-0.35 * eff_h, 0.35 * eff_h))
        x0 = int(np.clip(round(float(anchor_pt[0]) - 0.5 * eff_w + jit_x), 0, max_x0))
        y0 = int(np.clip(round(float(anchor_pt[1]) - 0.5 * eff_h + jit_y), 0, max_y0))
    else:
        x0 = int(rng.integers(0, max_x0 + 1)) if max_x0 > 0 else 0
        y0 = int(rng.integers(0, max_y0 + 1)) if max_y0 > 0 else 0

    fill_crop: np.ndarray | None = None
    if fill_u8 is not None:
        sub_f = fill_u8[y0 : y0 + eff_h, x0 : x0 + eff_w]
        if np.any(sub_f):
            if eff_h == Hc and eff_w == Wc:
                fill_crop = sub_f.copy()
            else:
                fill_crop = np.zeros((Hc, Wc), dtype=np.uint8)
                fill_crop[:eff_h, :eff_w] = sub_f

    if len(pts_px) == 0:
        return np.zeros((0, n_points, 3), dtype=np.float32), fill_crop, Hc, Wc

    x1_f = float(x0 + eff_w - 1)
    y1_f = float(y0 + eff_h - 1)
    xmin_s = pts_px[:, :, 0].min(axis=1)
    xmax_s = pts_px[:, :, 0].max(axis=1)
    ymin_s = pts_px[:, :, 1].min(axis=1)
    ymax_s = pts_px[:, :, 1].max(axis=1)

    ov = (xmax_s >= float(x0)) & (xmin_s <= x1_f) & (ymax_s >= float(y0)) & (ymin_s <= y1_f)
    if not np.any(ov):
        return np.zeros((0, n_points, 3), dtype=np.float32), fill_crop, Hc, Wc

    cand = pts_px[ov].copy()
    cand[:, :, 0] -= float(x0)
    cand[:, :, 1] -= float(y0)

    full_in = (
        (cand[:, :, 0].min(axis=1) >= 0.0)
        & (cand[:, :, 0].max(axis=1) <= float(eff_w - 1))
        & (cand[:, :, 1].min(axis=1) >= 0.0)
        & (cand[:, :, 1].max(axis=1) <= float(eff_h - 1))
    )

    out_list: list[np.ndarray] = []
    if np.any(full_in):
        out_list.extend(list(cand[full_in]))

    for st in cand[~full_in]:
        segs = _clip_polyline_to_box(st, 0.0, 0.0, float(eff_w - 1), float(eff_h - 1))
        for seg in segs:
            slen = float(np.linalg.norm(seg[1:, :2] - seg[:-1, :2], axis=-1).sum())
            if slen >= 2.0 or (slen >= 1.0 and float(seg[:, 2].mean()) >= 1.2):
                out_list.append(resample_polyline(seg.astype(np.float32), n_points=n_points, closed=False))

    if not out_list:
        return np.zeros((0, n_points, 3), dtype=np.float32), fill_crop, Hc, Wc
    arr = split_closed_and_winding_px(np.stack(out_list, axis=0).astype(np.float32), n_points=n_points)
    return arr, fill_crop, Hc, Wc


def _apply_d4_to_u8(arr: np.ndarray | None, do_fx: bool, do_fy: bool, do_r90: bool) -> np.ndarray | None:
    if arr is None:
        return None
    out_a = arr
    if do_fx:
        out_a = out_a[:, ::-1]
    if do_fy:
        out_a = out_a[::-1, :]
    if do_r90:
        out_a = np.rot90(out_a, k=-1)
    return np.ascontiguousarray(out_a)


def augment_strokes_and_fill_symmetry_px(
    pts_px: np.ndarray,
    fill_u8: np.ndarray | None,
    H: int,
    W: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Exact co-aligned pixel-space H-flip, V-flip, and (for square crops) 90-deg rotation."""
    st, fl, _ = augment_strokes_fill_and_aa_symmetry_px(pts_px, fill_u8, None, H, W, rng)
    return st, fl


def augment_strokes_fill_and_aa_symmetry_px(
    pts_px: np.ndarray,
    fill_u8: np.ndarray | None,
    aa_u8: np.ndarray | None,
    H: int,
    W: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Exact co-aligned pixel-space H-flip, V-flip, and (for square canvases) 90-deg rotation across strokes, fill & AA."""
    do_fx = bool(rng.random() < 0.5)
    do_fy = bool(rng.random() < 0.5)
    do_r90 = bool(H == W and rng.random() < 0.5)

    out = pts_px.copy()
    if len(out) > 0:
        if do_fx:
            out[:, :, 0] = float(W - 1) - out[:, :, 0]
        if do_fy:
            out[:, :, 1] = float(H - 1) - out[:, :, 1]
        if do_r90:
            old_x = out[:, :, 0].copy()
            old_y = out[:, :, 1].copy()
            out[:, :, 0] = float(H - 1) - old_y
            out[:, :, 1] = old_x
        out = canonicalize_open_strokes_v6_px(out)

    return out, _apply_d4_to_u8(fill_u8, do_fx, do_fy, do_r90), _apply_d4_to_u8(aa_u8, do_fx, do_fy, do_r90)


@torch.no_grad()
def _synthesize_screentone_layer_gpu(
    H: int,
    W: int,
    yy: torch.Tensor,
    xx: torch.Tensor,
    rng: np.random.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate realistic 2D halftone dot / sand / gray-wash screentone `(1, 1, H, W)` + region mask `(1, 1, H, W)`."""
    n_zones = int(rng.integers(1, 4))
    tone_img = torch.zeros((1, 1, H, W), device=device, dtype=torch.float32)
    tone_reg = torch.zeros((1, 1, H, W), device=device, dtype=torch.float32)

    for _ in range(n_zones):
        # 1) Build spatial region mask (sky/background band, panel box, or smooth organic blob)
        z_kind = int(rng.integers(0, 3))
        if z_kind == 0:
            # Half-plane / sky or floor band (like b46 sky!)
            ang_b = float(rng.uniform(-math.pi, math.pi))
            proj = (xx - 0.5 * W) * math.cos(ang_b) + (yy - 0.5 * H) * math.sin(ang_b)
            cut = float(rng.uniform(-0.25, 0.30)) * min(H, W)
            mask = (proj > cut).float()[None, None]
        elif z_kind == 1:
            # Rectangular manga panel / clothing patch
            rw = int(rng.uniform(0.22, 0.85) * W)
            rh = int(rng.uniform(0.22, 0.85) * H)
            x0 = int(rng.integers(0, max(1, W - rw + 1)))
            y0 = int(rng.integers(0, max(1, H - rh + 1)))
            mask = torch.zeros((1, 1, H, W), device=device, dtype=torch.float32)
            mask[:, :, y0 : y0 + rh, x0 : x0 + rw] = 1.0
        else:
            # Smooth low-frequency organic blob (hair tone / dress shadow like m065 & m093!)
            gh = max(6, H // 96)
            gw = max(6, W // 96)
            coarse = torch.randn((1, 1, gh, gw), device=device, dtype=torch.float32)
            up = F.interpolate(coarse, size=(H, W), mode="bicubic", align_corners=False)
            thr = float(rng.uniform(-0.15, 0.45))
            mask = torch.sigmoid((up - thr) * 8.0)
            mask = (mask > 0.5).float()

        # 2) Build screentone texture strictly from 2D dots / sand / gray wash (never 1D continuous pen lines!)
        t_kind = float(rng.random())
        if t_kind < 0.70:
            # Classic 2D rotated halftone dot screen (optionally gradient-modulated dot radius!)
            pitch = float(rng.uniform(3.6, 15.5))
            theta = float(rng.uniform(0.0, 0.5 * math.pi))
            ct, st = math.cos(theta), math.sin(theta)
            u = (xx * ct + yy * st) / pitch
            v = (-xx * st + yy * ct) / pitch
            if rng.random() < 0.5:
                # Hexagonal / staggered manga screen offset
                row_id = torch.floor(v + 0.5)
                u = u + 0.5 * (row_id % 2.0)
            du = (u - torch.round(u)) * pitch
            dv = (v - torch.round(v)) * pitch
            dist = torch.sqrt(du * du + dv * dv + 1e-6)

            r_base = pitch * float(rng.uniform(0.14, 0.43))
            if rng.random() < 0.45:
                # Smooth gradient halftone (sky fade!)
                g_ang = float(rng.uniform(-math.pi, math.pi))
                g_coord = ((xx / max(W, 1) - 0.5) * math.cos(g_ang) + (yy / max(H, 1) - 0.5) * math.sin(g_ang)) + 0.5
                r_dot = r_base * g_coord.clamp(0.15, 1.25)
            else:
                r_dot = torch.full_like(dist, r_base)

            aa_w = float(rng.uniform(0.45, 0.85))
            dot_ink = torch.sigmoid((r_dot - dist) / aa_w) * float(rng.uniform(0.48, 0.96))
            pat = dot_ink[None, None]
        elif t_kind < 0.78:
            # Stochastic sand / stipple grain screentone
            grain_res = int(rng.choice([1, 2]))
            sh, sw = max(2, H // grain_res), max(2, W // grain_res)
            noise = torch.rand((1, 1, sh, sw), device=device, dtype=torch.float32)
            density = float(rng.uniform(0.12, 0.42))
            pat_s = ((noise < density).float() * float(rng.uniform(0.35, 0.82)))
            pat = F.interpolate(pat_s, size=(H, W), mode="bilinear", align_corners=False) if grain_res > 1 else pat_s
        else:
            # Smooth flat gray wash or soft gradient surface (0.08..0.62 ink: suppresses hatching on gray areas!)
            g_base = float(rng.uniform(0.08, 0.56))
            g_ang = float(rng.uniform(-math.pi, math.pi))
            slope = float(rng.uniform(0.0, 0.28))
            grad = g_base + slope * ((xx / max(W, 1) - 0.5) * math.cos(g_ang) + (yy / max(H, 1) - 0.5) * math.sin(g_ang))
            pat = grad.clamp(0.05, 0.62)[None, None]

        tone_img = torch.where(mask > 0.5, pat, tone_img)
        tone_reg = torch.maximum(tone_reg, mask)

    return tone_img, tone_reg


@torch.no_grad()
def render_clean_batch_gpu(
    strokes_batch: list[np.ndarray],
    hw: tuple[int, int],
    device: torch.device,
    fills_batch: list[np.ndarray | None] | None = None,
    cached_aa_batch: list[np.ndarray | None] | None = None,
    perturb_prob: float = 0.0,
    tone_prob: float = 0.0,
    rng: np.random.Generator | None = None,
) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor, torch.Tensor]:
    """Render batched AA images `(B, 1, H, W)` + solid-beta + procedural screentone & raw-domain degradation.

    Returns `(img_b, gt_tensors, beta_mask_b, tone_mask_b)` on `device`.
    """
    H, W = int(hw[0]), int(hw[1])
    B = len(strokes_batch)
    n_pts = strokes_batch[0].shape[1] if (B > 0 and strokes_batch[0].ndim == 3) else 32
    gt_tensors: list[torch.Tensor] = [
        torch.from_numpy(np.ascontiguousarray(s_np, dtype=np.float32)).to(device=device) for s_np in strokes_batch
    ]

    beta_mask_b = torch.zeros((B, 1, H, W), device=device, dtype=torch.float32)
    if fills_batch is not None:
        for bi, f_u8 in enumerate(fills_batch):
            if f_u8 is not None:
                f_t = torch.from_numpy(np.ascontiguousarray(f_u8).astype(np.float32) / 255.0).to(device=device)
                beta_mask_b[bi, 0] = f_t

    all_cached = (
        cached_aa_batch is not None
        and len(cached_aa_batch) == B
        and all(a is not None and a.shape == (H, W) for a in cached_aa_batch)
    )
    if all_cached and cached_aa_batch is not None:
        fg_base = torch.empty((B, 1, H, W), device=device, dtype=torch.float32)
        for bi, a_u8 in enumerate(cached_aa_batch):
            assert a_u8 is not None
            fg_base[bi, 0] = torch.from_numpy(np.ascontiguousarray(a_u8).astype(np.float32) / 255.0).to(device=device)
        fg_base = torch.maximum(fg_base, beta_mask_b)
    else:
        max_k = max(max((len(s) for s in strokes_batch), default=0), 1)
        iso_b = torch.zeros((B, max_k, n_pts, 3), device=device, dtype=torch.float32)
        msk_b = torch.zeros((B, max_k), device=device, dtype=torch.float32)
        for bi, gt_t in enumerate(gt_tensors):
            if len(gt_t) > 0:
                iso_b[bi, : len(gt_t)] = pts_px_to_iso_torch(gt_t, (H, W))
                msk_b[bi, : len(gt_t)] = 1.0
        line_aa = render_strokes_deterministic(
            iso_b, msk_b, hw=(H, W), mode="aa", stroke_chunk=128, point_stride=1, tile_size=128
        )
        fg_base = torch.maximum(line_aa, beta_mask_b)

    img = fg_base.clone()
    tone_mask_b = torch.zeros((B, 1, H, W), device=device, dtype=torch.float32)

    if rng is None or (perturb_prob <= 0.0 and tone_prob <= 0.0):
        return img, gt_tensors, (beta_mask_b > 0.45).float(), tone_mask_b

    yy, xx = torch.meshgrid(
        torch.arange(H, device=device, dtype=torch.float32),
        torch.arange(W, device=device, dtype=torch.float32),
        indexing="ij",
    )

    # 1) Procedural Screentone / Halftone Background Overlay (target vectors stay 100% pure lines!)
    if tone_prob > 0.0:
        for bi in range(B):
            if rng.random() >= tone_prob:
                continue
            t_img, t_reg = _synthesize_screentone_layer_gpu(H, W, yy, xx, rng, device)
            fg_union = fg_base[bi : bi + 1]
            # Optional white halo / tone-scraping knockout around main foreground lines (25% prob)
            if rng.random() < 0.25:
                knock = F.max_pool2d(fg_union, kernel_size=5, stride=1, padding=2)
                t_img = t_img * (1.0 - (knock > 0.35).float())
                t_reg = t_reg * (1.0 - (knock > 0.35).float())
            img[bi : bi + 1] = torch.maximum(fg_union, t_img * (1.0 - fg_union))
            tone_mask_b[bi : bi + 1] = t_reg * (fg_union < 0.40).float()

    # 2) Raw-Raster Domain Randomization (ink gray variation, beta interior sheen, soft AA blur, paper floor)
    if perturb_prob > 0.0:
        k1d_3 = torch.tensor([0.22, 0.56, 0.22], device=device, dtype=torch.float32)
        k2d_3 = (k1d_3[:, None] * k1d_3[None, :])[None, None, :, :]
        k1d_5 = torch.tensor([0.06, 0.24, 0.40, 0.24, 0.06], device=device, dtype=torch.float32)
        k2d_5 = (k1d_5[:, None] * k1d_5[None, :])[None, None, :, :]
        blur3 = F.conv2d(img, k2d_3, padding=1)
        blur5 = F.conv2d(img, k2d_5, padding=2)

        for bi in range(B):
            if rng.random() >= perturb_prob:
                continue
            cur = img[bi : bi + 1]

            # (a) Solid-beta interior hair sheen / shading variation (cures m065 / m435 contour loss on orig.png!)
            bf_cur = beta_mask_b[bi : bi + 1]
            if bool((bf_cur > 0.5).any()) and rng.random() < 0.45:
                # Keep outer 3px contour crisp while modulating interior fill brightness
                bf_inner = -F.max_pool2d(-bf_cur, kernel_size=7, stride=1, padding=3)
                gh, gw = max(4, H // 64), max(4, W // 64)
                sheen = F.interpolate(
                    torch.rand((1, 1, gh, gw), device=device, dtype=torch.float32),
                    size=(H, W),
                    mode="bicubic",
                    align_corners=False,
                )
                dip = float(rng.uniform(0.12, 0.42)) * (sheen > 0.55).float() * (bf_inner > 0.6).float()
                cur = (cur - dip).clamp(0.0, 1.0)

            # (b) Variable ink peak darkness — include faint pencil / light-ink lines (0.16..1.00) on clean paper!
            has_tone_here = bool((tone_mask_b[bi : bi + 1] > 0.35).any())
            if rng.random() < 0.72:
                if (not has_tone_here) and rng.random() < 0.38:
                    # Spatially mixed dark ink + faint pencil lines (0.16..0.52) on clean white background
                    if rng.random() < 0.5:
                        ink_peak = float(rng.uniform(0.16, 0.50))
                        cur = cur * ink_peak
                    else:
                        g_ang = float(rng.uniform(-math.pi, math.pi))
                        coord = ((xx / max(W, 1) - 0.5) * math.cos(g_ang) + (yy / max(H, 1) - 0.5) * math.sin(g_ang)) + 0.5
                        low_p = float(rng.uniform(0.16, 0.42))
                        ink_map = (low_p + (1.0 - low_p) * coord.clamp(0.0, 1.0))[None, None]
                        cur = cur * ink_map
                else:
                    ink_peak = float(rng.uniform(0.45, 1.00))
                    cur = cur * ink_peak

            # (c) Scanner / AI-generation edge softness or unsharp ringing
            u_b = float(rng.random())
            if u_b < 0.45:
                a_b = float(rng.uniform(-0.20, 0.42))
                cur = cur * (1.0 - a_b) + blur3[bi : bi + 1] * a_b
            elif u_b < 0.70:
                a_b = float(rng.uniform(0.15, 0.48))
                cur = cur * (1.0 - a_b) + blur5[bi : bi + 1] * a_b

            # (d) Wide AA gamma jitter (thickness / threshold tolerance)
            gamma = float(rng.uniform(0.62, 1.50))
            cur = cur.clamp(1e-5, 1.0) ** gamma

            # (e) Off-white residual paper background floor & sensor micro-noise
            if rng.random() < 0.45:
                bg_floor = float(rng.uniform(0.005, 0.055))
                cur = cur * (1.0 - bg_floor) + bg_floor
            if rng.random() < 0.55:
                sigma = float(rng.uniform(0.003, 0.016))
                cur = cur + torch.randn_like(cur) * sigma

            img[bi : bi + 1] = cur.clamp(0.0, 1.0)

    return img, gt_tensors, (beta_mask_b > 0.45).float(), (tone_mask_b > 0.35).float()


# ---------------------------------------------------------------------------
# 3. Gate-1 Overfit Pool & Untiled Evaluation + 5-Column 2x-Zoom Visual Grid
# ---------------------------------------------------------------------------


def select_overfit_10_pages(
    train_bank: CleanLineV6Bank | None,
    geom_bank: CleanLineV6Bank | None = None,
    seed: int = 2026,
) -> list[dict[str, Any]]:
    """Select diverse real Train pages (including thick, short-detail, beta, 2048px) + geom + calligraphic scenes."""
    selected: list[dict[str, Any]] = []

    if train_bank is not None and len(train_bank) > 0:
        # Include 2048px (m213) while capping K <= 2200 so physical VRAM stays ~14-17 GB with zero WDDM swap!
        priority_ids = ["m485", "m100", "m165", "b01", "m247", "m213"]
        used_ids: set[str] = set()
        for pid in priority_ids:
            if pid in train_bank.by_id and len(selected) < 7:
                selected.append(train_bank.by_id[pid])
                used_ids.add(pid)

        rem = [
            p
            for p in train_bank.pages
            if p["id"] not in used_ids
            and max(p["H"], p["W"]) <= MAX_TRAIN_FULLPAGE_SIDE
            and 30 <= p["n_strokes"] <= MAX_TRAIN_FULLPAGE_STROKES
        ]
        sorters = [
            lambda p: -p["n_thick"],
            lambda p: -p["n_short"],
        ]
        for key_fn in sorters:
            if len(selected) >= 7:
                break
            cands = sorted([p for p in rem if p["id"] not in used_ids], key=key_fn)
            if cands:
                selected.append(cands[0])
                used_ids.add(cands[0]["id"])

    # Include 1 dense repeating/parallel geometric scene from synth_geom_v1 Train split!
    if geom_bank is not None and len(geom_bank) > 0 and len(selected) < 8:
        g_cands = [p for p in geom_bank.pages if 60 <= p["n_strokes"] <= 600]
        if g_cands:
            selected.append(g_cands[0])

    synth_specs = [
        ("synth_solid_beta", 640, 640, "solid_beta"),
        ("synth_thick_eyelash", 640, 640, "thick_eyelash"),
        ("synth_crossing_hair", 640, 640, "crossing_hair"),
        ("synth_geom_loops", 512, 512, "geom_loops"),
    ]
    target_total = 10 if (train_bank is not None and len(train_bank) > 0) else 4
    si = 0
    while len(selected) < target_total:
        sid, sh, sw, fam = synth_specs[si % len(synth_specs)]
        tag = sid if si < len(synth_specs) else f"{sid}_{si}"
        pts, fill_u8 = sample_calligraphic_scene_with_fill_px(
            sh, sw, np.random.default_rng(seed + 101 + si), n_points=32, family=fam
        )
        selected.append(
            {
                "id": tag,
                "H": sh,
                "W": sw,
                "pts_px": pts,
                "fill_u8": fill_u8,
                "aa_path": None,
                "n_strokes": len(pts),
                "n_thick": int((pts[:, :, 2].mean(axis=1) >= 2.2).sum()) if len(pts) > 0 else 0,
                "n_short": int(
                    (np.linalg.norm(pts[:, 1:, :2] - pts[:, :-1, :2], axis=-1).sum(axis=1) < 15.0).sum()
                )
                if len(pts) > 0
                else 0,
            }
        )
        si += 1

    return selected


def _pick_dense_zoom_roi(img_2d: np.ndarray, zoom_size: int = 256) -> tuple[int, int, int, int]:
    H, W = img_2d.shape
    zh = min(H, zoom_size)
    zw = min(W, zoom_size)
    if H <= zh and W <= zw:
        return 0, 0, W, H

    t = torch.from_numpy(img_2d)[None, None].float()
    stride = 16
    pooled = F.avg_pool2d(t, kernel_size=(zh, zw), stride=stride)[0, 0]
    if pooled.numel() == 0:
        return 0, 0, zw, zh
    best_flat = int(torch.argmax(pooled).item())
    gw = pooled.shape[1]
    gy, gx = divmod(best_flat, gw)
    y0 = min(H - zh, gy * stride)
    x0 = min(W - zw, gx * stride)
    return x0, y0, x0 + zw, y0 + zh


def _render_stage_a_preview_rgb(cl_prob_s2: np.ndarray, rad_s2_px: np.ndarray) -> np.ndarray:
    cmap = plt.get_cmap("turbo")
    r_norm = np.clip((rad_s2_px - 0.4) / 5.6, 0.0, 1.0)
    heat_rgb = cmap(r_norm)[..., :3].astype(np.float32)
    alpha = np.clip(cl_prob_s2, 0.0, 1.0)[..., None]
    white = np.ones_like(heat_rgb)
    return np.clip(white * (1.0 - alpha) + heat_rgb * alpha, 0.0, 1.0)


@torch.no_grad()
def evaluate_pages_v6(
    model: DeformableStrokeDETR,
    pages: list[dict[str, Any]],
    device: torch.device,
    max_queries_eval: int = 5120,
    vis_path: Path | None = None,
    step_label: str = "",
    max_vis_rows: int = 10,
    cluster_nms: bool = True,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Evaluate `model` untiled at fixed `p >= 0.5` with `vector_metrics.py` + 5-col 2x-Zoom PNG."""
    was_train = model.training
    model.eval()

    rows: list[dict[str, Any]] = []
    vis_items: list[dict[str, Any]] = []

    for pg in pages:
        H, W = int(pg["H"]), int(pg["W"])
        gt_np = pg["pts_px"]
        gt_t = torch.from_numpy(np.ascontiguousarray(gt_np, dtype=np.float32)).to(device=device)

        if pg.get("aa_path") is not None and Path(pg["aa_path"]).is_file():
            aa_u8 = np.asarray(Image.open(pg["aa_path"]).convert("L"), dtype=np.uint8)
            img = torch.from_numpy(aa_u8.astype(np.float32) / 255.0).to(device=device)[None, None]
        else:
            if len(gt_np) > 0:
                img = render_strokes_deterministic(
                    pts_px_to_iso_torch(gt_t, (H, W)).unsqueeze(0),
                    hw=(H, W),
                    mode="aa",
                    stroke_chunk=128,
                    point_stride=1,
                    tile_size=128,
                )
            else:
                img = torch.zeros((1, 1, H, W), device=device, dtype=torch.float32)
            f_u8 = get_page_beta_fill_u8(pg)
            if f_u8 is not None:
                f_t = torch.from_numpy(np.ascontiguousarray(f_u8).astype(np.float32) / 255.0).to(device=device)
                img[0, 0] = torch.maximum(img[0, 0], f_t)

        s_cap = min(max_queries_eval, 2560) if max(H, W) <= 800 else max_queries_eval
        t0 = time.perf_counter()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(img, max_queries=s_cap)
        if cluster_nms and getattr(model, "cross_cell_nms", False):
            pred_t = merge_converged_curve_clusters(
                out["pts_px"][0],
                out["exist_logit"][0],
                out["query_valid_mask"][0],
                exist_thresh=0.5,
                centerline_logit_s2=out["centerline_logit"][0, 0],
                region_logit_s2=out["region_logit"][0] if out.get("region_logit") is not None else None,
            )
        else:
            keep = out["query_valid_mask"][0] & (out["exist_logit"][0] > 0.0)
            pred_t = out["pts_px"][0, keep]
        if device.type == "cuda":
            torch.cuda.synchronize()
        sec = time.perf_counter() - t0

        m = evaluate_vector_structure(pred_t, gt_t, hw=(H, W), device=device)
        m["id"] = pg["id"]
        m["hw"] = [H, W]
        m["sec"] = round(sec, 3)
        m["composite_score"] = round(compute_vector_composite_score(m), 5)
        rows.append(m)

        if vis_path is not None and len(vis_items) < max_vis_rows:
            gt_bin = (
                render_strokes_deterministic(
                    pts_px_to_iso_torch(gt_t, (H, W)).unsqueeze(0), hw=(H, W), mode="hard", stroke_chunk=128, tile_size=128
                )[0, 0]
                if len(gt_t) > 0
                else torch.zeros((H, W), device=device)
            )
            pr_bin = (
                render_strokes_deterministic(
                    pts_px_to_iso_torch(pred_t, (H, W)).unsqueeze(0), hw=(H, W), mode="hard", stroke_chunk=128, tile_size=128
                )[0, 0]
                if len(pred_t) > 0
                else torch.zeros((H, W), device=device)
            )
            pr_aa = (
                render_strokes_deterministic(
                    pts_px_to_iso_torch(pred_t, (H, W)).unsqueeze(0), hw=(H, W), mode="aa", stroke_chunk=128, tile_size=128
                )[0, 0]
                if len(pred_t) > 0
                else torch.zeros((H, W), device=device)
            )
            h2, w2 = (H + 1) // 2, (W + 1) // 2
            cl_s2 = torch.sigmoid(out["centerline_logit"][0, 0, :h2, :w2].float()).cpu().numpy()
            rad_s2 = out["radius_s2_px"][0, 0, :h2, :w2].float().cpu().numpy()
            vis_items.append(
                {
                    "meta": m,
                    "gt_aa": img[0, 0].float().cpu().numpy(),
                    "pr_aa": pr_aa.float().cpu().numpy(),
                    "gt_bin": gt_bin.float().cpu().numpy(),
                    "pr_bin": pr_bin.float().cpu().numpy(),
                    "pred_px": pred_t.float().cpu().numpy(),
                    "cl_s2": cl_s2,
                    "rad_s2": rad_s2,
                }
            )

    if was_train:
        model.train()

    if not rows:
        return {}, []

    summary = {
        "n_pages": len(rows),
        "composite_score": float(np.mean([r["composite_score"] for r in rows])),
        "med_composite_score": float(np.median([r["composite_score"] for r in rows])),
        "strict_iou": float(np.mean([r["strict_iou"] for r in rows])),
        "med_strict_iou": float(np.median([r["strict_iou"] for r in rows])),
        "f1_1px": float(np.mean([r["f1_1px"] for r in rows])),
        "f1_2px": float(np.mean([r["f1_2px"] for r in rows])),
        "f1_1to1": float(np.mean([r["f1_1to1"] for r in rows])),
        "prec_1to1": float(np.mean([r["prec_1to1"] for r in rows])),
        "rec_1to1": float(np.mean([r["rec_1to1"] for r in rows])),
        "width_rel_err": float(np.mean([r["width_rel_err"] for r in rows])),
        "detail_recall_short": float(np.mean([r["detail_recall_short"] for r in rows])),
        "detail_recall_mid": float(np.mean([r["detail_recall_mid"] for r in rows])),
        "detail_recall_long": float(np.mean([r["detail_recall_long"] for r in rows])),
        "thick_multiplicity": float(np.mean([r["thick_multiplicity"] for r in rows])),
        "total_parallel_doubles": int(sum(int(r["parallel_overlap_doubles"]) for r in rows)),
        "total_long_splits": int(sum(int(r["longitudinal_splits"]) for r in rows)),
        "mean_sec": float(np.mean([r["sec"] for r in rows])),
    }

    if vis_path is not None and vis_items:
        _save_v6_zoom_grid(vis_items, vis_path, summary, step_label=step_label)

    return summary, rows


def _save_v6_zoom_grid(
    vis_items: list[dict[str, Any]],
    vis_path: Path,
    summary: dict[str, Any],
    step_label: str = "",
) -> None:
    """Save 5-column visual gate PNG: Input AA | Pred Vectors | 2x Zoom Pred | 2x Zoom Error | Stage-A /2 CL+Radius."""
    n_rows = len(vis_items)
    fig, axes = plt.subplots(n_rows, 5, figsize=(19.5, 3.5 * n_rows), squeeze=False)
    cmap = plt.get_cmap("tab20")

    for r_idx, item in enumerate(vis_items):
        m = item["meta"]
        gt_aa = item["gt_aa"]
        pr_aa = item["pr_aa"]
        pred_px = item["pred_px"]
        H, W = gt_aa.shape
        zx0, zy0, zx1, zy1 = _pick_dense_zoom_roi(gt_aa, zoom_size=256)

        ax0 = axes[r_idx, 0]
        ax0.imshow(1.0 - gt_aa, cmap="gray", vmin=0.0, vmax=1.0)
        rect = plt.Rectangle((zx0, zy0), zx1 - zx0, zy1 - zy0, fill=False, edgecolor="#1f77b4", lw=1.0, ls="--")
        ax0.add_patch(rect)
        ax0.set_xticks([])
        ax0.set_yticks([])
        ax0.set_title(f"{m['id']} ({W}x{H}) GT={m['gt_k']}", fontsize=8.5)

        ax1 = axes[r_idx, 1]
        ax1.imshow(1.0 - 0.20 * gt_aa, cmap="gray", vmin=0.0, vmax=1.0)
        step_d = max(1, len(pred_px) // 2000)
        for k in range(0, len(pred_px), step_d):
            ax1.plot(pred_px[k, :, 0], pred_px[k, :, 1], color=cmap(k % 20), lw=0.9, alpha=0.92)
        ax1.set_xlim(0, W)
        ax1.set_ylim(H, 0)
        ax1.set_xticks([])
        ax1.set_yticks([])
        ax1.set_title(
            f"Pred={m['pred_k']} F1_1to1={m['f1_1to1']:.3f} mult={m['thick_multiplicity']:.2f}x (dbl={m['parallel_overlap_doubles']})",
            fontsize=8,
        )

        ax2 = axes[r_idx, 2]
        ax2.imshow(1.0 - 0.35 * pr_aa[zy0:zy1, zx0:zx1], cmap="gray", vmin=0.0, vmax=1.0, extent=[zx0, zx1, zy1, zy0])
        for k in range(len(pred_px)):
            st = pred_px[k]
            if st[:, 0].max() < zx0 or st[:, 0].min() > zx1 or st[:, 1].max() < zy0 or st[:, 1].min() > zy1:
                continue
            col = cmap(k % 20)
            ax2.plot(st[:, 0], st[:, 1], color=col, lw=1.35, alpha=0.95)
            ax2.scatter([st[0, 0], st[-1, 0]], [st[0, 1], st[-1, 1]], color=col, s=7.0, zorder=4)
        ax2.set_xlim(zx0, zx1)
        ax2.set_ylim(zy1, zy0)
        ax2.set_xticks([])
        ax2.set_yticks([])
        ax2.set_title(f"2x Zoom Pred (w_err={m['width_rel_err']:.3f})", fontsize=8)

        ax3 = axes[r_idx, 3]
        err_rgb = _make_error_overlay(item["pr_bin"][zy0:zy1, zx0:zx1], item["gt_bin"][zy0:zy1, zx0:zx1])
        ax3.imshow(err_rgb)
        ax3.set_xticks([])
        ax3.set_yticks([])
        ax3.set_title(
            f"2x Error IoU={m['strict_iou']:.3f} F1@1={m['f1_1px']:.3f} <15px={m['detail_recall_short']:.2f}",
            fontsize=8,
        )

        ax4 = axes[r_idx, 4]
        s2_rgb = _render_stage_a_preview_rgb(item["cl_s2"], item["rad_s2"])
        ax4.imshow(s2_rgb)
        ax4.set_xticks([])
        ax4.set_yticks([])
        ax4.set_title("Stage-A /2 Centerline + Radius", fontsize=8)

    fig.suptitle(
        f"DeformableStrokeDETR v6.2 {step_label} | Score={summary['composite_score']:.4f} | "
        f"F1_1to1={summary['f1_1to1']:.4f} IoU={summary['strict_iou']:.4f} "
        f"ShortRec={summary['detail_recall_short']:.3f} ThickMult={summary['thick_multiplicity']:.3f}x "
        f"(ParDoubles={summary['total_parallel_doubles']})",
        fontsize=11,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.982])
    vis_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(vis_path, dpi=135)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4. EMA, Backward-Compatible Checkpointing & Main Training Loop
# ---------------------------------------------------------------------------


@torch.no_grad()
def update_ema_v6(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
    for b_ema, b in zip(ema_model.buffers(), model.buffers()):
        b_ema.data.copy_(b.data)


def _cosine_interp(v_start: float, v_end: float, progress: float) -> float:
    p = min(max(progress, 0.0), 1.0)
    return v_end + 0.5 * (v_start - v_end) * (1.0 + math.cos(math.pi * p))


def _auto_batch_size(base_bs: int, H: int, W: int) -> int:
    area = H * W
    if area <= 640 * 640:
        return base_bs
    if area <= 768 * 768:
        return max(1, min(base_bs, 6))
    if area <= 1024 * 1024:
        return max(1, min(base_bs, 3))
    if area <= 1280 * 1536:
        return max(1, min(base_bs, 2))
    return 1


def save_v6_checkpoint(
    path: Path,
    step: int,
    model: DeformableStrokeDETR,
    ema_model: DeformableStrokeDETR,
    optimizer: torch.optim.Optimizer,
    config: dict[str, Any],
    best_score: float,
    metrics: dict[str, Any] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp.pt")
    torch.save(
        {
            "step": int(step),
            "config": config,
            "model": model.state_dict(),
            "ema_model": ema_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "best_score": float(best_score),
            "metrics": metrics or {},
        },
        tmp_path,
    )
    tmp_path.replace(path)


def load_v6_checkpoint(
    ckpt_path: Path,
    device: torch.device,
    use_ema: bool = True,
) -> tuple[DeformableStrokeDETR, dict[str, Any]]:
    """Load either v6.1 (E37) or v6.2 `DeformableStrokeDETR` checkpoint transparently."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = ckpt["ema_model"] if (use_ema and "ema_model" in ckpt) else ckpt["model"]
    cfg = dict(ckpt["config"])
    # Auto-detect legacy v6.1 checkpoints that lacked v6.2 heads/flags
    if "midpoint_anchored" not in cfg and "backbone.region_out.weight" not in state:
        cfg.update(
            {
                "midpoint_anchored": False,
                "use_region_head": False,
                "use_endpoint_probes": False,
                "use_corner_residual": False,
                "cross_cell_nms": False,
            }
        )
    model = DeformableStrokeDETR(**cfg).to(device)
    model.load_state_dict(state)
    model.eval()
    return model, ckpt


def main() -> None:
    ap = argparse.ArgumentParser(description="Zero-Heuristic Trainer for Vectorizer v6.2 DeformableStrokeDETR")
    ap.add_argument("--data-dir", type=Path, default=Path("data/pentrace_clean_v2"))
    ap.add_argument("--geom-dir", type=Path, default=Path("data/synth_geom_v1"))
    ap.add_argument("--three-d-dir", type=Path, default=Path("data/pretrain_v3_dense128"))
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/deform_v62"))
    ap.add_argument("--resume", type=Path, default=None)

    ap.add_argument("--overfit-10", action="store_true", help="Gate 1: Overfit & verify on diverse real + geom + synth pool")
    ap.add_argument("--dry-run-synth", action="store_true", help="Fast standalone synthetic dry-run")

    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--warmup-steps", type=int, default=500)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--ema-decay", type=float, default=0.996)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=2026)

    ap.add_argument("--k-xy", type=int, default=28)
    ap.add_argument("--k-r", type=int, default=8)
    ap.add_argument("--d-model", type=int, default=512)
    ap.add_argument("--decoder-layers", type=int, default=6)
    ap.add_argument("--max-queries-train", type=int, default=1792)
    ap.add_argument("--max-queries-fullpage-train", type=int, default=3584)
    ap.add_argument("--max-queries-eval", type=int, default=5120)
    ap.add_argument(
        "--vram-fraction",
        type=float,
        default=0.88,
        help="Hard physical VRAM ceiling fraction (0.88 = ~21.1 GiB on 24 GB) to prevent Windows WDDM shared-RAM swap",
    )

    ap.add_argument("--geom-prob-init", type=float, default=0.14)
    ap.add_argument("--geom-prob-end", type=float, default=0.10)
    ap.add_argument("--callig-prob-init", type=float, default=0.16)
    ap.add_argument("--callig-prob-end", type=float, default=0.10)
    ap.add_argument("--p3d-init", type=float, default=0.14)
    ap.add_argument("--p3d-end", type=float, default=0.03)
    ap.add_argument("--fullpage-prob", type=float, default=0.25)
    ap.add_argument("--perturb-prob", type=float, default=0.65)
    ap.add_argument("--tone-prob", type=float, default=0.45)
    args = ap.parse_args()

    total_steps = args.steps if args.steps is not None else (3000 if args.overfit_10 else 30000)
    eff_warmup = min(args.warmup_steps, max(1, total_steps // 5))

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda" and 0.1 < args.vram_fraction < 1.0:
        torch.cuda.set_per_process_memory_fraction(float(args.vram_fraction), device=torch.cuda.current_device())
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train_bank: CleanLineV6Bank | None = None
    val_bank: CleanLineV6Bank | None = None
    geom_train_bank: CleanLineV6Bank | None = None
    geom_val_bank: CleanLineV6Bank | None = None
    bank_3d: Clean3DV6Bank | None = None

    if not args.dry_run_synth:
        train_bank = CleanLineV6Bank(args.data_dir, split_id=0, apply_winding_split=True)
        if args.geom_dir.is_dir() and (args.geom_dir / "metadata.json").is_file():
            geom_train_bank = CleanLineV6Bank(args.geom_dir, split_id=0, apply_winding_split=True)
            geom_val_bank = CleanLineV6Bank(args.geom_dir, split_id=1, apply_winding_split=True)
        if not args.overfit_10:
            val_bank = CleanLineV6Bank(args.data_dir, split_id=1, apply_winding_split=True)
            if args.p3d_init > 0.0 and args.three_d_dir.is_dir():
                try:
                    bank_3d = Clean3DV6Bank(args.three_d_dir, split_id=0)
                except FileNotFoundError:
                    bank_3d = None

    if args.overfit_10 or args.dry_run_synth:
        overfit_pages = select_overfit_10_pages(train_bank, geom_bank=geom_train_bank, seed=args.seed)
        eval_pages = overfit_pages
        print(
            f"[train_deform_v6.2] Gate-1 Overfit Pool ({len(overfit_pages)} pages): "
            + ", ".join(f"{p['id']}({p['W']}x{p['H']},K={p['n_strokes']})" for p in overfit_pages),
            flush=True,
        )
    else:
        assert train_bank is not None and val_bank is not None
        overfit_pages = []
        eval_pages = val_bank.pages
        print(
            f"[train_deform_v6.2] Full Training: train={len(train_bank)} pages "
            f"(hw_buckets={len(train_bank.by_hw)}, max_res={max(max(hw) for hw in train_bank.by_hw)}px), "
            f"val={len(val_bank)} pages, geom={'enabled (' + str(len(geom_train_bank)) + ')' if geom_train_bank else 'off'}, "
            f"3d={'enabled (' + str(len(bank_3d)) + ')' if bank_3d else 'off'}",
            flush=True,
        )

    model_cfg = {
        "n_points": 32,
        "k_xy": int(args.k_xy),
        "k_r": int(args.k_r),
        "d_model": int(args.d_model),
        "nhead": 8,
        "axial_layers": 3,
        "decoder_layers": int(args.decoder_layers),
        "max_queries_base": int(args.max_queries_train),
        "max_queries_highres": int(args.max_queries_fullpage_train),
        "midpoint_anchored": True,
        "use_region_head": True,
        "use_endpoint_probes": True,
        "use_corner_residual": True,
        "cross_cell_nms": True,
    }

    model = DeformableStrokeDETR(**model_cfg).to(device)
    ema_model = copy.deepcopy(model).to(device)
    ema_model.eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    criterion = DeformableStrokeLoss().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=args.weight_decay,
    )

    start_step = 0
    best_score = -1.0
    is_pilot_branch = False
    if args.resume is not None and args.resume.is_file():
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        if "ema_model" in ckpt:
            ema_model.load_state_dict(ckpt["ema_model"])
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        start_step = int(ckpt.get("step", 0))
        is_pilot_branch = args.out_dir.resolve() != args.resume.parent.resolve()
        best_score = -1.0 if is_pilot_branch else float(ckpt.get("best_score", -1.0))
        print(
            f"[train_deform_v6.2] Resumed from {args.resume} at step {start_step} "
            f"(pilot_branch={is_pilot_branch}, best_score={best_score:.4f})",
            flush=True,
        )

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[train_deform_v6.2] Model={n_params / 1e6:.2f}M params | steps={start_step}->{total_steps} bs={args.batch_size} lr={args.lr} "
        f"tone_prob={args.tone_prob} perturb_prob={args.perturb_prob}",
        flush=True,
    )

    def _lr_at_step(st: int) -> float:
        if is_pilot_branch and start_step > 0:
            rel_st = st - start_step
            span = max(1, total_steps - start_step)
            w_pilot = min(150, max(1, span // 8))
            if rel_st <= w_pilot:
                return args.lr * (0.20 + 0.80 * (float(rel_st) / float(w_pilot)))
            prog_p = float(rel_st - w_pilot) / float(max(span - w_pilot, 1))
            return args.lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * min(prog_p, 1.0))))
        if st <= eff_warmup:
            return args.lr * (float(st) / float(max(eff_warmup, 1)))
        prog = float(st - eff_warmup) / float(max(total_steps - eff_warmup, 1))
        return args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0))))

    model.train()
    t_run = time.perf_counter()
    running_stats: dict[str, float] = defaultdict(float)
    running_n = 0
    prev_hw: tuple[int, int] = (0, 0)
    history_path = args.out_dir / "eval_history.jsonl"

    for step in range(start_step + 1, total_steps + 1):
        cur_lr = _lr_at_step(step)
        for pg_opt in optimizer.param_groups:
            pg_opt["lr"] = cur_lr

        progress = float(step - 1) / float(max(total_steps - 1, 1))
        # Anneal Stage-A raw-ink fallback from 0.35 -> 0.06 over first 2,200 steps so step-0 recall is 100%
        # while converged proposals rely cleanly on Stage-A centerline ridges!
        fb_prog = min(float(step) / 2200.0, 1.0)
        ink_fb_w = 0.35 + (0.06 - 0.35) * fb_prog

        # --- Sample Training Batch ---
        cached_aa_b: list[np.ndarray | None] | None = None
        if args.overfit_10 or args.dry_run_synth:
            use_full = rng.random() < 0.40
            if use_full:
                pg = overfit_pages[int(rng.integers(0, len(overfit_pages)))]
                Hc, Wc = pg["H"], pg["W"]
                bs = _auto_batch_size(args.batch_size, Hc, Wc)
                same_hw = [p for p in overfit_pages if p["H"] == Hc and p["W"] == Wc]
                strokes_b = []
                fills_b: list[np.ndarray | None] = []
                cached_aa_b = []
                for _ in range(bs):
                    pick_p = same_hw[int(rng.integers(0, len(same_hw)))]
                    strokes_b.append(pick_p["pts_px"].copy())
                    fills_b.append(get_page_beta_fill_u8(pick_p))
                    cached_aa_b.append(get_page_clean_aa_u8(pick_p))
            else:
                Hc, Wc = CROP_BUCKETS_V6[int(rng.integers(0, len(CROP_BUCKETS_V6)))]
                bs = _auto_batch_size(args.batch_size, Hc, Wc)
                strokes_b = []
                fills_b = []
                for _ in range(bs):
                    pg = overfit_pages[int(rng.integers(0, len(overfit_pages)))]
                    st_c, fl_c, _, _ = extract_crop_strokes_and_fill_px(
                        pg["pts_px"], get_page_beta_fill_u8(pg), pg["H"], pg["W"], Hc, Wc, rng
                    )
                    strokes_b.append(st_c)
                    fills_b.append(fl_c)
            eff_perturb = 0.25 if (not args.dry_run_synth) else 0.0
            eff_tone = 0.25 if (not args.dry_run_synth) else 0.0
        else:
            assert train_bank is not None
            p_geom = _cosine_interp(args.geom_prob_init, args.geom_prob_end, progress) if geom_train_bank is not None else 0.0
            p_callig = _cosine_interp(args.callig_prob_init, args.callig_prob_end, progress)
            p_3d = _cosine_interp(args.p3d_init, args.p3d_end, progress) if bank_3d is not None else 0.0

            is_fullpage = bool(rng.random() < args.fullpage_prob)
            # Filter full-page training candidates to <= MAX_TRAIN_FULLPAGE_SIDE (2048px) & <= MAX_TRAIN_FULLPAGE_STROKES (2200)
            # so physical VRAM stays safely below the 0.84 ceiling; denser >2200-stroke pages train via 1024px crops & eval untiled.
            safe_full_hw = [
                hw
                for hw, pool in train_bank.by_hw.items()
                if max(hw) <= MAX_TRAIN_FULLPAGE_SIDE and any(p["n_strokes"] <= MAX_TRAIN_FULLPAGE_STROKES for p in pool)
            ]
            if is_fullpage and safe_full_hw:
                Hc, Wc = safe_full_hw[int(rng.integers(0, len(safe_full_hw)))]
                bs = _auto_batch_size(args.batch_size, Hc, Wc)
                same_hw_pool = [p for p in train_bank.by_hw[(Hc, Wc)] if p["n_strokes"] <= MAX_TRAIN_FULLPAGE_STROKES]
                strokes_b = []
                fills_b = []
                cached_aa_b = []
                for _ in range(bs):
                    pg = same_hw_pool[int(rng.integers(0, len(same_hw_pool)))]
                    st_c, fl_c, aa_c = augment_strokes_fill_and_aa_symmetry_px(
                        pg["pts_px"], get_page_beta_fill_u8(pg), get_page_clean_aa_u8(pg), Hc, Wc, rng
                    )
                    strokes_b.append(st_c)
                    fills_b.append(fl_c)
                    cached_aa_b.append(aa_c)
            else:
                Hc, Wc = CROP_BUCKETS_V6[int(rng.integers(0, len(CROP_BUCKETS_V6)))]
                bs = _auto_batch_size(args.batch_size, Hc, Wc)
                strokes_b = []
                fills_b = []
                for _ in range(bs):
                    u = float(rng.random())
                    if u < p_geom and geom_train_bank is not None:
                        gpg = geom_train_bank.pages[int(rng.integers(0, len(geom_train_bank)))]
                        st_c, fl_c, _, _ = extract_crop_strokes_and_fill_px(
                            gpg["pts_px"], None, gpg["H"], gpg["W"], Hc, Wc, rng
                        )
                    elif u < p_geom + p_callig:
                        st_c, fl_c = sample_calligraphic_scene_with_fill_px(Hc, Wc, rng, n_points=32)
                    elif u < p_geom + p_callig + p_3d and bank_3d is not None:
                        st_c = bank_3d.sample_px(Hc, Wc, rng)
                        fl_c = None
                    else:
                        pg = train_bank.pages[int(rng.integers(0, len(train_bank)))]
                        st_c, fl_c, _, _ = extract_crop_strokes_and_fill_px(
                            pg["pts_px"], get_page_beta_fill_u8(pg), pg["H"], pg["W"], Hc, Wc, rng
                        )
                    st_c, fl_c = augment_strokes_and_fill_symmetry_px(st_c, fl_c, Hc, Wc, rng)
                    strokes_b.append(st_c)
                    fills_b.append(fl_c)
            eff_perturb = args.perturb_prob
            eff_tone = args.tone_prob

        if device.type == "cuda" and (Hc, Wc) != prev_hw:
            torch.cuda.empty_cache()
        prev_hw = (Hc, Wc)

        img_b, gt_list, beta_m_b, tone_m_b = render_clean_batch_gpu(
            strokes_b,
            (Hc, Wc),
            device,
            fills_batch=fills_b,
            cached_aa_batch=cached_aa_b,
            perturb_prob=eff_perturb,
            tone_prob=eff_tone,
            rng=rng,
        )
        s_cap = args.max_queries_train if max(Hc, Wc) <= 800 else args.max_queries_fullpage_train

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            outputs = model(img_b, max_queries=s_cap, ink_fallback_weight=ink_fb_w)
            loss, stats = criterion(outputs, gt_list, gt_beta_mask=beta_m_b, gt_tone_mask=tone_m_b)

        if not bool(torch.isfinite(loss)):
            raise RuntimeError(f"Non-finite loss encountered at step {step}: {stats}")

        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).item())
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        del outputs, loss, img_b, gt_list, beta_m_b, tone_m_b

        ema_d = min(args.ema_decay, float(1 + step) / float(10 + step))
        update_ema_v6(ema_model, model, decay=ema_d)

        for k, v in stats.items():
            if isinstance(v, (int, float)):
                running_stats[k] += float(v)
        running_stats["grad_norm"] += grad_norm
        running_n += 1

        if step == 1 or step % args.log_every == 0:
            denom = float(max(running_n, 1))
            elapsed = time.perf_counter() - t_run
            print(
                f"[step {step:6d}/{total_steps}] lr={cur_lr:.2e} "
                f"loss={running_stats['loss_total']/denom:.4f} "
                f"(ex={running_stats['loss_exist']/denom:.3f} reg={running_stats['loss_reg']/denom:.3f} "
                f"cl={running_stats['loss_stage_a_cl']/denom:.3f} rad={running_stats['loss_stage_a_rad']/denom:.3f} "
                f"rg={running_stats['loss_stage_a_reg']/denom:.3f}) "
                f"xy={running_stats['abs_xy_px']/denom:.2f}px gnorm={running_stats['grad_norm']/denom:.2f} "
                f"({elapsed:.1f}s)",
                flush=True,
            )
            running_stats.clear()
            running_n = 0

        if step % args.eval_every == 0 or step == total_steps:
            vis_file = args.out_dir / f"vis_step{step:06d}.png"
            eval_sum, eval_rows = evaluate_pages_v6(
                ema_model,
                eval_pages,
                device=device,
                max_queries_eval=args.max_queries_eval,
                vis_path=vis_file,
                step_label=f"step {step}",
            )
            geom_f1_1to1 = -1.0
            if geom_val_bank is not None and not (args.overfit_10 or args.dry_run_synth):
                g_sum, _ = evaluate_pages_v6(
                    ema_model,
                    geom_val_bank.pages[:20],
                    device=device,
                    max_queries_eval=args.max_queries_eval,
                    vis_path=None,
                )
                geom_f1_1to1 = float(g_sum.get("f1_1to1", 0.0))
                eval_sum["geom_val_f1_1to1"] = round(geom_f1_1to1, 5)
                eval_sum["geom_val_strict_iou"] = round(float(g_sum.get("strict_iou", 0.0)), 5)

            comp = float(eval_sum.get("composite_score", 0.0))
            is_best = comp > best_score
            if is_best:
                best_score = comp

            g_tag = f" | geom_F1_1to1={geom_f1_1to1:.3f}" if geom_f1_1to1 >= 0.0 else ""
            print(
                f"  >>> [EVAL step {step}] composite={comp:.4f} {'(*BEST*)' if is_best else ''} | "
                f"F1_1to1={eval_sum['f1_1to1']:.4f} (P={eval_sum['prec_1to1']:.3f} R={eval_sum['rec_1to1']:.3f}) | "
                f"strict_IoU={eval_sum['strict_iou']:.4f} F1@1={eval_sum['f1_1px']:.4f} | "
                f"short_rec(<15px)={eval_sum['detail_recall_short']:.3f} | "
                f"thick_mult={eval_sum['thick_multiplicity']:.3f}x "
                f"(par_doubles={eval_sum['total_parallel_doubles']}, splits={eval_sum['total_long_splits']})"
                f"{g_tag} | vis={vis_file.name}",
                flush=True,
            )

            rec_log = {
                "step": step,
                "is_best": is_best,
                "summary": eval_sum,
                "per_page": [
                    {
                        k: r[k]
                        for k in (
                            "id",
                            "hw",
                            "pred_k",
                            "gt_k",
                            "composite_score",
                            "strict_iou",
                            "f1_1px",
                            "f1_1to1",
                            "detail_recall_short",
                            "thick_multiplicity",
                            "parallel_overlap_doubles",
                            "longitudinal_splits",
                            "width_rel_err",
                        )
                    }
                    for r in eval_rows
                ],
            }
            with history_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec_log) + "\n")

            save_v6_checkpoint(
                args.out_dir / "latest.pt",
                step=step,
                model=model,
                ema_model=ema_model,
                optimizer=optimizer,
                config=model_cfg,
                best_score=best_score,
                metrics=eval_sum,
            )
            if is_best:
                save_v6_checkpoint(
                    args.out_dir / "best.pt",
                    step=step,
                    model=model,
                    ema_model=ema_model,
                    optimizer=optimizer,
                    config=model_cfg,
                    best_score=best_score,
                    metrics=eval_sum,
                )


if __name__ == "__main__":
    main()
