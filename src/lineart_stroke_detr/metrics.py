"""Evaluation metrics and visual comparison grids (§8).

Metrics:
- Rendering IoU (binary at 256x256): median, Q1 (25th), Q3 (75th), mean, threshold rates
- Stroke count MAE & bias
- Symmetric point-cloud Chamfer distance (in [-1, 1] canvas coords)
- Visual comparison grids showing equal numbers of top successes and bottom failures
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", str(Path("outputs/.mplcache").resolve()))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from lineart_stroke_detr.renderer import render_strokes_deterministic


@torch.no_grad()
def compute_binary_iou(
    pred_points: torch.Tensor,   # (B, S, N, 3)
    pred_mask: torch.Tensor,     # (B, S) float/bool
    gt_points: torch.Tensor,     # (B, S_gt, N, 3)
    gt_mask: torch.Tensor,       # (B, S_gt) float/bool
    resolution: int = 256,
    hw: tuple[int, int] | None = None,
) -> tuple[np.ndarray, torch.Tensor, torch.Tensor]:
    """Compute exact binary rendering IoU at `resolution`x`resolution` or arbitrary `hw=(H, W)`."""
    pred_bin = render_strokes_deterministic(pred_points, pred_mask, resolution=resolution, hw=hw, mode="hard")
    gt_bin = render_strokes_deterministic(gt_points, gt_mask, resolution=resolution, hw=hw, mode="hard")

    p = pred_bin.flatten(1) > 0.5
    g = gt_bin.flatten(1) > 0.5
    inter = (p & g).sum(dim=1).float()
    union = (p | g).sum(dim=1).float()
    iou = torch.where(union > 0, inter / union.clamp_min(1.0), torch.ones_like(union))
    return iou.cpu().numpy(), pred_bin, gt_bin


def compute_chamfer_distance(
    pred_points: np.ndarray,  # (Kp, N, 3)
    gt_points: np.ndarray,    # (Kg, N, 3)
) -> float:
    """Symmetric L2 Chamfer distance between active stroke point clouds in [-1, 1]^2 (KD-tree fast)."""
    if len(pred_points) == 0 and len(gt_points) == 0:
        return 0.0
    if len(pred_points) == 0 or len(gt_points) == 0:
        return 2.0  # Max penalty when one set is completely empty

    from scipy.spatial import cKDTree

    p = pred_points[:, :, :2].reshape(-1, 2).astype(np.float32)
    g = gt_points[:, :, :2].reshape(-1, 2).astype(np.float32)

    d_p2g, _ = cKDTree(g).query(p, k=1)
    d_g2p, _ = cKDTree(p).query(g, k=1)
    return float(0.5 * (d_p2g.mean() + d_g2p.mean()))


def summarize_metrics(
    ious: list[float] | np.ndarray,
    chamfers: list[float] | np.ndarray,
    count_pred: list[int] | np.ndarray,
    count_gt: list[int] | np.ndarray,
) -> dict[str, Any]:
    """Summarize test metrics with median & Q1 highlighted per §8."""
    iou_arr = np.asarray(ious, dtype=np.float64)
    ch_arr = np.asarray(chamfers, dtype=np.float64)
    cp = np.asarray(count_pred, dtype=np.float64)
    cg = np.asarray(count_gt, dtype=np.float64)
    diff = cp - cg

    return {
        "n_samples": int(len(iou_arr)),
        "iou_median": float(np.median(iou_arr)),
        "iou_q1": float(np.percentile(iou_arr, 25)),
        "iou_q3": float(np.percentile(iou_arr, 75)),
        "iou_mean": float(np.mean(iou_arr)),
        "iou_ge_05": float(np.mean(iou_arr >= 0.50)),
        "iou_ge_07": float(np.mean(iou_arr >= 0.70)),
        "iou_ge_08": float(np.mean(iou_arr >= 0.80)),
        "iou_ge_09": float(np.mean(iou_arr >= 0.90)),
        "chamfer_median": float(np.median(ch_arr)),
        "chamfer_mean": float(np.mean(ch_arr)),
        "count_mae": float(np.mean(np.abs(diff))),
        "count_bias": float(np.mean(diff)),
        "count_exact_rate": float(np.mean(diff == 0)),
    }


def _plot_colored_strokes(ax: plt.Axes, strokes_pts: np.ndarray, title: str = "") -> None:
    """Draw strokes colored distinctly by stroke index to inspect stroke decomposition."""
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(1.05, -1.05)  # y-down image coords
    ax.set_aspect("equal")
    ax.set_facecolor("white")
    ax.set_xticks([])
    ax.set_yticks([])
    cmap = plt.get_cmap("tab20")
    for k, pts in enumerate(strokes_pts):
        color = cmap(k % 20)
        # Approximate linewidth visually proportional to radius
        lw = min(3.2, max(0.7, float(np.mean(pts[:, 2])) * 90.0))
        ax.plot(pts[:, 0], pts[:, 1], color=color, linewidth=lw, solid_capstyle="round", solid_joinstyle="round")
    if title:
        ax.set_title(title, fontsize=8)


def _make_error_overlay(pred_bin: np.ndarray, gt_bin: np.ndarray) -> np.ndarray:
    """Create RGB error map: white=TN, black=TP, red=FP (extra), blue=FN (missing)."""
    p = pred_bin > 0.5
    g = gt_bin > 0.5
    rgb = np.ones((*p.shape, 3), dtype=np.float32)
    rgb[p & g] = [0.1, 0.1, 0.1]      # True positive: dark charcoal
    rgb[p & ~g] = [0.90, 0.22, 0.22]  # False positive: red
    rgb[~p & g] = [0.18, 0.42, 0.92]  # False negative: blue
    return rgb


def save_comparison_grid(
    records: list[dict[str, Any]],
    out_path: str | Path,
    k_each: int = 8,
    title: str = "Evaluation: Top Successes vs Bottom Failures",
) -> None:
    """Save visual grid with equal numbers of best and worst examples (§8).

    Each record must contain:
      sample_id, category, iou, gt_img (H,W), pred_img (H,W),
      gt_strokes (Kg,N,3), pred_strokes (Kp,N,3),
      and optionally recon_strokes (Kg,N,3), recon_iou
    """
    if not records:
        return
    ordered = sorted(records, key=lambda r: r["iou"], reverse=True)
    k = min(k_each, max(1, len(ordered) // 2))
    selected = [("BEST", r) for r in ordered[:k]] + [("WORST", r) for r in ordered[-k:][::-1]]

    has_recon = "recon_strokes" in selected[0][1]
    n_cols = 5 if has_recon else 4
    n_rows = len(selected)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 2.4, n_rows * 2.2), squeeze=False)
    fig.suptitle(title, fontsize=12, fontweight="bold", y=0.995)

    for row, (group, rec) in enumerate(selected):
        c = 0
        # Col 0: Condition Image (GT Raster)
        ax = axes[row, c]
        ax.imshow(1.0 - rec["gt_img"], cmap="gray", vmin=0.0, vmax=1.0)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_ylabel(f"[{group}]\n{rec['sample_id']}\n({rec['category']})", fontsize=7, rotation=0, ha="right", va="center")
        if row == 0:
            ax.set_title("Condition (GT Raster)", fontsize=9)
        c += 1

        # Col 1: GT Strokes (colored)
        _plot_colored_strokes(
            axes[row, c],
            rec["gt_strokes"],
            title=f"GT ({len(rec['gt_strokes'])} st)" if row > 0 else f"GT Strokes ({len(rec['gt_strokes'])})",
        )
        c += 1

        # Optional Col 2: Tokenizer Reconstruction
        if has_recon:
            _plot_colored_strokes(
                axes[row, c],
                rec["recon_strokes"],
                title=f"VAE Recon (IoU {rec['recon_iou']:.2f})",
            )
            c += 1

        # Col: Pred Strokes (colored)
        _plot_colored_strokes(
            axes[row, c],
            rec["pred_strokes"],
            title=f"Pred ({len(rec['pred_strokes'])} st, IoU {rec['iou']:.2f})",
        )
        c += 1

        # Last Col: Error overlay (TP=black, FP=red, FN=blue)
        ax = axes[row, c]
        ax.imshow(_make_error_overlay(rec["pred_img"], rec["gt_img"]))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"Diff (IoU {rec['iou']:.3f})" if row > 0 else "Diff (Red=FP, Blue=FN)", fontsize=8)

    plt.tight_layout(rect=[0.08, 0.0, 1.0, 0.985])
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
