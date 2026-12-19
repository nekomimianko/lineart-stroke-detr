"""Comprehensive Unseen Evaluation, Geometric Generalization & Raw-Raster Suite for Vectorizer v6.2.

Evaluates a trained `DeformableStrokeDETR` checkpoint (`best.pt`) with single-pass inference (`exist_thresh = 0.5`):
  1. Unseen Manga Test Split (`split == 2`, 30 pages in `data/pentrace_clean_v2`):
     - Overall 30-page summary + breakdown by `batch50` (`b46..b50`), `batch500` (25 multi-res pages), and resolution.
     - Saves 5-column 2x-Zoom visual gate grids (`test_b46_b50_zoom.png`, `test_batch500_zoom.png`).
  2. Unseen Structured Geometry Test Split (`split == 2`, `data/synth_geom_v1`):
     - Evaluates grids, dense parallel curves, Japanese patterns (Asanoha/Seigaiha), and crisp boxes (`test_geom_zoom.png`).
  3. Direct Raw-Raster (`orig.png` / `pentrace_batch50_regions`) Unseen Inference (`--eval-raw-raster`):
     - Applies local quantile paper-whitening & dark-point normalization (`normalize_raw_raster_ink`) and runs
       single-pass inference directly on untouched raw manga pages (`test_raw_raster_zoom.png`).
  4. Optional Official VRS v1 JSON Export (`--export-vrs-dir`) with deterministic tangent-continuous arc re-welding.
"""

from __future__ import annotations

import argparse
import json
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

from lineart_stroke_detr.deform_stroke_detr import merge_converged_curve_clusters
from lineart_stroke_detr.renderer import render_strokes_deterministic
from lineart_stroke_detr.synth_calligraphic import weld_tangent_continuous_strokes_px
from lineart_stroke_detr.train_deform_v6 import (
    CleanLineV6Bank,
    _pick_dense_zoom_roi,
    compute_vector_composite_score,
    evaluate_pages_v6,
    load_v6_checkpoint,
)
from lineart_stroke_detr.vector_metrics import evaluate_vector_structure, pts_px_to_iso_torch


def normalize_raw_raster_ink(gray_u8: np.ndarray) -> np.ndarray:
    """Adaptive local paper-whitening & black-point normalization for real scans / AI-generated manga PNGs.

    Maps spatially-varying off-white paper (`gray ~ 225..255`) cleanly to `0.0` ink and charcoal/soft-black
    strokes (`gray ~ 15..45`) to `~1.0` ink while preserving halftone screen contrast.
    """
    H, W = gray_u8.shape
    g_f = gray_u8.astype(np.float32)

    # Estimate spatially smooth 88th-percentile paper-white envelope over ~64x64 blocks
    bh, bw = 64, 64
    nh = max(1, (H + bh - 1) // bh)
    nw = max(1, (W + bw - 1) // bw)
    env_grid = np.empty((nh, nw), dtype=np.float32)
    for iy in range(nh):
        y0, y1 = iy * bh, min(H, (iy + 1) * bh)
        for ix in range(nw):
            x0, x1 = ix * bw, min(W, (ix + 1) * bw)
            env_grid[iy, ix] = float(np.percentile(g_f[y0:y1, x0:x1], 88.0))
    env_grid = np.clip(env_grid, 212.0, 255.0)

    if nh > 1 or nw > 1:
        white_env = np.asarray(
            Image.fromarray(env_grid, mode="F").resize((W, H), resample=Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
    else:
        white_env = np.full((H, W), float(env_grid[0, 0]), dtype=np.float32)

    # Subtract 7 gray-level paper-grain deadband and normalize by global dark-ink 1.5th percentile
    white_cut = np.clip(white_env - 7.0, 195.0, 249.0)
    black_pt = min(float(np.percentile(g_f, 1.5)), 46.0)
    denom = np.maximum(white_cut - black_pt, 64.0)
    ink_f = np.clip((white_cut - g_f) / denom, 0.0, 1.0)
    return ink_f


def export_welded_vrs_json(
    out_path: Path,
    pred_pts_px: np.ndarray,
    H: int,
    W: int,
    filename: str = "",
) -> dict[str, int]:
    """Re-weld tangent-continuous split arcs/loops and save official `variable-radius-strokes v1` JSON."""
    chains, closed_flags = weld_tangent_continuous_strokes_px(pred_pts_px)
    stroke_objs = []
    tot_pts = 0
    for idx, (ch, cl) in enumerate(zip(chains, closed_flags)):
        pts_d = [
            {"x": round(float(p[0]), 2), "y": round(float(p[1]), 2), "r": round(max(float(p[2]), 0.2), 2)}
            for p in ch
        ]
        tot_pts += len(pts_d)
        stroke_objs.append({"id": idx, "closed": bool(cl), "tag": "line", "points": pts_d})

    doc = {
        "format": "variable-radius-strokes",
        "version": 1,
        "image": {"filename": filename, "width": int(W), "height": int(H), "threshold": 180, "invert": False},
        "geometry": {
            "coordinate_unit": "pixel",
            "pixel_center": "(0,0) is center of upper-left pixel",
            "radius_unit": "pixel",
            "radius_definition": "DeformableStrokeDETR v6.2 variable-radius spline control points",
            "curve_interpolation": "catmull-rom",
        },
        "stats": {
            "raw_segment_count": int(len(pred_pts_px)),
            "stroke_count": len(stroke_objs),
            "closed_loop_count": int(sum(1 for c in closed_flags if c)),
            "exported_points": tot_pts,
        },
        "strokes": stroke_objs,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    return doc["stats"]


def _summarize_subset(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"n_pages": 0}
    keys = (
        "composite_score",
        "strict_iou",
        "f1_1px",
        "f1_2px",
        "f1_1to1",
        "prec_1to1",
        "rec_1to1",
        "width_rel_err",
        "detail_recall_short",
        "detail_recall_mid",
        "detail_recall_long",
        "thick_multiplicity",
        "sec",
    )
    out: dict[str, Any] = {"n_pages": len(rows)}
    for k in keys:
        vals = [float(r[k]) for r in rows if k in r]
        if vals:
            out[k] = round(float(np.mean(vals)), 5)
    if "composite_score" in rows[0]:
        out["med_composite_score"] = round(float(np.median([float(r["composite_score"]) for r in rows])), 5)
    out["med_strict_iou"] = round(float(np.median([float(r["strict_iou"]) for r in rows])), 5)
    out["total_parallel_doubles"] = int(sum(int(r["parallel_overlap_doubles"]) for r in rows))
    out["total_long_splits"] = int(sum(int(r["longitudinal_splits"]) for r in rows))
    return out


def _load_workspace_b50_raw_rasters(regions_dir: Path) -> dict[str, np.ndarray]:
    """Load `b46..b50` raw grayscale `uint8` images from in-workspace `data/pentrace_batch50_regions` if available."""
    out: dict[str, np.ndarray] = {}
    meta_p = regions_dir / "metadata.json"
    rast_p = regions_dir / "rasters_u8.npy"
    if not (meta_p.is_file() and rast_p.is_file()):
        return out
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    rasters = np.load(rast_p, mmap_mode="r")
    for idx, s in enumerate(meta.get("samples", [])):
        sid = str(s.get("id", ""))
        if sid.startswith("b"):
            # `rasters_u8.npy` stores ink intensity (0=paper, 255=ink); convert to standard grayscale (255=paper, 0=ink)
            ink_u8 = np.array(rasters[idx], dtype=np.uint8)
            out[sid] = (255 - ink_u8).astype(np.uint8)
    return out


@torch.no_grad()
def evaluate_raw_rasters_v6(
    model: torch.nn.Module,
    test_bank: CleanLineV6Bank,
    batch50_raw_dir: Path,
    batch500_raw_dir: Path,
    device: torch.device,
    out_png: Path,
    max_queries_eval: int = 5120,
    regions_fallback_dir: Path = Path("data/pentrace_batch50_regions"),
) -> list[dict[str, Any]]:
    """Run direct single-pass inference on untouched raw `orig.png` unseen test pages."""
    target_ids = ["b46", "b47", "b48", "b49", "b50", "m200", "m093", "m435", "m059", "m065"]
    ws_b50 = _load_workspace_b50_raw_rasters(regions_fallback_dir)
    items: list[dict[str, Any]] = []
    results: list[dict[str, Any]] = []

    for pid in target_ids:
        if pid not in test_bank.by_id:
            continue
        pg = test_bank.by_id[pid]
        gray_u8: np.ndarray | None = None

        try:
            raw_dir = (batch50_raw_dir / pid) if pid.startswith("b") else (batch500_raw_dir / pid)
            orig_p = raw_dir / "orig.png"
            if not orig_p.is_file() and (raw_dir / "strokes.json").is_file():
                doc_hdr = json.loads((raw_dir / "strokes.json").read_text(encoding="utf-8"))
                src_s = doc_hdr.get("image", {}).get("source", "")
                if src_s and Path(src_s).is_file():
                    orig_p = Path(src_s)
            if orig_p.is_file():
                gray_u8 = np.asarray(Image.open(orig_p).convert("L"), dtype=np.uint8)
        except OSError:
            gray_u8 = None

        if gray_u8 is None and pid in ws_b50:
            gray_u8 = ws_b50[pid]
        if gray_u8 is None:
            continue

        H, W = gray_u8.shape
        ink_f = normalize_raw_raster_ink(gray_u8)
        img = torch.from_numpy(ink_f).to(device=device)[None, None]

        s_cap = min(max_queries_eval, 2560) if max(H, W) <= 800 else max_queries_eval
        t0 = time.perf_counter()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(img, max_queries=s_cap)
        if getattr(model, "cross_cell_nms", False):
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

        gt_t = torch.from_numpy(np.ascontiguousarray(pg["pts_px"], dtype=np.float32)).to(device=device)
        m = evaluate_vector_structure(pred_t, gt_t, hw=(H, W), device=device)
        m["id"] = pid
        m["hw"] = [H, W]
        m["sec"] = round(sec, 3)
        m["composite_score"] = round(compute_vector_composite_score(m), 5)
        results.append(m)

        pr_aa = (
            render_strokes_deterministic(
                pts_px_to_iso_torch(pred_t, (H, W)).unsqueeze(0), hw=(H, W), mode="aa", stroke_chunk=128, tile_size=128
            )[0, 0]
            if len(pred_t) > 0
            else torch.zeros((H, W), device=device)
        )
        items.append(
            {
                "meta": m,
                "raw_ink": ink_f,
                "pr_aa": pr_aa.float().cpu().numpy(),
                "pred_px": pred_t.float().cpu().numpy(),
            }
        )

    if items:
        n_rows = len(items)
        fig, axes = plt.subplots(n_rows, 4, figsize=(16.5, 3.5 * n_rows), squeeze=False)
        cmap = plt.get_cmap("tab20")
        for ri, it in enumerate(items):
            m = it["meta"]
            raw_ink = it["raw_ink"]
            pr_aa = it["pr_aa"]
            pred_px = it["pred_px"]
            H, W = raw_ink.shape
            zx0, zy0, zx1, zy1 = _pick_dense_zoom_roi(raw_ink, zoom_size=256)

            ax0 = axes[ri, 0]
            ax0.imshow(1.0 - raw_ink, cmap="gray", vmin=0.0, vmax=1.0)
            ax0.add_patch(plt.Rectangle((zx0, zy0), zx1 - zx0, zy1 - zy0, fill=False, edgecolor="#1f77b4", lw=1.0, ls="--"))
            ax0.set_xticks([]); ax0.set_yticks([])
            ax0.set_title(f"{m['id']} Raw orig.png ({W}x{H})", fontsize=8.5)

            ax1 = axes[ri, 1]
            ax1.imshow(1.0 - pr_aa, cmap="gray", vmin=0.0, vmax=1.0)
            ax1.set_xticks([]); ax1.set_yticks([])
            ax1.set_title(f"Pred AA Render (K={m['pred_k']} vs GT={m['gt_k']})", fontsize=8.5)

            ax2 = axes[ri, 2]
            ax2.imshow(1.0 - 0.18 * raw_ink, cmap="gray", vmin=0.0, vmax=1.0)
            step_d = max(1, len(pred_px) // 2000)
            for k in range(0, len(pred_px), step_d):
                ax2.plot(pred_px[k, :, 0], pred_px[k, :, 1], color=cmap(k % 20), lw=0.85, alpha=0.92)
            ax2.set_xlim(0, W); ax2.set_ylim(H, 0)
            ax2.set_xticks([]); ax2.set_yticks([])
            ax2.set_title(
                f"F1_1to1={m['f1_1to1']:.3f} IoU={m['strict_iou']:.3f} mult={m['thick_multiplicity']:.2f}x <15px={m['detail_recall_short']:.2f}",
                fontsize=8,
            )

            ax3 = axes[ri, 3]
            ax3.imshow(1.0 - 0.30 * pr_aa[zy0:zy1, zx0:zx1], cmap="gray", vmin=0.0, vmax=1.0, extent=[zx0, zx1, zy1, zy0])
            for k in range(len(pred_px)):
                st = pred_px[k]
                if st[:, 0].max() < zx0 or st[:, 0].min() > zx1 or st[:, 1].max() < zy0 or st[:, 1].min() > zy1:
                    continue
                col = cmap(k % 20)
                ax3.plot(st[:, 0], st[:, 1], color=col, lw=1.35, alpha=0.95)
                ax3.scatter([st[0, 0], st[-1, 0]], [st[0, 1], st[-1, 1]], color=col, s=6.5, zorder=4)
            ax3.set_xlim(zx0, zx1); ax3.set_ylim(zy1, zy0)
            ax3.set_xticks([]); ax3.set_yticks([])
            ax3.set_title(f"2x Zoom Pred Vectors (F1@1={m['f1_1px']:.3f})", fontsize=8)

        fig.suptitle("DeformableStrokeDETR v6.2 — Direct Raw-Raster Unseen Inference", fontsize=11.5, fontweight="bold", y=0.995)
        plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.982])
        out_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_png, dpi=135)
        plt.close(fig)

    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate Vectorizer v6.2 DeformableStrokeDETR on Unseen Suites")
    ap.add_argument("--ckpt", type=Path, required=True, help="Path to best.pt checkpoint")
    ap.add_argument("--data-dir", type=Path, default=Path("data/pentrace_clean_v2"))
    ap.add_argument("--geom-dir", type=Path, default=Path("data/synth_geom_v1"))
    ap.add_argument("--out-dir", type=Path, default=None, help="Output dir (defaults to <ckpt_dir>/unseen_eval)")
    ap.add_argument("--max-queries-eval", type=int, default=5120)
    ap.add_argument("--batch50-raw-dir", type=Path, default=Path("data/batch50_clean"))
    ap.add_argument("--batch500-raw-dir", type=Path, default=Path("data/batch500_clean"))
    ap.add_argument("--eval-raw-raster", action="store_true", help="Also run direct raw orig.png unseen evaluation")
    ap.add_argument("--export-vrs-dir", type=Path, default=None, help="Optional output dir for welded VRS v1 JSONs")
    args = ap.parse_args()

    out_dir = args.out_dir if args.out_dir is not None else (args.ckpt.parent / "unseen_eval")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.88, device=torch.cuda.current_device())

    model, ckpt = load_v6_checkpoint(args.ckpt, device=device, use_ema=True)
    step = int(ckpt.get("step", 0))
    is_v62 = bool(getattr(model, "midpoint_anchored", False))
    print(f"[eval_deform_v6] Loaded {args.ckpt} (step={step}, v62={is_v62}) on {device}", flush=True)

    test_bank = CleanLineV6Bank(args.data_dir, split_id=2, apply_winding_split=is_v62)
    b50_pages = [p for p in test_bank.pages if p["id"].startswith("b")]
    b500_pages = [p for p in test_bank.pages if not p["id"].startswith("b")]

    named_b500 = ["m200", "m059", "m065", "m435", "m093", "m465"]
    b500_ordered = [p for pid in named_b500 for p in b500_pages if p["id"] == pid] + [
        p for p in b500_pages if p["id"] not in named_b500
    ]

    _, rows_b50 = evaluate_pages_v6(
        model,
        b50_pages,
        device=device,
        max_queries_eval=args.max_queries_eval,
        vis_path=out_dir / "test_b46_b50_zoom.png",
        step_label=f"Unseen batch50 (step {step})",
        max_vis_rows=5,
    )
    _, rows_b500 = evaluate_pages_v6(
        model,
        b500_ordered,
        device=device,
        max_queries_eval=args.max_queries_eval,
        vis_path=out_dir / "test_batch500_zoom.png",
        step_label=f"Unseen batch500 (step {step})",
        max_vis_rows=10,
    )

    all_rows = rows_b50 + rows_b500
    sum_all = _summarize_subset(all_rows)
    sum_b50 = _summarize_subset(rows_b50)
    sum_b500 = _summarize_subset(rows_b500)

    print(
        f"[UNSEEN ALL 30] composite={sum_all['composite_score']:.4f} | F1_1to1={sum_all['f1_1to1']:.4f} | "
        f"strict_IoU={sum_all['strict_iou']:.4f} F1@1={sum_all['f1_1px']:.4f} F1@2={sum_all['f1_2px']:.4f} | "
        f"short_rec={sum_all['detail_recall_short']:.3f} | thick_mult={sum_all['thick_multiplicity']:.3f}x "
        f"(par_doubles={sum_all['total_parallel_doubles']}, splits={sum_all['total_long_splits']}) | "
        f"sec={sum_all['sec']:.3f}s",
        flush=True,
    )
    print(
        f"[UNSEEN b46..b50] composite={sum_b50['composite_score']:.4f} | F1_1to1={sum_b50['f1_1to1']:.4f} | "
        f"strict_IoU={sum_b50['strict_iou']:.4f} F1@1={sum_b50['f1_1px']:.4f} | "
        f"short_rec={sum_b50['detail_recall_short']:.3f} | thick_mult={sum_b50['thick_multiplicity']:.3f}x",
        flush=True,
    )
    print(
        f"[UNSEEN batch500 (25)] composite={sum_b500['composite_score']:.4f} | F1_1to1={sum_b500['f1_1to1']:.4f} | "
        f"strict_IoU={sum_b500['strict_iou']:.4f} F1@1={sum_b500['f1_1px']:.4f} | "
        f"short_rec={sum_b500['detail_recall_short']:.3f} | thick_mult={sum_b500['thick_multiplicity']:.3f}x",
        flush=True,
    )

    sum_geom: dict[str, Any] = {}
    if args.geom_dir.is_dir() and (args.geom_dir / "metadata.json").is_file():
        geom_test_bank = CleanLineV6Bank(args.geom_dir, split_id=2, apply_winding_split=is_v62)
        _, rows_geom = evaluate_pages_v6(
            model,
            geom_test_bank.pages,
            device=device,
            max_queries_eval=args.max_queries_eval,
            vis_path=out_dir / "test_geom_zoom.png",
            step_label=f"Unseen synth_geom_v1 (step {step})",
            max_vis_rows=8,
        )
        sum_geom = _summarize_subset(rows_geom)
        print(
            f"[UNSEEN synth_geom_v1 ({sum_geom['n_pages']})] composite={sum_geom['composite_score']:.4f} | "
            f"F1_1to1={sum_geom['f1_1to1']:.4f} | strict_IoU={sum_geom['strict_iou']:.4f} "
            f"F1@1={sum_geom['f1_1px']:.4f} | thick_mult={sum_geom['thick_multiplicity']:.3f}x",
            flush=True,
        )

    raw_rows: list[dict[str, Any]] = []
    if args.eval_raw_raster:
        raw_rows = evaluate_raw_rasters_v6(
            model,
            test_bank,
            args.batch50_raw_dir,
            args.batch500_raw_dir,
            device=device,
            out_png=out_dir / "test_raw_raster_zoom.png",
            max_queries_eval=args.max_queries_eval,
        )
        if raw_rows:
            print(
                f"[RAW RASTER UNSEEN ({len(raw_rows)} pages)] composite={np.mean([r['composite_score'] for r in raw_rows]):.4f} | "
                f"F1_1to1={np.mean([r['f1_1to1'] for r in raw_rows]):.4f} | "
                f"strict_IoU={np.mean([r['strict_iou'] for r in raw_rows]):.4f} | "
                f"F1@1={np.mean([r['f1_1px'] for r in raw_rows]):.4f} | "
                f"thick_mult={np.mean([r['thick_multiplicity'] for r in raw_rows]):.3f}x",
                flush=True,
            )

    if args.export_vrs_dir is not None:
        args.export_vrs_dir.mkdir(parents=True, exist_ok=True)
        for pg in test_bank.pages:
            H, W = int(pg["H"]), int(pg["W"])
            aa_u8 = np.asarray(Image.open(pg["aa_path"]).convert("L"), dtype=np.uint8)
            img = torch.from_numpy(aa_u8.astype(np.float32) / 255.0).to(device=device)[None, None]
            pred_px = model.predict(img, max_queries=args.max_queries_eval)[0].cpu().numpy()
            export_welded_vrs_json(
                args.export_vrs_dir / f"{pg['id']}_v62.json",
                pred_px,
                H=H,
                W=W,
                filename=f"{pg['id']}.png",
            )
        print(f"[eval_deform_v6] Exported {len(test_bank)} welded VRS v1 JSONs to {args.export_vrs_dir}", flush=True)

    report = {
        "ckpt": str(args.ckpt),
        "step": step,
        "is_v62": is_v62,
        "data_dir": str(args.data_dir),
        "summary_all_30": sum_all,
        "summary_batch50_5": sum_b50,
        "summary_batch500_25": sum_b500,
        "summary_synth_geom_100": sum_geom,
        "summary_raw_raster": _summarize_subset(raw_rows) if raw_rows else {},
        "per_page": all_rows,
        "raw_raster_unseen": raw_rows,
    }
    (out_dir / "test_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[eval_deform_v6] Saved report & 2x-Zoom visual gates to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
