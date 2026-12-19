#!/usr/bin/env python3
"""DeformableStrokeDETR v6.2 — standalone inference.

Reads a line-art image (black ink on white paper) and predicts
variable-radius vector strokes in a single pass.

Outputs (per input image, in --out-dir):
  <name>.json       variable-radius-strokes v1 JSON (welded canonical strokes)
  <name>_pred.png   anti-aliased rendering of the predicted strokes

Usage:
  python infer.py input.png
  python infer.py input.png --device cpu --out-dir results
  python infer.py a.png b.png --max-queries 5120
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from vectorizer.train_deform_v6 import load_v6_checkpoint
from vectorizer.eval_deform_v6 import normalize_raw_raster_ink, export_welded_vrs_json
from vectorizer.renderer import render_strokes_deterministic
from vectorizer.vector_metrics import pts_px_to_iso_torch

DEFAULT_CKPT = ROOT / "weights" / "deform_v62_foundation_infer.pt"


def predict_one(model, device, path: Path, out_dir: Path, exist_thresh: float,
                max_queries: int) -> dict:
    gray = np.asarray(Image.open(path).convert("L"), dtype=np.uint8)
    H, W = gray.shape
    ink = normalize_raw_raster_ink(gray)
    img_t = torch.from_numpy(ink).to(device)[None, None]

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        strokes = model.predict(
            img_t,
            exist_thresh=exist_thresh,
            max_queries=max_queries,
            use_bf16=(device.type == "cuda"),
        )[0]
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_pred = time.perf_counter() - t0

    strokes_np = strokes.cpu().numpy()
    stats = export_welded_vrs_json(
        out_dir / f"{path.stem}.json", strokes_np, H=H, W=W, filename=path.name
    )

    if len(strokes) > 0:
        iso = pts_px_to_iso_torch(strokes, (H, W)).unsqueeze(0)
        aa = render_strokes_deterministic(
            iso, hw=(H, W), mode="aa", stroke_chunk=128, tile_size=128
        )[0, 0]
        out_u8 = np.clip((1.0 - aa.float().cpu().numpy()) * 255.0, 0, 255).astype(np.uint8)
    else:
        out_u8 = np.full((H, W), 255, dtype=np.uint8)
    Image.fromarray(out_u8, mode="L").save(out_dir / f"{path.stem}_pred.png")

    return {"input": str(path), "size": [W, H], "strokes_raw": int(len(strokes)),
            "welded": stats, "predict_sec": round(t_pred, 3)}


def main() -> int:
    ap = argparse.ArgumentParser(description="DeformableStrokeDETR v6.2 inference")
    ap.add_argument("inputs", nargs="+", help="input line-art image(s), black on white")
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT), help="inference checkpoint (.pt)")
    ap.add_argument("--out-dir", default="outputs", help="output directory")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--exist-thresh", type=float, default=0.5)
    ap.add_argument("--max-queries", type=int, default=5120)
    args = ap.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.88, device=device.index or 0)

    ckpt = Path(args.ckpt)
    if not ckpt.exists():
        print(f"checkpoint not found: {ckpt}", file=sys.stderr)
        return 1
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    model, _ = load_v6_checkpoint(ckpt, device=device, use_ema=True)
    print(f"model loaded in {time.perf_counter() - t0:.2f}s on {device}")

    for raw in args.inputs:
        path = Path(raw)
        if not path.exists():
            print(f"skip (not found): {path}", file=sys.stderr)
            continue
        r = predict_one(model, device, path, out_dir, args.exist_thresh, args.max_queries)
        print(f"{path.name}: {r['size'][0]}x{r['size'][1]}, "
              f"{r['strokes_raw']} strokes, predict {r['predict_sec']}s -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
