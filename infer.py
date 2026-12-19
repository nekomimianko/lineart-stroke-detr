#!/usr/bin/env python3
"""Lineart Stroke DETR v1.0 — standalone inference.

Reads a line-art image (black ink on white paper) and predicts
variable-radius vector strokes in a single pass.

Main output (per input image, in --out-dir):
  <name>.clip       CLIP STUDIO PAINT file: vector layer (線) + source
                    image layer (元絵), ready to edit in CSP

Optional outputs:
  --json            also write the stroke data as JSON
  --render          also write an anti-aliased rendering PNG of the strokes

The checkpoint is downloaded automatically from Hugging Face
(nekomimianko/lineart-stroke-detr) into weights/ when not present.

Usage:
  python infer.py input.png
  python infer.py input.png --thresh 0.4
  python infer.py input.png --device cpu --json --render
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from lineart_stroke_detr.train_deform_v6 import load_v6_checkpoint
from lineart_stroke_detr.eval_deform_v6 import normalize_raw_raster_ink
from lineart_stroke_detr.renderer import render_strokes_deterministic
from lineart_stroke_detr.vector_metrics import pts_px_to_iso_torch

from clip_export import build_doc, export_clip

DEFAULT_CKPT = ROOT / "weights" / "lineartstroke-detr-v10.pt"
HF_REPO = "nekomimianko/lineart-stroke-detr"
HF_FILE = "lineartstroke-detr-v10.pt"


def resolve_ckpt(cli_ckpt: str | None) -> Path:
    if cli_ckpt:
        p = Path(cli_ckpt)
        if not p.exists():
            print(f"checkpoint not found: {p}", file=sys.stderr)
            raise SystemExit(1)
        return p
    if DEFAULT_CKPT.exists():
        return DEFAULT_CKPT
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print("checkpoint not found and huggingface_hub is not installed.\n"
              "Install it (pip install huggingface_hub) for automatic download,\n"
              f"or place {HF_FILE} in {DEFAULT_CKPT.parent} manually:\n"
              f"  https://huggingface.co/{HF_REPO}", file=sys.stderr)
        raise SystemExit(1)
    print(f"downloading checkpoint from Hugging Face ({HF_REPO}) ...")
    return Path(hf_hub_download(HF_REPO, HF_FILE, local_dir=str(DEFAULT_CKPT.parent)))


def predict_one(model, device, path: Path, out_dir: Path, exist_thresh: float,
                max_queries: int, want_json: bool, want_render: bool) -> dict:
    img = Image.open(path)
    gray = np.asarray(img.convert("L"), dtype=np.uint8)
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
    doc = build_doc(strokes_np, H=H, W=W, filename=path.name)

    clip_path = out_dir / f"{path.stem}.clip"
    export_clip(doc, clip_path, image_rgba=np.asarray(img.convert("RGBA")))

    if want_json:
        (out_dir / f"{path.stem}.json").write_text(
            json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    if want_render:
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
            "welded": doc["stats"], "predict_sec": round(t_pred, 3),
            "clip": str(clip_path)}


def main() -> int:
    ap = argparse.ArgumentParser(description="Lineart Stroke DETR v1.0 inference")
    ap.add_argument("inputs", nargs="+", help="input line-art image(s), black on white")
    ap.add_argument("--ckpt", default=None,
                    help="inference checkpoint (.pt); default: weights/ file, "
                         "downloaded from Hugging Face when missing")
    ap.add_argument("--out-dir", default="outputs", help="output directory")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--exist-thresh", "--thresh", dest="exist_thresh", type=float,
                    default=0.5, help="stroke existence threshold")
    ap.add_argument("--max-queries", type=int, default=5120)
    ap.add_argument("--json", action="store_true", help="also write stroke JSON")
    ap.add_argument("--render", action="store_true",
                    help="also write an anti-aliased rendering PNG")
    args = ap.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.88, device=device.index or 0)

    ckpt = resolve_ckpt(args.ckpt)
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
        r = predict_one(model, device, path, out_dir, args.exist_thresh,
                        args.max_queries, args.json, args.render)
        print(f"{path.name}: {r['size'][0]}x{r['size'][1]}, "
              f"{r['welded']['stroke_count']} strokes, predict {r['predict_sec']}s "
              f"-> {r['clip']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
