#!/usr/bin/env python3
"""Export predicted strokes to a CLIP STUDIO PAINT .clip file.

Uses the vendored clipvec library (vendor/clipvec, MIT,
https://github.com/nekomimianko/clipvec) — the same writer used by the
pen-trace project. Layers written:

  線     vector layer with all predicted strokes (editable in CSP)
  元絵   raster layer with the input image (reference underlay)

CLIP STUDIO renders strokes thinner than the nominal radius: with brush
anti-aliasing "weak" (AntiAlias = 1) the drawn width is about 2r - 1.0 px,
so radii written to the .clip are offset by +0.6 px (measured against CSP
at 400% zoom in the pen-trace project). The model-side radii are unchanged.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
CLIPVEC = ROOT / "vendor" / "clipvec"
CSP_RADIUS_OFFSET = 0.6  # px added to radii written into the .clip (see docstring)


def _load_clipvec():
    if str(CLIPVEC) not in sys.path:
        sys.path.insert(0, str(CLIPVEC))
    spec = importlib.util.spec_from_file_location(
        "from_line_trace", str(CLIPVEC / "tools" / "from_line_trace.py"))
    bridge = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bridge)
    from clipvec.document import ClipDocument
    from clipvec.interchange import apply_dict
    return bridge, ClipDocument, apply_dict


def build_doc(strokes_np: np.ndarray, H: int, W: int, filename: str = "") -> dict:
    """Weld raw predicted segments into canonical strokes and build the
    stroke document (same construction as the VRS JSON export)."""
    sys.path.insert(0, str(ROOT / "src"))
    from lineart_stroke_detr.eval_deform_v6 import weld_tangent_continuous_strokes_px

    chains, closed_flags = weld_tangent_continuous_strokes_px(strokes_np)
    stroke_objs = []
    tot_pts = 0
    for idx, (ch, cl) in enumerate(zip(chains, closed_flags)):
        pts_d = [
            {"x": round(float(p[0]), 2), "y": round(float(p[1]), 2),
             "r": round(max(float(p[2]), 0.2), 2)}
            for p in ch
        ]
        tot_pts += len(pts_d)
        stroke_objs.append({"id": idx, "closed": bool(cl), "tag": "line",
                            "points": pts_d})
    return {
        "format": "variable-radius-strokes",
        "version": 1,
        "image": {"filename": filename, "width": int(W), "height": int(H)},
        "stats": {
            "raw_segment_count": int(len(strokes_np)),
            "stroke_count": len(stroke_objs),
            "closed_loop_count": int(sum(1 for c in closed_flags if c)),
            "exported_points": tot_pts,
        },
        "strokes": stroke_objs,
    }


def export_clip(doc: dict, out_path: Path, image_rgba: np.ndarray | None = None,
                dpi: float = 72.0, antialias: int = 1) -> list[str]:
    """Write doc's strokes to out_path as a .clip file. Returns layer names."""
    bridge, ClipDocument, apply_dict = _load_clipvec()
    W, H = doc["image"]["width"], doc["image"]["height"]

    strokes = []
    for s in doc["strokes"]:
        pts = list(s["points"])
        if s.get("closed") and len(pts) > 1:
            pts = pts + [pts[0]]  # close the loop explicitly for CSP
        if pts:
            strokes.append({"points": pts})

    clip = ClipDocument.new(W, H, dpi)
    layer = bridge.convert({"image": doc["image"], "strokes": strokes},
                           "spline", 0.5, CSP_RADIUS_OFFSET, 65.0, dpi)["layers"][0]
    layer = dict(layer, name="線")
    layer["id"] = clip.vector_layers()[0].layer_id
    apply_dict(clip, {"layers": [layer]}, replace=True)
    clip.con.execute("update BrushStyle set AntiAlias=?", (int(antialias),))
    names = ["線"]
    if image_rgba is not None:
        clip.add_raster_layer("元絵", image_rgba)
        names.append("元絵")
    clip.save(str(out_path))
    return names
