"""Official variable-radius-strokes v1 JSON I/O and crop extractor.

Conforms strictly to data/retopo/SCHEMA-variable-radius-strokes-v1.md:
- Storage format: pixel coordinates (x, y, r) with (0, 0) at upper-left pixel center,
  variable-length Catmull-Rom control point lists, unknown fields ignored safely.
- Learning format: normalized [-1, 1]^2 coordinates, r relative to crop/canvas width,
  arc-length resampled to N_POINTS=32 and canonicalized.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from lineart_stroke_detr.schema import N_POINTS, resample_polyline


@dataclass
class VRSStrokeRaw:
    stroke_id: int
    points_px: np.ndarray  # (K, 3) float32 in pixel units (x, y, r)
    closed: bool = False
    tag: str | None = None
    attrs: dict[str, Any] | None = None  # Reserved extensible stroke metadata (§1.4 / §5-1, JSON-only)


@dataclass
class VRSDocument:
    width: int
    height: int
    filename: str
    strokes: list[VRSStrokeRaw]
    geometry: dict[str, Any]
    stats: dict[str, Any]
    prompt: str | None = None
    provenance: dict[str, Any] | None = None


def load_vrs_json(path: str | Path) -> VRSDocument:
    """Load a variable-radius-strokes v1 JSON file (preserving reserved attrs & provenance safely)."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if raw.get("format") != "variable-radius-strokes":
        raise ValueError(f"Unexpected format: {raw.get('format')!r}")
    img_info = raw.get("image", {})
    width = int(img_info["width"])
    height = int(img_info["height"])
    filename = str(img_info.get("filename", ""))

    strokes: list[VRSStrokeRaw] = []
    for idx, st in enumerate(raw.get("strokes", [])):
        pts_list = st.get("points", [])
        if not pts_list:
            continue
        if isinstance(pts_list[0], dict):
            arr = np.array([[p["x"], p["y"], p["r"]] for p in pts_list], dtype=np.float32)
        else:
            arr = np.asarray(pts_list, dtype=np.float32)
        attrs_val = st.get("attrs")
        strokes.append(
            VRSStrokeRaw(
                stroke_id=int(st.get("id", idx)),
                points_px=arr,
                closed=bool(st.get("closed", False)),
                tag=st.get("tag"),
                attrs=dict(attrs_val) if isinstance(attrs_val, dict) else None,
            )
        )
    return VRSDocument(
        width=width,
        height=height,
        filename=filename,
        strokes=strokes,
        geometry=raw.get("geometry", {}),
        stats=raw.get("stats", {}),
        prompt=raw.get("prompt"),
        provenance=raw.get("provenance"),
    )


def save_vrs_json(
    path: str | Path,
    strokes_norm: np.ndarray,      # (K, N, 3) in [-1, 1]^2, r relative to width
    closed_flags: np.ndarray | list[bool],
    width: int = 512,
    height: int = 512,
    filename: str = "",
    tags: list[str | None] | None = None,
    attrs_list: list[dict[str, Any] | None] | None = None,
    fill_grays: list[int | None] | None = None,
    radius_definition: str = "Predicted variable-radius stroke spline control points",
    extra_stats: dict[str, Any] | None = None,
    prompt: str | None = None,
    provenance: dict[str, Any] | None = None,
) -> None:
    """Export normalized strokes & fill regions back to official variable-radius-strokes v1 JSON (pixel coords)."""
    size = float(max(width, height))
    ox = (size - width) * 0.5
    oy = (size - height) * 0.5

    stroke_objs = []
    total_pts = 0
    for i, pts in enumerate(strokes_norm):
        xs = (pts[:, 0] + 1.0) * 0.5 * size - ox
        ys = (pts[:, 1] + 1.0) * 0.5 * size - oy
        rs = np.clip(pts[:, 2] * size, 0.1, size * 0.25)
        cl = bool(closed_flags[i])
        tag = tags[i] if (tags is not None and i < len(tags)) else "generated"
        pt_dicts = [
            {"x": round(float(x), 2), "y": round(float(y), 2), "r": round(float(r), 2)}
            for x, y, r in zip(xs, ys, rs)
        ]
        total_pts += len(pt_dicts)
        st_obj: dict[str, Any] = {"id": i, "closed": cl, "tag": tag, "points": pt_dicts}
        if fill_grays is not None and i < len(fill_grays) and fill_grays[i] is not None:
            st_obj["fill"] = {"gray": int(fill_grays[i])}
        if attrs_list is not None and i < len(attrs_list) and attrs_list[i]:
            st_obj["attrs"] = dict(attrs_list[i])
        stroke_objs.append(st_obj)

    stats = {"stroke_count": len(stroke_objs), "exported_points": total_pts}
    if extra_stats:
        stats.update(extra_stats)

    doc: dict[str, Any] = {
        "format": "variable-radius-strokes",
        "version": 1,
        "image": {"filename": filename, "width": width, "height": height, "threshold": 180, "invert": False},
        "geometry": {
            "coordinate_unit": "pixel",
            "pixel_center": "(0,0) is center of upper-left pixel",
            "radius_unit": "pixel",
            "radius_definition": radius_definition,
            "curve_interpolation": "catmull-rom",
        },
        "stats": stats,
        "strokes": stroke_objs,
    }
    if prompt is not None:
        doc["prompt"] = prompt
    if provenance is not None:
        doc["provenance"] = provenance
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")


def _clip_polyline_to_box(pts: np.ndarray, x0: float, y0: float, x1: float, y1: float) -> list[np.ndarray]:
    """Split a polyline (K, 3) into contiguous sub-polylines inside [x0, x1] x [y0, y1] (with slight margin)."""
    inside = (pts[:, 0] >= x0) & (pts[:, 0] <= x1) & (pts[:, 1] >= y0) & (pts[:, 1] <= y1)
    if not np.any(inside):
        return []
    if np.all(inside):
        return [pts]

    segs: list[np.ndarray] = []
    start = None
    for i, flag in enumerate(inside):
        if flag and start is None:
            start = max(0, i - 1)
        elif not flag and start is not None:
            seg = pts[start : i + 1].copy()
            seg[:, 0] = np.clip(seg[:, 0], x0, x1)
            seg[:, 1] = np.clip(seg[:, 1], y0, y1)
            if len(seg) >= 2:
                segs.append(seg)
            start = None
    if start is not None:
        seg = pts[start:].copy()
        seg[:, 0] = np.clip(seg[:, 0], x0, x1)
        seg[:, 1] = np.clip(seg[:, 1], y0, y1)
        if len(seg) >= 2:
            segs.append(seg)
    return segs


def extract_vrs_crop(
    doc: VRSDocument,
    x0: float,
    y0: float,
    crop_size: float,
    n_points: int = N_POINTS,
    min_length_norm: float = 0.015,
    max_strokes: int | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str | None]]:
    """Extract & normalize all strokes intersecting square crop [x0, x0+crop_size] x [y0, y0+crop_size].

    Returns:
      points: (K, n_points, 3) float32 in [-1, 1]^2, r relative to crop_size
      closed: (K,) uint8
      tags:   list of length K
    """
    x1 = x0 + crop_size
    y1 = y0 + crop_size

    out_pts: list[np.ndarray] = []
    out_cl: list[int] = []
    out_tags: list[str | None] = []
    out_scores: list[float] = []

    for st in doc.strokes:
        pts = st.points_px
        if pts[:, 0].max() < x0 or pts[:, 0].min() > x1 or pts[:, 1].max() < y0 or pts[:, 1].min() > y1:
            continue
        clipped_list = _clip_polyline_to_box(pts, x0, y0, x1, y1)
        was_split = len(clipped_list) > 1 or (len(clipped_list) == 1 and len(clipped_list[0]) < len(pts))
        for seg in clipped_list:
            norm = np.empty_like(seg, dtype=np.float32)
            norm[:, 0] = ((seg[:, 0] - x0) / crop_size) * 2.0 - 1.0
            norm[:, 1] = ((seg[:, 1] - y0) / crop_size) * 2.0 - 1.0
            norm[:, 2] = np.clip(seg[:, 2] / crop_size, 0.0005, 0.25)

            diffs = norm[1:, :2] - norm[:-1, :2]
            length = float(np.linalg.norm(diffs, axis=1).sum()) if len(norm) >= 2 else 0.0
            if length < min_length_norm and float(norm[:, 2].mean()) < 0.004:
                continue

            is_closed = bool(st.closed and not was_split)
            res = resample_polyline(norm, n_points=n_points, closed=is_closed)
            out_pts.append(res)
            out_cl.append(1 if is_closed else 0)
            out_tags.append(st.tag)
            # Importance score (arc length * mean radius) if truncation to max_strokes is needed
            out_scores.append(max(length, 0.02) * float(res[:, 2].mean()))

    if not out_pts:
        return np.zeros((0, n_points, 3), dtype=np.float32), np.zeros((0,), dtype=np.uint8), []

    if max_strokes is not None and len(out_pts) > max_strokes:
        keep = np.argsort(out_scores)[::-1][:max_strokes]
        out_pts = [out_pts[i] for i in keep]
        out_cl = [out_cl[i] for i in keep]
        out_tags = [out_tags[i] for i in keep]

    return np.stack(out_pts, axis=0), np.asarray(out_cl, dtype=np.uint8), out_tags


def load_raster_crop(img_path: str | Path, x0: int, y0: int, crop_size: int, out_res: int = 256) -> np.ndarray:
    """Load inverted grayscale ink crop in [0, 1] (1=ink, 0=white background) at out_res x out_res."""
    im = Image.open(img_path).convert("L")
    crop = im.crop((x0, y0, x0 + crop_size, y0 + crop_size)).resize((out_res, out_res), Image.Resampling.BILINEAR)
    arr = 1.0 - (np.asarray(crop, dtype=np.float32) / 255.0)
    return np.clip(arr, 0.0, 1.0)


def load_vrs_full_isotropic(
    doc: VRSDocument,
    n_points: int = 128,
    min_length_norm: float = 0.004,
) -> tuple[np.ndarray, np.ndarray, list[str | None]]:
    """Convert an entire arbitrary-(H, W) VRSDocument into isotropic normalized coordinates (v3).

    Long side L = max(W, H): x in [-W/L, +W/L], y in [-H/L, +H/L], r = r_px / L.
    """
    L = float(max(doc.width, doc.height))
    cx = 0.5 * doc.width
    cy = 0.5 * doc.height
    out_pts: list[np.ndarray] = []
    out_cl: list[int] = []
    out_tags: list[str | None] = []
    for st in doc.strokes:
        pts = st.points_px
        if len(pts) < 2:
            continue
        norm = np.empty_like(pts, dtype=np.float32)
        norm[:, 0] = (pts[:, 0] - cx) * (2.0 / L)
        norm[:, 1] = (pts[:, 1] - cy) * (2.0 / L)
        norm[:, 2] = np.clip(pts[:, 2] / L, 0.0002, 0.25)
        length = float(np.linalg.norm(norm[1:, :2] - norm[:-1, :2], axis=1).sum())
        if length < min_length_norm and float(norm[:, 2].mean()) < 0.0015:
            continue
        res = resample_polyline(norm, n_points=n_points, closed=st.closed)
        out_pts.append(res)
        out_cl.append(1 if st.closed else 0)
        out_tags.append(st.tag)
    if not out_pts:
        return np.zeros((0, n_points, 3), dtype=np.float32), np.zeros((0,), dtype=np.uint8), []
    return np.stack(out_pts, axis=0), np.asarray(out_cl, dtype=np.uint8), out_tags


def load_raster_full(img_path: str | Path, max_side: int | None = None, align_multiple: int = 16) -> tuple[np.ndarray, tuple[int, int]]:
    """Load arbitrary-(H, W) grayscale ink image in [0, 1] (1=ink, 0=white), optionally downscaled to max_side and aligned to multiple of 16."""
    im = Image.open(img_path).convert("L")
    W, H = im.size
    if max_side is not None and max(W, H) > max_side:
        scale = max_side / float(max(W, H))
        W = max(align_multiple, int(round(W * scale / align_multiple)) * align_multiple)
        H = max(align_multiple, int(round(H * scale / align_multiple)) * align_multiple)
        im = im.resize((W, H), Image.Resampling.BILINEAR)
    elif align_multiple > 1 and (W % align_multiple != 0 or H % align_multiple != 0):
        W = max(align_multiple, int(round(W / align_multiple)) * align_multiple)
        H = max(align_multiple, int(round(H / align_multiple)) * align_multiple)
        im = im.resize((W, H), Image.Resampling.BILINEAR)
    arr = 1.0 - (np.asarray(im, dtype=np.float32) / 255.0)
    return np.clip(arr, 0.0, 1.0), (H, W)
