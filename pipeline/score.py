"""Rough geometry-faithfulness scores for stylised outputs vs. the render.

    python pipeline/score.py --tile bahnhof --projection dimetric

* silhouette IoU: render alpha vs. "not background" in the output (background
  colour estimated from the image corners). Invented water/land around the
  scene lowers it.
* edge distance (px): mean distance from the output's strong edges to the
  nearest render edge (low = no invented structure), and from render edges to
  the nearest output edge (low = structure kept). Both measured inside the
  render silhouette. Only useful for comparing outputs with each other.
Writes stylized/scores.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).parent))
from common import load_config, write_json  # noqa: E402


def strong_edges(rgb: np.ndarray, pct=88) -> np.ndarray:
    g = np.asarray(Image.fromarray(rgb).convert("L").filter(ImageFilter.GaussianBlur(1.2)), float)
    mag = np.hypot(ndimage.sobel(g, 0), ndimage.sobel(g, 1))
    return mag > np.percentile(mag, pct)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tile")
    ap.add_argument("--projection", default="dimetric")
    args = ap.parse_args()
    cfg = load_config()
    d = cfg["paths"]["out"] / (args.tile or cfg["tile"]["name"]) / args.projection
    render = np.asarray(Image.open(d / "render_color.png").convert("RGBA"))
    sil_r = render[..., 3] > 127
    edges_r = np.asarray(Image.open(d / "render_edges.png")) < 128
    dist_to_r = ndimage.distance_transform_edt(~edges_r)
    inner = ndimage.binary_erosion(sil_r, iterations=4)

    rows = []
    for f in sorted((d / "stylized").glob("*_*.png")):
        if f.stem.startswith("input"):
            continue
        out = np.asarray(Image.open(f).convert("RGB").resize(sil_r.shape[::-1], Image.LANCZOS))
        k = 24
        corners = np.concatenate([out[:k, :k], out[:k, -k:], out[-k:, :k], out[-k:, -k:]]).reshape(
            -1, 3
        )
        bg = np.median(corners, axis=0)
        sil_o = np.linalg.norm(out.astype(float) - bg, axis=-1) > 28
        sil_o = ndimage.binary_opening(sil_o, iterations=2)
        iou = (sil_r & sil_o).sum() / max((sil_r | sil_o).sum(), 1)
        e_o = strong_edges(out) & inner
        dist_to_o = ndimage.distance_transform_edt(~e_o)
        prec = float(dist_to_r[e_o].mean()) if e_o.any() else None
        rec = float(dist_to_o[edges_r & inner].mean())
        rows.append(
            dict(
                output=f.name,
                silhouette_iou=round(float(iou), 3),
                out_edges_to_render_px=round(prec, 2) if prec else None,
                render_edges_to_out_px=round(rec, 2),
            )
        )
    write_json(d / "stylized" / "scores.json", rows)
    print(f"{'output':28s} {'sil.IoU':>8s} {'out→render':>11s} {'render→out':>11s}")
    for r in rows:
        print(
            f"{r['output']:28s} {r['silhouette_iou']:8.3f} {r['out_edges_to_render_px']:11.2f} {r['render_edges_to_out_px']:11.2f}"
        )


if __name__ == "__main__":
    main()
