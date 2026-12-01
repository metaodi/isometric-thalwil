"""Texture atlas for mesh chunks: many small mesh-tile textures -> one image.

A chunk of the Stadt Zürich mesh has ~800 textures. As separate Blender images and
materials, appending chunks gets slower with every ID already in the file (11.5 s for the
4th chunk, minutes per frame). One atlas per chunk keeps it at one image + one material.

Textures are packed on shelves with a gutter of replicated edge pixels, so bilinear
filtering at a texture's border never reads a neighbour. UVs are clamped to [0, 1] per
texture first (what EXTEND did before) and then mapped into the atlas.
"""

from __future__ import annotations

import math

import numpy as np


def pack_shelves(sizes: list[tuple[int, int]], gutter: int = 2, width: int | None = None):
    """Shelf packing. sizes = [(w, h), ...] -> (positions [(x, y)] of the texture's
    top-left pixel without gutter, atlas width, atlas height)."""
    if not sizes:
        return [], 0, 0
    padded = [(w + 2 * gutter, h + 2 * gutter) for w, h in sizes]
    if width is None:
        area = sum(w * h for w, h in padded)
        width = max(max(w for w, _ in padded), math.ceil(math.sqrt(area * 1.1)))
    order = sorted(range(len(sizes)), key=lambda i: (-padded[i][1], i))
    pos: list[tuple[int, int] | None] = [None] * len(sizes)
    x = y = shelf_h = 0
    for i in order:
        w, h = padded[i]
        if x + w > width:
            x, y, shelf_h = 0, y + shelf_h, 0
        pos[i] = (x + gutter, y + gutter)
        x += w
        shelf_h = max(shelf_h, h)
    return pos, width, y + shelf_h


def build_atlas(images: list[np.ndarray], gutter: int = 2):
    """Paste RGB uint8 images into one atlas -> (atlas, positions)."""
    sizes = [(im.shape[1], im.shape[0]) for im in images]
    pos, w, h = pack_shelves(sizes, gutter)
    atlas = np.zeros((h, w, 3), np.uint8)
    for im, (x, y) in zip(images, pos):
        p = np.pad(im[..., :3], ((gutter, gutter), (gutter, gutter), (0, 0)), mode="edge")
        atlas[y - gutter : y + im.shape[0] + gutter, x - gutter : x + im.shape[1] + gutter] = p
    return atlas, pos


def atlas_uv(uv, tex, pos, sizes, atlas_w: int, atlas_h: int) -> np.ndarray:
    """Map per-vertex UVs of texture `tex` (glTF convention: v down from the top) into the
    atlas, in Blender's convention (v up from the bottom)."""
    uv = np.clip(np.asarray(uv, float), 0.0, 1.0)
    p = np.asarray(pos, float)[tex]
    s = np.asarray(sizes, float)[tex]
    px = p[:, 0] + uv[:, 0] * s[:, 0]
    py = p[:, 1] + uv[:, 1] * s[:, 1]
    return np.c_[px / atlas_w, 1.0 - py / atlas_h]
