"""How a render becomes the input image of the image models (teacher and student).

Both the teacher (stylize.py) and later the student (draw.py) must see exactly the same
input, so every change to the render before upload lives here:

* the transparent render is composited on the plain light background
  (`stylize.input_background`; a dark one was turned into lake);
* water tint: water areas of the class mask that do not already look like water in
  the render are mixed towards one water colour (`stylize.water_tint`). The mesh
  texture shows rivers grey-brown (GPT Image 2.6 drew the Sihl as meadow). Each
  connected water area is judged as a whole: if at least `keep_if_water_share` of it
  is already water-coloured (the lake), it stays untouched, so the lake keeps its
  shallows and texture (tinting it made it one flat blue).
"""

from __future__ import annotations

import numpy as np
from PIL import Image
from scipy import ndimage

WATER = 3


def hsv(rgb: np.ndarray) -> np.ndarray:
    """HSV with hue in degrees and saturation / value in 0..1."""
    a = np.asarray(Image.fromarray(rgb).convert("HSV")).astype(float)
    return np.stack([a[..., 0] * 360 / 255, a[..., 1] / 255, a[..., 2] / 255], -1)


def water_coloured(h: np.ndarray) -> np.ndarray:
    """Blue to teal, clearly saturated (lake in the render is ~180 deg)."""
    return (h[..., 0] >= 165) & (h[..., 0] <= 250) & (h[..., 1] >= 0.3) & (h[..., 2] >= 0.15)


def composite(rgba: np.ndarray, background) -> np.ndarray:
    """RGBA (uint8) over a plain background colour -> RGB uint8."""
    a = rgba[..., 3:4].astype(float) / 255
    bg = np.asarray(background, float)[None, None, :]
    return np.clip(rgba[..., :3] * a + bg * (1 - a) + 0.5, 0, 255).astype(np.uint8)


def tint_water(
    rgb: np.ndarray, ids: np.ndarray, colour, strength: float, keep_if_water_share: float = 1.1
) -> np.ndarray:
    """Mix water-class pixels towards `colour` (strength 0 = unchanged, 1 = flat).
    Connected water areas (8-neighbourhood) of which at least keep_if_water_share is
    already water-coloured stay untouched (default 1.1: tint everything)."""
    out = rgb.copy()
    m = ids == WATER
    if strength <= 0 or not m.any():
        return out
    if keep_if_water_share <= 1:
        lab, n = ndimage.label(m, structure=np.ones((3, 3)))
        wc = water_coloured(hsv(rgb))
        share = ndimage.mean(wc, lab, index=np.arange(1, n + 1))
        keep = np.r_[False, np.asarray(share) >= keep_if_water_share]
        m &= ~keep[lab]
        if not m.any():
            return out
    c = np.asarray(colour, float)
    out[m] = np.clip(rgb[m] * (1 - strength) + c * strength + 0.5, 0, 255).astype(np.uint8)
    return out


def render_to_input(rgba: np.ndarray, ids: np.ndarray | None, sc: dict) -> np.ndarray:
    """The model input for one render: background + water tint (config `stylize`)."""
    rgb = composite(rgba, sc.get("input_background", (236, 236, 232)))
    wt = sc.get("water_tint") or {}
    if ids is not None and wt.get("enabled", False):
        rgb = tint_water(
            rgb, ids, wt["colour"], float(wt["strength"]), float(wt.get("keep_if_water_share", 1.1))
        )
    return rgb
