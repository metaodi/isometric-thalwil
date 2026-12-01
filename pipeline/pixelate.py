"""Deterministic pixel-art post-processing (no API calls).

    python pipeline/pixelate.py IMAGE [--factor 3] [--colors 48] [--out PATH]

Reduces the image to a coarse pixel grid and a limited palette, then scales it back
up with nearest-neighbour, so every "pixel" is a hard factor x factor block:
* block colour = mean of the block, except where dark outline pixels cover a good part
  of it (then the darkest pixels win, so outlines survive the reduction);
* palette = median-cut quantisation to --colors colours, no dithering (--dither to
  enable Floyd-Steinberg).
Applied to a whole stitched map it gives one consistent pixel grid everywhere, which a
prompt alone cannot guarantee.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def pixelate(
    im: Image.Image,
    factor: int = 3,
    colors: int = 48,
    dark: int = 70,
    dark_share: float = 0.3,
    dither: bool = False,
) -> Image.Image:
    a = np.asarray(im.convert("RGB")).astype(np.float32)
    h, w = (a.shape[0] // factor) * factor, (a.shape[1] // factor) * factor
    a = a[:h, :w]
    blocks = a.reshape(h // factor, factor, w // factor, factor, 3).transpose(0, 2, 1, 3, 4)
    blocks = blocks.reshape(h // factor, w // factor, factor * factor, 3)
    mean = blocks.mean(axis=2)
    lum = blocks.mean(axis=3)
    is_dark = lum < dark
    share = is_dark.mean(axis=2)
    dark_mean = (
        np.where(is_dark[..., None], blocks, 0).sum(axis=2)
        / np.maximum(is_dark.sum(axis=2), 1)[..., None]
    )
    small = (
        np.where((share >= dark_share)[..., None], dark_mean, mean).clip(0, 255).astype(np.uint8)
    )
    q = Image.fromarray(small).quantize(
        colors=colors,
        method=Image.Quantize.MEDIANCUT,
        dither=Image.Dither.FLOYDSTEINBERG if dither else Image.Dither.NONE,
    )
    return q.convert("RGB").resize((w, h), Image.NEAREST)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("image")
    ap.add_argument("--factor", type=int, default=3)
    ap.add_argument("--colors", type=int, default=48)
    ap.add_argument("--dither", action="store_true")
    ap.add_argument("--out")
    args = ap.parse_args()
    src = Path(args.image)
    out = (
        Path(args.out)
        if args.out
        else src.with_name(f"{src.stem}_px{args.factor}c{args.colors}.png")
    )
    pixelate(Image.open(src), args.factor, args.colors, dither=args.dither).save(out)
    print(out)


if __name__ == "__main__":
    main()
