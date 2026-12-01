"""Deterministic pixel-art post-processing (pipeline/pixelate.py)."""

import numpy as np
from PIL import Image

from pixelate import pixelate


def test_output_is_made_of_hard_blocks():
    rng = np.random.default_rng(1)
    im = Image.fromarray(rng.integers(0, 256, (31, 40, 3), dtype=np.uint8))
    out = np.asarray(pixelate(im, factor=3, colors=8))
    assert out.shape == (30, 39, 3)  # cropped to a multiple of the factor
    blocks = out.reshape(10, 3, 13, 3, 3)
    assert (blocks == blocks[:, :1, :, :1, :]).all()
    assert len(np.unique(out.reshape(-1, 3), axis=0)) <= 8


def test_dark_outlines_survive():
    a = np.full((6, 6, 3), 220, np.uint8)
    a[:, 0] = 0  # one dark column = 1/3 of each left block
    out = np.asarray(pixelate(Image.fromarray(a), factor=3, colors=4))
    assert out[0, 0].max() < 70
    assert out[0, 5].min() > 150
