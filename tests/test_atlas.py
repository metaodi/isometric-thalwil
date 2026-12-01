import numpy as np

from atlas import atlas_uv, build_atlas, pack_shelves


def test_pack_shelves_no_overlap_and_inside():
    sizes = [(5, 3), (4, 4), (6, 2), (3, 3), (2, 5)]
    g = 2
    pos, w, h = pack_shelves(sizes, gutter=g)
    rects = [(x - g, y - g, x + sw + g, y + sh + g) for (x, y), (sw, sh) in zip(pos, sizes)]
    for x0, y0, x1, y1 in rects:
        assert 0 <= x0 and 0 <= y0 and x1 <= w and y1 <= h
    for i, a in enumerate(rects):
        for b in rects[i + 1 :]:
            assert a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]


def test_pack_shelves_empty():
    assert pack_shelves([]) == ([], 0, 0)


def test_build_atlas_copies_pixels_and_gutter():
    a = np.full((3, 4, 3), 10, np.uint8)
    b = np.full((2, 2, 3), 200, np.uint8)
    b[0, 0] = 50
    atlas, pos = build_atlas([a, b], gutter=2)
    (xa, ya), (xb, yb) = pos
    assert (atlas[ya : ya + 3, xa : xa + 4] == 10).all()
    assert (atlas[yb : yb + 2, xb : xb + 2] == b).all()
    # gutter replicates the edge pixel
    assert (atlas[yb - 2 : yb, xb - 2 : xb] == 50).all()


def test_atlas_uv_maps_corners_and_clamps():
    sizes = [(4, 2), (2, 2)]
    pos = [(2, 2), (10, 2)]
    w, h = 16, 8
    uv = np.array([[0, 0], [1, 1], [1.2, -0.1]])
    out = atlas_uv(uv, np.array([0, 0, 1]), pos, sizes, w, h)
    # glTF (0, 0) = top-left of texture 0 at pixel (2, 2); Blender v counts from the bottom
    assert out[0].tolist() == [2 / 16, 1 - 2 / 8]
    assert out[1].tolist() == [6 / 16, 1 - 4 / 8]
    # clamped to texture 1's top-right corner
    assert out[2].tolist() == [12 / 16, 1 - 2 / 8]
