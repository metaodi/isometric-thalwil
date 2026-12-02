import numpy as np

from stats import cell_index, combo_shares


def test_cell_index():
    # grid of 2 rows x 3 cols, 1 m cells, top-left corner (100, 50)
    k = cell_index(
        [100.5, 102.9, 100.1, 99.9, 101.0], [49.5, 48.1, 47.9, 49.0, 50.0], 100, 50, 1.0, (2, 3)
    )
    assert k.tolist() == [0, 5, -1, -1, 1]  # top edge belongs to row 0


def test_combo_shares():
    target = np.array([True, True, True, True, False])
    seen = {36: np.array([1, 1, 0, 0, 1], bool), 216: np.array([0, 1, 1, 0, 0], bool)}
    res = {tuple(c["azimuths"]): c["share"] for c in combo_shares(seen, target)}
    assert res == {(36,): 0.5, (216,): 0.5, (36, 216): 0.75}
