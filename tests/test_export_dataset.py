import numpy as np

from export_dataset import half_input, plan_halves, red_frame, render_box


def test_red_frame_draws_only_the_border():
    img = np.zeros((10, 10, 3), np.uint8)
    out = red_frame(img, (0, 0, 10, 10), 2, (255, 0, 0))
    assert (out[0, :, 0] == 255).all() and (out[:, 9, 0] == 255).all()
    assert (out[2:8, 2:8] == 0).all()
    assert (img == 0).all()  # input untouched


def test_render_box_sides():
    assert render_box((100, 200), "left", 0.3) == (0, 60, 100, 200)
    assert render_box((100, 200), "right", 0.3) == (0, 0, 100, 140)
    assert render_box((100, 200), "top", 0.5) == (50, 0, 100, 200)
    assert render_box((100, 200), "bottom", 0.5) == (0, 0, 50, 200)


def test_half_input_mixes_drawing_and_render():
    render = np.full((20, 20, 3), 10, np.uint8)
    drawing = np.full((20, 20, 3), 200, np.uint8)
    out, box = half_input(render, drawing, "left", 0.5, 1, (255, 0, 0))
    assert box == (0, 10, 20, 20)
    assert (out[5, 5] == 200).all()  # drawing side
    assert (out[5, 15] == 10).all()  # render side
    assert tuple(out[0, 15]) == (255, 0, 0)  # frame around the render part


def test_plan_halves_is_seeded_and_sized():
    stems = [f"f{i}" for i in range(50)]
    a = plan_halves(stems, 0.2, (0.3, 0.7), 0)
    assert len(a) == 10
    assert a == plan_halves(list(reversed(stems)), 0.2, (0.3, 0.7), 0)
    assert all(0.3 <= frac <= 0.7 for _, frac in a.values())
