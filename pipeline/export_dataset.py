"""Phase 3 – export the accepted teacher pairs as the student's training set (ai-toolkit).

    python pipeline/export_dataset.py --selection train_v1 [--name train_v1] [--list]

Reads out/selections/<sel>.json and <sel>_teacher.json (from teacher_run.py) and writes
out/datasets/<name>/:

* train/control/<stem>.png  input: model_input.render_to_input (background + water tint)
                            with a red frame around the part to draw (config `dataset`)
  train/target/<stem>.png   the accepted teacher drawing, shift undone (teacher/aligned/)
  train/target/<stem>.txt   the caption (config `dataset.prompt`)
* "_half" examples: for a seeded share of the training frames, an extra example whose
  input is the teacher drawing on one side of a cut and the render on the other, with
  the red frame around the render part; the target is the whole drawing.
* holdout/ in the same layout for the checkpoint choice: every held-out frame gets a
  control; a target only if the teacher's drawing was accepted.
* manifest.json: one row per example (frame, split, kind, cut, type, render sha256,
  drawing file). The sampler (draw.py) should compare the sha256 with
  frame.json before it draws (refuse on a mismatch).

Same control and target size as the render (1024 px). Outputs stay out of git.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from common import load_config, write_json  # noqa: E402
from model_input import render_to_input  # noqa: E402
from select_frames import frame_dir, load_selection  # noqa: E402

SIDES = ("left", "right", "top", "bottom")


def red_frame(img: np.ndarray, box: tuple[int, int, int, int], px: int, colour) -> np.ndarray:
    """Copy of img with a px-wide frame drawn inside box = (y0, x0, y1, x1)."""
    out = img.copy()
    y0, x0, y1, x1 = box
    c = np.asarray(colour, dtype=out.dtype)
    out[y0 : y0 + px, x0:x1] = c
    out[y1 - px : y1, x0:x1] = c
    out[y0:y1, x0 : x0 + px] = c
    out[y0:y1, x1 - px : x1] = c
    return out


def render_box(shape: tuple[int, int], side: str, frac: float) -> tuple[int, int, int, int]:
    """Box of the render part when the drawing covers `side` up to `frac` of the frame."""
    h, w = shape
    if side == "left":
        return 0, round(w * frac), h, w
    if side == "right":
        return 0, 0, h, round(w * (1 - frac))
    if side == "top":
        return round(h * frac), 0, h, w
    if side == "bottom":
        return 0, 0, round(h * (1 - frac)), w
    raise ValueError(side)


def half_input(render: np.ndarray, drawing: np.ndarray, side: str, frac: float, px, colour):
    """Drawing outside the render box, render inside it, red frame around the box."""
    box = render_box(render.shape[:2], side, frac)
    out = drawing.copy()
    y0, x0, y1, x1 = box
    out[y0:y1, x0:x1] = render[y0:y1, x0:x1]
    return red_frame(out, box, px, colour), box


def plan_halves(stems: list[str], share: float, split, seed: int) -> dict[str, tuple[str, float]]:
    """Seeded choice of training frames that get a half example: stem -> (side, frac)."""
    rng = random.Random(seed)
    picked = sorted(rng.sample(sorted(stems), round(len(stems) * share)))
    return {s: (rng.choice(SIDES), round(rng.uniform(*split), 3)) for s in picked}


def stem_of(fr: dict) -> str:
    return f"{fr['area']}_az{int(fr['az']):03d}_{fr['id']}"


def label_of(fr: dict) -> str:
    return f"{fr['area']}/az{int(fr['az']):03d}/{fr['id']}"


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--selection", required=True)
    ap.add_argument("--name", help="dataset name (default: the selection)")
    ap.add_argument("--projection", default="dimetric")
    ap.add_argument("--list", action="store_true", help="only print the plan")
    args = ap.parse_args()
    cfg = load_config()
    dc, sc = cfg["dataset"], cfg["stylize"]
    out_root = cfg["paths"]["out"]
    name = args.name or args.selection
    frames = {label_of(f): f for f in load_selection(out_root, args.selection)}
    rows = json.loads((out_root / "selections" / f"{args.selection}_teacher.json").read_text())

    train = [r for r in rows if r["split"] == "train" and r["state"] == "accepted"]
    holdout = [r for r in rows if r["split"] == "holdout"]
    halves = plan_halves(
        [stem_of(frames[r["frame"]]) for r in train],
        float(dc["half_share"]),
        dc["half_split"],
        int(dc["seed"]),
    )
    print(
        f"{len(train)} train frames + {len(halves)} half examples, "
        f"{len(holdout)} held-out ({sum(r['state'] == 'accepted' for r in holdout)} with target)"
    )
    if args.list:
        return

    root = out_root / "datasets" / name
    if root.exists():
        shutil.rmtree(root)
    px, colour, prompt = int(dc["frame_px"]), dc["frame_colour"], " ".join(dc["prompt"].split())
    manifest = []
    for r in train + holdout:
        fr = frames[r["frame"]]
        d = frame_dir(out_root, fr, args.projection)
        rgba = np.asarray(Image.open(d / "render_color.png").convert("RGBA"))
        ids_p = d / "render_mask_ids.png"
        ids = np.asarray(Image.open(ids_p)) if ids_p.exists() else None
        render = render_to_input(rgba, ids, sc)
        sha = json.loads((d / "frame.json").read_text())["sha256"]["render_color.png"]
        drawing, src = None, None
        if r["state"] == "accepted":
            src = d / "teacher" / "aligned" / r["accepted"]
            if not src.exists():
                src = d / "teacher" / r["accepted"]
            drawing = np.asarray(Image.open(src).convert("RGB"))
            if drawing.shape != render.shape:
                raise SystemExit(f"{r['frame']}: drawing {drawing.shape} != render {render.shape}")
        split = r["split"]
        stem = stem_of(fr)
        h, w = render.shape[:2]
        examples = [(stem, red_frame(render, (0, 0, h, w), px, colour), None)]
        if stem in halves:
            side, frac = halves[stem]
            ctrl, box = half_input(render, drawing, side, frac, px, colour)
            examples.append((stem + "_half", ctrl, {"side": side, "frac": frac, "box": box}))
        for ex_stem, ctrl, cut in examples:
            base = root / split
            (base / "control").mkdir(parents=True, exist_ok=True)
            (base / "target").mkdir(parents=True, exist_ok=True)
            Image.fromarray(ctrl).save(base / "control" / f"{ex_stem}.png")
            if drawing is not None:
                Image.fromarray(drawing).save(base / "target" / f"{ex_stem}.png")
                (base / "target" / f"{ex_stem}.txt").write_text(prompt, encoding="utf-8")
            manifest.append(
                {
                    "stem": ex_stem,
                    "split": split,
                    "kind": "half" if cut else "full",
                    "cut": cut,
                    "frame": r["frame"],
                    "type": r["type"],
                    "render_sha256": sha,
                    "drawing": None if src is None else str(src.relative_to(out_root)),
                }
            )
        print(f"  {split} {r['frame']}" + (" +half" if stem in halves else ""), flush=True)

    write_json(
        root / "manifest.json",
        {
            "selection": args.selection,
            "prompt": prompt,
            "dataset_config": dc,
            "examples": manifest,
            "attribution": "© swisstopo / Stadt Zürich 3D-Mesh",
        },
    )
    n = {s: sum(m["split"] == s for m in manifest) for s in ("train", "holdout")}
    print(f"-> {root} ({n['train']} train examples, {n['holdout']} held-out)")


if __name__ == "__main__":
    main()
