"""Phase 3 – compare the checkpoints of a student run on its training-time samples.

    python pipeline/student_samples.py --run data/work/student/zrhpx_train_v1 \
        --dataset train_v1 [--thumb 384]

ai-toolkit samples the held-out controls of the job (student_config.py) at every save:
samples/<time>__<step:09d>_<i>.jpg, i = index into the job's sample list. Each sample is
checked like a teacher drawing (checks.check_drawing against the frame's render data)
and compared with the teacher's accepted drawing of the same frame:

* edge_f1   colour edges of student vs. teacher, matched within 2 px
* colour    mean RGB distance after a 3 px blur (flat-colour areas, not pixel detail)

Writes <run>/samples_checks.json and <run>/samples_sheet.jpg (one row per frame: render
input, teacher, then every step). With `student.sample_frames` = all held-out frames
(train_v2 on), this is the checkpoint choice; frames without a teacher drawing get the
render checks only.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, str(Path(__file__).parent))
from checks import RenderData, check_drawing, colour_edges, near, thresholds  # noqa: E402
from common import load_config, write_json  # noqa: E402

SAMPLE_RE = re.compile(r"__(\d+)_(\d+)\.(?:jpg|png)$")


def parse_sample(name: str) -> tuple[int, int] | None:
    """(step, sample index) of an ai-toolkit sample file name, None if it isn't one."""
    m = SAMPLE_RE.search(name)
    return (int(m.group(1)), int(m.group(2))) if m else None


def edge_f1(a: np.ndarray, b: np.ndarray, tol: float = 2) -> float | None:
    """F1 of two boolean edge maps, an edge counts as matched within tol px."""
    if not a.any() or not b.any():
        return None
    p = float(near(b, tol)[a].mean())
    r = float(near(a, tol)[b].mean())
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def colour_distance(a: np.ndarray, b: np.ndarray, mask: np.ndarray, blur: float = 3) -> float:
    """Mean RGB distance (0–441) of two images after a Gaussian blur, inside mask."""
    fa, fb = (
        np.asarray(Image.fromarray(x).filter(ImageFilter.GaussianBlur(blur)), dtype=float)
        for x in (a, b)
    )
    return float(np.linalg.norm(fa - fb, axis=-1)[mask].mean())


def step_summary(rows: list[dict]) -> list[tuple]:
    """Per step: frames, frames passing the teacher checks, mean colour distance to
    the teacher (frames with a teacher only), failed checks by count."""
    out = []
    for step in sorted({r["step"] for r in rows}):
        rs = [r for r in rows if r["step"] == step]
        cols = [r["colour"] for r in rs if r["colour"] is not None]
        fails: dict[str, int] = {}
        for r in rs:
            for f in r["fails"]:
                fails[f] = fails.get(f, 0) + 1
        out.append(
            (
                step,
                len(rs),
                sum(r["accepted"] for r in rs),
                round(sum(cols) / len(cols), 1) if cols else None,
                dict(sorted(fails.items(), key=lambda kv: -kv[1])),
            )
        )
    return out


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--projection", default="dimetric")
    ap.add_argument("--thumb", type=int, default=256)
    args = ap.parse_args()
    cfg = load_config()
    th = thresholds(cfg)
    out_root = cfg["paths"]["out"]
    ds = out_root / "datasets" / args.dataset
    manifest = {m["stem"]: m for m in json.loads((ds / "manifest.json").read_text())["examples"]}
    job = yaml.safe_load((args.run / "config.yaml").read_text())
    stems = [Path(s["ctrl_img"]).stem for s in job["config"]["process"][0]["sample"]["samples"]]

    samples: dict[tuple[int, int], Path] = {}
    for f in sorted((args.run / "samples").iterdir()):
        key = parse_sample(f.name)
        if key:
            samples[key] = f
    steps = sorted({s for s, _ in samples})

    rows, sheet_rows = [], []
    for i, stem in enumerate(stems):
        m = manifest[stem]
        area, az, fid = m["frame"].split("/")
        d = out_root / area / f"{args.projection}_{az}" / "frames" / fid
        rd = RenderData(d, th)
        size = rd.rgb.shape[1::-1]
        tp = ds / "holdout" / "target" / f"{stem}.png"
        teacher = np.asarray(Image.open(tp).convert("RGB")) if tp.exists() else None
        control = Image.open(ds / "holdout" / "control" / f"{stem}.png").convert("RGB")
        if teacher is not None:
            t_edges = colour_edges(teacher) > th["edge_min"]
            cells = [(control, "input"), (Image.fromarray(teacher), "teacher")]
        else:  # the teacher's drawing failed: only the checks against the render
            cells = [(control, "input"), (Image.new("RGB", control.size, "white"), "no teacher")]
        for step in steps:
            f = samples.get((step, i))
            if f is None:
                continue
            img = np.asarray(Image.open(f).convert("RGB").resize(size, Image.LANCZOS))
            res, aligned = check_drawing(rd, img, th)
            f1, colour = None, None
            if teacher is not None:
                s_edges = colour_edges(aligned) > th["edge_min"]
                f1 = edge_f1(s_edges & rd.inner, t_edges & rd.inner)
                colour = round(colour_distance(aligned, teacher, rd.inner), 1)
            res.update(
                frame=m["frame"],
                stem=stem,
                step=step,
                edge_f1=None if f1 is None else round(f1, 3),
                colour=colour,
            )
            rows.append(res)
            verdict = "ok" if res["accepted"] else ",".join(res["fails"])
            text = f"{step}: F1 {res['edge_f1']} c {res['colour']}"
            cells.append(
                (Image.fromarray(img), text + ("" if res["accepted"] else f" [{verdict}]"))
            )
            print(
                f"{m['frame']:30s} {step:5d}  shift {res['shift_px']:5.2f}  "
                f"rec/r {res['recall_ratio']}  F1 {res['edge_f1']}  colour {res['colour']}  "
                f"{verdict}",
                flush=True,
            )
        sheet_rows.append((m["frame"], cells))

    write_json(args.run / "samples_checks.json", rows)
    print()
    print(f"{'step':>5s} {'frames':>6s} {'passed':>6s} {'colour':>6s}  failed checks")
    for step, n, ok, col, fails in step_summary(rows):
        c = "-" if col is None else f"{col:6.1f}"
        print(f"{step:5d} {n:6d} {ok:6d} {c:>6s}  {fails}")
    t, pad = args.thumb, 22
    ncol = max(len(c) for _, c in sheet_rows)
    sheet = Image.new("RGB", (ncol * t, len(sheet_rows) * (t + pad) + pad), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((4, 4), f"{args.run.name} – samples per step (© swisstopo / Stadt Zürich)", "black")
    for r, (label, cells) in enumerate(sheet_rows):
        y = pad + r * (t + pad)
        for c, (im, text) in enumerate(cells):
            sheet.paste(im.resize((t, t), Image.LANCZOS), (c * t, y + pad))
            draw.text((c * t + 4, y + 4), (label + " " if c == 0 else "") + text, "black")
    sheet.save(args.run / "samples_sheet.jpg", quality=88)
    print(f"-> {args.run / 'samples_sheet.jpg'}")


if __name__ == "__main__":
    main()
