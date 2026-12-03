"""Phase 2 – contact sheet of teacher drawings: one row per frame, render + one column per model.

    python pipeline/teacher_sheet.py --selection teacher_choice [--thumb 384]

Reads selections/<name>.json and, if present, selections/<name>_checks.json (from
checks.py) and writes selections/<name>_sheet.jpg plus a detail crop sheet
(<name>_detail.jpg, centre 256 px at full resolution) to judge pixels, not thumbnails.

    python pipeline/teacher_sheet.py --selection train_v1 --teacher [--per-type 6]

Review gate 2 after teacher_run.py: <name>_accepted.jpg (a seeded sample of accepted
pairs per place type, render | accepted drawing) and <name>_rejected.jpg (every failed
frame, render | last attempt, with its failed checks).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent))
from common import load_config  # noqa: E402
from select_frames import frame_dir, frame_label, load_selection  # noqa: E402

BG = (236, 236, 232)


def model_of(name: str) -> str:
    """'gpt-image-2.6-sunburst_0.png' -> 'gpt-image-2.6-sunburst'."""
    return name.rsplit("_", 1)[0]


def label_for(r: dict | None) -> str:
    if r is None:
        return ""
    verdict = "OK" if r["accepted"] else "x " + ",".join(r["fails"])
    rr = r.get("recall_ratio")
    wl = r.get("water_lost")
    return (
        f"shift {r['shift_px']:.1f}>{r['residual_shift_px']:.1f} zoom {r['zoom_pct']:.2f}% "
        f"rec {'-' if rr is None else f'{rr:.2f}'} wlost {'-' if wl is None else f'{wl:.2f}'} "
        f"dc {r['detail_corr']:.2f}  {verdict}"
    )


def sample_per_type(rows: list[dict], per_type: int, seed: int = 0) -> list[dict]:
    """Up to per_type rows of each type (sorted by type, then frame), seeded."""
    by_type: dict[str, list[dict]] = {}
    for r in rows:
        by_type.setdefault(r["type"], []).append(r)
    rng = random.Random(seed)
    out = []
    for t in sorted(by_type):
        group = sorted(by_type[t], key=lambda r: r["frame"])
        out += sorted(rng.sample(group, min(per_type, len(group))), key=lambda r: r["frame"])
    return out


def pair_sheet(cells: list[tuple[Path, Path, str]], thumb: int, per_row: int) -> Image.Image:
    """Grid of (render, drawing, caption) pairs, per_row pairs per row."""
    cap = 16
    n_rows = (len(cells) + per_row - 1) // per_row
    w, h = per_row * (2 * thumb + 8), n_rows * (thumb + cap + 6) + 20
    sheet = Image.new("RGB", (w, h), BG)
    dr = ImageDraw.Draw(sheet)
    for i, (a, b, text) in enumerate(cells):
        x, y = (i % per_row) * (2 * thumb + 8), (i // per_row) * (thumb + cap + 6)
        dr.text((x + 2, y + 2), text[: 2 * thumb // 6], fill=(0, 0, 0))
        for j, p in enumerate((a, b)):
            if p.exists():
                im = Image.open(p).convert("RGB").resize((thumb, thumb), Image.LANCZOS)
                sheet.paste(im, (x + j * thumb, y + cap))
    dr.text((4, h - 14), "(c) swisstopo / Stadt Zuerich 3D-Mesh", fill=(80, 80, 80))
    return sheet


def teacher_sheets(out_root: Path, name: str, projection: str, per_type: int, thumb: int):
    seldir = out_root / "selections"
    rows = json.loads((seldir / f"{name}_teacher.json").read_text())
    frames = {
        f"{f['area']}/az{int(f['az']):03d}/{f['id']}": f for f in load_selection(out_root, name)
    }

    def tdir(r):
        return frame_dir(out_root, frames[r["frame"]], projection) / "teacher"

    acc = sample_per_type([r for r in rows if r["state"] == "accepted"], per_type)
    cells = []
    for r in acc:
        t = tdir(r)
        drawing = t / "aligned" / r["accepted"]
        cells.append(
            (
                t / "input_color.png",
                drawing if drawing.exists() else t / r["accepted"],
                f"{r['type']} {r['split']} {r['frame']}",
            )
        )
    out = seldir / f"{name}_accepted.jpg"
    pair_sheet(cells, thumb, 3).save(out, quality=88)
    print(f"-> {out} ({len(cells)} pairs)")

    cells = []
    for r in sorted(
        (r for r in rows if r["state"] == "failed"), key=lambda r: (r["type"], r["frame"])
    ):
        t = tdir(r)
        last = json.loads((t / "status.json").read_text())["attempts"][-1]
        cells.append(
            (
                t / "input_color.png",
                t / last["file"],
                f"{r['type']} {r['split']} {r['frame']}: {','.join(last['fails'])}",
            )
        )
    out = seldir / f"{name}_rejected.jpg"
    pair_sheet(cells, thumb, 3).save(out, quality=88)
    print(f"-> {out} ({len(cells)} pairs)")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--selection", required=True)
    ap.add_argument("--projection", default="dimetric")
    ap.add_argument("--thumb", type=int, default=384)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--teacher", action="store_true", help="review sheets of a teacher run")
    ap.add_argument("--per-type", type=int, default=6)
    args = ap.parse_args()
    cfg = load_config()
    out_root = cfg["paths"]["out"]
    if args.teacher:
        teacher_sheets(out_root, args.selection, args.projection, args.per_type, 320)
        return
    seldir = out_root / "selections"
    sel = load_selection(out_root, args.selection)
    ck_path = seldir / f"{args.selection}_checks.json"
    checks = {}
    if ck_path.exists():
        for r in json.loads(ck_path.read_text()):
            checks[(r["frame"], r["output"])] = r

    rows, models = [], []
    for fr in sel:
        d = frame_dir(out_root, fr, args.projection)
        drawings = sorted(
            p for p in (d / "teacher").glob("*.png") if not p.name.startswith("input")
        )
        for p in drawings:
            if model_of(p.name) not in models:
                models.append(model_of(p.name))
        rows.append((fr, d, {model_of(p.name): p for p in drawings}))

    t, c, head, cap = args.thumb, args.crop, 22, 16
    cols = 1 + len(models)
    for kind, size in (("sheet", t), ("detail", c)):
        cell_h = size + cap
        sheet = Image.new("RGB", (cols * size, head + len(rows) * (cell_h + 14) + 16), BG)
        dr = ImageDraw.Draw(sheet)
        for j, name in enumerate(["render (input)"] + models):
            dr.text((j * size + 4, 5), name, fill=(0, 0, 0))
        for i, (fr, d, drawings) in enumerate(rows):
            y = head + i * (cell_h + 14)
            dr.text((4, y), f"{fr['az']:g} deg {fr['id']} {fr['type']}", fill=(0, 0, 0))
            imgs = [d / "teacher" / "input_color.png"] + [drawings.get(m) for m in models]
            for j, p in enumerate(imgs):
                if p is None or not p.exists():
                    continue
                im = Image.open(p).convert("RGB")
                if im.size != (1024, 1024):
                    im = im.resize((1024, 1024), Image.LANCZOS)
                if kind == "sheet":
                    im = im.resize((size, size), Image.LANCZOS)
                else:
                    o = (1024 - size) // 2
                    im = im.crop((o, o, o + size, o + size))
                sheet.paste(im, (j * size, y + 14))
                if j:
                    key = (frame_label(d), p.name)
                    dr.text(
                        (j * size + 2, y + 14 + size + 2),
                        label_for(checks.get(key))[: size // 6],
                        fill=(0, 0, 0),
                    )
        dr.text((4, sheet.height - 14), "(c) swisstopo / Stadt Zuerich 3D-Mesh", fill=(80, 80, 80))
        out = seldir / f"{args.selection}_{kind}.jpg"
        sheet.save(out, quality=90)
        print(f"-> {out}")


if __name__ == "__main__":
    main()
