"""Phase 2 – contact sheet of teacher drawings: one row per frame, render + one column per model.

    python pipeline/teacher_sheet.py --area wollishofen --selection teacher_choice [--thumb 384]

Reads selections/<name>.json and, if present, selections/<name>_checks.json (from
checks.py) and writes selections/<name>_sheet.jpg plus a detail crop sheet
(<name>_detail.jpg, centre 256 px at full resolution) to judge pixels, not thumbnails.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent))
from common import load_config  # noqa: E402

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


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--area", required=True)
    ap.add_argument("--selection", required=True)
    ap.add_argument("--projection", default="dimetric")
    ap.add_argument("--thumb", type=int, default=384)
    ap.add_argument("--crop", type=int, default=256)
    args = ap.parse_args()
    cfg = load_config()
    base = cfg["paths"]["out"] / args.area
    seldir = base / "selections"
    sel = json.loads((seldir / f"{args.selection}.json").read_text())["selected"]
    ck_path = seldir / f"{args.selection}_checks.json"
    checks = {}
    if ck_path.exists():
        for r in json.loads(ck_path.read_text()):
            checks[(r["frame"], r["output"])] = r

    rows, models = [], []
    for fr in sel:
        d = base / f"{args.projection}_az{int(fr['az']):03d}" / "frames" / fr["id"]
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
                    key = (f"{d.parent.parent.name[-5:]}/{d.name}", p.name)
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
