"""Redraw one building in a stylised tile from a reference photo.

    python pipeline/refine_building.py --tile egid_63175 --egid 63175 \
        --photo data/refs/egid_63175.jpg --source openai_light_0.png --provider openai

* The edit region is the building's pixels from render_building_ids.png,
  dilated by --grow px (the stylised building is never exactly where the
  render put it).
* OpenAI: images/edits with a mask (transparent = edit) + the photo as 2nd image.
  Gemini: no mask parameter, so the mask is sent as a 3rd image and described in
  the prompt.
* Either way the result is composited back ONLY inside the (feathered) mask,
  so the rest of the tile stays pixel-identical.
Output: stylized/<source>_egid<EGID>.png (+ _crop.png before/after), logged to out/runs.jsonl.
"""

from __future__ import annotations

import argparse
import io
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage

import sys

sys.path.insert(0, str(Path(__file__).parent))
from common import load_config  # noqa: E402
import stylize  # noqa: E402

PROMPT = (
    "Edit only the marked region of the first image (an isometric pixel-art city tile). "
    "Redraw the single building there so it looks like the building in the reference photo, "
    "in exactly the same pixel-art style, palette treatment, lighting direction and isometric angle "
    "as the rest of the first image. Keep the building's position, footprint, height and outline "
    "as they are in the first image. Building details from the photo: {details} "
    "Do not change anything outside the marked region. No text."
)
DEFAULT_DETAILS = (
    "four-storey flat-roofed apartment block; facades clad in warm grey-brown horizontal wooden "
    "slats; set-back top storey in light grey-green; a large flat roof slab cantilevering far "
    "over the top storey with a light beige underside; deep-set square windows with dark frames; "
    "continuous galvanised metal balconies along one long side."
)


def png(im: Image.Image) -> bytes:
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--tile", required=True)
    ap.add_argument("--projection", default="dimetric")
    ap.add_argument("--egid", required=True)
    ap.add_argument("--photo", required=True)
    ap.add_argument("--source", required=True, help="stylised image in stylized/ to edit")
    ap.add_argument("--provider", choices=["openai", "gemini"], required=True)
    ap.add_argument("--details", default=DEFAULT_DETAILS)
    ap.add_argument("--grow", type=int, default=12)
    args = ap.parse_args()

    cfg = load_config()
    sc = cfg["stylize"]
    d = cfg["paths"]["out"] / args.tile / args.projection
    blist = json.loads((d / "buildings.json").read_text())
    b = next((x for x in blist if str(x["egid"]) == str(args.egid)), None)
    if b is None:
        raise SystemExit(f"EGID {args.egid} not visible in {d}")
    code = np.asarray(Image.open(d / "render_building_ids.png").convert("RGB")).astype(np.int64)
    ids = (code[..., 0] << 16) | (code[..., 1] << 8) | code[..., 2]
    region = ndimage.binary_dilation(ids == b["id"], iterations=args.grow)

    src = Image.open(d / "stylized" / args.source).convert("RGB")
    if src.size != region.shape[::-1]:
        src = src.resize(region.shape[::-1], Image.LANCZOS)
    photo = Image.open(args.photo).convert("RGB")
    photo.thumbnail((1024, 1024))
    prompt = PROMPT.format(details=args.details)

    mcfg = sc["models"][args.provider]
    key = "proxy-injected"
    t0 = time.time()
    if args.provider == "openai":
        model = stylize.resolve(stylize.openai_models(key), mcfg, "openai")
        mask = np.zeros(region.shape + (4,), np.uint8)
        mask[..., 3] = np.where(region, 0, 255)  # transparent = edit
        import requests

        files = [
            ("image[]", ("tile.png", png(src), "image/png")),
            ("image[]", ("photo.png", png(photo), "image/png")),
            ("mask", ("mask.png", png(Image.fromarray(mask, "RGBA")), "image/png")),
        ]
        data = {
            "model": model,
            "prompt": prompt + " The second image is the reference photo.",
            "n": "1",
            "size": mcfg.get("size", "1024x1024"),
        }
        if mcfg.get("quality"):
            data["quality"] = mcfg["quality"]
        r = requests.post(
            f"{stylize.OPENAI}/images/edits",
            headers={"Authorization": f"Bearer {key}"},
            data=data,
            files=files,
            timeout=600,
        )
        if r.status_code >= 400:
            raise SystemExit(f"OpenAI {r.status_code}: {r.text[:500]}")
        j = r.json()
        import base64

        out_bytes, usage, seed = (
            base64.b64decode(j["data"][0]["b64_json"]),
            j.get("usage", {}),
            None,
        )
    else:
        model = stylize.resolve(stylize.gemini_models(key), mcfg, "gemini")
        mask_vis = Image.fromarray(np.where(region, 255, 0).astype(np.uint8))
        images = [("tile.png", png(src)), ("photo.png", png(photo)), ("mask.png", png(mask_vis))]
        out_bytes, usage, seed = stylize.gemini_edit(
            key,
            model,
            prompt + " The second image is the reference photo. The third image is a mask: "
            "white marks the region to edit, black must stay unchanged. Return the full tile.",
            images,
            mcfg,
            seed=2000,
        )
    latency = round(time.time() - t0, 2)

    gen = Image.open(io.BytesIO(out_bytes)).convert("RGB")
    if gen.size != src.size:
        gen = gen.resize(src.size, Image.LANCZOS)
    alpha = Image.fromarray((region * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(3))
    result = Image.composite(gen, src, alpha)
    stem = Path(args.source).stem
    out = d / "stylized" / f"{stem}_egid{args.egid}.png"
    result.save(out)
    gen.save(d / "stylized" / f"raw_{stem}_egid{args.egid}.png")  # full model output, for reference

    x0, y0, x1, y1 = b["bbox_px"]
    pad = 90
    box = (max(0, x0 - pad), max(0, y0 - pad), min(src.width, x1 + pad), min(src.height, y1 + pad))
    w, h = box[2] - box[0], box[3] - box[1]
    crop = Image.new("RGB", (w * 2 + 8, h), (255, 255, 255))
    crop.paste(src.crop(box), (0, 0))
    crop.paste(result.crop(box), (w + 8, 0))
    crop.resize((crop.width * 2, crop.height * 2), Image.NEAREST).save(
        d / "stylized" / f"crop_{stem}_egid{args.egid}.png"
    )

    rec = dict(
        ts=datetime.now(timezone.utc).isoformat(),
        tile=args.tile,
        projection=args.projection,
        provider=args.provider,
        model=model,
        kind="refine_building",
        egid=args.egid,
        source=args.source,
        photo=Path(args.photo).name,
        prompt=prompt,
        seed=seed,
        usage=usage,
        latency_s=latency,
        ok=True,
        output=str(out.relative_to(cfg["paths"]["out"])),
    )
    with open(cfg["paths"]["out"] / "runs.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"[{args.provider}] {model}: {latency}s -> {out}")


if __name__ == "__main__":
    main()
