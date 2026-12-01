"""Step 4 – send a render to image-editing models and save the stylised outputs.

    python pipeline/stylize.py --tile bahnhof --projection dimetric [--dry-run]

* Inputs: render_color.png (composited on a flat background) plus the extra
  reference images from config.stylize.extra_inputs (edges, depth).
* Providers: OpenAI Images edit endpoint (OPENAI_API_KEY) and Gemini
  generateContent with image output (GEMINI_API_KEY).
* Model IDs are resolved at run time against each provider's model listing
  (first entry of `prefer` that exists, unless `model` is set).
* Every call is appended to out/runs.jsonl: prompt, model, seed, latency,
  token usage and cost (if prices are configured).
* --dry-run resolves models and builds the requests without generating images.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import requests
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from common import load_config  # noqa: E402

OPENAI = "https://api.openai.com/v1"
GEMINI = "https://generativelanguage.googleapis.com/v1beta"


def png_bytes(path: Path, background=None) -> bytes:
    im = Image.open(path)
    if background is not None and im.mode in ("RGBA", "LA"):
        bg = Image.new("RGBA", im.size, (*background, 255))
        bg.alpha_composite(im.convert("RGBA"))
        im = bg.convert("RGB")
    elif im.mode not in ("RGB", "L"):
        im = im.convert("RGB")
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


def png_bytes_im(im: Image.Image) -> bytes:
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


def resolve(available: list[str], mcfg: dict, provider: str) -> str:
    if mcfg.get("model"):
        if mcfg["model"] not in available:
            raise SystemExit(f"[{provider}] configured model {mcfg['model']} not in model list")
        return mcfg["model"]
    for m in mcfg.get("prefer", []):
        if m in available:
            return m
    raise SystemExit(
        f"[{provider}] none of {mcfg.get('prefer')} available; image-ish models: "
        f"{[a for a in available if 'image' in a or 'banana' in a]}"
    )


# ---------------------------------------------------------------- OpenAI
def openai_models(key):
    r = requests.get(f"{OPENAI}/models", headers={"Authorization": f"Bearer {key}"}, timeout=60)
    r.raise_for_status()
    return [m["id"] for m in r.json()["data"]]


def openai_edit(key, model, prompt, images: list[tuple[str, bytes]], mcfg):
    files = [("image[]", (name, data, "image/png")) for name, data in images]
    data = {"model": model, "prompt": prompt, "n": "1", "size": mcfg.get("size", "1024x1024")}
    if mcfg.get("quality"):
        data["quality"] = mcfg["quality"]
    r = requests.post(
        f"{OPENAI}/images/edits",
        headers={"Authorization": f"Bearer {key}"},
        data=data,
        files=files,
        timeout=600,
    )
    if r.status_code >= 400:
        raise RuntimeError(f"OpenAI {r.status_code}: {r.text[:500]}")
    j = r.json()
    img = base64.b64decode(j["data"][0]["b64_json"])
    return img, j.get("usage", {}), None


def openai_cost(usage, price):
    if not usage or not price or any(v is None for v in price.values()):
        return None
    det = usage.get("input_tokens_details", {})
    return round(
        (
            det.get("text_tokens", 0) * price["input_text"]
            + det.get("image_tokens", 0) * price["input_image"]
            + usage.get("output_tokens", 0) * price["output_image"]
        )
        / 1e6,
        5,
    )


# ---------------------------------------------------------------- Gemini
def gemini_models(key):
    out, tok = [], None
    while True:
        r = requests.get(
            f"{GEMINI}/models",
            params={"pageSize": 1000, **({"pageToken": tok} if tok else {})},
            headers={"x-goog-api-key": key},
            timeout=60,
        )
        r.raise_for_status()
        j = r.json()
        out += [
            m["name"].removeprefix("models/")
            for m in j.get("models", [])
            if "generateContent" in m.get("supportedGenerationMethods", [])
        ]
        tok = j.get("nextPageToken")
        if not tok:
            return out


def gemini_edit(key, model, prompt, images, mcfg, seed):
    parts = [{"text": prompt}] + [
        {"inline_data": {"mime_type": "image/png", "data": base64.b64encode(d).decode()}}
        for _, d in images
    ]
    gen = {"responseModalities": ["IMAGE"], "seed": seed}
    if mcfg.get("aspect_ratio"):
        gen["imageConfig"] = {"aspectRatio": mcfg["aspect_ratio"]}
    body = {"contents": [{"role": "user", "parts": parts}], "generationConfig": gen}
    r = requests.post(
        f"{GEMINI}/models/{model}:generateContent",
        headers={"x-goog-api-key": key},
        json=body,
        timeout=600,
    )
    if r.status_code >= 400:
        raise RuntimeError(f"Gemini {r.status_code}: {r.text[:500]}")
    j = r.json()
    for p in j["candidates"][0]["content"]["parts"]:
        blob = p.get("inline_data") or p.get("inlineData")
        if blob:
            return base64.b64decode(blob["data"]), j.get("usageMetadata", {}), seed
    raise RuntimeError(f"Gemini returned no image: {json.dumps(j)[:500]}")


def gemini_cost(usage, price):
    if not usage or not price or any(v is None for v in price.values()):
        return None
    return round(
        (
            usage.get("promptTokenCount", 0) * price["input"]
            + usage.get("candidatesTokenCount", 0) * price["output_image"]
        )
        / 1e6,
        5,
    )


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--config")
    ap.add_argument("--tile", default=None)
    ap.add_argument("--projection", default="dimetric")
    ap.add_argument("--providers", nargs="*", default=["openai", "gemini"])
    ap.add_argument("--samples", type=int)
    ap.add_argument(
        "--prompt",
        choices=["default", "teacher"],
        default="default",
        help="'teacher': technique-only prompt, render only, per-frame water sentence",
    )
    ap.add_argument("--style", help="style preset from config stylize.styles (teacher prompt only)")
    ap.add_argument(
        "--input-scale",
        type=float,
        default=None,
        help="<1: shrink the render and enlarge it again with hard pixels before upload",
    )
    ap.add_argument("--tag", default="", help="label added to output names, e.g. 'light'")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    sc = cfg["stylize"]
    tile = args.tile or cfg["tile"]["name"]
    src = cfg["paths"]["out"] / tile / args.projection
    dst = src / "stylized"
    dst.mkdir(exist_ok=True)
    n = args.samples or sc["samples_per_model"]
    bg = sc.get("input_background")

    images = [("render_color.png", png_bytes(src / "render_color.png", bg))]
    if args.input_scale is None:  # teacher default from config, otherwise none
        args.input_scale = sc.get("teacher_input_scale", 1.0) if args.prompt == "teacher" else 1.0
    if args.input_scale != 1.0:
        im0 = Image.open(io.BytesIO(images[0][1]))
        w0, h0 = im0.size
        small = im0.resize(
            (round(w0 * args.input_scale), round(h0 * args.input_scale)), Image.LANCZOS
        )
        images[0] = ("render_color.png", png_bytes_im(small.resize((w0, h0), Image.NEAREST)))
    if args.prompt == "default":
        images += [
            (f, png_bytes(src / f)) for f in sc.get("extra_inputs", []) if (src / f).exists()
        ]
    tag = f"_{args.tag}" if args.tag else ""
    Image.open(io.BytesIO(images[0][1])).save(dst / f"input{tag}_color.png")
    if args.prompt == "teacher":
        tp = sc["prompts"]
        ids = np.asarray(Image.open(src / "render_mask_ids.png"))
        water_share = float((ids == 3).mean())
        style = args.style or sc.get("default_style", "illustration")
        if style not in sc["styles"]:
            raise SystemExit(f"unknown style {style!r}; available: {list(sc['styles'])}")
        parts = [
            tp["fidelity"],
            sc["styles"][style],
            tp["water_some" if water_share > 0.001 else "water_none"],
            tp["background"],
        ]
        prompt = " ".join(" ".join(p.split()) for p in parts)
    else:
        prompt = " ".join(sc["prompt"].split())
        if sc.get("background_prompt"):
            prompt += " " + " ".join(sc["background_prompt"].split())
    if len(images) > 1:
        prompt += (
            " The first image is the scene to redraw. The following images are guides for the same "
            "view: "
            + ", ".join(f[0].replace("render_", "").replace(".png", "") for f in images[1:])
            + " (line drawing / depth map); use them only to keep the geometry exact."
        )
    log = cfg["paths"]["out"] / "runs.jsonl"

    for prov in args.providers:
        mcfg = sc["models"][prov]
        if not mcfg.get("enabled", True):
            continue
        key = os.environ.get("OPENAI_API_KEY" if prov == "openai" else "GEMINI_API_KEY")
        if not key:
            print(f"[{prov}] no API key in environment – skipped")
            continue
        model = resolve(openai_models(key) if prov == "openai" else gemini_models(key), mcfg, prov)
        print(f"[{prov}] model {model}; {n} samples; {len(images)} input images")
        if args.dry_run:
            continue
        for i in range(n):
            seed = 1000 + i
            t0 = time.time()
            rec = dict(
                ts=datetime.now(timezone.utc).isoformat(),
                tile=tile,
                projection=args.projection,
                provider=prov,
                model=model,
                sample=i,
                tag=args.tag,
                prompt=prompt,
                prompt_profile=args.prompt,
                input_scale=args.input_scale,
                style=(args.style or sc.get("default_style")) if args.prompt == "teacher" else None,
                background=bg,
                inputs=[f for f, _ in images],
            )
            try:
                if prov == "openai":
                    img, usage, used_seed = openai_edit(key, model, prompt, images, mcfg)
                    cost = openai_cost(usage, mcfg.get("price_per_1m_tokens"))
                else:
                    img, usage, used_seed = gemini_edit(key, model, prompt, images, mcfg, seed)
                    cost = gemini_cost(usage, mcfg.get("price_per_1m_tokens"))
                out = dst / f"{prov}{tag}_{i}.png"
                Image.open(io.BytesIO(img)).save(out)
                rec.update(
                    ok=True,
                    output=str(out.relative_to(cfg["paths"]["out"])),
                    seed=used_seed,
                    usage=usage,
                    cost_usd=cost,
                )
            except Exception as e:  # keep going; log the failure
                rec.update(ok=False, error=str(e))
            rec["latency_s"] = round(time.time() - t0, 2)
            print(
                f"  sample {i}: {'ok' if rec.get('ok') else rec.get('error')} ({rec['latency_s']}s, cost {rec.get('cost_usd')})"
            )
            with open(log, "a") as f:
                f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
