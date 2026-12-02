"""Step 4 – send a render to image-editing models and save the stylised outputs.

    python pipeline/stylize.py --tile bahnhof --projection dimetric [--dry-run]
    python pipeline/stylize.py --selection teacher_choice \
        --providers openai openai=gpt-image-2.5-sunburst gemini [--max-usd 5] [--dry-run]

* Inputs: render_color.png (composited on a flat background) plus the extra
  reference images from config.stylize.extra_inputs (edges, depth).
* Providers: OpenAI Images edit endpoint (OPENAI_API_KEY) and Gemini
  generateContent with image output (GEMINI_API_KEY).
* Model IDs are resolved at run time against each provider's model listing
  (first entry of `prefer` that exists, unless `model` is set).
* Every call is appended to out/runs.jsonl: prompt, model, seed, latency,
  token usage and cost (if prices are configured).
* Lattice frames: --selection NAME (out/selections/NAME.json of select_frames.py)
  or --frames AREA:AZ:ID, with the teacher prompt; drawings go to <frame>/teacher/<model>[_tag]_<i>.png.
* Spending cap: every run has a hard dollar limit (--max-usd, default
  stylize.budget.max_usd_per_run); calls are charged their real cost or, without
  prices, est_usd_per_call. The plan (calls, estimate) is printed before anything runs.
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
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import requests
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from common import load_config  # noqa: E402
from model_input import render_to_input  # noqa: E402
from select_frames import frame_dir, frame_key, frame_label, load_selection  # noqa: E402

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


# ---------------------------------------------------------------- budget
def est_call_usd(mcfg: dict, model: str) -> float:
    """Estimated price of one call: `est_usd_per_call` of the provider, either one number
    or a mapping model -> number (key `default` as fallback)."""
    est = mcfg.get("est_usd_per_call")
    if isinstance(est, dict):
        est = est.get(model, est.get("default"))
    if est is None:
        raise SystemExit(f"no est_usd_per_call for {model} in config (needed for the cap)")
    return float(est)


class Budget:
    """Hard dollar cap for one run. Each call is charged its real cost when the provider
    reports enough to compute it, otherwise its estimate; a call is only started when the
    estimate still fits under the cap."""

    def __init__(self, max_usd: float):
        self.max_usd = float(max_usd)
        self.spent = 0.0

    def allows(self, est_usd: float) -> bool:
        return self.spent + est_usd <= self.max_usd + 1e-9

    def charge(self, cost_usd: float | None, est_usd: float) -> float:
        c = est_usd if cost_usd is None else float(cost_usd)
        self.spent += c
        return c


def parse_models(specs: list[str]) -> list[tuple[str, str | None]]:
    """['openai', 'gemini=gemini-3-pro-image'] -> [('openai', None), ('gemini', '...')]."""
    out = []
    for s in specs:
        prov, _, model = s.partition("=")
        if prov not in ("openai", "gemini"):
            raise SystemExit(f"unknown provider {prov!r} in {s!r}")
        out.append((prov, model or None))
    return out


# ---------------------------------------------------------------- inputs
def build_request(src: Path, sc: dict, args) -> tuple[list[tuple[str, bytes]], str]:
    """Input images and prompt for one render directory (tile or lattice frame)."""
    bg = sc.get("input_background")
    if args.prompt == "teacher":  # same input convention as the student (model_input.py)
        rgba = np.asarray(Image.open(src / "render_color.png").convert("RGBA"))
        ids_path = src / "render_mask_ids.png"
        ids = np.asarray(Image.open(ids_path)) if ids_path.exists() else None
        rgb = render_to_input(rgba, ids, sc)
        images = [("render_color.png", png_bytes_im(Image.fromarray(rgb)))]
    else:
        images = [("render_color.png", png_bytes(src / "render_color.png", bg))]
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
    return images, prompt


def frame_sources(cfg: dict, args) -> list[tuple[str, Path, Path]]:
    """(label, render dir, output dir) for --selection / --frames (lattice frames)."""
    out_root = cfg["paths"]["out"]
    frames = []
    if args.selection:
        frames += load_selection(out_root, args.selection)
    for spec in args.frames or []:
        parts = spec.split(":")
        if len(parts) == 2:  # AZ:ID in --area
            if not args.area:
                raise SystemExit(f"--frames {spec}: give AREA:AZ:ID or --area")
            parts = [args.area, *parts]
        frames.append(dict(area=parts[0], az=float(parts[1]), id=parts[2]))
    out = []
    for fr in frames:
        d = frame_dir(out_root, fr, args.projection)
        if not (d / "render_color.png").exists():
            raise SystemExit(f"frame {frame_key(fr)} not rendered ({d})")
        out.append((frame_label(d), d, d / "teacher"))
    return out


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--config")
    ap.add_argument("--tile", default=None)
    ap.add_argument("--area", help="area for --frames given as AZ:ID")
    ap.add_argument("--selection", help="frames from out/selections/NAME.json")
    ap.add_argument("--frames", nargs="*", help="frames as AZ:FRAME_ID, e.g. 36:r-006_c-005")
    ap.add_argument("--projection", default="dimetric")
    ap.add_argument(
        "--providers",
        nargs="*",
        default=["openai", "gemini"],
        help="provider or provider=model (several models per provider allowed)",
    )
    ap.add_argument("--samples", type=int)
    ap.add_argument(
        "--prompt",
        choices=["default", "teacher"],
        default=None,
        help="'teacher': technique-only prompt, render only, per-frame water sentence "
        "(default for lattice frames, otherwise 'default')",
    )
    ap.add_argument("--style", help="style preset from config stylize.styles (teacher prompt only)")
    ap.add_argument(
        "--input-scale",
        type=float,
        default=None,
        help="<1: shrink the render and enlarge it again with hard pixels before upload",
    )
    ap.add_argument("--tag", default="", help="label added to output names, e.g. 'light'")
    ap.add_argument("--max-usd", type=float, help="hard cap for this run (config budget)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    sc = cfg["stylize"]
    lattice = bool(args.selection or args.frames)
    if args.prompt is None:
        args.prompt = "teacher" if lattice else "default"
    if args.input_scale is None:  # teacher default from config, otherwise none
        args.input_scale = sc.get("teacher_input_scale", 1.0) if args.prompt == "teacher" else 1.0
    if lattice:
        sources = frame_sources(cfg, args)
        n = args.samples or 1
    else:
        tile = args.tile or cfg["tile"]["name"]
        src = cfg["paths"]["out"] / tile / args.projection
        sources = [(tile, src, src / "stylized")]
        n = args.samples or sc["samples_per_model"]
    if not sources:
        raise SystemExit("nothing to draw: give --tile, --selection or --frames")
    bg = sc.get("input_background")
    tag = f"_{args.tag}" if args.tag else ""
    log = cfg["paths"]["out"] / "runs.jsonl"
    budget = Budget(args.max_usd if args.max_usd is not None else sc["budget"]["max_usd_per_run"])

    # resolve models once
    jobs, listing = [], {}
    for prov, model in parse_models(args.providers):
        mcfg = sc["models"][prov]
        if not mcfg.get("enabled", True):
            continue
        key = os.environ.get("OPENAI_API_KEY" if prov == "openai" else "GEMINI_API_KEY")
        if not key:
            print(f"[{prov}] no API key in environment - skipped")
            continue
        if prov not in listing:
            listing[prov] = openai_models(key) if prov == "openai" else gemini_models(key)
        model = resolve(listing[prov], {**mcfg, "model": model or mcfg.get("model")}, prov)
        jobs.append((prov, model, key, mcfg, est_call_usd(mcfg, model)))
    calls = len(sources) * len(jobs) * n
    est_total = len(sources) * n * sum(j[4] for j in jobs)
    print(
        f"{len(sources)} input(s) x {len(jobs)} model(s) x {n} sample(s) = {calls} calls, "
        f"estimated ${est_total:.2f} (cap ${budget.max_usd:.2f})"
    )
    for prov, model, _, _, est in jobs:
        print(f"  [{prov}] {model}  ~${est:.3f}/call")
    if args.dry_run:
        return
    if est_total > budget.max_usd:
        print("  estimate exceeds the cap: the run stops when the cap is reached")

    for label, src, dst in sources:
        dst.mkdir(parents=True, exist_ok=True)
        images, prompt = build_request(src, sc, args)
        Image.open(io.BytesIO(images[0][1])).save(dst / f"input{tag}_color.png")
        frame_meta = src / "frame.json"
        sha = (
            json.loads(frame_meta.read_text())["sha256"]["render_color.png"]
            if frame_meta.exists()
            else None
        )
        for prov, model, key, mcfg, est in jobs:
            for i in range(n):
                if not budget.allows(est):
                    print(f"spending cap ${budget.max_usd:.2f} reached (spent ${budget.spent:.2f})")
                    return
                seed = 1000 + i
                t0 = time.time()
                rec = dict(
                    ts=datetime.now(UTC).isoformat(),
                    tile=label,
                    area=src.parent.parent.parent.name if lattice else None,
                    render_sha256=sha,
                    projection=args.projection,
                    provider=prov,
                    model=model,
                    sample=i,
                    tag=args.tag,
                    prompt=prompt,
                    prompt_profile=args.prompt,
                    input_scale=args.input_scale,
                    style=(
                        (args.style or sc.get("default_style"))
                        if args.prompt == "teacher"
                        else None
                    ),
                    background=bg,
                    water_tint=sc.get("water_tint") if args.prompt == "teacher" else None,
                    inputs=[f for f, _ in images],
                )
                cost = None
                try:
                    if prov == "openai":
                        img, usage, used_seed = openai_edit(key, model, prompt, images, mcfg)
                        cost = openai_cost(usage, mcfg.get("price_per_1m_tokens"))
                    else:
                        img, usage, used_seed = gemini_edit(key, model, prompt, images, mcfg, seed)
                        cost = gemini_cost(usage, mcfg.get("price_per_1m_tokens"))
                    name = f"{model}{tag}_{i}.png" if lattice else f"{prov}{tag}_{i}.png"
                    out = dst / name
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
                # a failed call may still be billed: charge the estimate
                rec["charged_usd"] = round(budget.charge(cost, est), 5)
                rec["run_spent_usd"] = round(budget.spent, 5)
                rec["latency_s"] = round(time.time() - t0, 2)
                print(
                    f"  {label} {model} #{i}: {'ok' if rec.get('ok') else rec.get('error')} "
                    f"({rec['latency_s']}s, ${rec['charged_usd']:.3f}, run ${budget.spent:.2f})"
                )
                with open(log, "a") as f:
                    f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
