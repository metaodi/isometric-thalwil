"""Phase 3 – joint sampler: the student draws one area and direction as one latent canvas.

    python pipeline/draw.py plan --area wollishofen --azimuth 36 [--name RUN]   (locally)
    python pipeline/draw.py draw --run DIR --lora FILE [--max-blocks N] [--blocks ID ...]
    python pipeline/draw.py decode --run DIR                                   (on the GPU)

plan (no GPU): checks every frame of the direction against the SHA-256 in its frame.json
(refuses on a missing or changed frame), stitches the render and class ids, turns them
into the model input exactly like the training controls (model_input.render_to_input),
pads them by `pad_px` and writes out/<area>/dimetric_az<AAA>/draw/<run>/ with
control.png, run.json (geometry, blocks, settings, checksums) and an estimate.
Only this directory and the LoRA go to the pod.

draw (GPU, ai-toolkit's Qwen-Image-2.1 code, see runpod/draw.sh): the canvas is cut into
blocks of `block_px`, drawn in 4 parity waves (blocks of one wave never touch, so every
block of wave k sees finished neighbours from waves < k only). A block is drawn with a
context margin of `margin_px`. In that region, every one of the 8 Turbo steps:

* RePaint: finished pixels are pinned, i.e. replaced by their clean latent re-noised to
  the current level; the `strip_px` next to the block are only partly pinned (ramp), so
  the block blends into its neighbours instead of meeting them at a hard line;
* MultiDiffusion: 1024 px windows at 768 px stride (on odd steps the grid is shifted by
  384 px), each with its own control crop (red frame around the window, the training
  convention), velocities averaged with a tent weight;
* Euler step on the region.

The block's core and the blended strip are written into the latent canvas (canvas.npy,
float16); a checkpoint after every step lets a block resume. state.json lists the
finished blocks and the LoRA's SHA-256 (one canvas, one LoRA).

decode: the latent canvas is decoded in overlapping tiles (centre crops only, so the
VAE's dark rim at tile edges is cut away; the canvas padding takes the rim at the
canvas edge) -> drawing.png (canvas) and mosaic.png (cropped to the stitch mosaic
window, so it lines up with mosaic/colour.png).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

LATENT = 16  # pixels per latent cell (Qwen-Image 2.1 VAE)


# --------------------------------------------------------------------------- geometry
# All block / window geometry below is in latent cells unless the name says _px.
def axis_positions(n: int, win: int, stride: int, offset: int = 0) -> list[int]:
    """Window starts along an axis of length n: a grid of `stride` shifted by `offset`,
    clamped into [0, n - win], so the windows cover the whole axis."""
    if n < win:
        raise ValueError(f"axis of {n} is shorter than a window of {win}")
    first = offset % stride - stride if offset % stride else 0
    pos = {min(max(p, 0), n - win) for p in range(first, n, stride)}
    pos.add(n - win)
    return sorted(pos)


def window_grid(h: int, w: int, win: int, stride: int, offset: int = 0) -> list[tuple]:
    """(y, x) starts of the windows covering an h x w region."""
    return [
        (y, x)
        for y in axis_positions(h, win, stride, offset)
        for x in axis_positions(w, win, stride, offset)
    ]


def tent(n: int, floor: float = 1e-3) -> np.ndarray:
    """2D tent weight of an n x n window: 1 in the centre, falling to `floor` at the
    edge (never 0, so a pixel covered by one window only keeps its value)."""
    i = np.arange(n) + 0.5
    t = np.maximum(1 - np.abs(i - n / 2) / (n / 2), floor)
    return np.outer(t, t).astype(np.float32)


def block_grid(h: int, w: int, block: int) -> list[dict]:
    """Blocks of an h x w canvas with their core box (y0, x0, y1, x1) and parity wave
    (0: even row, even col; 1: even, odd; 2: odd, even; 3: odd, odd)."""
    out = []
    for by in range(-(-h // block)):
        for bx in range(-(-w // block)):
            core = (by * block, bx * block, min((by + 1) * block, h), min((bx + 1) * block, w))
            out.append(
                dict(id=f"b{by:02d}_{bx:02d}", by=by, bx=bx, core=core, wave=2 * (by % 2) + bx % 2)
            )
    out.sort(key=lambda b: (b["wave"], b["by"], b["bx"]))
    return out


def block_region(core: tuple, margin: int, h: int, w: int, win: int) -> tuple:
    """Core plus margin, clipped to the canvas and at least one window in size."""
    y0, x0, y1, x1 = core
    y0, x0, y1, x1 = (
        max(y0 - margin, 0),
        max(x0 - margin, 0),
        min(y1 + margin, h),
        min(x1 + margin, w),
    )
    if y1 - y0 < win:
        y0, y1 = (y0, min(y0 + win, h)) if y0 == 0 else (max(y1 - win, 0), y1)
    if x1 - x0 < win:
        x0, x1 = (x0, min(x0 + win, w)) if x0 == 0 else (max(x1 - win, 0), x1)
    return y0, x0, y1, x1


def neighbours(b: dict, blocks: list[dict]) -> list[dict]:
    """The (up to 8) blocks touching b."""
    return [
        o
        for o in blocks
        if o is not b and abs(o["by"] - b["by"]) <= 1 and abs(o["bx"] - b["bx"]) <= 1
    ]


def finished_mask(region: tuple, done: list[dict]) -> np.ndarray:
    """Region-sized mask of the cells that belong to finished blocks."""
    y0, x0, y1, x1 = region
    m = np.zeros((y1 - y0, x1 - x0), bool)
    for b in done:
        cy0, cx0, cy1, cx1 = b["core"]
        ya, yb, xa, xb = max(cy0, y0), min(cy1, y1), max(cx0, x0), min(cx1, x1)
        if ya < yb and xa < xb:
            m[ya - y0 : yb - y0, xa - x0 : xb - x0] = True
    return m


def pin_weights(finished: np.ndarray, strip: int) -> np.ndarray:
    """RePaint weight per cell: 0 where the block is free to draw (its core and
    unfinished context), rising over `strip` cells into finished blocks to 1 (pinned).
    Chessboard distance to the nearest free cell, by repeated 3x3 dilation."""
    free = ~finished
    w = np.ones(finished.shape, np.float32)
    w[free] = 0
    reach = free.copy()
    for d in range(1, strip):
        grown = reach.copy()
        grown[1:] |= reach[:-1]
        grown[:-1] |= reach[1:]
        grown[:, 1:] |= reach[:, :-1]
        grown[:, :-1] |= reach[:, 1:]
        g2 = grown.copy()
        g2[1:, 1:] |= reach[:-1, :-1]
        g2[1:, :-1] |= reach[:-1, 1:]
        g2[:-1, 1:] |= reach[1:, :-1]
        g2[:-1, :-1] |= reach[1:, 1:]
        new = g2 & ~reach
        w[new] = d / strip
        reach = g2
    return w


def canvas_box(window_px: list[int], pad: int) -> list[int]:
    """Canvas (x0, y0, x1, y1) in lattice pixels: the mosaic window plus `pad`, grown
    to whole latent cells."""
    x0, y0, x1, y1 = window_px[0] - pad, window_px[1] - pad, window_px[2] + pad, window_px[3] + pad
    x1 = x0 + -(-(x1 - x0) // LATENT) * LATENT
    y1 = y0 + -(-(y1 - y0) // LATENT) * LATENT
    return [x0, y0, x1, y1]


def settings_cells(dc: dict) -> dict:
    """config `draw` pixel sizes -> latent cells (each must be a multiple of 16)."""
    out = {}
    for k in ("window_px", "stride_px", "shift_px", "block_px", "margin_px", "strip_px"):
        if dc[k] % LATENT:
            raise SystemExit(f"draw.{k} = {dc[k]} is not a multiple of {LATENT}")
        out[k[:-3]] = dc[k] // LATENT
    return out


def estimate(blocks: list[dict], h: int, w: int, s: dict, steps: int, dc: dict) -> dict:
    """Model calls and GPU time of the whole canvas."""
    calls = prompts = 0
    for b in blocks:
        y0, x0, y1, x1 = block_region(b["core"], s["margin"], h, w, s["window"])
        grids = [
            window_grid(y1 - y0, x1 - x0, s["window"], s["stride"], o) for o in (0, s["shift"])
        ]
        prompts += len(set(grids[0]) | set(grids[1]))
        calls += sum(len(grids[k % 2]) for k in range(steps))
    sec = calls * dc["sec_per_window"] + prompts * dc["sec_per_prompt"]
    return dict(
        window_calls=calls,
        prompt_encodings=prompts,
        gpu_hours=round(sec / 3600, 2),
        usd=round(sec / 3600 * dc["gpu_usd_per_h"], 1),
    )


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json_atomic(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    os.replace(tmp, path)


# --------------------------------------------------------------------------- plan
def plan(args) -> None:
    sys.path.insert(0, str(Path(__file__).parent))
    from common import load_config
    from model_input import render_to_input
    from stitch import stitch

    cfg = load_config(args.config)
    dc, sc, ds, st = cfg["draw"], cfg["stylize"], cfg["dataset"], cfg["student"]
    s = settings_cells(dc)
    base = cfg["paths"]["out"] / args.area / f"dimetric_az{args.azimuth:03.0f}"
    lat_path = base / "lattice.json"
    lat = json.loads(lat_path.read_text())
    fdir = base / "frames"
    bad = []
    for f in lat["frames"]:
        fj_path = fdir / f["id"] / "frame.json"
        if not fj_path.exists():
            bad.append(f"{f['id']}: not rendered")
            continue
        sums = json.loads(fj_path.read_text())["sha256"]
        for name in ("render_color.png", "render_mask_ids.png"):
            p = fdir / f["id"] / name
            if not p.exists():
                bad.append(f"{f['id']}: {name} missing")
            elif sha256(p) != sums.get(name):
                bad.append(f"{f['id']}: {name} checksum differs from frame.json")
    if bad:
        raise SystemExit("refusing to plan, frames are missing or changed:\n  " + "\n  ".join(bad))
    frames = lat["frames"]
    fp, stp = lat["frame_px"], lat["stride_px"]
    rgba, win = stitch(frames, fdir, fp, stp, "render_color.png")
    ids, _ = stitch(frames, fdir, fp, stp, "render_mask_ids.png")
    if ids.ndim == 3:
        ids = ids[..., 0]
    box = canvas_box(win, dc["pad_px"])
    ch, cw = box[3] - box[1], box[2] - box[0]
    oy, ox = win[1] - box[1], win[0] - box[0]
    full = np.zeros((ch, cw, 4), np.uint8)
    full[oy : oy + rgba.shape[0], ox : ox + rgba.shape[1]] = rgba
    fids = np.zeros((ch, cw), ids.dtype)
    fids[oy : oy + ids.shape[0], ox : ox + ids.shape[1]] = ids
    control = render_to_input(full, fids, sc)

    out = base / "draw" / args.name
    out.mkdir(parents=True, exist_ok=True)
    Image.fromarray(control).save(out / "control.png")
    prev = Image.fromarray(control)
    prev.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
    prev.save(out / "control_preview.jpg", quality=85)
    h, w = ch // LATENT, cw // LATENT
    blocks = block_grid(h, w, s["block"])
    steps = 8  # Qwen-Image-2.1-Turbo's fixed schedule
    est = estimate(blocks, h, w, s, steps, dc)
    run = dict(
        area=args.area,
        azimuth_deg=lat["azimuth_deg"],
        lattice_sha256=sha256(lat_path),
        frames=len(frames),
        mosaic_window_px=win,
        canvas_box_px=box,
        canvas_px=[cw, ch],
        canvas_cells=[w, h],
        control_sha256=sha256(out / "control.png"),
        draw=dc,
        cells=s,
        prompt=" ".join(ds["prompt"].split()),
        red_frame=dict(px=int(ds["frame_px"]), colour=list(ds["frame_colour"])),
        model=dict(
            base_model=st["base_model"],
            extras=st["extras"],
            arch=st["arch"],
            model_kwargs=st.get("model_kwargs") or {},
            quantize_te=st["quantize_te"],
            qtype_te=st["qtype_te"],
            lora_scale=st["alpha"] / st["rank"],
        ),
        blocks=blocks,
        estimate=est,
    )
    write_json_atomic(out / "run.json", run)
    waves = [sum(b["wave"] == k for b in blocks) for k in range(4)]
    print(f"canvas {cw} x {ch} px ({w} x {h} cells), {len(blocks)} blocks, per wave {waves}")
    print(
        f"estimate: {est['window_calls']} window calls, {est['prompt_encodings']} prompt "
        f"encodings, ~{est['gpu_hours']} GPU-h, ~${est['usd']}"
    )
    print(f"-> {out}")


# --------------------------------------------------------------------------- GPU side
class Student:
    """Qwen-Image-2.1-Turbo + the student LoRA (merged), through ai-toolkit's model code
    (the same code that trained and sampled the LoRA)."""

    def __init__(self, run: dict, lora: Path, aitk: Path, device: str = "cuda:0"):
        import torch

        sys.path.insert(0, str(aitk))
        from extensions_built_in.diffusion_models.qwen_image_2.qwen_image_2 import (
            QwenImage2Model,
        )
        from extensions_built_in.diffusion_models.qwen_image_2.src import pipeline as qp
        from toolkit.config_modules import ModelConfig

        self.torch, self.qp = torch, qp
        mc = run["model"]
        cfg = ModelConfig(
            name_or_path=mc["base_model"],
            extras_name_or_path=mc["extras"],
            arch=mc["arch"],
            model_kwargs=mc["model_kwargs"],
            quantize=False,
            quantize_te=mc["quantize_te"],
            qtype_te=mc["qtype_te"],
        )
        self.m = QwenImage2Model(device, cfg, dtype="bf16")
        self.m.load_model()
        if not self.m.is_turbo:
            raise SystemExit("draw.py expects the Turbo model (model_kwargs.turbo)")
        self.merge_lora(lora, mc["lora_scale"])
        self.sigmas = list(qp.TURBO_SAMPLE_SIGMAS) + [0.0]
        self.prompt = run["prompt"]
        self.frame = run["red_frame"]

    def merge_lora(self, path: Path, scale: float) -> None:
        from safetensors.torch import load_file

        sd = load_file(str(path))
        tr = self.m.transformer
        n = 0
        for k, a in sd.items():
            if not k.endswith(".lora_A.weight"):
                continue
            name = k[: -len(".lora_A.weight")].removeprefix("diffusion_model.")
            b = sd[k.replace("lora_A", "lora_B")]
            mod = tr.get_submodule(name)
            wt = mod.weight
            delta = (b.float() @ a.float()) * scale
            if tuple(delta.shape) != tuple(wt.shape):
                raise SystemExit(f"LoRA {name}: {tuple(delta.shape)} != weight {tuple(wt.shape)}")
            wt.data += delta.to(wt.device, wt.dtype)
            n += 1
        if not n:
            raise SystemExit(f"no LoRA weights in {path}")
        print(f"merged {n} LoRA layers from {path.name} (scale {scale})", flush=True)

    def condition(self, crop: np.ndarray):
        """Prompt embeddings (with the control image's vision tokens) and condition
        latents of one window's control crop (RGB uint8, red frame already drawn)."""
        torch, m = self.torch, self.m
        t = torch.from_numpy(crop.astype(np.float32) / 255).permute(2, 0, 1).unsqueeze(0)
        size = (crop.shape[1], crop.shape[0])
        pe = m.get_prompt_embeds(self.prompt, control_images=[t], target_size=size)
        samples = m._prepare_control_images(
            m._normalize_control_images([t], 1), target_pixels=m._target_pixels(size)
        )
        cl, shapes = m.encode_condition_images(samples)
        return m.pad_prompt_embeds(pe), cl, shapes

    def velocity(self, x, sigma: float, conds: list):
        """Velocity of a batch of window latents (B, C, h, w) at noise level sigma."""
        torch = self.torch
        emb = torch.cat([c[0][0] for c in conds])
        mask = torch.cat([c[0][1] for c in conds])
        slots = torch.cat([c[0][2] for c in conds])
        cl = torch.cat([c[1] for c in conds])
        t = torch.full((x.shape[0],), sigma, device=x.device, dtype=x.dtype)
        return self.qp.run_transformer(
            self.m.transformer,
            x,
            t,
            emb,
            mask,
            slots,
            condition_latents=cl,
            condition_shapes=conds[0][2],
        )

    def decode(self, lat: np.ndarray) -> np.ndarray:
        """(C, h, w) latent -> RGB uint8 (h*16, w*16, 3)."""
        torch, m = self.torch, self.m
        z = torch.from_numpy(lat.astype(np.float32)).unsqueeze(0).to(m.device_torch, m.torch_dtype)
        with torch.no_grad():
            img = m.decode_latents(z)[0, :3].float().clamp(-1, 1)
        return ((img.permute(1, 2, 0).cpu().numpy() / 2 + 0.5) * 255).round().astype(np.uint8)


def red_box(crop: np.ndarray, px: int, colour) -> np.ndarray:
    """Red frame along the border of a window crop (export_dataset.red_frame, whole box)."""
    out = crop.copy()
    c = np.asarray(colour, out.dtype)
    out[:px], out[-px:], out[:, :px], out[:, -px:] = c, c, c, c
    return out


def region_noise(seed: int, region: tuple, block: int, channels: int) -> np.ndarray:
    """Noise of a region, generated per block cell from the seed: the same canvas cell
    gets the same noise in every block's region."""
    y0, x0, y1, x1 = region
    out = np.empty((channels, y1 - y0, x1 - x0), np.float32)
    for by in range(y0 // block, -(-y1 // block)):
        for bx in range(x0 // block, -(-x1 // block)):
            rng = np.random.default_rng([seed, by, bx])
            cell = rng.standard_normal((channels, block, block), dtype=np.float32)
            ya, yb = max(by * block, y0), min((by + 1) * block, y1)
            xa, xb = max(bx * block, x0), min((bx + 1) * block, x1)
            out[:, ya - y0 : yb - y0, xa - x0 : xb - x0] = cell[
                :, ya - by * block : yb - by * block, xa - bx * block : xb - bx * block
            ]
    return out


def draw_block(stu: Student, run: dict, rdir: Path, canvas, control, b: dict, done: list[dict]):
    torch = stu.torch
    s = run["cells"]
    w_cells, h_cells = run["canvas_cells"]
    region = block_region(b["core"], s["margin"], h_cells, w_cells, s["window"])
    y0, x0, y1, x1 = region
    bdir = rdir / "blocks" / b["id"]
    bdir.mkdir(parents=True, exist_ok=True)
    start = bdir / "start.npz"
    if start.exists():  # resume: the same pinned latent and weights as the first try
        z = np.load(start)
        z0, pin = z["z0"].astype(np.float32), z["pin"]
    else:
        z0 = np.asarray(canvas[:, y0:y1, x0:x1], np.float32)
        pin = pin_weights(finished_mask(region, done), s["strip"])
        np.savez(bdir / "start.tmp.npz", z0=z0.astype(np.float16), pin=pin)
        os.replace(bdir / "start.tmp.npz", start)
    c = canvas.shape[0]
    noise = region_noise(run["draw"]["seed"], region, s["block"], c)
    dev, dt = stu.m.device_torch, stu.m.torch_dtype
    tz0, tn = torch.from_numpy(z0).to(dev), torch.from_numpy(noise).to(dev)
    tpin = torch.from_numpy(pin).to(dev)
    tw = torch.from_numpy(tent(s["window"])).to(dev)
    sig = stu.sigmas
    step_file = bdir / "step.pt"
    k0, x = 0, tn.clone()
    if step_file.exists():
        st = torch.load(step_file, map_location=dev)
        k0, x = st["k"], st["x"].float()
    grids = [window_grid(y1 - y0, x1 - x0, s["window"], s["stride"], o) for o in (0, s["shift"])]
    conds: dict[tuple, tuple] = {}
    win, fr, bs = s["window"], run["red_frame"], run["draw"]["batch"]
    t0 = time.time()
    for k in range(k0, len(sig) - 1):
        sk, sn = sig[k], sig[k + 1]
        x = tpin * ((1 - sk) * tz0 + sk * tn) + (1 - tpin) * x  # RePaint pinning
        acc = torch.zeros_like(x)
        wsum = torch.zeros(x.shape[1:], device=dev)
        grid = grids[k % 2]
        for i in range(0, len(grid), bs):
            batch = grid[i : i + bs]
            for p in batch:
                if p not in conds:
                    py, px = (y0 + p[0]) * LATENT, (x0 + p[1]) * LATENT
                    crop = control[py : py + win * LATENT, px : px + win * LATENT]
                    conds[p] = stu.condition(red_box(crop, fr["px"], fr["colour"]))
            xs = torch.stack([x[:, py : py + win, px : px + win] for py, px in batch]).to(dt)
            with torch.no_grad():
                v = stu.velocity(xs, sk, [conds[p] for p in batch]).float()
            for (py, px), vi in zip(batch, v):
                acc[:, py : py + win, px : px + win] += vi * tw
                wsum[py : py + win, px : px + win] += tw
        x = x + (sn - sk) * (acc / wsum)
        torch.save(dict(k=k + 1, x=x.half()), bdir / "step.tmp.pt")
        os.replace(bdir / "step.tmp.pt", step_file)
        print(
            f"  {b['id']} step {k + 1}/{len(sig) - 1}: {len(grid)} windows, "
            f"{time.time() - t0:.0f} s",
            flush=True,
        )
    # write the core and the blended strip; unfinished context is drawn again later
    final = (tpin * tz0 + (1 - tpin) * x).cpu().numpy()
    write = finished_mask(region, done + [b]) & (pin < 1)
    sub = np.asarray(canvas[:, y0:y1, x0:x1])
    sub[:, write] = final[:, write].astype(np.float16)
    canvas[:, y0:y1, x0:x1] = sub
    canvas.flush()


def load_run(rdir: Path) -> dict:
    run = json.loads((rdir / "run.json").read_text())
    if sha256(rdir / "control.png") != run["control_sha256"]:
        raise SystemExit("control.png does not match run.json – re-run plan, don't draw")
    return run


def draw(args) -> None:
    rdir = Path(args.run)
    run = load_run(rdir)
    lora_sha = sha256(Path(args.lora))
    state_path = rdir / "state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else dict(done=[])
    if state.get("lora_sha256", lora_sha) != lora_sha:
        raise SystemExit("this canvas was started with another LoRA – use a new run name")
    state["lora_sha256"], state["lora"] = lora_sha, Path(args.lora).name
    blocks = run["blocks"]
    done = [b for b in blocks if b["id"] in state["done"]]
    todo = [b for b in blocks if b["id"] not in state["done"]]
    if args.blocks:
        todo = [b for b in todo if b["id"] in args.blocks]
    for b in todo:  # a block needs its finished neighbours from earlier waves
        early = [o for o in neighbours(b, blocks) if o["wave"] < b["wave"]]
        if args.blocks and any(o["id"] not in state["done"] for o in early):
            raise SystemExit(f"{b['id']}: neighbours of earlier waves are not drawn yet")
    if args.max_blocks:
        todo = todo[: args.max_blocks]
    if not todo:
        print("nothing to draw")
        return
    w, h = run["canvas_cells"]
    control = np.asarray(Image.open(rdir / "control.png").convert("RGB"))
    stu = Student(run, Path(args.lora), Path(args.aitk))
    c = stu.m.transformer.config.in_channels
    cpath = rdir / "canvas.npy"
    if cpath.exists():
        canvas = np.load(cpath, mmap_mode="r+")
    else:
        canvas = np.lib.format.open_memmap(cpath, "w+", np.float16, (c, h, w))
    for n, b in enumerate(todo, 1):
        t0 = time.time()
        print(f"=== block {n}/{len(todo)} {b['id']} (wave {b['wave']})", flush=True)
        draw_block(stu, run, rdir, canvas, control, b, done)
        done.append(b)
        state["done"].append(b["id"])
        state.setdefault("seconds", {})[b["id"]] = round(time.time() - t0, 1)
        write_json_atomic(state_path, state)
    left = len(blocks) - len(state["done"])
    print(f"{len(state['done'])} of {len(blocks)} blocks drawn, {left} left", flush=True)
    if not left and not args.no_decode:
        decode_canvas(stu, run, rdir, canvas)


def decode_canvas(stu: Student, run: dict, rdir: Path, canvas) -> None:
    c, h, w = canvas.shape
    tile = run["draw"]["decode_tile_px"] // LATENT
    ov = run["draw"]["decode_overlap_px"] // LATENT
    img = np.zeros((h * LATENT, w * LATENT, 3), np.uint8)
    for ty in range(0, h, tile):
        for tx in range(0, w, tile):
            ya, yb = max(ty - ov, 0), min(ty + tile + ov, h)
            xa, xb = max(tx - ov, 0), min(tx + tile + ov, w)
            rgb = stu.decode(np.asarray(canvas[:, ya:yb, xa:xb]))
            iy0, ix0 = (ty - ya) * LATENT, (tx - xa) * LATENT
            iy1, ix1 = (
                iy0 + (min(ty + tile, h) - ty) * LATENT,
                ix0 + (min(tx + tile, w) - tx) * LATENT,
            )
            img[
                ty * LATENT : min(ty + tile, h) * LATENT, tx * LATENT : min(tx + tile, w) * LATENT
            ] = rgb[iy0:iy1, ix0:ix1]
            print(f"  decoded tile {ty},{tx}", flush=True)
    Image.fromarray(img).save(rdir / "drawing.png")
    box, win = run["canvas_box_px"], run["mosaic_window_px"]
    oy, ox = win[1] - box[1], win[0] - box[0]
    mosaic = img[oy : oy + win[3] - win[1], ox : ox + win[2] - win[0]]
    Image.fromarray(mosaic).save(rdir / "mosaic.png")
    prev = Image.fromarray(mosaic)
    prev.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
    prev.save(rdir / "preview.jpg", quality=88)
    print(f"-> {rdir / 'mosaic.png'}", flush=True)


def decode(args) -> None:
    rdir = Path(args.run)
    run = load_run(rdir)
    state = json.loads((rdir / "state.json").read_text())
    stu = Student(run, Path(args.lora), Path(args.aitk))
    if sha256(Path(args.lora)) != state["lora_sha256"]:
        raise SystemExit("not the LoRA this canvas was drawn with")
    left = len(run["blocks"]) - len(state["done"])
    if left:
        print(f"WARNING: {left} blocks not drawn yet, decoding anyway (preview)")
    decode_canvas(stu, run, rdir, np.load(rdir / "canvas.npy", mmap_mode="r"))


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan", help="locally: checked control canvas, blocks, estimate")
    p.add_argument("--config")
    p.add_argument("--area", required=True)
    p.add_argument("--azimuth", type=float, required=True)
    p.add_argument("--name", default="v1", help="run name (draw/<name>/)")
    for name in ("draw", "decode"):
        q = sub.add_parser(name)
        q.add_argument("--run", required=True, help="run directory written by plan")
        q.add_argument("--lora", required=True)
        q.add_argument("--aitk", default=os.environ.get("AITK_DIR", "/root/ai-toolkit"))
        if name == "draw":
            q.add_argument("--blocks", nargs="*", help="only these block ids")
            q.add_argument("--max-blocks", type=int)
            q.add_argument("--no-decode", action="store_true")
    args = ap.parse_args()
    {"plan": plan, "draw": draw, "decode": decode}[args.cmd](args)


if __name__ == "__main__":
    main()
