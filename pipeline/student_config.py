"""Phase 3 – write the ai-toolkit job YAML for the student LoRA (config `student`).

    python pipeline/student_config.py --dataset train_v1 [--name zrhpx_v1] [--steps N]

Writes out/datasets/<dataset>/<name>.yaml with the paths the dataset will have on the
pod (<remote_root>/datasets/<dataset>/…, see docs/runpod.md). The caption is in the
.txt files (export_dataset.py), so text embeddings can be cached. Samples at every save
use the first `sample_frames` held-out controls that have a teacher target, so the
checkpoints can be compared against the teacher (config `sample_frames`; set it to the
number of held-out frames to sample all of them, those without a target come last).

--steps overrides the step count, e.g. --steps 20 --name smoke for a short test run.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).parent))
from common import load_config  # noqa: E402


def sample_stems(manifest: dict, n: int) -> list[str]:
    """First n held-out full examples: those with a teacher drawing first (one per type,
    then the rest), then those without (checked against the render only)."""
    full = [m for m in manifest["examples"] if m["split"] == "holdout" and m["kind"] == "full"]
    rows = [m for m in full if m["drawing"]]
    picked, seen = [], set()
    for m in rows:  # one per place type, then fill up
        if m["type"] not in seen:
            picked.append(m["stem"])
            seen.add(m["type"])
    picked += [m["stem"] for m in rows if m["stem"] not in picked]
    picked += [m["stem"] for m in full if not m["drawing"]]
    return picked[:n]


def job_yaml(st: dict, name: str, ds_root: str, prompt: str, samples: list[str]) -> dict:
    """The ai-toolkit job (structure of its config/examples/train_lora_qwen_image_*)."""
    model = {
        "name_or_path": st["base_model"],
        "arch": st["arch"],
        "quantize": bool(st["quantize"]),
        "qtype": st["qtype"],
        "quantize_te": bool(st.get("quantize_te", st["quantize"])),
        "qtype_te": st["qtype_te"],
        "low_vram": False,
    }
    if st.get("extras"):
        model["extras_name_or_path"] = st["extras"]
    if st.get("model_kwargs"):
        model["model_kwargs"] = dict(st["model_kwargs"])
    if st.get("training_adapter"):
        model["assistant_lora_path"] = st["training_adapter"]
    process = {
        "type": st["process_type"],
        "training_folder": f"{st['remote_root']}/output",
        "device": "cuda:0",
        "network": {"type": "lora", "linear": int(st["rank"]), "linear_alpha": int(st["alpha"])},
        "save": {
            "dtype": "float16",
            "save_every": int(st["save_every"]),
            "max_step_saves_to_keep": int(st["max_saves"]),
        },
        "datasets": [
            {
                "folder_path": f"{ds_root}/train/target",
                "control_path": f"{ds_root}/train/control",
                "caption_ext": "txt",
                "caption_dropout_rate": float(st["caption_dropout"]),
                "resolution": list(st["resolution"]),
            }
        ],
        "train": {
            "batch_size": int(st["batch_size"]),
            "cache_text_embeddings": True,
            "steps": int(st["steps"]),
            "gradient_accumulation": 1,
            "timestep_type": "weighted",
            "train_unet": True,
            "train_text_encoder": False,
            "gradient_checkpointing": True,
            "noise_scheduler": "flowmatch",
            "optimizer": "adamw8bit",
            "lr": float(st["lr"]),
            "dtype": "bf16",
        },
        "model": model,
        "sample": {
            "sampler": "flowmatch",
            "sample_every": int(st["sample_every"]),
            "width": 1024,
            "height": 1024,
            "samples": [
                {"prompt": prompt, "ctrl_img": f"{ds_root}/holdout/control/{s}.png"}
                for s in samples
            ],
            "neg": "",
            "seed": int(st["seed"]),
            "walk_seed": False,
            "guidance_scale": float(st["guidance"]),
            "sample_steps": int(st["sample_steps"]),
        },
    }
    return {
        "job": "extension",
        "config": {"name": name, "process": [process]},
        "meta": {"name": "[name]", "version": "1.0"},
    }


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--name", default=None, help="LoRA / job name (default zrhpx_<dataset>)")
    ap.add_argument("--steps", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config()
    st = dict(cfg["student"])
    if args.steps:
        st["steps"] = args.steps
        st["save_every"] = min(int(st["save_every"]), args.steps)
        st["sample_every"] = min(int(st["sample_every"]), args.steps)
    name = args.name or f"zrhpx_{args.dataset}"
    local = cfg["paths"]["out"] / "datasets" / args.dataset
    manifest = json.loads((local / "manifest.json").read_text(encoding="utf-8"))
    samples = sample_stems(manifest, int(st["sample_frames"]))
    ds_root = f"{st['remote_root']}/datasets/{args.dataset}"
    job = job_yaml(st, name, ds_root, manifest["prompt"], samples)
    out = local / f"{name}.yaml"
    out.write_text(yaml.safe_dump(job, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print(f"-> {out} ({st['steps']} steps, samples: {', '.join(samples)})")


if __name__ == "__main__":
    main()
