from student_config import job_yaml, sample_stems

ST = {
    "base_model": "Qwen/Qwen-Image-2.1-Turbo",
    "arch": "qwen_image_2",
    "training_adapter": "ostris/adapter",
    "extras": "Qwen/Qwen-Image-2.1-Turbo",
    "model_kwargs": {"turbo": True},
    "process_type": "diffusion_trainer",
    "quantize": True,
    "qtype": "qfloat8",
    "qtype_te": "qfloat8",
    "rank": 32,
    "alpha": 32,
    "lr": 1e-4,
    "steps": 3000,
    "batch_size": 1,
    "save_every": 500,
    "max_saves": 8,
    "resolution": [1024],
    "caption_dropout": 0.0,
    "sample_every": 500,
    "sample_steps": 8,
    "guidance": 1.0,
    "seed": 42,
    "remote_root": "/workspace",
}


def test_sample_stems_one_per_type_first_then_without_target():
    ex = [
        {"stem": "a1", "split": "holdout", "kind": "full", "drawing": "x", "type": "a"},
        {"stem": "a2", "split": "holdout", "kind": "full", "drawing": "x", "type": "a"},
        {"stem": "b1", "split": "holdout", "kind": "full", "drawing": None, "type": "b"},
        {"stem": "c1", "split": "holdout", "kind": "full", "drawing": "x", "type": "c"},
        {"stem": "t1", "split": "train", "kind": "full", "drawing": "x", "type": "d"},
    ]
    assert sample_stems({"examples": ex}, 3) == ["a1", "c1", "a2"]
    assert sample_stems({"examples": ex}, 10) == ["a1", "c1", "a2", "b1"]


def test_job_yaml_paths_and_adapter():
    job = job_yaml(ST, "zrhpx_v1", "/workspace/datasets/v1", "Fill in", ["s1"])
    p = job["config"]["process"][0]
    assert p["datasets"][0]["folder_path"] == "/workspace/datasets/v1/train/target"
    assert p["datasets"][0]["control_path"] == "/workspace/datasets/v1/train/control"
    assert p["model"]["assistant_lora_path"] == "ostris/adapter"
    assert p["model"]["arch"] == "qwen_image_2"
    assert p["model"]["extras_name_or_path"] == "Qwen/Qwen-Image-2.1-Turbo"
    assert p["model"]["model_kwargs"] == {"turbo": True}
    assert p["sample"]["samples"] == [
        {"prompt": "Fill in", "ctrl_img": "/workspace/datasets/v1/holdout/control/s1.png"}
    ]
    assert p["network"] == {"type": "lora", "linear": 32, "linear_alpha": 32}
