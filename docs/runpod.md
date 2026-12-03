# Training the student LoRA on RunPod

Runbook for Phase 3 "Training setup" (ROADMAP). The training set comes from
`pipeline/export_dataset.py`; the ai-toolkit job from `pipeline/student_config.py`
(settings in `config.yaml` → `student`). Same base model, adapter and convention as Tiny
London (see `docs/teacher-student.md`).

What it costs: an H100 80 GB is about $2–3 per hour on RunPod. Setup and model download
take ~20–30 min, the 20-step smoke run a few minutes, 3,000 steps roughly 1.5–2 h (Tiny
London: 8,000 steps in 3 h 50 min). Plan for ~$10–15 in total. Use prepaid credit only.

## 0. Once: account and SSH key (you)

- Load prepaid credit (Billing). No auto top-up.
- Settings → SSH Public Keys: add your public key (`~/.ssh/id_ed25519.pub`; create one
  with `ssh-keygen -t ed25519` if needed).

## 1. Locally: build dataset, job files and upload archive

```powershell
python pipeline/export_dataset.py --selection train_v1
python pipeline/student_config.py --dataset train_v1
python pipeline/student_config.py --dataset train_v1 --steps 20 --name smoke
tar -cf data/work/upload_train_v1.tar -C out datasets/train_v1 -C .. runpod
```

The archive (~1.3 GB) holds `datasets/train_v1/` (controls, targets, captions,
`manifest.json`, the two job YAMLs) and the `runpod/` scripts.

## 2. Start a pod (you)

- Pods → Deploy → GPU **H100 80GB** (PCIe or SXM), On-Demand (not Spot: a spot pod
  can be stopped mid-training).
- Template: **RunPod PyTorch** (any recent CUDA 12/13 image). The official ai-toolkit
  template (id `0fqzfjy6f3`, linked in the ai-toolkit README) also works; then set
  `AITK_DIR` to its install path in steps 4–5.
- Container disk 50 GB, **volume 150 GB** mounted at `/workspace` (the base model,
  text encoder and adapter are downloaded there).
- Enable SSH / "Expose TCP port 22". After the start, Connect → "SSH over exposed TCP"
  shows `ssh root@<IP> -p <PORT> -i ~/.ssh/id_ed25519`.

## 3. Upload

```powershell
scp -P <PORT> data/work/upload_train_v1.tar root@<IP>:/workspace/
ssh -p <PORT> root@<IP> "cd /workspace && tar -xf upload_train_v1.tar && rm upload_train_v1.tar"
```

## 4. Setup on the pod

```bash
bash /workspace/runpod/setup.sh
```

Installs ai-toolkit (versions from its README) into `/workspace/ai-toolkit`, records the
commit in `/workspace/aitk_commit.txt`, and stops with `MISSING: …` if this ai-toolkit
does not know the arch `qwen_image_2`, `assistant_lora_path` or `control_path`. In that
case don't train: check the ai-toolkit config examples for the current key names and
adjust `config.yaml` → `student`.

If the base model is gated on Hugging Face, `export HF_TOKEN=…` first (your own token,
typed on the pod; never put it into the repo).

## 5. Smoke run, then the real run

```bash
bash /workspace/runpod/train.sh /workspace/datasets/train_v1/smoke.yaml
tail -f /workspace/logs/smoke.log
```

The smoke run downloads the model, caches the text embedding, trains 20 steps and
samples the 4 held-out frames. Check its samples in `/workspace/output/smoke/samples/`
(the red frame must be gone, the scene in place). Then:

```bash
bash /workspace/runpod/train.sh /workspace/datasets/train_v1/zrhpx_train_v1.yaml
```

`train.sh` refuses to start if controls, targets and captions don't match in number.

## 6. Download and stop

```powershell
scp -P <PORT> -r root@<IP>:/workspace/output/zrhpx_train_v1 data/work/student/
scp -P <PORT> root@<IP>:/workspace/aitk_commit.txt data/work/student/zrhpx_train_v1/
```

Checkpoints (every 500 steps) and samples land in `data/work/student/zrhpx_train_v1/`
(git-ignored). Then **stop** the pod (the volume still costs a little per day) or
**terminate** it once nothing on it is needed anymore.

Next: checkpoint choice on the held-out frames (ROADMAP Phase 3).
