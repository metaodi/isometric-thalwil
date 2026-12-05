# Training the student LoRA on RunPod

Runbook for Phase 3 "Training setup" (ROADMAP). The training set comes from
`pipeline/export_dataset.py`; the ai-toolkit job from `pipeline/student_config.py`
(settings in `config.yaml` → `student`). Same base model, adapter and convention as Tiny
London (see `docs/teacher-student.md`).

Everything goes through the pod's **JupyterLab in the browser** (HTTPS via RunPod's
proxy). The local network only lets ports 80/443 out, so SSH to a pod's exposed TCP port
doesn't work from here; the SSH variant is at the end for other networks.

What it costs: an H100 80 GB is about $2–3 per hour on RunPod. Setup and model download
take ~20–30 min, the 20-step smoke run a few minutes, 3,000 steps roughly 1.5–2 h (Tiny
London: 8,000 steps in 3 h 50 min). Plan for ~$10–15 in total. Use prepaid credit only.

## 0. Once: account (you)

- Load prepaid credit (Billing). No auto top-up.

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
- Template: **RunPod PyTorch** (any recent CUDA 12/13 image; it includes JupyterLab on
  port 8888). The official ai-toolkit template (id `0fqzfjy6f3`, linked in the
  ai-toolkit README) also works; then set `AITK_DIR` to its install path in steps 4–5.
- Container disk 50 GB, **volume 150 GB** mounted at `/workspace` (the base model,
  text encoder and adapter are downloaded there).
- After the start: Connect → **Connect to Jupyter Lab** (port 8888). The address looks
  like `https://<pod-id>-8888.proxy.runpod.net`. Open it in the app's built-in browser
  pane if Claude should run the steps below.

## 3. Upload (you)

In JupyterLab's file browser (left), go to `/workspace` and drag
`data/work/upload_train_v1.tar` into it. Wait until the progress bar at the bottom is
done (1.3 GB; JupyterLab uploads large files in chunks).

Then File → New → Terminal and unpack:

```bash
cd /workspace && stat -c %s upload_train_v1.tar && sha256sum upload_train_v1.tar
# compare with the local file, then (the volume refuses owner/mode/time from the archive):
tar --no-same-owner --no-same-permissions -m -xf upload_train_v1.tar && rm upload_train_v1.tar
ls datasets/train_v1 runpod
```

## 4. Setup on the pod (terminal)

```bash
bash /workspace/runpod/setup.sh
```

Installs ai-toolkit (versions from its README) into `/root/ai-toolkit` on the container
disk (a RunPod network volume refuses `chmod`, which git and venv need; model downloads
stay on `/workspace`), records the
commit in `/workspace/aitk_commit.txt`, and stops with `MISSING: …` if this ai-toolkit
does not know the arch `qwen_image_2`, `assistant_lora_path` or `control_path`. In that
case don't train: check the ai-toolkit config examples for the current key names and
adjust `config.yaml` → `student`.

If the base model is gated on Hugging Face, `export HF_TOKEN=…` first (your own token,
typed on the pod; never put it into the repo).

## 5. Smoke run, then the real run (terminal)

```bash
bash /workspace/runpod/train.sh /workspace/datasets/train_v1/smoke.yaml
tail -f /workspace/logs/smoke.log
```

The smoke run downloads the model, caches the text embedding, trains 20 steps and
samples the 4 held-out frames. Open its samples in the file browser
(`/workspace/output/smoke/samples/`): the red frame must be gone, the scene in place.
Then:

```bash
bash /workspace/runpod/train.sh /workspace/datasets/train_v1/zrhpx_train_v1.yaml
tail -f /workspace/logs/zrhpx_train_v1.log
```

`train.sh` refuses to start if controls, targets and captions don't match in number.
The training runs in the background (`nohup`), so closing the browser tab doesn't stop
it; `tail -f` can be left with Ctrl+C at any time.

## 6. Download and stop

```bash
bash /workspace/runpod/pack.sh zrhpx_train_v1
```

packs checkpoints, samples, job YAML, log and the ai-toolkit commit into
`/workspace/zrhpx_train_v1_result.tar`. In the file browser, right-click it → Download,
and unpack it locally:

```powershell
mkdir -Force data/work/student; tar -xf $HOME/Downloads/zrhpx_train_v1_result.tar -C data/work/student
```

→ `data/work/student/zrhpx_train_v1/` (git-ignored). Then **stop** the pod (the volume
still costs a little per day) or **terminate** it once nothing on it is needed anymore.

Next: checkpoint choice on the held-out frames (ROADMAP Phase 3). The job samples
every held-out frame at every save (`student.sample_frames`), so this needs no GPU:

```powershell
python pipeline/student_samples.py --run data/work/student/zrhpx_train_v1 --dataset train_v1
```

prints per step how many frames pass the teacher checks and the mean colour distance to
the teacher, and writes `samples_checks.json` and `samples_sheet.jpg` into the run.

## Later runs (train_v2, …)

Same steps with the dataset name replaced (`upload_train_v2.tar`,
`/workspace/datasets/train_v2/zrhpx_train_v2.yaml`, `pack.sh zrhpx_train_v2`). The
smoke run can be skipped: the job format and model files are unchanged since train_v1.
If the network volume from the last run still exists, its HF cache saves the model
download (~15 min); `setup.sh` is needed again on every new pod (container disk).

## Drawing a direction (joint sampler, `pipeline/draw.py`)

Locally, plan the canvas (checks every frame's checksum, builds the control canvas,
prints blocks and an estimate) and pack the upload:

```powershell
python pipeline/draw.py plan --area wollishofen --azimuth 36 --name v1
```

The upload archive holds `draw/<area>_az<AAA>_<run>/` (run.json, control.png),
`pipeline/draw.py`, `runpod/` and `lora/<LoRA>.safetensors` (see the ROADMAP log for
how it was built and its sha256). On the pod: upload, unpack as in step 3, run
`setup.sh` (step 4), then a one-block test first:

```bash
bash /workspace/runpod/draw.sh /workspace/draw/wollishofen_az036_v1 \
  /workspace/lora/zrhpx_train_v2.safetensors --max-blocks 1 --no-decode
tail -f /workspace/logs/draw_wollishofen_az036_v1.log
```

If the block runs (8 steps, about 2–3 min), the same command without the two options
draws the rest and decodes `drawing.png`, `mosaic.png` and `preview.jpg` into the run
directory. A stopped run continues where it was. Preview of a partial canvas:

```bash
cd /root/ai-toolkit && source venv/bin/activate && python /workspace/pipeline/draw.py \
  decode --run /workspace/draw/wollishofen_az036_v1 --lora /workspace/lora/zrhpx_train_v2.safetensors
```

Download the run directory (`tar -cf draw_result.tar -C /workspace draw/…` without
`canvas.npy` and `blocks/` if they are not needed again) and stop the pod.

## Variant: SSH (only where outbound high ports are open)

Add your public key under Settings → SSH Public Keys, enable "Expose TCP port 22" on
the pod, then Connect → "SSH over exposed TCP" gives `ssh root@<IP> -p <PORT>`:

```powershell
scp -P <PORT> data/work/upload_train_v1.tar root@<IP>:/workspace/
ssh -p <PORT> root@<IP>
scp -P <PORT> root@<IP>:/workspace/zrhpx_train_v1_result.tar data/work/student/
```

Steps 3–6 are the same in the SSH shell.
