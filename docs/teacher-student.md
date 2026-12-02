# Teacher/student method – notes from Basel, London, Toronto

Research notes (2026-12-01) on how the three best-documented isometric city maps were drawn,
and what that means for Thalwil. Sources at the bottom; all numbers are quoted from them.

## The idea in one paragraph

A large, expensive image model (the **teacher**) redraws a few hundred render frames in the
target style. Automatic checks against trusted data throw out every drawing that moves,
invents or drops anything. A small open model (the **student**, Qwen-Image-2.1-Turbo + LoRA)
is fine-tuned on the surviving render→drawing pairs. It only learns the drawing technique,
because the geometry is fixed by the camera. The student then draws the whole city, **each
view direction as one joint latent canvas**, so there are no tiles and no seams.

## Side by side

| | Basel | London (tiny.london) | Toronto |
|---|---|---|---|
| Input | cantonal textured 3D mesh (3D-Luftbild 2026) | Google Photorealistic 3D Tiles | Google 3D Tiles via Cesium ion |
| Camera | orthographic, 30° down, 25 cm/px (old town 12.5 cm/px), moved by whole pixels only | orthographic, one camera for all of London | orthographic, 30° down, turned to the street grid, 0.232 m/px |
| Area / directions | 23.9 km², **8 directions** | Greater London, 1 direction | ~630 km², 4 directions |
| Frames | 1024 px, stride 768, 640–672 per direction, each with a depth image | 1024 px frames on the same shot lattice as the map | – |
| Teacher | **GPT Image 2.6**, chosen after a 4-model test (GPT 2.6/2.5, Nano Banana 2.1, Gemini 3 Pro Image) | Gemini 3 Pro Image | first Gemini 3 Pro Image, then **GPT Image 2.6** |
| Training pairs | 420 frames picked → 604 calls → 367 accepted (62 %) → 348 train + 19 held out | 2,542 frames → 6,326 examples (1024 + 512 px) | 382 accepted from 388 frames (92 % first-try with GPT), 20 held out |
| Teacher cost | $35 (639 calls) | – | $0.064 per GPT call, 1.13 calls per accepted pair |
| Student | Qwen-Image-2.1-Turbo + LoRA r32, ai-toolkit, lr 1e-4, 3,000 steps, ~2 h on H100 | same base, r32, 8,000 steps, 3 h 50 min on H100 | same base, r32, 1 h 39 min on H100 |
| Drawing | joint latent, 1024 windows / 768 stride, alternate steps shifted 384 px; blocks of 3072 px with 768 px pinned neighbour margin; 0.42 s per window on H100, < 1 h per direction | joint latent (MultiDiffusion + RePaint pinning), blocks of 12,288 px, 31 GPU-hours | joint latent, 221–261 blocks per angle, ~$55 per angle |
| Total cost | **$106.59** (teacher $62, GPUs $44) | – | $408 (mostly drawing 630 km² four times) |

## What each step looks like in practice

### 1. Render frames that line up pixel for pixel
- One orthographic camera per direction; frames are cut from one global pixel lattice
  (whole-pixel shifts only). "If template and drawing don't match to the pixel, the model
  learns displacement instead of style." (Basel)
- Save a depth image with every frame. Basel waited until the renderer had fully loaded and
  the image stopped changing, otherwise the same frame looked different depending on history.

### 2. Teacher prompt: how to draw, never what
- Fidelity first: add nothing, remove nothing, every shape on the same pixel.
- Style: flat colour areas, thin dark outlines, 2–3 tones per area, 1990s city-builder look.
  Every area keeps its hue. No readable text, no logos.
- One allowed change (Basel): bare winter trees drawn in summer foliage, no wider than the
  branches.
- **No nouns.** "Every noun in a prompt ends up somewhere it doesn't belong" (London,
  confirmed by Toronto). Our own test confirms it: the prompt said "lake" and "SBB train",
  and both models invented lakes and trains.
- Per-frame truth sentence about water, generated from data: "WATER IN THIS VIEW: none…"
  stopped the teacher painting pitches as ponds (London).
- Pick training frames to cover all kinds of place: Basel balanced six types (old town,
  low-rise, water, rail/industry, parks/forest, large modern buildings). London clustered
  frames by look (DINOv2) and sampled every cluster.

### 3. Automatic checks (Basel's list, with rejection counts out of 226 rejects)
| check | requirement | rejects |
|---|---|---|
| Position | ≤ 1 px shift, ≤ 0.2 % zoom, ≤ 0.15° rotation | 4 |
| Structure | ≥ 87 % of the depth-image edges are drawn; few outlines without a template | 42 |
| Water | water stays water, land doesn't become water | 39 |
| Colour | every small block and building keeps its hue | 121 |
| Trees | ≥ half of the tree area green, no neon green, no green where nothing grows | 131 |
| Text | no readable letters or numbers (OCR) | 11 |

London adds a **photo-copy check**: the share of "flat" pixels (pixel art is mostly flat
fills, a filtered photo is not). Up to 3 tries per frame, then drop. Thresholds had to be
re-tuned twice. A **self-test** deliberately damages good drawings (shift, zoom, delete a
block, invent a block, grey water, orange roofs) and verifies that the right check fires.

### 4. Train the student
- ai-toolkit, Qwen-Image-2.1-Turbo (int8), LoRA rank 32, lr 1e-4, batch 1, 1024 px.
  The Turbo training adapter stays on during training and is off while sampling, so the
  model keeps 8-step, no-CFG sampling.
- London/NYC input convention: render with a 2 px pure-red frame + infill prompt ("Fill in
  the outlined section … in the <isometric … pixel art> style …"). Some inputs are half
  render and half finished art, so the LoRA can also extend existing drawings.
- Save a checkpoint every 500 steps and judge them on the held-out frames (shift, edge
  recall vs. teacher, colour distance). Don't just take the last one (Toronto: v2 was best
  at 2,500, not 3,000).

### 5. Draw each direction as one image
- One latent per direction. At every step: windows of 1024 px, stride 768; alternate steps
  use a grid shifted by 384 px; predictions are weighted with a tent and averaged.
- Too big for one GPU, so blocks (3072 px in Basel), run in waves; each block pins a margin
  of its finished neighbours (RePaint: known latent re-noised to the current level) and
  re-draws a strip over it. London's sketch of the loop (`joint_denoise`) is in its
  write-up; **the sampler code itself is not published**, so this is the part we'd build.
- Seam test (Toronto): frame-by-frame drawing flagged 11.7 % of cut lines as seams, joint
  sampling 1.4 % (= the render's own rate).
- Pitfalls: the VAE decoder leaves a dark rim along a canvas edge that no other window
  overlaps (London). Draw at the final resolution from the start; a second, finer pass
  doesn't match (Basel). Refuse to draw when an input is missing or its checksum is wrong
  (Basel, Toronto both lost runs to this).
- London's LoRA sometimes drew Big Ben / Tower Bridge on empty water; an automatic check
  found them and they were painted out.

### 6. Tiles and hosting
- Basel: 512 px WebP tiles, 7–8 zoom levels, ~18,400 files for 8 directions on Cloudflare's
  free tier (20,000-file limit). Plain canvas viewer, no libraries, hard pixels when zoomed.
- Every paid call goes through a spending cap and is logged; only prepaid credit at providers.

## What this means for Thalwil

**Same as them**
- Use **GPT Image 2.6 as the teacher**. Our own test points the same way, and Basel and
  Toronto both ended there.
- Draw with **Qwen-Image-2.1-Turbo + our own LoRA**, using one joint latent per direction.
- Keep "correct in 3D" as the rule. The student redraws everything from the render, so an
  `overrides.yaml` change automatically reaches all 8 directions. That is even more true
  than with prompting.

**Different from them, so these need attention**
- **Input quality.** All three had a *textured photogrammetric mesh*. We have LOD2 blocks
  with a DOP drape on the ground and roofs and flat facade colours. The student will learn
  "render → drawing", so what the render shows is what we get. Options:
  - Check whether Kanton Zürich publishes a textured 3D mesh. That's the biggest possible
    win; it would replace swissBUILDINGS3D + DOP as input.
  - Google 3D Tiles: possible, but check the terms of service.
  - Otherwise make the LOD2 render richer: per-building facade colours (overrides,
    Mapillary/photos), window pattern textures by building type, real tree colours.
- **Camera.** Basel and Toronto use 30° down at ~0.23–0.25 m/px. We use 30° too (exact
  2:1 lines; 26.565° until 2026-12-01 gave 2.24:1) at 0.345 m/px. Decide **before** generating anything (Basel's lesson: resolution and all
  directions first).
- **The lake.** A large share of our area is open water, and London's LoRA hallucinated
  landmarks on open water. Options: a narrow lake band only, a water check plus paint-out,
  or procedural pixel water outside the shore band.
- **The checks are cheap for us.** Our renders already give depth, edges, class mask
  (water/vegetation/road/building), building IDs and per-building colour, so structure,
  water, colour and tree checks can be computed directly. OCR needs `tesseract` (ask
  before installing).
- **Licence.** The Qwen Research License allows non-commercial research/evaluation only.
  Fine for a fan project; it matters if the map is ever used commercially.

**Rough budget for Thalwil (5.5 km², 8 directions, at 0.25 m/px)**
- Windows: Basel has 640–672 per direction for 23.9 km², so roughly 150–200 per direction
  for Thalwil including a lake/edge band.
- Teacher: ~400 frames × ~1.2–1.6 calls × ~$0.06 ≈ **$30–40**. Selection and check tuning
  add a little.
- Training: ~2 h on a rented H100 ≈ **$10–15**.
- Drawing: Basel needed < 1 h per direction on an H100 for 4× our area, so 8 directions
  ≈ 2–3 GPU-hours ≈ **$5–10**.
- **Total ≈ $50–80**, plus engineering time. The joint sampler is the main build item.

## Sources
- Basel: https://basel.isomap.app/info/ ("Wie es gemacht wurde", costs as of 24 Nov 2026)
- London: https://tiny.london/how/ and the LoRA card https://huggingface.co/ktoyame/tiny-london-lora
- Toronto: https://iso.sloptoronto.ca/how
- Overview: https://spatialists.ch/posts/2026/11/30-isomaps/
- Original method: isometric-nyc by cannoneyed (MIT)
