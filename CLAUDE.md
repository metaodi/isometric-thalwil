# CLAUDE.md

Isometric maps of Swiss places from open data: first the City of Zürich (textured 3D
mesh, CC0), originally Thalwil (ZH) from swisstopo data. Read `README.md` for
how the pipeline works and what was learned so far. Read `ROADMAP.md` for what to do next, and `docs/teacher-student.md` for the
teacher/student method (Basel/London/Toronto) the roadmap is built on.
Work on the next unchecked item there, tick it when done, and add decisions to its log.

## Setup and commands

- uv project (`pyproject.toml`, `uv.lock`, Python 3.13); `uv sync` builds `.venv`. Blender
  is the PyPI `bpy` wheel inside the venv. Add dependencies with `uv add`, never `pip
  install`. Never install Blender or other packages system-wide without asking.
- Runs locally on Windows (PowerShell); the project started in the Claude Code cloud
  environment. Pipeline code is plain scripts in `pipeline/`; the uv project is not packaged
  (`package = false`), so don't add a `src/` layout or entry points without asking.
- Run everything from the repo root with the venv active:
  - `python pipeline/area.py [--name AREA]` (Phase 1 area: boundary, edge band, lake strip)
  - `python pipeline/fetch.py [--center E N | --area AREA] [--dry-run]`
  - `python pipeline/build_scene.py [--center E N --name TILE] [--skip-prepare]`
  - `python pipeline/render.py [--center E N --name TILE] [--only dimetric]`
  - `python pipeline/stylize.py --tile TILE --tag TAG [--providers openai gemini] [--dry-run]`
  - `python pipeline/refine_building.py --tile TILE --egid EGID --photo PATH --source FILE --provider openai`
  - `python pipeline/make_compare.py` → `out/compare.html`
  - Teacher frames: `python pipeline/select_frames.py --areas AREA ... --n N [--holdout K]
    [--max-overlap 0.25] --name SEL` (→ `out/selections/SEL.json`), then either
    `stylize.py --selection SEL [--providers openai gemini=MODEL …] [--max-usd X]` (model
    comparisons) or `teacher_run.py --selection SEL [--workers 4] [--retries 3] [--max-usd X]`
    (draw + check + retry, resumable); `checks.py --selection SEL`,
    `teacher_sheet.py --selection SEL`, self-test `checks_selftest.py --selection SEL`
  - Student training set: `python pipeline/export_dataset.py --selection SEL [--list]`
    → `out/datasets/SEL/` (ai-toolkit layout, settings in config `dataset`)
  - Student job: `python pipeline/student_config.py --dataset SEL [--steps N --name smoke]`;
    training on RunPod per `docs/runpod.md`; first look at a run's samples:
    `python pipeline/student_samples.py --run data/work/student/RUN --dataset SEL`
  - Joint sampler: `python pipeline/draw.py plan --area AREA --azimuth AZ --name RUN`
    (local: checked control canvas, blocks, estimate); drawing on the pod per
    `docs/runpod.md` (`runpod/draw.sh`, `draw.py draw|decode --run DIR --lora FILE`)
  - Map area chunks: `python pipeline/chunks.py --area AREA [--list] [--only CHUNK ...]
    [--prune]` (`--prune` deletes intermediates not needed for rendering, ~60 %)
  - Frames: `python pipeline/frames.py --area AREA --azimuth AZ [--list] [--only ID ...]
    [--limit N]` (~45 s per frame; run long jobs in the background)
  - Stitch: `python pipeline/stitch.py --area AREA --azimuth AZ [--no-tiles]` → mosaic,
    tiles, `out/<area>/viewer.html` (view via `python -m http.server --directory out`)
  - Stats: `python pipeline/stats.py --area AREA [--azimuths AZ ...]` → `out/<area>/stats.json`
  - Stadt Zürich mesh: `python pipeline/mesh_index.py index|fetch --center E N` (or
    `fetch --area AREA [--dry-run]`), then
    `python pipeline/build_mesh_scene.py --center E N --name TILE` (instead of build_scene.py)
- After editing `overrides.yaml`: run `build_scene.py --skip-prepare`, then `render.py`.
- Before committing code: `uv run black .`, `uv run ruff check --fix .`, `uv run pytest`
  (same as CI). New pure helpers get a test in `tests/`; tests must not need data, network,
  keys or `bpy` (CI doesn't install it), so keep `import bpy` inside functions.

## Conventions

- **Coordinates:** LV95 (EPSG:2056) everywhere, heights in m a.s.l. Blender uses a local
  frame that is only a translation (x = E − cx, y = N − cy, z = H). Never reproject.
- **Settings** go in `config.yaml`, never hardcoded. Per-building fixes go in
  `overrides.yaml`, keyed by EGID.
- **Corrections in 3D first** (overrides), image-level redraws only for landmarks (see
  ROADMAP principles).
- **Data:** `data/raw/` holds untouched downloads, never modify them. `data/work/` holds
  intermediates, `data/refs/` holds reference photos. All of `data/` is git-ignored.
  Never commit photos, raw data or keys.
- **Outputs:** `out/<tile>/<projection>/…`. `out/` is committed only for review in
  Phase 0; for larger runs keep outputs out of git (object storage).
- **Attribution:** "© swisstopo" on every published image or page.
- Model IDs are never hardcoded. `stylize.py` resolves them from the `prefer` lists
  against the providers' live model lists.

## Paid API calls

- Image-model calls cost money. Before any run beyond what the user asked for, say how
  many calls it is and ask. Use `--dry-run` to check model resolution first.
- Every call must be logged to `out/runs.jsonl` (prompt, model, seed, usage, latency).
- Locally, keys live in `.env` (copy of `.env.dist`, git-ignored; never read it out or
  commit it). The scripts don't load it themselves: run paid calls with
  `uv run --env-file .env python pipeline/stylize.py …`.
- In the cloud environment, keys are network secrets injected by the proxy. Run with
  placeholder env vars: `OPENAI_API_KEY=proxy-injected GEMINI_API_KEY=proxy-injected …`.
- The Gemini key must be sent as `x-goog-api-key` (native endpoint), not Bearer.

## Known quirks (don't rediscover)

- bpy 5.x headless does not write Z/Normal passes to multilayer EXR. Depth, normals,
  classes and building IDs are rendered as 1-sample emission passes instead.
- In Blender 5, setting `image_settings.media_type` changes the allowed `file_format`
  values (`MULTI_LAYER_IMAGE` → `OPEN_EXR_MULTILAYER`).
- Tile centres are snapped to whole metres so the 0.1/0.5/1 m rasters align
  (otherwise `rasterio.merge` leaves a nodata row).
- The street-directory zip uses backslash paths, so it has to be extracted manually.
- swissSURFACE3D vegetation is a single class 3. The 2025 DOP is leaf-off, so tree crowns
  are blended towards green.
- The camera azimuth must be 45° to the building grid (~55° in Thalwil), not to north.
  For Zürich it is pinned: 36° (config), 2:1 dimetric at 30° elevation (not 26.565°,
  which gives 2.24:1), 0.345 m/px. `auto` flips between
  near-tie diagonals on larger tiles; never use it for production.
- Both image models invent water around a dark background. Use the light background and
  the prompt sentence in `config.yaml`.
- Zürich mesh tiles are glTF y-up: ECEF = (x, −z, y) of the glTF world coordinates.
  Heights are ellipsoidal; `build_mesh_scene.py` subtracts the offset estimated against
  swissALTI3D (~47.4 m). Never download the whole 38 GB ZIP; use range requests via the index.
- Nouns in a prompt get drawn ("lake", "SBB train" → invented lakes and trains). Prompts
  describe how to draw, never what; facts like water come as a per-frame truth sentence.

## Language

The user writes in German; reply in German. Code, comments, commit messages and repo
docs are in English.
