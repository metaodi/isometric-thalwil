# isometric-zurich

Isometric, hand-drawn-looking maps of Swiss places from open data, in the spirit of
isometric.nyc / tiny.london / basel.isomap.app. The current focus is the **City of Zürich**,
using its textured 3D mesh (CC0). The project started as a feasibility test for
**Thalwil (ZH)** on swisstopo data (LOD2 buildings + orthophoto); that pipeline is still
here. Data © swisstopo; 3D-Mesh 2025 © Stadt Zürich (CC0).

**Status:** pipeline complete for one tile: fetch → scene → renders → stylize (OpenAI +
Gemini, 2 runs × 3 samples each) → comparison page. Per-building colour overrides and a
building-ID mask are in place for corrections.

Next steps are tracked in [ROADMAP.md](ROADMAP.md); conventions for Claude Code are in [CLAUDE.md](CLAUDE.md).

## Setup

No system-wide installs. The repo is a uv project (`pyproject.toml`, `uv.lock`,
`.python-version` = 3.13); Blender comes from the `bpy` wheel on PyPI (bpy 5.3 for
Python 3.13). `uv sync` creates `.venv` and installs the locked dependencies:

```bash
uv sync
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
```

Add new dependencies with `uv add <package>` (updates `pyproject.toml` and `uv.lock`), not
with `pip install`. The project is not packaged (`[tool.uv] package = false`): uv only
manages the venv and the lockfile, and the scripts in `pipeline/` are run as plain scripts.

API keys for step 4: copy `.env.dist` to `.env` (git-ignored) and fill in
`OPENAI_API_KEY` and `GEMINI_API_KEY`. The scripts read the keys from the environment and do
not load `.env` themselves, so either export them or run through uv:

```bash
cp .env.dist .env                  # then edit .env
uv run --env-file .env python pipeline/stylize.py --dry-run
```

All settings are in `config.yaml`: tile, data sources, scene, camera, prompt and models.

### Code checks and CI

Formatting is [black](https://black.readthedocs.io/), linting is
[ruff](https://docs.astral.sh/ruff/), tests are [pytest](https://pytest.org/) in `tests/`
(configured in `pyproject.toml`, line length 100). They are dev dependencies, so `uv sync`
installs them. Before committing:

```bash
uv run black .
uv run ruff check --fix .
uv run pytest
```

The tests cover the pure helpers (tile geometry, camera azimuth, data selection, model
resolution, pixelation, shift measurement) and the pinned camera decisions in
`config.yaml`. They need no data, network, API keys or Blender. GitHub Actions
(`.github/workflows/ci.yml`) runs the same three checks on every push to `main` and on pull
requests, without installing `bpy`. There is no deploy step.

## Steps

| step | command | output |
|---|---|---|
| 1 fetch | `python pipeline/fetch.py` | `data/raw/<source>/…`, `data/raw/manifests/tile_<tile>.json` |
| 2 scene | `python pipeline/build_scene.py` | `data/work/<tile>/scene.blend` + intermediates |
| 3 render | `python pipeline/render.py` | `out/<tile>/<projection>/render_*.png`, `camera.json` |
| 4 stylize | `python pipeline/stylize.py --tile bahnhof --projection dimetric` | `out/<tile>/<proj>/stylized/*.png`, `out/runs.jsonl` |
| 5 compare | `python pipeline/make_compare.py` → open `out/compare.html` | slider page |
| (score) | `python pipeline/score.py --tile bahnhof` | rough geometry scores, `stylized/scores.json` |

Step 4 needs the API keys and network access to `api.openai.com` and
`generativelanguage.googleapis.com`. Locally the keys come from `.env` (see Setup):
`uv run --env-file .env python pipeline/stylize.py --tag light`. In the Claude Code cloud
environment (where this project started) the keys are stored as network secrets and the
proxy injects them, so the env vars only need placeholder values there:
`OPENAI_API_KEY=proxy-injected GEMINI_API_KEY=proxy-injected python pipeline/stylize.py --tag light`.
The Gemini key must be sent as `x-goog-api-key`. As `Authorization: Bearer` it only works
on Gemini's OpenAI-compatible endpoint, which `stylize.py` does not use. Use `--dry-run` to
resolve model IDs without generating images, and `--tag` to keep earlier outputs.

**Map areas (Phase 1).** `python pipeline/area.py [--name wollishofen]` builds the area to
render from `areas.<name>` in `config.yaml`: Stadt Zürich statistical quarters (WFS) minus
the lake (VECTOR25 lakes, geo.admin), plus an edge band and a lake strip in front of the
shore. Output: `data/work/areas/<name>/area.geojson` (boundary, land, render_area),
`area.json` and `preview.png`. The pilot is Wollishofen (4.3 km² land, 6.2 km² render area).
Then fetch the data for the whole area (check sizes with `--dry-run` first):

```bash
python pipeline/fetch.py --area wollishofen            # swisstopo, ~3.4 GB
python pipeline/mesh_index.py fetch --area wollishofen # mesh tiles, ~1.4 GB
```

Files go into the shared `data/raw/<source>/` folders (already present files are skipped);
`data/raw/manifests/<area>.json` and `<area>_mesh.json` list what belongs to the area.

Then split the area into scene chunks and build one mesh scene per chunk:

```bash
python pipeline/chunks.py --area wollishofen --list     # grid + building registry
python pipeline/chunks.py --area wollishofen --skip-prepare   # rebuild scenes only (~10 s each)
```

Chunks are 500 m cells aligned in LV95 (`scene.chunks`), with one Blender origin for the
whole area. Each building has one global ID and belongs to exactly one chunk; every mesh
face lands in exactly one chunk. Output per chunk:
`data/work/areas/<area>/chunks/<E>_<N>/scene.blend` (+ the usual tile files). The mesh
height offset is pinned per area (`areas.<area>.height_offset_m`) so chunks match.
All mesh textures of a scene are packed into one `atlas.jpg` with one material
(`pipeline/atlas.py`): with ~800 separate images per chunk, appending chunks got slower
with every image already loaded (minutes per frame). `footprint.npz` lists the occupied
25 m cells with their height range; `frames.py` selects frames and chunks with it.

Frames come from one global pixel lattice per direction (`render.lattice`,
`render.directions_deg`): 1024 px windows at a 768 px stride, all cameras on one plane.

```bash
python pipeline/frames.py --area wollishofen --azimuth 36 --list   # lattice.json
python pipeline/frames.py --area wollishofen --azimuth 36          # all frames (~45 s each)
```

Output: `out/<area>/dimetric_az<AAA>/frames/<id>/` with colour, mask, mask ids, depth,
`render_depth_cm.png` (depth behind the lattice plane = `depth_base_m` + value × 5 cm,
0 = nothing), edges, global building ids and `frame.json` (camera, chunks, depth base,
SHA-256 per image). Cameras sit `render.lattice.camera_distance_m` in front of the
lattice plane; every frame checks that its chunks lie inside the clip range. Existing frames are
skipped; rendering is deterministic, so a re-render gives the same bytes. Long runs can be
split: `--limit 20` renders the next 20 missing frames.

Stitch the frames of a direction into one map, a tile pyramid and a viewer:

```bash
python pipeline/stitch.py --area wollishofen --azimuth 36   # ~1.5 min
python -m http.server 8765 --directory out                 # then open /wollishofen/viewer.html
```

Output: `out/<area>/dimetric_az<AAA>/mosaic/` (colour, mask, class ids, building ids, edges,
`depth_m.tif` (float32, metres behind the lattice plane), `buildings.json`, `preview.jpg`), `tiles/{colour,mask}/{z}/{x}/{y}.webp` (XYZ for
Leaflet `CRS.Simple`, aligned to the global lattice, `render.tiles`) and
`out/<area>/viewer.html` with a switch for every stitched direction. Each pixel comes from
the frame whose centre is nearest.

Compare the stitched directions: which share of open ground and road does each one, and
each combination, show?

```bash
python pipeline/stats.py --area wollishofen   # all stitched directions, ~1 min
```

Every visible ground/road pixel goes back into the world via its depth and marks a 1 m
plan cell (`render.stats.cell_m`); targets are the land cells of class ground or road
outside building footprints. Output: `out/<area>/stats.json` and
`stats_road_visibility.png` (road cells coloured by the number of directions that see
them).

To render another tile, pass a centre: `--center E N --name <tile>` (LV95). This works for
`build_scene.py` and `render.py`. Example (the shore variant below):
`--center 2685277 1238967 --name bahnhof_shore`.

Render outputs per projection (`dimetric` = 2:1 at 30° since 2026-12-01, 26.565° in the
results below; `isometric` = 35.264°):
`render_color.png`, `render_depth.png` (8-bit; `render_depth16.png` is 16-bit, near = white),
`render_edges.png`, `render_mask.png` (+ `render_mask_ids.png`, legend in `mask_legend.json`),
and `render_annotated.png`, which outlines the 250 m core inside the 50 m buffer.

## Data sources (STAC IDs as found via the API)

| use | collection | asset picked | per tile |
|---|---|---|---|
| buildings | `ch.swisstopo.swissbuildings3d_3_0` | `…_2025_1111-21/-23_…citygml.zip` | per LK25 sheet section, 38–63 MB zip |
| terrain | `ch.swisstopo.swissalti3d` | `…_2026_…_0.5_2056_5728.tif` (COG) | 1 km², 3–17 MB |
| colour | `ch.swisstopo.swissimage-dop10` | `…_2025_…_0.1_2056.tif` (COG) | 1 km², 15–70 MB |
| trees / water | `ch.swisstopo.swisssurface3d` | `…_2024_…copc.laz` | 1 km², 27–184 MB |
| road mask | `ch.swisstopo.amtliches-strassenverzeichnis` | `…_ch_2056.gdb.zip` | national, 74 MB |

The newest item per spatial tile is chosen automatically. The raw data for this test is
about 0.9 GB.

## What I learned about the data (gaps, quirks)

- **The station tile has no lake in it.** Bahnhof Thalwil (WGS84 47.2953/8.5647 → LV95
  E 2'685'171 / N 1'238'879, checked against the orthophoto) is about 280 m from the
  shore, so a 250 m + 50 m extent contains no water. To test water as well, I added a
  second tile, `bahnhof_shore`, centred halfway between the station and the shore.
- **swissBUILDINGS3D 3.0 CityGML** is LOD2 and already triangulated, with roof overhangs
  and Roof/Wall/GroundSurface per building. Platform canopies are included (as
  `Flugdach`). There is no facade texture or colour, so facades are a random light pastel.
  The 2026 release is only available as one national GDB; the 2025 release is per map
  sheet with CityGML. The tile sits on the 1111-21/1111-23 sheet boundary, so both files
  are needed.
- **swissALTI3D**: if the bbox doesn't align to the 0.5 m grid, `merge` leaves a nodata
  row. Tile centres are therefore snapped to whole metres.
- **SWISSIMAGE 2025 is leaf-off** around Thalwil, so deciduous crowns are grey-brown.
  Tree crowns are blended towards green (`scene.trees.green_blend`). The image also has
  baked-in midday shadows from about S, and **relief displacement**: roofs in the DOP
  lean away from the image centre, so draping it leaves "ghost roofs" on the ground
  next to tall buildings and shifts roof textures by about 1–2 m.
- **swissSURFACE3D 2024** (COPC) has a single vegetation class, **3**. It is not split into
  3/4/5 as in the ASPRS default. Classes present: 1, 2, 3, 6, 9 (water, only in the shore
  tile), 14, 15, 17, 26, 27. A crude CHM with local maxima gives 450–550 trees per tile.
- **The street directory** has centre lines only, with no widths, so roads are buffered by
  ±3 m. Its zip uses Windows backslash paths, so it is extracted manually. **No railway
  class**: tracks fall under "ground" in the mask. swissTLM3D has rails but is a 4.8 GB
  national download.
- **Blender**: the PyPI `bpy` 5.3 runs headless (Cycles CPU). In that build, Z/Normal
  passes are not written to multilayer EXR, so depth, normals and classes come from
  separate 1-sample emission renders (about 8 s in total).

## Projection / camera findings

- **The camera azimuth must be 45° to the building grid, not to north.** Thalwil's grid
  runs parallel to the shore, at about 55° (mod 90). A camera at azimuth 45° looks straight
  down the street axis, and the buildings appear front-on. `azimuth_deg: auto` measures
  the dominant wall orientation and picks the grid diagonal closest to the downslope
  direction. Here that is about 10° (camera N, looking S, uphill).
- The terrain falls towards about 55° (NE, to the lake). The downslope direction is itself
  45° from the grid diagonals, so the lake ends up in a foreground **corner** (bottom-left),
  not across the whole front. On this shore, a classic diamond look and "lake along the
  bottom edge" can't both be had.
- With a grid-aligned camera, a north-aligned LV95 tile appears as a tilted rectangle.
  **For the full map, define tiles in the camera frame**: rotate the tile grid by the
  building axis, or cut screen-space tiles from overlapping renders, and pin one azimuth
  for the whole municipality.
- Scale: 0.345 m/px, so a typical 10 m house is about 29 px wide.
- Lighting is set relative to the camera (`sun.relative_azimuth_deg: 40`): left faces
  are lit, right faces shaded. This conflicts with the shadows baked into the DOP.

## Occlusion (from `camera.json → occluded_ground_share_core`)

Share of core ground pixels hidden by buildings and trees. "ground" includes the area
under building footprints, so "road" is the cleaner number.

| tile | projection | road hidden | vegetation hidden | all ground hidden |
|---|---|---|---|---|
| bahnhof | dimetric 26.6° | 67 % | 31 % | 46 % |
| bahnhof | isometric 35.3° | 54 % | 26 % | 42 % |
| bahnhof_shore | dimetric | 34 % | 16 % | 30 % |
| bahnhof_shore | isometric | 29 % | 12 % | 28 % |

Looking uphill helps, because buildings further up the slope rise above those in front.
The dense centre still hides most of its streets at 2:1. A steeper angle recovers about
10 percentage points.

## Cost and time (so far)

- Rendering: about 30 s for colour plus 8 s for the data passes, per projection and tile,
  on 4 CPU cores. Building the scene takes about 25 s (CityGML parsing dominates; it is
  cached).
- Image-model cost: not measured yet. `stylize.py` logs token usage to `out/runs.jsonl`
  and computes cost once prices are filled into `config.yaml`. Per-tile cost is
  `samples × price per edit`, and the municipality (about 5.5 km²) needs 88 tiles of
  250 m, or about 300 if tiles are smaller or overlap.

## Mesh input: Stadt Zürich 3D mesh 2025 (CC0)

Thalwil has no textured 3D mesh, but the City of Zürich publishes one
([3D-Mesh 2025](https://data.stadt-zuerich.ch/dataset/geo_3d_mesh_2025_stadt_zuerich), CC0).
It is used as the render input for developing the teacher/student pipeline, and is the
same kind of input Basel, London and Toronto used.

```bash
python pipeline/mesh_index.py index                               # once, ~1 min
python pipeline/mesh_index.py fetch --center 2682662 1244681      # ~30 MB per tile
python pipeline/fetch.py --center 2682662 1244681                 # swisstopo layers for masks/IDs
python pipeline/build_mesh_scene.py --center 2682662 1244681 --name zh_wollishofen
python pipeline/render.py --center 2682662 1244681 --name zh_wollishofen
```

- The download is one 38 GB ZIP of 3D Tiles (398,084 b3dm, quadtree levels 0–14). The
  server supports HTTP range requests, so `mesh_index.py` reads the ZIP directory and all
  303 tileset JSONs remotely and indexes every tile with its LV95 bbox. Only the tiles
  for an area are downloaded.
- Level 14 is the finest: tiles about 19 m wide, about 0.09 MB each, textures of 300–830 px
  (about 3–6 cm per texel). The whole city at level 14 is 27.5 GB.
- Tiles are glTF, y-up, with an ECEF node matrix. Converting to ECEF needs
  (x, y, z) → (x, −z, y), then EPSG:4978 → 4979 → 2056. Heights are ellipsoidal; the offset
  to LN02 is estimated against swissALTI3D (47.4 m in Wollishofen).
- The material is an unlit photo texture with baked lighting (summer foliage, cars,
  cranes), so it is rendered as emission. render.py's sun light has no effect.
- Every mesh face is classified with swisstopo data for the mask and ID passes:
  building and roof from swissBUILDINGS3D footprints (plus height above the DEM and the
  normal), vegetation from height above the DEM, otherwise the plan class raster. The
  occlusion stat is not available for mesh scenes, because buildings can't be hidden.
- Test tile `zh_wollishofen` (Bahnhof Wollishofen, the same left-shore railway as
  Thalwil): 400 mesh tiles, 380k triangles. A colour render takes about 15 s.

### Teacher test on the mesh (2026-12-02)

`python pipeline/stylize.py --tile zh_wollishofen --providers openai --prompt teacher --tag teacher --samples 4`
sends only the render, with the technique-only prompt from `config.yaml → stylize.prompts`
plus a water sentence from the class mask. Results: 3 of 4 calls succeeded (one proxy
connection reset). Each call is ~45 s, 1,217 input / 1,756 output tokens.

- The drawings are **building-exact**: every house, the high-rise, crane, construction pit
  and station roofs stay in place. No invented water or trains. This is a big step
  from the LOD2 tests, where small houses were reshuffled.
- `python pipeline/checks.py --tile zh_wollishofen`: shift 0.8–1.0 px, zoom ≈ 0.1 %
  (Basel's limits: 1 px / 0.2 %), median building hue change < 4°. The structure, water
  and photo-copy measures are not calibrated yet; the render itself fails them. They need
  the self-test from ROADMAP Phase 2.
- The style is a flat illustration with dark outlines, close to Basel, less blocky than
  classic pixel art.

### Style presets (2026-12-02)

Style presets live in `config.yaml → stylize.styles`; the fixed fidelity rules live in
`stylize.prompts.fidelity`. Run with `--prompt teacher --style NAME`. Presets describe
technique only, with no scene content and no game or brand names.

| preset | result (GPT Image 2.6, 1 drawing each, Wollishofen) |
|---|---|
| `illustration` | flat colours, thin outlines; shift 0.8–1.0 px |
| `pixel_chunky` | blocky pixel art with bold outlines (Habbo-like); shift ~2 px |
| `pixel_chunky_coarse` | asks for 4×4 px blocks; the model barely goes coarser than `pixel_chunky` |
| `pixel_chunky_bright` | brighter, coloured outlines; but it invented a small emblem on a facade and shifted some hues |
| `pixel_chunky` + `--input-scale 0.5` | render shrunk and re-enlarged with hard pixels before upload: same look, best alignment (0.8 px) |
| `retro_dither` / `flat_minimal` | dithered 90s look / pastel without outlines |

The model draws at its own pixel size (about 3–4 px); asking for bigger blocks has little
effect, so pixel size is better controlled by render resolution. `pixelate.py`
(deterministic block + palette reduction) makes colours muddy: global median-cut palettes
are dominated by greens and orange roofs turn brown. Not usable as is.

### Scale test: 0.5 m/px (2026-12-02)

`render.py --mpp 0.5 --azimuth 36` (new options `--mpp`, `--azimuth`, and `--size` on all tile
scripts) on a larger tile (`zh_wollishofen_050`, 362 m core, 702 mesh tiles). Teacher:
`pixel_chunky_bright` with `--input-scale 0.5`, 1 drawing.

- Each pixel block now covers more ground, so houses read as small, simple pixel-art
  houses. That's closer to the chunky low-res look than 0.345 m/px.
- Simplification costs detail: small distinctive shapes become generic (the small orange
  tower in the test area turned into a plain box), and windows are reduced to a pattern.
- The frame now reaches the lake: harbour, piers and boats are kept, and the water is
  drawn only where the render has water (the water sentence switched automatically).
- Shift about 2 px (= 1 m), so this style misses the 1 px limit. A 1024 px frame covers
  about 2× the area of 0.345 m/px, which halves the number of teacher and student frames.
- The automatic azimuth flipped between 36° and 125.5° on the larger tile (near tie):
  the camera must be pinned for a real map.

## Correcting buildings

1. Find the building: `out/<tile>/<projection>/buildings.json` lists every visible building
   with its **EGID** (official federal building ID, 96 of 101 buildings have one),
   gml:id, height and pixel bbox. `render_building_ids.png` encodes the id per pixel
   (`R<<16 | G<<8 | B`, 0 = none). The EGID can also be found on map.geo.admin.ch.
2. Add an entry to `overrides.yaml` (`facade`, `roof` as sRGB hex, optional `roof_blend`).
3. `python pipeline/build_scene.py --skip-prepare && python pipeline/render.py`, then
   re-stylize.

4. Optional: redraw a single building from a reference photo in an already stylised tile:
   `python pipeline/refine_building.py --tile egid_63175 --egid 63175 --photo data/refs/egid_63175.jpg --source openai_light_1.png --provider openai`.
   The building's mask from the ID render, dilated by 12 px, is the edit region. The result
   is pasted back only inside that mask, so the rest of the tile stays unchanged.
   Reference photos live in `data/refs/` (git-ignored, they may be copyrighted).

Test (tile `egid_63175`, a wood-slat apartment block about 430 m south of the station):
the facade colour sampled from the photo (`#857867`) carried through to all 6 stylised
samples. The photo redraw worked well with OpenAI: set-back top storey, beige roof
overhang, slat facade and balconies are recognisable, but the building is drawn a bit
taller and more detailed than its pixel-art neighbours. Gemini, which has no mask
parameter (mask sent as a third image), returned the building almost unchanged.

Second test (EGID 210219370, the large block at the station in tile `bahnhof`, redrawn in
`openai_light_0.png`): sand-brick window grid, loggias and the glazed ground floor with shop
fronts come out convincingly, and the result blends in with the neighbours. Two things the
photo can't show were lost: the inner courtyard and the PV roof from the 3D model and
orthophoto became a plain flat roof. The brick also came out more yellow than in reality.
Mention both in `--details` when the photo shows only the facades.

## Stylize results (tile `bahnhof`, dimetric, 2026-11-30)

| run | model | latency | tokens in / out per image | notes |
|---|---|---|---|---|
| dark bg | `gpt-image-2.6-sunburst` | 41–47 s | 3,252 / 1,756 | dark background turned into lake in 3/3 |
| dark bg | `gemini-nano-banana-2.1` | 17–21 s | 3,507 / ~1,600 (incl. 760–1,750 thinking) | lake or shoreline invented in 3/3 |
| light bg + prompt | `gpt-image-2.6-sunburst` | 41–42 s | same | background stays empty, but a water strip is still added at the front edge in 3/3 |
| light bg + prompt | `gemini-nano-banana-2.1` | 14–21 s | same | no invented water; 1/3 adds a "diorama" earth edge |

- Both models keep the large structures (cube building, rail corridor, station canopy, wooded
  patch, outline) but redistribute and densify the small houses. Neither is building-exact.
- OpenAI looks more like classic pixel art; Gemini is flatter and more painterly, with
  uniform red tile roofs, and about twice as fast.
- The base prompt mentions a lake and a shore, which this tile doesn't have. OpenAI still
  draws one. The prompt should be made tile-aware: mention water only if the tile has
  any (`scene_info.json → has_water`).
- `score.py` (edge distance about 2 px for all outputs) does not discriminate well. A
  per-building check using the ID mask would be the better metric.
- Cost: token counts are logged. Dollar amounts need the prices filled into `config.yaml`.

## Layout

```
config.yaml           all settings
pipeline/common.py    config + tile geometry (LV95)
pipeline/area.py      map area: quarter boundary − lake + edge band + lake strip
pipeline/chunks.py    area → 500 m scene chunks, global building IDs, one mesh scene per chunk
pipeline/stats.py     per-direction stats: open ground / road seen, combinations of directions
pipeline/atlas.py     texture atlas for mesh scenes (shelf packing, UV remap)
pipeline/lattice.py   global pixel lattice per direction (projection, frame windows)
pipeline/frames.py    frames of an area: list, load the needed chunks, render all passes
pipeline/stitch.py    frames → mosaic per pass, XYZ tile pyramid, viewer.html
pipeline/viewer.html  Leaflet viewer template (filled in by stitch.py)
pipeline/fetch.py     STAC lookup + download
pipeline/build_scene.py  data prep + Blender scene
pipeline/render.py    orthographic renders + depth/edges/mask + occlusion stats
pipeline/stylize.py   OpenAI / Gemini image edits, logs to out/runs.jsonl
pipeline/make_compare.py  writes out/compare.html
pipeline/score.py     rough geometry scores for stylised outputs
pipeline/refine_building.py  masked redraw of one building from a reference photo
pipeline/mesh_index.py       remote index + partial download of the Stadt Zürich 3D Tiles ZIP
pipeline/build_mesh_scene.py tile scene from the textured mesh (classes/IDs from swisstopo)
overrides.yaml        per-building facade/roof colour corrections (by EGID)
data/                 (git-ignored) raw downloads + work files
out/                  renders and comparison page
```
