# isometric-thalwil

Feasibility test for an isometric, SimCity-style pixel-art map of Thalwil (ZH),
built from swisstopo open data. Data © swisstopo.

**Status:** steps 1–3 (fetch → scene → renders) and the comparison page are done.
`stylize.py` is written but has **not** been run yet, so no API money has been spent.

## Setup

No system-wide installs. Everything lives in a uv venv, and Blender comes from the
`bpy` wheel on PyPI (bpy 5.3 for Python 3.13):

```bash
uv venv .venv && source .venv/bin/activate
uv pip install pyproj requests pyyaml numpy scipy pillow rasterio shapely pyogrio \
               "laspy[lazrs]" mapbox-earcut lxml trimesh OpenEXR bpy
```

All settings are in `config.yaml`: tile, data sources, scene, camera, prompt and models.

## Steps

| step | command | output |
|---|---|---|
| 1 fetch | `python pipeline/fetch.py` | `data/raw/<source>/…`, `data/raw/manifest.json` |
| 2 scene | `python pipeline/build_scene.py` | `data/work/<tile>/scene.blend` + intermediates |
| 3 render | `python pipeline/render.py` | `out/<tile>/<projection>/render_*.png`, `camera.json` |
| 4 stylize | `python pipeline/stylize.py --tile bahnhof --projection dimetric` | `out/<tile>/<proj>/stylized/*.png`, `out/runs.jsonl` |
| 5 compare | `python pipeline/make_compare.py` → open `out/compare.html` | slider page |

Step 4 needs `OPENAI_API_KEY` / `GEMINI_API_KEY` in the environment and network access to
`api.openai.com` and `generativelanguage.googleapis.com`. Use `--dry-run` to resolve the
model IDs without generating images.

To render another tile, pass a centre: `--center E N --name <tile>` (LV95). This works for
`build_scene.py` and `render.py`. Example (the shore variant below):
`--center 2685277 1238967 --name bahnhof_shore`.

Render outputs per projection (`dimetric` = 2:1 at 26.565°, `isometric` = 35.264°):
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

## Layout

```
config.yaml           all settings
pipeline/common.py    config + tile geometry (LV95)
pipeline/fetch.py     STAC lookup + download
pipeline/build_scene.py  data prep + Blender scene
pipeline/render.py    orthographic renders + depth/edges/mask + occlusion stats
pipeline/stylize.py   OpenAI / Gemini image edits, logs to out/runs.jsonl
pipeline/make_compare.py  writes out/compare.html
data/                 (git-ignored) raw downloads + work files
out/                  renders and comparison page
```
