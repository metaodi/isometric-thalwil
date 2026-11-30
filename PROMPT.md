# Goal
Produce ONE test tile of an isometric, SimCity-style pixel-art map of Thalwil (Canton Zurich, Switzerland),
as a feasibility test for a full town map (similar to isometric-nyc / tiny.london / basel.isomap.app).
The pipeline must be scripted and reproducible so it can later scale to ~300 tiles.

# Test area
- Centre: Bahnhof Thalwil, approx. WGS84 47.2953 N, 8.5647 E. Convert to LV95 (EPSG:2056) with pyproj
  and confirm the result lands on the station before continuing.
- Extent: 250 m × 250 m in plan, plus a 50 m buffer on all sides (used only for rendering context, cropped later).
- This area includes lake shore, railway, the Gotthardstrasse and the start of the hillside — deliberately
  a hard case (terrain slope + water + rail).

# Data (all swisstopo open data, via the STAC API at https://data.geo.admin.ch/api/stac/v0.9/)
Look up the exact collection IDs and asset names via the API before downloading; my best guesses:
- ch.swisstopo.swissbuildings3d_3_0  → 3D buildings with roofs (pick the format that is easiest to mesh: CityGML, DXF or GDB)
- ch.swisstopo.swissalti3d           → terrain DEM, 0.5 m
- ch.swisstopo.swissimage-dop10      → orthophoto 10 cm (used for roof/ground colours)
- ch.swisstopo.swisssurface3d        → classified LiDAR, ONLY if needed to place trees (class 3/4/5 vegetation)
Keep raw downloads in data/raw/, never modify them. Attribution: "© swisstopo".

# Pipeline (Python; use Blender headless via bpy for rendering if available, otherwise trimesh + pyrender)
1. fetch.py      – download only the tiles intersecting the bbox (+buffer).
2. build_scene.py – terrain mesh from DEM, buildings from swissBUILDINGS3D, orthophoto draped on terrain
                    AND projected onto roofs; flat blue-ish plane for the lake at lake level (406 m a.s.l.).
                    Trees: simple cones/spheres from LiDAR vegetation points (optional, keep crude).
3. render.py     – ORTHOGRAPHIC camera, classic 2:1 pixel-art dimetric projection
                    (elevation ≈ 30° / 2:1 pixel ratio, azimuth 45°; also produce one true-isometric
                    35.264° variant for comparison). View from the lake side looking uphill (camera south-east
                    of Thalwil looking north-west is wrong — work out the azimuth so the lake is in the
                    foreground and the slope rises away from the viewer).
                    Outputs at 1024×1024:
                      out/render_color.png   (textured render)
                      out/render_depth.png   (normalised depth)
                      out/render_edges.png   (line drawing / normals-based edges)
                      out/render_mask.png    (classes: building / roof / road / water / vegetation / ground)
   → STOP here and show me the renders before spending money on image generation.
4. stylize.py    – send render_color.png (plus edges/depth if the API accepts multiple reference images)
                    to an image-editing model with a style prompt, e.g.:
                    "Redraw this exact scene as clean isometric pixel art in the style of SimCity 2000 /
                     classic 90s city builders. Keep every building's position, footprint, height and roof
                     shape exactly. Keep the railway, streets, lake shore and trees where they are.
                     Swiss lakeside town: pitched tiled roofs, white and pastel facades, red-and-white SBB
                     train at the station, lake in calm blue with subtle pixel dithering. No text, no people
                     labels, no perspective distortion, no vignette."
                    Run TWO models on the same input and save all outputs side by side:
                      A) OpenAI GPT-Image (latest 2.x edit endpoint) – env var OPENAI_API_KEY
                      B) Google Gemini image model "Nano Banana" (latest version) – env var GEMINI_API_KEY
                    Check each provider's current docs for the exact model IDs; do not hardcode guesses.
                    3 samples per model. Log prompt, model ID, seed (if any), cost and latency to out/runs.jsonl.
5. compare.html  – a simple local page showing render vs. each stylized output, with a slider overlay
                    (render ↔ output) so I can judge how faithfully geometry is preserved.

# Constraints
- Keep all coordinates in LV95 internally.
- Everything configurable in one config.yaml (bbox, tile size, projection angles, prompt, models).
- Write a short README with how to run each step and what I learned about the data (gaps, quirks).
- Ask me before installing anything system-wide (e.g. Blender); prefer a venv / uv.
- Do not commit API keys or the raw data.

# What I want to learn from this test
1. Is swissBUILDINGS3D + orthophoto good enough as a control image, or would Google 3D tiles be needed?
2. How well does each model preserve geometry vs. invent buildings?
3. How bad is the slope/occlusion problem at this projection angle?
4. Rough cost per tile → extrapolate to the whole municipality (~5.5 km²).
