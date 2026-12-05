# Roadmap – isometric Zürich

Goal: a zoomable, rotatable isometric map in the spirit of isometric.nyc / tiny.london /
basel.isomap.app. First the City of Zürich, from its textured 3D mesh (CC0). Thalwil, the
original test area, follows later once a suitable input exists (see Phase 1).

Vision beyond the static map: a **living city** like basel.isomap.app. Cars, bikes and
pedestrians move through the streets, and trams, buses, trains and lake boats run to the
real timetable. The drawn map stays the static base; everything that moves is a separate
layer in the viewer (Phase 5).

Work through the phases in order. Each phase ends with a **review gate**: look at the
result and decide before the next phase spends money. Tick boxes as tasks are done and
record decisions in the "Decisions" log at the bottom.

## Guiding principles

1. **Correct in 3D, not in the image.** Every building appears once per view direction
   (4–8×). Fixes go into `overrides.yaml` (colours, later material/roof type/description)
   so they apply to all directions. Image-level redraws (`refine_building.py`) are reserved
   for a few landmarks, at the very end.
2. **No AI spend before the plain render looks right.** Phases 1 and 2 are compute-only.
3. **One continuous image per direction.** The student draws each direction as one joint
   latent canvas (overlapping windows averaged at every denoising step). No independent
   tiles with visible seams.
4. **Fixed cameras.** One pinned azimuth per direction for the whole municipality (not
   `auto` per tile).
5. **Reproducible.** Everything is driven by `config.yaml` + `overrides.yaml`; every API
   call is logged to `out/runs.jsonl`.

---

## Phase 0 – Feasibility test ✅ (done, PR metaodi/isometric-zurich#2)

- [x] Pipeline for one tile: fetch → scene → render → stylize → compare
- [x] 2:1 dimetric vs. true isometric renders, depth / edges / class mask
- [x] OpenAI (`gpt-image-2.6-sunburst`) and Gemini (`gemini-nano-banana-2.1`) runs
- [x] Building-ID mask (EGID) and per-building colour overrides
- [x] Masked single-building redraw from a reference photo (works with OpenAI)

Key findings (details in README): camera must be 45° to the building grid (~55°), not to
north; both models keep large structures but reshuffle small houses; dark background →
invented lake; photo-based facade colour survives stylisation.

---

## Phase 1 – Whole municipality, plain render (no AI)

Goal: a zoomable "control map" of the City of Zürich for every candidate direction, rendered
on the exact frame lattice the teacher and student will later use. Method details:
[docs/teacher-student.md](docs/teacher-student.md).

**Pilot first:** run the whole chain (area → fetch → chunks → lattice → stitch → viewer) on
the quarter **Wollishofen** (4.3 km² land, ≈ 6.2 km² with edge band and lake strip; contains
the test tile `zh_wollishofen`, shore and slope). Scale to the whole city (≈ 88 km² land)
only once the pilot map looks right; that run is roughly 20× the pilot.

- [x] **Fix camera and resolution first** (2026-12-02: 2:1 dimetric, 0.345 m/px; elevation
      corrected to 30° on 2026-12-01, see decisions log;
      style `pixel_chunky_bright`; see decisions log) (Basel's lesson: changing them later means
      redrawing everything). Candidates: 30° elevation at 0.25 m/px (Basel, Toronto) vs. our
      26.565° (2:1) at 0.345 m/px. Render a test area in both before deciding.
- [x] **Input quality check:** Stadt Zürich publishes a textured 3D mesh (3D-Mesh 2025,
      CC0, 3D Tiles). Kanton Zürich / Thalwil: none found yet. Decision: develop the
      teacher/student pipeline on Stadt Zürich first (`mesh_index.py`, `build_mesh_scene.py`,
      test tile `zh_wollishofen`); for Thalwil, the LOD2 + DOP path or another source later.
- [x] **Area:** `pipeline/area.py` (2026-12-01). Boundary from the Stadt Zürich statistical
      quarters (WFS; `quartiere: [21]` for the pilot, `all` for the city) instead of
      swissBOUNDARIES3D: the quarters split the lake between the shore quarters, so the lake
      is cut out with VECTOR25 lakes (geo.admin). Render area = land + 150 m edge band +
      300 m lake strip. Output `data/work/areas/<name>/area.geojson` + `preview.png`.
- [x] **Fetch** (2026-12-01): `fetch.py --area NAME` and `mesh_index.py fetch --area NAME`
      take the render area from `area.py`, keep only items/tiles touching the polygon, and
      write one manifest per area (`data/raw/manifests/<area>.json`, `<area>_mesh.json`;
      tile runs write `tile_<name>.json`). `--dry-run` lists sizes first. Wollishofen:
      3.4 GB swisstopo (14 km tiles; LiDAR alone 2.1 GB) + 18 838 mesh tiles (1.36 GB).
- [x] **Scene chunks** (2026-12-01): `pipeline/chunks.py`. 500 m cells aligned in LV95
      (+ 75 m buffer), one origin per area (grid centre), global building IDs in
      `data/work/areas/<area>/buildings.json`. Each building belongs to the chunk holding
      its centroid; a chunk keeps the mesh faces of its own buildings plus all other faces
      whose centroid is in its core, so every face is in exactly one chunk. Mesh height
      offset pinned per area (no steps at chunk edges). Terrain is the mesh itself, so no
      separate 1 m terrain. Wollishofen: 38 chunks, ~40 s each (~20 min, 5.5 GB in
      `data/work`). Checked: neighbouring chunks share the frame and have no duplicate
      faces. Edge chunks reach past the fetched data (DEM filled by nearest, mesh tiles
      skipped) – harmless outside the render area, but the lattice must stay inside it.
      Per-chunk offset estimates range 45–52 m in forest/lake chunks, so pinning is needed.
- [x] **Camera per direction:** pin azimuths in `config.yaml` (`render.directions_deg`,
      2026-12-01). Zürich (main direction
      pinned 2026-12-02): grid-diagonal views 36° / 126° / 216° / 306° (diamond look) and
      grid-aligned views 81° / 171° / 261° / 351° (front-on look). Thalwil would be
      ≈ 10° / 100° / 190° / 280° and ≈ 55° / 145° / 235° / 325°.
- [x] **Frame lattice:** one global pixel lattice per direction; frames 1024×1024 at a
      768 px stride, moved by whole pixels only. Each frame gets colour, depth, edges,
      class mask and building-ID mask. Render deterministically (same frame = same bytes)
      and store a checksum per frame.
      Done 2026-12-01: `pipeline/lattice.py` (geometry, matches Blender's camera to the
      pixel) and `pipeline/frames.py` (`--list`, render, checksums in `frame.json`).
      Lattice origin fixed in LV95 for all areas (`render.lattice.origin_lv95`), so pilot
      frames stay valid for the whole city. Extra pass `render_depth_cm.png`: depth behind
      the lattice plane in 5 cm steps over a whole-metre base per frame (`depth_base_m`),
      comparable across frames. Wollishofen at
      36°: 82 frames, 2–11 chunks each. Test on 3 neighbouring frames: depth and building
      IDs identical in the 256 px overlaps, class ids differ on 0.05 % (edge pixels),
      colour by ~1/255 (denoiser); a repeat render is byte-identical. ~3.5 min per frame
      (chunk loading 1.5–3.5 min, colour ~40 s, data passes ~75 s) → ~5 h per direction;
      Full 36° run done (82 frames, 4 parts of ~20). (`use_persistent_data` ran out of
      memory.) Sped up on 2026-12-01: one texture atlas + one material per chunk instead of
      ~800 images (appending got slower with every ID already loaded: 0.8 s → 11.5 s for
      the 4th chunk). Now chunks load in 0–1 s and a frame takes 27–54 s (was 67–231 s);
      compared with the previous frames: colour mean |diff| 0.5/255 (JPEG re-encode), class
      / building ids / edges differ on ≤ 0.02 %, depth on 0.0001 %; repeat renders
      byte-identical. ~1 h per direction.
- [x] **Stitch** colour / mask / building-ID / edges into one large image per direction;
      build a tile pyramid (512 px WebP) and a minimal viewer with a direction switcher.
      Done 2026-12-01: `pipeline/stitch.py` → `mosaic/` (colour, mask, class ids, building
      ids, edges, `depth_m.tif`, `buildings.json` with EGID/pixels/bbox in lattice pixels,
      preview), XYZ tiles `tiles/{colour,mask}/` aligned to the global lattice (native
      zoom 7, so pilot tiles stay valid for the city), `out/<area>/viewer.html` (Leaflet,
      direction + layer switch, © swisstopo). Each pixel comes from the nearest frame
      centre. Wollishofen 36° (after the clipping fix below): 10240×7168 px, 37 % covered,
      3013 buildings, 401 tiles, ~1 min. Seam check: colour jump across stitch lines /
      elsewhere = 0.92 (horizontal), 1.00 (vertical), i.e. no visible seams. Depth behind
      the lattice plane 856–4054 m.
      **Clipping bug found by the stitch:** 24 of 82 frames came out empty although the
      area reaches into them. Cameras sat 3000 m in front of the lattice plane and clipped
      at 6000 m, so everything > 3 km behind the origin (SW Wollishofen at 36°: up to
      4.5 km) was cut off; `render_depth_cm` also saturated (camera depth > 3277 m).
      Fixed: `camera_distance_m` 20 km, per-frame check that all chunks lie inside the
      clip range, depth relative to the lattice plane with a per-frame base. Test on 3
      frames: the two formerly empty ones now show 40 % / 100 % content; in the overlaps
      building ids match except 0.02 %, depth matches to the 5 cm step except 0.03–0.05 %
      (silhouette pixels); 2–4 % differ by one 5 cm step (float32 at 20 km ≈ 2 mm).
      36° re-rendered and re-stitched on 2026-12-01: the map now fills the area outline
      (Entlisberg, Leimbach); old frames kept in `frames_clipped_3km/` for comparison.
- [x] **Per-direction stats:** occlusion share (roads, ground), number of frames. Frame
      and chunk selection now use each chunk's mesh footprint (occupied 25 m cells with
      their height range) instead of the chunk box: 36° 82 → 74 frames (the 8 dropped were
      all empty), at most 9 instead of 11 chunks per frame. Frames per direction: 36° 74,
      126° 74, 216° 71, 306° 70, 81° 75, 171° 67, 261° 69, 351° 69.
      The four diagonal directions are rendered and stitched (2026-12-02, after the atlas
      speed-up 14–24 s per frame, ~20–30 min per direction):

      | direction | frames | map px | covered | buildings | seam ratio h / v |
      |---|---|---|---|---|---|
      | 36° | 82 (before footprint selection) | 10240×7168 | 37 % | 3013 | 0.92 / 1.00 |
      | 126° | 74 | 11776×5632 | 40 % | 2996 | 0.97 / 0.98 |
      | 216° | 71 | 10240×6400 | 38 % | 3004 | 1.03 / 1.01 |
      | 306° | 70 | 11776×5632 | 39 % | 3003 | 1.00 / 0.94 |

      Occlusion (`pipeline/stats.py`, 2026-12-02): every visible ground/road pixel is put
      back into the world via its depth and marks a 1 m plan cell; targets are the land
      cells whose plan class is ground or road (156 ha open ground, 39 ha road; under
      building footprints excluded). Cells are either missed (51 % at 36°) or hit by the
      full 4–5 pixels, so 1 m measures real occlusion (2 m / 4 m cells count partly seen
      cells: 56 % / 65 %). Hidden ground is behind buildings and tree crowns.

      | directions | open ground seen | road seen |
      |---|---|---|
      | one (36° / 126° / 216° / 306°) | 49 / 45 / 43 / 46 % | 42 / 40 / 40 / 40 % |
      | two opposite (36+216 / 126+306) | 67 / 67 % | 60 / 58 % |
      | two neighbouring (best 36+306) | 61–67 % | 56–60 % |
      | three | 74–76 % | 67–69 % |
      | all four diagonals | 81 % | 73 % |

      Each further direction adds less (+18, +8, +5 points of open ground).
      Grid-aligned sample 81° (75 frames, 13 s per frame): alone 47 % open ground / 40 %
      road, i.e. no better along the streets than a diagonal. Added to the four diagonals
      it gains +2.8 / +2.4 points (83 % / 76 %); in place of 126° in a set of three it is
      slightly worse (74.4 % vs 75.0 %, road 67.1 % vs 67.9 %). (Suggestion before the
      gate was four diagonals; gate 1 chose all 8, results below.)

      All 8 directions (2026-12-02, after gate 1; 171°/261°/351° 13–16 s per frame, seam
      ratios 0.92–1.00):

      | direction | frames | open ground seen | road seen |
      |---|---|---|---|
      | 36° / 126° / 216° / 306° | 74 / 74 / 71 / 70 | 49 / 45 / 43 / 46 % | 42 / 40 / 40 / 40 % |
      | 81° / 171° / 261° / 351° | 75 / 67 / 69 / 69 | 47 / 49 / 43 / 54 % | 40 / 51 / 38 / 50 % |
      | four diagonals | | 81 % | 73 % |
      | four grid-aligned | | 83 % | 77 % |
      | all 8 | | 89 % | 82 % |

      The north–south views (171°, 351°) see the most road (Wollishofen's main streets
      run roughly N–S); the grid-aligned four beat the diagonals by 3–4 points.

**Review gate 1:** look at the plain maps. Decide: 4 or 8 directions, elevation,
resolution, input source. After this gate these are frozen.
**Passed 2026-12-02** on the Wollishofen pilot (diagonals 36/126/216/306 + 81° sample,
stats above): **all 8 directions** (36 + k·90 and 81 + k·90), **30° elevation**,
**0.345 m/px**, input Stadt Zürich 3D mesh 2025. Frozen from here on. All 8 directions of
the pilot are rendered and stitched (`out/wollishofen/viewer.html`).

---

## Phase 2 – Teacher: training pairs

Goal: ~350–400 checked render→drawing pairs plus ~20 held-out frames.
Budget ≈ $30–40 (GPT Image 2.6 at ~$0.06/call).

- [x] **Teacher choice on a few frames** (≤ 10 frames × candidates): GPT Image 2.6/2.5,
      Nano Banana 2.1, Gemini 3 Pro Image. Expected winner: GPT Image 2.6 (Basel, Toronto
      and our own test).
      Done 2026-12-02: 8 frames (`selections/teacher_choice`) × 4 models, 1 sample each,
      32 calls, ≈ $3.12 (estimates; prices still null). Contact sheets
      `selections/teacher_choice_{sheet,detail}.jpg` (`pipeline/teacher_sheet.py`).
      **Winner: GPT Image 2.6 (sunburst)**, the only one that draws real pixel art in every
      place type (outlines, flat 2–3 tones, trees as crowns); keeps the background and the
      open lake plain. Weak points: shift 1–2 px on every frame (others ≤ 0.3 px except
      2.5), zoom 2.9 % on a frame that is half background (306° r-003_c+012) and 0.4 %
      on two more; adds some tree crowns on meadows. GPT Image 2.5: dithered, turns the
      lake into a blue pattern with invented dots, zoom 5.6 % on the lake. Nano Banana
      2.1: mostly a filtered photo (flat share = render's, 0.09) and adds a train; the
      blue strip on 126° r-001_c-013 is the real Sihl (grey-brown in the mesh, water in
      the class mask), which GPT 2.6 drew as meadow (see the water check below). Gemini 3 Pro Image: posterised, few details; on the
      forest frame it shrank the image into a frame (zoom 7.3 %). All Gemini outputs
      sit within 0.2 px. Both Gemini models and GPT 2.5 copy the mesh tile seams on the
      open lake as hard colour patches (input problem for the lake handling, Phase 3).
      The first checks rejected everything (the render itself failed recall and flat
      share); GPT 2.6's 1–2 px shift is systematic, so the checks now undo it (below).
- [x] **Prompt rewrite: how to draw, never what.** Fidelity first (add/remove nothing, same
      pixel), flat colours with thin dark outlines, 2–3 tones per area, every area keeps its
      hue, no text. One allowed change: summer foliage on leaf-off trees. Remove all nouns
      (lake, SBB train, …) from `config.yaml`.
- [x] **Per-frame truth sentence** from the class mask, e.g. "WATER IN THIS VIEW: none."
- [x] **Water tint in the model input** (2026-12-02, `pipeline/model_input.py`,
      `stylize.water_tint`): water areas of the class mask that don't look like water in
      the render are mixed 70 % towards one water colour before upload. The Sihl is
      grey-brown in the mesh and GPT 2.6 drew it as meadow (water lost 1.0 on all 3
      river frames); with the tint 0.00–0.02, the river is drawn as water (4 calls,
      $0.24; `selections/water_tint_compare.jpg`). Tinting the lake too made it one flat
      blue without the lighter shallow-water band (user preferred the lake before), so
      each connected water area that is already ≥ 50 % water-coloured (the lake) stays
      as rendered (`keep_if_water_share`). Checked: lake inputs are byte-identical to the
      first run, river inputs to the tint test. The lake keeps its mesh tile-seam
      patches; handle them with the lake (Phase 3). The student must get the same input
      (`render_to_input`), see Phase 3.
- [x] **Frame selection** balanced over place types: old village core, low-rise residential,
      large modern blocks, rail/station, lake shore and lake, forest/parks, hillside
      vineyards/fields. Frames from all main directions.
      Tool done 2026-12-02: `pipeline/select_frames.py` gives every rendered frame a place
      type from its class and building-ID masks (open_lake, shore, forest_park,
      large_blocks, residential, open_ground, mixed; < 50 % visible = none) and picks
      round robin over types, least-used direction first, no overlapping windows in one
      direction; rail / old core by hand (`--include AZ:ID`). Wollishofen, 8 directions:
      577 frames → residential 159, forest_park 102, shore 45, open_lake 28, mixed 10,
      large_blocks 3, too empty 230. Teacher-choice set (`selections/teacher_choice`):
      8 frames, one per direction (residential ×2, one with the rail line; large blocks
      ×2; shore; forest; open lake; park).
      Training set (2026-12-02): Wollishofen alone gives only 86 frames that don't
      overlap within a direction (347 with content), and lacks old town, track field,
      large modern blocks and vineyards. Three more areas are rendered for it (config
      `areas`): `innenstadt` (quarters 11–14, 42, 51: old town, Limmat, lake front, main
      station and track field), `oerlikon` (115) and `hoengg` (101: hillside, vineyards,
      Limmat). `select_frames.py --areas …` selects over all areas; selections live in
      `out/selections/` and every frame carries its area. `--holdout K` picks the
      held-out frames first (no overlap with each other or with any training frame);
      training frames may share up to `--max-overlap` (0.25 = lattice neighbours).
      Rendered 2026-12-03: 2322 frames (Wollishofen 577, Innenstadt 523, Oerlikon 417,
      Höngg 805), ~20 s per frame; chunks outside the mesh coverage (2 in Höngg) are
      marked `empty.json` and skipped. Types retuned for the city: `dense` (built
      ≥ 45 %: old town, perimeter blocks), shore only from 15 % water (a river through
      town counts as its land type), large_blocks from 2500 px median building size.
      All frames: dense 301, residential 486, large_blocks 20, shore 191, open_lake 43,
      forest_park 359, mixed 27, too empty 895. **`selections/train_v1`**: 400 train
      (100 per area, 50 per direction; residential 83, dense 83, shore 82, forest_park
      82, open_lake 33, mixed 22, large_blocks 15) + 20 held out.
- [x] **Automatic checks** (`pipeline/checks.py`) against our own render data:
      position (≤ 1 px shift, ≤ 0.2 % zoom), structure (≥ ~87 % of depth edges drawn),
      water (class mask), colour per building (building-ID mask + render colour),
      trees (green where vegetation, no green elsewhere), photo-copy (flat-pixel share),
      text (OCR; `tesseract` needs approval to install). Up to 3 tries, then drop.
      Rewritten 2026-12-02: every measure is relative to the frame's own render, so the
      render passes its own checks. Global shift ≤ 4 px is measured (phase correlation
      of colour edges, soft mask) and undone, the aligned drawing goes to
      `teacher/aligned/`; residual ≤ 1 px. New measures: missing buildings (outline
      recall per building), invented outlines (worst 64 px cell, drawn-edge share minus
      the render's), water invented (worst 96 px cell, so scattered blue glass does not
      count) and water lost (class mask only: rivers are grey-brown in the mesh but must
      be drawn as water), trees relative to the render, photo-copy = correlation of fine
      texture with the render (replaces the flat share, which depended on content),
      colour per wall/roof part incl. grey parts turned colourful. Frames without
      structure (open lake, < 2 % edge pixels) skip position/zoom/structure.
      Not done: text (OCR needs `tesseract`, ask first; no text seen in the 32
      drawings, so only if it shows up). Retry loop: `pipeline/teacher_run.py` (draw,
      check, up to 3 attempts per frame, parallel workers, back-off on 429/5xx,
      resumable via `<frame>/teacher/status.json`, shared spending cap; tested offline
      with a fake API). Result on the 32 teacher-choice drawings: GPT 2.6 passes 5/8 –
      rejected for zoom 1.0 % (306°) and on all three frames with the Sihl (drawn as
      meadow or grey: water lost 1.0); Nano Banana fails photo-copy on 6/8 (0.36–0.55).
- [x] **Self-test of the checks:** damage good drawings on purpose (shift, zoom, delete/invent
      a block, grey water, orange roofs) and confirm the right check fires; tune thresholds
      in both directions.
      Done 2026-12-02: `pipeline/checks_selftest.py` on the 8 GPT 2.6 drawings (shift
      undone), 11 cases. Caught: shift 6 px 7/8, zoom 1 % 7/8, delete block 6/6, invent
      block 3/3, paint pond 7/7, grey water 2/2, orange buildings 6/6, brown trees 7/7,
      photo-copy 7/8; a 3 px shift passes after correction. The misses are the open-lake
      frame (nothing to register, no land). Thresholds set between the ok and damaged
      values (in `config.yaml` with the observed ranges); tight margin only for invented
      (ok ≤ 0.40, damaged ≥ 0.48) – recheck on the training set.
- [x] **Spending cap** in `stylize.py` (hard dollar limit per run), every call in `runs.jsonl`.
      Done 2026-12-02: `--max-usd` (default `stylize.budget.max_usd_per_run` = $5); each
      call is charged its real cost, or `est_usd_per_call` while prices are null (failed
      calls too); a call only starts if its estimate still fits. The plan (calls,
      estimate) is printed first, also with `--dry-run`. `runs.jsonl` gains
      `charged_usd`, `run_spent_usd` and the frame's `render_sha256`. `stylize.py --area
      A --selection S` draws lattice frames (teacher prompt, output
      `<frame>/teacher/<model>_<i>.png`); `--providers openai=MODEL …` compares several
      models per provider; `checks.py --area A --selection S` checks them.
- [x] **Teacher run `train_v1`** (`teacher_run.py --selection train_v1 --workers 4
      --retries 3`, GPT Image 2.6, cap $45). 2026-12-03: 718 calls, $44.73, ~$0.062 each.
      Stopped after 24 calls at 7 accepted and fixed false alarms: trees (lake-bed weed
      and mesh specks in the vegetation class; mint roofs counted as "green elsewhere"),
      water invented (teal roofs 0.56 → threshold 0.6), and zoom: forest and lake
      quadrants share no edges with the photo texture, so their phase correlation gives
      random shifts (peak ≤ 0.015) and zooms of 3–20 %. Zoom now uses only quadrants
      with peak ≥ 0.017 and within 12 px of the frame shift. `teacher_run.py --recheck`
      re-judges paid attempts for free. Result: 320 of 385 drawn frames accepted
      (residential 70/81, dense 61/80, large blocks 14/15, shore 70/80, forest/park
      61/80, open lake 26/33, mixed 18/22); remaining rejects mostly invented outlines,
      zoom, colour, position. Rest drawn with a $5 cap (53 calls, $3.30): **349/420
      accepted** (334/400 train, 15/20 held-out; 771 calls, $48.03 total). By type:
      residential 74/86, dense 67/86, large blocks 16/18, shore 77/85, forest/park
      67/85, open lake 28/36, mixed 20/24.
- [ ] Replaces `score.py` with the check metrics.

**Review gate 2:** contact sheets of accepted and rejected pairs. Is the style right?

---

## Phase 3 – Student and the first full direction

Goal: one direction of all of Thalwil drawn as one seamless image.
Budget ≈ $15–25 rented GPU (H100, hourly, e.g. Vast.ai/RunPod; prepaid credit only).

- [x] **Dataset export** (`pipeline/export_dataset.py --selection train_v1`, settings in
      config `dataset`) → `out/datasets/train_v1/` (1.3 GB, not in git), ai-toolkit layout
      `train|holdout/control|target/<stem>.png` + caption `.txt`, `manifest.json` with
      the render sha256 per example. 2026-12-03: 334 full + 67 half examples (20 % of
      training frames; drawing on one side of a random cut at 30–70 %, render with the
      red frame on the other), 20 held-out controls (15 with a teacher target). Control
      = `render_to_input` at full resolution, without the teacher's 0.5 pixelation.
      Caption: infill prompt with trigger word `zrhpx`, how to draw, never what.
- [ ] **Training setup:** ai-toolkit, Qwen-Image-2.1-Turbo (int8) + Turbo training adapter,
      LoRA rank 32, lr 1e-4, batch 1, 1024 px, ~3,000 steps, checkpoint every 500.
      Input convention: render with 2 px red frame + infill prompt (London/NYC), made
      with `model_input.render_to_input` (background + water tint) like the teacher input.
      Include some half-render/half-drawing inputs so the LoRA can extend finished areas.
      Prepared 2026-12-03 (not run yet): `pipeline/student_config.py --dataset train_v1`
      writes the ai-toolkit job (config `student`: base `Qwen/Qwen-Image-2.1-Turbo`, arch
      `qwen_image_2`, `assistant_lora_path` = `ostris/qwen_image_2_turbo_training_adapter`,
      qfloat8, 4 held-out samples at every save; `--steps 20 --name smoke` for a test).
      Runbook `docs/runpod.md` (JupyterLab in the browser: the local network only lets
      80/443 out, so no SSH), pod scripts `runpod/setup.sh` (installs ai-toolkit, stops
      if it lacks the arch / adapter key), `runpod/train.sh` and `runpod/pack.sh`. No ai-toolkit example
      for Qwen-Image-2.1 exists; arch and adapter follow Tiny London's model card, the
      key name follows ai-toolkit's Flux-schnell example.
      First pod 2026-12-03/04 (H100, network volume): ai-toolkit lives in `/root` (the
      volume refuses chmod). Loading the diffusers repo `Qwen/Qwen-Image-2.1-Turbo` as
      name_or_path leaves the fused MLP weights (`gate_up`) on meta: ai-toolkit fuses the
      split `gate_layer`/`proj` keys only on the single-file path. Fix: name_or_path =
      Comfy `qwen_image_2.1_turbo_bf16.safetensors`, extras = the diffusers repo,
      `turbo: true`, adapter with file name. Smoke run (20 steps) ok: scene in place,
      red frame gone, 3.7 s/step; caching the caption took 10 min (one file per image on
      the network volume). Full run (3,000 steps, ~3 h, ~$10) started 2026-12-04.
- [x] **Water class below lake level** (found 2026-12-04 on the step-500 samples: Höngg
      drawn flooded). The class raster sets water where `dem <= lake_level + 0.2`, but the
      Limmat flows away from the lake: the Höngg valley floor (395–400 m) and parts of the
      Innenstadt Limmat space are below 406 m. 99 % of Höngg's and 54 % of Innenstadt's
      water pixels are below lake level − 0.5 m. The water tint (model_input) then dyes
      streets and meadows blue, the teacher drew water, the student learns it: water tint
      > 10 % on 32 Höngg and 19 Innenstadt training frames (part of it the real rivers).
      Fix for `train_v2`: lake rule only at lake level / in the VECTOR25 lake polygons,
      rivers from LiDAR water only; rebuild Höngg + Innenstadt chunks, re-render masks of
      their selected frames, redraw the affected frames (~60–70 calls, ~$4, ask first),
      re-export, retrain. Check on `hoengg/az351/r+004_c+007` and the Limmat at the main
      station first.
      - 2026-12-04, rule (`build_scene.water_mask`, config `scene.water`): lake level only
        within 15 m of a VECTOR25 lake; LiDAR water (class 9) closed as before. LiDAR
        alone is not enough: on the Limmat in town (Bellevue → Platzspitz), the Sihl and
        the Schanzengraben the water points are sparse (gaps of 100–300 m). So they seed a
        fill (`river_fill`): connected terrain within 400 m of a seed, from 1 m below to
        0.3 m above the nearest seed's level, slope < 3 % (2.5 m-smoothed DEM). Seeds
        within 100 m of a lake don't count (they flooded Seefeld). Checked on mosaics of
        both areas: Limmat, Sihl, Schanzengraben continuous, Höngg valley floor and
        hillside dry (the slope limit removed fills along creek valleys). Lake chunks
        unchanged. Chunks with water lost: Höngg 14 of 54, Innenstadt 29 of 36,
        Wollishofen 1 (0.2 %), Oerlikon 0. Höngg + Innenstadt rebuilt.
      - Re-rendered the 157 selected frames that see a changed chunk (14–36 s each):
        render_color.png unchanged on all (same sha256), so the old drawings still fit
        their render; only masks and edges changed. The model input (water tint) changes
        on > 3 % of the image for 61 frames (51 train accepted, 8 train failed, 2
        held-out), > 10 % for 49. Those 61 are to be redrawn for train_v2.
      - Redrawn 2026-12-04 as selection `train_v2` (copy of train_v1; old drawings kept
        in `<frame>/teacher_v1/`, list in `out/selections/train_v2_redraw.json`): 54 of
        61 accepted, 7 failed (mostly `invented`); 88 billed calls, $5.48. train_v2:
        335 train + 15 held-out accepted (train_v1: 334 + 15). The worst case was the
        main station track field: drawn as a lake in v1, now tracks
        (`out/selections/train_v2_redraw_sheet.jpg`). The run hit the OpenAI credit
        limit midway; teacher_run.py counted those API errors as attempts. Fixed: only
        attempts with a drawing count, out-of-credit / bad key stops the run.
      - Exported `train_v2` (402 train examples incl. halves, 20 held-out, 15 with a
        target). Its job samples all 20 held-out frames at every save (same first 4
        as train_v1), so the checkpoint choice needs no second GPU session.
        Upload archive `data/work/upload_train_v2.tar`, 1355888640 bytes, sha256
        70c76eda7fa5c06a531eed28b79d71a441a8dfad7c151dbf8f61f4ab64503483.
      - 2026-12-05, trained `zrhpx_train_v2` (3,000 steps, same settings as v1; the
        RunPod credit ran out right after the run, the network volume kept the data).
        Fixed: `hoengg/az351/r+004_c+007` fails `water` at every step in v1 (valley
        floor flooded), passes at 3000 in v2 with the Limmat and the valley floor right
        (`data/work/student/hoengg351_v1_vs_v2.jpg`).
- [x] **Checkpoint choice** on the held-out frames: shift, edge recall vs. teacher, colour
      distance. Don't just take the last one.
      - 2026-12-04, first look at train_v1 (`pipeline/student_samples.py` on the 4
        training-time samples per step, 0–3000): style in place from step 500; colour
        distance to the teacher falls 69–76 (step 0) → 30–43 (500) → 29–38 (3000), best
        or near-best at 3000 on 3 of 4 frames. Shift ≤ 0.9 px, structure kept (rec/r ≥
        0.84). Edge F1 vs. teacher is not discriminative (step 0, i.e. the render
        copied, already 0.96). Gap to the teacher: detail_corr 0.27–0.36 vs. teacher
        0.05–0.16, the student keeps more photo texture; Oerlikon fails `photo-copy`
        and `water` (blue solar roofs, teacher 0.47 vs. student 0.60) at every step.
        The "airplane" on the Innenstadt frame is in the render itself, not invented.
        Forest frame: edge F1 drifts down 0.90 → 0.84–0.88 with more steps.
        Still to do: run 1500–3000 on all 20 held-out frames (15 with a teacher target).
      - 2026-12-05, train_v2 on all 20 held-out frames (`student_samples.py`, report in
        `data/work/student/zrhpx_train_v2/samples_report.txt`). Passing the teacher checks
        / mean colour distance to the teacher (15 frames):
        0: 0/20, 73.6 · 500: 5, 35.1 · 1000: 15, 38.6 · 1500: 14, 38.5 · 2000: 12, 31.9
        · 2500: 14, 34.9 · 3000: 13, 31.9. On the 4 frames shared with v1, step 3000:
        v1 2/4 passed, colour 33.3; v2 3/4, 31.3.
        **Chosen: `zrhpx_train_v2.safetensors` (step 3000)**, lowest colour distance (tied
        with 2000); pass counts 1000–3000 are within noise of each other (12–15). The
        remaining fails at 3000 are mostly checks that don't fit the student: Oerlikon
        `water` = blue solar roofs (the teacher has them too); `invented` on dense old
        town / Seefeld frames that look like the teacher; the lake-only Wollishofen frame
        (no teacher either) fails `zoom`/`position` for lack of structure. Seen by eye on
        the sheet: no flooded streets, no invented lakes. Still open: the student keeps
        more photo texture than the teacher (detail_corr 0.12–0.34 vs. 0.05–0.16).
- [ ] **Joint sampler** (`pipeline/draw.py`, the main build item, no public code):
      one latent per direction, 1024 windows at 768 stride, alternate steps shifted 384 px,
      tent-weighted averaging; blocks of ~3072 px in dependency waves with pinned neighbour
      margins (RePaint). Per-step latent checkpoints, atomic writes, refuse to run on a
      missing or mismatched frame (checksum). Watch for the VAE dark-rim artefact at canvas
      edges.
      - 2026-12-05, written (`pipeline/draw.py`, settings config `draw`, not run on a GPU
        yet). Model calls go through ai-toolkit's own Qwen-Image-2.1 code (same commit
        as training): each window's control crop goes into the Qwen3-VL prompt encoding
        (vision tokens) and in as condition latents, so both are cached per window
        position; Turbo's fixed 8-step schedule, Euler, no CFG; the LoRA is merged into
        the bf16 weights (scale alpha/rank = 1, no training adapter, like the training
        samples). Latent cell = 16 px, 64 channels. Blocks in 4 parity waves (blocks of
        one wave never touch, so a wave could run on several GPUs); context margin 768
        px, finished cells pinned with RePaint (clean latent re-noised to the current
        sigma, same per-cell noise everywhere), a 256 px ramp blends the block into its
        neighbours. Windows 1024/768, shifted by 384 on odd steps, tent-weighted.
        Control per window = the training convention (render_to_input, red frame on the
        window border); the half-drawing inputs the LoRA also learned are not used yet.
        Checksums are checked at `plan` (locally), the pod only gets the control canvas
        (sha256 in run.json) and refuses a changed one or a second LoRA on one canvas.
        Dark rim: 256 px background padding around the canvas, decode in 2048 px tiles
        with 256 px overlap, centre crops only.
        Wollishofen az036: canvas 9984 x 7680 px, 12 blocks (waves 4/4/2/2), 2,628
        window calls + 609 prompt encodings, estimate ~0.4 GPU-h (~$1). Upload archive
        `data/work/upload_draw_wollishofen.tar` (run dir, draw.py, runpod/, LoRA v2),
        209756160 bytes, sha256
        99bb3be12af28a961171f49a6ddaf53067d28eec9803fb842b45180cd57d324f.
        Next: one-block test on the pod, then the whole canvas.
- [ ] **Seam test:** colour-jump ratio across block borders vs. elsewhere (target ≈ render's
      own ratio, ~1.0).
- [ ] **Lake handling:** water check on the result; paint out anything drawn on open water,
      or draw only a shore band and fill the open lake procedurally.
- [ ] Draw the main direction (lake side, looking uphill), stitch → pyramid → viewer.

**Review gate 3:** quality of a whole direction. Good enough to repeat?

---

## Phase 4 – Corrections, all directions, viewer

- [ ] **Review pass:** list buildings that look wrong (EGID via `buildings.json` /
      `render_building_ids.png`).
- [ ] **Corrections in 3D** via `overrides.yaml` (colour now; later `material`, `roof_type`).
      The student redraws from the render, so a correction reaches every direction after
      re-rendering and re-drawing only the affected blocks.
- [ ] Optional facade-colour sources: own photos, Mapillary (⚠ CC BY-SA, check licence first).
- [ ] Draw the remaining directions with the same LoRA (Basel: trained on 4 main directions,
      diagonals worked too).
- [ ] Landmark pass only where still needed: `refine_building.py` (teacher) per direction.
- [ ] Viewer: pan / zoom / rotate (8 steps), hard pixels when zoomed, attribution
      "© swisstopo" + "Built with Qwen" + other sources.
- [ ] Hosting: 512 px WebP tiles in object storage / Cloudflare (watch file-count limits),
      not in git.
- [ ] Moving traffic, timetable vehicles and day/night: see Phase 5.

---

## Phase 5 – Living map: traffic and timetable (vision)

The static drawing is the base layer. Everything that moves is drawn on top in the viewer,
so the expensive drawing is never repeated for it. Basel did it the same way: vehicles
"simulated, not counted", public transport "nach dem Fahrplan", ships from AIS positions,
all added after the drawing was finished.

- [ ] **Empty streets in the base drawing.** The mesh texture has parked and driving cars,
      trams and boats baked in (README). A map with its own moving traffic must not also
      show frozen vehicles. Decide how to remove them: in the teacher prompt and checks (so
      the student learns empty streets), or as a cleanup pass on the finished drawing.
      Basel did a cleanup pass: 446 teacher calls ($25 of $107), removing vehicles in all
      8 directions, then filling road/water, then sharpening (order matters, otherwise
      repeat work). See open questions: this may affect the current student run.
- [ ] **Network geometry in LV95.** Road, path and cycle network (swissTLM3D or OSM),
      tram and rail tracks, bus routes, ZSG boat routes on the lake and the Limmat. Project
      each line into every frame with the same camera as the render, so a vehicle at an
      LV95 point lands on the right pixel in all 8 directions.
- [ ] **Occlusion.** Use the per-frame depth we already store: a vehicle behind a building
      is hidden. Export a compact depth (or "in front of" mask) per tile for the viewer.
- [ ] **Sprites.** Small pixel sprites in the map's style: car, delivery van, bike,
      pedestrian, Cobra tram, Flexity tram, bus/trolleybus, S-Bahn, ZSG boat. Each needs
      views for the 8 map directions × its own heading (e.g. 8 headings, snapped to the
      street direction). Draw them once (teacher or by hand), keep them in git as an atlas,
      not per tile.
- [ ] **Timetable vehicles.** Trams, buses, S-Bahn and boats from the open timetable
      (opentransportdata.swiss: GTFS static; GTFS-RT for delays later). Interpolate each
      trip between stops along its route shape; a small scheduled job prepares a compact
      feed per day so visitors don't hit the source directly (Basel: Cloudflare free tier).
- [ ] **Simulated traffic.** Cars, bikes and pedestrians as random agents on the network,
      density weighted by road class and time of day (optionally calibrated with Stadt
      Zürich's open traffic counts). Plausible, not real: label it as simulated.
- [ ] **Day/night.** Follow the sun over Zürich: darker tint at night, street lamps and
      windows lit, warm light at dawn/dusk. Needs a light mask per tile (windows, lamps),
      possibly a second student pass.
- [ ] **Performance.** Canvas overlay over the tile viewer; only simulate what is on
      screen (plus a margin); cap agent counts per zoom level; animation and sound optional
      in the menu.
- [ ] Optional: weather (MeteoSchweiz), Limmat flow and lake temperature (open data), park
      life, sound.

**Review gate 5:** one quarter (Wollishofen: tram 7, buses, S-Bahn, lake boats, quiet
streets) animated in all 8 directions before the whole city.

---

## Open questions

- 4 or 8 directions? (Gate 1)
- Final pixel density: 0.345 m/px (≈ 29 px per 10 m house) or coarser for a chunkier look?
- Teacher: GPT Image 2.6 chosen 2026-12-02 on 8 frames; confirm at gate 2 on the full set.
- Qwen Research License (student weights) is non-commercial only; fine for a fan project,
  relevant if the map is ever used commercially.
- Licence of the final map (depends on sources: swisstopo OGD is fine; Mapillary CC BY-SA
  would impose share-alike).
- Where do outputs live once the environment is local (keep `out/` out of git)?
- Frozen vehicles from the mesh texture (Phase 5): remove them already in the teacher
  drawings and training set (affects the running student) or in a cleanup pass afterwards
  (Basel: ~25 % of the total cost)?
- Lake strip width (300 m) and edge band (150 m): check against the first stitched pilot map.

## Decisions log

| date | decision | why |
|---|---|---|
| 2026-11-30 | Camera azimuth 45° to the building grid, not to north | front-on boxes otherwise |
| 2026-11-30 | Light grey input background + explicit prompt sentence | dark background was turned into lake |
| 2026-11-30 | Building IDs = EGID (fallback gml:id) | official ID, look-up on map.geo.admin.ch |
| 2026-11-30 | Gemini key via `x-goog-api-key` network secret | Bearer only works on the OpenAI-compatible endpoint |
| 2026-12-01 | Corrections primarily in 3D (`overrides.yaml`), image redraws only for landmarks | multiple view directions |
| 2026-12-01 | Phase 1 pilot on Wollishofen (quarter 21), then the whole city | find lattice/chunk/stitch errors in minutes, not days; ≈ 1/20 of the city |
| 2026-12-01 | Area boundary from Stadt Zürich quarters, lake cut out with VECTOR25 lakes; 150 m edge band, 300 m lake strip | quarter polygons include their lake share; band > frame overlap (≈ 88 m) |
| 2026-12-01 | Scene chunks 500 m (+75 m buffer), building owned by the chunk of its centroid, faces split by owner/centroid | no duplicated or missing faces at chunk edges; buildings never cut |
| 2026-12-01 | Mesh height offset pinned per area (Wollishofen 47.42 m) instead of estimated per chunk | per-chunk estimates differ by up to 0.1 m (noise), the geoid only ~5 cm |
| 2026-12-02 | Teacher test on `zh_wollishofen` (mesh): GPT Image 2.6 (sunburst) with the technique-only prompt, 3 drawings | building-exact, no invented water, ≤ 1 px shift / ≈ 0.1 % zoom, hue kept (< 4°); style = flat illustration with outlines |
| 2026-12-02 | Style `pixel_chunky_bright`; teacher input shrunk ×0.5 and re-enlarged | user choice after style tests; best alignment |
| 2026-12-02 | Scale 0.345 m/px (1024 px ≈ 353 m) | user choice: more detail than 0.5 m/px, still chunky |
| 2026-12-02 | Projection 2:1 dimetric (26.565°) | clean 2:1 stair-step lines for the pixel look |
| 2026-12-01 | Frame lattice anchored at a fixed LV95 origin (2683000/1247000) for all areas; directions pinned 36/126/216/306 + 81/171/261/351 | pilot frames reusable for the whole city; Basel: changing the lattice means redrawing |
| 2026-12-02 | Gate 1: all 8 directions, 30° elevation, 0.345 m/px, Stadt Zürich mesh; frozen | user decision; the stats suggested 4 diagonals (81° adds +2.4 points of road to them) |
| 2026-12-01 | One texture atlas per mesh chunk; frames selected by mesh footprint | appending ~800 images per chunk was quadratic in Blender (minutes per frame); footprint drops frames that see nothing |
| 2026-12-01 | Cameras 20 km in front of the lattice plane, clip at 40 km; depth stored relative to the lattice plane with a per-frame base | 3 km cut off the far side of Wollishofen; plane offsets of the city stay within ±8 km in every direction |
| 2026-12-01 | Stitch: nearest-frame-centre ownership; XYZ tiles aligned to the global lattice, native zoom 7, colour WebP q90 / mask lossless, empty tiles not written | no blending needed (seam ratio ≈ 1); tiles reusable when the area grows to the city |
| 2026-12-01 | Dimetric elevation 30° instead of 26.565° (supersedes the line above) | lines at 45° to the view climb sin(el) px/px: 26.565° gave 2.24:1, 30° gives exact 2:1 (checked against Blender); same as Basel/Toronto. Style re-confirmed on `zh_wollishofen` at 30° (3 GPT Image 2.6 calls, `pixel_chunky_bright`): same look; shift 1.4–2.4 px (26.565°: 2.0), zoom ≤ 0.005 % (0.12 %), depth-edge recall 0.59–0.62 (0.63), flat share 0.22–0.24 (0.16), hue 5–7° (4°) |
| 2026-12-02 | Main azimuth 36° for Zürich (other directions 36 + k·90°, 81 + k·90°) | 45° to the street grid, lake side; auto flipped on larger tiles |
| 2026-12-02 | Start with Stadt Zürich (textured 3D mesh, CC0) instead of Thalwil | the mesh input matches Basel/London/Toronto; Thalwil has none |
| 2026-12-02 | Teacher: GPT Image 2.6 (sunburst), after 8 lattice frames × 4 models | only real pixel art in all place types; Gemini models filter/posterise the photo; GPT 2.5 dithers and patterns the lake. Its 1–2 px shift is to be corrected, not rejected |
| 2026-12-02 | Checks relative to the frame's own render; teacher shift ≤ 4 px is undone, not rejected; water truth = class mask | absolute thresholds failed the render itself; GPT 2.6 shifts 1–2 px every time; the Sihl looks grey-brown in the mesh |
| 2026-12-02 | Water tint (70 % towards one water colour) on water areas that don't look like water, in every model input; the lake stays as rendered | rivers look grey-brown in the mesh and were drawn as meadow; a tinted lake lost its shallows (user preferred the untinted lake) |
| 2026-12-03 | Zoom only from quadrants with a clear correlation peak; `--recheck` re-judges paid attempts | forest/lake texture gave random quadrant shifts: 276 → 320 accepted without new calls; self-test unchanged except 2 half-background frames |
| 2026-12-03 | Trees judged only where the render is green; green on roofs reported only | lake-bed weed and mint roofs failed good drawings |
| 2026-12-03 | Place type `dense` (built ≥ 45 %), shore from 15 % water, large blocks from 2500 px | with 5 % water the whole Innenstadt counted as shore; 4000 px matched < 1 % of frames |
| 2026-12-03 | Student control at full resolution, no teacher pixelation; half examples are extra, not replacing full ones | the student draws from the plain render; every accepted frame keeps its full example |
| 2026-12-02 | Training frames from 4 areas (Wollishofen + Innenstadt, Oerlikon, Höngg), 8 directions; held-out frames never overlap training frames | Wollishofen alone has 86 non-overlapping frames and no old town, track field, large blocks or vineyards |
| 2026-12-02 | `chunks.py --prune` for new areas | disk: 62 GB free; texture copies, Blender backups and the unused orthophoto are ~60 % of a chunk |
| 2026-12-02 | Hard spending cap per `stylize.py` run ($5 default) with per-call estimates while prices are unknown | CLAUDE.md: no paid run beyond what was asked; a failed loop must not burn money |
| 2026-12-04 | Vision: living map (Phase 5) with simulated cars, bikes, pedestrians and timetable trams, buses, trains, boats as a viewer layer over the static drawing | user wish, inspired by basel.isomap.app; a separate layer keeps the expensive drawing untouched |
| 2026-12-01 | Adopt the teacher/student method (GPT Image 2.6 teacher → Qwen-Image-2.1-Turbo LoRA, joint latent per direction) | Basel/London/Toronto: consistent, seamless, ≈ $100 for a whole city; see docs/teacher-student.md |
