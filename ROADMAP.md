# Roadmap – isometric Thalwil

Goal: a zoomable, rotatable isometric pixel-art map of the whole municipality of Thalwil,
in the spirit of isometric.nyc / tiny.london / basel.isomap.app, built from swisstopo open data.

Work through the phases in order. Each phase ends with a **review gate**: look at the
result and decide before the next phase spends money. Tick boxes as tasks are done and
record decisions in the "Decisions" log at the bottom.

## Guiding principles

1. **Correct in 3D, not in the image.** Every building appears once per view direction
   (4–8×). Fixes go into `overrides.yaml` (colours, later material/roof type/description)
   so they apply to all directions. Image-level redraws (`refine_building.py`) are reserved
   for a few landmarks, at the very end.
2. **No AI spend before the plain render looks right.** Phases 1 and 2 are compute-only.
3. **One continuous image per direction.** Generate in overlapping screen-space windows,
   stitch, serve as a zoom pyramid. No independent tiles with visible seams.
4. **Fixed cameras.** One pinned azimuth per direction for the whole municipality (not
   `auto` per tile).
5. **Reproducible.** Everything is driven by `config.yaml` + `overrides.yaml`; every API
   call is logged to `out/runs.jsonl`.

---

## Phase 0 – Feasibility test ✅ (done, PR metaodi/isometric-thalwil#2)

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

Goal: a zoomable "control map" of all of Thalwil for every candidate direction, to judge
occlusion and choose 4 vs. 8 directions.

- [ ] **Area:** load the municipal boundary from swissBOUNDARIES3D (STAC), add a buffer,
      include a strip of lake in front of the shore.
- [ ] **Fetch:** extend `fetch.py` to take a polygon/bbox from the boundary instead of a tile
      centre; one manifest per area (the current single `manifest.json` gets overwritten).
      Expect ~3 GB raw data → best done in a local environment.
- [ ] **Scene chunks:** split the scene into chunks (e.g. 500 m), terrain at 1 m (0.5 m near
      the camera-facing detail is not needed at 0.345 m/px), buildings/trees per chunk.
      All chunks share one LV95 local origin for the whole municipality.
- [ ] **Camera per direction:** pin azimuths in `config.yaml`:
      grid-diagonal views ≈ 10° / 100° / 190° / 280° (diamond look) and
      grid-aligned views ≈ 55° / 145° / 235° / 325° (front-on look).
      Same elevation (26.565°) and scale (0.345 m/px) for all.
- [ ] **Screen-space windows:** compute the projected bounding box of the area per direction,
      split into 1024×1024 windows with overlap (e.g. 128 px), render each window with
      ortho camera shift (only the chunks visible in that window are loaded).
- [ ] **Stitch** colour / mask / building-ID / edges into one large image per direction;
      build a tile pyramid (DZI or XYZ) and a minimal viewer page with a direction switcher.
- [ ] **Per-direction stats:** occlusion share (roads, ground) and number of windows.
- [ ] **Fix quirks:** tile-aware water handling (lake plane per chunk), building centroid
      filter → assign each building to exactly one chunk.

**Review gate 1:** look at all 8 plain maps. Decide: 4 or 8 directions? Elevation angle?
Pixel density?

---

## Phase 2 – Style pilot with seams

Goal: a stitched, seamless 2×3 window patch in the final style, and a model decision.

- [ ] **Tile-aware prompt:** mention lake/railway only where the window contains them
      (from class mask / scene info).
- [ ] **Seam handling:** generate windows in a fixed order; each new window gets the already
      generated overlap from its neighbours as fixed content (mask edit: overlap kept,
      rest generated), then composite with feathering. Reuse the mask logic from
      `refine_building.py`.
- [ ] **Model comparison on the same patch:** OpenAI vs. Gemini vs. a fine-tuned
      Qwen-Image-Edit + LoRA (train on ~40 best render→stylised pairs from OpenAI).
      Criteria: geometry fidelity (building-ID overlap), style consistency, seams, cost/time.
- [ ] **Better metric:** per-building check using the ID mask (is a building present at its
      position in the output?) – replaces the weak `score.py` edge metric.
- [ ] **Cost model:** fill provider prices into `config.yaml`; extrapolate to
      windows × directions × attempts.

**Review gate 2:** pick the model and style; confirm budget.

---

## Phase 3 – One direction complete

- [ ] Stylise all windows of the main direction (lake side, looking uphill).
- [ ] Stitch → pyramid → viewer.
- [ ] Review pass: list buildings that look wrong (EGID from `buildings.json` /
      `render_building_ids.png`).
- [ ] Corrections via `overrides.yaml` (colour, material, roof type, short description);
      regenerate only the windows that contain the corrected buildings.
- [ ] Extend overrides schema: `material` (wood slats, brick, plaster, glass), `roof_type`,
      `description` → fed into the prompt of the windows containing the building.
- [ ] Optional data sources for facade colours: own photos, Mapillary
      (⚠ CC BY-SA – check licence implications first), cantonal 3D/oblique imagery
      (check Kanton Zürich availability).

**Review gate 3:** is the quality good enough to repeat for the other directions?

---

## Phase 4 – All directions + viewer

- [ ] Run the remaining directions (same overrides, same model).
- [ ] Landmark pass: hand-picked buildings (church, station, municipal hall, lido) with
      `refine_building.py` per direction if still needed.
- [ ] Viewer: pan / zoom / rotate between directions, attribution "© swisstopo",
      plus credits for any other sources.
- [ ] Hosting: pyramids in object storage (not in git), static viewer.
- [ ] Optional extras (Basel-style): trains along the timetable, lake boats, day/night.

---

## Open questions

- 4 or 8 directions? (Gate 1)
- Final pixel density: 0.345 m/px (≈ 29 px per 10 m house) or coarser for a chunkier look?
- Which style model? (Gate 2)
- Licence of the final map (depends on sources: swisstopo OGD is fine; Mapillary CC BY-SA
  would impose share-alike).
- Where do outputs live once the environment is local (keep `out/` out of git)?

## Decisions log

| date | decision | why |
|---|---|---|
| 2026-11-30 | Camera azimuth 45° to the building grid, not to north | front-on boxes otherwise |
| 2026-11-30 | Light grey input background + explicit prompt sentence | dark background was turned into lake |
| 2026-11-30 | Building IDs = EGID (fallback gml:id) | official ID, look-up on map.geo.admin.ch |
| 2026-11-30 | Gemini key via `x-goog-api-key` network secret | Bearer only works on the OpenAI-compatible endpoint |
| 2026-12-01 | Corrections primarily in 3D (`overrides.yaml`), image redraws only for landmarks | multiple view directions |
