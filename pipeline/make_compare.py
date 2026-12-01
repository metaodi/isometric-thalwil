"""Step 5 – write out/compare.html: render vs. stylised outputs with a slider.

Scans out/<tile>/<projection>/ for renders and stylized/*.png, embeds the list
in a self-contained HTML page (relative image paths, works from file://).
Re-run after stylize.py to pick up new outputs.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import load_config  # noqa: E402

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Thalwil tile compare</title>
<style>
:root { --bg:#f4f3ef; --fg:#1d1d1f; --muted:#6b6b70; --line:#d9d7d0; --accent:#c8102e; --panel:#fff; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {
  --bg:#17181b; --fg:#ececec; --muted:#9a9aa2; --line:#2e3036; --panel:#1f2125; } }
:root[data-theme="dark"] { --bg:#17181b; --fg:#ececec; --muted:#9a9aa2; --line:#2e3036; --panel:#1f2125; }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--fg); font:15px/1.45 system-ui, sans-serif; }
main { max-width:1100px; margin:0 auto; padding:20px 16px 48px; }
h1 { font-size:20px; margin:0 0 4px; } p.sub { color:var(--muted); margin:0 0 16px; }
.controls { display:flex; flex-wrap:wrap; gap:12px; align-items:end; margin-bottom:12px; }
label { display:flex; flex-direction:column; font-size:12px; color:var(--muted); gap:4px; }
select { font:inherit; padding:6px 8px; border:1px solid var(--line); border-radius:6px; background:var(--panel); color:var(--fg); }
.check { flex-direction:row; align-items:center; gap:6px; font-size:14px; color:var(--fg); }
.stage { position:relative; width:100%; max-width:1024px; aspect-ratio:1; background:#26282f;
  border:1px solid var(--line); border-radius:8px; overflow:hidden; user-select:none; touch-action:none; }
.stage img { position:absolute; inset:0; width:100%; height:100%; object-fit:contain; image-rendering:pixelated; }
#top { clip-path: inset(0 0 0 50%); }
#edges { mix-blend-mode:multiply; opacity:.0; pointer-events:none; }
.bar { position:absolute; top:0; bottom:0; left:50%; width:2px; background:var(--accent); pointer-events:none; }
.tag { position:absolute; top:8px; padding:2px 8px; border-radius:4px; background:rgba(0,0,0,.6); color:#fff; font-size:12px; }
#tagL { left:8px; } #tagR { right:8px; }
input[type=range] { width:100%; max-width:1024px; margin:10px 0; accent-color:var(--accent); }
.meta { font:12px/1.5 ui-monospace, monospace; color:var(--muted); white-space:pre-wrap; max-width:1024px; }
.note { color:var(--muted); font-size:13px; max-width:1024px; }
</style></head><body><main>
<h1>Thalwil – render vs. stylised</h1>
<p class="sub">Drag on the image or use the slider. Left = base, right = comparison. © swisstopo data.</p>
<div class="controls">
  <label>Tile <select id="tile"></select></label>
  <label>Projection <select id="proj"></select></label>
  <label>Left (base) <select id="left"></select></label>
  <label>Right <select id="right"></select></label>
  <label class="check"><input type="checkbox" id="edgeChk"> overlay render edges on both</label>
</div>
<div class="stage" id="stage">
  <img id="bottom" alt="">
  <img id="top" alt="">
  <img id="edges" alt="">
  <div class="bar" id="bar"></div>
  <span class="tag" id="tagL"></span><span class="tag" id="tagR"></span>
</div>
<input type="range" id="slider" min="0" max="100" value="50" aria-label="split position">
<div class="meta" id="meta"></div>
<p class="note" id="empty"></p>
</main>
<script>
const DATA = __DATA__;
const $ = id => document.getElementById(id);
function opts(sel, values, keep) {
  const cur = keep ? sel.value : null;
  sel.innerHTML = values.map(v => `<option>${v}</option>`).join("");
  if (cur && values.includes(cur)) sel.value = cur;
}
function current() { return DATA[$("tile").value][$("proj").value]; }
function refreshLists() {
  opts($("proj"), Object.keys(DATA[$("tile").value]), true);
  const names = Object.keys(current().images);
  opts($("left"), names, true); opts($("right"), names, true);
  if (!$("left").dataset.touched) $("left").value = "render_color";
  if (!$("right").dataset.touched) {
    const s = names.find(n => n.startsWith("openai") || n.startsWith("gemini"));
    $("right").value = s || "render_mask";
  }
  $("empty").textContent = names.some(n => n.startsWith("openai") || n.startsWith("gemini")) ? "" :
    "No stylised outputs yet for this tile/projection – run stylize.py, then make_compare.py.";
  draw();
}
function draw() {
  const c = current();
  $("bottom").src = c.images[$("left").value];
  $("top").src = c.images[$("right").value];
  $("edges").src = c.images["render_edges"] || "";
  $("edges").style.opacity = $("edgeChk").checked ? .55 : 0;
  $("tagL").textContent = $("left").value; $("tagR").textContent = $("right").value;
  const runs = (c.runs || []).filter(r => (r.output || "").endsWith(`/${$("right").value}.png`));
  $("meta").textContent = runs.map(r => `${r.model} · ${r.latency_s}s · cost ${r.cost_usd ?? "n/a"} · seed ${r.seed ?? "–"}` +
    (r.background ? ` · input background rgb(${r.background})` : "")).join("\n");
}
function setSplit(p) {
  p = Math.max(0, Math.min(100, p));
  $("top").style.clipPath = `inset(0 0 0 ${p}%)`;
  $("bar").style.left = p + "%"; $("slider").value = p;
}
$("slider").oninput = e => setSplit(+e.target.value);
const st = $("stage"); let drag = false;
st.addEventListener("pointerdown", e => { drag = true; st.setPointerCapture(e.pointerId); move(e); });
st.addEventListener("pointermove", e => drag && move(e));
st.addEventListener("pointerup", () => drag = false);
function move(e) { const r = st.getBoundingClientRect(); setSplit((e.clientX - r.left) / r.width * 100); }
$("tile").onchange = refreshLists; $("proj").onchange = refreshLists;
for (const id of ["left", "right"]) $(id).onchange = () => { $(id).dataset.touched = 1; draw(); };
$("edgeChk").onchange = draw;
opts($("tile"), Object.keys(DATA)); refreshLists(); setSplit(50);
</script></body></html>
"""


def main():
    cfg = load_config()
    out = cfg["paths"]["out"]
    runs = []
    if (out / "runs.jsonl").exists():
        runs = [
            json.loads(line)
            for line in (out / "runs.jsonl").read_text().splitlines()
            if line.strip()
        ]
    data = {}
    for tile in sorted(p for p in out.iterdir() if p.is_dir()):
        for proj in sorted(p for p in tile.iterdir() if p.is_dir()):
            imgs = {}
            for f in [
                "render_color",
                "render_annotated",
                "render_mask",
                "render_edges",
                "render_depth",
                "render_building_ids",
            ]:
                if (proj / f"{f}.png").exists():
                    imgs[f] = f"{tile.name}/{proj.name}/{f}.png"
            for f in (
                sorted((proj / "stylized").glob("*_*.png")) if (proj / "stylized").exists() else []
            ):
                if not f.stem.startswith("input"):

                    imgs[f.stem] = f"{tile.name}/{proj.name}/stylized/{f.name}"
            if imgs:
                r = [
                    x
                    for x in runs
                    if x.get("tile") == tile.name
                    and x.get("projection") == proj.name
                    and x.get("ok")
                ]
                data.setdefault(tile.name, {})[proj.name] = {"images": imgs, "runs": r}
    (out / "compare.html").write_text(PAGE.replace("__DATA__", json.dumps(data)))
    print("wrote", out / "compare.html", "–", {t: list(p) for t, p in data.items()})


if __name__ == "__main__":
    main()
