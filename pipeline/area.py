"""Phase 1 – area of a map: boundary, edge band and lake strip (LV95).

    python pipeline/area.py [--name wollishofen]

Reads `areas.<name>` from config.yaml:
* boundary: Stadt Zürich statistical quarters (WFS, open data), selected by number
  (`quartiere: [21]`) or the whole city (`quartiere: all`). The quarters split the lake
  between the shore quarters, so their polygons reach far into the lake.
* lake: Lake polygons from the federal VECTOR25 lakes layer (geo.admin.ch, open data).
  `land` = boundary minus lake.
* render area = land grown by `edge_band_m` (so no frame or seam edge sits on the
  boundary) plus a strip of `lake_strip_m` of lake in front of the shore.

Downloads go to data/raw/area/ (untouched); the result goes to
data/work/areas/<name>/: area.geojson (features boundary, land, render_area),
area.json (bbox, sizes, sources) and preview.png.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import requests
from PIL import Image, ImageDraw
from shapely.geometry import mapping, shape
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

sys.path.insert(0, str(Path(__file__).parent))
from common import load_config, write_json  # noqa: E402

UA = {"User-Agent": "isometric-zurich-pipeline/0.1"}


def select_quarters(features: list[dict], quartiere) -> BaseGeometry:
    """Union of the quarters with the given numbers (`qnr`), or all for 'all'."""
    if quartiere == "all":
        chosen = features
    else:
        wanted = {int(q) for q in quartiere}
        chosen = [f for f in features if int(f["properties"]["qnr"]) in wanted]
        missing = wanted - {int(f["properties"]["qnr"]) for f in chosen}
        if missing:
            raise SystemExit(f"quarter numbers not found: {sorted(missing)}")
    return unary_union([shape(f["geometry"]) for f in chosen])


def build_area(
    boundary: BaseGeometry, lake: BaseGeometry, edge_band_m: float, lake_strip_m: float
) -> dict[str, BaseGeometry]:
    """Land part of the boundary and the area to render around it."""
    land = boundary.difference(lake)
    strip = land.buffer(lake_strip_m).intersection(lake)
    render_area = land.buffer(edge_band_m).union(strip)
    return {"boundary": boundary, "land": land, "render_area": render_area}


def fetch_json(url: str, params: dict, dest: Path) -> dict:
    """GET a JSON document once and keep the raw response in data/raw/."""
    if not dest.exists():
        r = requests.get(url, params=params, headers=UA, timeout=120)
        r.raise_for_status()
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(r.content)
        print(f"  + {dest.name} ({len(r.content) / 1e6:.1f} MB)")
    else:
        print(f"  = {dest.name} (cached)")
    return json.loads(dest.read_text(encoding="utf-8"))


def fetch_quarters(src: dict, raw: Path) -> list[dict]:
    params = {
        "service": "WFS",
        "version": "1.1.0",
        "request": "GetFeature",
        "typename": src["layer"],
        "outputFormat": "application/vnd.geo+json",
        "srsName": "EPSG:2056",
    }
    return fetch_json(src["url"], params, raw / f"{src['layer']}.geojson")["features"]


def fetch_lakes(src: dict, bbox, raw: Path, name: str) -> BaseGeometry:
    params = {
        "geometryType": "esriGeometryEnvelope",
        "geometry": ",".join(f"{v:.0f}" for v in bbox),
        "sr": 2056,
        "layers": f"all:{src['layer']}",
        "tolerance": 0,
        "returnGeometry": "true",
        "geometryFormat": "geojson",
        "limit": 50,
    }
    res = fetch_json(src["url"], params, raw / f"lakes_{name}.json")["results"]
    print(f"  lakes: {', '.join(r['properties'].get('name', '?') for r in res) or 'none'}")
    return unary_union([shape(r["geometry"]) for r in res])


def preview(geoms: dict[str, BaseGeometry], lake: BaseGeometry, path: Path, px: int = 800):
    x0, y0, x1, y1 = geoms["render_area"].buffer(200).bounds
    s = px / max(x1 - x0, y1 - y0)
    im = Image.new("RGB", (int((x1 - x0) * s), int((y1 - y0) * s)), "white")
    dr = ImageDraw.Draw(im)

    def draw(g, fill=None, outline=None):
        for p in getattr(g, "geoms", [g]):
            if p.is_empty:
                continue
            dr.polygon([((x - x0) * s, (y1 - y) * s) for x, y in p.exterior.coords], fill, outline)

    draw(lake.intersection(geoms["render_area"].buffer(200)), fill=(180, 210, 240))
    draw(geoms["render_area"], fill=(255, 235, 200), outline=(230, 140, 0))
    draw(geoms["land"], fill=(255, 190, 140), outline=(200, 40, 40))
    draw(geoms["boundary"], outline=(0, 0, 0))
    im.save(path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config")
    ap.add_argument("--name", help="area key in config.yaml (default: areas.default)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    name = args.name or cfg["areas"]["default"]
    acfg = cfg["areas"][name]
    srcs = cfg["data"]["boundaries"]
    raw = cfg["paths"]["raw"] / "area"
    work = cfg["paths"]["work"] / "areas" / name
    work.mkdir(parents=True, exist_ok=True)

    print(f"[{name}] quarters {acfg['quartiere']}")
    boundary = select_quarters(fetch_quarters(srcs["quartiere"], raw), acfg["quartiere"])
    lake = fetch_lakes(srcs["lakes"], boundary.bounds, raw, name)
    geoms = build_area(boundary, lake, acfg["edge_band_m"], acfg["lake_strip_m"])

    fc = {
        "type": "FeatureCollection",
        "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:EPSG::2056"}},
        "features": [
            {"type": "Feature", "properties": {"role": k}, "geometry": mapping(g)}
            for k, g in geoms.items()
        ],
    }
    (work / "area.geojson").write_text(json.dumps(fc))
    summary = {
        "name": name,
        "quartiere": acfg["quartiere"],
        "edge_band_m": acfg["edge_band_m"],
        "lake_strip_m": acfg["lake_strip_m"],
        "bbox_lv95": [round(v, 1) for v in geoms["render_area"].bounds],
        "km2": {k: round(g.area / 1e6, 3) for k, g in geoms.items()},
        "sources": {k: v["url"] for k, v in srcs.items()},
    }
    write_json(work / "area.json", summary)
    preview(geoms, lake, work / "preview.png")
    print(f"  land {summary['km2']['land']} km², render area {summary['km2']['render_area']} km²")
    print(f"  bbox {summary['bbox_lv95']}")
    print("area ->", work)


if __name__ == "__main__":
    main()
