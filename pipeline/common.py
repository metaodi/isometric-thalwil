"""Shared helpers: config loading and tile geometry (LV95)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import yaml
from pyproj import Transformer

ROOT = Path(__file__).resolve().parent.parent


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for k, v in cfg["paths"].items():
        cfg["paths"][k] = ROOT / v
        cfg["paths"][k].mkdir(parents=True, exist_ok=True)
    return cfg


@dataclass
class Tile:
    cx: float
    cy: float
    size: float
    buffer: float

    @property
    def core(self):  # (xmin, ymin, xmax, ymax)
        h = self.size / 2
        return (self.cx - h, self.cy - h, self.cx + h, self.cy + h)

    @property
    def ext(self):  # core + buffer
        h = self.size / 2 + self.buffer
        return (self.cx - h, self.cy - h, self.cx + h, self.cy + h)

    def ext_wgs84(self):
        t = Transformer.from_crs(2056, 4326, always_xy=True)
        x0, y0, x1, y1 = self.ext
        pts = [t.transform(x, y) for x in (x0, x1) for y in (y0, y1)]
        lons, lats = zip(*pts)
        return (min(lons), min(lats), max(lons), max(lats))


def wgs84_to_lv95(lon: float, lat: float):
    return Transformer.from_crs(4326, 2056, always_xy=True).transform(lon, lat)


def tile_from_config(cfg: dict) -> Tile:
    t = cfg["tile"]
    if t.get("center_lv95"):
        cx, cy = t["center_lv95"]
    else:
        cx, cy = wgs84_to_lv95(t["center_wgs84"]["lon"], t["center_wgs84"]["lat"])
    # snap to whole metres so 0.1/0.5/1 m raster grids align with the extent
    return Tile(float(round(cx)), float(round(cy)), float(t["size_m"]), float(t["buffer_m"]))


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str))
