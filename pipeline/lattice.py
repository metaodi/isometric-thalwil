"""Global pixel lattice per view direction (pure geometry, no Blender).

One orthographic camera per direction. Every world point P (LV95, heights in m) maps
to one global pixel position:

    col = (P - O) . right / mpp        row = -(P - O) . up / mpp

with O = `lattice.origin_lv95` (fixed for all areas, so a pilot area and the whole city
share the same lattice), `right`/`up` the screen axes of the camera and mpp the map
scale. Frames are windows of `frame_px` pixels cut from this lattice at `stride_px`;
frame (r, c) covers columns c*stride .. c*stride+frame_px and rows r*stride .. likewise.
All frame cameras lie on one plane through O, perpendicular to the view direction, so
view depth is comparable across frames.
"""

from __future__ import annotations

import math

import numpy as np
from shapely import affinity
from shapely.geometry import Polygon, box
from shapely.ops import unary_union


class View:
    """Screen basis of an orthographic camera looking down at azimuth/elevation."""

    def __init__(self, azimuth_deg: float, elevation_deg: float, mpp: float, origin):
        a, e = math.radians(azimuth_deg), math.radians(elevation_deg)
        # d: from the target towards the camera; v: viewing direction
        self.d = np.array([math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)])
        self.v = -self.d
        r = np.array([self.v[1], -self.v[0], 0.0])  # v x Z, horizontal
        self.right = r / np.linalg.norm(r)
        self.up = np.cross(self.right, self.v)
        self.mpp = float(mpp)
        self.origin = np.array([origin[0], origin[1], 0.0], float)
        self.azimuth_deg, self.elevation_deg = azimuth_deg, elevation_deg

    def project(self, p) -> np.ndarray:
        """World points (N, 3) LV95 -> global pixel positions (N, 2) as (col, row)."""
        q = np.atleast_2d(np.asarray(p, float)) - self.origin
        return np.c_[q @ self.right, -(q @ self.up)] / self.mpp

    def unproject(self, colrow, z) -> np.ndarray:
        """Global pixel positions (N, 2) -> world points (N, 3) at height z (LV95)."""
        cr = np.atleast_2d(np.asarray(colrow, float))
        p0 = cr[:, :1] * self.mpp * self.right - cr[:, 1:2] * self.mpp * self.up
        t = (np.asarray(z, float).reshape(-1, 1) - p0[:, 2:3]) / self.v[2]
        return p0 + t * self.v + self.origin

    def plane_offset(self, p) -> np.ndarray:
        """Distance of world points (N, 3) behind the lattice plane (the plane through the
        origin at height 0, normal to the view), measured along the viewing direction.
        A frame camera `distance` in front of the plane sees a point at view depth
        distance + offset."""
        q = np.atleast_2d(np.asarray(p, float)) - self.origin
        return q @ self.v

    def world_from_depth(self, colrow, depth) -> np.ndarray:
        """World points (N, 3) LV95 seen at global pixel positions (N, 2) with the given
        depth behind the lattice plane (inverse of project + plane_offset)."""
        cr = np.atleast_2d(np.asarray(colrow, float))
        p = cr[:, :1] * self.mpp * self.right - cr[:, 1:2] * self.mpp * self.up
        return p + np.asarray(depth, float).reshape(-1, 1) * self.v + self.origin

    def camera_point(self, colrow) -> np.ndarray:
        """Point on the camera plane (through the origin, normal to the view) that looks at
        the given global pixel position (LV95)."""
        col, row = colrow
        return col * self.mpp * self.right - row * self.mpp * self.up + self.origin


def screen_region(view: View, area, zmin: float, zmax: float, step_px: float = 32.0):
    """Lattice region (shapely, in (col, row)) covered by the area polygon at any height
    between zmin and zmax. The projection is affine, so polygons stay polygons, and a
    height change is a pure shift along the row axis."""
    parts = []
    for p in getattr(area, "geoms", [area]):
        xy = np.asarray(p.exterior.coords)[:, :2]
        parts.append(Polygon(view.project(np.c_[xy, np.full(len(xy), zmin)])))
    base = unary_union(parts)
    dz_rows = -(zmax - zmin) * view.up[2] / view.mpp  # higher z -> smaller row (up)
    n = max(1, math.ceil(abs(dz_rows) / step_px))
    return unary_union([affinity.translate(base, 0, dz_rows * k / n) for k in range(n + 1)])


def frames_for_region(region, frame_px: int, stride_px: int) -> list[tuple[int, int]]:
    """All (row, col) frame indices whose window intersects the region."""
    c0, r0, c1, r1 = region.bounds
    out = []
    for r in range(math.floor((r0 - frame_px) / stride_px), math.ceil(r1 / stride_px) + 1):
        for c in range(math.floor((c0 - frame_px) / stride_px), math.ceil(c1 / stride_px) + 1):
            win = frame_window(r, c, frame_px, stride_px)
            if region.intersects(box(*win)):
                out.append((r, c))
    return out


def frame_window(r: int, c: int, frame_px: int, stride_px: int):
    """(col0, row0, col1, row1) of frame (r, c) on the global lattice."""
    return (c * stride_px, r * stride_px, c * stride_px + frame_px, r * stride_px + frame_px)


def frame_id(r: int, c: int) -> str:
    return f"r{r:+04d}_c{c:+04d}"


def box_corners(ext, zmin: float, zmax: float) -> np.ndarray:
    """The 8 corners (LV95) of a plan box [x0, y0, x1, y1] between two heights."""
    x0, y0, x1, y1 = ext
    return np.array([(x, y, z) for x in (x0, x1) for y in (y0, y1) for z in (zmin, zmax)], float)


def box_px_bounds(view: View, ext, zmin: float, zmax: float):
    """Lattice bbox (col0, row0, col1, row1) of a plan box between two heights."""
    cr = view.project(box_corners(ext, zmin, zmax))
    return (*cr.min(0), *cr.max(0))


def cell_corners(ix, iy, cell: float, zmin, zmax) -> np.ndarray:
    """Corners (N, 8, 3) of grid cells [ix*cell, (ix+1)*cell) x [iy*cell, ...) between
    per-cell heights."""
    ix, iy = np.asarray(ix, float), np.asarray(iy, float)
    zmin, zmax = np.asarray(zmin, float), np.asarray(zmax, float)
    out = []
    for dx in (0, 1):
        for dy in (0, 1):
            for z in (zmin, zmax):
                out.append(np.c_[(ix + dx) * cell, (iy + dy) * cell, z])
    return np.stack(out, axis=1)


def cells_px_bounds(view: View, corners: np.ndarray) -> np.ndarray:
    """Lattice bbox (N, 4) = (col0, row0, col1, row1) of each cell's corners (N, 8, 3)."""
    cr = view.project(corners.reshape(-1, 3)).reshape(-1, 8, 2)
    return np.c_[cr.min(1), cr.max(1)]


def overlaps(bounds: np.ndarray, win) -> np.ndarray:
    """Which bboxes (N, 4) overlap the window (col0, row0, col1, row1)."""
    b = np.atleast_2d(bounds)
    return (b[:, 0] < win[2]) & (b[:, 2] > win[0]) & (b[:, 1] < win[3]) & (b[:, 3] > win[1])


def clip_range_ok(offsets, distance: float, clip_start: float, clip_end: float) -> bool:
    """True if points at these plane offsets lie inside the camera's clip range when
    the camera sits `distance` in front of the lattice plane."""
    o = np.asarray(offsets, float)
    return bool(distance + o.min() > clip_start and distance + o.max() < clip_end)
