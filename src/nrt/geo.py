"""Georeferencing helpers: local metre projection, rasterization, tiling.

Everything works on plain numpy arrays; no GDAL required. At Nepal's
latitudes 10 m pixels are fine with a local equirectangular projection
(error < 0.1 % over a district-sized extent).
"""
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw

# metres per degree at the equator (WGS84)
M_PER_DEG_LAT = 110574.0
M_PER_DEG_LON = 111320.0


@dataclass
class Grid:
    """Regular lon/lat -> pixel grid. Pixel (0,0) is the NW corner."""
    lon0: float          # west edge
    lat0: float          # north edge
    res: float           # metres per pixel
    width: int
    height: int
    lat_ref: float       # latitude used for the cos() factor

    @property
    def m_per_deg_lon(self):
        return M_PER_DEG_LON * np.cos(np.radians(self.lat_ref))

    @staticmethod
    def from_bounds(west, south, east, north, res, pad_m=500.0):
        lat_ref = (south + north) / 2
        mlon = M_PER_DEG_LON * np.cos(np.radians(lat_ref))
        width = int(np.ceil(((east - west) * mlon + 2 * pad_m) / res))
        height = int(np.ceil(((north - south) * M_PER_DEG_LAT + 2 * pad_m) / res))
        lon0 = west - pad_m / mlon
        lat0 = north + pad_m / M_PER_DEG_LAT
        return Grid(lon0, lat0, res, width, height, lat_ref)

    def lonlat_to_px(self, lon, lat):
        x = (lon - self.lon0) * self.m_per_deg_lon / self.res
        y = (self.lat0 - lat) * M_PER_DEG_LAT / self.res
        return x, y

    def px_to_lonlat(self, x, y):
        lon = self.lon0 + x * self.res / self.m_per_deg_lon
        lat = self.lat0 - y * self.res / M_PER_DEG_LAT
        return lon, lat

    def tile_bounds(self, row, col, size):
        """Lon/lat bounds of a tile given top-left pixel (row, col)."""
        lon_tl, lat_tl = self.px_to_lonlat(col, row)
        lon_br, lat_br = self.px_to_lonlat(col + size, row + size)
        return lon_tl, lat_br, lon_br, lat_tl  # west, south, east, north


def grid_for_shapes(shapes, res=10.0, pad_m=500.0):
    xs = [x for s in shapes if s and isinstance(s, list) for r in s for x, y in r]
    ys = [y for s in shapes if s and isinstance(s, list) for r in s for x, y in r]
    return Grid.from_bounds(min(xs), min(ys), max(xs), max(ys), res, pad_m)


def rasterize_lines(shapes, grid, buffer_px=1):
    """Draw polylines into a uint8 mask.

    buffer_px=1 -> 3 px wide strokes (road centre + 1 px each side), the
    '1 to 2 px buffer' from the working document. Single-pixel lines are
    too sensitive to OSM positional offsets.
    """
    img = Image.new("L", (grid.width, grid.height), 0)
    draw = ImageDraw.Draw(img)
    width = max(1, 2 * buffer_px + 1)
    for s in shapes:
        if not s or not isinstance(s, list):
            continue
        for ring in s:
            if len(ring) < 2:
                continue
            pts = [grid.lonlat_to_px(x, y) for x, y in ring]
            draw.line(pts, fill=255, width=width, joint="curve")
    return np.asarray(img, dtype=np.uint8) > 0


def cut_tiles(mask, size=256, min_road_px=50, stride=None, keep_empty_frac=0.0):
    """Yield (row, col, tile_mask) for tiles worth keeping.

    Tiles with at least `min_road_px` road pixels are kept; a fraction
    `keep_empty_frac` of empty tiles is kept as negatives.
    """
    stride = stride or size
    rng = np.random.default_rng(0)
    h, w = mask.shape
    for row in range(0, h - size + 1, stride):
        for col in range(0, w - size + 1, stride):
            tile = mask[row:row + size, col:col + size]
            n = int(tile.sum())
            if n >= min_road_px or (keep_empty_frac and rng.random() < keep_empty_frac):
                yield row, col, tile
