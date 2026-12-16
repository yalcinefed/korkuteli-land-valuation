"""Location features computed only from the layers stored in data/raw (no online services)."""

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from scipy import ndimage
from shapely import STRtree, points

ROOT = Path(__file__).resolve().parents[1]
RASTER_DIR = ROOT / "data" / "raw" / "gee"
OSM_GPKG = ROOT / "data" / "raw" / "osm" / "korkuteli_osm.gpkg"
CRS = "EPSG:5254"
NODATA = -32768
TOWN_CENTRE_WGS84 = (30.1956, 37.0658)


@dataclass(frozen=True)
class RasterSpec:
    file: str
    radius_m: float
    factor: float


RASTERS = {
    "ndvi_100m": RasterSpec("korkuteli_ndvi.tif", 100, 1e-4),
    "ndbi_100m": RasterSpec("korkuteli_ndbi.tif", 100, 1e-4),
    "mndwi_100m": RasterSpec("korkuteli_mndwi.tif", 100, 1e-4),
    "viirs_rad": RasterSpec("korkuteli_viirs.tif", 0, 1e-2),
    "elevation_m": RasterSpec("korkuteli_elevation.tif", 0, 1.0),
    "slope_deg_100m": RasterSpec("korkuteli_slope.tif", 100, 1e-2),
    "built_share_500m": RasterSpec("korkuteli_built_share.tif", 500, 1.0),
    "built_change_500m": RasterSpec("korkuteli_built_change.tif", 500, 1.0),
}
LANDCOVER_FILE = "korkuteli_landcover.tif"

DISTANCES = {
    "dist_main_road_m": "main_roads",
    "dist_local_road_m": "local_roads",
    "dist_school_m": "schools",
    "dist_health_m": "health",
    "dist_park_m": "parks",
    "dist_water_m": "water",
    "dist_bus_stop_m": "bus_stops",
    "dist_settlement_m": "settlements",
    "dist_industry_m": "industry",
}

FEATURE_COLUMNS = ["dist_centre_m", *DISTANCES, *RASTERS, "landcover"]


class _Raster:
    def __init__(self, path: Path, radius_m: float, factor: float):
        with rasterio.open(path) as src:
            band = src.read(1).astype("float64")
            nodata = src.nodata if src.nodata is not None else NODATA
            self.transform = src.transform
            res = abs(src.transform.a)
        band[band == nodata] = np.nan
        band *= factor
        if radius_m > 0:
            band = _focal_mean(band, max(1, round(radius_m / res)))
        self.values = band

    def sample(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        col, row = ~self.transform * (x, y)
        row = np.floor(row).astype(int)
        col = np.floor(col).astype(int)
        h, w = self.values.shape
        inside = (row >= 0) & (row < h) & (col >= 0) & (col < w)
        out = np.full(len(x), np.nan)
        out[inside] = self.values[row[inside], col[inside]]
        return out


def _focal_mean(band: np.ndarray, r: int) -> np.ndarray:
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    kernel = (xx ** 2 + yy ** 2 <= r ** 2).astype("float64")
    valid = ~np.isnan(band)
    total = ndimage.convolve(np.where(valid, band, 0.0), kernel, mode="constant")
    count = ndimage.convolve(valid.astype("float64"), kernel, mode="constant")
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = total / count
    mean[count == 0] = np.nan
    return mean


class FeatureBuilder:
    def __init__(self, raster_dir: Path = RASTER_DIR, osm_gpkg: Path = OSM_GPKG):
        self.raster_dir = Path(raster_dir)
        self.osm_gpkg = Path(osm_gpkg)

    @cached_property
    def _trees(self) -> dict[str, STRtree]:
        trees = {}
        for layer in set(DISTANCES.values()):
            gdf = gpd.read_file(self.osm_gpkg, layer=layer).to_crs(CRS)
            trees[layer] = STRtree(gdf.geometry.values)
        return trees

    @cached_property
    def _centre(self) -> tuple[float, float]:
        sett = gpd.read_file(self.osm_gpkg, layer="settlements").to_crs(CRS)
        town = sett[(sett.get("place") == "town") & sett["name"].str.contains("Korkuteli", na=False)]
        if len(town):
            c = town.geometry.iloc[0].centroid
            return c.x, c.y
        pt = gpd.GeoSeries(points([TOWN_CENTRE_WGS84]), crs="EPSG:4326").to_crs(CRS).iloc[0]
        return pt.x, pt.y

    @cached_property
    def _rasters(self) -> dict[str, _Raster]:
        return {name: _Raster(self.raster_dir / s.file, s.radius_m, s.factor)
                for name, s in RASTERS.items() if (self.raster_dir / s.file).exists()}

    @cached_property
    def _landcover(self) -> _Raster | None:
        path = self.raster_dir / LANDCOVER_FILE
        return _Raster(path, 0, 1.0) if path.exists() else None

    def missing_rasters(self) -> list[str]:
        files = [s.file for s in RASTERS.values()] + [LANDCOVER_FILE]
        return [f for f in files if not (self.raster_dir / f).exists()]

    def build_xy(self, x: np.ndarray, y: np.ndarray) -> pd.DataFrame:
        x = np.asarray(x, dtype="float64")
        y = np.asarray(y, dtype="float64")
        geoms = points(np.column_stack([x, y]))
        out = {}
        cx, cy = self._centre
        out["dist_centre_m"] = np.hypot(x - cx, y - cy)
        for col, layer in DISTANCES.items():
            idx, dist = self._trees[layer].query_nearest(geoms, return_distance=True, all_matches=False)
            d = np.full(len(x), np.nan)
            d[idx[0]] = dist
            out[col] = d
        for col in RASTERS:
            r = self._rasters.get(col)
            out[col] = r.sample(x, y) if r else np.nan
        lc = self._landcover
        out["landcover"] = lc.sample(x, y) if lc else np.nan
        return pd.DataFrame(out)[FEATURE_COLUMNS]

    def build(self, gdf: gpd.GeoDataFrame) -> pd.DataFrame:
        pts = gdf.to_crs(CRS)
        feats = self.build_xy(pts.geometry.x.values, pts.geometry.y.values)
        feats.index = gdf.index
        return feats
