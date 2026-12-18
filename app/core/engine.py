"""Valuation backend: local feature computation, prediction grid and model versions."""

import json
import shutil
from dataclasses import dataclass
from functools import cached_property, lru_cache
from pathlib import Path

import geopandas as gpd
import joblib
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import geometry_mask
from shapely import STRtree

from core import config as cfg
from build_dataset import MODEL_FEATURES
from features import CRS, DISTANCES, FEATURE_COLUMNS, OSM_GPKG, FeatureBuilder

LAYER_DIR = cfg.RUNTIME / "layers"
VERSION_DIR = cfg.RUNTIME / "versions"


class AppFeatureBuilder(FeatureBuilder):
    """FeatureBuilder that also uses feature layers uploaded through the application."""

    def __init__(self, layer_dir: Path = LAYER_DIR):
        super().__init__()
        self.layer_dir = Path(layer_dir)

    def layer_geometries(self, layer: str) -> gpd.GeoSeries:
        parts = [gpd.read_file(OSM_GPKG, layer=layer).to_crs(CRS).geometry]
        for path in sorted(self.layer_dir.glob(f"{layer}__*.geojson")):
            parts.append(gpd.read_file(path).to_crs(CRS).geometry)
        return gpd.GeoSeries(pd.concat(parts, ignore_index=True), crs=CRS)

    @cached_property
    def _trees(self) -> dict[str, STRtree]:
        return {layer: STRtree(self.layer_geometries(layer).values) for layer in set(DISTANCES.values())}

    @cached_property
    def _rasters(self):
        rasters = super()._rasters
        for r in rasters.values():
            r.values = r.values.astype("float32")
        return rasters


def uploaded_layers() -> list[Path]:
    return sorted(LAYER_DIR.glob("*.geojson")) if LAYER_DIR.exists() else []


def layers_signature() -> tuple:
    return tuple((p.name, p.stat().st_mtime_ns) for p in uploaded_layers())


class LocationError(ValueError):
    """Raised when a location cannot be valued (outside the study area or without feature data)."""


@lru_cache(maxsize=1)
def boundary() -> gpd.GeoDataFrame:
    return gpd.read_file(cfg.BOUNDARY_GPKG).to_crs(CRS)


@lru_cache(maxsize=4)
def _boundary_shape(buffer_m: float):
    poly = boundary().union_all()
    return poly.buffer(buffer_m) if buffer_m else poly


def to_projected(lat: np.ndarray, lon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pts = gpd.GeoSeries(gpd.points_from_xy(lon, lat), crs="EPSG:4326").to_crs(CRS)
    return pts.x.to_numpy(), pts.y.to_numpy()


def inside_boundary(lat: np.ndarray, lon: np.ndarray, buffer_m: float = 0.0) -> np.ndarray:
    x, y = to_projected(np.atleast_1d(lat), np.atleast_1d(lon))
    return np.asarray(gpd.GeoSeries(gpd.points_from_xy(x, y), crs=CRS).within(_boundary_shape(float(buffer_m))))


def ad_features(group: str, m2: float, tapu_mustakil: int = 1, kaks: float | None = None,
                gabari_m: float | None = None) -> dict[str, float]:
    if group not in cfg.GROUPS:
        raise ValueError(f"unknown zoning group: {group}")
    ad = {"log_m2": float(np.log(m2)), "imarli": cfg.GROUP_IMARLI[group], "imar_konut": 0,
          "imar_bag_bahce": 0, "imar_ticari_diger": 0,
          "kaks": np.nan if kaks is None else float(kaks),
          "gabari_m": np.nan if gabari_m is None else float(gabari_m),
          "tapu_mustakil": int(tapu_mustakil)}
    if group != "tarla_arazi":
        ad[f"imar_{group}"] = 1
    return ad


def predict_tl_m2(model, X: pd.DataFrame) -> np.ndarray:
    return np.exp(model.predict(X[MODEL_FEATURES]))


def value_point(builder: FeatureBuilder, model, lat: float, lon: float,
                ad: dict[str, float]) -> tuple[float, pd.DataFrame]:
    """Predict TL/m² at one location; returns the value and the location features used."""
    if not inside_boundary(lat, lon)[0]:
        raise LocationError("This location is outside the Korkuteli study area.")
    x, y = to_projected(np.array([lat]), np.array([lon]))
    loc = builder.build_xy(x, y)
    if loc[FEATURE_COLUMNS].isna().any(axis=1).iloc[0]:
        raise LocationError("The stored feature layers have no data at this location.")
    X = pd.concat([pd.DataFrame([ad]), loc], axis=1)
    return float(predict_tl_m2(model, X)[0]), loc


def classify(asking_tl_m2, predicted_tl_m2, band: float = cfg.FAIR_BAND) -> np.ndarray:
    ratio = np.asarray(asking_tl_m2, dtype="float64") / np.asarray(predicted_tl_m2, dtype="float64")
    return np.where(ratio < 1 - band, "Underpriced", np.where(ratio > 1 + band, "Overpriced", "Fair"))


@dataclass
class Grid:
    x: np.ndarray
    y: np.ndarray
    rows: np.ndarray
    cols: np.ndarray
    shape: tuple[int, int]
    transform: rasterio.Affine
    loc: pd.DataFrame

    def image(self, values: np.ndarray) -> np.ndarray:
        img = np.full(self.shape, np.nan, dtype="float32")
        img[self.rows, self.cols] = values
        return img

    def predict(self, model, group: str, m2: float, tapu_mustakil: int = 1, kaks: float | None = None,
                gabari_m: float | None = None, overrides: dict[str, np.ndarray] | None = None) -> np.ndarray:
        loc = self.loc.copy()
        for col, values in (overrides or {}).items():
            loc[col] = values
        ad = ad_features(group, m2, tapu_mustakil, kaks, gabari_m)
        X = pd.concat([pd.DataFrame({k: np.full(len(loc), v) for k, v in ad.items()}), loc], axis=1)
        return predict_tl_m2(model, X)


def build_grid(builder: FeatureBuilder, step: int = cfg.GRID_STEP) -> Grid:
    with rasterio.open(cfg.GRID_TEMPLATE) as src:
        transform, shape = src.transform, src.shape
    mask = geometry_mask(boundary().geometry, out_shape=shape, transform=transform, invert=True)
    coarse = mask[step // 2::step, step // 2::step]
    rows, cols = np.nonzero(coarse)
    fx, fy = rasterio.transform.xy(transform, rows * step + step // 2, cols * step + step // 2,
                                   offset="center")
    x, y = np.asarray(fx), np.asarray(fy)
    loc = builder.build_xy(x, y)
    ok = loc[FEATURE_COLUMNS].notna().all(axis=1).to_numpy()
    coarse_transform = transform * rasterio.Affine.scale(step)
    return Grid(x[ok], y[ok], rows[ok], cols[ok], coarse.shape, coarse_transform,
                loc[ok].reset_index(drop=True).astype("float64"))


@dataclass
class ModelVersion:
    model: object
    meta: dict
    listings: pd.DataFrame
    oof_tl_m2: pd.Series

    @property
    def label(self) -> str:
        return f"{self.meta['model']} {self.meta['version']} (trained {self.meta['trained_on']})"

    def listings_with_predictions(self, band: float = cfg.FAIR_BAND) -> pd.DataFrame:
        df = self.listings.copy()
        df["predicted_tl_m2"] = self.oof_tl_m2.reindex(df["point_id"]).to_numpy()
        df["predicted_price_tl"] = df["predicted_tl_m2"] * df["m2"]
        df["price_ratio"] = df["unit_tl_m2"] / df["predicted_tl_m2"]
        df["value_class"] = classify(df["unit_tl_m2"], df["predicted_tl_m2"], band)
        return df


def base_version() -> ModelVersion:
    meta = json.loads(cfg.META_PATH.read_text(encoding="utf-8"))
    listings = pd.read_csv(cfg.POINTS_CSV)
    listings["source"] = "original"
    oof = pd.read_csv(cfg.OOF_CSV).set_index("point_id")[f"{meta['model']}_tl_m2"]
    return ModelVersion(joblib.load(cfg.MODEL_PATH), meta, listings, oof)


def saved_versions() -> list[Path]:
    if not VERSION_DIR.exists():
        return []
    return sorted((p for p in VERSION_DIR.iterdir() if (p / "meta.json").exists()),
                  key=lambda p: int(p.name.removeprefix("v")))


def load_version(path: Path) -> ModelVersion:
    meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
    oof = pd.read_csv(path / "oof.csv").set_index("point_id")["predicted_tl_m2"]
    return ModelVersion(joblib.load(path / "model.joblib"), meta, pd.read_csv(path / "listings.csv"), oof)


def active_version() -> ModelVersion:
    versions = saved_versions()
    return load_version(versions[-1]) if versions else base_version()


def all_versions() -> list[ModelVersion]:
    return [base_version(), *(load_version(p) for p in saved_versions())]


def save_version(version: ModelVersion) -> Path:
    path = VERSION_DIR / version.meta["version"]
    path.mkdir(parents=True, exist_ok=True)
    joblib.dump(version.model, path / "model.joblib")
    (path / "meta.json").write_text(json.dumps(version.meta, indent=2, ensure_ascii=False), encoding="utf-8")
    version.listings.to_csv(path / "listings.csv", index=False)
    version.oof_tl_m2.rename("predicted_tl_m2").rename_axis("point_id").reset_index().to_csv(
        path / "oof.csv", index=False)
    return path


def reset_runtime() -> None:
    shutil.rmtree(cfg.RUNTIME, ignore_errors=True)
