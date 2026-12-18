"""Reading and validating uploaded listings and feature layers."""

import io
import json
from datetime import datetime

import geopandas as gpd
import numpy as np
import pandas as pd

from core import config as cfg
from core.engine import LAYER_DIR, inside_boundary, to_projected
from build_dataset import IMAR_DUMMIES, IMAR_GROUPS, MODEL_FEATURES
from features import DISTANCES

LISTING_REQUIRED = ["latitude", "longitude", "ilan_tarihi", "imar_durumu", "m2", "fiyat_tl"]
LISTING_OPTIONAL = ["kaks", "gabari_m", "tapu_durumu"]
TAPU_VALUES = ["Müstakil Tapulu", "Hisseli Tapu", "Tahsis", "Zilliyet", "Bilinmiyor"]
LAYER_BUFFER_M = 3000
MAX_ERRORS = 25
MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_LISTING_ROWS = 2000
MAX_LAYER_FEATURES = 20000
UNIT_PRICE_RANGE = (1.0, 1_000_000.0)
DUPLICATE_KEY = ["latitude", "longitude", "m2", "fiyat_tl"]


class UploadError(Exception):
    def __init__(self, errors: list[str]):
        super().__init__("; ".join(errors))
        self.errors = errors


def read_table(name: str, data: bytes) -> pd.DataFrame:
    """Read a CSV or GeoJSON upload into a table with latitude/longitude columns."""
    _check_size(data)
    lower = name.lower()
    if lower.endswith(".csv"):
        text = _decode(data)
        try:
            df = pd.read_csv(io.StringIO(text), sep=None, engine="python")
        except Exception as exc:
            raise UploadError([f"The CSV file could not be read: {exc}"]) from exc
        df.columns = [str(c).strip() for c in df.columns]
        return df
    if lower.endswith((".geojson", ".json")):
        gdf = _read_geojson(data)
        if not gdf.geom_type.eq("Point").all():
            raise UploadError(["Listings in GeoJSON must be Point features (parcel centroids)."])
        df = pd.DataFrame(gdf.drop(columns="geometry"))
        df["longitude"] = gdf.geometry.x.to_numpy()
        df["latitude"] = gdf.geometry.y.to_numpy()
        return df
    raise UploadError(["Only .csv and .geojson files are accepted."])


def _check_size(data: bytes) -> None:
    if len(data) > MAX_FILE_BYTES:
        raise UploadError([f"The file is larger than {MAX_FILE_BYTES // (1024 * 1024)} MB."])
    if not data.strip():
        raise UploadError(["The file is empty."])


def _decode(data: bytes) -> str:
    for enc in ("utf-8-sig", "cp1254", "latin-1"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    raise UploadError(["The file encoding could not be read; save the file as UTF-8."])


def _read_geojson(data: bytes) -> gpd.GeoDataFrame:
    try:
        json.loads(_decode(data))
        gdf = gpd.read_file(io.BytesIO(data))
    except Exception as exc:
        raise UploadError([f"The GeoJSON file could not be read: {exc}"]) from exc
    if gdf.empty:
        raise UploadError(["The GeoJSON file has no features."])
    if gdf.geometry.isna().any() or gdf.geometry.is_empty.any():
        raise UploadError(["Some features have no geometry."])
    return gdf.set_crs("EPSG:4326") if gdf.crs is None else gdf.to_crs("EPSG:4326")


def _row_errors(mask: pd.Series, message: str) -> list[str]:
    rows = (np.flatnonzero(mask.to_numpy()) + 1).tolist()
    if not rows:
        return []
    shown = ", ".join(map(str, rows[:10])) + (" ..." if len(rows) > 10 else "")
    return [f"{message} (row {shown})"]


def validate_listings(df: pd.DataFrame, existing: pd.DataFrame | None = None) -> pd.DataFrame:
    """Return a clean listings table or raise UploadError with every problem found.

    ``existing`` holds listings already in the training data; exact repeats of them are rejected.
    """
    missing = [c for c in LISTING_REQUIRED if c not in df.columns]
    if missing:
        raise UploadError([f"Missing required column(s): {', '.join(missing)}. "
                           f"Required: {', '.join(LISTING_REQUIRED)}."])
    if df.empty:
        raise UploadError(["The file has no rows."])
    if len(df) > MAX_LISTING_ROWS:
        raise UploadError([f"The file has {len(df)} rows; upload at most {MAX_LISTING_ROWS} listings at a time."])
    out = df[[c for c in LISTING_REQUIRED + LISTING_OPTIONAL if c in df.columns]].copy()
    for col in LISTING_OPTIONAL:
        if col not in out:
            out[col] = np.nan
    errors = []
    for col in ["latitude", "longitude", "m2", "fiyat_tl", "kaks", "gabari_m"]:
        raw = out[col]
        blank = raw.isna() | raw.astype(str).str.strip().isin(["", "nan"])
        if raw.dtype == object:
            raw = raw.astype(str).str.strip().str.replace(",", ".", regex=False)
        num = pd.to_numeric(raw.where(~blank), errors="coerce")
        errors += _row_errors(num.isna() & ~blank, f"Column '{col}' must be a number")
        if col in ("latitude", "longitude", "m2", "fiyat_tl"):
            errors += _row_errors(blank, f"Column '{col}' is empty")
        out[col] = num
    errors += _row_errors(out["m2"] <= 0, "m2 must be greater than 0")
    errors += _row_errors(out["fiyat_tl"] <= 0, "fiyat_tl must be greater than 0")
    unit = out["fiyat_tl"] / out["m2"]
    lo, hi = UNIT_PRICE_RANGE
    errors += _row_errors((out["m2"] > 0) & (out["fiyat_tl"] > 0) & ~unit.between(lo, hi),
                          f"fiyat_tl / m2 must be between {lo:,.0f} and {hi:,.0f} TL/m² "
                          "(check the units of m2 and fiyat_tl)")
    errors += _row_errors(out.duplicated(DUPLICATE_KEY, keep="first") & out[DUPLICATE_KEY].notna().all(axis=1),
                          "the listing appears more than once in the file")
    if existing is not None and len(existing):
        seen = existing[DUPLICATE_KEY].round(6).apply(tuple, axis=1)
        repeat = out[DUPLICATE_KEY].round(6).apply(tuple, axis=1).isin(set(seen))
        errors += _row_errors(repeat, "the listing is already in the training data or waiting for the next update")
    errors += _row_errors(~out["latitude"].between(-90, 90) & out["latitude"].notna(),
                          "latitude must be between -90 and 90 (decimal degrees, WGS 84)")
    errors += _row_errors(~out["longitude"].between(-180, 180) & out["longitude"].notna(),
                          "longitude must be between -180 and 180 (decimal degrees, WGS 84)")
    dates = pd.to_datetime(out["ilan_tarihi"], errors="coerce", dayfirst=False)
    errors += _row_errors(dates.isna(), "ilan_tarihi must be a date such as 2026-12-17")
    out["ilan_tarihi"] = dates.dt.strftime("%Y-%m-%d")
    out["imar_durumu"] = out["imar_durumu"].astype(str).str.strip()
    errors += _row_errors(~out["imar_durumu"].isin(IMAR_GROUPS),
                          f"imar_durumu must be one of: {', '.join(IMAR_GROUPS)}")
    tapu = out["tapu_durumu"].fillna("Bilinmiyor").astype(str).str.strip()
    errors += _row_errors(~tapu.isin(TAPU_VALUES), f"tapu_durumu must be one of: {', '.join(TAPU_VALUES)}")
    out["tapu_durumu"] = tapu
    coords_ok = out["latitude"].between(-90, 90) & out["longitude"].between(-180, 180)
    if coords_ok.any():
        inside = pd.Series(False, index=out.index)
        inside[coords_ok] = inside_boundary(out.loc[coords_ok, "latitude"].to_numpy(),
                                            out.loc[coords_ok, "longitude"].to_numpy())
        errors += _row_errors(coords_ok & ~inside,
                              "the point is outside the Korkuteli study area (check that latitude "
                              "and longitude are not swapped)")
    if errors:
        raise UploadError(errors[:MAX_ERRORS])
    return out.reset_index(drop=True)


def prepare_listings(clean: pd.DataFrame, builder, start_id: int) -> pd.DataFrame:
    """Derive the label, the listing features and the location features for validated listings."""
    df = clean.copy()
    df.insert(0, "point_id", np.arange(start_id, start_id + len(df)))
    df["x"], df["y"] = (np.round(v, 2) for v in to_projected(df["latitude"].to_numpy(),
                                                              df["longitude"].to_numpy()))
    df["imar_grup"] = df["imar_durumu"].map(IMAR_GROUPS)
    df["unit_tl_m2"] = df["fiyat_tl"] / df["m2"]
    df["log_unit_tl_m2"] = np.log(df["unit_tl_m2"])
    df["log_m2"] = np.log(df["m2"])
    df["imarli"] = df["imar_grup"].map(cfg.GROUP_IMARLI).astype(int)
    for col in IMAR_DUMMIES:
        df[col] = (df["imar_grup"] == col.removeprefix("imar_")).astype(int)
    df["tapu_mustakil"] = (df["tapu_durumu"] == "Müstakil Tapulu").astype(int)
    loc = builder.build_xy(df["x"].to_numpy(), df["y"].to_numpy())
    for col in loc:
        df[col] = loc[col].to_numpy()
    df["source"] = "upload"
    return df.drop(columns=["tapu_durumu"])[_listing_columns()]


def _listing_columns() -> list[str]:
    return ["point_id", "latitude", "longitude", "x", "y", "ilan_tarihi", "imar_durumu", "imar_grup",
            "m2", "fiyat_tl", "unit_tl_m2", "log_unit_tl_m2", *MODEL_FEATURES, "source"]


def read_layer(name: str, data: bytes) -> gpd.GeoDataFrame:
    """Read a feature layer upload (GeoJSON of any geometry, or CSV of points) in WGS 84."""
    _check_size(data)
    lower = name.lower()
    if lower.endswith((".geojson", ".json")):
        gdf = _read_geojson(data)
    elif lower.endswith(".csv"):
        df = read_table(name, data)
        missing = [c for c in ("latitude", "longitude") if c not in df.columns]
        if missing:
            raise UploadError([f"A CSV feature layer needs the columns latitude and longitude "
                               f"(missing: {', '.join(missing)})."])
        lat = pd.to_numeric(df["latitude"], errors="coerce")
        lon = pd.to_numeric(df["longitude"], errors="coerce")
        bad = lat.isna() | lon.isna() | ~lat.between(-90, 90) | ~lon.between(-180, 180)
        if bad.any():
            raise UploadError(_row_errors(bad, "latitude/longitude must be decimal degrees (WGS 84)"))
        gdf = gpd.GeoDataFrame(df.drop(columns=["latitude", "longitude"]),
                               geometry=gpd.points_from_xy(lon, lat), crs="EPSG:4326")
        if gdf.empty:
            raise UploadError(["The file has no rows."])
    else:
        raise UploadError(["Only .csv and .geojson files are accepted."])
    if len(gdf) > MAX_LAYER_FEATURES:
        raise UploadError([f"The layer has {len(gdf)} features; upload at most {MAX_LAYER_FEATURES}."])
    invalid = ~gdf.geometry.is_valid
    if invalid.any():
        gdf.loc[invalid, "geometry"] = gdf.loc[invalid].geometry.make_valid()
    c = gdf.geometry.representative_point()
    inside = inside_boundary(c.y.to_numpy(), c.x.to_numpy(), buffer_m=LAYER_BUFFER_M)
    if not inside.all():
        raise UploadError(_row_errors(pd.Series(~inside),
                                      "the feature is outside the study area (Korkuteli + 3 km)"))
    return gdf[["geometry"]]


def save_layer(gdf: gpd.GeoDataFrame, layer: str) -> str:
    if layer not in set(DISTANCES.values()):
        raise UploadError([f"Unknown feature layer: {layer}"])
    LAYER_DIR.mkdir(parents=True, exist_ok=True)
    name = f"{layer}__{datetime.now():%Y%m%d_%H%M%S_%f}.geojson"
    gdf.to_file(LAYER_DIR / name, driver="GeoJSON")
    return name
