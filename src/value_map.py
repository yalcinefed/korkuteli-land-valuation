"""Predict land value (TL/m²) and the price index on the 30 m feature grid of the study area."""

import json
from pathlib import Path

import geopandas as gpd
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import rasterio  # noqa: E402
from matplotlib.colors import BoundaryNorm, LogNorm  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402
from rasterio.features import geometry_mask  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

from build_dataset import MODEL_FEATURES  # noqa: E402
from features import CRS, FEATURE_COLUMNS, RASTER_DIR, FeatureBuilder  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "best_model.joblib"
META = ROOT / "models" / "model_metadata.json"
POINTS = ROOT / "data" / "processed" / "value_points.gpkg"
BOUNDARY = ROOT / "data" / "raw" / "boundary" / "korkuteli_osm.gpkg"
GRID_TEMPLATE = RASTER_DIR / "korkuteli_elevation.tif"
OUT_RASTERS = ROOT / "outputs" / "rasters"
OUT_MAPS = ROOT / "outputs" / "maps"
OUT_TABLES = ROOT / "outputs" / "tables"
CHUNK = 250_000
NODATA = -9999.0
MAIN_SCENARIO = "tarla_arazi"

SCENARIOS = {
    "tarla_arazi": {"label": "Tarla / Arazi (unzoned)", "imarli": 0, "dummy": None},
    "bag_bahce": {"label": "Bağ & Bahçe", "imarli": 0, "dummy": "imar_bag_bahce"},
    "konut": {"label": "Konut (residential zoning)", "imarli": 1, "dummy": "imar_konut"},
    "ticari_diger": {"label": "Ticari / other zoned", "imarli": 1, "dummy": "imar_ticari_diger"},
}
INDEX_BREAKS = [0, 50, 75, 90, 110, 125, 150, 200, 1e9]
INDEX_LABELS = ["< 50", "50–75", "75–90", "90–110", "110–125", "125–150", "150–200", "> 200"]


def grid_cells() -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    with rasterio.open(GRID_TEMPLATE) as src:
        profile = src.profile
        transform, shape = src.transform, (src.height, src.width)
    bnd = gpd.read_file(BOUNDARY).to_crs(CRS)
    inside = geometry_mask(bnd.geometry, out_shape=shape, transform=transform, invert=True)
    rows, cols = np.nonzero(inside)
    x, y = rasterio.transform.xy(transform, rows, cols, offset="center")
    return np.asarray(x), np.asarray(y), np.ravel_multi_index((rows, cols), shape), profile


def reference_parcels(points: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key, s in SCENARIOS.items():
        grp = points[points["imar_grup"] == key]
        rows.append({"scenario": key, "label": s["label"], "n_listings": len(grp),
                     "m2": float(grp["m2"].median()), "imarli": s["imarli"], "dummy": s["dummy"],
                     "tapu_mustakil": int(grp["tapu_mustakil"].mean() >= 0.5)})
    return pd.DataFrame(rows).set_index("scenario")


def ad_features(ref: pd.Series, n: int) -> pd.DataFrame:
    ad = {"log_m2": np.log(ref["m2"]), "imarli": ref["imarli"], "imar_konut": 0, "imar_bag_bahce": 0,
          "imar_ticari_diger": 0, "kaks": np.nan, "gabari_m": np.nan,
          "tapu_mustakil": ref["tapu_mustakil"]}
    if ref["dummy"]:
        ad[ref["dummy"]] = 1
    return pd.DataFrame({k: np.full(n, v, dtype="float64") for k, v in ad.items()})


def write_raster(path: Path, profile: dict, flat_idx: np.ndarray, value: np.ndarray,
                 index: np.ndarray) -> None:
    h, w = profile["height"], profile["width"]
    bands = np.full((2, h * w), NODATA, dtype="float32")
    bands[0, flat_idx] = value
    bands[1, flat_idx] = index
    prof = {**profile, "count": 2, "dtype": "float32", "nodata": NODATA, "compress": "deflate",
            "predictor": 3, "tiled": True, "blockxsize": 256, "blockysize": 256}
    with rasterio.open(path, "w", **prof) as dst:
        dst.write(bands.reshape(2, h, w))
        dst.set_band_description(1, "predicted unit value, TL/m2")
        dst.set_band_description(2, "price index, study-area median = 100")


def to_image(profile: dict, flat_idx: np.ndarray, values: np.ndarray) -> np.ndarray:
    img = np.full(profile["height"] * profile["width"], np.nan)
    img[flat_idx] = values
    return img.reshape(profile["height"], profile["width"])


def extent(profile: dict) -> list[float]:
    t = profile["transform"]
    return [t.c, t.c + t.a * profile["width"], t.f + t.e * profile["height"], t.f]


def style_axes(ax, bnd: gpd.GeoDataFrame, pts: gpd.GeoDataFrame | None = None) -> None:
    bnd.boundary.plot(ax=ax, color="black", linewidth=0.7)
    if pts is not None:
        pts.plot(ax=ax, color="black", markersize=3, alpha=0.6)
    xmin, ymin, xmax, ymax = bnd.total_bounds
    ax.set_xlim(xmin - 1000, xmax + 1000)
    ax.set_ylim(ymin - 1000, ymax + 1000)
    ax.set_aspect("equal")
    ax.ticklabel_format(style="plain")
    ax.tick_params(labelsize=7)
    ax.set_xlabel("Easting (m, EPSG:5254)", fontsize=8)
    ax.set_ylabel("Northing (m, EPSG:5254)", fontsize=8)


def label_value_bar(cb) -> None:
    cb.locator = LogLocator(subs=(1, 2, 3, 5))
    cb.formatter = FuncFormatter(lambda v, _: f"{v:,.0f}")
    cb.minorformatter = NullFormatter()
    cb.update_ticks()
    cb.set_label("Predicted land value (TL/m², log scale)")


def plot_value_panels(images: dict, refs: pd.DataFrame, profile: dict, bnd, pts, meta: dict) -> None:
    vmin = min(np.nanpercentile(i, 1) for i in images.values())
    vmax = max(np.nanpercentile(i, 99.5) for i in images.values())
    norm = LogNorm(vmin=vmin, vmax=vmax)
    fig, axes = plt.subplots(2, 2, figsize=(12, 12.5), constrained_layout=True)
    for ax, (key, img) in zip(axes.ravel(), images.items()):
        im = ax.imshow(img, extent=extent(profile), cmap="magma_r", norm=norm, interpolation="nearest")
        style_axes(ax, bnd, pts)
        ref = refs.loc[key]
        ax.set_title(f"{ref['label']}\nreference parcel {ref['m2']:,.0f} m², median "
                     f"{np.nanmedian(img):,.0f} TL/m²", fontsize=10)
    cb = fig.colorbar(im, ax=axes, orientation="horizontal", shrink=0.6, pad=0.02)
    label_value_bar(cb)
    fig.suptitle(f"Korkuteli predicted land value on a 30 m grid ({meta['model']} {meta['version']}, "
                 f"trained {meta['trained_on']})\nBlack dots: listings (n = {len(pts)}). "
                 "Guidance only, not an official appraisal.", fontsize=11)
    fig.savefig(OUT_MAPS / "value_map_scenarios.png", dpi=200)
    plt.close(fig)


def plot_main_value(img: np.ndarray, ref: pd.Series, profile: dict, bnd, pts, meta: dict) -> None:
    fig, ax = plt.subplots(figsize=(9, 9))
    norm = LogNorm(vmin=np.nanpercentile(img, 1), vmax=np.nanpercentile(img, 99.5))
    im = ax.imshow(img, extent=extent(profile), cmap="magma_r", norm=norm, interpolation="nearest")
    style_axes(ax, bnd, pts)
    cb = fig.colorbar(im, ax=ax, shrink=0.7, pad=0.02)
    label_value_bar(cb)
    ax.set_title(f"Korkuteli land value map, {ref['label']}, reference parcel {ref['m2']:,.0f} m²\n"
                 f"{meta['model']} {meta['version']} ({meta['trained_on']}), 30 m grid, "
                 f"median {np.nanmedian(img):,.0f} TL/m²", fontsize=10)
    fig.text(0.5, 0.01, "Guidance only, not an official appraisal by a licensed valuation expert.",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(OUT_MAPS / "value_map.png", dpi=200)
    plt.close(fig)


def plot_index(img: np.ndarray, ref: pd.Series, profile: dict, bnd, meta: dict) -> None:
    cmap = plt.get_cmap("RdYlBu_r", len(INDEX_LABELS))
    norm = BoundaryNorm(INDEX_BREAKS, cmap.N)
    fig, ax = plt.subplots(figsize=(9, 9))
    ax.imshow(img, extent=extent(profile), cmap=cmap, norm=norm, interpolation="nearest")
    style_axes(ax, bnd)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=cmap(i), edgecolor="black", linewidth=0.3)
               for i in range(len(INDEX_LABELS))]
    shares = np.histogram(img[~np.isnan(img)], bins=INDEX_BREAKS)[0] / np.sum(~np.isnan(img)) * 100
    labels = [f"{lab}  ({s:.1f}% of area)" for lab, s in zip(INDEX_LABELS, shares)]
    ax.legend(handles, labels, title="Price index (median = 100)", loc="lower left", fontsize=8,
              title_fontsize=9, frameon=True)
    ax.set_title(f"Korkuteli land price index, {ref['label']}\n"
                 f"100 = study-area median ({ref['median_tl_m2']:,.0f} TL/m²), "
                 f"{meta['model']} {meta['version']}, 30 m grid", fontsize=10)
    fig.text(0.5, 0.01, "Guidance only, not an official appraisal by a licensed valuation expert.",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(OUT_MAPS / "price_index_map.png", dpi=200)
    plt.close(fig)


def main() -> None:
    for d in (OUT_RASTERS, OUT_MAPS, OUT_TABLES):
        d.mkdir(parents=True, exist_ok=True)
    model = joblib.load(MODEL)
    meta = json.loads(META.read_text(encoding="utf-8"))
    if meta["features"] != MODEL_FEATURES:
        raise ValueError("model features do not match build_dataset.MODEL_FEATURES")
    pts = gpd.read_file(POINTS).to_crs(CRS)
    refs = reference_parcels(pts)

    x, y, flat_idx, profile = grid_cells()
    builder = FeatureBuilder()
    loc = pd.concat([builder.build_xy(x[i:i + CHUNK], y[i:i + CHUNK]) for i in range(0, len(x), CHUNK)],
                    ignore_index=True)
    valid = loc[FEATURE_COLUMNS].notna().all(axis=1).to_numpy()
    x, y, flat_idx, loc = x[valid], y[valid], flat_idx[valid], loc[valid].reset_index(drop=True)
    print(f"{len(x):,} grid cells of 30 m inside the boundary with complete features")

    near_dist, _ = cKDTree(np.column_stack([pts.geometry.x, pts.geometry.y])).query(np.column_stack([x, y]))

    images, rows = {}, []
    for key, ref in refs.iterrows():
        pred = np.empty(len(x))
        for i in range(0, len(x), CHUNK):
            X = pd.concat([ad_features(ref, len(loc.iloc[i:i + CHUNK])),
                           loc.iloc[i:i + CHUNK].reset_index(drop=True)], axis=1)[MODEL_FEATURES]
            pred[i:i + CHUNK] = np.exp(model.predict(X))
        median = float(np.median(pred))
        index = pred / median * 100
        refs.loc[key, "median_tl_m2"] = median
        write_raster(OUT_RASTERS / f"value_{key}.tif", profile, flat_idx, pred, index)
        images[key] = to_image(profile, flat_idx, pred)
        if key == MAIN_SCENARIO:
            index_img = to_image(profile, flat_idx, index)
        q = np.percentile(pred, [5, 25, 50, 75, 95])
        rows.append({"scenario": key, "label": ref["label"], "reference_m2": ref["m2"],
                     "tapu_mustakil": ref["tapu_mustakil"], "listings_in_group": ref["n_listings"],
                     "cells": len(pred), "mean_tl_m2": pred.mean(), "p05_tl_m2": q[0], "p25_tl_m2": q[1],
                     "median_tl_m2": q[2], "p75_tl_m2": q[3], "p95_tl_m2": q[4],
                     "min_tl_m2": pred.min(), "max_tl_m2": pred.max(),
                     "observed_median_tl_m2": float(pts.loc[pts["imar_grup"] == key, "unit_tl_m2"].median())})
        print(f"{key}: median {median:,.0f} TL/m², p05 {q[0]:,.0f}, p95 {q[4]:,.0f}")

    summary = pd.DataFrame(rows)
    summary.to_csv(OUT_TABLES / "value_map_summary.csv", index=False, float_format="%.2f")
    cover = pd.DataFrame({"distance_to_nearest_listing": ["<= 1 km", "<= 2 km", "<= 5 km", "<= 10 km", "> 10 km"],
                          "share_of_cells_pct": [np.mean(near_dist <= 1000) * 100, np.mean(near_dist <= 2000) * 100,
                                                 np.mean(near_dist <= 5000) * 100, np.mean(near_dist <= 10000) * 100,
                                                 np.mean(near_dist > 10000) * 100]})
    cover.to_csv(OUT_TABLES / "value_map_coverage.csv", index=False, float_format="%.2f")
    print(cover.round(1).to_string(index=False))

    bnd = gpd.read_file(BOUNDARY).to_crs(CRS)
    plot_value_panels(images, refs, profile, bnd, pts, meta)
    plot_main_value(images[MAIN_SCENARIO], refs.loc[MAIN_SCENARIO], profile, bnd, pts, meta)
    plot_index(index_img, refs.loc[MAIN_SCENARIO], profile, bnd, meta)


if __name__ == "__main__":
    main()
