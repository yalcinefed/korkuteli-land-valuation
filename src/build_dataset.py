"""Build the listing point layers and the spatial regression dataset."""

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from features import CRS, FEATURE_COLUMNS, FeatureBuilder

ROOT = Path(__file__).resolve().parents[1]
LISTINGS = ROOT / "data" / "private" / "ilanlar.xlsx"
PRIVATE = ROOT / "data" / "private"
PROCESSED = ROOT / "data" / "processed"

IMAR_GROUPS = {
    "Tarla": "tarla_arazi", "Arazi": "tarla_arazi", "Diğer imarsız": "tarla_arazi",
    "Bağ & Bahçe": "bag_bahce", "Zeytinlik": "bag_bahce", "Sera": "bag_bahce",
    "Konut": "konut", "Villa": "konut", "Toplu Konut": "konut",
    "Ticari": "ticari_diger", "Ticari + Konut": "ticari_diger", "Sanayi": "ticari_diger",
    "Turizm": "ticari_diger", "Depo & Antrepo": "ticari_diger", "Diğer imarlı": "ticari_diger",
}
IMAR_DUMMIES = ["imar_konut", "imar_bag_bahce", "imar_ticari_diger"]
AD_FEATURES = ["log_m2", "imarli", *IMAR_DUMMIES, "kaks", "gabari_m", "tapu_mustakil"]
MODEL_FEATURES = AD_FEATURES + FEATURE_COLUMNS

PUBLIC_COLUMNS = ["point_id", "latitude", "longitude", "x", "y", "ilan_tarihi", "imar_durumu",
                  "imar_grup", "m2", "fiyat_tl", "unit_tl_m2", "log_unit_tl_m2", *MODEL_FEATURES]
PRIVATE_COLUMNS = ["point_id", "ilan_no", "url", "kaynak_site", "mahalle", "ada", "parsel",
                   "tapu_durumu", "kimden", "konum_kaynagi", "toplama_tarihi", "giren"]

SHP_NAMES = {
    "point_id": "point_id", "latitude": "lat", "longitude": "lon", "x": "x", "y": "y",
    "ilan_tarihi": "ilan_tar", "imar_durumu": "imar", "imar_grup": "imar_grp", "m2": "m2",
    "fiyat_tl": "fiyat_tl", "unit_tl_m2": "unit_tlm2", "log_unit_tl_m2": "log_unit",
    "log_m2": "log_m2", "imarli": "imarli", "imar_konut": "im_konut",
    "imar_bag_bahce": "im_bag", "imar_ticari_diger": "im_ticari", "kaks": "kaks",
    "gabari_m": "gabari_m", "tapu_mustakil": "tapu_must", "dist_centre_m": "d_centre",
    "dist_main_road_m": "d_mainrd", "dist_local_road_m": "d_localrd", "dist_school_m": "d_school",
    "dist_health_m": "d_health", "dist_park_m": "d_park", "dist_water_m": "d_water",
    "dist_bus_stop_m": "d_busstop", "dist_settlement_m": "d_settle", "dist_industry_m": "d_industr",
    "ndvi_100m": "ndvi", "ndbi_100m": "ndbi", "mndwi_100m": "mndwi", "viirs_rad": "viirs",
    "elevation_m": "elev_m", "slope_deg_100m": "slope_deg", "built_share_500m": "built_shr",
    "built_change_500m": "built_chg", "landcover": "landcover",
}


def load_listings() -> pd.DataFrame:
    df = pd.read_excel(LISTINGS, sheet_name="Ilanlar")
    df = df[df["kontrol"] == "TAMAM"].copy()
    df = df.sort_values("ilan_no").reset_index(drop=True)
    df.insert(0, "point_id", np.arange(1, len(df) + 1))
    df["kaynak_site"] = np.where(df["url"].str.contains("emlakjet"), "emlakjet", "sahibinden")
    df["latitude"] = df["lat"]
    df["longitude"] = df["lon"]
    df["unit_tl_m2"] = df["fiyat_tl"] / df["m2"]
    df["log_unit_tl_m2"] = np.log(df["unit_tl_m2"])
    df["log_m2"] = np.log(df["m2"])
    df["imarli"] = df["imarli_mi"].astype(int)
    df["imar_grup"] = df["imar_durumu"].map(IMAR_GROUPS).fillna("tarla_arazi")
    for col in IMAR_DUMMIES:
        df[col] = (df["imar_grup"] == col.removeprefix("imar_")).astype(int)
    df["tapu_mustakil"] = (df["tapu_durumu"] == "Müstakil Tapulu").astype(int)
    return df


def main() -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    df = load_listings()
    gdf = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df["longitude"], df["latitude"]),
                           crs="EPSG:4326")
    proj = gdf.to_crs(CRS)
    gdf["x"] = proj.geometry.x.round(2)
    gdf["y"] = proj.geometry.y.round(2)
    feats = FeatureBuilder().build(gdf)
    gdf = pd.concat([gdf, feats], axis=1)
    if gdf[MODEL_FEATURES].drop(columns=["kaks", "gabari_m"]).isna().any().any():
        raise ValueError("missing feature values outside kaks/gabari")

    public = gpd.GeoDataFrame(gdf[PUBLIC_COLUMNS], geometry=gdf.geometry, crs="EPSG:4326").to_crs(CRS)
    public["ilan_tarihi"] = public["ilan_tarihi"].dt.strftime("%Y-%m-%d")

    gpkg = PROCESSED / "value_points.gpkg"
    gpkg.unlink(missing_ok=True)
    public.to_file(gpkg, layer="value_points", driver="GPKG")
    public.to_file(PROCESSED / "value_points.geojson", driver="GeoJSON")
    shp_dir = PROCESSED / "value_points_shp"
    shp_dir.mkdir(exist_ok=True)
    public.rename(columns=SHP_NAMES).to_file(shp_dir / "value_points.shp", encoding="utf-8")
    public.drop(columns="geometry").to_csv(PROCESSED / "value_points.csv", index=False)

    reg_cols = ["point_id", "latitude", "longitude", "x", "y", "unit_tl_m2", *MODEL_FEATURES]
    public[reg_cols].to_csv(PROCESSED / "regression_dataset.csv", index=False)

    private = gdf[PRIVATE_COLUMNS].merge(public.drop(columns="geometry"), on="point_id")
    private.to_csv(PRIVATE / "regression_dataset_private.csv", index=False)
    print(f"{len(public)} points, {len(MODEL_FEATURES)} model features -> {PROCESSED}")


if __name__ == "__main__":
    main()
