import json

import geopandas as gpd
import numpy as np
import streamlit as st
from rasterio.io import MemoryFile

from core import config as cfg
from core import state, ui

ui.page_header("Download results",
               "Every result of the active model, ready for QGIS, ArcGIS or a spreadsheet.")

v = state.version()
df = state.listings()
cols = ["point_id", "latitude", "longitude", "ilan_tarihi", "imar_durumu", "imar_grup", "m2", "fiyat_tl",
        "unit_tl_m2", "predicted_tl_m2", "predicted_price_tl", "price_ratio", "value_class"]
out = df[cols].round({"unit_tl_m2": 2, "predicted_tl_m2": 2, "predicted_price_tl": 0, "price_ratio": 4})
gdf = gpd.GeoDataFrame(out, geometry=gpd.points_from_xy(out["longitude"], out["latitude"]), crs="EPSG:4326")
tag = v.meta["version"]

st.subheader("Listings with predicted values")
c1, c2 = st.columns(2, gap="medium")
with c1:
    ui.file_card("CSV", "Listing valuation table", f"{len(out)} listings with predicted value, ratio and class.")
    st.download_button("Download CSV", out.to_csv(index=False).encode("utf-8"),
                       f"korkuteli_listing_valuation_{tag}.csv", "text/csv", width="stretch")
with c2:
    ui.file_card("GeoJSON", "Listing points", "Same table as points in WGS 84, opens directly in a GIS.")
    st.download_button("Download GeoJSON", gdf.to_json(drop_id=True).encode("utf-8"),
                       f"korkuteli_listing_valuation_{tag}.geojson", "application/geo+json", width="stretch")

st.subheader(f"Predicted value and price index grid ({cfg.GRID_RES_M} m)")
c1, c2 = st.columns(2)
with c1:
    group = ui.group_select("dl_group")
with c2:
    m2 = ui.area_input("dl_m2", state.reference_m2(group))
grid = state.grid()
values = state.grid_values(group, m2)
index, median = state.price_index(values)


def geotiff() -> bytes:
    h, w = grid.shape
    profile = {"driver": "GTiff", "height": h, "width": w, "count": 2, "dtype": "float32", "crs": "EPSG:5254",
               "transform": grid.transform, "nodata": -9999.0, "compress": "deflate"}
    with MemoryFile() as mem:
        with mem.open(**profile) as dst:
            for band, arr in ((1, values), (2, index)):
                img = grid.image(arr)
                dst.write(np.where(np.isnan(img), -9999.0, img).astype("float32"), band)
            dst.set_band_description(1, "predicted unit value, TL/m2")
            dst.set_band_description(2, "price index, study-area median = 100")
        return mem.read()


table = gpd.GeoDataFrame({"value_tl_m2": values.round(2), "price_index": index.round(2)},
                         geometry=gpd.points_from_xy(grid.x, grid.y), crs="EPSG:5254").to_crs("EPSG:4326")
table["latitude"], table["longitude"] = table.geometry.y.round(6), table.geometry.x.round(6)
c1, c2 = st.columns(2, gap="medium")
with c1:
    ui.file_card("GeoTIFF", "Value and index raster",
                 f"2 bands in EPSG:5254, {cfg.GROUPS[group]}, {m2:,.0f} m² parcel, index 100 = {median:,.0f} TL/m².")
    st.download_button("Download GeoTIFF", geotiff(), f"korkuteli_value_{group}_{cfg.GRID_RES_M}m_{tag}.tif",
                       "image/tiff", width="stretch")
with c2:
    ui.file_card("CSV", "Value and index points", f"{len(table):,} grid cells with coordinates.")
    st.download_button("Download grid CSV", table.drop(columns="geometry").to_csv(index=False).encode("utf-8"),
                       f"korkuteli_value_{group}_{cfg.GRID_RES_M}m_{tag}.csv", "text/csv", width="stretch")

st.subheader("Original 30 m maps and the model")
rasters = {p.stem.removeprefix("value_"): p for p in sorted(cfg.VALUE_RASTERS.glob("value_*.tif"))}
c1, c2 = st.columns(2, gap="medium")
with c1:
    if rasters:
        key = st.selectbox("Zoning group", list(rasters), format_func=lambda k: cfg.GROUPS.get(k, k), key="dl_30m")
        ui.file_card("GeoTIFF", "30 m land value raster", "Full-resolution map from the original model (v1).")
        st.download_button("Download 30 m raster", rasters[key].read_bytes(), rasters[key].name, "image/tiff",
                           width="stretch")
with c2:
    ui.file_card("JSON", "Model metadata", f"{v.label}: features, parameters and cross-validation scores.")
    st.download_button("Download metadata", json.dumps(v.meta, indent=2, ensure_ascii=False).encode("utf-8"),
                       f"model_metadata_{tag}.json", "application/json", width="stretch")
