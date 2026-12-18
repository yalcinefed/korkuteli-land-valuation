import numpy as np
import pandas as pd
import rasterio
import streamlit as st

from core import charts, state, ui
from core import config as cfg

ui.page_header("Method & data",
               "How the listings were collected, which features the model uses and how well it predicts.")

v = state.version()
listings = state.listings()
metrics = v.meta.get("cv_metrics", {})
tables = cfg.ROOT / "outputs" / "tables"
figures = cfg.ROOT / "outputs" / "figures"
maps = cfg.ROOT / "outputs" / "maps"
gee = cfg.ROOT / "data" / "raw" / "gee"
osm = cfg.ROOT / "data" / "raw" / "osm"

k1, k2, k3, k4 = st.columns(4)
k1.metric("Listings", f"{len(listings)}")
k2.metric("Model features", f"{len(v.meta['features'])}")
k3.metric("R² on TL/m²", f"{metrics.get('r2_tl_m2', float('nan')):.2f}")
k4.metric("Mean abs. error", f"{metrics.get('mae_tl_m2', float('nan')):,.0f} TL/m²")


@st.cache_data(show_spinner=False)
def sentinel_preview(path: str) -> np.ndarray:
    with rasterio.open(path) as src:
        scale = max(src.width, src.height) / 1400
        shape = (src.count, int(src.height / scale), int(src.width / scale))
        img = src.read(out_shape=shape)[:3]
    return np.moveaxis(img, 0, -1).astype("uint8")


st.subheader("Study area and listings")
left, right = st.columns([1, 1], gap="large")
with left:
    dates = pd.to_datetime(listings["ilan_tarihi"])
    st.markdown(f"""
Korkuteli district, Antalya. {len(listings)} "Satılık Arsa" listings were collected by hand from publicly visible
listings on sahibinden.com and emlakjet.com on 16 and 17 December 2026. The listings were published between
{dates.min():%d %B %Y} and {dates.max():%d %B %Y}. The parcel location was read from the map of each listing.
Seller names and phone numbers were not recorded; listing numbers and URLs are kept in the private appendix of the
report.

The model label is the unit price, `unit_tl_m2 = fiyat_tl / m2`.

Kaks (emsal) and gabari are given in only 5 of the 300 listings, because most parcels are unzoned farmland
(Tarla) that has no building rights. The two columns are kept as missing values instead of being filled in.
""")
with right:
    scenes = sorted(gee.glob("korkuteli_s2_rgb_*.tif"))
    if scenes:
        day = scenes[-1].stem.rsplit("_", 1)[-1]
        st.image(sentinel_preview(str(scenes[-1])), width="stretch",
                 caption=f"Sentinel-2 L2A true colour (B4, B3, B2), image date {day[:4]}-{day[4:6]}-{day[6:]}. "
                         "Copernicus Sentinel-2 / ESA, Google Earth Engine.")
    st.markdown("**Asking price by zoning type**")
    st.altair_chart(charts.price_by_zoning(listings), width="stretch")

st.subheader("Features")
st.markdown("Listing details, distances to OpenStreetMap features and Google Earth Engine layers. Every layer is "
            "stored with the app, so features are computed locally for any location.")
rows = []
if (gee / "korkuteli_feature_rasters_metadata.csv").exists():
    meta = pd.read_csv(gee / "korkuteli_feature_rasters_metadata.csv")
    rows += [{"Layer": r.layer, "Source": r.source.split(" ")[0], "Date and method": " ".join(r.source.split(" ")[1:]),
              "Resolution": f"{r.resolution_m} m"} for r in meta.itertuples()]
if (osm / "korkuteli_osm_metadata.csv").exists():
    meta = pd.read_csv(osm / "korkuteli_osm_metadata.csv")
    rows += [{"Layer": r.layer, "Source": "OpenStreetMap (Overpass API)",
              "Date and method": f"downloaded {r.download_date}, {r.features} features, distance to nearest",
              "Resolution": "vector"} for r in meta.itertuples()]
if rows:
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

st.subheader("Spatial autocorrelation")
moran = tables / "moran_global.csv"
left, right = st.columns([1, 1], gap="large")
with left:
    if moran.exists():
        m = pd.read_csv(moran)
        first = m.iloc[0]
        c1, c2 = st.columns(2)
        c1.metric(f"Global Moran's I ({first['weights'].split(',')[0]})", f"{first['moran_i']:.2f}")
        c2.metric("p (999 permutations)", f"{first['p_permutation']:.3f}")
        st.markdown("Land value (log TL/m²) is clearly clustered: nearby parcels have similar prices. This is why "
                    "the models are tested with spatial block cross-validation instead of a random split.")
        st.dataframe(m[["weights", "moran_i", "z_norm", "p_permutation"]], hide_index=True, width="stretch")
with right:
    if (maps / "lisa_map.png").exists():
        st.image(str(maps / "lisa_map.png"), caption="LISA clusters of land value", width="stretch")

st.subheader("Models")
comparison = tables / "model_comparison.csv"
shap_png = figures / "shap_importance.png"
left, right = st.columns([1, 1], gap="large")
with left:
    if comparison.exists():
        st.markdown("**Model comparison** · original 300 listings, spatial CV")
        st.altair_chart(charts.model_comparison(pd.read_csv(comparison)), width="stretch")
with right:
    if shap_png.exists():
        st.markdown("**Feature importance (SHAP)**")
        st.image(str(shap_png), width="stretch")

if (maps / "value_map.png").exists():
    st.subheader("Land value map (30 m grid)")
    st.image(str(maps / "value_map.png"), width="stretch")

with st.expander("Active model metadata"):
    st.json({k: v.meta[k] for k in ("model", "version", "trained_on", "n_training", "validation", "cv_metrics")})
