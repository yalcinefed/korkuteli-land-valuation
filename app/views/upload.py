import hashlib

import pandas as pd
import streamlit as st

from core import config as cfg
from core import state, ui
from core.engine import uploaded_layers
from core.modeling import add_pending, clear_pending, load_pending
from core.uploads import (IMAR_GROUPS, LISTING_OPTIONAL, LISTING_REQUIRED, TAPU_VALUES, UploadError,
                          prepare_listings, read_layer, read_table, save_layer, validate_listings)
from features import DISTANCES

ui.page_header("Upload data",
               "Add new listings or new map features. Every file is checked first; accepted data waits for the "
               "next model update.")


def show_errors(err: UploadError) -> None:
    st.error("The file was not accepted:\n\n" + "\n".join(f"- {e}" for e in err.errors))


tab_listings, tab_layers = st.tabs(["New listings", "Feature layers"])

with tab_listings:
    st.write("One row per listing, coordinates in decimal degrees (WGS 84).")
    spec = pd.DataFrame({
        "Column": LISTING_REQUIRED + LISTING_OPTIONAL,
        "Required": ["yes"] * len(LISTING_REQUIRED) + ["no"] * len(LISTING_OPTIONAL),
        "Description": ["Parcel centroid latitude", "Parcel centroid longitude", "Listing date (YYYY-MM-DD)",
                        "Zoning as in the listing: " + ", ".join(IMAR_GROUPS), "Parcel area in m²",
                        "Asking price in TL", "Floor area ratio (emsal)", "Maximum building height in m",
                        "One of: " + ", ".join(TAPU_VALUES)]})
    st.dataframe(spec, hide_index=True, width="stretch")
    c1, c2 = st.columns(2)
    c1.download_button("Download CSV template", (cfg.TEMPLATES / "listings_template.csv").read_bytes(),
                       "listings_template.csv", "text/csv")
    c2.download_button("Download GeoJSON template", (cfg.TEMPLATES / "listings_template.geojson").read_bytes(),
                       "listings_template.geojson", "application/geo+json")
    file = st.file_uploader("Listings file (.csv or .geojson)", type=["csv", "geojson", "json"], key="up_listings")
    if file is not None:
        try:
            existing = pd.concat([state.version().listings, load_pending()], ignore_index=True)
            clean = validate_listings(read_table(file.name, file.getvalue()), existing)
        except UploadError as err:
            show_errors(err)
        else:
            pending = load_pending()
            start = int(max(state.version().listings["point_id"].max(),
                            pending["point_id"].max() if len(pending) else 0)) + 1
            with st.spinner("Computing location features..."):
                prepared = prepare_listings(clean, state.builder(), start)
            st.success(f"{len(prepared)} listing(s) passed the checks.")
            st.dataframe(prepared[["point_id", "latitude", "longitude", "ilan_tarihi", "imar_durumu", "m2",
                                   "fiyat_tl", "unit_tl_m2"]].round(2), hide_index=True, width="stretch")
            digest = hashlib.sha256(file.getvalue()).hexdigest()
            added = st.session_state.get("up_added") == digest
            if st.button("Add these listings to the training data", type="primary", disabled=added):
                st.session_state["up_added"] = digest
                n = add_pending(prepared)
                st.success(f"Added. {n} listing(s) are waiting for the next model update.")

    pending = load_pending()
    if len(pending):
        st.subheader(f"Waiting for the next update ({len(pending)})")
        st.dataframe(pending[["point_id", "ilan_tarihi", "imar_durumu", "m2", "fiyat_tl", "unit_tl_m2"]].round(2),
                     hide_index=True, width="stretch")
        if st.button("Discard the waiting listings"):
            clear_pending()
            st.rerun()

with tab_layers:
    st.write("Add features, such as new schools or a bus line, to one of the distance layers. "
             "GeoJSON may hold points, lines or polygons; a CSV needs latitude and longitude columns.")
    layers = sorted(set(DISTANCES.values()))
    layer = st.selectbox("Layer", layers)
    st.download_button("Download point layer template (CSV)", (cfg.TEMPLATES / "layer_template.csv").read_bytes(),
                       "layer_template.csv", "text/csv")
    lfile = st.file_uploader("Feature layer file (.geojson or .csv)", type=["geojson", "json", "csv"],
                             key="up_layer")
    if lfile is not None:
        try:
            gdf = read_layer(lfile.name, lfile.getvalue())
        except UploadError as err:
            show_errors(err)
        else:
            st.success(f"{len(gdf)} feature(s) passed the checks "
                       f"({', '.join(sorted(gdf.geom_type.unique()))}).")
            if st.button(f"Add to layer '{layer}'", type="primary"):
                save_layer(gdf, layer)
                state.clear_caches()
                st.success("Layer updated. Run Update model to retrain with it.")
    files = uploaded_layers()
    if files:
        st.subheader("Uploaded layer files")
        st.dataframe(pd.DataFrame({"File": [p.name for p in files]}), hide_index=True, width="stretch")
