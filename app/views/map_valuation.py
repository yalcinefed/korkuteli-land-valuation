import folium
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from core import charts, mapping, state, ui
from core import config as cfg
from core.engine import LocationError, ad_features, value_point

ui.page_header("Map & valuation",
               "Click anywhere inside Korkuteli for an estimate, or click a listing to compare its asking "
               "price with the model.")

with st.sidebar:
    st.subheader("Parcel")
    group = ui.group_select("map_group")
    m2 = ui.area_input("map_m2", state.reference_m2(group))
    tapu = ui.tapu_select("map_tapu")
    show_grid = st.toggle("Predicted value layer", value=True, key="map_layer")
    basemap = ui.basemap_toggle("map_basemap")

listings = state.listings()
values = state.grid_values(group, m2, tapu)
median = float(np.median(values))
breaks = mapping.value_breaks(values)
colors = mapping.VALUE_COLORS[:len(breaks) - 1]

m = mapping.base_map(basemap)
if show_grid:
    mapping.overlay(state.grid(), values, breaks, colors, f"Predicted TL/m² ({cfg.GROUPS[group]})").add_to(m)
mapping.add_listings(m, listings)
folium.LayerControl(collapsed=True).add_to(m)

col_map, col_info = st.columns([3, 2], gap="medium")
with col_map:
    out = st_folium(m, height=620, use_container_width=True, key="map_main",
                    returned_objects=["last_clicked", "last_object_clicked"])

with col_info:
    click = mapping.latest_click(out, st.session_state, "map_main_click")
    row = mapping.nearest_listing(listings, click[1], click[2]) if click and click[0] == "object" else None
    if row is not None:
        st.markdown(f"##### Listing #{row['point_id']} · {row['imar_durumu']} · {row['m2']:,.0f} m²")
        ui.verdict(row["value_class"], row["price_ratio"] - 1)
        c1, c2 = st.columns(2)
        c1.metric("Asking (TL/m²)", f"{row['unit_tl_m2']:,.0f}")
        c2.metric("Predicted (TL/m²)", f"{row['predicted_tl_m2']:,.0f}",
                  help="Out-of-fold prediction: the model was not trained on this listing's price.")
        st.altair_chart(charts.fair_band(row["unit_tl_m2"], row["predicted_tl_m2"], cfg.FAIR_BAND,
                                         row["value_class"]), width="stretch")
        with st.expander("Listing details"):
            st.dataframe(pd.DataFrame({
                "Field": ["Listing date", "Asking price (TL)", "Kaks", "Gabari (m)", "Latitude", "Longitude"],
                "Value": [row["ilan_tarihi"], f"{row['fiyat_tl']:,.0f}",
                          "–" if pd.isna(row["kaks"]) else str(row["kaks"]),
                          "–" if pd.isna(row["gabari_m"]) else str(row["gabari_m"]),
                          f"{row['latitude']:.6f}", f"{row['longitude']:.6f}"]}),
                hide_index=True, width="stretch")
    elif click:
        lat, lon = click[1], click[2]
        st.markdown(f"##### Location {lat:.5f}, {lon:.5f}")
        try:
            value, loc = value_point(state.builder(), state.version().model, lat, lon, ad_features(group, m2, tapu))
        except LocationError as err:
            st.error(str(err))
        else:
            c1, c2 = st.columns(2)
            c1.metric("Predicted (TL/m²)", f"{value:,.0f}")
            c2.metric("Price index", f"{value / median * 100:,.0f}",
                      delta=f"{value / median * 100 - 100:+.0f} vs median", help="Study-area median = 100")
            st.metric(f"Estimated value of a {m2:,.0f} m² parcel", f"{value * m2:,.0f} TL")
            st.caption(f"{cfg.GROUPS[group]}, {'Müstakil' if tapu else 'Hisseli'} tapu. Change these in the sidebar.")
            with st.expander("Location features"):
                feats = loc.T.reset_index()
                feats.columns = ["Feature", "Value"]
                st.dataframe(feats.round(3), hide_index=True, width="stretch")
    else:
        st.info("Click the map to get an estimate.")
    st.html(mapping.class_legend_html())
    if show_grid:
        st.html(mapping.legend_html(f"Predicted value, TL/m² · {cfg.GROUPS[group]}, {m2:,.0f} m²", breaks, colors))

st.subheader("Listings and predictions")
left, right = st.columns([3, 2], gap="medium")
with left:
    st.markdown("**Asking price vs predicted value** · hover a point for details, scroll to zoom")
    st.altair_chart(charts.asking_vs_predicted(listings, cfg.FAIR_BAND,
                                               highlight=None if row is None else int(row["point_id"])),
                    width="stretch")
with right:
    st.markdown("**Listings by value class**")
    st.altair_chart(charts.class_counts(listings), width="stretch")
    st.markdown(f"**Predicted value across the study area** · {cfg.GROUPS[group]}")
    st.altair_chart(charts.value_histogram(values, breaks, colors), width="stretch")
