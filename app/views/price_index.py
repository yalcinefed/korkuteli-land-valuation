import folium
import numpy as np
import streamlit as st
from streamlit_folium import st_folium

from core import charts, mapping, state, ui
from core import config as cfg

ui.page_header("Price index map",
               "Each 90 m cell as an index of the study-area median (100) for the selected parcel type.")

with st.sidebar:
    group = ui.group_select("pi_group")
    m2 = ui.area_input("pi_m2", state.reference_m2(group))
    show_points = st.toggle("Show listings", value=False, key="pi_points")
    basemap = ui.basemap_toggle("pi_basemap")

values = state.grid_values(group, m2)
index, median = state.price_index(values)
m = mapping.base_map(basemap)
mapping.overlay(state.grid(), index, cfg.INDEX_BREAKS, cfg.INDEX_COLORS, "Price index").add_to(m)
if show_points:
    mapping.add_listings(m, state.listings())
folium.LayerControl(collapsed=True).add_to(m)

left, right = st.columns([3, 2], gap="medium")
with left:
    st_folium(m, height=600, use_container_width=True, key="pi_map", returned_objects=[])
with right:
    c1, c2 = st.columns(2)
    c1.metric("Index 100 equals (TL/m²)", f"{median:,.0f}")
    c2.metric("Area above the median", f"{(index > 100).mean():.0%}")
    st.html(mapping.index_legend_html())
    st.markdown("**Share of the study area in each index class**")
    st.altair_chart(charts.index_shares(index, median), width="stretch")
    top = np.percentile(values, 90)
    st.caption(f"The most valuable 10 % of the area is predicted above {top:,.0f} TL/m².")
