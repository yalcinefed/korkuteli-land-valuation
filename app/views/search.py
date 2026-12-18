import folium
import numpy as np
import streamlit as st
from streamlit_folium import st_folium

from core import charts, mapping, state, ui
from core import config as cfg

ui.page_header("Search & filter",
               "Filter the listings by budget, area and zoning. The best-value options have the lowest "
               "asking / predicted ratio.")

df = state.listings()
with st.sidebar:
    st.subheader("Search")
    max_m = float(np.ceil(df["fiyat_tl"].max() / 1e5) / 10)
    budget_m = st.slider("Budget, total asking price (million TL)", 0.0, max_m,
                         (0.0, round(float(df["fiyat_tl"].quantile(0.75)) / 1e6, 1)), step=0.1, format="%.1f")
    budget = (budget_m[0] * 1e6, budget_m[1] * 1e6)
    area = st.slider("Area (m²)", 0, int(df["m2"].max()), (0, int(df["m2"].max())), step=50)
    imar = st.multiselect("İmar durumu", sorted(df["imar_durumu"].unique()),
                          default=sorted(df["imar_durumu"].unique()))
    classes = st.multiselect("Value class", cfg.VALUE_CLASSES, default=cfg.VALUE_CLASSES)
    top_n = st.number_input("Best-value options to highlight", 1, 30, 10)
    show_grid = st.toggle("Predicted value layer", value=False, key="search_layer")
    layer_group = ui.group_select("search_group", "Value layer zoning group") if show_grid else None
    basemap = ui.basemap_toggle("search_basemap")

df = df.assign(unit_tl_m2=df["unit_tl_m2"].round(), predicted_tl_m2=df["predicted_tl_m2"].round())
sel = df[df["fiyat_tl"].between(*budget) & df["m2"].between(*area) & df["imar_durumu"].isin(imar)
         & df["value_class"].isin(classes)].sort_values("price_ratio")
best = sel.head(int(top_n))

counts = sel["value_class"].value_counts()
k1, k2, k3, k4 = st.columns(4)
k1.metric("Matching listings", f"{len(sel)}", delta=f"{len(sel) - len(df)} vs all", delta_color="off")
for col, cls in zip((k2, k3, k4), cfg.VALUE_CLASSES):
    col.metric(f"{cfg.CLASS_SYMBOLS[cls]} {cls}", f"{counts.get(cls, 0)}")

m = mapping.base_map(basemap)
legend = None
if show_grid:
    values = state.grid_values(layer_group)
    breaks = mapping.value_breaks(values)
    colors = mapping.VALUE_COLORS[:len(breaks) - 1]
    mapping.overlay(state.grid(), values, breaks, colors, "Predicted TL/m²").add_to(m)
    legend = mapping.legend_html(f"Predicted value, TL/m² · {cfg.GROUPS[layer_group]}", breaks, colors)
mapping.add_listings(m, sel, name="Matching listings")
fg = folium.FeatureGroup(name="Best-value options")
for rank, r in enumerate(best.itertuples(), start=1):
    folium.Marker((r.latitude, r.longitude), tooltip=f"Best value #{rank}: listing #{r.point_id}",
                  icon=folium.DivIcon(icon_size=(24, 24), icon_anchor=(12, 32), html=(
                      f'<div style="background:#E9B949;color:#14213D;border:2px solid #14213D;border-radius:50%;'
                      f'width:24px;height:24px;text-align:center;line-height:20px;font-size:11px;'
                      f'font-weight:700">{rank}</div>'))).add_to(fg)
fg.add_to(m)
folium.LayerControl(collapsed=True).add_to(m)

if sel.empty:
    st.warning("No listing matches these filters.")
left, right = st.columns([3, 2], gap="medium")
with left:
    st_folium(m, height=560, use_container_width=True, key="search_map", returned_objects=[])
with right:
    if not sel.empty:
        st.markdown(f"**Top {len(best)} best-value options** · amber numbers on the map")
        st.altair_chart(charts.best_value_ranking(best), width="stretch")
    st.html(mapping.class_legend_html())
    if legend:
        st.html(legend)

COLUMNS = {
    "point_id": st.column_config.NumberColumn("ID", format="%d"),
    "ilan_tarihi": st.column_config.TextColumn("Listing date"),
    "imar_durumu": st.column_config.TextColumn("İmar"),
    "m2": st.column_config.NumberColumn("Area (m²)", format="localized"),
    "fiyat_tl": st.column_config.NumberColumn("Asking price (TL)", format="localized"),
    "unit_tl_m2": st.column_config.NumberColumn("Asking TL/m²", format="localized"),
    "predicted_tl_m2": st.column_config.NumberColumn("Predicted TL/m²", format="localized"),
    "price_ratio": st.column_config.ProgressColumn("Asking / predicted", format="%.2f", min_value=0.0,
                                                   max_value=float(max(2.0, sel["price_ratio"].max())) if len(sel)
                                                   else 2.0),
    "value_class": st.column_config.TextColumn("Value class"),
}
if not sel.empty:
    with st.expander(f"All {len(sel)} matching listings as a table"):
        st.dataframe(sel[list(COLUMNS)], column_config=COLUMNS, hide_index=True, width="stretch")
