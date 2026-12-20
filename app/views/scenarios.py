import folium
import numpy as np
import streamlit as st
from streamlit_folium import st_folium

from core import charts, mapping, state, ui
from core import config as cfg
from core.engine import inside_boundary, to_projected

ui.page_header("Scenarios",
               "Place a new park, school or bus stop on the map, or change emsal and gabari, and see where "
               "the predicted value moves.")

with st.sidebar:
    st.subheader("Parcel")
    group = ui.group_select("sc_group", default="konut")
    m2 = ui.area_input("sc_m2", state.reference_m2(group))
    tapu = 1
    basemap = ui.basemap_toggle("sc_basemap")

points = st.session_state.setdefault("sc_points", [])
c1, c2, c3 = st.columns(3)
layer = c1.selectbox("New facility type", list(cfg.SCENARIO_LAYERS),
                     format_func=lambda k: cfg.SCENARIO_LAYERS[k][0])
kaks = c2.number_input("Emsal / kaks (0 = not stated)", 0.0, 5.0, 0.0, 0.05)
gabari = c3.number_input("Gabari in m (0 = not stated)", 0.0, 60.0, 0.0, 0.5)
st.caption("Few training listings state emsal or gabari, so the model reacts only weakly to them.")

grid = state.grid()
base = state.grid_values(group, m2, tapu)
overrides = {}
for key, (_, col) in cfg.SCENARIO_LAYERS.items():
    pts = [p for p in points if p["layer"] == key]
    if pts:
        px, py = to_projected(np.array([p["lat"] for p in pts]), np.array([p["lon"] for p in pts]))
        d = np.min(np.hypot(grid.x[:, None] - px[None, :], grid.y[:, None] - py[None, :]), axis=1)
        overrides[col] = np.minimum(grid.loc[col].to_numpy(), d)
changed = bool(overrides) or kaks > 0 or gabari > 0
new = grid.predict(state.version().model, group, m2, tapu, kaks or None, gabari or None, overrides) if changed else base
delta_pct = (new / base - 1) * 100

m = mapping.base_map(basemap)
legend = None
if changed:
    breaks = mapping.delta_breaks(delta_pct)
    mapping.overlay(grid, delta_pct, breaks, mapping.DELTA_COLORS, "Change in predicted value (%)",
                    transparent=(3,)).add_to(m)
    labels = [f"{a:+.1f} – {b:+.1f}" for a, b in zip(breaks[:-1], breaks[1:])]
    labels[3] = "No change (within ±0.5, not drawn)"
    legend = mapping.legend_html("Change in predicted value (%)", breaks, mapping.DELTA_COLORS, labels)
for p in points:
    folium.Marker((p["lat"], p["lon"]), tooltip=f"New {cfg.SCENARIO_LAYERS[p['layer']][0].lower()}",
                  icon=folium.DivIcon(icon_size=(26, 26), icon_anchor=(13, 13), html=(
                      '<div style="width:26px;height:26px;border-radius:8px;background:#E9B949;color:#14213D;'
                      'border:2px solid #14213D;font-weight:700;text-align:center;line-height:21px">+</div>'))).add_to(m)

left, right = st.columns([3, 2], gap="medium")
with left:
    out = st_folium(m, height=560, use_container_width=True, key="sc_map", returned_objects=["last_clicked"])
    if out and out.get("last_clicked"):
        click = (round(out["last_clicked"]["lat"], 6), round(out["last_clicked"]["lng"], 6))
        if click != st.session_state.get("sc_last_click"):
            st.session_state["sc_last_click"] = click
            if inside_boundary(*click)[0]:
                points.append({"layer": layer, "lat": click[0], "lon": click[1]})
                st.rerun()
            else:
                st.error("Place new facilities inside the study area.")
    b1, b2 = st.columns(2)
    if b1.button("Remove last facility", disabled=not points):
        points.pop()
        st.rerun()
    if b2.button("Clear all facilities", disabled=not points):
        points.clear()
        st.rerun()
with right:
    if not changed:
        st.info("Click the map to place the selected facility, or set emsal / gabari above.")
    else:
        affected = np.abs(delta_pct) >= 0.5
        cell_km2 = (cfg.GRID_RES_M / 1000) ** 2
        k1, k2 = st.columns(2)
        k1.metric("Before (TL/m²)", f"{np.median(base):,.0f}", help="Median predicted value")
        k2.metric("After (TL/m²)", f"{np.median(new):,.0f}",
                  delta=f"{(np.median(new) / np.median(base) - 1) * 100:+.2f} %")
        k1, k2 = st.columns(2)
        k1.metric("Changed (km²)", f"{affected.sum() * cell_km2:,.1f}", help="Area where the value changes by 0.5 % or more")
        k2.metric("Mean change there", f"{delta_pct[affected].mean():+.1f} %" if affected.any() else "–")
        if affected.any():
            st.markdown("**How much the value changes, by area**")
            st.altair_chart(charts.change_histogram(delta_pct), width="stretch")
    if legend:
        st.html(legend)
    if points:
        st.markdown(f"**New facilities ({len(points)})**")
        st.dataframe([{"Type": cfg.SCENARIO_LAYERS[p["layer"]][0], "Latitude": p["lat"], "Longitude": p["lon"]}
                      for p in points], hide_index=True, width="stretch")
