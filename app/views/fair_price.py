import folium
import streamlit as st
from streamlit_folium import st_folium

from core import charts, mapping, state, ui
from core import config as cfg
from core.engine import LocationError, ad_features, classify, value_point

TOWN_CENTRE = (37.0658, 30.1956)

ui.page_header("Fair-price check",
               "An asking price inside the band around the predicted value is fair; below it is underpriced, "
               "above it overpriced.")

c1, c2 = st.columns([1, 2])
band = c1.slider("Fair band (± %)", 5, 30, int(cfg.FAIR_BAND * 100), step=1) / 100
mode = c2.segmented_control("Parcel", ["Enter a parcel", "Select a listing"], default="Enter a parcel",
                            required=True)


def result(asking_unit: float, predicted_unit: float, m2: float) -> None:
    cls = str(classify([asking_unit], [predicted_unit], band)[0])
    ui.verdict(cls, asking_unit / predicted_unit - 1)
    k1, k2 = st.columns(2)
    k1.metric("Asking (M TL)", f"{asking_unit * m2 / 1e6:,.2f}", help=f"{asking_unit * m2:,.0f} TL, "
              f"{asking_unit:,.0f} TL/m²")
    k2.metric("Model (M TL)", f"{predicted_unit * m2 / 1e6:,.2f}", help=f"{predicted_unit * m2:,.0f} TL, "
              f"{predicted_unit:,.0f} TL/m²", delta=f"{(asking_unit - predicted_unit) * m2 / 1e6:+,.2f} M TL",
              delta_color="off")
    st.altair_chart(charts.fair_band(asking_unit, predicted_unit, band, cls), width="stretch")
    st.caption(f"Grey band: fair range {predicted_unit * (1 - band):,.0f} – {predicted_unit * (1 + band):,.0f} TL/m². "
               "Black tick: predicted value.")


if mode == "Select a listing":
    df = state.version().listings_with_predictions(band)
    labels = {r.point_id: f"#{r.point_id} · {r.imar_durumu} · {r.m2:,.0f} m² · {r.fiyat_tl:,.0f} TL"
              for r in df.itertuples()}
    pid = st.selectbox("Listing", list(labels), format_func=labels.get)
    row = df.set_index("point_id").loc[pid]
    left, right = st.columns([3, 2], gap="medium")
    with right:
        result(row["unit_tl_m2"], row["predicted_tl_m2"], row["m2"])
        st.caption("Out-of-fold prediction: the model was not trained on this listing's price.")
    with left:
        basemap = ui.basemap_toggle("fp_listing_basemap")
        m = mapping.base_map(basemap, (row["latitude"], row["longitude"]), zoom=14)
        popup_row = {**row.to_dict(), "point_id": pid}
        folium.Marker((row["latitude"], row["longitude"]), tooltip=f"Listing #{pid}",
                      icon=mapping.class_icon(row["value_class"], size=26),
                      popup=folium.Popup(mapping.listing_popup(popup_row), max_width=320)).add_to(m)
        st_folium(m, height=440, use_container_width=True, key="fp_listing_map", returned_objects=[])
    st.markdown("**Where this listing sits among all listings**")
    st.altair_chart(charts.asking_vs_predicted(df, band, highlight=int(pid), height=340), width="stretch")
else:
    lat0, lon0 = st.session_state.get("fp_point", TOWN_CENTRE)
    left, right = st.columns([3, 2], gap="medium")
    with left:
        basemap = ui.basemap_toggle("fp_basemap")
        m = mapping.base_map(basemap)
        folium.Marker((lat0, lon0), tooltip="Parcel location").add_to(m)
        out = st_folium(m, height=560, use_container_width=True, key="fp_map", returned_objects=["last_clicked"])
        st.caption("Click the map to set the parcel location, or type the coordinates.")
        if out and out.get("last_clicked"):
            click = (round(out["last_clicked"]["lat"], 6), round(out["last_clicked"]["lng"], 6))
            if click != st.session_state.get("fp_last_click"):
                st.session_state["fp_last_click"] = click
                st.session_state["fp_point"] = click
                st.session_state.pop("fp_result", None)
                st.rerun()
    with right:
        with st.form("fp_form"):
            c1, c2 = st.columns(2)
            lat = c1.number_input("Latitude", value=float(lat0), format="%.6f")
            lon = c2.number_input("Longitude", value=float(lon0), format="%.6f")
            group = ui.group_select("fp_group", "İmar durumu (zoning group)")
            c1, c2 = st.columns(2)
            with c1:
                m2 = ui.area_input("fp_m2", 1000)
            asking = c2.number_input("Asking price (TL)", min_value=1_000.0, value=1_500_000.0, step=10_000.0,
                                     format="%.0f")
            tapu = ui.tapu_select("fp_tapu")
            c1, c2 = st.columns(2)
            kaks = c1.number_input("Kaks / emsal (0 = not stated)", min_value=0.0, max_value=5.0, value=0.0,
                                   step=0.05)
            gabari = c2.number_input("Gabari in m (0 = not stated)", min_value=0.0, max_value=60.0, value=0.0,
                                     step=0.5)
            submitted = st.form_submit_button("Check the price", type="primary", width="stretch")
        if submitted:
            st.session_state["fp_point"] = (lat, lon)
            try:
                pred, _ = value_point(state.builder(), state.version().model, lat, lon,
                                      ad_features(group, m2, tapu, kaks or None, gabari or None))
            except LocationError as err:
                st.session_state["fp_result"] = {"error": str(err)}
            else:
                st.session_state["fp_result"] = {"asking_unit": asking / m2, "pred": pred, "m2": m2}
        res = st.session_state.get("fp_result")
        if res and "error" in res:
            st.error(res["error"])
        elif res:
            result(res["asking_unit"], res["pred"], res["m2"])
