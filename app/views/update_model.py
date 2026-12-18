import numpy as np
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from core import charts, mapping, state, ui
from core import config as cfg
from core.engine import all_versions, reset_runtime, save_version, uploaded_layers
from core.modeling import RetrainError, clear_pending, load_pending, retrain

ui.page_header("Update model",
               f"Retrain with the uploaded data. Both versions are scored with {cfg.CV_FOLDS}-fold spatial block "
               f"cross-validation ({cfg.BLOCK_M / 1000:.0f} km blocks), keeping the model type and parameters.")

current = state.version()
pending = load_pending()
layers = uploaded_layers()
k1, k2, k3 = st.columns(3)
k1.metric("Training listings", f"{len(current.listings)}")
k2.metric("New listings waiting", f"{len(pending)}")
k3.metric("Uploaded layer files", f"{len(layers)}")

with st.sidebar:
    group = ui.group_select("um_group")

if st.button("Retrain and update", type="primary", disabled=not len(pending) and not layers):
    try:
        with st.spinner("Retraining..."):
            before_values = state.grid().predict(current.model, group, state.reference_m2(group))
            result = retrain(current, pending, state.builder())
    except RetrainError as err:
        st.error(f"The model was not updated. {err}")
        st.stop()
    with st.spinner("Saving the new version..."):
        save_version(result.version)
        clear_pending()
        state.clear_caches()
        after_values = state.grid().predict(result.version.model, group, state.reference_m2(group))
    st.session_state["um_result"] = {
        "before": result.before, "after": result.after, "group": group,
        "before_label": current.label, "after_label": result.version.label,
        "before_values": before_values, "after_values": after_values}
    st.rerun()
if not len(pending) and not layers and "um_result" not in st.session_state:
    st.info("Upload new listings or feature layers first (Upload data page).")

res = st.session_state.get("um_result")
if res:
    st.success(f"Model updated: {res['before_label']} → {res['after_label']}")
    st.subheader("Accuracy before and after")
    b, a = res["before"], res["after"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Listings", f"{a['n_listings']}", delta=f"{a['n_listings'] - b['n_listings']:+d}")
    m2.metric("R² (TL/m²)", f"{a['r2_tl_m2']:.3f}", delta=f"{a['r2_tl_m2'] - b['r2_tl_m2']:+.3f}")
    m3.metric("RMSE (TL/m²)", f"{a['rmse_tl_m2']:,.0f}", delta=f"{a['rmse_tl_m2'] - b['rmse_tl_m2']:+,.0f}",
              delta_color="inverse")
    m4.metric("MAE (TL/m²)", f"{a['mae_tl_m2']:,.0f}", delta=f"{a['mae_tl_m2'] - b['mae_tl_m2']:+,.0f}",
              delta_color="inverse")
    bi, bmed = state.price_index(res["before_values"])
    ai, amed = state.price_index(res["after_values"])
    st.subheader(f"Price index maps, {cfg.GROUPS[res['group']]}")
    st.caption(f"100 = median: before {bmed:,.0f} TL/m², after {amed:,.0f} TL/m².")
    left, right, leg = st.columns([2, 2, 1])
    for col, idx, label, key in ((left, bi, res["before_label"], "um_before"),
                                 (right, ai, res["after_label"], "um_after")):
        with col:
            st.caption(label)
            m = mapping.base_map(False, zoom=9)
            mapping.overlay(state.grid(), idx, cfg.INDEX_BREAKS, cfg.INDEX_COLORS, "Price index").add_to(m)
            st_folium(m, height=380, use_container_width=True, key=key, returned_objects=[])
    with leg:
        st.html(mapping.index_legend_html())
    change = (res["after_values"] / res["before_values"] - 1) * 100
    st.caption(f"Change in predicted value: median {np.median(change):+.1f} %, "
               f"5th–95th percentile {np.percentile(change, 5):+.1f} % to {np.percentile(change, 95):+.1f} %.")

st.subheader("Model versions")
rows = pd.DataFrame([{"Version": v.meta["version"], "Model": v.meta["model"], "Trained on": v.meta["trained_on"],
                      "Listings": v.meta.get("n_training", len(v.listings)),
                      "R² (TL/m²)": v.meta["cv_metrics"].get("r2_tl_m2"),
                      "RMSE (TL/m²)": v.meta["cv_metrics"].get("rmse_tl_m2")} for v in all_versions()])
left, right = st.columns([2, 3], gap="medium")
with left:
    st.altair_chart(charts.version_history(rows), width="stretch")
with right:
    st.dataframe(rows, hide_index=True, width="stretch", column_config={
        "R² (TL/m²)": st.column_config.NumberColumn(format="%.3f"),
        "RMSE (TL/m²)": st.column_config.NumberColumn(format="%.0f")})

with st.expander("Restore the original model"):
    st.write("Deletes all uploaded listings, uploaded layers and retrained versions.")
    if st.checkbox("I understand that the uploaded data will be removed"):
        if st.button("Restore the original model"):
            reset_runtime()
            st.session_state.pop("um_result", None)
            state.clear_caches()
            st.rerun()
