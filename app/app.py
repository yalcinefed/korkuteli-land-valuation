"""Korkuteli land valuation web GIS. Run with: streamlit run app/app.py"""

import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import streamlit as st  # noqa: E402

from core import config as cfg  # noqa: E402

st.set_page_config(page_title="Korkuteli Land Valuation", layout="wide")

from core import state, ui  # noqa: E402

VIEWS = APP_DIR / "views"
nav = st.navigation({
    "Maps": [
        st.Page(VIEWS / "map_valuation.py", title="Map & valuation", default=True),
        st.Page(VIEWS / "price_index.py", title="Price index map"),
        st.Page(VIEWS / "search.py", title="Search & filter"),
    ],
    "Analysis": [
        st.Page(VIEWS / "fair_price.py", title="Fair-price check"),
        st.Page(VIEWS / "scenarios.py", title="Scenarios"),
    ],
    "Data & model": [
        st.Page(VIEWS / "upload.py", title="Upload data"),
        st.Page(VIEWS / "update_model.py", title="Update model"),
        st.Page(VIEWS / "download.py", title="Download results"),
        st.Page(VIEWS / "about.py", title="Method & data"),
    ],
})

ui.style()
model = state.version()
listings = state.listings()
r2 = model.meta.get("cv_metrics", {}).get("r2_tl_m2")
ui.header(model.label, [
    ("Listings collected by hand", f"{len(listings):,}"),
    ("Median asking price", f"{listings['unit_tl_m2'].median():,.0f} TL/m²"),
    ("Model R² (spatial CV)", "–" if r2 is None else f"{r2:.2f}"),
    ("Listings priced fairly (±15 %)", f"{(listings['value_class'] == 'Fair').mean():.0%}"),
])
nav.run()
