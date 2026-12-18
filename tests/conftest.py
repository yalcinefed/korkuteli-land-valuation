import sys
from pathlib import Path

import pandas as pd
import pytest

APP_DIR = Path(__file__).resolve().parents[1] / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))


@pytest.fixture
def listing_rows() -> pd.DataFrame:
    return pd.DataFrame({
        "latitude": [37.0702, 37.1250],
        "longitude": [30.2015, 30.1500],
        "ilan_tarihi": ["2026-12-17", "2026-12-17"],
        "imar_durumu": ["Konut", "Tarla"],
        "m2": [500, 5000],
        "fiyat_tl": [2_000_000, 2_500_000],
        "kaks": [0.6, None],
        "gabari_m": [6.5, None],
        "tapu_durumu": ["Müstakil Tapulu", "Hisseli Tapu"],
    })
