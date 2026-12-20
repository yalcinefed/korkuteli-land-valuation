"""Paths and constants shared by the web application."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

PROJECT_TITLE = "A GIS and ML-Based Land Parcel Valuation System for Decision Support"
STUDY_AREA = "Korkuteli, Antalya, Türkiye"
COURSE = "CME434 Geographic Information Systems, Karabük University"
STUDENTS = [
    ("Yalçın Efe Demirtaş", "2210213007"),
    ("Cafer Mert Kalay", "2210213302"),
    ("Ali Mert Tarlacık", "2210213003"),
]
SUPERVISOR = "Dr. Öğr. Üyesi Sohaib K. M. Abujayyab"
DISCLAIMER = "Estimates are for guidance only and are not an official appraisal by a licensed valuation expert."

LINKS = {
    "GitHub repository": "https://github.com/yalcinefed/korkuteli-land-valuation",
    "Zenodo archive": "https://doi.org/10.5281/zenodo.25418582",
    "Hosted system": "https://korkuteli-land-valuation.streamlit.app",
}

MODEL_PATH = ROOT / "models" / "best_model.joblib"
META_PATH = ROOT / "models" / "model_metadata.json"
POINTS_CSV = ROOT / "data" / "processed" / "value_points.csv"
OOF_CSV = ROOT / "outputs" / "tables" / "oof_predictions.csv"
BOUNDARY_GPKG = ROOT / "data" / "raw" / "boundary" / "korkuteli_osm.gpkg"
GRID_TEMPLATE = ROOT / "data" / "raw" / "gee" / "korkuteli_elevation.tif"
VALUE_RASTERS = ROOT / "outputs" / "rasters"
TEMPLATES = ROOT / "app" / "templates"
RUNTIME = ROOT / "app" / "runtime"

GRID_STEP = 3
GRID_RES_M = 90
FAIR_BAND = 0.15
BLOCK_M = 5000
CV_FOLDS = 5
SEED = 42

GROUPS = {
    "tarla_arazi": "Tarla / Arazi (unzoned)",
    "bag_bahce": "Bağ & Bahçe",
    "konut": "Konut (residential zoning)",
    "ticari_diger": "Ticari / other zoned",
}
GROUP_IMARLI = {"tarla_arazi": 0, "bag_bahce": 0, "konut": 1, "ticari_diger": 1}
VALUE_CLASSES = ["Underpriced", "Fair", "Overpriced"]
CLASS_COLORS = {"Underpriced": "#0072B2", "Fair": "#9CA3AF", "Overpriced": "#D55E00"}
CLASS_SYMBOLS = {"Underpriced": "▼", "Fair": "●", "Overpriced": "▲"}

INDEX_BREAKS = [0, 50, 75, 90, 110, 125, 150, 200, 10_000]
INDEX_LABELS = ["< 50", "50–75", "75–90", "90–110", "110–125", "125–150", "150–200", "> 200"]
INDEX_COLORS = ["#313695", "#4575b4", "#abd9e9", "#ffffbf", "#fee090", "#fdae61", "#f46d43", "#a50026"]

SCENARIO_LAYERS = {
    "parks": ("Park", "dist_park_m"),
    "schools": ("School", "dist_school_m"),
    "health": ("Health facility", "dist_health_m"),
    "bus_stops": ("Public transport stop / station", "dist_bus_stop_m"),
    "main_roads": ("Main road access point", "dist_main_road_m"),
}
