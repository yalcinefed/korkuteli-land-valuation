"""Download the OpenStreetMap layers used as accessibility features for Korkuteli."""

from datetime import date
from pathlib import Path

import geopandas as gpd
import osmnx as ox
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BOUNDARY_DIR = ROOT / "data" / "raw" / "boundary"
OSM_DIR = ROOT / "data" / "raw" / "osm"
PLACE = "Korkuteli, Antalya, Türkiye"
CRS = "EPSG:5254"
BUFFER_M = 3000
OVERPASS_URL = "https://overpass-api.de/api"
MAX_QUERY_AREA_M2 = 5000 * 1000 * 1000

MAIN_ROADS = ["motorway", "trunk", "primary", "secondary",
              "motorway_link", "trunk_link", "primary_link", "secondary_link"]
LOCAL_ROADS = ["tertiary", "tertiary_link", "unclassified", "residential", "living_street"]

LAYERS = {
    "main_roads": {"highway": MAIN_ROADS},
    "local_roads": {"highway": LOCAL_ROADS},
    "schools": {"amenity": ["school", "kindergarten", "college", "university"]},
    "health": {"amenity": ["hospital", "clinic", "doctors"], "healthcare": True},
    "parks": {"leisure": ["park", "playground", "garden"]},
    "water": {"waterway": ["river", "stream", "canal"], "natural": ["water"]},
    "bus_stops": {"highway": ["bus_stop"], "amenity": ["bus_station"],
                  "public_transport": ["platform", "stop_position", "station"]},
    "settlements": {"place": ["town", "village", "hamlet", "neighbourhood", "suburb", "quarter"]},
    "industry": {"landuse": ["industrial"]},
}
LINE_LAYERS = {"main_roads", "local_roads", "water"}


def boundary() -> gpd.GeoDataFrame:
    gdf = ox.geocode_to_gdf(PLACE)[["geometry"]].assign(name="Korkuteli", source="OpenStreetMap")
    return gdf.to_crs(CRS)


def fetch(polygon_wgs84, tags: dict, lines: bool) -> gpd.GeoDataFrame:
    gdf = ox.features_from_polygon(polygon_wgs84, tags).reset_index()
    keep = [c for c in ["element", "id", "name", *tags.keys()] if c in gdf.columns]
    gdf = gdf[keep + ["geometry"]]
    geom_types = gdf.geom_type
    if lines:
        gdf = gdf[geom_types.isin(["LineString", "MultiLineString", "Polygon", "MultiPolygon"])]
    for col in gdf.columns:
        if col != "geometry" and gdf[col].dtype == object:
            gdf[col] = gdf[col].astype(str)
    return gdf.to_crs(CRS)


def main() -> None:
    BOUNDARY_DIR.mkdir(parents=True, exist_ok=True)
    OSM_DIR.mkdir(parents=True, exist_ok=True)
    ox.settings.use_cache = True
    ox.settings.cache_folder = str(ROOT / ".osm_cache")
    ox.settings.requests_timeout = 300
    ox.settings.overpass_url = OVERPASS_URL
    ox.settings.max_query_area_size = MAX_QUERY_AREA_M2

    bnd = boundary()
    bnd.to_file(BOUNDARY_DIR / "korkuteli_osm.gpkg", layer="boundary", driver="GPKG")
    area = gpd.GeoSeries(bnd.buffer(BUFFER_M), crs=CRS).to_crs("EPSG:4326").union_all()

    out = OSM_DIR / "korkuteli_osm.gpkg"
    out.unlink(missing_ok=True)
    rows = []
    for name, tags in LAYERS.items():
        gdf = fetch(area, tags, name in LINE_LAYERS)
        gdf.to_file(out, layer=name, driver="GPKG")
        rows.append({"layer": name, "features": len(gdf),
                     "tags": "; ".join(f"{k}={v}" for k, v in tags.items())})
        print(f"{name}: {len(gdf)}")

    meta = pd.DataFrame(rows).assign(source="OpenStreetMap contributors (ODbL) via Overpass API",
                                     download_date=date.today().isoformat(), crs=CRS,
                                     area=f"{PLACE} boundary + {BUFFER_M} m buffer")
    meta.to_csv(OSM_DIR / "korkuteli_osm_metadata.csv", index=False)


if __name__ == "__main__":
    main()
