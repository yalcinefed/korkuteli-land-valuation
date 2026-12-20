# Data dictionary

Dataset: `regression_dataset.csv` and the `value_points` layers (`value_points.gpkg`, `value_points.geojson`, `value_points_shp/value_points.shp`, `value_points.csv`).
One row is one land listing (parcel centroid). Study area: Korkuteli district, Antalya, Türkiye.
Projected coordinate system: TUREF / TM30 (EPSG:5254). Geographic coordinates: WGS 84 (EPSG:4326).

## Listings

300 "Satılık Arsa" listings were collected manually from publicly visible listings on sahibinden.com (79) and emlakjet.com (221) on 2026-12-16 and 2026-12-17. Listing dates range from 2026-10-15 to 2026-12-17. Parcel coordinates were taken from the location map of each listing. Listing numbers, URLs, parcel numbers and seller type are kept in the private report appendix and are not published.

## Identifiers and coordinates

| Column | Unit | Description | Source |
|---|---|---|---|
| point_id | – | Sequential point identifier | Generated |
| latitude | decimal degrees | Parcel centroid latitude (EPSG:4326) | Listing map |
| longitude | decimal degrees | Parcel centroid longitude (EPSG:4326) | Listing map |
| x | m | Easting, EPSG:5254 | Projected from latitude/longitude |
| y | m | Northing, EPSG:5254 | Projected from latitude/longitude |

## Listing attributes and label

| Column | Unit | Description | Source |
|---|---|---|---|
| ilan_tarihi | date | Listing date | Listing |
| imar_durumu | category | Zoning status as given in the listing | Listing |
| imar_grup | category | Zoning group: tarla_arazi, bag_bahce, konut, ticari_diger | Derived from imar_durumu |
| m2 | m² | Parcel area | Listing |
| fiyat_tl | TL | Asking price | Listing |
| unit_tl_m2 | TL/m² | Unit price, fiyat_tl / m2 (model label) | Derived |
| log_unit_tl_m2 | ln(TL/m²) | Natural logarithm of unit_tl_m2 | Derived |

## Model features: listing details

| Column | Unit | Description | Source |
|---|---|---|---|
| log_m2 | ln(m²) | Natural logarithm of parcel area | Listing |
| imarli | 0/1 | 1 if the parcel is zoned for building (Konut, Villa, Ticari, Ticari + Konut, Sanayi, Diğer imarlı) | Listing |
| imar_konut | 0/1 | Zoning group konut (Konut, Villa) | Listing |
| imar_bag_bahce | 0/1 | Zoning group bag_bahce (Bağ & Bahçe) | Listing |
| imar_ticari_diger | 0/1 | Zoning group ticari_diger (Ticari, Ticari + Konut, Sanayi, Diğer imarlı) | Listing |
| kaks | ratio | Floor area ratio (Kaks / Emsal); empty when not stated (295 of 300) | Listing |
| gabari_m | m | Maximum building height (Gabari); empty when not stated (295 of 300) | Listing |
| tapu_mustakil | 0/1 | 1 if the title deed is Müstakil Tapulu (single owner) | Listing |

The reference zoning group is tarla_arazi (Tarla, Arazi, Diğer imarsız).

## Model features: accessibility (OpenStreetMap)

Straight-line distance in metres from the parcel centroid to the nearest feature, computed in EPSG:5254. OpenStreetMap contributors (ODbL), downloaded through the Overpass API on 2026-12-16 for the Korkuteli boundary with a 3 km buffer (`data/raw/osm/korkuteli_osm.gpkg`).

| Column | Unit | OSM layer | OSM tags |
|---|---|---|---|
| dist_centre_m | m | Korkuteli town centre | place=town, name=Korkuteli |
| dist_main_road_m | m | main_roads | highway=motorway, trunk, primary, secondary and links |
| dist_local_road_m | m | local_roads | highway=tertiary, unclassified, residential, living_street |
| dist_school_m | m | schools | amenity=school, kindergarten, college, university |
| dist_health_m | m | health | amenity=hospital, clinic, doctors; healthcare=* |
| dist_park_m | m | parks | leisure=park, playground, garden |
| dist_water_m | m | water | waterway=river, stream, canal; natural=water |
| dist_bus_stop_m | m | bus_stops | highway=bus_stop; amenity=bus_station; public_transport=* |
| dist_settlement_m | m | settlements | place=town, village, hamlet, neighbourhood, suburb, quarter |
| dist_industry_m | m | industry | landuse=industrial |

OpenStreetMap coverage of schools (2), health facilities (1), parks (14) and bus stops (16) in the district is sparse; these distances mostly follow the distance to the town centre.

## Model features: remote sensing (Google Earth Engine)

Exported by `src/gee/02_feature_rasters.js` to GeoTIFF in EPSG:5254 (`data/raw/gee/`) and sampled locally by `src/features.py`. Values with a radius are the mean of the raster cells within that distance of the parcel centroid.

| Column | Unit | Description | Dataset | Date | Resolution |
|---|---|---|---|---|---|
| ndvi_100m | index (−1 to 1) | Normalised Difference Vegetation Index (B8−B4)/(B8+B4), mean within 100 m | COPERNICUS/S2_SR_HARMONIZED, Cloud Score+ cs_cdf ≥ 0.6, median | 2026-05-01 to 2026-10-31 | 10 m, exported at 30 m |
| ndbi_100m | index (−1 to 1) | Normalised Difference Built-up Index (B11−B8)/(B11+B8), mean within 100 m | COPERNICUS/S2_SR_HARMONIZED, median | 2026-05-01 to 2026-10-31 | 20 m, exported at 30 m |
| mndwi_100m | index (−1 to 1) | Modified Normalised Difference Water Index (B3−B11)/(B3+B11), mean within 100 m | COPERNICUS/S2_SR_HARMONIZED, median | 2026-05-01 to 2026-10-31 | 20 m, exported at 30 m |
| viirs_rad | nW/cm²/sr | Night-time light radiance at the parcel | NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG avg_rad, median | 2025-11-01 to 2026-11-01 | 463 m, exported at 450 m |
| elevation_m | m | Terrain elevation at the parcel | COPERNICUS/DEM/GLO30 | 2011–2015 acquisition | 30 m |
| slope_deg_100m | degrees | Terrain slope, mean within 100 m | COPERNICUS/DEM/GLO30, ee.Terrain.slope | 2011–2015 acquisition | 30 m |
| built_share_500m | % | Share of built-up land cover (WorldCover class 50) within 500 m | ESA/WorldCover/v200 | 2021 | 10 m, exported at 30 m |
| built_change_500m | m² per 100 m cell | Change of built-up surface 2010 to 2020, mean within 500 m | JRC/GHSL/P2023A/GHS_BUILT_S | 2010, 2020 | 100 m |
| landcover | class code | ESA WorldCover class at the parcel: 10 tree cover, 20 shrubland, 30 grassland, 40 cropland, 50 built-up, 60 bare/sparse vegetation, 80 water, 90 herbaceous wetland | ESA/WorldCover/v200, mode in 30 m cell | 2021 | 10 m, exported at 30 m |

Raster values are stored as 16-bit integers; NDVI, NDBI and MNDWI are scaled by 10 000, VIIRS and slope by 100, and are rescaled when sampled. Pixels outside the export footprint are set to nodata (−32768) by `src/prepare_rasters.py`.

## Shapefile column names

Shapefile column names are limited to 10 characters. The columns below are shortened in `value_points.shp`; the others keep their name.

| Shapefile | Full name |
|---|---|
| lat | latitude |
| lon | longitude |
| ilan_tar | ilan_tarihi |
| imar | imar_durumu |
| imar_grp | imar_grup |
| unit_tlm2 | unit_tl_m2 |
| log_unit | log_unit_tl_m2 |
| im_konut | imar_konut |
| im_bag | imar_bag_bahce |
| im_ticari | imar_ticari_diger |
| tapu_must | tapu_mustakil |
| d_centre | dist_centre_m |
| d_mainrd | dist_main_road_m |
| d_localrd | dist_local_road_m |
| d_school | dist_school_m |
| d_health | dist_health_m |
| d_park | dist_park_m |
| d_water | dist_water_m |
| d_busstop | dist_bus_stop_m |
| d_settle | dist_settlement_m |
| d_industr | dist_industry_m |
| ndvi | ndvi_100m |
| ndbi | ndbi_100m |
| mndwi | mndwi_100m |
| viirs | viirs_rad |
| elev_m | elevation_m |
| slope_deg | slope_deg_100m |
| built_shr | built_share_500m |
| built_chg | built_change_500m |
