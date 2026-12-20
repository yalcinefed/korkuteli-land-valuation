# A GIS and ML-Based Land Parcel Valuation System for Decision Support

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25418582.svg)](https://doi.org/10.5281/zenodo.25418582)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://korkuteli-land-valuation.streamlit.app)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Study area:** Korkuteli, Antalya, Türkiye

**Course:** CME434 Geographic Information Systems, Karabük University

**Supervisor:** Dr. Öğr. Üyesi Sohaib K. M. Abujayyab

**Hosted web GIS application:** https://korkuteli-land-valuation.streamlit.app

**Zenodo archive (DOI):** https://doi.org/10.5281/zenodo.25418582

## Group members

| Name | Student number |
|---|---|
| Yalçın Efe Demirtaş | 2210213007 |
| Cafer Mert Kalay | 2210213302 |
| Ali Mert Tarlacık | 2210213003 |

---

## Summary

Is the asking price of a plot of land fair? This project answers that question for **Korkuteli district, Antalya**. We collected **300 "Satılık Arsa" listings by hand**, enriched every parcel with **27 features** from OpenStreetMap, Google Earth Engine and the listing itself, compared **Random Forest, XGBoost and LightGBM** with nested spatial block cross-validation, and turned the best model into a **30 m land value map** and an **interactive web GIS** that runs entirely on its own backend.

| | |
|---|---|
| Listings | 300 (Tarla/Arazi 222, Konut 52, Bağ & Bahçe 20, Ticari/other 6) |
| Features | 27 (8 listing, 10 OpenStreetMap accessibility, 9 remote sensing) |
| Spatial autocorrelation | Global Moran's I = 0.48 (KNN k=4), p = 0.001 |
| Best model | LightGBM, tuned, nested spatial block CV: R² = 0.46, RMSE = 1,854 TL/m² |
| Value map | 30 m grid, about 2.8 million cells per zoning group |
| Web app | 9 pages, standalone backend, no external API at run time |


![Hosted web GIS: click any location to see the predicted value, price index and listing details.](docs/screenshots/01_app_home.png)

*Hosted web GIS: click any location to see the predicted value, price index and listing details.*

![Land value map of Korkuteli](outputs/maps/value_map.png)

*Predicted land value (TL/m²) for an unzoned Tarla/Arazi reference parcel, LightGBM v1, 30 m grid. Black dots are the listings.*

---

## How this project meets the CME434 requirements

| # | Requirement | Marks | How we meet it | Where |
|---|---|---|---|---|
| 1 | Study area and listing collection | 10 | Korkuteli district, Antalya. Dated Sentinel-2 RGB image from GEE (10 Sep 2026). **300** "Satılık Arsa" listings collected **manually** from publicly visible listings on sahibinden.com (79) and emlakjet.com (221) on **16 and 17 December 2026**; listing dates run from 15 Oct to 17 Dec 2026. No scraping, no bots, no seller names or phone numbers. | [Sentinel-2 map](outputs/maps/sentinel2_rgb_20260910.png), [GEE script](src/gee/01_sentinel2_rgb.js), [data dictionary](data/processed/data_dictionary.md) |
| 2 | Parcel coordinates and ad details | 10 | Every listing has İlan Tarihi, İmar Durumu, m², Fiyat (TL), Kaks, Gabari and Tapu Durumu. `unit_tl_m2 = fiyat_tl / m2` is the model label. İlan No, URL and Kimden were also recorded and are kept in the private appendix. Coordinates come from the map location of each listing. Saved as `value_points` (GPKG, SHP, GeoJSON) and `value_points.csv`. | [`data/processed/`](data/processed) |
| 3 | Features preparation | 10 | **27 features**: listing details, 10 OpenStreetMap distance features (centre, main and local roads, schools, health, parks, water, bus stops, settlements, industry) and 9 Earth Engine features (NDVI, NDBI, MNDWI, VIIRS night lights, elevation, slope, land cover, built-up share, built-up change). Source, date and resolution of each feature are documented. | [Data dictionary](data/processed/data_dictionary.md), [GEE feature script](src/gee/02_feature_rasters.js), [`src/features.py`](src/features.py) |
| 4 | Spatial regression dataset | 10 | One row per listing. `value_points.gpkg` / `.shp`, `regression_dataset.csv` (with `latitude`, `longitude`, projected `x`, `y` and the label) and `data_dictionary.md`. **Global Moran's I** and a **LISA map** show strong spatial clustering of land value. | [`regression_dataset.csv`](data/processed/regression_dataset.csv), [Moran](outputs/tables/moran_global.csv), [LISA map](outputs/maps/lisa_map.png) |
| 5 | Model development, training and testing | 15 | Random Forest, XGBoost and LightGBM, each trained with default and tuned hyper-parameters. **Nested spatial block cross-validation** (5 km blocks, 5 outer x 4 inner folds, 20 candidates) with R² and RMSE (TL/m²). **SHAP** explains the final model. Comparison table below. | [`src/train_models.py`](src/train_models.py), [`outputs/tables/`](outputs/tables), [`outputs/figures/`](outputs/figures) |
| 6 | Land value mapping | 5 | The best model predicts TL/m² on a **30 m regular grid** over the whole district, one raster per zoning group. | [`outputs/rasters/`](outputs/rasters), [`src/value_map.py`](src/value_map.py) |
| 7 | Decision support system | 20 | Streamlit web GIS with every function the brief asks for (see the table in the next section). Standalone backend. Disclaimer, project title, all group members and the supervisor appear on every page. | [`app/`](app) |
| 8 | GitHub, Zenodo and hosting | 20 | Public repository with README, notebook, source code, `requirements.txt`, data and report. Final release archived on Zenodo with all members as authors and the supervisor named. App hosted on Streamlit Community Cloud. | [Zenodo](https://doi.org/10.5281/zenodo.25418582), [App](https://korkuteli-land-valuation.streamlit.app), [`.zenodo.json`](.zenodo.json) |

---

## 1. Study area and listing collection

Korkuteli is a district of Antalya with a mix of town-centre plots, zoned residential areas, orchards and a large share of unzoned farmland, so land prices vary strongly across the district.

![Sentinel-2 true colour image of Korkuteli](outputs/maps/sentinel2_rgb_20260910.png)

*Sentinel-2 L2A true colour (B4, B3, B2), image date **2026-09-10**, mosaic of 4 tiles with 0.03 % cloud cover. Copernicus Sentinel-2 / ESA, Google Earth Engine.*

**Data collection rules we followed**

- Listings were read by hand from publicly visible pages. No scraping tools or bots were used.
- Seller names and phone numbers were never recorded.
- The terms of use of both websites were followed.
- Listing numbers, URLs, parcel numbers and seller type are kept in the **private appendix of the report** and are **not published** here or on Zenodo.

## 2. Parcel coordinates and ad details

| Column | Description |
|---|---|
| `ilan_tarihi` | Listing date |
| `imar_durumu`, `imar_grup` | Zoning status and its group (tarla_arazi, bag_bahce, konut, ticari_diger) |
| `m2`, `fiyat_tl` | Parcel area and asking price |
| `kaks`, `gabari_m` | Emsal and maximum building height (stated in only 5 of 300 listings, left as missing values) |
| `tapu_mustakil` | Title deed type |
| `unit_tl_m2` | **Label**: `fiyat_tl / m2` |

Public data files contain only what the model needs: coordinates, price, area, zoning and date.

## 3. Features (27)

| Group | Features | Source |
|---|---|---|
| Listing details (8) | `log_m2`, `imarli`, `imar_konut`, `imar_bag_bahce`, `imar_ticari_diger`, `kaks`, `gabari_m`, `tapu_mustakil` | Listings |
| Accessibility (10) | Distance to town centre, main roads, local roads, schools, health facilities, parks, water, bus stops, settlements, industry | OpenStreetMap (Overpass, 16 Dec 2026) |
| Remote sensing (9) | `ndvi_100m`, `ndbi_100m`, `mndwi_100m` (Sentinel-2), `viirs_rad`, `elevation_m`, `slope_deg_100m`, `landcover`, `built_share_500m`, `built_change_500m` | Google Earth Engine: Sentinel-2 SR, VIIRS DNB, Copernicus GLO-30, ESA WorldCover, JRC GHSL |

Source, date, resolution and unit of every column are in the [data dictionary](data/processed/data_dictionary.md).

## 4. Spatial autocorrelation

Land value in Korkuteli is spatially clustered. Global Moran's I of log unit price is significant for every neighbourhood size we tested (999 permutations, p = 0.001):

| Spatial weights | Moran's I | z |
|---|---|---|
| KNN k = 4 | 0.482 | 12.87 |
| KNN k = 8 | 0.452 | 17.07 |
| KNN k = 12 | 0.395 | 18.36 |
| KNN k = 16 | 0.367 | 19.79 |

The LISA map finds **49 High-High** and **47 Low-Low** clusters and 24 spatial outliers (12 High-Low, 12 Low-High). This is why we use **spatial block cross-validation**: random splits would leak information between neighbouring parcels and overstate accuracy.

<p align="center">
  <img src="outputs/maps/lisa_map.png" width="48%" alt="LISA map">
  <img src="outputs/figures/moran_scatterplot.png" width="48%" alt="Moran scatterplot">
</p>

## 5. Models

Evaluation uses **nested spatial block cross-validation** (5 km blocks, 5 outer x 4 inner folds, 20 hyper-parameter candidates). Tuned rows are scored on outer folds that never saw the tuning data.

| Model | Tuning | R² (TL/m²) | RMSE (TL/m²) | MAE (TL/m²) | R² (log) |
|---|---|---|---|---|---|
| Baseline (training median) | – | -0.139 | 2,692 | 1,295 | -0.054 |
| Random Forest | default | 0.461 | 1,852 | 789 | 0.629 |
| Random Forest | tuned | 0.456 | 1,860 | 793 | 0.631 |
| XGBoost | default | 0.316 | 2,087 | 891 | 0.590 |
| XGBoost | tuned | 0.347 | 2,039 | 859 | 0.611 |
| LightGBM | default | 0.499 | 1,785 | 850 | 0.564 |
| **LightGBM (deployed)** | **tuned** | **0.460** | **1,854** | **820** | **0.601** |

All three models beat the median baseline by a wide margin. The deployed model is the tuned model with the lowest nested-CV RMSE (LightGBM v1, trained 2026-12-17). Scores are modest because asking prices are noisy and 300 listings is a small sample for a district of this size; the app presents results as guidance, not as an appraisal.

Full tables: [`model_comparison.csv`](outputs/tables/model_comparison.csv), [`tuning_results.csv`](outputs/tables/tuning_results.csv), [`nested_cv_chosen_params.csv`](outputs/tables/nested_cv_chosen_params.csv).

### Explainability with SHAP

Parcel area is the strongest driver, followed by distance to the nearest bus stop, whether the parcel is zoned, distance to schools and to water, elevation, night lights and the built-up share around the parcel.

<p align="center">
  <img src="outputs/figures/shap_summary.png" width="48%" alt="SHAP summary plot">
  <img src="outputs/figures/shap_importance.png" width="48%" alt="SHAP importance">
</p>

## 6. Land value maps

The deployed model predicts TL/m² on a 30 m grid for each zoning group (unzoned Tarla/Arazi, Bağ & Bahçe, Konut, Ticari/other). Median predicted values: 419 TL/m² for Tarla/Arazi, 767 for Bağ & Bahçe, 1,982 for Konut and 1,475 for Ticari/other. The nearest listing is within 5 km for 94.7 % of grid cells, so the map is most reliable around the town centre and the main road corridors.

![Land price index map](outputs/maps/price_index_map.png)

*Land price index: study-area median = 100. Dark red areas (more than twice the median) cover the town centre, the main roads and the eastern part of the district.*

Rasters: [`outputs/rasters/`](outputs/rasters) (GeoTIFF, EPSG:5254).

## 7. Web GIS decision support application

**Open it here, no installation needed: https://korkuteli-land-valuation.streamlit.app**

| Page | Function |
|---|---|
| Map & valuation | Click any location or a listing point to see the predicted value (TL/m²), price index and listing details |
| Fair-price check | Compare an asking price with the predicted value: underpriced, fair or overpriced (±15 %, adjustable) |
| Search & filter | Search listings by budget, area and imar durumu; filter by value class; best-value options on the map |
| Scenarios | Add a park, school, health facility, public transport stop or main road access, or change emsal / gabari, and see the change in predicted value |
| Price index map | Predicted TL/m² on a 90 m grid as an index (study-area median = 100), with legend |
| Upload data | Upload new listings or feature layers (CSV / GeoJSON) from templates, with column and coordinate validation and clear error messages |
| Update model | Retrain with the uploaded data; accuracy, maps and price index before and after, with model version and date |
| Download results | Listing valuations (CSV, GeoJSON), value and index grids (GeoTIFF, CSV), model metadata |
| Method & data | Data collection, features, model accuracy and figures |

### Application tour

**Map & valuation**

![Predicted value and listing details for a selected point.](docs/screenshots/02_map_valuation.png)

*Predicted value and listing details for a selected point.*

**Fair-price check**


![Fair-price check: asking price compared with the predicted value.](docs/screenshots/03_fair_price.png)

*Fair-price check: asking price compared with the predicted value.*

**Search and filter**

![Search by budget, area and imar durumu; best-value options on the map.](docs/screenshots/04_search_filter.png)

*Search by budget, area and imar durumu; best-value options on the map.*

**Scenarios**


![Scenario analysis: change in predicted value after adding a feature.](docs/screenshots/05_scenarios.png)

*Scenario analysis: change in predicted value after adding a feature.*

**Price index map**

![Price index map (study-area median = 100) with legend.](docs/screenshots/06_price_index.png)

*Price index map (study-area median = 100) with legend.*

**Upload data**

![Upload new listings or feature layers with column and coordinate validation.](docs/screenshots/07_upload.png)

*Upload new listings or feature layers with column and coordinate validation.*

**Update model**

![Retraining with uploaded data: accuracy before and after, model version and date.](docs/screenshots/08_update_model.png)

*Retraining with uploaded data: accuracy before and after, model version and date.*

**Download results**

![Download valuation results and model metadata.](docs/screenshots/09_download.png)

*Download valuation results and model metadata.*

**Method & data**

![Method and data page: key metrics and the Sentinel-2 image.](docs/screenshots/10_method_data.png)

*Method and data page: key metrics and the Sentinel-2 image.*

**Standalone backend.** The trained model, the listings and every feature layer (rasters and vectors) are stored in this repository, and all processing (upload, retraining, prediction, map generation) runs on the application's own backend. **No third-party API or external data service is called at run time**: no Google Earth Engine, no Google Maps. The online basemap is optional, and the app works without it.

**Every page shows the project title, all group members and the supervisor.**

![Every page shows the project title, group members, supervisor and the disclaimer.](docs/screenshots/11_header_disclaimer.png)

### Run locally

```bash
git clone https://github.com/yalcinefed/korkuteli-land-valuation.git
cd korkuteli-land-valuation
pip install -r requirements.txt
streamlit run app/app.py
```

Run the tests with `pip install -r requirements-dev.txt` and `pytest`.

## 8. Repository structure

| Folder | Content |
|---|---|
| `data/raw/` | Source layers: `gee/` (Sentinel-2 RGB and feature rasters), `osm/` (OpenStreetMap layers), `boundary/` (OpenStreetMap and GAUL district boundaries) |
| `data/processed/` | `value_points` (GPKG, SHP, GeoJSON, CSV), `regression_dataset.csv`, `data_dictionary.md` |
| `notebooks/` | Analysis notebook (`korkuteli_valuation.ipynb`) |
| `src/` | Data preparation, features, spatial autocorrelation, model training, value mapping; `src/gee/` holds the Earth Engine scripts |
| `app/` | Streamlit web GIS (`app.py`, `core/`, `views/`, `templates/`) |
| `models/` | Trained model (`best_model.joblib`) and `model_metadata.json` |
| `outputs/` | Maps, figures, tables and value rasters |
| `report/` | Project report (PDF and DOCX) |
| `tests/` | Unit tests for the valuation engine and upload validation |

### Reproducing the analysis

| Step | Script |
|---|---|
| Sentinel-2 image and feature rasters from Earth Engine | `src/gee/01_sentinel2_rgb.js`, `src/gee/02_feature_rasters.js` |
| Dated Sentinel-2 map | `src/sentinel2_map.py` |
| OpenStreetMap layers | `src/osm_download.py` |
| Clean the 30 m rasters | `src/prepare_rasters.py` |
| Build the point layers and regression dataset | `src/build_dataset.py` (uses `src/features.py`) |
| Moran's I and LISA | `src/spatial_autocorrelation.py` |
| Train, tune and compare models, SHAP | `src/train_models.py` |
| Value and price index maps | `src/value_map.py` |

## Data protection and ethics

- Listings were collected manually and only from publicly visible pages, following each website's terms of use.
- Seller names and phone numbers were not recorded.
- The public repository and the Zenodo record contain **only the variables the model needs** (coordinates, price, m², imar, date). Listing numbers and URLs stay in the private report appendix.
- Valuations are statistical estimates and must not replace an official appraisal.

## Report, archive and links

| Deliverable | Link |
|---|---|
| Project report | [`report/CME434_Korkuteli_Land_Valuation_Report.pdf`](report/CME434_Korkuteli_Land_Valuation_Report.pdf) |
| GitHub repository | https://github.com/yalcinefed/korkuteli-land-valuation |
| Zenodo DOI | https://doi.org/10.5281/zenodo.25418582 |
| Hosted web GIS | https://korkuteli-land-valuation.streamlit.app |

## Acknowledgements

Supervisor: **Dr. Öğr. Üyesi Sohaib K. M. Abujayyab**, Department of Computer Engineering, Karabük University. Data: OpenStreetMap contributors (ODbL), Copernicus Sentinel-2 (ESA), Copernicus DEM, NOAA VIIRS, ESA WorldCover, JRC GHSL, FAO GAUL, processed with Google Earth Engine.

## License

MIT, see [LICENSE](LICENSE).
