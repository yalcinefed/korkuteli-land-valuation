# A GIS and ML-Based Land Parcel Valuation System for Decision Support

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25418582.svg)](https://doi.org/10.5281/zenodo.25418582)

**Study area:** Korkuteli, Antalya, Türkiye

**Course:** CPE419 - Geographic Information Systems, Karabük University

**Supervisor:** Dr. Öğr. Üyesi Sohaib K. M. Abujayyab

**Web application:** https://korkuteli-land-valuation.streamlit.app

**Zenodo archive:** https://doi.org/10.5281/zenodo.25418582

## Group members

| Name | Student number |
|---|---|
| Yalçın Efe Demirtaş | 2210213007 |
| Cafer Mert Kalay | 2210213302 |
| Ali Mert Tarlacık | 2210213003 |

## Repository structure

| Folder | Content |
|---|---|
| `data/raw/` | Source layers (`gee/`, `osm/`, `boundary/`) |
| `data/processed/` | Model dataset |
| `notebooks/` | Analysis notebooks |
| `src/` | Data preparation and modelling code |
| `app/` | Web GIS application |
| `models/` | Trained models |
| `outputs/` | Maps and figures |
| `report/` | Project report |

## Web GIS application

Run locally:

```bash
pip install -r requirements.txt
streamlit run app/app.py
```

| Page | Function |
|---|---|
| Map & valuation | Click any location or a listing point to see the predicted value (TL/m²), price index and listing details |
| Fair-price check | Compare an asking price with the predicted value: underpriced, fair or overpriced (±15 %, adjustable) |
| Search & filter | Search listings by budget, area and imar durumu; filter by value class; best-value options on the map |
| Scenarios | Add a park, school, health facility, public transport stop or main road access, or change emsal / gabari, and see the change in predicted value |
| Price index map | Predicted TL/m² on a 90 m grid as an index (study-area median = 100) |
| Upload data | Upload new listings or feature layers (CSV / GeoJSON) from templates, with column and coordinate validation |
| Update model | Retrain with the uploaded data; accuracy, maps and price index before and after, with model version and date |
| Download results | Listing valuations (CSV, GeoJSON), value and index grids (GeoTIFF, CSV), model metadatas |

All processing runs on the application's own backend: the model, the listings and every feature layer are stored in this repository, and no third-party API or external data service is called. The online basemap is optional.

> The results are guidance only and are not an official appraisal by a licensed valuation expert.

## License

MIT, see [LICENSE](LICENSE).
