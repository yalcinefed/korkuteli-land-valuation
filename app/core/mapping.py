"""Folium map building blocks: boundary, prediction overlays, listing markers and legends."""

import html

import folium
import numpy as np
import pandas as pd
from rasterio.crs import CRS as RioCRS
from rasterio.warp import Resampling, calculate_default_transform, reproject, transform_bounds

from core import config as cfg
from core.engine import Grid, boundary
from core.ui import mode

VALUE_COLORS = ["#FDE945", "#E2D25A", "#C2B96C", "#A3A178", "#868A7E", "#687380", "#4A5D83", "#26467E"]
DELTA_COLORS = ["#B2182B", "#EF8A62", "#FDDBC7", "#F7F7F7", "#D1E5F0", "#67A9CF", "#2166AC"]
SRC_CRS = RioCRS.from_epsg(5254)
WEB_CRS = RioCRS.from_epsg(3857)


def base_map(basemap: bool, center: tuple[float, float] | None = None, zoom: int = 10) -> folium.Map:
    bnd = boundary().to_crs("EPSG:4326")
    minx, miny, maxx, maxy = bnd.total_bounds
    center = center or ((miny + maxy) / 2, (minx + maxx) / 2)
    m = folium.Map(location=center, zoom_start=zoom, tiles=None, control_scale=True)
    if basemap:
        if mode() == "dark":
            folium.TileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/"
                             "MapServer/tile/{z}/{y}/{x}", name="Basemap", max_zoom=16,
                             attr="Esri, HERE, Garmin, © OpenStreetMap contributors").add_to(m)
        else:
            folium.TileLayer("OpenStreetMap", name="OpenStreetMap").add_to(m)
    folium.GeoJson(bnd.__geo_interface__, name="Korkuteli boundary",
                   style_function=lambda _: {"color": "#E9B949" if mode() == "dark" else "#14213D", "weight": 2, "fillOpacity": 0},
                   interactive=False).add_to(m)
    return m


def value_breaks(values: np.ndarray, n: int = len(VALUE_COLORS)) -> list[float]:
    """Quantile class breaks rounded to two significant digits, strictly increasing."""
    qs = np.nanquantile(values, np.linspace(0, 1, n + 1))
    rounded = [float(f"{q:.2g}") for q in qs[1:-1]]
    inner = sorted({b for b in rounded if qs[0] < b < qs[-1]})
    return [float(qs[0]), *inner, float(qs[-1]) + 1e-6]


def delta_breaks(values: np.ndarray) -> list[float]:
    m = float(np.nanmax(np.abs(values))) or 1.0
    m = max(m, 0.5)
    return [-m, -m / 2, -m / 8, -0.5, 0.5, m / 8, m / 2, m + 1e-9]


def classify_colors(img: np.ndarray, breaks: list[float], colors: list[str],
                    transparent: tuple[int, ...] = ()) -> np.ndarray:
    rgb = np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in colors], dtype="uint8")
    idx = np.clip(np.digitize(img, breaks[1:-1]), 0, len(colors) - 1)
    out = np.zeros((*img.shape, 4), dtype="uint8")
    valid = ~np.isnan(img)
    out[valid, :3] = rgb[idx[valid]]
    out[valid, 3] = 255
    out[np.isin(idx, transparent) & valid, 3] = 0
    return out


def _to_web(grid: Grid, values: np.ndarray) -> tuple[np.ndarray, list[list[float]]]:
    src = grid.image(values)
    h, w = src.shape
    left, top = grid.transform.c, grid.transform.f
    right, bottom = left + grid.transform.a * w, top + grid.transform.e * h
    dst_transform, dw, dh = calculate_default_transform(SRC_CRS, WEB_CRS, w, h, left, bottom, right, top)
    dst = np.full((dh, dw), np.nan, dtype="float32")
    reproject(src, dst, src_transform=grid.transform, src_crs=SRC_CRS, dst_transform=dst_transform,
              dst_crs=WEB_CRS, resampling=Resampling.nearest, src_nodata=np.nan, dst_nodata=np.nan)
    wl, wt = dst_transform.c, dst_transform.f
    wr, wb = wl + dst_transform.a * dw, wt + dst_transform.e * dh
    s_w, s_s, s_e, s_n = transform_bounds(WEB_CRS, "EPSG:4326", wl, wb, wr, wt)
    return dst, [[s_s, s_w], [s_n, s_e]]


def overlay(grid: Grid, values: np.ndarray, breaks: list[float], colors: list[str], name: str,
            opacity: float = 0.75, transparent: tuple[int, ...] = ()) -> folium.raster_layers.ImageOverlay:
    img, bounds = _to_web(grid, values)
    rgba = classify_colors(img, breaks, colors, transparent)
    return folium.raster_layers.ImageOverlay(rgba, bounds=bounds, opacity=opacity, name=name,
                                             interactive=False, zindex=2)


def legend_html(title: str, breaks: list[float], colors: list[str], labels: list[str] | None = None,
                fmt: str = "{:,.0f}") -> str:
    if labels is None:
        labels = [f"{fmt.format(a)} – {fmt.format(b)}" for a, b in zip(breaks[:-1], breaks[1:])]
    rows = "".join(f'<div class="kv-row"><span class="kv-sw" style="background:{c}"></span>'
                   f'<span>{html.escape(lab)}</span></div>' for c, lab in zip(colors, labels))
    return f'<div class="kv-legend"><div class="kv-title">{html.escape(title)}</div>{rows}</div>'


def index_legend_html() -> str:
    return legend_html("Price index (study-area median = 100)", cfg.INDEX_BREAKS, cfg.INDEX_COLORS,
                       cfg.INDEX_LABELS)


def class_legend_html(band: float = cfg.FAIR_BAND) -> str:
    text = {"Underpriced": f"Underpriced · asking below predicted − {band:.0%}",
            "Fair": f"Fair · within ±{band:.0%} of predicted",
            "Overpriced": f"Overpriced · asking above predicted + {band:.0%}"}
    rows = "".join(f'<div class="kv-row">{_dot(cls, 18)}<span>{html.escape(text[cls])}</span></div>'
                   for cls in cfg.VALUE_CLASSES)
    return f'<div class="kv-legend"><div class="kv-title">Listing value class</div>{rows}</div>'


def _dot(value_class: str, size: int) -> str:
    color = cfg.CLASS_COLORS.get(value_class, "#334155")
    symbol = cfg.CLASS_SYMBOLS.get(value_class, "●")
    return (f'<div style="width:{size}px;height:{size}px;border-radius:50%;background:{color};flex:none;'
            f'border:1.5px solid #FFFFFF;box-shadow:0 0 0 1px #0F172A;color:#fff;font-size:{size * 9 // 16}px;line-height:{size - 3}px;'
            f'text-align:center;cursor:pointer">{symbol}</div>')


def listing_popup(row: pd.Series) -> str:
    def money(v):
        return "–" if pd.isna(v) else f"{v:,.0f}"
    fields = [("Point ID", row["point_id"]), ("Listing date", row["ilan_tarihi"]),
              ("İmar durumu", row["imar_durumu"]), ("Area", f"{row['m2']:,.0f} m²"),
              ("Asking price", f"{money(row['fiyat_tl'])} TL"),
              ("Asking unit price", f"{money(row['unit_tl_m2'])} TL/m²"),
              ("Predicted unit value", f"{money(row.get('predicted_tl_m2'))} TL/m²"),
              ("Value class", row.get("value_class", "–")),
              ("Kaks (emsal)", "–" if pd.isna(row["kaks"]) else row["kaks"]),
              ("Gabari", "–" if pd.isna(row["gabari_m"]) else f"{row['gabari_m']} m")]
    body = "".join(f"<tr><td><b>{html.escape(str(k))}</b></td><td>{html.escape(str(v))}</td></tr>"
                   for k, v in fields)
    return f'<table style="font-size:12px">{body}</table>'


def class_icon(value_class: str, size: int = 16) -> folium.DivIcon:
    return folium.DivIcon(icon_size=(size, size), icon_anchor=(size // 2, size // 2), html=_dot(value_class, size))


def add_listings(m: folium.Map, df: pd.DataFrame, name: str = "Listings") -> None:
    """Listing markers: colour and symbol both show the value class."""
    fg = folium.FeatureGroup(name=name)
    for _, row in df.iterrows():
        cls = row.get("value_class", "")
        folium.Marker(
            location=(row["latitude"], row["longitude"]), icon=class_icon(cls),
            tooltip=html.escape(f"#{row['point_id']} · {row['imar_durumu']} · "
                                f"{row['unit_tl_m2']:,.0f} TL/m² · {cls}"),
            popup=folium.Popup(listing_popup(row), max_width=320)).add_to(fg)
    fg.add_to(m)


def latest_click(out: dict | None, state: dict, key: str) -> tuple[str, float, float] | None:
    """Return ('object' | 'map', lat, lon) for the most recent click on a st_folium map."""
    out = out or {}
    prev = state.get(key, {})
    current = {}
    for kind, field in (("object", "last_object_clicked"), ("map", "last_clicked")):
        v = out.get(field)
        current[kind] = (round(v["lat"], 7), round(v["lng"], 7)) if v else None
    changed = [k for k in ("object", "map") if current[k] and current[k] != prev.get(k)]
    state[key] = current
    if "object" in changed:
        kind = "object"
    elif "map" in changed:
        kind = "map"
    else:
        kind = state.get(f"{key}_kind")
    state[f"{key}_kind"] = kind
    if kind and current.get(kind):
        return kind, *current[kind]
    return None


def nearest_listing(df: pd.DataFrame, lat: float, lon: float, tol_deg: float = 1e-4) -> pd.Series | None:
    d = np.hypot(df["latitude"] - lat, df["longitude"] - lon)
    i = int(np.argmin(d.to_numpy()))
    return df.iloc[i] if d.iloc[i] <= tol_deg else None
