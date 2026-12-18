"""Altair charts for listings, predictions and model results."""

import altair as alt
import numpy as np
import pandas as pd

from core import config as cfg
from core.ui import mode

PALETTE = {
    "light": {"ink": "#1A2233", "muted": "#5A6578", "grid": "#E6E9EF", "domain": "#C7CEDA", "accent": "#1D4E89",
              "soft": "#B7C3D6", "track": "#EEF1F6", "band": "#C9CED6", "point_edge": "#FFFFFF"},
    "dark": {"ink": "#E4E8F0", "muted": "#9AA5B8", "grid": "#232C3D", "domain": "#3A465C", "accent": "#7FAEEA",
             "soft": "#3D4C68", "track": "#1E2738", "band": "#4A5468", "point_edge": "#0E131D"},
}


def _p() -> dict[str, str]:
    return PALETTE[mode()]
CLASS_SCALE = alt.Scale(domain=cfg.VALUE_CLASSES, range=[cfg.CLASS_COLORS[c] for c in cfg.VALUE_CLASSES])
CLASS_SHAPES = alt.Scale(domain=cfg.VALUE_CLASSES, range=["triangle-down", "circle", "triangle-up"])


def _style(chart: alt.TopLevelMixin) -> alt.TopLevelMixin:
    p = _p()
    return (chart.configure(font="IBM Plex Sans", background="transparent")
            .configure_view(stroke=None)
            .configure_axis(labelColor=p["muted"], titleColor=p["ink"], gridColor=p["grid"], domainColor=p["domain"],
                            tickColor=p["domain"], labelFontSize=11, titleFontSize=12, titleFontWeight=600)
            .configure_legend(labelColor=p["ink"], titleColor=p["ink"], orient="top", labelFontSize=12, symbolSize=110)
            .configure_title(font="Space Grotesk", fontSize=15, color=p["ink"], anchor="start"))


def asking_vs_predicted(df: pd.DataFrame, band: float, highlight: int | None = None,
                        height: int = 380) -> alt.TopLevelMixin:
    lo = float(min(df["predicted_tl_m2"].min(), df["unit_tl_m2"].min())) * 0.8
    hi = float(max(df["predicted_tl_m2"].max(), df["unit_tl_m2"].max())) * 1.2
    xs = np.geomspace(lo, hi, 40)
    ref = pd.DataFrame({"x": xs, "lo": xs * (1 - band), "hi": xs * (1 + band)})
    scale = alt.Scale(type="log", domain=[lo, hi], nice=False)
    band_area = alt.Chart(ref).mark_area(color=_p()["band"], opacity=0.18).encode(
        x=alt.X("x:Q", scale=scale, title="Predicted value (TL/m²)"), y=alt.Y("lo:Q", scale=scale), y2="hi:Q")
    line = alt.Chart(ref).mark_line(color=_p()["ink"], strokeDash=[5, 4], strokeWidth=1.2).encode(x="x:Q", y="x:Q")
    data = df.assign(ratio_pct=(df["price_ratio"] - 1) * 100)
    hover = alt.selection_point(on="pointerover", nearest=True, fields=["point_id"], empty=False)
    points = alt.Chart(data).mark_point(filled=True, size=70, opacity=0.85, stroke=_p()["point_edge"], strokeWidth=0.8).encode(
        x=alt.X("predicted_tl_m2:Q", scale=scale),
        y=alt.Y("unit_tl_m2:Q", scale=scale, title="Asking price (TL/m²)"),
        color=alt.Color("value_class:N", scale=CLASS_SCALE, title=None),
        shape=alt.Shape("value_class:N", scale=CLASS_SHAPES, title=None),
        size=alt.condition(hover, alt.value(220), alt.value(70)),
        tooltip=[alt.Tooltip("point_id:Q", title="Listing"), alt.Tooltip("imar_durumu:N", title="İmar"),
                 alt.Tooltip("m2:Q", title="Area (m²)", format=",.0f"),
                 alt.Tooltip("unit_tl_m2:Q", title="Asking TL/m²", format=",.0f"),
                 alt.Tooltip("predicted_tl_m2:Q", title="Predicted TL/m²", format=",.0f"),
                 alt.Tooltip("ratio_pct:Q", title="Asking vs predicted (%)", format="+.0f"),
                 alt.Tooltip("value_class:N", title="Class")],
    ).add_params(hover)
    layers = [band_area, line, points]
    if highlight is not None:
        sel = data[data["point_id"] == highlight]
        layers.append(alt.Chart(sel).mark_point(size=520, stroke=_p()["ink"], strokeWidth=2.5, filled=False).encode(
            x="predicted_tl_m2:Q", y="unit_tl_m2:Q"))
    return _style(alt.layer(*layers).properties(height=height).interactive())


def class_counts(df: pd.DataFrame) -> alt.TopLevelMixin:
    counts = (df["value_class"].value_counts().reindex(cfg.VALUE_CLASSES, fill_value=0)
              .rename_axis("value_class").reset_index(name="n"))
    counts["share"] = counts["n"] / max(int(counts["n"].sum()), 1)
    base = alt.Chart(counts).encode(
        y=alt.Y("value_class:N", sort=cfg.VALUE_CLASSES, title=None, axis=alt.Axis(labelFontSize=12)),
        x=alt.X("n:Q", title="Listings"))
    bars = base.mark_bar(cornerRadiusEnd=5, height=26).encode(
        color=alt.Color("value_class:N", scale=CLASS_SCALE, legend=None),
        tooltip=[alt.Tooltip("value_class:N", title="Class"), alt.Tooltip("n:Q", title="Listings"),
                 alt.Tooltip("share:Q", title="Share", format=".0%")])
    labels = base.mark_text(align="left", dx=6, color=_p()["ink"], fontWeight=600).encode(
        text=alt.Text("share:Q", format=".0%"))
    return _style((bars + labels).properties(height=150))


def value_histogram(values: np.ndarray, breaks: list[float], colors: list[str]) -> alt.TopLevelMixin:
    clipped = np.clip(values, None, np.percentile(values, 99))
    counts, edges = np.histogram(clipped, bins=40)
    cell_km2 = (cfg.GRID_RES_M / 1000) ** 2
    mids = (edges[:-1] + edges[1:]) / 2
    idx = np.clip(np.digitize(mids, breaks[1:-1]), 0, len(colors) - 1)
    data = pd.DataFrame({"start": edges[:-1], "end": edges[1:], "km2": counts * cell_km2,
                         "color": [colors[i] for i in idx]})
    chart = alt.Chart(data).mark_rect(stroke=_p()["point_edge"], strokeWidth=0.6).encode(
        x=alt.X("start:Q", title="Predicted value (TL/m²)", axis=alt.Axis(format=",.0f")), x2="end:Q",
        y=alt.Y("km2:Q", title="Area (km²)", scale=alt.Scale(zero=True)), y2=alt.datum(0), color=alt.Color("color:N", scale=None),
        tooltip=[alt.Tooltip("start:Q", title="From", format=",.0f"), alt.Tooltip("end:Q", title="To", format=",.0f"),
                 alt.Tooltip("km2:Q", title="Area (km²)", format=",.1f")])
    return _style(chart.properties(height=170))


def index_shares(index: np.ndarray, median: float) -> alt.TopLevelMixin:
    counts = np.histogram(index, bins=cfg.INDEX_BREAKS)[0]
    cell_km2 = (cfg.GRID_RES_M / 1000) ** 2
    ranges = [f"{a * median / 100:,.0f} – {b * median / 100:,.0f}" if b < 10_000 else f"> {a * median / 100:,.0f}"
              for a, b in zip(cfg.INDEX_BREAKS[:-1], cfg.INDEX_BREAKS[1:])]
    data = pd.DataFrame({"label": cfg.INDEX_LABELS, "km2": counts * cell_km2, "share": counts / counts.sum(),
                         "range": ranges, "color": cfg.INDEX_COLORS})
    base = alt.Chart(data).encode(x=alt.X("label:N", sort=cfg.INDEX_LABELS, title="Price index class",
                                          axis=alt.Axis(labelAngle=0)),
                                  y=alt.Y("share:Q", title="Share of study area", axis=alt.Axis(format=".0%")))
    bars = base.mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5).encode(
        color=alt.Color("color:N", scale=None),
        tooltip=[alt.Tooltip("label:N", title="Index"), alt.Tooltip("range:N", title="TL/m²"),
                 alt.Tooltip("km2:Q", title="Area (km²)", format=",.1f"),
                 alt.Tooltip("share:Q", title="Share", format=".1%")])
    labels = base.mark_text(dy=-8, color=_p()["ink"], fontSize=11).encode(text=alt.Text("share:Q", format=".0%"))
    return _style((bars + labels).properties(height=260))


def best_value_ranking(best: pd.DataFrame) -> alt.TopLevelMixin:
    data = best.assign(rank=range(1, len(best) + 1),
                       label=[f"{i}. #{p} · {imar} · {m2:,.0f} m²" for i, (p, imar, m2) in
                              enumerate(zip(best["point_id"], best["imar_durumu"], best["m2"]), start=1)])
    order = data["label"].tolist()
    base = alt.Chart(data).encode(y=alt.Y("label:N", sort=order, title=None, axis=alt.Axis(labelLimit=260)))
    rule = base.mark_rule(strokeWidth=2.5, color=_p()["soft"]).encode(x=alt.X("price_ratio:Q", title="Asking / predicted"),
                                                                 x2=alt.datum(1))
    dots = base.mark_point(filled=True, size=150, stroke=_p()["point_edge"], strokeWidth=1).encode(
        x="price_ratio:Q", color=alt.Color("value_class:N", scale=CLASS_SCALE, legend=None),
        shape=alt.Shape("value_class:N", scale=CLASS_SHAPES, legend=None),
        tooltip=[alt.Tooltip("point_id:Q", title="Listing"), alt.Tooltip("imar_durumu:N", title="İmar"),
                 alt.Tooltip("fiyat_tl:Q", title="Asking (TL)", format=",.0f"),
                 alt.Tooltip("unit_tl_m2:Q", title="Asking TL/m²", format=",.0f"),
                 alt.Tooltip("predicted_tl_m2:Q", title="Predicted TL/m²", format=",.0f"),
                 alt.Tooltip("price_ratio:Q", title="Ratio", format=".2f")])
    one = alt.Chart(pd.DataFrame({"x": [1.0]})).mark_rule(color=_p()["ink"], strokeDash=[4, 4]).encode(x="x:Q")
    return _style((rule + dots + one).properties(height=max(160, 30 * len(data))))


def fair_band(asking: float, predicted: float, band: float, value_class: str) -> alt.TopLevelMixin:
    lo, hi = predicted * (1 - band), predicted * (1 + band)
    xmax = max(asking, hi) * 1.15
    rng = alt.Scale(domain=[0, xmax])
    track = alt.Chart(pd.DataFrame({"a": [0.0], "b": [xmax]})).mark_bar(color=_p()["track"], height=34).encode(
        x=alt.X("a:Q", scale=rng, title="TL/m²", axis=alt.Axis(format=",.0f")), x2="b:Q")
    fair = alt.Chart(pd.DataFrame({"a": [lo], "b": [hi]})).mark_bar(color=_p()["band"], height=34).encode(
        x="a:Q", x2="b:Q", tooltip=[alt.Tooltip("a:Q", title="Fair from", format=",.0f"),
                                    alt.Tooltip("b:Q", title="Fair to", format=",.0f")])
    pred = alt.Chart(pd.DataFrame({"x": [predicted], "t": ["Predicted"]})).mark_tick(
        color=_p()["ink"], thickness=3, size=46).encode(x="x:Q", tooltip=[alt.Tooltip("x:Q", title="Predicted", format=",.0f")])
    ask = alt.Chart(pd.DataFrame({"x": [asking]})).mark_point(
        filled=True, size=380, color=cfg.CLASS_COLORS[value_class], stroke=_p()["point_edge"], strokeWidth=2,
        shape={"Underpriced": "triangle-down", "Fair": "circle", "Overpriced": "triangle-up"}[value_class]).encode(
        x="x:Q", tooltip=[alt.Tooltip("x:Q", title="Asking", format=",.0f")])
    text = alt.Chart(pd.DataFrame({"x": [predicted, asking], "t": ["predicted", "asking"],
                                   "dy": [-30, 30]})).mark_text(fontSize=11, color=_p()["muted"]).encode(
        x="x:Q", text="t:N", yOffset="dy:Q")
    return _style(alt.layer(track, fair, pred, ask, text).properties(height=110))


def change_histogram(delta_pct: np.ndarray) -> alt.TopLevelMixin:
    affected = delta_pct[np.abs(delta_pct) >= 0.5]
    counts, edges = np.histogram(affected, bins=30)
    cell_km2 = (cfg.GRID_RES_M / 1000) ** 2
    data = pd.DataFrame({"start": edges[:-1], "end": edges[1:], "km2": counts * cell_km2})
    data["direction"] = np.where((edges[:-1] + edges[1:]) / 2 < 0, "Decrease", "Increase")
    chart = alt.Chart(data).mark_bar(stroke=_p()["point_edge"], strokeWidth=0.6).encode(
        x=alt.X("start:Q", title="Change in predicted value (%)", axis=alt.Axis(format="+.1f")), x2="end:Q",
        y=alt.Y("km2:Q", title="Area (km²)"),
        color=alt.Color("direction:N", scale=alt.Scale(domain=["Decrease", "Increase"],
                                                       range=["#D6604D", "#4393C3"]), title=None),
        tooltip=[alt.Tooltip("start:Q", title="From (%)", format="+.2f"),
                 alt.Tooltip("end:Q", title="To (%)", format="+.2f"),
                 alt.Tooltip("km2:Q", title="Area (km²)", format=",.1f")])
    return _style(chart.properties(height=200))


def model_comparison(table: pd.DataFrame) -> alt.TopLevelMixin:
    data = table.assign(label=table["model"] + " · " + table["tuning"].astype(str))
    data = data[data["model"] != data["model"].iloc[0]] if data["model"].iloc[0].startswith("Baseline") else data
    best = data["r2_tl_m2"].max()
    data = data.assign(best=np.where(data["r2_tl_m2"] == best, "Selected", "Other"))
    base = alt.Chart(data).encode(y=alt.Y("label:N", sort="-x", title=None, axis=alt.Axis(labelLimit=280)),
                                  x=alt.X("r2_tl_m2:Q", title="R² on TL/m² (spatial CV)",
                                          scale=alt.Scale(domain=[0, max(0.6, best * 1.15)])))
    bars = base.mark_bar(cornerRadiusEnd=5, height=20).encode(
        color=alt.Color("best:N", scale=alt.Scale(domain=["Selected", "Other"], range=[_p()["accent"], _p()["soft"]]),
                        title=None),
        tooltip=[alt.Tooltip("label:N", title="Model"), alt.Tooltip("r2_tl_m2:Q", title="R²", format=".3f"),
                 alt.Tooltip("rmse_tl_m2:Q", title="RMSE (TL/m²)", format=",.0f"),
                 alt.Tooltip("mae_tl_m2:Q", title="MAE (TL/m²)", format=",.0f"),
                 alt.Tooltip("r2_log:Q", title="R² (log)", format=".3f")])
    labels = base.mark_text(align="left", dx=6, color=_p()["ink"]).encode(text=alt.Text("r2_tl_m2:Q", format=".3f"))
    return _style((bars + labels).properties(height=34 * len(data) + 40))


def price_by_zoning(df: pd.DataFrame) -> alt.TopLevelMixin:
    order = df.groupby("imar_durumu")["unit_tl_m2"].median().sort_values().index.tolist()
    base = alt.Chart(df).encode(y=alt.Y("imar_durumu:N", sort=order, title=None))
    box = base.mark_boxplot(size=18, color=_p()["soft"], median={"color": _p()["ink"], "strokeWidth": 2},
                            outliers=False, ticks=False, rule={"color": _p()["muted"]}).encode(
        x=alt.X("unit_tl_m2:Q", scale=alt.Scale(type="log"), title="Asking price (TL/m², log scale)"))
    dots = base.mark_circle(size=26, opacity=0.55, color=_p()["accent"]).encode(
        x="unit_tl_m2:Q", yOffset=alt.YOffset("jitter:Q"),
        tooltip=[alt.Tooltip("point_id:Q", title="Listing"), alt.Tooltip("imar_durumu:N", title="İmar"),
                 alt.Tooltip("unit_tl_m2:Q", title="TL/m²", format=",.0f"),
                 alt.Tooltip("m2:Q", title="Area (m²)", format=",.0f")]
    ).transform_calculate(jitter="sqrt(-2*log(random()))*cos(2*PI*random())*5")
    return _style((box + dots).properties(height=44 * len(order) + 40))


def version_history(rows: pd.DataFrame) -> alt.TopLevelMixin:
    base = alt.Chart(rows).encode(x=alt.X("Version:N", sort=None, axis=alt.Axis(labelAngle=0)),
                                  y=alt.Y("R² (TL/m²):Q", scale=alt.Scale(domain=[0, 1]), title="R² (TL/m²)"))
    line = base.mark_line(color=_p()["accent"], strokeWidth=2)
    dots = base.mark_point(filled=True, size=120, color=_p()["accent"], stroke=_p()["point_edge"], strokeWidth=1.5).encode(
        tooltip=list(rows.columns))
    labels = base.mark_text(dy=-14, color=_p()["ink"]).encode(text=alt.Text("R² (TL/m²):Q", format=".3f"))
    return _style((line + dots + labels).properties(height=200))
