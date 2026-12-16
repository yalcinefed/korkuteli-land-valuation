"""Global Moran's I and LISA of the listing unit price (log TL/m²)."""

from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from esda.moran import Moran, Moran_Local  # noqa: E402
from libpysal.weights import KNN  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
POINTS = ROOT / "data" / "processed" / "value_points.gpkg"
BOUNDARY = ROOT / "data" / "raw" / "boundary" / "korkuteli_osm.gpkg"
OUT_TABLES = ROOT / "outputs" / "tables"
OUT_MAPS = ROOT / "outputs" / "maps"
OUT_FIGS = ROOT / "outputs" / "figures"
K_MAIN = 8
K_SENSITIVITY = [4, 8, 12, 16]
PERMUTATIONS = 999
SIG = 0.05
SEED = 42

LISA_LABELS = {1: "High-High", 2: "Low-High", 3: "Low-Low", 4: "High-Low"}
LISA_COLOURS = {"High-High": "#d7191c", "Low-Low": "#2c7bb6", "High-Low": "#fdae61",
                "Low-High": "#abd9e9", "Not significant": "#d9d9d9"}


def weights(gdf: gpd.GeoDataFrame, k: int):
    w = KNN.from_dataframe(gdf, k=k)
    w.transform = "r"
    return w


def main() -> None:
    for d in (OUT_TABLES, OUT_MAPS, OUT_FIGS):
        d.mkdir(parents=True, exist_ok=True)
    pts = gpd.read_file(POINTS)
    y = pts["log_unit_tl_m2"].to_numpy()

    rows = []
    for k in K_SENSITIVITY:
        np.random.seed(SEED)
        mi = Moran(y, weights(pts, k), permutations=PERMUTATIONS)
        rows.append({"variable": "log_unit_tl_m2", "weights": f"KNN k={k}, row-standardised",
                     "moran_i": round(mi.I, 4), "expected_i": round(mi.EI, 4),
                     "z_norm": round(mi.z_norm, 2), "p_norm": mi.p_norm,
                     "p_permutation": mi.p_sim, "permutations": PERMUTATIONS, "n": len(y)})
    glob = pd.DataFrame(rows)
    glob.to_csv(OUT_TABLES / "moran_global.csv", index=False)
    print(glob.to_string(index=False))

    w = weights(pts, K_MAIN)
    np.random.seed(SEED)
    lisa = Moran_Local(y, w, permutations=PERMUTATIONS, seed=SEED)
    sig = lisa.p_sim < SIG
    pts["lisa_cluster"] = np.where(sig, pd.Series(lisa.q).map(LISA_LABELS), "Not significant")
    pts["lisa_i"] = lisa.Is
    pts["lisa_p"] = lisa.p_sim
    pts[["point_id", "x", "y", "unit_tl_m2", "lisa_i", "lisa_p", "lisa_cluster"]].to_csv(
        OUT_TABLES / "lisa_clusters.csv", index=False)
    counts = pts["lisa_cluster"].value_counts()
    print(counts.to_string())

    bnd = gpd.read_file(BOUNDARY).to_crs(pts.crs)
    fig, ax = plt.subplots(figsize=(8, 8))
    bnd.boundary.plot(ax=ax, color="black", linewidth=0.8)
    for label in ["Not significant", "Low-Low", "Low-High", "High-Low", "High-High"]:
        sub = pts[pts["lisa_cluster"] == label]
        if len(sub):
            sub.plot(ax=ax, color=LISA_COLOURS[label], markersize=22 if label != "Not significant" else 12,
                     edgecolor="black", linewidth=0.3, zorder=3 if label != "Not significant" else 2)
    handles = [Patch(facecolor=LISA_COLOURS[k], edgecolor="black", label=f"{k} ({counts.get(k, 0)})")
               for k in ["High-High", "Low-Low", "High-Low", "Low-High", "Not significant"]]
    ax.legend(handles=handles, loc="lower left", title=f"LISA cluster (p < {SIG})", frameon=True)
    gi = glob[glob["weights"].str.startswith(f"KNN k={K_MAIN},")].iloc[0]
    ax.set_title("Korkuteli land listings: LISA of log unit price (TL/m²)\n"
                 f"Global Moran's I = {gi.moran_i:.3f} (p = {gi.p_permutation:.3f}), KNN k = {K_MAIN}")
    ax.set_xlabel("Easting (m, EPSG:5254)")
    ax.set_ylabel("Northing (m, EPSG:5254)")
    ax.ticklabel_format(style="plain")
    ax.tick_params(labelsize=8)
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(OUT_MAPS / "lisa_map.png", dpi=200)
    plt.close(fig)

    z = (y - y.mean()) / y.std()
    lag = w.sparse @ z
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(z, lag, s=12, color="#2c7bb6", alpha=0.7)
    b = np.polyfit(z, lag, 1)
    xs = np.linspace(z.min(), z.max(), 50)
    ax.plot(xs, np.polyval(b, xs), color="#d7191c")
    ax.axhline(0, color="grey", linewidth=0.6)
    ax.axvline(0, color="grey", linewidth=0.6)
    ax.set_xlabel("Standardised log unit price")
    ax.set_ylabel("Spatial lag (KNN k = 8)")
    ax.set_title(f"Moran scatterplot, I = {gi.moran_i:.3f}")
    fig.tight_layout()
    fig.savefig(OUT_FIGS / "moran_scatterplot.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
