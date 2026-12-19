"""Map of the Sentinel-2 true colour image of the study area (GAUL boundary) with its acquisition date."""

from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import rasterio  # noqa: E402
from rasterio.enums import Resampling  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
IMAGE = ROOT / "data" / "raw" / "gee" / "korkuteli_s2_rgb_20260910.tif"
META = ROOT / "data" / "raw" / "gee" / "korkuteli_s2_rgb_20260910_metadata.csv"
BOUNDARY = ROOT / "data" / "raw" / "boundary" / "korkuteli_boundary_gaul.geojson"
OUT = ROOT / "outputs" / "maps" / "sentinel2_rgb_20260910.png"
CRS = "EPSG:5254"
SCALE = 4


def main() -> None:
    meta = pd.read_csv(META).iloc[0]
    with rasterio.open(IMAGE) as src:
        h, w = src.height // SCALE, src.width // SCALE
        rgb = src.read(out_shape=(3, h, w), resampling=Resampling.average)
        b = src.bounds
    img = np.moveaxis(rgb, 0, -1).astype("float32") / 255
    img = np.dstack([img, (rgb.sum(axis=0) > 0).astype("float32")])

    boundary = gpd.read_file(BOUNDARY).to_crs(CRS)
    fig, ax = plt.subplots(figsize=(9, 9), dpi=200)
    ax.imshow(img, extent=(b.left, b.right, b.bottom, b.top))
    boundary.boundary.plot(ax=ax, color="#FFD400", linewidth=1.4)
    ax.set_xlabel("Easting (m, EPSG:5254)")
    ax.set_ylabel("Northing (m, EPSG:5254)")
    ax.tick_params(labelsize=7)
    ax.ticklabel_format(style="plain", useOffset=False)
    ax.set_title(f"Korkuteli, Sentinel-2 true colour (B4, B3, B2), {meta['day']}\n"
                 f"{meta['spacecraft']} L2A, {meta['tiles']} tiles, scene cloud {meta['scene_cloud_pct']:.2f} %, "
                 f"10 m", fontsize=11)
    ax.text(0.02, 0.02, f"Image date: {meta['day']}", transform=ax.transAxes, fontsize=12, weight="bold",
            color="white", bbox={"facecolor": "black", "alpha": 0.6, "edgecolor": "none", "pad": 4})
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT)
    print(OUT)


if __name__ == "__main__":
    main()
