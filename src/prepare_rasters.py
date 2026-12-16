"""Set the pixels outside the GEE export footprint to nodata in the 30 m feature rasters.

Earth Engine writes the corners outside the clipped export region as 0. WorldCover has no
class 0, so landcover == 0 marks those pixels; they are set to nodata in every 30 m layer.
"""

from pathlib import Path

import numpy as np
import rasterio

ROOT = Path(__file__).resolve().parents[1]
RASTER_DIR = ROOT / "data" / "raw" / "gee"
NODATA = -32768
LAYERS_30M = ["ndvi", "ndbi", "mndwi", "elevation", "slope", "built_share", "landcover"]


def main() -> None:
    with rasterio.open(RASTER_DIR / "korkuteli_landcover.tif") as src:
        outside = src.read(1) == 0
    for name in LAYERS_30M:
        path = RASTER_DIR / f"korkuteli_{name}.tif"
        with rasterio.open(path) as src:
            band = src.read(1)
            profile = src.profile
        changed = int(np.sum(outside & (band != NODATA)))
        band[outside] = NODATA
        profile.update(nodata=NODATA, compress="deflate", tiled=True, blockxsize=256, blockysize=256)
        tmp = path.with_suffix(".tmp.tif")
        with rasterio.open(tmp, "w", **profile) as dst:
            dst.write(band, 1)
        tmp.replace(path)
        print(f"{name}: {changed} pixels set to nodata")


if __name__ == "__main__":
    main()
