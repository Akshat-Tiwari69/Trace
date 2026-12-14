"""Read the georeference of an uploaded GeoTIFF without GDAL (#177).

The app host deliberately has no rasterio/GDAL, so this reads the three GeoTIFF
tags with Pillow: ModelPixelScale + ModelTiepoint (or ModelTransformation) for
the pixel-to-world affine transform, and the GeoKey directory for the EPSG code.
Only north-up rasters with an EPSG-coded CRS are accepted: a metric projected
CRS (UTM and friends) or a geographic one (WGS84 and friends), which the graph
step reprojects to a local UTM zone before measuring anything.
"""

from __future__ import annotations

import io
import math
from dataclasses import dataclass

import numpy as np
from PIL import Image

MODEL_PIXEL_SCALE = 33550
MODEL_TIEPOINT = 33922
MODEL_TRANSFORMATION = 34264
GEO_KEY_DIRECTORY = 34735

GT_MODEL_TYPE = 1024
GT_RASTER_TYPE = 1025
GEOGRAPHIC_TYPE = 2048
PROJECTED_CS_TYPE = 3072
RASTER_PIXEL_IS_POINT = 2
USER_DEFINED = 32767

# Pixel modes Pillow decodes that the segmentation model can use.
SUPPORTED_MODES = {"RGB", "RGBA", "L", "I;16", "I;16B", "I"}


class GeoTiffError(ValueError):
    """A user-facing reason a TIFF upload can't be used."""


@dataclass(frozen=True)
class Georef:
    crs: str  # "EPSG:<code>"
    transform: tuple[float, float, float, float, float, float]  # affine a, b, c, d, e, f

    def as_json(self) -> dict:
        return {"crs": self.crs, "transform": list(self.transform)}


def _geo_keys(tags) -> dict[int, int]:
    directory = tags.get(GEO_KEY_DIRECTORY)
    if not directory or len(directory) < 4:
        raise GeoTiffError("This TIFF has no georeference. Upload a GeoTIFF, or a PNG or JPEG.")
    keys: dict[int, int] = {}
    count = int(directory[3])
    for index in range(count):
        key_id, location, _, value = directory[4 + 4 * index : 8 + 4 * index]
        if location == 0:  # short value stored inline; others point at other tags
            keys[int(key_id)] = int(value)
    return keys


def _epsg(keys: dict[int, int]) -> int:
    code = keys.get(PROJECTED_CS_TYPE) or keys.get(GEOGRAPHIC_TYPE)
    if not code or code == USER_DEFINED:
        raise GeoTiffError(
            "This GeoTIFF's coordinate system has no EPSG code. Export it in UTM or WGS84."
        )
    return int(code)


def _transform(tags, keys: dict[int, int]) -> tuple[float, float, float, float, float, float]:
    matrix = tags.get(MODEL_TRANSFORMATION)
    if matrix and len(matrix) >= 8:
        a, b, _, c, d, e, _, f = (float(value) for value in matrix[:8])
    else:
        scale = tags.get(MODEL_PIXEL_SCALE)
        tiepoint = tags.get(MODEL_TIEPOINT)
        if not scale or not tiepoint or len(scale) < 2 or len(tiepoint) < 6:
            raise GeoTiffError("This TIFF has no georeference. Upload a GeoTIFF, or a PNG or JPEG.")
        sx, sy = float(scale[0]), float(scale[1])
        i, j, _, x, y, _ = (float(value) for value in tiepoint[:6])
        a, b, c, d, e, f = sx, 0.0, x - i * sx, 0.0, -sy, y + j * sy
    if keys.get(GT_RASTER_TYPE) == RASTER_PIXEL_IS_POINT:
        # Tie points name pixel centres; shift to the pixel-corner convention.
        c -= (a + b) / 2
        f -= (d + e) / 2
    values = (a, b, c, d, e, f)
    if not all(math.isfinite(value) for value in values):
        raise GeoTiffError("This GeoTIFF's georeference is invalid.")
    if b != 0 or d != 0 or a <= 0 or e >= 0:
        raise GeoTiffError("Only north-up GeoTIFFs are supported. Reproject it without rotation.")
    if not 0.98 <= a / -e <= 1.02:
        raise GeoTiffError("Only GeoTIFFs with square pixels are supported.")
    return values


def read_georef(image: Image.Image, width: int, height: int) -> Georef:
    """Return the GeoTIFF's EPSG CRS and pixel-to-world affine transform."""
    from pyproj import CRS, Transformer
    from pyproj.exceptions import CRSError

    tags = getattr(image, "tag_v2", {})
    keys = _geo_keys(tags)
    code = _epsg(keys)
    try:
        crs = CRS.from_epsg(code)
    except CRSError as exc:
        raise GeoTiffError(f"EPSG:{code} is not a supported coordinate system.") from exc
    transform = _transform(tags, keys)
    if crs.is_projected:
        units = {axis.unit_name for axis in crs.axis_info[:2]}
        if not units <= {"metre", "meter"}:
            raise GeoTiffError("Projected GeoTIFFs must use metres. Export it in UTM or WGS84.")
    elif not crs.is_geographic:
        raise GeoTiffError(f"EPSG:{code} is not a supported coordinate system.")
    # The centre must land somewhere real, or the transform and CRS disagree.
    a, _, c, _, e, f = transform
    cx, cy = c + a * width / 2, f + e * height / 2
    lon, lat = Transformer.from_crs(crs, 4326, always_xy=True).transform(cx, cy)
    if not (math.isfinite(lon) and math.isfinite(lat) and -180 <= lon <= 180 and -85 <= lat <= 85):
        raise GeoTiffError("This GeoTIFF's georeference does not place it on the map.")
    return Georef(crs=f"EPSG:{code}", transform=transform)


def to_png(image: Image.Image) -> bytes:
    """Decode the TIFF and re-encode it as an 8-bit PNG for the segmentation endpoint."""
    if image.mode not in SUPPORTED_MODES:
        raise GeoTiffError("Upload an 8-bit RGB or greyscale GeoTIFF, or a 16-bit greyscale one.")
    image.load()
    if image.mode in {"RGB", "RGBA", "L"}:
        rgb = image.convert("RGB")
    else:
        # 16-bit PAN: the same 2-98% stretch the batch reader uses (raster_io.to_rgb8).
        band = np.asarray(image, dtype=np.float32)
        lo, hi = np.percentile(band, 2), np.percentile(band, 98)
        scaled = np.clip((band - lo) / max(hi - lo, 1.0) * 255.0, 0, 255).astype(np.uint8)
        rgb = Image.fromarray(scaled).convert("RGB")
    out = io.BytesIO()
    rgb.save(out, format="PNG")
    return out.getvalue()
