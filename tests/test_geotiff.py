"""GeoTIFF uploads (#177): georeference parsing, validation and the studio path."""

from __future__ import annotations

import io
import math

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, TiffImagePlugin
from pyproj import Transformer

from src.app import api, geotiff, job_queue
from src.app.api import create_app

# A 256 px tile in UTM 43N near Delhi Connaught Place, 0.5 m pixels.
UTM_ORIGIN = (713_700.0, 3_170_400.0)
PIXEL_M = 0.5


def _geotiff(
    *,
    size: tuple[int, int] = (256, 256),
    mode: str = "RGB",
    epsg: int | None = 32643,
    projected: bool = True,
    scale: tuple[float, float] = (PIXEL_M, PIXEL_M),
    origin: tuple[float, float] = UTM_ORIGIN,
    transformation: list[float] | None = None,
    pixel_is_point: bool = False,
) -> bytes:
    image = Image.new(mode, size, "white" if mode != "I;16" else 4000)
    info = TiffImagePlugin.ImageFileDirectory_v2()
    if transformation is not None:
        info.tagtype[geotiff.MODEL_TRANSFORMATION] = 12
        info[geotiff.MODEL_TRANSFORMATION] = tuple(transformation)
    else:
        info.tagtype[geotiff.MODEL_PIXEL_SCALE] = 12
        info[geotiff.MODEL_PIXEL_SCALE] = (scale[0], scale[1], 0.0)
        info.tagtype[geotiff.MODEL_TIEPOINT] = 12
        info[geotiff.MODEL_TIEPOINT] = (0.0, 0.0, 0.0, origin[0], origin[1], 0.0)
    if epsg is not None:
        keys = [
            (geotiff.GT_MODEL_TYPE, 0, 1, 1 if projected else 2),
            (geotiff.GT_RASTER_TYPE, 0, 1, 2 if pixel_is_point else 1),
            (geotiff.PROJECTED_CS_TYPE if projected else geotiff.GEOGRAPHIC_TYPE, 0, 1, epsg),
        ]
        info.tagtype[geotiff.GEO_KEY_DIRECTORY] = 3
        info[geotiff.GEO_KEY_DIRECTORY] = (1, 1, 0, len(keys), *[v for key in keys for v in key])
    out = io.BytesIO()
    image.save(out, format="TIFF", tiffinfo=info, compression="tiff_deflate")
    return out.getvalue()


def _open(content: bytes) -> Image.Image:
    return Image.open(io.BytesIO(content))


def test_reads_a_utm_geotiff() -> None:
    georef = geotiff.read_georef(_open(_geotiff()), 256, 256)
    assert georef.crs == "EPSG:32643"
    assert georef.transform == (PIXEL_M, 0.0, UTM_ORIGIN[0], 0.0, -PIXEL_M, UTM_ORIGIN[1])


def test_reads_a_wgs84_geotiff_and_a_transformation_matrix() -> None:
    step = 5e-6
    content = _geotiff(
        epsg=4326,
        projected=False,
        transformation=[step, 0, 0, 77.21, 0, -step, 0, 28.63, 0, 0, 0, 0, 0, 0, 0, 1],
    )
    georef = geotiff.read_georef(_open(content), 256, 256)
    assert georef.crs == "EPSG:4326"
    assert georef.transform == (step, 0.0, 77.21, 0.0, -step, 28.63)


def test_pixel_is_point_shifts_to_pixel_corners() -> None:
    georef = geotiff.read_georef(_open(_geotiff(pixel_is_point=True)), 256, 256)
    assert georef.transform[2] == pytest.approx(UTM_ORIGIN[0] - PIXEL_M / 2)
    assert georef.transform[5] == pytest.approx(UTM_ORIGIN[1] + PIXEL_M / 2)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"epsg": None}, "no georeference"),
        ({"epsg": geotiff.USER_DEFINED}, "no EPSG code"),
        ({"epsg": 2263}, "must use metres"),  # NY State Plane, US feet
        ({"scale": (0.5, 1.0)}, "square pixels"),
        (
            {"transformation": [0.5, 0.1, 0, 7e5, 0, -0.5, 0, 3e6, 0, 0, 0, 0, 0, 0, 0, 1]},
            "north-up",
        ),
        ({"origin": (9e7, 9e7)}, "does not place it on the map"),
    ],
)
def test_rejects_unusable_georeferences(kwargs: dict, message: str) -> None:
    with pytest.raises(geotiff.GeoTiffError, match=message):
        geotiff.read_georef(_open(_geotiff(**kwargs)), 256, 256)


def test_sixteen_bit_pan_is_stretched_to_an_rgb_png() -> None:
    png = geotiff.to_png(_open(_geotiff(mode="I;16")))
    with Image.open(io.BytesIO(png)) as image:
        assert (image.format, image.mode, image.size) == ("PNG", "RGB", (256, 256))


def _road_mask_png() -> bytes:
    mask = np.zeros((256, 256), np.uint8)
    for r in (64, 128, 192):
        mask[r - 1 : r + 2, 20:236] = 255
    for c in (64, 128, 192):
        mask[20:236, c - 1 : c + 2] = 255
    out = io.BytesIO()
    Image.fromarray(mask).save(out, format="PNG")
    return out.getvalue()


@pytest.fixture
def upload_client(tmp_path, monkeypatch: pytest.MonkeyPatch):
    from src.app import usage

    monkeypatch.setattr(usage, "USAGE_PATH", tmp_path / "usage.json")
    monkeypatch.setattr(job_queue, "JOBS_DIR", tmp_path / "upload_jobs")
    monkeypatch.setattr(api.modal_client, "MODAL_SEG_URL", "https://modal.invalid/segment")
    monkeypatch.setenv("MODAL_SEG_KEY", "test-key")
    sent: list[bytes] = []

    def modal_call(value: bytes):
        sent.append(value)
        return _road_mask_png(), 0.55

    monkeypatch.setattr(api.modal_client, "call", modal_call)
    with TestClient(create_app(start_worker=False)) as client:
        client.sent = sent  # type: ignore[attr-defined]
        yield client


def test_a_geotiff_upload_opens_in_the_studio_in_the_right_place(upload_client) -> None:
    response = upload_client.post(
        "/api/v1/analyses",
        files={"image": ("delhi.tif", _geotiff(), "image/tiff")},
        data={"resolution_m": "2.0", "confirm_external_processing": "true"},
    )
    assert response.status_code == 202, response.text
    assert response.json()["georeferenced"] is True
    with Image.open(io.BytesIO(upload_client.sent[0])) as sent:
        assert sent.format == "PNG"  # Modal still only ever sees PNG or JPEG
    job_id = response.json()["job_id"]
    assert job_queue._process_one() is True

    result = upload_client.get(f"/api/v1/analyses/{job_id}/result").json()
    # The pixel size comes from the GeoTIFF, not the 2.0 m form estimate.
    assert result["resolution_m"] == pytest.approx(PIXEL_M, rel=1e-3)
    assert result["studio_url"] == f"/?analysis={job_id}"

    atlas = upload_client.get(f"/api/v1/analyses/{job_id}/atlas").json()
    west, south, east, north = atlas["bounds"]
    # The network sits inside the tile's own footprint: 128 m south-east of its origin.
    lon0, lat0 = Transformer.from_crs(32643, 4326, always_xy=True).transform(*UTM_ORIGIN)
    lon1, lat1 = Transformer.from_crs(32643, 4326, always_xy=True).transform(
        UTM_ORIGIN[0] + 128, UTM_ORIGIN[1] - 128
    )
    assert lon0 - 1e-5 < west < east < lon1 + 1e-5
    assert lat1 - 1e-5 < south < north < lat0 + 1e-5
    assert (east - west) * 111_320 * math.cos(math.radians(lat0)) > 90  # metres, not pixels
    assert atlas["resilience_curve"] == []
    assert atlas["critical_nodes"] and all(
        west <= row["x"] <= east and south <= row["y"] <= north for row in atlas["critical_nodes"]
    )
    graph = upload_client.get(atlas["graph_url"]).json()
    assert graph["metadata"]["coordinate_system"] == "EPSG:4326"

    node = atlas["critical_nodes"][0]["node_id"]
    simulation = upload_client.post(
        f"/api/v1/analyses/{job_id}/simulations", json={"removed_node_ids": [node]}
    ).json()
    assert 0.0 <= simulation["resilience_index"] <= 1.0
    assert "representative_route" in simulation


def test_png_uploads_have_no_map_position(upload_client) -> None:
    out = io.BytesIO()
    Image.new("RGB", (256, 256), "white").save(out, format="PNG")
    response = upload_client.post(
        "/api/v1/analyses",
        files={"image": ("roads.png", out.getvalue(), "image/png")},
        data={"resolution_m": "0.5", "confirm_external_processing": "true"},
    )
    job_id = response.json()["job_id"]
    assert response.json()["georeferenced"] is False
    assert job_queue._process_one() is True
    assert upload_client.get(f"/api/v1/analyses/{job_id}/result").json()["studio_url"] is None
    assert upload_client.get(f"/api/v1/analyses/{job_id}/atlas").status_code == 404


def test_a_plain_tiff_is_rejected_before_the_gpu(upload_client) -> None:
    response = upload_client.post(
        "/api/v1/analyses",
        files={"image": ("plain.tif", _geotiff(epsg=None), "image/tiff")},
        data={"resolution_m": "0.5", "confirm_external_processing": "true"},
    )
    assert response.status_code == 422
    assert "no georeference" in response.json()["detail"]
    assert upload_client.sent == []


def test_a_wgs84_raster_is_measured_in_metres() -> None:
    from src.app.upload_analysis import analyze_mask

    with Image.open(io.BytesIO(_road_mask_png())) as image:
        mask = (np.asarray(image) > 0).astype(np.uint8)
    step = 5e-6  # degrees; about 0.55 m of longitude and 0.55 m of latitude here
    result = analyze_mask(
        mask, georef={"crs": "EPSG:4326", "transform": [step, 0, 77.21, 0, -step, 28.63]}
    )
    assert result.resolution_m == pytest.approx(0.52, abs=0.04)
    lengths = [data["length_m"] for *_, data in result.graph.edges(keys=True, data=True)]
    assert max(lengths) > 10  # metres; the same edges in degrees would be ~1e-4
    assert result.summary["coordinate_system"] == "EPSG:4326"
