"""Public web API contracts for the F9 presentation replacement."""

from __future__ import annotations

import io
import json
import math
from pathlib import Path
from types import SimpleNamespace

import networkx as nx
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from src.app import api
from src.app.api import create_app
from src.app.service import representative_reroute


JOB_ID = "a" * 32


def _image_bytes(*, size: tuple[int, int] = (64, 64), format: str = "PNG") -> bytes:
    output = io.BytesIO()
    Image.new("RGB", size, "white").save(output, format=format)
    return output.getvalue()


@pytest.fixture(autouse=True)
def _isolated_usage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.app import usage

    monkeypatch.setattr(usage, "USAGE_PATH", tmp_path / "usage.json")


@pytest.fixture(scope="module")
def client() -> TestClient:
    with TestClient(create_app(start_worker=False)) as test_client:
        yield test_client


def test_health_and_security_headers(client: TestClient) -> None:
    response = client.get("/healthz")
    assert response.status_code == 200
    health = response.json()
    assert health["status"] == "ok"
    assert {"worker_alive", "queue_depth", "disk_free_mb", "modal_configured", "commit"} <= set(health)
    assert "MODAL_SEG_KEY" not in response.text
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"
    assert "default-src 'self'" in response.headers["content-security-policy"]


def test_sample_manifest_is_contract_shaped(client: TestClient) -> None:
    response = client.get("/api/v1/aois/delhi_cp_osm")
    assert response.status_code == 200
    payload = response.json()
    assert payload["aoi"] == "delhi_cp_osm"
    assert payload["label"] == "Connaught Place, Delhi"
    assert payload["node_count"] == len(payload["critical_nodes"])
    assert payload["edge_count"] > 0
    assert payload["graph_url"].startswith("/api/v1/aois/delhi_cp_osm/graph?v=")
    assert payload["critical_nodes"][0]["rank"] == 1
    assert payload["resilience_curve"][0]["targeted_resilience_index"] == 1.0
    assert len(payload["bounds"]) == 4
    assert response.headers["cache-control"] == "public, max-age=60, stale-while-revalidate=300"


def test_only_the_versioned_graph_url_is_cached_as_immutable(client: TestClient) -> None:
    graph_url = client.get("/api/v1/aois/delhi_cp_osm").json()["graph_url"]
    versioned = client.get(graph_url)
    assert versioned.headers["cache-control"] == "public, max-age=31536000, immutable"
    for url in ("/api/v1/aois/delhi_cp_osm/graph", "/api/v1/aois/delhi_cp_osm/graph?v=stale"):
        assert client.get(url).headers["cache-control"] == "no-cache"
    etag = versioned.headers["etag"]
    for header in (f"W/{etag}", f'"other", {etag}', etag[:-1] + '-gzip"', "*"):
        response = client.get(graph_url, headers={"if-none-match": header})
        assert response.status_code == 304, header
    assert client.get(graph_url, headers={"if-none-match": '"other"'}).status_code == 200


def test_rebuilding_an_atlas_changes_its_graph_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.app import service

    atlas_dir = Path(service.ROOT) / "data" / "atlas"
    for path in atlas_dir.glob("delhi_cp_osm_*"):
        (tmp_path / path.name).write_bytes(path.read_bytes())
    monkeypatch.setattr(service, "ATLAS_DIRS", (tmp_path,))

    def graph_url() -> str:
        service.atlas_registry.cache_clear()
        service.load_dataset.cache_clear()
        with TestClient(create_app(start_worker=False)) as fresh:
            return fresh.get("/api/v1/aois/delhi_cp_osm").json()["graph_url"]

    try:
        before = graph_url()
        graph_path = tmp_path / "delhi_cp_osm_graph.geojson"
        graph_path.write_bytes(graph_path.read_bytes() + b"\n")
        after = graph_url()
    finally:
        monkeypatch.undo()
        service.atlas_registry.cache_clear()
        service.load_dataset.cache_clear()
    assert before != after


def test_unknown_aoi_is_not_interpolated_into_paths(client: TestClient) -> None:
    response = client.get("/api/v1/aois/not-a-real-aoi")
    assert response.status_code == 404
    assert response.json() == {"detail": "Area not found"}


def test_graph_artifact_has_etag_and_conditional_response(client: TestClient) -> None:
    response = client.get("/api/v1/aois/delhi_cp_osm/graph")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/geo+json")
    assert response.json()["type"] == "FeatureCollection"
    etag = response.headers["etag"]
    assert len(etag) == 66 and etag.startswith('"')

    cached = client.get(
        "/api/v1/aois/delhi_cp_osm/graph",
        headers={"if-none-match": etag},
    )
    assert cached.status_code == 304
    assert cached.content == b""


def test_simulation_preserves_finite_baseline_universe(client: TestClient) -> None:
    response = client.post(
        "/api/v1/simulations",
        json={"aoi": "delhi_cp_osm", "removed_node_ids": [200]},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["removed_node_ids"] == [200]
    summary = client.get("/api/v1/aois/delhi_cp_osm").json()
    assert payload["baseline_node_count"] == summary["node_count"]
    assert 0.0 <= payload["resilience_index"] <= 1.0
    assert payload["efficiency_loss"] >= 0.0
    assert math.isfinite(payload["baseline_efficiency"])
    assert math.isfinite(payload["perturbed_efficiency"])
    assert 0.0 <= payload["largest_cc_fraction"] <= 1.0
    curve_zero = client.get("/api/v1/aois/delhi_cp_osm").json()["resilience_curve"][0]
    expected_method = curve_zero.get("efficiency_method", "exact")
    assert payload["efficiency_method"] == expected_method
    assert payload["efficiency_sample_size"] == curve_zero.get("efficiency_k")
    # A seed only matters when efficiency is sampled; exact curves still record one.
    expected_seed = curve_zero.get("efficiency_seed") if curve_zero.get("efficiency_k") else None
    assert payload["efficiency_seed"] == expected_seed
    assert "representative_route" in payload


def test_zero_removal_simulation_is_identity(client: TestClient) -> None:
    response = client.post(
        "/api/v1/simulations",
        json={"aoi": "delhi_cp_osm", "removed_node_ids": []},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["resilience_index"] == pytest.approx(1.0)
    assert payload["efficiency_loss"] == pytest.approx(0.0)
    assert payload["baseline_efficiency"] == pytest.approx(
        payload["perturbed_efficiency"]
    )


def test_simulation_rejects_unknown_or_unbounded_node_sets(client: TestClient) -> None:
    unknown = client.post(
        "/api/v1/simulations",
        json={"aoi": "delhi_cp_osm", "removed_node_ids": [9999]},
    )
    assert unknown.status_code == 422
    assert unknown.json() == {"detail": "Unknown node IDs: 9999"}

    too_many = client.post(
        "/api/v1/simulations",
        json={"aoi": "delhi_cp_osm", "removed_node_ids": list(range(51))},
    )
    assert too_many.status_code == 422


def test_simulation_cache_normalizes_equivalent_node_sets(client: TestClient) -> None:
    api.simulate.cache_clear()
    client.post(
        "/api/v1/simulations",
        json={"aoi": "delhi_cp_osm", "removed_node_ids": [200, 13, 200]},
    )
    before = api.simulate.cache_info()
    client.post(
        "/api/v1/simulations",
        json={"aoi": "delhi_cp_osm", "removed_node_ids": [13, 200]},
    )
    after = api.simulate.cache_info()
    assert after.hits == before.hits + 1


def test_upload_validates_then_queues_modal_mask(monkeypatch: pytest.MonkeyPatch) -> None:
    source = _image_bytes()
    mask = io.BytesIO()
    Image.new("L", (64, 64), 255).save(mask, format="PNG")
    queued: dict[str, object] = {}

    monkeypatch.setattr(api.modal_client, "MODAL_SEG_URL", "https://modal.invalid/segment")
    monkeypatch.setenv("MODAL_SEG_KEY", "test-key")
    monkeypatch.setattr(api.modal_client, "call", lambda value: (mask.getvalue(), 0.52))
    monkeypatch.setattr(api.job_queue, "cleanup", lambda: 0)
    monkeypatch.setattr(api.job_queue, "pending_count", lambda: 0)
    monkeypatch.setattr(api.job_queue, "ensure_worker", lambda: None)

    def submit(value: np.ndarray, resolution_m: float, georef: dict | None = None) -> str:
        queued.update(mask=value, resolution_m=resolution_m)
        return JOB_ID

    monkeypatch.setattr(api.job_queue, "submit", submit)
    monkeypatch.setattr(api.job_queue, "position", lambda _job_id: 2)
    with TestClient(create_app()) as upload_client:
        response = upload_client.post(
            "/api/v1/analyses",
            files={"image": ("roads.png", source, "image/png")},
            data={"resolution_m": "0.75", "confirm_external_processing": "true"},
        )

    assert response.status_code == 202
    assert response.headers["location"] == f"/api/v1/analyses/{JOB_ID}"
    assert response.json() == {
        "id": JOB_ID,
        "job_id": JOB_ID,
        "status": "queued",
        "position": 2,
        "status_url": f"/api/v1/analyses/{JOB_ID}",
        "result_url": f"/api/v1/analyses/{JOB_ID}/result",
        "threshold": 0.52,
        "georeferenced": False,
    }
    assert queued["resolution_m"] == 0.75
    assert isinstance(queued["mask"], np.ndarray)
    assert queued["mask"].shape == (64, 64)
    assert set(np.unique(queued["mask"])) == {1}


@pytest.mark.parametrize(
    ("filename", "content_type", "content", "consent"),
    [
        ("roads.png", "image/png", b"not an image", "true"),
        ("roads.jpg", "image/png", _image_bytes(format="JPEG"), "true"),
        ("roads.png", "image/png", _image_bytes(), "false"),
    ],
)
def test_upload_rejects_untrusted_input_before_modal(
    monkeypatch: pytest.MonkeyPatch,
    filename: str,
    content_type: str,
    content: bytes,
    consent: str,
) -> None:
    called = False

    def modal_call(_value: bytes):
        nonlocal called
        called = True
        raise AssertionError("Modal must not receive invalid input")

    monkeypatch.setattr(api.modal_client, "MODAL_SEG_URL", "https://modal.invalid/segment")
    monkeypatch.setattr(api.modal_client, "call", modal_call)
    monkeypatch.setattr(api.job_queue, "ensure_worker", lambda: None)
    with TestClient(create_app()) as upload_client:
        response = upload_client.post(
            "/api/v1/analyses",
            files={"image": (filename, content, content_type)},
            data={"resolution_m": "0.5", "confirm_external_processing": consent},
        )

    assert response.status_code == 422
    assert called is False


def test_upload_size_cap_is_checked_before_decode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(api, "MAX_UPLOAD_BYTES", 4)
    monkeypatch.setattr(api.job_queue, "ensure_worker", lambda: None)
    with TestClient(create_app()) as upload_client:
        response = upload_client.post(
            "/api/v1/analyses",
            files={"image": ("roads.png", b"12345", "image/png")},
            data={"resolution_m": "0.5", "confirm_external_processing": "true"},
        )
    assert response.status_code == 413


def test_upload_rejects_invalid_modal_metadata_before_queue(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _image_bytes()
    mask = io.BytesIO()
    Image.new("L", (64, 64), 255).save(mask, format="PNG")
    monkeypatch.setattr(api.modal_client, "MODAL_SEG_URL", "https://modal.invalid/segment")
    monkeypatch.setenv("MODAL_SEG_KEY", "test-key")
    monkeypatch.setattr(api.modal_client, "call", lambda _value: (mask.getvalue(), "bad"))
    monkeypatch.setattr(api.job_queue, "pending_count", lambda: 0)
    monkeypatch.setattr(api.job_queue, "ensure_worker", lambda: None)
    monkeypatch.setattr(
        api.job_queue,
        "submit",
        lambda *_args, **_kwargs: pytest.fail("invalid metadata must not be queued"),
    )
    with TestClient(create_app()) as upload_client:
        response = upload_client.post(
            "/api/v1/analyses",
            files={"image": ("roads.png", source, "image/png")},
            data={"resolution_m": "0.5", "confirm_external_processing": "true"},
        )
    assert response.status_code == 502


def test_analysis_status_and_result_are_public_safe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph = nx.MultiGraph()
    graph.add_node(1, x=0.0, y=0.0)
    graph.add_node(2, x=1.0, y=0.0)
    graph.add_edge(1, 2, key=0, length_m=1.0, geometry=[(0.0, 0.0), (1.0, 0.0)])
    result = SimpleNamespace(
        graph=graph,
        criticality=pd.DataFrame([{
            "node_id": 1,
            "betweenness": 1.0,
            "rank": 1,
            "is_critical": True,
            "is_articulation": False,
            "x": 0.0,
            "y": 0.0,
        }]),
        resilience_index=0.75,
        top_node=1,
        n_nodes=2,
        n_edges=1,
        resolution_m=0.5,
        summary={"critical_junctions": 1},
    )
    state = {
        "job_id": JOB_ID,
        "status": "done",
        "created_utc": "2026-07-22T00:00:00+00:00",
        "started_utc": "2026-07-22T00:00:01+00:00",
        "finished_utc": "2026-07-22T00:00:02+00:00",
        "error": None,
    }
    monkeypatch.setattr(api.job_queue, "ensure_worker", lambda: None)
    monkeypatch.setattr(api.job_queue, "status", lambda _job_id: state)
    monkeypatch.setattr(api.job_queue, "position", lambda _job_id: 0)
    monkeypatch.setattr(api.job_queue, "result", lambda _job_id: result)
    with TestClient(create_app()) as analysis_client:
        status_response = analysis_client.get(f"/api/v1/analyses/{JOB_ID}")
        result_response = analysis_client.get(f"/api/v1/analyses/{JOB_ID}/result")
        graph_response = analysis_client.get(f"/api/v1/analyses/{JOB_ID}/graph")

    assert status_response.status_code == 200
    assert status_response.json()["status"] == "done"
    payload = result_response.json()
    assert payload["resilience_index"] == 0.75
    assert payload["criticality"][0]["node_id"] == 1
    assert payload["exports"]["geojson"].endswith(f"/{JOB_ID}/graph")
    assert graph_response.status_code == 200
    assert graph_response.headers["content-type"].startswith("application/geo+json")
    assert graph_response.json()["type"] == "FeatureCollection"


def test_analysis_job_ids_and_failures_do_not_leak_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(api.job_queue, "ensure_worker", lambda: None)
    monkeypatch.setattr(api.job_queue, "status", lambda _job_id: {
        "job_id": JOB_ID,
        "status": "failed",
        "created_utc": None,
        "started_utc": None,
        "finished_utc": None,
        "error": "C:/secret/path/model.py exploded",
    })
    with TestClient(create_app()) as analysis_client:
        unsafe = analysis_client.get("/api/v1/analyses/not-a-job")
        failed = analysis_client.get(f"/api/v1/analyses/{JOB_ID}")
        failed_result = analysis_client.get(f"/api/v1/analyses/{JOB_ID}/result")

    assert unsafe.status_code == 404
    assert failed.json()["error"] == "Analysis failed. Try another image."
    assert failed.json()["error_code"] == "internal_error"
    assert "secret" not in failed.text
    assert failed_result.status_code == 422
    assert "secret" not in failed_result.text


def test_pending_result_is_a_retryable_conflict(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(api.job_queue, "ensure_worker", lambda: None)
    monkeypatch.setattr(api.job_queue, "status", lambda _job_id: {
        "job_id": JOB_ID,
        "status": "running",
        "created_utc": None,
        "started_utc": None,
        "finished_utc": None,
        "error": None,
    })
    with TestClient(create_app()) as analysis_client:
        response = analysis_client.get(f"/api/v1/analyses/{JOB_ID}/result")
    assert response.status_code == 409
    assert response.headers["retry-after"] == "2"


def test_static_export_is_served_after_api_routes(tmp_path: Path) -> None:
    (tmp_path / "index.html").write_text("<h1>Field atlas</h1>", encoding="utf-8")
    with TestClient(create_app(web_out=tmp_path, start_worker=False)) as static_client:
        homepage = static_client.get("/")
        health = static_client.get("/healthz")
    assert homepage.status_code == 200
    assert "Field atlas" in homepage.text
    assert health.json()["status"] == "ok"


def test_html_revalidates_after_deploys_while_hashed_assets_stay_immutable(
    tmp_path: Path,
) -> None:
    (tmp_path / "index.html").write_text("<h1>Field atlas</h1>", encoding="utf-8")
    chunks = tmp_path / "_next" / "static" / "chunks"
    chunks.mkdir(parents=True)
    (chunks / "app.js").write_text("1", encoding="utf-8")
    with TestClient(create_app(web_out=tmp_path, start_worker=False)) as static_client:
        page = static_client.get("/")
        revalidated = static_client.get("/", headers={"if-none-match": page.headers["etag"]})
        chunk = static_client.get("/_next/static/chunks/app.js")
        summary = static_client.get("/api/v1/aois/delhi_cp_osm")
    assert page.headers["cache-control"] == "no-cache"
    assert revalidated.status_code == 304
    assert chunk.headers["cache-control"] == api.ARTIFACT_CACHE
    assert summary.headers["cache-control"] == api.SUMMARY_CACHE


def test_expensive_public_work_is_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        api,
        "simulate",
        lambda aoi, removed: {"aoi": aoi, "removed_node_ids": removed},
    )
    with TestClient(create_app(start_worker=False)) as guarded_client:
        responses = [
            guarded_client.post(
                "/api/v1/simulations",
                json={"aoi": "delhi_cp_osm", "removed_node_ids": [index]},
            )
            for index in range(13)
        ]
    assert [response.status_code for response in responses[:12]] == [200] * 12
    assert responses[12].status_code == 429


def test_full_upload_queue_fails_before_modal(monkeypatch: pytest.MonkeyPatch) -> None:
    called = False

    def modal_call(_value: bytes):
        nonlocal called
        called = True

    monkeypatch.setattr(api.modal_client, "MODAL_SEG_URL", "https://modal.invalid/segment")
    monkeypatch.setenv("MODAL_SEG_KEY", "test-key")
    monkeypatch.setattr(api.modal_client, "call", modal_call)
    monkeypatch.setattr(api.job_queue, "cleanup", lambda: 0)
    monkeypatch.setattr(api.job_queue, "pending_count", lambda: 8)
    with TestClient(create_app(start_worker=False)) as guarded_client:
        response = guarded_client.post(
            "/api/v1/analyses",
            files={"image": ("roads.png", _image_bytes(), "image/png")},
            data={"resolution_m": "0.5", "confirm_external_processing": "true"},
        )
    assert response.status_code == 503
    assert called is False


def test_representative_reroute_discloses_disconnection_and_finite_detour() -> None:
    graph = nx.MultiGraph()
    graph.add_edge(0, 1, length_m=1.0)
    graph.add_edge(1, 2, length_m=1.0)
    disconnected = representative_reroute(graph, 1)
    assert disconnected is not None
    assert disconnected["disconnected"] is True
    assert disconnected["disconnected_pairs"] == 1
    assert disconnected["rerouted_path"] is None

    graph.add_edge(0, 3, length_m=2.0)
    graph.add_edge(3, 2, length_m=2.0)
    finite = representative_reroute(graph, 1)
    assert finite is not None
    assert finite["disconnected"] is False
    assert finite["baseline_path"] == [0, 1, 2]
    assert finite["rerouted_path"] == [0, 3, 2]
    assert finite["travel_time_delta_pct"] == 100.0


def test_representative_reroute_covers_multi_junction_failures() -> None:
    # #194: 0-1-2-3 in a line with a long bypass 0-4-3; failing 1 and 2 together
    # forces 0 -> 3 onto the bypass, which a single-failure search never reports.
    graph = nx.MultiGraph()
    for u, v in [(0, 1), (1, 2), (2, 3)]:
        graph.add_edge(u, v, length_m=1.0)
    graph.add_edge(0, 4, length_m=3.0)
    graph.add_edge(4, 3, length_m=3.0)
    route = representative_reroute(graph, [1, 2])
    assert route is not None
    assert (route["origin"], route["destination"]) == (0, 3)
    assert route["baseline_path"] == [0, 1, 2, 3]
    assert route["rerouted_path"] == [0, 4, 3]
    assert route["travel_time_delta_pct"] == 100.0
    assert representative_reroute(graph, []) is None


def test_multi_junction_simulation_reports_route_evidence(client: TestClient) -> None:
    payload = client.post(
        "/api/v1/simulations", json={"aoi": "delhi_cp_osm", "removed_node_ids": [207, 257]}
    ).json()
    route = payload["representative_route"]
    assert route is not None
    assert route["disconnected"] or route["travel_time_delta_pct"] > 0


def test_module_workers_are_served_as_javascript(tmp_path: Path) -> None:
    # Browsers refuse module workers served as text/plain (Windows' registry lacks .mjs).
    (tmp_path / "index.html").write_text("<h1>Field atlas</h1>", encoding="utf-8")
    (tmp_path / "maplibre").mkdir()
    (tmp_path / "maplibre" / "maplibre-gl-worker.mjs").write_text("export {}", encoding="utf-8")
    with TestClient(create_app(web_out=tmp_path, start_worker=False)) as static_client:
        worker = static_client.get("/maplibre/maplibre-gl-worker.mjs")
    assert worker.status_code == 200
    assert worker.headers["content-type"].startswith("text/javascript")


def test_atlas_listing_has_provenance_without_loading_graphs(client: TestClient) -> None:
    rows = {row["aoi"]: row for row in client.get("/api/v1/aois").json()["aois"]}
    assert {"pune_shivajinagar_osm", "delhi_cp_osm"} <= set(rows)
    assert "panaji_demo" not in rows
    pune = rows["pune_shivajinagar_osm"]
    assert (pune["label"], pune["region"], pune["source"], pune["model"]) == ("Shivajinagar, Pune", "IN-MH", "osm", None)
    assert pune["node_count"] > 0 and 0 <= pune["worst_single_loss"] <= 1
    assert all(row["source"] in {"osm", "imagery"} for row in rows.values())


def test_any_registered_atlas_can_be_explored_and_stressed(client: TestClient) -> None:
    summary = client.get("/api/v1/aois/pune_shivajinagar_osm").json()
    assert summary["label"] == "Shivajinagar, Pune" and summary["source"] == "osm"
    assert summary["graph_url"].startswith("/api/v1/aois/pune_shivajinagar_osm/graph?v=")
    assert client.get(summary["graph_url"]).status_code == 200
    top = summary["critical_nodes"][0]["node_id"]
    result = client.post("/api/v1/simulations", json={"aoi": "pune_shivajinagar_osm", "removed_node_ids": [top]}).json()
    assert result["aoi"] == "pune_shivajinagar_osm"
    # The precomputed targeted curve removes the top-ranked junction first.
    assert result["resilience_index"] == pytest.approx(summary["resilience_curve"][1]["targeted_resilience_index"], abs=1e-3)


def test_an_uploaded_network_can_be_stress_tested(monkeypatch: pytest.MonkeyPatch) -> None:
    # A three-junction chain: failing the middle junction disconnects the ends.
    graph = nx.MultiGraph()
    for node, x in ((1, 0.0), (2, 10.0), (3, 20.0)):
        graph.add_node(node, x=x, y=0.0)
    graph.add_edge(1, 2, key=0, length_m=10.0)
    graph.add_edge(2, 3, key=0, length_m=10.0)
    monkeypatch.setattr(api.job_queue, "ensure_worker", lambda: None)
    monkeypatch.setattr(api.job_queue, "status", lambda _job_id: {"job_id": JOB_ID, "status": "done"})
    monkeypatch.setattr(api.job_queue, "result", lambda _job_id: SimpleNamespace(graph=graph))
    with TestClient(create_app()) as analysis_client:
        url = f"/api/v1/analyses/{JOB_ID}/simulations"
        middle = analysis_client.post(url, json={"removed_node_ids": [2]})
        unknown = analysis_client.post(url, json={"removed_node_ids": [99]})
        empty = analysis_client.post(url, json={"removed_node_ids": []})

    assert middle.status_code == 200
    payload = middle.json()
    assert payload["removed_node_ids"] == [2]
    assert payload["resilience_index"] == pytest.approx(0.0)
    assert payload["efficiency_loss"] == pytest.approx(1.0)
    assert payload["active_largest_cc_fraction"] == pytest.approx(0.5)
    assert unknown.status_code == 422
    assert empty.status_code == 422


@pytest.mark.parametrize("code", ["no_roads_found", "image_too_large", "analysis_timeout", "internal_error"])
def test_failed_analysis_reports_a_public_reason(monkeypatch: pytest.MonkeyPatch, code: str) -> None:
    monkeypatch.setattr(api.job_queue, "ensure_worker", lambda: None)
    monkeypatch.setattr(api.job_queue, "status", lambda _job_id: {
        "job_id": JOB_ID, "status": "failed", "error_code": code,
        "error": "Traceback at /srv/app/src/pipeline/x.py",
    })
    with TestClient(create_app()) as analysis_client:
        status = analysis_client.get(f"/api/v1/analyses/{JOB_ID}")
        result = analysis_client.get(f"/api/v1/analyses/{JOB_ID}/result")
    assert status.json()["error_code"] == code
    assert status.json()["error"] == api.FAILURE_MESSAGES[code]
    assert result.json()["detail"] == api.FAILURE_MESSAGES[code]
    assert "/srv" not in status.text + result.text


def test_unknown_failure_code_falls_back_to_the_generic_message(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(api.job_queue, "ensure_worker", lambda: None)
    monkeypatch.setattr(api.job_queue, "status", lambda _job_id: {
        "job_id": JOB_ID, "status": "failed", "error_code": "made_up"})
    with TestClient(create_app()) as analysis_client:
        status = analysis_client.get(f"/api/v1/analyses/{JOB_ID}").json()
    assert status["error_code"] == "internal_error"


@pytest.mark.parametrize(
    ("host", "key"),
    [
        ("203.0.113.7", "203.0.113.7"),
        ("2001:db8:1:2:aaaa::1", "2001:db8:1:2::/64"),
        ("2001:db8:1:2:ffff:ffff:ffff:fffe", "2001:db8:1:2::/64"),
        ("::ffff:203.0.113.7", "203.0.113.7"),
    ],
)
def test_ipv6_clients_are_rate_limited_by_their_64_prefix(host: str, key: str) -> None:
    request = SimpleNamespace(client=SimpleNamespace(host=host))
    assert api._client_key(request) == key


def _upload(client: TestClient):
    return client.post(
        "/api/v1/analyses",
        files={"image": ("roads.png", _image_bytes(), "image/png")},
        data={"confirm_external_processing": "true"},
    )


def _ready_for_upload(monkeypatch: pytest.MonkeyPatch, calls: list) -> None:
    mask = io.BytesIO()
    Image.new("L", (64, 64), 255).save(mask, format="PNG")
    monkeypatch.setattr(api.modal_client, "MODAL_SEG_URL", "https://modal.invalid/segment")
    monkeypatch.setenv("MODAL_SEG_KEY", "test-key")
    monkeypatch.setattr(api.modal_client, "call", lambda _v: calls.append(1) or (mask.getvalue(), 0.5))
    monkeypatch.setattr(api.job_queue, "cleanup", lambda: 0)
    monkeypatch.setattr(api.job_queue, "pending_count", lambda: 0)
    monkeypatch.setattr(api.job_queue, "over_budget", lambda: False)
    monkeypatch.setattr(api.job_queue, "ensure_worker", lambda: None)
    monkeypatch.setattr(api.job_queue, "submit", lambda *_a, **_k: JOB_ID)
    monkeypatch.setattr(api.job_queue, "position", lambda _job_id: 0)


def test_global_upload_budget_survives_a_restart(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.app import usage

    calls: list = []
    _ready_for_upload(monkeypatch, calls)
    monkeypatch.setattr(usage, "DAILY_UPLOAD_BUDGET", 2)
    with TestClient(create_app()) as first:
        assert _upload(first).status_code == 202
        assert _upload(first).status_code == 202
    # A restarted process reads the persisted count and keeps refusing.
    with TestClient(create_app()) as restarted:
        refused = _upload(restarted)
        counts = restarted.get("/api/v1/usage").json()
    assert refused.status_code == 503
    assert refused.json()["detail"] == "Daily analysis limit reached. Try again tomorrow."
    assert len(calls) == 2
    assert counts["uploads_accepted"] == 2 and counts["modal_ok"] == 2
    assert counts["rejected_budget"] == 1 and counts["daily_budget"] == 2


def test_hourly_budget_is_enforced(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.app import usage

    calls: list = []
    _ready_for_upload(monkeypatch, calls)
    monkeypatch.setattr(usage, "HOURLY_UPLOAD_BUDGET", 1)
    with TestClient(create_app()) as upload_client:
        assert _upload(upload_client).status_code == 202
        assert _upload(upload_client).status_code == 503
    assert len(calls) == 1


def test_spent_disk_budget_refuses_uploads_before_modal(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list = []
    _ready_for_upload(monkeypatch, calls)
    monkeypatch.setattr(api.job_queue, "over_budget", lambda: True)
    with TestClient(create_app()) as upload_client:
        response = _upload(upload_client)
    assert response.status_code == 503
    assert response.json()["detail"] == "Image analysis storage is full. Try again later."
    assert calls == []


def test_version_reports_commit_model_and_atlases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, client: TestClient
) -> None:
    release_file = tmp_path / "release.json"
    release_file.write_text('{"commit": "abc123", "tag": "v2.0.0", "deployed_utc": "2026-12-13T00:00:00+00:00"}')
    monkeypatch.setattr(api, "RELEASE_FILE", release_file)
    with TestClient(create_app(start_worker=False)) as fresh:
        payload = fresh.get("/api/v1/version").json()
        health = fresh.get("/healthz").json()
    assert (payload["commit"], payload["tag"]) == ("abc123", "v2.0.0")
    assert health["commit"] == "abc123"
    assert payload["model"]["release"] == "a4-roadseg-v4"
    assert len(payload["model"]["sha256"]) == 64
    listed = client.get("/api/v1/aois").json()["aois"]
    assert payload["atlas_count"] == len(listed)
    assert all(len(row["graph_sha256"] or "") == 64 for row in payload["atlases"])


def test_health_fails_when_the_queue_worker_is_dead(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(api.job_queue, "ensure_worker", lambda: None)
    monkeypatch.setattr(api.job_queue, "worker_alive", lambda: False)
    with TestClient(create_app()) as fresh:
        response = fresh.get("/healthz")
    assert response.status_code == 503
    assert response.json()["status"] == "degraded"


def test_atlas_worst_single_failure_is_the_true_worst_junction(client: TestClient) -> None:
    # Delhi CP (#163): the top-betweenness junction costs 3.4%, but J-207, a cut
    # vertex ranked 13th by betweenness, costs 10.7%.
    row = next(r for r in client.get("/api/v1/aois").json()["aois"] if r["aoi"] == "delhi_cp_osm")
    assert row["worst_single_node"] == 207
    assert row["worst_single_loss"] == pytest.approx(0.1066, abs=1e-3)
    assert row["top_ranked_loss"] == pytest.approx(0.0335, abs=1e-3)
    simulated = client.post(
        "/api/v1/simulations", json={"aoi": "delhi_cp_osm", "removed_node_ids": [207]}
    ).json()
    assert simulated["efficiency_loss"] == pytest.approx(row["worst_single_loss"], abs=1e-6)


def test_csp_allows_only_hashed_inline_scripts(tmp_path: Path) -> None:
    (tmp_path / "index.html").write_text("<script>boot()</script>", encoding="utf-8")
    digest = "'sha256-abc+/=='"
    (tmp_path / "csp-hashes.json").write_text(
        json.dumps({"script-src": [digest, "'unsafe-inline'"]}), encoding="utf-8"
    )
    with TestClient(create_app(web_out=tmp_path, start_worker=False)) as static_client:
        csp = static_client.get("/").headers["content-security-policy"]
    assert f"script-src 'self' {digest};" in csp
    assert "unsafe-inline'; style-src" not in csp  # never for scripts
    assert "img-src 'self' data: blob:;" in csp


def test_csp_follows_the_live_web_release(tmp_path: Path) -> None:
    releases = {}
    for name, digest in (("one", "'sha256-one='"), ("two", "'sha256-two='")):
        release = tmp_path / name
        release.mkdir()
        (release / "index.html").write_text("ok", encoding="utf-8")
        (release / "csp-hashes.json").write_text(json.dumps({"script-src": [digest]}))
        releases[name] = release
    live = tmp_path / "out"
    live.symlink_to(releases["one"], target_is_directory=True)
    with TestClient(create_app(web_out=live, start_worker=False)) as static_client:
        assert "'sha256-one='" in static_client.get("/").headers["content-security-policy"]
        live.unlink()
        live.symlink_to(releases["two"], target_is_directory=True)
        assert "'sha256-two='" in static_client.get("/").headers["content-security-policy"]


def test_export_without_hashes_keeps_working(tmp_path: Path) -> None:
    (tmp_path / "index.html").write_text("ok", encoding="utf-8")
    with TestClient(create_app(web_out=tmp_path, start_worker=False)) as static_client:
        csp = static_client.get("/").headers["content-security-policy"]
    assert "script-src 'self' 'unsafe-inline';" in csp
