"""FastAPI entry point for the Route Resilience web experience."""

from __future__ import annotations

from contextlib import asynccontextmanager
import io
import json
import logging
import math
import mimetypes
import os
from pathlib import Path
import re
import threading
import time
import urllib.error
from collections import defaultdict, deque
import ipaddress
import shutil
import subprocess

from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
import numpy as np
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field, field_validator
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.staticfiles import StaticFiles

from src.app import geotiff, job_queue, modal_client, usage
from src.app.service import (
    analysis_atlas,
    atlas_registry,
    analysis_graph_geojson,
    analysis_payload,
    aoi_summary,
    list_atlases,
    simulate_analysis,
    load_dataset,
    simulate,
)


SUMMARY_CACHE = "public, max-age=60, stale-while-revalidate=300"
ARTIFACT_CACHE = "public, max-age=31536000, immutable"
MAX_UPLOAD_BYTES = 11 * 1024 * 1024
MAX_IMAGE_PIXELS = 4096 * 4096
JOB_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")
IMAGE_FORMATS = {
    "image/png": ("PNG", {".png"}),
    "image/jpeg": ("JPEG", {".jpg", ".jpeg"}),
    "image/tiff": ("TIFF", {".tif", ".tiff"}),
}
log = logging.getLogger("trace.api")
ROOT = Path(__file__).resolve().parents[2]
# Written by deploy/update.sh for each release; read once at startup.
RELEASE_FILE = Path(os.getenv("TRACE_RELEASE_FILE", ROOT / "data" / "outputs" / "release.json"))

# Fixed public failure codes for upload analyses. Raw exception text stays in
# the server-side job file; users only ever see these messages.
FAILURE_MESSAGES = {
    "no_roads_found": (
        "No road network was found in this image. Try a clearer capture at a "
        "closer zoom, about 0.5 m per pixel (a neighbourhood, not a whole city)."
    ),
    "image_too_large": "This image is too large to analyse. Crop or downscale it below 4096×4096 pixels.",
    "analysis_timeout": "The analysis took too long. Try a smaller image or crop.",
    "internal_error": "Analysis failed. Try another image.",
}


class SimulationRequest(BaseModel):
    aoi: str = Field(min_length=1, max_length=64, pattern=r"^[a-z0-9][a-z0-9_-]*$")
    removed_node_ids: list[int] = Field(default_factory=list, max_length=50)

    @field_validator("removed_node_ids")
    @classmethod
    def normalize_nodes(cls, values: list[int]) -> list[int]:
        return sorted(set(values))


class AnalysisSimulationRequest(BaseModel):
    removed_node_ids: list[int] = Field(min_length=1, max_length=50)


class _RateLimiter:
    def __init__(
        self,
        limit: int = 180,
        window_seconds: int = 60,
        max_keys: int = 10_000,
    ) -> None:
        self.limit = limit
        self.window_seconds = window_seconds
        self.max_keys = max_keys
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str, now: float) -> bool:
        cutoff = now - self.window_seconds
        with self._lock:
            if key not in self._hits and len(self._hits) >= self.max_keys:
                self._hits.pop(next(iter(self._hits)))
            hits = self._hits[key]
            while hits and hits[0] <= cutoff:
                hits.popleft()
            if len(hits) >= self.limit:
                return False
            hits.append(now)
            return True


def _script_sources(static_dir: Path | None) -> str:
    """``script-src`` for the CSP: 'self' plus the SHA-256 of every inline
    script in the static export (web/scripts/csp-hashes.mjs writes them at build
    time), so 'unsafe-inline' is never needed (#184). An export built before the
    hash file existed keeps the old policy rather than breaking the site."""
    if static_dir is None:
        return "'self'"
    try:
        hashes = json.loads((static_dir / "csp-hashes.json").read_text(encoding="utf-8"))
        allowed = [h for h in hashes["script-src"] if re.fullmatch(r"'sha256-[A-Za-z0-9+/=]+'", h)]
    except (OSError, ValueError, KeyError, TypeError):
        log.warning("csp-hashes.json missing or invalid; falling back to 'unsafe-inline'")
        return "'self' 'unsafe-inline'"
    return " ".join(["'self'", *allowed])


def _security_headers(script_src: str = "'self'") -> dict[str, str]:
    return {
        "Content-Security-Policy": (
            "default-src 'self'; base-uri 'self'; frame-ancestors 'none'; "
            f"object-src 'none'; script-src {script_src}; "
            "style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; "
            "font-src 'self'; worker-src 'self' blob:; "
            "connect-src 'self' https://tiles.openfreemap.org https://*.openfreemap.org"
        ),
        "Referrer-Policy": "strict-origin-when-cross-origin",
        "X-Content-Type-Options": "nosniff",
        "X-Frame-Options": "DENY",
        "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
        "Strict-Transport-Security": "max-age=31536000; includeSubDomains",
    }


def _etag_matches(header: str | None, etag: str) -> bool:
    """RFC 9110 weak comparison: accept ``W/`` and comma-separated lists, which
    proxies such as Caddy's ``encode`` produce when they rewrite an ETag."""
    if not header:
        return False
    bare = etag.removeprefix("W/")
    for candidate in header.split(","):
        candidate = candidate.strip()
        if candidate == "*" or candidate.removeprefix("W/") == bare:
            return True
        # Caddy's encoder suffixes the tag, e.g. "abc-gzip".
        if candidate.removeprefix("W/").replace("-gzip", "").replace("-zstd", "") == bare:
            return True
    return False


def _client_key(request: Request) -> str:
    """Rate-limit key: the IPv4 address, or the /64 prefix for IPv6.

    One IPv6 client controls at least a /64, so keying by full address would let
    it rotate addresses and sidestep every per-client limit."""
    host = request.client.host if request.client else "unknown"
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return host
    if isinstance(address, ipaddress.IPv6Address):
        if address.ipv4_mapped:
            return str(address.ipv4_mapped)
        return str(ipaddress.IPv6Network((address, 64), strict=False))
    return host


def _failure(state: dict) -> dict:
    code = state.get("error_code")
    if code not in FAILURE_MESSAGES:
        code = "internal_error"
    return {"code": code, "message": FAILURE_MESSAGES[code]}


def _model_info() -> dict:
    """The deployed segmentation model, read from deploy/modal_app.py (the one
    place it is pinned) without importing Modal."""
    import ast

    constants: dict[str, str] = {}
    try:
        tree = ast.parse((ROOT / "deploy" / "modal_app.py").read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return {"release": None, "sha256": None}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and target.id in {"MODEL_URL", "MODEL_SHA256"}:
                try:
                    constants[target.id] = ast.literal_eval(node.value)
                except ValueError:
                    continue
    url = constants.get("MODEL_URL", "")
    release = url.rstrip("/").split("/")[-2] if url.count("/") >= 2 else None
    return {"release": release, "sha256": constants.get("MODEL_SHA256")}


def _app_release() -> dict:
    """Commit and tag of the running app: the release file update.sh writes,
    falling back to git for local runs."""
    try:
        value = json.loads(RELEASE_FILE.read_text(encoding="utf-8"))
        if isinstance(value, dict):
            return {key: value.get(key) for key in ("commit", "tag", "deployed_utc")}
    except (OSError, ValueError):
        pass
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        commit = None
    return {"commit": commit or None, "tag": None, "deployed_utc": None}


def _validate_image(
    upload: UploadFile,
) -> tuple[bytes, tuple[int, int], geotiff.Georef | None]:
    """Return the bytes to segment, the pixel size, and a GeoTIFF's georeference."""
    content_type = (upload.content_type or "").lower()
    expected = IMAGE_FORMATS.get(content_type)
    suffix = Path(upload.filename or "").suffix.lower()
    if expected is None or suffix not in expected[1]:
        raise HTTPException(status_code=422, detail="Upload a PNG, JPEG or GeoTIFF image")

    content = upload.file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds the 11 MiB limit")
    if not content:
        raise HTTPException(status_code=422, detail="Image is empty")

    try:
        with Image.open(io.BytesIO(content)) as image:
            width, height = image.size
            if image.format != expected[0]:
                raise HTTPException(
                    status_code=422,
                    detail="Image content does not match its file type",
                )
            if width <= 0 or height <= 0 or width * height > MAX_IMAGE_PIXELS:
                raise HTTPException(
                    status_code=422,
                    detail="Image exceeds the 4096×4096 pixel limit",
                )
            if image.format == "TIFF":
                # Pixel limits are checked above, before any pixel is decoded.
                georef = geotiff.read_georef(image, width, height)
                return geotiff.to_png(image), (width, height), georef
            image.verify()
    except HTTPException:
        raise
    except geotiff.GeoTiffError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except (Image.DecompressionBombError, UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(
            status_code=422, detail="Upload a valid PNG, JPEG or GeoTIFF image"
        ) from exc
    return content, (width, height), None


def _decode_mask(mask_png: bytes, expected_size: tuple[int, int]) -> np.ndarray:
    try:
        with Image.open(io.BytesIO(mask_png)) as image:
            if image.format != "PNG" or image.size != expected_size:
                raise ValueError("unexpected mask contract")
            image.load()
            mask = np.asarray(image.convert("L"))
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(
            status_code=502,
            detail="Segmentation service returned an invalid mask",
        ) from exc
    return (mask > 0).astype(np.uint8)


def _read_job(job_id: str) -> dict:
    if not JOB_ID_PATTERN.fullmatch(job_id):
        raise HTTPException(status_code=404, detail="Analysis not found")
    try:
        return job_queue.status(job_id)
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=404, detail="Analysis not found") from exc


def _status_payload(job_id: str, state: dict) -> dict:
    status = state.get("status")
    return {
        "id": job_id,
        "job_id": job_id,
        "status": status,
        "position": job_queue.position(job_id) if status == "queued" else 0,
        "created_utc": state.get("created_utc"),
        "started_utc": state.get("started_utc"),
        "finished_utc": state.get("finished_utc"),
        "error": _failure(state)["message"] if status == "failed" else None,
        "error_code": _failure(state)["code"] if status == "failed" else None,
        "result_url": f"/api/v1/analyses/{job_id}/result",
    }


def _finished_result(job_id: str):
    state = _read_job(job_id)
    if state.get("status") in {"queued", "running"}:
        raise HTTPException(
            status_code=409,
            detail="Analysis is still running",
            headers={"Retry-After": "2"},
        )
    if state.get("status") == "failed":
        failure = _failure(state)
        log.warning("analysis failed job_id=%s code=%s", job_id, failure["code"])
        raise HTTPException(status_code=422, detail=failure["message"])
    if state.get("status") != "done":
        raise HTTPException(status_code=503, detail="Analysis state is unavailable")
    try:
        return job_queue.result(job_id)
    except (FileNotFoundError, RuntimeError) as exc:
        raise HTTPException(
            status_code=503,
            detail="Analysis result is not available yet",
            headers={"Retry-After": "2"},
        ) from exc


def create_app(
    *,
    web_out: Path | None = None,
    start_worker: bool = True,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if start_worker:
            job_queue.ensure_worker()
        yield

    release = {**_app_release(), "model": _model_info()}

    app = FastAPI(
        title="TRACE — Route Resilience API",
        version="1.0.0",
        docs_url=None,
        redoc_url=None,
        openapi_url="/api/v1/openapi.json",
        lifespan=lifespan,
    )
    allowed_hosts = [
        host.strip()
        for host in os.getenv(
            "TRACE_ALLOWED_HOSTS",
            "trace.tiwaribabu.in,localhost,127.0.0.1,testserver",
        ).split(",")
        if host.strip()
    ]
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=allowed_hosts)
    app.add_middleware(GZipMiddleware, minimum_size=1024)
    development_origins = [
        origin.strip() for origin in os.getenv("TRACE_DEV_ORIGINS", "").split(",") if origin.strip()
    ]
    if development_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=development_origins,
            allow_credentials=False,
            allow_methods=["GET", "POST"],
            allow_headers=["content-type", "if-none-match"],
        )

    static_dir = Path(web_out or os.environ.get("TRACE_WEB_OUT", "web/out"))
    serve_static = (static_dir / "index.html").is_file()
    # web/out is a symlink that deploys switch to a new export after the restart
    # (deploy/update.sh), so re-read the hashes whenever it points elsewhere.
    csp_cache: dict[str, dict[str, str]] = {}

    def security_headers() -> dict[str, str]:
        key = os.path.realpath(static_dir) if serve_static else ""
        if key not in csp_cache:
            csp_cache.clear()
            csp_cache[key] = _security_headers(
                _script_sources(static_dir if serve_static else None)
            )
        return csp_cache[key]

    limiter = _RateLimiter()
    upload_limiter = _RateLimiter(limit=6, window_seconds=60)
    simulation_limiter = _RateLimiter(limit=12, window_seconds=60)

    @app.middleware("http")
    async def secure_response(request: Request, call_next):
        if not limiter.allow(_client_key(request), time.monotonic()):
            return JSONResponse(
                {"detail": "Too many requests"},
                status_code=429,
                headers={"Retry-After": "60", **security_headers()},
            )
        response = await call_next(request)
        response.headers.update(security_headers())
        if request.url.path.startswith("/api/v1/analyses"):
            response.headers["Cache-Control"] = "no-store"
        elif request.url.path.startswith("/_next/static/"):
            response.headers["Cache-Control"] = ARTIFACT_CACHE
        elif "cache-control" not in response.headers:
            # Unhashed HTML/static files must revalidate (cheap 304 via ETag) or
            # browsers heuristically keep the pre-deploy page for days.
            response.headers["Cache-Control"] = "no-cache"
        return response

    @app.get("/healthz")
    def health(response: Response) -> dict:
        # Cheap and non-sensitive: enough for an external monitor to tell a
        # dead worker, a full disk or a missing Modal configuration apart.
        disk = shutil.disk_usage(ROOT)
        worker_ok = job_queue.worker_alive() or not start_worker
        if not worker_ok:
            response.status_code = 503  # a dead queue worker must page someone
        return {
            "status": "ok" if worker_ok else "degraded",
            "worker_alive": job_queue.worker_alive(),
            "queue_depth": job_queue.pending_count(),
            "disk_free_mb": disk.free // (1024 * 1024),
            "upload_jobs_mb": job_queue.disk_usage() // (1024 * 1024),
            "modal_configured": bool(
                modal_client.MODAL_SEG_URL and os.environ.get("MODAL_SEG_KEY")
            ),
            "commit": release["commit"],
        }

    @app.get("/api/v1/version")
    def version(response: Response) -> dict:
        response.headers["Cache-Control"] = "no-cache"
        atlases = [
            {"aoi": aoi, "graph_sha256": record.get("graph_sha256")}
            for aoi, (_, record) in sorted(atlas_registry().items())
        ]
        return {
            **release,
            "model": {**release["model"], "threshold": modal_client.last_threshold()},
            "atlas_count": len(atlases),
            "atlases": atlases,
        }

    @app.get("/api/v1/usage")
    def get_usage() -> dict:
        return usage.today()

    @app.get("/api/v1/aois")
    def get_aois(response: Response) -> dict:
        response.headers["Cache-Control"] = SUMMARY_CACHE
        return {"aois": list_atlases()}

    @app.get("/api/v1/aois/{aoi}")
    def get_aoi(aoi: str, response: Response) -> dict:
        try:
            payload = aoi_summary(aoi)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Area not found") from exc
        response.headers["Cache-Control"] = SUMMARY_CACHE
        return payload

    @app.get("/api/v1/aois/{aoi}/graph")
    def get_graph(aoi: str, request: Request) -> Response:
        try:
            dataset = load_dataset(aoi)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Area not found") from exc
        # Only a URL that names the current content version may be cached as
        # immutable; anything else revalidates (a cheap 304 via the ETag).
        versioned = request.query_params.get("v") == dataset.graph_version
        headers = {
            "ETag": dataset.graph_etag,
            "Cache-Control": ARTIFACT_CACHE if versioned else "no-cache",
        }
        if _etag_matches(request.headers.get("if-none-match"), dataset.graph_etag):
            return Response(status_code=304, headers=headers)
        return Response(
            content=dataset.graph_bytes,
            media_type="application/geo+json",
            headers=headers,
        )

    @app.post("/api/v1/simulations")
    def run_simulation(request: Request, body: SimulationRequest) -> dict:
        if not simulation_limiter.allow(_client_key(request), time.monotonic()):
            raise HTTPException(
                status_code=429,
                detail="Simulation rate limit exceeded",
                headers={"Retry-After": "60"},
            )
        try:
            return simulate(body.aoi, body.removed_node_ids)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Area not found") from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/v1/analyses", status_code=202)
    def create_analysis(
        request: Request,
        image: UploadFile = File(...),
        resolution_m: float = Form(0.5, ge=0.1, le=2.0, allow_inf_nan=False),
        confirm_external_processing: bool = Form(...),
    ) -> JSONResponse:
        if not confirm_external_processing:
            raise HTTPException(
                status_code=422,
                detail="Consent to external GPU processing is required",
            )
        if not upload_limiter.allow(_client_key(request), time.monotonic()):
            raise HTTPException(
                status_code=429,
                detail="Upload rate limit exceeded",
                headers={"Retry-After": "60"},
            )
        source, size, georef = _validate_image(image)
        if not modal_client.MODAL_SEG_URL or not os.environ.get("MODAL_SEG_KEY"):
            raise HTTPException(status_code=503, detail="Image analysis is not configured")
        job_queue.cleanup()
        if job_queue.pending_count() >= 8:
            usage.record("rejected_queue")
            raise HTTPException(
                status_code=503,
                detail="Image analysis queue is full. Try again later.",
                headers={"Retry-After": "60"},
            )
        if job_queue.over_budget():
            usage.record("rejected_disk")
            log.warning("upload_jobs disk budget spent bytes=%d", job_queue.disk_usage())
            raise HTTPException(
                status_code=503,
                detail="Image analysis storage is full. Try again later.",
                headers={"Retry-After": "600"},
            )
        try:
            usage.reserve_upload()
        except usage.BudgetExceededError as exc:
            raise HTTPException(
                status_code=503,
                detail="Daily analysis limit reached. Try again tomorrow.",
                headers={"Retry-After": "3600"},
            ) from exc
        usage.record("modal_calls")
        try:
            mask_png, threshold = modal_client.call(source)
            usage.record("modal_ok")
        except modal_client.EndpointBusyError as exc:
            raise HTTPException(
                status_code=503,
                detail="Image analysis is busy. Try again shortly.",
                headers={"Retry-After": "10"},
            ) from exc
        except TimeoutError as exc:
            usage.record("modal_failed")
            raise HTTPException(
                status_code=504, detail=FAILURE_MESSAGES["analysis_timeout"]
            ) from exc
        except urllib.error.URLError as exc:
            usage.record("modal_failed")
            raise HTTPException(
                status_code=503,
                detail="Image analysis is temporarily unavailable",
            ) from exc
        except Exception as exc:  # noqa: BLE001 - upstream details stay server-side
            usage.record("modal_failed")
            log.exception("Modal segmentation failed")
            raise HTTPException(status_code=502, detail="Image analysis failed") from exc

        mask = _decode_mask(mask_png, size)
        if threshold is not None:
            try:
                threshold = float(threshold)
            except (TypeError, ValueError) as exc:
                raise HTTPException(
                    status_code=502,
                    detail="Segmentation service returned invalid metadata",
                ) from exc
            if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
                raise HTTPException(
                    status_code=502,
                    detail="Segmentation service returned invalid metadata",
                )
        job_id = job_queue.submit(
            mask,
            resolution_m=resolution_m,
            georef=georef.as_json() if georef else None,
        )
        position = job_queue.position(job_id)
        base = f"/api/v1/analyses/{job_id}"
        payload = {
            "id": job_id,
            "job_id": job_id,
            "status": "queued",
            "position": position,
            "status_url": base,
            "result_url": f"{base}/result",
            "threshold": threshold,
            "georeferenced": georef is not None,
        }
        return JSONResponse(
            payload,
            status_code=202,
            headers={"Location": base, "Retry-After": "2"},
        )

    @app.get("/api/v1/analyses/{job_id}")
    def get_analysis(job_id: str) -> dict:
        return _status_payload(job_id, _read_job(job_id))

    @app.get("/api/v1/analyses/{job_id}/result")
    def get_analysis_result(job_id: str) -> dict:
        return analysis_payload(_finished_result(job_id), job_id)

    @app.post("/api/v1/analyses/{job_id}/simulations")
    def run_analysis_simulation(
        job_id: str, request: Request, body: AnalysisSimulationRequest
    ) -> dict:
        if not simulation_limiter.allow(_client_key(request), time.monotonic()):
            raise HTTPException(
                status_code=429,
                detail="Simulation rate limit exceeded",
                headers={"Retry-After": "60"},
            )
        try:
            return simulate_analysis(_finished_result(job_id), body.removed_node_ids)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/v1/analyses/{job_id}/atlas")
    def get_analysis_atlas(job_id: str) -> dict:
        model = release["model"]
        try:
            return analysis_atlas(
                _finished_result(job_id),
                job_id,
                {
                    "release": model.get("release"),
                    "checkpoint": None,
                    "sha256": model.get("sha256"),
                },
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=404, detail="This analysis has no map position"
            ) from exc

    @app.get("/api/v1/analyses/{job_id}/graph")
    def get_analysis_graph(job_id: str) -> Response:
        payload = analysis_graph_geojson(_finished_result(job_id))
        return Response(
            json.dumps(payload, separators=(",", ":")),
            media_type="application/geo+json",
            headers={"Content-Disposition": f'attachment; filename="analysis-{job_id}.geojson"'},
        )

    if serve_static:
        # The map's module worker is .mjs, which some platform registries don't know.
        mimetypes.add_type("text/javascript", ".mjs")
        app.mount("/", StaticFiles(directory=static_dir, html=True), name="web")
    return app


app = create_app()
