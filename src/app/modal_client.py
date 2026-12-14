"""Bounded, retrying client for the authenticated Modal segmentation endpoint."""

from __future__ import annotations

import base64
import json
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request


MODAL_SEG_URL = os.environ.get("MODAL_SEG_URL")
MAX_MODAL_RESPONSE_BYTES = 24 * 1024 * 1024
# The shared key must only travel over TLS (tests add "http" for a local stand-in).
_ALLOWED_SCHEMES = {"https"}
_MAX_INFLIGHT = 2
_semaphore = threading.BoundedSemaphore(_MAX_INFLIGHT)


_last_threshold: float | None = None


def last_threshold() -> float | None:
    """Mask threshold the endpoint reported on its last successful call."""
    return _last_threshold


class EndpointBusyError(RuntimeError):
    """Raised when all in-flight GPU slots are occupied."""


def post_once(body: bytes) -> dict:
    """Send one authenticated request and parse its JSON response."""
    parsed = urllib.parse.urlsplit(MODAL_SEG_URL or "")
    if (
        parsed.scheme not in _ALLOWED_SCHEMES
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
    ):
        raise RuntimeError("MODAL_SEG_URL must be an HTTPS endpoint")
    key = os.environ.get("MODAL_SEG_KEY", "")
    if not key:
        raise RuntimeError("MODAL_SEG_KEY is not configured")
    req = urllib.request.Request(
        MODAL_SEG_URL or "",
        data=body,
        headers={
            "Content-Type": "application/json",
            "X-API-Key": key,
        },
    )
    with urllib.request.urlopen(req, timeout=120) as response:
        status = getattr(response, "status", 200)
        if status != 200:
            raise RuntimeError(f"endpoint returned HTTP {status}")
        raw = response.read(MAX_MODAL_RESPONSE_BYTES + 1)
        if len(raw) > MAX_MODAL_RESPONSE_BYTES:
            raise RuntimeError("endpoint response exceeded the size limit")
    try:
        output = json.loads(raw)
    except json.JSONDecodeError as error:
        raise RuntimeError("endpoint returned a non-JSON response") from error
    if not isinstance(output, dict):
        raise RuntimeError("endpoint returned an invalid JSON response")
    return output


def _is_retryable(error: Exception) -> bool:
    """Retry only transient transport failures, never a timeout (#183).

    A request that timed out (client side, or Modal's own 120 s limit as a 504)
    will usually time out again: retrying it would hold a paid GPU for minutes
    for one deterministic slow image."""
    if isinstance(error, urllib.error.HTTPError):
        return error.code in {500, 502, 503}
    if isinstance(error, urllib.error.URLError):
        return not isinstance(error.reason, TimeoutError)
    return False


def call(image_bytes: bytes, retries: int = 2) -> tuple[bytes, float | None]:
    """Return decoded mask PNG bytes and the deployed threshold."""
    body = json.dumps({"image_b64": base64.b64encode(image_bytes).decode()}).encode()
    if not _semaphore.acquire(blocking=False):
        raise EndpointBusyError(
            "The GPU endpoint is busy with other requests — please retry in a moment."
        )
    try:
        for attempt in range(retries + 1):
            try:
                output = post_once(body)
                break
            except Exception as error:
                if attempt < retries and _is_retryable(error):
                    time.sleep(1.5 * (attempt + 1))
                    continue
                raise
    finally:
        _semaphore.release()

    if "mask_png_b64" not in output:
        raise RuntimeError(output.get("error", "unexpected response from endpoint"))
    try:
        mask_png = base64.b64decode(output["mask_png_b64"], validate=True)
    except ValueError as error:
        raise RuntimeError("endpoint returned an undecodable mask") from error
    if not mask_png:
        raise RuntimeError("endpoint returned an empty mask")
    global _last_threshold
    threshold = output.get("threshold")
    if isinstance(threshold, (int, float)):
        _last_threshold = float(threshold)
    return mask_png, threshold
