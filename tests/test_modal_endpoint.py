"""The Modal endpoint's request guard and the app's Modal client (#183).

The guard is the pure logic of deploy/modal_app.py, tested without Modal or a
GPU; the client is tested against a real local HTTP server standing in for
Modal."""
from __future__ import annotations

import base64
import http.server
import io
import json
import sys
import threading
import urllib.error
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).parents[1] / "deploy"))
import segment_guard as guard  # noqa: E402

from src.app import modal_client  # noqa: E402


def _image(fmt: str, size=(32, 32)) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", size, "gray").save(out, format=fmt)
    return out.getvalue()


def _body(image: bytes) -> bytes:
    return json.dumps({"image_b64": base64.b64encode(image).decode()}).encode()


def test_key_is_checked_first_and_in_constant_time():
    guard.check_key("secret", "secret")
    with pytest.raises(guard.GuardError) as wrong:
        guard.check_key("nope", "secret")
    with pytest.raises(guard.GuardError) as missing:
        guard.check_key(None, "secret")
    with pytest.raises(guard.GuardError) as unconfigured:
        guard.check_key("secret", "")
    assert (wrong.value.status, missing.value.status, unconfigured.value.status) == (401, 401, 503)


def test_body_size_is_bounded_while_streaming():
    guard.check_body_size(0, guard.MAX_REQUEST_BYTES)
    with pytest.raises(guard.GuardError) as exc:
        guard.check_body_size(guard.MAX_REQUEST_BYTES, 1)
    assert exc.value.status == 413


@pytest.mark.parametrize(
    ("body", "status"),
    [
        (b"not json", 400),
        (b"[1, 2]", 400),
        (b'{"image_b64": ""}', 400),
        (b'{"image_b64": 5}', 400),
        (b'{"image_b64": "@@@not-base64"}', 400),
        (json.dumps({"image_b64": "A" * (guard.MAX_B64_LEN + 4)}).encode(), 413),
    ],
)
def test_malformed_bodies_are_refused(body: bytes, status: int):
    with pytest.raises(guard.GuardError) as exc:
        guard.parse_image_bytes(body)
    assert exc.value.status == status
    assert "Traceback" not in exc.value.detail


def test_png_and_jpeg_decode_to_rgb():
    for fmt in ("PNG", "JPEG"):
        image = guard.decode_rgb(guard.parse_image_bytes(_body(_image(fmt))))
        assert image.mode == "RGB" and image.size == (32, 32)


@pytest.mark.parametrize("fmt", ["TIFF", "BMP", "GIF", "PDF"])
def test_other_formats_never_reach_a_decoder(fmt: str):
    with pytest.raises(guard.GuardError) as exc:
        guard.decode_rgb(_image(fmt))
    assert (exc.value.status, exc.value.detail) == (400, "invalid image")


def test_decompression_bombs_are_refused():
    out = io.BytesIO()
    Image.new("L", (9000, 9000)).save(out, format="PNG")
    with pytest.raises(guard.GuardError):
        guard.decode_rgb(out.getvalue())


# --- modal_client against a local stand-in server ------------------------------

class _Server:
    def __init__(self, responses: list[tuple[int, bytes]]):
        self.responses = responses
        self.requests: list[dict] = []
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802 - http.server API
                length = int(self.headers["Content-Length"])
                outer.requests.append({"key": self.headers.get("X-API-Key"),
                                       "body": json.loads(self.rfile.read(length))})
                status, payload = outer.responses.pop(0)
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args):
                pass

        self.httpd = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.httpd.server_port}/segment"

    def close(self):
        self.httpd.shutdown()


@pytest.fixture
def fake_modal(monkeypatch):
    servers = []

    def start(responses):
        server = _Server(responses)
        servers.append(server)
        monkeypatch.setattr(modal_client, "MODAL_SEG_URL", server.url)
        monkeypatch.setenv("MODAL_SEG_KEY", "test-key")
        # The client insists on HTTPS; the local stand-in speaks plain HTTP.
        monkeypatch.setattr(modal_client, "_ALLOWED_SCHEMES", {"https", "http"})
        monkeypatch.setattr(modal_client.time, "sleep", lambda _s: None)
        return server

    yield start
    for server in servers:
        server.close()


def _ok(threshold=0.55) -> tuple[int, bytes]:
    mask = base64.b64encode(_image("PNG")).decode()
    return 200, json.dumps({"mask_png_b64": mask, "threshold": threshold}).encode()


def test_client_sends_the_key_and_returns_the_mask(fake_modal):
    server = fake_modal([_ok()])
    mask, threshold = modal_client.call(b"image-bytes")
    assert mask.startswith(b"\x89PNG") and threshold == 0.55
    assert server.requests[0]["key"] == "test-key"
    assert base64.b64decode(server.requests[0]["body"]["image_b64"]) == b"image-bytes"
    assert modal_client.last_threshold() == 0.55


def test_client_retries_transient_gateway_errors(fake_modal):
    server = fake_modal([(503, b"{}"), (502, b"{}"), _ok()])
    modal_client.call(b"x")
    assert len(server.requests) == 3


def test_client_does_not_retry_a_timeout_or_client_error(fake_modal):
    server = fake_modal([(504, b"{}")])
    with pytest.raises(urllib.error.HTTPError):
        modal_client.call(b"x")
    assert len(server.requests) == 1  # a slow image must not hold the GPU 3x
    server = fake_modal([(400, b'{"detail": "invalid image"}')])
    with pytest.raises(urllib.error.HTTPError):
        modal_client.call(b"x")
    assert len(server.requests) == 1


def test_client_does_not_retry_socket_timeouts(monkeypatch):
    calls = []

    def slow(_body):
        calls.append(1)
        raise urllib.error.URLError(TimeoutError("timed out"))

    monkeypatch.setattr(modal_client, "post_once", slow)
    with pytest.raises(urllib.error.URLError):
        modal_client.call(b"x")
    assert calls == [1]


@pytest.mark.parametrize(
    "payload",
    [b"not json", b"[]", b'{"error": "boom"}', b'{"mask_png_b64": "@@"}', b'{"mask_png_b64": ""}'],
)
def test_client_rejects_bad_endpoint_responses(fake_modal, payload):
    fake_modal([(200, payload)])
    with pytest.raises(RuntimeError):
        modal_client.call(b"x")


def test_client_refuses_non_https_endpoints(monkeypatch):
    monkeypatch.setattr(modal_client, "MODAL_SEG_URL", "http://modal.invalid/segment")
    monkeypatch.setenv("MODAL_SEG_KEY", "k")
    with pytest.raises(RuntimeError, match="HTTPS"):
        modal_client.post_once(b"{}")


def test_client_is_busy_when_all_gpu_slots_are_taken(monkeypatch):
    monkeypatch.setattr(modal_client, "_semaphore", threading.BoundedSemaphore(1))
    modal_client._semaphore.acquire()
    with pytest.raises(modal_client.EndpointBusyError):
        modal_client.call(b"x")
