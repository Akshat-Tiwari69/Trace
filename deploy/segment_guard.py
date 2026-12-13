"""Request checks for the Modal segmentation endpoint, free of Modal and torch.

The endpoint is reachable by anyone who learns its URL, with the shared key as
the only guard, so every check that can run before the GPU does runs here, in
order: auth (constant-time, before the body is read), body size, JSON shape,
base64, decoded size, and finally image decoding with a PNG/JPEG allow-list.
Kept in its own module so it can be unit-tested without a GPU (#183).
"""

from __future__ import annotations

import base64
import binascii
import hmac
import io
import json

# Payload guardrails. The app enforces the same original-byte limit; derive the
# base64 ceiling so transport expansion cannot disagree.
MAX_SOURCE_BYTES = 11 * 1024 * 1024
MAX_B64_LEN = 4 * ((MAX_SOURCE_BYTES + 2) // 3)
MAX_REQUEST_BYTES = MAX_B64_LEN + 1024
MAX_IMAGE_PIXELS = 4096 * 4096  # PIL decompression-bomb ceiling
ALLOWED_FORMATS = ("PNG", "JPEG")


class GuardError(Exception):
    """A refused request: ``status`` and a generic, safe ``detail``."""

    def __init__(self, status: int, detail: str) -> None:
        super().__init__(detail)
        self.status = status
        self.detail = detail


def check_key(provided: str | None, expected: str | None) -> None:
    if not expected:
        raise GuardError(503, "endpoint auth is not configured")
    if not hmac.compare_digest((provided or "").encode(), expected.encode()):
        raise GuardError(401, "unauthorized")


def check_body_size(current: int, chunk: int) -> None:
    if current + chunk > MAX_REQUEST_BYTES:
        raise GuardError(413, "request too large")


def parse_image_bytes(body: bytes) -> bytes:
    """JSON body -> raw image bytes, validating shape, base64 and size."""
    try:
        item = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise GuardError(400, "invalid JSON") from exc
    if not isinstance(item, dict):
        raise GuardError(400, "invalid JSON object")
    img_b64 = item.get("image_b64")
    if not img_b64 or not isinstance(img_b64, str):
        raise GuardError(400, "missing image_b64")
    if len(img_b64) > MAX_B64_LEN:
        raise GuardError(413, "image too large")
    try:
        image_bytes = base64.b64decode(img_b64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise GuardError(400, "invalid image") from exc
    if len(image_bytes) > MAX_SOURCE_BYTES:
        raise GuardError(413, "image too large")
    return image_bytes


def decode_rgb(image_bytes: bytes):
    """Fully decode a PNG or JPEG to an RGB PIL image; anything else is refused.

    TIFF, PSD, BMP, GIF, PDF and other formats Pillow can parse never reach a
    decoder here, which shrinks the attack surface to the two formats the app
    forwards."""
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
    try:
        img = Image.open(io.BytesIO(image_bytes), formats=ALLOWED_FORMATS)
        img.load()  # force full decode here so bombs/corruption fail here
        return img.convert("RGB")
    except Exception as exc:  # noqa: BLE001 - UnidentifiedImageError, bombs, truncation…
        raise GuardError(400, "invalid image") from exc
