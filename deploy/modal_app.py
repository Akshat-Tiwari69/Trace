"""Serverless-GPU road-segmentation endpoint (Modal) for the Route Resilience app.

Runs the deployed SegFormer MiT-B5 + SCSE checkpoint (`road_v4.pt`, release
a4-roadseg-v4) on a T4 that scales to zero. The dashboard POSTs a base64 image
with the shared key in an HTTP header and gets back a base64 binary road-mask
PNG. Only `model.py` is
vendored (torch/smp/numpy only), so none of the repo's heavy geo `__init__` chain
is pulled in. The auth key lives in a Modal Secret (`roadseg-key`, env
`ROADSEG_KEY`) — never in the repo.

Deploy (from repo root, Modal authed):  modal deploy deploy/modal_app.py
"""
from __future__ import annotations

import modal
from fastapi import Request

MODEL_URL = (
    "https://github.com/Akshat-Tiwari69/Trace/releases/download/"
    "a4-roadseg-v4/road_v4.pt"
)
# SHA-256 of the release asset above (== local models/road_v4.pt). The image
# build fails closed on mismatch so a tampered/corrupted download can never be
# baked in. Recompute (Get-FileHash / sha256sum) when a new release is deployed.
# Rollback target: a4-roadseg-v3.3/road_v3_3.pt,
# sha256 944ae64e0156046db643f9805688eeb9563bce579e9c06f0156ae6a55cb8bc12.
MODEL_SHA256 = "5daf088a4fd0a57041db84e1513df173a16088bf80dd76adc60185cfce0b05f3"
MODEL_PATH = "/model/road_v4.pt"

# Payload guardrails, auth and the PNG/JPEG allow-list live in segment_guard.py
# (unit-tested without Modal or a GPU).


def _bake_checkpoint() -> None:
    import hashlib
    import os
    import urllib.error
    import urllib.request

    os.makedirs("/model", exist_ok=True)
    for attempt in (1, 2):  # one retry on transient network failure
        try:
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
            break
        except urllib.error.URLError:
            if attempt == 2:
                raise

    sha = hashlib.sha256()
    with open(MODEL_PATH, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            sha.update(chunk)
    digest = sha.hexdigest()
    if digest != MODEL_SHA256:
        raise RuntimeError(
            f"checkpoint checksum mismatch: expected {MODEL_SHA256}, got {digest}. "
            "Refusing to bake an unverified model into the image. If this is a new "
            "release, update MODEL_SHA256 from the local release checkpoint."
        )


image = (
    modal.Image.debian_slim(python_version="3.11")
    # One pin list shared with CI checks (tests/test_requirements.py keeps the
    # Pillow/numpy/fastapi/torch pins equal to the app and training pins).
    .pip_install_from_requirements("deploy/requirements-modal.txt")
    .add_local_file("src/pipeline/p1_segment/model.py", "/root/model.py", copy=True)
    .add_local_file("deploy/segment_guard.py", "/root/segment_guard.py", copy=True)
    .run_function(_bake_checkpoint)
)

app = modal.App("roadresilience-seg", image=image)


# Cost controls: at most 2 warm T4 containers, kill any request after 120 s,
# scale to zero 120 s after the last request. (Kwarg names per the current
# Modal SDK — `max_containers`/`scaledown_window` replaced the older
# `concurrency_limit`/`container_idle_timeout`; verify on redeploy if the
# pinned modal version predates the rename.)
@app.cls(
    gpu="T4",
    secrets=[modal.Secret.from_name("roadseg-key")],
    max_containers=2,
    timeout=120,
    scaledown_window=120,
)
class Segmenter:
    @modal.enter()
    def load(self) -> None:
        import sys

        sys.path.insert(0, "/root")
        import model as M  # vendored standalone module
        import segment_guard

        # Safe (weights_only) load; the release checkpoints need no pickle.
        net, meta = M.load_checkpoint(MODEL_PATH, map_location="cuda")
        self.M = M
        self.guard = segment_guard
        self.net = net.to("cuda").eval()
        self.threshold = float(meta.get("threshold", 0.5))
        self.tile = int(meta.get("image_size", 512))

    def _infer_png(self, image_bytes: bytes) -> bytes:
        import io

        import numpy as np
        from PIL import Image

        img = self.guard.decode_rgb(image_bytes)  # PNG/JPEG only; GuardError(400)
        arr = np.asarray(img)  # HxWx3 uint8
        prob = self.M.predict_large_prob(
            self.net, arr, tile_size=self.tile, device="cuda"
        )
        mask = ((prob >= self.threshold).astype("uint8")) * 255
        out = io.BytesIO()
        Image.fromarray(mask, mode="L").save(out, format="PNG")
        return out.getvalue()

    # docs=False: no interactive docs or OpenAPI schema on the public URL.
    @modal.fastapi_endpoint(method="POST", docs=False)
    async def segment(self, request: Request):
        """POST {"image_b64"} with X-API-Key -> mask response.

        Real HTTP errors: 401 bad key, 400 missing/invalid image (or not
        PNG/JPEG), 413 oversized. Messages are generic on purpose.
        """
        import base64
        import os

        from fastapi import HTTPException

        guard = self.guard
        try:
            # Auth FIRST (constant-time), before any decode/parse work on the body.
            guard.check_key(request.headers.get("x-api-key"), os.environ.get("ROADSEG_KEY"))
            body = bytearray()
            async for chunk in request.stream():
                guard.check_body_size(len(body), len(chunk))
                body.extend(chunk)
            png = self._infer_png(guard.parse_image_bytes(bytes(body)))
        except guard.GuardError as exc:
            raise HTTPException(status_code=exc.status, detail=exc.detail) from None
        return {
            "mask_png_b64": base64.b64encode(png).decode(),
            "threshold": self.threshold,
        }
