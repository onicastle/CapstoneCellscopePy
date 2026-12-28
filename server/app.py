"""FastAPI server: serves the browser app and a Python reference API."""
from __future__ import annotations

import base64
import json
import logging
import os
import sys
import time

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.base import BaseHTTPMiddleware

from cellscope import reference

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
STATIC = os.path.join(ROOT, "static")

logging.basicConfig(level=os.environ.get("CELLSCOPE_LOG_LEVEL", "INFO").upper(),
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("cellscope.server")
client_log = logging.getLogger("cellscope.browser")

app = FastAPI(title="CellScope Py")


class NoCache(BaseHTTPMiddleware):
    """Static files must never be served stale (the browser app is developed against this server)."""

    async def dispatch(self, request, call_next):
        resp = await call_next(request)
        resp.headers["Cache-Control"] = "no-store"
        return resp


app.add_middleware(NoCache)


@app.post("/api/log")
async def browser_log(request: Request):
    """Receives structured log lines from the browser (static/js/log.js)."""
    try:
        e = json.loads(await request.body())
        level = getattr(logging, str(e.get("level", "info")).upper(), logging.INFO)
        client_log.log(level, "%s %s", e.get("msg"), json.dumps(e.get("data"), default=str)[:2000])
    except Exception:
        log.exception("bad /api/log payload")
    return {"ok": True}


def _build_id() -> str:
    """Changes whenever any static file changes; stamped into index.html to bust browser caches."""
    latest = 0.0
    for d, _, names in os.walk(STATIC):
        for n in names:
            latest = max(latest, os.path.getmtime(os.path.join(d, n)))
    return str(int(latest))


@app.on_event("startup")
def _startup():
    wasm = os.path.join(STATIC, "cellscope.wasm")
    log.info("CellScope server starting: build=%s opencv=%s wasm=%s pid=%d file=%s python=%s", _build_id(), cv2.__version__,
             f"{os.path.getsize(wasm)}B" if os.path.exists(wasm) else "MISSING", os.getpid(), os.path.abspath(__file__), sys.executable)


    if not cv2.__version__.startswith("4.12"):
        log.warning("OpenCV %s is not 4.12.x (the version pinned by the original app); grayscale may differ by 1 "
                    "level. Run with the project venv: .venv/bin/python run.py (python=%s)", cv2.__version__, sys.executable)


@app.get("/")
def index():
    with open(os.path.join(STATIC, "index.html"), encoding="utf-8") as f:
        html = f.read().replace("{{BUILD}}", _build_id())
    return HTMLResponse(html)


@app.get("/api/health")
def health():
    return {"status": "ok", "build": _build_id(), "raw_reference": True, "opencv": cv2.__version__,
            "wasm": os.path.exists(os.path.join(STATIC, "cellscope.wasm"))}


def decode(data: bytes) -> np.ndarray:
    # IMREAD_COLOR applies EXIF orientation; mirrors the app's UprightImage.
    bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise HTTPException(400, "Unable to decode the selected image.")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGBA)


def raw_rgba(data: bytes, size) -> np.ndarray:
    w, h = size
    if len(data) != w * h * 4:
        raise HTTPException(400, "Raw RGBA buffer does not match the declared size.")
    return np.frombuffer(data, np.uint8).reshape(h, w, 4).copy()


@app.post("/api/reference/{op}")
async def reference_op(op: str, files: list[UploadFile] = File(...), params: str = Form("{}")):
    """params may contain "raw": [[w, h], ...] to send the exact RGBA pixels the browser processed.

    The raw form avoids decoder differences (ICC/colour management, premultiplied alpha) between the
    browser and OpenCV, so any remaining difference is a real processing difference.
    """
    t0 = time.perf_counter()
    try:
        p = json.loads(params)
        raw = p.get("raw")
        blobs = [await f.read() for f in files]
        log.info("reference %s: %d file(s), bytes=%s, raw=%s, params=%s", op, len(blobs),
                 [len(b) for b in blobs], raw, {k: v for k, v in p.items() if k != "raw"})
        images = ([raw_rgba(b, s) for b, s in zip(blobs, raw)] if raw else [decode(b) for b in blobs])
        log.debug("reference %s: image shapes=%s", op, [i.shape for i in images])
        kwargs = {k: v for k, v in p.items() if op == "thresholding" and k in ("type", "threshold")}
        out = reference.process(op, images, **kwargs)
    except HTTPException as e:
        log.warning("reference %s rejected: %s (%s)", op, e.status_code, e.detail)
        raise
    except ValueError as e:
        log.warning("reference %s: invalid request: %s", op, e, exc_info=True)
        raise HTTPException(400, str(e))
    except Exception:
        log.exception("reference %s failed", op)
        raise
    log.info("reference %s ok: out=%s min=%d max=%d mean=%.2f in %.1f ms", op, out.shape, out.min(), out.max(),
             out.mean(), (time.perf_counter() - t0) * 1000)
    channels = 1 if out.ndim == 2 else out.shape[2]
    return {"w": out.shape[1], "h": out.shape[0], "channels": channels,
            "data": base64.b64encode(np.ascontiguousarray(out).tobytes()).decode()}


app.mount("/static", StaticFiles(directory=STATIC), name="static")  # serves .wasm as application/wasm
