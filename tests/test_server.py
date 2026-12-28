from fastapi.testclient import TestClient
import numpy as np
import cv2

from server.app import app

client = TestClient(app)


def png(arr):
    return cv2.imencode(".png", arr)[1].tobytes()


def test_health_and_index():
    assert client.get("/api/health").json()["status"] == "ok"
    assert "CellScope" in client.get("/").text


import os
import pytest


@pytest.mark.skipif(not os.path.exists("static/cellscope.wasm"), reason="wasm not built (python wasm/build.py)")
def test_wasm_mime():
    r = client.get("/static/cellscope.wasm")
    assert r.status_code == 200 and r.headers["content-type"] == "application/wasm"


def test_reference_endpoint_threshold():
    g = np.array([[0, 64, 128, 255]], np.uint8)
    r = client.post("/api/reference/thresholding", files=[("files", ("a.png", png(g), "image/png"))],
                    data={"params": '{"type": 0, "threshold": 127}'})
    assert r.status_code == 200
    body = r.json()
    import base64
    assert list(base64.b64decode(body["data"])) == [0, 0, 255, 255]


def test_reference_bad_op():
    g = np.zeros((2, 2), np.uint8)
    r = client.post("/api/reference/nope", files=[("files", ("a.png", png(g), "image/png"))])
    assert r.status_code == 400


def test_reference_raw_rgba_matches_direct_call():
    """Raw RGBA upload (used by the in-app compare) bypasses decoders entirely."""
    import base64
    from cellscope import reference
    rng = np.random.default_rng(5)
    a = rng.integers(0, 256, (30, 50, 4), dtype=np.uint8)
    b = rng.integers(0, 256, (40, 20, 4), dtype=np.uint8)
    r = client.post("/api/reference/brightfield",
                    files=[("files", ("a", a.tobytes())), ("files", ("b", b.tobytes()))],
                    data={"params": '{"raw": [[50, 30], [20, 40]]}'})
    assert r.status_code == 200
    body = r.json()
    want = reference.brightfield(a, b)
    got = np.frombuffer(base64.b64decode(body["data"]), np.uint8).reshape(body["h"], body["w"])
    assert (got == want).all()


def test_raw_size_mismatch_is_400_and_logged(caplog):
    r = client.post("/api/reference/brightfield", files=[("files", ("a", b"\0" * 10))],
                    data={"params": '{"raw": [[50, 30]]}'})
    assert r.status_code == 400


def test_browser_log_endpoint(caplog):
    import logging
    with caplog.at_level(logging.INFO, logger="cellscope.browser"):
        r = client.post("/api/log", content='{"level":"warn","msg":"hello","data":{"a":1}}')
    assert r.status_code == 200
    assert "hello" in caplog.text


def test_static_not_cached():
    assert client.get("/static/js/app.js").headers["cache-control"] == "no-store"


def test_index_is_build_stamped():
    html = client.get("/").text
    b = client.get("/api/health").json()["build"]
    assert "{{BUILD}}" not in html and f'window.__BUILD__ = "{b}"' in html and f"app.js?v={b}" in html
    assert client.get("/api/health").json()["build"] in html
