"""Browser parity tests: WebGPU/WASM pipeline vs the Python (OpenCV) reference.

Runs headless Chrome via Playwright against a live server. The WASM-only backend is
always tested; the WebGPU backend is tested when the browser exposes an adapter.
"""
import os
import socket
import threading
import time

import numpy as np
import pytest
import uvicorn

from cellscope import reference as ref

playwright = pytest.importorskip("playwright.sync_api")

WASM = os.path.join(os.path.dirname(__file__), "..", "static", "cellscope.wasm")
pytestmark = pytest.mark.skipif(not os.path.exists(WASM), reason="static/cellscope.wasm not built (make wasm)")


@pytest.fixture(scope="module")
def page():
    from server.app import app
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    server = uvicorn.Server(uvicorn.Config(app, port=port, log_level="warning"))
    t = threading.Thread(target=server.run, daemon=True); t.start()
    while not server.started:
        time.sleep(0.05)
    with playwright.sync_playwright() as pw:
        try:
            browser = pw.chromium.launch(channel="chrome", headless=True,
                                         args=["--enable-unsafe-webgpu", "--enable-features=Vulkan,WebGPU"])
        except Exception:
            browser = pw.chromium.launch(headless=True, args=["--enable-unsafe-webgpu"])
        pg = browser.new_page()
        pg.goto(f"http://127.0.0.1:{port}/")
        pg.wait_for_function("window.cellscope !== undefined")
        yield pg
        browser.close()
    server.should_exit = True


def rgba(seed, w, h):
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 256, (h, w, 4), dtype=np.uint8)
    base[..., 3] = rng.choice([255, 255, 200, 17], (h, w))
    return base


def to_js(a):
    return {"w": a.shape[1], "h": a.shape[0], "data": a.flatten().tolist()}


def run(page, backend, op, imgs, params=None):
    r = page.evaluate("([op, imgs, params, backend]) => window.cellscope.run(op, imgs, params, backend)",
                      [op, [to_js(i) for i in imgs], params or {}, backend])
    shape = (r["h"], r["w"]) if r["channels"] == 1 else (r["h"], r["w"], r["channels"])
    return np.array(r["data"], np.uint8).reshape(shape), r["backend"]


CASES = [
    # (op, nimages, params, tolerance)
    ("gray", 1, {}, 0),
    ("darkfield", 1, {}, 0),
    ("brightfield", 2, {}, 0),
    ("dpc", 2, {}, 1),
    ("thresholding", 1, {"type": 0}, 0),
    ("thresholding", 1, {"type": 1}, 0),
    ("thresholding", 1, {"type": 2, "threshold": 100}, 0),
    ("thresholding", 1, {"type": 3, "threshold": 100}, 0),
    ("thresholding", 1, {"type": 4}, 0),
    ("convolution", 1, {}, 0),
    ("fourier", 1, {}, 2),
]
SIZES = [(37, 23), (64, 48), (101, 77)]


@pytest.mark.parametrize("backend", ["wasm", "auto"])
@pytest.mark.parametrize("op,tol", [("brightfield", 0), ("dpc", 1)])
@pytest.mark.parametrize("sa,sb", [((120, 40), (33, 90)), ((51, 200), (200, 51)), ((1170, 60), (64, 64))])
def test_unequal_pair_parity(page, backend, op, tol, sa, sb):
    """Regression: unequal-sized pairs are center-cropped to the common square identically."""
    imgs = [rgba(7, *sa), rgba(8, *sb)]
    got, used = run(page, backend, op, imgs)
    if backend == "auto" and "WebGPU" not in used:
        pytest.skip("WebGPU adapter not available in this browser")
    want = ref.process(op, imgs)
    assert got.shape == want.shape
    assert np.abs(got.astype(int) - want.astype(int)).max() <= tol


@pytest.mark.parametrize("backend", ["wasm", "auto"])
@pytest.mark.parametrize("op,n,params,tol", CASES)
@pytest.mark.parametrize("w,h", SIZES)
def test_parity(page, backend, op, n, params, tol, w, h):
    imgs = [rgba(i + w, w + 3 * i, h + 2 * i) for i in range(n)]
    got, used = run(page, backend, op, imgs, params)
    want = ref.process(op, imgs, **params)
    if backend == "auto" and "WebGPU" not in used:
        pytest.skip("WebGPU adapter not available in this browser")
    assert got.shape == want.shape
    assert np.abs(got.astype(int) - want.astype(int)).max() <= tol


@pytest.mark.parametrize("backend", ["wasm", "auto"])
def test_output_not_black_and_no_gpu_errors(page, backend):
    """Regression: unused WebGPU bindings aliased one buffer (validation error -> all-zero output)."""
    errors = []
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    imgs = [rgba(21, 64, 48), rgba(22, 50, 70)]
    got, used = run(page, backend, "brightfield", imgs)
    page.wait_for_timeout(200)
    assert got.max() > 0
    assert not [e for e in errors if "WebGPU" in e], errors


@pytest.mark.parametrize("op", ["brightfield", "thresholding"])
def test_large_image_exceeds_dispatch_limit(page, op):
    """Regression: >65535*64 pixels needs a 2-D dispatch (Safari log: x(68907) > dimensionMax(65535))."""
    r = page.evaluate("""async ([op]) => {
      const w = 2100, h = 2100;
      const mk = (v) => { const d = new Uint8Array(w * h * 4); for (let i = 0; i < d.length; i += 4) { d[i] = d[i+1] = d[i+2] = v + (i / 4 % 7); d[i+3] = 255; } return { w, h, data: d }; };
      const out = await window.cellscope.run(op, [mk(40), mk(50)].slice(0, op === "brightfield" ? 2 : 1), { type: 0, threshold: 42 }, "auto");
      let min = 255, max = 0, last = out.data[out.data.length - 1];
      for (let i = 0; i < out.data.length; i += 997) { min = Math.min(min, out.data[i]); max = Math.max(max, out.data[i]); }
      return { backend: out.backend, min, max, last, n: out.data.length };
    }""", [op])
    assert r["n"] == 2100 * 2100
    assert r["max"] > 0 and r["last"] > 0, r


def test_repeated_process_without_reload(page, tmp_path):
    """Regression: Process must keep working after many runs, across modes/backends, with no reload."""
    from PIL import Image
    paths = []
    for i, (w, h) in enumerate([(90, 60), (70, 80)]):
        p = tmp_path / f"in{i}.png"
        Image.fromarray(rgba(30 + i, w, h)).save(p)
        paths.append(str(p))
    page.set_input_files("#fileA", paths[0])
    page.set_input_files("#fileB", paths[1])
    errors = []
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    seq = [("brightfield", "auto"), ("fourier", "wasm"), ("dpc", "auto"), ("thresholding", "wasm"),
           ("convolution", "auto"), ("brightfield", "wasm"), ("fourier", "auto"), ("dpc", "wasm")]
    for mode, backend in seq:
        page.select_option("#mode", mode)
        page.select_option("#backendSel", backend)
        page.evaluate("document.getElementById('status').textContent = ''")
        page.click("#process")
        page.wait_for_function("document.getElementById('status').textContent !== ''", timeout=20000)
        status = page.inner_text("#status")
        assert "Processing complete" in status, (mode, backend, status)
    assert not [e for e in errors if "decode" in e.lower()], errors
