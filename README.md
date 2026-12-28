# CapstoneCellscopePy

Browser-based Python port of the image-processing half of the CapstoneCellscope iOS app.
Processing runs in the browser on **WebGPU** (WGSL compute shaders) and **WebAssembly** (C kernels),
with automatic fallback to WASM-only when WebGPU is unavailable. Python serves the app and provides the
NumPy/OpenCV **reference** implementation used by the tests. Bluetooth/Arduino/camera code is not ported.

## Setup

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python wasm/build.py      # compiles wasm/cellscope.c -> static/cellscope.wasm
```
The build needs a clang with the `wasm32` target (e.g. `brew install llvm`, or set `CLANG=/path/to/clang`).
No `wasm-ld` is required: `wasm/build.py` turns clang's relocatable object into a standalone module.

## Run

```bash
.venv/bin/python run.py --port 8000     # open http://127.0.0.1:8000 in Chrome/Edge (WebGPU)
```
Tick "Compare with Python reference" in the UI to diff the browser result against `/api/reference/{op}`.

## Tests

```bash
.venv/bin/python -m pytest
```
- `test_reference.py`: the original `OpenCVWrapperSmokeTests.mm` cases against the reference.
- `test_server.py`: health, index, wasm MIME, reference endpoint.
- `test_parity.py`: headless Chrome (Playwright) runs the WASM-only and WebGPU paths on random RGBA images
  (non-square, odd sizes, varied alpha) and compares with the reference. Needs `static/cellscope.wasm`;
  WebGPU cases are skipped when the browser exposes no adapter. Tolerance: 0 for integer ops, 1 for DPC
  (float rounding), 2 for Fourier (float32 DFT + log + normalize).

## Mapping from the Swift/Obj-C++ code

| Original (`OpenCVWrapper.mm` / `ImageProcessing.swift`) | Reference (`cellscope/reference.py`) | Browser: WebGPU | Browser: WASM (`wasm/cellscope.c`) |
|---|---|---|---|
| `RGBA()` / `UprightImage()` | `to_rgba` (server uses EXIF-aware decode) | `createImageBitmap(..., "from-image")` in `app.js` | n/a |
| `Gray()` / `toGray` (RGBA2GRAY) | `gray` | `gray_crop` | `gray_crop` (fixed-point 9798/19235/3735 >> 15) |
| `AlignedPair()` center square crop | `aligned_pair` | `gray_crop` with crop rect (host computes `w/2 - side/2`) | `gray_crop` |
| `brightfieldProcessing` (`cv::add`) | `brightfield` | `pair` kind 0 | `add_sat` |
| `differentialPhaseContrastProcessing` | `dpc` | `pair` kind 1 | `dpc` |
| darkfield (identity) | `darkfield` | n/a | n/a |
| `thresholdingProcessing`, five `ThresholdType`s | `thresholding` | `threshold` | `threshold_apply` |
| Otsu (`THRESH_OTSU`, automatic) | `otsu_threshold` (cv2) | n/a (histogram reduction runs in WASM) | `otsu_threshold` |
| `convolutionProcessing` (sharpen, REFLECT_101, alpha kept) | `convolution` | `sharpen` | `sharpen_rgba` |
| `fourierProcessing`: pad to `getOptimalDFTSize`, DFT | `fourier` | n/a | `fft2d_gray` (radix-2 + Bluestein, double precision) |
| magnitude, +1, log, even crop, quadrant swap | `fourier` | `logmag_shift` | `logmag_shift` (fallback) |
| `cv::normalize` MINMAX to 8U | `fourier` | n/a | `normalize_minmax_u8` |

Division of labour: per-pixel and 3x3 stencil steps go to WebGPU; reductions (Otsu histogram, min/max) and
the irregular-size DFT go to WASM.

## Status

The WASM module and browser parity tests had not been executed when this was written (the build step was
blocked in the authoring environment); run the setup commands above, then `python -m pytest`.

## Logging and debugging

- Server: `python run.py --log-level debug` (or `CELLSCOPE_LOG_LEVEL`). Logs the startup build id, each reference request (op, params, shapes, timing, errors with tracebacks) and every browser log line (`/api/log`).
- Browser: console plus the "Debug log" panel on the page (backend, image sizes, per-stage timings and min/max/mean/sample pixels, compare diff stats). The header badge shows the running build id; it must match the server's startup line.
- Static files are served `Cache-Control: no-store` and index.html stamps a build id into script URLs, so a restart plus reload always runs current code. At start the WebGPU path self-tests against WASM and falls back to WASM if it misbehaves.
