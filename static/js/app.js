import { Pipeline } from "./pipeline.js";
import { info, warn, error, stats } from "./log.js";

const $ = (id) => document.getElementById(id);
const PAIR = new Set(["brightfield", "dpc"]);
info("app boot", { build: window.__BUILD__, ua: navigator.userAgent, webgpu: !!navigator.gpu });
let pipeline = null;
let pipelineBackend = null;

async function getPipeline(backend) {
  if (!pipeline || pipelineBackend !== backend) {
    pipeline = await Pipeline.create({ backend });
    pipelineBackend = backend;
    $("backend").textContent = `${pipeline.backend} · build ${window.__BUILD__}`;
  }
  return pipeline;
}

// Decode with EXIF orientation applied (the app's UprightImage), to RGBA bytes. Colour management and
// alpha premultiplication are disabled where the browser supports it so pixels are the file's own values.
// Bytes are read once and the decoded RGBA is cached per File object (a new selection is a new File, so the
// cache invalidates itself); bitmaps are never reused after close.
const decoded = new WeakMap();

function decode(file) {
  if (!decoded.has(file)) {
    const p = decodeUncached(file);
    decoded.set(file, p);
    p.catch(() => decoded.delete(file));
  }
  return decoded.get(file);
}

async function decodeUncached(file) {
  const meta = { name: file.name, type: file.type, bytes: file.size };
  let step = "read";
  try {
    const bytes = await file.arrayBuffer();
    step = "decode";
    let w, h, source, close = () => {};
    try {
      const bmp = await createImageBitmap(new Blob([bytes], { type: file.type }), {
        imageOrientation: "from-image", colorSpaceConversion: "none", premultiplyAlpha: "none",
      }).catch(() => createImageBitmap(new Blob([bytes], { type: file.type }), { imageOrientation: "from-image" }));
      ({ width: w, height: h } = bmp); source = bmp; close = () => bmp.close();
    } catch (e) {
      warn("createImageBitmap failed, falling back to <img>", { ...meta, error: String(e) });
      step = "decode-img";
      const url = URL.createObjectURL(new Blob([bytes], { type: file.type }));
      try {
        const img = new Image();
        img.src = url;
        await img.decode();
        w = img.naturalWidth; h = img.naturalHeight; source = img;
      } finally { URL.revokeObjectURL(url); }
    }
    step = "getImageData";
    const c = new OffscreenCanvas(w, h);
    const ctx = c.getContext("2d", { willReadFrequently: true, colorSpace: "srgb" });
    ctx.drawImage(source, 0, 0);
    close();
    const d = ctx.getImageData(0, 0, w, h);
    info("decoded", { ...meta, w, h });
    return { w: d.width, h: d.height, data: new Uint8Array(d.data.buffer) };
  } catch (e) {
    error("decode failed", { ...meta, step, error: String(e) });
    throw new Error(`Could not decode ${file.name || "image"} (${step}): ${e.message}`);
  }
}

function toImageData(r) {
  const rgba = new Uint8ClampedArray(r.w * r.h * 4);
  for (let i = 0; i < r.w * r.h; i++) {
    if (r.channels === 1) { rgba.set([r.data[i], r.data[i], r.data[i], 255], i * 4); }
    else { rgba.set(r.data.subarray(i * 4, i * 4 + 4), i * 4); }
  }
  return new ImageData(rgba, r.w, r.h);
}

function show(r) {
  const canvas = $("out");
  canvas.width = r.w; canvas.height = r.h;
  canvas.getContext("2d").putImageData(toImageData(r), 0, 0);
  canvas.toBlob((b) => { $("download").href = URL.createObjectURL(b); $("download").hidden = false; });
}

function updateUi() {
  const mode = $("mode").value;
  $("rowB").hidden = !PAIR.has(mode);
  $("thr").hidden = mode !== "thresholding";
  $("thrValue").disabled = $("auto").checked;
  $("thrOut").textContent = $("thrValue").value;
}

async function process() {
  const mode = $("mode").value;
  info("process clicked", { mode, backend: $("backendSel").value, compare: $("compare").checked });
  const files = [$("fileA").files[0]];
  if (PAIR.has(mode)) files.push($("fileB").files[0]);
  if (files.some((f) => !f)) { $("status").textContent = "Pick the required image(s) first."; return; }
  try {
    const p = await getPipeline($("backendSel").value);
    const images = await Promise.all(files.map(decode));
    const params = mode === "thresholding"
      ? { type: Number($("thrType").value), threshold: $("auto").checked ? null : Number($("thrValue").value) } : {};
    const t0 = performance.now();
    const r = await p.run(mode, images, params);
    const ms = (performance.now() - t0).toFixed(1);
    show(r);
    $("status").textContent = `Processing complete (${p.backend}, ${ms} ms)` +
      (r.threshold !== undefined ? `, threshold ${r.threshold}` : "");
    if ($("compare").checked) await compareWithReference(mode, images, params, r);
  } catch (e) {
    error("process failed", { message: e.message, stack: e.stack });
    $("status").textContent = e.message;
  }
}

async function compareWithReference(mode, images, params, r) {
  // Send the exact RGBA pixels the pipeline processed, so decoder differences cannot cause false diffs.
  const form = new FormData();
  images.forEach((img, i) => form.append("files", new Blob([img.data]), `image${i}.rgba`));
  form.append("params", JSON.stringify({ ...params, raw: images.map((img) => [img.w, img.h]) }));
  const res = await fetch(`/api/reference/${mode}`, { method: "POST", body: form });
  if (!res.ok) {
    const text = await res.text();
    error("reference request failed", { status: res.status, body: text });
    $("status").textContent += `\nReference error: ${text}`;
    return;
  }
  const ref = await res.json();
  let max = 0, bad = 0;
  if (ref.w !== r.w || ref.h !== r.h || ref.channels !== r.channels) {
    $("status").textContent += `\nShape mismatch: ${r.w}x${r.h}x${r.channels} vs reference ${ref.w}x${ref.h}x${ref.channels}`;
    return;
  }
  const refData = Uint8Array.from(atob(ref.data), (c) => c.charCodeAt(0));
  for (let i = 0; i < refData.length; i++) {
    const d = Math.abs(refData[i] - r.data[i]);
    if (d) bad++;
    if (d > max) max = d;
  }
  info("compare", { max, differing: bad, total: refData.length, ref: stats(refData), got: stats(r.data) });
  $("status").textContent += `\nvs Python reference: max |diff| = ${max}, differing values = ${bad}`;
}

$("mode").onchange = updateUi;
$("auto").onchange = updateUi;
$("thrValue").oninput = updateUi;
$("process").onclick = process;
// Read and decode at selection time so later runs never touch a possibly stale File handle.
for (const id of ["fileA", "fileB"]) {
  $(id).onchange = () => { const f = $(id).files[0]; if (f) decode(f).catch(() => {}); };
}
updateUi();
getPipeline("auto").catch((e) => { $("backend").textContent = "WASM load failed"; $("status").textContent = e.message; });

// Programmatic hook used by the parity tests.
window.cellscope = {
  async run(op, images, params = {}, backend = "auto") {
    const p = await getPipeline(backend);
    const imgs = images.map((i) => ({ w: i.w, h: i.h, data: Uint8Array.from(i.data) }));
    const r = await p.run(op, imgs, params);
    return { w: r.w, h: r.h, channels: r.channels, data: Array.from(r.data), backend: p.backend };
  },
};

// A stale server (started before the latest code) serves index.html unstamped and lacks the raw reference API.
fetch("/api/health", { cache: "no-store" }).then((r) => r.json()).then((h) => {
  info("server health", h);
  if (!window.__BUILD__ || window.__BUILD__.includes("{{") || !h.raw_reference || h.build !== window.__BUILD__) {
    const msg = "The Python server is running OLD code. Stop it (Ctrl-C) and restart: .venv/bin/python run.py, then hard-reload.";
    error(msg, { pageBuild: window.__BUILD__, serverBuild: h.build });
    $("status").textContent = msg;
  }
  if (h.opencv && !h.opencv.startsWith("4.12")) {
    warn(`Server uses OpenCV ${h.opencv}, not 4.12: reference may differ by 1 level. Start it with .venv/bin/python run.py`);
  }
}).catch((e) => error("health check failed", { message: e.message }));
