// Processing pipeline: same step order as OpenCVWrapper.mm, on WebGPU (when available) + WASM.
import { WasmKernels } from "./wasm.js";
import { GpuKernels } from "./gpu.js";
import { debug, info, warn, error, stats } from "./log.js";

export const THRESH = { binary: 0, binary_inv: 1, trunc: 2, tozero: 3, tozero_inv: 4 };

// cv::getOptimalDFTSize: smallest 2^a*3^b*5^c >= n
export function optimalDftSize(n) {
  for (let m = n; ; m++) {
    let r = m;
    for (const f of [2, 3, 5]) while (r % f === 0) r /= f;
    if (r === 1) return m;
  }
}

export class Pipeline {
  static async create({ backend = "auto" } = {}) {
    const wasm = await WasmKernels.load();
    let gpu = null, gpuError = null;
    if (backend !== "wasm") {
      try { gpu = await GpuKernels.create(); } catch (e) { gpuError = e.message; }
    }
    if (gpu) {
      const bad = await selfTest(gpu, wasm);
      if (bad) { gpuError = `WebGPU self-test failed: ${bad}`; error(gpuError); gpu = null; }
    }
    info("pipeline created", { requested: backend, webgpu: !!gpu, webgpuError: gpuError });
    return new Pipeline(wasm, gpu, gpuError);
  }

  constructor(wasm, gpu, gpuError) {
    this.wasm = wasm; this.gpu = gpu; this.gpuError = gpuError;
  }

  get backend() { return this.gpu ? "WebGPU + WASM" : "WASM (WebGPU unavailable)"; }

  // img: {w, h, data: Uint8ClampedArray|Uint8Array RGBA}. Returns {w, h, channels, data}.
  async run(op, images, params = {}) {
    const t0 = performance.now();
    info("run start", { op, backend: this.backend, params, images: images.map((i) => ({ w: i.w, h: i.h, rgba: stats(rgbaU8(i), 4) })) });
    const out = await this._run(op, images, params);
    this.wasm.reset();
    const st = stats(out.data, 1);
    info("run done", { op, w: out.w, h: out.h, channels: out.channels, ms: +(performance.now() - t0).toFixed(1), out: st });
    if (st.max === 0) warn("output is entirely zero", { op, backend: this.backend });
    return out;
  }

  async _run(op, images, p) {
    switch (op) {
      case "gray": return this.gray(images[0]);
      case "darkfield": return { w: images[0].w, h: images[0].h, channels: 4, data: new Uint8Array(images[0].data) };
      case "brightfield": return this.pair(images[0], images[1], 0);
      case "dpc": return this.pair(images[0], images[1], 1);
      case "thresholding": return this.threshold(images[0], p.type ?? 0, p.threshold ?? null);
      case "convolution": return this.sharpen(images[0]);
      case "fourier": return this.fourier(images[0]);
      default: throw new Error(`Unknown operation: ${op}`);
    }
  }

  async grayU8(img, x0 = 0, y0 = 0, cw = img.w, ch = img.h) {
    const t0 = performance.now();
    let r;
    if (this.gpu) {
      const buf = this.gpu.grayCropBuffer(rgbaU8(img), img.w, x0, y0, cw, ch);
      r = { buf, data: await this.gpu.readU32AsU8(buf, cw * ch) };
    } else {
      r = { data: this.wasm.grayCrop(rgbaU8(img), img.w, x0, y0, cw, ch) };
    }
    debug("stage gray_crop", { crop: [x0, y0, cw, ch], ms: +(performance.now() - t0).toFixed(1), out: stats(r.data) });
    return r;
  }

  async gray(img) {
    return { w: img.w, h: img.h, channels: 1, data: (await this.grayU8(img)).data };
  }

  async pair(left, right, kind) {
    // AlignedPair: largest common square, centred crops
    const side = Math.min(left.w, left.h, right.w, right.h);
    const crop = (m) => [Math.trunc(m.w / 2) - Math.trunc(side / 2), Math.trunc(m.h / 2) - Math.trunc(side / 2)];
    const [lx, ly] = crop(left), [rx, ry] = crop(right);
    const a = await this.grayU8(left, lx, ly, side, side);
    const b = await this.grayU8(right, rx, ry, side, side);
    const n = side * side;
    let data;
    if (this.gpu) {
      const dst = this.gpu.buffer(n * 4);
      this.gpu.dispatch("pair", { a: a.buf, b: b.buf, dst }, [0, 0, 0, 0, side, side, 0, kind], this.gpu.groups1d(n));
      data = await this.gpu.readU32AsU8(dst, n);
    } else {
      data = kind === 0 ? this.wasm.addSat(a.data, b.data) : this.wasm.dpc(a.data, b.data);
    }
    debug("stage pair", { kind: kind ? "dpc" : "brightfield", side, crops: [[lx, ly], [rx, ry]], out: stats(data) });
    return { w: side, h: side, channels: 1, data };
  }

  async threshold(img, type, threshold) {
    if (!(type >= 0 && type <= 4)) throw new Error("Unsupported threshold type.");
    const g = await this.grayU8(img);
    const n = img.w * img.h;
    // Otsu (histogram reduction) runs in WASM; it only picks the value, the mode is applied afterwards.
    const value = threshold === null ? this.wasm.otsu(g.data) : Math.floor(threshold);
    let data;
    if (this.gpu) {
      const dst = this.gpu.buffer(n * 4);
      this.gpu.dispatch("threshold", { a: g.buf, dst }, [0, 0, 0, 0, img.w, img.h, Math.min(255, Math.max(0, value)), type],
        this.gpu.groups1d(n));
      data = await this.gpu.readU32AsU8(dst, n);
    } else {
      data = this.wasm.threshold(g.data, value, type);
    }
    return { w: img.w, h: img.h, channels: 1, data, threshold: value };
  }

  async sharpen(img) {
    const rgba = rgbaU8(img);
    if (this.gpu) {
      const a = this.gpu.upload(new Uint32Array(rgba.slice().buffer));
      const dst = this.gpu.buffer(rgba.length);
      this.gpu.dispatch("sharpen", { a, dst }, [img.w, img.h, 0, 0, img.w, img.h, 0, 0],
        [Math.ceil(img.w / 8), Math.ceil(img.h / 8), 1]);
      return { w: img.w, h: img.h, channels: 4, data: new Uint8Array(await this.gpu.read(dst, rgba.length)) };
    }
    return { w: img.w, h: img.h, channels: 4, data: this.wasm.sharpen(rgba, img.w, img.h) };
  }

  async fourier(img) {
    const g = (await this.grayU8(img)).data;
    const ph = optimalDftSize(Math.max(2, img.h)), pw = optimalDftSize(Math.max(2, img.w));
    const { re, im } = this.wasm.fft2d(g, img.w, img.h, pw, ph); // DFT: irregular sizes, double precision -> WASM
    const ew = pw & ~1, eh = ph & ~1;
    let spectrum;
    if (this.gpu) { // magnitude, +1, log, crop, quadrant swap per pixel -> WebGPU
      const fre = this.gpu.upload(re), fim = this.gpu.upload(im), fdst = this.gpu.buffer(ew * eh * 4);
      this.gpu.dispatch("logmag_shift", { fre, fim, fdst }, [pw, ph, 0, 0, ew, eh, 0, 0], [Math.ceil(ew / 8), Math.ceil(eh / 8), 1]);
      spectrum = new Float32Array(await this.gpu.read(fdst, ew * eh * 4));
    } else {
      spectrum = this.wasm.logmagShift(re, im, pw, ph);
    }
    return { w: ew, h: eh, channels: 1, data: this.wasm.normalize(spectrum) }; // min-max reduction -> WASM
  }
}

function rgbaU8(img) {
  return img.data instanceof Uint8Array ? img.data : new Uint8Array(img.data.buffer, img.data.byteOffset, img.data.byteLength);
}

// Runs the real kernels on a tiny known input and compares with the WASM result. A misbehaving WebGPU
// implementation (validation errors silently produce zeros) then falls back to WASM instead of black output.
async function selfTest(gpu, wasm) {
  try {
    const w = 4, h = 3;
    const px = new Uint8Array(w * h * 4);
    for (let i = 0; i < px.length; i++) px[i] = (i * 37 + 11) & 255;
    const a = gpu.grayCropBuffer(px, w, 0, 0, w, h);
    const ga = await gpu.readU32AsU8(a, w * h);
    const want = wasm.grayCrop(px, w, 0, 0, w, h);
    const dst = gpu.buffer(w * h * 4);
    gpu.dispatch("pair", { a, b: a, dst }, [0, 0, 0, 0, w, h, 0, 0], gpu.groups1d(w * h));
    const sum = await gpu.readU32AsU8(dst, w * h);
    wasm.reset();
    for (let i = 0; i < w * h; i++) {
      if (ga[i] !== want[i]) return `gray_crop mismatch at ${i}: ${ga[i]} vs ${want[i]}`;
      if (sum[i] !== Math.min(255, want[i] * 2)) return `pair mismatch at ${i}: ${sum[i]}`;
    }
    info("WebGPU self-test passed");
    return null;
  } catch (e) {
    return e.message;
  }
}
