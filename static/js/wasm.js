// WASM kernel host: loads cellscope.wasm and wraps each kernel with arena allocation.
export class WasmKernels {
  static async load(url = "/static/cellscope.wasm") {
    const bytes = await (await fetch(url, { cache: "no-store" })).arrayBuffer();
    const { instance } = await WebAssembly.instantiate(bytes, {});
    return new WasmKernels(instance.exports);
  }

  constructor(exports) {
    this.x = exports;
    this.memory = exports.memory;
    this.base = 65536; // [0, 64 KiB) is the module's shadow stack
    this.top = this.base;
  }

  reset() { this.top = this.base; }

  alloc(bytes) {
    const ptr = (this.top + 7) & ~7;
    this.top = ptr + bytes;
    const need = Math.ceil(this.top / 65536);
    const have = this.memory.buffer.byteLength / 65536;
    if (need > have) this.memory.grow(need - have);
    return ptr;
  }

  put(typed) {
    const ptr = this.alloc(typed.byteLength);
    new Uint8Array(this.memory.buffer, ptr, typed.byteLength)
      .set(new Uint8Array(typed.buffer, typed.byteOffset, typed.byteLength));
    return ptr;
  }

  u8(ptr, n) { return new Uint8Array(this.memory.buffer, ptr, n); }
  f32(ptr, n) { return new Float32Array(this.memory.buffer, ptr, n); }

  // Each method copies results out so callers can safely reset() the arena.
  grayCrop(rgba, w, x0, y0, cw, ch) {
    const src = this.put(rgba), out = this.alloc(cw * ch);
    this.x.gray_crop(src, w, x0, y0, cw, ch, out);
    return this.u8(out, cw * ch).slice();
  }

  addSat(a, b) {
    const pa = this.put(a), pb = this.put(b), out = this.alloc(a.length);
    this.x.add_sat(pa, pb, out, a.length);
    return this.u8(out, a.length).slice();
  }

  dpc(a, b) {
    const pa = this.put(a), pb = this.put(b), out = this.alloc(a.length);
    this.x.dpc(pa, pb, out, a.length);
    return this.u8(out, a.length).slice();
  }

  otsu(gray) {
    const p = this.put(gray), hist = this.alloc(256 * 4);
    return this.x.otsu_threshold(p, gray.length, hist);
  }

  threshold(gray, t, type) {
    const p = this.put(gray), out = this.alloc(gray.length);
    this.x.threshold_apply(p, out, gray.length, t, type);
    return this.u8(out, gray.length).slice();
  }

  sharpen(rgba, w, h) {
    const p = this.put(rgba), out = this.alloc(rgba.length);
    this.x.sharpen_rgba(p, w, h, out);
    return this.u8(out, rgba.length).slice();
  }

  // Returns {re, im} Float32Array planes (ph*pw) of the zero-padded 2-D DFT.
  fft2d(gray, w, h, pw, ph) {
    const g = this.put(gray);
    const re = this.alloc(pw * ph * 4), im = this.alloc(pw * ph * 4);
    const scratch = this.alloc(this.x.fft2d_scratch_doubles(pw, ph) * 8);
    this.x.fft2d_gray(g, w, h, pw, ph, re, im, scratch);
    return { re: this.f32(re, pw * ph).slice(), im: this.f32(im, pw * ph).slice() };
  }

  logmagShift(re, im, pw, ph) {
    const n = (pw & ~1) * (ph & ~1);
    const pr = this.put(re), pi = this.put(im), out = this.alloc(n * 4);
    this.x.logmag_shift(pr, pi, pw, ph, out);
    return this.f32(out, n).slice();
  }

  normalize(f32) {
    const p = this.put(f32), out = this.alloc(f32.length);
    this.x.normalize_minmax_u8(p, f32.length, out);
    return this.u8(out, f32.length).slice();
  }
}
