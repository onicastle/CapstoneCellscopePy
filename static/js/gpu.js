// WebGPU compute layer. Kernels live in static/shaders/cellscope.wgsl.
import { error, info } from "./log.js";
const U = GPUBufferUsage;

export class GpuKernels {
  static async create(url = "/static/shaders/cellscope.wgsl") {
    if (!navigator.gpu) throw new Error("WebGPU not available");
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) throw new Error("No WebGPU adapter");
    const device = await adapter.requestDevice();
    const code = await (await fetch(url, { cache: "no-store" })).text();
    return new GpuKernels(device, code, adapter);
  }

  constructor(device, code, adapter) {
    this.device = device;
    this.adapterInfo = adapter.info || {};
    const module = device.createShaderModule({ code });
    const entries = [0, 1, 2, 3, 4, 5, 6].map((binding) => ({
      binding,
      visibility: GPUShaderStage.COMPUTE,
      buffer: { type: binding === 3 ? "uniform" : (binding === 2 || binding === 6 ? "storage" : "read-only-storage") },
    }));
    const layout = device.createBindGroupLayout({ entries });
    const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [layout] });
    this.layout = layout;
    this.pipelines = {};
    for (const entryPoint of ["gray_crop", "pair", "threshold", "sharpen", "logmag_shift"]) {
      this.pipelines[entryPoint] = device.createComputePipeline({
        layout: pipelineLayout, compute: { module, entryPoint },
      });
    }
    // Unused bindings need their own buffer: sharing one buffer between a read-only and a read-write
    // storage binding in the same dispatch is a usage-scope validation error (the dispatch is dropped).
    this.dummies = [0, 1, 2, 3, 4, 5, 6].map(() => this.buffer(16));
    device.addEventListener("uncapturederror", (ev) => error("WebGPU uncaptured error", { message: ev.error.message }));
    info("WebGPU device ready", { adapter: this.adapterInfo.description || this.adapterInfo.vendor || "unknown" });
  }

  // Workgroup grid for the 1-D kernels (64 threads each); x is capped at 65535 by WebGPU.
  groups1d(n) {
    const g = Math.ceil(n / 64);
    return [Math.min(g, 65535), Math.ceil(g / 65535), 1];
  }

  buffer(bytes, usage = U.STORAGE | U.COPY_SRC | U.COPY_DST) {
    return this.device.createBuffer({ size: Math.max(16, (bytes + 3) & ~3), usage });
  }

  upload(typed) {
    const b = this.buffer(typed.byteLength);
    this.device.queue.writeBuffer(b, 0, typed);
    return b;
  }

  uploadU8AsU32(u8) {
    const wide = new Uint32Array(u8.length);
    for (let i = 0; i < u8.length; i++) wide[i] = u8[i];
    return this.upload(wide);
  }

  // params: [w, h, x0, y0, cw, ch, t, kind]
  dispatch(entry, { a, b, dst, fre, fim, fdst }, params, groups) {
    const d = this.device;
    const ub = d.createBuffer({ size: 32, usage: U.UNIFORM | U.COPY_DST });
    d.queue.writeBuffer(ub, 0, new Uint32Array(params));
    const bind = d.createBindGroup({
      layout: this.layout,
      entries: [a, b, dst, ub, fre, fim, fdst].map((buf, binding) => ({
        binding, resource: { buffer: buf || this.dummies[binding] },
      })),
    });
    d.pushErrorScope("validation");
    const enc = d.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(this.pipelines[entry]);
    pass.setBindGroup(0, bind);
    pass.dispatchWorkgroups(...groups);
    pass.end();
    d.queue.submit([enc.finish()]);
    d.popErrorScope().then((e) => { if (e) error(`WebGPU validation error in ${entry}`, { message: e.message }); });
  }

  async read(buffer, bytes) {
    const rb = this.device.createBuffer({ size: (bytes + 3) & ~3 || 4, usage: U.MAP_READ | U.COPY_DST });
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(buffer, 0, rb, 0, (bytes + 3) & ~3 || 4);
    this.device.queue.submit([enc.finish()]);
    await rb.mapAsync(GPUMapMode.READ);
    const copy = rb.getMappedRange().slice(0);
    rb.unmap(); rb.destroy();
    return copy;
  }

  async readU32AsU8(buffer, n) {
    const wide = new Uint32Array(await this.read(buffer, n * 4));
    const out = new Uint8Array(n);
    for (let i = 0; i < n; i++) out[i] = wide[i];
    return out;
  }

  // Gray (+crop) of an RGBA image into a u32-per-pixel GPU buffer.
  grayCropBuffer(rgba, w, x0, y0, cw, ch) {
    const a = this.upload(new Uint32Array(rgba.buffer, rgba.byteOffset, rgba.byteLength >> 2));
    const dst = this.buffer(cw * ch * 4);
    this.dispatch("gray_crop", { a, dst }, [w, 0, x0, y0, cw, ch, 0, 0], [Math.ceil(cw / 8), Math.ceil(ch / 8), 1]);
    return dst;
  }
}
