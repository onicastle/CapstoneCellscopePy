// CellScope WebGPU compute kernels. Mirrors the OpenCV steps in OpenCVWrapper.mm.
// Pixels travel as one u32 per element (RGBA packed little-endian, or one gray value).

struct P {
  w: u32, h: u32, x0: u32, y0: u32,   // source width/height, crop origin
  cw: u32, ch: u32, t: u32, kind: u32 // output size, threshold (or mode), threshold type
};

@group(0) @binding(0) var<storage, read> srcA: array<u32>;
@group(0) @binding(1) var<storage, read> srcB: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst: array<u32>;
@group(0) @binding(3) var<uniform> p: P;
@group(0) @binding(4) var<storage, read> fre: array<f32>;
@group(0) @binding(5) var<storage, read> fim: array<f32>;
@group(0) @binding(6) var<storage, read_write> fdst: array<f32>;

// 1-D kernels are dispatched on a 2-D grid (x is at most 65535 workgroups): index = y * STRIDE + x.
const STRIDE: u32 = 4194240u; // 65535 * 64

fn grayPx(v: u32) -> u32 {
  // cv::cvtColor RGBA2GRAY (8U, OpenCV 4.12): (9798 R + 19235 G + 3735 B + 16384) >> 15
  let r = v & 255u; let g = (v >> 8u) & 255u; let b = (v >> 16u) & 255u;
  return (9798u * r + 19235u * g + 3735u * b + 16384u) >> 15u;
}

@compute @workgroup_size(8, 8)
fn gray_crop(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= p.cw || id.y >= p.ch) { return; }
  dst[id.y * p.cw + id.x] = grayPx(srcA[(p.y0 + id.y) * p.w + p.x0 + id.x]);
}

// kind 0: brightfield (saturated add), kind 1: DPC
@compute @workgroup_size(64)
fn pair(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = p.cw * p.ch;
  let i = gid.y * STRIDE + gid.x;
  if (i >= n) { return; }
  let a = srcA[i]; let b = srcB[i];
  if (p.kind == 0u) {
    dst[i] = min(a + b, 255u);
  } else {
    let l = f32(a); let r = f32(b);
    let den = max(l + r, 1.0);
    let v = round(((l - r) / den) * 127.5 + 127.5); // WGSL round() is half-to-even
    dst[i] = u32(clamp(v, 0.0, 255.0));
  }
}

@compute @workgroup_size(64)
fn threshold(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = p.cw * p.ch;
  let i = gid.y * STRIDE + gid.x;
  if (i >= n) { return; }
  let s = srcA[i];
  let t = p.t;            // floor(threshold), clamped to 0..255 by the host
  var r = 0u;
  switch (p.kind) {
    case 0u: { r = select(0u, 255u, s > t); }
    case 1u: { r = select(255u, 0u, s > t); }
    case 2u: { r = select(s, t, s > t); }
    case 3u: { r = select(0u, s, s > t); }
    default: { r = select(s, 0u, s > t); }
  }
  dst[i] = r;
}

fn refl(i: i32, n: i32) -> i32 {
  if (n == 1) { return 0; }
  var k = i;
  if (k < 0) { k = -k; }
  if (k >= n) { k = 2 * n - 2 - k; }
  return k;
}

fn ch(v: u32, c: u32) -> i32 { return i32((v >> (8u * c)) & 255u); }

// 3x3 sharpen [[0,-1,0],[-1,5,-1],[0,-1,0]], BORDER_REFLECT_101, alpha preserved.
@compute @workgroup_size(8, 8)
fn sharpen(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= p.w || id.y >= p.h) { return; }
  let w = i32(p.w); let h = i32(p.h);
  let x = i32(id.x); let y = i32(id.y);
  let c = srcA[y * w + x];
  let u = srcA[refl(y - 1, h) * w + x];
  let d = srcA[refl(y + 1, h) * w + x];
  let l = srcA[y * w + refl(x - 1, w)];
  let r = srcA[y * w + refl(x + 1, w)];
  var out = c & 0xff000000u;
  for (var k = 0u; k < 3u; k++) {
    let v = 5 * ch(c, k) - ch(u, k) - ch(d, k) - ch(l, k) - ch(r, k);
    out = out | (u32(clamp(v, 0, 255)) << (8u * k));
  }
  dst[y * w + x] = out;
}

// Fourier post-processing: magnitude, +1, log, crop to even size, quadrant swap.
// p.w/p.h = padded DFT size, p.cw/p.ch = even-cropped size.
@compute @workgroup_size(8, 8)
fn logmag_shift(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= p.cw || id.y >= p.ch) { return; }
  let sx = (id.x + p.cw / 2u) % p.cw;
  let sy = (id.y + p.ch / 2u) % p.ch;
  let i = sy * p.w + sx;
  let m = sqrt(fre[i] * fre[i] + fim[i] * fim[i]);
  fdst[id.y * p.cw + id.x] = log(m + 1.0);
}
