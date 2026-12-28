/* CellScope image kernels for WebAssembly (freestanding, no libc, no static data).
 * Ports of the OpenCV calls in the original OpenCVWrapper.mm. All buffers are
 * supplied by the JS host through linear memory. */
typedef unsigned char u8;
typedef unsigned int u32;

#define EXPORT __attribute__((visibility("default")))

static inline int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

/* cv::cvtColor RGBA2GRAY for 8U (OpenCV 4.12): fixed point, shift 15, coefficients 9798/19235/3735. */
static inline u8 gray_px(const u8 *p) {
    return (u8)((9798u * p[0] + 19235u * p[1] + 3735u * p[2] + 16384u) >> 15);
}

/* Gray + optional crop rect (x0,y0,cw,ch). Plain Gray uses x0=y0=0, cw=w, ch=h. */
EXPORT void gray_crop(const u8 *rgba, int w, int x0, int y0, int cw, int ch, u8 *out) {
    for (int y = 0; y < ch; y++) {
        const u8 *row = rgba + ((y0 + y) * w + x0) * 4;
        for (int x = 0; x < cw; x++) out[y * cw + x] = gray_px(row + x * 4);
    }
}

/* cv::add on CV_8U: saturated sum. */
EXPORT void add_sat(const u8 *a, const u8 *b, u8 *out, int n) {
    for (int i = 0; i < n; i++) {
        int s = a[i] + b[i];
        out[i] = (u8)(s > 255 ? 255 : s);
    }
}

/* DPC: (L-R)/max(L+R,1) in float32, convertTo(CV_8U, 127.5, 127.5) (round half even). */
EXPORT void dpc(const u8 *a, const u8 *b, u8 *out, int n) {
    for (int i = 0; i < n; i++) {
        float l = (float)a[i], r = (float)b[i];
        float den = l + r;
        if (den < 1.0f) den = 1.0f;
        float q = (l - r) / den;
        float v = __builtin_rintf(q * 127.5f + 127.5f);
        out[i] = (u8)(v < 0.0f ? 0 : (v > 255.0f ? 255 : (int)v));
    }
}

/* Otsu threshold selection, identical to OpenCV getThreshVal_Otsu_8u. hist: 256 u32 scratch. */
EXPORT int otsu_threshold(const u8 *src, int n, u32 *hist) {
    for (int i = 0; i < 256; i++) hist[i] = 0;
    for (int i = 0; i < n; i++) hist[src[i]]++;
    const double scale = 1.0 / (double)n;
    double mu = 0;
    for (int i = 0; i < 256; i++) mu += i * (double)hist[i] * scale;
    double mu1 = 0, q1 = 0, max_sigma = 0;
    int max_val = 0;
    for (int i = 0; i < 256; i++) {
        double p_i = hist[i] * scale;
        mu1 *= q1;
        q1 += p_i;
        double q2 = 1.0 - q1;
        double mn = q1 < q2 ? q1 : q2, mx = q1 > q2 ? q1 : q2;
        if (mn < 1.1920928955078125e-07 || mx > 1.0 - 1.1920928955078125e-07) continue;
        mu1 = (mu1 + i * p_i) / q1;
        double mu2 = (mu - q1 * mu1) / q2;
        double d = mu1 - mu2;
        double sigma = q1 * q2 * d * d;
        if (sigma > max_sigma) { max_sigma = sigma; max_val = i; }
    }
    return max_val;
}

/* cv::threshold on 8U, maxval 255. type = cv::ThresholdTypes 0..4; t = floor(thresh). */
EXPORT void threshold_apply(const u8 *src, u8 *dst, int n, int t, int type) {
    int tc = clampi(t, 0, 255);
    for (int i = 0; i < n; i++) {
        int s = src[i], r;
        switch (type) {
        case 0: r = s > t ? 255 : 0; break;
        case 1: r = s > t ? 0 : 255; break;
        case 2: r = s > t ? tc : s; break;
        case 3: r = s > t ? s : 0; break;
        default: r = s > t ? 0 : s; break;
        }
        dst[i] = (u8)r;
    }
}

static inline int reflect101(int i, int n) {
    if (n == 1) return 0;
    if (i < 0) i = -i;
    if (i >= n) i = 2 * n - 2 - i;
    return i;
}

/* filter2D with [[0,-1,0],[-1,5,-1],[0,-1,0]], BORDER_REFLECT_101; alpha restored from source. */
EXPORT void sharpen_rgba(const u8 *src, int w, int h, u8 *dst) {
    for (int y = 0; y < h; y++) {
        const u8 *rm = src + reflect101(y - 1, h) * w * 4;
        const u8 *r0 = src + y * w * 4;
        const u8 *rp = src + reflect101(y + 1, h) * w * 4;
        u8 *d = dst + y * w * 4;
        for (int x = 0; x < w; x++) {
            int xl = reflect101(x - 1, w) * 4, xc = x * 4, xr = reflect101(x + 1, w) * 4;
            for (int c = 0; c < 3; c++) {
                int v = 5 * r0[xc + c] - rm[xc + c] - rp[xc + c] - r0[xl + c] - r0[xr + c];
                d[xc + c] = (u8)clampi(v, 0, 255);
            }
            d[xc + 3] = r0[xc + 3];
        }
    }
}

/* ---------- double precision helpers (no libm available) ---------- */
#define PI 3.14159265358979323846

static double sin_poly(double r) { /* |r| <= pi/4 */
    double r2 = r * r;
    return r * (1 + r2 * (-1.0 / 6 + r2 * (1.0 / 120 + r2 * (-1.0 / 5040 + r2 * (1.0 / 362880 +
           r2 * (-1.0 / 39916800 + r2 * (1.0 / 6227020800.0 + r2 * (-1.0 / 1307674368000.0))))))));
}
static double cos_poly(double r) {
    double r2 = r * r;
    return 1 + r2 * (-0.5 + r2 * (1.0 / 24 + r2 * (-1.0 / 720 + r2 * (1.0 / 40320 + r2 * (-1.0 / 3628800 +
           r2 * (1.0 / 479001600.0 + r2 * (-1.0 / 87178291200.0)))))));
}
/* sin/cos of 2*pi*num/den, num in [0, den) */
static void sincos_turn(long long num, long long den, double *s, double *c) {
    double a = 2.0 * PI * (double)num / (double)den;
    int k = (int)(a / (PI / 2) + 0.5);
    double r = a - k * (PI / 2);
    double sr = sin_poly(r), cr = cos_poly(r);
    switch (k & 3) {
    case 0: *s = sr; *c = cr; break;
    case 1: *s = cr; *c = -sr; break;
    case 2: *s = -sr; *c = -cr; break;
    default: *s = -cr; *c = sr; break;
    }
}

static double log_d(double x) {
    union { double d; unsigned long long u; } v; v.d = x;
    int e = (int)((v.u >> 52) & 0x7ff) - 1023;
    v.u = (v.u & 0xfffffffffffffULL) | 0x3ff0000000000000ULL;
    double m = v.d;
    if (m > 1.4142135623730951) { m *= 0.5; e++; }
    double s = (m - 1) / (m + 1), s2 = s * s;
    double t = s * (2 + s2 * (2.0 / 3 + s2 * (2.0 / 5 + s2 * (2.0 / 7 + s2 * (2.0 / 9 + s2 * (2.0 / 11 +
               s2 * (2.0 / 13 + s2 * (2.0 / 15 + s2 * (2.0 / 17 + s2 * (2.0 / 19))))))))));
    return t + e * 0.6931471805599453;
}

/* ---------- FFT: radix-2 + Bluestein for arbitrary length ---------- */
static int is_pow2(int n) { return (n & (n - 1)) == 0; }
static int next_pow2(int n) { int m = 1; while (m < n) m <<= 1; return m; }

/* In-place radix-2 on separate re/im doubles; twiddle tables twc/tws hold cos/sin(2*pi*k/m), k<m/2. */
static void fft_pow2(double *re, double *im, int m, const double *twc, const double *tws, int inverse) {
    for (int i = 1, j = 0; i < m; i++) {
        int bit = m >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            double t = re[i]; re[i] = re[j]; re[j] = t;
            t = im[i]; im[i] = im[j]; im[j] = t;
        }
    }
    for (int len = 2; len <= m; len <<= 1) {
        int half = len >> 1, step = m / len;
        for (int i = 0; i < m; i += len) {
            for (int k = 0; k < half; k++) {
                double wr = twc[k * step], wi = inverse ? tws[k * step] : -tws[k * step];
                int a = i + k, b = a + half;
                double xr = re[b] * wr - im[b] * wi, xi = re[b] * wi + im[b] * wr;
                re[b] = re[a] - xr; im[b] = im[a] - xi;
                re[a] += xr; im[a] += xi;
            }
        }
    }
}

/* Plan scratch (doubles): twc[m/2] tws[m/2] chirp_re[n] chirp_im[n] B_re[m] B_im[m] a_re[m] a_im[m] */
static int plan_doubles(int n) {
    int m = is_pow2(n) ? n : next_pow2(2 * n - 1);
    return m + 2 * n + 4 * m;
}

typedef struct { int n, m, bluestein; double *twc, *tws, *cr, *ci, *br, *bi, *ar, *ai; } Plan;

static void plan_init(Plan *p, int n, double *buf) {
    p->n = n; p->bluestein = !is_pow2(n);
    int m = p->bluestein ? next_pow2(2 * n - 1) : n;
    p->m = m;
    p->twc = buf; p->tws = buf + m / 2; buf += m;
    p->cr = buf; p->ci = buf + n; buf += 2 * n;
    p->br = buf; p->bi = buf + m; buf += 2 * m;
    p->ar = buf; p->ai = buf + m;
    for (int k = 0; k < m / 2; k++) sincos_turn(k, m, p->tws + k, p->twc + k);
    if (p->bluestein) {
        for (int k = 0; k < n; k++) {
            long long kk = ((long long)k * k) % (2LL * n); /* angle = pi*k^2/n = 2pi*kk/(2n) */
            sincos_turn(kk, 2LL * n, p->ci + k, p->cr + k);
        }
        for (int i = 0; i < m; i++) { p->br[i] = 0; p->bi[i] = 0; }
        /* convolution kernel is conj(chirp) = e^{+i pi k^2/n} = (cr, ci) */
        p->br[0] = p->cr[0]; p->bi[0] = p->ci[0];
        for (int k = 1; k < n; k++) {
            p->br[k] = p->br[m - k] = p->cr[k];
            p->bi[k] = p->bi[m - k] = p->ci[k];
        }
        fft_pow2(p->br, p->bi, m, p->twc, p->tws, 0);
    }
}

/* Forward DFT (e^{-i...}) of n points, in place. */
static void plan_run(Plan *p, double *xr, double *xi) {
    int n = p->n, m = p->m;
    if (!p->bluestein) { fft_pow2(xr, xi, n, p->twc, p->tws, 0); return; }
    for (int k = 0; k < n; k++) {
        double c = p->cr[k], s = -p->ci[k]; /* chirp e^{-i pi k^2/n} */
        p->ar[k] = xr[k] * c - xi[k] * s;
        p->ai[k] = xr[k] * s + xi[k] * c;
    }
    for (int k = n; k < m; k++) { p->ar[k] = 0; p->ai[k] = 0; }
    fft_pow2(p->ar, p->ai, m, p->twc, p->tws, 0);
    for (int k = 0; k < m; k++) {
        double r = p->ar[k] * p->br[k] - p->ai[k] * p->bi[k];
        double i = p->ar[k] * p->bi[k] + p->ai[k] * p->br[k];
        p->ar[k] = r; p->ai[k] = i;
    }
    fft_pow2(p->ar, p->ai, m, p->twc, p->tws, 1);
    double inv = 1.0 / m;
    for (int k = 0; k < n; k++) {
        double c = p->cr[k], s = -p->ci[k];
        double r = p->ar[k] * inv, i = p->ai[k] * inv;
        xr[k] = r * c - i * s;
        xi[k] = r * s + i * c;
    }
}

/* Doubles of scratch required by fft2d_gray. */
EXPORT int fft2d_scratch_doubles(int pw, int ph) {
    int a = plan_doubles(pw), b = plan_doubles(ph);
    return (a > b ? a : b) + 2 * (pw > ph ? pw : ph);
}

/* 2-D DFT of gray zero-padded (bottom/right) to pw x ph. Output float32 planes re, im (ph*pw). */
EXPORT void fft2d_gray(const u8 *gray, int w, int h, int pw, int ph, float *re, float *im, double *scratch) {
    Plan p;
    int lines = (pw > ph ? pw : ph);
    double *buf = scratch + 2 * lines;
    double *lr = scratch, *li = scratch + lines;
    plan_init(&p, pw, buf);
    for (int y = 0; y < ph; y++) {
        for (int x = 0; x < pw; x++) {
            lr[x] = (y < h && x < w) ? (double)gray[y * w + x] : 0.0;
            li[x] = 0.0;
        }
        plan_run(&p, lr, li);
        for (int x = 0; x < pw; x++) { re[y * pw + x] = (float)lr[x]; im[y * pw + x] = (float)li[x]; }
    }
    plan_init(&p, ph, buf);
    for (int x = 0; x < pw; x++) {
        for (int y = 0; y < ph; y++) { lr[y] = re[y * pw + x]; li[y] = im[y * pw + x]; }
        plan_run(&p, lr, li);
        for (int y = 0; y < ph; y++) { re[y * pw + x] = (float)lr[y]; im[y * pw + x] = (float)li[y]; }
    }
}

/* magnitude, +1, log, crop to even size (ew x eh), quadrant swap q0<->q3, q1<->q2 -> out (ew*eh floats). */
EXPORT void logmag_shift(const float *re, const float *im, int pw, int ph, float *out) {
    int ew = pw & ~1, eh = ph & ~1, cx = ew / 2, cy = eh / 2;
    for (int y = 0; y < eh; y++) {
        int sy = (y + cy) % eh;
        for (int x = 0; x < ew; x++) {
            int sx = (x + cx) % ew;
            double a = re[sy * pw + sx], b = im[sy * pw + sx];
            float m = (float)__builtin_sqrt(a * a + b * b);
            out[y * ew + x] = (float)log_d((double)(m + 1.0f));
        }
    }
}

/* cv::normalize NORM_MINMAX to [0,255], CV_8U. */
EXPORT void normalize_minmax_u8(const float *src, int n, u8 *dst) {
    float mn = src[0], mx = src[0];
    for (int i = 1; i < n; i++) { if (src[i] < mn) mn = src[i]; if (src[i] > mx) mx = src[i]; }
    double scale = (mx - mn) > 2.2204460492503131e-16 ? 255.0 / (mx - mn) : 0.0;
    double shift = -mn * scale;
    for (int i = 0; i < n; i++) {
        float v = __builtin_rintf((float)(src[i] * scale + shift));
        dst[i] = (u8)(v < 0 ? 0 : (v > 255 ? 255 : (int)v));
    }
}
