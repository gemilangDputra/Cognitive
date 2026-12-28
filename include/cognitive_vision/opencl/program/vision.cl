// Image processing kernels of cognitive_vision (host side: src/opencl/). Pixels are packed row-major
// (height, width, channels) float; one work-item computes one output sample (or pixel).
// Options: -DKSIZE=n (median), -DCOGNITIVE_FP64 (double source coordinates in remap).
// No fused multiply-add: results should round as they do on the CPU.
#pragma OPENCL FP_CONTRACT OFF

#ifdef COGNITIVE_FP64
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
typedef double coord;
#else
typedef float coord;
#endif

// Border modes, in the order of vision::border_mode. -1: outside with a constant border.
long border_index(long i, long n, int mode) {
    if (i >= 0 && i < n) return i;
    if (mode == 0) return -1;
    if (mode == 1) return i < 0 ? 0 : n - 1;
    if (n == 1) return 0;
    const long period = 2 * (n - 1);
    long m = i % period;
    if (m < 0) m += period;
    return m < n ? m : period - m;
}

float sample(__global const float* in, long y, long x, long k, long h, long w, long c, int mode, float value) {
    const long yy = border_index(y, h, mode), xx = border_index(x, w, mode);
    return (yy < 0 || xx < 0) ? value : in[(yy * w + xx) * c + k];
}

#define SAMPLE_POSITION(w_, c_)                 \
    const long i_ = (long)get_global_id(0);     \
    const long k = i_ % (c_);                   \
    const long x = (i_ / (c_)) % (w_);          \
    const long y = i_ / ((w_) * (c_));

// ---- per sample --------------------------------------------------------------------------------
__kernel void pointwise(__global const float* in, __global float* out, const int op, const float a, const float b) {
    const size_t i = get_global_id(0);
    const float v = in[i];
    float r;
    switch (op) {
        case 0: r = 255.0f - v; break;
        case 1: r = v * a + b; r = r < 0.0f ? 0.0f : (255.0f < r ? 255.0f : r); break;
        case 2: r = v < a ? a : (b < v ? b : v); break;
        // threshold: a = threshold, b = maximum
        case 3: r = v > a ? b : 0.0f; break;
        case 4: r = v > a ? 0.0f : b; break;
        case 5: r = v > a ? a : v; break;
        case 6: r = v > a ? v : 0.0f; break;
        default: r = v > a ? 0.0f : v; break;
    }
    out[i] = r;
}

__kernel void magnitude(__global const float* gx, __global const float* gy, __global float* out) {
    const size_t i = get_global_id(0);
    out[i] = sqrt(gx[i] * gx[i] + gy[i] * gy[i]);
}

// atan2 in degrees, (-180, 180].
__kernel void direction(__global const float* gx, __global const float* gy, __global float* out) {
    const size_t i = get_global_id(0);
    out[i] = atan2(gy[i], gx[i]) * 57.29577951308232f;
}

// ---- moving pixels -----------------------------------------------------------------------------
// op: 0 crop (from oy, ox), 1 flip horizontal, 2 flip vertical, 3 / 4 / 5 rotate by 90 (ccw) / 180 / 270.
__kernel void gather(__global const float* in, __global float* out, const long h, const long w, const long c,
                     const long out_w, const int op, const long oy, const long ox) {
    SAMPLE_POSITION(out_w, c)
    long sy, sx;
    switch (op) {
        case 0: sy = y + oy; sx = x + ox; break;
        case 1: sy = y; sx = w - 1 - x; break;
        case 2: sy = h - 1 - y; sx = x; break;
        case 3: sy = x; sx = w - 1 - y; break;
        case 4: sy = h - 1 - y; sx = w - 1 - x; break;
        default: sy = h - 1 - x; sx = y; break;
    }
    out[i_] = in[(sy * w + sx) * c + k];
}

__kernel void pad_border(__global const float* in, __global float* out, const long h, const long w, const long c,
                         const long out_w, const long top, const long left, const int mode, const float value) {
    SAMPLE_POSITION(out_w, c)
    out[i_] = sample(in, y - top, x - left, k, h, w, c, mode, value);
}

// ---- selecting by colour, masks ----------------------------------------------------------------
__kernel void in_range(__global const float* in, __global float* out, __global const float* lower,
                       __global const float* upper, const long c) {
    const long p = (long)get_global_id(0);
    int inside = 1;
    for (long k = 0; k < c; ++k) inside &= (in[p * c + k] >= lower[k]) && (in[p * c + k] <= upper[k]);
    out[p] = inside ? 255.0f : 0.0f;
}

__kernel void hsv_select(__global const float* hsv, __global float* out, const float h_min, const float h_max,
                         const float s_min, const float s_max, const float v_min, const float v_max) {
    const size_t i = get_global_id(0);
    const float hue = hsv[3 * i], s = hsv[3 * i + 1], v = hsv[3 * i + 2];
    const int hue_ok = h_min > h_max ? (hue >= h_min || hue <= h_max) : (hue >= h_min && hue <= h_max);
    out[i] = (hue_ok && s >= s_min && s <= s_max && v >= v_min && v <= v_max) ? 255.0f : 0.0f;
}

__kernel void apply_mask(__global const float* in, __global const float* mask, __global float* out,
                         const long c, const long mask_c) {
    const long i = (long)get_global_id(0);
    float m = mask[(i / c) * mask_c + (mask_c == 1 ? 0 : i % c)];
    m = m < 0.0f ? 0.0f : m;
    m = 1.0f < m ? 1.0f : m;
    out[i] = in[i] * m;
}

// ---- colour (one work-item per pixel) ----------------------------------------------------------
__kernel void to_gray(__global const float* in, __global float* out, const ulong c) {
    const size_t i = get_global_id(0);
    __global const float* p = in + i * c;
    out[i] = p[0] * 0.299f + p[1] * 0.587f + p[2] * 0.114f;
}

__kernel void gray_to_rgb(__global const float* in, __global float* out) {
    const size_t i = get_global_id(0);
    out[3 * i] = out[3 * i + 1] = out[3 * i + 2] = in[i];
}

__kernel void rgb_to_hsv(__global const float* in, __global float* out) {
    const size_t i = get_global_id(0);
    const float r = in[3 * i] / 255.0f, g = in[3 * i + 1] / 255.0f, b = in[3 * i + 2] / 255.0f;
    const float vmax = max(max(r, g), b), vmin = min(min(r, g), b);
    const float delta = vmax - vmin;
    float hue = 0.0f;
    if (delta > 0.0f) {
        if (vmax == r)      hue = 60.0f * (g - b) / delta;
        else if (vmax == g) hue = 60.0f * (b - r) / delta + 120.0f;
        else                hue = 60.0f * (r - g) / delta + 240.0f;
        if (hue < 0.0f) hue += 360.0f;
        if (hue >= 360.0f) hue -= 360.0f;
    }
    out[3 * i] = hue;
    out[3 * i + 1] = vmax > 0.0f ? delta / vmax : 0.0f;
    out[3 * i + 2] = vmax;
}

__kernel void hsv_to_rgb(__global const float* in, __global float* out) {
    const size_t i = get_global_id(0);
    float hue = fmod(in[3 * i], 360.0f);
    if (hue < 0.0f) hue += 360.0f;
    const float s = clamp(in[3 * i + 1], 0.0f, 1.0f), v = clamp(in[3 * i + 2], 0.0f, 1.0f);
    const float chroma = v * s;
    const float sector = hue / 60.0f;
    const float x = chroma * (1.0f - fabs(fmod(sector, 2.0f) - 1.0f));
    float r = 0.0f, g = 0.0f, b = 0.0f;
    switch ((int)sector) {
        case 0: r = chroma; g = x; break;
        case 1: r = x; g = chroma; break;
        case 2: g = chroma; b = x; break;
        case 3: g = x; b = chroma; break;
        case 4: r = x; b = chroma; break;
        default: r = chroma; b = x; break;
    }
    const float m = v - chroma;
    out[3 * i] = (r + m) * 255.0f;
    out[3 * i + 1] = (g + m) * 255.0f;
    out[3 * i + 2] = (b + m) * 255.0f;
}

// ---- linear filters ----------------------------------------------------------------------------
__kernel void filter_x(__global const float* in, __global float* out, __global const float* weights,
                       const long w, const long c, const long size, const int mode, const float value) {
    SAMPLE_POSITION(w, c)
    float acc = 0.0f;
    for (long j = 0; j < size; ++j) {
        if (weights[j] == 0.0f) continue;
        const long xx = border_index(x + j - size / 2, w, mode);
        acc += (xx < 0 ? value : in[(y * w + xx) * c + k]) * weights[j];
    }
    out[i_] = acc;
}

// `outside` is what the horizontal pass gives for a row outside a constant border.
__kernel void filter_y(__global const float* in, __global float* out, __global const float* weights,
                       const long h, const long w, const long c, const long size, const int mode,
                       const float outside) {
    SAMPLE_POSITION(w, c)
    float acc = 0.0f;
    for (long i = 0; i < size; ++i) {
        if (weights[i] == 0.0f) continue;
        const long yy = border_index(y + i - size / 2, h, mode);
        acc += (yy < 0 ? outside : in[(yy * w + x) * c + k]) * weights[i];
    }
    out[i_] = acc;
}

__kernel void filter_2d(__global const float* in, __global float* out, __global const float* weights,
                        const long h, const long w, const long c, const long kh, const long kw, const int mode,
                        const float value) {
    SAMPLE_POSITION(w, c)
    float acc = 0.0f;
    for (long i = 0; i < kh; ++i) {
        for (long j = 0; j < kw; ++j) {
            const float weight = weights[i * kw + j];
            if (weight == 0.0f) continue;
            acc += sample(in, y + i - kh / 2, x + j - kw / 2, k, h, w, c, mode, value) * weight;
        }
    }
    out[i_] = acc;
}

// ---- tiles in local memory ---------------------------------------------------------------------
// The tiled kernels run over (width rounded up, height rounded up, planes) in groups of (lx, ly, 1).
// A group first copies its part of the picture and the margin (rx, ry) around it into `tile`.
#define LOAD_PLANE_TILE(rx_, ry_, mode_, value_)                                                      \
    const long lx = (long)get_local_size(0), ly = (long)get_local_size(1);                            \
    const long ix = (long)get_local_id(0), iy = (long)get_local_id(1);                                \
    const long tw = lx + 2 * (rx_), th = ly + 2 * (ry_);                                              \
    const long k = (long)get_global_id(2);                                                            \
    {                                                                                                 \
        const long x0 = (long)get_group_id(0) * lx - (rx_), y0 = (long)get_group_id(1) * ly - (ry_);  \
        for (long t = iy * lx + ix; t < tw * th; t += lx * ly)                                        \
            tile[t] = sample(in, y0 + t / tw, x0 + t % tw, k, h, w, c, (mode_), (value_));            \
    }                                                                                                 \
    barrier(CLK_LOCAL_MEM_FENCE);                                                                     \
    const long x = (long)get_global_id(0), y = (long)get_global_id(1);                                \
    if (x >= w || y >= h) return;

__kernel void filter_2d_tiled(__global const float* in, __global float* out, __global const float* weights,
                              const long h, const long w, const long c, const long kh, const long kw,
                              const int mode, const float value, __local float* tile) {
    LOAD_PLANE_TILE(kw / 2, kh / 2, mode, value)
    float acc = 0.0f;
    for (long i = 0; i < kh; ++i) {
        for (long j = 0; j < kw; ++j) {
            const float weight = weights[i * kw + j];
            if (weight == 0.0f) continue;
            acc += tile[(iy + i) * tw + ix + j] * weight;
        }
    }
    out[(y * w + x) * c + k] = acc;
}

// ---- median (reflected border) -----------------------------------------------------------------
// Small windows sort a private copy (-DKSIZE); larger ones bisect over the values, which needs no
// storage and so has no size limit.
#define PLAIN(i_at, j_at) sample(in, y + (i_at) - r, x + (j_at) - r, k, h, w, c, 2, 0.0f)
#define TILED(i_at, j_at) tile[(iy + (i_at)) * tw + ix + (j_at)]

#ifdef KSIZE
#define EXCHANGE(a, b) { const float low_ = fmin(v[a], v[b]); v[b] = fmax(v[a], v[b]); v[a] = low_; }
float median_of(float* v) {
#if KSIZE == 3
    // The 19-exchange network for 9 values.
    EXCHANGE(1, 2) EXCHANGE(4, 5) EXCHANGE(7, 8) EXCHANGE(0, 1) EXCHANGE(3, 4) EXCHANGE(6, 7)
    EXCHANGE(1, 2) EXCHANGE(4, 5) EXCHANGE(7, 8) EXCHANGE(0, 3) EXCHANGE(5, 8) EXCHANGE(4, 7)
    EXCHANGE(3, 6) EXCHANGE(1, 4) EXCHANGE(2, 5) EXCHANGE(4, 7) EXCHANGE(4, 2) EXCHANGE(6, 4)
    EXCHANGE(4, 2)
    return v[4];
#else
    for (int n = 1; n < KSIZE * KSIZE; ++n) {                 // insertion sort
        const float s = v[n];
        int at = n;
        while (at > 0 && s < v[at - 1]) { v[at] = v[at - 1]; --at; }
        v[at] = s;
    }
    return v[(KSIZE * KSIZE) / 2];
#endif
}

__kernel void median(__global const float* in, __global float* out, const long h, const long w, const long c) {
    SAMPLE_POSITION(w, c)
    const long r = KSIZE / 2;
    float v[KSIZE * KSIZE];
    for (long i = 0; i < KSIZE; ++i)
        for (long j = 0; j < KSIZE; ++j) v[i * KSIZE + j] = PLAIN(i, j);
    out[i_] = median_of(v);
}

__kernel void median_tiled(__global const float* in, __global float* out, const long h, const long w,
                           const long c, __local float* tile) {
    const long r = KSIZE / 2;
    LOAD_PLANE_TILE(r, r, 2, 0.0f)
    float v[KSIZE * KSIZE];
    for (long i = 0; i < KSIZE; ++i)
        for (long j = 0; j < KSIZE; ++j) v[i * KSIZE + j] = TILED(i, j);
    out[(y * w + x) * c + k] = median_of(v);
}
#endif

// Floats as unsigned integers in the same order, and back.
uint order_key(float f) {
    const uint u = as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
float key_value(uint key) { return as_float((key & 0x80000000u) ? (key & 0x7fffffffu) : ~key); }

// The smallest key with more than half of the window at or below it. Every step moves a bound onto a key
// of the window, so it ends after about log2(size^2) passes rather than 32.
#define SELECT_MEDIAN(READ, destination)                                                              \
    {                                                                                                 \
        uint low = 0xffffffffu, high = 0u;                                                            \
        for (long i = 0; i < size; ++i)                                                               \
            for (long j = 0; j < size; ++j) {                                                         \
                const uint key = order_key(READ(i, j));                                               \
                low = min(low, key);                                                                  \
                high = max(high, key);                                                                \
            }                                                                                         \
        while (low < high) {                                                                          \
            const uint middle = low + (high - low) / 2;                                               \
            long below = 0;                                                                           \
            uint under = low, over = high;   /* the keys next to `middle` in the window */            \
            for (long i = 0; i < size; ++i)                                                           \
                for (long j = 0; j < size; ++j) {                                                     \
                    const uint key = order_key(READ(i, j));                                           \
                    if (key <= middle) { ++below; under = max(under, key); }                          \
                    else over = min(over, key);                                                       \
                }                                                                                     \
            if (below > size * size / 2) high = under;                                                \
            else low = over;                                                                          \
        }                                                                                             \
        destination = key_value(low);                                                                 \
    }

__kernel void median_select(__global const float* in, __global float* out, const long h, const long w,
                            const long c, const long size) {
    SAMPLE_POSITION(w, c)
    const long r = size / 2;
    SELECT_MEDIAN(PLAIN, out[i_])
}

__kernel void median_select_tiled(__global const float* in, __global float* out, const long h, const long w,
                                  const long c, const long size, __local float* tile) {
    const long r = size / 2;
    LOAD_PLANE_TILE(r, r, 2, 0.0f)
    SELECT_MEDIAN(TILED, out[(y * w + x) * c + k])
}

// ---- bilateral ---------------------------------------------------------------------------------
// One work-item per pixel. `spatial` is (2r + 1)^2, negative outside the circular window.
__kernel void bilateral(__global const float* in, __global float* out, __global const float* spatial,
                        const long h, const long w, const long c, const long r, const float color_coeff,
                        const int mode) {
    const long p = (long)get_global_id(0);
    const long y = p / w, x = p % w;
    for (long k = 0; k < c; ++k) out[p * c + k] = 0.0f;
    float total = 0.0f;
    for (long dy = -r; dy <= r; ++dy) {
        const long yy = border_index(y + dy, h, mode);
        for (long dx = -r; dx <= r; ++dx) {
            const float space = spatial[(dy + r) * (2 * r + 1) + dx + r];
            if (space < 0.0f) continue;
            const long xx = border_index(x + dx, w, mode);
            const int outside = yy < 0 || xx < 0;                 // constant border: the value is 0
            const long at = outside ? 0 : (yy * w + xx) * c;
            float distance = 0.0f;
            for (long k = 0; k < c; ++k) distance += fabs((outside ? 0.0f : in[at + k]) - in[p * c + k]);
            const float weight = exp(distance * distance * color_coeff) * space;
            for (long k = 0; k < c; ++k) out[p * c + k] += (outside ? 0.0f : in[at + k]) * weight;
            total += weight;
        }
    }
    for (long k = 0; k < c; ++k) out[p * c + k] /= total;
}

// As above over (width rounded up, height rounded up, 1), the tile holding every channel.
__kernel void bilateral_tiled(__global const float* in, __global float* out, __global const float* spatial,
                              const long h, const long w, const long c, const long r, const float color_coeff,
                              const int mode, __local float* tile) {
    const long lx = (long)get_local_size(0), ly = (long)get_local_size(1);
    const long ix = (long)get_local_id(0), iy = (long)get_local_id(1);
    const long tw = lx + 2 * r, th = ly + 2 * r;
    const long x0 = (long)get_group_id(0) * lx - r, y0 = (long)get_group_id(1) * ly - r;
    for (long t = iy * lx + ix; t < tw * th; t += lx * ly)
        for (long k = 0; k < c; ++k) tile[t * c + k] = sample(in, y0 + t / tw, x0 + t % tw, k, h, w, c, mode, 0.0f);
    barrier(CLK_LOCAL_MEM_FENCE);
    const long x = (long)get_global_id(0), y = (long)get_global_id(1);
    if (x >= w || y >= h) return;

    const long p = y * w + x;
    for (long k = 0; k < c; ++k) out[p * c + k] = 0.0f;
    float total = 0.0f;
    for (long dy = -r; dy <= r; ++dy) {
        for (long dx = -r; dx <= r; ++dx) {
            const float space = spatial[(dy + r) * (2 * r + 1) + dx + r];
            if (space < 0.0f) continue;
            const long at = ((iy + r + dy) * tw + ix + r + dx) * c;
            float distance = 0.0f;
            for (long k = 0; k < c; ++k) distance += fabs(tile[at + k] - in[p * c + k]);
            const float weight = exp(distance * distance * color_coeff) * space;
            for (long k = 0; k < c; ++k) out[p * c + k] += tile[at + k] * weight;
            total += weight;
        }
    }
    for (long k = 0; k < c; ++k) out[p * c + k] /= total;
}

// ---- Otsu: a 256-bin histogram, every work-item counting a slice of its own --------------------
__kernel void histogram(__global const float* in, __global volatile uint* bins, const ulong count) {
    uint mine[256];
    for (int b = 0; b < 256; ++b) mine[b] = 0;
    for (size_t i = get_global_id(0); i < count; i += get_global_size(0)) {
        const float v = isnan(in[i]) ? 0.0f : clamp(in[i], 0.0f, 255.0f);
        ++mine[convert_int_rte(v)];
    }
    for (int b = 0; b < 256; ++b)
        if (mine[b]) atomic_add(&bins[b], mine[b]);
}

// ---- morphology: separable window minimum / maximum, replicated border; NaN propagates ------------
__kernel void morph(__global const float* in, __global float* out, const long h, const long w, const long c,
                    const long size, const int vertical, const int dilate) {
    SAMPLE_POSITION(w, c)
    float acc = 0.0f;
    for (long i = 0; i < size; ++i) {
        const long d = i - size / 2;
        const float v = sample(in, vertical ? y + d : y, vertical ? x : x + d, k, h, w, c, 1, 0.0f);
        if (i == 0 || isnan(v) || (dilate ? v > acc : v < acc)) acc = v;
    }
    out[i_] = acc;
}

// ---- Canny: gradient strength and thinning -----------------------------------------------------
__kernel void canny_magnitude(__global const float* gx, __global const float* gy, __global float* out,
                              const int l2) {
    const size_t i = get_global_id(0);
    out[i] = l2 ? sqrt(gx[i] * gx[i] + gy[i] * gy[i]) : fabs(gx[i]) + fabs(gy[i]);
}

// state: 0 no edge, 1 weak candidate, 2 strong edge. As edge/canny.cpp.
__kernel void canny_thin(__global const float* gx, __global const float* gy, __global const float* mag,
                         __global uchar* state, const long h, const long w, const float low, const float high) {
    const long i = (long)get_global_id(0);
    const long y = i / w, x = i % w;
    state[i] = 0;
    if (y == 0 || x == 0 || y + 1 >= h || x + 1 >= w) return;
    const float m = mag[i];
    if (m <= low) return;
    const float ax = fabs(gx[i]), ay = fabs(gy[i]);
    int peak;
    if (ay < ax * 0.41421356f) {
        peak = m > mag[i - 1] && m >= mag[i + 1];
    } else if (ay > ax * 2.41421356f) {
        peak = m > mag[i - w] && m >= mag[i + w];
    } else {
        const int s = (gx[i] < 0.0f) != (gy[i] < 0.0f) ? -1 : 1;
        const long up_left = s == 1 ? i - w - 1 : i - w + 1;
        const long down_right = s == 1 ? i + w + 1 : i + w - 1;
        peak = m > mag[up_left] && m >= mag[down_right];
    }
    if (peak) state[i] = m > high ? 2 : 1;
}

__kernel void canny_mask(__global const uchar* state, __global float* out) {
    const size_t i = get_global_id(0);
    out[i] = state[i] == 2 ? 255.0f : 0.0f;
}

// ---- corners (structure tensor) ----------------------------------------------------------------
__kernel void structure_products(__global const float* gx, __global const float* gy, __global float* a,
                                 __global float* b, __global float* c, const float unit) {
    const size_t i = get_global_id(0);
    const float x = gx[i] * unit, y = gy[i] * unit;
    a[i] = x * x;
    b[i] = y * y;
    c[i] = x * y;
}

__kernel void harris(__global const float* a, __global const float* b, __global const float* c,
                     __global float* out, const float k) {
    const size_t i = get_global_id(0);
    const float trace = a[i] + b[i];
    out[i] = a[i] * b[i] - c[i] * c[i] - trace * trace * k;
}

__kernel void shi_tomasi(__global const float* a, __global const float* b, __global const float* c,
                         __global float* out) {
    const size_t i = get_global_id(0);
    const float half_gap = (a[i] - b[i]) * 0.5f;
    const float root = sqrt(half_gap * half_gap + c[i] * c[i]);
    out[i] = (a[i] + b[i]) * 0.5f - root;
}

// ---- Hough voting and k-means: double arithmetic, as on the CPU --------------------------------
#ifdef COGNITIVE_FP64
// One work-item per pixel.
__kernel void hough_vote(__global const float* edges, __global volatile uint* acc, __global const double* cos_t,
                         __global const double* sin_t, const long w, const long n_theta, const long n_rho,
                         const long rho_max, const double resolution) {
    const long i = (long)get_global_id(0);
    if (!(edges[i] > 0.0f)) return;
    const double x = (double)(i % w), y = (double)(i / w);
    for (long t = 0; t < n_theta; ++t) {
        const double rho = x * cos_t[t] + y * sin_t[t];
        const long r = (long)round(rho / resolution) + rho_max;
        if (r >= 0 && r < n_rho) atomic_inc(&acc[t * n_rho + r]);
    }
}

// Two work-items per edge pixel: the centre on either side of it. votes: (x, y, ux, uy).
__kernel void circle_vote(__global const double* votes, __global volatile uint* acc, const long h, const long w,
                          const double radius) {
    const long i = (long)get_global_id(0);
    __global const double* v = votes + 4 * (i / 2);
    const double sign = (i % 2) == 0 ? 1.0 : -1.0;
    const double px = v[0] + sign * radius * v[2], py = v[1] + sign * radius * v[3];
    if (!isfinite(px) || !isfinite(py)) return;
    const long cx = (long)round(px), cy = (long)round(py);
    if (cx >= 0 && cy >= 0 && cx < w && cy < h) atomic_inc(&acc[cy * w + cx]);
}

__kernel void box5(__global const uint* in, __global uint* out, const long h, const long w, const int vertical) {
    const long i = (long)get_global_id(0);
    const long y = i / w, x = i % w;
    uint sum = 0;
    for (long d = -2; d <= 2; ++d) {
        const long yy = vertical ? y + d : y, xx = vertical ? x : x + d;
        if (yy >= 0 && xx >= 0 && yy < h && xx < w) sum += in[yy * w + xx];
    }
    out[i] = sum;
}

// Squared distance to one centre, summed like tensor::sum (double with Neumaier compensation).
float squared_distance(__global const float* p, __global const float* center, long c) {
    double acc = 0.0, comp = 0.0;
    for (long j = 0; j < c; ++j) {
        const float d = p[j] - center[j];
        const double v = (double)(d * d);
        const double t = acc + v;
        if (fabs(acc) >= fabs(v)) comp += (acc - t) + v;
        else comp += (v - t) + acc;
        acc = t;
    }
    const double r = acc + comp;
    return (float)(isfinite(r) ? r : acc);
}

__kernel void kmeans_seed(__global const float* in, __global const float* centers, __global float* nearest,
                          const long c, const long slot) {
    const long i = (long)get_global_id(0);
    const float d = squared_distance(in + i * c, centers + slot * c, c);
    if (slot == 0 || isnan(d) || (!isnan(nearest[i]) && d < nearest[i])) nearest[i] = d;
}

__kernel void kmeans_assign(__global const float* in, __global const float* centers, __global int* labels,
                            const long c, const long k) {
    const long i = (long)get_global_id(0);
    float best = squared_distance(in + i * c, centers, c);
    int best_at = 0;
    for (long s = 1; s < k; ++s) {
        const float d = squared_distance(in + i * c, centers + s * c, c);
        if (!isnan(best) && (isnan(d) || d < best)) { best = d; best_at = (int)s; }
    }
    labels[i] = best_at;
}
#endif

__kernel void kmeans_paint(__global const int* labels, __global const float* centers, __global float* out,
                           const long c) {
    const long i = (long)get_global_id(0);
    out[i] = centers[(long)labels[i / c] * c + i % c];
}

// ---- resampling (resize, warps) ----------------------------------------------------------------
// Taps along one axis, as in geometry/remap.cpp. method: nearest, bilinear, bicubic.
int make_taps(coord v, int method, long size, int mode, long* index, float* weight) {
    if (method == 0) {
        index[0] = border_index((long)floor(v + (coord)0.5), size, mode);
        weight[0] = 1.0f;
        return 1;
    }
    const coord base = floor(v);
    const float f = (float)(v - base);
    const long i0 = (long)base;
    if (method == 1) {
        index[0] = border_index(i0, size, mode);
        index[1] = border_index(i0 + 1, size, mode);
        weight[0] = 1.0f - f;
        weight[1] = f;
        return 2;
    }
    const float f2 = f * f, f3 = f2 * f;
    weight[0] = -0.5f * f3 + f2 - 0.5f * f;
    weight[1] = 1.5f * f3 - 2.5f * f2 + 1.0f;
    weight[2] = -1.5f * f3 + 2.0f * f2 + 0.5f * f;
    weight[3] = 0.5f * f3 - 0.5f * f2;
    for (int t = 0; t < 4; ++t) index[t] = border_index(i0 - 1 + t, size, mode);
    return 4;
}

__kernel void remap(__global const float* in, __global float* out, __global const coord* a, const int perspective,
                    const long h, const long w, const long c, const long out_w, const int method, const int mode,
                    const float value) {
    SAMPLE_POSITION(out_w, c)
    coord sx = (coord)x * a[0] + (coord)y * a[1] + a[2];
    coord sy = (coord)x * a[3] + (coord)y * a[4] + a[5];
    if (perspective) {
        const coord d = (coord)x * a[6] + (coord)y * a[7] + a[8];
        sx /= d;
        sy /= d;
    }
    if (!isfinite(sx) || !isfinite(sy) || fabs(sx) > (coord)1e9 || fabs(sy) > (coord)1e9) {
        out[i_] = value;
        return;
    }
    long ix[4], iy[4];
    float wx[4], wy[4];
    const int nx = make_taps(sx, method, w, mode, ix, wx), ny = make_taps(sy, method, h, mode, iy, wy);
    float acc = 0.0f;
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            const float wgt = wy[j] * wx[i];
            acc += wgt * ((iy[j] < 0 || ix[i] < 0) ? value : in[(iy[j] * w + ix[i]) * c + k]);
        }
    }
    out[i_] = acc;
}

// ---- video frames: 8-bit samples to float and back ---------------------------------------------
__kernel void bytes_to_float(__global const uchar* in, __global float* out, const ulong first) {
    const size_t i = get_global_id(0);
    out[first + i] = (float)in[i];
}

// Rounded (ties to even) and clamped, NaN is 0: as image::to_u8.
__kernel void float_to_bytes(__global const float* in, __global uchar* out) {
    const size_t i = get_global_id(0);
    out[i] = isnan(in[i]) ? (uchar)0 : (uchar)convert_int_rte(clamp(in[i], 0.0f, 255.0f));
}
