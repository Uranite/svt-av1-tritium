/*
 * MIT License
 *
 * Copyright (c) 2020, Holy Wu (VapourSynth-CAS)
 * Copyright (c) 2026, Uranite
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "mc_denoise_cas.h"
#include "mc_denoise_internal.h"
#include "common_dsp_rtcd.h"

static inline int32_t cas_min2(int32_t a, int32_t b) {
    return a < b ? a : b;
}

static inline int32_t cas_max2(int32_t a, int32_t b) {
    return a > b ? a : b;
}

static inline float cas_sharpen_scalar(int32_t a, int32_t b, int32_t c, int32_t d, int32_t e, int32_t f, int32_t g,
                                       int32_t h, int32_t i, float sharp_weight, int32_t limit) {
    int32_t mn  = cas_min2(cas_min2(cas_min2(d, e), cas_min2(f, b)), h);
    int32_t mn2 = cas_min2(cas_min2(cas_min2(mn, a), cas_min2(c, g)), i);
    mn += mn2;

    int32_t mx  = cas_max2(cas_max2(cas_max2(d, e), cas_max2(f, b)), h);
    int32_t mx2 = cas_max2(cas_max2(cas_max2(mx, a), cas_max2(c, g)), i);
    mx += mx2;

    float amp = 0.0f;
    if (mx > 0) {
        amp = (float)cas_min2(mn, limit - mx) / (float)mx;
        if (amp < 0.0f) {
            amp = 0.0f;
        } else if (amp > 1.0f) {
            amp = 1.0f;
        }
        amp = sqrtf(amp);
    }

    const float w   = amp * sharp_weight;
    const float num = (float)((b + d) + (f + h)) * w + (float)e;
    const float den = 4.0f * w + 1.0f;
    return num / den;
}

static inline int32_t cas_round_clamp(float v, int32_t peak) {
    int32_t iv = (int32_t)(v + 0.5f);
    if (iv < 0) {
        return 0;
    }
    if (iv > peak) {
        return peak;
    }
    return iv;
}

void svt_mcd_simd_cas_row_u8_c(const uint8_t* above, const uint8_t* cur, const uint8_t* below, uint8_t* dst,
                               uint32_t width, float sharp_weight, int32_t limit, int32_t peak) {
    for (uint32_t x = 1; x + 1 < width; ++x) {
        const float r = cas_sharpen_scalar(above[x - 1],
                                           above[x],
                                           above[x + 1],
                                           cur[x - 1],
                                           cur[x],
                                           cur[x + 1],
                                           below[x - 1],
                                           below[x],
                                           below[x + 1],
                                           sharp_weight,
                                           limit);
        dst[x]        = (uint8_t)cas_round_clamp(r, peak);
    }
}

void svt_mcd_simd_cas_row_u16_c(const uint16_t* above, const uint16_t* cur, const uint16_t* below, uint16_t* dst,
                                uint32_t width, float sharp_weight, int32_t limit, int32_t peak) {
    for (uint32_t x = 1; x + 1 < width; ++x) {
        const float r = cas_sharpen_scalar(above[x - 1],
                                           above[x],
                                           above[x + 1],
                                           cur[x - 1],
                                           cur[x],
                                           cur[x + 1],
                                           below[x - 1],
                                           below[x],
                                           below[x + 1],
                                           sharp_weight,
                                           limit);
        dst[x]        = (uint16_t)cas_round_clamp(r, peak);
    }
}

typedef struct McdCasStripeCtx {
    const McdPlane* src;
    McdPlane*       dst;
    float           sharp_weight;
    int32_t         peak;
    int32_t         limit;
} McdCasStripeCtx;

static void mcd_cas_row_worker(void* arg, uint32_t y_start, uint32_t y_end, uint32_t worker_id) {
    (void)worker_id;
    const McdCasStripeCtx* c            = (const McdCasStripeCtx*)arg;
    const McdPlane*        src          = c->src;
    McdPlane*              dst          = c->dst;
    const uint32_t         w            = src->w;
    const uint32_t         h            = src->h;
    const float            sharp_weight = c->sharp_weight;
    const int32_t          peak         = c->peak;
    const int32_t          limit        = c->limit;

    if (!src->highbd) {
        const uint8_t* sp = (const uint8_t*)src->data;
        uint8_t*       dp = (uint8_t*)dst->data;
        for (uint32_t y = y_start; y < y_end; ++y) {
            const uint8_t* cur   = sp + (size_t)y * src->stride;
            const uint8_t* above = (y == 0) ? (cur + src->stride) : (cur - src->stride);
            const uint8_t* below = (y + 1 == h) ? (cur - src->stride) : (cur + src->stride);
            uint8_t*       out   = dp + (size_t)y * dst->stride;

            out[0] = (uint8_t)cas_round_clamp(cas_sharpen_scalar(above[1],
                                                                 above[0],
                                                                 above[1],
                                                                 cur[1],
                                                                 cur[0],
                                                                 cur[1],
                                                                 below[1],
                                                                 below[0],
                                                                 below[1],
                                                                 sharp_weight,
                                                                 limit),
                                              peak);
            svt_mcd_simd_cas_row_u8(above, cur, below, out, w, sharp_weight, limit, peak);
            out[w - 1] = (uint8_t)cas_round_clamp(cas_sharpen_scalar(above[w - 2],
                                                                     above[w - 1],
                                                                     above[w - 2],
                                                                     cur[w - 2],
                                                                     cur[w - 1],
                                                                     cur[w - 2],
                                                                     below[w - 2],
                                                                     below[w - 1],
                                                                     below[w - 2],
                                                                     sharp_weight,
                                                                     limit),
                                                  peak);
        }
    } else {
        const uint16_t* sp = (const uint16_t*)src->data;
        uint16_t*       dp = (uint16_t*)dst->data;
        for (uint32_t y = y_start; y < y_end; ++y) {
            const uint16_t* cur   = sp + (size_t)y * src->stride;
            const uint16_t* above = (y == 0) ? (cur + src->stride) : (cur - src->stride);
            const uint16_t* below = (y + 1 == h) ? (cur - src->stride) : (cur + src->stride);
            uint16_t*       out   = dp + (size_t)y * dst->stride;

            out[0] = (uint16_t)cas_round_clamp(cas_sharpen_scalar(above[1],
                                                                  above[0],
                                                                  above[1],
                                                                  cur[1],
                                                                  cur[0],
                                                                  cur[1],
                                                                  below[1],
                                                                  below[0],
                                                                  below[1],
                                                                  sharp_weight,
                                                                  limit),
                                               peak);
            svt_mcd_simd_cas_row_u16(above, cur, below, out, w, sharp_weight, limit, peak);
            out[w - 1] = (uint16_t)cas_round_clamp(cas_sharpen_scalar(above[w - 2],
                                                                      above[w - 1],
                                                                      above[w - 2],
                                                                      cur[w - 2],
                                                                      cur[w - 1],
                                                                      cur[w - 2],
                                                                      below[w - 2],
                                                                      below[w - 1],
                                                                      below[w - 2],
                                                                      sharp_weight,
                                                                      limit),
                                                   peak);
        }
    }
}

int svt_mcd_cas_plane_pool(const McdPlane* src, McdPlane* dst, float sharpness, uint32_t bitdepth, McdPool* workers) {
    if (!src || !dst || !src->data || !dst->data || src->w != dst->w || src->h != dst->h ||
        src->highbd != dst->highbd) {
        return MCD_ERR_PARAM;
    }
    if (bitdepth < 8 || bitdepth > 16 || !(sharpness >= 0.0f && sharpness <= 1.0f)) {
        return MCD_ERR_PARAM;
    }
    const uint32_t w = src->w;
    const uint32_t h = src->h;
    if (w < 3 || h < 3) {
        const size_t esz = src->highbd ? sizeof(uint16_t) : sizeof(uint8_t);
        for (uint32_t y = 0; y < h; ++y) {
            memcpy((uint8_t*)dst->data + (size_t)y * dst->stride * esz,
                   (const uint8_t*)src->data + (size_t)y * src->stride * esz,
                   (size_t)w * esz);
        }
        return MCD_SUCCESS;
    }

    McdCasStripeCtx c;
    c.src          = src;
    c.dst          = dst;
    c.sharp_weight = -1.0f / (16.0f + sharpness * (5.0f - 16.0f));
    c.peak         = (1 << bitdepth) - 1;
    c.limit        = (1 << (bitdepth + 1)) - 1;
    if (workers && h >= 64u) {
        svt_mcd_pool_parallel_for(workers, h, 32u, mcd_cas_row_worker, &c);
    } else {
        mcd_cas_row_worker(&c, 0u, h, 0u);
    }
    return MCD_SUCCESS;
}

int svt_mcd_cas_plane(const McdPlane* src, McdPlane* dst, float sharpness, uint32_t bitdepth) {
    return svt_mcd_cas_plane_pool(src, dst, sharpness, bitdepth, NULL);
}
