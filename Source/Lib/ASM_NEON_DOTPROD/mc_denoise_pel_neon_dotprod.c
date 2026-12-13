/*
 * Copyright (c) 2006, A.G.Balakhnin aka Fizick (MVTools)
 * Copyright (c) 2024-2026, Fredrik Mellbin (MVUtensils)
 * Copyright (c) 2026, Uranite
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */
// bit-identical to scalar reference in mc_denoise_pel.c

#include <arm_neon.h>
#include <stddef.h>
#include <stdint.h>

#include "mc_denoise.h"
#include "mc_denoise_simd.h"
#include "common_dsp_rtcd.h"

#if HAVE_NEON_DOTPROD
static inline uint32_t pel_minu(uint32_t a, uint32_t b) {
    return a < b ? a : b;
}

void svt_mcd_simd_reduce_row_u8_neon_dotprod(const uint8_t* src, uint32_t sstride, uint32_t src_w, uint32_t src_h,
                                             uint32_t y, uint32_t w2, uint32_t h2, int32_t rfilter, uint8_t* dst,
                                             uint8_t* tmp) {
    const uint32_t y0 = pel_minu(2u * y, src_h - 1u);
    const uint32_t y1 = pel_minu(2u * y + 1u, src_h - 1u);
    const uint8_t* r0 = src + (size_t)y0 * sstride;
    const uint8_t* r1 = src + (size_t)y1 * sstride;

    if (rfilter == 0) {
        static const uint8_t perm_lo[16] = {0, 1, 16, 17, 2, 3, 18, 19, 4, 5, 20, 21, 6, 7, 22, 23};
        const uint8x16_t     tbl         = vld1q_u8(perm_lo);
        const uint8x16_t     ones        = vdupq_n_u8(1);
        const uint32x4_t     two         = vdupq_n_u32(2);
        uint32_t             x           = 0;
        for (; x + 4u <= w2 && 2u * (x + 4u) <= src_w; x += 4u) {
            const uint8x16_t pair = vcombine_u8(vld1_u8(r0 + 2u * x), vld1_u8(r1 + 2u * x));
            const uint32x4_t s    = vshrq_n_u32(vdotq_u32(two, vqtbl1q_u8(pair, tbl), ones), 2);
            const uint16x4_t p16  = vmovn_u32(s);
            const uint8x8_t  p8   = vmovn_u16(vcombine_u16(p16, p16));
            dst[x + 0]            = vget_lane_u8(p8, 0);
            dst[x + 1]            = vget_lane_u8(p8, 1);
            dst[x + 2]            = vget_lane_u8(p8, 2);
            dst[x + 3]            = vget_lane_u8(p8, 3);
        }
        for (; x < w2; ++x) {
            const uint32_t x0 = pel_minu(2u * x, src_w - 1u);
            const uint32_t x1 = pel_minu(2u * x + 1u, src_w - 1u);
            dst[x]            = (uint8_t)(((uint32_t)r0[x0] + r0[x1] + r1[x0] + r1[x1] + 2u) >> 2);
        }
        return;
    }

    const uint32_t sw2 = w2 * 2u;
    if (rfilter == 1) {
        if (y == 0 || y + 1u >= h2) {
            uint32_t x = 0;
            for (; x + 16u <= src_w; x += 16u) {
                vst1q_u8(tmp + x, vrhaddq_u8(vld1q_u8(r0 + x), vld1q_u8(r1 + x)));
            }
            for (; x < src_w; ++x) {
                tmp[x] = (uint8_t)(((uint32_t)r0[x] + r1[x] + 1u) >> 1);
            }
        } else {
            const uint8_t*   rm1 = src + (size_t)(2u * y - 1u) * sstride;
            const uint8_t*   r2  = src + (size_t)pel_minu(2u * y + 2u, src_h - 1u) * sstride;
            const uint16x8_t c3  = vdupq_n_u16(3);
            const uint16x8_t c4  = vdupq_n_u16(4);
            uint32_t         x   = 0;
            for (; x + 8u <= src_w; x += 8u) {
                const uint16x8_t a03 = vaddl_u8(vld1_u8(rm1 + x), vld1_u8(r2 + x));
                const uint16x8_t a12 = vaddl_u8(vld1_u8(r0 + x), vld1_u8(r1 + x));
                const uint16x8_t s   = vaddq_u16(a03, vmulq_u16(a12, c3));
                vst1_u8(tmp + x, vmovn_u16(vshrq_n_u16(vaddq_u16(s, c4), 3)));
            }
            for (; x < src_w; ++x) {
                const uint32_t v = (uint32_t)rm1[x] + 3u * ((uint32_t)r0[x] + r1[x]) + r2[x];
                tmp[x]           = (uint8_t)((v + 4u) >> 3);
            }
        }
        for (uint32_t x = src_w; x < sw2; ++x) {
            tmp[x] = tmp[src_w - 1u];
        }
        dst[0]                         = (uint8_t)(((uint32_t)tmp[0] + tmp[1] + 1u) >> 1);
        static const uint8_t perm1[16] = {0, 1, 2, 3, 2, 3, 4, 5, 4, 5, 6, 7, 6, 7, 8, 9};
        static const uint8_t w1[16]    = {1, 3, 3, 1, 1, 3, 3, 1, 1, 3, 3, 1, 1, 3, 3, 1};
        const uint8x16_t     tbl1      = vld1q_u8(perm1);
        const uint8x16_t     wt1       = vld1q_u8(w1);
        const uint32x4_t     c4        = vdupq_n_u32(4);
        uint32_t             x         = 1u;
        for (; x + 4u < w2; x += 4u) {
            const uint8x16_t raw = vcombine_u8(vld1_u8(tmp + 2u * x - 1u), vld1_u8(tmp + 2u * x + 7u - 4u));
            (void)raw;
            const uint8x8_t  lo  = vld1_u8(tmp + 2u * x - 1u);
            const uint8x8_t  hi  = vld1_u8(tmp + 2u * x + 1u);
            const uint8x16_t buf = vcombine_u8(lo, vext_u8(lo, hi, 6));
            const uint32x4_t s   = vshrq_n_u32(vdotq_u32(c4, vqtbl1q_u8(buf, tbl1), wt1), 3);
            const uint16x4_t p16 = vmovn_u32(s);
            const uint8x8_t  p8  = vmovn_u16(vcombine_u16(p16, p16));
            dst[x + 0]           = vget_lane_u8(p8, 0);
            dst[x + 1]           = vget_lane_u8(p8, 1);
            dst[x + 2]           = vget_lane_u8(p8, 2);
            dst[x + 3]           = vget_lane_u8(p8, 3);
        }
        for (; x + 1u < w2; ++x) {
            const uint32_t v = (uint32_t)tmp[2u * x - 1u] + 3u * ((uint32_t)tmp[2u * x] + tmp[2u * x + 1u]) +
                tmp[2u * x + 2u];
            dst[x] = (uint8_t)((v + 4u) >> 3);
        }
        if (w2 > 1u) {
            const uint32_t last = (w2 - 1u) * 2u;
            dst[w2 - 1u]        = (uint8_t)(((uint32_t)tmp[last] + tmp[last + 1u] + 1u) >> 1);
        }
        return;
    }

    if (y == 0 || y + 1u >= h2) {
        uint32_t x = 0;
        for (; x + 16u <= src_w; x += 16u) {
            vst1q_u8(tmp + x, vrhaddq_u8(vld1q_u8(r0 + x), vld1q_u8(r1 + x)));
        }
        for (; x < src_w; ++x) {
            tmp[x] = (uint8_t)(((uint32_t)r0[x] + r1[x] + 1u) >> 1);
        }
    } else {
        const uint8_t*   rm2 = src + (size_t)(2u * y - 2u) * sstride;
        const uint8_t*   rm1 = src + (size_t)(2u * y - 1u) * sstride;
        const uint8_t*   r2  = src + (size_t)pel_minu(2u * y + 2u, src_h - 1u) * sstride;
        const uint8_t*   r3  = src + (size_t)pel_minu(2u * y + 3u, src_h - 1u) * sstride;
        const uint16x8_t c5  = vdupq_n_u16(5);
        const uint16x8_t c10 = vdupq_n_u16(10);
        const uint16x8_t c16 = vdupq_n_u16(16);
        uint32_t         x   = 0;
        for (; x + 8u <= src_w; x += 8u) {
            const uint16x8_t a05 = vaddl_u8(vld1_u8(rm2 + x), vld1_u8(r3 + x));
            const uint16x8_t a14 = vaddl_u8(vld1_u8(rm1 + x), vld1_u8(r2 + x));
            const uint16x8_t a23 = vaddl_u8(vld1_u8(r0 + x), vld1_u8(r1 + x));
            const uint16x8_t s   = vaddq_u16(vaddq_u16(a05, vmulq_u16(a14, c5)), vmulq_u16(a23, c10));
            vst1_u8(tmp + x, vmovn_u16(vshrq_n_u16(vaddq_u16(s, c16), 5)));
        }
        for (; x < src_w; ++x) {
            const uint32_t v = (uint32_t)rm2[x] + r3[x] + 5u * ((uint32_t)rm1[x] + r2[x]) +
                10u * ((uint32_t)r0[x] + r1[x]);
            tmp[x] = (uint8_t)((v + 16u) >> 5);
        }
    }
    for (uint32_t x = src_w; x < sw2; ++x) {
        tmp[x] = tmp[src_w - 1u];
    }
    dst[0]                          = (uint8_t)(((uint32_t)tmp[0] + tmp[1] + 1u) >> 1);
    static const uint8_t perm2a[16] = {0, 1, 2, 3, 2, 3, 4, 5, 4, 5, 6, 7, 6, 7, 8, 9};
    static const uint8_t perm2b[16] = {0, 1, 16, 16, 2, 3, 16, 16, 4, 5, 16, 16, 6, 7, 16, 16};
    static const uint8_t w2a[16]    = {1, 5, 10, 10, 1, 5, 10, 10, 1, 5, 10, 10, 1, 5, 10, 10};
    static const uint8_t w2b[16]    = {5, 1, 0, 0, 5, 1, 0, 0, 5, 1, 0, 0, 5, 1, 0, 0};
    const uint8x16_t     tbl2a      = vld1q_u8(perm2a);
    const uint8x16_t     tbl2b      = vld1q_u8(perm2b);
    const uint8x16_t     wt2a       = vld1q_u8(w2a);
    const uint8x16_t     wt2b       = vld1q_u8(w2b);
    const uint32x4_t     c16        = vdupq_n_u32(16);
    uint32_t             x          = 1u;
    for (; x + 4u < w2; x += 4u) {
        const uint8x8_t  v0  = vld1_u8(tmp + 2u * x - 2u);
        const uint8x8_t  v1  = vld1_u8(tmp + 2u * x + 2u);
        const uint8x16_t ba  = vcombine_u8(v0, vext_u8(v0, v1, 4));
        const uint8x16_t bb  = vcombine_u8(v1, vdup_n_u8(0));
        uint32x4_t       sum = vdotq_u32(c16, vqtbl1q_u8(ba, tbl2a), wt2a);
        sum                  = vdotq_u32(sum, vqtbl1q_u8(bb, tbl2b), wt2b);
        const uint16x4_t p16 = vmovn_u32(vshrq_n_u32(sum, 5));
        const uint8x8_t  p8  = vmovn_u16(vcombine_u16(p16, p16));
        dst[x + 0]           = vget_lane_u8(p8, 0);
        dst[x + 1]           = vget_lane_u8(p8, 1);
        dst[x + 2]           = vget_lane_u8(p8, 2);
        dst[x + 3]           = vget_lane_u8(p8, 3);
    }
    for (; x + 1u < w2; ++x) {
        const uint32_t v = (uint32_t)tmp[2u * x - 2u] + tmp[2u * x + 3u] +
            5u * ((uint32_t)tmp[2u * x - 1u] + tmp[2u * x + 2u]) + 10u * ((uint32_t)tmp[2u * x] + tmp[2u * x + 1u]);
        dst[x] = (uint8_t)((v + 16u) >> 5);
    }
    if (w2 > 1u) {
        const uint32_t last = (w2 - 1u) * 2u;
        dst[w2 - 1u]        = (uint8_t)(((uint32_t)tmp[last] + tmp[last + 1u] + 1u) >> 1);
    }
}
#endif // HAVE_NEON_DOTPROD
