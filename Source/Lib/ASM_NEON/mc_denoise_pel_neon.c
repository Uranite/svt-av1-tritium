/*
 * Copyright (c) 2006, A.G.Balakhnin aka Fizick (MVTools)
 * Copyright (c) 2024-2026, Fredrik Mellbin (MVUtensils)
 * Copyright (c) 2026, Uranite
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */
// bit-identical to scalar reference in mc_denoise_pel.c

#include <arm_neon.h>
#include <string.h>

#include "mc_denoise.h"
#include "mc_denoise_simd.h"
#include "common_dsp_rtcd.h"

static inline uint32_t pel_minu(uint32_t a, uint32_t b) {
    return a < b ? a : b;
}

void svt_mcd_simd_reduce_row_u8_neon(const uint8_t* src, uint32_t sstride, uint32_t src_w, uint32_t src_h, uint32_t y,
                                     uint32_t w2, uint32_t h2, int32_t rfilter, uint8_t* dst, uint8_t* tmp) {
    const uint32_t y0 = pel_minu(2u * y, src_h - 1u);
    const uint32_t y1 = pel_minu(2u * y + 1u, src_h - 1u);
    const uint8_t* r0 = src + (size_t)y0 * sstride;
    const uint8_t* r1 = src + (size_t)y1 * sstride;

    if (rfilter == 0) {
        const uint16x8_t two = vdupq_n_u16(2);
        uint32_t         x   = 0;
        for (; x + 8u <= w2 && 2u * (x + 8u) <= src_w; x += 8u) {
            const uint8x8x2_t d0 = vld2_u8(r0 + 2u * x);
            const uint8x8x2_t d1 = vld2_u8(r1 + 2u * x);
            const uint16x8_t  a  = vaddl_u8(d0.val[0], d0.val[1]);
            const uint16x8_t  b  = vaddl_u8(d1.val[0], d1.val[1]);
            const uint16x8_t  s  = vshrq_n_u16(vaddq_u16(vaddq_u16(a, b), two), 2);
            vst1_u8(dst + x, vmovn_u16(s));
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
        dst[0]              = (uint8_t)(((uint32_t)tmp[0] + tmp[1] + 1u) >> 1);
        uint32_t         x  = 1u;
        const uint16x8_t c3 = vdupq_n_u16(3);
        const uint16x8_t c4 = vdupq_n_u16(4);
        for (; x + 8u < w2; x += 8u) {
            const uint8x8x2_t p0 = vld2_u8(tmp + 2u * x - 1u);
            const uint8x8x2_t p1 = vld2_u8(tmp + 2u * x + 1u);
            const uint16x8_t  s  = vaddq_u16(vaddl_u8(p0.val[0], p1.val[1]),
                                             vmulq_u16(vaddl_u8(p0.val[1], p1.val[0]), c3));
            vst1_u8(dst + x, vmovn_u16(vshrq_n_u16(vaddq_u16(s, c4), 3)));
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
    dst[0]               = (uint8_t)(((uint32_t)tmp[0] + tmp[1] + 1u) >> 1);
    uint32_t         x   = 1u;
    const uint16x8_t c5  = vdupq_n_u16(5);
    const uint16x8_t c10 = vdupq_n_u16(10);
    const uint16x8_t c16 = vdupq_n_u16(16);
    for (; x + 8u < w2; x += 8u) {
        const uint8x8x2_t p0  = vld2_u8(tmp + 2u * x - 2u);
        const uint8x8x2_t p1  = vld2_u8(tmp + 2u * x);
        const uint8x8x2_t p2  = vld2_u8(tmp + 2u * x + 2u);
        const uint16x8_t  a05 = vaddl_u8(p0.val[0], p2.val[1]);
        const uint16x8_t  a14 = vaddl_u8(p0.val[1], p2.val[0]);
        const uint16x8_t  a23 = vaddl_u8(p1.val[0], p1.val[1]);
        const uint16x8_t  s   = vaddq_u16(vaddq_u16(a05, vmulq_u16(a14, c5)), vmulq_u16(a23, c10));
        vst1_u8(dst + x, vmovn_u16(vshrq_n_u16(vaddq_u16(s, c16), 5)));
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

void svt_mcd_simd_reduce_row_u16_neon(const uint16_t* src, uint32_t sstride, uint32_t src_w, uint32_t src_h, uint32_t y,
                                      uint32_t w2, uint32_t h2, int32_t rfilter, uint16_t* dst, uint16_t* tmp) {
    const uint32_t  y0 = pel_minu(2u * y, src_h - 1u);
    const uint32_t  y1 = pel_minu(2u * y + 1u, src_h - 1u);
    const uint16_t* r0 = src + (size_t)y0 * sstride;
    const uint16_t* r1 = src + (size_t)y1 * sstride;

    if (rfilter == 0) {
        const uint32x4_t c2 = vdupq_n_u32(2);
        uint32_t         x  = 0;
        for (; x + 4u <= w2 && 2u * (x + 4u) <= src_w; x += 4u) {
            const uint16x4x2_t d0 = vld2_u16(r0 + 2u * x);
            const uint16x4x2_t d1 = vld2_u16(r1 + 2u * x);
            const uint32x4_t   a  = vaddl_u16(d0.val[0], d0.val[1]);
            const uint32x4_t   b  = vaddl_u16(d1.val[0], d1.val[1]);
            const uint32x4_t   s  = vshrq_n_u32(vaddq_u32(vaddq_u32(a, b), c2), 2);
            vst1_u16(dst + x, vmovn_u32(s));
        }
        for (; x < w2; ++x) {
            const uint32_t x0 = pel_minu(2u * x, src_w - 1u);
            const uint32_t x1 = pel_minu(2u * x + 1u, src_w - 1u);
            dst[x]            = (uint16_t)(((uint32_t)r0[x0] + r0[x1] + r1[x0] + r1[x1] + 2u) >> 2);
        }
        return;
    }

    const uint32_t sw2 = w2 * 2u;
    if (rfilter == 1) {
        if (y == 0 || y + 1u >= h2) {
            uint32_t x = 0;
            for (; x + 8u <= src_w; x += 8u) {
                vst1q_u16(tmp + x, vrhaddq_u16(vld1q_u16(r0 + x), vld1q_u16(r1 + x)));
            }
            for (; x < src_w; ++x) {
                tmp[x] = (uint16_t)(((uint32_t)r0[x] + r1[x] + 1u) >> 1);
            }
        } else {
            const uint16_t*  rm1 = src + (size_t)(2u * y - 1u) * sstride;
            const uint16_t*  r2  = src + (size_t)pel_minu(2u * y + 2u, src_h - 1u) * sstride;
            const uint32x4_t c3  = vdupq_n_u32(3);
            const uint32x4_t c4  = vdupq_n_u32(4);
            uint32_t         x   = 0;
            for (; x + 4u <= src_w; x += 4u) {
                const uint32x4_t a03 = vaddl_u16(vld1_u16(rm1 + x), vld1_u16(r2 + x));
                const uint32x4_t a12 = vaddl_u16(vld1_u16(r0 + x), vld1_u16(r1 + x));
                const uint32x4_t s   = vaddq_u32(a03, vmulq_u32(a12, c3));
                vst1_u16(tmp + x, vmovn_u32(vshrq_n_u32(vaddq_u32(s, c4), 3)));
            }
            for (; x < src_w; ++x) {
                const uint32_t v = (uint32_t)rm1[x] + 3u * ((uint32_t)r0[x] + r1[x]) + r2[x];
                tmp[x]           = (uint16_t)((v + 4u) >> 3);
            }
        }
        for (uint32_t x = src_w; x < sw2; ++x) {
            tmp[x] = tmp[src_w - 1u];
        }
        dst[0]              = (uint16_t)(((uint32_t)tmp[0] + tmp[1] + 1u) >> 1);
        uint32_t         x  = 1u;
        const uint32x4_t c3 = vdupq_n_u32(3);
        const uint32x4_t c4 = vdupq_n_u32(4);
        for (; x + 4u < w2; x += 4u) {
            const uint16x4x2_t p0 = vld2_u16(tmp + 2u * x - 1u);
            const uint16x4x2_t p1 = vld2_u16(tmp + 2u * x + 1u);
            const uint32x4_t   s  = vaddq_u32(vaddl_u16(p0.val[0], p1.val[1]),
                                              vmulq_u32(vaddl_u16(p0.val[1], p1.val[0]), c3));
            vst1_u16(dst + x, vmovn_u32(vshrq_n_u32(vaddq_u32(s, c4), 3)));
        }
        for (; x + 1u < w2; ++x) {
            const uint32_t v = (uint32_t)tmp[2u * x - 1u] + 3u * ((uint32_t)tmp[2u * x] + tmp[2u * x + 1u]) +
                tmp[2u * x + 2u];
            dst[x] = (uint16_t)((v + 4u) >> 3);
        }
        if (w2 > 1u) {
            const uint32_t last = (w2 - 1u) * 2u;
            dst[w2 - 1u]        = (uint16_t)(((uint32_t)tmp[last] + tmp[last + 1u] + 1u) >> 1);
        }
        return;
    }

    if (y == 0 || y + 1u >= h2) {
        uint32_t x = 0;
        for (; x + 8u <= src_w; x += 8u) {
            vst1q_u16(tmp + x, vrhaddq_u16(vld1q_u16(r0 + x), vld1q_u16(r1 + x)));
        }
        for (; x < src_w; ++x) {
            tmp[x] = (uint16_t)(((uint32_t)r0[x] + r1[x] + 1u) >> 1);
        }
    } else {
        const uint16_t*  rm2 = src + (size_t)(2u * y - 2u) * sstride;
        const uint16_t*  rm1 = src + (size_t)(2u * y - 1u) * sstride;
        const uint16_t*  r2  = src + (size_t)pel_minu(2u * y + 2u, src_h - 1u) * sstride;
        const uint16_t*  r3  = src + (size_t)pel_minu(2u * y + 3u, src_h - 1u) * sstride;
        const uint32x4_t c5  = vdupq_n_u32(5);
        const uint32x4_t c10 = vdupq_n_u32(10);
        const uint32x4_t c16 = vdupq_n_u32(16);
        uint32_t         x   = 0;
        for (; x + 4u <= src_w; x += 4u) {
            const uint32x4_t a05 = vaddl_u16(vld1_u16(rm2 + x), vld1_u16(r3 + x));
            const uint32x4_t a14 = vaddl_u16(vld1_u16(rm1 + x), vld1_u16(r2 + x));
            const uint32x4_t a23 = vaddl_u16(vld1_u16(r0 + x), vld1_u16(r1 + x));
            const uint32x4_t s   = vaddq_u32(vaddq_u32(a05, vmulq_u32(a14, c5)), vmulq_u32(a23, c10));
            vst1_u16(tmp + x, vmovn_u32(vshrq_n_u32(vaddq_u32(s, c16), 5)));
        }
        for (; x < src_w; ++x) {
            const uint32_t v = (uint32_t)rm2[x] + r3[x] + 5u * ((uint32_t)rm1[x] + r2[x]) +
                10u * ((uint32_t)r0[x] + r1[x]);
            tmp[x] = (uint16_t)((v + 16u) >> 5);
        }
    }
    for (uint32_t x = src_w; x < sw2; ++x) {
        tmp[x] = tmp[src_w - 1u];
    }
    dst[0]               = (uint16_t)(((uint32_t)tmp[0] + tmp[1] + 1u) >> 1);
    uint32_t         x   = 1u;
    const uint32x4_t c5  = vdupq_n_u32(5);
    const uint32x4_t c10 = vdupq_n_u32(10);
    const uint32x4_t c16 = vdupq_n_u32(16);
    for (; x + 4u < w2; x += 4u) {
        const uint16x4x2_t p0  = vld2_u16(tmp + 2u * x - 2u);
        const uint16x4x2_t p1  = vld2_u16(tmp + 2u * x);
        const uint16x4x2_t p2  = vld2_u16(tmp + 2u * x + 2u);
        const uint32x4_t   a05 = vaddl_u16(p0.val[0], p2.val[1]);
        const uint32x4_t   a14 = vaddl_u16(p0.val[1], p2.val[0]);
        const uint32x4_t   a23 = vaddl_u16(p1.val[0], p1.val[1]);
        const uint32x4_t   s   = vaddq_u32(vaddq_u32(a05, vmulq_u32(a14, c5)), vmulq_u32(a23, c10));
        vst1_u16(dst + x, vmovn_u32(vshrq_n_u32(vaddq_u32(s, c16), 5)));
    }
    for (; x + 1u < w2; ++x) {
        const uint32_t v = (uint32_t)tmp[2u * x - 2u] + tmp[2u * x + 3u] +
            5u * ((uint32_t)tmp[2u * x - 1u] + tmp[2u * x + 2u]) + 10u * ((uint32_t)tmp[2u * x] + tmp[2u * x + 1u]);
        dst[x] = (uint16_t)((v + 16u) >> 5);
    }
    if (w2 > 1u) {
        const uint32_t last = (w2 - 1u) * 2u;
        dst[w2 - 1u]        = (uint16_t)(((uint32_t)tmp[last] + tmp[last + 1u] + 1u) >> 1);
    }
}

void svt_mcd_simd_pel_refine_u8_neon(const uint8_t* src, uint32_t sstride, uint32_t tw, uint32_t th, uint8_t* dst,
                                     uint32_t dstride, uint32_t maxval, int32_t mode) {
    const int32_t imax = (int32_t)maxval;
    if (maxval < 255u) {
        svt_mcd_simd_pel_refine_u8_c(src, sstride, tw, th, dst, dstride, maxval, mode);
        return;
    }

    switch (mode) {
    case MCD_PEL_BILIN_H:
        for (uint32_t y = 0; y < th; ++y) {
            const uint8_t* s = src + (size_t)y * sstride;
            uint8_t*       d = dst + (size_t)y * dstride;
            uint32_t       x = 0;
            for (; x + 16u < tw; x += 16u) {
                vst1q_u8(d + x, vrhaddq_u8(vld1q_u8(s + x), vld1q_u8(s + x + 1u)));
            }
            for (; x + 1u < tw; ++x) {
                d[x] = (uint8_t)(((uint32_t)s[x] + s[x + 1u] + 1u) >> 1);
            }
            d[tw - 1u] = s[tw - 1u];
        }
        break;
    case MCD_PEL_BILIN_V:
        for (uint32_t y = 0; y + 1u < th; ++y) {
            const uint8_t* s0 = src + (size_t)y * sstride;
            const uint8_t* s1 = src + (size_t)(y + 1u) * sstride;
            uint8_t*       d  = dst + (size_t)y * dstride;
            uint32_t       x  = 0;
            for (; x + 16u <= tw; x += 16u) {
                vst1q_u8(d + x, vrhaddq_u8(vld1q_u8(s0 + x), vld1q_u8(s1 + x)));
            }
            for (; x < tw; ++x) {
                d[x] = (uint8_t)(((uint32_t)s0[x] + s1[x] + 1u) >> 1);
            }
        }
        memcpy(dst + (size_t)(th - 1u) * dstride, src + (size_t)(th - 1u) * sstride, tw);
        break;
    case MCD_PEL_BILIN_D: {
        const uint16x8_t c2 = vdupq_n_u16(2);
        for (uint32_t y = 0; y + 1u < th; ++y) {
            const uint8_t* s0 = src + (size_t)y * sstride;
            const uint8_t* s1 = src + (size_t)(y + 1u) * sstride;
            uint8_t*       d  = dst + (size_t)y * dstride;
            uint32_t       x  = 0;
            for (; x + 8u < tw; x += 8u) {
                const uint16x8_t a = vaddl_u8(vld1_u8(s0 + x), vld1_u8(s0 + x + 1u));
                const uint16x8_t b = vaddl_u8(vld1_u8(s1 + x), vld1_u8(s1 + x + 1u));
                vst1_u8(d + x, vmovn_u16(vshrq_n_u16(vaddq_u16(vaddq_u16(a, b), c2), 2)));
            }
            for (; x + 1u < tw; ++x) {
                d[x] = (uint8_t)(((uint32_t)s0[x] + s0[x + 1u] + s1[x] + s1[x + 1u] + 2u) >> 2);
            }
            d[tw - 1u] = (uint8_t)(((uint32_t)s0[tw - 1u] + s1[tw - 1u] + 1u) >> 1);
        }
        {
            const uint8_t* s0 = src + (size_t)(th - 1u) * sstride;
            uint8_t*       d  = dst + (size_t)(th - 1u) * dstride;
            for (uint32_t x = 0; x + 1u < tw; ++x) {
                d[x] = (uint8_t)(((uint32_t)s0[x] + s0[x + 1u] + 1u) >> 1);
            }
            d[tw - 1u] = s0[tw - 1u];
        }
        break;
    }
    case MCD_PEL_BICUB_H: {
        const int16x8_t c9 = vdupq_n_s16(9);
        const int16x8_t c8 = vdupq_n_s16(8);
        for (uint32_t y = 0; y < th; ++y) {
            const uint8_t* s = src + (size_t)y * sstride;
            uint8_t*       d = dst + (size_t)y * dstride;
            if (tw <= 4u) {
                for (uint32_t x = 0; x + 1u < tw; ++x) {
                    d[x] = (uint8_t)(((uint32_t)s[x] + s[x + 1u] + 1u) >> 1);
                }
                d[tw - 1u] = s[tw - 1u];
            } else {
                d[0]       = (uint8_t)(((uint32_t)s[0] + s[1] + 1u) >> 1);
                uint32_t x = 1u;
                for (; x + 8u <= tw - 3u; x += 8u) {
                    const int16x8_t s03 = vreinterpretq_s16_u16(vaddl_u8(vld1_u8(s + x - 1u), vld1_u8(s + x + 2u)));
                    const int16x8_t s12 = vreinterpretq_s16_u16(vaddl_u8(vld1_u8(s + x), vld1_u8(s + x + 1u)));
                    const int16x8_t t   = vsubq_s16(vmulq_s16(s12, c9), s03);
                    vst1_u8(d + x, vqmovun_s16(vshrq_n_s16(vaddq_s16(t, c8), 4)));
                }
                for (; x < tw - 3u; ++x) {
                    const int32_t v = (-(int32_t)s[x - 1u] - (int32_t)s[x + 2u] +
                                       9 * ((int32_t)s[x] + (int32_t)s[x + 1u]) + 8) >>
                        4;
                    d[x] = (uint8_t)mcd_simd_clampi(v, 0, imax);
                }
                for (; x + 1u < tw; ++x) {
                    d[x] = (uint8_t)(((uint32_t)s[x] + s[x + 1u] + 1u) >> 1);
                }
                d[tw - 1u] = s[tw - 1u];
            }
        }
        break;
    }
    case MCD_PEL_BICUB_V: {
        const int16x8_t c9 = vdupq_n_s16(9);
        const int16x8_t c8 = vdupq_n_s16(8);
        for (uint32_t y = 0; y < th; ++y) {
            uint8_t* d = dst + (size_t)y * dstride;
            if (y + 1u == th) {
                memcpy(d, src + (size_t)y * sstride, tw);
            } else if (y < 1u || y + 3u >= th) {
                const uint8_t* s0 = src + (size_t)y * sstride;
                const uint8_t* s1 = src + (size_t)(y + 1u) * sstride;
                uint32_t       x  = 0;
                for (; x + 16u <= tw; x += 16u) {
                    vst1q_u8(d + x, vrhaddq_u8(vld1q_u8(s0 + x), vld1q_u8(s1 + x)));
                }
                for (; x < tw; ++x) {
                    d[x] = (uint8_t)(((uint32_t)s0[x] + s1[x] + 1u) >> 1);
                }
            } else {
                const uint8_t* r0 = src + (size_t)(y - 1u) * sstride;
                const uint8_t* r1 = src + (size_t)y * sstride;
                const uint8_t* r2 = src + (size_t)(y + 1u) * sstride;
                const uint8_t* r3 = src + (size_t)(y + 2u) * sstride;
                uint32_t       x  = 0;
                for (; x + 8u <= tw; x += 8u) {
                    const int16x8_t s03 = vreinterpretq_s16_u16(vaddl_u8(vld1_u8(r0 + x), vld1_u8(r3 + x)));
                    const int16x8_t s12 = vreinterpretq_s16_u16(vaddl_u8(vld1_u8(r1 + x), vld1_u8(r2 + x)));
                    const int16x8_t t   = vsubq_s16(vmulq_s16(s12, c9), s03);
                    vst1_u8(d + x, vqmovun_s16(vshrq_n_s16(vaddq_s16(t, c8), 4)));
                }
                for (; x < tw; ++x) {
                    const int32_t v = (-(int32_t)r0[x] - (int32_t)r3[x] + 9 * ((int32_t)r1[x] + (int32_t)r2[x]) + 8) >>
                        4;
                    d[x] = (uint8_t)mcd_simd_clampi(v, 0, imax);
                }
            }
        }
        break;
    }
    case MCD_PEL_WIENER_H: {
        const int16x8_t c20 = vdupq_n_s16(20);
        const int16x8_t cm5 = vdupq_n_s16(-5);
        const int16x8_t c16 = vdupq_n_s16(16);
        for (uint32_t y = 0; y < th; ++y) {
            const uint8_t* s = src + (size_t)y * sstride;
            uint8_t*       d = dst + (size_t)y * dstride;
            if (tw <= 6u) {
                for (uint32_t x = 0; x + 1u < tw; ++x) {
                    d[x] = (uint8_t)(((uint32_t)s[x] + s[x + 1u] + 1u) >> 1);
                }
                d[tw - 1u] = s[tw - 1u];
            } else {
                d[0]       = (uint8_t)(((uint32_t)s[0] + s[1] + 1u) >> 1);
                d[1]       = (uint8_t)(((uint32_t)s[1] + s[2] + 1u) >> 1);
                uint32_t x = 2u;
                for (; x + 8u <= tw - 4u; x += 8u) {
                    const int16x8_t s05 = vreinterpretq_s16_u16(vaddl_u8(vld1_u8(s + x - 2u), vld1_u8(s + x + 3u)));
                    const int16x8_t s14 = vreinterpretq_s16_u16(vaddl_u8(vld1_u8(s + x - 1u), vld1_u8(s + x + 2u)));
                    const int16x8_t s23 = vreinterpretq_s16_u16(vaddl_u8(vld1_u8(s + x), vld1_u8(s + x + 1u)));
                    const int16x8_t t   = vaddq_s16(vaddq_s16(s05, vmulq_s16(s23, c20)), vmulq_s16(s14, cm5));
                    vst1_u8(d + x, vqmovun_s16(vshrq_n_s16(vaddq_s16(t, c16), 5)));
                }
                for (; x < tw - 4u; ++x) {
                    const int32_t v = ((int32_t)s[x - 2u] - 5 * (int32_t)s[x - 1u] +
                                       20 * ((int32_t)s[x] + (int32_t)s[x + 1u]) - 5 * (int32_t)s[x + 2u] +
                                       (int32_t)s[x + 3u] + 16) >>
                        5;
                    d[x] = (uint8_t)mcd_simd_clampi(v, 0, imax);
                }
                for (; x + 1u < tw; ++x) {
                    d[x] = (uint8_t)(((uint32_t)s[x] + s[x + 1u] + 1u) >> 1);
                }
                d[tw - 1u] = s[tw - 1u];
            }
        }
        break;
    }
    case MCD_PEL_WIENER_V:
    default: {
        const int16x8_t c20 = vdupq_n_s16(20);
        const int16x8_t cm5 = vdupq_n_s16(-5);
        const int16x8_t c16 = vdupq_n_s16(16);
        for (uint32_t y = 0; y < th; ++y) {
            uint8_t* d = dst + (size_t)y * dstride;
            if (y + 1u == th) {
                memcpy(d, src + (size_t)y * sstride, tw);
            } else if (y < 2u || y + 4u >= th) {
                const uint8_t* s0 = src + (size_t)y * sstride;
                const uint8_t* s1 = src + (size_t)(y + 1u) * sstride;
                uint32_t       x  = 0;
                for (; x + 16u <= tw; x += 16u) {
                    vst1q_u8(d + x, vrhaddq_u8(vld1q_u8(s0 + x), vld1q_u8(s1 + x)));
                }
                for (; x < tw; ++x) {
                    d[x] = (uint8_t)(((uint32_t)s0[x] + s1[x] + 1u) >> 1);
                }
            } else {
                const uint8_t* r0 = src + (size_t)(y - 2u) * sstride;
                const uint8_t* r1 = src + (size_t)(y - 1u) * sstride;
                const uint8_t* r2 = src + (size_t)y * sstride;
                const uint8_t* r3 = src + (size_t)(y + 1u) * sstride;
                const uint8_t* r4 = src + (size_t)(y + 2u) * sstride;
                const uint8_t* r5 = src + (size_t)(y + 3u) * sstride;
                uint32_t       x  = 0;
                for (; x + 8u <= tw; x += 8u) {
                    const int16x8_t s05 = vreinterpretq_s16_u16(vaddl_u8(vld1_u8(r0 + x), vld1_u8(r5 + x)));
                    const int16x8_t s14 = vreinterpretq_s16_u16(vaddl_u8(vld1_u8(r1 + x), vld1_u8(r4 + x)));
                    const int16x8_t s23 = vreinterpretq_s16_u16(vaddl_u8(vld1_u8(r2 + x), vld1_u8(r3 + x)));
                    const int16x8_t t   = vaddq_s16(vaddq_s16(s05, vmulq_s16(s23, c20)), vmulq_s16(s14, cm5));
                    vst1_u8(d + x, vqmovun_s16(vshrq_n_s16(vaddq_s16(t, c16), 5)));
                }
                for (; x < tw; ++x) {
                    const int32_t v = ((int32_t)r0[x] - 5 * (int32_t)r1[x] + 20 * (int32_t)r2[x] + 20 * (int32_t)r3[x] -
                                       5 * (int32_t)r4[x] + (int32_t)r5[x] + 16) >>
                        5;
                    d[x] = (uint8_t)mcd_simd_clampi(v, 0, imax);
                }
            }
        }
        break;
    }
    }
}

void svt_mcd_simd_pel_refine_u16_neon(const uint16_t* src, uint32_t sstride, uint32_t tw, uint32_t th, uint16_t* dst,
                                      uint32_t dstride, uint32_t maxval, int32_t mode) {
    const int32_t   imax  = (int32_t)maxval;
    const int32x4_t vzero = vdupq_n_s32(0);
    const int32x4_t vmax  = vdupq_n_s32(imax);

    switch (mode) {
    case MCD_PEL_BILIN_H:
        for (uint32_t y = 0; y < th; ++y) {
            const uint16_t* s = src + (size_t)y * sstride;
            uint16_t*       d = dst + (size_t)y * dstride;
            uint32_t        x = 0;
            for (; x + 8u < tw; x += 8u) {
                vst1q_u16(d + x, vrhaddq_u16(vld1q_u16(s + x), vld1q_u16(s + x + 1u)));
            }
            for (; x + 1u < tw; ++x) {
                d[x] = (uint16_t)(((uint32_t)s[x] + s[x + 1u] + 1u) >> 1);
            }
            d[tw - 1u] = s[tw - 1u];
        }
        break;
    case MCD_PEL_BILIN_V:
        for (uint32_t y = 0; y + 1u < th; ++y) {
            const uint16_t* s0 = src + (size_t)y * sstride;
            const uint16_t* s1 = src + (size_t)(y + 1u) * sstride;
            uint16_t*       d  = dst + (size_t)y * dstride;
            uint32_t        x  = 0;
            for (; x + 8u <= tw; x += 8u) {
                vst1q_u16(d + x, vrhaddq_u16(vld1q_u16(s0 + x), vld1q_u16(s1 + x)));
            }
            for (; x < tw; ++x) {
                d[x] = (uint16_t)(((uint32_t)s0[x] + s1[x] + 1u) >> 1);
            }
        }
        memcpy(dst + (size_t)(th - 1u) * dstride, src + (size_t)(th - 1u) * sstride, tw * sizeof(uint16_t));
        break;
    case MCD_PEL_BILIN_D: {
        const uint32x4_t c2 = vdupq_n_u32(2);
        for (uint32_t y = 0; y + 1u < th; ++y) {
            const uint16_t* s0 = src + (size_t)y * sstride;
            const uint16_t* s1 = src + (size_t)(y + 1u) * sstride;
            uint16_t*       d  = dst + (size_t)y * dstride;
            uint32_t        x  = 0;
            for (; x + 4u < tw; x += 4u) {
                const uint32x4_t a = vaddl_u16(vld1_u16(s0 + x), vld1_u16(s0 + x + 1u));
                const uint32x4_t b = vaddl_u16(vld1_u16(s1 + x), vld1_u16(s1 + x + 1u));
                vst1_u16(d + x, vmovn_u32(vshrq_n_u32(vaddq_u32(vaddq_u32(a, b), c2), 2)));
            }
            for (; x + 1u < tw; ++x) {
                d[x] = (uint16_t)(((uint32_t)s0[x] + s0[x + 1u] + s1[x] + s1[x + 1u] + 2u) >> 2);
            }
            d[tw - 1u] = (uint16_t)(((uint32_t)s0[tw - 1u] + s1[tw - 1u] + 1u) >> 1);
        }
        {
            const uint16_t* s0 = src + (size_t)(th - 1u) * sstride;
            uint16_t*       d  = dst + (size_t)(th - 1u) * dstride;
            for (uint32_t x = 0; x + 1u < tw; ++x) {
                d[x] = (uint16_t)(((uint32_t)s0[x] + s0[x + 1u] + 1u) >> 1);
            }
            d[tw - 1u] = s0[tw - 1u];
        }
        break;
    }
    case MCD_PEL_BICUB_H: {
        const int32x4_t c9 = vdupq_n_s32(9);
        const int32x4_t c8 = vdupq_n_s32(8);
        for (uint32_t y = 0; y < th; ++y) {
            const uint16_t* s = src + (size_t)y * sstride;
            uint16_t*       d = dst + (size_t)y * dstride;
            if (tw <= 4u) {
                for (uint32_t x = 0; x + 1u < tw; ++x) {
                    d[x] = (uint16_t)(((uint32_t)s[x] + s[x + 1u] + 1u) >> 1);
                }
                d[tw - 1u] = s[tw - 1u];
            } else {
                d[0]       = (uint16_t)(((uint32_t)s[0] + s[1] + 1u) >> 1);
                uint32_t x = 1u;
                for (; x + 4u <= tw - 3u; x += 4u) {
                    const int32x4_t s03 = vreinterpretq_s32_u32(vaddl_u16(vld1_u16(s + x - 1u), vld1_u16(s + x + 2u)));
                    const int32x4_t s12 = vreinterpretq_s32_u32(vaddl_u16(vld1_u16(s + x), vld1_u16(s + x + 1u)));
                    const int32x4_t t   = vsubq_s32(vmulq_s32(s12, c9), s03);
                    const int32x4_t v   = vminq_s32(vmaxq_s32(vshrq_n_s32(vaddq_s32(t, c8), 4), vzero), vmax);
                    vst1_u16(d + x, vqmovun_s32(v));
                }
                for (; x < tw - 3u; ++x) {
                    const int32_t v = (-(int32_t)s[x - 1u] - (int32_t)s[x + 2u] +
                                       9 * ((int32_t)s[x] + (int32_t)s[x + 1u]) + 8) >>
                        4;
                    d[x] = (uint16_t)mcd_simd_clampi(v, 0, imax);
                }
                for (; x + 1u < tw; ++x) {
                    d[x] = (uint16_t)(((uint32_t)s[x] + s[x + 1u] + 1u) >> 1);
                }
                d[tw - 1u] = s[tw - 1u];
            }
        }
        break;
    }
    case MCD_PEL_BICUB_V: {
        const int32x4_t c9 = vdupq_n_s32(9);
        const int32x4_t c8 = vdupq_n_s32(8);
        for (uint32_t y = 0; y < th; ++y) {
            uint16_t* d = dst + (size_t)y * dstride;
            if (y + 1u == th) {
                memcpy(d, src + (size_t)y * sstride, tw * sizeof(uint16_t));
            } else if (y < 1u || y + 3u >= th) {
                const uint16_t* s0 = src + (size_t)y * sstride;
                const uint16_t* s1 = src + (size_t)(y + 1u) * sstride;
                uint32_t        x  = 0;
                for (; x + 8u <= tw; x += 8u) {
                    vst1q_u16(d + x, vrhaddq_u16(vld1q_u16(s0 + x), vld1q_u16(s1 + x)));
                }
                for (; x < tw; ++x) {
                    d[x] = (uint16_t)(((uint32_t)s0[x] + s1[x] + 1u) >> 1);
                }
            } else {
                const uint16_t* r0 = src + (size_t)(y - 1u) * sstride;
                const uint16_t* r1 = src + (size_t)y * sstride;
                const uint16_t* r2 = src + (size_t)(y + 1u) * sstride;
                const uint16_t* r3 = src + (size_t)(y + 2u) * sstride;
                uint32_t        x  = 0;
                for (; x + 4u <= tw; x += 4u) {
                    const int32x4_t s03 = vreinterpretq_s32_u32(vaddl_u16(vld1_u16(r0 + x), vld1_u16(r3 + x)));
                    const int32x4_t s12 = vreinterpretq_s32_u32(vaddl_u16(vld1_u16(r1 + x), vld1_u16(r2 + x)));
                    const int32x4_t t   = vsubq_s32(vmulq_s32(s12, c9), s03);
                    const int32x4_t v   = vminq_s32(vmaxq_s32(vshrq_n_s32(vaddq_s32(t, c8), 4), vzero), vmax);
                    vst1_u16(d + x, vqmovun_s32(v));
                }
                for (; x < tw; ++x) {
                    const int32_t v = (-(int32_t)r0[x] - (int32_t)r3[x] + 9 * ((int32_t)r1[x] + (int32_t)r2[x]) + 8) >>
                        4;
                    d[x] = (uint16_t)mcd_simd_clampi(v, 0, imax);
                }
            }
        }
        break;
    }
    case MCD_PEL_WIENER_H: {
        const int32x4_t c20 = vdupq_n_s32(20);
        const int32x4_t cm5 = vdupq_n_s32(-5);
        const int32x4_t c16 = vdupq_n_s32(16);
        for (uint32_t y = 0; y < th; ++y) {
            const uint16_t* s = src + (size_t)y * sstride;
            uint16_t*       d = dst + (size_t)y * dstride;
            if (tw <= 6u) {
                for (uint32_t x = 0; x + 1u < tw; ++x) {
                    d[x] = (uint16_t)(((uint32_t)s[x] + s[x + 1u] + 1u) >> 1);
                }
                d[tw - 1u] = s[tw - 1u];
            } else {
                d[0]       = (uint16_t)(((uint32_t)s[0] + s[1] + 1u) >> 1);
                d[1]       = (uint16_t)(((uint32_t)s[1] + s[2] + 1u) >> 1);
                uint32_t x = 2u;
                for (; x + 4u <= tw - 4u; x += 4u) {
                    const int32x4_t s05 = vreinterpretq_s32_u32(vaddl_u16(vld1_u16(s + x - 2u), vld1_u16(s + x + 3u)));
                    const int32x4_t s14 = vreinterpretq_s32_u32(vaddl_u16(vld1_u16(s + x - 1u), vld1_u16(s + x + 2u)));
                    const int32x4_t s23 = vreinterpretq_s32_u32(vaddl_u16(vld1_u16(s + x), vld1_u16(s + x + 1u)));
                    const int32x4_t t   = vaddq_s32(vaddq_s32(s05, vmulq_s32(s23, c20)), vmulq_s32(s14, cm5));
                    const int32x4_t v   = vminq_s32(vmaxq_s32(vshrq_n_s32(vaddq_s32(t, c16), 5), vzero), vmax);
                    vst1_u16(d + x, vqmovun_s32(v));
                }
                for (; x < tw - 4u; ++x) {
                    const int32_t v = ((int32_t)s[x - 2u] - 5 * (int32_t)s[x - 1u] +
                                       20 * ((int32_t)s[x] + (int32_t)s[x + 1u]) - 5 * (int32_t)s[x + 2u] +
                                       (int32_t)s[x + 3u] + 16) >>
                        5;
                    d[x] = (uint16_t)mcd_simd_clampi(v, 0, imax);
                }
                for (; x + 1u < tw; ++x) {
                    d[x] = (uint16_t)(((uint32_t)s[x] + s[x + 1u] + 1u) >> 1);
                }
                d[tw - 1u] = s[tw - 1u];
            }
        }
        break;
    }
    case MCD_PEL_WIENER_V:
    default: {
        const int32x4_t c20 = vdupq_n_s32(20);
        const int32x4_t cm5 = vdupq_n_s32(-5);
        const int32x4_t c16 = vdupq_n_s32(16);
        for (uint32_t y = 0; y < th; ++y) {
            uint16_t* d = dst + (size_t)y * dstride;
            if (y + 1u == th) {
                memcpy(d, src + (size_t)y * sstride, tw * sizeof(uint16_t));
            } else if (y < 2u || y + 4u >= th) {
                const uint16_t* s0 = src + (size_t)y * sstride;
                const uint16_t* s1 = src + (size_t)(y + 1u) * sstride;
                uint32_t        x  = 0;
                for (; x + 8u <= tw; x += 8u) {
                    vst1q_u16(d + x, vrhaddq_u16(vld1q_u16(s0 + x), vld1q_u16(s1 + x)));
                }
                for (; x < tw; ++x) {
                    d[x] = (uint16_t)(((uint32_t)s0[x] + s1[x] + 1u) >> 1);
                }
            } else {
                const uint16_t* r0 = src + (size_t)(y - 2u) * sstride;
                const uint16_t* r1 = src + (size_t)(y - 1u) * sstride;
                const uint16_t* r2 = src + (size_t)y * sstride;
                const uint16_t* r3 = src + (size_t)(y + 1u) * sstride;
                const uint16_t* r4 = src + (size_t)(y + 2u) * sstride;
                const uint16_t* r5 = src + (size_t)(y + 3u) * sstride;
                uint32_t        x  = 0;
                for (; x + 4u <= tw; x += 4u) {
                    const int32x4_t s05 = vreinterpretq_s32_u32(vaddl_u16(vld1_u16(r0 + x), vld1_u16(r5 + x)));
                    const int32x4_t s14 = vreinterpretq_s32_u32(vaddl_u16(vld1_u16(r1 + x), vld1_u16(r4 + x)));
                    const int32x4_t s23 = vreinterpretq_s32_u32(vaddl_u16(vld1_u16(r2 + x), vld1_u16(r3 + x)));
                    const int32x4_t t   = vaddq_s32(vaddq_s32(s05, vmulq_s32(s23, c20)), vmulq_s32(s14, cm5));
                    const int32x4_t v   = vminq_s32(vmaxq_s32(vshrq_n_s32(vaddq_s32(t, c16), 5), vzero), vmax);
                    vst1_u16(d + x, vqmovun_s32(v));
                }
                for (; x < tw; ++x) {
                    const int32_t v = ((int32_t)r0[x] - 5 * (int32_t)r1[x] + 20 * (int32_t)r2[x] + 20 * (int32_t)r3[x] -
                                       5 * (int32_t)r4[x] + (int32_t)r5[x] + 16) >>
                        5;
                    d[x] = (uint16_t)mcd_simd_clampi(v, 0, imax);
                }
            }
        }
        break;
    }
    }
}

void svt_mcd_simd_pel_quarters_u8_neon(uint8_t* const p[16], uint32_t stride, uint32_t tw, uint32_t th) {
    const uint32_t last = tw - 1u;
    for (uint32_t y = 0; y < th; ++y) {
        const size_t   off = (size_t)y * stride;
        const uint8_t* p0  = p[0] + off;
        const uint8_t* p2  = p[2] + off;
        const uint8_t* p8  = p[8] + off;
        const uint8_t* p10 = p[10] + off;
        uint8_t*       d1  = p[1] + off;
        uint8_t*       d9  = p[9] + off;
        uint8_t*       d4  = p[4] + off;
        uint8_t*       d6  = p[6] + off;
        uint8_t*       d5  = p[5] + off;
        uint8_t*       d3  = p[3] + off;
        uint8_t*       d11 = p[11] + off;
        uint8_t*       d7  = p[7] + off;
        uint8_t*       d12 = p[12] + off;
        uint8_t*       d14 = p[14] + off;
        uint8_t*       d13 = p[13] + off;
        uint8_t*       d15 = p[15] + off;

        uint32_t x = 0;
        for (; x + 16u <= tw; x += 16u) {
            const uint8x16_t v0  = vld1q_u8(p0 + x);
            const uint8x16_t v2  = vld1q_u8(p2 + x);
            const uint8x16_t v8  = vld1q_u8(p8 + x);
            const uint8x16_t v10 = vld1q_u8(p10 + x);
            const uint8x16_t vd4 = vrhaddq_u8(v0, v8);
            const uint8x16_t vd6 = vrhaddq_u8(v2, v10);
            vst1q_u8(d1 + x, vrhaddq_u8(v0, v2));
            vst1q_u8(d9 + x, vrhaddq_u8(v8, v10));
            vst1q_u8(d4 + x, vd4);
            vst1q_u8(d6 + x, vd6);
            vst1q_u8(d5 + x, vrhaddq_u8(vd4, vd6));
        }
        for (; x < tw; ++x) {
            d1[x] = (uint8_t)(((uint32_t)p0[x] + p2[x] + 1u) >> 1);
            d9[x] = (uint8_t)(((uint32_t)p8[x] + p10[x] + 1u) >> 1);
            d4[x] = (uint8_t)(((uint32_t)p0[x] + p8[x] + 1u) >> 1);
            d6[x] = (uint8_t)(((uint32_t)p2[x] + p10[x] + 1u) >> 1);
            d5[x] = (uint8_t)(((uint32_t)d4[x] + d6[x] + 1u) >> 1);
        }

        x = 0;
        for (; x + 16u <= last; x += 16u) {
            vst1q_u8(d3 + x, vrhaddq_u8(vld1q_u8(p0 + x + 1u), vld1q_u8(p2 + x)));
            vst1q_u8(d11 + x, vrhaddq_u8(vld1q_u8(p8 + x + 1u), vld1q_u8(p10 + x)));
            vst1q_u8(d7 + x, vrhaddq_u8(vld1q_u8(d4 + x + 1u), vld1q_u8(d6 + x)));
        }
        for (; x < last; ++x) {
            d3[x]  = (uint8_t)(((uint32_t)p0[x + 1u] + p2[x] + 1u) >> 1);
            d11[x] = (uint8_t)(((uint32_t)p8[x + 1u] + p10[x] + 1u) >> 1);
            d7[x]  = (uint8_t)(((uint32_t)d4[x + 1u] + d6[x] + 1u) >> 1);
        }
        d3[last]  = (uint8_t)(((uint32_t)p0[last] + p2[last] + 1u) >> 1);
        d11[last] = (uint8_t)(((uint32_t)p8[last] + p10[last] + 1u) >> 1);
        d7[last]  = (uint8_t)(((uint32_t)d4[last] + d6[last] + 1u) >> 1);

        const uint8_t* p0n = (y + 1u < th) ? p0 + stride : p0;
        const uint8_t* p2n = (y + 1u < th) ? p2 + stride : p2;
        x                  = 0;
        for (; x + 16u <= tw; x += 16u) {
            const uint8x16_t vd12 = vrhaddq_u8(vld1q_u8(p0n + x), vld1q_u8(p8 + x));
            const uint8x16_t vd14 = vrhaddq_u8(vld1q_u8(p2n + x), vld1q_u8(p10 + x));
            vst1q_u8(d12 + x, vd12);
            vst1q_u8(d14 + x, vd14);
            vst1q_u8(d13 + x, vrhaddq_u8(vd12, vd14));
        }
        for (; x < tw; ++x) {
            d12[x] = (uint8_t)(((uint32_t)p0n[x] + p8[x] + 1u) >> 1);
            d14[x] = (uint8_t)(((uint32_t)p2n[x] + p10[x] + 1u) >> 1);
            d13[x] = (uint8_t)(((uint32_t)d12[x] + d14[x] + 1u) >> 1);
        }

        x = 0;
        for (; x + 16u <= last; x += 16u) {
            vst1q_u8(d15 + x, vrhaddq_u8(vld1q_u8(d12 + x + 1u), vld1q_u8(d14 + x)));
        }
        for (; x < last; ++x) {
            d15[x] = (uint8_t)(((uint32_t)d12[x + 1u] + d14[x] + 1u) >> 1);
        }
        d15[last] = (uint8_t)(((uint32_t)d12[last] + d14[last] + 1u) >> 1);
    }
}

void svt_mcd_simd_pel_quarters_u16_neon(uint16_t* const p[16], uint32_t stride, uint32_t tw, uint32_t th) {
    const uint32_t last = tw - 1u;
    for (uint32_t y = 0; y < th; ++y) {
        const size_t    off = (size_t)y * stride;
        const uint16_t* p0  = p[0] + off;
        const uint16_t* p2  = p[2] + off;
        const uint16_t* p8  = p[8] + off;
        const uint16_t* p10 = p[10] + off;
        uint16_t*       d1  = p[1] + off;
        uint16_t*       d9  = p[9] + off;
        uint16_t*       d4  = p[4] + off;
        uint16_t*       d6  = p[6] + off;
        uint16_t*       d5  = p[5] + off;
        uint16_t*       d3  = p[3] + off;
        uint16_t*       d11 = p[11] + off;
        uint16_t*       d7  = p[7] + off;
        uint16_t*       d12 = p[12] + off;
        uint16_t*       d14 = p[14] + off;
        uint16_t*       d13 = p[13] + off;
        uint16_t*       d15 = p[15] + off;

        uint32_t x = 0;
        for (; x + 8u <= tw; x += 8u) {
            const uint16x8_t v0  = vld1q_u16(p0 + x);
            const uint16x8_t v2  = vld1q_u16(p2 + x);
            const uint16x8_t v8  = vld1q_u16(p8 + x);
            const uint16x8_t v10 = vld1q_u16(p10 + x);
            const uint16x8_t vd4 = vrhaddq_u16(v0, v8);
            const uint16x8_t vd6 = vrhaddq_u16(v2, v10);
            vst1q_u16(d1 + x, vrhaddq_u16(v0, v2));
            vst1q_u16(d9 + x, vrhaddq_u16(v8, v10));
            vst1q_u16(d4 + x, vd4);
            vst1q_u16(d6 + x, vd6);
            vst1q_u16(d5 + x, vrhaddq_u16(vd4, vd6));
        }
        for (; x < tw; ++x) {
            d1[x] = (uint16_t)(((uint32_t)p0[x] + p2[x] + 1u) >> 1);
            d9[x] = (uint16_t)(((uint32_t)p8[x] + p10[x] + 1u) >> 1);
            d4[x] = (uint16_t)(((uint32_t)p0[x] + p8[x] + 1u) >> 1);
            d6[x] = (uint16_t)(((uint32_t)p2[x] + p10[x] + 1u) >> 1);
            d5[x] = (uint16_t)(((uint32_t)d4[x] + d6[x] + 1u) >> 1);
        }

        x = 0;
        for (; x + 8u <= last; x += 8u) {
            vst1q_u16(d3 + x, vrhaddq_u16(vld1q_u16(p0 + x + 1u), vld1q_u16(p2 + x)));
            vst1q_u16(d11 + x, vrhaddq_u16(vld1q_u16(p8 + x + 1u), vld1q_u16(p10 + x)));
            vst1q_u16(d7 + x, vrhaddq_u16(vld1q_u16(d4 + x + 1u), vld1q_u16(d6 + x)));
        }
        for (; x < last; ++x) {
            d3[x]  = (uint16_t)(((uint32_t)p0[x + 1u] + p2[x] + 1u) >> 1);
            d11[x] = (uint16_t)(((uint32_t)p8[x + 1u] + p10[x] + 1u) >> 1);
            d7[x]  = (uint16_t)(((uint32_t)d4[x + 1u] + d6[x] + 1u) >> 1);
        }
        d3[last]  = (uint16_t)(((uint32_t)p0[last] + p2[last] + 1u) >> 1);
        d11[last] = (uint16_t)(((uint32_t)p8[last] + p10[last] + 1u) >> 1);
        d7[last]  = (uint16_t)(((uint32_t)d4[last] + d6[last] + 1u) >> 1);

        const uint16_t* p0n = (y + 1u < th) ? p0 + stride : p0;
        const uint16_t* p2n = (y + 1u < th) ? p2 + stride : p2;
        x                   = 0;
        for (; x + 8u <= tw; x += 8u) {
            const uint16x8_t vd12 = vrhaddq_u16(vld1q_u16(p0n + x), vld1q_u16(p8 + x));
            const uint16x8_t vd14 = vrhaddq_u16(vld1q_u16(p2n + x), vld1q_u16(p10 + x));
            vst1q_u16(d12 + x, vd12);
            vst1q_u16(d14 + x, vd14);
            vst1q_u16(d13 + x, vrhaddq_u16(vd12, vd14));
        }
        for (; x < tw; ++x) {
            d12[x] = (uint16_t)(((uint32_t)p0n[x] + p8[x] + 1u) >> 1);
            d14[x] = (uint16_t)(((uint32_t)p2n[x] + p10[x] + 1u) >> 1);
            d13[x] = (uint16_t)(((uint32_t)d12[x] + d14[x] + 1u) >> 1);
        }

        x = 0;
        for (; x + 8u <= last; x += 8u) {
            vst1q_u16(d15 + x, vrhaddq_u16(vld1q_u16(d12 + x + 1u), vld1q_u16(d14 + x)));
        }
        for (; x < last; ++x) {
            d15[x] = (uint16_t)(((uint32_t)d12[x + 1u] + d14[x] + 1u) >> 1);
        }
        d15[last] = (uint16_t)(((uint32_t)d12[last] + d14[last] + 1u) >> 1);
    }
}

void svt_mcd_simd_halfpel_h_u8_neon(const uint8_t* src, uint32_t sstride, uint32_t w, uint32_t h, uint32_t pad,
                                    uint8_t* dst, uint32_t dstride, uint32_t maxval) {
    svt_mcd_simd_pel_refine_u8_neon(src, sstride, w + 2u * pad, h + 2u * pad, dst, dstride, maxval, MCD_PEL_WIENER_H);
}

void svt_mcd_simd_halfpel_v_u8_neon(const uint8_t* src, uint32_t sstride, uint32_t w, uint32_t h, uint32_t pad,
                                    uint8_t* dst, uint32_t dstride, uint32_t maxval) {
    svt_mcd_simd_pel_refine_u8_neon(src, sstride, w + 2u * pad, h + 2u * pad, dst, dstride, maxval, MCD_PEL_WIENER_V);
}

void svt_mcd_simd_halfpel_h_u16_neon(const uint16_t* src, uint32_t sstride, uint32_t w, uint32_t h, uint32_t pad,
                                     uint16_t* dst, uint32_t dstride, uint32_t maxval) {
    svt_mcd_simd_pel_refine_u16_neon(src, sstride, w + 2u * pad, h + 2u * pad, dst, dstride, maxval, MCD_PEL_WIENER_H);
}

void svt_mcd_simd_halfpel_v_u16_neon(const uint16_t* src, uint32_t sstride, uint32_t w, uint32_t h, uint32_t pad,
                                     uint16_t* dst, uint32_t dstride, uint32_t maxval) {
    svt_mcd_simd_pel_refine_u16_neon(src, sstride, w + 2u * pad, h + 2u * pad, dst, dstride, maxval, MCD_PEL_WIENER_V);
}
