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

#if HAVE_NEON_I8MM
void svt_mcd_simd_pel_refine_u8_neon_i8mm(const uint8_t* src, uint32_t sstride, uint32_t tw, uint32_t th, uint8_t* dst,
                                          uint32_t dstride, uint32_t maxval, int32_t mode) {
    const int32_t imax = (int32_t)maxval;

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
        static const uint8_t perm_b[16] = {0, 1, 2, 3, 1, 2, 3, 4, 2, 3, 4, 5, 3, 4, 5, 6};
        static const int8_t  filt_b[16] = {-1, 9, 9, -1, -1, 9, 9, -1, -1, 9, 9, -1, -1, 9, 9, -1};
        const uint8x16_t     tbl_b      = vld1q_u8(perm_b);
        const int8x16_t      f_b        = vld1q_s8(filt_b);
        const int32x4_t      c8         = vdupq_n_s32(8);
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
                for (; x + 4u <= tw - 3u; x += 4u) {
                    const uint8x16_t buf = vcombine_u8(vld1_u8(s + x - 1u), vdup_n_u8(0));
                    const int32x4_t  sum = vshrq_n_s32(vusdotq_s32(c8, vqtbl1q_u8(buf, tbl_b), f_b), 4);
                    const uint16x4_t p16 = vqmovun_s32(sum);
                    const uint8x8_t  p8  = vqmovn_u16(vcombine_u16(p16, p16));
                    d[x + 0]             = vget_lane_u8(p8, 0);
                    d[x + 1]             = vget_lane_u8(p8, 1);
                    d[x + 2]             = vget_lane_u8(p8, 2);
                    d[x + 3]             = vget_lane_u8(p8, 3);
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
        static const uint8_t perm_w0[16] = {0, 1, 2, 3, 1, 2, 3, 4, 2, 3, 4, 5, 3, 4, 5, 6};
        static const uint8_t perm_w1[16] = {3, 4, 8, 8, 4, 5, 8, 8, 5, 6, 8, 8, 6, 7, 8, 8};
        static const int8_t  filt_w0[16] = {1, -5, 20, 20, 1, -5, 20, 20, 1, -5, 20, 20, 1, -5, 20, 20};
        static const int8_t  filt_w1[16] = {-5, 1, 0, 0, -5, 1, 0, 0, -5, 1, 0, 0, -5, 1, 0, 0};
        const uint8x16_t     tbl_w0      = vld1q_u8(perm_w0);
        const uint8x16_t     tbl_w1      = vld1q_u8(perm_w1);
        const int8x16_t      f_w0        = vld1q_s8(filt_w0);
        const int8x16_t      f_w1        = vld1q_s8(filt_w1);
        const int32x4_t      c16         = vdupq_n_s32(16);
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
                for (; x + 4u <= tw - 4u; x += 4u) {
                    const uint8x16_t b0  = vcombine_u8(vld1_u8(s + x - 2u), vdup_n_u8(0));
                    const uint8x16_t b1  = vcombine_u8(vld1_u8(s + x - 1u), vdup_n_u8(0));
                    int32x4_t        sum = vusdotq_s32(c16, vqtbl1q_u8(b0, tbl_w0), f_w0);
                    sum                  = vusdotq_s32(sum, vqtbl1q_u8(b1, tbl_w1), f_w1);
                    const uint16x4_t p16 = vqmovun_s32(vshrq_n_s32(sum, 5));
                    const uint8x8_t  p8  = vqmovn_u16(vcombine_u16(p16, p16));
                    d[x + 0]             = vget_lane_u8(p8, 0);
                    d[x + 1]             = vget_lane_u8(p8, 1);
                    d[x + 2]             = vget_lane_u8(p8, 2);
                    d[x + 3]             = vget_lane_u8(p8, 3);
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

void svt_mcd_simd_halfpel_h_u8_neon_i8mm(const uint8_t* src, uint32_t sstride, uint32_t w, uint32_t h, uint32_t pad,
                                         uint8_t* dst, uint32_t dstride, uint32_t maxval) {
    svt_mcd_simd_pel_refine_u8_neon_i8mm(
        src, sstride, w + 2u * pad, h + 2u * pad, dst, dstride, maxval, MCD_PEL_WIENER_H);
}

void svt_mcd_simd_halfpel_v_u8_neon_i8mm(const uint8_t* src, uint32_t sstride, uint32_t w, uint32_t h, uint32_t pad,
                                         uint8_t* dst, uint32_t dstride, uint32_t maxval) {
    svt_mcd_simd_pel_refine_u8_neon_i8mm(
        src, sstride, w + 2u * pad, h + 2u * pad, dst, dstride, maxval, MCD_PEL_WIENER_V);
}
#endif // HAVE_NEON_I8MM
