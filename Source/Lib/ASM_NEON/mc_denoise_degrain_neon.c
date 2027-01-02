/*
 * Copyright (c) 2006, A.G.Balakhnin aka Fizick (MVTools)
 * Copyright (c) 2024-2026, Fredrik Mellbin (MVUtensils)
 * Copyright (c) 2026, Uranite
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */
// every kernel bit-identical to scalar C reference in mc_denoise_degrain.c

#include <arm_neon.h>
#include <stddef.h>
#include <stdint.h>

#include "mc_denoise.h"
#include "mc_denoise_simd.h"
#include "common_dsp_rtcd.h"

void svt_mcd_simd_degrain_blk_u8_neon(uint8_t* dst, int32_t dst_stride, const uint8_t* src, int32_t src_stride,
                                      const uint8_t* const* refs, const int32_t* ref_strides, uint32_t n_refs,
                                      uint16_t wsrc, const uint16_t* wrefs, uint32_t bw, uint32_t bh) {
    const uint16x8_t v128  = vdupq_n_u16(128);
    const uint16x8_t vwsrc = vdupq_n_u16(wsrc);

    for (uint32_t y = 0; y < bh; ++y) {
        const uint8_t* srow = src + (ptrdiff_t)y * src_stride;
        uint8_t*       drow = dst + (ptrdiff_t)y * dst_stride;
        uint32_t       x    = 0;

        for (; x + 16u <= bw; x += 16u) {
            const uint8x16_t sv8  = vld1q_u8(srow + x);
            uint16x8_t       sum0 = vaddq_u16(v128, vmulq_u16(vmovl_u8(vget_low_u8(sv8)), vwsrc));
            uint16x8_t       sum1 = vaddq_u16(v128, vmulq_u16(vmovl_high_u8(sv8), vwsrc));
            for (uint32_t r = 0; r < n_refs; ++r) {
                if (!wrefs[r]) {
                    continue;
                }
                const uint8x16_t rv8 = vld1q_u8(refs[r] + (ptrdiff_t)y * ref_strides[r] + x);
                const uint16x8_t vw  = vdupq_n_u16(wrefs[r]);
                sum0                 = vmlaq_u16(sum0, vmovl_u8(vget_low_u8(rv8)), vw);
                sum1                 = vmlaq_u16(sum1, vmovl_high_u8(rv8), vw);
            }
            const uint8x8_t lo = vshrn_n_u16(sum0, 8);
            const uint8x8_t hi = vshrn_n_u16(sum1, 8);
            vst1q_u8(drow + x, vcombine_u8(lo, hi));
        }
        for (; x + 8u <= bw; x += 8u) {
            const uint16x8_t sv  = vmovl_u8(vld1_u8(srow + x));
            uint16x8_t       sum = vaddq_u16(v128, vmulq_u16(sv, vwsrc));
            for (uint32_t r = 0; r < n_refs; ++r) {
                if (!wrefs[r]) {
                    continue;
                }
                const uint16x8_t rv = vmovl_u8(vld1_u8(refs[r] + (ptrdiff_t)y * ref_strides[r] + x));
                sum                 = vmlaq_u16(sum, rv, vdupq_n_u16(wrefs[r]));
            }
            vst1_u8(drow + x, vshrn_n_u16(sum, 8));
        }
        for (; x < bw; ++x) {
            uint16_t sum = (uint16_t)(128u + (uint16_t)srow[x] * wsrc);
            for (uint32_t r = 0; r < n_refs; ++r) {
                if (wrefs[r]) {
                    const uint8_t* rptr = refs[r] + (ptrdiff_t)y * ref_strides[r];
                    sum                 = (uint16_t)(sum + (uint16_t)rptr[x] * wrefs[r]);
                }
            }
            drow[x] = (uint8_t)(sum >> 8);
        }
    }
}

void svt_mcd_simd_degrain_blk_u16_neon(uint16_t* dst, int32_t dst_stride, const uint16_t* src, int32_t src_stride,
                                       const uint16_t* const* refs, const int32_t* ref_strides, uint32_t n_refs,
                                       uint16_t wsrc, const uint16_t* wrefs, uint32_t bw, uint32_t bh) {
    const uint32x4_t v128  = vdupq_n_u32(128);
    const uint16x8_t vwsrc = vdupq_n_u16(wsrc);

    if (n_refs == 1u) {
        const uint16_t* const r0   = refs[0];
        const int32_t         rs0  = ref_strides[0];
        const uint16x8_t      vw0q = vdupq_n_u16(wrefs[0]);
        if (bw == 4u) {
            const uint16x4_t vwsrc4 = vget_low_u16(vwsrc);
            const uint16x4_t vw0    = vget_low_u16(vw0q);
            for (uint32_t y = 0; y < bh; ++y) {
                const uint16x4_t sv  = vld1_u16(src + (ptrdiff_t)y * src_stride);
                const uint16x4_t rv  = vld1_u16(r0 + (ptrdiff_t)y * rs0);
                uint32x4_t       sum = vmlal_u16(v128, sv, vwsrc4);
                sum                  = vmlal_u16(sum, rv, vw0);
                vst1_u16(dst + (ptrdiff_t)y * dst_stride, vshrn_n_u32(sum, 8));
            }
            return;
        }
        if ((bw & 7u) == 0u) {
            const uint16x4_t vwsrc4 = vget_low_u16(vwsrc);
            const uint16x4_t vw04   = vget_low_u16(vw0q);
            for (uint32_t y = 0; y < bh; ++y) {
                const uint16_t* srow = src + (ptrdiff_t)y * src_stride;
                const uint16_t* rrow = r0 + (ptrdiff_t)y * rs0;
                uint16_t*       drow = dst + (ptrdiff_t)y * dst_stride;
                for (uint32_t x = 0; x < bw; x += 8u) {
                    const uint16x8_t sv   = vld1q_u16(srow + x);
                    const uint16x8_t rv   = vld1q_u16(rrow + x);
                    uint32x4_t       sum0 = vmlal_u16(v128, vget_low_u16(sv), vwsrc4);
                    uint32x4_t       sum1 = vmlal_high_u16(v128, sv, vwsrc);
                    sum0                  = vmlal_u16(sum0, vget_low_u16(rv), vw04);
                    sum1                  = vmlal_high_u16(sum1, rv, vw0q);
                    vst1q_u16(drow + x, vcombine_u16(vshrn_n_u32(sum0, 8), vshrn_n_u32(sum1, 8)));
                }
            }
            return;
        }
    } else if (n_refs == 2u) {
        const uint16_t* const r0   = refs[0];
        const uint16_t* const r1   = refs[1];
        const int32_t         rs0  = ref_strides[0];
        const int32_t         rs1  = ref_strides[1];
        const uint16x8_t      vw0q = vdupq_n_u16(wrefs[0]);
        const uint16x8_t      vw1q = vdupq_n_u16(wrefs[1]);
        if (bw == 4u) {
            const uint16x4_t vwsrc4 = vget_low_u16(vwsrc);
            const uint16x4_t vw0    = vget_low_u16(vw0q);
            const uint16x4_t vw1    = vget_low_u16(vw1q);
            for (uint32_t y = 0; y < bh; ++y) {
                const uint16x4_t sv  = vld1_u16(src + (ptrdiff_t)y * src_stride);
                const uint16x4_t av  = vld1_u16(r0 + (ptrdiff_t)y * rs0);
                const uint16x4_t bv  = vld1_u16(r1 + (ptrdiff_t)y * rs1);
                uint32x4_t       sum = vmlal_u16(v128, sv, vwsrc4);
                sum                  = vmlal_u16(sum, av, vw0);
                sum                  = vmlal_u16(sum, bv, vw1);
                vst1_u16(dst + (ptrdiff_t)y * dst_stride, vshrn_n_u32(sum, 8));
            }
            return;
        }
        if ((bw & 7u) == 0u) {
            const uint16x4_t vwsrc4 = vget_low_u16(vwsrc);
            const uint16x4_t vw04   = vget_low_u16(vw0q);
            const uint16x4_t vw14   = vget_low_u16(vw1q);
            for (uint32_t y = 0; y < bh; ++y) {
                const uint16_t* srow  = src + (ptrdiff_t)y * src_stride;
                const uint16_t* r0row = r0 + (ptrdiff_t)y * rs0;
                const uint16_t* r1row = r1 + (ptrdiff_t)y * rs1;
                uint16_t*       drow  = dst + (ptrdiff_t)y * dst_stride;
                for (uint32_t x = 0; x < bw; x += 8u) {
                    const uint16x8_t sv   = vld1q_u16(srow + x);
                    const uint16x8_t av   = vld1q_u16(r0row + x);
                    const uint16x8_t bv   = vld1q_u16(r1row + x);
                    uint32x4_t       sum0 = vmlal_u16(v128, vget_low_u16(sv), vwsrc4);
                    uint32x4_t       sum1 = vmlal_high_u16(v128, sv, vwsrc);
                    sum0                  = vmlal_u16(sum0, vget_low_u16(av), vw04);
                    sum1                  = vmlal_high_u16(sum1, av, vw0q);
                    sum0                  = vmlal_u16(sum0, vget_low_u16(bv), vw14);
                    sum1                  = vmlal_high_u16(sum1, bv, vw1q);
                    vst1q_u16(drow + x, vcombine_u16(vshrn_n_u32(sum0, 8), vshrn_n_u32(sum1, 8)));
                }
            }
            return;
        }
    }

    for (uint32_t y = 0; y < bh; ++y) {
        const uint16_t* srow = src + (ptrdiff_t)y * src_stride;
        uint16_t*       drow = dst + (ptrdiff_t)y * dst_stride;
        uint32_t        x    = 0;

        for (; x + 8u <= bw; x += 8u) {
            const uint16x8_t sv   = vld1q_u16(srow + x);
            uint32x4_t       sum0 = vmlal_u16(v128, vget_low_u16(sv), vget_low_u16(vwsrc));
            uint32x4_t       sum1 = vmlal_high_u16(v128, sv, vwsrc);
            for (uint32_t r = 0; r < n_refs; ++r) {
                if (!wrefs[r]) {
                    continue;
                }
                const uint16x8_t rv = vld1q_u16(refs[r] + (ptrdiff_t)y * ref_strides[r] + x);
                const uint16x8_t vw = vdupq_n_u16(wrefs[r]);
                sum0                = vmlal_u16(sum0, vget_low_u16(rv), vget_low_u16(vw));
                sum1                = vmlal_high_u16(sum1, rv, vw);
            }
            vst1q_u16(drow + x, vcombine_u16(vshrn_n_u32(sum0, 8), vshrn_n_u32(sum1, 8)));
        }
        for (; x + 4u <= bw; x += 4u) {
            const uint16x4_t sv  = vld1_u16(srow + x);
            uint32x4_t       sum = vmlal_u16(v128, sv, vget_low_u16(vwsrc));
            for (uint32_t r = 0; r < n_refs; ++r) {
                if (!wrefs[r]) {
                    continue;
                }
                const uint16x4_t rv = vld1_u16(refs[r] + (ptrdiff_t)y * ref_strides[r] + x);
                sum                 = vmlal_u16(sum, rv, vdup_n_u16(wrefs[r]));
            }
            vst1_u16(drow + x, vshrn_n_u32(sum, 8));
        }
        for (; x < bw; ++x) {
            uint32_t sum = 128u + (uint32_t)srow[x] * wsrc;
            for (uint32_t r = 0; r < n_refs; ++r) {
                if (wrefs[r]) {
                    const uint16_t* rptr = refs[r] + (ptrdiff_t)y * ref_strides[r];
                    sum += (uint32_t)rptr[x] * wrefs[r];
                }
            }
            drow[x] = (uint16_t)(sum >> 8);
        }
    }
}

void svt_mcd_simd_overlap_add_u8_neon(uint16_t* dst, int32_t dst_stride, const uint8_t* src, int32_t src_stride,
                                      const int16_t* win, int32_t win_stride, uint32_t bw, uint32_t bh) {
    for (uint32_t y = 0; y < bh; ++y) {
        uint16_t*      drow = dst + (ptrdiff_t)y * dst_stride;
        const uint8_t* srow = src + (ptrdiff_t)y * src_stride;
        const int16_t* wrow = win + (ptrdiff_t)y * win_stride;
        uint32_t       x    = 0;

        for (; x + 8u <= bw; x += 8u) {
            const uint16x8_t s  = vmovl_u8(vld1_u8(srow + x));
            const uint16x8_t w  = vreinterpretq_u16_s16(vld1q_s16(wrow + x));
            const uint32x4_t p0 = vshrq_n_u32(vmull_u16(vget_low_u16(s), vget_low_u16(w)), 6);
            const uint32x4_t p1 = vshrq_n_u32(vmull_high_u16(s, w), 6);
            const uint16x8_t d  = vld1q_u16(drow + x);
            vst1q_u16(drow + x, vaddq_u16(d, vcombine_u16(vmovn_u32(p0), vmovn_u32(p1))));
        }
        for (; x < bw; ++x) {
            drow[x] = (uint16_t)(drow[x] + (uint16_t)(((uint32_t)srow[x] * (uint32_t)(uint16_t)wrow[x]) >> 6));
        }
    }
}

void svt_mcd_simd_overlap_add_u16_neon(uint32_t* dst, int32_t dst_stride, const uint16_t* src, int32_t src_stride,
                                       const int16_t* win, int32_t win_stride, uint32_t bw, uint32_t bh) {
    for (uint32_t y = 0; y < bh; ++y) {
        uint32_t*       drow = dst + (ptrdiff_t)y * dst_stride;
        const uint16_t* srow = src + (ptrdiff_t)y * src_stride;
        const int16_t*  wrow = win + (ptrdiff_t)y * win_stride;
        uint32_t        x    = 0;

        for (; x + 8u <= bw; x += 8u) {
            const uint16x8_t s  = vld1q_u16(srow + x);
            const uint16x8_t w  = vreinterpretq_u16_s16(vld1q_s16(wrow + x));
            const uint32x4_t p0 = vshrq_n_u32(vmull_u16(vget_low_u16(s), vget_low_u16(w)), 6);
            const uint32x4_t p1 = vshrq_n_u32(vmull_high_u16(s, w), 6);
            vst1q_u32(drow + x, vaddq_u32(vld1q_u32(drow + x), p0));
            vst1q_u32(drow + x + 4, vaddq_u32(vld1q_u32(drow + x + 4), p1));
        }
        for (; x + 4u <= bw; x += 4u) {
            const uint16x4_t s = vld1_u16(srow + x);
            const uint16x4_t w = vreinterpret_u16_s16(vld1_s16(wrow + x));
            const uint32x4_t p = vshrq_n_u32(vmull_u16(s, w), 6);
            vst1q_u32(drow + x, vaddq_u32(vld1q_u32(drow + x), p));
        }
        for (; x < bw; ++x) {
            drow[x] += ((uint32_t)srow[x] * (uint32_t)(uint16_t)wrow[x]) >> 6;
        }
    }
}

void svt_mcd_simd_to_pixels_u8_neon(uint8_t* dst, const uint16_t* acc, const uint8_t* src, uint32_t w, uint32_t pmax,
                                    int32_t lim) {
    const uint16x8_t c16     = vdupq_n_u16(16);
    const uint16x8_t vpmax16 = vdupq_n_u16((uint16_t)pmax);
    const uint8x16_t vpmax8  = vdupq_n_u8((uint8_t)pmax);
    const uint8x16_t vlim8   = vdupq_n_u8((uint8_t)(lim > 255 ? 255 : (lim < 0 ? 0 : lim)));
    uint32_t         x       = 0;

    for (; x + 16u <= w; x += 16u) {
        const uint16x8_t a0 = vld1q_u16(acc + x);
        const uint16x8_t a1 = vld1q_u16(acc + x + 8u);
        const uint16x8_t v0 = vminq_u16(vshrq_n_u16(vqaddq_u16(a0, c16), 5), vpmax16);
        const uint16x8_t v1 = vminq_u16(vshrq_n_u16(vqaddq_u16(a1, c16), 5), vpmax16);
        uint8x16_t       o8 = vcombine_u8(vmovn_u16(v0), vmovn_u16(v1));
        if (lim >= 0) {
            const uint8x16_t s8 = vld1q_u8(src + x);
            const uint8x16_t lo = vqsubq_u8(s8, vlim8);
            const uint8x16_t hi = vminq_u8(vqaddq_u8(s8, vlim8), vpmax8);
            o8                  = vminq_u8(vmaxq_u8(o8, lo), hi);
        }
        vst1q_u8(dst + x, o8);
    }
    for (; x < w; ++x) {
        uint32_t v = ((uint32_t)acc[x] + 16u) >> 5;
        if (v > pmax) {
            v = pmax;
        }
        if (lim >= 0) {
            const int32_t s  = (int32_t)src[x];
            const int32_t lo = (s > lim) ? (s - lim) : 0;
            const int32_t hi = (s + lim < (int32_t)pmax) ? (s + lim) : (int32_t)pmax;
            if ((int32_t)v < lo) {
                v = (uint32_t)lo;
            } else if ((int32_t)v > hi) {
                v = (uint32_t)hi;
            }
        }
        dst[x] = (uint8_t)v;
    }
}

void svt_mcd_simd_to_pixels_u16_neon(uint16_t* dst, const uint32_t* acc, const uint16_t* src, uint32_t w, uint32_t pmax,
                                     int32_t lim) {
    const uint32x4_t c16    = vdupq_n_u32(16);
    const uint32x4_t vpmaxu = vdupq_n_u32(pmax);
    const int32x4_t  vpmaxs = vdupq_n_s32((int32_t)pmax);
    const int32x4_t  vlim   = vdupq_n_s32(lim);
    const int32x4_t  vzero  = vdupq_n_s32(0);
    uint32_t         x      = 0;

    for (; x + 4u <= w; x += 4u) {
        uint32x4_t v = vminq_u32(vshrq_n_u32(vaddq_u32(vld1q_u32(acc + x), c16), 5), vpmaxu);
        if (lim >= 0) {
            const int32x4_t s  = vreinterpretq_s32_u32(vmovl_u16(vld1_u16(src + x)));
            const int32x4_t lo = vmaxq_s32(vsubq_s32(s, vlim), vzero);
            const int32x4_t hi = vminq_s32(vaddq_s32(s, vlim), vpmaxs);
            v                  = vreinterpretq_u32_s32(vminq_s32(vmaxq_s32(vreinterpretq_s32_u32(v), lo), hi));
        }
        vst1_u16(dst + x, vmovn_u32(v));
    }
    for (; x < w; ++x) {
        uint32_t v = (acc[x] + 16u) >> 5;
        if (v > pmax) {
            v = pmax;
        }
        if (lim >= 0) {
            const int32_t s  = (int32_t)src[x];
            const int32_t lo = (s > lim) ? (s - lim) : 0;
            const int32_t hi = (s + lim < (int32_t)pmax) ? (s + lim) : (int32_t)pmax;
            if ((int32_t)v < lo) {
                v = (uint32_t)lo;
            } else if ((int32_t)v > hi) {
                v = (uint32_t)hi;
            }
        }
        dst[x] = (uint16_t)v;
    }
}

void svt_mcd_simd_degrain_ov_u8_neon(uint16_t* dst, int32_t dst_stride, const uint8_t* src, int32_t src_stride,
                                     const uint8_t* const* refs, const int32_t* ref_strides, uint32_t n_refs,
                                     uint16_t wsrc, const uint16_t* wrefs, const int16_t* win, int32_t win_stride,
                                     uint32_t bw, uint32_t bh) {
    const uint16x8_t v128  = vdupq_n_u16(128);
    const uint16x8_t vwsrc = vdupq_n_u16(wsrc);
    for (uint32_t y = 0; y < bh; ++y) {
        uint16_t*      drow = dst + (ptrdiff_t)y * dst_stride;
        const uint8_t* srow = src + (ptrdiff_t)y * src_stride;
        const int16_t* wrow = win + (ptrdiff_t)y * win_stride;
        uint32_t       x    = 0;
        for (; x + 8u <= bw; x += 8u) {
            uint16x8_t sum = vmlaq_u16(v128, vmovl_u8(vld1_u8(srow + x)), vwsrc);
            for (uint32_t r = 0; r < n_refs; ++r) {
                if (!wrefs[r]) {
                    continue;
                }
                const uint8_t* rptr = refs[r] + (ptrdiff_t)y * ref_strides[r] + x;
                sum                 = vmlaq_n_u16(sum, vmovl_u8(vld1_u8(rptr)), wrefs[r]);
            }
            const uint16x8_t pix = vshrq_n_u16(sum, 8);
            const uint16x8_t w   = vreinterpretq_u16_s16(vld1q_s16(wrow + x));
            const uint32x4_t lo  = vshrq_n_u32(vmull_u16(vget_low_u16(pix), vget_low_u16(w)), 6);
            const uint32x4_t hi  = vshrq_n_u32(vmull_u16(vget_high_u16(pix), vget_high_u16(w)), 6);
            const uint16x8_t add = vcombine_u16(vmovn_u32(lo), vmovn_u32(hi));
            vst1q_u16(drow + x, vaddq_u16(vld1q_u16(drow + x), add));
        }
        for (; x < bw; ++x) {
            uint16_t sum = (uint16_t)(128u + (uint16_t)srow[x] * wsrc);
            for (uint32_t r = 0; r < n_refs; ++r) {
                if (wrefs[r]) {
                    sum = (uint16_t)(sum + (uint16_t)refs[r][(ptrdiff_t)y * ref_strides[r] + x] * wrefs[r]);
                }
            }
            const uint32_t pix = (uint32_t)(sum >> 8);
            drow[x]            = (uint16_t)(drow[x] + (uint16_t)((pix * (uint32_t)(uint16_t)wrow[x]) >> 6));
        }
    }
}

void svt_mcd_simd_degrain_ov_u16_neon(uint32_t* dst, int32_t dst_stride, const uint16_t* src, int32_t src_stride,
                                      const uint16_t* const* refs, const int32_t* ref_strides, uint32_t n_refs,
                                      uint16_t wsrc, const uint16_t* wrefs, const int16_t* win, int32_t win_stride,
                                      uint32_t bw, uint32_t bh) {
    const uint32x4_t v128  = vdupq_n_u32(128);
    const uint32x4_t vwsrc = vdupq_n_u32(wsrc);
    for (uint32_t y = 0; y < bh; ++y) {
        uint32_t*       drow = dst + (ptrdiff_t)y * dst_stride;
        const uint16_t* srow = src + (ptrdiff_t)y * src_stride;
        const int16_t*  wrow = win + (ptrdiff_t)y * win_stride;
        uint32_t        x    = 0;
        for (; x + 4u <= bw; x += 4u) {
            uint32x4_t sum = vmlaq_u32(v128, vmovl_u16(vld1_u16(srow + x)), vwsrc);
            for (uint32_t r = 0; r < n_refs; ++r) {
                if (!wrefs[r]) {
                    continue;
                }
                const uint16_t* rptr = refs[r] + (ptrdiff_t)y * ref_strides[r] + x;
                sum                  = vmlaq_n_u32(sum, vmovl_u16(vld1_u16(rptr)), (uint32_t)wrefs[r]);
            }
            const uint32x4_t pix = vshrq_n_u32(sum, 8);
            const uint32x4_t w   = vmovl_u16(vreinterpret_u16_s16(vld1_s16(wrow + x)));
            const uint32x4_t add = vshrq_n_u32(vmulq_u32(pix, w), 6);
            vst1q_u32(drow + x, vaddq_u32(vld1q_u32(drow + x), add));
        }
        for (; x < bw; ++x) {
            uint32_t sum = 128u + (uint32_t)srow[x] * wsrc;
            for (uint32_t r = 0; r < n_refs; ++r) {
                if (wrefs[r]) {
                    sum += (uint32_t)refs[r][(ptrdiff_t)y * ref_strides[r] + x] * wrefs[r];
                }
            }
            const uint32_t pix = sum >> 8;
            drow[x] += (pix * (uint32_t)(uint16_t)wrow[x]) >> 6;
        }
    }
}

void svt_mcd_simd_r2_accum_u8_cell4_neon(const uint8_t* a, uint32_t sa_stride, const uint8_t* b, uint32_t sb_stride,
                                         uint32_t cw, uint32_t ch, uint64_t* out_sa, uint64_t* out_sb,
                                         uint64_t* out_sa2, uint64_t* out_sb2, uint64_t* out_sd2) {
    uint64x2_t   acc_sa = vdupq_n_u64(0), acc_sb = vdupq_n_u64(0);
    uint64x2_t   acc_sa2 = vdupq_n_u64(0), acc_sb2 = vdupq_n_u64(0), acc_sd2 = vdupq_n_u64(0);
    uint64_t     t_sa = 0u, t_sb = 0u, t_sa2 = 0u, t_sb2 = 0u, t_sd2 = 0u;
    const size_t ra_step = (size_t)sa_stride << 2u;
    const size_t rb_step = (size_t)sb_stride << 2u;
    for (uint32_t cy = 0u; cy < ch; ++cy) {
        const uint8_t* ra = a;
        const uint8_t* rb = b;
        uint32_t       cx = 0u;
        for (; cx + 2u <= cw; cx += 2u) {
            uint16x8_t sa16 = vdupq_n_u16(0), sb16 = vdupq_n_u16(0);
            for (uint32_t sy = 0u; sy < 4u; ++sy) {
                sa16 = vaddw_u8(sa16, vld1_u8(ra + (size_t)sy * sa_stride));
                sb16 = vaddw_u8(sb16, vld1_u8(rb + (size_t)sy * sb_stride));
            }
            const uint32x2_t va  = vdup_n_u32(0);
            const uint32_t   a0  = vaddlv_u16(vget_low_u16(sa16));
            const uint32_t   a1  = vaddlv_u16(vget_high_u16(sa16));
            const uint32_t   b0  = vaddlv_u16(vget_low_u16(sb16));
            const uint32_t   b1  = vaddlv_u16(vget_high_u16(sb16));
            const uint32x2_t va2 = vset_lane_u32(a1, vset_lane_u32(a0, va, 0), 1);
            const uint32x2_t vb2 = vset_lane_u32(b1, vset_lane_u32(b0, va, 0), 1);
            const uint32x2_t ad  = vabd_u32(va2, vb2);
            acc_sa               = vaddq_u64(acc_sa, vmovl_u32(va2));
            acc_sb               = vaddq_u64(acc_sb, vmovl_u32(vb2));
            acc_sa2              = vmlal_u32(acc_sa2, va2, va2);
            acc_sb2              = vmlal_u32(acc_sb2, vb2, vb2);
            acc_sd2              = vmlal_u32(acc_sd2, ad, ad);
            ra += 8u;
            rb += 8u;
        }
        for (; cx < cw; ++cx) {
            uint32_t va = 0u, vb = 0u;
            for (uint32_t sy = 0u; sy < 4u; ++sy) {
                const uint8_t* pa = ra + (size_t)sy * sa_stride;
                const uint8_t* pb = rb + (size_t)sy * sb_stride;
                va += (uint32_t)pa[0] + pa[1] + pa[2] + pa[3];
                vb += (uint32_t)pb[0] + pb[1] + pb[2] + pb[3];
            }
            const int64_t d = (int64_t)va - (int64_t)vb;
            t_sa += va;
            t_sb += vb;
            t_sa2 += (uint64_t)va * va;
            t_sb2 += (uint64_t)vb * vb;
            t_sd2 += (uint64_t)(d * d);
            ra += 4u;
            rb += 4u;
        }
        a += ra_step;
        b += rb_step;
    }
    *out_sa  = t_sa + vaddvq_u64(acc_sa);
    *out_sb  = t_sb + vaddvq_u64(acc_sb);
    *out_sa2 = t_sa2 + vaddvq_u64(acc_sa2);
    *out_sb2 = t_sb2 + vaddvq_u64(acc_sb2);
    *out_sd2 = t_sd2 + vaddvq_u64(acc_sd2);
}

void svt_mcd_simd_r2_accum_u16_cell4_neon(const uint16_t* a, uint32_t sa_stride, const uint16_t* b, uint32_t sb_stride,
                                          uint32_t cw, uint32_t ch, uint32_t pmax, uint64_t* out_sa, uint64_t* out_sb,
                                          uint64_t* out_sa2, uint64_t* out_sb2, uint64_t* out_sd2) {
    const uint16x8_t vpmax = vdupq_n_u16((uint16_t)(pmax > 65535u ? 65535u : pmax));
    uint64x2_t       acc_sa = vdupq_n_u64(0), acc_sb = vdupq_n_u64(0);
    uint64x2_t       acc_sa2 = vdupq_n_u64(0), acc_sb2 = vdupq_n_u64(0), acc_sd2 = vdupq_n_u64(0);
    uint64_t         t_sa = 0u, t_sb = 0u, t_sa2 = 0u, t_sb2 = 0u, t_sd2 = 0u;
    const size_t     ra_step = (size_t)sa_stride << 2u;
    const size_t     rb_step = (size_t)sb_stride << 2u;
    for (uint32_t cy = 0u; cy < ch; ++cy) {
        const uint16_t* ra = a;
        const uint16_t* rb = b;
        uint32_t        cx = 0u;
        for (; cx + 2u <= cw; cx += 2u) {
            uint32x4_t sal = vdupq_n_u32(0), sah = vdupq_n_u32(0);
            uint32x4_t sbl = vdupq_n_u32(0), sbh = vdupq_n_u32(0);
            for (uint32_t sy = 0u; sy < 4u; ++sy) {
                const uint16x8_t pa = vminq_u16(vld1q_u16(ra + (size_t)sy * sa_stride), vpmax);
                const uint16x8_t pb = vminq_u16(vld1q_u16(rb + (size_t)sy * sb_stride), vpmax);
                sal                 = vaddw_u16(sal, vget_low_u16(pa));
                sah                 = vaddw_u16(sah, vget_high_u16(pa));
                sbl                 = vaddw_u16(sbl, vget_low_u16(pb));
                sbh                 = vaddw_u16(sbh, vget_high_u16(pb));
            }
            const uint32x2_t z   = vdup_n_u32(0);
            const uint32x2_t va2 = vset_lane_u32(vaddvq_u32(sah), vset_lane_u32(vaddvq_u32(sal), z, 0), 1);
            const uint32x2_t vb2 = vset_lane_u32(vaddvq_u32(sbh), vset_lane_u32(vaddvq_u32(sbl), z, 0), 1);
            const uint32x2_t ad  = vabd_u32(va2, vb2);
            acc_sa               = vaddq_u64(acc_sa, vmovl_u32(va2));
            acc_sb               = vaddq_u64(acc_sb, vmovl_u32(vb2));
            acc_sa2              = vmlal_u32(acc_sa2, va2, va2);
            acc_sb2              = vmlal_u32(acc_sb2, vb2, vb2);
            acc_sd2              = vmlal_u32(acc_sd2, ad, ad);
            ra += 8u;
            rb += 8u;
        }
        for (; cx < cw; ++cx) {
            uint32_t va = 0u, vb = 0u;
            for (uint32_t sy = 0u; sy < 4u; ++sy) {
                const uint16_t* pa = ra + (size_t)sy * sa_stride;
                const uint16_t* pb = rb + (size_t)sy * sb_stride;
                for (uint32_t sx = 0u; sx < 4u; ++sx) {
                    va += pa[sx] <= pmax ? pa[sx] : pmax;
                    vb += pb[sx] <= pmax ? pb[sx] : pmax;
                }
            }
            const int64_t d = (int64_t)va - (int64_t)vb;
            t_sa += va;
            t_sb += vb;
            t_sa2 += (uint64_t)va * va;
            t_sb2 += (uint64_t)vb * vb;
            t_sd2 += (uint64_t)(d * d);
            ra += 4u;
            rb += 4u;
        }
        a += ra_step;
        b += rb_step;
    }
    *out_sa  = t_sa + vaddvq_u64(acc_sa);
    *out_sb  = t_sb + vaddvq_u64(acc_sb);
    *out_sa2 = t_sa2 + vaddvq_u64(acc_sa2);
    *out_sb2 = t_sb2 + vaddvq_u64(acc_sb2);
    *out_sd2 = t_sd2 + vaddvq_u64(acc_sd2);
}
