/*
 * Copyright (c) 2006, A.G.Balakhnin aka Fizick (MVTools)
 * Copyright (c) 2024-2026, Fredrik Mellbin (MVUtensils)
 * Copyright (c) 2026, Uranite
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */
// every kernel bit-identical to scalar C reference in mc_denoise_degrain.c

#include <arm_sve.h>
#include <stddef.h>
#include <stdint.h>

#include "mc_denoise.h"
#include "mc_denoise_simd.h"
#include "common_dsp_rtcd.h"

#if HAVE_SVE2
void svt_mcd_simd_degrain_blk_u8_sve2(uint8_t* dst, int32_t dst_stride, const uint8_t* src, int32_t src_stride,
                                      const uint8_t* const* refs, const int32_t* ref_strides, uint32_t n_refs,
                                      uint16_t wsrc, const uint16_t* wrefs, uint32_t bw, uint32_t bh) {
    const svuint16_t v128  = svdup_n_u16(128);
    const svuint16_t vwsrc = svdup_n_u16(wsrc);
    const uint32_t   vl16  = (uint32_t)svcnth();

    for (uint32_t y = 0; y < bh; ++y) {
        const uint8_t* srow = src + (ptrdiff_t)y * src_stride;
        uint8_t*       drow = dst + (ptrdiff_t)y * dst_stride;
        for (uint32_t x = 0; x < bw; x += vl16) {
            const svbool_t   pg  = svwhilelt_b16(x, bw);
            const svuint16_t sv  = svld1ub_u16(pg, srow + x);
            svuint16_t       sum = svmla_u16_x(pg, v128, sv, vwsrc);
            for (uint32_t r = 0; r < n_refs; ++r) {
                if (!wrefs[r]) {
                    continue;
                }
                const svuint16_t rv = svld1ub_u16(pg, refs[r] + (ptrdiff_t)y * ref_strides[r] + x);
                sum                 = svmla_u16_x(pg, sum, rv, svdup_n_u16(wrefs[r]));
            }
            svst1b_u16(pg, drow + x, svlsr_n_u16_x(pg, sum, 8));
        }
    }
}

void svt_mcd_simd_degrain_blk_u16_sve2(uint16_t* dst, int32_t dst_stride, const uint16_t* src, int32_t src_stride,
                                       const uint16_t* const* refs, const int32_t* ref_strides, uint32_t n_refs,
                                       uint16_t wsrc, const uint16_t* wrefs, uint32_t bw, uint32_t bh) {
    const svuint32_t v128  = svdup_n_u32(128);
    const svuint16_t vwsrc = svdup_n_u16(wsrc);
    const uint32_t   vl16  = (uint32_t)svcnth();

    if (n_refs == 1u) {
        const uint16_t* const r0  = refs[0];
        const int32_t         rs0 = ref_strides[0];
        const svuint16_t      wr0 = svdup_n_u16(wrefs[0]);
        if (bw <= vl16) {
            const svbool_t pg = svwhilelt_b16(0u, bw);
            for (uint32_t y = 0; y < bh; ++y) {
                const svuint16_t sv   = svld1_u16(pg, src + (ptrdiff_t)y * src_stride);
                const svuint16_t rv   = svld1_u16(pg, r0 + (ptrdiff_t)y * rs0);
                svuint32_t       sume = svmlalb_u32(v128, sv, vwsrc);
                svuint32_t       sumo = svmlalt_u32(v128, sv, vwsrc);
                sume                  = svmlalb_u32(sume, rv, wr0);
                sumo                  = svmlalt_u32(sumo, rv, wr0);
                svuint16_t out        = svshrnb_n_u32(sume, 8);
                out                   = svshrnt_n_u32(out, sumo, 8);
                svst1_u16(pg, dst + (ptrdiff_t)y * dst_stride, out);
            }
            return;
        }
        for (uint32_t y = 0; y < bh; ++y) {
            const uint16_t* srow = src + (ptrdiff_t)y * src_stride;
            const uint16_t* rrow = r0 + (ptrdiff_t)y * rs0;
            uint16_t*       drow = dst + (ptrdiff_t)y * dst_stride;
            for (uint32_t x = 0; x < bw; x += vl16) {
                const svbool_t   pg   = svwhilelt_b16(x, bw);
                const svuint16_t sv   = svld1_u16(pg, srow + x);
                const svuint16_t rv   = svld1_u16(pg, rrow + x);
                svuint32_t       sume = svmlalb_u32(v128, sv, vwsrc);
                svuint32_t       sumo = svmlalt_u32(v128, sv, vwsrc);
                sume                  = svmlalb_u32(sume, rv, wr0);
                sumo                  = svmlalt_u32(sumo, rv, wr0);
                svuint16_t out        = svshrnb_n_u32(sume, 8);
                out                   = svshrnt_n_u32(out, sumo, 8);
                svst1_u16(pg, drow + x, out);
            }
        }
        return;
    }

    if (n_refs == 2u) {
        const uint16_t* const r0  = refs[0];
        const uint16_t* const r1  = refs[1];
        const int32_t         rs0 = ref_strides[0];
        const int32_t         rs1 = ref_strides[1];
        const svuint16_t      wr0 = svdup_n_u16(wrefs[0]);
        const svuint16_t      wr1 = svdup_n_u16(wrefs[1]);
        if (bw <= vl16) {
            const svbool_t pg = svwhilelt_b16(0u, bw);
            for (uint32_t y = 0; y < bh; ++y) {
                const svuint16_t sv   = svld1_u16(pg, src + (ptrdiff_t)y * src_stride);
                const svuint16_t av   = svld1_u16(pg, r0 + (ptrdiff_t)y * rs0);
                const svuint16_t bv   = svld1_u16(pg, r1 + (ptrdiff_t)y * rs1);
                svuint32_t       sume = svmlalb_u32(v128, sv, vwsrc);
                svuint32_t       sumo = svmlalt_u32(v128, sv, vwsrc);
                sume                  = svmlalb_u32(sume, av, wr0);
                sumo                  = svmlalt_u32(sumo, av, wr0);
                sume                  = svmlalb_u32(sume, bv, wr1);
                sumo                  = svmlalt_u32(sumo, bv, wr1);
                svuint16_t out        = svshrnb_n_u32(sume, 8);
                out                   = svshrnt_n_u32(out, sumo, 8);
                svst1_u16(pg, dst + (ptrdiff_t)y * dst_stride, out);
            }
            return;
        }
        for (uint32_t y = 0; y < bh; ++y) {
            const uint16_t* srow  = src + (ptrdiff_t)y * src_stride;
            const uint16_t* r0row = r0 + (ptrdiff_t)y * rs0;
            const uint16_t* r1row = r1 + (ptrdiff_t)y * rs1;
            uint16_t*       drow  = dst + (ptrdiff_t)y * dst_stride;
            for (uint32_t x = 0; x < bw; x += vl16) {
                const svbool_t   pg   = svwhilelt_b16(x, bw);
                const svuint16_t sv   = svld1_u16(pg, srow + x);
                const svuint16_t av   = svld1_u16(pg, r0row + x);
                const svuint16_t bv   = svld1_u16(pg, r1row + x);
                svuint32_t       sume = svmlalb_u32(v128, sv, vwsrc);
                svuint32_t       sumo = svmlalt_u32(v128, sv, vwsrc);
                sume                  = svmlalb_u32(sume, av, wr0);
                sumo                  = svmlalt_u32(sumo, av, wr0);
                sume                  = svmlalb_u32(sume, bv, wr1);
                sumo                  = svmlalt_u32(sumo, bv, wr1);
                svuint16_t out        = svshrnb_n_u32(sume, 8);
                out                   = svshrnt_n_u32(out, sumo, 8);
                svst1_u16(pg, drow + x, out);
            }
        }
        return;
    }

    for (uint32_t y = 0; y < bh; ++y) {
        const uint16_t* srow = src + (ptrdiff_t)y * src_stride;
        uint16_t*       drow = dst + (ptrdiff_t)y * dst_stride;
        for (uint32_t x = 0; x < bw; x += vl16) {
            const svbool_t   pg   = svwhilelt_b16(x, bw);
            const svuint16_t sv   = svld1_u16(pg, srow + x);
            svuint32_t       sume = svmlalb_u32(v128, sv, vwsrc);
            svuint32_t       sumo = svmlalt_u32(v128, sv, vwsrc);
            for (uint32_t r = 0; r < n_refs; ++r) {
                if (!wrefs[r]) {
                    continue;
                }
                const svuint16_t rv = svld1_u16(pg, refs[r] + (ptrdiff_t)y * ref_strides[r] + x);
                const svuint16_t wr = svdup_n_u16(wrefs[r]);
                sume                = svmlalb_u32(sume, rv, wr);
                sumo                = svmlalt_u32(sumo, rv, wr);
            }
            svuint16_t out = svshrnb_n_u32(sume, 8);
            out            = svshrnt_n_u32(out, sumo, 8);
            svst1_u16(pg, drow + x, out);
        }
    }
}

void svt_mcd_simd_overlap_add_u8_sve2(uint16_t* dst, int32_t dst_stride, const uint8_t* src, int32_t src_stride,
                                      const int16_t* win, int32_t win_stride, uint32_t bw, uint32_t bh) {
    const uint32_t vl32 = (uint32_t)svcntw();
    for (uint32_t y = 0; y < bh; ++y) {
        uint16_t*      drow = dst + (ptrdiff_t)y * dst_stride;
        const uint8_t* srow = src + (ptrdiff_t)y * src_stride;
        const int16_t* wrow = win + (ptrdiff_t)y * win_stride;
        for (uint32_t x = 0; x < bw; x += vl32) {
            const svbool_t   pg = svwhilelt_b32(x, bw);
            const svuint32_t s  = svld1ub_u32(pg, srow + x);
            const svuint32_t w  = svld1uh_u32(pg, (const uint16_t*)(const void*)(wrow + x));
            const svuint32_t d  = svld1uh_u32(pg, drow + x);
            const svuint32_t p  = svlsr_n_u32_x(pg, svmul_u32_x(pg, s, w), 6);
            svst1h_u32(pg, drow + x, svadd_u32_x(pg, d, p));
        }
    }
}

void svt_mcd_simd_overlap_add_u16_sve2(uint32_t* dst, int32_t dst_stride, const uint16_t* src, int32_t src_stride,
                                       const int16_t* win, int32_t win_stride, uint32_t bw, uint32_t bh) {
    const svbool_t pg32 = svptrue_b32();
    const uint32_t vl16 = (uint32_t)svcnth();
    const uint32_t vl32 = (uint32_t)svcntw();

    for (uint32_t y = 0; y < bh; ++y) {
        uint32_t*       drow = dst + (ptrdiff_t)y * dst_stride;
        const uint16_t* srow = src + (ptrdiff_t)y * src_stride;
        const int16_t*  wrow = win + (ptrdiff_t)y * win_stride;
        uint32_t        x    = 0;
        for (; x + vl16 <= bw; x += vl16) {
            const svuint16_t   s  = svld1_u16(svptrue_b16(), srow + x);
            const svuint16_t   w  = svld1_u16(svptrue_b16(), (const uint16_t*)(const void*)(wrow + x));
            const svuint32x2_t d  = svld2_u32(pg32, drow + x);
            const svuint32_t   pe = svlsr_n_u32_x(pg32, svmullb_u32(s, w), 6);
            const svuint32_t   po = svlsr_n_u32_x(pg32, svmullt_u32(s, w), 6);
            const svuint32x2_t dn = svcreate2_u32(svadd_u32_x(pg32, svget2_u32(d, 0), pe),
                                                  svadd_u32_x(pg32, svget2_u32(d, 1), po));
            svst2_u32(pg32, drow + x, dn);
        }
        for (; x < bw; x += vl32) {
            const svbool_t   pg = svwhilelt_b32(x, bw);
            const svuint32_t s  = svld1uh_u32(pg, srow + x);
            const svuint32_t w  = svld1uh_u32(pg, (const uint16_t*)(const void*)(wrow + x));
            const svuint32_t d  = svld1_u32(pg, drow + x);
            const svuint32_t p  = svlsr_n_u32_x(pg, svmul_u32_x(pg, s, w), 6);
            svst1_u32(pg, drow + x, svadd_u32_x(pg, d, p));
        }
    }
}

void svt_mcd_simd_to_pixels_u8_sve2(uint8_t* dst, const uint16_t* acc, const uint8_t* src, uint32_t w, uint32_t pmax,
                                    int32_t lim) {
    const svuint16_t c16     = svdup_n_u16(16);
    const svuint16_t vpmax16 = svdup_n_u16((uint16_t)pmax);
    const svuint16_t vlim16  = svdup_n_u16((uint16_t)(lim > 255 ? 255 : (lim < 0 ? 0 : lim)));
    const uint32_t   vl16    = (uint32_t)svcnth();

    for (uint32_t x = 0; x < w; x += vl16) {
        const svbool_t   pg = svwhilelt_b16(x, w);
        const svuint16_t a  = svld1_u16(pg, acc + x);
        svuint16_t       v  = svmin_u16_x(pg, svlsr_n_u16_x(pg, svqadd_u16(a, c16), 5), vpmax16);
        if (lim >= 0) {
            const svuint16_t s  = svld1ub_u16(pg, src + x);
            const svuint16_t lo = svqsub_u16(s, vlim16);
            const svuint16_t hi = svmin_u16_x(pg, svadd_u16_x(pg, s, vlim16), vpmax16);
            v                   = svmin_u16_x(pg, svmax_u16_x(pg, v, lo), hi);
        }
        svst1b_u16(pg, dst + x, v);
    }
}

void svt_mcd_simd_to_pixels_u16_sve2(uint16_t* dst, const uint32_t* acc, const uint16_t* src, uint32_t w, uint32_t pmax,
                                     int32_t lim) {
    const svuint32_t c16    = svdup_n_u32(16);
    const svuint32_t vpmaxu = svdup_n_u32(pmax);
    const svint32_t  vpmaxs = svdup_n_s32((int32_t)pmax);
    const svint32_t  vlim   = svdup_n_s32(lim);
    const svint32_t  vzero  = svdup_n_s32(0);
    const uint32_t   vl32   = (uint32_t)svcntw();

    for (uint32_t x = 0; x < w; x += vl32) {
        const svbool_t pg = svwhilelt_b32(x, w);
        svuint32_t     v  = svmin_u32_x(pg, svlsr_n_u32_x(pg, svadd_u32_x(pg, svld1_u32(pg, acc + x), c16), 5), vpmaxu);
        if (lim >= 0) {
            const svint32_t s  = svld1uh_s32(pg, src + x);
            const svint32_t lo = svmax_s32_x(pg, svsub_s32_x(pg, s, vlim), vzero);
            const svint32_t hi = svmin_s32_x(pg, svadd_s32_x(pg, s, vlim), vpmaxs);
            v = svreinterpret_u32_s32(svmin_s32_x(pg, svmax_s32_x(pg, svreinterpret_s32_u32(v), lo), hi));
        }
        svst1h_u32(pg, dst + x, v);
    }
}
#endif // HAVE_SVE2
