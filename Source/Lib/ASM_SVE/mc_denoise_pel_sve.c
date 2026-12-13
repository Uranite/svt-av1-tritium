/*
 * Copyright (c) 2006, A.G.Balakhnin aka Fizick (MVTools)
 * Copyright (c) 2024-2026, Fredrik Mellbin (MVUtensils)
 * Copyright (c) 2026, Uranite
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */
// bit-identical to scalar reference in mc_denoise_pel.c

#include "definitions.h"
#include "mc_denoise.h"
#include "mc_denoise_simd.h"
#include "common_dsp_rtcd.h"

#if HAVE_SVE

#include <arm_sve.h>
#include <string.h>

static inline uint32_t pel_minu_sve(uint32_t a, uint32_t b) {
    return a < b ? a : b;
}

static inline svuint8_t sve_rhadd_u8(svbool_t pg, svuint8_t a, svuint8_t b) {
    return svsub_u8_x(pg, svorr_u8_x(pg, a, b), svlsr_n_u8_x(pg, sveor_u8_x(pg, a, b), 1));
}

static inline svuint16_t sve_rhadd_u16(svbool_t pg, svuint16_t a, svuint16_t b) {
    return svsub_u16_x(pg, svorr_u16_x(pg, a, b), svlsr_n_u16_x(pg, sveor_u16_x(pg, a, b), 1));
}

void svt_mcd_simd_reduce_row_u8_sve(const uint8_t* src, uint32_t sstride, uint32_t src_w, uint32_t src_h, uint32_t y,
                                    uint32_t w2, uint32_t h2, int32_t rfilter, uint8_t* dst, uint8_t* tmp) {
    const uint32_t y0   = pel_minu_sve(2u * y, src_h - 1u);
    const uint32_t y1   = pel_minu_sve(2u * y + 1u, src_h - 1u);
    const uint8_t* r0   = src + (size_t)y0 * sstride;
    const uint8_t* r1   = src + (size_t)y1 * sstride;
    const uint32_t vl8  = (uint32_t)svcntb();
    const uint32_t vl16 = (uint32_t)svcnth();

    if (rfilter == 0) {
        const svbool_t pg8  = svptrue_b8();
        const svbool_t pg16 = svptrue_b16();
        uint32_t       x    = 0;
        for (; x + vl8 <= w2 && 2u * (x + vl8) <= src_w; x += vl8) {
            const svuint8x2_t d0   = svld2_u8(pg8, r0 + 2u * x);
            const svuint8x2_t d1   = svld2_u8(pg8, r1 + 2u * x);
            const svuint8_t   r0e  = svget2_u8(d0, 0);
            const svuint8_t   r0o  = svget2_u8(d0, 1);
            const svuint8_t   r1e  = svget2_u8(d1, 0);
            const svuint8_t   r1o  = svget2_u8(d1, 1);
            const svuint16_t sum_l = svadd_n_u16_x(pg16,
                                                   svadd_u16_x(pg16,
                                                               svadd_u16_x(pg16, svunpklo_u16(r0e), svunpklo_u16(r0o)),
                                                               svadd_u16_x(pg16, svunpklo_u16(r1e), svunpklo_u16(r1o))),
                                                   2u);
            const svuint16_t sum_h = svadd_n_u16_x(pg16,
                                                   svadd_u16_x(pg16,
                                                               svadd_u16_x(pg16, svunpkhi_u16(r0e), svunpkhi_u16(r0o)),
                                                               svadd_u16_x(pg16, svunpkhi_u16(r1e), svunpkhi_u16(r1o))),
                                                   2u);
            const svuint8_t  lo    = svreinterpret_u8_u16(svlsr_n_u16_x(pg16, sum_l, 2));
            const svuint8_t  hi    = svreinterpret_u8_u16(svlsr_n_u16_x(pg16, sum_h, 2));
            svst1_u8(pg8, dst + x, svuzp1_u8(lo, hi));
        }
        for (; x < w2; ++x) {
            const uint32_t x0 = pel_minu_sve(2u * x, src_w - 1u);
            const uint32_t x1 = pel_minu_sve(2u * x + 1u, src_w - 1u);
            dst[x]            = (uint8_t)(((uint32_t)r0[x0] + r0[x1] + r1[x0] + r1[x1] + 2u) >> 2);
        }
        return;
    }

    const uint32_t sw2 = w2 * 2u;
    if (rfilter == 1) {
        if (y == 0 || y + 1u >= h2) {
            for (uint32_t x = 0; x < src_w; x += vl8) {
                const svbool_t pg = svwhilelt_b8(x, src_w);
                svst1_u8(pg, tmp + x, sve_rhadd_u8(pg, svld1_u8(pg, r0 + x), svld1_u8(pg, r1 + x)));
            }
        } else {
            const uint8_t* rm1 = src + (size_t)(2u * y - 1u) * sstride;
            const uint8_t* r2  = src + (size_t)pel_minu_sve(2u * y + 2u, src_h - 1u) * sstride;
            for (uint32_t x = 0; x < src_w; x += vl16) {
                const svbool_t   pg  = svwhilelt_b16(x, src_w);
                const svuint16_t a03 = svadd_u16_x(pg, svld1ub_u16(pg, rm1 + x), svld1ub_u16(pg, r2 + x));
                const svuint16_t a12 = svadd_u16_x(pg, svld1ub_u16(pg, r0 + x), svld1ub_u16(pg, r1 + x));
                const svuint16_t s   = svadd_u16_x(pg, a03, svmul_n_u16_x(pg, a12, 3u));
                svst1b_u16(pg, tmp + x, svlsr_n_u16_x(pg, svadd_n_u16_x(pg, s, 4u), 3));
            }
        }
        for (uint32_t x = src_w; x < sw2; ++x) {
            tmp[x] = tmp[src_w - 1u];
        }
        dst[0]              = (uint8_t)(((uint32_t)tmp[0] + tmp[1] + 1u) >> 1);
        uint32_t       x    = 1u;
        const svbool_t pg8  = svptrue_b8();
        const svbool_t pg16 = svptrue_b16();
        for (; x + vl8 < w2; x += vl8) {
            const svuint8x2_t p0  = svld2_u8(pg8, tmp + 2u * x - 1u);
            const svuint8x2_t p1  = svld2_u8(pg8, tmp + 2u * x + 1u);
            const svuint8_t   p00 = svget2_u8(p0, 0);
            const svuint8_t   p01 = svget2_u8(p0, 1);
            const svuint8_t   p10 = svget2_u8(p1, 0);
            const svuint8_t   p11 = svget2_u8(p1, 1);
            const svuint16_t  sl  = svadd_u16_x(
                pg16,
                svadd_u16_x(pg16, svunpklo_u16(p00), svunpklo_u16(p11)),
                svmul_n_u16_x(pg16, svadd_u16_x(pg16, svunpklo_u16(p01), svunpklo_u16(p10)), 3u));
            const svuint16_t sh = svadd_u16_x(
                pg16,
                svadd_u16_x(pg16, svunpkhi_u16(p00), svunpkhi_u16(p11)),
                svmul_n_u16_x(pg16, svadd_u16_x(pg16, svunpkhi_u16(p01), svunpkhi_u16(p10)), 3u));
            const svuint8_t lo = svreinterpret_u8_u16(svlsr_n_u16_x(pg16, svadd_n_u16_x(pg16, sl, 4u), 3));
            const svuint8_t hi = svreinterpret_u8_u16(svlsr_n_u16_x(pg16, svadd_n_u16_x(pg16, sh, 4u), 3));
            svst1_u8(pg8, dst + x, svuzp1_u8(lo, hi));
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
        for (uint32_t x = 0; x < src_w; x += vl8) {
            const svbool_t pg = svwhilelt_b8(x, src_w);
            svst1_u8(pg, tmp + x, sve_rhadd_u8(pg, svld1_u8(pg, r0 + x), svld1_u8(pg, r1 + x)));
        }
    } else {
        const uint8_t* rm2 = src + (size_t)(2u * y - 2u) * sstride;
        const uint8_t* rm1 = src + (size_t)(2u * y - 1u) * sstride;
        const uint8_t* r2  = src + (size_t)pel_minu_sve(2u * y + 2u, src_h - 1u) * sstride;
        const uint8_t* r3  = src + (size_t)pel_minu_sve(2u * y + 3u, src_h - 1u) * sstride;
        for (uint32_t x = 0; x < src_w; x += vl16) {
            const svbool_t   pg  = svwhilelt_b16(x, src_w);
            const svuint16_t a05 = svadd_u16_x(pg, svld1ub_u16(pg, rm2 + x), svld1ub_u16(pg, r3 + x));
            const svuint16_t a14 = svadd_u16_x(pg, svld1ub_u16(pg, rm1 + x), svld1ub_u16(pg, r2 + x));
            const svuint16_t a23 = svadd_u16_x(pg, svld1ub_u16(pg, r0 + x), svld1ub_u16(pg, r1 + x));
            const svuint16_t s   = svadd_u16_x(
                pg, svadd_u16_x(pg, a05, svmul_n_u16_x(pg, a14, 5u)), svmul_n_u16_x(pg, a23, 10u));
            svst1b_u16(pg, tmp + x, svlsr_n_u16_x(pg, svadd_n_u16_x(pg, s, 16u), 5));
        }
    }
    for (uint32_t x = src_w; x < sw2; ++x) {
        tmp[x] = tmp[src_w - 1u];
    }
    dst[0]              = (uint8_t)(((uint32_t)tmp[0] + tmp[1] + 1u) >> 1);
    uint32_t       x    = 1u;
    const svbool_t pg8  = svptrue_b8();
    const svbool_t pg16 = svptrue_b16();
    for (; x + vl8 < w2; x += vl8) {
        const svuint8x2_t p0   = svld2_u8(pg8, tmp + 2u * x - 2u);
        const svuint8x2_t p1   = svld2_u8(pg8, tmp + 2u * x);
        const svuint8x2_t p2   = svld2_u8(pg8, tmp + 2u * x + 2u);
        const svuint8_t   p00  = svget2_u8(p0, 0);
        const svuint8_t   p01  = svget2_u8(p0, 1);
        const svuint8_t   p10  = svget2_u8(p1, 0);
        const svuint8_t   p11  = svget2_u8(p1, 1);
        const svuint8_t   p20  = svget2_u8(p2, 0);
        const svuint8_t   p21  = svget2_u8(p2, 1);
        const svuint16_t  a05l = svadd_u16_x(pg16, svunpklo_u16(p00), svunpklo_u16(p21));
        const svuint16_t  a14l = svadd_u16_x(pg16, svunpklo_u16(p01), svunpklo_u16(p20));
        const svuint16_t  a23l = svadd_u16_x(pg16, svunpklo_u16(p10), svunpklo_u16(p11));
        const svuint16_t  sl   = svadd_u16_x(
            pg16, svadd_u16_x(pg16, a05l, svmul_n_u16_x(pg16, a14l, 5u)), svmul_n_u16_x(pg16, a23l, 10u));
        const svuint16_t a05h = svadd_u16_x(pg16, svunpkhi_u16(p00), svunpkhi_u16(p21));
        const svuint16_t a14h = svadd_u16_x(pg16, svunpkhi_u16(p01), svunpkhi_u16(p20));
        const svuint16_t a23h = svadd_u16_x(pg16, svunpkhi_u16(p10), svunpkhi_u16(p11));
        const svuint16_t sh   = svadd_u16_x(
            pg16, svadd_u16_x(pg16, a05h, svmul_n_u16_x(pg16, a14h, 5u)), svmul_n_u16_x(pg16, a23h, 10u));
        const svuint8_t lo = svreinterpret_u8_u16(svlsr_n_u16_x(pg16, svadd_n_u16_x(pg16, sl, 16u), 5));
        const svuint8_t hi = svreinterpret_u8_u16(svlsr_n_u16_x(pg16, svadd_n_u16_x(pg16, sh, 16u), 5));
        svst1_u8(pg8, dst + x, svuzp1_u8(lo, hi));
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

void svt_mcd_simd_reduce_row_u16_sve(const uint16_t* src, uint32_t sstride, uint32_t src_w, uint32_t src_h, uint32_t y,
                                     uint32_t w2, uint32_t h2, int32_t rfilter, uint16_t* dst, uint16_t* tmp) {
    const uint32_t  y0   = pel_minu_sve(2u * y, src_h - 1u);
    const uint32_t  y1   = pel_minu_sve(2u * y + 1u, src_h - 1u);
    const uint16_t* r0   = src + (size_t)y0 * sstride;
    const uint16_t* r1   = src + (size_t)y1 * sstride;
    const uint32_t  vl16 = (uint32_t)svcnth();
    const uint32_t  vl32 = (uint32_t)svcntw();

    if (rfilter == 0) {
        const svbool_t pg16 = svptrue_b16();
        const svbool_t pg32 = svptrue_b32();
        uint32_t       x    = 0;
        for (; x + vl16 <= w2 && 2u * (x + vl16) <= src_w; x += vl16) {
            const svuint16x2_t d0  = svld2_u16(pg16, r0 + 2u * x);
            const svuint16x2_t d1  = svld2_u16(pg16, r1 + 2u * x);
            const svuint16_t   r0e = svget2_u16(d0, 0);
            const svuint16_t   r0o = svget2_u16(d0, 1);
            const svuint16_t   r1e = svget2_u16(d1, 0);
            const svuint16_t   r1o = svget2_u16(d1, 1);
            const svuint32_t sum_l = svadd_n_u32_x(pg32,
                                                   svadd_u32_x(pg32,
                                                               svadd_u32_x(pg32, svunpklo_u32(r0e), svunpklo_u32(r0o)),
                                                               svadd_u32_x(pg32, svunpklo_u32(r1e), svunpklo_u32(r1o))),
                                                   2u);
            const svuint32_t sum_h = svadd_n_u32_x(pg32,
                                                   svadd_u32_x(pg32,
                                                               svadd_u32_x(pg32, svunpkhi_u32(r0e), svunpkhi_u32(r0o)),
                                                               svadd_u32_x(pg32, svunpkhi_u32(r1e), svunpkhi_u32(r1o))),
                                                   2u);
            const svuint16_t lo    = svreinterpret_u16_u32(svlsr_n_u32_x(pg32, sum_l, 2));
            const svuint16_t hi    = svreinterpret_u16_u32(svlsr_n_u32_x(pg32, sum_h, 2));
            svst1_u16(pg16, dst + x, svuzp1_u16(lo, hi));
        }
        for (; x < w2; ++x) {
            const uint32_t x0 = pel_minu_sve(2u * x, src_w - 1u);
            const uint32_t x1 = pel_minu_sve(2u * x + 1u, src_w - 1u);
            dst[x]            = (uint16_t)(((uint32_t)r0[x0] + r0[x1] + r1[x0] + r1[x1] + 2u) >> 2);
        }
        return;
    }

    const uint32_t sw2 = w2 * 2u;
    if (rfilter == 1) {
        if (y == 0 || y + 1u >= h2) {
            for (uint32_t x = 0; x < src_w; x += vl16) {
                const svbool_t pg = svwhilelt_b16(x, src_w);
                svst1_u16(pg, tmp + x, sve_rhadd_u16(pg, svld1_u16(pg, r0 + x), svld1_u16(pg, r1 + x)));
            }
        } else {
            const uint16_t* rm1 = src + (size_t)(2u * y - 1u) * sstride;
            const uint16_t* r2  = src + (size_t)pel_minu_sve(2u * y + 2u, src_h - 1u) * sstride;
            for (uint32_t x = 0; x < src_w; x += vl32) {
                const svbool_t   pg  = svwhilelt_b32(x, src_w);
                const svuint32_t a03 = svadd_u32_x(pg, svld1uh_u32(pg, rm1 + x), svld1uh_u32(pg, r2 + x));
                const svuint32_t a12 = svadd_u32_x(pg, svld1uh_u32(pg, r0 + x), svld1uh_u32(pg, r1 + x));
                const svuint32_t s   = svadd_u32_x(pg, a03, svmul_n_u32_x(pg, a12, 3u));
                svst1h_u32(pg, tmp + x, svlsr_n_u32_x(pg, svadd_n_u32_x(pg, s, 4u), 3));
            }
        }
        for (uint32_t x = src_w; x < sw2; ++x) {
            tmp[x] = tmp[src_w - 1u];
        }
        dst[0]              = (uint16_t)(((uint32_t)tmp[0] + tmp[1] + 1u) >> 1);
        uint32_t       x    = 1u;
        const svbool_t pg16 = svptrue_b16();
        const svbool_t pg32 = svptrue_b32();
        for (; x + vl16 < w2; x += vl16) {
            const svuint16x2_t p0  = svld2_u16(pg16, tmp + 2u * x - 1u);
            const svuint16x2_t p1  = svld2_u16(pg16, tmp + 2u * x + 1u);
            const svuint16_t   p00 = svget2_u16(p0, 0);
            const svuint16_t   p01 = svget2_u16(p0, 1);
            const svuint16_t   p10 = svget2_u16(p1, 0);
            const svuint16_t   p11 = svget2_u16(p1, 1);
            const svuint32_t   sl  = svadd_u32_x(
                pg32,
                svadd_u32_x(pg32, svunpklo_u32(p00), svunpklo_u32(p11)),
                svmul_n_u32_x(pg32, svadd_u32_x(pg32, svunpklo_u32(p01), svunpklo_u32(p10)), 3u));
            const svuint32_t sh = svadd_u32_x(
                pg32,
                svadd_u32_x(pg32, svunpkhi_u32(p00), svunpkhi_u32(p11)),
                svmul_n_u32_x(pg32, svadd_u32_x(pg32, svunpkhi_u32(p01), svunpkhi_u32(p10)), 3u));
            const svuint16_t lo = svreinterpret_u16_u32(svlsr_n_u32_x(pg32, svadd_n_u32_x(pg32, sl, 4u), 3));
            const svuint16_t hi = svreinterpret_u16_u32(svlsr_n_u32_x(pg32, svadd_n_u32_x(pg32, sh, 4u), 3));
            svst1_u16(pg16, dst + x, svuzp1_u16(lo, hi));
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
        for (uint32_t x = 0; x < src_w; x += vl16) {
            const svbool_t pg = svwhilelt_b16(x, src_w);
            svst1_u16(pg, tmp + x, sve_rhadd_u16(pg, svld1_u16(pg, r0 + x), svld1_u16(pg, r1 + x)));
        }
    } else {
        const uint16_t* rm2 = src + (size_t)(2u * y - 2u) * sstride;
        const uint16_t* rm1 = src + (size_t)(2u * y - 1u) * sstride;
        const uint16_t* r2  = src + (size_t)pel_minu_sve(2u * y + 2u, src_h - 1u) * sstride;
        const uint16_t* r3  = src + (size_t)pel_minu_sve(2u * y + 3u, src_h - 1u) * sstride;
        for (uint32_t x = 0; x < src_w; x += vl32) {
            const svbool_t   pg  = svwhilelt_b32(x, src_w);
            const svuint32_t a05 = svadd_u32_x(pg, svld1uh_u32(pg, rm2 + x), svld1uh_u32(pg, r3 + x));
            const svuint32_t a14 = svadd_u32_x(pg, svld1uh_u32(pg, rm1 + x), svld1uh_u32(pg, r2 + x));
            const svuint32_t a23 = svadd_u32_x(pg, svld1uh_u32(pg, r0 + x), svld1uh_u32(pg, r1 + x));
            const svuint32_t s   = svadd_u32_x(
                pg, svadd_u32_x(pg, a05, svmul_n_u32_x(pg, a14, 5u)), svmul_n_u32_x(pg, a23, 10u));
            svst1h_u32(pg, tmp + x, svlsr_n_u32_x(pg, svadd_n_u32_x(pg, s, 16u), 5));
        }
    }
    for (uint32_t x = src_w; x < sw2; ++x) {
        tmp[x] = tmp[src_w - 1u];
    }
    dst[0]              = (uint16_t)(((uint32_t)tmp[0] + tmp[1] + 1u) >> 1);
    uint32_t       x    = 1u;
    const svbool_t pg16 = svptrue_b16();
    const svbool_t pg32 = svptrue_b32();
    for (; x + vl16 < w2; x += vl16) {
        const svuint16x2_t p0   = svld2_u16(pg16, tmp + 2u * x - 2u);
        const svuint16x2_t p1   = svld2_u16(pg16, tmp + 2u * x);
        const svuint16x2_t p2   = svld2_u16(pg16, tmp + 2u * x + 2u);
        const svuint16_t   p00  = svget2_u16(p0, 0);
        const svuint16_t   p01  = svget2_u16(p0, 1);
        const svuint16_t   p10  = svget2_u16(p1, 0);
        const svuint16_t   p11  = svget2_u16(p1, 1);
        const svuint16_t   p20  = svget2_u16(p2, 0);
        const svuint16_t   p21  = svget2_u16(p2, 1);
        const svuint32_t   a05l = svadd_u32_x(pg32, svunpklo_u32(p00), svunpklo_u32(p21));
        const svuint32_t   a14l = svadd_u32_x(pg32, svunpklo_u32(p01), svunpklo_u32(p20));
        const svuint32_t   a23l = svadd_u32_x(pg32, svunpklo_u32(p10), svunpklo_u32(p11));
        const svuint32_t   sl   = svadd_u32_x(
            pg32, svadd_u32_x(pg32, a05l, svmul_n_u32_x(pg32, a14l, 5u)), svmul_n_u32_x(pg32, a23l, 10u));
        const svuint32_t a05h = svadd_u32_x(pg32, svunpkhi_u32(p00), svunpkhi_u32(p21));
        const svuint32_t a14h = svadd_u32_x(pg32, svunpkhi_u32(p01), svunpkhi_u32(p20));
        const svuint32_t a23h = svadd_u32_x(pg32, svunpkhi_u32(p10), svunpkhi_u32(p11));
        const svuint32_t sh   = svadd_u32_x(
            pg32, svadd_u32_x(pg32, a05h, svmul_n_u32_x(pg32, a14h, 5u)), svmul_n_u32_x(pg32, a23h, 10u));
        const svuint16_t lo = svreinterpret_u16_u32(svlsr_n_u32_x(pg32, svadd_n_u32_x(pg32, sl, 16u), 5));
        const svuint16_t hi = svreinterpret_u16_u32(svlsr_n_u32_x(pg32, svadd_n_u32_x(pg32, sh, 16u), 5));
        svst1_u16(pg16, dst + x, svuzp1_u16(lo, hi));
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

void svt_mcd_simd_pel_refine_u8_sve(const uint8_t* src, uint32_t sstride, uint32_t tw, uint32_t th, uint8_t* dst,
                                    uint32_t dstride, uint32_t maxval, int32_t mode) {
    const int16_t  imax = (int16_t)maxval;
    const uint32_t vl8  = (uint32_t)svcntb();
    const uint32_t vl16 = (uint32_t)svcnth();

    switch (mode) {
    case MCD_PEL_BILIN_H:
        for (uint32_t y = 0; y < th; ++y) {
            const uint8_t* s = src + (size_t)y * sstride;
            uint8_t*       d = dst + (size_t)y * dstride;
            for (uint32_t x = 0; x + 1u < tw; x += vl8) {
                const svbool_t pg = svwhilelt_b8(x, tw - 1u);
                svst1_u8(pg, d + x, sve_rhadd_u8(pg, svld1_u8(pg, s + x), svld1_u8(pg, s + x + 1u)));
            }
            d[tw - 1u] = s[tw - 1u];
        }
        break;
    case MCD_PEL_BILIN_V:
        for (uint32_t y = 0; y + 1u < th; ++y) {
            const uint8_t* s0 = src + (size_t)y * sstride;
            const uint8_t* s1 = src + (size_t)(y + 1u) * sstride;
            uint8_t*       d  = dst + (size_t)y * dstride;
            for (uint32_t x = 0; x < tw; x += vl8) {
                const svbool_t pg = svwhilelt_b8(x, tw);
                svst1_u8(pg, d + x, sve_rhadd_u8(pg, svld1_u8(pg, s0 + x), svld1_u8(pg, s1 + x)));
            }
        }
        memcpy(dst + (size_t)(th - 1u) * dstride, src + (size_t)(th - 1u) * sstride, tw);
        break;
    case MCD_PEL_BILIN_D:
        for (uint32_t y = 0; y + 1u < th; ++y) {
            const uint8_t* s0 = src + (size_t)y * sstride;
            const uint8_t* s1 = src + (size_t)(y + 1u) * sstride;
            uint8_t*       d  = dst + (size_t)y * dstride;
            for (uint32_t x = 0; x + 1u < tw; x += vl16) {
                const svbool_t   pg = svwhilelt_b16(x, tw - 1u);
                const svuint16_t a  = svadd_u16_x(pg, svld1ub_u16(pg, s0 + x), svld1ub_u16(pg, s0 + x + 1u));
                const svuint16_t b  = svadd_u16_x(pg, svld1ub_u16(pg, s1 + x), svld1ub_u16(pg, s1 + x + 1u));
                svst1b_u16(pg, d + x, svlsr_n_u16_x(pg, svadd_n_u16_x(pg, svadd_u16_x(pg, a, b), 2u), 2));
            }
            d[tw - 1u] = (uint8_t)(((uint32_t)s0[tw - 1u] + s1[tw - 1u] + 1u) >> 1);
        }
        {
            const uint8_t* s0 = src + (size_t)(th - 1u) * sstride;
            uint8_t*       d  = dst + (size_t)(th - 1u) * dstride;
            for (uint32_t x = 0; x + 1u < tw; x += vl8) {
                const svbool_t pg = svwhilelt_b8(x, tw - 1u);
                svst1_u8(pg, d + x, sve_rhadd_u8(pg, svld1_u8(pg, s0 + x), svld1_u8(pg, s0 + x + 1u)));
            }
            d[tw - 1u] = s0[tw - 1u];
        }
        break;
    case MCD_PEL_BICUB_H:
        for (uint32_t y = 0; y < th; ++y) {
            const uint8_t* s = src + (size_t)y * sstride;
            uint8_t*       d = dst + (size_t)y * dstride;
            if (tw <= 4u) {
                for (uint32_t x = 0; x + 1u < tw; ++x) {
                    d[x] = (uint8_t)(((uint32_t)s[x] + s[x + 1u] + 1u) >> 1);
                }
                d[tw - 1u] = s[tw - 1u];
            } else {
                d[0] = (uint8_t)(((uint32_t)s[0] + s[1] + 1u) >> 1);
                for (uint32_t x = 1u; x < tw - 3u; x += vl16) {
                    const svbool_t  pg  = svwhilelt_b16(x, tw - 3u);
                    const svint16_t s03 = svadd_s16_x(pg, svld1ub_s16(pg, s + x - 1u), svld1ub_s16(pg, s + x + 2u));
                    const svint16_t s12 = svadd_s16_x(pg, svld1ub_s16(pg, s + x), svld1ub_s16(pg, s + x + 1u));
                    const svint16_t t   = svsub_s16_x(pg, svmul_n_s16_x(pg, s12, 9), s03);
                    const svint16_t v   = svasr_n_s16_x(pg, svadd_n_s16_x(pg, t, 8), 4);
                    const svint16_t cl  = svmin_n_s16_x(pg, svmax_n_s16_x(pg, v, 0), imax);
                    svst1b_u16(pg, d + x, svreinterpret_u16_s16(cl));
                }
                for (uint32_t x = tw - 3u; x + 1u < tw; ++x) {
                    d[x] = (uint8_t)(((uint32_t)s[x] + s[x + 1u] + 1u) >> 1);
                }
                d[tw - 1u] = s[tw - 1u];
            }
        }
        break;
    case MCD_PEL_BICUB_V:
        for (uint32_t y = 0; y < th; ++y) {
            uint8_t* d = dst + (size_t)y * dstride;
            if (y + 1u == th) {
                memcpy(d, src + (size_t)y * sstride, tw);
            } else if (y < 1u || y + 3u >= th) {
                const uint8_t* s0 = src + (size_t)y * sstride;
                const uint8_t* s1 = src + (size_t)(y + 1u) * sstride;
                for (uint32_t x = 0; x < tw; x += vl8) {
                    const svbool_t pg = svwhilelt_b8(x, tw);
                    svst1_u8(pg, d + x, sve_rhadd_u8(pg, svld1_u8(pg, s0 + x), svld1_u8(pg, s1 + x)));
                }
            } else {
                const uint8_t* r0 = src + (size_t)(y - 1u) * sstride;
                const uint8_t* r1 = src + (size_t)y * sstride;
                const uint8_t* r2 = src + (size_t)(y + 1u) * sstride;
                const uint8_t* r3 = src + (size_t)(y + 2u) * sstride;
                for (uint32_t x = 0; x < tw; x += vl16) {
                    const svbool_t  pg  = svwhilelt_b16(x, tw);
                    const svint16_t s03 = svadd_s16_x(pg, svld1ub_s16(pg, r0 + x), svld1ub_s16(pg, r3 + x));
                    const svint16_t s12 = svadd_s16_x(pg, svld1ub_s16(pg, r1 + x), svld1ub_s16(pg, r2 + x));
                    const svint16_t t   = svsub_s16_x(pg, svmul_n_s16_x(pg, s12, 9), s03);
                    const svint16_t v   = svasr_n_s16_x(pg, svadd_n_s16_x(pg, t, 8), 4);
                    const svint16_t cl  = svmin_n_s16_x(pg, svmax_n_s16_x(pg, v, 0), imax);
                    svst1b_u16(pg, d + x, svreinterpret_u16_s16(cl));
                }
            }
        }
        break;
    case MCD_PEL_WIENER_H:
        for (uint32_t y = 0; y < th; ++y) {
            const uint8_t* s = src + (size_t)y * sstride;
            uint8_t*       d = dst + (size_t)y * dstride;
            if (tw <= 6u) {
                for (uint32_t x = 0; x + 1u < tw; ++x) {
                    d[x] = (uint8_t)(((uint32_t)s[x] + s[x + 1u] + 1u) >> 1);
                }
                d[tw - 1u] = s[tw - 1u];
            } else {
                d[0] = (uint8_t)(((uint32_t)s[0] + s[1] + 1u) >> 1);
                d[1] = (uint8_t)(((uint32_t)s[1] + s[2] + 1u) >> 1);
                for (uint32_t x = 2u; x < tw - 4u; x += vl16) {
                    const svbool_t  pg  = svwhilelt_b16(x, tw - 4u);
                    const svint16_t s05 = svadd_s16_x(pg, svld1ub_s16(pg, s + x - 2u), svld1ub_s16(pg, s + x + 3u));
                    const svint16_t s14 = svadd_s16_x(pg, svld1ub_s16(pg, s + x - 1u), svld1ub_s16(pg, s + x + 2u));
                    const svint16_t s23 = svadd_s16_x(pg, svld1ub_s16(pg, s + x), svld1ub_s16(pg, s + x + 1u));
                    const svint16_t t   = svadd_s16_x(
                        pg, svadd_s16_x(pg, s05, svmul_n_s16_x(pg, s23, 20)), svmul_n_s16_x(pg, s14, -5));
                    const svint16_t v  = svasr_n_s16_x(pg, svadd_n_s16_x(pg, t, 16), 5);
                    const svint16_t cl = svmin_n_s16_x(pg, svmax_n_s16_x(pg, v, 0), imax);
                    svst1b_u16(pg, d + x, svreinterpret_u16_s16(cl));
                }
                for (uint32_t x = tw - 4u; x + 1u < tw; ++x) {
                    d[x] = (uint8_t)(((uint32_t)s[x] + s[x + 1u] + 1u) >> 1);
                }
                d[tw - 1u] = s[tw - 1u];
            }
        }
        break;
    case MCD_PEL_WIENER_V:
    default:
        for (uint32_t y = 0; y < th; ++y) {
            uint8_t* d = dst + (size_t)y * dstride;
            if (y + 1u == th) {
                memcpy(d, src + (size_t)y * sstride, tw);
            } else if (y < 2u || y + 4u >= th) {
                const uint8_t* s0 = src + (size_t)y * sstride;
                const uint8_t* s1 = src + (size_t)(y + 1u) * sstride;
                for (uint32_t x = 0; x < tw; x += vl8) {
                    const svbool_t pg = svwhilelt_b8(x, tw);
                    svst1_u8(pg, d + x, sve_rhadd_u8(pg, svld1_u8(pg, s0 + x), svld1_u8(pg, s1 + x)));
                }
            } else {
                const uint8_t* r0 = src + (size_t)(y - 2u) * sstride;
                const uint8_t* r1 = src + (size_t)(y - 1u) * sstride;
                const uint8_t* r2 = src + (size_t)y * sstride;
                const uint8_t* r3 = src + (size_t)(y + 1u) * sstride;
                const uint8_t* r4 = src + (size_t)(y + 2u) * sstride;
                const uint8_t* r5 = src + (size_t)(y + 3u) * sstride;
                for (uint32_t x = 0; x < tw; x += vl16) {
                    const svbool_t  pg  = svwhilelt_b16(x, tw);
                    const svint16_t s05 = svadd_s16_x(pg, svld1ub_s16(pg, r0 + x), svld1ub_s16(pg, r5 + x));
                    const svint16_t s14 = svadd_s16_x(pg, svld1ub_s16(pg, r1 + x), svld1ub_s16(pg, r4 + x));
                    const svint16_t s23 = svadd_s16_x(pg, svld1ub_s16(pg, r2 + x), svld1ub_s16(pg, r3 + x));
                    const svint16_t t   = svadd_s16_x(
                        pg, svadd_s16_x(pg, s05, svmul_n_s16_x(pg, s23, 20)), svmul_n_s16_x(pg, s14, -5));
                    const svint16_t v  = svasr_n_s16_x(pg, svadd_n_s16_x(pg, t, 16), 5);
                    const svint16_t cl = svmin_n_s16_x(pg, svmax_n_s16_x(pg, v, 0), imax);
                    svst1b_u16(pg, d + x, svreinterpret_u16_s16(cl));
                }
            }
        }
        break;
    }
}

void svt_mcd_simd_pel_refine_u16_sve(const uint16_t* src, uint32_t sstride, uint32_t tw, uint32_t th, uint16_t* dst,
                                     uint32_t dstride, uint32_t maxval, int32_t mode) {
    const int32_t  imax = (int32_t)maxval;
    const uint32_t vl16 = (uint32_t)svcnth();
    const uint32_t vl32 = (uint32_t)svcntw();

    switch (mode) {
    case MCD_PEL_BILIN_H:
        for (uint32_t y = 0; y < th; ++y) {
            const uint16_t* s = src + (size_t)y * sstride;
            uint16_t*       d = dst + (size_t)y * dstride;
            for (uint32_t x = 0; x + 1u < tw; x += vl16) {
                const svbool_t pg = svwhilelt_b16(x, tw - 1u);
                svst1_u16(pg, d + x, sve_rhadd_u16(pg, svld1_u16(pg, s + x), svld1_u16(pg, s + x + 1u)));
            }
            d[tw - 1u] = s[tw - 1u];
        }
        break;
    case MCD_PEL_BILIN_V:
        for (uint32_t y = 0; y + 1u < th; ++y) {
            const uint16_t* s0 = src + (size_t)y * sstride;
            const uint16_t* s1 = src + (size_t)(y + 1u) * sstride;
            uint16_t*       d  = dst + (size_t)y * dstride;
            for (uint32_t x = 0; x < tw; x += vl16) {
                const svbool_t pg = svwhilelt_b16(x, tw);
                svst1_u16(pg, d + x, sve_rhadd_u16(pg, svld1_u16(pg, s0 + x), svld1_u16(pg, s1 + x)));
            }
        }
        memcpy(dst + (size_t)(th - 1u) * dstride, src + (size_t)(th - 1u) * sstride, tw * sizeof(uint16_t));
        break;
    case MCD_PEL_BILIN_D:
        for (uint32_t y = 0; y + 1u < th; ++y) {
            const uint16_t* s0 = src + (size_t)y * sstride;
            const uint16_t* s1 = src + (size_t)(y + 1u) * sstride;
            uint16_t*       d  = dst + (size_t)y * dstride;
            for (uint32_t x = 0; x + 1u < tw; x += vl32) {
                const svbool_t   pg = svwhilelt_b32(x, tw - 1u);
                const svuint32_t a  = svadd_u32_x(pg, svld1uh_u32(pg, s0 + x), svld1uh_u32(pg, s0 + x + 1u));
                const svuint32_t b  = svadd_u32_x(pg, svld1uh_u32(pg, s1 + x), svld1uh_u32(pg, s1 + x + 1u));
                svst1h_u32(pg, d + x, svlsr_n_u32_x(pg, svadd_n_u32_x(pg, svadd_u32_x(pg, a, b), 2u), 2));
            }
            d[tw - 1u] = (uint16_t)(((uint32_t)s0[tw - 1u] + s1[tw - 1u] + 1u) >> 1);
        }
        {
            const uint16_t* s0 = src + (size_t)(th - 1u) * sstride;
            uint16_t*       d  = dst + (size_t)(th - 1u) * dstride;
            for (uint32_t x = 0; x + 1u < tw; x += vl16) {
                const svbool_t pg = svwhilelt_b16(x, tw - 1u);
                svst1_u16(pg, d + x, sve_rhadd_u16(pg, svld1_u16(pg, s0 + x), svld1_u16(pg, s0 + x + 1u)));
            }
            d[tw - 1u] = s0[tw - 1u];
        }
        break;
    case MCD_PEL_BICUB_H:
        for (uint32_t y = 0; y < th; ++y) {
            const uint16_t* s = src + (size_t)y * sstride;
            uint16_t*       d = dst + (size_t)y * dstride;
            if (tw <= 4u) {
                for (uint32_t x = 0; x + 1u < tw; ++x) {
                    d[x] = (uint16_t)(((uint32_t)s[x] + s[x + 1u] + 1u) >> 1);
                }
                d[tw - 1u] = s[tw - 1u];
            } else {
                d[0] = (uint16_t)(((uint32_t)s[0] + s[1] + 1u) >> 1);
                for (uint32_t x = 1u; x < tw - 3u; x += vl32) {
                    const svbool_t  pg  = svwhilelt_b32(x, tw - 3u);
                    const svint32_t s03 = svadd_s32_x(pg, svld1uh_s32(pg, s + x - 1u), svld1uh_s32(pg, s + x + 2u));
                    const svint32_t s12 = svadd_s32_x(pg, svld1uh_s32(pg, s + x), svld1uh_s32(pg, s + x + 1u));
                    const svint32_t t   = svsub_s32_x(pg, svmul_n_s32_x(pg, s12, 9), s03);
                    const svint32_t v   = svasr_n_s32_x(pg, svadd_n_s32_x(pg, t, 8), 4);
                    const svint32_t cl  = svmin_n_s32_x(pg, svmax_n_s32_x(pg, v, 0), imax);
                    svst1h_u32(pg, d + x, svreinterpret_u32_s32(cl));
                }
                for (uint32_t x = tw - 3u; x + 1u < tw; ++x) {
                    d[x] = (uint16_t)(((uint32_t)s[x] + s[x + 1u] + 1u) >> 1);
                }
                d[tw - 1u] = s[tw - 1u];
            }
        }
        break;
    case MCD_PEL_BICUB_V:
        for (uint32_t y = 0; y < th; ++y) {
            uint16_t* d = dst + (size_t)y * dstride;
            if (y + 1u == th) {
                memcpy(d, src + (size_t)y * sstride, tw * sizeof(uint16_t));
            } else if (y < 1u || y + 3u >= th) {
                const uint16_t* s0 = src + (size_t)y * sstride;
                const uint16_t* s1 = src + (size_t)(y + 1u) * sstride;
                for (uint32_t x = 0; x < tw; x += vl16) {
                    const svbool_t pg = svwhilelt_b16(x, tw);
                    svst1_u16(pg, d + x, sve_rhadd_u16(pg, svld1_u16(pg, s0 + x), svld1_u16(pg, s1 + x)));
                }
            } else {
                const uint16_t* r0 = src + (size_t)(y - 1u) * sstride;
                const uint16_t* r1 = src + (size_t)y * sstride;
                const uint16_t* r2 = src + (size_t)(y + 1u) * sstride;
                const uint16_t* r3 = src + (size_t)(y + 2u) * sstride;
                for (uint32_t x = 0; x < tw; x += vl32) {
                    const svbool_t  pg  = svwhilelt_b32(x, tw);
                    const svint32_t s03 = svadd_s32_x(pg, svld1uh_s32(pg, r0 + x), svld1uh_s32(pg, r3 + x));
                    const svint32_t s12 = svadd_s32_x(pg, svld1uh_s32(pg, r1 + x), svld1uh_s32(pg, r2 + x));
                    const svint32_t t   = svsub_s32_x(pg, svmul_n_s32_x(pg, s12, 9), s03);
                    const svint32_t v   = svasr_n_s32_x(pg, svadd_n_s32_x(pg, t, 8), 4);
                    const svint32_t cl  = svmin_n_s32_x(pg, svmax_n_s32_x(pg, v, 0), imax);
                    svst1h_u32(pg, d + x, svreinterpret_u32_s32(cl));
                }
            }
        }
        break;
    case MCD_PEL_WIENER_H:
        for (uint32_t y = 0; y < th; ++y) {
            const uint16_t* s = src + (size_t)y * sstride;
            uint16_t*       d = dst + (size_t)y * dstride;
            if (tw <= 6u) {
                for (uint32_t x = 0; x + 1u < tw; ++x) {
                    d[x] = (uint16_t)(((uint32_t)s[x] + s[x + 1u] + 1u) >> 1);
                }
                d[tw - 1u] = s[tw - 1u];
            } else {
                d[0] = (uint16_t)(((uint32_t)s[0] + s[1] + 1u) >> 1);
                d[1] = (uint16_t)(((uint32_t)s[1] + s[2] + 1u) >> 1);
                for (uint32_t x = 2u; x < tw - 4u; x += vl32) {
                    const svbool_t  pg  = svwhilelt_b32(x, tw - 4u);
                    const svint32_t s05 = svadd_s32_x(pg, svld1uh_s32(pg, s + x - 2u), svld1uh_s32(pg, s + x + 3u));
                    const svint32_t s14 = svadd_s32_x(pg, svld1uh_s32(pg, s + x - 1u), svld1uh_s32(pg, s + x + 2u));
                    const svint32_t s23 = svadd_s32_x(pg, svld1uh_s32(pg, s + x), svld1uh_s32(pg, s + x + 1u));
                    const svint32_t t   = svadd_s32_x(
                        pg, svadd_s32_x(pg, s05, svmul_n_s32_x(pg, s23, 20)), svmul_n_s32_x(pg, s14, -5));
                    const svint32_t v  = svasr_n_s32_x(pg, svadd_n_s32_x(pg, t, 16), 5);
                    const svint32_t cl = svmin_n_s32_x(pg, svmax_n_s32_x(pg, v, 0), imax);
                    svst1h_u32(pg, d + x, svreinterpret_u32_s32(cl));
                }
                for (uint32_t x = tw - 4u; x + 1u < tw; ++x) {
                    d[x] = (uint16_t)(((uint32_t)s[x] + s[x + 1u] + 1u) >> 1);
                }
                d[tw - 1u] = s[tw - 1u];
            }
        }
        break;
    case MCD_PEL_WIENER_V:
    default:
        for (uint32_t y = 0; y < th; ++y) {
            uint16_t* d = dst + (size_t)y * dstride;
            if (y + 1u == th) {
                memcpy(d, src + (size_t)y * sstride, tw * sizeof(uint16_t));
            } else if (y < 2u || y + 4u >= th) {
                const uint16_t* s0 = src + (size_t)y * sstride;
                const uint16_t* s1 = src + (size_t)(y + 1u) * sstride;
                for (uint32_t x = 0; x < tw; x += vl16) {
                    const svbool_t pg = svwhilelt_b16(x, tw);
                    svst1_u16(pg, d + x, sve_rhadd_u16(pg, svld1_u16(pg, s0 + x), svld1_u16(pg, s1 + x)));
                }
            } else {
                const uint16_t* r0 = src + (size_t)(y - 2u) * sstride;
                const uint16_t* r1 = src + (size_t)(y - 1u) * sstride;
                const uint16_t* r2 = src + (size_t)y * sstride;
                const uint16_t* r3 = src + (size_t)(y + 1u) * sstride;
                const uint16_t* r4 = src + (size_t)(y + 2u) * sstride;
                const uint16_t* r5 = src + (size_t)(y + 3u) * sstride;
                for (uint32_t x = 0; x < tw; x += vl32) {
                    const svbool_t  pg  = svwhilelt_b32(x, tw);
                    const svint32_t s05 = svadd_s32_x(pg, svld1uh_s32(pg, r0 + x), svld1uh_s32(pg, r5 + x));
                    const svint32_t s14 = svadd_s32_x(pg, svld1uh_s32(pg, r1 + x), svld1uh_s32(pg, r4 + x));
                    const svint32_t s23 = svadd_s32_x(pg, svld1uh_s32(pg, r2 + x), svld1uh_s32(pg, r3 + x));
                    const svint32_t t   = svadd_s32_x(
                        pg, svadd_s32_x(pg, s05, svmul_n_s32_x(pg, s23, 20)), svmul_n_s32_x(pg, s14, -5));
                    const svint32_t v  = svasr_n_s32_x(pg, svadd_n_s32_x(pg, t, 16), 5);
                    const svint32_t cl = svmin_n_s32_x(pg, svmax_n_s32_x(pg, v, 0), imax);
                    svst1h_u32(pg, d + x, svreinterpret_u32_s32(cl));
                }
            }
        }
        break;
    }
}

void svt_mcd_simd_pel_quarters_u8_sve(uint8_t* const p[16], uint32_t stride, uint32_t tw, uint32_t th) {
    const uint32_t last = tw - 1u;
    const uint32_t vl8  = (uint32_t)svcntb();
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

        for (uint32_t x = 0; x < tw; x += vl8) {
            const svbool_t  pg  = svwhilelt_b8(x, tw);
            const svuint8_t v0  = svld1_u8(pg, p0 + x);
            const svuint8_t v2  = svld1_u8(pg, p2 + x);
            const svuint8_t v8  = svld1_u8(pg, p8 + x);
            const svuint8_t v10 = svld1_u8(pg, p10 + x);
            const svuint8_t vd4 = sve_rhadd_u8(pg, v0, v8);
            const svuint8_t vd6 = sve_rhadd_u8(pg, v2, v10);
            svst1_u8(pg, d1 + x, sve_rhadd_u8(pg, v0, v2));
            svst1_u8(pg, d9 + x, sve_rhadd_u8(pg, v8, v10));
            svst1_u8(pg, d4 + x, vd4);
            svst1_u8(pg, d6 + x, vd6);
            svst1_u8(pg, d5 + x, sve_rhadd_u8(pg, vd4, vd6));
        }

        for (uint32_t x = 0; x < last; x += vl8) {
            const svbool_t pg = svwhilelt_b8(x, last);
            svst1_u8(pg, d3 + x, sve_rhadd_u8(pg, svld1_u8(pg, p0 + x + 1u), svld1_u8(pg, p2 + x)));
            svst1_u8(pg, d11 + x, sve_rhadd_u8(pg, svld1_u8(pg, p8 + x + 1u), svld1_u8(pg, p10 + x)));
            svst1_u8(pg, d7 + x, sve_rhadd_u8(pg, svld1_u8(pg, d4 + x + 1u), svld1_u8(pg, d6 + x)));
        }
        d3[last]  = (uint8_t)(((uint32_t)p0[last] + p2[last] + 1u) >> 1);
        d11[last] = (uint8_t)(((uint32_t)p8[last] + p10[last] + 1u) >> 1);
        d7[last]  = (uint8_t)(((uint32_t)d4[last] + d6[last] + 1u) >> 1);

        const uint8_t* p0n = (y + 1u < th) ? p0 + stride : p0;
        const uint8_t* p2n = (y + 1u < th) ? p2 + stride : p2;
        for (uint32_t x = 0; x < tw; x += vl8) {
            const svbool_t  pg   = svwhilelt_b8(x, tw);
            const svuint8_t vd12 = sve_rhadd_u8(pg, svld1_u8(pg, p0n + x), svld1_u8(pg, p8 + x));
            const svuint8_t vd14 = sve_rhadd_u8(pg, svld1_u8(pg, p2n + x), svld1_u8(pg, p10 + x));
            svst1_u8(pg, d12 + x, vd12);
            svst1_u8(pg, d14 + x, vd14);
            svst1_u8(pg, d13 + x, sve_rhadd_u8(pg, vd12, vd14));
        }

        for (uint32_t x = 0; x < last; x += vl8) {
            const svbool_t pg = svwhilelt_b8(x, last);
            svst1_u8(pg, d15 + x, sve_rhadd_u8(pg, svld1_u8(pg, d12 + x + 1u), svld1_u8(pg, d14 + x)));
        }
        d15[last] = (uint8_t)(((uint32_t)d12[last] + d14[last] + 1u) >> 1);
    }
}

void svt_mcd_simd_pel_quarters_u16_sve(uint16_t* const p[16], uint32_t stride, uint32_t tw, uint32_t th) {
    const uint32_t last = tw - 1u;
    const uint32_t vl16 = (uint32_t)svcnth();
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

        for (uint32_t x = 0; x < tw; x += vl16) {
            const svbool_t   pg  = svwhilelt_b16(x, tw);
            const svuint16_t v0  = svld1_u16(pg, p0 + x);
            const svuint16_t v2  = svld1_u16(pg, p2 + x);
            const svuint16_t v8  = svld1_u16(pg, p8 + x);
            const svuint16_t v10 = svld1_u16(pg, p10 + x);
            const svuint16_t vd4 = sve_rhadd_u16(pg, v0, v8);
            const svuint16_t vd6 = sve_rhadd_u16(pg, v2, v10);
            svst1_u16(pg, d1 + x, sve_rhadd_u16(pg, v0, v2));
            svst1_u16(pg, d9 + x, sve_rhadd_u16(pg, v8, v10));
            svst1_u16(pg, d4 + x, vd4);
            svst1_u16(pg, d6 + x, vd6);
            svst1_u16(pg, d5 + x, sve_rhadd_u16(pg, vd4, vd6));
        }

        for (uint32_t x = 0; x < last; x += vl16) {
            const svbool_t pg = svwhilelt_b16(x, last);
            svst1_u16(pg, d3 + x, sve_rhadd_u16(pg, svld1_u16(pg, p0 + x + 1u), svld1_u16(pg, p2 + x)));
            svst1_u16(pg, d11 + x, sve_rhadd_u16(pg, svld1_u16(pg, p8 + x + 1u), svld1_u16(pg, p10 + x)));
            svst1_u16(pg, d7 + x, sve_rhadd_u16(pg, svld1_u16(pg, d4 + x + 1u), svld1_u16(pg, d6 + x)));
        }
        d3[last]  = (uint16_t)(((uint32_t)p0[last] + p2[last] + 1u) >> 1);
        d11[last] = (uint16_t)(((uint32_t)p8[last] + p10[last] + 1u) >> 1);
        d7[last]  = (uint16_t)(((uint32_t)d4[last] + d6[last] + 1u) >> 1);

        const uint16_t* p0n = (y + 1u < th) ? p0 + stride : p0;
        const uint16_t* p2n = (y + 1u < th) ? p2 + stride : p2;
        for (uint32_t x = 0; x < tw; x += vl16) {
            const svbool_t   pg   = svwhilelt_b16(x, tw);
            const svuint16_t vd12 = sve_rhadd_u16(pg, svld1_u16(pg, p0n + x), svld1_u16(pg, p8 + x));
            const svuint16_t vd14 = sve_rhadd_u16(pg, svld1_u16(pg, p2n + x), svld1_u16(pg, p10 + x));
            svst1_u16(pg, d12 + x, vd12);
            svst1_u16(pg, d14 + x, vd14);
            svst1_u16(pg, d13 + x, sve_rhadd_u16(pg, vd12, vd14));
        }

        for (uint32_t x = 0; x < last; x += vl16) {
            const svbool_t pg = svwhilelt_b16(x, last);
            svst1_u16(pg, d15 + x, sve_rhadd_u16(pg, svld1_u16(pg, d12 + x + 1u), svld1_u16(pg, d14 + x)));
        }
        d15[last] = (uint16_t)(((uint32_t)d12[last] + d14[last] + 1u) >> 1);
    }
}

void svt_mcd_simd_halfpel_h_u8_sve(const uint8_t* src, uint32_t sstride, uint32_t w, uint32_t h, uint32_t pad,
                                   uint8_t* dst, uint32_t dstride, uint32_t maxval) {
    svt_mcd_simd_pel_refine_u8_sve(src, sstride, w + 2u * pad, h + 2u * pad, dst, dstride, maxval, MCD_PEL_WIENER_H);
}

void svt_mcd_simd_halfpel_v_u8_sve(const uint8_t* src, uint32_t sstride, uint32_t w, uint32_t h, uint32_t pad,
                                   uint8_t* dst, uint32_t dstride, uint32_t maxval) {
    svt_mcd_simd_pel_refine_u8_sve(src, sstride, w + 2u * pad, h + 2u * pad, dst, dstride, maxval, MCD_PEL_WIENER_V);
}

void svt_mcd_simd_halfpel_h_u16_sve(const uint16_t* src, uint32_t sstride, uint32_t w, uint32_t h, uint32_t pad,
                                    uint16_t* dst, uint32_t dstride, uint32_t maxval) {
    svt_mcd_simd_pel_refine_u16_sve(src, sstride, w + 2u * pad, h + 2u * pad, dst, dstride, maxval, MCD_PEL_WIENER_H);
}

void svt_mcd_simd_halfpel_v_u16_sve(const uint16_t* src, uint32_t sstride, uint32_t w, uint32_t h, uint32_t pad,
                                    uint16_t* dst, uint32_t dstride, uint32_t maxval) {
    svt_mcd_simd_pel_refine_u16_sve(src, sstride, w + 2u * pad, h + 2u * pad, dst, dstride, maxval, MCD_PEL_WIENER_V);
}

#endif /* HAVE_SVE */
