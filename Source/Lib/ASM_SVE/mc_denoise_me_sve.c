/*
 * Copyright (c) 2006, A.G.Balakhnin aka Fizick (MVTools)
 * Copyright (c) 2024-2026, Fredrik Mellbin (MVUtensils)
 * Copyright (c) 2026, Uranite
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */
// bit-identical to scalar C in mc_denoise_me.c, incl MVUtensils/x264 >>1 SATD normalization

#include <arm_sve.h>
#include <stddef.h>
#include <stdint.h>

#include "mc_denoise.h"
#include "mc_denoise_simd.h"
#include "common_dsp_rtcd.h"

#if HAVE_SVE
uint64_t svt_mcd_simd_sad_u8u8_sve(const uint8_t* a, int32_t sa, const uint8_t* b, int32_t sb, uint32_t w, uint32_t h,
                                   uint64_t bound) {
    const svuint8_t ones  = svdup_n_u8(1);
    svuint32_t      acc32 = svdup_n_u32(0);
    uint64_t        total = 0;

    for (uint32_t y = 0; y < h; ++y) {
        uint32_t x  = 0;
        svbool_t pg = svwhilelt_b8(x, w);
        do {
            const svuint8_t va   = svld1_u8(pg, a + x);
            const svuint8_t vb   = svld1_u8(pg, b + x);
            const svuint8_t diff = svabd_u8_z(pg, va, vb);
            acc32                = svdot_u32(acc32, diff, ones);
            x += (uint32_t)svcntb();
            pg = svwhilelt_b8(x, w);
        } while (svptest_any(svptrue_b8(), pg));

        if (bound && y + 1u < h) {
            const uint64_t so_far = total + svaddv_u32(svptrue_b32(), acc32);
            if (so_far >= bound) {
                return so_far;
            }
        }
        if ((y & 1023u) == 1023u) {
            total += svaddv_u32(svptrue_b32(), acc32);
            acc32 = svdup_n_u32(0);
        }
        a += sa;
        b += sb;
    }
    return total + svaddv_u32(svptrue_b32(), acc32);
}

uint64_t svt_mcd_simd_sad_u16u16_sve(const uint16_t* a, int32_t sa, const uint16_t* b, int32_t sb, uint32_t w,
                                     uint32_t h, uint64_t bound) {
    if ((uint64_t)w * h <= 32768ull) {
        const uint32_t vl32 = (uint32_t)svcntw();
        if (w <= vl32) {
            const svbool_t pg    = svwhilelt_b32(0u, w);
            svuint32_t     acc32 = svdup_n_u32(0);
            for (uint32_t y = 0; y < h; ++y) {
                const svuint32_t va = svld1uh_u32(pg, a);
                const svuint32_t vb = svld1uh_u32(pg, b);
                acc32               = svadd_u32_m(pg, acc32, svabd_u32_x(pg, va, vb));
                if (bound && (y & 3u) == 3u && y + 1u < h) {
                    const uint64_t so_far = svaddv_u32(pg, acc32);
                    if (so_far >= bound) {
                        return so_far;
                    }
                }
                a += sa;
                b += sb;
            }
            return svaddv_u32(pg, acc32);
        }

        const svbool_t pgall = svptrue_b32();
        svuint32_t     acc32 = svdup_n_u32(0);
        for (uint32_t y = 0; y < h; ++y) {
            uint32_t x  = 0;
            svbool_t pg = svwhilelt_b32(x, w);
            do {
                const svuint32_t va = svld1uh_u32(pg, a + x);
                const svuint32_t vb = svld1uh_u32(pg, b + x);
                acc32               = svadd_u32_m(pg, acc32, svabd_u32_x(pg, va, vb));
                x += vl32;
                pg = svwhilelt_b32(x, w);
            } while (svptest_any(pgall, pg));

            if (bound && (y & 3u) == 3u && y + 1u < h) {
                const uint64_t so_far = svaddv_u32(pgall, acc32);
                if (so_far >= bound) {
                    return so_far;
                }
            }
            a += sa;
            b += sb;
        }
        return svaddv_u32(pgall, acc32);
    }

    uint64_t total = 0;

    for (uint32_t y = 0; y < h; ++y) {
        svuint32_t acc32 = svdup_n_u32(0);
        uint32_t   x     = 0;
        svbool_t   pg    = svwhilelt_b32(x, w);
        do {
            const svuint32_t va = svld1uh_u32(pg, a + x);
            const svuint32_t vb = svld1uh_u32(pg, b + x);
            acc32               = svadd_u32_m(pg, acc32, svabd_u32_x(pg, va, vb));
            x += (uint32_t)svcntw();
            pg = svwhilelt_b32(x, w);
        } while (svptest_any(svptrue_b32(), pg));

        total += svaddv_u32(svptrue_b32(), acc32);
        if (bound && y + 1u < h && total >= bound) {
            return total;
        }
        a += sa;
        b += sb;
    }
    return total;
}

uint64_t svt_mcd_simd_sad_u8u16_sve(const uint8_t* a, int32_t sa, const uint16_t* b, int32_t sb, uint32_t w, uint32_t h,
                                    uint64_t bound) {
    svuint32_t acc32 = svdup_n_u32(0);
    uint64_t   total = 0;

    for (uint32_t y = 0; y < h; ++y) {
        uint32_t x  = 0;
        svbool_t pg = svwhilelt_b32(x, w);
        do {
            const svuint32_t va = svld1ub_u32(pg, a + x);
            const svuint32_t vb = svld1uh_u32(pg, b + x);
            acc32               = svadd_u32_m(pg, acc32, svabd_u32_x(pg, va, vb));
            x += (uint32_t)svcntw();
            pg = svwhilelt_b32(x, w);
        } while (svptest_any(svptrue_b32(), pg));

        if (bound && y + 1u < h) {
            const uint64_t so_far = total + svaddv_u32(svptrue_b32(), acc32);
            if (so_far >= bound) {
                return so_far;
            }
        }
        if ((y & 63u) == 63u) {
            total += svaddv_u32(svptrue_b32(), acc32);
            acc32 = svdup_n_u32(0);
        }
        a += sa;
        b += sb;
    }
    return total + svaddv_u32(svptrue_b32(), acc32);
}

uint64_t svt_mcd_simd_sad_u16u8_sve(const uint16_t* a, int32_t sa, const uint8_t* b, int32_t sb, uint32_t w, uint32_t h,
                                    uint64_t bound) {
    return svt_mcd_simd_sad_u8u16_sve(b, sb, a, sa, w, h, bound);
}

static inline void hadamard4_s16_sve(svbool_t pg, svint16_t x0, svint16_t x1, svint16_t x2, svint16_t x3, svint16_t* y0,
                                     svint16_t* y1, svint16_t* y2, svint16_t* y3) {
    const svint16_t a0 = svadd_s16_x(pg, x0, x1);
    const svint16_t a1 = svsub_s16_x(pg, x0, x1);
    const svint16_t a2 = svadd_s16_x(pg, x2, x3);
    const svint16_t a3 = svsub_s16_x(pg, x2, x3);
    *y0                = svadd_s16_x(pg, a0, a2);
    *y1                = svadd_s16_x(pg, a1, a3);
    *y2                = svsub_s16_x(pg, a0, a2);
    *y3                = svsub_s16_x(pg, a1, a3);
}

static inline void hadamard4_s32_sve(svbool_t pg, svint32_t x0, svint32_t x1, svint32_t x2, svint32_t x3, svint32_t* y0,
                                     svint32_t* y1, svint32_t* y2, svint32_t* y3) {
    const svint32_t a0 = svadd_s32_x(pg, x0, x1);
    const svint32_t a1 = svsub_s32_x(pg, x0, x1);
    const svint32_t a2 = svadd_s32_x(pg, x2, x3);
    const svint32_t a3 = svsub_s32_x(pg, x2, x3);
    *y0                = svadd_s32_x(pg, a0, a2);
    *y1                = svadd_s32_x(pg, a1, a3);
    *y2                = svsub_s32_x(pg, a0, a2);
    *y3                = svsub_s32_x(pg, a1, a3);
}

uint64_t svt_mcd_simd_satd_u8u8_sve(const uint8_t* a, int32_t sa, const uint8_t* b, int32_t sb, uint32_t w, uint32_t h,
                                    uint64_t bound) {
    const uint32_t max_blk = (uint32_t)svcntb();
    const uint32_t half_bk = (uint32_t)svcnth();
    uint64_t       total   = 0;

    for (uint32_t y = 0; y + 4u <= h; y += 4u) {
        for (uint32_t x = 0; x + 4u <= w; x += max_blk * 4u) {
            const uint32_t rem_blk = (w - x) >> 2;
            const uint32_t n_blk   = rem_blk < max_blk ? rem_blk : max_blk;
            const svbool_t pg8     = svwhilelt_b8(0u, n_blk);
            const svbool_t pg16_lo = svwhilelt_b16(0u, n_blk);
            const svbool_t pg16_hi = svwhilelt_b16(half_bk, n_blk);

            const svuint8x4_t va0 = svld4_u8(pg8, a + (ptrdiff_t)(y + 0u) * sa + x);
            const svuint8x4_t vb0 = svld4_u8(pg8, b + (ptrdiff_t)(y + 0u) * sb + x);
            const svuint8x4_t va1 = svld4_u8(pg8, a + (ptrdiff_t)(y + 1u) * sa + x);
            const svuint8x4_t vb1 = svld4_u8(pg8, b + (ptrdiff_t)(y + 1u) * sb + x);
            const svuint8x4_t va2 = svld4_u8(pg8, a + (ptrdiff_t)(y + 2u) * sa + x);
            const svuint8x4_t vb2 = svld4_u8(pg8, b + (ptrdiff_t)(y + 2u) * sb + x);
            const svuint8x4_t va3 = svld4_u8(pg8, a + (ptrdiff_t)(y + 3u) * sa + x);
            const svuint8x4_t vb3 = svld4_u8(pg8, b + (ptrdiff_t)(y + 3u) * sb + x);

#define SVE_SATD_U8_HALF(PG16, UNPK)                                                                               \
    do {                                                                                                           \
        svint16_t t00, t01, t02, t03, t10, t11, t12, t13, t20, t21, t22, t23, t30, t31, t32, t33;                  \
        hadamard4_s16_sve((PG16),                                                                                  \
                          svsub_s16_x((PG16), svreinterpret_s16_u16(UNPK(svget4_u8(va0, 0))),                      \
                                      svreinterpret_s16_u16(UNPK(svget4_u8(vb0, 0)))),                             \
                          svsub_s16_x((PG16), svreinterpret_s16_u16(UNPK(svget4_u8(va0, 1))),                      \
                                      svreinterpret_s16_u16(UNPK(svget4_u8(vb0, 1)))),                             \
                          svsub_s16_x((PG16), svreinterpret_s16_u16(UNPK(svget4_u8(va0, 2))),                      \
                                      svreinterpret_s16_u16(UNPK(svget4_u8(vb0, 2)))),                             \
                          svsub_s16_x((PG16), svreinterpret_s16_u16(UNPK(svget4_u8(va0, 3))),                      \
                                      svreinterpret_s16_u16(UNPK(svget4_u8(vb0, 3)))),                             \
                          &t00, &t01, &t02, &t03);                                                                 \
        hadamard4_s16_sve((PG16),                                                                                  \
                          svsub_s16_x((PG16), svreinterpret_s16_u16(UNPK(svget4_u8(va1, 0))),                      \
                                      svreinterpret_s16_u16(UNPK(svget4_u8(vb1, 0)))),                             \
                          svsub_s16_x((PG16), svreinterpret_s16_u16(UNPK(svget4_u8(va1, 1))),                      \
                                      svreinterpret_s16_u16(UNPK(svget4_u8(vb1, 1)))),                             \
                          svsub_s16_x((PG16), svreinterpret_s16_u16(UNPK(svget4_u8(va1, 2))),                      \
                                      svreinterpret_s16_u16(UNPK(svget4_u8(vb1, 2)))),                             \
                          svsub_s16_x((PG16), svreinterpret_s16_u16(UNPK(svget4_u8(va1, 3))),                      \
                                      svreinterpret_s16_u16(UNPK(svget4_u8(vb1, 3)))),                             \
                          &t10, &t11, &t12, &t13);                                                                 \
        hadamard4_s16_sve((PG16),                                                                                  \
                          svsub_s16_x((PG16), svreinterpret_s16_u16(UNPK(svget4_u8(va2, 0))),                      \
                                      svreinterpret_s16_u16(UNPK(svget4_u8(vb2, 0)))),                             \
                          svsub_s16_x((PG16), svreinterpret_s16_u16(UNPK(svget4_u8(va2, 1))),                      \
                                      svreinterpret_s16_u16(UNPK(svget4_u8(vb2, 1)))),                             \
                          svsub_s16_x((PG16), svreinterpret_s16_u16(UNPK(svget4_u8(va2, 2))),                      \
                                      svreinterpret_s16_u16(UNPK(svget4_u8(vb2, 2)))),                             \
                          svsub_s16_x((PG16), svreinterpret_s16_u16(UNPK(svget4_u8(va2, 3))),                      \
                                      svreinterpret_s16_u16(UNPK(svget4_u8(vb2, 3)))),                             \
                          &t20, &t21, &t22, &t23);                                                                 \
        hadamard4_s16_sve((PG16),                                                                                  \
                          svsub_s16_x((PG16), svreinterpret_s16_u16(UNPK(svget4_u8(va3, 0))),                      \
                                      svreinterpret_s16_u16(UNPK(svget4_u8(vb3, 0)))),                             \
                          svsub_s16_x((PG16), svreinterpret_s16_u16(UNPK(svget4_u8(va3, 1))),                      \
                                      svreinterpret_s16_u16(UNPK(svget4_u8(vb3, 1)))),                             \
                          svsub_s16_x((PG16), svreinterpret_s16_u16(UNPK(svget4_u8(va3, 2))),                      \
                                      svreinterpret_s16_u16(UNPK(svget4_u8(vb3, 2)))),                             \
                          svsub_s16_x((PG16), svreinterpret_s16_u16(UNPK(svget4_u8(va3, 3))),                      \
                                      svreinterpret_s16_u16(UNPK(svget4_u8(vb3, 3)))),                             \
                          &t30, &t31, &t32, &t33);                                                                 \
        svuint16_t blk_sum = svdup_n_u16(0);                                                                       \
        SVE_SATD_U8_COL(PG16, t00, t10, t20, t30);                                                                 \
        SVE_SATD_U8_COL(PG16, t01, t11, t21, t31);                                                                 \
        SVE_SATD_U8_COL(PG16, t02, t12, t22, t32);                                                                 \
        SVE_SATD_U8_COL(PG16, t03, t13, t23, t33);                                                                 \
        total += svaddv_u16((PG16), svlsr_n_u16_x((PG16), blk_sum, 1));                                            \
    } while (0)
#define SVE_SATD_U8_COL(PG16, c0, c1, c2, c3)                                                                      \
    do {                                                                                                           \
        svint16_t s0, s1, s2, s3;                                                                                  \
        hadamard4_s16_sve((PG16), (c0), (c1), (c2), (c3), &s0, &s1, &s2, &s3);                                     \
        const svuint16_t a01 = svadd_u16_x(                                                                        \
            (PG16), svreinterpret_u16_s16(svabs_s16_x((PG16), s0)), svreinterpret_u16_s16(svabs_s16_x((PG16), s1))); \
        const svuint16_t a23 = svadd_u16_x(                                                                        \
            (PG16), svreinterpret_u16_s16(svabs_s16_x((PG16), s2)), svreinterpret_u16_s16(svabs_s16_x((PG16), s3))); \
        blk_sum = svadd_u16_x((PG16), blk_sum, svadd_u16_x((PG16), a01, a23));                                     \
    } while (0)
            SVE_SATD_U8_HALF(pg16_lo, svunpklo_u16);
            if (n_blk > half_bk) {
                SVE_SATD_U8_HALF(pg16_hi, svunpkhi_u16);
            }
#undef SVE_SATD_U8_COL
#undef SVE_SATD_U8_HALF
        }
        if (bound && y + 4u < h && total >= bound) {
            return total;
        }
    }
    return total;
}

uint64_t svt_mcd_simd_satd_u16u16_sve(const uint16_t* a, int32_t sa, const uint16_t* b, int32_t sb, uint32_t w,
                                      uint32_t h, uint64_t bound) {
    const uint32_t max_blk = (uint32_t)svcnth();
    const uint32_t half_bk = (uint32_t)svcntw();
    uint64_t       total   = 0;

    for (uint32_t y = 0; y + 4u <= h; y += 4u) {
        for (uint32_t x = 0; x + 4u <= w; x += max_blk * 4u) {
            const uint32_t rem_blk = (w - x) >> 2;
            const uint32_t n_blk   = rem_blk < max_blk ? rem_blk : max_blk;
            const svbool_t pg16    = svwhilelt_b16(0u, n_blk);
            const svbool_t pg32_lo = svwhilelt_b32(0u, n_blk);
            const svbool_t pg32_hi = svwhilelt_b32(half_bk, n_blk);

            const svuint16x4_t va0 = svld4_u16(pg16, a + (ptrdiff_t)(y + 0u) * sa + x);
            const svuint16x4_t vb0 = svld4_u16(pg16, b + (ptrdiff_t)(y + 0u) * sb + x);
            const svuint16x4_t va1 = svld4_u16(pg16, a + (ptrdiff_t)(y + 1u) * sa + x);
            const svuint16x4_t vb1 = svld4_u16(pg16, b + (ptrdiff_t)(y + 1u) * sb + x);
            const svuint16x4_t va2 = svld4_u16(pg16, a + (ptrdiff_t)(y + 2u) * sa + x);
            const svuint16x4_t vb2 = svld4_u16(pg16, b + (ptrdiff_t)(y + 2u) * sb + x);
            const svuint16x4_t va3 = svld4_u16(pg16, a + (ptrdiff_t)(y + 3u) * sa + x);
            const svuint16x4_t vb3 = svld4_u16(pg16, b + (ptrdiff_t)(y + 3u) * sb + x);

#define SVE_SATD_U16_COL(PG32, c0, c1, c2, c3)                                                                     \
    do {                                                                                                           \
        svint32_t s0, s1, s2, s3;                                                                                  \
        hadamard4_s32_sve((PG32), (c0), (c1), (c2), (c3), &s0, &s1, &s2, &s3);                                     \
        const svuint32_t a01 = svadd_u32_x(                                                                        \
            (PG32), svreinterpret_u32_s32(svabs_s32_x((PG32), s0)), svreinterpret_u32_s32(svabs_s32_x((PG32), s1))); \
        const svuint32_t a23 = svadd_u32_x(                                                                        \
            (PG32), svreinterpret_u32_s32(svabs_s32_x((PG32), s2)), svreinterpret_u32_s32(svabs_s32_x((PG32), s3))); \
        blk_sum = svadd_u32_x((PG32), blk_sum, svadd_u32_x((PG32), a01, a23));                                     \
    } while (0)
#define SVE_SATD_U16_HALF(PG32, UNPK)                                                                              \
    do {                                                                                                           \
        svint32_t t00, t01, t02, t03, t10, t11, t12, t13, t20, t21, t22, t23, t30, t31, t32, t33;                  \
        hadamard4_s32_sve((PG32),                                                                                  \
                          svsub_s32_x((PG32), svreinterpret_s32_u32(UNPK(svget4_u16(va0, 0))),                     \
                                      svreinterpret_s32_u32(UNPK(svget4_u16(vb0, 0)))),                            \
                          svsub_s32_x((PG32), svreinterpret_s32_u32(UNPK(svget4_u16(va0, 1))),                     \
                                      svreinterpret_s32_u32(UNPK(svget4_u16(vb0, 1)))),                            \
                          svsub_s32_x((PG32), svreinterpret_s32_u32(UNPK(svget4_u16(va0, 2))),                     \
                                      svreinterpret_s32_u32(UNPK(svget4_u16(vb0, 2)))),                            \
                          svsub_s32_x((PG32), svreinterpret_s32_u32(UNPK(svget4_u16(va0, 3))),                     \
                                      svreinterpret_s32_u32(UNPK(svget4_u16(vb0, 3)))),                            \
                          &t00, &t01, &t02, &t03);                                                                 \
        hadamard4_s32_sve((PG32),                                                                                  \
                          svsub_s32_x((PG32), svreinterpret_s32_u32(UNPK(svget4_u16(va1, 0))),                     \
                                      svreinterpret_s32_u32(UNPK(svget4_u16(vb1, 0)))),                            \
                          svsub_s32_x((PG32), svreinterpret_s32_u32(UNPK(svget4_u16(va1, 1))),                     \
                                      svreinterpret_s32_u32(UNPK(svget4_u16(vb1, 1)))),                            \
                          svsub_s32_x((PG32), svreinterpret_s32_u32(UNPK(svget4_u16(va1, 2))),                     \
                                      svreinterpret_s32_u32(UNPK(svget4_u16(vb1, 2)))),                            \
                          svsub_s32_x((PG32), svreinterpret_s32_u32(UNPK(svget4_u16(va1, 3))),                     \
                                      svreinterpret_s32_u32(UNPK(svget4_u16(vb1, 3)))),                            \
                          &t10, &t11, &t12, &t13);                                                                 \
        hadamard4_s32_sve((PG32),                                                                                  \
                          svsub_s32_x((PG32), svreinterpret_s32_u32(UNPK(svget4_u16(va2, 0))),                     \
                                      svreinterpret_s32_u32(UNPK(svget4_u16(vb2, 0)))),                            \
                          svsub_s32_x((PG32), svreinterpret_s32_u32(UNPK(svget4_u16(va2, 1))),                     \
                                      svreinterpret_s32_u32(UNPK(svget4_u16(vb2, 1)))),                            \
                          svsub_s32_x((PG32), svreinterpret_s32_u32(UNPK(svget4_u16(va2, 2))),                     \
                                      svreinterpret_s32_u32(UNPK(svget4_u16(vb2, 2)))),                            \
                          svsub_s32_x((PG32), svreinterpret_s32_u32(UNPK(svget4_u16(va2, 3))),                     \
                                      svreinterpret_s32_u32(UNPK(svget4_u16(vb2, 3)))),                            \
                          &t20, &t21, &t22, &t23);                                                                 \
        hadamard4_s32_sve((PG32),                                                                                  \
                          svsub_s32_x((PG32), svreinterpret_s32_u32(UNPK(svget4_u16(va3, 0))),                     \
                                      svreinterpret_s32_u32(UNPK(svget4_u16(vb3, 0)))),                            \
                          svsub_s32_x((PG32), svreinterpret_s32_u32(UNPK(svget4_u16(va3, 1))),                     \
                                      svreinterpret_s32_u32(UNPK(svget4_u16(vb3, 1)))),                            \
                          svsub_s32_x((PG32), svreinterpret_s32_u32(UNPK(svget4_u16(va3, 2))),                     \
                                      svreinterpret_s32_u32(UNPK(svget4_u16(vb3, 2)))),                            \
                          svsub_s32_x((PG32), svreinterpret_s32_u32(UNPK(svget4_u16(va3, 3))),                     \
                                      svreinterpret_s32_u32(UNPK(svget4_u16(vb3, 3)))),                            \
                          &t30, &t31, &t32, &t33);                                                                 \
        svuint32_t blk_sum = svdup_n_u32(0);                                                                       \
        SVE_SATD_U16_COL(PG32, t00, t10, t20, t30);                                                                \
        SVE_SATD_U16_COL(PG32, t01, t11, t21, t31);                                                                \
        SVE_SATD_U16_COL(PG32, t02, t12, t22, t32);                                                                \
        SVE_SATD_U16_COL(PG32, t03, t13, t23, t33);                                                                \
        total += svaddv_u32((PG32), svlsr_n_u32_x((PG32), blk_sum, 1));                                            \
    } while (0)
            SVE_SATD_U16_HALF(pg32_lo, svunpklo_u32);
            if (n_blk > half_bk) {
                SVE_SATD_U16_HALF(pg32_hi, svunpkhi_u32);
            }
#undef SVE_SATD_U16_COL
#undef SVE_SATD_U16_HALF
        }
        if (bound && y + 4u < h && total >= bound) {
            return total;
        }
    }
    return total;
}

uint64_t svt_mcd_simd_satd_u10u10_sve(const uint16_t* a, int32_t sa, const uint16_t* b, int32_t sb, uint32_t w,
                                      uint32_t h, uint64_t bound) {
    const uint32_t max_blk = (uint32_t)svcnth();
    uint64_t       total   = 0;

    for (uint32_t y = 0; y + 4u <= h; y += 4u) {
        for (uint32_t x = 0; x + 4u <= w; x += max_blk * 4u) {
            const uint32_t rem_blk = (w - x) >> 2;
            const uint32_t n_blk   = rem_blk < max_blk ? rem_blk : max_blk;
            const svbool_t pg16    = svwhilelt_b16(0u, n_blk);
            svint16_t      t00, t01, t02, t03, t10, t11, t12, t13, t20, t21, t22, t23, t30, t31, t32, t33;

#define SVE_SATD_U10_ROW(r, t0, t1, t2, t3)                                                            \
    do {                                                                                               \
        const svuint16x4_t va = svld4_u16(pg16, a + (ptrdiff_t)(y + (uint32_t)(r)) * sa + x);          \
        const svuint16x4_t vb = svld4_u16(pg16, b + (ptrdiff_t)(y + (uint32_t)(r)) * sb + x);          \
        const svint16_t    d0 = svsub_s16_x(                                                           \
            pg16, svreinterpret_s16_u16(svget4_u16(va, 0)), svreinterpret_s16_u16(svget4_u16(vb, 0))); \
        const svint16_t d1 = svsub_s16_x(                                                              \
            pg16, svreinterpret_s16_u16(svget4_u16(va, 1)), svreinterpret_s16_u16(svget4_u16(vb, 1))); \
        const svint16_t d2 = svsub_s16_x(                                                              \
            pg16, svreinterpret_s16_u16(svget4_u16(va, 2)), svreinterpret_s16_u16(svget4_u16(vb, 2))); \
        const svint16_t d3 = svsub_s16_x(                                                              \
            pg16, svreinterpret_s16_u16(svget4_u16(va, 3)), svreinterpret_s16_u16(svget4_u16(vb, 3))); \
        hadamard4_s16_sve(pg16, d0, d1, d2, d3, &(t0), &(t1), &(t2), &(t3));                           \
    } while (0)
            SVE_SATD_U10_ROW(0, t00, t01, t02, t03);
            SVE_SATD_U10_ROW(1, t10, t11, t12, t13);
            SVE_SATD_U10_ROW(2, t20, t21, t22, t23);
            SVE_SATD_U10_ROW(3, t30, t31, t32, t33);
#undef SVE_SATD_U10_ROW

            const svbool_t pg32_lo    = svwhilelt_b32(0u, n_blk);
            const svbool_t pg32_hi    = svwhilelt_b32((uint32_t)svcntw(), n_blk);
            svuint32_t     blk_sum_lo = svdup_n_u32(0);
            svuint32_t     blk_sum_hi = svdup_n_u32(0);
#define SVE_SATD_U10_COL(c0, c1, c2, c3)                                                                       \
    do {                                                                                                       \
        svint16_t s0, s1, s2, s3;                                                                              \
        hadamard4_s16_sve(pg16, (c0), (c1), (c2), (c3), &s0, &s1, &s2, &s3);                                   \
        const svuint16_t a01 = svadd_u16_x(                                                                    \
            pg16, svreinterpret_u16_s16(svabs_s16_x(pg16, s0)), svreinterpret_u16_s16(svabs_s16_x(pg16, s1))); \
        const svuint16_t a23 = svadd_u16_x(                                                                    \
            pg16, svreinterpret_u16_s16(svabs_s16_x(pg16, s2)), svreinterpret_u16_s16(svabs_s16_x(pg16, s3))); \
        const svuint16_t cs = svadd_u16_x(pg16, a01, a23);                                                     \
        blk_sum_lo          = svadd_u32_x(pg32_lo, blk_sum_lo, svunpklo_u32(cs));                              \
        blk_sum_hi          = svadd_u32_x(pg32_hi, blk_sum_hi, svunpkhi_u32(cs));                              \
    } while (0)
            SVE_SATD_U10_COL(t00, t10, t20, t30);
            SVE_SATD_U10_COL(t01, t11, t21, t31);
            SVE_SATD_U10_COL(t02, t12, t22, t32);
            SVE_SATD_U10_COL(t03, t13, t23, t33);
#undef SVE_SATD_U10_COL
            total += svaddv_u32(pg32_lo, svlsr_n_u32_x(pg32_lo, blk_sum_lo, 1));
            if (n_blk > (uint32_t)svcntw()) {
                total += svaddv_u32(pg32_hi, svlsr_n_u32_x(pg32_hi, blk_sum_hi, 1));
            }
        }
        if (bound && y + 4u < h && total >= bound) {
            return total;
        }
    }
    return total;
}
#endif // HAVE_SVE
