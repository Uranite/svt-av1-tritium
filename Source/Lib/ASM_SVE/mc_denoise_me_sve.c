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
    uint64_t        total = 0;

    for (uint32_t y = 0; y < h; ++y) {
        svuint32_t acc32 = svdup_n_u32(0);
        uint32_t   x     = 0;
        svbool_t   pg    = svwhilelt_b8(x, w);
        do {
            const svuint8_t va   = svld1_u8(pg, a + x);
            const svuint8_t vb   = svld1_u8(pg, b + x);
            const svuint8_t diff = svabd_u8_z(pg, va, vb);
            acc32                = svdot_u32(acc32, diff, ones);
            x += (uint32_t)svcntb();
            pg = svwhilelt_b8(x, w);
        } while (svptest_any(svptrue_b8(), pg));

        total += svaddv_u32(svptrue_b32(), acc32);
        if (bound && y + 1u < h && total >= bound) {
            return total;
        }
        a += sa;
        b += sb;
    }
    return total;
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
    uint64_t total = 0;

    for (uint32_t y = 0; y < h; ++y) {
        svuint32_t acc32 = svdup_n_u32(0);
        uint32_t   x     = 0;
        svbool_t   pg    = svwhilelt_b32(x, w);
        do {
            const svuint32_t va = svld1ub_u32(pg, a + x);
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
    const uint32_t max_blk = (uint32_t)svcnth();
    uint64_t       total   = 0;

    for (uint32_t y = 0; y + 4u <= h; y += 4u) {
        for (uint32_t x = 0; x + 4u <= w; x += max_blk * 4u) {
            const uint32_t rem_blk = (w - x) >> 2;
            const uint32_t n_blk   = rem_blk < max_blk ? rem_blk : max_blk;
            const svbool_t pg8     = svwhilelt_b8(0u, n_blk);
            const svbool_t pg16    = svwhilelt_b16(0u, n_blk);
            svint16_t      t00, t01, t02, t03, t10, t11, t12, t13, t20, t21, t22, t23, t30, t31, t32, t33;

#define SVE_SATD_U8_ROW(r, t0, t1, t2, t3)                                                         \
    do {                                                                                           \
        const svuint8x4_t va = svld4_u8(pg8, a + (ptrdiff_t)(y + (uint32_t)(r)) * sa + x);         \
        const svuint8x4_t vb = svld4_u8(pg8, b + (ptrdiff_t)(y + (uint32_t)(r)) * sb + x);         \
        const svint16_t   d0 = svsub_s16_x(pg16,                                                   \
                                           svreinterpret_s16_u16(svunpklo_u16(svget4_u8(va, 0))),  \
                                           svreinterpret_s16_u16(svunpklo_u16(svget4_u8(vb, 0)))); \
        const svint16_t   d1 = svsub_s16_x(pg16,                                                   \
                                           svreinterpret_s16_u16(svunpklo_u16(svget4_u8(va, 1))),  \
                                           svreinterpret_s16_u16(svunpklo_u16(svget4_u8(vb, 1)))); \
        const svint16_t   d2 = svsub_s16_x(pg16,                                                   \
                                           svreinterpret_s16_u16(svunpklo_u16(svget4_u8(va, 2))),  \
                                           svreinterpret_s16_u16(svunpklo_u16(svget4_u8(vb, 2)))); \
        const svint16_t   d3 = svsub_s16_x(pg16,                                                   \
                                           svreinterpret_s16_u16(svunpklo_u16(svget4_u8(va, 3))),  \
                                           svreinterpret_s16_u16(svunpklo_u16(svget4_u8(vb, 3)))); \
        hadamard4_s16_sve(pg16, d0, d1, d2, d3, &(t0), &(t1), &(t2), &(t3));                       \
    } while (0)
            SVE_SATD_U8_ROW(0, t00, t01, t02, t03);
            SVE_SATD_U8_ROW(1, t10, t11, t12, t13);
            SVE_SATD_U8_ROW(2, t20, t21, t22, t23);
            SVE_SATD_U8_ROW(3, t30, t31, t32, t33);
#undef SVE_SATD_U8_ROW

            svuint16_t blk_sum = svdup_n_u16(0);
#define SVE_SATD_U8_COL(c0, c1, c2, c3)                                                                        \
    do {                                                                                                       \
        svint16_t s0, s1, s2, s3;                                                                              \
        hadamard4_s16_sve(pg16, (c0), (c1), (c2), (c3), &s0, &s1, &s2, &s3);                                   \
        const svuint16_t a01 = svadd_u16_x(                                                                    \
            pg16, svreinterpret_u16_s16(svabs_s16_x(pg16, s0)), svreinterpret_u16_s16(svabs_s16_x(pg16, s1))); \
        const svuint16_t a23 = svadd_u16_x(                                                                    \
            pg16, svreinterpret_u16_s16(svabs_s16_x(pg16, s2)), svreinterpret_u16_s16(svabs_s16_x(pg16, s3))); \
        blk_sum = svadd_u16_x(pg16, blk_sum, svadd_u16_x(pg16, a01, a23));                                     \
    } while (0)
            SVE_SATD_U8_COL(t00, t10, t20, t30);
            SVE_SATD_U8_COL(t01, t11, t21, t31);
            SVE_SATD_U8_COL(t02, t12, t22, t32);
            SVE_SATD_U8_COL(t03, t13, t23, t33);
#undef SVE_SATD_U8_COL
            total += svaddv_u16(pg16, svlsr_n_u16_x(pg16, blk_sum, 1));
        }
        if (bound && y + 4u < h && total >= bound) {
            return total;
        }
    }
    return total;
}

uint64_t svt_mcd_simd_satd_u16u16_sve(const uint16_t* a, int32_t sa, const uint16_t* b, int32_t sb, uint32_t w,
                                      uint32_t h, uint64_t bound) {
    const uint32_t max_blk = (uint32_t)svcntw();
    uint64_t       total   = 0;

    for (uint32_t y = 0; y + 4u <= h; y += 4u) {
        for (uint32_t x = 0; x + 4u <= w; x += max_blk * 4u) {
            const uint32_t rem_blk = (w - x) >> 2;
            const uint32_t n_blk   = rem_blk < max_blk ? rem_blk : max_blk;
            const svbool_t pg16    = svwhilelt_b16(0u, n_blk);
            const svbool_t pg32    = svwhilelt_b32(0u, n_blk);
            svint32_t      t00, t01, t02, t03, t10, t11, t12, t13, t20, t21, t22, t23, t30, t31, t32, t33;

#define SVE_SATD_U16_ROW(r, t0, t1, t2, t3)                                                          \
    do {                                                                                             \
        const svuint16x4_t va = svld4_u16(pg16, a + (ptrdiff_t)(y + (uint32_t)(r)) * sa + x);        \
        const svuint16x4_t vb = svld4_u16(pg16, b + (ptrdiff_t)(y + (uint32_t)(r)) * sb + x);        \
        const svint32_t    d0 = svsub_s32_x(pg32,                                                    \
                                            svreinterpret_s32_u32(svunpklo_u32(svget4_u16(va, 0))),  \
                                            svreinterpret_s32_u32(svunpklo_u32(svget4_u16(vb, 0)))); \
        const svint32_t    d1 = svsub_s32_x(pg32,                                                    \
                                            svreinterpret_s32_u32(svunpklo_u32(svget4_u16(va, 1))),  \
                                            svreinterpret_s32_u32(svunpklo_u32(svget4_u16(vb, 1)))); \
        const svint32_t    d2 = svsub_s32_x(pg32,                                                    \
                                            svreinterpret_s32_u32(svunpklo_u32(svget4_u16(va, 2))),  \
                                            svreinterpret_s32_u32(svunpklo_u32(svget4_u16(vb, 2)))); \
        const svint32_t    d3 = svsub_s32_x(pg32,                                                    \
                                            svreinterpret_s32_u32(svunpklo_u32(svget4_u16(va, 3))),  \
                                            svreinterpret_s32_u32(svunpklo_u32(svget4_u16(vb, 3)))); \
        hadamard4_s32_sve(pg32, d0, d1, d2, d3, &(t0), &(t1), &(t2), &(t3));                         \
    } while (0)
            SVE_SATD_U16_ROW(0, t00, t01, t02, t03);
            SVE_SATD_U16_ROW(1, t10, t11, t12, t13);
            SVE_SATD_U16_ROW(2, t20, t21, t22, t23);
            SVE_SATD_U16_ROW(3, t30, t31, t32, t33);
#undef SVE_SATD_U16_ROW

            svuint32_t blk_sum = svdup_n_u32(0);
#define SVE_SATD_U16_COL(c0, c1, c2, c3)                                                                       \
    do {                                                                                                       \
        svint32_t s0, s1, s2, s3;                                                                              \
        hadamard4_s32_sve(pg32, (c0), (c1), (c2), (c3), &s0, &s1, &s2, &s3);                                   \
        const svuint32_t a01 = svadd_u32_x(                                                                    \
            pg32, svreinterpret_u32_s32(svabs_s32_x(pg32, s0)), svreinterpret_u32_s32(svabs_s32_x(pg32, s1))); \
        const svuint32_t a23 = svadd_u32_x(                                                                    \
            pg32, svreinterpret_u32_s32(svabs_s32_x(pg32, s2)), svreinterpret_u32_s32(svabs_s32_x(pg32, s3))); \
        blk_sum = svadd_u32_x(pg32, blk_sum, svadd_u32_x(pg32, a01, a23));                                     \
    } while (0)
            SVE_SATD_U16_COL(t00, t10, t20, t30);
            SVE_SATD_U16_COL(t01, t11, t21, t31);
            SVE_SATD_U16_COL(t02, t12, t22, t32);
            SVE_SATD_U16_COL(t03, t13, t23, t33);
#undef SVE_SATD_U16_COL
            total += svaddv_u32(pg32, svlsr_n_u32_x(pg32, blk_sum, 1));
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

            svuint16_t blk_sum = svdup_n_u16(0);
#define SVE_SATD_U10_COL(c0, c1, c2, c3)                                                                       \
    do {                                                                                                       \
        svint16_t s0, s1, s2, s3;                                                                              \
        hadamard4_s16_sve(pg16, (c0), (c1), (c2), (c3), &s0, &s1, &s2, &s3);                                   \
        const svuint16_t a01 = svadd_u16_x(                                                                    \
            pg16, svreinterpret_u16_s16(svabs_s16_x(pg16, s0)), svreinterpret_u16_s16(svabs_s16_x(pg16, s1))); \
        const svuint16_t a23 = svadd_u16_x(                                                                    \
            pg16, svreinterpret_u16_s16(svabs_s16_x(pg16, s2)), svreinterpret_u16_s16(svabs_s16_x(pg16, s3))); \
        blk_sum = svadd_u16_x(pg16, blk_sum, svadd_u16_x(pg16, a01, a23));                                     \
    } while (0)
            SVE_SATD_U10_COL(t00, t10, t20, t30);
            SVE_SATD_U10_COL(t01, t11, t21, t31);
            SVE_SATD_U10_COL(t02, t12, t22, t32);
            SVE_SATD_U10_COL(t03, t13, t23, t33);
#undef SVE_SATD_U10_COL
            total += svaddv_u16(pg16, svlsr_n_u16_x(pg16, blk_sum, 1));
        }
        if (bound && y + 4u < h && total >= bound) {
            return total;
        }
    }
    return total;
}
#endif // HAVE_SVE
