/*
 * Copyright (c) 2006, A.G.Balakhnin aka Fizick (MVTools)
 * Copyright (c) 2024-2026, Fredrik Mellbin (MVUtensils)
 * Copyright (c) 2026, Uranite
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */
// bit-identical to scalar reference in mc_denoise_me.c

#include "definitions.h"
#include "mc_denoise.h"
#include "mc_denoise_simd.h"
#include "common_dsp_rtcd.h"

#if HAVE_SVE2

#include <arm_sve.h>

uint64_t svt_mcd_simd_sad_u16u16_sve2(const uint16_t* a, int32_t sa, const uint16_t* b, int32_t sb, uint32_t w, uint32_t h,
                             uint64_t bound) {
    const uint32_t vl16  = (uint32_t)svcnth();
    const svbool_t pgall = svptrue_b32();

    if ((uint64_t)w * h <= 32768ull) {
        svuint32_t acce = svdup_n_u32(0);
        svuint32_t acco = svdup_n_u32(0);
        if (w <= vl16) {
            const svbool_t pg = svwhilelt_b16(0u, w);
            for (uint32_t y = 0; y < h; ++y) {
                const svuint16_t va = svld1_u16(pg, a + (ptrdiff_t)y * sa);
                const svuint16_t vb = svld1_u16(pg, b + (ptrdiff_t)y * sb);
                acce                = svabalb_u32(acce, va, vb);
                acco                = svabalt_u32(acco, va, vb);
                if (bound && (y & 3u) == 3u && y + 1u < h) {
                    const uint64_t so_far = svaddv_u32(pgall, acce) + svaddv_u32(pgall, acco);
                    if (so_far >= bound) {
                        return so_far;
                    }
                }
            }
        } else {
            for (uint32_t y = 0; y < h; ++y) {
                const uint16_t* ra = a + (ptrdiff_t)y * sa;
                const uint16_t* rb = b + (ptrdiff_t)y * sb;
                for (uint32_t x = 0; x < w; x += vl16) {
                    const svbool_t   pg = svwhilelt_b16(x, w);
                    const svuint16_t va = svld1_u16(pg, ra + x);
                    const svuint16_t vb = svld1_u16(pg, rb + x);
                    acce                = svabalb_u32(acce, va, vb);
                    acco                = svabalt_u32(acco, va, vb);
                }
                if (bound && (y & 3u) == 3u && y + 1u < h) {
                    const uint64_t so_far = svaddv_u32(pgall, acce) + svaddv_u32(pgall, acco);
                    if (so_far >= bound) {
                        return so_far;
                    }
                }
            }
        }
        return svaddv_u32(pgall, acce) + svaddv_u32(pgall, acco);
    }

    uint64_t total = 0;

    for (uint32_t y = 0; y < h; ++y) {
        const uint16_t* ra   = a + (ptrdiff_t)y * sa;
        const uint16_t* rb   = b + (ptrdiff_t)y * sb;
        svuint32_t      acce = svdup_n_u32(0);
        svuint32_t      acco = svdup_n_u32(0);
        for (uint32_t x = 0; x < w; x += vl16) {
            const svbool_t   pg = svwhilelt_b16(x, w);
            const svuint16_t va = svld1_u16(pg, ra + x);
            const svuint16_t vb = svld1_u16(pg, rb + x);
            acce                = svabalb_u32(acce, va, vb);
            acco                = svabalt_u32(acco, va, vb);
        }
        total += svaddv_u32(pgall, acce) + svaddv_u32(pgall, acco);
        if (bound && y + 1u < h && total >= bound) {
            return total;
        }
    }
    return total;
}

uint64_t svt_mcd_simd_sad_u8u16_sve2(const uint8_t* a, int32_t sa, const uint16_t* b, int32_t sb, uint32_t w, uint32_t h,
                            uint64_t bound) {
    const uint32_t vl16  = (uint32_t)svcnth();
    const svbool_t pgall = svptrue_b32();
    uint64_t       total = 0;

    for (uint32_t y = 0; y < h; ++y) {
        const uint8_t*  ra   = a + (ptrdiff_t)y * sa;
        const uint16_t* rb   = b + (ptrdiff_t)y * sb;
        svuint32_t      acce = svdup_n_u32(0);
        svuint32_t      acco = svdup_n_u32(0);
        for (uint32_t x = 0; x < w; x += vl16) {
            const svbool_t   pg = svwhilelt_b16(x, w);
            const svuint16_t va = svld1ub_u16(pg, ra + x);
            const svuint16_t vb = svld1_u16(pg, rb + x);
            acce                = svabalb_u32(acce, va, vb);
            acco                = svabalt_u32(acco, va, vb);
        }
        total += svaddv_u32(pgall, acce) + svaddv_u32(pgall, acco);
        if (bound && y + 1u < h && total >= bound) {
            return total;
        }
    }
    return total;
}

uint64_t svt_mcd_simd_sad_u16u8_sve2(const uint16_t* a, int32_t sa, const uint8_t* b, int32_t sb, uint32_t w, uint32_t h,
                            uint64_t bound) {
    const uint32_t vl16  = (uint32_t)svcnth();
    const svbool_t pgall = svptrue_b32();
    uint64_t       total = 0;

    for (uint32_t y = 0; y < h; ++y) {
        const uint16_t* ra   = a + (ptrdiff_t)y * sa;
        const uint8_t*  rb   = b + (ptrdiff_t)y * sb;
        svuint32_t      acce = svdup_n_u32(0);
        svuint32_t      acco = svdup_n_u32(0);
        for (uint32_t x = 0; x < w; x += vl16) {
            const svbool_t   pg = svwhilelt_b16(x, w);
            const svuint16_t va = svld1_u16(pg, ra + x);
            const svuint16_t vb = svld1ub_u16(pg, rb + x);
            acce                = svabalb_u32(acce, va, vb);
            acco                = svabalt_u32(acco, va, vb);
        }
        total += svaddv_u32(pgall, acce) + svaddv_u32(pgall, acco);
        if (bound && y + 1u < h && total >= bound) {
            return total;
        }
    }
    return total;
}

static inline void hadamard4_s16_sve2(svbool_t pg, svint16_t x0, svint16_t x1, svint16_t x2, svint16_t x3,
                                      svint16_t* y0, svint16_t* y1, svint16_t* y2, svint16_t* y3) {
    const svint16_t a0 = svadd_s16_x(pg, x0, x1);
    const svint16_t a1 = svsub_s16_x(pg, x0, x1);
    const svint16_t a2 = svadd_s16_x(pg, x2, x3);
    const svint16_t a3 = svsub_s16_x(pg, x2, x3);
    *y0                = svadd_s16_x(pg, a0, a2);
    *y1                = svadd_s16_x(pg, a1, a3);
    *y2                = svsub_s16_x(pg, a0, a2);
    *y3                = svsub_s16_x(pg, a1, a3);
}

static inline void hadamard4_s32_sve2(svbool_t pg, svint32_t x0, svint32_t x1, svint32_t x2, svint32_t x3,
                                      svint32_t* y0, svint32_t* y1, svint32_t* y2, svint32_t* y3) {
    const svint32_t a0 = svadd_s32_x(pg, x0, x1);
    const svint32_t a1 = svsub_s32_x(pg, x0, x1);
    const svint32_t a2 = svadd_s32_x(pg, x2, x3);
    const svint32_t a3 = svsub_s32_x(pg, x2, x3);
    *y0                = svadd_s32_x(pg, a0, a2);
    *y1                = svadd_s32_x(pg, a1, a3);
    *y2                = svsub_s32_x(pg, a0, a2);
    *y3                = svsub_s32_x(pg, a1, a3);
}

uint64_t svt_mcd_simd_satd_u8u8_sve2(const uint8_t* a, int32_t sa, const uint8_t* b, int32_t sb, uint32_t w, uint32_t h,
                            uint64_t bound) {
    const uint32_t  max_blk = (uint32_t)svcntb();
    const svbool_t  pgall16 = svptrue_b16();
    const svint16_t zero16  = svdup_n_s16(0);
    uint64_t        total   = 0;

    for (uint32_t y = 0; y + 4u <= h; y += 4u) {
        for (uint32_t x = 0; x + 4u <= w; x += max_blk * 4u) {
            const uint32_t rem_blk = (w - x) >> 2;
            const uint32_t n_blk   = rem_blk < max_blk ? rem_blk : max_blk;
            const svbool_t pg8     = svwhilelt_b8(0u, n_blk);
            svint16_t      te00, te01, te02, te03, te10, te11, te12, te13, te20, te21, te22, te23, te30, te31, te32, te33;
            svint16_t      to00, to01, to02, to03, to10, to11, to12, to13, to20, to21, to22, to23, to30, to31, to32, to33;

#define SVE2_SATD_U8_ROW(r, e0, e1, e2, e3, o0, o1, o2, o3)                                                 \
    do {                                                                                                    \
        const svuint8x4_t va  = svld4_u8(pg8, a + (ptrdiff_t)(y + (uint32_t)(r)) * sa + x);                 \
        const svuint8x4_t vb  = svld4_u8(pg8, b + (ptrdiff_t)(y + (uint32_t)(r)) * sb + x);                 \
        const svuint8_t   a0  = svget4_u8(va, 0);                                                           \
        const svuint8_t   b0  = svget4_u8(vb, 0);                                                           \
        const svuint8_t   a1  = svget4_u8(va, 1);                                                           \
        const svuint8_t   b1  = svget4_u8(vb, 1);                                                           \
        const svuint8_t   a2  = svget4_u8(va, 2);                                                           \
        const svuint8_t   b2  = svget4_u8(vb, 2);                                                           \
        const svuint8_t   a3  = svget4_u8(va, 3);                                                           \
        const svuint8_t   b3  = svget4_u8(vb, 3);                                                           \
        const svint16_t   d0e = svreinterpret_s16_u16(svsublb_u16(a0, b0));                                 \
        const svint16_t   d1e = svreinterpret_s16_u16(svsublb_u16(a1, b1));                                 \
        const svint16_t   d2e = svreinterpret_s16_u16(svsublb_u16(a2, b2));                                 \
        const svint16_t   d3e = svreinterpret_s16_u16(svsublb_u16(a3, b3));                                 \
        const svint16_t   d0o = svreinterpret_s16_u16(svsublt_u16(a0, b0));                                 \
        const svint16_t   d1o = svreinterpret_s16_u16(svsublt_u16(a1, b1));                                 \
        const svint16_t   d2o = svreinterpret_s16_u16(svsublt_u16(a2, b2));                                 \
        const svint16_t   d3o = svreinterpret_s16_u16(svsublt_u16(a3, b3));                                 \
        hadamard4_s16_sve2(pgall16, d0e, d1e, d2e, d3e, &(e0), &(e1), &(e2), &(e3));                        \
        hadamard4_s16_sve2(pgall16, d0o, d1o, d2o, d3o, &(o0), &(o1), &(o2), &(o3));                        \
    } while (0)
            SVE2_SATD_U8_ROW(0, te00, te01, te02, te03, to00, to01, to02, to03);
            SVE2_SATD_U8_ROW(1, te10, te11, te12, te13, to10, to11, to12, to13);
            SVE2_SATD_U8_ROW(2, te20, te21, te22, te23, to20, to21, to22, to23);
            SVE2_SATD_U8_ROW(3, te30, te31, te32, te33, to30, to31, to32, to33);
#undef SVE2_SATD_U8_ROW

            svint16_t sume = zero16;
            svint16_t sumo = zero16;
#define SVE2_SATD_U8_COL(ce0, ce1, ce2, ce3, co0, co1, co2, co3)                                            \
    do {                                                                                                    \
        svint16_t se0, se1, se2, se3, so0, so1, so2, so3;                                                   \
        hadamard4_s16_sve2(pgall16, (ce0), (ce1), (ce2), (ce3), &se0, &se1, &se2, &se3);                    \
        hadamard4_s16_sve2(pgall16, (co0), (co1), (co2), (co3), &so0, &so1, &so2, &so3);                    \
        sume = svaba_s16(sume, se0, zero16);                                                                \
        sume = svaba_s16(sume, se1, zero16);                                                                \
        sume = svaba_s16(sume, se2, zero16);                                                                \
        sume = svaba_s16(sume, se3, zero16);                                                                \
        sumo = svaba_s16(sumo, so0, zero16);                                                                \
        sumo = svaba_s16(sumo, so1, zero16);                                                                \
        sumo = svaba_s16(sumo, so2, zero16);                                                                \
        sumo = svaba_s16(sumo, so3, zero16);                                                                \
    } while (0)
            SVE2_SATD_U8_COL(te00, te10, te20, te30, to00, to10, to20, to30);
            SVE2_SATD_U8_COL(te01, te11, te21, te31, to01, to11, to21, to31);
            SVE2_SATD_U8_COL(te02, te12, te22, te32, to02, to12, to22, to32);
            SVE2_SATD_U8_COL(te03, te13, te23, te33, to03, to13, to23, to33);
#undef SVE2_SATD_U8_COL
            const svuint16_t ue = svlsr_n_u16_x(pgall16, svreinterpret_u16_s16(sume), 1);
            const svuint16_t uo = svlsr_n_u16_x(pgall16, svreinterpret_u16_s16(sumo), 1);
            total += svaddv_u16(pgall16, svadd_u16_x(pgall16, ue, uo));
        }
        if (bound && y + 4u < h && total >= bound) {
            return total;
        }
    }
    return total;
}

uint64_t svt_mcd_simd_satd_u16u16_sve2(const uint16_t* a, int32_t sa, const uint16_t* b, int32_t sb, uint32_t w, uint32_t h,
                              uint64_t bound) {
    const uint32_t  max_blk = (uint32_t)svcnth();
    const svbool_t  pgall32 = svptrue_b32();
    const svint32_t zero32  = svdup_n_s32(0);
    uint64_t        total   = 0;

    for (uint32_t y = 0; y + 4u <= h; y += 4u) {
        for (uint32_t x = 0; x + 4u <= w; x += max_blk * 4u) {
            const uint32_t rem_blk = (w - x) >> 2;
            const uint32_t n_blk   = rem_blk < max_blk ? rem_blk : max_blk;
            const svbool_t pg16    = svwhilelt_b16(0u, n_blk);
            svint32_t      te00, te01, te02, te03, te10, te11, te12, te13, te20, te21, te22, te23, te30, te31, te32, te33;
            svint32_t      to00, to01, to02, to03, to10, to11, to12, to13, to20, to21, to22, to23, to30, to31, to32, to33;

#define SVE2_SATD_U16_ROW(r, e0, e1, e2, e3, o0, o1, o2, o3)                                                \
    do {                                                                                                    \
        const svuint16x4_t va  = svld4_u16(pg16, a + (ptrdiff_t)(y + (uint32_t)(r)) * sa + x);              \
        const svuint16x4_t vb  = svld4_u16(pg16, b + (ptrdiff_t)(y + (uint32_t)(r)) * sb + x);              \
        const svuint16_t   a0  = svget4_u16(va, 0);                                                         \
        const svuint16_t   b0  = svget4_u16(vb, 0);                                                         \
        const svuint16_t   a1  = svget4_u16(va, 1);                                                         \
        const svuint16_t   b1  = svget4_u16(vb, 1);                                                         \
        const svuint16_t   a2  = svget4_u16(va, 2);                                                         \
        const svuint16_t   b2  = svget4_u16(vb, 2);                                                         \
        const svuint16_t   a3  = svget4_u16(va, 3);                                                         \
        const svuint16_t   b3  = svget4_u16(vb, 3);                                                         \
        const svint32_t    d0e = svreinterpret_s32_u32(svsublb_u32(a0, b0));                                \
        const svint32_t    d1e = svreinterpret_s32_u32(svsublb_u32(a1, b1));                                \
        const svint32_t    d2e = svreinterpret_s32_u32(svsublb_u32(a2, b2));                                \
        const svint32_t    d3e = svreinterpret_s32_u32(svsublb_u32(a3, b3));                                \
        const svint32_t    d0o = svreinterpret_s32_u32(svsublt_u32(a0, b0));                                \
        const svint32_t    d1o = svreinterpret_s32_u32(svsublt_u32(a1, b1));                                \
        const svint32_t    d2o = svreinterpret_s32_u32(svsublt_u32(a2, b2));                                \
        const svint32_t    d3o = svreinterpret_s32_u32(svsublt_u32(a3, b3));                                \
        hadamard4_s32_sve2(pgall32, d0e, d1e, d2e, d3e, &(e0), &(e1), &(e2), &(e3));                        \
        hadamard4_s32_sve2(pgall32, d0o, d1o, d2o, d3o, &(o0), &(o1), &(o2), &(o3));                        \
    } while (0)
            SVE2_SATD_U16_ROW(0, te00, te01, te02, te03, to00, to01, to02, to03);
            SVE2_SATD_U16_ROW(1, te10, te11, te12, te13, to10, to11, to12, to13);
            SVE2_SATD_U16_ROW(2, te20, te21, te22, te23, to20, to21, to22, to23);
            SVE2_SATD_U16_ROW(3, te30, te31, te32, te33, to30, to31, to32, to33);
#undef SVE2_SATD_U16_ROW

            svint32_t sume = zero32;
            svint32_t sumo = zero32;
#define SVE2_SATD_U16_COL(ce0, ce1, ce2, ce3, co0, co1, co2, co3)                                           \
    do {                                                                                                    \
        svint32_t se0, se1, se2, se3, so0, so1, so2, so3;                                                   \
        hadamard4_s32_sve2(pgall32, (ce0), (ce1), (ce2), (ce3), &se0, &se1, &se2, &se3);                    \
        hadamard4_s32_sve2(pgall32, (co0), (co1), (co2), (co3), &so0, &so1, &so2, &so3);                    \
        sume = svaba_s32(sume, se0, zero32);                                                                \
        sume = svaba_s32(sume, se1, zero32);                                                                \
        sume = svaba_s32(sume, se2, zero32);                                                                \
        sume = svaba_s32(sume, se3, zero32);                                                                \
        sumo = svaba_s32(sumo, so0, zero32);                                                                \
        sumo = svaba_s32(sumo, so1, zero32);                                                                \
        sumo = svaba_s32(sumo, so2, zero32);                                                                \
        sumo = svaba_s32(sumo, so3, zero32);                                                                \
    } while (0)
            SVE2_SATD_U16_COL(te00, te10, te20, te30, to00, to10, to20, to30);
            SVE2_SATD_U16_COL(te01, te11, te21, te31, to01, to11, to21, to31);
            SVE2_SATD_U16_COL(te02, te12, te22, te32, to02, to12, to22, to32);
            SVE2_SATD_U16_COL(te03, te13, te23, te33, to03, to13, to23, to33);
#undef SVE2_SATD_U16_COL
            const svuint32_t ue = svlsr_n_u32_x(pgall32, svreinterpret_u32_s32(sume), 1);
            const svuint32_t uo = svlsr_n_u32_x(pgall32, svreinterpret_u32_s32(sumo), 1);
            total += svaddv_u32(pgall32, svadd_u32_x(pgall32, ue, uo));
        }
        if (bound && y + 4u < h && total >= bound) {
            return total;
        }
    }
    return total;
}

#endif /* HAVE_SVE2 */
