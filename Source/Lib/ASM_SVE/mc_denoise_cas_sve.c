/*
 * MIT License
 *
 * Copyright (c) 2020, Holy Wu (VapourSynth-CAS)
 * Copyright (c) 2026, Uranite
 *
 * SPDX-License-Identifier: MIT
 */
// SVE CAS; compiled with -ffp-contract=off (no FMA) to bit-match scalar C reference
#include <arm_sve.h>
#include <stdint.h>

#include "mc_denoise_cas.h"
#include "common_dsp_rtcd.h"

#if HAVE_SVE
static inline svfloat32_t cas_sharpen_sve(svbool_t pg, svint32_t a, svint32_t b, svint32_t c, svint32_t d, svint32_t e,
                                          svint32_t f, svint32_t g, svint32_t h, svint32_t i, svfloat32_t vsharp,
                                          svint32_t vlimit) {
    const svfloat32_t vzero = svdup_n_f32(0.0f);
    const svfloat32_t vone  = svdup_n_f32(1.0f);
    const svfloat32_t vfour = svdup_n_f32(4.0f);

    svint32_t mn  = svmin_s32_x(pg, svmin_s32_x(pg, svmin_s32_x(pg, d, e), svmin_s32_x(pg, f, b)), h);
    svint32_t mn2 = svmin_s32_x(pg, svmin_s32_x(pg, svmin_s32_x(pg, mn, a), svmin_s32_x(pg, c, g)), i);
    mn            = svadd_s32_x(pg, mn, mn2);

    svint32_t mx  = svmax_s32_x(pg, svmax_s32_x(pg, svmax_s32_x(pg, d, e), svmax_s32_x(pg, f, b)), h);
    svint32_t mx2 = svmax_s32_x(pg, svmax_s32_x(pg, svmax_s32_x(pg, mx, a), svmax_s32_x(pg, c, g)), i);
    mx            = svadd_s32_x(pg, mx, mx2);

    svint32_t   dist = svmin_s32_x(pg, mn, svsub_s32_x(pg, vlimit, mx));
    svfloat32_t fmx  = svcvt_f32_s32_x(pg, mx);
    svfloat32_t amp  = svdiv_f32_x(pg, svcvt_f32_s32_x(pg, dist), fmx);
    // svmaxnm/svminnm map NaN (mx==0) to 0.0f
    amp = svmaxnm_f32_x(pg, amp, vzero);
    amp = svminnm_f32_x(pg, amp, vone);
    amp = svsqrt_f32_x(pg, amp);

    svfloat32_t w    = svmul_f32_x(pg, amp, vsharp);
    svfloat32_t sum4 = svcvt_f32_s32_x(pg, svadd_s32_x(pg, svadd_s32_x(pg, b, d), svadd_s32_x(pg, f, h)));
    svfloat32_t num  = svadd_f32_x(pg, svmul_f32_x(pg, sum4, w), svcvt_f32_s32_x(pg, e));
    svfloat32_t den  = svadd_f32_x(pg, svmul_f32_x(pg, vfour, w), vone);
    return svdiv_f32_x(pg, num, den);
}

void svt_mcd_simd_cas_row_u8_sve(const uint8_t* above, const uint8_t* cur, const uint8_t* below, uint8_t* dst,
                                 uint32_t width, float sharp_weight, int32_t limit, int32_t peak) {
    if (width <= 2u) {
        return;
    }
    const svfloat32_t vsharp = svdup_n_f32(sharp_weight);
    const svfloat32_t vhalf  = svdup_n_f32(0.5f);
    const svint32_t   vlimit = svdup_n_s32(limit);
    const svint32_t   vzeroi = svdup_n_s32(0);
    const svint32_t   vpeak  = svdup_n_s32(peak);
    const uint32_t    end_x  = width - 1u;

    uint32_t x  = 1u;
    svbool_t pg = svwhilelt_b32(x, end_x);
    do {
        const svint32_t a = svld1ub_s32(pg, above + x - 1u);
        const svint32_t b = svld1ub_s32(pg, above + x);
        const svint32_t c = svld1ub_s32(pg, above + x + 1u);
        const svint32_t d = svld1ub_s32(pg, cur + x - 1u);
        const svint32_t e = svld1ub_s32(pg, cur + x);
        const svint32_t f = svld1ub_s32(pg, cur + x + 1u);
        const svint32_t g = svld1ub_s32(pg, below + x - 1u);
        const svint32_t h = svld1ub_s32(pg, below + x);
        const svint32_t i = svld1ub_s32(pg, below + x + 1u);

        const svfloat32_t res = cas_sharpen_sve(pg, a, b, c, d, e, f, g, h, i, vsharp, vlimit);
        svint32_t         iv  = svcvt_s32_f32_x(pg, svadd_f32_x(pg, res, vhalf));
        iv                    = svmin_s32_x(pg, svmax_s32_x(pg, iv, vzeroi), vpeak);
        svst1b_u32(pg, dst + x, svreinterpret_u32_s32(iv));

        x += (uint32_t)svcntw();
        pg = svwhilelt_b32(x, end_x);
    } while (svptest_any(svptrue_b32(), pg));
}

void svt_mcd_simd_cas_row_u16_sve(const uint16_t* above, const uint16_t* cur, const uint16_t* below, uint16_t* dst,
                                  uint32_t width, float sharp_weight, int32_t limit, int32_t peak) {
    if (width <= 2u) {
        return;
    }
    const svfloat32_t vsharp = svdup_n_f32(sharp_weight);
    const svfloat32_t vhalf  = svdup_n_f32(0.5f);
    const svint32_t   vlimit = svdup_n_s32(limit);
    const svint32_t   vzeroi = svdup_n_s32(0);
    const svint32_t   vpeak  = svdup_n_s32(peak);
    const uint32_t    end_x  = width - 1u;

    uint32_t x  = 1u;
    svbool_t pg = svwhilelt_b32(x, end_x);
    do {
        const svint32_t a = svld1uh_s32(pg, above + x - 1u);
        const svint32_t b = svld1uh_s32(pg, above + x);
        const svint32_t c = svld1uh_s32(pg, above + x + 1u);
        const svint32_t d = svld1uh_s32(pg, cur + x - 1u);
        const svint32_t e = svld1uh_s32(pg, cur + x);
        const svint32_t f = svld1uh_s32(pg, cur + x + 1u);
        const svint32_t g = svld1uh_s32(pg, below + x - 1u);
        const svint32_t h = svld1uh_s32(pg, below + x);
        const svint32_t i = svld1uh_s32(pg, below + x + 1u);

        const svfloat32_t res = cas_sharpen_sve(pg, a, b, c, d, e, f, g, h, i, vsharp, vlimit);
        svint32_t         iv  = svcvt_s32_f32_x(pg, svadd_f32_x(pg, res, vhalf));
        iv                    = svmin_s32_x(pg, svmax_s32_x(pg, iv, vzeroi), vpeak);
        svst1h_u32(pg, dst + x, svreinterpret_u32_s32(iv));

        x += (uint32_t)svcntw();
        pg = svwhilelt_b32(x, end_x);
    } while (svptest_any(svptrue_b32(), pg));
}
#endif // HAVE_SVE
