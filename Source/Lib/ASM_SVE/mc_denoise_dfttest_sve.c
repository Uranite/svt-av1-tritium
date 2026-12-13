/*
 * Copyright (c) 2022-2025, AmusementClub (vs-dfttest2)
 * Copyright (c) 2026, Uranite
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */
// bit-exact vs-dfttest2 SVE kernel (up to 16 lanes); compiled with -ffp-contract=off (no FMA)
#include <arm_sve.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#include "mc_denoise.h"
#include "mc_denoise_simd.h"
#include "mc_denoise_dfttest_ctx.h"
#include "common_dsp_rtcd.h"

#if HAVE_SVE
#define MCD_SVE_DFT_EPS (1e-15f)
#define MCD_SVE_DFT_MAX_LANES 16u

static inline uint32_t mcd_sve_dft_lanes(void) {
    const uint32_t vl = (uint32_t)svcntw();
    return vl < MCD_SVE_DFT_MAX_LANES ? vl : MCD_SVE_DFT_MAX_LANES;
}

static int32_t mcd_sve_dft_mirror(int32_t i, uint32_t w) {
    if (w <= 1u) {
        return 0;
    }
    while (i < 0 || i >= (int32_t)w) {
        if (i < 0) {
            i = -i;
        } else {
            i = 2 * (int32_t)w - 2 - i;
        }
    }
    return i;
}

static inline void mcd_fft16_sve(float* re, float* im, const struct McdDftCtx* ctx, int inverse, uint32_t stride,
                                 svbool_t pg) {
    svfloat32_t r0  = svld1_f32(pg, re + 0u * stride);
    svfloat32_t r1  = svld1_f32(pg, re + 8u * stride);
    svfloat32_t r2  = svld1_f32(pg, re + 4u * stride);
    svfloat32_t r3  = svld1_f32(pg, re + 12u * stride);
    svfloat32_t r4  = svld1_f32(pg, re + 2u * stride);
    svfloat32_t r5  = svld1_f32(pg, re + 10u * stride);
    svfloat32_t r6  = svld1_f32(pg, re + 6u * stride);
    svfloat32_t r7  = svld1_f32(pg, re + 14u * stride);
    svfloat32_t r8  = svld1_f32(pg, re + 1u * stride);
    svfloat32_t r9  = svld1_f32(pg, re + 9u * stride);
    svfloat32_t r10 = svld1_f32(pg, re + 5u * stride);
    svfloat32_t r11 = svld1_f32(pg, re + 13u * stride);
    svfloat32_t r12 = svld1_f32(pg, re + 3u * stride);
    svfloat32_t r13 = svld1_f32(pg, re + 11u * stride);
    svfloat32_t r14 = svld1_f32(pg, re + 7u * stride);
    svfloat32_t r15 = svld1_f32(pg, re + 15u * stride);

    svfloat32_t i0  = svld1_f32(pg, im + 0u * stride);
    svfloat32_t i1  = svld1_f32(pg, im + 8u * stride);
    svfloat32_t i2  = svld1_f32(pg, im + 4u * stride);
    svfloat32_t i3  = svld1_f32(pg, im + 12u * stride);
    svfloat32_t i4  = svld1_f32(pg, im + 2u * stride);
    svfloat32_t i5  = svld1_f32(pg, im + 10u * stride);
    svfloat32_t i6  = svld1_f32(pg, im + 6u * stride);
    svfloat32_t i7  = svld1_f32(pg, im + 14u * stride);
    svfloat32_t i8  = svld1_f32(pg, im + 1u * stride);
    svfloat32_t i9  = svld1_f32(pg, im + 9u * stride);
    svfloat32_t i10 = svld1_f32(pg, im + 5u * stride);
    svfloat32_t i11 = svld1_f32(pg, im + 13u * stride);
    svfloat32_t i12 = svld1_f32(pg, im + 3u * stride);
    svfloat32_t i13 = svld1_f32(pg, im + 11u * stride);
    svfloat32_t i14 = svld1_f32(pg, im + 7u * stride);
    svfloat32_t i15 = svld1_f32(pg, im + 15u * stride);

#define MCD_SVE_BFLY(ar, ai, br, bi, wrv, wiv)                                                               \
    do {                                                                                                     \
        const svfloat32_t _tr = svsub_f32_x(pg, svmul_f32_x(pg, (br), (wrv)), svmul_f32_x(pg, (bi), (wiv))); \
        const svfloat32_t _ti = svadd_f32_x(pg, svmul_f32_x(pg, (br), (wiv)), svmul_f32_x(pg, (bi), (wrv))); \
        const svfloat32_t _ar = (ar);                                                                        \
        const svfloat32_t _ai = (ai);                                                                        \
        (ar)                  = svadd_f32_x(pg, _ar, _tr);                                                   \
        (ai)                  = svadd_f32_x(pg, _ai, _ti);                                                   \
        (br)                  = svsub_f32_x(pg, _ar, _tr);                                                   \
        (bi)                  = svsub_f32_x(pg, _ai, _ti);                                                   \
    } while (0)

    {
        const svfloat32_t w0r = svdup_n_f32(ctx->twr[0]);
        const svfloat32_t w0i = svdup_n_f32(inverse ? -ctx->twi[0] : ctx->twi[0]);
        MCD_SVE_BFLY(r0, i0, r1, i1, w0r, w0i);
        MCD_SVE_BFLY(r2, i2, r3, i3, w0r, w0i);
        MCD_SVE_BFLY(r4, i4, r5, i5, w0r, w0i);
        MCD_SVE_BFLY(r6, i6, r7, i7, w0r, w0i);
        MCD_SVE_BFLY(r8, i8, r9, i9, w0r, w0i);
        MCD_SVE_BFLY(r10, i10, r11, i11, w0r, w0i);
        MCD_SVE_BFLY(r12, i12, r13, i13, w0r, w0i);
        MCD_SVE_BFLY(r14, i14, r15, i15, w0r, w0i);

        const svfloat32_t w4r = svdup_n_f32(ctx->twr[4]);
        const svfloat32_t w4i = svdup_n_f32(inverse ? -ctx->twi[4] : ctx->twi[4]);
        MCD_SVE_BFLY(r0, i0, r2, i2, w0r, w0i);
        MCD_SVE_BFLY(r1, i1, r3, i3, w4r, w4i);
        MCD_SVE_BFLY(r4, i4, r6, i6, w0r, w0i);
        MCD_SVE_BFLY(r5, i5, r7, i7, w4r, w4i);
        MCD_SVE_BFLY(r8, i8, r10, i10, w0r, w0i);
        MCD_SVE_BFLY(r9, i9, r11, i11, w4r, w4i);
        MCD_SVE_BFLY(r12, i12, r14, i14, w0r, w0i);
        MCD_SVE_BFLY(r13, i13, r15, i15, w4r, w4i);

        const svfloat32_t w2r = svdup_n_f32(ctx->twr[2]);
        const svfloat32_t w2i = svdup_n_f32(inverse ? -ctx->twi[2] : ctx->twi[2]);
        const svfloat32_t w6r = svdup_n_f32(ctx->twr[6]);
        const svfloat32_t w6i = svdup_n_f32(inverse ? -ctx->twi[6] : ctx->twi[6]);
        MCD_SVE_BFLY(r0, i0, r4, i4, w0r, w0i);
        MCD_SVE_BFLY(r1, i1, r5, i5, w2r, w2i);
        MCD_SVE_BFLY(r2, i2, r6, i6, w4r, w4i);
        MCD_SVE_BFLY(r3, i3, r7, i7, w6r, w6i);
        MCD_SVE_BFLY(r8, i8, r12, i12, w0r, w0i);
        MCD_SVE_BFLY(r9, i9, r13, i13, w2r, w2i);
        MCD_SVE_BFLY(r10, i10, r14, i14, w4r, w4i);
        MCD_SVE_BFLY(r11, i11, r15, i15, w6r, w6i);

        const svfloat32_t w1r = svdup_n_f32(ctx->twr[1]);
        const svfloat32_t w1i = svdup_n_f32(inverse ? -ctx->twi[1] : ctx->twi[1]);
        const svfloat32_t w3r = svdup_n_f32(ctx->twr[3]);
        const svfloat32_t w3i = svdup_n_f32(inverse ? -ctx->twi[3] : ctx->twi[3]);
        const svfloat32_t w5r = svdup_n_f32(ctx->twr[5]);
        const svfloat32_t w5i = svdup_n_f32(inverse ? -ctx->twi[5] : ctx->twi[5]);
        const svfloat32_t w7r = svdup_n_f32(ctx->twr[7]);
        const svfloat32_t w7i = svdup_n_f32(inverse ? -ctx->twi[7] : ctx->twi[7]);
        MCD_SVE_BFLY(r0, i0, r8, i8, w0r, w0i);
        MCD_SVE_BFLY(r1, i1, r9, i9, w1r, w1i);
        MCD_SVE_BFLY(r2, i2, r10, i10, w2r, w2i);
        MCD_SVE_BFLY(r3, i3, r11, i11, w3r, w3i);
        MCD_SVE_BFLY(r4, i4, r12, i12, w4r, w4i);
        MCD_SVE_BFLY(r5, i5, r13, i13, w5r, w5i);
        MCD_SVE_BFLY(r6, i6, r14, i14, w6r, w6i);
        MCD_SVE_BFLY(r7, i7, r15, i15, w7r, w7i);
    }
#undef MCD_SVE_BFLY

    svst1_f32(pg, re + 0u * stride, r0);
    svst1_f32(pg, re + 1u * stride, r1);
    svst1_f32(pg, re + 2u * stride, r2);
    svst1_f32(pg, re + 3u * stride, r3);
    svst1_f32(pg, re + 4u * stride, r4);
    svst1_f32(pg, re + 5u * stride, r5);
    svst1_f32(pg, re + 6u * stride, r6);
    svst1_f32(pg, re + 7u * stride, r7);
    svst1_f32(pg, re + 8u * stride, r8);
    svst1_f32(pg, re + 9u * stride, r9);
    svst1_f32(pg, re + 10u * stride, r10);
    svst1_f32(pg, re + 11u * stride, r11);
    svst1_f32(pg, re + 12u * stride, r12);
    svst1_f32(pg, re + 13u * stride, r13);
    svst1_f32(pg, re + 14u * stride, r14);
    svst1_f32(pg, re + 15u * stride, r15);

    svst1_f32(pg, im + 0u * stride, i0);
    svst1_f32(pg, im + 1u * stride, i1);
    svst1_f32(pg, im + 2u * stride, i2);
    svst1_f32(pg, im + 3u * stride, i3);
    svst1_f32(pg, im + 4u * stride, i4);
    svst1_f32(pg, im + 5u * stride, i5);
    svst1_f32(pg, im + 6u * stride, i6);
    svst1_f32(pg, im + 7u * stride, i7);
    svst1_f32(pg, im + 8u * stride, i8);
    svst1_f32(pg, im + 9u * stride, i9);
    svst1_f32(pg, im + 10u * stride, i10);
    svst1_f32(pg, im + 11u * stride, i11);
    svst1_f32(pg, im + 12u * stride, i12);
    svst1_f32(pg, im + 13u * stride, i13);
    svst1_f32(pg, im + 14u * stride, i14);
    svst1_f32(pg, im + 15u * stride, i15);
}

static inline void mcd_fft2d_sve(float* re, float* im, const struct McdDftCtx* ctx, int inverse, uint32_t lanes,
                                 svbool_t pg) {
    for (uint32_t y = 0; y < MCD_DFT_N; y++) {
        mcd_fft16_sve(re + y * MCD_DFT_N * lanes, im + y * MCD_DFT_N * lanes, ctx, inverse, lanes, pg);
    }
    for (uint32_t x = 0; x < MCD_DFT_N; x++) {
        mcd_fft16_sve(re + x * lanes, im + x * lanes, ctx, inverse, MCD_DFT_N * lanes, pg);
    }
}

static void mcd_dfttest_group_sve(const struct McdDftCtx* ctx, const float* pad, uint32_t pdw, int32_t bx, int32_t by,
                                  int32_t off_x, int32_t off_y, uint32_t active, uint32_t lanes, uint32_t w,
                                  uint32_t y_start, uint32_t y_end, float* acc, float* re, float* im) {
    const int32_t     st     = ctx->step;
    const svbool_t    pg     = svwhilelt_b32(0u, lanes);
    const svbool_t    pg_act = svwhilelt_b32(0u, active);
    const svfloat32_t zero   = svdup_n_f32(0.0f);

    if (st == 4 && active == lanes) {
        for (uint32_t y = 0; y < MCD_DFT_N; y++) {
            const float* prow = pad + (size_t)(by + (int32_t)y) * pdw + bx;
            for (uint32_t x = 0; x < MCD_DFT_N; x += 4u) {
                const svfloat32x4_t d    = svld4_f32(pg_act, prow + x);
                const size_t        base = (size_t)(y * MCD_DFT_N + x) * lanes;
                const float*        wr   = &ctx->win[y * MCD_DFT_N + x];
                svst1_f32(pg, re + base + 0u * lanes, svmul_f32_x(pg_act, svget4_f32(d, 0), svdup_n_f32(wr[0])));
                svst1_f32(pg, re + base + 1u * lanes, svmul_f32_x(pg_act, svget4_f32(d, 1), svdup_n_f32(wr[1])));
                svst1_f32(pg, re + base + 2u * lanes, svmul_f32_x(pg_act, svget4_f32(d, 2), svdup_n_f32(wr[2])));
                svst1_f32(pg, re + base + 3u * lanes, svmul_f32_x(pg_act, svget4_f32(d, 3), svdup_n_f32(wr[3])));
                svst1_f32(pg, im + base + 0u * lanes, zero);
                svst1_f32(pg, im + base + 1u * lanes, zero);
                svst1_f32(pg, im + base + 2u * lanes, zero);
                svst1_f32(pg, im + base + 3u * lanes, zero);
            }
        }
    } else {
        const svint32_t lane_idx = svindex_s32(0, st);
        for (uint32_t y = 0; y < MCD_DFT_N; y++) {
            const float* prow = pad + (size_t)(by + (int32_t)y) * pdw + bx;
            for (uint32_t x = 0; x < MCD_DFT_N; x++) {
                const svfloat32_t src  = svld1_gather_s32index_f32(pg_act, prow + x, lane_idx);
                const svfloat32_t v    = svmul_f32_x(pg_act, src, svdup_n_f32(ctx->win[y * MCD_DFT_N + x]));
                const size_t      slot = (size_t)(y * MCD_DFT_N + x) * lanes;
                svst1_f32(pg, re + slot, v);
                svst1_f32(pg, im + slot, zero);
            }
        }
    }

    mcd_fft2d_sve(re, im, ctx, 0, lanes, pg);

    if (!ctx->bypass) {
        const bool        zm  = ctx->zmean && (ctx->wfre[0] != 0.0f);
        const svfloat32_t eps = svdup_n_f32(MCD_SVE_DFT_EPS);
        const svfloat32_t one = svdup_n_f32(1.0f);
        const int32_t     ft  = ctx->filter_type;

        if (ft == 0 && !zm) {
            for (uint32_t k = 0; k < MCD_DFT_N2; k++) {
                const size_t      slot = (size_t)k * lanes;
                const svfloat32_t real = svld1_f32(pg, re + slot);
                const svfloat32_t imag = svld1_f32(pg, im + slot);
                const svfloat32_t psd  = svadd_f32_x(pg, svmul_f32_x(pg, real, real), svmul_f32_x(pg, imag, imag));
                const svfloat32_t num  = svsub_f32_x(pg, psd, svdup_n_f32(ctx->sigma2[k]));
                const svfloat32_t div  = svdiv_f32_x(pg, num, svadd_f32_x(pg, psd, eps));
                const svfloat32_t mult = svsel_f32(svcmpgt_f32(pg, num, zero), div, zero);
                svst1_f32(pg, re + slot, svmul_f32_x(pg, real, mult));
                svst1_f32(pg, im + slot, svmul_f32_x(pg, imag, mult));
            }
        } else if (ft == 0) {
            const svfloat32_t gf = svdiv_f32_x(pg, svld1_f32(pg, re), svdup_n_f32(ctx->wfre[0]));
            for (uint32_t k = 0; k < MCD_DFT_N2; k++) {
                const size_t      slot = (size_t)k * lanes;
                const svfloat32_t wr   = svmul_f32_x(pg, gf, svdup_n_f32(ctx->wfre[k]));
                const svfloat32_t wi   = svmul_f32_x(pg, gf, svdup_n_f32(ctx->wfim[k]));
                const svfloat32_t real = svsub_f32_x(pg, svld1_f32(pg, re + slot), wr);
                const svfloat32_t imag = svsub_f32_x(pg, svld1_f32(pg, im + slot), wi);
                const svfloat32_t psd  = svadd_f32_x(pg, svmul_f32_x(pg, real, real), svmul_f32_x(pg, imag, imag));
                const svfloat32_t num  = svsub_f32_x(pg, psd, svdup_n_f32(ctx->sigma2[k]));
                const svfloat32_t div  = svdiv_f32_x(pg, num, svadd_f32_x(pg, psd, eps));
                const svfloat32_t mult = svsel_f32(svcmpgt_f32(pg, num, zero), div, zero);
                svst1_f32(pg, re + slot, svadd_f32_x(pg, svmul_f32_x(pg, real, mult), wr));
                svst1_f32(pg, im + slot, svadd_f32_x(pg, svmul_f32_x(pg, imag, mult), wi));
            }
        } else {
            const svfloat32_t gf    = zm ? svdiv_f32_x(pg, svld1_f32(pg, re), svdup_n_f32(ctx->wfre[0])) : zero;
            const svfloat32_t vsig2 = svdup_n_f32(ctx->sigma2_s);
            const svfloat32_t vpmin = svdup_n_f32(ctx->pmin_s);
            const svfloat32_t vpmax = svdup_n_f32(ctx->pmax_s);

            for (uint32_t k = 0; k < MCD_DFT_N2; k++) {
                const size_t      slot = (size_t)k * lanes;
                const svfloat32_t wr   = zm ? svmul_f32_x(pg, gf, svdup_n_f32(ctx->wfre[k])) : zero;
                const svfloat32_t wi   = zm ? svmul_f32_x(pg, gf, svdup_n_f32(ctx->wfim[k])) : zero;
                const svfloat32_t real = svsub_f32_x(pg, svld1_f32(pg, re + slot), wr);
                const svfloat32_t imag = svsub_f32_x(pg, svld1_f32(pg, im + slot), wi);
                const svfloat32_t vsig = svdup_n_f32(ctx->sigma2[k]);
                svfloat32_t       mult = one;

                if (ft == 2) {
                    mult = vsig;
                } else {
                    const svfloat32_t psd = svadd_f32_x(pg, svmul_f32_x(pg, real, real), svmul_f32_x(pg, imag, imag));
                    if (ft == 1) {
                        mult = svsel_f32(svcmplt_f32(pg, psd, vsig), zero, one);
                    } else if (ft == 3) {
                        const svbool_t ge = svcmpge_f32(pg, psd, vpmin);
                        const svbool_t le = svcmple_f32(pg, psd, vpmax);
                        mult              = svsel_f32(svand_b_z(pg, ge, le), vsig, vsig2);
                    } else if (ft == 4) {
                        const svfloat32_t den = svadd_f32_x(
                            pg, svmul_f32_x(pg, svadd_f32_x(pg, psd, vpmin), svadd_f32_x(pg, psd, vpmax)), eps);
                        const svfloat32_t ratio = svmul_f32_x(pg, psd, svdiv_f32_x(pg, vpmax, den));
                        mult = svmul_f32_x(pg, vsig, svsqrt_f32_x(pg, svmaxnm_f32_x(pg, ratio, zero)));
                    } else if (ft == 6) {
                        const svfloat32_t num = svsub_f32_x(pg, psd, vsig);
                        const svfloat32_t div = svdiv_f32_x(pg, num, svadd_f32_x(pg, psd, eps));
                        mult                  = svsel_f32(
                            svcmpgt_f32(pg, num, zero), svsqrt_f32_x(pg, svmaxnm_f32_x(pg, div, zero)), zero);
                    } else if (ft == 5) {
                        float num_a[MCD_SVE_DFT_MAX_LANES], den_a[MCD_SVE_DFT_MAX_LANES], out_a[MCD_SVE_DFT_MAX_LANES];
                        svst1_f32(pg, num_a, svsub_f32_x(pg, psd, vsig));
                        svst1_f32(pg, den_a, svadd_f32_x(pg, psd, eps));
                        for (uint32_t lane = 0; lane < lanes; ++lane) {
                            out_a[lane] = (num_a[lane] > 0.0f) ? powf(num_a[lane] / den_a[lane], ctx->pmin_s) : 0.0f;
                        }
                        mult = svld1_f32(pg, out_a);
                    }
                }
                svst1_f32(pg, re + slot, svadd_f32_x(pg, svmul_f32_x(pg, real, mult), wr));
                svst1_f32(pg, im + slot, svadd_f32_x(pg, svmul_f32_x(pg, imag, mult), wi));
            }
        }
    }

    mcd_fft2d_sve(re, im, ctx, 1, lanes, pg);

    const int32_t ox0 = bx - off_x;
    if (st == 4 && ox0 >= 0 && ox0 + (int32_t)(4u * (active - 1u) + MCD_DFT_N) <= (int32_t)w) {
        const svbool_t pg4 = svwhilelt_b32(0u, 4u);
        float          qtmp[4][4u * MCD_SVE_DFT_MAX_LANES];
        for (uint32_t y = 0; y < MCD_DFT_N; y++) {
            const int32_t oy = by + (int32_t)y - off_y;
            if (oy < (int32_t)y_start || oy >= (int32_t)y_end) {
                continue;
            }
            for (uint32_t q = 0; q < 4u; q++) {
                const uint32_t    x0   = q * 4u;
                const size_t      base = (size_t)(y * MCD_DFT_N + x0) * lanes;
                const float*      wr   = &ctx->win[y * MCD_DFT_N + x0];
                const svfloat32_t v0   = svmul_f32_x(
                    pg_act, svld1_f32(pg_act, re + base + 0u * lanes), svdup_n_f32(wr[0]));
                const svfloat32_t v1 = svmul_f32_x(
                    pg_act, svld1_f32(pg_act, re + base + 1u * lanes), svdup_n_f32(wr[1]));
                const svfloat32_t v2 = svmul_f32_x(
                    pg_act, svld1_f32(pg_act, re + base + 2u * lanes), svdup_n_f32(wr[2]));
                const svfloat32_t v3 = svmul_f32_x(
                    pg_act, svld1_f32(pg_act, re + base + 3u * lanes), svdup_n_f32(wr[3]));
                svst4_f32(pg_act, qtmp[q], svcreate4_f32(v0, v1, v2, v3));
            }
            float* ar = acc + (size_t)oy * w + ox0;
            for (uint32_t b = 0; b < active; b++) {
                float* const dst4 = ar + 4u * b;
                for (uint32_t q = 0; q < 4u; q++) {
                    const svfloat32_t cur = svld1_f32(pg4, dst4 + q * 4u);
                    const svfloat32_t add = svld1_f32(pg4, &qtmp[q][4u * b]);
                    svst1_f32(pg4, dst4 + q * 4u, svadd_f32_x(pg4, cur, add));
                }
            }
        }
    } else {
        for (uint32_t b = 0; b < active; b++) {
            const int32_t obx = bx + st * (int32_t)b;
            for (uint32_t y = 0; y < MCD_DFT_N; y++) {
                const int32_t oy = by + (int32_t)y - off_y;
                if (oy < (int32_t)y_start || oy >= (int32_t)y_end) {
                    continue;
                }
                float* ar = acc + (size_t)oy * w;
                for (uint32_t x = 0; x < MCD_DFT_N; x++) {
                    const int32_t ox = obx + (int32_t)x - off_x;
                    if (ox >= 0 && ox < (int32_t)w) {
                        const size_t slot = (size_t)(y * MCD_DFT_N + x) * lanes + b;
                        ar[ox] += re[slot] * ctx->win[y * MCD_DFT_N + x];
                    }
                }
            }
        }
    }
}

void svt_mcd_simd_dfttest_band_sve(const struct McdDftCtx* ctx, const float* pad, uint32_t pdw, uint32_t pw,
                                   uint32_t ph, int32_t off_x, int32_t off_y, uint32_t w, uint32_t y_start,
                                   uint32_t y_end, float* acc, float* fft_buf) {
    if (ctx->sbsize != MCD_DFT_N) {
        svt_mcd_simd_dfttest_band_c(ctx, pad, pdw, pw, ph, off_x, off_y, w, y_start, y_end, acc, fft_buf);
        return;
    }
    const uint32_t lanes  = mcd_sve_dft_lanes();
    const int32_t  st     = ctx->step;
    const int32_t  min_by = (int32_t)y_start + off_y - (MCD_DFT_N - 1);
    const uint32_t by_lo  = (min_by <= 0) ? 0u : (uint32_t)(((min_by + st - 1) / st) * st);
    const int32_t  max_by = (int32_t)y_end + off_y;
    float*         re     = fft_buf;
    float*         im     = fft_buf + (size_t)MCD_DFT_N2 * lanes;

    for (uint32_t by = by_lo; (int32_t)by < max_by && by + MCD_DFT_N <= ph; by += (uint32_t)st) {
        for (uint32_t bx = 0; bx + MCD_DFT_N <= pw;) {
            uint32_t active = 0;
            while (active < lanes && bx + (uint32_t)st * active + MCD_DFT_N <= pw) {
                active++;
            }
            mcd_dfttest_group_sve(
                ctx, pad, pdw, (int32_t)bx, (int32_t)by, off_x, off_y, active, lanes, w, y_start, y_end, acc, re, im);
            bx += (uint32_t)st * active;
        }
    }
}

int svt_mcd_simd_dfttest_plane_with_ctx_sve(const struct McdDftCtx* ctx, const McdPlane* src, McdPlane* dst,
                                            uint32_t bitdepth) {
    if (!ctx || !src || !dst || !src->data || (bitdepth != 8 && bitdepth != 10 && bitdepth != 12) ||
        src->highbd != (bitdepth > 8)) {
        return MCD_ERR_PARAM;
    }
    if (ctx->sbsize != MCD_DFT_N) {
        return svt_mcd_simd_dfttest_plane_with_ctx_c(ctx, src, dst, bitdepth);
    }
    const uint32_t w = src->w;
    const uint32_t h = src->h;
    if (w == 0 || h == 0 || src->stride < w || w > INT32_MAX || h > INT32_MAX) {
        return MCD_ERR_PARAM;
    }

    const uint32_t pmax      = (1u << bitdepth) - 1;
    const float    iscale    = 1.0f / (float)(1u << (bitdepth - 8));
    const float    oscale    = (float)(1u << (bitdepth - 8));
    const size_t   elem_size = src->highbd ? sizeof(uint16_t) : sizeof(uint8_t);
    if ((size_t)w > SIZE_MAX / h / elem_size) {
        return MCD_ERR_NOMEM;
    }

    if (!dst->data) {
        dst->data = malloc((size_t)w * h * elem_size);
        if (!dst->data) {
            return MCD_ERR_NOMEM;
        }
        dst->w      = w;
        dst->h      = h;
        dst->stride = w;
        dst->highbd = src->highbd;
    } else if (dst->w != w || dst->h != h || dst->stride < w || dst->highbd != src->highbd) {
        return MCD_ERR_PARAM;
    }

    const uint32_t lanes  = mcd_sve_dft_lanes();
    const int32_t  st     = ctx->step;
    const uint32_t margin = (uint32_t)(((MCD_DFT_N - st) > st) ? (MCD_DFT_N - st) : st);
    const uint32_t rem_w  = w % MCD_DFT_N;
    const uint32_t rem_h  = h % MCD_DFT_N;
    const uint32_t pw     = w + (rem_w ? MCD_DFT_N - rem_w : 0u) + 2u * margin;
    const uint32_t ph     = h + (rem_h ? MCD_DFT_N - rem_h : 0u) + 2u * margin;
    const int32_t  off_x  = (int32_t)((pw - w) / 2u);
    const int32_t  off_y  = (int32_t)((ph - h) / 2u);
    const uint32_t pdw    = pw + (uint32_t)st * (lanes - 1u);
    if ((size_t)pdw > SIZE_MAX / ph / sizeof(float)) {
        return MCD_ERR_NOMEM;
    }

    McdDftScratch* sc = svt_mcd_dft_scratch_acquire(ctx, pdw, ph, w, h, 2u * MCD_DFT_N2 * lanes);
    if (!sc) {
        return MCD_ERR_NOMEM;
    }
    int32_t* xmap    = sc->xmap;
    int32_t* ymap    = sc->ymap;
    float*   pad     = sc->pad;
    float*   acc     = sc->acc;
    float*   scratch = sc->fft;

    for (uint32_t x = 0; x < pdw; x++) {
        xmap[x] = mcd_sve_dft_mirror((int32_t)x - off_x, w);
    }
    for (uint32_t y = 0; y < ph; y++) {
        ymap[y] = mcd_sve_dft_mirror((int32_t)y - off_y, h);
    }

    const svfloat32_t viscale = svdup_n_f32(iscale);
    const uint32_t    vl32    = (uint32_t)svcntw();
    const uint32_t    ux0     = (uint32_t)off_x;
    const uint32_t    ux1     = ux0 + w;

    for (uint32_t y = 0; y < ph; y++) {
        const size_t srow = (size_t)ymap[y] * src->stride;
        float*       prow = pad + (size_t)y * pdw;
        if (src->highbd) {
            const uint16_t* s = (const uint16_t*)src->data + srow;
            uint32_t        x = 0;
            for (; x < ux0; x++) {
                prow[x] = (float)s[(uint32_t)xmap[x]] * iscale;
            }
            for (; x + vl32 <= ux1; x += vl32) {
                const svbool_t    pg = svptrue_b32();
                const svfloat32_t fv = svcvt_f32_u32_x(pg, svld1uh_u32(pg, s + (x - ux0)));
                svst1_f32(pg, prow + x, svmul_f32_x(pg, fv, viscale));
            }
            for (; x < ux1; x++) {
                prow[x] = (float)s[x - ux0] * iscale;
            }
            for (; x < pdw; x++) {
                prow[x] = (float)s[(uint32_t)xmap[x]] * iscale;
            }
        } else {
            const uint8_t* s = (const uint8_t*)src->data + srow;
            uint32_t       x = 0;
            for (; x < ux0; x++) {
                prow[x] = (float)s[(uint32_t)xmap[x]] * iscale;
            }
            for (; x + vl32 <= ux1; x += vl32) {
                const svbool_t    pg = svptrue_b32();
                const svfloat32_t fv = svcvt_f32_u32_x(pg, svld1ub_u32(pg, s + (x - ux0)));
                svst1_f32(pg, prow + x, svmul_f32_x(pg, fv, viscale));
            }
            for (; x < ux1; x++) {
                prow[x] = (float)s[x - ux0] * iscale;
            }
            for (; x < pdw; x++) {
                prow[x] = (float)s[(uint32_t)xmap[x]] * iscale;
            }
        }
    }

    {
        float* re = scratch;
        float* im = scratch + (size_t)MCD_DFT_N2 * lanes;
        for (uint32_t by = 0; by + MCD_DFT_N <= ph; by += (uint32_t)st) {
            for (uint32_t bx = 0; bx + MCD_DFT_N <= pw;) {
                uint32_t active = 0;
                while (active < lanes && bx + (uint32_t)st * active + MCD_DFT_N <= pw) {
                    active++;
                }
                mcd_dfttest_group_sve(
                    ctx, pad, pdw, (int32_t)bx, (int32_t)by, off_x, off_y, active, lanes, w, 0u, h, acc, re, im);
                bx += (uint32_t)st * active;
            }
        }
    }

    const svfloat32_t voscale = svdup_n_f32(oscale);
    const svfloat32_t vhalf   = svdup_n_f32(0.5f);
    const svint32_t   vzero   = svdup_n_s32(0);
    const svint32_t   vpmax   = svdup_n_s32((int32_t)pmax);

    if (dst->highbd) {
        uint16_t* d = (uint16_t*)dst->data;
        for (uint32_t y = 0; y < h; y++) {
            uint16_t*    dr = d + (size_t)y * dst->stride;
            const float* ar = acc + (size_t)y * w;
            for (uint32_t x = 0; x < w; x += vl32) {
                const svbool_t    pg = svwhilelt_b32(x, w);
                const svfloat32_t f  = svadd_f32_x(pg, svmul_f32_x(pg, svld1_f32(pg, ar + x), voscale), vhalf);
                const svint32_t   iv = svmax_s32_x(pg, vzero, svmin_s32_x(pg, vpmax, svcvt_s32_f32_x(pg, f)));
                svst1h_s32(pg, (int16_t*)(void*)(dr + x), iv);
            }
        }
    } else {
        uint8_t* d = (uint8_t*)dst->data;
        for (uint32_t y = 0; y < h; y++) {
            uint8_t*     dr = d + (size_t)y * dst->stride;
            const float* ar = acc + (size_t)y * w;
            for (uint32_t x = 0; x < w; x += vl32) {
                const svbool_t    pg = svwhilelt_b32(x, w);
                const svfloat32_t f  = svadd_f32_x(pg, svmul_f32_x(pg, svld1_f32(pg, ar + x), voscale), vhalf);
                const svint32_t   iv = svmax_s32_x(pg, vzero, svmin_s32_x(pg, vpmax, svcvt_s32_f32_x(pg, f)));
                svst1b_s32(pg, (int8_t*)(void*)(dr + x), iv);
            }
        }
    }

    svt_mcd_dft_scratch_release(ctx, sc);
    return MCD_SUCCESS;
}
#endif // HAVE_SVE
