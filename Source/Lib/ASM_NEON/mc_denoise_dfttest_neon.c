/*
 * Copyright (c) 2022-2025, AmusementClub (vs-dfttest2)
 * Copyright (c) 2026, Uranite
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */
// bit-exact vs-dfttest2 4-block NEON kernel; compiled with -ffp-contract=off (no FMA)
#include <arm_neon.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#include "mc_denoise.h"
#include "mc_denoise_simd.h"
#include "mc_denoise_dfttest_ctx.h"
#include "common_dsp_rtcd.h"

#define MCD_NEON_DFT_EPS (1e-15f)
#define MCD_NEON_DFT_LANES 4

static int32_t mcd_neon_dft_mirror(int32_t i, uint32_t w) {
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

static inline void mcd_fft16_butterfly_neon(float32x4_t* ar, float32x4_t* ai, float32x4_t* br, float32x4_t* bi,
                                            const float32x4_t wr, const float32x4_t wi) {
    const float32x4_t tr  = vsubq_f32(vmulq_f32(*br, wr), vmulq_f32(*bi, wi));
    const float32x4_t ti  = vaddq_f32(vmulq_f32(*br, wi), vmulq_f32(*bi, wr));
    const float32x4_t a0r = *ar;
    const float32x4_t a0i = *ai;
    *ar                   = vaddq_f32(a0r, tr);
    *ai                   = vaddq_f32(a0i, ti);
    *br                   = vsubq_f32(a0r, tr);
    *bi                   = vsubq_f32(a0i, ti);
}

static inline void mcd_fft16_neon(float* re, float* im, const struct McdDftCtx* ctx, int inverse, uint32_t stride) {
    const float       sgn = inverse ? -1.0f : 1.0f;
    const float32x4_t wr0 = vdupq_n_f32(ctx->twr[0]);
    const float32x4_t wi0 = vdupq_n_f32(sgn * ctx->twi[0]);
    const float32x4_t wr4 = vdupq_n_f32(ctx->twr[4]);
    const float32x4_t wi4 = vdupq_n_f32(sgn * ctx->twi[4]);
    float             tmp_re[MCD_DFT_N * MCD_NEON_DFT_LANES];
    float             tmp_im[MCD_DFT_N * MCD_NEON_DFT_LANES];

    for (uint32_t g = 0; g < 4u; ++g) {
        const uint32_t i0 = ctx->brev[4u * g + 0u];
        const uint32_t i1 = ctx->brev[4u * g + 1u];
        const uint32_t i2 = ctx->brev[4u * g + 2u];
        const uint32_t i3 = ctx->brev[4u * g + 3u];
        float32x4_t    r0 = vld1q_f32(re + i0 * stride);
        float32x4_t    r1 = vld1q_f32(re + i1 * stride);
        float32x4_t    r2 = vld1q_f32(re + i2 * stride);
        float32x4_t    r3 = vld1q_f32(re + i3 * stride);
        float32x4_t    x0 = vld1q_f32(im + i0 * stride);
        float32x4_t    x1 = vld1q_f32(im + i1 * stride);
        float32x4_t    x2 = vld1q_f32(im + i2 * stride);
        float32x4_t    x3 = vld1q_f32(im + i3 * stride);

        mcd_fft16_butterfly_neon(&r0, &x0, &r1, &x1, wr0, wi0);
        mcd_fft16_butterfly_neon(&r2, &x2, &r3, &x3, wr0, wi0);
        mcd_fft16_butterfly_neon(&r0, &x0, &r2, &x2, wr0, wi0);
        mcd_fft16_butterfly_neon(&r1, &x1, &r3, &x3, wr4, wi4);

        vst1q_f32(tmp_re + (4u * g + 0u) * MCD_NEON_DFT_LANES, r0);
        vst1q_f32(tmp_re + (4u * g + 1u) * MCD_NEON_DFT_LANES, r1);
        vst1q_f32(tmp_re + (4u * g + 2u) * MCD_NEON_DFT_LANES, r2);
        vst1q_f32(tmp_re + (4u * g + 3u) * MCD_NEON_DFT_LANES, r3);
        vst1q_f32(tmp_im + (4u * g + 0u) * MCD_NEON_DFT_LANES, x0);
        vst1q_f32(tmp_im + (4u * g + 1u) * MCD_NEON_DFT_LANES, x1);
        vst1q_f32(tmp_im + (4u * g + 2u) * MCD_NEON_DFT_LANES, x2);
        vst1q_f32(tmp_im + (4u * g + 3u) * MCD_NEON_DFT_LANES, x3);
    }

    for (uint32_t k = 0; k < 4u; ++k) {
        float32x4_t       r0  = vld1q_f32(tmp_re + (k + 0u) * MCD_NEON_DFT_LANES);
        float32x4_t       r1  = vld1q_f32(tmp_re + (k + 4u) * MCD_NEON_DFT_LANES);
        float32x4_t       r2  = vld1q_f32(tmp_re + (k + 8u) * MCD_NEON_DFT_LANES);
        float32x4_t       r3  = vld1q_f32(tmp_re + (k + 12u) * MCD_NEON_DFT_LANES);
        float32x4_t       x0  = vld1q_f32(tmp_im + (k + 0u) * MCD_NEON_DFT_LANES);
        float32x4_t       x1  = vld1q_f32(tmp_im + (k + 4u) * MCD_NEON_DFT_LANES);
        float32x4_t       x2  = vld1q_f32(tmp_im + (k + 8u) * MCD_NEON_DFT_LANES);
        float32x4_t       x3  = vld1q_f32(tmp_im + (k + 12u) * MCD_NEON_DFT_LANES);
        const float32x4_t wr2 = vdupq_n_f32(ctx->twr[k * 2u]);
        const float32x4_t wi2 = vdupq_n_f32(sgn * ctx->twi[k * 2u]);
        const float32x4_t wr1 = vdupq_n_f32(ctx->twr[k]);
        const float32x4_t wi1 = vdupq_n_f32(sgn * ctx->twi[k]);
        const float32x4_t wr5 = vdupq_n_f32(ctx->twr[k + 4u]);
        const float32x4_t wi5 = vdupq_n_f32(sgn * ctx->twi[k + 4u]);

        mcd_fft16_butterfly_neon(&r0, &x0, &r1, &x1, wr2, wi2);
        mcd_fft16_butterfly_neon(&r2, &x2, &r3, &x3, wr2, wi2);
        mcd_fft16_butterfly_neon(&r0, &x0, &r2, &x2, wr1, wi1);
        mcd_fft16_butterfly_neon(&r1, &x1, &r3, &x3, wr5, wi5);

        vst1q_f32(re + (k + 0u) * stride, r0);
        vst1q_f32(re + (k + 4u) * stride, r1);
        vst1q_f32(re + (k + 8u) * stride, r2);
        vst1q_f32(re + (k + 12u) * stride, r3);
        vst1q_f32(im + (k + 0u) * stride, x0);
        vst1q_f32(im + (k + 4u) * stride, x1);
        vst1q_f32(im + (k + 8u) * stride, x2);
        vst1q_f32(im + (k + 12u) * stride, x3);
    }
}

static inline void mcd_fft2d_neon(float* re, float* im, const struct McdDftCtx* ctx, int inverse) {
    for (uint32_t y = 0; y < MCD_DFT_N; y++) {
        mcd_fft16_neon(re + y * MCD_DFT_N * MCD_NEON_DFT_LANES,
                       im + y * MCD_DFT_N * MCD_NEON_DFT_LANES,
                       ctx,
                       inverse,
                       MCD_NEON_DFT_LANES);
    }
    for (uint32_t x = 0; x < MCD_DFT_N; x++) {
        mcd_fft16_neon(
            re + x * MCD_NEON_DFT_LANES, im + x * MCD_NEON_DFT_LANES, ctx, inverse, MCD_DFT_N * MCD_NEON_DFT_LANES);
    }
}

static inline void mcd_transpose4x4_neon(float32x4_t c0, float32x4_t c1, float32x4_t c2, float32x4_t c3,
                                         float32x4_t out[4]) {
    const float32x4_t p0 = vtrn1q_f32(c0, c1);
    const float32x4_t p1 = vtrn2q_f32(c0, c1);
    const float32x4_t p2 = vtrn1q_f32(c2, c3);
    const float32x4_t p3 = vtrn2q_f32(c2, c3);
    out[0]               = vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(p0), vreinterpretq_f64_f32(p2)));
    out[1]               = vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(p1), vreinterpretq_f64_f32(p3)));
    out[2]               = vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(p0), vreinterpretq_f64_f32(p2)));
    out[3]               = vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(p1), vreinterpretq_f64_f32(p3)));
}

static void mcd_dfttest_group_neon(const struct McdDftCtx* ctx, const float* pad, uint32_t pdw, int32_t bx, int32_t by,
                                   int32_t off_x, int32_t off_y, uint32_t active, uint32_t w, uint32_t y_start,
                                   uint32_t y_end, float* acc, float* re, float* im) {
    const int32_t st = ctx->step;
    if (st == 4 && active == MCD_NEON_DFT_LANES) {
        const float32x4_t z = vdupq_n_f32(0.0f);
        for (uint32_t y = 0; y < MCD_DFT_N; y++) {
            const float* prow = pad + (size_t)(by + (int32_t)y) * pdw + bx;
            const float* wrow = ctx->win + y * MCD_DFT_N;
            float*       rrow = re + (size_t)(y * MCD_DFT_N) * MCD_NEON_DFT_LANES;
            float*       irow = im + (size_t)(y * MCD_DFT_N) * MCD_NEON_DFT_LANES;
            for (uint32_t q = 0; q < 4u; q++) {
                const uint32_t      x = q * 4u;
                const float32x4x4_t d = vld4q_f32(prow + x);
                vst1q_f32(rrow + (x + 0u) * MCD_NEON_DFT_LANES, vmulq_f32(d.val[0], vdupq_n_f32(wrow[x + 0u])));
                vst1q_f32(rrow + (x + 1u) * MCD_NEON_DFT_LANES, vmulq_f32(d.val[1], vdupq_n_f32(wrow[x + 1u])));
                vst1q_f32(rrow + (x + 2u) * MCD_NEON_DFT_LANES, vmulq_f32(d.val[2], vdupq_n_f32(wrow[x + 2u])));
                vst1q_f32(rrow + (x + 3u) * MCD_NEON_DFT_LANES, vmulq_f32(d.val[3], vdupq_n_f32(wrow[x + 3u])));
                vst1q_f32(irow + (x + 0u) * MCD_NEON_DFT_LANES, z);
                vst1q_f32(irow + (x + 1u) * MCD_NEON_DFT_LANES, z);
                vst1q_f32(irow + (x + 2u) * MCD_NEON_DFT_LANES, z);
                vst1q_f32(irow + (x + 3u) * MCD_NEON_DFT_LANES, z);
            }
        }
    } else {
        for (uint32_t y = 0; y < MCD_DFT_N; y++) {
            const float* prow = pad + (size_t)(by + (int32_t)y) * pdw + bx;
            for (uint32_t x = 0; x < MCD_DFT_N; x++) {
                const float*      p      = prow + x;
                const float       arr[4] = {p[0], p[st], p[2 * st], p[3 * st]};
                const float32x4_t v      = vmulq_f32(vld1q_f32(arr), vdupq_n_f32(ctx->win[y * MCD_DFT_N + x]));
                const size_t      slot   = (size_t)(y * MCD_DFT_N + x) * MCD_NEON_DFT_LANES;
                vst1q_f32(re + slot, v);
                vst1q_f32(im + slot, vdupq_n_f32(0.0f));
            }
        }
    }

    mcd_fft2d_neon(re, im, ctx, 0);

    if (!ctx->bypass) {
        const bool        zm    = ctx->zmean && (ctx->wfre[0] != 0.0f);
        const float32x4_t gf    = zm ? vdivq_f32(vld1q_f32(re), vdupq_n_f32(ctx->wfre[0])) : vdupq_n_f32(0.0f);
        const float32x4_t eps   = vdupq_n_f32(MCD_NEON_DFT_EPS);
        const float32x4_t zero  = vdupq_n_f32(0.0f);
        const float32x4_t one   = vdupq_n_f32(1.0f);
        const float32x4_t vsig2 = vdupq_n_f32(ctx->sigma2_s);
        const float32x4_t vpmin = vdupq_n_f32(ctx->pmin_s);
        const float32x4_t vpmax = vdupq_n_f32(ctx->pmax_s);
        const int32_t     ft    = ctx->filter_type;

        if (ft == 0 && zm) {
            for (uint32_t k = 0; k < MCD_DFT_N2; k++) {
                const size_t      slot = (size_t)k * MCD_NEON_DFT_LANES;
                const float32x4_t wr   = vmulq_f32(gf, vdupq_n_f32(ctx->wfre[k]));
                const float32x4_t wi   = vmulq_f32(gf, vdupq_n_f32(ctx->wfim[k]));
                const float32x4_t real = vsubq_f32(vld1q_f32(re + slot), wr);
                const float32x4_t imag = vsubq_f32(vld1q_f32(im + slot), wi);
                const float32x4_t vsig = vdupq_n_f32(ctx->sigma2[k]);
                const float32x4_t psd  = vaddq_f32(vmulq_f32(real, real), vmulq_f32(imag, imag));
                const float32x4_t num  = vsubq_f32(psd, vsig);
                const float32x4_t div  = vdivq_f32(num, vaddq_f32(psd, eps));
                const float32x4_t mult = vbslq_f32(vcgtq_f32(num, zero), div, zero);
                vst1q_f32(re + slot, vaddq_f32(vmulq_f32(real, mult), wr));
                vst1q_f32(im + slot, vaddq_f32(vmulq_f32(imag, mult), wi));
            }
        } else if (ft == 0) {
            for (uint32_t k = 0; k < MCD_DFT_N2; k++) {
                const size_t      slot = (size_t)k * MCD_NEON_DFT_LANES;
                const float32x4_t real = vld1q_f32(re + slot);
                const float32x4_t imag = vld1q_f32(im + slot);
                const float32x4_t vsig = vdupq_n_f32(ctx->sigma2[k]);
                const float32x4_t psd  = vaddq_f32(vmulq_f32(real, real), vmulq_f32(imag, imag));
                const float32x4_t num  = vsubq_f32(psd, vsig);
                const float32x4_t div  = vdivq_f32(num, vaddq_f32(psd, eps));
                const float32x4_t mult = vbslq_f32(vcgtq_f32(num, zero), div, zero);
                vst1q_f32(re + slot, vmulq_f32(real, mult));
                vst1q_f32(im + slot, vmulq_f32(imag, mult));
            }
        } else {
            for (uint32_t k = 0; k < MCD_DFT_N2; k++) {
                const size_t      slot = (size_t)k * MCD_NEON_DFT_LANES;
                const float32x4_t wr   = zm ? vmulq_f32(gf, vdupq_n_f32(ctx->wfre[k])) : zero;
                const float32x4_t wi   = zm ? vmulq_f32(gf, vdupq_n_f32(ctx->wfim[k])) : zero;
                const float32x4_t real = vsubq_f32(vld1q_f32(re + slot), wr);
                const float32x4_t imag = vsubq_f32(vld1q_f32(im + slot), wi);
                const float32x4_t vsig = vdupq_n_f32(ctx->sigma2[k]);
                float32x4_t       mult = one;

                if (ft == 2) {
                    mult = vsig;
                } else {
                    const float32x4_t psd = vaddq_f32(vmulq_f32(real, real), vmulq_f32(imag, imag));
                    if (ft == 1) {
                        mult = vbslq_f32(vcltq_f32(psd, vsig), zero, one);
                    } else if (ft == 3) {
                        const uint32x4_t ge = vcgeq_f32(psd, vpmin);
                        const uint32x4_t le = vcleq_f32(psd, vpmax);
                        mult                = vbslq_f32(vandq_u32(ge, le), vsig, vsig2);
                    } else if (ft == 4) {
                        const float32x4_t den = vaddq_f32(vmulq_f32(vaddq_f32(psd, vpmin), vaddq_f32(psd, vpmax)), eps);
                        const float32x4_t ratio = vmulq_f32(psd, vdivq_f32(vpmax, den));
                        mult                    = vmulq_f32(vsig, vsqrtq_f32(vmaxnmq_f32(ratio, zero)));
                    } else if (ft == 6) {
                        const float32x4_t num = vsubq_f32(psd, vsig);
                        const float32x4_t div = vdivq_f32(num, vaddq_f32(psd, eps));
                        mult = vbslq_f32(vcgtq_f32(num, zero), vsqrtq_f32(vmaxnmq_f32(div, zero)), zero);
                    } else if (ft == 5) {
                        float num_a[4], den_a[4], out_a[4];
                        vst1q_f32(num_a, vsubq_f32(psd, vsig));
                        vst1q_f32(den_a, vaddq_f32(psd, eps));
                        for (int lane = 0; lane < 4; ++lane) {
                            out_a[lane] = (num_a[lane] > 0.0f) ? powf(num_a[lane] / den_a[lane], ctx->pmin_s) : 0.0f;
                        }
                        mult = vld1q_f32(out_a);
                    }
                }
                vst1q_f32(re + slot, vaddq_f32(vmulq_f32(real, mult), wr));
                vst1q_f32(im + slot, vaddq_f32(vmulq_f32(imag, mult), wi));
            }
        }
    }

    mcd_fft2d_neon(re, im, ctx, 1);

    const int32_t ox0 = bx - off_x;
    if (st == 4 && ox0 >= 0 && ox0 + (int32_t)(4u * (active - 1u) + MCD_DFT_N) <= (int32_t)w) {
        for (uint32_t y = 0; y < MCD_DFT_N; y++) {
            const int32_t oy = by + (int32_t)y - off_y;
            if (oy < (int32_t)y_start || oy >= (int32_t)y_end) {
                continue;
            }
            const float* wrow = ctx->win + y * MCD_DFT_N;
            const float* rrow = re + (size_t)(y * MCD_DFT_N) * MCD_NEON_DFT_LANES;
            float*       ar   = acc + (size_t)oy * w;
            float32x4_t  q0[4], q1[4], q2[4], q3[4];

            mcd_transpose4x4_neon(vmulq_f32(vld1q_f32(rrow + 0u * MCD_NEON_DFT_LANES), vdupq_n_f32(wrow[0])),
                                  vmulq_f32(vld1q_f32(rrow + 1u * MCD_NEON_DFT_LANES), vdupq_n_f32(wrow[1])),
                                  vmulq_f32(vld1q_f32(rrow + 2u * MCD_NEON_DFT_LANES), vdupq_n_f32(wrow[2])),
                                  vmulq_f32(vld1q_f32(rrow + 3u * MCD_NEON_DFT_LANES), vdupq_n_f32(wrow[3])),
                                  q0);
            mcd_transpose4x4_neon(vmulq_f32(vld1q_f32(rrow + 4u * MCD_NEON_DFT_LANES), vdupq_n_f32(wrow[4])),
                                  vmulq_f32(vld1q_f32(rrow + 5u * MCD_NEON_DFT_LANES), vdupq_n_f32(wrow[5])),
                                  vmulq_f32(vld1q_f32(rrow + 6u * MCD_NEON_DFT_LANES), vdupq_n_f32(wrow[6])),
                                  vmulq_f32(vld1q_f32(rrow + 7u * MCD_NEON_DFT_LANES), vdupq_n_f32(wrow[7])),
                                  q1);
            mcd_transpose4x4_neon(vmulq_f32(vld1q_f32(rrow + 8u * MCD_NEON_DFT_LANES), vdupq_n_f32(wrow[8])),
                                  vmulq_f32(vld1q_f32(rrow + 9u * MCD_NEON_DFT_LANES), vdupq_n_f32(wrow[9])),
                                  vmulq_f32(vld1q_f32(rrow + 10u * MCD_NEON_DFT_LANES), vdupq_n_f32(wrow[10])),
                                  vmulq_f32(vld1q_f32(rrow + 11u * MCD_NEON_DFT_LANES), vdupq_n_f32(wrow[11])),
                                  q2);
            mcd_transpose4x4_neon(vmulq_f32(vld1q_f32(rrow + 12u * MCD_NEON_DFT_LANES), vdupq_n_f32(wrow[12])),
                                  vmulq_f32(vld1q_f32(rrow + 13u * MCD_NEON_DFT_LANES), vdupq_n_f32(wrow[13])),
                                  vmulq_f32(vld1q_f32(rrow + 14u * MCD_NEON_DFT_LANES), vdupq_n_f32(wrow[14])),
                                  vmulq_f32(vld1q_f32(rrow + 15u * MCD_NEON_DFT_LANES), vdupq_n_f32(wrow[15])),
                                  q3);

            for (uint32_t b = 0; b < active; b++) {
                float* dst = ar + ox0 + 4u * b;
                vst1q_f32(dst + 0, vaddq_f32(vld1q_f32(dst + 0), q0[b]));
                vst1q_f32(dst + 4, vaddq_f32(vld1q_f32(dst + 4), q1[b]));
                vst1q_f32(dst + 8, vaddq_f32(vld1q_f32(dst + 8), q2[b]));
                vst1q_f32(dst + 12, vaddq_f32(vld1q_f32(dst + 12), q3[b]));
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
                        const size_t slot = (size_t)(y * MCD_DFT_N + x) * MCD_NEON_DFT_LANES + b;
                        ar[ox] += re[slot] * ctx->win[y * MCD_DFT_N + x];
                    }
                }
            }
        }
    }
}

void svt_mcd_simd_dfttest_band_neon(const struct McdDftCtx* ctx, const float* pad, uint32_t pdw, uint32_t pw,
                                    uint32_t ph, int32_t off_x, int32_t off_y, uint32_t w, uint32_t y_start,
                                    uint32_t y_end, float* acc, float* fft_buf) {
    if (ctx->sbsize != MCD_DFT_N) {
        svt_mcd_simd_dfttest_band_c(ctx, pad, pdw, pw, ph, off_x, off_y, w, y_start, y_end, acc, fft_buf);
        return;
    }
    const int32_t  st     = ctx->step;
    const int32_t  min_by = (int32_t)y_start + off_y - (MCD_DFT_N - 1);
    const uint32_t by_lo  = (min_by <= 0) ? 0u : (uint32_t)(((min_by + st - 1) / st) * st);
    const int32_t  max_by = (int32_t)y_end + off_y;
    float*         re     = fft_buf;
    float*         im     = fft_buf + (size_t)MCD_DFT_N2 * MCD_NEON_DFT_LANES;

    for (uint32_t by = by_lo; (int32_t)by < max_by && by + MCD_DFT_N <= ph; by += (uint32_t)st) {
        for (uint32_t bx = 0; bx + MCD_DFT_N <= pw;) {
            uint32_t active = 0;
            while (active < MCD_NEON_DFT_LANES && bx + (uint32_t)st * active + MCD_DFT_N <= pw) {
                active++;
            }
            mcd_dfttest_group_neon(
                ctx, pad, pdw, (int32_t)bx, (int32_t)by, off_x, off_y, active, w, y_start, y_end, acc, re, im);
            bx += (uint32_t)st * active;
        }
    }
}

int svt_mcd_simd_dfttest_plane_with_ctx_neon(const struct McdDftCtx* ctx, const McdPlane* src, McdPlane* dst,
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

    const int32_t  st     = ctx->step;
    const uint32_t margin = (uint32_t)(((MCD_DFT_N - st) > st) ? (MCD_DFT_N - st) : st);
    const uint32_t rem_w  = w % MCD_DFT_N;
    const uint32_t rem_h  = h % MCD_DFT_N;
    const uint32_t pw     = w + (rem_w ? MCD_DFT_N - rem_w : 0u) + 2u * margin;
    const uint32_t ph     = h + (rem_h ? MCD_DFT_N - rem_h : 0u) + 2u * margin;
    const int32_t  off_x  = (int32_t)((pw - w) / 2u);
    const int32_t  off_y  = (int32_t)((ph - h) / 2u);
    const uint32_t pdw    = pw + (uint32_t)st * (MCD_NEON_DFT_LANES - 1u);
    if ((size_t)pdw > SIZE_MAX / ph / sizeof(float)) {
        return MCD_ERR_NOMEM;
    }

    McdDftScratch* sc = svt_mcd_dft_scratch_acquire(ctx, pdw, ph, w, h, 2u * MCD_DFT_N2 * MCD_NEON_DFT_LANES);
    if (!sc) {
        return MCD_ERR_NOMEM;
    }
    int32_t* xmap    = sc->xmap;
    int32_t* ymap    = sc->ymap;
    float*   pad     = sc->pad;
    float*   acc     = sc->acc;
    float*   scratch = sc->fft;

    for (uint32_t x = 0; x < pdw; x++) {
        xmap[x] = mcd_neon_dft_mirror((int32_t)x - off_x, w);
    }
    for (uint32_t y = 0; y < ph; y++) {
        ymap[y] = mcd_neon_dft_mirror((int32_t)y - off_y, h);
    }

    const uint32_t ox    = (uint32_t)off_x;
    const uint32_t x_end = ox + w;
    for (uint32_t y = 0; y < ph; y++) {
        const size_t srow = (size_t)ymap[y] * src->stride;
        float*       prow = pad + (size_t)y * pdw;
        if (src->highbd) {
            const uint16_t* s = (const uint16_t*)src->data + srow;
            for (uint32_t x = 0; x < ox; x++) {
                prow[x] = (float)s[(uint32_t)xmap[x]] * iscale;
            }
            for (uint32_t x = 0; x < w; x++) {
                prow[ox + x] = (float)s[x] * iscale;
            }
            for (uint32_t x = x_end; x < pdw; x++) {
                prow[x] = (float)s[(uint32_t)xmap[x]] * iscale;
            }
        } else {
            const uint8_t* s = (const uint8_t*)src->data + srow;
            for (uint32_t x = 0; x < ox; x++) {
                prow[x] = (float)s[(uint32_t)xmap[x]] * iscale;
            }
            for (uint32_t x = 0; x < w; x++) {
                prow[ox + x] = (float)s[x] * iscale;
            }
            for (uint32_t x = x_end; x < pdw; x++) {
                prow[x] = (float)s[(uint32_t)xmap[x]] * iscale;
            }
        }
    }

    {
        float* re = scratch;
        float* im = scratch + (size_t)MCD_DFT_N2 * MCD_NEON_DFT_LANES;
        for (uint32_t by = 0; by + MCD_DFT_N <= ph; by += (uint32_t)st) {
            for (uint32_t bx = 0; bx + MCD_DFT_N <= pw;) {
                uint32_t active = 0;
                while (active < MCD_NEON_DFT_LANES && bx + (uint32_t)st * active + MCD_DFT_N <= pw) {
                    active++;
                }
                mcd_dfttest_group_neon(
                    ctx, pad, pdw, (int32_t)bx, (int32_t)by, off_x, off_y, active, w, 0u, h, acc, re, im);
                bx += (uint32_t)st * active;
            }
        }
    }

    const float32x4_t voscale = vdupq_n_f32(oscale);
    const float32x4_t vhalf   = vdupq_n_f32(0.5f);
    const int32x4_t   vzero   = vdupq_n_s32(0);
    const int32x4_t   vpmax   = vdupq_n_s32((int32_t)pmax);

    if (dst->highbd) {
        uint16_t* d = (uint16_t*)dst->data;
        for (uint32_t y = 0; y < h; y++) {
            uint16_t*    dr = d + (size_t)y * dst->stride;
            const float* ar = acc + (size_t)y * w;
            uint32_t     x  = 0;
            for (; x + 4u <= w; x += 4u) {
                const float32x4_t f  = vaddq_f32(vmulq_f32(vld1q_f32(ar + x), voscale), vhalf);
                const int32x4_t   iv = vmaxq_s32(vzero, vminq_s32(vpmax, vcvtq_s32_f32(f)));
                vst1_u16(dr + x, vmovn_u32(vreinterpretq_u32_s32(iv)));
            }
            for (; x < w; x++) {
                int32_t v = (int32_t)(ar[x] * oscale + 0.5f);
                if (v < 0) {
                    v = 0;
                } else if (v > (int32_t)pmax) {
                    v = (int32_t)pmax;
                }
                dr[x] = (uint16_t)v;
            }
        }
    } else {
        uint8_t* d = (uint8_t*)dst->data;
        for (uint32_t y = 0; y < h; y++) {
            uint8_t*     dr = d + (size_t)y * dst->stride;
            const float* ar = acc + (size_t)y * w;
            uint32_t     x  = 0;
            for (; x + 8u <= w; x += 8u) {
                const float32x4_t f0  = vaddq_f32(vmulq_f32(vld1q_f32(ar + x), voscale), vhalf);
                const float32x4_t f1  = vaddq_f32(vmulq_f32(vld1q_f32(ar + x + 4u), voscale), vhalf);
                const int32x4_t   iv0 = vmaxq_s32(vzero, vminq_s32(vpmax, vcvtq_s32_f32(f0)));
                const int32x4_t   iv1 = vmaxq_s32(vzero, vminq_s32(vpmax, vcvtq_s32_f32(f1)));
                const uint16x8_t  p16 = vcombine_u16(vmovn_u32(vreinterpretq_u32_s32(iv0)),
                                                     vmovn_u32(vreinterpretq_u32_s32(iv1)));
                vst1_u8(dr + x, vmovn_u16(p16));
            }
            for (; x < w; x++) {
                int32_t v = (int32_t)(ar[x] * oscale + 0.5f);
                if (v < 0) {
                    v = 0;
                } else if (v > (int32_t)pmax) {
                    v = (int32_t)pmax;
                }
                dr[x] = (uint8_t)v;
            }
        }
    }

    svt_mcd_dft_scratch_release(ctx, sc);
    return MCD_SUCCESS;
}
