/*
 * Copyright (c) 2022-2025, AmusementClub (vs-dfttest2)
 * Copyright (c) 2026, Uranite
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 */
// bit-exact vs-dfttest2 4-block kernel; -msse4.1 -ffp-contract=off
#include <smmintrin.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#include "mc_denoise.h"
#include "mc_denoise_simd.h"
#include "mc_denoise_dfttest_ctx.h"
#include "common_dsp_rtcd.h"

#define MCD_SSE41_DFT_EPS (1e-15f)
#define MCD_SSE41_DFT_LANES 4

static int32_t mcd_sse4_1_dft_mirror(int32_t i, uint32_t w) {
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

static inline void mcd_fft16_butterfly_sse4_1(__m128* ar, __m128* ai, __m128* br, __m128* bi, const __m128 wr,
                                              const __m128 wi) {
    const __m128 tr  = _mm_sub_ps(_mm_mul_ps(*br, wr), _mm_mul_ps(*bi, wi));
    const __m128 ti  = _mm_add_ps(_mm_mul_ps(*br, wi), _mm_mul_ps(*bi, wr));
    const __m128 a0r = *ar;
    const __m128 a0i = *ai;
    *ar              = _mm_add_ps(a0r, tr);
    *ai              = _mm_add_ps(a0i, ti);
    *br              = _mm_sub_ps(a0r, tr);
    *bi              = _mm_sub_ps(a0i, ti);
}

static inline void mcd_fft16_sse4_1(float* re, float* im, const struct McdDftCtx* ctx, int inverse, uint32_t stride) {
    const float  sgn = inverse ? -1.0f : 1.0f;
    const __m128 wr0 = _mm_set1_ps(ctx->twr[0]);
    const __m128 wi0 = _mm_set1_ps(sgn * ctx->twi[0]);
    const __m128 wr4 = _mm_set1_ps(ctx->twr[4]);
    const __m128 wi4 = _mm_set1_ps(sgn * ctx->twi[4]);
    float        tmp_re[MCD_DFT_N * MCD_SSE41_DFT_LANES];
    float        tmp_im[MCD_DFT_N * MCD_SSE41_DFT_LANES];

    for (uint32_t g = 0; g < 4u; ++g) {
        const uint32_t i0 = ctx->brev[4u * g + 0u];
        const uint32_t i1 = ctx->brev[4u * g + 1u];
        const uint32_t i2 = ctx->brev[4u * g + 2u];
        const uint32_t i3 = ctx->brev[4u * g + 3u];
        __m128         r0 = _mm_loadu_ps(re + i0 * stride);
        __m128         r1 = _mm_loadu_ps(re + i1 * stride);
        __m128         r2 = _mm_loadu_ps(re + i2 * stride);
        __m128         r3 = _mm_loadu_ps(re + i3 * stride);
        __m128         x0 = _mm_loadu_ps(im + i0 * stride);
        __m128         x1 = _mm_loadu_ps(im + i1 * stride);
        __m128         x2 = _mm_loadu_ps(im + i2 * stride);
        __m128         x3 = _mm_loadu_ps(im + i3 * stride);

        mcd_fft16_butterfly_sse4_1(&r0, &x0, &r1, &x1, wr0, wi0);
        mcd_fft16_butterfly_sse4_1(&r2, &x2, &r3, &x3, wr0, wi0);
        mcd_fft16_butterfly_sse4_1(&r0, &x0, &r2, &x2, wr0, wi0);
        mcd_fft16_butterfly_sse4_1(&r1, &x1, &r3, &x3, wr4, wi4);

        _mm_storeu_ps(tmp_re + (4u * g + 0u) * MCD_SSE41_DFT_LANES, r0);
        _mm_storeu_ps(tmp_re + (4u * g + 1u) * MCD_SSE41_DFT_LANES, r1);
        _mm_storeu_ps(tmp_re + (4u * g + 2u) * MCD_SSE41_DFT_LANES, r2);
        _mm_storeu_ps(tmp_re + (4u * g + 3u) * MCD_SSE41_DFT_LANES, r3);
        _mm_storeu_ps(tmp_im + (4u * g + 0u) * MCD_SSE41_DFT_LANES, x0);
        _mm_storeu_ps(tmp_im + (4u * g + 1u) * MCD_SSE41_DFT_LANES, x1);
        _mm_storeu_ps(tmp_im + (4u * g + 2u) * MCD_SSE41_DFT_LANES, x2);
        _mm_storeu_ps(tmp_im + (4u * g + 3u) * MCD_SSE41_DFT_LANES, x3);
    }

    for (uint32_t k = 0; k < 4u; ++k) {
        __m128       r0  = _mm_loadu_ps(tmp_re + (k + 0u) * MCD_SSE41_DFT_LANES);
        __m128       r1  = _mm_loadu_ps(tmp_re + (k + 4u) * MCD_SSE41_DFT_LANES);
        __m128       r2  = _mm_loadu_ps(tmp_re + (k + 8u) * MCD_SSE41_DFT_LANES);
        __m128       r3  = _mm_loadu_ps(tmp_re + (k + 12u) * MCD_SSE41_DFT_LANES);
        __m128       x0  = _mm_loadu_ps(tmp_im + (k + 0u) * MCD_SSE41_DFT_LANES);
        __m128       x1  = _mm_loadu_ps(tmp_im + (k + 4u) * MCD_SSE41_DFT_LANES);
        __m128       x2  = _mm_loadu_ps(tmp_im + (k + 8u) * MCD_SSE41_DFT_LANES);
        __m128       x3  = _mm_loadu_ps(tmp_im + (k + 12u) * MCD_SSE41_DFT_LANES);
        const __m128 wr2 = _mm_set1_ps(ctx->twr[k * 2u]);
        const __m128 wi2 = _mm_set1_ps(sgn * ctx->twi[k * 2u]);
        const __m128 wr1 = _mm_set1_ps(ctx->twr[k]);
        const __m128 wi1 = _mm_set1_ps(sgn * ctx->twi[k]);
        const __m128 wr5 = _mm_set1_ps(ctx->twr[k + 4u]);
        const __m128 wi5 = _mm_set1_ps(sgn * ctx->twi[k + 4u]);

        mcd_fft16_butterfly_sse4_1(&r0, &x0, &r1, &x1, wr2, wi2);
        mcd_fft16_butterfly_sse4_1(&r2, &x2, &r3, &x3, wr2, wi2);
        mcd_fft16_butterfly_sse4_1(&r0, &x0, &r2, &x2, wr1, wi1);
        mcd_fft16_butterfly_sse4_1(&r1, &x1, &r3, &x3, wr5, wi5);

        _mm_storeu_ps(re + (k + 0u) * stride, r0);
        _mm_storeu_ps(re + (k + 4u) * stride, r1);
        _mm_storeu_ps(re + (k + 8u) * stride, r2);
        _mm_storeu_ps(re + (k + 12u) * stride, r3);
        _mm_storeu_ps(im + (k + 0u) * stride, x0);
        _mm_storeu_ps(im + (k + 4u) * stride, x1);
        _mm_storeu_ps(im + (k + 8u) * stride, x2);
        _mm_storeu_ps(im + (k + 12u) * stride, x3);
    }
}

static inline void mcd_fft2d_sse4_1(float* re, float* im, const struct McdDftCtx* ctx, int inverse) {
    for (uint32_t y = 0; y < MCD_DFT_N; y++) {
        mcd_fft16_sse4_1(re + y * MCD_DFT_N * MCD_SSE41_DFT_LANES,
                         im + y * MCD_DFT_N * MCD_SSE41_DFT_LANES,
                         ctx,
                         inverse,
                         MCD_SSE41_DFT_LANES);
    }
    for (uint32_t x = 0; x < MCD_DFT_N; x++) {
        mcd_fft16_sse4_1(re + x * MCD_SSE41_DFT_LANES,
                         im + x * MCD_SSE41_DFT_LANES,
                         ctx,
                         inverse,
                         MCD_DFT_N * MCD_SSE41_DFT_LANES);
    }
}

static void mcd_dfttest_group_sse4_1(const struct McdDftCtx* ctx, const float* pad, uint32_t pdw, int32_t bx,
                                     int32_t by, int32_t off_x, int32_t off_y, uint32_t active, uint32_t w,
                                     uint32_t y_start, uint32_t y_end, float* acc, float* re, float* im) {
    const int32_t st = ctx->step;
    if (st == 4 && active == MCD_SSE41_DFT_LANES) {
        const __m128 z = _mm_setzero_ps();
        for (uint32_t y = 0; y < MCD_DFT_N; y++) {
            const float* prow = pad + (size_t)(by + (int32_t)y) * pdw + bx;
            const float* wrow = ctx->win + y * MCD_DFT_N;
            float*       rrow = re + (size_t)(y * MCD_DFT_N) * MCD_SSE41_DFT_LANES;
            float*       irow = im + (size_t)(y * MCD_DFT_N) * MCD_SSE41_DFT_LANES;
            for (uint32_t q = 0; q < 4u; q++) {
                const uint32_t x  = q * 4u;
                __m128         c0 = _mm_loadu_ps(prow + x + 0u);
                __m128         c1 = _mm_loadu_ps(prow + x + 4u);
                __m128         c2 = _mm_loadu_ps(prow + x + 8u);
                __m128         c3 = _mm_loadu_ps(prow + x + 12u);
                _MM_TRANSPOSE4_PS(c0, c1, c2, c3);
                _mm_storeu_ps(rrow + (x + 0u) * MCD_SSE41_DFT_LANES, _mm_mul_ps(c0, _mm_set1_ps(wrow[x + 0u])));
                _mm_storeu_ps(rrow + (x + 1u) * MCD_SSE41_DFT_LANES, _mm_mul_ps(c1, _mm_set1_ps(wrow[x + 1u])));
                _mm_storeu_ps(rrow + (x + 2u) * MCD_SSE41_DFT_LANES, _mm_mul_ps(c2, _mm_set1_ps(wrow[x + 2u])));
                _mm_storeu_ps(rrow + (x + 3u) * MCD_SSE41_DFT_LANES, _mm_mul_ps(c3, _mm_set1_ps(wrow[x + 3u])));
                _mm_storeu_ps(irow + (x + 0u) * MCD_SSE41_DFT_LANES, z);
                _mm_storeu_ps(irow + (x + 1u) * MCD_SSE41_DFT_LANES, z);
                _mm_storeu_ps(irow + (x + 2u) * MCD_SSE41_DFT_LANES, z);
                _mm_storeu_ps(irow + (x + 3u) * MCD_SSE41_DFT_LANES, z);
            }
        }
    } else {
        for (uint32_t y = 0; y < MCD_DFT_N; y++) {
            const float* prow = pad + (size_t)(by + (int32_t)y) * pdw + bx;
            for (uint32_t x = 0; x < MCD_DFT_N; x++) {
                const float* p    = prow + x;
                const __m128 src  = _mm_setr_ps(p[0], p[st], p[2 * st], p[3 * st]);
                const __m128 v    = _mm_mul_ps(src, _mm_set1_ps(ctx->win[y * MCD_DFT_N + x]));
                const size_t slot = (size_t)(y * MCD_DFT_N + x) * MCD_SSE41_DFT_LANES;
                _mm_storeu_ps(re + slot, v);
                _mm_storeu_ps(im + slot, _mm_setzero_ps());
            }
        }
    }

    mcd_fft2d_sse4_1(re, im, ctx, 0);

    if (!ctx->bypass) {
        const bool    zm    = ctx->zmean && (ctx->wfre[0] != 0.0f);
        const __m128  gf    = zm ? _mm_div_ps(_mm_loadu_ps(re), _mm_set1_ps(ctx->wfre[0])) : _mm_setzero_ps();
        const __m128  eps   = _mm_set1_ps(MCD_SSE41_DFT_EPS);
        const __m128  zero  = _mm_setzero_ps();
        const __m128  one   = _mm_set1_ps(1.0f);
        const __m128  vsig2 = _mm_set1_ps(ctx->sigma2_s);
        const __m128  vpmin = _mm_set1_ps(ctx->pmin_s);
        const __m128  vpmax = _mm_set1_ps(ctx->pmax_s);
        const int32_t ft    = ctx->filter_type;

        if (ft == 0 && zm) {
            for (uint32_t k = 0; k < MCD_DFT_N2; k++) {
                const size_t slot = (size_t)k * MCD_SSE41_DFT_LANES;
                const __m128 wr   = _mm_mul_ps(gf, _mm_set1_ps(ctx->wfre[k]));
                const __m128 wi   = _mm_mul_ps(gf, _mm_set1_ps(ctx->wfim[k]));
                const __m128 real = _mm_sub_ps(_mm_loadu_ps(re + slot), wr);
                const __m128 imag = _mm_sub_ps(_mm_loadu_ps(im + slot), wi);
                const __m128 vsig = _mm_set1_ps(ctx->sigma2[k]);
                const __m128 psd  = _mm_add_ps(_mm_mul_ps(real, real), _mm_mul_ps(imag, imag));
                const __m128 num  = _mm_sub_ps(psd, vsig);
                const __m128 div  = _mm_div_ps(num, _mm_add_ps(psd, eps));
                const __m128 mult = _mm_blendv_ps(zero, div, _mm_cmpgt_ps(num, zero));
                _mm_storeu_ps(re + slot, _mm_add_ps(_mm_mul_ps(real, mult), wr));
                _mm_storeu_ps(im + slot, _mm_add_ps(_mm_mul_ps(imag, mult), wi));
            }
        } else if (ft == 0) {
            for (uint32_t k = 0; k < MCD_DFT_N2; k++) {
                const size_t slot = (size_t)k * MCD_SSE41_DFT_LANES;
                const __m128 real = _mm_loadu_ps(re + slot);
                const __m128 imag = _mm_loadu_ps(im + slot);
                const __m128 vsig = _mm_set1_ps(ctx->sigma2[k]);
                const __m128 psd  = _mm_add_ps(_mm_mul_ps(real, real), _mm_mul_ps(imag, imag));
                const __m128 num  = _mm_sub_ps(psd, vsig);
                const __m128 div  = _mm_div_ps(num, _mm_add_ps(psd, eps));
                const __m128 mult = _mm_blendv_ps(zero, div, _mm_cmpgt_ps(num, zero));
                _mm_storeu_ps(re + slot, _mm_mul_ps(real, mult));
                _mm_storeu_ps(im + slot, _mm_mul_ps(imag, mult));
            }
        } else {
            for (uint32_t k = 0; k < MCD_DFT_N2; k++) {
                const size_t slot = (size_t)k * MCD_SSE41_DFT_LANES;
                const __m128 wr   = zm ? _mm_mul_ps(gf, _mm_set1_ps(ctx->wfre[k])) : zero;
                const __m128 wi   = zm ? _mm_mul_ps(gf, _mm_set1_ps(ctx->wfim[k])) : zero;
                const __m128 real = _mm_sub_ps(_mm_loadu_ps(re + slot), wr);
                const __m128 imag = _mm_sub_ps(_mm_loadu_ps(im + slot), wi);
                const __m128 vsig = _mm_set1_ps(ctx->sigma2[k]);
                __m128       mult = one;

                if (ft == 2) {
                    mult = vsig;
                } else {
                    const __m128 psd = _mm_add_ps(_mm_mul_ps(real, real), _mm_mul_ps(imag, imag));
                    if (ft == 1) {
                        mult = _mm_blendv_ps(one, zero, _mm_cmplt_ps(psd, vsig));
                    } else if (ft == 3) {
                        const __m128 ge = _mm_cmpge_ps(psd, vpmin);
                        const __m128 le = _mm_cmple_ps(psd, vpmax);
                        mult            = _mm_blendv_ps(vsig2, vsig, _mm_and_ps(ge, le));
                    } else if (ft == 4) {
                        const __m128 den   = _mm_add_ps(_mm_mul_ps(_mm_add_ps(psd, vpmin), _mm_add_ps(psd, vpmax)), eps);
                        const __m128 ratio = _mm_mul_ps(psd, _mm_div_ps(vpmax, den));
                        mult               = _mm_mul_ps(vsig, _mm_sqrt_ps(_mm_max_ps(ratio, zero)));
                    } else if (ft == 6) {
                        const __m128 num = _mm_sub_ps(psd, vsig);
                        const __m128 div = _mm_div_ps(num, _mm_add_ps(psd, eps));
                        mult             = _mm_blendv_ps(zero, _mm_sqrt_ps(_mm_max_ps(div, zero)), _mm_cmpgt_ps(num, zero));
                    } else if (ft == 5) {
                        float num_a[4], den_a[4], out_a[4];
                        _mm_storeu_ps(num_a, _mm_sub_ps(psd, vsig));
                        _mm_storeu_ps(den_a, _mm_add_ps(psd, eps));
                        for (int lane = 0; lane < 4; ++lane) {
                            out_a[lane] = (num_a[lane] > 0.0f) ? powf(num_a[lane] / den_a[lane], ctx->pmin_s) : 0.0f;
                        }
                        mult = _mm_loadu_ps(out_a);
                    }
                }
                _mm_storeu_ps(re + slot, _mm_add_ps(_mm_mul_ps(real, mult), wr));
                _mm_storeu_ps(im + slot, _mm_add_ps(_mm_mul_ps(imag, mult), wi));
            }
        }
    }

    mcd_fft2d_sse4_1(re, im, ctx, 1);

    const int32_t ox0 = bx - off_x;
    if (st == 4 && ox0 >= 0 && ox0 + (int32_t)(4u * (active - 1u) + MCD_DFT_N) <= (int32_t)w) {
        for (uint32_t y = 0; y < MCD_DFT_N; y++) {
            const int32_t oy = by + (int32_t)y - off_y;
            if (oy < (int32_t)y_start || oy >= (int32_t)y_end) {
                continue;
            }
            const float* wrow = ctx->win + y * MCD_DFT_N;
            const float* rrow = re + (size_t)(y * MCD_DFT_N) * MCD_SSE41_DFT_LANES;
            float*       ar   = acc + (size_t)oy * w;
            __m128       q0[4], q1[4], q2[4], q3[4];

            q0[0] = _mm_mul_ps(_mm_loadu_ps(rrow + 0u * MCD_SSE41_DFT_LANES), _mm_set1_ps(wrow[0]));
            q0[1] = _mm_mul_ps(_mm_loadu_ps(rrow + 1u * MCD_SSE41_DFT_LANES), _mm_set1_ps(wrow[1]));
            q0[2] = _mm_mul_ps(_mm_loadu_ps(rrow + 2u * MCD_SSE41_DFT_LANES), _mm_set1_ps(wrow[2]));
            q0[3] = _mm_mul_ps(_mm_loadu_ps(rrow + 3u * MCD_SSE41_DFT_LANES), _mm_set1_ps(wrow[3]));
            _MM_TRANSPOSE4_PS(q0[0], q0[1], q0[2], q0[3]);

            q1[0] = _mm_mul_ps(_mm_loadu_ps(rrow + 4u * MCD_SSE41_DFT_LANES), _mm_set1_ps(wrow[4]));
            q1[1] = _mm_mul_ps(_mm_loadu_ps(rrow + 5u * MCD_SSE41_DFT_LANES), _mm_set1_ps(wrow[5]));
            q1[2] = _mm_mul_ps(_mm_loadu_ps(rrow + 6u * MCD_SSE41_DFT_LANES), _mm_set1_ps(wrow[6]));
            q1[3] = _mm_mul_ps(_mm_loadu_ps(rrow + 7u * MCD_SSE41_DFT_LANES), _mm_set1_ps(wrow[7]));
            _MM_TRANSPOSE4_PS(q1[0], q1[1], q1[2], q1[3]);

            q2[0] = _mm_mul_ps(_mm_loadu_ps(rrow + 8u * MCD_SSE41_DFT_LANES), _mm_set1_ps(wrow[8]));
            q2[1] = _mm_mul_ps(_mm_loadu_ps(rrow + 9u * MCD_SSE41_DFT_LANES), _mm_set1_ps(wrow[9]));
            q2[2] = _mm_mul_ps(_mm_loadu_ps(rrow + 10u * MCD_SSE41_DFT_LANES), _mm_set1_ps(wrow[10]));
            q2[3] = _mm_mul_ps(_mm_loadu_ps(rrow + 11u * MCD_SSE41_DFT_LANES), _mm_set1_ps(wrow[11]));
            _MM_TRANSPOSE4_PS(q2[0], q2[1], q2[2], q2[3]);

            q3[0] = _mm_mul_ps(_mm_loadu_ps(rrow + 12u * MCD_SSE41_DFT_LANES), _mm_set1_ps(wrow[12]));
            q3[1] = _mm_mul_ps(_mm_loadu_ps(rrow + 13u * MCD_SSE41_DFT_LANES), _mm_set1_ps(wrow[13]));
            q3[2] = _mm_mul_ps(_mm_loadu_ps(rrow + 14u * MCD_SSE41_DFT_LANES), _mm_set1_ps(wrow[14]));
            q3[3] = _mm_mul_ps(_mm_loadu_ps(rrow + 15u * MCD_SSE41_DFT_LANES), _mm_set1_ps(wrow[15]));
            _MM_TRANSPOSE4_PS(q3[0], q3[1], q3[2], q3[3]);

            for (uint32_t b = 0; b < active; b++) {
                float* dst = ar + ox0 + 4u * b;
                _mm_storeu_ps(dst + 0, _mm_add_ps(_mm_loadu_ps(dst + 0), q0[b]));
                _mm_storeu_ps(dst + 4, _mm_add_ps(_mm_loadu_ps(dst + 4), q1[b]));
                _mm_storeu_ps(dst + 8, _mm_add_ps(_mm_loadu_ps(dst + 8), q2[b]));
                _mm_storeu_ps(dst + 12, _mm_add_ps(_mm_loadu_ps(dst + 12), q3[b]));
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
                        const size_t slot = (size_t)(y * MCD_DFT_N + x) * MCD_SSE41_DFT_LANES + b;
                        ar[ox] += re[slot] * ctx->win[y * MCD_DFT_N + x];
                    }
                }
            }
        }
    }
}

void svt_mcd_simd_dfttest_band_sse4_1(const struct McdDftCtx* ctx, const float* pad, uint32_t pdw, uint32_t pw,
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
    float*         im     = fft_buf + (size_t)MCD_DFT_N2 * MCD_SSE41_DFT_LANES;

    for (uint32_t by = by_lo; (int32_t)by < max_by && by + MCD_DFT_N <= ph; by += (uint32_t)st) {
        for (uint32_t bx = 0; bx + MCD_DFT_N <= pw;) {
            uint32_t active = 0;
            while (active < MCD_SSE41_DFT_LANES && bx + (uint32_t)st * active + MCD_DFT_N <= pw) {
                active++;
            }
            mcd_dfttest_group_sse4_1(
                ctx, pad, pdw, (int32_t)bx, (int32_t)by, off_x, off_y, active, w, y_start, y_end, acc, re, im);
            bx += (uint32_t)st * active;
        }
    }
}

int svt_mcd_simd_dfttest_plane_with_ctx_sse4_1(const struct McdDftCtx* ctx, const McdPlane* src, McdPlane* dst,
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
    const uint32_t pdw    = pw + (uint32_t)st * (MCD_SSE41_DFT_LANES - 1u);
    if ((size_t)pdw > SIZE_MAX / ph / sizeof(float)) {
        return MCD_ERR_NOMEM;
    }

    McdDftScratch* sc = svt_mcd_dft_scratch_acquire(ctx, pdw, ph, w, h, 2u * MCD_DFT_N2 * MCD_SSE41_DFT_LANES);
    if (!sc) {
        return MCD_ERR_NOMEM;
    }
    int32_t* xmap    = sc->xmap;
    int32_t* ymap    = sc->ymap;
    float*   pad     = sc->pad;
    float*   acc     = sc->acc;
    float*   scratch = sc->fft;

    for (uint32_t x = 0; x < pdw; x++) {
        xmap[x] = mcd_sse4_1_dft_mirror((int32_t)x - off_x, w);
    }
    for (uint32_t y = 0; y < ph; y++) {
        ymap[y] = mcd_sse4_1_dft_mirror((int32_t)y - off_y, h);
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
        float* im = scratch + (size_t)MCD_DFT_N2 * MCD_SSE41_DFT_LANES;
        for (uint32_t by = 0; by + MCD_DFT_N <= ph; by += (uint32_t)st) {
            for (uint32_t bx = 0; bx + MCD_DFT_N <= pw;) {
                uint32_t active = 0;
                while (active < MCD_SSE41_DFT_LANES && bx + (uint32_t)st * active + MCD_DFT_N <= pw) {
                    active++;
                }
                mcd_dfttest_group_sse4_1(
                    ctx, pad, pdw, (int32_t)bx, (int32_t)by, off_x, off_y, active, w, 0u, h, acc, re, im);
                bx += (uint32_t)st * active;
            }
        }
    }

    const __m128  voscale = _mm_set1_ps(oscale);
    const __m128  vhalf   = _mm_set1_ps(0.5f);
    const __m128i vzero   = _mm_setzero_si128();
    const __m128i vpmax   = _mm_set1_epi32((int32_t)pmax);

    if (dst->highbd) {
        uint16_t* d = (uint16_t*)dst->data;
        for (uint32_t y = 0; y < h; y++) {
            uint16_t*    dr = d + (size_t)y * dst->stride;
            const float* ar = acc + (size_t)y * w;
            uint32_t     x  = 0;
            for (; x + 4u <= w; x += 4u) {
                const __m128  f  = _mm_add_ps(_mm_mul_ps(_mm_loadu_ps(ar + x), voscale), vhalf);
                const __m128i iv = _mm_max_epi32(vzero, _mm_min_epi32(vpmax, _mm_cvttps_epi32(f)));
                _mm_storel_epi64((__m128i*)(void*)(dr + x), _mm_packus_epi32(iv, iv));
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
                const __m128  f0  = _mm_add_ps(_mm_mul_ps(_mm_loadu_ps(ar + x), voscale), vhalf);
                const __m128  f1  = _mm_add_ps(_mm_mul_ps(_mm_loadu_ps(ar + x + 4u), voscale), vhalf);
                const __m128i iv0 = _mm_max_epi32(vzero, _mm_min_epi32(vpmax, _mm_cvttps_epi32(f0)));
                const __m128i iv1 = _mm_max_epi32(vzero, _mm_min_epi32(vpmax, _mm_cvttps_epi32(f1)));
                const __m128i p16 = _mm_packus_epi32(iv0, iv1);
                _mm_storel_epi64((__m128i*)(void*)(dr + x), _mm_packus_epi16(p16, p16));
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
