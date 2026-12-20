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
// bit-exact vs-dfttest2 8-block kernel; -mavx2 -ffp-contract=off
#include <immintrin.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#include "mc_denoise.h"
#include "mc_denoise_simd.h"
#include "mc_denoise_dfttest_ctx.h"
#include "common_dsp_rtcd.h"

#define MCD_AVX2_DFT_EPS (1e-15f)
#define MCD_AVX2_DFT_LANES 8

static int32_t mcd_avx2_dft_mirror(int32_t i, uint32_t w) {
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

static inline void mcd_fft16_butterfly(__m256* ar, __m256* ai, __m256* br, __m256* bi, const __m256 wr,
                                       const __m256 wi) {
    const __m256 tr  = _mm256_sub_ps(_mm256_mul_ps(*br, wr), _mm256_mul_ps(*bi, wi));
    const __m256 ti  = _mm256_add_ps(_mm256_mul_ps(*br, wi), _mm256_mul_ps(*bi, wr));
    const __m256 a0r = *ar;
    const __m256 a0i = *ai;
    *ar              = _mm256_add_ps(a0r, tr);
    *ai              = _mm256_add_ps(a0i, ti);
    *br              = _mm256_sub_ps(a0r, tr);
    *bi              = _mm256_sub_ps(a0i, ti);
}

static inline void mcd_fft16_avx2(float* re, float* im, const struct McdDftCtx* ctx, int inverse, uint32_t stride) {
    const float  sgn = inverse ? -1.0f : 1.0f;
    const __m256 wr0 = _mm256_set1_ps(ctx->twr[0]);
    const __m256 wi0 = _mm256_set1_ps(sgn * ctx->twi[0]);
    const __m256 wr4 = _mm256_set1_ps(ctx->twr[4]);
    const __m256 wi4 = _mm256_set1_ps(sgn * ctx->twi[4]);
    float        tmp_re[MCD_DFT_N * MCD_AVX2_DFT_LANES];
    float        tmp_im[MCD_DFT_N * MCD_AVX2_DFT_LANES];

    // Pass A: fuse bit-reversal load + Stage 1 (len=2) + Stage 2 (len=4) into contiguous scratch
    for (uint32_t g = 0; g < 4u; ++g) {
        const uint32_t i0 = ctx->brev[4u * g + 0u];
        const uint32_t i1 = ctx->brev[4u * g + 1u];
        const uint32_t i2 = ctx->brev[4u * g + 2u];
        const uint32_t i3 = ctx->brev[4u * g + 3u];
        __m256         r0 = _mm256_loadu_ps(re + i0 * stride);
        __m256         r1 = _mm256_loadu_ps(re + i1 * stride);
        __m256         r2 = _mm256_loadu_ps(re + i2 * stride);
        __m256         r3 = _mm256_loadu_ps(re + i3 * stride);
        __m256         x0 = _mm256_loadu_ps(im + i0 * stride);
        __m256         x1 = _mm256_loadu_ps(im + i1 * stride);
        __m256         x2 = _mm256_loadu_ps(im + i2 * stride);
        __m256         x3 = _mm256_loadu_ps(im + i3 * stride);

        mcd_fft16_butterfly(&r0, &x0, &r1, &x1, wr0, wi0);
        mcd_fft16_butterfly(&r2, &x2, &r3, &x3, wr0, wi0);
        mcd_fft16_butterfly(&r0, &x0, &r2, &x2, wr0, wi0);
        mcd_fft16_butterfly(&r1, &x1, &r3, &x3, wr4, wi4);

        _mm256_storeu_ps(tmp_re + (4u * g + 0u) * MCD_AVX2_DFT_LANES, r0);
        _mm256_storeu_ps(tmp_re + (4u * g + 1u) * MCD_AVX2_DFT_LANES, r1);
        _mm256_storeu_ps(tmp_re + (4u * g + 2u) * MCD_AVX2_DFT_LANES, r2);
        _mm256_storeu_ps(tmp_re + (4u * g + 3u) * MCD_AVX2_DFT_LANES, r3);
        _mm256_storeu_ps(tmp_im + (4u * g + 0u) * MCD_AVX2_DFT_LANES, x0);
        _mm256_storeu_ps(tmp_im + (4u * g + 1u) * MCD_AVX2_DFT_LANES, x1);
        _mm256_storeu_ps(tmp_im + (4u * g + 2u) * MCD_AVX2_DFT_LANES, x2);
        _mm256_storeu_ps(tmp_im + (4u * g + 3u) * MCD_AVX2_DFT_LANES, x3);
    }

    // Pass B: fuse Stage 3 (len=8) + Stage 4 (len=16) in registers
    for (uint32_t k = 0; k < 4u; ++k) {
        __m256       r0  = _mm256_loadu_ps(tmp_re + (k + 0u) * MCD_AVX2_DFT_LANES);
        __m256       r1  = _mm256_loadu_ps(tmp_re + (k + 4u) * MCD_AVX2_DFT_LANES);
        __m256       r2  = _mm256_loadu_ps(tmp_re + (k + 8u) * MCD_AVX2_DFT_LANES);
        __m256       r3  = _mm256_loadu_ps(tmp_re + (k + 12u) * MCD_AVX2_DFT_LANES);
        __m256       x0  = _mm256_loadu_ps(tmp_im + (k + 0u) * MCD_AVX2_DFT_LANES);
        __m256       x1  = _mm256_loadu_ps(tmp_im + (k + 4u) * MCD_AVX2_DFT_LANES);
        __m256       x2  = _mm256_loadu_ps(tmp_im + (k + 8u) * MCD_AVX2_DFT_LANES);
        __m256       x3  = _mm256_loadu_ps(tmp_im + (k + 12u) * MCD_AVX2_DFT_LANES);
        const __m256 wr2 = _mm256_set1_ps(ctx->twr[k * 2u]);
        const __m256 wi2 = _mm256_set1_ps(sgn * ctx->twi[k * 2u]);
        const __m256 wr1 = _mm256_set1_ps(ctx->twr[k]);
        const __m256 wi1 = _mm256_set1_ps(sgn * ctx->twi[k]);
        const __m256 wr5 = _mm256_set1_ps(ctx->twr[k + 4u]);
        const __m256 wi5 = _mm256_set1_ps(sgn * ctx->twi[k + 4u]);

        mcd_fft16_butterfly(&r0, &x0, &r1, &x1, wr2, wi2);
        mcd_fft16_butterfly(&r2, &x2, &r3, &x3, wr2, wi2);
        mcd_fft16_butterfly(&r0, &x0, &r2, &x2, wr1, wi1);
        mcd_fft16_butterfly(&r1, &x1, &r3, &x3, wr5, wi5);

        _mm256_storeu_ps(re + (k + 0u) * stride, r0);
        _mm256_storeu_ps(re + (k + 4u) * stride, r1);
        _mm256_storeu_ps(re + (k + 8u) * stride, r2);
        _mm256_storeu_ps(re + (k + 12u) * stride, r3);
        _mm256_storeu_ps(im + (k + 0u) * stride, x0);
        _mm256_storeu_ps(im + (k + 4u) * stride, x1);
        _mm256_storeu_ps(im + (k + 8u) * stride, x2);
        _mm256_storeu_ps(im + (k + 12u) * stride, x3);
    }
}

static inline void mcd_fft16_real_avx2(float* re, float* im, const struct McdDftCtx* ctx, uint32_t stride) {
    const __m256 wr4 = _mm256_set1_ps(ctx->twr[4]);
    const __m256 wi4 = _mm256_set1_ps(ctx->twi[4]);
    float        tmp_re[MCD_DFT_N * MCD_AVX2_DFT_LANES];
    float        tmp_im[MCD_DFT_N * MCD_AVX2_DFT_LANES];

    // Pass A (im == 0 on input): fuse bit-reversal load + Stage 1 + Stage 2 into contiguous scratch
    for (uint32_t g = 0; g < 4u; ++g) {
        const uint32_t i0 = ctx->brev[4u * g + 0u];
        const uint32_t i1 = ctx->brev[4u * g + 1u];
        const uint32_t i2 = ctx->brev[4u * g + 2u];
        const uint32_t i3 = ctx->brev[4u * g + 3u];
        const __m256   r0 = _mm256_loadu_ps(re + i0 * stride);
        const __m256   r1 = _mm256_loadu_ps(re + i1 * stride);
        const __m256   r2 = _mm256_loadu_ps(re + i2 * stride);
        const __m256   r3 = _mm256_loadu_ps(re + i3 * stride);

        const __m256 a0 = _mm256_add_ps(r0, r1);
        const __m256 a1 = _mm256_sub_ps(r0, r1);
        const __m256 a2 = _mm256_add_ps(r2, r3);
        const __m256 a3 = _mm256_sub_ps(r2, r3);

        const __m256 tr4 = _mm256_mul_ps(a3, wr4);
        const __m256 ti4 = _mm256_mul_ps(a3, wi4);
        const __m256 z   = _mm256_setzero_ps();

        _mm256_storeu_ps(tmp_re + (4u * g + 0u) * MCD_AVX2_DFT_LANES, _mm256_add_ps(a0, a2));
        _mm256_storeu_ps(tmp_re + (4u * g + 1u) * MCD_AVX2_DFT_LANES, _mm256_add_ps(a1, tr4));
        _mm256_storeu_ps(tmp_re + (4u * g + 2u) * MCD_AVX2_DFT_LANES, _mm256_sub_ps(a0, a2));
        _mm256_storeu_ps(tmp_re + (4u * g + 3u) * MCD_AVX2_DFT_LANES, _mm256_sub_ps(a1, tr4));
        _mm256_storeu_ps(tmp_im + (4u * g + 0u) * MCD_AVX2_DFT_LANES, z);
        _mm256_storeu_ps(tmp_im + (4u * g + 1u) * MCD_AVX2_DFT_LANES, ti4);
        _mm256_storeu_ps(tmp_im + (4u * g + 2u) * MCD_AVX2_DFT_LANES, z);
        _mm256_storeu_ps(tmp_im + (4u * g + 3u) * MCD_AVX2_DFT_LANES, _mm256_sub_ps(z, ti4));
    }

    // Pass B: fuse Stage 3 (len=8) + Stage 4 (len=16) in registers
    for (uint32_t k = 0; k < 4u; ++k) {
        __m256       r0  = _mm256_loadu_ps(tmp_re + (k + 0u) * MCD_AVX2_DFT_LANES);
        __m256       r1  = _mm256_loadu_ps(tmp_re + (k + 4u) * MCD_AVX2_DFT_LANES);
        __m256       r2  = _mm256_loadu_ps(tmp_re + (k + 8u) * MCD_AVX2_DFT_LANES);
        __m256       r3  = _mm256_loadu_ps(tmp_re + (k + 12u) * MCD_AVX2_DFT_LANES);
        __m256       x0  = _mm256_loadu_ps(tmp_im + (k + 0u) * MCD_AVX2_DFT_LANES);
        __m256       x1  = _mm256_loadu_ps(tmp_im + (k + 4u) * MCD_AVX2_DFT_LANES);
        __m256       x2  = _mm256_loadu_ps(tmp_im + (k + 8u) * MCD_AVX2_DFT_LANES);
        __m256       x3  = _mm256_loadu_ps(tmp_im + (k + 12u) * MCD_AVX2_DFT_LANES);
        const __m256 wr2 = _mm256_set1_ps(ctx->twr[k * 2u]);
        const __m256 wi2 = _mm256_set1_ps(ctx->twi[k * 2u]);
        const __m256 wr1 = _mm256_set1_ps(ctx->twr[k]);
        const __m256 wi1 = _mm256_set1_ps(ctx->twi[k]);
        const __m256 wr5 = _mm256_set1_ps(ctx->twr[k + 4u]);
        const __m256 wi5 = _mm256_set1_ps(ctx->twi[k + 4u]);

        mcd_fft16_butterfly(&r0, &x0, &r1, &x1, wr2, wi2);
        mcd_fft16_butterfly(&r2, &x2, &r3, &x3, wr2, wi2);
        mcd_fft16_butterfly(&r0, &x0, &r2, &x2, wr1, wi1);
        mcd_fft16_butterfly(&r1, &x1, &r3, &x3, wr5, wi5);

        _mm256_storeu_ps(re + (k + 0u) * stride, r0);
        _mm256_storeu_ps(re + (k + 4u) * stride, r1);
        _mm256_storeu_ps(re + (k + 8u) * stride, r2);
        _mm256_storeu_ps(re + (k + 12u) * stride, r3);
        _mm256_storeu_ps(im + (k + 0u) * stride, x0);
        _mm256_storeu_ps(im + (k + 4u) * stride, x1);
        _mm256_storeu_ps(im + (k + 8u) * stride, x2);
        _mm256_storeu_ps(im + (k + 12u) * stride, x3);
    }
}

static inline void mcd_fft2d_avx2(float* re, float* im, const struct McdDftCtx* ctx, int inverse) {
    if (!inverse) {
        for (uint32_t y = 0; y < MCD_DFT_N; y++) {
            mcd_fft16_real_avx2(re + y * MCD_DFT_N * MCD_AVX2_DFT_LANES,
                                im + y * MCD_DFT_N * MCD_AVX2_DFT_LANES,
                                ctx,
                                MCD_AVX2_DFT_LANES);
        }
    } else {
        for (uint32_t y = 0; y < MCD_DFT_N; y++) {
            mcd_fft16_avx2(re + y * MCD_DFT_N * MCD_AVX2_DFT_LANES,
                           im + y * MCD_DFT_N * MCD_AVX2_DFT_LANES,
                           ctx,
                           1,
                           MCD_AVX2_DFT_LANES);
        }
    }
    for (uint32_t x = 0; x < MCD_DFT_N; x++) {
        mcd_fft16_avx2(
            re + x * MCD_AVX2_DFT_LANES, im + x * MCD_AVX2_DFT_LANES, ctx, inverse, MCD_DFT_N * MCD_AVX2_DFT_LANES);
    }
}

static inline void mcd_transpose4x8_avx2(const float* p, __m256* c0, __m256* c1, __m256* c2, __m256* c3) {
    const __m256 L0 = _mm256_loadu_ps(p + 0);
    const __m256 L1 = _mm256_loadu_ps(p + 8);
    const __m256 L2 = _mm256_loadu_ps(p + 16);
    const __m256 L3 = _mm256_loadu_ps(p + 24);
    const __m256 r0 = _mm256_permute2f128_ps(L0, L2, 0x20);
    const __m256 r1 = _mm256_permute2f128_ps(L0, L2, 0x31);
    const __m256 r2 = _mm256_permute2f128_ps(L1, L3, 0x20);
    const __m256 r3 = _mm256_permute2f128_ps(L1, L3, 0x31);
    const __m256 t0 = _mm256_unpacklo_ps(r0, r1);
    const __m256 t1 = _mm256_unpackhi_ps(r0, r1);
    const __m256 t2 = _mm256_unpacklo_ps(r2, r3);
    const __m256 t3 = _mm256_unpackhi_ps(r2, r3);
    *c0             = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
    *c1             = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
    *c2             = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
    *c3             = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
}

static inline void mcd_transpose4x8_step8_avx2(const float* p, __m256* c0, __m256* c1, __m256* c2, __m256* c3) {
    const __m256 L0 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(p + 0)), _mm_loadu_ps(p + 32), 1);
    const __m256 L1 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(p + 8)), _mm_loadu_ps(p + 40), 1);
    const __m256 L2 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(p + 16)), _mm_loadu_ps(p + 48), 1);
    const __m256 L3 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(p + 24)), _mm_loadu_ps(p + 56), 1);
    const __m256 t0 = _mm256_unpacklo_ps(L0, L1);
    const __m256 t1 = _mm256_unpackhi_ps(L0, L1);
    const __m256 t2 = _mm256_unpacklo_ps(L2, L3);
    const __m256 t3 = _mm256_unpackhi_ps(L2, L3);
    *c0             = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
    *c1             = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
    *c2             = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
    *c3             = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
}

static inline void mcd_transpose8x4_out_avx2(__m256 c0, __m256 c1, __m256 c2, __m256 c3, __m256* r0, __m256* r1,
                                             __m256* r2, __m256* r3) {
    const __m256 t0 = _mm256_unpacklo_ps(c0, c1);
    const __m256 t1 = _mm256_unpackhi_ps(c0, c1);
    const __m256 t2 = _mm256_unpacklo_ps(c2, c3);
    const __m256 t3 = _mm256_unpackhi_ps(c2, c3);
    *r0             = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
    *r1             = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
    *r2             = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
    *r3             = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
}

static void mcd_dfttest_group_avx2(const struct McdDftCtx* ctx, const float* pad, uint32_t pdw, int32_t bx, int32_t by,
                                   int32_t off_x, int32_t off_y, uint32_t active, uint32_t w, uint32_t y_start,
                                   uint32_t y_end, float* acc, float* re, float* im) {
    const int32_t st = ctx->step;
    if (st == 4 && active == MCD_AVX2_DFT_LANES) {
        for (uint32_t y = 0; y < MCD_DFT_N; y++) {
            const float* prow = pad + (size_t)(by + (int32_t)y) * pdw + bx;
            const float* wrow = ctx->win + y * MCD_DFT_N;
            float*       rrow = re + (size_t)(y * MCD_DFT_N) * MCD_AVX2_DFT_LANES;
            for (uint32_t q = 0; q < 4u; q++) {
                __m256         c0, c1, c2, c3;
                const uint32_t x = q * 4u;
                mcd_transpose4x8_avx2(prow + x, &c0, &c1, &c2, &c3);
                _mm256_storeu_ps(rrow + (x + 0u) * MCD_AVX2_DFT_LANES, _mm256_mul_ps(c0, _mm256_set1_ps(wrow[x + 0u])));
                _mm256_storeu_ps(rrow + (x + 1u) * MCD_AVX2_DFT_LANES, _mm256_mul_ps(c1, _mm256_set1_ps(wrow[x + 1u])));
                _mm256_storeu_ps(rrow + (x + 2u) * MCD_AVX2_DFT_LANES, _mm256_mul_ps(c2, _mm256_set1_ps(wrow[x + 2u])));
                _mm256_storeu_ps(rrow + (x + 3u) * MCD_AVX2_DFT_LANES, _mm256_mul_ps(c3, _mm256_set1_ps(wrow[x + 3u])));
            }
        }
    } else if (st == 8 && active == MCD_AVX2_DFT_LANES) {
        for (uint32_t y = 0; y < MCD_DFT_N; y++) {
            const float* prow = pad + (size_t)(by + (int32_t)y) * pdw + bx;
            const float* wrow = ctx->win + y * MCD_DFT_N;
            float*       rrow = re + (size_t)(y * MCD_DFT_N) * MCD_AVX2_DFT_LANES;
            for (uint32_t q = 0; q < 4u; q++) {
                __m256         c0, c1, c2, c3;
                const uint32_t x = q * 4u;
                mcd_transpose4x8_step8_avx2(prow + x, &c0, &c1, &c2, &c3);
                _mm256_storeu_ps(rrow + (x + 0u) * MCD_AVX2_DFT_LANES, _mm256_mul_ps(c0, _mm256_set1_ps(wrow[x + 0u])));
                _mm256_storeu_ps(rrow + (x + 1u) * MCD_AVX2_DFT_LANES, _mm256_mul_ps(c1, _mm256_set1_ps(wrow[x + 1u])));
                _mm256_storeu_ps(rrow + (x + 2u) * MCD_AVX2_DFT_LANES, _mm256_mul_ps(c2, _mm256_set1_ps(wrow[x + 2u])));
                _mm256_storeu_ps(rrow + (x + 3u) * MCD_AVX2_DFT_LANES, _mm256_mul_ps(c3, _mm256_set1_ps(wrow[x + 3u])));
            }
        }
    } else {
        const __m256i lane_offsets = _mm256_setr_epi32(0, st, 2 * st, 3 * st, 4 * st, 5 * st, 6 * st, 7 * st);
        for (uint32_t y = 0; y < MCD_DFT_N; y++) {
            const float* prow = pad + (size_t)(by + (int32_t)y) * pdw + bx;
            for (uint32_t x = 0; x < MCD_DFT_N; x++) {
                const __m256i ix   = _mm256_add_epi32(lane_offsets, _mm256_set1_epi32((int)x));
                const __m256  v    = _mm256_mul_ps(_mm256_i32gather_ps(prow, ix, 4),
                                                   _mm256_set1_ps(ctx->win[y * MCD_DFT_N + x]));
                const size_t  slot = (size_t)(y * MCD_DFT_N + x) * MCD_AVX2_DFT_LANES;
                _mm256_storeu_ps(re + slot, v);
            }
        }
    }

    mcd_fft2d_avx2(re, im, ctx, 0);

    if (!ctx->bypass) {
        const bool    zm  = ctx->zmean && (ctx->wfre[0] != 0.0f);
        const __m256  gf  = zm ? _mm256_div_ps(_mm256_loadu_ps(re), _mm256_set1_ps(ctx->wfre[0])) : _mm256_setzero_ps();
        const __m256  eps = _mm256_set1_ps(MCD_AVX2_DFT_EPS);
        const __m256  zero  = _mm256_setzero_ps();
        const __m256  one   = _mm256_set1_ps(1.0f);
        const __m256  vsig2 = _mm256_set1_ps(ctx->sigma2_s);
        const __m256  vpmin = _mm256_set1_ps(ctx->pmin_s);
        const __m256  vpmax = _mm256_set1_ps(ctx->pmax_s);
        const int32_t ft    = ctx->filter_type;

        if (ft == 0 && zm) {
            for (uint32_t k = 0; k < MCD_DFT_N2; k++) {
                const size_t slot = (size_t)k * MCD_AVX2_DFT_LANES;
                const __m256 wr   = _mm256_mul_ps(gf, _mm256_set1_ps(ctx->wfre[k]));
                const __m256 wi   = _mm256_mul_ps(gf, _mm256_set1_ps(ctx->wfim[k]));
                const __m256 real = _mm256_sub_ps(_mm256_loadu_ps(re + slot), wr);
                const __m256 imag = _mm256_sub_ps(_mm256_loadu_ps(im + slot), wi);
                const __m256 vsig = _mm256_set1_ps(ctx->sigma2[k]);
                const __m256 psd  = _mm256_add_ps(_mm256_mul_ps(real, real), _mm256_mul_ps(imag, imag));
                const __m256 num  = _mm256_sub_ps(psd, vsig);
                const __m256 div  = _mm256_div_ps(num, _mm256_add_ps(psd, eps));
                const __m256 mult = _mm256_blendv_ps(zero, div, _mm256_cmp_ps(num, zero, _CMP_GT_OQ));
                _mm256_storeu_ps(re + slot, _mm256_add_ps(_mm256_mul_ps(real, mult), wr));
                _mm256_storeu_ps(im + slot, _mm256_add_ps(_mm256_mul_ps(imag, mult), wi));
            }
        } else if (ft == 0) {
            for (uint32_t k = 0; k < MCD_DFT_N2; k++) {
                const size_t slot = (size_t)k * MCD_AVX2_DFT_LANES;
                const __m256 real = _mm256_loadu_ps(re + slot);
                const __m256 imag = _mm256_loadu_ps(im + slot);
                const __m256 vsig = _mm256_set1_ps(ctx->sigma2[k]);
                const __m256 psd  = _mm256_add_ps(_mm256_mul_ps(real, real), _mm256_mul_ps(imag, imag));
                const __m256 num  = _mm256_sub_ps(psd, vsig);
                const __m256 div  = _mm256_div_ps(num, _mm256_add_ps(psd, eps));
                const __m256 mult = _mm256_blendv_ps(zero, div, _mm256_cmp_ps(num, zero, _CMP_GT_OQ));
                _mm256_storeu_ps(re + slot, _mm256_mul_ps(real, mult));
                _mm256_storeu_ps(im + slot, _mm256_mul_ps(imag, mult));
            }
        } else {
            for (uint32_t k = 0; k < MCD_DFT_N2; k++) {
                const size_t slot = (size_t)k * MCD_AVX2_DFT_LANES;
                const __m256 wr   = zm ? _mm256_mul_ps(gf, _mm256_set1_ps(ctx->wfre[k])) : zero;
                const __m256 wi   = zm ? _mm256_mul_ps(gf, _mm256_set1_ps(ctx->wfim[k])) : zero;
                const __m256 real = _mm256_sub_ps(_mm256_loadu_ps(re + slot), wr);
                const __m256 imag = _mm256_sub_ps(_mm256_loadu_ps(im + slot), wi);
                const __m256 vsig = _mm256_set1_ps(ctx->sigma2[k]);
                __m256       mult = one;

                if (ft == 2) {
                    mult = vsig;
                } else {
                    const __m256 psd = _mm256_add_ps(_mm256_mul_ps(real, real), _mm256_mul_ps(imag, imag));
                    if (ft == 1) {
                        mult = _mm256_blendv_ps(one, zero, _mm256_cmp_ps(psd, vsig, _CMP_LT_OQ));
                    } else if (ft == 3) {
                        const __m256 ge = _mm256_cmp_ps(psd, vpmin, _CMP_GE_OQ);
                        const __m256 le = _mm256_cmp_ps(psd, vpmax, _CMP_LE_OQ);
                        mult            = _mm256_blendv_ps(vsig2, vsig, _mm256_and_ps(ge, le));
                    } else if (ft == 4) {
                        const __m256 den = _mm256_add_ps(
                            _mm256_mul_ps(_mm256_add_ps(psd, vpmin), _mm256_add_ps(psd, vpmax)), eps);
                        const __m256 ratio = _mm256_mul_ps(psd, _mm256_div_ps(vpmax, den));
                        mult               = _mm256_mul_ps(vsig, _mm256_sqrt_ps(_mm256_max_ps(ratio, zero)));
                    } else if (ft == 6) {
                        const __m256 num = _mm256_sub_ps(psd, vsig);
                        const __m256 div = _mm256_div_ps(num, _mm256_add_ps(psd, eps));
                        mult             = _mm256_blendv_ps(
                            zero, _mm256_sqrt_ps(_mm256_max_ps(div, zero)), _mm256_cmp_ps(num, zero, _CMP_GT_OQ));
                    } else if (ft == 5) {
                        float num_a[8], den_a[8], out_a[8];
                        _mm256_storeu_ps(num_a, _mm256_sub_ps(psd, vsig));
                        _mm256_storeu_ps(den_a, _mm256_add_ps(psd, eps));
                        for (int lane = 0; lane < 8; ++lane) {
                            out_a[lane] = (num_a[lane] > 0.0f) ? powf(num_a[lane] / den_a[lane], ctx->pmin_s) : 0.0f;
                        }
                        mult = _mm256_loadu_ps(out_a);
                    }
                }
                _mm256_storeu_ps(re + slot, _mm256_add_ps(_mm256_mul_ps(real, mult), wr));
                _mm256_storeu_ps(im + slot, _mm256_add_ps(_mm256_mul_ps(imag, mult), wi));
            }
        }
    }

    mcd_fft2d_avx2(re, im, ctx, 1);

    const int32_t ox0 = bx - off_x;
    if ((st == 4 || st == 8) && ox0 >= 0 && ox0 + (int32_t)((uint32_t)st * (active - 1u) + MCD_DFT_N) <= (int32_t)w) {
        for (uint32_t y = 0; y < MCD_DFT_N; y++) {
            const int32_t oy = by + (int32_t)y - off_y;
            if (oy < (int32_t)y_start || oy >= (int32_t)y_end) {
                continue;
            }
            const float* wrow = ctx->win + y * MCD_DFT_N;
            const float* rrow = re + (size_t)(y * MCD_DFT_N) * MCD_AVX2_DFT_LANES;
            float*       ar   = acc + (size_t)oy * w;

            __m256 q0r0, q0r1, q0r2, q0r3, q1r0, q1r1, q1r2, q1r3;
            __m256 q2r0, q2r1, q2r2, q2r3, q3r0, q3r1, q3r2, q3r3;

            mcd_transpose8x4_out_avx2(
                _mm256_mul_ps(_mm256_loadu_ps(rrow + 0u * MCD_AVX2_DFT_LANES), _mm256_set1_ps(wrow[0])),
                _mm256_mul_ps(_mm256_loadu_ps(rrow + 1u * MCD_AVX2_DFT_LANES), _mm256_set1_ps(wrow[1])),
                _mm256_mul_ps(_mm256_loadu_ps(rrow + 2u * MCD_AVX2_DFT_LANES), _mm256_set1_ps(wrow[2])),
                _mm256_mul_ps(_mm256_loadu_ps(rrow + 3u * MCD_AVX2_DFT_LANES), _mm256_set1_ps(wrow[3])),
                &q0r0,
                &q0r1,
                &q0r2,
                &q0r3);
            mcd_transpose8x4_out_avx2(
                _mm256_mul_ps(_mm256_loadu_ps(rrow + 4u * MCD_AVX2_DFT_LANES), _mm256_set1_ps(wrow[4])),
                _mm256_mul_ps(_mm256_loadu_ps(rrow + 5u * MCD_AVX2_DFT_LANES), _mm256_set1_ps(wrow[5])),
                _mm256_mul_ps(_mm256_loadu_ps(rrow + 6u * MCD_AVX2_DFT_LANES), _mm256_set1_ps(wrow[6])),
                _mm256_mul_ps(_mm256_loadu_ps(rrow + 7u * MCD_AVX2_DFT_LANES), _mm256_set1_ps(wrow[7])),
                &q1r0,
                &q1r1,
                &q1r2,
                &q1r3);
            mcd_transpose8x4_out_avx2(
                _mm256_mul_ps(_mm256_loadu_ps(rrow + 8u * MCD_AVX2_DFT_LANES), _mm256_set1_ps(wrow[8])),
                _mm256_mul_ps(_mm256_loadu_ps(rrow + 9u * MCD_AVX2_DFT_LANES), _mm256_set1_ps(wrow[9])),
                _mm256_mul_ps(_mm256_loadu_ps(rrow + 10u * MCD_AVX2_DFT_LANES), _mm256_set1_ps(wrow[10])),
                _mm256_mul_ps(_mm256_loadu_ps(rrow + 11u * MCD_AVX2_DFT_LANES), _mm256_set1_ps(wrow[11])),
                &q2r0,
                &q2r1,
                &q2r2,
                &q2r3);
            mcd_transpose8x4_out_avx2(
                _mm256_mul_ps(_mm256_loadu_ps(rrow + 12u * MCD_AVX2_DFT_LANES), _mm256_set1_ps(wrow[12])),
                _mm256_mul_ps(_mm256_loadu_ps(rrow + 13u * MCD_AVX2_DFT_LANES), _mm256_set1_ps(wrow[13])),
                _mm256_mul_ps(_mm256_loadu_ps(rrow + 14u * MCD_AVX2_DFT_LANES), _mm256_set1_ps(wrow[14])),
                _mm256_mul_ps(_mm256_loadu_ps(rrow + 15u * MCD_AVX2_DFT_LANES), _mm256_set1_ps(wrow[15])),
                &q3r0,
                &q3r1,
                &q3r2,
                &q3r3);

            const __m256 q0[4] = {q0r0, q0r1, q0r2, q0r3};
            const __m256 q1[4] = {q1r0, q1r1, q1r2, q1r3};
            const __m256 q2[4] = {q2r0, q2r1, q2r2, q2r3};
            const __m256 q3[4] = {q3r0, q3r1, q3r2, q3r3};

            const uint32_t n_lo = (active < 4u) ? active : 4u;
            for (uint32_t k = 0; k < n_lo; k++) {
                const __m256 lo  = _mm256_permute2f128_ps(q0[k], q1[k], 0x20);
                const __m256 hi  = _mm256_permute2f128_ps(q2[k], q3[k], 0x20);
                float*       dst = ar + ox0 + (uint32_t)st * k;
                _mm256_storeu_ps(dst + 0, _mm256_add_ps(_mm256_loadu_ps(dst + 0), lo));
                _mm256_storeu_ps(dst + 8, _mm256_add_ps(_mm256_loadu_ps(dst + 8), hi));
            }
            for (uint32_t k = 0; k + 4u < active; k++) {
                const __m256 lo  = _mm256_permute2f128_ps(q0[k], q1[k], 0x31);
                const __m256 hi  = _mm256_permute2f128_ps(q2[k], q3[k], 0x31);
                float*       dst = ar + ox0 + (uint32_t)st * (k + 4u);
                _mm256_storeu_ps(dst + 0, _mm256_add_ps(_mm256_loadu_ps(dst + 0), lo));
                _mm256_storeu_ps(dst + 8, _mm256_add_ps(_mm256_loadu_ps(dst + 8), hi));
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
                        const size_t slot = (size_t)(y * MCD_DFT_N + x) * MCD_AVX2_DFT_LANES + b;
                        ar[ox] += re[slot] * ctx->win[y * MCD_DFT_N + x];
                    }
                }
            }
        }
    }
}

void svt_mcd_simd_dft_store_band_avx2(McdPlane* dst, const float* acc, uint32_t w, uint32_t y_start, uint32_t y_end,
                                      float oscale, uint32_t pmax) {
    const __m256 voscale = _mm256_set1_ps(oscale);
    const __m256 vhalf   = _mm256_set1_ps(0.5f);
    const __m256 fzero   = _mm256_setzero_ps();
    const __m256 fpmax   = _mm256_set1_ps((float)pmax);

    if (dst->highbd) {
        uint16_t* d = (uint16_t*)dst->data;
        for (uint32_t y = y_start; y < y_end; ++y) {
            uint16_t*    dr = d + (size_t)y * dst->stride;
            const float* ar = acc + (size_t)y * w;
            uint32_t     x  = 0;
            for (; x + 16u <= w; x += 16u) {
                __m256 f0        = _mm256_add_ps(_mm256_mul_ps(_mm256_loadu_ps(ar + x), voscale), vhalf);
                __m256 f1        = _mm256_add_ps(_mm256_mul_ps(_mm256_loadu_ps(ar + x + 8u), voscale), vhalf);
                f0               = _mm256_min_ps(_mm256_max_ps(f0, fzero), fpmax);
                f1               = _mm256_min_ps(_mm256_max_ps(f1, fzero), fpmax);
                const __m256i i0 = _mm256_cvttps_epi32(f0);
                const __m256i i1 = _mm256_cvttps_epi32(f1);
                const __m256i pk = _mm256_permute4x64_epi64(_mm256_packus_epi32(i0, i1), 0xD8);
                _mm256_storeu_si256((__m256i*)(void*)(dr + x), pk);
            }
            for (; x + 8u <= w; x += 8u) {
                __m256 f0        = _mm256_add_ps(_mm256_mul_ps(_mm256_loadu_ps(ar + x), voscale), vhalf);
                f0               = _mm256_min_ps(_mm256_max_ps(f0, fzero), fpmax);
                const __m256i i0 = _mm256_cvttps_epi32(f0);
                const __m128i pk = _mm_packus_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
                _mm_storeu_si128((__m128i*)(void*)(dr + x), pk);
            }
            for (; x < w; ++x) {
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
        for (uint32_t y = y_start; y < y_end; ++y) {
            uint8_t*     dr = d + (size_t)y * dst->stride;
            const float* ar = acc + (size_t)y * w;
            uint32_t     x  = 0;
            for (; x + 16u <= w; x += 16u) {
                __m256 f0         = _mm256_add_ps(_mm256_mul_ps(_mm256_loadu_ps(ar + x), voscale), vhalf);
                __m256 f1         = _mm256_add_ps(_mm256_mul_ps(_mm256_loadu_ps(ar + x + 8u), voscale), vhalf);
                f0                = _mm256_min_ps(_mm256_max_ps(f0, fzero), fpmax);
                f1                = _mm256_min_ps(_mm256_max_ps(f1, fzero), fpmax);
                const __m256i i0  = _mm256_cvttps_epi32(f0);
                const __m256i i1  = _mm256_cvttps_epi32(f1);
                const __m256i p16 = _mm256_permute4x64_epi64(_mm256_packus_epi32(i0, i1), 0xD8);
                const __m128i p8  = _mm_packus_epi16(_mm256_castsi256_si128(p16), _mm256_extracti128_si256(p16, 1));
                _mm_storeu_si128((__m128i*)(void*)(dr + x), p8);
            }
            for (; x < w; ++x) {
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
}

void svt_mcd_simd_dft_store_merge_band_avx2(McdPlane* dst, const McdPlane* src, const float* acc,
                                            const uint16_t* mask_lut, uint32_t w, uint32_t y_start, uint32_t y_end,
                                            float oscale, uint32_t pmax, uint32_t bitdepth) {
    const __m256  voscale = _mm256_set1_ps(oscale);
    const __m256  vhalf_f = _mm256_set1_ps(0.5f);
    const __m256  fzero   = _mm256_setzero_ps();
    const __m256  fpmax   = _mm256_set1_ps((float)pmax);
    const __m256i vpmaxi  = _mm256_set1_epi32((int)pmax);
    const __m256i vhalf_i = _mm256_set1_epi32((int)(pmax >> 1));
    const __m256i v1i     = _mm256_set1_epi32(1);
    const __m256i vmask16 = _mm256_set1_epi32(0xFFFF);

    if (dst->highbd) {
        uint16_t*       d = (uint16_t*)dst->data;
        const uint16_t* s = (const uint16_t*)src->data;
        for (uint32_t y = y_start; y < y_end; ++y) {
            uint16_t*       dr = d + (size_t)y * dst->stride;
            const uint16_t* sr = s + (size_t)y * src->stride;
            const float*    ar = acc + (size_t)y * w;
            uint32_t        x  = 0;
            for (; x + 8u <= w; x += 8u) {
                __m256 f0        = _mm256_add_ps(_mm256_mul_ps(_mm256_loadu_ps(ar + x), voscale), vhalf_f);
                f0               = _mm256_min_ps(_mm256_max_ps(f0, fzero), fpmax);
                const __m256i fv = _mm256_cvttps_epi32(f0);
                const __m256i sv = _mm256_min_epi32(
                    _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(const void*)(sr + x))), vpmaxi);
                const __m256i m     = _mm256_and_si256(_mm256_i32gather_epi32((const int*)mask_lut, sv, 2), vmask16);
                const __m256i inv_m = _mm256_sub_epi32(vpmaxi, m);
                const __m256i num   = _mm256_add_epi32(
                    _mm256_add_epi32(_mm256_mullo_epi32(fv, inv_m), _mm256_mullo_epi32(sv, m)), vhalf_i);
                const __m256i iv = _mm256_min_epi32(
                    _mm256_srli_epi32(
                        _mm256_add_epi32(_mm256_add_epi32(num, v1i), _mm256_srli_epi32(num, (int)bitdepth)),
                        (int)bitdepth),
                    vpmaxi);
                const __m256i pk = _mm256_permute4x64_epi64(_mm256_packs_epi32(iv, iv), _MM_SHUFFLE(3, 1, 2, 0));
                _mm_storeu_si128((__m128i*)(void*)(dr + x), _mm256_castsi256_si128(pk));
            }
            for (; x < w; ++x) {
                int32_t fv = (int32_t)(ar[x] * oscale + 0.5f);
                if (fv < 0) {
                    fv = 0;
                } else if (fv > (int32_t)pmax) {
                    fv = (int32_t)pmax;
                }
                const uint32_t sv  = sr[x] <= pmax ? sr[x] : pmax;
                const uint32_t m   = mask_lut[sv];
                const uint32_t num = (uint32_t)fv * (pmax - m) + sv * m + (pmax >> 1);
                const uint32_t iv  = (num + 1u + (num >> bitdepth)) >> bitdepth;
                dr[x]              = (uint16_t)(iv > pmax ? pmax : iv);
            }
        }
    } else {
        uint8_t*       d = (uint8_t*)dst->data;
        const uint8_t* s = (const uint8_t*)src->data;
        for (uint32_t y = y_start; y < y_end; ++y) {
            uint8_t*       dr = d + (size_t)y * dst->stride;
            const uint8_t* sr = s + (size_t)y * src->stride;
            const float*   ar = acc + (size_t)y * w;
            uint32_t       x  = 0;
            for (; x + 8u <= w; x += 8u) {
                __m256 f0           = _mm256_add_ps(_mm256_mul_ps(_mm256_loadu_ps(ar + x), voscale), vhalf_f);
                f0                  = _mm256_min_ps(_mm256_max_ps(f0, fzero), fpmax);
                const __m256i fv    = _mm256_cvttps_epi32(f0);
                const __m256i sv    = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(const void*)(sr + x)));
                const __m256i m     = _mm256_and_si256(_mm256_i32gather_epi32((const int*)mask_lut, sv, 2), vmask16);
                const __m256i inv_m = _mm256_sub_epi32(vpmaxi, m);
                const __m256i num   = _mm256_add_epi32(
                    _mm256_add_epi32(_mm256_mullo_epi32(fv, inv_m), _mm256_mullo_epi32(sv, m)), vhalf_i);
                const __m256i iv = _mm256_min_epi32(
                    _mm256_srli_epi32(
                        _mm256_add_epi32(_mm256_add_epi32(num, v1i), _mm256_srli_epi32(num, (int)bitdepth)),
                        (int)bitdepth),
                    vpmaxi);
                const __m256i pk = _mm256_permute4x64_epi64(_mm256_packs_epi32(iv, iv), _MM_SHUFFLE(3, 1, 2, 0));
                const __m128i b  = _mm_packus_epi16(_mm256_castsi256_si128(pk), _mm256_extracti128_si256(pk, 1));
                _mm_storel_epi64((__m128i*)(void*)(dr + x), b);
            }
            for (; x < w; ++x) {
                int32_t fv = (int32_t)(ar[x] * oscale + 0.5f);
                if (fv < 0) {
                    fv = 0;
                } else if (fv > (int32_t)pmax) {
                    fv = (int32_t)pmax;
                }
                const uint32_t sv  = sr[x];
                const uint32_t m   = mask_lut[sv];
                const uint32_t num = (uint32_t)fv * (pmax - m) + sv * m + (pmax >> 1);
                const uint32_t iv  = (num + 1u + (num >> bitdepth)) >> bitdepth;
                dr[x]              = (uint8_t)(iv > pmax ? pmax : iv);
            }
        }
    }
}

void svt_mcd_simd_dfttest_band_avx2(const struct McdDftCtx* ctx, const float* pad, uint32_t pdw, uint32_t pw,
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
    float*         im     = fft_buf + (size_t)MCD_DFT_N2 * MCD_AVX2_DFT_LANES;

    for (uint32_t by = by_lo; (int32_t)by < max_by && by + MCD_DFT_N <= ph; by += (uint32_t)st) {
        for (uint32_t bx = 0; bx + MCD_DFT_N <= pw;) {
            uint32_t active = 0;
            while (active < MCD_AVX2_DFT_LANES && bx + (uint32_t)st * active + MCD_DFT_N <= pw) {
                active++;
            }
            mcd_dfttest_group_avx2(
                ctx, pad, pdw, (int32_t)bx, (int32_t)by, off_x, off_y, active, w, y_start, y_end, acc, re, im);
            bx += (uint32_t)st * active;
        }
    }
}

int svt_mcd_simd_dfttest_plane_with_ctx_avx2(const struct McdDftCtx* ctx, const McdPlane* src, McdPlane* dst,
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
    const uint32_t pdw    = pw + (uint32_t)st * (MCD_AVX2_DFT_LANES - 1u);
    if ((size_t)pdw > SIZE_MAX / ph / sizeof(float)) {
        return MCD_ERR_NOMEM;
    }

    McdDftScratch* sc = svt_mcd_dft_scratch_acquire(ctx, pdw, ph, w, h, 2u * MCD_DFT_N2 * MCD_AVX2_DFT_LANES);
    if (!sc) {
        return MCD_ERR_NOMEM;
    }
    int32_t* xmap    = sc->xmap;
    int32_t* ymap    = sc->ymap;
    float*   pad     = sc->pad;
    float*   acc     = sc->acc;
    float*   scratch = sc->fft;

    for (uint32_t x = 0; x < pdw; x++) {
        xmap[x] = mcd_avx2_dft_mirror((int32_t)x - off_x, w);
    }
    for (uint32_t y = 0; y < ph; y++) {
        ymap[y] = mcd_avx2_dft_mirror((int32_t)y - off_y, h);
    }

    const uint32_t ox    = (uint32_t)off_x;
    const uint32_t x_end = ox + w;
    for (uint32_t y = 0; y < ph; y++) {
        const size_t srow = (size_t)ymap[y] * src->stride;
        float*       prow = pad + (size_t)y * pdw;
        if (src->highbd) {
            const uint16_t* s   = (const uint16_t*)src->data + srow;
            const uint16_t* sin = s - ox;
            for (uint32_t x = 0; x < ox; x++) {
                prow[x] = (float)s[(uint32_t)xmap[x]] * iscale;
            }
            for (uint32_t x = ox; x < x_end; x++) {
                prow[x] = (float)sin[x] * iscale;
            }
            for (uint32_t x = x_end; x < pdw; x++) {
                prow[x] = (float)s[(uint32_t)xmap[x]] * iscale;
            }
        } else {
            const uint8_t* s   = (const uint8_t*)src->data + srow;
            const uint8_t* sin = s - ox;
            for (uint32_t x = 0; x < ox; x++) {
                prow[x] = (float)s[(uint32_t)xmap[x]] * iscale;
            }
            for (uint32_t x = ox; x < x_end; x++) {
                prow[x] = (float)sin[x] * iscale;
            }
            for (uint32_t x = x_end; x < pdw; x++) {
                prow[x] = (float)s[(uint32_t)xmap[x]] * iscale;
            }
        }
    }

    {
        float* re = scratch;
        float* im = scratch + (size_t)MCD_DFT_N2 * MCD_AVX2_DFT_LANES;
        for (uint32_t by = 0; by + MCD_DFT_N <= ph; by += (uint32_t)st) {
            for (uint32_t bx = 0; bx + MCD_DFT_N <= pw;) {
                uint32_t active = 0;
                while (active < MCD_AVX2_DFT_LANES && bx + (uint32_t)st * active + MCD_DFT_N <= pw) {
                    active++;
                }
                mcd_dfttest_group_avx2(
                    ctx, pad, pdw, (int32_t)bx, (int32_t)by, off_x, off_y, active, w, 0u, h, acc, re, im);
                bx += (uint32_t)st * active;
            }
        }
    }

    const __m256  voscale = _mm256_set1_ps(oscale);
    const __m256  vhalf   = _mm256_set1_ps(0.5f);
    const __m256i vzero   = _mm256_setzero_si256();
    const __m256i vpmax   = _mm256_set1_epi32((int32_t)pmax);

    if (dst->highbd) {
        uint16_t* d = (uint16_t*)dst->data;
        for (uint32_t y = 0; y < h; y++) {
            uint16_t*    dr = d + (size_t)y * dst->stride;
            const float* ar = acc + (size_t)y * w;
            uint32_t     x  = 0;
            for (; x + 8u <= w; x += 8u) {
                const __m256  f  = _mm256_add_ps(_mm256_mul_ps(_mm256_loadu_ps(ar + x), voscale), vhalf);
                const __m256i iv = _mm256_max_epi32(vzero, _mm256_min_epi32(vpmax, _mm256_cvttps_epi32(f)));
                const __m256i pk = _mm256_permute4x64_epi64(_mm256_packus_epi32(iv, iv), _MM_SHUFFLE(3, 1, 2, 0));
                _mm_storeu_si128((__m128i*)(void*)(dr + x), _mm256_castsi256_si128(pk));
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
            for (; x + 16u <= w; x += 16u) {
                const __m256  f0  = _mm256_add_ps(_mm256_mul_ps(_mm256_loadu_ps(ar + x), voscale), vhalf);
                const __m256  f1  = _mm256_add_ps(_mm256_mul_ps(_mm256_loadu_ps(ar + x + 8u), voscale), vhalf);
                const __m256i iv0 = _mm256_max_epi32(vzero, _mm256_min_epi32(vpmax, _mm256_cvttps_epi32(f0)));
                const __m256i iv1 = _mm256_max_epi32(vzero, _mm256_min_epi32(vpmax, _mm256_cvttps_epi32(f1)));
                const __m256i p16 = _mm256_permute4x64_epi64(_mm256_packus_epi32(iv0, iv1), _MM_SHUFFLE(3, 1, 2, 0));
                const __m128i p8  = _mm_packus_epi16(_mm256_castsi256_si128(p16), _mm256_extracti128_si256(p16, 1));
                _mm_storeu_si128((__m128i*)(void*)(dr + x), p8);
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
