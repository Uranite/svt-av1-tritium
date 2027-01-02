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
// Native R2C 16-block streaming DFTTest kernel; compiled with -mavx512f,bw,dq,vl -ffp-contract=off
#include "definitions.h"

#if EN_AVX512_SUPPORT

#include <immintrin.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "mc_denoise.h"
#include "mc_denoise_simd.h"
#include "mc_denoise_dfttest_ctx.h"
#include "common_dsp_rtcd.h"

#define MCD_AVX512_DFT_EPS (1e-15f)
#define MCD_AVX512_DFT_LANES 16

MCD_DEFINE_FFT16_KERNELS(mcd_avx512, __m512, _mm512_add_ps, _mm512_sub_ps, _mm512_mul_ps, _mm512_set1_ps,
                         _mm512_setzero_ps)

static inline __m512 mcd_join_256_to_512(__m256 lo, __m256 hi) {
    return _mm512_insertf32x8(_mm512_castps256_ps512(lo), hi, 1);
}

static inline void mcd_transpose4x8_256(const float* p, __m256* c0, __m256* c1, __m256* c2, __m256* c3) {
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

static inline void mcd_transpose4x8_step8_256(const float* p, __m256* c0, __m256* c1, __m256* c2, __m256* c3) {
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

static inline void mcd_transpose8x4_out_256(__m256 c0, __m256 c1, __m256 c2, __m256 c3, __m256* r0, __m256* r1,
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

static inline void mcd_filter_r2c_avx512(__m512* r, __m512* im, __m512 gf, int32_t idx, bool zm, int32_t ft,
                                         const struct McdDftCtx* ctx) {
    const __m512 eps  = _mm512_set1_ps(MCD_AVX512_DFT_EPS);
    const __m512 zero = _mm512_setzero_ps();
    const __m512 one  = _mm512_set1_ps(1.0f);
    const __m512 vsig = _mm512_set1_ps(ctx->r2c_sigma[idx]);
    const __m512 wr   = zm ? _mm512_mul_ps(gf, _mm512_set1_ps(ctx->r2c_wfre[idx])) : zero;
    const __m512 wi   = zm ? _mm512_mul_ps(gf, _mm512_set1_ps(ctx->r2c_wfim[idx])) : zero;
    const __m512 real = zm ? _mm512_sub_ps(*r, wr) : *r;
    const __m512 imag = zm ? _mm512_sub_ps(*im, wi) : *im;
    __m512       mult;

    if (ft == 0) {
        const __m512    psd  = _mm512_add_ps(_mm512_mul_ps(real, real), _mm512_mul_ps(imag, imag));
        const __m512    num  = _mm512_sub_ps(psd, vsig);
        const __mmask16 mask = _mm512_cmp_ps_mask(num, zero, _CMP_GT_OQ);
        mult                 = _mm512_mask_blend_ps(mask, zero, _mm512_div_ps(num, _mm512_add_ps(psd, eps)));
    } else if (ft == 2) {
        mult = vsig;
    } else {
        const __m512 psd = _mm512_add_ps(_mm512_mul_ps(real, real), _mm512_mul_ps(imag, imag));
        if (ft == 1) {
            const __mmask16 mask = _mm512_cmp_ps_mask(psd, vsig, _CMP_LT_OQ);
            mult                 = _mm512_mask_blend_ps(mask, one, zero);
        } else if (ft == 3) {
            const __mmask16 ge = _mm512_cmp_ps_mask(psd, _mm512_set1_ps(ctx->pmin_s), _CMP_GE_OQ);
            const __mmask16 le = _mm512_cmp_ps_mask(psd, _mm512_set1_ps(ctx->pmax_s), _CMP_LE_OQ);
            mult               = _mm512_mask_blend_ps((__mmask16)(ge & le), _mm512_set1_ps(ctx->sigma2_s), vsig);
        } else if (ft == 4) {
            const __m512 vpmin = _mm512_set1_ps(ctx->pmin_s);
            const __m512 vpmax = _mm512_set1_ps(ctx->pmax_s);
            const __m512 den   = _mm512_add_ps(_mm512_mul_ps(_mm512_add_ps(psd, vpmin), _mm512_add_ps(psd, vpmax)), eps);
            const __m512 ratio = _mm512_mul_ps(psd, _mm512_div_ps(vpmax, den));
            mult               = _mm512_mul_ps(vsig, _mm512_sqrt_ps(_mm512_max_ps(ratio, zero)));
        } else if (ft == 6) {
            const __m512    num  = _mm512_sub_ps(psd, vsig);
            const __mmask16 mask = _mm512_cmp_ps_mask(num, zero, _CMP_GT_OQ);
            const __m512    div  = _mm512_div_ps(num, _mm512_add_ps(psd, eps));
            mult                 = _mm512_mask_blend_ps(mask, zero, _mm512_sqrt_ps(_mm512_max_ps(div, zero)));
        } else if (ft == 5) {
            float num_a[16], den_a[16], out_a[16];
            _mm512_storeu_ps(num_a, _mm512_sub_ps(psd, vsig));
            _mm512_storeu_ps(den_a, _mm512_add_ps(psd, eps));
            for (int lane = 0; lane < 16; ++lane) {
                out_a[lane] = (num_a[lane] > 0.0f) ? powf(num_a[lane] / den_a[lane], ctx->pmin_s) : 0.0f;
            }
            mult = _mm512_loadu_ps(out_a);
        } else {
            mult = one;
        }
    }
    *r  = zm ? _mm512_add_ps(_mm512_mul_ps(real, mult), wr) : _mm512_mul_ps(real, mult);
    *im = zm ? _mm512_add_ps(_mm512_mul_ps(imag, mult), wi) : _mm512_mul_ps(imag, mult);
}

static void mcd_dfttest_group_r2c_avx512(const struct McdDftCtx* ctx, const float* pad_ring, uint32_t pad_pitch,
                                         int32_t bx, int32_t by, bool ring_wrap, int32_t off_x, int32_t off_y,
                                         uint32_t active, uint32_t w, uint32_t y_start, uint32_t y_end, float* acc_ring,
                                         uint32_t acc_pitch, bool pad_coords) {
    const int32_t st = ctx->step;
    __m512        col_re[MCD_DFT_HALF][MCD_DFT_N];
    __m512        col_im[MCD_DFT_HALF][MCD_DFT_N];
    __m512        dc = _mm512_setzero_ps();

    if ((st == 4 || st == 8) && active == MCD_AVX512_DFT_LANES) {
        for (uint32_t y = 0; y < MCD_DFT_N; ++y) {
            const uint32_t ry   = ring_wrap ? (((uint32_t)(by + (int32_t)y)) & 15u) : (uint32_t)(by + (int32_t)y);
            const float*   prow = pad_ring + (size_t)ry * pad_pitch + bx;
            const float*   wrow = ctx->win + y * MCD_DFT_N;
            __m512         in[MCD_DFT_N], r[MCD_DFT_HALF], im[MCD_DFT_HALF];
            for (uint32_t q = 0; q < 4u; ++q) {
                __m256         lo0, lo1, lo2, lo3, hi0, hi1, hi2, hi3;
                const uint32_t x = q * 4u;
                if (st == 4) {
                    mcd_transpose4x8_256(prow + x, &lo0, &lo1, &lo2, &lo3);
                    mcd_transpose4x8_256(prow + x + 32u, &hi0, &hi1, &hi2, &hi3);
                } else {
                    mcd_transpose4x8_step8_256(prow + x, &lo0, &lo1, &lo2, &lo3);
                    mcd_transpose4x8_step8_256(prow + x + 64u, &hi0, &hi1, &hi2, &hi3);
                }
                in[x + 0u] = _mm512_mul_ps(mcd_join_256_to_512(lo0, hi0), _mm512_set1_ps(wrow[x + 0u]));
                in[x + 1u] = _mm512_mul_ps(mcd_join_256_to_512(lo1, hi1), _mm512_set1_ps(wrow[x + 1u]));
                in[x + 2u] = _mm512_mul_ps(mcd_join_256_to_512(lo2, hi2), _mm512_set1_ps(wrow[x + 2u]));
                in[x + 3u] = _mm512_mul_ps(mcd_join_256_to_512(lo3, hi3), _mm512_set1_ps(wrow[x + 3u]));
            }
            mcd_avx512_rdft16(in, r, im);
            dc = _mm512_add_ps(dc, r[0]);
            for (uint32_t kx = 0; kx < MCD_DFT_HALF; ++kx) {
                col_re[kx][y] = r[kx];
                col_im[kx][y] = im[kx];
            }
        }
    } else {
        const __m512i lane_offsets = _mm512_setr_epi32(0, st, 2 * st, 3 * st, 4 * st, 5 * st, 6 * st, 7 * st,
                                                       8 * st, 9 * st, 10 * st, 11 * st, 12 * st, 13 * st, 14 * st,
                                                       15 * st);
        for (uint32_t y = 0; y < MCD_DFT_N; ++y) {
            const uint32_t ry   = ring_wrap ? (((uint32_t)(by + (int32_t)y)) & 15u) : (uint32_t)(by + (int32_t)y);
            const float*   prow = pad_ring + (size_t)ry * pad_pitch + bx;
            const float*   wrow = ctx->win + y * MCD_DFT_N;
            __m512         in[MCD_DFT_N], r[MCD_DFT_HALF], im[MCD_DFT_HALF];
            for (uint32_t x = 0; x < MCD_DFT_N; ++x) {
                const __m512i ix = _mm512_add_epi32(lane_offsets, _mm512_set1_epi32((int)x));
                in[x]            = _mm512_mul_ps(_mm512_i32gather_ps(ix, prow, 4), _mm512_set1_ps(wrow[x]));
            }
            mcd_avx512_rdft16(in, r, im);
            dc = _mm512_add_ps(dc, r[0]);
            for (uint32_t kx = 0; kx < MCD_DFT_HALF; ++kx) {
                col_re[kx][y] = r[kx];
                col_im[kx][y] = im[kx];
            }
        }
    }

    const bool    zm = ctx->zmean && (ctx->wfre[0] != 0.0f);
    const int32_t ft = ctx->filter_type;
    const __m512  gf = zm ? _mm512_div_ps(dc, _mm512_set1_ps(ctx->wfre[0])) : _mm512_setzero_ps();

    for (uint32_t kx = 0; kx < MCD_DFT_HALF; ++kx) {
        const int32_t base = (int32_t)(kx * MCD_DFT_N);
        if (kx == 0u || kx == 8u) {
            __m512 a[MCD_DFT_HALF], b[MCD_DFT_HALF];
            mcd_avx512_rdft16(col_re[kx], a, b);
            if (!ctx->bypass) {
                if (ft == 0 && zm) {
                    const __m512 eps  = _mm512_set1_ps(MCD_AVX512_DFT_EPS);
                    const __m512 zero = _mm512_setzero_ps();
                    for (uint32_t ky = 0; ky < MCD_DFT_HALF; ++ky) {
                        const int32_t   idx  = base + (int32_t)ky;
                        const __m512    wr   = _mm512_mul_ps(gf, _mm512_set1_ps(ctx->r2c_wfre[idx]));
                        const __m512    wi   = _mm512_mul_ps(gf, _mm512_set1_ps(ctx->r2c_wfim[idx]));
                        const __m512    real = _mm512_sub_ps(a[ky], wr);
                        const __m512    imag = _mm512_sub_ps(b[ky], wi);
                        const __m512    vsig = _mm512_set1_ps(ctx->r2c_sigma[idx]);
                        const __m512    psd  = _mm512_add_ps(_mm512_mul_ps(real, real), _mm512_mul_ps(imag, imag));
                        const __m512    num  = _mm512_sub_ps(psd, vsig);
                        const __mmask16 mask = _mm512_cmp_ps_mask(num, zero, _CMP_GT_OQ);
                        const __m512    mult =
                            _mm512_mask_blend_ps(mask, zero, _mm512_div_ps(num, _mm512_add_ps(psd, eps)));
                        a[ky] = _mm512_add_ps(_mm512_mul_ps(real, mult), wr);
                        b[ky] = _mm512_add_ps(_mm512_mul_ps(imag, mult), wi);
                    }
                } else {
                    for (uint32_t ky = 0; ky < MCD_DFT_HALF; ++ky) {
                        mcd_filter_r2c_avx512(&a[ky], &b[ky], gf, base + (int32_t)ky, zm, ft, ctx);
                    }
                }
            }
            mcd_avx512_irdft16(a, b, col_re[kx]);
            const __m512 z = _mm512_setzero_ps();
            for (uint32_t y = 0; y < MCD_DFT_N; ++y) {
                col_im[kx][y] = z;
            }
        } else {
            mcd_avx512_dft16_c(col_re[kx], col_im[kx], 0);
            if (!ctx->bypass) {
                if (ft == 0 && zm) {
                    const __m512 eps  = _mm512_set1_ps(MCD_AVX512_DFT_EPS);
                    const __m512 zero = _mm512_setzero_ps();
                    for (uint32_t ky = 0; ky < MCD_DFT_N; ++ky) {
                        const int32_t   idx  = base + (int32_t)ky;
                        const __m512    wr   = _mm512_mul_ps(gf, _mm512_set1_ps(ctx->r2c_wfre[idx]));
                        const __m512    wi   = _mm512_mul_ps(gf, _mm512_set1_ps(ctx->r2c_wfim[idx]));
                        const __m512    real = _mm512_sub_ps(col_re[kx][ky], wr);
                        const __m512    imag = _mm512_sub_ps(col_im[kx][ky], wi);
                        const __m512    vsig = _mm512_set1_ps(ctx->r2c_sigma[idx]);
                        const __m512    psd  = _mm512_add_ps(_mm512_mul_ps(real, real), _mm512_mul_ps(imag, imag));
                        const __m512    num  = _mm512_sub_ps(psd, vsig);
                        const __mmask16 mask = _mm512_cmp_ps_mask(num, zero, _CMP_GT_OQ);
                        const __m512    mult =
                            _mm512_mask_blend_ps(mask, zero, _mm512_div_ps(num, _mm512_add_ps(psd, eps)));
                        col_re[kx][ky] = _mm512_add_ps(_mm512_mul_ps(real, mult), wr);
                        col_im[kx][ky] = _mm512_add_ps(_mm512_mul_ps(imag, mult), wi);
                    }
                } else {
                    for (uint32_t ky = 0; ky < MCD_DFT_N; ++ky) {
                        mcd_filter_r2c_avx512(&col_re[kx][ky], &col_im[kx][ky], gf, base + (int32_t)ky, zm, ft, ctx);
                    }
                }
            }
            mcd_avx512_dft16_c(col_re[kx], col_im[kx], 1);
        }
    }

    const int32_t ox0        = pad_coords ? bx : (bx - off_x);
    const bool    fast_store = (st == 4 || st == 8) &&
        (pad_coords || (ox0 >= 0 && ox0 + (int32_t)((uint32_t)st * (active - 1u) + MCD_DFT_N) <= (int32_t)w));

    for (uint32_t y = 0; y < MCD_DFT_N; ++y) {
        const int32_t oy = by + (int32_t)y - off_y;
        if (!pad_coords && (oy < (int32_t)y_start || oy >= (int32_t)y_end)) {
            continue;
        }
        __m512 rr[MCD_DFT_HALF], ii[MCD_DFT_HALF], out[MCD_DFT_N];
        for (uint32_t kx = 0; kx < MCD_DFT_HALF; ++kx) {
            rr[kx] = col_re[kx][y];
            ii[kx] = col_im[kx][y];
        }
        mcd_avx512_irdft16(rr, ii, out);
        const float*   wrow = ctx->win + y * MCD_DFT_N;
        const uint32_t ay   = ring_wrap ? (((uint32_t)(by + (int32_t)y)) & 15u) : (uint32_t)oy;
        float*         ar   = acc_ring + (size_t)ay * acc_pitch;

        if (fast_store) {
            __m512 m[MCD_DFT_N];
            for (uint32_t x = 0; x < MCD_DFT_N; ++x) {
                m[x] = _mm512_mul_ps(out[x], _mm512_set1_ps(wrow[x]));
            }
            __m256 q0lo[4], q1lo[4], q2lo[4], q3lo[4];
            mcd_transpose8x4_out_256(_mm512_castps512_ps256(m[0]), _mm512_castps512_ps256(m[1]),
                                     _mm512_castps512_ps256(m[2]), _mm512_castps512_ps256(m[3]),
                                     &q0lo[0], &q0lo[1], &q0lo[2], &q0lo[3]);
            mcd_transpose8x4_out_256(_mm512_castps512_ps256(m[4]), _mm512_castps512_ps256(m[5]),
                                     _mm512_castps512_ps256(m[6]), _mm512_castps512_ps256(m[7]),
                                     &q1lo[0], &q1lo[1], &q1lo[2], &q1lo[3]);
            mcd_transpose8x4_out_256(_mm512_castps512_ps256(m[8]), _mm512_castps512_ps256(m[9]),
                                     _mm512_castps512_ps256(m[10]), _mm512_castps512_ps256(m[11]),
                                     &q2lo[0], &q2lo[1], &q2lo[2], &q2lo[3]);
            mcd_transpose8x4_out_256(_mm512_castps512_ps256(m[12]), _mm512_castps512_ps256(m[13]),
                                     _mm512_castps512_ps256(m[14]), _mm512_castps512_ps256(m[15]),
                                     &q3lo[0], &q3lo[1], &q3lo[2], &q3lo[3]);
            const uint32_t n0 = (active < 4u) ? active : 4u;
            for (uint32_t k = 0; k < n0; ++k) {
                float*       dst = ar + ox0 + (uint32_t)st * k;
                const __m256 lo  = _mm256_permute2f128_ps(q0lo[k], q1lo[k], 0x20);
                const __m256 hi  = _mm256_permute2f128_ps(q2lo[k], q3lo[k], 0x20);
                _mm512_storeu_ps(dst, _mm512_add_ps(_mm512_loadu_ps(dst), mcd_join_256_to_512(lo, hi)));
            }
            for (uint32_t k = 0; k + 4u < active && k < 4u; ++k) {
                float*       dst = ar + ox0 + (uint32_t)st * (k + 4u);
                const __m256 lo  = _mm256_permute2f128_ps(q0lo[k], q1lo[k], 0x31);
                const __m256 hi  = _mm256_permute2f128_ps(q2lo[k], q3lo[k], 0x31);
                _mm512_storeu_ps(dst, _mm512_add_ps(_mm512_loadu_ps(dst), mcd_join_256_to_512(lo, hi)));
            }
            if (active > 8u) {
                __m256 q0hi[4], q1hi[4], q2hi[4], q3hi[4];
                mcd_transpose8x4_out_256(_mm512_extractf32x8_ps(m[0], 1), _mm512_extractf32x8_ps(m[1], 1),
                                         _mm512_extractf32x8_ps(m[2], 1), _mm512_extractf32x8_ps(m[3], 1),
                                         &q0hi[0], &q0hi[1], &q0hi[2], &q0hi[3]);
                mcd_transpose8x4_out_256(_mm512_extractf32x8_ps(m[4], 1), _mm512_extractf32x8_ps(m[5], 1),
                                         _mm512_extractf32x8_ps(m[6], 1), _mm512_extractf32x8_ps(m[7], 1),
                                         &q1hi[0], &q1hi[1], &q1hi[2], &q1hi[3]);
                mcd_transpose8x4_out_256(_mm512_extractf32x8_ps(m[8], 1), _mm512_extractf32x8_ps(m[9], 1),
                                         _mm512_extractf32x8_ps(m[10], 1), _mm512_extractf32x8_ps(m[11], 1),
                                         &q2hi[0], &q2hi[1], &q2hi[2], &q2hi[3]);
                mcd_transpose8x4_out_256(_mm512_extractf32x8_ps(m[12], 1), _mm512_extractf32x8_ps(m[13], 1),
                                         _mm512_extractf32x8_ps(m[14], 1), _mm512_extractf32x8_ps(m[15], 1),
                                         &q3hi[0], &q3hi[1], &q3hi[2], &q3hi[3]);
                for (uint32_t k = 0; k + 8u < active && k < 4u; ++k) {
                    float*       dst = ar + ox0 + (uint32_t)st * (k + 8u);
                    const __m256 lo  = _mm256_permute2f128_ps(q0hi[k], q1hi[k], 0x20);
                    const __m256 hi  = _mm256_permute2f128_ps(q2hi[k], q3hi[k], 0x20);
                    _mm512_storeu_ps(dst, _mm512_add_ps(_mm512_loadu_ps(dst), mcd_join_256_to_512(lo, hi)));
                }
                for (uint32_t k = 0; k + 12u < active; ++k) {
                    float*       dst = ar + ox0 + (uint32_t)st * (k + 12u);
                    const __m256 lo  = _mm256_permute2f128_ps(q0hi[k], q1hi[k], 0x31);
                    const __m256 hi  = _mm256_permute2f128_ps(q2hi[k], q3hi[k], 0x31);
                    _mm512_storeu_ps(dst, _mm512_add_ps(_mm512_loadu_ps(dst), mcd_join_256_to_512(lo, hi)));
                }
            }
        } else {
            float rows[MCD_DFT_N][MCD_AVX512_DFT_LANES];
            for (uint32_t x = 0; x < MCD_DFT_N; ++x) {
                _mm512_storeu_ps(rows[x], _mm512_mul_ps(out[x], _mm512_set1_ps(wrow[x])));
            }
            for (uint32_t b = 0; b < active; ++b) {
                const int32_t obx = bx + st * (int32_t)b;
                if (pad_coords) {
                    float* dst = ar + obx;
                    for (uint32_t x = 0; x < MCD_DFT_N; ++x) {
                        dst[x] += rows[x][b];
                    }
                } else {
                    for (uint32_t x = 0; x < MCD_DFT_N; ++x) {
                        const int32_t ox = obx + (int32_t)x - off_x;
                        if (ox >= 0 && ox < (int32_t)w) {
                            ar[ox] += rows[x][b];
                        }
                    }
                }
            }
        }
    }
}

static void mcd_dft_fill_pad_row_avx512(const McdPlane* src, const int32_t* xmap, uint32_t sy, uint32_t pdw,
                                        uint32_t ox, uint32_t w, float iscale, float* prow) {
    const size_t   srow  = (size_t)sy * src->stride;
    const uint32_t x_end = ox + w;
    const __m512   visc  = _mm512_set1_ps(iscale);
    if (src->highbd) {
        const uint16_t* s = (const uint16_t*)src->data + srow;
        for (uint32_t x = 0; x < ox; ++x) {
            prow[x] = (float)s[(uint32_t)xmap[x]] * iscale;
        }
        uint32_t x = 0;
        for (; x + 16u <= w; x += 16u) {
            const __m512i vi = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(const void*)(s + x)));
            _mm512_storeu_ps(prow + ox + x, _mm512_mul_ps(_mm512_cvtepi32_ps(vi), visc));
        }
        for (; x < w; ++x) {
            prow[ox + x] = (float)s[x] * iscale;
        }
        for (uint32_t px = x_end; px < pdw; ++px) {
            prow[px] = (float)s[(uint32_t)xmap[px]] * iscale;
        }
    } else {
        const uint8_t* s = (const uint8_t*)src->data + srow;
        for (uint32_t x = 0; x < ox; ++x) {
            prow[x] = (float)s[(uint32_t)xmap[x]] * iscale;
        }
        uint32_t x = 0;
        for (; x + 16u <= w; x += 16u) {
            const __m512i vi = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(const void*)(s + x)));
            _mm512_storeu_ps(prow + ox + x, _mm512_mul_ps(_mm512_cvtepi32_ps(vi), visc));
        }
        for (; x < w; ++x) {
            prow[ox + x] = (float)s[x] * iscale;
        }
        for (uint32_t px = x_end; px < pdw; ++px) {
            prow[px] = (float)s[(uint32_t)xmap[px]] * iscale;
        }
    }
}

void svt_mcd_simd_dft_store_band_avx512(McdPlane* dst, const float* acc, uint32_t w, uint32_t y_start, uint32_t y_end,
                                        float oscale, uint32_t pmax) {
    const __m512 voscale = _mm512_set1_ps(oscale);
    const __m512 vhalf   = _mm512_set1_ps(0.5f);
    const __m512 fzero   = _mm512_setzero_ps();
    const __m512 fpmax   = _mm512_set1_ps((float)pmax);

    if (dst->highbd) {
        uint16_t* d = (uint16_t*)dst->data;
        for (uint32_t y = y_start; y < y_end; ++y) {
            uint16_t*    dr = d + (size_t)y * dst->stride;
            const float* ar = acc + (size_t)y * w;
            uint32_t     x  = 0;
            for (; x + 16u <= w; x += 16u) {
                __m512 f = _mm512_add_ps(_mm512_mul_ps(_mm512_loadu_ps(ar + x), voscale), vhalf);
                f        = _mm512_min_ps(_mm512_max_ps(f, fzero), fpmax);
                _mm256_storeu_si256((__m256i*)(void*)(dr + x), _mm512_cvtusepi32_epi16(_mm512_cvttps_epi32(f)));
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
                __m512 f = _mm512_add_ps(_mm512_mul_ps(_mm512_loadu_ps(ar + x), voscale), vhalf);
                f        = _mm512_min_ps(_mm512_max_ps(f, fzero), fpmax);
                _mm_storeu_si128((__m128i*)(void*)(dr + x), _mm512_cvtusepi32_epi8(_mm512_cvttps_epi32(f)));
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

void svt_mcd_simd_dft_store_merge_band_avx512(McdPlane* dst, const McdPlane* src, const float* acc,
                                              const uint16_t* mask_lut, uint32_t w, uint32_t y_start, uint32_t y_end,
                                              float oscale, uint32_t pmax, uint32_t bitdepth) {
    const __m512  voscale = _mm512_set1_ps(oscale);
    const __m512  vhalf_f = _mm512_set1_ps(0.5f);
    const __m512  fzero   = _mm512_setzero_ps();
    const __m512  fpmax   = _mm512_set1_ps((float)pmax);
    const __m512i vpmaxi  = _mm512_set1_epi32((int)pmax);
    const __m512i vhalf_i = _mm512_set1_epi32((int)(pmax >> 1));
    const __m512i v1i     = _mm512_set1_epi32(1);
    const __m512i vmask16 = _mm512_set1_epi32(0xFFFF);

    if (dst->highbd) {
        uint16_t*       d = (uint16_t*)dst->data;
        const uint16_t* s = (const uint16_t*)src->data;
        for (uint32_t y = y_start; y < y_end; ++y) {
            uint16_t*       dr = d + (size_t)y * dst->stride;
            const uint16_t* sr = s + (size_t)y * src->stride;
            const float*    ar = acc + (size_t)y * w;
            uint32_t        x  = 0;
            for (; x + 16u <= w; x += 16u) {
                __m512 f         = _mm512_add_ps(_mm512_mul_ps(_mm512_loadu_ps(ar + x), voscale), vhalf_f);
                f                = _mm512_min_ps(_mm512_max_ps(f, fzero), fpmax);
                const __m512i fv = _mm512_cvttps_epi32(f);
                const __m512i sv = _mm512_min_epi32(
                    _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(const void*)(sr + x))), vpmaxi);
                const __m512i m     = _mm512_and_si512(_mm512_i32gather_epi32(sv, (const void*)mask_lut, 2), vmask16);
                const __m512i inv_m = _mm512_sub_epi32(vpmaxi, m);
                const __m512i num   = _mm512_add_epi32(
                    _mm512_add_epi32(_mm512_mullo_epi32(fv, inv_m), _mm512_mullo_epi32(sv, m)), vhalf_i);
                const __m512i iv = _mm512_min_epi32(
                    _mm512_srli_epi32(
                        _mm512_add_epi32(_mm512_add_epi32(num, v1i), _mm512_srli_epi32(num, (int)bitdepth)),
                        (int)bitdepth),
                    vpmaxi);
                _mm256_storeu_si256((__m256i*)(void*)(dr + x), _mm512_cvtusepi32_epi16(iv));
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
            for (; x + 16u <= w; x += 16u) {
                __m512 f            = _mm512_add_ps(_mm512_mul_ps(_mm512_loadu_ps(ar + x), voscale), vhalf_f);
                f                   = _mm512_min_ps(_mm512_max_ps(f, fzero), fpmax);
                const __m512i fv    = _mm512_cvttps_epi32(f);
                const __m512i sv    = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(const void*)(sr + x)));
                const __m512i m     = _mm512_and_si512(_mm512_i32gather_epi32(sv, (const void*)mask_lut, 2), vmask16);
                const __m512i inv_m = _mm512_sub_epi32(vpmaxi, m);
                const __m512i num   = _mm512_add_epi32(
                    _mm512_add_epi32(_mm512_mullo_epi32(fv, inv_m), _mm512_mullo_epi32(sv, m)), vhalf_i);
                const __m512i iv = _mm512_min_epi32(
                    _mm512_srli_epi32(
                        _mm512_add_epi32(_mm512_add_epi32(num, v1i), _mm512_srli_epi32(num, (int)bitdepth)),
                        (int)bitdepth),
                    vpmaxi);
                _mm_storeu_si128((__m128i*)(void*)(dr + x), _mm512_cvtusepi32_epi8(iv));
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

static inline void mcd_dft_flush_row_avx512(const McdPlane* src, McdPlane* dst, const float* arow, uint32_t oy,
                                            uint32_t w, float oscale, uint32_t pmax, uint32_t bitdepth,
                                            const uint16_t* mask_lut) {
    McdPlane drow;
    drow.w      = w;
    drow.h      = 1u;
    drow.stride = dst->stride;
    drow.highbd = dst->highbd;
    drow.data   = dst->highbd ? (void*)((uint16_t*)dst->data + (size_t)oy * dst->stride)
                              : (void*)((uint8_t*)dst->data + (size_t)oy * dst->stride);
    if (mask_lut) {
        McdPlane srow;
        srow.w      = w;
        srow.h      = 1u;
        srow.stride = src->stride;
        srow.highbd = src->highbd;
        srow.data   = src->highbd ? (void*)((const uint16_t*)src->data + (size_t)oy * src->stride)
                                  : (void*)((const uint8_t*)src->data + (size_t)oy * src->stride);
        svt_mcd_simd_dft_store_merge_band_avx512(&drow, &srow, arow, mask_lut, w, 0u, 1u, oscale, pmax, bitdepth);
    } else {
        svt_mcd_simd_dft_store_band_avx512(&drow, arow, w, 0u, 1u, oscale, pmax);
    }
}

void svt_mcd_simd_dfttest_band_avx512(const struct McdDftCtx* ctx, const float* pad, uint32_t pdw, uint32_t pw,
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

    for (uint32_t by = by_lo; (int32_t)by < max_by && by + MCD_DFT_N <= ph; by += (uint32_t)st) {
        for (uint32_t bx = 0; bx + MCD_DFT_N <= pw;) {
            uint32_t active = 0;
            while (active < MCD_AVX512_DFT_LANES && bx + (uint32_t)st * active + MCD_DFT_N <= pw) {
                ++active;
            }
            mcd_dfttest_group_r2c_avx512(
                ctx, pad, pdw, (int32_t)bx, (int32_t)by, false, off_x, off_y, active, w, y_start, y_end, acc, w, false);
            bx += (uint32_t)st * active;
        }
    }
}

int svt_mcd_simd_dfttest_stream_band_avx512(const struct McdDftCtx* ctx, const McdPlane* src, McdPlane* dst,
                                            uint32_t bitdepth, uint32_t y_start, uint32_t y_end,
                                            const uint16_t* mask_lut, struct McdDftScratch* sc) {
    if (ctx->sbsize != MCD_DFT_N) {
        return svt_mcd_simd_dfttest_stream_band_c(ctx, src, dst, bitdepth, y_start, y_end, mask_lut, sc);
    }
    const uint32_t w         = src->w;
    const uint32_t h         = src->h;
    const int32_t  st        = ctx->step;
    const uint32_t margin    = (uint32_t)(((MCD_DFT_N - st) > st) ? (MCD_DFT_N - st) : st);
    const uint32_t rem_w     = w % MCD_DFT_N;
    const uint32_t rem_h     = h % MCD_DFT_N;
    const uint32_t pw        = w + (rem_w ? MCD_DFT_N - rem_w : 0u) + 2u * margin;
    const uint32_t ph        = h + (rem_h ? MCD_DFT_N - rem_h : 0u) + 2u * margin;
    const uint32_t pdw       = pw + (uint32_t)st * (MCD_AVX512_DFT_LANES - 1u);
    const uint32_t pad_pitch = (pdw + 15u) & ~15u;
    const uint32_t acc_pitch = (pw + 15u) & ~15u;
    const int32_t  off_x     = (int32_t)((pw - w) / 2u);
    const int32_t  off_y     = (int32_t)((ph - h) / 2u);
    const uint32_t pmax      = (1u << bitdepth) - 1u;
    const float    iscale    = 1.0f / (float)(1u << (bitdepth - 8u));
    const float    oscale    = (float)(1u << (bitdepth - 8u));

    if ((size_t)MCD_DFT_N > SIZE_MAX / (size_t)pad_pitch / sizeof(float)) {
        return MCD_ERR_NOMEM;
    }

    const size_t pad_floats = (size_t)MCD_DFT_N * pad_pitch;
    const size_t acc_floats = (size_t)MCD_DFT_N * acc_pitch;
    const bool   own_sc     = (sc == NULL);
    if (own_sc) {
        sc = svt_mcd_dft_scratch_acquire_ring(ctx, pdw, 0u, pad_floats, acc_floats, 0u);
        if (!sc) {
            return MCD_ERR_NOMEM;
        }
    }

    int32_t* xmap     = sc->xmap;
    float*   pad_ring = sc->pad;
    float*   acc_ring = sc->acc;
    for (uint32_t x = 0; x < pdw; ++x) {
        xmap[x] = mcd_dft_mirror((int32_t)x - off_x, w);
    }

    const int32_t  min_by = (int32_t)y_start + off_y - (MCD_DFT_N - 1);
    const uint32_t by_lo  = (min_by <= 0) ? 0u : (uint32_t)(((min_by + st - 1) / st) * st);
    const uint32_t by_hi  = (uint32_t)((int32_t)y_end + off_y);
    uint32_t       next_y = by_lo;
    uint32_t       by     = by_lo;

    memset(acc_ring, 0, acc_floats * sizeof(float));

    for (; by < by_hi && by + MCD_DFT_N <= ph; by += (uint32_t)st) {
        for (; next_y < by + MCD_DFT_N; ++next_y) {
            const uint32_t sy = (uint32_t)mcd_dft_mirror((int32_t)next_y - off_y, h);
            mcd_dft_fill_pad_row_avx512(
                src, xmap, sy, pdw, (uint32_t)off_x, w, iscale, pad_ring + (size_t)(next_y & 15u) * pad_pitch);
        }
        for (uint32_t bx = 0; bx + MCD_DFT_N <= pw;) {
            uint32_t active = 0;
            while (active < MCD_AVX512_DFT_LANES && bx + (uint32_t)st * active + MCD_DFT_N <= pw) {
                ++active;
            }
            mcd_dfttest_group_r2c_avx512(ctx,
                                         pad_ring,
                                         pad_pitch,
                                         (int32_t)bx,
                                         (int32_t)by,
                                         true,
                                         off_x,
                                         off_y,
                                         active,
                                         w,
                                         y_start,
                                         y_end,
                                         acc_ring,
                                         acc_pitch,
                                         true);
            bx += (uint32_t)st * active;
        }
        for (uint32_t y = by; y < by + (uint32_t)st; ++y) {
            float*        arow = acc_ring + (size_t)(y & 15u) * acc_pitch;
            const int32_t oy   = (int32_t)y - off_y;
            if (oy >= (int32_t)y_start && oy < (int32_t)y_end) {
                mcd_dft_flush_row_avx512(src, dst, arow + off_x, (uint32_t)oy, w, oscale, pmax, bitdepth, mask_lut);
            }
            memset(arow, 0, (size_t)pw * sizeof(float));
        }
    }
    for (uint32_t y = by; y < by_hi && y < ph; ++y) {
        const int32_t oy = (int32_t)y - off_y;
        if (oy >= (int32_t)y_start && oy < (int32_t)y_end) {
            const float* arow = acc_ring + (size_t)(y & 15u) * acc_pitch;
            mcd_dft_flush_row_avx512(src, dst, arow + off_x, (uint32_t)oy, w, oscale, pmax, bitdepth, mask_lut);
        }
    }

    if (own_sc) {
        svt_mcd_dft_scratch_release(ctx, sc);
    }
    return MCD_SUCCESS;
}

int svt_mcd_simd_dfttest_plane_with_ctx_avx512(const struct McdDftCtx* ctx, const McdPlane* src, McdPlane* dst,
                                               uint32_t bitdepth) {
    if (!ctx || !src || !dst || !src->data || (bitdepth != 8u && bitdepth != 10u && bitdepth != 12u) ||
        src->highbd != (bitdepth > 8u)) {
        return MCD_ERR_PARAM;
    }
    if (ctx->sbsize != MCD_DFT_N) {
        return svt_mcd_simd_dfttest_plane_with_ctx_c(ctx, src, dst, bitdepth);
    }
    const uint32_t w = src->w;
    const uint32_t h = src->h;
    if (w == 0u || h == 0u || src->stride < w || w > INT32_MAX || h > INT32_MAX) {
        return MCD_ERR_PARAM;
    }

    const size_t elem_size = src->highbd ? sizeof(uint16_t) : sizeof(uint8_t);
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

    return svt_mcd_simd_dfttest_stream_band_avx512(ctx, src, dst, bitdepth, 0u, h, NULL, NULL);
}

#endif // EN_AVX512_SUPPORT
