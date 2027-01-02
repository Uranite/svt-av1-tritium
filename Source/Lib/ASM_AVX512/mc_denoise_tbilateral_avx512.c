/*
 * Copyright (c) 2005-2006, Kevin Stone (tritical)
 * Copyright (c) 2015-2024, dubhater (vapoursynth-tbilateral)
 * Copyright (c) 2026, Uranite
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 2 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA.
 */
// double-precision 8-wide gather/accumulate for bit-exact parity with scalar reference
#include "definitions.h"

#if EN_AVX512_SUPPORT

#include <immintrin.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#include "mc_denoise_tbilateral.h"
#include "common_dsp_rtcd.h"

#define TBIL_MINS_SIMD512 0.00000000000001
#define TBIL_SIMD512_SYMM_MAX_DIAM 15
#define TBIL_SIMD512_MED_MAX_WIN (TBIL_SIMD512_SYMM_MAX_DIAM * TBIL_SIMD512_SYMM_MAX_DIAM)

typedef struct TbilTapAvx512 {
    int32_t val;
    double  w;
} TbilTapAvx512;

static inline int32_t tbil_wmed9_avx512(const int32_t vals[9], const double wts[9], int32_t c0, bool cw,
                                        double cw_weight) {
    TbilTapAvx512 taps[10];
    double        total = 0.0;
    for (int k = 0; k < 9; ++k) {
        taps[k].val = vals[k];
        taps[k].w   = wts[k];
        total += wts[k];
    }
    if (total < TBIL_MINS_SIMD512) {
        return c0;
    }
    int n = 9;
    if (cw) {
        taps[9].val = c0;
        taps[9].w   = cw_weight;
        n           = 10;
        total += cw_weight;
    }
    for (int i = 1; i < n; ++i) {
        const TbilTapAvx512 key = taps[i];
        int                 j   = i - 1;
        while (j >= 0 && taps[j].val > key.val) {
            taps[j + 1] = taps[j];
            --j;
        }
        taps[j + 1] = key;
    }
    const double half = total * 0.5;
    double       acc  = 0.0;
    for (int i = 0; i < n;) {
        const int32_t v = taps[i].val;
        double        g = taps[i].w;
        ++i;
        while (i < n && taps[i].val == v) {
            g += taps[i].w;
            ++i;
        }
        acc += g;
        if (acc > half) {
            return v;
        }
    }
    return taps[n - 1].val;
}

static inline __m256i load8_u8_i32(const uint8_t* p) {
    return _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(const void*)p));
}

static inline __m256i load8_u16_i32(const uint16_t* p) {
    return _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(const void*)p));
}

void svt_mcd_simd_tbil_mean_row_u8_avx512(const uint8_t* src_top, const uint8_t* src_cur, uint8_t* dst, uint32_t stride,
                                          uint32_t width, int32_t diameter, const double* spatial_w,
                                          const double* diff_w_center, bool d2) {
    const int32_t radius = diameter >> 1;
    const int32_t mid_p  = (int32_t)width - radius;
    const __m512d vhalf  = _mm512_set1_pd(0.5);
    const int32_t win    = diameter * diameter;
    int32_t       x      = radius;

    if (d2 && diameter <= TBIL_SIMD512_SYMM_MAX_DIAM) {
        for (; x + 8 <= mid_p; x += 8) {
            __m512d       wt_buf[(TBIL_SIMD512_MED_MAX_WIN + 1) / 2];
            __m512d       wsum = _mm512_setzero_pd();
            __m512d       sumw = _mm512_setzero_pd();
            const __m256i vc0  = load8_u8_i32(src_cur + x);
            const __m256i vcp  = _mm256_slli_epi32(vc0, 1);
            int32_t       widx = 0;

            for (int32_t u = 0; u <= radius; ++u) {
                const uint8_t* r1   = src_top + (size_t)u * stride + (x - radius);
                const uint8_t* r2   = src_top + (size_t)(diameter - 1 - u) * stride + (x - radius);
                const int32_t  vmax = (u < radius) ? diameter : (radius + 1);
                for (int32_t v = 0; v < vmax; ++v, ++widx) {
                    const __m256i vs1  = load8_u8_i32(r1 + v);
                    const __m256i diff = _mm256_sub_epi32(_mm256_sub_epi32(vcp, vs1),
                                                          load8_u8_i32(r2 + (diameter - 1 - v)));
                    const __m512d vdw  = _mm512_i32gather_pd(diff, diff_w_center, 8);
                    const __m512d vwt  = _mm512_mul_pd(_mm512_set1_pd(spatial_w[widx]), vdw);
                    wt_buf[widx]       = vwt;
                    wsum               = _mm512_add_pd(wsum, _mm512_mul_pd(_mm512_cvtepi32_pd(vs1), vwt));
                    sumw               = _mm512_add_pd(sumw, vwt);
                }
            }
            for (int32_t u = radius; u < diameter; ++u) {
                const uint8_t* r1     = src_top + (size_t)u * stride + (x - radius);
                const int32_t  vstart = (u == radius) ? (radius + 1) : 0;
                for (int32_t v = vstart; v < diameter; ++v, ++widx) {
                    const __m256i vs1 = load8_u8_i32(r1 + v);
                    const __m512d vwt = wt_buf[win - 1 - widx];
                    wsum              = _mm512_add_pd(wsum, _mm512_mul_pd(_mm512_cvtepi32_pd(vs1), vwt));
                    sumw              = _mm512_add_pd(sumw, vwt);
                }
            }
            double sw_arr[8];
            _mm512_storeu_pd(sw_arr, sumw);
            const __mmask8 ok      = _mm512_cmp_pd_mask(sumw, _mm512_set1_pd(TBIL_MINS_SIMD512), _CMP_GE_OQ);
            const __m512d  safe_sw = _mm512_mask_blend_pd(ok, _mm512_set1_pd(1.0), sumw);
            const __m256i  vres    = _mm512_cvttpd_epi32(_mm512_add_pd(_mm512_div_pd(wsum, safe_sw), vhalf));
            int32_t        out8[8];
            _mm256_storeu_si256((__m256i*)(void*)out8, vres);
            for (int k = 0; k < 8; ++k) {
                dst[x + k] = (sw_arr[k] >= TBIL_MINS_SIMD512) ? (uint8_t)out8[k] : src_cur[x + k];
            }
        }
    } else {
        for (; x + 8 <= mid_p; x += 8) {
            __m512d       wsum = _mm512_setzero_pd();
            __m512d       sumw = _mm512_setzero_pd();
            const __m256i vc0  = load8_u8_i32(src_cur + x);
            const __m256i vcp  = d2 ? _mm256_slli_epi32(vc0, 1) : vc0;
            int32_t       widx = 0;

            for (int32_t u = 0; u < diameter; ++u) {
                const uint8_t* r1 = src_top + (size_t)u * stride + (x - radius);
                const uint8_t* r2 = d2 ? (src_top + (size_t)(diameter - 1 - u) * stride + (x - radius)) : NULL;
                for (int32_t v = 0; v < diameter; ++v, ++widx) {
                    const __m256i vs1  = load8_u8_i32(r1 + v);
                    __m256i       diff = _mm256_sub_epi32(vcp, vs1);
                    if (d2) {
                        diff = _mm256_sub_epi32(diff, load8_u8_i32(r2 + (diameter - 1 - v)));
                    }
                    const __m512d vdw = _mm512_i32gather_pd(diff, diff_w_center, 8);
                    const __m512d vwt = _mm512_mul_pd(_mm512_set1_pd(spatial_w[widx]), vdw);
                    wsum              = _mm512_add_pd(wsum, _mm512_mul_pd(_mm512_cvtepi32_pd(vs1), vwt));
                    sumw              = _mm512_add_pd(sumw, vwt);
                }
            }
            double sw_arr[8];
            _mm512_storeu_pd(sw_arr, sumw);
            const __mmask8 ok      = _mm512_cmp_pd_mask(sumw, _mm512_set1_pd(TBIL_MINS_SIMD512), _CMP_GE_OQ);
            const __m512d  safe_sw = _mm512_mask_blend_pd(ok, _mm512_set1_pd(1.0), sumw);
            const __m256i  vres    = _mm512_cvttpd_epi32(_mm512_add_pd(_mm512_div_pd(wsum, safe_sw), vhalf));
            int32_t        out8[8];
            _mm256_storeu_si256((__m256i*)(void*)out8, vres);
            for (int k = 0; k < 8; ++k) {
                dst[x + k] = (sw_arr[k] >= TBIL_MINS_SIMD512) ? (uint8_t)out8[k] : src_cur[x + k];
            }
        }
    }
    if (x < mid_p) {
        svt_mcd_simd_tbil_mean_row_u8_c(src_top + (x - radius),
                                        src_cur + (x - radius),
                                        dst + (x - radius),
                                        stride,
                                        width - (uint32_t)(x - radius),
                                        diameter,
                                        spatial_w,
                                        diff_w_center,
                                        d2);
    }
}

void svt_mcd_simd_tbil_mean_row_u16_avx512(const uint16_t* src_top, const uint16_t* src_cur, uint16_t* dst,
                                           uint32_t stride, uint32_t width, int32_t diameter, const double* spatial_w,
                                           const double* diff_w_center, bool d2) {
    const int32_t radius = diameter >> 1;
    const int32_t mid_p  = (int32_t)width - radius;
    const __m512d vhalf  = _mm512_set1_pd(0.5);
    const int32_t win    = diameter * diameter;
    int32_t       x      = radius;

    if (d2 && diameter <= TBIL_SIMD512_SYMM_MAX_DIAM) {
        for (; x + 8 <= mid_p; x += 8) {
            __m512d       wt_buf[(TBIL_SIMD512_MED_MAX_WIN + 1) / 2];
            __m512d       wsum = _mm512_setzero_pd();
            __m512d       sumw = _mm512_setzero_pd();
            const __m256i vc0  = load8_u16_i32(src_cur + x);
            const __m256i vcp  = _mm256_slli_epi32(vc0, 1);
            int32_t       widx = 0;

            for (int32_t u = 0; u <= radius; ++u) {
                const uint16_t* r1   = src_top + (size_t)u * stride + (x - radius);
                const uint16_t* r2   = src_top + (size_t)(diameter - 1 - u) * stride + (x - radius);
                const int32_t   vmax = (u < radius) ? diameter : (radius + 1);
                for (int32_t v = 0; v < vmax; ++v, ++widx) {
                    const __m256i vs1  = load8_u16_i32(r1 + v);
                    const __m256i diff = _mm256_sub_epi32(_mm256_sub_epi32(vcp, vs1),
                                                          load8_u16_i32(r2 + (diameter - 1 - v)));
                    const __m512d vdw  = _mm512_i32gather_pd(diff, diff_w_center, 8);
                    const __m512d vwt  = _mm512_mul_pd(_mm512_set1_pd(spatial_w[widx]), vdw);
                    wt_buf[widx]       = vwt;
                    wsum               = _mm512_add_pd(wsum, _mm512_mul_pd(_mm512_cvtepi32_pd(vs1), vwt));
                    sumw               = _mm512_add_pd(sumw, vwt);
                }
            }
            for (int32_t u = radius; u < diameter; ++u) {
                const uint16_t* r1     = src_top + (size_t)u * stride + (x - radius);
                const int32_t   vstart = (u == radius) ? (radius + 1) : 0;
                for (int32_t v = vstart; v < diameter; ++v, ++widx) {
                    const __m256i vs1 = load8_u16_i32(r1 + v);
                    const __m512d vwt = wt_buf[win - 1 - widx];
                    wsum              = _mm512_add_pd(wsum, _mm512_mul_pd(_mm512_cvtepi32_pd(vs1), vwt));
                    sumw              = _mm512_add_pd(sumw, vwt);
                }
            }
            double sw_arr[8];
            _mm512_storeu_pd(sw_arr, sumw);
            const __mmask8 ok      = _mm512_cmp_pd_mask(sumw, _mm512_set1_pd(TBIL_MINS_SIMD512), _CMP_GE_OQ);
            const __m512d  safe_sw = _mm512_mask_blend_pd(ok, _mm512_set1_pd(1.0), sumw);
            const __m256i  vres    = _mm512_cvttpd_epi32(_mm512_add_pd(_mm512_div_pd(wsum, safe_sw), vhalf));
            int32_t        out8[8];
            _mm256_storeu_si256((__m256i*)(void*)out8, vres);
            for (int k = 0; k < 8; ++k) {
                dst[x + k] = (sw_arr[k] >= TBIL_MINS_SIMD512) ? (uint16_t)out8[k] : src_cur[x + k];
            }
        }
    } else {
        for (; x + 8 <= mid_p; x += 8) {
            __m512d       wsum = _mm512_setzero_pd();
            __m512d       sumw = _mm512_setzero_pd();
            const __m256i vc0  = load8_u16_i32(src_cur + x);
            const __m256i vcp  = d2 ? _mm256_slli_epi32(vc0, 1) : vc0;
            int32_t       widx = 0;

            for (int32_t u = 0; u < diameter; ++u) {
                const uint16_t* r1 = src_top + (size_t)u * stride + (x - radius);
                const uint16_t* r2 = d2 ? (src_top + (size_t)(diameter - 1 - u) * stride + (x - radius)) : NULL;
                for (int32_t v = 0; v < diameter; ++v, ++widx) {
                    const __m256i vs1  = load8_u16_i32(r1 + v);
                    __m256i       diff = _mm256_sub_epi32(vcp, vs1);
                    if (d2) {
                        diff = _mm256_sub_epi32(diff, load8_u16_i32(r2 + (diameter - 1 - v)));
                    }
                    const __m512d vdw = _mm512_i32gather_pd(diff, diff_w_center, 8);
                    const __m512d vwt = _mm512_mul_pd(_mm512_set1_pd(spatial_w[widx]), vdw);
                    wsum              = _mm512_add_pd(wsum, _mm512_mul_pd(_mm512_cvtepi32_pd(vs1), vwt));
                    sumw              = _mm512_add_pd(sumw, vwt);
                }
            }
            double sw_arr[8];
            _mm512_storeu_pd(sw_arr, sumw);
            const __mmask8 ok      = _mm512_cmp_pd_mask(sumw, _mm512_set1_pd(TBIL_MINS_SIMD512), _CMP_GE_OQ);
            const __m512d  safe_sw = _mm512_mask_blend_pd(ok, _mm512_set1_pd(1.0), sumw);
            const __m256i  vres    = _mm512_cvttpd_epi32(_mm512_add_pd(_mm512_div_pd(wsum, safe_sw), vhalf));
            int32_t        out8[8];
            _mm256_storeu_si256((__m256i*)(void*)out8, vres);
            for (int k = 0; k < 8; ++k) {
                dst[x + k] = (sw_arr[k] >= TBIL_MINS_SIMD512) ? (uint16_t)out8[k] : src_cur[x + k];
            }
        }
    }
    if (x < mid_p) {
        svt_mcd_simd_tbil_mean_row_u16_c(src_top + (x - radius),
                                         src_cur + (x - radius),
                                         dst + (x - radius),
                                         stride,
                                         width - (uint32_t)(x - radius),
                                         diameter,
                                         spatial_w,
                                         diff_w_center,
                                         d2);
    }
}

void svt_mcd_simd_tbil_med3_row_u8_avx512(const uint8_t* src_top, const uint8_t* src_cur, uint8_t* dst, uint32_t stride,
                                          uint32_t width, const double* spatial_w, const double* diff_w_center, bool d2,
                                          bool cw, double cw_weight) {
    const uint8_t* r0 = src_top;
    const uint8_t* r1 = src_top + stride;
    const uint8_t* r2 = src_top + (size_t)2 * stride;
    uint32_t       x  = 1;

    for (; x + 8 < width; x += 8) {
        const __m256i vp[9] = {
            load8_u8_i32(r0 + x - 1),
            load8_u8_i32(r0 + x),
            load8_u8_i32(r0 + x + 1),
            load8_u8_i32(r1 + x - 1),
            load8_u8_i32(r1 + x),
            load8_u8_i32(r1 + x + 1),
            load8_u8_i32(r2 + x - 1),
            load8_u8_i32(r2 + x),
            load8_u8_i32(r2 + x + 1),
        };
        const __m256i vc0 = vp[4];
        const __m256i vcp = d2 ? _mm256_slli_epi32(vc0, 1) : vc0;

        int32_t vals[8][9];
        double  wts[8][9];
        for (int k = 0; k < 9; ++k) {
            __m256i diff = _mm256_sub_epi32(vcp, vp[k]);
            if (d2) {
                diff = _mm256_sub_epi32(diff, vp[8 - k]);
            }
            const __m512d vw = _mm512_mul_pd(_mm512_set1_pd(spatial_w[k]), _mm512_i32gather_pd(diff, diff_w_center, 8));
            int32_t       pv[8];
            double        wv[8];
            _mm256_storeu_si256((__m256i*)(void*)pv, vp[k]);
            _mm512_storeu_pd(wv, vw);
            for (int lane = 0; lane < 8; ++lane) {
                vals[lane][k] = pv[lane];
                wts[lane][k]  = wv[lane];
            }
        }
        for (int lane = 0; lane < 8; ++lane) {
            dst[x + (uint32_t)lane] = (uint8_t)tbil_wmed9_avx512(vals[lane], wts[lane], vals[lane][4], cw, cw_weight);
        }
    }
    if (x + 1 < width) {
        svt_mcd_simd_tbil_med3_row_u8_c(src_top + x - 1,
                                        src_cur + x - 1,
                                        dst + x - 1,
                                        stride,
                                        width - x + 1,
                                        spatial_w,
                                        diff_w_center,
                                        d2,
                                        cw,
                                        cw_weight);
    }
}

void svt_mcd_simd_tbil_med3_row_u16_avx512(const uint16_t* src_top, const uint16_t* src_cur, uint16_t* dst,
                                           uint32_t stride, uint32_t width, const double* spatial_w,
                                           const double* diff_w_center, bool d2, bool cw, double cw_weight) {
    const uint16_t* r0 = src_top;
    const uint16_t* r1 = src_top + stride;
    const uint16_t* r2 = src_top + (size_t)2 * stride;
    uint32_t        x  = 1;

    for (; x + 8 < width; x += 8) {
        const __m256i vp[9] = {
            load8_u16_i32(r0 + x - 1),
            load8_u16_i32(r0 + x),
            load8_u16_i32(r0 + x + 1),
            load8_u16_i32(r1 + x - 1),
            load8_u16_i32(r1 + x),
            load8_u16_i32(r1 + x + 1),
            load8_u16_i32(r2 + x - 1),
            load8_u16_i32(r2 + x),
            load8_u16_i32(r2 + x + 1),
        };
        const __m256i vc0 = vp[4];
        const __m256i vcp = d2 ? _mm256_slli_epi32(vc0, 1) : vc0;

        int32_t vals[8][9];
        double  wts[8][9];
        for (int k = 0; k < 9; ++k) {
            __m256i diff = _mm256_sub_epi32(vcp, vp[k]);
            if (d2) {
                diff = _mm256_sub_epi32(diff, vp[8 - k]);
            }
            const __m512d vw = _mm512_mul_pd(_mm512_set1_pd(spatial_w[k]), _mm512_i32gather_pd(diff, diff_w_center, 8));
            int32_t       pv[8];
            double        wv[8];
            _mm256_storeu_si256((__m256i*)(void*)pv, vp[k]);
            _mm512_storeu_pd(wv, vw);
            for (int lane = 0; lane < 8; ++lane) {
                vals[lane][k] = pv[lane];
                wts[lane][k]  = wv[lane];
            }
        }
        for (int lane = 0; lane < 8; ++lane) {
            dst[x + (uint32_t)lane] = (uint16_t)tbil_wmed9_avx512(vals[lane], wts[lane], vals[lane][4], cw, cw_weight);
        }
    }
    if (x + 1 < width) {
        svt_mcd_simd_tbil_med3_row_u16_c(src_top + x - 1,
                                         src_cur + x - 1,
                                         dst + x - 1,
                                         stride,
                                         width - x + 1,
                                         spatial_w,
                                         diff_w_center,
                                         d2,
                                         cw,
                                         cw_weight);
    }
}

void svt_mcd_simd_tbil_med_row_u8_avx512(const uint8_t* src_top, const uint8_t* src_cur, uint8_t* dst, uint32_t stride,
                                         uint32_t width, int32_t diameter, const double* spatial_w,
                                         const double* diff_w_center, bool d2, bool cw, double cw_weight,
                                         double* hist) {
    double        local_hist[256];
    double*       use_hist = hist ? hist : local_hist;
    const int32_t radius   = diameter >> 1;
    const int32_t mid_p    = (int32_t)width - radius;
    const int32_t win      = diameter * diameter;
    int32_t       x        = radius;
    int32_t       vals_s[8 * TBIL_SIMD512_MED_MAX_WIN];
    double        wts_s[8 * TBIL_SIMD512_MED_MAX_WIN];
    int32_t*      vals_h = NULL;
    double*       wts_h  = NULL;
    int32_t*      vals   = vals_s;
    double*       wts    = wts_s;
    if (win > TBIL_SIMD512_MED_MAX_WIN) {
        vals_h = (int32_t*)malloc(8u * (size_t)win * sizeof(int32_t));
        wts_h  = (double*)malloc(8u * (size_t)win * sizeof(double));
        if (!vals_h || !wts_h) {
            free(vals_h);
            free(wts_h);
            svt_mcd_simd_tbil_med_row_u8_c(
                src_top, src_cur, dst, stride, width, diameter, spatial_w, diff_w_center, d2, cw, cw_weight, hist);
            return;
        }
        vals = vals_h;
        wts  = wts_h;
    }

    for (; x + 8 <= mid_p; x += 8) {
        const __m256i vc0 = load8_u8_i32(src_cur + x);
        const __m256i vcp = d2 ? _mm256_slli_epi32(vc0, 1) : vc0;
        int32_t       c0_arr[8];
        _mm256_storeu_si256((__m256i*)(void*)c0_arr, vc0);

        if (d2) {
            int32_t widx = 0;
            for (int32_t u = 0; u <= radius; ++u) {
                const uint8_t* r1   = src_top + (size_t)u * stride + (x - radius);
                const uint8_t* r2   = src_top + (size_t)(diameter - 1 - u) * stride + (x - radius);
                const int32_t  vmax = (u < radius) ? diameter : (radius + 1);
                for (int32_t v = 0; v < vmax; ++v, ++widx) {
                    const __m256i vs1  = load8_u8_i32(r1 + v);
                    const __m256i vs2  = load8_u8_i32(r2 + (diameter - 1 - v));
                    const __m256i diff = _mm256_sub_epi32(_mm256_sub_epi32(vcp, vs1), vs2);
                    const __m512d vw   = _mm512_mul_pd(_mm512_set1_pd(spatial_w[widx]),
                                                       _mm512_i32gather_pd(diff, diff_w_center, 8));
                    int32_t       pv1[8], pv2[8];
                    double        wv[8];
                    _mm256_storeu_si256((__m256i*)(void*)pv1, vs1);
                    _mm256_storeu_si256((__m256i*)(void*)pv2, vs2);
                    _mm512_storeu_pd(wv, vw);
                    const int32_t sym = win - 1 - widx;
                    for (int lane = 0; lane < 8; ++lane) {
                        vals[lane * win + widx] = pv1[lane];
                        wts[lane * win + widx]  = wv[lane];
                        vals[lane * win + sym]  = pv2[lane];
                        wts[lane * win + sym]   = wv[lane];
                    }
                }
            }
        } else {
            int32_t widx = 0;
            for (int32_t u = 0; u < diameter; ++u) {
                const uint8_t* r1 = src_top + (size_t)u * stride + (x - radius);
                for (int32_t v = 0; v < diameter; ++v, ++widx) {
                    const __m256i vs1  = load8_u8_i32(r1 + v);
                    const __m256i diff = _mm256_sub_epi32(vcp, vs1);
                    const __m512d vw   = _mm512_mul_pd(_mm512_set1_pd(spatial_w[widx]),
                                                       _mm512_i32gather_pd(diff, diff_w_center, 8));
                    int32_t       pv[8];
                    double        wv[8];
                    _mm256_storeu_si256((__m256i*)(void*)pv, vs1);
                    _mm512_storeu_pd(wv, vw);
                    for (int lane = 0; lane < 8; ++lane) {
                        vals[lane * win + widx] = pv[lane];
                        wts[lane * win + widx]  = wv[lane];
                    }
                }
            }
        }

        for (int lane = 0; lane < 8; ++lane) {
            dst[x + lane] = (uint8_t)mcd_tbil_wmed_bitmask(
                vals + lane * win, wts + lane * win, win, c0_arr[lane], cw, c0_arr[lane], cw_weight, use_hist);
        }
    }
    free(vals_h);
    free(wts_h);
    if (x < mid_p) {
        svt_mcd_simd_tbil_med_row_u8_c(src_top + (x - radius),
                                       src_cur + (x - radius),
                                       dst + (x - radius),
                                       stride,
                                       width - (uint32_t)(x - radius),
                                       diameter,
                                       spatial_w,
                                       diff_w_center,
                                       d2,
                                       cw,
                                       cw_weight,
                                       use_hist);
    }
}

void svt_mcd_simd_tbil_med_row_u16_avx512(const uint16_t* src_top, const uint16_t* src_cur, uint16_t* dst,
                                          uint32_t stride, uint32_t width, int32_t diameter, const double* spatial_w,
                                          const double* diff_w_center, bool d2, bool cw, double cw_weight,
                                          int32_t pixel_max, double* hist) {
    if (!hist || pixel_max > 4095) {
        svt_mcd_simd_tbil_med_row_u16_c(src_top,
                                        src_cur,
                                        dst,
                                        stride,
                                        width,
                                        diameter,
                                        spatial_w,
                                        diff_w_center,
                                        d2,
                                        cw,
                                        cw_weight,
                                        pixel_max,
                                        hist);
        return;
    }
    const int32_t radius = diameter >> 1;
    const int32_t mid_p  = (int32_t)width - radius;
    const int32_t win    = diameter * diameter;
    int32_t       x      = radius;
    int32_t       vals_s[8 * TBIL_SIMD512_MED_MAX_WIN];
    double        wts_s[8 * TBIL_SIMD512_MED_MAX_WIN];
    int32_t*      vals_h = NULL;
    double*       wts_h  = NULL;
    int32_t*      vals   = vals_s;
    double*       wts    = wts_s;
    if (win > TBIL_SIMD512_MED_MAX_WIN) {
        vals_h = (int32_t*)malloc(8u * (size_t)win * sizeof(int32_t));
        wts_h  = (double*)malloc(8u * (size_t)win * sizeof(double));
        if (!vals_h || !wts_h) {
            free(vals_h);
            free(wts_h);
            svt_mcd_simd_tbil_med_row_u16_c(src_top,
                                            src_cur,
                                            dst,
                                            stride,
                                            width,
                                            diameter,
                                            spatial_w,
                                            diff_w_center,
                                            d2,
                                            cw,
                                            cw_weight,
                                            pixel_max,
                                            hist);
            return;
        }
        vals = vals_h;
        wts  = wts_h;
    }

    for (; x + 8 <= mid_p; x += 8) {
        const __m256i vc0 = load8_u16_i32(src_cur + x);
        const __m256i vcp = d2 ? _mm256_slli_epi32(vc0, 1) : vc0;
        int32_t       c0_arr[8];
        _mm256_storeu_si256((__m256i*)(void*)c0_arr, vc0);

        if (d2) {
            int32_t widx = 0;
            for (int32_t u = 0; u <= radius; ++u) {
                const uint16_t* r1   = src_top + (size_t)u * stride + (x - radius);
                const uint16_t* r2   = src_top + (size_t)(diameter - 1 - u) * stride + (x - radius);
                const int32_t   vmax = (u < radius) ? diameter : (radius + 1);
                for (int32_t v = 0; v < vmax; ++v, ++widx) {
                    const __m256i vs1  = load8_u16_i32(r1 + v);
                    const __m256i vs2  = load8_u16_i32(r2 + (diameter - 1 - v));
                    const __m256i diff = _mm256_sub_epi32(_mm256_sub_epi32(vcp, vs1), vs2);
                    const __m512d vw   = _mm512_mul_pd(_mm512_set1_pd(spatial_w[widx]),
                                                       _mm512_i32gather_pd(diff, diff_w_center, 8));
                    int32_t       pv1[8], pv2[8];
                    double        wv[8];
                    _mm256_storeu_si256((__m256i*)(void*)pv1, vs1);
                    _mm256_storeu_si256((__m256i*)(void*)pv2, vs2);
                    _mm512_storeu_pd(wv, vw);
                    const int32_t sym = win - 1 - widx;
                    for (int lane = 0; lane < 8; ++lane) {
                        vals[lane * win + widx] = pv1[lane];
                        wts[lane * win + widx]  = wv[lane];
                        vals[lane * win + sym]  = pv2[lane];
                        wts[lane * win + sym]   = wv[lane];
                    }
                }
            }
        } else {
            int32_t widx = 0;
            for (int32_t u = 0; u < diameter; ++u) {
                const uint16_t* r1 = src_top + (size_t)u * stride + (x - radius);
                for (int32_t v = 0; v < diameter; ++v, ++widx) {
                    const __m256i vs1  = load8_u16_i32(r1 + v);
                    const __m256i diff = _mm256_sub_epi32(vcp, vs1);
                    const __m512d vw   = _mm512_mul_pd(_mm512_set1_pd(spatial_w[widx]),
                                                       _mm512_i32gather_pd(diff, diff_w_center, 8));
                    int32_t       pv[8];
                    double        wv[8];
                    _mm256_storeu_si256((__m256i*)(void*)pv, vs1);
                    _mm512_storeu_pd(wv, vw);
                    for (int lane = 0; lane < 8; ++lane) {
                        vals[lane * win + widx] = pv[lane];
                        wts[lane * win + widx]  = wv[lane];
                    }
                }
            }
        }

        for (int lane = 0; lane < 8; ++lane) {
            dst[x + lane] = (uint16_t)mcd_tbil_wmed_bitmask(
                vals + lane * win, wts + lane * win, win, c0_arr[lane], cw, c0_arr[lane], cw_weight, hist);
        }
    }
    free(vals_h);
    free(wts_h);
    if (x < mid_p) {
        svt_mcd_simd_tbil_med_row_u16_c(src_top + (x - radius),
                                        src_cur + (x - radius),
                                        dst + (x - radius),
                                        stride,
                                        width - (uint32_t)(x - radius),
                                        diameter,
                                        spatial_w,
                                        diff_w_center,
                                        d2,
                                        cw,
                                        cw_weight,
                                        pixel_max,
                                        hist);
    }
}

#endif /* EN_AVX512_SUPPORT */
