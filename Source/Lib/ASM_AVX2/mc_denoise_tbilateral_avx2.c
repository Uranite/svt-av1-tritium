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
// double-precision 4-wide gather/accumulate for bit-exact parity with scalar reference
#include <immintrin.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include <stdlib.h>
#include "mc_denoise_tbilateral.h"
#include "common_dsp_rtcd.h"

#define TBIL_MINS_SIMD 0.00000000000001
#define TBIL_SIMD_SYMM_MAX_DIAM 15
#define TBIL_SIMD_MED_MAX_WIN (TBIL_SIMD_SYMM_MAX_DIAM * TBIL_SIMD_SYMM_MAX_DIAM)

typedef struct TbilTapAvx2 {
    int32_t val;
    double  w;
} TbilTapAvx2;

static inline int32_t tbil_wmed9_avx2(const int32_t vals[9], const double wts[9], int32_t c0, bool cw,
                                      double cw_weight) {
    TbilTapAvx2 taps[10];
    double      total = 0.0;
    for (int k = 0; k < 9; ++k) {
        taps[k].val = vals[k];
        taps[k].w   = wts[k];
        total += wts[k];
    }
    if (total < TBIL_MINS_SIMD) {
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
        const TbilTapAvx2 key = taps[i];
        int               j   = i - 1;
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

static inline __m128i load4_u8_i32(const uint8_t* p) {
    uint32_t raw;
    memcpy(&raw, p, sizeof(raw));
    return _mm_cvtepu8_epi32(_mm_cvtsi32_si128((int32_t)raw));
}

static inline __m128i load4_u16_i32(const uint16_t* p) {
    return _mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i*)(const void*)p));
}

static inline __m256d tbil_gather4_pd(const double* tbl, __m128i idx) {
    int32_t d[4];
    _mm_storeu_si128((__m128i*)(void*)d, idx);
    return _mm256_set_pd(tbl[d[3]], tbl[d[2]], tbl[d[1]], tbl[d[0]]);
}

void svt_mcd_simd_tbil_mean_row_u8_avx2(const uint8_t* src_top, const uint8_t* src_cur, uint8_t* dst, uint32_t stride,
                                        uint32_t width, int32_t diameter, const double* spatial_w,
                                        const double* diff_w_center, bool d2) {
    const int32_t radius = diameter >> 1;
    const int32_t mid_p  = (int32_t)width - radius;
    const __m256d vhalf  = _mm256_set1_pd(0.5);
    const int32_t win    = diameter * diameter;
    int32_t       x      = radius;

    if (d2 && diameter <= TBIL_SIMD_SYMM_MAX_DIAM) {
        for (; x + 4 <= mid_p; x += 4) {
            __m256d       wt_buf[(TBIL_SIMD_MED_MAX_WIN + 1) / 2];
            __m256d       wsum = _mm256_setzero_pd();
            __m256d       sumw = _mm256_setzero_pd();
            const __m128i vc0  = load4_u8_i32(src_cur + x);
            const __m128i vcp  = _mm_slli_epi32(vc0, 1);
            int32_t       widx = 0;

            for (int32_t u = 0; u <= radius; ++u) {
                const uint8_t* r1   = src_top + (size_t)u * stride + (x - radius);
                const uint8_t* r2   = src_top + (size_t)(diameter - 1 - u) * stride + (x - radius);
                const int32_t  vmax = (u < radius) ? diameter : (radius + 1);
                for (int32_t v = 0; v < vmax; ++v, ++widx) {
                    const __m128i vs1  = load4_u8_i32(r1 + v);
                    const __m128i diff = _mm_sub_epi32(_mm_sub_epi32(vcp, vs1), load4_u8_i32(r2 + (diameter - 1 - v)));
                    const __m256d vdw  = tbil_gather4_pd(diff_w_center, diff);
                    const __m256d vwt  = _mm256_mul_pd(_mm256_set1_pd(spatial_w[widx]), vdw);
                    wt_buf[widx]       = vwt;
                    wsum               = _mm256_add_pd(wsum, _mm256_mul_pd(_mm256_cvtepi32_pd(vs1), vwt));
                    sumw               = _mm256_add_pd(sumw, vwt);
                }
            }
            for (int32_t u = radius; u < diameter; ++u) {
                const uint8_t* r1     = src_top + (size_t)u * stride + (x - radius);
                const int32_t  vstart = (u == radius) ? (radius + 1) : 0;
                for (int32_t v = vstart; v < diameter; ++v, ++widx) {
                    const __m128i vs1 = load4_u8_i32(r1 + v);
                    const __m256d vwt = wt_buf[win - 1 - widx];
                    wsum              = _mm256_add_pd(wsum, _mm256_mul_pd(_mm256_cvtepi32_pd(vs1), vwt));
                    sumw              = _mm256_add_pd(sumw, vwt);
                }
            }
            double sw_arr[4];
            _mm256_storeu_pd(sw_arr, sumw);
            const __m256d ok      = _mm256_cmp_pd(sumw, _mm256_set1_pd(TBIL_MINS_SIMD), _CMP_GE_OQ);
            const __m256d safe_sw = _mm256_blendv_pd(_mm256_set1_pd(1.0), sumw, ok);
            const __m128i vres    = _mm256_cvttpd_epi32(_mm256_add_pd(_mm256_div_pd(wsum, safe_sw), vhalf));
            int32_t       out4[4];
            _mm_storeu_si128((__m128i*)(void*)out4, vres);
            for (int k = 0; k < 4; ++k) {
                dst[x + k] = (sw_arr[k] >= TBIL_MINS_SIMD) ? (uint8_t)out4[k] : src_cur[x + k];
            }
        }
    } else {
        for (; x + 4 <= mid_p; x += 4) {
            __m256d       wsum = _mm256_setzero_pd();
            __m256d       sumw = _mm256_setzero_pd();
            const __m128i vc0  = load4_u8_i32(src_cur + x);
            const __m128i vcp  = d2 ? _mm_slli_epi32(vc0, 1) : vc0;
            int32_t       widx = 0;

            for (int32_t u = 0; u < diameter; ++u) {
                const uint8_t* r1 = src_top + (size_t)u * stride + (x - radius);
                const uint8_t* r2 = d2 ? (src_top + (size_t)(diameter - 1 - u) * stride + (x - radius)) : NULL;
                for (int32_t v = 0; v < diameter; ++v, ++widx) {
                    const __m128i vs1  = load4_u8_i32(r1 + v);
                    __m128i       diff = _mm_sub_epi32(vcp, vs1);
                    if (d2) {
                        diff = _mm_sub_epi32(diff, load4_u8_i32(r2 + (diameter - 1 - v)));
                    }
                    const __m256d vdw = tbil_gather4_pd(diff_w_center, diff);
                    const __m256d vwt = _mm256_mul_pd(_mm256_set1_pd(spatial_w[widx]), vdw);
                    wsum              = _mm256_add_pd(wsum, _mm256_mul_pd(_mm256_cvtepi32_pd(vs1), vwt));
                    sumw              = _mm256_add_pd(sumw, vwt);
                }
            }
            double sw_arr[4];
            _mm256_storeu_pd(sw_arr, sumw);
            const __m256d ok      = _mm256_cmp_pd(sumw, _mm256_set1_pd(TBIL_MINS_SIMD), _CMP_GE_OQ);
            const __m256d safe_sw = _mm256_blendv_pd(_mm256_set1_pd(1.0), sumw, ok);
            const __m128i vres    = _mm256_cvttpd_epi32(_mm256_add_pd(_mm256_div_pd(wsum, safe_sw), vhalf));
            int32_t       out4[4];
            _mm_storeu_si128((__m128i*)(void*)out4, vres);
            for (int k = 0; k < 4; ++k) {
                dst[x + k] = (sw_arr[k] >= TBIL_MINS_SIMD) ? (uint8_t)out4[k] : src_cur[x + k];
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

void svt_mcd_simd_tbil_mean_row_u16_avx2(const uint16_t* src_top, const uint16_t* src_cur, uint16_t* dst,
                                         uint32_t stride, uint32_t width, int32_t diameter, const double* spatial_w,
                                         const double* diff_w_center, bool d2) {
    const int32_t radius = diameter >> 1;
    const int32_t mid_p  = (int32_t)width - radius;
    const __m256d vhalf  = _mm256_set1_pd(0.5);
    const int32_t win    = diameter * diameter;
    int32_t       x      = radius;

    if (d2 && diameter <= TBIL_SIMD_SYMM_MAX_DIAM) {
        for (; x + 4 <= mid_p; x += 4) {
            __m256d       wt_buf[(TBIL_SIMD_MED_MAX_WIN + 1) / 2];
            __m256d       wsum = _mm256_setzero_pd();
            __m256d       sumw = _mm256_setzero_pd();
            const __m128i vc0  = load4_u16_i32(src_cur + x);
            const __m128i vcp  = _mm_slli_epi32(vc0, 1);
            int32_t       widx = 0;

            for (int32_t u = 0; u <= radius; ++u) {
                const uint16_t* r1   = src_top + (size_t)u * stride + (x - radius);
                const uint16_t* r2   = src_top + (size_t)(diameter - 1 - u) * stride + (x - radius);
                const int32_t   vmax = (u < radius) ? diameter : (radius + 1);
                for (int32_t v = 0; v < vmax; ++v, ++widx) {
                    const __m128i vs1  = load4_u16_i32(r1 + v);
                    const __m128i diff = _mm_sub_epi32(_mm_sub_epi32(vcp, vs1), load4_u16_i32(r2 + (diameter - 1 - v)));
                    const __m256d vdw  = tbil_gather4_pd(diff_w_center, diff);
                    const __m256d vwt  = _mm256_mul_pd(_mm256_set1_pd(spatial_w[widx]), vdw);
                    wt_buf[widx]       = vwt;
                    wsum               = _mm256_add_pd(wsum, _mm256_mul_pd(_mm256_cvtepi32_pd(vs1), vwt));
                    sumw               = _mm256_add_pd(sumw, vwt);
                }
            }
            for (int32_t u = radius; u < diameter; ++u) {
                const uint16_t* r1     = src_top + (size_t)u * stride + (x - radius);
                const int32_t   vstart = (u == radius) ? (radius + 1) : 0;
                for (int32_t v = vstart; v < diameter; ++v, ++widx) {
                    const __m128i vs1 = load4_u16_i32(r1 + v);
                    const __m256d vwt = wt_buf[win - 1 - widx];
                    wsum              = _mm256_add_pd(wsum, _mm256_mul_pd(_mm256_cvtepi32_pd(vs1), vwt));
                    sumw              = _mm256_add_pd(sumw, vwt);
                }
            }
            double sw_arr[4];
            _mm256_storeu_pd(sw_arr, sumw);
            const __m256d ok      = _mm256_cmp_pd(sumw, _mm256_set1_pd(TBIL_MINS_SIMD), _CMP_GE_OQ);
            const __m256d safe_sw = _mm256_blendv_pd(_mm256_set1_pd(1.0), sumw, ok);
            const __m128i vres    = _mm256_cvttpd_epi32(_mm256_add_pd(_mm256_div_pd(wsum, safe_sw), vhalf));
            int32_t       out4[4];
            _mm_storeu_si128((__m128i*)(void*)out4, vres);
            for (int k = 0; k < 4; ++k) {
                dst[x + k] = (sw_arr[k] >= TBIL_MINS_SIMD) ? (uint16_t)out4[k] : src_cur[x + k];
            }
        }
    } else {
        for (; x + 4 <= mid_p; x += 4) {
            __m256d       wsum = _mm256_setzero_pd();
            __m256d       sumw = _mm256_setzero_pd();
            const __m128i vc0  = load4_u16_i32(src_cur + x);
            const __m128i vcp  = d2 ? _mm_slli_epi32(vc0, 1) : vc0;
            int32_t       widx = 0;

            for (int32_t u = 0; u < diameter; ++u) {
                const uint16_t* r1 = src_top + (size_t)u * stride + (x - radius);
                const uint16_t* r2 = d2 ? (src_top + (size_t)(diameter - 1 - u) * stride + (x - radius)) : NULL;
                for (int32_t v = 0; v < diameter; ++v, ++widx) {
                    const __m128i vs1  = load4_u16_i32(r1 + v);
                    __m128i       diff = _mm_sub_epi32(vcp, vs1);
                    if (d2) {
                        diff = _mm_sub_epi32(diff, load4_u16_i32(r2 + (diameter - 1 - v)));
                    }
                    const __m256d vdw = tbil_gather4_pd(diff_w_center, diff);
                    const __m256d vwt = _mm256_mul_pd(_mm256_set1_pd(spatial_w[widx]), vdw);
                    wsum              = _mm256_add_pd(wsum, _mm256_mul_pd(_mm256_cvtepi32_pd(vs1), vwt));
                    sumw              = _mm256_add_pd(sumw, vwt);
                }
            }
            double sw_arr[4];
            _mm256_storeu_pd(sw_arr, sumw);
            const __m256d ok      = _mm256_cmp_pd(sumw, _mm256_set1_pd(TBIL_MINS_SIMD), _CMP_GE_OQ);
            const __m256d safe_sw = _mm256_blendv_pd(_mm256_set1_pd(1.0), sumw, ok);
            const __m128i vres    = _mm256_cvttpd_epi32(_mm256_add_pd(_mm256_div_pd(wsum, safe_sw), vhalf));
            int32_t       out4[4];
            _mm_storeu_si128((__m128i*)(void*)out4, vres);
            for (int k = 0; k < 4; ++k) {
                dst[x + k] = (sw_arr[k] >= TBIL_MINS_SIMD) ? (uint16_t)out4[k] : src_cur[x + k];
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

void svt_mcd_simd_tbil_med3_row_u8_avx2(const uint8_t* src_top, const uint8_t* src_cur, uint8_t* dst, uint32_t stride,
                                        uint32_t width, const double* spatial_w, const double* diff_w_center, bool d2,
                                        bool cw, double cw_weight) {
    const uint8_t* r0 = src_top;
    const uint8_t* r1 = src_top + stride;
    const uint8_t* r2 = src_top + (size_t)2 * stride;
    uint32_t       x  = 1;

    for (; x + 4 < width; x += 4) {
        for (int lane = 0; lane < 4; ++lane) {
            const uint32_t lx   = x + (uint32_t)lane;
            const int32_t  p[9] = {
                (int32_t)r0[lx - 1], (int32_t)r0[lx], (int32_t)r0[lx + 1],
                (int32_t)r1[lx - 1], (int32_t)r1[lx], (int32_t)r1[lx + 1],
                (int32_t)r2[lx - 1], (int32_t)r2[lx], (int32_t)r2[lx + 1],
            };
            const int32_t cp = d2 ? (p[4] << 1) : p[4];
            double        w[9];
            for (int k = 0; k < 9; ++k) {
                const int32_t diff = d2 ? (cp - p[k] - p[8 - k]) : (cp - p[k]);
                w[k]               = spatial_w[k] * diff_w_center[diff];
            }
            dst[lx] = (uint8_t)tbil_wmed9_avx2(p, w, p[4], cw, cw_weight);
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

void svt_mcd_simd_tbil_med3_row_u16_avx2(const uint16_t* src_top, const uint16_t* src_cur, uint16_t* dst,
                                         uint32_t stride, uint32_t width, const double* spatial_w,
                                         const double* diff_w_center, bool d2, bool cw, double cw_weight) {
    const uint16_t* r0 = src_top;
    const uint16_t* r1 = src_top + stride;
    const uint16_t* r2 = src_top + (size_t)2 * stride;
    uint32_t        x  = 1;

    for (; x + 4 < width; x += 4) {
        for (int lane = 0; lane < 4; ++lane) {
            const uint32_t lx   = x + (uint32_t)lane;
            const int32_t  p[9] = {
                (int32_t)r0[lx - 1], (int32_t)r0[lx], (int32_t)r0[lx + 1],
                (int32_t)r1[lx - 1], (int32_t)r1[lx], (int32_t)r1[lx + 1],
                (int32_t)r2[lx - 1], (int32_t)r2[lx], (int32_t)r2[lx + 1],
            };
            const int32_t cp = d2 ? (p[4] << 1) : p[4];
            double        w[9];
            for (int k = 0; k < 9; ++k) {
                const int32_t diff = d2 ? (cp - p[k] - p[8 - k]) : (cp - p[k]);
                w[k]               = spatial_w[k] * diff_w_center[diff];
            }
            dst[lx] = (uint16_t)tbil_wmed9_avx2(p, w, p[4], cw, cw_weight);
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

void svt_mcd_simd_tbil_med_row_u8_avx2(const uint8_t* src_top, const uint8_t* src_cur, uint8_t* dst, uint32_t stride,
                                       uint32_t width, int32_t diameter, const double* spatial_w,
                                       const double* diff_w_center, bool d2, bool cw, double cw_weight, double* hist) {
    double        local_hist[256];
    double*       use_hist = hist ? hist : local_hist;
    const int32_t radius   = diameter >> 1;
    const int32_t mid_p    = (int32_t)width - radius;
    const int32_t win      = diameter * diameter;
    int32_t       x        = radius;
    int32_t       vals_s[4 * TBIL_SIMD_MED_MAX_WIN];
    double        wts_s[4 * TBIL_SIMD_MED_MAX_WIN];
    int32_t*      vals_h = NULL;
    double*       wts_h  = NULL;
    int32_t*      vals   = vals_s;
    double*       wts    = wts_s;
    if (win > TBIL_SIMD_MED_MAX_WIN) {
        vals_h = (int32_t*)malloc(4u * (size_t)win * sizeof(int32_t));
        wts_h  = (double*)malloc(4u * (size_t)win * sizeof(double));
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

    if (d2) {
        for (; x + 4 <= mid_p; x += 4) {
            const int32_t c00 = (int32_t)src_cur[x + 0];
            const int32_t c01 = (int32_t)src_cur[x + 1];
            const int32_t c02 = (int32_t)src_cur[x + 2];
            const int32_t c03 = (int32_t)src_cur[x + 3];
            const int32_t cp0 = c00 << 1, cp1 = c01 << 1, cp2 = c02 << 1, cp3 = c03 << 1;
            int32_t       widx = 0;
            for (int32_t u = 0; u <= radius; ++u) {
                const uint8_t* r1   = src_top + (size_t)u * stride + (x - radius);
                const uint8_t* r2   = src_top + (size_t)(diameter - 1 - u) * stride + (x - radius);
                const int32_t  vmax = (u < radius) ? diameter : (radius + 1);
                for (int32_t v = 0; v < vmax; ++v, ++widx) {
                    const int32_t s10 = (int32_t)r1[v + 0], s11 = (int32_t)r1[v + 1];
                    const int32_t s12 = (int32_t)r1[v + 2], s13 = (int32_t)r1[v + 3];
                    const int32_t o   = diameter - 1 - v;
                    const int32_t s20 = (int32_t)r2[o + 0], s21 = (int32_t)r2[o + 1];
                    const int32_t s22 = (int32_t)r2[o + 2], s23 = (int32_t)r2[o + 3];
                    const __m256d vdw = _mm256_set_pd(diff_w_center[cp3 - s13 - s23],
                                                      diff_w_center[cp2 - s12 - s22],
                                                      diff_w_center[cp1 - s11 - s21],
                                                      diff_w_center[cp0 - s10 - s20]);
                    const __m256d vw  = _mm256_mul_pd(_mm256_set1_pd(spatial_w[widx]), vdw);
                    double        wv[4];
                    _mm256_storeu_pd(wv, vw);
                    const int32_t sym = win - 1 - widx;
                    vals[0 * win + widx] = s10; wts[0 * win + widx] = wv[0]; vals[0 * win + sym] = s20; wts[0 * win + sym] = wv[0];
                    vals[1 * win + widx] = s11; wts[1 * win + widx] = wv[1]; vals[1 * win + sym] = s21; wts[1 * win + sym] = wv[1];
                    vals[2 * win + widx] = s12; wts[2 * win + widx] = wv[2]; vals[2 * win + sym] = s22; wts[2 * win + sym] = wv[2];
                    vals[3 * win + widx] = s13; wts[3 * win + widx] = wv[3]; vals[3 * win + sym] = s23; wts[3 * win + sym] = wv[3];
                }
            }
            dst[x + 0] = (uint8_t)mcd_tbil_wmed_bitmask(vals + 0 * win, wts + 0 * win, win, c00, cw, c00, cw_weight, use_hist);
            dst[x + 1] = (uint8_t)mcd_tbil_wmed_bitmask(vals + 1 * win, wts + 1 * win, win, c01, cw, c01, cw_weight, use_hist);
            dst[x + 2] = (uint8_t)mcd_tbil_wmed_bitmask(vals + 2 * win, wts + 2 * win, win, c02, cw, c02, cw_weight, use_hist);
            dst[x + 3] = (uint8_t)mcd_tbil_wmed_bitmask(vals + 3 * win, wts + 3 * win, win, c03, cw, c03, cw_weight, use_hist);
        }
    } else {
        for (; x + 4 <= mid_p; x += 4) {
            const int32_t c00 = (int32_t)src_cur[x + 0];
            const int32_t c01 = (int32_t)src_cur[x + 1];
            const int32_t c02 = (int32_t)src_cur[x + 2];
            const int32_t c03 = (int32_t)src_cur[x + 3];
            int32_t       widx = 0;
            for (int32_t u = 0; u < diameter; ++u) {
                const uint8_t* r1 = src_top + (size_t)u * stride + (x - radius);
                for (int32_t v = 0; v < diameter; ++v, ++widx) {
                    const int32_t s10 = (int32_t)r1[v + 0], s11 = (int32_t)r1[v + 1];
                    const int32_t s12 = (int32_t)r1[v + 2], s13 = (int32_t)r1[v + 3];
                    const __m256d vdw = _mm256_set_pd(diff_w_center[c03 - s13],
                                                      diff_w_center[c02 - s12],
                                                      diff_w_center[c01 - s11],
                                                      diff_w_center[c00 - s10]);
                    const __m256d vw  = _mm256_mul_pd(_mm256_set1_pd(spatial_w[widx]), vdw);
                    double        wv[4];
                    _mm256_storeu_pd(wv, vw);
                    vals[0 * win + widx] = s10; wts[0 * win + widx] = wv[0];
                    vals[1 * win + widx] = s11; wts[1 * win + widx] = wv[1];
                    vals[2 * win + widx] = s12; wts[2 * win + widx] = wv[2];
                    vals[3 * win + widx] = s13; wts[3 * win + widx] = wv[3];
                }
            }
            dst[x + 0] = (uint8_t)mcd_tbil_wmed_bitmask(vals + 0 * win, wts + 0 * win, win, c00, cw, c00, cw_weight, use_hist);
            dst[x + 1] = (uint8_t)mcd_tbil_wmed_bitmask(vals + 1 * win, wts + 1 * win, win, c01, cw, c01, cw_weight, use_hist);
            dst[x + 2] = (uint8_t)mcd_tbil_wmed_bitmask(vals + 2 * win, wts + 2 * win, win, c02, cw, c02, cw_weight, use_hist);
            dst[x + 3] = (uint8_t)mcd_tbil_wmed_bitmask(vals + 3 * win, wts + 3 * win, win, c03, cw, c03, cw_weight, use_hist);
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

void svt_mcd_simd_tbil_med_row_u16_avx2(const uint16_t* src_top, const uint16_t* src_cur, uint16_t* dst,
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
    int32_t       vals_s[4 * TBIL_SIMD_MED_MAX_WIN];
    double        wts_s[4 * TBIL_SIMD_MED_MAX_WIN];
    int32_t*      vals_h = NULL;
    double*       wts_h  = NULL;
    int32_t*      vals   = vals_s;
    double*       wts    = wts_s;
    if (win > TBIL_SIMD_MED_MAX_WIN) {
        vals_h = (int32_t*)malloc(4u * (size_t)win * sizeof(int32_t));
        wts_h  = (double*)malloc(4u * (size_t)win * sizeof(double));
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

    if (d2) {
        for (; x + 4 <= mid_p; x += 4) {
            const int32_t c00 = (int32_t)src_cur[x + 0];
            const int32_t c01 = (int32_t)src_cur[x + 1];
            const int32_t c02 = (int32_t)src_cur[x + 2];
            const int32_t c03 = (int32_t)src_cur[x + 3];
            const int32_t cp0 = c00 << 1, cp1 = c01 << 1, cp2 = c02 << 1, cp3 = c03 << 1;
            int32_t       widx = 0;
            for (int32_t u = 0; u <= radius; ++u) {
                const uint16_t* r1   = src_top + (size_t)u * stride + (x - radius);
                const uint16_t* r2   = src_top + (size_t)(diameter - 1 - u) * stride + (x - radius);
                const int32_t   vmax = (u < radius) ? diameter : (radius + 1);
                for (int32_t v = 0; v < vmax; ++v, ++widx) {
                    const int32_t s10 = (int32_t)r1[v + 0], s11 = (int32_t)r1[v + 1];
                    const int32_t s12 = (int32_t)r1[v + 2], s13 = (int32_t)r1[v + 3];
                    const int32_t o   = diameter - 1 - v;
                    const int32_t s20 = (int32_t)r2[o + 0], s21 = (int32_t)r2[o + 1];
                    const int32_t s22 = (int32_t)r2[o + 2], s23 = (int32_t)r2[o + 3];
                    const __m256d vdw = _mm256_set_pd(diff_w_center[cp3 - s13 - s23],
                                                      diff_w_center[cp2 - s12 - s22],
                                                      diff_w_center[cp1 - s11 - s21],
                                                      diff_w_center[cp0 - s10 - s20]);
                    const __m256d vw  = _mm256_mul_pd(_mm256_set1_pd(spatial_w[widx]), vdw);
                    double        wv[4];
                    _mm256_storeu_pd(wv, vw);
                    const int32_t sym = win - 1 - widx;
                    vals[0 * win + widx] = s10; wts[0 * win + widx] = wv[0]; vals[0 * win + sym] = s20; wts[0 * win + sym] = wv[0];
                    vals[1 * win + widx] = s11; wts[1 * win + widx] = wv[1]; vals[1 * win + sym] = s21; wts[1 * win + sym] = wv[1];
                    vals[2 * win + widx] = s12; wts[2 * win + widx] = wv[2]; vals[2 * win + sym] = s22; wts[2 * win + sym] = wv[2];
                    vals[3 * win + widx] = s13; wts[3 * win + widx] = wv[3]; vals[3 * win + sym] = s23; wts[3 * win + sym] = wv[3];
                }
            }
            dst[x + 0] = (uint16_t)mcd_tbil_wmed_bitmask(vals + 0 * win, wts + 0 * win, win, c00, cw, c00, cw_weight, hist);
            dst[x + 1] = (uint16_t)mcd_tbil_wmed_bitmask(vals + 1 * win, wts + 1 * win, win, c01, cw, c01, cw_weight, hist);
            dst[x + 2] = (uint16_t)mcd_tbil_wmed_bitmask(vals + 2 * win, wts + 2 * win, win, c02, cw, c02, cw_weight, hist);
            dst[x + 3] = (uint16_t)mcd_tbil_wmed_bitmask(vals + 3 * win, wts + 3 * win, win, c03, cw, c03, cw_weight, hist);
        }
    } else {
        for (; x + 4 <= mid_p; x += 4) {
            const int32_t c00 = (int32_t)src_cur[x + 0];
            const int32_t c01 = (int32_t)src_cur[x + 1];
            const int32_t c02 = (int32_t)src_cur[x + 2];
            const int32_t c03 = (int32_t)src_cur[x + 3];
            int32_t       widx = 0;
            for (int32_t u = 0; u < diameter; ++u) {
                const uint16_t* r1 = src_top + (size_t)u * stride + (x - radius);
                for (int32_t v = 0; v < diameter; ++v, ++widx) {
                    const int32_t s10 = (int32_t)r1[v + 0], s11 = (int32_t)r1[v + 1];
                    const int32_t s12 = (int32_t)r1[v + 2], s13 = (int32_t)r1[v + 3];
                    const __m256d vdw = _mm256_set_pd(diff_w_center[c03 - s13],
                                                      diff_w_center[c02 - s12],
                                                      diff_w_center[c01 - s11],
                                                      diff_w_center[c00 - s10]);
                    const __m256d vw  = _mm256_mul_pd(_mm256_set1_pd(spatial_w[widx]), vdw);
                    double        wv[4];
                    _mm256_storeu_pd(wv, vw);
                    vals[0 * win + widx] = s10; wts[0 * win + widx] = wv[0];
                    vals[1 * win + widx] = s11; wts[1 * win + widx] = wv[1];
                    vals[2 * win + widx] = s12; wts[2 * win + widx] = wv[2];
                    vals[3 * win + widx] = s13; wts[3 * win + widx] = wv[3];
                }
            }
            dst[x + 0] = (uint16_t)mcd_tbil_wmed_bitmask(vals + 0 * win, wts + 0 * win, win, c00, cw, c00, cw_weight, hist);
            dst[x + 1] = (uint16_t)mcd_tbil_wmed_bitmask(vals + 1 * win, wts + 1 * win, win, c01, cw, c01, cw_weight, hist);
            dst[x + 2] = (uint16_t)mcd_tbil_wmed_bitmask(vals + 2 * win, wts + 2 * win, win, c02, cw, c02, cw_weight, hist);
            dst[x + 3] = (uint16_t)mcd_tbil_wmed_bitmask(vals + 3 * win, wts + 3 * win, win, c03, cw, c03, cw_weight, hist);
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
