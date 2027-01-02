/*
 * Copyright (c) 2005-2006, Kevin Stone (tritical)
 * Copyright (c) 2015-2024, dubhater (vapoursynth-tbilateral)
 * Copyright (c) 2026, Uranite
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */
// double-precision 2-wide NEON accumulate; compiled with -ffp-contract=off (no FMA)
#include <arm_neon.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#include "mc_denoise_tbilateral.h"
#include "common_dsp_rtcd.h"

#define TBIL_MINS_NEON 0.00000000000001
#define TBIL_NEON_SYMM_MAX_DIAM 15
#define TBIL_NEON_MED_MAX_WIN (TBIL_NEON_SYMM_MAX_DIAM * TBIL_NEON_SYMM_MAX_DIAM)

typedef struct TbilTapNeon {
    int32_t val;
    double  w;
} TbilTapNeon;

static inline int32_t tbil_wmed9_neon(const int32_t vals[9], const double wts[9], int32_t c0, bool cw,
                                      double cw_weight) {
    TbilTapNeon taps[10];
    double      total = 0.0;
    for (int k = 0; k < 9; ++k) {
        taps[k].val = vals[k];
        taps[k].w   = wts[k];
        total += wts[k];
    }
    if (total < TBIL_MINS_NEON) {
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
        const TbilTapNeon key = taps[i];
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

static inline float64x2_t tbil_gather2_f64(const double* tbl, int32_t d0, int32_t d1) {
    const double arr[2] = {tbl[d0], tbl[d1]};
    return vld1q_f64(arr);
}

static inline float64x2_t tbil_pair_f64(double a, double b) {
    const double arr[2] = {a, b};
    return vld1q_f64(arr);
}

void svt_mcd_simd_tbil_mean_row_u8_neon(const uint8_t* src_top, const uint8_t* src_cur, uint8_t* dst, uint32_t stride,
                                        uint32_t width, int32_t diameter, const double* spatial_w,
                                        const double* diff_w_center, bool d2) {
    const int32_t     radius = diameter >> 1;
    const int32_t     mid_p  = (int32_t)width - radius;
    const float64x2_t vhalf  = vdupq_n_f64(0.5);
    const int32_t     win    = diameter * diameter;
    int32_t           x      = radius;

    if (d2 && diameter <= TBIL_NEON_SYMM_MAX_DIAM) {
        for (; x + 2 <= mid_p; x += 2) {
            float64x2_t   wt_buf[(TBIL_NEON_MED_MAX_WIN + 1) / 2];
            float64x2_t   wsum = vdupq_n_f64(0.0);
            float64x2_t   sumw = vdupq_n_f64(0.0);
            const int32_t c00  = (int32_t)src_cur[x];
            const int32_t c01  = (int32_t)src_cur[x + 1];
            const int32_t cp0  = 2 * c00;
            const int32_t cp1  = 2 * c01;
            int32_t       widx = 0;

            for (int32_t u = 0; u <= radius; ++u) {
                const uint8_t* r1   = src_top + (size_t)u * stride + (x - radius);
                const uint8_t* r2   = src_top + (size_t)(diameter - 1 - u) * stride + (x - radius);
                const int32_t  vmax = (u < radius) ? diameter : (radius + 1);
                for (int32_t v = 0; v < vmax; ++v, ++widx) {
                    const int32_t     s10 = (int32_t)r1[v];
                    const int32_t     s11 = (int32_t)r1[v + 1];
                    const int32_t     d0  = cp0 - s10 - (int32_t)r2[diameter - 1 - v];
                    const int32_t     d1  = cp1 - s11 - (int32_t)r2[diameter - v];
                    const float64x2_t vwt = vmulq_f64(vdupq_n_f64(spatial_w[widx]),
                                                      tbil_gather2_f64(diff_w_center, d0, d1));
                    wt_buf[widx]          = vwt;
                    wsum                  = vaddq_f64(wsum, vmulq_f64(tbil_pair_f64((double)s10, (double)s11), vwt));
                    sumw                  = vaddq_f64(sumw, vwt);
                }
            }
            for (int32_t u = radius; u < diameter; ++u) {
                const uint8_t* r1     = src_top + (size_t)u * stride + (x - radius);
                const int32_t  vstart = (u == radius) ? (radius + 1) : 0;
                for (int32_t v = vstart; v < diameter; ++v, ++widx) {
                    const float64x2_t vs1 = tbil_pair_f64((double)r1[v], (double)r1[v + 1]);
                    const float64x2_t vwt = wt_buf[win - 1 - widx];
                    wsum                  = vaddq_f64(wsum, vmulq_f64(vs1, vwt));
                    sumw                  = vaddq_f64(sumw, vwt);
                }
            }
            double sw_arr[2];
            vst1q_f64(sw_arr, sumw);
            const uint64x2_t  ok      = vcgeq_f64(sumw, vdupq_n_f64(TBIL_MINS_NEON));
            const float64x2_t safe_sw = vbslq_f64(ok, sumw, vdupq_n_f64(1.0));
            const int32x2_t   vres    = vmovn_s64(vcvtq_s64_f64(vaddq_f64(vdivq_f64(wsum, safe_sw), vhalf)));
            dst[x + 0]                = (sw_arr[0] >= TBIL_MINS_NEON) ? (uint8_t)vget_lane_s32(vres, 0) : src_cur[x + 0];
            dst[x + 1]                = (sw_arr[1] >= TBIL_MINS_NEON) ? (uint8_t)vget_lane_s32(vres, 1) : src_cur[x + 1];
        }
    } else {
        for (; x + 2 <= mid_p; x += 2) {
            float64x2_t   wsum = vdupq_n_f64(0.0);
            float64x2_t   sumw = vdupq_n_f64(0.0);
            const int32_t c00  = (int32_t)src_cur[x];
            const int32_t c01  = (int32_t)src_cur[x + 1];
            const int32_t cp0  = d2 ? 2 * c00 : c00;
            const int32_t cp1  = d2 ? 2 * c01 : c01;
            int32_t       widx = 0;

            for (int32_t u = 0; u < diameter; ++u) {
                const uint8_t* r1 = src_top + (size_t)u * stride + (x - radius);
                const uint8_t* r2 = d2 ? (src_top + (size_t)(diameter - 1 - u) * stride + (x - radius)) : NULL;
                for (int32_t v = 0; v < diameter; ++v, ++widx) {
                    const int32_t s10 = (int32_t)r1[v];
                    const int32_t s11 = (int32_t)r1[v + 1];
                    int32_t       d0  = cp0 - s10;
                    int32_t       d1  = cp1 - s11;
                    if (d2) {
                        d0 -= (int32_t)r2[diameter - 1 - v];
                        d1 -= (int32_t)r2[diameter - v];
                    }
                    const float64x2_t vwt = vmulq_f64(vdupq_n_f64(spatial_w[widx]),
                                                      tbil_gather2_f64(diff_w_center, d0, d1));
                    wsum                  = vaddq_f64(wsum, vmulq_f64(tbil_pair_f64((double)s10, (double)s11), vwt));
                    sumw                  = vaddq_f64(sumw, vwt);
                }
            }
            double sw_arr[2];
            vst1q_f64(sw_arr, sumw);
            const uint64x2_t  ok      = vcgeq_f64(sumw, vdupq_n_f64(TBIL_MINS_NEON));
            const float64x2_t safe_sw = vbslq_f64(ok, sumw, vdupq_n_f64(1.0));
            const int32x2_t   vres    = vmovn_s64(vcvtq_s64_f64(vaddq_f64(vdivq_f64(wsum, safe_sw), vhalf)));
            dst[x + 0]                = (sw_arr[0] >= TBIL_MINS_NEON) ? (uint8_t)vget_lane_s32(vres, 0) : src_cur[x + 0];
            dst[x + 1]                = (sw_arr[1] >= TBIL_MINS_NEON) ? (uint8_t)vget_lane_s32(vres, 1) : src_cur[x + 1];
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

void svt_mcd_simd_tbil_mean_row_u16_neon(const uint16_t* src_top, const uint16_t* src_cur, uint16_t* dst,
                                         uint32_t stride, uint32_t width, int32_t diameter, const double* spatial_w,
                                         const double* diff_w_center, bool d2) {
    const int32_t     radius = diameter >> 1;
    const int32_t     mid_p  = (int32_t)width - radius;
    const float64x2_t vhalf  = vdupq_n_f64(0.5);
    const int32_t     win    = diameter * diameter;
    int32_t           x      = radius;

    if (d2 && diameter <= TBIL_NEON_SYMM_MAX_DIAM) {
        for (; x + 2 <= mid_p; x += 2) {
            float64x2_t   wt_buf[(TBIL_NEON_MED_MAX_WIN + 1) / 2];
            float64x2_t   wsum = vdupq_n_f64(0.0);
            float64x2_t   sumw = vdupq_n_f64(0.0);
            const int32_t c00  = (int32_t)src_cur[x];
            const int32_t c01  = (int32_t)src_cur[x + 1];
            const int32_t cp0  = 2 * c00;
            const int32_t cp1  = 2 * c01;
            int32_t       widx = 0;

            for (int32_t u = 0; u <= radius; ++u) {
                const uint16_t* r1   = src_top + (size_t)u * stride + (x - radius);
                const uint16_t* r2   = src_top + (size_t)(diameter - 1 - u) * stride + (x - radius);
                const int32_t   vmax = (u < radius) ? diameter : (radius + 1);
                for (int32_t v = 0; v < vmax; ++v, ++widx) {
                    const int32_t     s10 = (int32_t)r1[v];
                    const int32_t     s11 = (int32_t)r1[v + 1];
                    const int32_t     d0  = cp0 - s10 - (int32_t)r2[diameter - 1 - v];
                    const int32_t     d1  = cp1 - s11 - (int32_t)r2[diameter - v];
                    const float64x2_t vwt = vmulq_f64(vdupq_n_f64(spatial_w[widx]),
                                                      tbil_gather2_f64(diff_w_center, d0, d1));
                    wt_buf[widx]          = vwt;
                    wsum                  = vaddq_f64(wsum, vmulq_f64(tbil_pair_f64((double)s10, (double)s11), vwt));
                    sumw                  = vaddq_f64(sumw, vwt);
                }
            }
            for (int32_t u = radius; u < diameter; ++u) {
                const uint16_t* r1     = src_top + (size_t)u * stride + (x - radius);
                const int32_t   vstart = (u == radius) ? (radius + 1) : 0;
                for (int32_t v = vstart; v < diameter; ++v, ++widx) {
                    const float64x2_t vs1 = tbil_pair_f64((double)r1[v], (double)r1[v + 1]);
                    const float64x2_t vwt = wt_buf[win - 1 - widx];
                    wsum                  = vaddq_f64(wsum, vmulq_f64(vs1, vwt));
                    sumw                  = vaddq_f64(sumw, vwt);
                }
            }
            double sw_arr[2];
            vst1q_f64(sw_arr, sumw);
            const uint64x2_t  ok      = vcgeq_f64(sumw, vdupq_n_f64(TBIL_MINS_NEON));
            const float64x2_t safe_sw = vbslq_f64(ok, sumw, vdupq_n_f64(1.0));
            const int32x2_t   vres    = vmovn_s64(vcvtq_s64_f64(vaddq_f64(vdivq_f64(wsum, safe_sw), vhalf)));
            dst[x + 0]                = (sw_arr[0] >= TBIL_MINS_NEON) ? (uint16_t)vget_lane_s32(vres, 0) : src_cur[x + 0];
            dst[x + 1]                = (sw_arr[1] >= TBIL_MINS_NEON) ? (uint16_t)vget_lane_s32(vres, 1) : src_cur[x + 1];
        }
    } else {
        for (; x + 2 <= mid_p; x += 2) {
            float64x2_t   wsum = vdupq_n_f64(0.0);
            float64x2_t   sumw = vdupq_n_f64(0.0);
            const int32_t c00  = (int32_t)src_cur[x];
            const int32_t c01  = (int32_t)src_cur[x + 1];
            const int32_t cp0  = d2 ? 2 * c00 : c00;
            const int32_t cp1  = d2 ? 2 * c01 : c01;
            int32_t       widx = 0;

            for (int32_t u = 0; u < diameter; ++u) {
                const uint16_t* r1 = src_top + (size_t)u * stride + (x - radius);
                const uint16_t* r2 = d2 ? (src_top + (size_t)(diameter - 1 - u) * stride + (x - radius)) : NULL;
                for (int32_t v = 0; v < diameter; ++v, ++widx) {
                    const int32_t s10 = (int32_t)r1[v];
                    const int32_t s11 = (int32_t)r1[v + 1];
                    int32_t       d0  = cp0 - s10;
                    int32_t       d1  = cp1 - s11;
                    if (d2) {
                        d0 -= (int32_t)r2[diameter - 1 - v];
                        d1 -= (int32_t)r2[diameter - v];
                    }
                    const float64x2_t vwt = vmulq_f64(vdupq_n_f64(spatial_w[widx]),
                                                      tbil_gather2_f64(diff_w_center, d0, d1));
                    wsum                  = vaddq_f64(wsum, vmulq_f64(tbil_pair_f64((double)s10, (double)s11), vwt));
                    sumw                  = vaddq_f64(sumw, vwt);
                }
            }
            double sw_arr[2];
            vst1q_f64(sw_arr, sumw);
            const uint64x2_t  ok      = vcgeq_f64(sumw, vdupq_n_f64(TBIL_MINS_NEON));
            const float64x2_t safe_sw = vbslq_f64(ok, sumw, vdupq_n_f64(1.0));
            const int32x2_t   vres    = vmovn_s64(vcvtq_s64_f64(vaddq_f64(vdivq_f64(wsum, safe_sw), vhalf)));
            dst[x + 0]                = (sw_arr[0] >= TBIL_MINS_NEON) ? (uint16_t)vget_lane_s32(vres, 0) : src_cur[x + 0];
            dst[x + 1]                = (sw_arr[1] >= TBIL_MINS_NEON) ? (uint16_t)vget_lane_s32(vres, 1) : src_cur[x + 1];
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

void svt_mcd_simd_tbil_med3_row_u8_neon(const uint8_t* src_top, const uint8_t* src_cur, uint8_t* dst, uint32_t stride,
                                        uint32_t width, const double* spatial_w, const double* diff_w_center, bool d2,
                                        bool cw, double cw_weight) {
    const uint8_t* r0 = src_top;
    const uint8_t* r1 = src_top + stride;
    const uint8_t* r2 = src_top + (size_t)2 * stride;
    uint32_t       x  = 1;

    for (; x + 2 < width; x += 2) {
        const uint8_t* ptrs[9] = {
            r0 + x - 1,
            r0 + x,
            r0 + x + 1,
            r1 + x - 1,
            r1 + x,
            r1 + x + 1,
            r2 + x - 1,
            r2 + x,
            r2 + x + 1,
        };
        const int32_t cp0 = d2 ? 2 * (int32_t)ptrs[4][0] : (int32_t)ptrs[4][0];
        const int32_t cp1 = d2 ? 2 * (int32_t)ptrs[4][1] : (int32_t)ptrs[4][1];

        int32_t vals[2][9];
        double  wts[2][9];
        for (int k = 0; k < 9; ++k) {
            const int32_t v0 = (int32_t)ptrs[k][0];
            const int32_t v1 = (int32_t)ptrs[k][1];
            int32_t       d0 = cp0 - v0;
            int32_t       d1 = cp1 - v1;
            if (d2) {
                d0 -= (int32_t)ptrs[8 - k][0];
                d1 -= (int32_t)ptrs[8 - k][1];
            }
            const float64x2_t vw = vmulq_f64(vdupq_n_f64(spatial_w[k]), tbil_gather2_f64(diff_w_center, d0, d1));
            double            wv[2];
            vst1q_f64(wv, vw);
            vals[0][k] = v0;
            vals[1][k] = v1;
            wts[0][k]  = wv[0];
            wts[1][k]  = wv[1];
        }
        for (int lane = 0; lane < 2; ++lane) {
            dst[x + (uint32_t)lane] = (uint8_t)tbil_wmed9_neon(vals[lane], wts[lane], vals[lane][4], cw, cw_weight);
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

void svt_mcd_simd_tbil_med3_row_u16_neon(const uint16_t* src_top, const uint16_t* src_cur, uint16_t* dst,
                                         uint32_t stride, uint32_t width, const double* spatial_w,
                                         const double* diff_w_center, bool d2, bool cw, double cw_weight) {
    const uint16_t* r0 = src_top;
    const uint16_t* r1 = src_top + stride;
    const uint16_t* r2 = src_top + (size_t)2 * stride;
    uint32_t        x  = 1;

    for (; x + 2 < width; x += 2) {
        const uint16_t* ptrs[9] = {
            r0 + x - 1,
            r0 + x,
            r0 + x + 1,
            r1 + x - 1,
            r1 + x,
            r1 + x + 1,
            r2 + x - 1,
            r2 + x,
            r2 + x + 1,
        };
        const int32_t cp0 = d2 ? 2 * (int32_t)ptrs[4][0] : (int32_t)ptrs[4][0];
        const int32_t cp1 = d2 ? 2 * (int32_t)ptrs[4][1] : (int32_t)ptrs[4][1];

        int32_t vals[2][9];
        double  wts[2][9];
        for (int k = 0; k < 9; ++k) {
            const int32_t v0 = (int32_t)ptrs[k][0];
            const int32_t v1 = (int32_t)ptrs[k][1];
            int32_t       d0 = cp0 - v0;
            int32_t       d1 = cp1 - v1;
            if (d2) {
                d0 -= (int32_t)ptrs[8 - k][0];
                d1 -= (int32_t)ptrs[8 - k][1];
            }
            const float64x2_t vw = vmulq_f64(vdupq_n_f64(spatial_w[k]), tbil_gather2_f64(diff_w_center, d0, d1));
            double            wv[2];
            vst1q_f64(wv, vw);
            vals[0][k] = v0;
            vals[1][k] = v1;
            wts[0][k]  = wv[0];
            wts[1][k]  = wv[1];
        }
        for (int lane = 0; lane < 2; ++lane) {
            dst[x + (uint32_t)lane] = (uint16_t)tbil_wmed9_neon(vals[lane], wts[lane], vals[lane][4], cw, cw_weight);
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

void svt_mcd_simd_tbil_med_row_u8_neon(const uint8_t* src_top, const uint8_t* src_cur, uint8_t* dst, uint32_t stride,
                                       uint32_t width, int32_t diameter, const double* spatial_w,
                                       const double* diff_w_center, bool d2, bool cw, double cw_weight, double* hist) {
    double        local_hist[256];
    double*       use_hist = hist ? hist : local_hist;
    const int32_t radius   = diameter >> 1;
    const int32_t mid_p    = (int32_t)width - radius;
    const int32_t win      = diameter * diameter;
    int32_t       x        = radius;
    int32_t       vals_s[2 * TBIL_NEON_MED_MAX_WIN];
    double        wts_s[2 * TBIL_NEON_MED_MAX_WIN];
    int32_t*      vals_h = NULL;
    double*       wts_h  = NULL;
    int32_t*      vals   = vals_s;
    double*       wts    = wts_s;
    if (win > TBIL_NEON_MED_MAX_WIN) {
        vals_h = (int32_t*)malloc(2u * (size_t)win * sizeof(int32_t));
        wts_h  = (double*)malloc(2u * (size_t)win * sizeof(double));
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

    for (; x + 2 <= mid_p; x += 2) {
        const int32_t c00 = (int32_t)src_cur[x];
        const int32_t c01 = (int32_t)src_cur[x + 1];
        const int32_t cp0 = d2 ? 2 * c00 : c00;
        const int32_t cp1 = d2 ? 2 * c01 : c01;

        if (d2) {
            int32_t widx = 0;
            for (int32_t u = 0; u <= radius; ++u) {
                const uint8_t* r1   = src_top + (size_t)u * stride + (x - radius);
                const uint8_t* r2   = src_top + (size_t)(diameter - 1 - u) * stride + (x - radius);
                const int32_t  vmax = (u < radius) ? diameter : (radius + 1);
                for (int32_t v = 0; v < vmax; ++v, ++widx) {
                    const int32_t     s10 = (int32_t)r1[v];
                    const int32_t     s11 = (int32_t)r1[v + 1];
                    const int32_t     s20 = (int32_t)r2[diameter - 1 - v];
                    const int32_t     s21 = (int32_t)r2[diameter - v];
                    const float64x2_t vw = vmulq_f64(vdupq_n_f64(spatial_w[widx]),
                                                     tbil_gather2_f64(diff_w_center, cp0 - s10 - s20, cp1 - s11 - s21));
                    double            wv[2];
                    vst1q_f64(wv, vw);
                    const int32_t sym = win - 1 - widx;
                    vals[widx]        = s10;
                    wts[widx]         = wv[0];
                    vals[sym]         = s20;
                    wts[sym]          = wv[0];
                    vals[win + widx]  = s11;
                    wts[win + widx]   = wv[1];
                    vals[win + sym]   = s21;
                    wts[win + sym]    = wv[1];
                }
            }
        } else {
            int32_t widx = 0;
            for (int32_t u = 0; u < diameter; ++u) {
                const uint8_t* r1 = src_top + (size_t)u * stride + (x - radius);
                for (int32_t v = 0; v < diameter; ++v, ++widx) {
                    const int32_t     s10 = (int32_t)r1[v];
                    const int32_t     s11 = (int32_t)r1[v + 1];
                    const float64x2_t vw  = vmulq_f64(vdupq_n_f64(spatial_w[widx]),
                                                      tbil_gather2_f64(diff_w_center, cp0 - s10, cp1 - s11));
                    double            wv[2];
                    vst1q_f64(wv, vw);
                    vals[widx]       = s10;
                    wts[widx]        = wv[0];
                    vals[win + widx] = s11;
                    wts[win + widx]  = wv[1];
                }
            }
        }

        dst[x]     = (uint8_t)mcd_tbil_wmed_bitmask(vals, wts, win, c00, cw, c00, cw_weight, use_hist);
        dst[x + 1] = (uint8_t)mcd_tbil_wmed_bitmask(vals + win, wts + win, win, c01, cw, c01, cw_weight, use_hist);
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

void svt_mcd_simd_tbil_med_row_u16_neon(const uint16_t* src_top, const uint16_t* src_cur, uint16_t* dst,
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
    int32_t       vals_s[2 * TBIL_NEON_MED_MAX_WIN];
    double        wts_s[2 * TBIL_NEON_MED_MAX_WIN];
    int32_t*      vals_h = NULL;
    double*       wts_h  = NULL;
    int32_t*      vals   = vals_s;
    double*       wts    = wts_s;
    if (win > TBIL_NEON_MED_MAX_WIN) {
        vals_h = (int32_t*)malloc(2u * (size_t)win * sizeof(int32_t));
        wts_h  = (double*)malloc(2u * (size_t)win * sizeof(double));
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

    for (; x + 2 <= mid_p; x += 2) {
        const int32_t c00 = (int32_t)src_cur[x];
        const int32_t c01 = (int32_t)src_cur[x + 1];
        const int32_t cp0 = d2 ? 2 * c00 : c00;
        const int32_t cp1 = d2 ? 2 * c01 : c01;

        if (d2) {
            int32_t widx = 0;
            for (int32_t u = 0; u <= radius; ++u) {
                const uint16_t* r1   = src_top + (size_t)u * stride + (x - radius);
                const uint16_t* r2   = src_top + (size_t)(diameter - 1 - u) * stride + (x - radius);
                const int32_t   vmax = (u < radius) ? diameter : (radius + 1);
                for (int32_t v = 0; v < vmax; ++v, ++widx) {
                    const int32_t     s10 = (int32_t)r1[v];
                    const int32_t     s11 = (int32_t)r1[v + 1];
                    const int32_t     s20 = (int32_t)r2[diameter - 1 - v];
                    const int32_t     s21 = (int32_t)r2[diameter - v];
                    const float64x2_t vw = vmulq_f64(vdupq_n_f64(spatial_w[widx]),
                                                     tbil_gather2_f64(diff_w_center, cp0 - s10 - s20, cp1 - s11 - s21));
                    double            wv[2];
                    vst1q_f64(wv, vw);
                    const int32_t sym = win - 1 - widx;
                    vals[widx]        = s10;
                    wts[widx]         = wv[0];
                    vals[sym]         = s20;
                    wts[sym]          = wv[0];
                    vals[win + widx]  = s11;
                    wts[win + widx]   = wv[1];
                    vals[win + sym]   = s21;
                    wts[win + sym]    = wv[1];
                }
            }
        } else {
            int32_t widx = 0;
            for (int32_t u = 0; u < diameter; ++u) {
                const uint16_t* r1 = src_top + (size_t)u * stride + (x - radius);
                for (int32_t v = 0; v < diameter; ++v, ++widx) {
                    const int32_t     s10 = (int32_t)r1[v];
                    const int32_t     s11 = (int32_t)r1[v + 1];
                    const float64x2_t vw  = vmulq_f64(vdupq_n_f64(spatial_w[widx]),
                                                      tbil_gather2_f64(diff_w_center, cp0 - s10, cp1 - s11));
                    double            wv[2];
                    vst1q_f64(wv, vw);
                    vals[widx]       = s10;
                    wts[widx]        = wv[0];
                    vals[win + widx] = s11;
                    wts[win + widx]  = wv[1];
                }
            }
        }

        dst[x]     = (uint16_t)mcd_tbil_wmed_bitmask(vals, wts, win, c00, cw, c00, cw_weight, hist);
        dst[x + 1] = (uint16_t)mcd_tbil_wmed_bitmask(vals + win, wts + win, win, c01, cw, c01, cw_weight, hist);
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
