/*
 * Copyright (c) 2005-2006, Kevin Stone (tritical)
 * Copyright (c) 2015-2024, dubhater (vapoursynth-tbilateral)
 * Copyright (c) 2026, Uranite
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */
// double-precision SVE gather/accumulate; compiled with -ffp-contract=off (no FMA)
#include <arm_sve.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#include "mc_denoise_tbilateral.h"
#include "common_dsp_rtcd.h"

#if HAVE_SVE
#define TBIL_MINS_SVE 0.00000000000001
#define TBIL_SVE_SYMM_MAX_DIAM 15
#define TBIL_SVE_MED_MAX_WIN (TBIL_SVE_SYMM_MAX_DIAM * TBIL_SVE_SYMM_MAX_DIAM)
#define TBIL_SVE_MAX_LANES 8u

typedef struct TbilTapSve {
    int32_t val;
    double  w;
} TbilTapSve;

static inline int32_t tbil_wmed9_sve(const int32_t vals[9], const double wts[9], int32_t c0, bool cw,
                                     double cw_weight) {
    TbilTapSve taps[10];
    double     total = 0.0;
    for (int k = 0; k < 9; ++k) {
        taps[k].val = vals[k];
        taps[k].w   = wts[k];
        total += wts[k];
    }
    if (total < TBIL_MINS_SVE) {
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
        const TbilTapSve key = taps[i];
        int              j   = i - 1;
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

void svt_mcd_simd_tbil_mean_row_u8_sve(const uint8_t* src_top, const uint8_t* src_cur, uint8_t* dst, uint32_t stride,
                                       uint32_t width, int32_t diameter, const double* spatial_w,
                                       const double* diff_w_center, bool d2) {
    const int32_t     radius = diameter >> 1;
    const int32_t     mid_p  = (int32_t)width - radius;
    const svfloat64_t vhalf  = svdup_n_f64(0.5);
    const svfloat64_t vmins  = svdup_n_f64(TBIL_MINS_SVE);
    const int32_t     win    = diameter * diameter;
    const uint32_t    vl     = (uint32_t)svcntd();
    int32_t           x      = radius;

    if (x >= mid_p) {
        return;
    }

    if (d2 && diameter <= TBIL_SVE_SYMM_MAX_DIAM && vl <= TBIL_SVE_MAX_LANES) {
        double wt_buf[((TBIL_SVE_MED_MAX_WIN + 1) / 2) * TBIL_SVE_MAX_LANES];
        for (; x < mid_p; x += (int32_t)vl) {
            const svbool_t  pg   = svwhilelt_b64((uint32_t)x, (uint32_t)mid_p);
            svfloat64_t     wsum = svdup_n_f64(0.0);
            svfloat64_t     sumw = svdup_n_f64(0.0);
            const svint64_t vc0  = svld1ub_s64(pg, src_cur + x);
            const svint64_t vcp  = svlsl_n_s64_x(pg, vc0, 1);
            int32_t         widx = 0;

            for (int32_t u = 0; u <= radius; ++u) {
                const uint8_t* r1   = src_top + (size_t)u * stride + (x - radius);
                const uint8_t* r2   = src_top + (size_t)(diameter - 1 - u) * stride + (x - radius);
                const int32_t  vmax = (u < radius) ? diameter : (radius + 1);
                for (int32_t v = 0; v < vmax; ++v, ++widx) {
                    const svint64_t vs1  = svld1ub_s64(pg, r1 + v);
                    const svint64_t diff = svsub_s64_x(
                        pg, svsub_s64_x(pg, vcp, vs1), svld1ub_s64(pg, r2 + (diameter - 1 - v)));
                    const svfloat64_t vdw = svld1_gather_s64index_f64(pg, diff_w_center, diff);
                    const svfloat64_t vwt = svmul_f64_x(pg, svdup_n_f64(spatial_w[widx]), vdw);
                    svst1_f64(pg, wt_buf + (size_t)widx * vl, vwt);
                    wsum = svadd_f64_x(pg, wsum, svmul_f64_x(pg, svcvt_f64_s64_x(pg, vs1), vwt));
                    sumw = svadd_f64_x(pg, sumw, vwt);
                }
            }
            for (int32_t u = radius; u < diameter; ++u) {
                const uint8_t* r1     = src_top + (size_t)u * stride + (x - radius);
                const int32_t  vstart = (u == radius) ? (radius + 1) : 0;
                for (int32_t v = vstart; v < diameter; ++v, ++widx) {
                    const svint64_t   vs1 = svld1ub_s64(pg, r1 + v);
                    const svfloat64_t vwt = svld1_f64(pg, wt_buf + (size_t)(win - 1 - widx) * vl);
                    wsum                  = svadd_f64_x(pg, wsum, svmul_f64_x(pg, svcvt_f64_s64_x(pg, vs1), vwt));
                    sumw                  = svadd_f64_x(pg, sumw, vwt);
                }
            }
            const svbool_t    ok      = svcmpge_f64(pg, sumw, vmins);
            const svfloat64_t safe_sw = svsel_f64(ok, sumw, svdup_n_f64(1.0));
            const svint64_t   vres    = svcvt_s64_f64_x(pg, svadd_f64_x(pg, svdiv_f64_x(pg, wsum, safe_sw), vhalf));
            const svint64_t   vout    = svsel_s64(ok, vres, vc0);
            svst1b_u64(pg, dst + x, svreinterpret_u64_s64(vout));
        }
    } else {
        for (; x < mid_p; x += (int32_t)vl) {
            const svbool_t  pg   = svwhilelt_b64((uint32_t)x, (uint32_t)mid_p);
            svfloat64_t     wsum = svdup_n_f64(0.0);
            svfloat64_t     sumw = svdup_n_f64(0.0);
            const svint64_t vc0  = svld1ub_s64(pg, src_cur + x);
            const svint64_t vcp  = d2 ? svlsl_n_s64_x(pg, vc0, 1) : vc0;
            int32_t         widx = 0;

            for (int32_t u = 0; u < diameter; ++u) {
                const uint8_t* r1 = src_top + (size_t)u * stride + (x - radius);
                const uint8_t* r2 = d2 ? (src_top + (size_t)(diameter - 1 - u) * stride + (x - radius)) : NULL;
                for (int32_t v = 0; v < diameter; ++v, ++widx) {
                    const svint64_t vs1  = svld1ub_s64(pg, r1 + v);
                    svint64_t       diff = svsub_s64_x(pg, vcp, vs1);
                    if (d2) {
                        diff = svsub_s64_x(pg, diff, svld1ub_s64(pg, r2 + (diameter - 1 - v)));
                    }
                    const svfloat64_t vdw = svld1_gather_s64index_f64(pg, diff_w_center, diff);
                    const svfloat64_t vwt = svmul_f64_x(pg, svdup_n_f64(spatial_w[widx]), vdw);
                    wsum                  = svadd_f64_x(pg, wsum, svmul_f64_x(pg, svcvt_f64_s64_x(pg, vs1), vwt));
                    sumw                  = svadd_f64_x(pg, sumw, vwt);
                }
            }
            const svbool_t    ok      = svcmpge_f64(pg, sumw, vmins);
            const svfloat64_t safe_sw = svsel_f64(ok, sumw, svdup_n_f64(1.0));
            const svint64_t   vres    = svcvt_s64_f64_x(pg, svadd_f64_x(pg, svdiv_f64_x(pg, wsum, safe_sw), vhalf));
            const svint64_t   vout    = svsel_s64(ok, vres, vc0);
            svst1b_u64(pg, dst + x, svreinterpret_u64_s64(vout));
        }
    }
}

void svt_mcd_simd_tbil_mean_row_u16_sve(const uint16_t* src_top, const uint16_t* src_cur, uint16_t* dst,
                                        uint32_t stride, uint32_t width, int32_t diameter, const double* spatial_w,
                                        const double* diff_w_center, bool d2) {
    const int32_t     radius = diameter >> 1;
    const int32_t     mid_p  = (int32_t)width - radius;
    const svfloat64_t vhalf  = svdup_n_f64(0.5);
    const svfloat64_t vmins  = svdup_n_f64(TBIL_MINS_SVE);
    const int32_t     win    = diameter * diameter;
    const uint32_t    vl     = (uint32_t)svcntd();
    int32_t           x      = radius;

    if (x >= mid_p) {
        return;
    }

    if (d2 && diameter <= TBIL_SVE_SYMM_MAX_DIAM && vl <= TBIL_SVE_MAX_LANES) {
        double wt_buf[((TBIL_SVE_MED_MAX_WIN + 1) / 2) * TBIL_SVE_MAX_LANES];
        for (; x < mid_p; x += (int32_t)vl) {
            const svbool_t  pg   = svwhilelt_b64((uint32_t)x, (uint32_t)mid_p);
            svfloat64_t     wsum = svdup_n_f64(0.0);
            svfloat64_t     sumw = svdup_n_f64(0.0);
            const svint64_t vc0  = svld1uh_s64(pg, src_cur + x);
            const svint64_t vcp  = svlsl_n_s64_x(pg, vc0, 1);
            int32_t         widx = 0;

            for (int32_t u = 0; u <= radius; ++u) {
                const uint16_t* r1   = src_top + (size_t)u * stride + (x - radius);
                const uint16_t* r2   = src_top + (size_t)(diameter - 1 - u) * stride + (x - radius);
                const int32_t   vmax = (u < radius) ? diameter : (radius + 1);
                for (int32_t v = 0; v < vmax; ++v, ++widx) {
                    const svint64_t vs1  = svld1uh_s64(pg, r1 + v);
                    const svint64_t diff = svsub_s64_x(
                        pg, svsub_s64_x(pg, vcp, vs1), svld1uh_s64(pg, r2 + (diameter - 1 - v)));
                    const svfloat64_t vdw = svld1_gather_s64index_f64(pg, diff_w_center, diff);
                    const svfloat64_t vwt = svmul_f64_x(pg, svdup_n_f64(spatial_w[widx]), vdw);
                    svst1_f64(pg, wt_buf + (size_t)widx * vl, vwt);
                    wsum = svadd_f64_x(pg, wsum, svmul_f64_x(pg, svcvt_f64_s64_x(pg, vs1), vwt));
                    sumw = svadd_f64_x(pg, sumw, vwt);
                }
            }
            for (int32_t u = radius; u < diameter; ++u) {
                const uint16_t* r1     = src_top + (size_t)u * stride + (x - radius);
                const int32_t   vstart = (u == radius) ? (radius + 1) : 0;
                for (int32_t v = vstart; v < diameter; ++v, ++widx) {
                    const svint64_t   vs1 = svld1uh_s64(pg, r1 + v);
                    const svfloat64_t vwt = svld1_f64(pg, wt_buf + (size_t)(win - 1 - widx) * vl);
                    wsum                  = svadd_f64_x(pg, wsum, svmul_f64_x(pg, svcvt_f64_s64_x(pg, vs1), vwt));
                    sumw                  = svadd_f64_x(pg, sumw, vwt);
                }
            }
            const svbool_t    ok      = svcmpge_f64(pg, sumw, vmins);
            const svfloat64_t safe_sw = svsel_f64(ok, sumw, svdup_n_f64(1.0));
            const svint64_t   vres    = svcvt_s64_f64_x(pg, svadd_f64_x(pg, svdiv_f64_x(pg, wsum, safe_sw), vhalf));
            const svint64_t   vout    = svsel_s64(ok, vres, vc0);
            svst1h_u64(pg, dst + x, svreinterpret_u64_s64(vout));
        }
    } else {
        for (; x < mid_p; x += (int32_t)vl) {
            const svbool_t  pg   = svwhilelt_b64((uint32_t)x, (uint32_t)mid_p);
            svfloat64_t     wsum = svdup_n_f64(0.0);
            svfloat64_t     sumw = svdup_n_f64(0.0);
            const svint64_t vc0  = svld1uh_s64(pg, src_cur + x);
            const svint64_t vcp  = d2 ? svlsl_n_s64_x(pg, vc0, 1) : vc0;
            int32_t         widx = 0;

            for (int32_t u = 0; u < diameter; ++u) {
                const uint16_t* r1 = src_top + (size_t)u * stride + (x - radius);
                const uint16_t* r2 = d2 ? (src_top + (size_t)(diameter - 1 - u) * stride + (x - radius)) : NULL;
                for (int32_t v = 0; v < diameter; ++v, ++widx) {
                    const svint64_t vs1  = svld1uh_s64(pg, r1 + v);
                    svint64_t       diff = svsub_s64_x(pg, vcp, vs1);
                    if (d2) {
                        diff = svsub_s64_x(pg, diff, svld1uh_s64(pg, r2 + (diameter - 1 - v)));
                    }
                    const svfloat64_t vdw = svld1_gather_s64index_f64(pg, diff_w_center, diff);
                    const svfloat64_t vwt = svmul_f64_x(pg, svdup_n_f64(spatial_w[widx]), vdw);
                    wsum                  = svadd_f64_x(pg, wsum, svmul_f64_x(pg, svcvt_f64_s64_x(pg, vs1), vwt));
                    sumw                  = svadd_f64_x(pg, sumw, vwt);
                }
            }
            const svbool_t    ok      = svcmpge_f64(pg, sumw, vmins);
            const svfloat64_t safe_sw = svsel_f64(ok, sumw, svdup_n_f64(1.0));
            const svint64_t   vres    = svcvt_s64_f64_x(pg, svadd_f64_x(pg, svdiv_f64_x(pg, wsum, safe_sw), vhalf));
            const svint64_t   vout    = svsel_s64(ok, vres, vc0);
            svst1h_u64(pg, dst + x, svreinterpret_u64_s64(vout));
        }
    }
}

void svt_mcd_simd_tbil_med3_row_u8_sve(const uint8_t* src_top, const uint8_t* src_cur, uint8_t* dst, uint32_t stride,
                                       uint32_t width, const double* spatial_w, const double* diff_w_center, bool d2,
                                       bool cw, double cw_weight) {
    const uint32_t vl = (uint32_t)svcntd();
    if (vl > TBIL_SVE_MAX_LANES || width <= 2u) {
        svt_mcd_simd_tbil_med3_row_u8_c(
            src_top, src_cur, dst, stride, width, spatial_w, diff_w_center, d2, cw, cw_weight);
        return;
    }
    const uint8_t* r0 = src_top;
    const uint8_t* r1 = src_top + stride;
    const uint8_t* r2 = src_top + (size_t)2 * stride;
    uint32_t       x  = 1u;

    for (; x + vl <= width - 1u; x += vl) {
        const svbool_t pg      = svwhilelt_b64(0u, vl);
        const uint8_t* ptrs[9] = {
            r0 + x - 1, r0 + x, r0 + x + 1, r1 + x - 1, r1 + x, r1 + x + 1, r2 + x - 1, r2 + x, r2 + x + 1};
        const svint64_t vc  = svld1ub_s64(pg, ptrs[4]);
        const svint64_t vcp = d2 ? svlsl_n_s64_x(pg, vc, 1) : vc;

        int32_t vals[TBIL_SVE_MAX_LANES][9];
        double  wts[TBIL_SVE_MAX_LANES][9];
        for (int k = 0; k < 9; ++k) {
            const svint64_t vp_k = svld1ub_s64(pg, ptrs[k]);
            svint64_t       diff = svsub_s64_x(pg, vcp, vp_k);
            if (d2) {
                diff = svsub_s64_x(pg, diff, svld1ub_s64(pg, ptrs[8 - k]));
            }
            const svfloat64_t vw = svmul_f64_x(
                pg, svdup_n_f64(spatial_w[k]), svld1_gather_s64index_f64(pg, diff_w_center, diff));
            int64_t pv[TBIL_SVE_MAX_LANES];
            double  wv[TBIL_SVE_MAX_LANES];
            svst1_s64(pg, pv, vp_k);
            svst1_f64(pg, wv, vw);
            for (uint32_t lane = 0; lane < vl; ++lane) {
                vals[lane][k] = (int32_t)pv[lane];
                wts[lane][k]  = wv[lane];
            }
        }
        for (uint32_t lane = 0; lane < vl; ++lane) {
            dst[x + lane] = (uint8_t)tbil_wmed9_sve(vals[lane], wts[lane], vals[lane][4], cw, cw_weight);
        }
    }
    if (x + 1u < width) {
        svt_mcd_simd_tbil_med3_row_u8_c(src_top + x - 1u,
                                        src_cur + x - 1u,
                                        dst + x - 1u,
                                        stride,
                                        width - x + 1u,
                                        spatial_w,
                                        diff_w_center,
                                        d2,
                                        cw,
                                        cw_weight);
    }
}

void svt_mcd_simd_tbil_med3_row_u16_sve(const uint16_t* src_top, const uint16_t* src_cur, uint16_t* dst,
                                        uint32_t stride, uint32_t width, const double* spatial_w,
                                        const double* diff_w_center, bool d2, bool cw, double cw_weight) {
    const uint32_t vl = (uint32_t)svcntd();
    if (vl > TBIL_SVE_MAX_LANES || width <= 2u) {
        svt_mcd_simd_tbil_med3_row_u16_c(
            src_top, src_cur, dst, stride, width, spatial_w, diff_w_center, d2, cw, cw_weight);
        return;
    }
    const uint16_t* r0 = src_top;
    const uint16_t* r1 = src_top + stride;
    const uint16_t* r2 = src_top + (size_t)2 * stride;
    uint32_t        x  = 1u;

    for (; x + vl <= width - 1u; x += vl) {
        const svbool_t  pg      = svwhilelt_b64(0u, vl);
        const uint16_t* ptrs[9] = {
            r0 + x - 1, r0 + x, r0 + x + 1, r1 + x - 1, r1 + x, r1 + x + 1, r2 + x - 1, r2 + x, r2 + x + 1};
        const svint64_t vc  = svld1uh_s64(pg, ptrs[4]);
        const svint64_t vcp = d2 ? svlsl_n_s64_x(pg, vc, 1) : vc;

        int32_t vals[TBIL_SVE_MAX_LANES][9];
        double  wts[TBIL_SVE_MAX_LANES][9];
        for (int k = 0; k < 9; ++k) {
            const svint64_t vp_k = svld1uh_s64(pg, ptrs[k]);
            svint64_t       diff = svsub_s64_x(pg, vcp, vp_k);
            if (d2) {
                diff = svsub_s64_x(pg, diff, svld1uh_s64(pg, ptrs[8 - k]));
            }
            const svfloat64_t vw = svmul_f64_x(
                pg, svdup_n_f64(spatial_w[k]), svld1_gather_s64index_f64(pg, diff_w_center, diff));
            int64_t pv[TBIL_SVE_MAX_LANES];
            double  wv[TBIL_SVE_MAX_LANES];
            svst1_s64(pg, pv, vp_k);
            svst1_f64(pg, wv, vw);
            for (uint32_t lane = 0; lane < vl; ++lane) {
                vals[lane][k] = (int32_t)pv[lane];
                wts[lane][k]  = wv[lane];
            }
        }
        for (uint32_t lane = 0; lane < vl; ++lane) {
            dst[x + lane] = (uint16_t)tbil_wmed9_sve(vals[lane], wts[lane], vals[lane][4], cw, cw_weight);
        }
    }
    if (x + 1u < width) {
        svt_mcd_simd_tbil_med3_row_u16_c(src_top + x - 1u,
                                         src_cur + x - 1u,
                                         dst + x - 1u,
                                         stride,
                                         width - x + 1u,
                                         spatial_w,
                                         diff_w_center,
                                         d2,
                                         cw,
                                         cw_weight);
    }
}

void svt_mcd_simd_tbil_med_row_u8_sve(const uint8_t* src_top, const uint8_t* src_cur, uint8_t* dst, uint32_t stride,
                                      uint32_t width, int32_t diameter, const double* spatial_w,
                                      const double* diff_w_center, bool d2, bool cw, double cw_weight, double* hist) {
    const uint32_t vl = (uint32_t)svcntd();
    if (vl > TBIL_SVE_MAX_LANES) {
        svt_mcd_simd_tbil_med_row_u8_c(
            src_top, src_cur, dst, stride, width, diameter, spatial_w, diff_w_center, d2, cw, cw_weight, hist);
        return;
    }
    double        local_hist[256];
    double*       use_hist = hist ? hist : local_hist;
    const int32_t radius   = diameter >> 1;
    const int32_t mid_p    = (int32_t)width - radius;
    const int32_t win      = diameter * diameter;
    int32_t       x        = radius;
    int32_t       vals_s[TBIL_SVE_MAX_LANES * TBIL_SVE_MED_MAX_WIN];
    double        wts_s[TBIL_SVE_MAX_LANES * TBIL_SVE_MED_MAX_WIN];
    int32_t*      vals_h = NULL;
    double*       wts_h  = NULL;
    int32_t*      vals   = vals_s;
    double*       wts    = wts_s;
    if (win > TBIL_SVE_MED_MAX_WIN) {
        vals_h = (int32_t*)malloc((size_t)vl * (size_t)win * sizeof(int32_t));
        wts_h  = (double*)malloc((size_t)vl * (size_t)win * sizeof(double));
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

    for (; x + (int32_t)vl <= mid_p; x += (int32_t)vl) {
        const svbool_t  pg  = svwhilelt_b64(0u, vl);
        const svint64_t vc0 = svld1ub_s64(pg, src_cur + x);
        const svint64_t vcp = d2 ? svlsl_n_s64_x(pg, vc0, 1) : vc0;
        int64_t         c0_arr[TBIL_SVE_MAX_LANES];
        svst1_s64(pg, c0_arr, vc0);

        if (d2) {
            int32_t widx = 0;
            for (int32_t u = 0; u <= radius; ++u) {
                const uint8_t* r1   = src_top + (size_t)u * stride + (x - radius);
                const uint8_t* r2   = src_top + (size_t)(diameter - 1 - u) * stride + (x - radius);
                const int32_t  vmax = (u < radius) ? diameter : (radius + 1);
                for (int32_t v = 0; v < vmax; ++v, ++widx) {
                    const svint64_t   vs1  = svld1ub_s64(pg, r1 + v);
                    const svint64_t   vs2  = svld1ub_s64(pg, r2 + (diameter - 1 - v));
                    const svint64_t   diff = svsub_s64_x(pg, svsub_s64_x(pg, vcp, vs1), vs2);
                    const svfloat64_t vw   = svmul_f64_x(
                        pg, svdup_n_f64(spatial_w[widx]), svld1_gather_s64index_f64(pg, diff_w_center, diff));
                    int64_t pv1[TBIL_SVE_MAX_LANES], pv2[TBIL_SVE_MAX_LANES];
                    double  wv[TBIL_SVE_MAX_LANES];
                    svst1_s64(pg, pv1, vs1);
                    svst1_s64(pg, pv2, vs2);
                    svst1_f64(pg, wv, vw);
                    const int32_t sym = win - 1 - widx;
                    for (uint32_t lane = 0; lane < vl; ++lane) {
                        vals[(size_t)lane * (size_t)win + (size_t)widx] = (int32_t)pv1[lane];
                        wts[(size_t)lane * (size_t)win + (size_t)widx]  = wv[lane];
                        vals[(size_t)lane * (size_t)win + (size_t)sym]  = (int32_t)pv2[lane];
                        wts[(size_t)lane * (size_t)win + (size_t)sym]   = wv[lane];
                    }
                }
            }
        } else {
            int32_t widx = 0;
            for (int32_t u = 0; u < diameter; ++u) {
                const uint8_t* r1 = src_top + (size_t)u * stride + (x - radius);
                for (int32_t v = 0; v < diameter; ++v, ++widx) {
                    const svint64_t   vs1  = svld1ub_s64(pg, r1 + v);
                    const svint64_t   diff = svsub_s64_x(pg, vcp, vs1);
                    const svfloat64_t vw   = svmul_f64_x(
                        pg, svdup_n_f64(spatial_w[widx]), svld1_gather_s64index_f64(pg, diff_w_center, diff));
                    int64_t pv[TBIL_SVE_MAX_LANES];
                    double  wv[TBIL_SVE_MAX_LANES];
                    svst1_s64(pg, pv, vs1);
                    svst1_f64(pg, wv, vw);
                    for (uint32_t lane = 0; lane < vl; ++lane) {
                        vals[(size_t)lane * (size_t)win + (size_t)widx] = (int32_t)pv[lane];
                        wts[(size_t)lane * (size_t)win + (size_t)widx]  = wv[lane];
                    }
                }
            }
        }

        for (uint32_t lane = 0; lane < vl; ++lane) {
            dst[x + (int32_t)lane] = (uint8_t)mcd_tbil_wmed_bitmask(vals + (size_t)lane * (size_t)win,
                                                                    wts + (size_t)lane * (size_t)win,
                                                                    win,
                                                                    (int32_t)c0_arr[lane],
                                                                    cw,
                                                                    (int32_t)c0_arr[lane],
                                                                    cw_weight,
                                                                    use_hist);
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

void svt_mcd_simd_tbil_med_row_u16_sve(const uint16_t* src_top, const uint16_t* src_cur, uint16_t* dst, uint32_t stride,
                                       uint32_t width, int32_t diameter, const double* spatial_w,
                                       const double* diff_w_center, bool d2, bool cw, double cw_weight,
                                       int32_t pixel_max, double* hist) {
    const uint32_t vl = (uint32_t)svcntd();
    if (!hist || pixel_max > 4095 || vl > TBIL_SVE_MAX_LANES) {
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
    int32_t       vals_s[TBIL_SVE_MAX_LANES * TBIL_SVE_MED_MAX_WIN];
    double        wts_s[TBIL_SVE_MAX_LANES * TBIL_SVE_MED_MAX_WIN];
    int32_t*      vals_h = NULL;
    double*       wts_h  = NULL;
    int32_t*      vals   = vals_s;
    double*       wts    = wts_s;
    if (win > TBIL_SVE_MED_MAX_WIN) {
        vals_h = (int32_t*)malloc((size_t)vl * (size_t)win * sizeof(int32_t));
        wts_h  = (double*)malloc((size_t)vl * (size_t)win * sizeof(double));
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

    for (; x + (int32_t)vl <= mid_p; x += (int32_t)vl) {
        const svbool_t  pg  = svwhilelt_b64(0u, vl);
        const svint64_t vc0 = svld1uh_s64(pg, src_cur + x);
        const svint64_t vcp = d2 ? svlsl_n_s64_x(pg, vc0, 1) : vc0;
        int64_t         c0_arr[TBIL_SVE_MAX_LANES];
        svst1_s64(pg, c0_arr, vc0);

        if (d2) {
            int32_t widx = 0;
            for (int32_t u = 0; u <= radius; ++u) {
                const uint16_t* r1   = src_top + (size_t)u * stride + (x - radius);
                const uint16_t* r2   = src_top + (size_t)(diameter - 1 - u) * stride + (x - radius);
                const int32_t   vmax = (u < radius) ? diameter : (radius + 1);
                for (int32_t v = 0; v < vmax; ++v, ++widx) {
                    const svint64_t   vs1  = svld1uh_s64(pg, r1 + v);
                    const svint64_t   vs2  = svld1uh_s64(pg, r2 + (diameter - 1 - v));
                    const svint64_t   diff = svsub_s64_x(pg, svsub_s64_x(pg, vcp, vs1), vs2);
                    const svfloat64_t vw   = svmul_f64_x(
                        pg, svdup_n_f64(spatial_w[widx]), svld1_gather_s64index_f64(pg, diff_w_center, diff));
                    int64_t pv1[TBIL_SVE_MAX_LANES], pv2[TBIL_SVE_MAX_LANES];
                    double  wv[TBIL_SVE_MAX_LANES];
                    svst1_s64(pg, pv1, vs1);
                    svst1_s64(pg, pv2, vs2);
                    svst1_f64(pg, wv, vw);
                    const int32_t sym = win - 1 - widx;
                    for (uint32_t lane = 0; lane < vl; ++lane) {
                        vals[(size_t)lane * (size_t)win + (size_t)widx] = (int32_t)pv1[lane];
                        wts[(size_t)lane * (size_t)win + (size_t)widx]  = wv[lane];
                        vals[(size_t)lane * (size_t)win + (size_t)sym]  = (int32_t)pv2[lane];
                        wts[(size_t)lane * (size_t)win + (size_t)sym]   = wv[lane];
                    }
                }
            }
        } else {
            int32_t widx = 0;
            for (int32_t u = 0; u < diameter; ++u) {
                const uint16_t* r1 = src_top + (size_t)u * stride + (x - radius);
                for (int32_t v = 0; v < diameter; ++v, ++widx) {
                    const svint64_t   vs1  = svld1uh_s64(pg, r1 + v);
                    const svint64_t   diff = svsub_s64_x(pg, vcp, vs1);
                    const svfloat64_t vw   = svmul_f64_x(
                        pg, svdup_n_f64(spatial_w[widx]), svld1_gather_s64index_f64(pg, diff_w_center, diff));
                    int64_t pv[TBIL_SVE_MAX_LANES];
                    double  wv[TBIL_SVE_MAX_LANES];
                    svst1_s64(pg, pv, vs1);
                    svst1_f64(pg, wv, vw);
                    for (uint32_t lane = 0; lane < vl; ++lane) {
                        vals[(size_t)lane * (size_t)win + (size_t)widx] = (int32_t)pv[lane];
                        wts[(size_t)lane * (size_t)win + (size_t)widx]  = wv[lane];
                    }
                }
            }
        }

        for (uint32_t lane = 0; lane < vl; ++lane) {
            dst[x + (int32_t)lane] = (uint16_t)mcd_tbil_wmed_bitmask(vals + (size_t)lane * (size_t)win,
                                                                     wts + (size_t)lane * (size_t)win,
                                                                     win,
                                                                     (int32_t)c0_arr[lane],
                                                                     cw,
                                                                     (int32_t)c0_arr[lane],
                                                                     cw_weight,
                                                                     hist);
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
#endif // HAVE_SVE
