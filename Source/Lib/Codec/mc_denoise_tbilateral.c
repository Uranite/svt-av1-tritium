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
#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "mc_denoise_internal.h"
#include "mc_denoise_tbilateral.h"
#include "common_dsp_rtcd.h"

#define TBIL_SYMM_MAX_DIAM 15

enum TbilKernel {
    TBIL_ANDREWS_WAVE = 0,
    TBIL_EL_FALLAH_FORD,
    TBIL_GAUSSIAN,
    TBIL_HUBERS_MINIMAX,
    TBIL_LORENTZIAN,
    TBIL_TUKEY_BIWEIGHT,
    TBIL_LINEAR_DESCENT,
    TBIL_COSINE,
    TBIL_FLAT,
    TBIL_INVERSE,
};

enum TbilResType {
    TBIL_MEAN     = 0,
    TBIL_MEDIAN   = 1,
    TBIL_CWMEDIAN = 2,
    TBIL_MLR      = 3,
};

static double tbil_kernel_value(double x, double sigma, int32_t kernel) {
    switch (kernel) {
    case TBIL_ANDREWS_WAVE:
        return (x <= sigma) ? (sin((MCD_PI * x) / sigma) * sigma / MCD_PI) : 0.0;
    case TBIL_EL_FALLAH_FORD:
        return 1.0 / sqrt(1.0 + (x * x) / (sigma * sigma));
    case TBIL_GAUSSIAN:
        return exp(-((x * x) / (2.0 * sigma * sigma)));
    case TBIL_HUBERS_MINIMAX:
        return (x <= sigma) ? (1.0 / sigma) : (1.0 / x);
    case TBIL_LORENTZIAN:
        return 2.0 / (2.0 * sigma * sigma + x * x);
    case TBIL_TUKEY_BIWEIGHT:
        if (x <= sigma) {
            const double t = 1.0 - (x * x) / (sigma * sigma);
            return 0.5 * t * t;
        }
        return 0.0;
    case TBIL_LINEAR_DESCENT:
        return (x <= sigma) ? (1.0 - x / sigma) : 0.0;
    case TBIL_COSINE:
        return (x <= sigma) ? cos((MCD_PI * x) / (2.0 * sigma)) : 0.0;
    case TBIL_FLAT:
        return (x <= sigma) ? (1.0 / sigma) : 0.0;
    case TBIL_INVERSE:
        if (x <= sigma) {
            return (x != 0.0) ? (1.0 / x) : 1.0;
        }
        return 0.0;
    default:
        return 0.0;
    }
}

int svt_mcd_tbil_ctx_create(const McdTbilCfg* cfg, uint32_t bitdepth, McdTbilCtx** out) {
    if (!cfg || !out || bitdepth < 8 || bitdepth > 16 || cfg->kern_s < 0 || cfg->kern_s > 9 || cfg->kern_i < 0 ||
        cfg->kern_i > 9 || cfg->restype < 0 || cfg->restype > 3) {
        return MCD_ERR_PARAM;
    }
    *out            = NULL;
    McdTbilCtx* ctx = (McdTbilCtx*)calloc(1, sizeof(*ctx));
    if (!ctx) {
        return MCD_ERR_NOMEM;
    }
    ctx->cfg       = *cfg;
    ctx->bitdepth  = bitdepth;
    ctx->pixel_max = (1 << bitdepth) - 1;

    for (int p = 0; p < 3; ++p) {
        const int32_t diam = cfg->diameter[p];
        if (diam < 3 || (diam & 1) == 0 || diam > TBIL_MAX_DIAMETER || !isfinite(cfg->sdev[p]) || cfg->sdev[p] <= 0.0 ||
            !isfinite(cfg->idev[p]) || cfg->idev[p] <= 0.0 || !isfinite(cfg->cs[p]) || cfg->cs[p] < 0.0) {
            svt_mcd_tbil_ctx_destroy(&ctx);
            return MCD_ERR_PARAM;
        }
        const int32_t radius    = diam >> 1;
        const int32_t win       = diam * diam;
        const int32_t diff_size = ctx->pixel_max * (cfg->d2 ? 4 : 2) + 1;

        ctx->spatial_weights[p] = (double*)malloc((size_t)win * sizeof(double));
        ctx->diff_weights[p]    = (double*)malloc((size_t)diff_size * sizeof(double));
        if (!ctx->spatial_weights[p] || !ctx->diff_weights[p]) {
            svt_mcd_tbil_ctx_destroy(&ctx);
            return MCD_ERR_NOMEM;
        }

        int32_t b = 0;
        for (int32_t dy = -radius; dy <= radius; ++dy) {
            for (int32_t dx = -radius; dx <= radius; ++dx) {
                const double dist          = sqrt((double)(dy * dy + dx * dx));
                ctx->spatial_weights[p][b] = tbil_kernel_value(dist, cfg->sdev[p], cfg->kern_s);
                ++b;
            }
        }
        const int32_t mid = radius * diam + radius;
        ctx->spatial_weights[p][mid] *= cfg->cs[p];

        const double  idev_scaled = cfg->idev[p] * (double)ctx->pixel_max / 255.0;
        const int32_t half        = diff_size / 2;
        for (int32_t x = 0; x <= half; ++x) {
            const double val = tbil_kernel_value((double)x / (cfg->d2 ? 2.0 : 1.0), idev_scaled, cfg->kern_i);
            ctx->diff_weights[p][half + x] = val;
            ctx->diff_weights[p][half - x] = val;
        }
        ctx->cw_weight[p] = ctx->spatial_weights[p][mid] * ctx->diff_weights[p][half] * (double)(diam - 1);
    }

    *out = ctx;
    return MCD_SUCCESS;
}

void svt_mcd_tbil_ctx_destroy(McdTbilCtx** ctx) {
    if (!ctx || !*ctx) {
        return;
    }
    for (int p = 0; p < 3; ++p) {
        free((*ctx)->spatial_weights[p]);
        free((*ctx)->diff_weights[p]);
    }
    free(*ctx);
    *ctx = NULL;
}

// exact weighted median; matches upstream histogram scan (sum <= 0.5*total)

typedef struct TbilTap {
    int32_t val;
    double  w;
} TbilTap;

static inline int32_t tbil_weighted_median(TbilTap* taps, int32_t n, int32_t fallback, bool cw, int32_t center_val,
                                           double cw_weight) {
    double total = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        total += taps[i].w;
    }
    if (total < TBIL_MINS) {
        return fallback;
    }
    if (cw) {
        taps[n].val = center_val;
        taps[n].w   = cw_weight;
        ++n;
        total += cw_weight;
    }
    for (int32_t i = 1; i < n; ++i) {
        const TbilTap key = taps[i];
        int32_t       j   = i - 1;
        while (j >= 0 && taps[j].val > key.val) {
            taps[j + 1] = taps[j];
            --j;
        }
        taps[j + 1] = key;
    }
    const double half = total * 0.5;
    double       acc  = 0.0;
    for (int32_t i = 0; i < n;) {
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

// 3x3 SVD MLR; exact port of upstream mlre/svdcmp

static double tbil_pythag(double a, double b) {
    const double at = fabs(a);
    const double bt = fabs(b);
    if (at > bt) {
        const double ct = bt / at;
        return at * sqrt(1.0 + ct * ct);
    }
    if (bt > 0.0) {
        const double ct = at / bt;
        return bt * sqrt(1.0 + ct * ct);
    }
    return 0.0;
}

static void tbil_svdcmp3(double a[9], double w[3], double v[9]) {
    double rv1[3];
    double anorm = 0.0, g = 0.0, scale = 0.0;
    int    l = 0;

    for (int i = 0; i < 3; ++i) {
        l      = i + 1;
        rv1[i] = scale * g;
        g = scale = 0.0;
        double s  = 0.0;
        for (int k = i; k < 3; ++k) {
            scale += fabs(a[k * 3 + i]);
        }
        if (scale) {
            for (int k = i; k < 3; ++k) {
                a[k * 3 + i] /= scale;
                s += a[k * 3 + i] * a[k * 3 + i];
            }
            const double f = a[i * 3 + i];
            g              = -copysign(sqrt(s), f);
            const double h = f * g - s;
            a[i * 3 + i]   = f - g;
            if (i != 2) {
                for (int j = l; j < 3; ++j) {
                    s = 0.0;
                    for (int k = i; k < 3; ++k) {
                        s += a[k * 3 + i] * a[k * 3 + j];
                    }
                    const double fac = s / h;
                    for (int k = i; k < 3; ++k) {
                        a[k * 3 + j] += fac * a[k * 3 + i];
                    }
                }
            }
            for (int k = i; k < 3; ++k) {
                a[k * 3 + i] *= scale;
            }
        }
        w[i] = scale * g;
        g = s = scale = 0.0;
        if (i != 2) {
            for (int k = l; k < 3; ++k) {
                scale += fabs(a[i * 3 + k]);
            }
            if (scale) {
                for (int k = l; k < 3; ++k) {
                    a[i * 3 + k] /= scale;
                    s += a[i * 3 + k] * a[i * 3 + k];
                }
                const double f = a[i * 3 + l];
                g              = -copysign(sqrt(s), f);
                const double h = f * g - s;
                a[i * 3 + l]   = f - g;
                for (int k = l; k < 3; ++k) {
                    rv1[k] = a[i * 3 + k] / h;
                }
                for (int j = l; j < 3; ++j) {
                    s = 0.0;
                    for (int k = l; k < 3; ++k) {
                        s += a[j * 3 + k] * a[i * 3 + k];
                    }
                    for (int k = l; k < 3; ++k) {
                        a[j * 3 + k] += s * rv1[k];
                    }
                }
                for (int k = l; k < 3; ++k) {
                    a[i * 3 + k] *= scale;
                }
            }
        }
        const double cand = fabs(w[i]) + fabs(rv1[i]);
        if (cand > anorm) {
            anorm = cand;
        }
    }
    for (int i = 2; i >= 0; --i) {
        if (i < 2) {
            if (g) {
                for (int j = l; j < 3; ++j) {
                    v[j * 3 + i] = (a[i * 3 + j] / a[i * 3 + l]) / g;
                }
                for (int j = l; j < 3; ++j) {
                    double s = 0.0;
                    for (int k = l; k < 3; ++k) {
                        s += a[i * 3 + k] * v[k * 3 + j];
                    }
                    for (int k = l; k < 3; ++k) {
                        v[k * 3 + j] += s * v[k * 3 + i];
                    }
                }
            }
            for (int j = l; j < 3; ++j) {
                v[i * 3 + j] = v[j * 3 + i] = 0.0;
            }
        }
        v[i * 3 + i] = 1.0;
        g            = rv1[i];
        l            = i;
    }
    for (int i = 2; i >= 0; --i) {
        l = i + 1;
        g = w[i];
        if (i < 2) {
            for (int j = l; j < 3; ++j) {
                a[i * 3 + j] = 0.0;
            }
        }
        if (g) {
            g = 1.0 / g;
            if (i != 2) {
                for (int j = l; j < 3; ++j) {
                    double s = 0.0;
                    for (int k = l; k < 3; ++k) {
                        s += a[k * 3 + i] * a[k * 3 + j];
                    }
                    const double f = (s / a[i * 3 + i]) * g;
                    for (int k = i; k < 3; ++k) {
                        a[k * 3 + j] += f * a[k * 3 + i];
                    }
                }
            }
            for (int j = i; j < 3; ++j) {
                a[j * 3 + i] *= g;
            }
        } else {
            for (int j = i; j < 3; ++j) {
                a[j * 3 + i] = 0.0;
            }
        }
        ++a[i * 3 + i];
    }
    for (int k = 2; k >= 0; --k) {
        for (int its = 0; its < 30; ++its) {
            int flag = 1;
            int nm   = 0;
            for (l = k; l >= 0; --l) {
                nm = l - 1;
                if (fabs(rv1[l]) + anorm == anorm) {
                    flag = 0;
                    break;
                }
                if (fabs(w[nm]) + anorm == anorm) {
                    break;
                }
            }
            if (flag) {
                double c = 0.0, s = 1.0;
                for (int i = l; i <= k; ++i) {
                    const double f = s * rv1[i];
                    if (fabs(f) + anorm != anorm) {
                        g        = w[i];
                        double h = tbil_pythag(f, g);
                        w[i]     = h;
                        h        = 1.0 / h;
                        c        = g * h;
                        s        = -f * h;
                        for (int j = 0; j < 3; ++j) {
                            const double y = a[j * 3 + nm];
                            const double z = a[j * 3 + i];
                            a[j * 3 + nm]  = y * c + z * s;
                            a[j * 3 + i]   = z * c - y * s;
                        }
                    }
                }
            }
            double z = w[k];
            if (l == k) {
                if (z < 0.0) {
                    w[k] = -z;
                    for (int j = 0; j < 3; ++j) {
                        v[j * 3 + k] = -v[j * 3 + k];
                    }
                }
                break;
            }
            double x = w[l];
            nm       = k - 1;
            double y = w[nm];
            g        = rv1[nm];
            double h = rv1[k];
            double f = ((y - z) * (y + z) + (g - h) * (g + h)) / (2.0 * h * y);
            g        = tbil_pythag(f, 1.0);
            f        = ((x - z) * (x + z) + h * ((y / (f + copysign(g, f))) - h)) / x;
            double c = 1.0, s = 1.0;
            for (int j = l; j <= nm; ++j) {
                const int i = j + 1;
                g           = rv1[i];
                y           = w[i];
                h           = s * g;
                g           = c * g;
                z           = tbil_pythag(f, h);
                rv1[j]      = z;
                c           = f / z;
                s           = h / z;
                f           = x * c + g * s;
                g           = g * c - x * s;
                h           = y * s;
                y           = y * c;
                for (int jj = 0; jj < 3; ++jj) {
                    x             = v[jj * 3 + j];
                    z             = v[jj * 3 + i];
                    v[jj * 3 + j] = x * c + z * s;
                    v[jj * 3 + i] = z * c - x * s;
                }
                z    = tbil_pythag(f, h);
                w[j] = z;
                if (z) {
                    z = 1.0 / z;
                    c = f * z;
                    s = h * z;
                }
                f = (c * g) + (s * y);
                x = (c * y) - (s * g);
                for (int jj = 0; jj < 3; ++jj) {
                    y             = a[jj * 3 + j];
                    z             = a[jj * 3 + i];
                    a[jj * 3 + j] = y * c + z * s;
                    a[jj * 3 + i] = z * c - y * s;
                }
            }
            rv1[l] = 0.0;
            rv1[k] = f;
            w[k]   = x;
        }
    }
}

// forms X^T W X and X^T W y directly; algebraically identical to upstream mlre(), no heap
static int32_t tbil_mlr_solve(const double* yi, const double* wi, int32_t lw, int32_t lh, int32_t cx, int32_t cy,
                              int32_t radius, int32_t diameter, int32_t pixel_max) {
    double xtwx[9] = {0};
    double xtwy[3] = {0};

    wi += cy * diameter;
    yi += cy * diameter;

    for (int32_t j = 0; j < lh; ++j) {
        const int32_t row = j * diameter;
        for (int32_t k = 0; k < lw; ++k) {
            const double w  = wi[row + cx + k];
            const double y  = yi[row + cx + k];
            const double dj = (double)j;
            const double dk = (double)k;
            xtwx[0] += w;
            xtwx[1] += w * dj;
            xtwx[2] += w * dk;
            xtwx[4] += w * dj * dj;
            xtwx[5] += w * dj * dk;
            xtwx[8] += w * dk * dk;
            xtwy[0] += w * y;
            xtwy[1] += w * dj * y;
            xtwy[2] += w * dk * y;
        }
    }
    xtwx[3] = xtwx[1];
    xtwx[6] = xtwx[2];
    xtwx[7] = xtwx[5];

    double wjlr[3], vlr[9], xtwxi[9], blr[3];
    tbil_svdcmp3(xtwx, wjlr, vlr);

    for (int i = 0; i < 3; ++i) {
        wjlr[i] = (fabs(wjlr[i]) <= FLT_EPSILON) ? 0.0 : (1.0 / wjlr[i]);
    }
    for (int j = 0; j < 3; ++j) {
        for (int k = j; k < 3; ++k) {
            const double tmp = xtwx[j * 3 + k];
            xtwx[j * 3 + k]  = xtwx[k * 3 + j] * wjlr[j];
            xtwx[k * 3 + j]  = tmp * wjlr[k];
        }
    }
    for (int j = 0; j < 3; ++j) {
        for (int k = 0; k < 3; ++k) {
            double acc = 0.0;
            for (int l = 0; l < 3; ++l) {
                acc += vlr[j * 3 + l] * xtwx[l * 3 + k];
            }
            xtwxi[j * 3 + k] = acc;
        }
    }
    for (int j = 0; j < 3; ++j) {
        double acc = 0.0;
        for (int l = 0; l < 3; ++l) {
            acc += xtwxi[j * 3 + l] * xtwy[l];
        }
        blr[j] = acc;
    }

    int32_t res = (int32_t)(blr[0] + blr[1] * (double)(radius - cy) + blr[2] * (double)(radius - cx) + 0.5);
    if (res < 0) {
        res = 0;
    } else if (res > pixel_max) {
        res = pixel_max;
    }
    return res;
}

void svt_mcd_simd_tbil_mean_row_u8_c(const uint8_t* src_top, const uint8_t* src_cur, uint8_t* dst, uint32_t stride,
                                     uint32_t width, int32_t diameter, const double* spatial_w,
                                     const double* diff_w_center, bool d2) {
    const int32_t radius = diameter >> 1;
    const int32_t mid_p  = (int32_t)width - radius;
    const int32_t win    = diameter * diameter;

    if (d2 && diameter <= TBIL_SYMM_MAX_DIAM) {
        for (int32_t x = radius; x < mid_p; ++x) {
            double        wt_buf[(TBIL_SYMM_MAX_DIAM * TBIL_SYMM_MAX_DIAM + 1) / 2];
            double        wsum = 0.0;
            double        sumw = 0.0;
            const int32_t cp   = (int32_t)src_cur[x] << 1;
            int32_t       widx = 0;
            for (int32_t u = 0; u <= radius; ++u) {
                const uint8_t* r1   = src_top + (size_t)u * stride + (x - radius);
                const uint8_t* r2   = src_top + (size_t)(diameter - 1 - u) * stride + (x - radius);
                const int32_t  vmax = (u < radius) ? diameter : (radius + 1);
                for (int32_t v = 0; v < vmax; ++v, ++widx) {
                    const int32_t diff = cp - (int32_t)r1[v] - (int32_t)r2[diameter - 1 - v];
                    const double  wt   = spatial_w[widx] * diff_w_center[diff];
                    wt_buf[widx]       = wt;
                    wsum += (double)r1[v] * wt;
                    sumw += wt;
                }
            }
            for (int32_t u = radius; u < diameter; ++u) {
                const uint8_t* r1     = src_top + (size_t)u * stride + (x - radius);
                const int32_t  vstart = (u == radius) ? (radius + 1) : 0;
                for (int32_t v = vstart; v < diameter; ++v, ++widx) {
                    const double wt = wt_buf[win - 1 - widx];
                    wsum += (double)r1[v] * wt;
                    sumw += wt;
                }
            }
            dst[x] = (sumw >= TBIL_MINS) ? (uint8_t)(int32_t)((wsum / sumw) + 0.5) : src_cur[x];
        }
        return;
    }

    for (int32_t x = radius; x < mid_p; ++x) {
        double        wsum = 0.0;
        double        sumw = 0.0;
        const int32_t cp   = d2 ? ((int32_t)src_cur[x] << 1) : (int32_t)src_cur[x];
        int32_t       widx = 0;
        for (int32_t u = 0; u < diameter; ++u) {
            const uint8_t* r1 = src_top + (size_t)u * stride + (x - radius);
            const uint8_t* r2 = d2 ? (src_top + (size_t)(diameter - 1 - u) * stride + (x - radius)) : NULL;
            for (int32_t v = 0; v < diameter; ++v, ++widx) {
                const int32_t diff = d2 ? (cp - (int32_t)r1[v] - (int32_t)r2[diameter - 1 - v]) : (cp - (int32_t)r1[v]);
                const double  wt   = spatial_w[widx] * diff_w_center[diff];
                wsum += (double)r1[v] * wt;
                sumw += wt;
            }
        }
        dst[x] = (sumw >= TBIL_MINS) ? (uint8_t)(int32_t)((wsum / sumw) + 0.5) : src_cur[x];
    }
}

void svt_mcd_simd_tbil_mean_row_u16_c(const uint16_t* src_top, const uint16_t* src_cur, uint16_t* dst, uint32_t stride,
                                      uint32_t width, int32_t diameter, const double* spatial_w,
                                      const double* diff_w_center, bool d2) {
    const int32_t radius = diameter >> 1;
    const int32_t mid_p  = (int32_t)width - radius;
    const int32_t win    = diameter * diameter;

    if (d2 && diameter <= TBIL_SYMM_MAX_DIAM) {
        for (int32_t x = radius; x < mid_p; ++x) {
            double        wt_buf[(TBIL_SYMM_MAX_DIAM * TBIL_SYMM_MAX_DIAM + 1) / 2];
            double        wsum = 0.0;
            double        sumw = 0.0;
            const int32_t cp   = (int32_t)src_cur[x] << 1;
            int32_t       widx = 0;
            for (int32_t u = 0; u <= radius; ++u) {
                const uint16_t* r1   = src_top + (size_t)u * stride + (x - radius);
                const uint16_t* r2   = src_top + (size_t)(diameter - 1 - u) * stride + (x - radius);
                const int32_t   vmax = (u < radius) ? diameter : (radius + 1);
                for (int32_t v = 0; v < vmax; ++v, ++widx) {
                    const int32_t diff = cp - (int32_t)r1[v] - (int32_t)r2[diameter - 1 - v];
                    const double  wt   = spatial_w[widx] * diff_w_center[diff];
                    wt_buf[widx]       = wt;
                    wsum += (double)r1[v] * wt;
                    sumw += wt;
                }
            }
            for (int32_t u = radius; u < diameter; ++u) {
                const uint16_t* r1     = src_top + (size_t)u * stride + (x - radius);
                const int32_t   vstart = (u == radius) ? (radius + 1) : 0;
                for (int32_t v = vstart; v < diameter; ++v, ++widx) {
                    const double wt = wt_buf[win - 1 - widx];
                    wsum += (double)r1[v] * wt;
                    sumw += wt;
                }
            }
            dst[x] = (sumw >= TBIL_MINS) ? (uint16_t)(int32_t)((wsum / sumw) + 0.5) : src_cur[x];
        }
        return;
    }

    for (int32_t x = radius; x < mid_p; ++x) {
        double        wsum = 0.0;
        double        sumw = 0.0;
        const int32_t cp   = d2 ? ((int32_t)src_cur[x] << 1) : (int32_t)src_cur[x];
        int32_t       widx = 0;
        for (int32_t u = 0; u < diameter; ++u) {
            const uint16_t* r1 = src_top + (size_t)u * stride + (x - radius);
            const uint16_t* r2 = d2 ? (src_top + (size_t)(diameter - 1 - u) * stride + (x - radius)) : NULL;
            for (int32_t v = 0; v < diameter; ++v, ++widx) {
                const int32_t diff = d2 ? (cp - (int32_t)r1[v] - (int32_t)r2[diameter - 1 - v]) : (cp - (int32_t)r1[v]);
                const double  wt   = spatial_w[widx] * diff_w_center[diff];
                wsum += (double)r1[v] * wt;
                sumw += wt;
            }
        }
        dst[x] = (sumw >= TBIL_MINS) ? (uint16_t)(int32_t)((wsum / sumw) + 0.5) : src_cur[x];
    }
}

void svt_mcd_simd_tbil_med3_row_u8_c(const uint8_t* src_top, const uint8_t* src_cur, uint8_t* dst, uint32_t stride,
                                     uint32_t width, const double* spatial_w, const double* diff_w_center, bool d2,
                                     bool cw, double cw_weight) {
    const uint8_t* r0 = src_top;
    const uint8_t* r1 = src_top + stride;
    const uint8_t* r2 = src_top + (size_t)2 * stride;

    for (uint32_t x = 1; x + 1 < width; ++x) {
        TbilTap       taps[10];
        const int32_t c0   = (int32_t)src_cur[x];
        const int32_t cp   = d2 ? (c0 << 1) : c0;
        const int32_t p[9] = {r0[x - 1], r0[x], r0[x + 1], r1[x - 1], r1[x], r1[x + 1], r2[x - 1], r2[x], r2[x + 1]};
        for (int k = 0; k < 9; ++k) {
            const int32_t diff = d2 ? (cp - p[k] - p[8 - k]) : (cp - p[k]);
            taps[k].val        = p[k];
            taps[k].w          = spatial_w[k] * diff_w_center[diff];
        }
        dst[x] = (uint8_t)tbil_weighted_median(taps, 9, c0, cw, c0, cw_weight);
    }
}

void svt_mcd_simd_tbil_med3_row_u16_c(const uint16_t* src_top, const uint16_t* src_cur, uint16_t* dst, uint32_t stride,
                                      uint32_t width, const double* spatial_w, const double* diff_w_center, bool d2,
                                      bool cw, double cw_weight) {
    const uint16_t* r0 = src_top;
    const uint16_t* r1 = src_top + stride;
    const uint16_t* r2 = src_top + (size_t)2 * stride;

    for (uint32_t x = 1; x + 1 < width; ++x) {
        TbilTap       taps[10];
        const int32_t c0   = (int32_t)src_cur[x];
        const int32_t cp   = d2 ? (c0 << 1) : c0;
        const int32_t p[9] = {r0[x - 1], r0[x], r0[x + 1], r1[x - 1], r1[x], r1[x + 1], r2[x - 1], r2[x], r2[x + 1]};
        for (int k = 0; k < 9; ++k) {
            const int32_t diff = d2 ? (cp - p[k] - p[8 - k]) : (cp - p[k]);
            taps[k].val        = p[k];
            taps[k].w          = spatial_w[k] * diff_w_center[diff];
        }
        dst[x] = (uint16_t)tbil_weighted_median(taps, 9, c0, cw, c0, cw_weight);
    }
}

void svt_mcd_simd_tbil_med_row_u8_c(const uint8_t* src_top, const uint8_t* src_cur, uint8_t* dst, uint32_t stride,
                                    uint32_t width, int32_t diameter, const double* spatial_w,
                                    const double* diff_w_center, bool d2, bool cw, double cw_weight, double* hist) {
    const int32_t radius = diameter >> 1;
    const int32_t mid_p  = (int32_t)width - radius;
    const int32_t win    = diameter * diameter;
    double        local_hist[256];
    double*       use_hist = hist ? hist : local_hist;

    for (int32_t x = radius; x < mid_p; ++x) {
        int32_t       vals[TBIL_MAX_WINDOW];
        double        wts[TBIL_MAX_WINDOW];
        const int32_t c0 = (int32_t)src_cur[x];
        const int32_t cp = d2 ? (c0 << 1) : c0;

        if (d2) {
            int32_t widx = 0;
            for (int32_t u = 0; u <= radius; ++u) {
                const uint8_t* r1   = src_top + (size_t)u * stride + (x - radius);
                const uint8_t* r2   = src_top + (size_t)(diameter - 1 - u) * stride + (x - radius);
                const int32_t  vmax = (u < radius) ? diameter : (radius + 1);
                for (int32_t v = 0; v < vmax; ++v, ++widx) {
                    const int32_t sv1  = (int32_t)r1[v];
                    const int32_t sv2  = (int32_t)r2[diameter - 1 - v];
                    const int32_t diff = cp - sv1 - sv2;
                    const double  wt   = spatial_w[widx] * diff_w_center[diff];
                    const int32_t sym  = win - 1 - widx;
                    vals[widx]         = sv1;
                    wts[widx]          = wt;
                    vals[sym]          = sv2;
                    wts[sym]           = wt;
                }
            }
        } else {
            int32_t widx = 0;
            for (int32_t u = 0; u < diameter; ++u) {
                const uint8_t* r1 = src_top + (size_t)u * stride + (x - radius);
                for (int32_t v = 0; v < diameter; ++v, ++widx) {
                    const int32_t sv   = (int32_t)r1[v];
                    const int32_t diff = cp - sv;
                    vals[widx]         = sv;
                    wts[widx]          = spatial_w[widx] * diff_w_center[diff];
                }
            }
        }
        dst[x] = (uint8_t)mcd_tbil_wmed_bitmask(vals, wts, win, c0, cw, c0, cw_weight, use_hist);
    }
}

void svt_mcd_simd_tbil_med_row_u16_c(const uint16_t* src_top, const uint16_t* src_cur, uint16_t* dst, uint32_t stride,
                                     uint32_t width, int32_t diameter, const double* spatial_w,
                                     const double* diff_w_center, bool d2, bool cw, double cw_weight, int32_t pixel_max,
                                     double* hist) {
    const int32_t radius = diameter >> 1;
    const int32_t mid_p  = (int32_t)width - radius;
    const int32_t win    = diameter * diameter;

    if (!hist || pixel_max > 4095) {
        for (int32_t x = radius; x < mid_p; ++x) {
            TbilTap       taps[TBIL_MAX_WINDOW + 1];
            const int32_t c0_raw = (int32_t)src_cur[x];
            const int32_t c0     = c0_raw > pixel_max ? pixel_max : c0_raw;
            const int32_t cp     = d2 ? (c0 << 1) : c0;
            if (d2) {
                int32_t widx = 0;
                for (int32_t u = 0; u <= radius; ++u) {
                    const uint16_t* r1   = src_top + (size_t)u * stride + (x - radius);
                    const uint16_t* r2   = src_top + (size_t)(diameter - 1 - u) * stride + (x - radius);
                    const int32_t   vmax = (u < radius) ? diameter : (radius + 1);
                    for (int32_t v = 0; v < vmax; ++v, ++widx) {
                        const int32_t sv1  = (int32_t)r1[v] > pixel_max ? pixel_max : (int32_t)r1[v];
                        const int32_t sv2  = (int32_t)r2[diameter - 1 - v] > pixel_max ? pixel_max : (int32_t)r2[diameter - 1 - v];
                        const int32_t diff = cp - sv1 - sv2;
                        const double  wt   = spatial_w[widx] * diff_w_center[diff];
                        const int32_t sym  = win - 1 - widx;
                        taps[widx].val     = sv1;
                        taps[widx].w       = wt;
                        taps[sym].val      = sv2;
                        taps[sym].w        = wt;
                    }
                }
            } else {
                int32_t widx = 0;
                for (int32_t u = 0; u < diameter; ++u) {
                    const uint16_t* r1 = src_top + (size_t)u * stride + (x - radius);
                    for (int32_t v = 0; v < diameter; ++v, ++widx) {
                        const int32_t sv   = (int32_t)r1[v] > pixel_max ? pixel_max : (int32_t)r1[v];
                        const int32_t diff = cp - sv;
                        taps[widx].val     = sv;
                        taps[widx].w       = spatial_w[widx] * diff_w_center[diff];
                    }
                }
            }
            dst[x] = (uint16_t)tbil_weighted_median(taps, win, c0, cw, c0, cw_weight);
        }
        return;
    }

    for (int32_t x = radius; x < mid_p; ++x) {
        int32_t       vals[TBIL_MAX_WINDOW];
        double        wts[TBIL_MAX_WINDOW];
        const int32_t c0_raw = (int32_t)src_cur[x];
        const int32_t c0     = c0_raw > pixel_max ? pixel_max : c0_raw;
        const int32_t cp     = d2 ? (c0 << 1) : c0;

        if (d2) {
            int32_t widx = 0;
            for (int32_t u = 0; u <= radius; ++u) {
                const uint16_t* r1   = src_top + (size_t)u * stride + (x - radius);
                const uint16_t* r2   = src_top + (size_t)(diameter - 1 - u) * stride + (x - radius);
                const int32_t   vmax = (u < radius) ? diameter : (radius + 1);
                for (int32_t v = 0; v < vmax; ++v, ++widx) {
                    const int32_t sv1  = (int32_t)r1[v] > pixel_max ? pixel_max : (int32_t)r1[v];
                    const int32_t sv2  = (int32_t)r2[diameter - 1 - v] > pixel_max ? pixel_max : (int32_t)r2[diameter - 1 - v];
                    const int32_t diff = cp - sv1 - sv2;
                    const double  wt   = spatial_w[widx] * diff_w_center[diff];
                    const int32_t sym  = win - 1 - widx;
                    vals[widx]         = sv1;
                    wts[widx]          = wt;
                    vals[sym]          = sv2;
                    wts[sym]           = wt;
                }
            }
        } else {
            int32_t widx = 0;
            for (int32_t u = 0; u < diameter; ++u) {
                const uint16_t* r1 = src_top + (size_t)u * stride + (x - radius);
                for (int32_t v = 0; v < diameter; ++v, ++widx) {
                    const int32_t sv   = (int32_t)r1[v] > pixel_max ? pixel_max : (int32_t)r1[v];
                    const int32_t diff = cp - sv;
                    vals[widx]         = sv;
                    wts[widx]          = spatial_w[widx] * diff_w_center[diff];
                }
            }
        }
        dst[x] = (uint16_t)mcd_tbil_wmed_bitmask(vals, wts, win, c0, cw, c0, cw_weight, hist);
    }
}

static inline int32_t tbil_load_clamped(const McdPlane* p, int32_t x, int32_t y, int32_t pixel_max) {
    if (!p->highbd) {
        return (int32_t)((const uint8_t*)p->data)[(size_t)y * p->stride + (uint32_t)x];
    }
    const int32_t v = (int32_t)((const uint16_t*)p->data)[(size_t)y * p->stride + (uint32_t)x];
    return v > pixel_max ? pixel_max : v;
}

static inline void tbil_store(McdPlane* p, int32_t x, int32_t y, int32_t v) {
    if (p->highbd) {
        ((uint16_t*)p->data)[(size_t)y * p->stride + (uint32_t)x] = (uint16_t)v;
    } else {
        ((uint8_t*)p->data)[(size_t)y * p->stride + (uint32_t)x] = (uint8_t)v;
    }
}

static int32_t tbil_eval_pixel(const McdPlane* src, int32_t x, int32_t y, int32_t diameter, const double* spatial_w,
                               const double* diff_w_center, bool d2, int32_t restype, double cw_weight,
                               int32_t pixel_max, double* hist) {
    const int32_t radius   = diameter >> 1;
    const int32_t w        = (int32_t)src->w;
    const int32_t h        = (int32_t)src->h;
    const bool    interior = (x >= radius && x < w - radius && y >= radius && y < h - radius);
    const bool    use_d2   = d2 && interior;

    const int32_t starty = (y > radius) ? (y - radius) : 0;
    const int32_t stopy  = (y + radius < h) ? (y + radius) : (h - 1);
    const int32_t startx = (x > radius) ? (x - radius) : 0;
    const int32_t stopx  = (x + radius < w) ? (x + radius) : (w - 1);
    const int32_t cy     = radius + starty - y;
    const int32_t cx     = radius + startx - x;
    const int32_t c0     = tbil_load_clamped(src, x, y, pixel_max);

    if (restype == TBIL_MEAN) {
        double wsum = 0.0, sumw = 0.0;
        for (int32_t u = starty; u <= stopy; ++u) {
            const int32_t wy = (cy + (u - starty)) * diameter;
            for (int32_t v = startx; v <= stopx; ++v) {
                const int32_t wx   = cx + (v - startx);
                const int32_t sv   = tbil_load_clamped(src, v, u, pixel_max);
                const int32_t diff = use_d2 ? ((c0 << 1) - sv - tbil_load_clamped(src, 2 * x - v, 2 * y - u, pixel_max))
                                            : (d2 ? ((c0 - sv) << 1) : (c0 - sv));
                const double  wt   = spatial_w[wy + wx] * diff_w_center[diff];
                wsum += (double)sv * wt;
                sumw += wt;
            }
        }
        return (sumw >= TBIL_MINS) ? (int32_t)((wsum / sumw) + 0.5) : c0;
    }

    if (restype == TBIL_MEDIAN || restype == TBIL_CWMEDIAN) {
        if (hist && pixel_max <= 4095) {
            int32_t vals[TBIL_MAX_WINDOW];
            double  wts[TBIL_MAX_WINDOW];
            int32_t n = 0;
            for (int32_t u = starty; u <= stopy; ++u) {
                const int32_t wy = (cy + (u - starty)) * diameter;
                for (int32_t v = startx; v <= stopx; ++v) {
                    const int32_t wx   = cx + (v - startx);
                    const int32_t sv   = tbil_load_clamped(src, v, u, pixel_max);
                    const int32_t diff = use_d2 ? ((c0 << 1) - sv - tbil_load_clamped(src, 2 * x - v, 2 * y - u, pixel_max))
                                                : (d2 ? ((c0 - sv) << 1) : (c0 - sv));
                    vals[n]            = sv;
                    wts[n]             = spatial_w[wy + wx] * diff_w_center[diff];
                    ++n;
                }
            }
            return mcd_tbil_wmed_bitmask(vals, wts, n, c0, restype == TBIL_CWMEDIAN, c0, cw_weight, hist);
        }
        TbilTap taps[TBIL_MAX_WINDOW + 1];
        int32_t n = 0;
        for (int32_t u = starty; u <= stopy; ++u) {
            const int32_t wy = (cy + (u - starty)) * diameter;
            for (int32_t v = startx; v <= stopx; ++v) {
                const int32_t wx   = cx + (v - startx);
                const int32_t sv   = tbil_load_clamped(src, v, u, pixel_max);
                const int32_t diff = use_d2 ? ((c0 << 1) - sv - tbil_load_clamped(src, 2 * x - v, 2 * y - u, pixel_max))
                                            : (d2 ? ((c0 - sv) << 1) : (c0 - sv));
                taps[n].val        = sv;
                taps[n].w          = spatial_w[wy + wx] * diff_w_center[diff];
                ++n;
            }
        }
        return tbil_weighted_median(taps, n, c0, restype == TBIL_CWMEDIAN, c0, cw_weight);
    }

    // TBIL_MLR
    double pixels[TBIL_MAX_WINDOW];
    double weights[TBIL_MAX_WINDOW];
    double sumw = 0.0;
    for (int32_t u = starty; u <= stopy; ++u) {
        const int32_t wy = (cy + (u - starty)) * diameter;
        for (int32_t v = startx; v <= stopx; ++v) {
            const int32_t wx   = cx + (v - startx);
            const int32_t sv   = tbil_load_clamped(src, v, u, pixel_max);
            const int32_t diff = use_d2 ? ((c0 << 1) - sv - tbil_load_clamped(src, 2 * x - v, 2 * y - u, pixel_max))
                                        : (d2 ? ((c0 - sv) << 1) : (c0 - sv));
            const double  wt   = spatial_w[wy + wx] * diff_w_center[diff];
            pixels[wy + wx]    = (double)sv;
            weights[wy + wx]   = wt;
            sumw += wt;
        }
    }
    if (sumw < TBIL_MINS) {
        return c0;
    }
    return tbil_mlr_solve(pixels, weights, stopx - startx + 1, stopy - starty + 1, cx, cy, radius, diameter, pixel_max);
}

typedef struct TbilStripeCtx {
    const McdPlane* src;
    McdPlane*       dst;
    int32_t         w;
    int32_t         h;
    int32_t         diameter;
    int32_t         radius;
    const double*   sw;
    const double*   dw_ctr;
    double          cw_w;
    bool            d2;
    int32_t         rt;
    int32_t         pmax;
    double*         hist_buf;
    uint32_t        hist_slots;
    size_t          hist_stride;
} TbilStripeCtx;

static void tbil_row_stripe_worker(void* arg, uint32_t y_start, uint32_t y_end, uint32_t worker_id) {
    const TbilStripeCtx* c        = (const TbilStripeCtx*)arg;
    const McdPlane*      src      = c->src;
    McdPlane*            dst      = c->dst;
    const int32_t        w        = c->w;
    const int32_t        h        = c->h;
    const int32_t        diameter = c->diameter;
    const int32_t        radius   = c->radius;
    const double*        sw       = c->sw;
    const double*        dw_ctr   = c->dw_ctr;
    const double         cw_w     = c->cw_w;
    const bool           d2       = c->d2;
    const int32_t        rt       = c->rt;
    const int32_t        pmax     = c->pmax;

    double* hist_heap = NULL;
    double* hist      = NULL;
    if ((rt == TBIL_MEDIAN || rt == TBIL_CWMEDIAN) && diameter > 3 && pmax <= 4095) {
        if (c->hist_buf && worker_id < c->hist_slots) {
            hist = c->hist_buf + (size_t)worker_id * c->hist_stride;
        } else {
            hist_heap = (double*)malloc(c->hist_stride * sizeof(double));
            hist      = hist_heap;
        }
    }

    for (int32_t y = (int32_t)y_start; y < (int32_t)y_end; ++y) {
        const bool y_inner = (y >= radius && y < h - radius);
        if (y_inner && rt == TBIL_MEAN) {
            for (int32_t x = 0; x < radius; ++x) {
                tbil_store(dst, x, y, tbil_eval_pixel(src, x, y, diameter, sw, dw_ctr, d2, rt, cw_w, pmax, NULL));
            }
            if (!src->highbd) {
                const uint8_t* sp = (const uint8_t*)src->data;
                uint8_t*       dp = (uint8_t*)dst->data;
                svt_mcd_simd_tbil_mean_row_u8(sp + (size_t)(y - radius) * src->stride,
                                              sp + (size_t)y * src->stride,
                                              dp + (size_t)y * dst->stride,
                                              src->stride,
                                              src->w,
                                              diameter,
                                              sw,
                                              dw_ctr,
                                              d2);
            } else {
                const uint16_t* sp = (const uint16_t*)src->data;
                uint16_t*       dp = (uint16_t*)dst->data;
                svt_mcd_simd_tbil_mean_row_u16(sp + (size_t)(y - radius) * src->stride,
                                               sp + (size_t)y * src->stride,
                                               dp + (size_t)y * dst->stride,
                                               src->stride,
                                               src->w,
                                               diameter,
                                               sw,
                                               dw_ctr,
                                               d2);
            }
            for (int32_t x = w - radius; x < w; ++x) {
                tbil_store(dst, x, y, tbil_eval_pixel(src, x, y, diameter, sw, dw_ctr, d2, rt, cw_w, pmax, NULL));
            }
        } else if (y_inner && (rt == TBIL_MEDIAN || rt == TBIL_CWMEDIAN)) {
            if (diameter == 3) {
                tbil_store(dst, 0, y, tbil_eval_pixel(src, 0, y, diameter, sw, dw_ctr, d2, rt, cw_w, pmax, hist));
                if (!src->highbd) {
                    const uint8_t* sp = (const uint8_t*)src->data;
                    uint8_t*       dp = (uint8_t*)dst->data;
                    svt_mcd_simd_tbil_med3_row_u8(sp + (size_t)(y - 1) * src->stride,
                                                  sp + (size_t)y * src->stride,
                                                  dp + (size_t)y * dst->stride,
                                                  src->stride,
                                                  src->w,
                                                  sw,
                                                  dw_ctr,
                                                  d2,
                                                  rt == TBIL_CWMEDIAN,
                                                  cw_w);
                } else {
                    const uint16_t* sp = (const uint16_t*)src->data;
                    uint16_t*       dp = (uint16_t*)dst->data;
                    svt_mcd_simd_tbil_med3_row_u16(sp + (size_t)(y - 1) * src->stride,
                                                   sp + (size_t)y * src->stride,
                                                   dp + (size_t)y * dst->stride,
                                                   src->stride,
                                                   src->w,
                                                   sw,
                                                   dw_ctr,
                                                   d2,
                                                   rt == TBIL_CWMEDIAN,
                                                   cw_w);
                }
                tbil_store(
                    dst, w - 1, y, tbil_eval_pixel(src, w - 1, y, diameter, sw, dw_ctr, d2, rt, cw_w, pmax, hist));
            } else {
                for (int32_t x = 0; x < radius; ++x) {
                    tbil_store(dst, x, y, tbil_eval_pixel(src, x, y, diameter, sw, dw_ctr, d2, rt, cw_w, pmax, hist));
                }
                if (!src->highbd) {
                    const uint8_t* sp = (const uint8_t*)src->data;
                    uint8_t*       dp = (uint8_t*)dst->data;
                    svt_mcd_simd_tbil_med_row_u8(sp + (size_t)(y - radius) * src->stride,
                                                 sp + (size_t)y * src->stride,
                                                 dp + (size_t)y * dst->stride,
                                                 src->stride,
                                                 src->w,
                                                 diameter,
                                                 sw,
                                                 dw_ctr,
                                                 d2,
                                                 rt == TBIL_CWMEDIAN,
                                                 cw_w,
                                                 hist);
                } else {
                    const uint16_t* sp = (const uint16_t*)src->data;
                    uint16_t*       dp = (uint16_t*)dst->data;
                    svt_mcd_simd_tbil_med_row_u16(sp + (size_t)(y - radius) * src->stride,
                                                  sp + (size_t)y * src->stride,
                                                  dp + (size_t)y * dst->stride,
                                                  src->stride,
                                                  src->w,
                                                  diameter,
                                                  sw,
                                                  dw_ctr,
                                                  d2,
                                                  rt == TBIL_CWMEDIAN,
                                                  cw_w,
                                                  pmax,
                                                  hist);
                }
                for (int32_t x = w - radius; x < w; ++x) {
                    tbil_store(dst, x, y, tbil_eval_pixel(src, x, y, diameter, sw, dw_ctr, d2, rt, cw_w, pmax, hist));
                }
            }
        } else {
            for (int32_t x = 0; x < w; ++x) {
                tbil_store(dst, x, y, tbil_eval_pixel(src, x, y, diameter, sw, dw_ctr, d2, rt, cw_w, pmax, hist));
            }
        }
    }

    free(hist_heap);
}

int svt_mcd_tbil_plane_with_ctx_pool(const McdTbilCtx* ctx, uint32_t plane_idx, const McdPlane* src, McdPlane* dst,
                                     McdPool* workers) {
    if (!ctx || plane_idx >= 3 || !src || !dst || !src->data || !dst->data || src->w != dst->w || src->h != dst->h ||
        src->highbd != dst->highbd || src->stride < src->w || dst->stride < dst->w || src->data == dst->data) {
        return MCD_ERR_PARAM;
    }
    const int32_t w        = (int32_t)src->w;
    const int32_t h        = (int32_t)src->h;
    const int32_t diameter = ctx->cfg.diameter[plane_idx];
    const int32_t radius   = diameter >> 1;

    if (w < diameter || h < diameter) {
        const size_t esz = src->highbd ? sizeof(uint16_t) : sizeof(uint8_t);
        for (int32_t y = 0; y < h; ++y) {
            memcpy((uint8_t*)dst->data + (size_t)y * dst->stride * esz,
                   (const uint8_t*)src->data + (size_t)y * src->stride * esz,
                   (size_t)w * esz);
        }
        return MCD_SUCCESS;
    }

    McdPlane        src_clamped = *src;
    uint16_t*       clamped_buf = NULL;
    const McdPlane* use_src     = src;
    if (src->highbd && ctx->pixel_max < 65535) {
        bool need_clamp = false;
        const uint16_t pmax_u16 = (uint16_t)ctx->pixel_max;
        const uint16_t* sp      = (const uint16_t*)src->data;
        for (int32_t y = 0; y < h && !need_clamp; ++y) {
            const uint16_t* row = sp + (size_t)y * src->stride;
            for (int32_t x = 0; x < w; ++x) {
                if (row[x] > pmax_u16) {
                    need_clamp = true;
                    break;
                }
            }
        }
        if (need_clamp) {
            clamped_buf = (uint16_t*)malloc((size_t)w * (size_t)h * sizeof(uint16_t));
            if (!clamped_buf) {
                return MCD_ERR_NOMEM;
            }
            for (int32_t y = 0; y < h; ++y) {
                const uint16_t* row = sp + (size_t)y * src->stride;
                uint16_t*       out = clamped_buf + (size_t)y * (size_t)w;
                for (int32_t x = 0; x < w; ++x) {
                    out[x] = row[x] > pmax_u16 ? pmax_u16 : row[x];
                }
            }
            src_clamped.data   = clamped_buf;
            src_clamped.stride = (uint32_t)w;
            use_src            = &src_clamped;
        }
    }

    const int32_t dw_half = ctx->pixel_max * (ctx->cfg.d2 ? 2 : 1);
    TbilStripeCtx sc;
    sc.src      = use_src;
    sc.dst      = dst;
    sc.w        = w;
    sc.h        = h;
    sc.diameter = diameter;
    sc.radius   = radius;
    sc.sw       = ctx->spatial_weights[plane_idx];
    sc.dw_ctr   = ctx->diff_weights[plane_idx] + dw_half;
    sc.cw_w     = ctx->cw_weight[plane_idx];
    sc.d2          = ctx->cfg.d2;
    sc.rt          = ctx->cfg.restype;
    sc.pmax        = ctx->pixel_max;
    sc.hist_buf    = NULL;
    sc.hist_slots  = 0u;
    sc.hist_stride = (ctx->pixel_max <= 1023) ? 1024u : 4096u;

    const uint32_t grain = (diameter >= 7 || sc.rt == TBIL_MLR) ? 8u : 16u;
    if ((sc.rt == TBIL_MEDIAN || sc.rt == TBIL_CWMEDIAN) && diameter > 3 && sc.pmax <= 4095) {
        const uint32_t n_thr = (workers && (uint32_t)h > grain) ? svt_mcd_pool_num_threads(workers) : 0u;
        sc.hist_slots        = n_thr + 1u;
        sc.hist_buf          = (double*)malloc((size_t)sc.hist_slots * sc.hist_stride * sizeof(double));
    }
    svt_mcd_pool_parallel_for(workers, (uint32_t)h, grain, tbil_row_stripe_worker, &sc);
    free(sc.hist_buf);
    free(clamped_buf);
    return MCD_SUCCESS;
}

int svt_mcd_tbil_plane_with_ctx(const McdTbilCtx* ctx, uint32_t plane_idx, const McdPlane* src, McdPlane* dst) {
    return svt_mcd_tbil_plane_with_ctx_pool(ctx, plane_idx, src, dst, NULL);
}
