/*
 * Copyright (c) 2022-2025, AmusementClub (vs-dfttest2)
 * Copyright (c) 2026, Simulp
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
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "mc_denoise.h"
#include "mc_denoise_internal.h"
#include "mc_denoise_simd.h"
#include "common_dsp_rtcd.h"
#include "mc_denoise_dfttest_ctx.h"
#include "svt_threads.h"

#define MCD_DFT_EPS 1e-15f

struct McdDftScratchPool {
    EbHandle       mutex;
    McdDftScratch* head;
};

static void mcd_dft_scratch_free(McdDftScratch* s) {
    if (!s) {
        return;
    }
    free(s->xmap);
    free(s->ymap);
    free(s->pad);
    free(s->acc);
    free(s->fft);
    free(s);
}

static McdDftScratch* mcd_dft_scratch_acquire_ring_ex(const struct McdDftCtx* ctx, uint32_t xmap_n, uint32_t ymap_n,
                                                      size_t pad_floats, size_t acc_floats, size_t fft_floats,
                                                      bool zero_acc) {
    McdDftScratch* s = NULL;
    if (ctx && ctx->scratch_pool) {
        svt_block_on_mutex(ctx->scratch_pool->mutex);
        s = ctx->scratch_pool->head;
        if (s) {
            ctx->scratch_pool->head = s->next;
            s->next                 = NULL;
        }
        svt_release_mutex(ctx->scratch_pool->mutex);
    }
    if (!s) {
        s = (McdDftScratch*)calloc(1, sizeof(*s));
        if (!s) {
            return NULL;
        }
    }
    if (s->xmap_cap < xmap_n) {
        int32_t* p = (int32_t*)realloc(s->xmap, sizeof(*p) * xmap_n);
        if (!p) {
            goto fail;
        }
        s->xmap     = p;
        s->xmap_cap = xmap_n;
    }
    if (s->ymap_cap < ymap_n) {
        int32_t* p = (int32_t*)realloc(s->ymap, sizeof(*p) * ymap_n);
        if (!p) {
            goto fail;
        }
        s->ymap     = p;
        s->ymap_cap = ymap_n;
    }
    if (s->pad_cap < pad_floats) {
        float* p = (float*)realloc(s->pad, sizeof(*p) * pad_floats);
        if (!p) {
            goto fail;
        }
        s->pad     = p;
        s->pad_cap = pad_floats;
    }
    if (s->acc_cap < acc_floats) {
        float* p = (float*)realloc(s->acc, sizeof(*p) * acc_floats);
        if (!p) {
            goto fail;
        }
        s->acc     = p;
        s->acc_cap = acc_floats;
    }
    if (s->fft_cap < fft_floats) {
        float* p = (float*)realloc(s->fft, sizeof(*p) * fft_floats);
        if (!p) {
            goto fail;
        }
        s->fft     = p;
        s->fft_cap = fft_floats;
    }
    if (zero_acc && acc_floats > 0u) {
        memset(s->acc, 0, sizeof(float) * acc_floats);
    }
    return s;

fail:
    svt_mcd_dft_scratch_release(ctx, s);
    return NULL;
}

McdDftScratch* svt_mcd_dft_scratch_acquire_ring(const struct McdDftCtx* ctx, uint32_t xmap_n, uint32_t ymap_n,
                                                size_t pad_floats, size_t acc_floats, size_t fft_floats) {
    return mcd_dft_scratch_acquire_ring_ex(ctx, xmap_n, ymap_n, pad_floats, acc_floats, fft_floats, false);
}

McdDftScratch* svt_mcd_dft_scratch_acquire(const struct McdDftCtx* ctx, uint32_t pdw, uint32_t ph, uint32_t w,
                                           uint32_t h, size_t fft_floats) {
    return mcd_dft_scratch_acquire_ring_ex(ctx, pdw, ph, (size_t)pdw * ph, (size_t)w * h, fft_floats, true);
}

void svt_mcd_dft_scratch_release(const struct McdDftCtx* ctx, McdDftScratch* s) {
    if (!s) {
        return;
    }
    if (ctx && ctx->scratch_pool) {
        svt_block_on_mutex(ctx->scratch_pool->mutex);
        s->next                 = ctx->scratch_pool->head;
        ctx->scratch_pool->head = s;
        svt_release_mutex(ctx->scratch_pool->mutex);
        return;
    }
    mcd_dft_scratch_free(s);
}

static double dft_bessel_i0(double p) {
    p *= 0.5;
    double n = 1.0, t = 1.0, d = 1.0;
    int    k = 1;
    for (;;) {
        n *= p;
        d *= (double)k;
        const double v = n / d;
        t += v * v;
        ++k;
        if (k >= 15 || v <= 1e-8) {
            break;
        }
    }
    return t;
}

static double dft_window_value(double loc, int32_t size, int32_t mode, double beta) {
    const double temp = MCD_PI * loc / (double)size;
    switch (mode) {
    case 0: /* Hanning */
        return 0.5 * (1.0 - cos(2.0 * temp));
    case 1: /* Hamming */
        return 0.53836 - 0.46164 * cos(2.0 * temp);
    case 2: /* Blackman */
        return 0.42 - 0.5 * cos(2.0 * temp) + 0.08 * cos(4.0 * temp);
    case 3: /* 4-term Blackman-Harris */
        return 0.35875 - 0.48829 * cos(2.0 * temp) + 0.14128 * cos(4.0 * temp) - 0.01168 * cos(6.0 * temp);
    case 4: { /* Kaiser-Bessel */
        const double v = 2.0 * loc / (double)size - 1.0;
        const double r = 1.0 - v * v;
        return dft_bessel_i0(MCD_PI * beta * sqrt(r > 0.0 ? r : 0.0)) / dft_bessel_i0(MCD_PI * beta);
    }
    case 5: /* 7-term Blackman-Harris */
        return 0.27105140069342415 - 0.433297939234486060 * cos(2.0 * temp) + 0.218122999543110620 * cos(4.0 * temp) -
            0.065925446388030898 * cos(6.0 * temp) + 0.010811742098372268 * cos(8.0 * temp) -
            7.7658482522509342e-4 * cos(10.0 * temp) + 1.3887217350903198e-5 * cos(12.0 * temp);
    case 6: /* Flat-top */
        return 0.2810639 - 0.5208972 * cos(2.0 * temp) + 0.1980399 * cos(4.0 * temp);
    case 7: /* Rectangular */
        return 1.0;
    case 8: /* Bartlett */
        return 1.0 - 2.0 * fabs(loc - (double)size * 0.5) / (double)size;
    case 9: /* Bartlett-Hann */
        return 0.62 - 0.48 * fabs(loc / (double)size - 0.5) - 0.38 * cos(2.0 * temp);
    case 10: /* Nuttall */
        return 0.355768 - 0.487396 * cos(2.0 * temp) + 0.144232 * cos(4.0 * temp) - 0.012604 * cos(6.0 * temp);
    case 11: /* Blackman-Nuttall */
        return 0.3635819 - 0.4891775 * cos(2.0 * temp) + 0.1365995 * cos(4.0 * temp) - 0.0106411 * cos(6.0 * temp);
    default:
        return 0.5 * (1.0 - cos(2.0 * temp));
    }
}

static double dft_freq_location(int32_t pos, int32_t length) {
    if (length <= 1) {
        return 0.0;
    }
    const int32_t half = length / 2;
    if (pos > half) {
        return (double)(length - pos) / (double)half;
    }
    return (double)pos / (double)half;
}

static double dft_interp_sloc(double f, const float* freqs, const float* vals, uint32_t count) {
    if (count == 0) {
        return 0.0;
    }
    if (f <= (double)freqs[0]) {
        return (double)vals[0];
    }
    for (uint32_t i = 1; i < count; ++i) {
        if (f <= (double)freqs[i]) {
            const double span = (double)freqs[i] - (double)freqs[i - 1];
            const double t    = (span > 1e-12) ? ((f - (double)freqs[i - 1]) / span) : 0.0;
            return (double)vals[i - 1] + t * ((double)vals[i] - (double)vals[i - 1]);
        }
    }
    return (double)vals[count - 1];
}

// vs-dfttest2 to_func norm=sqrt: interp sqrt(sigma) per axis so sx*sy stays native sigma scale
static double dft_interp_sloc_sqrt(double f, const float* freqs, const float* vals, uint32_t count) {
    if (count == 0) {
        return 0.0;
    }
    const double v0 = vals[0] > 0.0f ? sqrt((double)vals[0]) : 0.0;
    if (f <= (double)freqs[0]) {
        return v0;
    }
    for (uint32_t i = 1; i < count; ++i) {
        if (f <= (double)freqs[i]) {
            const double a    = vals[i - 1] > 0.0f ? sqrt((double)vals[i - 1]) : 0.0;
            const double b    = vals[i] > 0.0f ? sqrt((double)vals[i]) : 0.0;
            const double span = (double)freqs[i] - (double)freqs[i - 1];
            const double t    = (span > 1e-12) ? ((f - (double)freqs[i - 1]) / span) : 0.0;
            return a + t * (b - a);
        }
    }
    return vals[count - 1] > 0.0f ? sqrt((double)vals[count - 1]) : 0.0;
}

static void mcd_fft16(const McdDftCtx* c, float* re, float* im, int inverse) {
    for (uint32_t i = 0; i < MCD_DFT_N; i++) {
        const uint32_t j = c->brev[i];
        if (j > i) {
            float t = re[i];
            re[i]   = re[j];
            re[j]   = t;
            t       = im[i];
            im[i]   = im[j];
            im[j]   = t;
        }
    }
    for (uint32_t len = 2; len <= MCD_DFT_N; len <<= 1) {
        const uint32_t half  = len >> 1;
        const uint32_t tstep = MCD_DFT_N / len;
        for (uint32_t ib = 0; ib < MCD_DFT_N; ib += len) {
            for (uint32_t j = 0; j < half; j++) {
                const float wr    = c->twr[j * tstep];
                const float wi    = inverse ? -c->twi[j * tstep] : c->twi[j * tstep];
                const float ar    = re[ib + j];
                const float ai    = im[ib + j];
                const float br    = re[ib + j + half];
                const float bi    = im[ib + j + half];
                const float tr    = br * wr - bi * wi;
                const float ti    = br * wi + bi * wr;
                re[ib + j]        = ar + tr;
                im[ib + j]        = ai + ti;
                re[ib + j + half] = ar - tr;
                im[ib + j + half] = ai - ti;
            }
        }
    }
}

static void mcd_fft2d_16(const McdDftCtx* c, float* re, float* im, int inverse) {
    for (uint32_t y = 0; y < MCD_DFT_N; y++) {
        mcd_fft16(c, re + y * MCD_DFT_N, im + y * MCD_DFT_N, inverse);
    }
    for (uint32_t x = 0; x < MCD_DFT_N; x++) {
        float cr[MCD_DFT_N], ci[MCD_DFT_N];
        for (uint32_t y = 0; y < MCD_DFT_N; y++) {
            cr[y] = re[y * MCD_DFT_N + x];
            ci[y] = im[y * MCD_DFT_N + x];
        }
        mcd_fft16(c, cr, ci, inverse);
        for (uint32_t y = 0; y < MCD_DFT_N; y++) {
            re[y * MCD_DFT_N + x] = cr[y];
            im[y * MCD_DFT_N + x] = ci[y];
        }
    }
}

static void mcd_dft1d_gen(const McdDftCtx* c, float* re, float* im, int32_t n, int inverse) {
    if (c->gen_pow2) {
        const uint8_t* brev = c->gen_brev;
        for (int32_t i = 0; i < n; ++i) {
            const int32_t r = (int32_t)brev[i];
            if (r > i) {
                float t = re[i];
                re[i]   = re[r];
                re[r]   = t;
                t       = im[i];
                im[i]   = im[r];
                im[r]   = t;
            }
        }
        for (int32_t len = 2; len <= n; len <<= 1) {
            const int32_t half = len >> 1;
            const float*  twr  = c->gen_twr + half;
            const float*  twi  = c->gen_twi + half;
            for (int32_t ib = 0; ib < n; ib += len) {
                for (int32_t j = 0; j < half; ++j) {
                    const float wr    = twr[j];
                    const float wi    = inverse ? -twi[j] : twi[j];
                    const float ar    = re[ib + j];
                    const float ai    = im[ib + j];
                    const float br    = re[ib + j + half];
                    const float bi    = im[ib + j + half];
                    const float tr    = br * wr - bi * wi;
                    const float ti    = br * wi + bi * wr;
                    re[ib + j]        = ar + tr;
                    im[ib + j]        = ai + ti;
                    re[ib + j + half] = ar - tr;
                    im[ib + j + half] = ai - ti;
                }
            }
        }
        return;
    }

    float or_buf[64], oi_buf[64];
    for (int32_t k = 0; k < n; ++k) {
        const float* twr = c->gen_twr + (size_t)k * (size_t)n;
        const float* twi = c->gen_twi + (size_t)k * (size_t)n;
        float        sr = 0.0f, si = 0.0f;
        for (int32_t m = 0; m < n; ++m) {
            const float cval = twr[m];
            const float sval = inverse ? -twi[m] : twi[m];
            sr += re[m] * cval - im[m] * sval;
            si += re[m] * sval + im[m] * cval;
        }
        or_buf[k] = sr;
        oi_buf[k] = si;
    }
    memcpy(re, or_buf, (size_t)n * sizeof(float));
    memcpy(im, oi_buf, (size_t)n * sizeof(float));
}

static void mcd_dft2d_gen(const McdDftCtx* c, float* re, float* im, int32_t n, int inverse) {
    for (int32_t y = 0; y < n; ++y) {
        mcd_dft1d_gen(c, re + y * n, im + y * n, n, inverse);
    }
    for (int32_t x = 0; x < n; ++x) {
        float cr[64], ci[64];
        for (int32_t y = 0; y < n; ++y) {
            cr[y] = re[y * n + x];
            ci[y] = im[y * n + x];
        }
        mcd_dft1d_gen(c, cr, ci, n, inverse);
        for (int32_t y = 0; y < n; ++y) {
            re[y * n + x] = cr[y];
            im[y * n + x] = ci[y];
        }
    }
}

int svt_mcd_dfttest_ctx_create_cfg(const McdDftCfg* cfg, McdDftCtx** out) {
    if (!cfg || !out || cfg->sbsize < 2 || cfg->sbsize > 64 || cfg->sosize < 0 || cfg->sosize >= cfg->sbsize) {
        return MCD_ERR_PARAM;
    }
    if (cfg->sosize > cfg->sbsize / 2 && (cfg->sbsize % (cfg->sbsize - cfg->sosize)) != 0) {
        return MCD_ERR_PARAM;
    }
    *out         = NULL;
    McdDftCtx* c = (McdDftCtx*)calloc(1, sizeof(*c));
    if (!c) {
        return MCD_ERR_NOMEM;
    }

    c->cfg    = *cfg;
    c->sbsize = cfg->sbsize;
    c->step   = cfg->sbsize - cfg->sosize;
    c->zmean  = cfg->zmean;

    if (cfg->ftype == 0) {
        if (fabsf(cfg->f0beta - 1.0f) < 0.00005f) {
            c->filter_type = 0;
        } else if (fabsf(cfg->f0beta - 0.5f) < 0.0005f) {
            c->filter_type = 6;
        } else {
            c->filter_type = 5;
        }
    } else {
        c->filter_type = cfg->ftype;
    }

    for (uint32_t k = 0; k < MCD_DFT_N / 2; ++k) {
        const double ang = -2.0 * MCD_PI * (double)k / (double)MCD_DFT_N;
        c->twr[k]        = (float)cos(ang);
        c->twi[k]        = (float)sin(ang);
    }
    for (uint32_t i = 0; i < MCD_DFT_N; ++i) {
        uint32_t r = 0;
        for (uint32_t b = 0; b < 4; ++b) {
            r = (r << 1) | ((i >> b) & 1u);
        }
        c->brev[i] = (uint8_t)r;
    }

    const int32_t n  = c->sbsize;
    const int32_t n2 = n * n;

    float* win_ptr   = c->win;
    float* wfre_ptr  = c->wfre;
    float* wfim_ptr  = c->wfim;
    float* sigma_ptr = c->sigma2;
    if (n != MCD_DFT_N) {
        c->win_dyn   = (float*)calloc((size_t)n2, sizeof(float));
        c->wfre_dyn  = (float*)calloc((size_t)n2, sizeof(float));
        c->wfim_dyn  = (float*)calloc((size_t)n2, sizeof(float));
        c->sigma_dyn = (float*)calloc((size_t)n2, sizeof(float));
        if (!c->win_dyn || !c->wfre_dyn || !c->wfim_dyn || !c->sigma_dyn) {
            svt_mcd_dfttest_ctx_destroy(&c);
            return MCD_ERR_NOMEM;
        }
        win_ptr   = c->win_dyn;
        wfre_ptr  = c->wfre_dyn;
        wfim_ptr  = c->wfim_dyn;
        sigma_ptr = c->sigma_dyn;

        if ((n & (n - 1)) == 0) {
            c->gen_pow2 = true;
            c->gen_brev = (uint8_t*)malloc((size_t)n);
            c->gen_twr  = (float*)calloc((size_t)n, sizeof(float));
            c->gen_twi  = (float*)calloc((size_t)n, sizeof(float));
            if (!c->gen_brev || !c->gen_twr || !c->gen_twi) {
                svt_mcd_dfttest_ctx_destroy(&c);
                return MCD_ERR_NOMEM;
            }
            int32_t bits = 0;
            while ((1 << bits) < n) {
                ++bits;
            }
            for (int32_t i = 0; i < n; ++i) {
                int32_t r = 0;
                for (int32_t b = 0; b < bits; ++b) {
                    r = (r << 1) | ((i >> b) & 1);
                }
                c->gen_brev[i] = (uint8_t)r;
            }
            for (int32_t len = 2; len <= n; len <<= 1) {
                const int32_t half = len >> 1;
                const double  ang0 = -2.0 * MCD_PI / (double)len;
                for (int32_t j = 0; j < half; ++j) {
                    c->gen_twr[half + j] = (float)cos(ang0 * (double)j);
                    c->gen_twi[half + j] = (float)sin(ang0 * (double)j);
                }
            }
        } else {
            c->gen_pow2 = false;
            c->gen_twr  = (float*)malloc((size_t)n2 * sizeof(float));
            c->gen_twi  = (float*)malloc((size_t)n2 * sizeof(float));
            if (!c->gen_twr || !c->gen_twi) {
                svt_mcd_dfttest_ctx_destroy(&c);
                return MCD_ERR_NOMEM;
            }
            for (int32_t k = 0; k < n; ++k) {
                for (int32_t m = 0; m < n; ++m) {
                    const double a        = -2.0 * MCD_PI * (double)(k * m) / (double)n;
                    c->gen_twr[k * n + m] = (float)cos(a);
                    c->gen_twi[k * n + m] = (float)sin(a);
                }
            }
        }
    }

    double w1[64], nw[64];
    for (int32_t i = 0; i < n; ++i) {
        w1[i] = dft_window_value((double)i + 0.5, n, cfg->swin, (double)cfg->sbeta);
    }
    for (int32_t q = 0; q < n; ++q) {
        double sum = 0.0;
        for (int32_t h = q; h >= 0; h -= c->step) {
            sum += w1[h] * w1[h];
        }
        for (int32_t h = q + c->step; h < n; h += c->step) {
            sum += w1[h] * w1[h];
        }
        nw[q] = (sum > 0.0) ? (w1[q] / sqrt(sum)) : 0.0;
    }

    double wscale = 0.0;
    for (int32_t y = 0; y < n; ++y) {
        for (int32_t x = 0; x < n; ++x) {
            const float wval   = (float)(nw[y] * nw[x] / (double)n);
            win_ptr[y * n + x] = wval;
            wscale += (double)wval * (double)wval;
        }
    }
    c->wscale = (float)wscale;

    memcpy(wfre_ptr, win_ptr, (size_t)n2 * sizeof(float));
    memset(wfim_ptr, 0, (size_t)n2 * sizeof(float));
    if (n == MCD_DFT_N) {
        mcd_fft2d_16(c, wfre_ptr, wfim_ptr, 0);
    } else {
        mcd_dft2d_gen(c, wfre_ptr, wfim_ptr, n, 0);
    }

    const double mult_wscale = (cfg->ftype < 2) ? wscale : 1.0;
    bool         all_zero    = true;
    for (int32_t ky = 0; ky < n; ++ky) {
        const double ly = dft_freq_location(ky, n);
        for (int32_t kx = 0; kx < n; ++kx) {
            const double lx = dft_freq_location(kx, n);
            double       sv = 0.0;
            if (cfg->legacy_sigma_pct > 0) {
                static const float lfreq[3] = {0.0f, 0.2f, 1.0f};
                static const float lval[3]  = {4.0f, 9.0f, 15.0f};
                const double       fr       = sqrt(0.5 * (lx * lx + ly * ly));
                sv = dft_interp_sloc(fr, lfreq, lval, 3) * ((double)cfg->legacy_sigma_pct / 100.0);
            } else if (cfg->sloc_count >= 2) {
                const double sx = dft_interp_sloc_sqrt(lx, cfg->sloc_freq, cfg->sloc_val, cfg->sloc_count);
                const double sy = dft_interp_sloc_sqrt(ly, cfg->sloc_freq, cfg->sloc_val, cfg->sloc_count);
                sv              = sx * sy;
            } else {
                sv = (double)cfg->sigma;
            }
            const float fval       = (float)(sv * mult_wscale);
            sigma_ptr[ky * n + kx] = fval;
            if (fval != 0.0f) {
                all_zero = false;
            }
        }
    }

    c->sigma2_s  = (float)((double)cfg->sigma2 * mult_wscale);
    c->pmin_s    = (c->filter_type == 5) ? cfg->f0beta : (float)((double)cfg->pmin * wscale);
    c->pmax_s    = (float)((double)cfg->pmax * wscale);
    c->bypass    = (cfg->ftype < 2 && all_zero);
    c->sigma_pct = c->bypass ? 0u : (cfg->legacy_sigma_pct ? cfg->legacy_sigma_pct : 1u);

    if (n == MCD_DFT_N) {
        for (int32_t kx = 0; kx < MCD_DFT_HALF; ++kx) {
            for (int32_t ky = 0; ky < MCD_DFT_N; ++ky) {
                c->r2c_wfre[kx * MCD_DFT_N + ky]  = c->wfre[ky * MCD_DFT_N + kx];
                c->r2c_wfim[kx * MCD_DFT_N + ky]  = c->wfim[ky * MCD_DFT_N + kx];
                c->r2c_sigma[kx * MCD_DFT_N + ky] = c->sigma2[ky * MCD_DFT_N + kx];
            }
        }
    }

    c->scratch_pool = (struct McdDftScratchPool*)calloc(1, sizeof(*c->scratch_pool));
    if (!c->scratch_pool || !(c->scratch_pool->mutex = svt_create_mutex())) {
        svt_mcd_dfttest_ctx_destroy(&c);
        return MCD_ERR_NOMEM;
    }

    *out = c;
    return MCD_SUCCESS;
}

int svt_mcd_dfttest_ctx_create(uint32_t sigma_pct, McdDftCtx** out) {
    McdDftCfg cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.ftype            = 0;
    cfg.sigma            = 0.0f;
    cfg.sigma2           = 0.0f;
    cfg.pmin             = 0.0f;
    cfg.pmax             = 500.0f;
    cfg.sbsize           = MCD_DFT_N;
    cfg.sosize           = MCD_DFT_N - MCD_DFT_STEP;
    cfg.swin             = 0;
    cfg.sbeta            = 2.5f;
    cfg.zmean            = true;
    cfg.f0beta           = 1.0f;
    cfg.plane_mask       = 0x7;
    cfg.mask             = true;
    cfg.legacy_sigma_pct = sigma_pct;
    return svt_mcd_dfttest_ctx_create_cfg(&cfg, out);
}

void svt_mcd_dfttest_ctx_destroy(McdDftCtx** ctx) {
    if (!ctx || !*ctx) {
        return;
    }
    if ((*ctx)->scratch_pool) {
        McdDftScratch* cur = (*ctx)->scratch_pool->head;
        while (cur) {
            McdDftScratch* next = cur->next;
            mcd_dft_scratch_free(cur);
            cur = next;
        }
        if ((*ctx)->scratch_pool->mutex) {
            svt_destroy_mutex((*ctx)->scratch_pool->mutex);
        }
        free((*ctx)->scratch_pool);
    }
    free((*ctx)->win_dyn);
    free((*ctx)->wfre_dyn);
    free((*ctx)->wfim_dyn);
    free((*ctx)->sigma_dyn);
    free((*ctx)->gen_twr);
    free((*ctx)->gen_twi);
    free((*ctx)->gen_brev);
    free(*ctx);
    *ctx = NULL;
}

static inline float dft_shrink_mult(float psd, float sig, const McdDftCtx* ctx) {
    switch (ctx->filter_type) {
    case 0: {
        const float num = psd - sig;
        return (num > 0.0f) ? (num / (psd + MCD_DFT_EPS)) : 0.0f;
    }
    case 1:
        return (psd < sig) ? 0.0f : 1.0f;
    case 2:
        return sig;
    case 3:
        return (psd >= ctx->pmin_s && psd <= ctx->pmax_s) ? sig : ctx->sigma2_s;
    case 4: {
        const float denom = (psd + ctx->pmin_s) * (psd + ctx->pmax_s) + MCD_DFT_EPS;
        const float ratio = psd * (ctx->pmax_s / denom);
        return sig * sqrtf(ratio > 0.0f ? ratio : 0.0f);
    }
    case 5: {
        const float num = psd - sig;
        if (num <= 0.0f) {
            return 0.0f;
        }
        return powf(num / (psd + MCD_DFT_EPS), ctx->pmin_s);
    }
    case 6: {
        const float num = psd - sig;
        return (num > 0.0f) ? sqrtf(num / (psd + MCD_DFT_EPS)) : 0.0f;
    }
    default:
        return 1.0f;
    }
}

#define MCD_SC_ADD(a, b) ((a) + (b))
#define MCD_SC_SUB(a, b) ((a) - (b))
#define MCD_SC_MUL(a, b) ((a) * (b))
#define MCD_SC_SET1(x) (x)
#define MCD_SC_ZERO() (0.0f)
MCD_DEFINE_FFT16_KERNELS(mcd_sc, float, MCD_SC_ADD, MCD_SC_SUB, MCD_SC_MUL, MCD_SC_SET1, MCD_SC_ZERO)
#undef MCD_SC_ADD
#undef MCD_SC_SUB
#undef MCD_SC_MUL
#undef MCD_SC_SET1
#undef MCD_SC_ZERO

static inline void mcd_dft_filter_bin_c(float* r, float* im, float gf, int32_t idx, const McdDftCtx* ctx) {
    const float wr   = (ctx->zmean && ctx->wfre[0] != 0.0f) ? (gf * ctx->r2c_wfre[idx]) : 0.0f;
    const float wi   = (ctx->zmean && ctx->wfre[0] != 0.0f) ? (gf * ctx->r2c_wfim[idx]) : 0.0f;
    const float rval = *r - wr;
    const float ival = *im - wi;
    float       mult;
    if (ctx->filter_type == 2) {
        mult = ctx->r2c_sigma[idx];
    } else {
        const float psd = rval * rval + ival * ival;
        mult            = dft_shrink_mult(psd, ctx->r2c_sigma[idx], ctx);
    }
    *r = rval * mult + wr;
    *im = ival * mult + wi;
}

static void mcd_dft_block16_r2c_c(const McdDftCtx* ctx, const float* pad_ring, uint32_t pad_pitch, uint32_t bx,
                                  uint32_t by, bool ring_wrap, float* acc_ring, uint32_t acc_pitch, int32_t off_x,
                                  int32_t off_y, uint32_t w, uint32_t y_start, uint32_t y_end, bool pad_coords) {
    float col_re[MCD_DFT_HALF][MCD_DFT_N];
    float col_im[MCD_DFT_HALF][MCD_DFT_N];
    float dc = 0.0f;

    for (uint32_t y = 0; y < MCD_DFT_N; ++y) {
        const uint32_t ry   = ring_wrap ? ((by + y) & 15u) : (by + y);
        const float*   prow = pad_ring + (size_t)ry * pad_pitch + bx;
        const float*   wrow = ctx->win + y * MCD_DFT_N;
        float          in[MCD_DFT_N], r[MCD_DFT_HALF], im[MCD_DFT_HALF];
        for (uint32_t x = 0; x < MCD_DFT_N; ++x) {
            in[x] = prow[x] * wrow[x];
        }
        mcd_sc_rdft16(in, r, im);
        dc += r[0];
        for (uint32_t kx = 0; kx < MCD_DFT_HALF; ++kx) {
            col_re[kx][y] = r[kx];
            col_im[kx][y] = im[kx];
        }
    }

    const float gf = (ctx->zmean && ctx->wfre[0] != 0.0f) ? (dc / ctx->wfre[0]) : 0.0f;

    for (uint32_t kx = 0; kx < MCD_DFT_HALF; ++kx) {
        float*   r   = col_re[kx];
        float*   im  = col_im[kx];
        const int32_t base = (int32_t)(kx * MCD_DFT_N);
        if (kx == 0u || kx == 8u) {
            float a[MCD_DFT_HALF], b[MCD_DFT_HALF];
            mcd_sc_rdft16(r, a, b);
            if (!ctx->bypass) {
                for (uint32_t ky = 0; ky < MCD_DFT_HALF; ++ky) {
                    mcd_dft_filter_bin_c(&a[ky], &b[ky], gf, base + (int32_t)ky, ctx);
                }
            }
            mcd_sc_irdft16(a, b, r);
            for (uint32_t y = 0; y < MCD_DFT_N; ++y) {
                im[y] = 0.0f;
            }
        } else {
            mcd_sc_dft16_c(r, im, 0);
            if (!ctx->bypass) {
                for (uint32_t ky = 0; ky < MCD_DFT_N; ++ky) {
                    mcd_dft_filter_bin_c(&r[ky], &im[ky], gf, base + (int32_t)ky, ctx);
                }
            }
            mcd_sc_dft16_c(r, im, 1);
        }
    }

    for (uint32_t y = 0; y < MCD_DFT_N; ++y) {
        const int32_t oy = (int32_t)(by + y) - off_y;
        if (!pad_coords && (oy < (int32_t)y_start || oy >= (int32_t)y_end)) {
            continue;
        }
        float rr[MCD_DFT_HALF], ii[MCD_DFT_HALF], out[MCD_DFT_N];
        for (uint32_t kx = 0; kx < MCD_DFT_HALF; ++kx) {
            rr[kx] = col_re[kx][y];
            ii[kx] = col_im[kx][y];
        }
        mcd_sc_irdft16(rr, ii, out);
        const float* wrow = ctx->win + y * MCD_DFT_N;
        if (pad_coords) {
            float* ar = acc_ring + (size_t)((by + y) & 15u) * acc_pitch + bx;
            for (uint32_t x = 0; x < MCD_DFT_N; ++x) {
                ar[x] += out[x] * wrow[x];
            }
        } else {
            float* ar = acc_ring + (size_t)oy * w;
            for (uint32_t x = 0; x < MCD_DFT_N; ++x) {
                const int32_t ox = (int32_t)bx + (int32_t)x - off_x;
                if (ox >= 0 && ox < (int32_t)w) {
                    ar[ox] += out[x] * wrow[x];
                }
            }
        }
    }
}

void svt_mcd_simd_dfttest_band_c(const struct McdDftCtx* ctx, const float* pad, uint32_t pdw, uint32_t pw, uint32_t ph,
                                 int32_t off_x, int32_t off_y, uint32_t w, uint32_t y_start, uint32_t y_end, float* acc,
                                 float* fft_buf) {
    const int32_t  n      = ctx->sbsize;
    const int32_t  step   = ctx->step;
    const int32_t  min_by = (int32_t)y_start + off_y - (n - 1);
    const uint32_t by_lo  = (min_by <= 0) ? 0u : (uint32_t)(((min_by + step - 1) / step) * step);
    const int32_t  max_by = (int32_t)y_end + off_y;

    if (n == MCD_DFT_N) {
        for (uint32_t by = by_lo; (int32_t)by < max_by && by + MCD_DFT_N <= ph; by += (uint32_t)step) {
            for (uint32_t bx = 0; bx + MCD_DFT_N <= pw; bx += (uint32_t)step) {
                mcd_dft_block16_r2c_c(ctx, pad, pdw, bx, by, false, acc, w, off_x, off_y, w, y_start, y_end, false);
            }
        }
        return;
    }

    const int32_t n2        = n * n;
    const float*  win_ptr   = ctx->win_dyn;
    const float*  wfre_ptr  = ctx->wfre_dyn;
    const float*  wfim_ptr  = ctx->wfim_dyn;
    const float*  sigma_ptr = ctx->sigma_dyn;
    float*        re        = fft_buf;
    float*        im        = fft_buf + n2;

    for (uint32_t by = by_lo; (int32_t)by < max_by && by + (uint32_t)n <= ph; by += (uint32_t)step) {
        for (uint32_t bx = 0; bx + (uint32_t)n <= pw; bx += (uint32_t)step) {
            for (int32_t y = 0; y < n; ++y) {
                const float* prow = pad + (size_t)(by + (uint32_t)y) * pdw + bx;
                for (int32_t x = 0; x < n; ++x) {
                    re[y * n + x] = prow[x] * win_ptr[y * n + x];
                    im[y * n + x] = 0.0f;
                }
            }

            mcd_dft2d_gen(ctx, re, im, n, 0);

            if (!ctx->bypass) {
                const float gf = (ctx->zmean && wfre_ptr[0] != 0.0f) ? (re[0] / wfre_ptr[0]) : 0.0f;
                for (int32_t k = 0; k < n2; ++k) {
                    const float wr   = ctx->zmean ? (gf * wfre_ptr[k]) : 0.0f;
                    const float wi   = ctx->zmean ? (gf * wfim_ptr[k]) : 0.0f;
                    const float rval = re[k] - wr;
                    const float ival = im[k] - wi;
                    float       mult;
                    if (ctx->filter_type == 2) {
                        mult = sigma_ptr[k];
                    } else {
                        const float psd = rval * rval + ival * ival;
                        mult            = dft_shrink_mult(psd, sigma_ptr[k], ctx);
                    }
                    re[k] = rval * mult + wr;
                    im[k] = ival * mult + wi;
                }
            }

            mcd_dft2d_gen(ctx, re, im, n, 1);

            for (int32_t y = 0; y < n; ++y) {
                const int32_t oy = (int32_t)by + y - off_y;
                if (oy < (int32_t)y_start || oy >= (int32_t)y_end) {
                    continue;
                }
                float* ar = acc + (size_t)oy * w;
                for (int32_t x = 0; x < n; ++x) {
                    const int32_t ox = (int32_t)bx + x - off_x;
                    if (ox >= 0 && ox < (int32_t)w) {
                        ar[ox] += re[y * n + x] * win_ptr[y * n + x];
                    }
                }
            }
        }
    }
}

static void mcd_dft_fill_pad_row_c(const McdPlane* src, const int32_t* xmap, uint32_t sy, uint32_t pdw, uint32_t ox,
                                   uint32_t w, float iscale, float* prow) {
    const size_t   srow  = (size_t)sy * src->stride;
    const uint32_t x_end = ox + w;
    if (src->highbd) {
        const uint16_t* s = (const uint16_t*)src->data + srow;
        for (uint32_t x = 0; x < ox; ++x) {
            prow[x] = (float)s[(uint32_t)xmap[x]] * iscale;
        }
        for (uint32_t x = 0; x < w; ++x) {
            prow[ox + x] = (float)s[x] * iscale;
        }
        for (uint32_t x = x_end; x < pdw; ++x) {
            prow[x] = (float)s[(uint32_t)xmap[x]] * iscale;
        }
    } else {
        const uint8_t* s = (const uint8_t*)src->data + srow;
        for (uint32_t x = 0; x < ox; ++x) {
            prow[x] = (float)s[(uint32_t)xmap[x]] * iscale;
        }
        for (uint32_t x = 0; x < w; ++x) {
            prow[ox + x] = (float)s[x] * iscale;
        }
        for (uint32_t x = x_end; x < pdw; ++x) {
            prow[x] = (float)s[(uint32_t)xmap[x]] * iscale;
        }
    }
}

static void mcd_dft_flush_row_c(const McdPlane* src, McdPlane* dst, const float* arow, uint32_t oy, uint32_t w,
                                float oscale, uint32_t pmax, uint32_t bitdepth, const uint16_t* mask_lut) {
    const uint32_t half = pmax >> 1;
    if (dst->highbd) {
        uint16_t* dr = (uint16_t*)dst->data + (size_t)oy * dst->stride;
        if (mask_lut) {
            const uint16_t* sr = (const uint16_t*)src->data + (size_t)oy * src->stride;
            for (uint32_t x = 0; x < w; ++x) {
                int32_t fv = (int32_t)(arow[x] * oscale + 0.5f);
                if (fv < 0) {
                    fv = 0;
                } else if (fv > (int32_t)pmax) {
                    fv = (int32_t)pmax;
                }
                const uint32_t sv  = sr[x] <= pmax ? sr[x] : pmax;
                const uint32_t m   = mask_lut[sv];
                const uint32_t num = (uint32_t)fv * (pmax - m) + sv * m + half;
                const uint32_t iv  = (num + 1u + (num >> bitdepth)) >> bitdepth;
                dr[x]              = (uint16_t)(iv > pmax ? pmax : iv);
            }
        } else {
            for (uint32_t x = 0; x < w; ++x) {
                int32_t v = (int32_t)(arow[x] * oscale + 0.5f);
                if (v < 0) {
                    v = 0;
                } else if (v > (int32_t)pmax) {
                    v = (int32_t)pmax;
                }
                dr[x] = (uint16_t)v;
            }
        }
    } else {
        uint8_t* dr = (uint8_t*)dst->data + (size_t)oy * dst->stride;
        if (mask_lut) {
            const uint8_t* sr = (const uint8_t*)src->data + (size_t)oy * src->stride;
            for (uint32_t x = 0; x < w; ++x) {
                int32_t fv = (int32_t)(arow[x] * oscale + 0.5f);
                if (fv < 0) {
                    fv = 0;
                } else if (fv > (int32_t)pmax) {
                    fv = (int32_t)pmax;
                }
                const uint32_t sv  = sr[x];
                const uint32_t m   = mask_lut[sv];
                const uint32_t num = (uint32_t)fv * (pmax - m) + sv * m + half;
                const uint32_t iv  = (num + 1u + (num >> bitdepth)) >> bitdepth;
                dr[x]              = (uint8_t)(iv > pmax ? pmax : iv);
            }
        } else {
            for (uint32_t x = 0; x < w; ++x) {
                int32_t v = (int32_t)(arow[x] * oscale + 0.5f);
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

int svt_mcd_simd_dfttest_stream_band_c(const struct McdDftCtx* ctx, const McdPlane* src, McdPlane* dst,
                                       uint32_t bitdepth, uint32_t y_start, uint32_t y_end, const uint16_t* mask_lut,
                                       struct McdDftScratch* sc) {
    const uint32_t w      = src->w;
    const uint32_t h      = src->h;
    const int32_t  n      = ctx->sbsize;
    const int32_t  n2     = n * n;
    const int32_t  step   = ctx->step;
    const uint32_t margin = (uint32_t)(((n - step) > step) ? (n - step) : step);
    const uint32_t rem_w  = w % (uint32_t)n;
    const uint32_t rem_h  = h % (uint32_t)n;
    const uint32_t pw     = w + (rem_w ? (uint32_t)n - rem_w : 0u) + 2u * margin;
    const uint32_t ph     = h + (rem_h ? (uint32_t)n - rem_h : 0u) + 2u * margin;
    const uint32_t pitch  = (pw + 15u) & ~15u;
    const int32_t  off_x  = (int32_t)((pw - w) / 2u);
    const int32_t  off_y  = (int32_t)((ph - h) / 2u);
    const uint32_t pmax   = (1u << bitdepth) - 1u;
    const float    iscale = 1.0f / (float)(1u << (bitdepth - 8u));
    const float    oscale = (float)(1u << (bitdepth - 8u));

    if ((size_t)n > SIZE_MAX / (size_t)pitch / sizeof(float)) {
        return MCD_ERR_NOMEM;
    }

    const size_t   ring_floats = (size_t)n * pitch;
    const size_t   fft_floats  = (n == MCD_DFT_N) ? 0u : (2u * (size_t)n2);
    const bool     own_sc      = (sc == NULL);
    if (own_sc) {
        sc = svt_mcd_dft_scratch_acquire_ring(ctx, pw, 0u, ring_floats, ring_floats, fft_floats);
        if (!sc) {
            return MCD_ERR_NOMEM;
        }
    } else if (sc->xmap_cap < pw || sc->pad_cap < ring_floats || sc->acc_cap < ring_floats || sc->fft_cap < fft_floats) {
        return MCD_ERR_PARAM;
    }

    int32_t* xmap     = sc->xmap;
    float*   pad_ring = sc->pad;
    float*   acc_ring = sc->acc;
    for (uint32_t x = 0; x < pw; ++x) {
        xmap[x] = mcd_dft_mirror((int32_t)x - off_x, w);
    }

    const int32_t  min_by = (int32_t)y_start + off_y - (n - 1);
    const uint32_t by_lo  = (min_by <= 0) ? 0u : (uint32_t)(((min_by + step - 1) / step) * step);
    const uint32_t by_hi  = (uint32_t)((int32_t)y_end + off_y);
    uint32_t       next_y = by_lo;
    uint32_t       by     = by_lo;

    memset(acc_ring, 0, ring_floats * sizeof(float));

    if (n == MCD_DFT_N) {
        for (; by < by_hi && by + MCD_DFT_N <= ph; by += (uint32_t)step) {
            for (; next_y < by + MCD_DFT_N; ++next_y) {
                const uint32_t sy = (uint32_t)mcd_dft_mirror((int32_t)next_y - off_y, h);
                mcd_dft_fill_pad_row_c(
                    src, xmap, sy, pw, (uint32_t)off_x, w, iscale, pad_ring + (size_t)(next_y & 15u) * pitch);
            }
            for (uint32_t bx = 0; bx + MCD_DFT_N <= pw; bx += (uint32_t)step) {
                mcd_dft_block16_r2c_c(
                    ctx, pad_ring, pitch, bx, by, true, acc_ring, pitch, off_x, off_y, w, y_start, y_end, true);
            }
            for (uint32_t y = by; y < by + (uint32_t)step; ++y) {
                float*        arow = acc_ring + (size_t)(y & 15u) * pitch;
                const int32_t oy   = (int32_t)y - off_y;
                if (oy >= (int32_t)y_start && oy < (int32_t)y_end) {
                    mcd_dft_flush_row_c(src, dst, arow + off_x, (uint32_t)oy, w, oscale, pmax, bitdepth, mask_lut);
                }
                memset(arow, 0, (size_t)pw * sizeof(float));
            }
        }
        for (uint32_t y = by; y < by_hi && y < ph; ++y) {
            const int32_t oy = (int32_t)y - off_y;
            if (oy >= (int32_t)y_start && oy < (int32_t)y_end) {
                const float* arow = acc_ring + (size_t)(y & 15u) * pitch;
                mcd_dft_flush_row_c(src, dst, arow + off_x, (uint32_t)oy, w, oscale, pmax, bitdepth, mask_lut);
            }
        }
    } else {
        const float* win_ptr   = ctx->win_dyn;
        const float* wfre_ptr  = ctx->wfre_dyn;
        const float* wfim_ptr  = ctx->wfim_dyn;
        const float* sigma_ptr = ctx->sigma_dyn;
        float*       re        = sc->fft;
        float*       im        = sc->fft + n2;

        for (; by < by_hi && by + (uint32_t)n <= ph; by += (uint32_t)step) {
            for (; next_y < by + (uint32_t)n; ++next_y) {
                const uint32_t sy = (uint32_t)mcd_dft_mirror((int32_t)next_y - off_y, h);
                mcd_dft_fill_pad_row_c(
                    src, xmap, sy, pw, (uint32_t)off_x, w, iscale, pad_ring + (size_t)(next_y % (uint32_t)n) * pitch);
            }
            for (uint32_t bx = 0; bx + (uint32_t)n <= pw; bx += (uint32_t)step) {
                for (int32_t y = 0; y < n; ++y) {
                    const float* prow = pad_ring + (size_t)((by + (uint32_t)y) % (uint32_t)n) * pitch + bx;
                    for (int32_t x = 0; x < n; ++x) {
                        re[y * n + x] = prow[x] * win_ptr[y * n + x];
                        im[y * n + x] = 0.0f;
                    }
                }
                mcd_dft2d_gen(ctx, re, im, n, 0);
                if (!ctx->bypass) {
                    const float gf = (ctx->zmean && wfre_ptr[0] != 0.0f) ? (re[0] / wfre_ptr[0]) : 0.0f;
                    for (int32_t k = 0; k < n2; ++k) {
                        const float wr   = ctx->zmean ? (gf * wfre_ptr[k]) : 0.0f;
                        const float wi   = ctx->zmean ? (gf * wfim_ptr[k]) : 0.0f;
                        const float rval = re[k] - wr;
                        const float ival = im[k] - wi;
                        float       mult;
                        if (ctx->filter_type == 2) {
                            mult = sigma_ptr[k];
                        } else {
                            const float psd = rval * rval + ival * ival;
                            mult            = dft_shrink_mult(psd, sigma_ptr[k], ctx);
                        }
                        re[k] = rval * mult + wr;
                        im[k] = ival * mult + wi;
                    }
                }
                mcd_dft2d_gen(ctx, re, im, n, 1);
                for (int32_t y = 0; y < n; ++y) {
                    float* ar = acc_ring + (size_t)((by + (uint32_t)y) % (uint32_t)n) * pitch + bx;
                    for (int32_t x = 0; x < n; ++x) {
                        ar[x] += re[y * n + x] * win_ptr[y * n + x];
                    }
                }
            }
            for (uint32_t y = by; y < by + (uint32_t)step; ++y) {
                float*        arow = acc_ring + (size_t)(y % (uint32_t)n) * pitch;
                const int32_t oy   = (int32_t)y - off_y;
                if (oy >= (int32_t)y_start && oy < (int32_t)y_end) {
                    mcd_dft_flush_row_c(src, dst, arow + off_x, (uint32_t)oy, w, oscale, pmax, bitdepth, mask_lut);
                }
                memset(arow, 0, (size_t)pw * sizeof(float));
            }
        }
        for (uint32_t y = by; y < by_hi && y < ph; ++y) {
            const int32_t oy = (int32_t)y - off_y;
            if (oy >= (int32_t)y_start && oy < (int32_t)y_end) {
                const float* arow = acc_ring + (size_t)(y % (uint32_t)n) * pitch;
                mcd_dft_flush_row_c(src, dst, arow + off_x, (uint32_t)oy, w, oscale, pmax, bitdepth, mask_lut);
            }
        }
    }

    if (own_sc) {
        svt_mcd_dft_scratch_release(ctx, sc);
    }
    return MCD_SUCCESS;
}

int svt_mcd_simd_dfttest_plane_with_ctx_c(const McdDftCtx* ctx, const McdPlane* src, McdPlane* dst, uint32_t bitdepth) {
    if (!ctx || !src || !dst || !src->data || (bitdepth != 8 && bitdepth != 10 && bitdepth != 12) ||
        src->highbd != (bitdepth > 8)) {
        return MCD_ERR_PARAM;
    }
    const uint32_t w = src->w;
    const uint32_t h = src->h;
    if (w == 0 || h == 0 || src->stride < w || w > INT32_MAX || h > INT32_MAX) {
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

    return svt_mcd_simd_dfttest_stream_band_c(ctx, src, dst, bitdepth, 0u, h, NULL, NULL);
}

typedef struct McdDftStreamBandCtx {
    const McdDftCtx* ctx;
    const McdPlane*  src;
    McdPlane*        dst;
    uint32_t         bitdepth;
    const uint16_t*  mask_lut;
#ifdef _WIN32
    volatile LONG err_rc;
#else
    int32_t err_rc;
#endif
} McdDftStreamBandCtx;

static void mcd_dft_stream_band_worker(void* arg, uint32_t y_start, uint32_t y_end, uint32_t worker_id) {
    (void)worker_id;
    McdDftStreamBandCtx* b = (McdDftStreamBandCtx*)arg;
    if (y_end <= y_start) {
        return;
    }
    const int rc = svt_mcd_simd_dfttest_stream_band(
        b->ctx, b->src, b->dst, b->bitdepth, y_start, y_end, b->mask_lut, NULL);
    if (rc != MCD_SUCCESS) {
#ifdef _WIN32
        InterlockedCompareExchange(&b->err_rc, (LONG)rc, (LONG)MCD_SUCCESS);
#else
        int32_t expected = MCD_SUCCESS;
        __atomic_compare_exchange_n(&b->err_rc, &expected, (int32_t)rc, false, __ATOMIC_RELEASE, __ATOMIC_RELAXED);
#endif
    }
}

void svt_mcd_simd_dft_store_band_c(McdPlane* dst, const float* acc, uint32_t w, uint32_t y_start, uint32_t y_end,
                                   float oscale, uint32_t pmax) {
    if (dst->highbd) {
        uint16_t* d = (uint16_t*)dst->data;
        for (uint32_t y = y_start; y < y_end; ++y) {
            uint16_t*    dr = d + (size_t)y * dst->stride;
            const float* ar = acc + (size_t)y * w;
            for (uint32_t x = 0; x < w; ++x) {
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
            for (uint32_t x = 0; x < w; ++x) {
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

void svt_mcd_simd_dft_store_merge_band_c(McdPlane* dst, const McdPlane* src, const float* acc, const uint16_t* mask_lut,
                                         uint32_t w, uint32_t y_start, uint32_t y_end, float oscale, uint32_t pmax,
                                         uint32_t bitdepth) {
    const uint32_t half = pmax >> 1;
    if (dst->highbd) {
        for (uint32_t y = y_start; y < y_end; ++y) {
            const uint16_t* sr = (const uint16_t*)src->data + (size_t)y * src->stride;
            uint16_t*       dr = (uint16_t*)dst->data + (size_t)y * dst->stride;
            const float*    ar = acc + (size_t)y * w;
            for (uint32_t x = 0; x < w; ++x) {
                int32_t fv = (int32_t)(ar[x] * oscale + 0.5f);
                if (fv < 0) {
                    fv = 0;
                } else if (fv > (int32_t)pmax) {
                    fv = (int32_t)pmax;
                }
                const uint32_t sv  = sr[x] <= pmax ? sr[x] : pmax;
                const uint32_t m   = mask_lut[sv];
                const uint32_t num = (uint32_t)fv * (pmax - m) + sv * m + half;
                const uint32_t iv  = (num + 1u + (num >> bitdepth)) >> bitdepth;
                dr[x]              = (uint16_t)(iv > pmax ? pmax : iv);
            }
        }
    } else {
        for (uint32_t y = y_start; y < y_end; ++y) {
            const uint8_t* sr = (const uint8_t*)src->data + (size_t)y * src->stride;
            uint8_t*       dr = (uint8_t*)dst->data + (size_t)y * dst->stride;
            const float*   ar = acc + (size_t)y * w;
            for (uint32_t x = 0; x < w; ++x) {
                int32_t fv = (int32_t)(ar[x] * oscale + 0.5f);
                if (fv < 0) {
                    fv = 0;
                } else if (fv > (int32_t)pmax) {
                    fv = (int32_t)pmax;
                }
                const uint32_t sv  = sr[x];
                const uint32_t m   = mask_lut[sv];
                const uint32_t num = (uint32_t)fv * (pmax - m) + sv * m + half;
                const uint32_t iv  = (num + 1u + (num >> bitdepth)) >> bitdepth;
                dr[x]              = (uint8_t)(iv > pmax ? pmax : iv);
            }
        }
    }
}

int svt_mcd_dfttest_plane_with_ctx_pool_merge(const McdDftCtx* ctx, const McdPlane* src, McdPlane* dst,
                                              uint32_t bitdepth, McdBufPool* buf_pool, McdPool* workers,
                                              bool fuse_luma_merge, bool full_range) {
    (void)buf_pool;
    if (!ctx || !src || !dst || !src->data || (bitdepth != 8u && bitdepth != 10u && bitdepth != 12u) ||
        src->highbd != (bitdepth > 8u)) {
        return MCD_ERR_PARAM;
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

    uint16_t   mask_lut[4097];
    const bool do_fuse = fuse_luma_merge && (dst->data != src->data);
    if (do_fuse) {
        mcd_merge_build_lut(mask_lut, bitdepth, full_range);
        mask_lut[4096] = 0u;
    }

    McdDftStreamBandCtx bctx;
    memset(&bctx, 0, sizeof(bctx));
    bctx.ctx      = ctx;
    bctx.src      = src;
    bctx.dst      = dst;
    bctx.bitdepth = bitdepth;
    bctx.mask_lut = do_fuse ? mask_lut : NULL;

    const uint32_t n_thr      = workers ? svt_mcd_pool_num_threads(workers) : 0u;
    const uint32_t act_frames = n_thr ? svt_mcd_pool_active_frames(workers) : 0u;
    if (n_thr == 0u || act_frames >= n_thr || h < 128u) {
        mcd_dft_stream_band_worker(&bctx, 0u, h, 0u);
    } else {
        uint32_t band_h = (h + n_thr - 1u) / n_thr;
        if (band_h < 64u) {
            band_h = 64u;
        }
        svt_mcd_pool_parallel_for(workers, h, band_h, mcd_dft_stream_band_worker, &bctx);
    }

    const int err =
#ifdef _WIN32
        (int)InterlockedCompareExchange(&bctx.err_rc, 0, 0);
#else
        __atomic_load_n(&bctx.err_rc, __ATOMIC_ACQUIRE);
#endif
    if (err != MCD_SUCCESS) {
        return err;
    }
    if (fuse_luma_merge && !bctx.mask_lut) {
        int mrc = svt_mcd_simd_mask_merge(src, dst, dst, 1u, 0u, 0u, bitdepth, full_range, 0u);
        if (mrc == MCD_ERR_PARAM) {
            mrc = svt_mcd_simd_mask_merge_c(src, dst, dst, 1u, 0u, 0u, bitdepth, full_range, 0u);
        }
        return mrc;
    }
    return MCD_SUCCESS;
}

int svt_mcd_dfttest_plane_with_ctx_pool(const McdDftCtx* ctx, const McdPlane* src, McdPlane* dst, uint32_t bitdepth,
                                        McdBufPool* buf_pool, McdPool* workers) {
    return svt_mcd_dfttest_plane_with_ctx_pool_merge(ctx, src, dst, bitdepth, buf_pool, workers, false, false);
}

int svt_mcd_dfttest_plane_with_ctx(const McdDftCtx* ctx, const McdPlane* src, McdPlane* dst, uint32_t bitdepth) {
    int rc = svt_mcd_simd_dfttest_plane_with_ctx(ctx, src, dst, bitdepth);
    if (rc == MCD_ERR_PARAM) {
        return svt_mcd_simd_dfttest_plane_with_ctx_c(ctx, src, dst, bitdepth);
    }
    return rc;
}

int svt_mcd_dfttest_plane(const McdPlane* src, McdPlane* dst, uint32_t sigma_pct, uint32_t bitdepth) {
    McdDftCtx* ctx = NULL;
    int        rc  = svt_mcd_dfttest_ctx_create(sigma_pct, &ctx);
    if (rc != MCD_SUCCESS) {
        return rc;
    }
    rc = svt_mcd_dfttest_plane_with_ctx(ctx, src, dst, bitdepth);
    svt_mcd_dfttest_ctx_destroy(&ctx);
    return rc;
}

int svt_mcd_simd_mask_merge_c(const McdPlane* src_planes, const McdPlane* filt_planes, McdPlane* out_planes,
                              uint32_t n_planes, uint32_t x_ss, uint32_t y_ss, uint32_t bitdepth, bool full_range,
                              uint32_t chroma_loc) {
    if (!src_planes || !filt_planes || !out_planes || (n_planes != 1 && n_planes != 3) || x_ss > 1 || y_ss > 1 ||
        (bitdepth != 8 && bitdepth != 10 && bitdepth != 12)) {
        return MCD_ERR_PARAM;
    }
    const uint32_t pmax = (1u << bitdepth) - 1;
    uint16_t       mask_lut[4096];
    mcd_merge_build_lut(mask_lut, bitdepth, full_range);

    for (uint32_t p = 0; p < n_planes; ++p) {
        const McdPlane* s = &src_planes[p];
        const McdPlane* f = &filt_planes[p];
        const McdPlane* o = &out_planes[p];
        if (!s->data || !f->data || !o->data || s->w == 0 || s->h == 0 || f->w != s->w || f->h != s->h ||
            o->w != s->w || o->h != s->h || s->highbd != (bitdepth > 8) || f->highbd != s->highbd ||
            o->highbd != s->highbd) {
            return MCD_ERR_PARAM;
        }
    }

    const McdPlane* yl       = &src_planes[0];
    McdPlane        yl_snap  = *yl;
    void*           snap_buf = NULL;
    if (n_planes > 1 && out_planes[0].data == src_planes[0].data) {
        const size_t esz   = yl->highbd ? sizeof(uint16_t) : sizeof(uint8_t);
        const size_t bytes = (size_t)yl->w * yl->h * esz;
        snap_buf           = malloc(bytes);
        if (!snap_buf) {
            return MCD_ERR_NOMEM;
        }
        for (uint32_t y = 0; y < yl->h; ++y) {
            memcpy((uint8_t*)snap_buf + (size_t)y * yl->w * esz,
                   (const uint8_t*)yl->data + (size_t)y * yl->stride * esz,
                   (size_t)yl->w * esz);
        }
        yl_snap.stride = yl->w;
        yl_snap.data   = snap_buf;
        yl             = &yl_snap;
    }

    for (uint32_t y = 0; y < src_planes[0].h; ++y) {
        for (uint32_t x = 0; x < src_planes[0].w; ++x) {
            const uint32_t m = mcd_merge_mask_u(yl, x, y, mask_lut, pmax);
            mcd_merge_pix_u(&src_planes[0], &filt_planes[0], &out_planes[0], x, y, m, pmax, bitdepth);
        }
    }
    for (uint32_t p = 1; p < n_planes; ++p) {
        for (uint32_t cy = 0; cy < src_planes[p].h; ++cy) {
            for (uint32_t cx = 0; cx < src_planes[p].w; ++cx) {
                const uint32_t m = mcd_merge_chroma_u(yl, cx, cy, x_ss, y_ss, mask_lut, pmax, chroma_loc);
                mcd_merge_pix_u(&src_planes[p], &filt_planes[p], &out_planes[p], cx, cy, m, pmax, bitdepth);
            }
        }
    }

    free(snap_buf);
    return MCD_SUCCESS;
}

typedef struct McdMaskMergeCtx {
    const McdPlane* src_planes;
    const McdPlane* filt_planes;
    McdPlane*       out_planes;
    const uint16_t* mask_lut;
    uint32_t        n_planes;
    uint32_t        x_ss;
    uint32_t        y_ss;
    uint32_t        bitdepth;
    uint32_t        pmax;
    bool            full_range;
    uint32_t        chroma_loc;
    uint32_t        n_y_tasks;
    uint32_t        y_grain;
    uint32_t        c_grain;
#ifdef _WIN32
    volatile LONG err_rc;
#else
    int32_t err_rc;
#endif
} McdMaskMergeCtx;

static void mcd_mask_merge_worker(void* arg, uint32_t start, uint32_t end, uint32_t worker_id) {
    (void)worker_id;
    McdMaskMergeCtx* c   = (McdMaskMergeCtx*)arg;
    const size_t     esz = (c->bitdepth > 8u) ? sizeof(uint16_t) : sizeof(uint8_t);
    for (uint32_t t = start; t < end; ++t) {
        if (t < c->n_y_tasks) {
            const uint32_t y0 = t * c->y_grain;
            uint32_t       y1 = y0 + c->y_grain;
            if (y1 > c->src_planes[0].h) {
                y1 = c->src_planes[0].h;
            }
            McdPlane sy = c->src_planes[0];
            McdPlane fy = c->filt_planes[0];
            McdPlane oy = c->out_planes[0];
            sy.data     = (uint8_t*)sy.data + (size_t)y0 * sy.stride * esz;
            fy.data     = (uint8_t*)fy.data + (size_t)y0 * fy.stride * esz;
            oy.data     = (uint8_t*)oy.data + (size_t)y0 * oy.stride * esz;
            sy.h        = y1 - y0;
            fy.h        = y1 - y0;
            oy.h        = y1 - y0;
            int trc     = svt_mcd_simd_mask_merge(
                &sy, &fy, &oy, 1u, c->x_ss, c->y_ss, c->bitdepth, c->full_range, c->chroma_loc);
            if (trc == MCD_ERR_PARAM) {
                trc = svt_mcd_simd_mask_merge_c(
                    &sy, &fy, &oy, 1u, c->x_ss, c->y_ss, c->bitdepth, c->full_range, c->chroma_loc);
            }
            if (trc != MCD_SUCCESS) {
#ifdef _WIN32
                InterlockedCompareExchange(&c->err_rc, (LONG)trc, (LONG)MCD_SUCCESS);
#else
                int32_t expected = MCD_SUCCESS;
                __atomic_compare_exchange_n(
                    &c->err_rc, &expected, (int32_t)trc, false, __ATOMIC_RELEASE, __ATOMIC_RELAXED);
#endif
            }
        } else {
            const uint32_t ct  = t - c->n_y_tasks;
            const uint32_t cy0 = ct * c->c_grain;
            uint32_t       cy1 = cy0 + c->c_grain;
            if (cy1 > c->src_planes[1].h) {
                cy1 = c->src_planes[1].h;
            }
            const McdPlane* yl = &c->src_planes[0];
            for (uint32_t p = 1u; p < c->n_planes; ++p) {
                const uint32_t cw = c->src_planes[p].w;
                for (uint32_t cy = cy0; cy < cy1; ++cy) {
                    for (uint32_t cx = 0u; cx < cw; ++cx) {
                        const uint32_t m = mcd_merge_chroma_u(
                            yl, cx, cy, c->x_ss, c->y_ss, c->mask_lut, c->pmax, c->chroma_loc);
                        mcd_merge_pix_u(
                            &c->src_planes[p], &c->filt_planes[p], &c->out_planes[p], cx, cy, m, c->pmax, c->bitdepth);
                    }
                }
            }
        }
    }
}

int svt_mcd_prefilter_mask_merge_pool_ex(const McdPlane* src_planes, const McdPlane* filt_planes, McdPlane* out_planes,
                                         uint32_t n_planes, uint32_t x_ss, uint32_t y_ss, uint32_t bitdepth,
                                         bool full_range, uint32_t chroma_loc, McdBufPool* buf_pool, McdPool* workers,
                                         bool skip_luma) {
    if (!src_planes || !filt_planes || !out_planes || (n_planes != 1u && n_planes != 3u) || x_ss > 1u || y_ss > 1u ||
        (bitdepth != 8u && bitdepth != 10u && bitdepth != 12u) || !src_planes[0].data || !out_planes[0].data) {
        return MCD_ERR_PARAM;
    }
    if (skip_luma && n_planes == 1u) {
        return MCD_SUCCESS;
    }
    for (uint32_t p = 0u; p < n_planes; ++p) {
        const McdPlane* s = &src_planes[p];
        const McdPlane* f = &filt_planes[p];
        const McdPlane* o = &out_planes[p];
        if (!s->data || !f->data || !o->data || s->w == 0u || s->h == 0u || s->stride < s->w || f->w != s->w ||
            f->h != s->h || f->stride < f->w || o->w != s->w || o->h != s->h || o->stride < o->w ||
            s->highbd != (bitdepth > 8u) || f->highbd != s->highbd || o->highbd != s->highbd) {
            return MCD_ERR_PARAM;
        }
    }

    McdPlane        snapshot[MCD_MAX_PLANES];
    const McdPlane* merge_src     = src_planes;
    void*           luma_snapshot = NULL;
    if (n_planes > 1 && out_planes[0].data == src_planes[0].data) {
        const McdPlane* s    = &src_planes[0];
        const size_t    elem = s->highbd ? sizeof(uint16_t) : sizeof(uint8_t);
        if (s->w == 0 || s->h == 0 || (size_t)s->h > SIZE_MAX / s->w / elem) {
            return MCD_ERR_PARAM;
        }
        luma_snapshot = svt_mcd_buf_pool_acquire(buf_pool, (size_t)s->w * s->h * elem);
        if (!luma_snapshot) {
            return MCD_ERR_NOMEM;
        }
        for (uint32_t y = 0; y < s->h; y++) {
            memcpy((uint8_t*)luma_snapshot + (size_t)y * s->w * elem,
                   (const uint8_t*)s->data + (size_t)y * s->stride * elem,
                   (size_t)s->w * elem);
        }
        memcpy(snapshot, src_planes, n_planes * sizeof(*snapshot));
        snapshot[0].data   = luma_snapshot;
        snapshot[0].stride = s->w;
        merge_src          = snapshot;
    }

    int            rc    = MCD_SUCCESS;
    const uint32_t n_thr = workers ? svt_mcd_pool_num_threads(workers) : 0u;
    if (n_thr > 0u && src_planes[0].h >= 128u) {
        uint16_t       mask_lut[4096];
        const uint32_t pmax = (1u << bitdepth) - 1u;
        if (n_planes > 1u) {
            mcd_merge_build_lut(mask_lut, bitdepth, full_range);
        }
        uint32_t y_grain   = 0u;
        uint32_t n_y_tasks = 0u;
        if (!skip_luma) {
            const uint32_t y_h = merge_src[0].h;
            y_grain            = (y_h + n_thr - 1u) / n_thr;
            if (y_grain < 64u) {
                y_grain = 64u;
            }
            n_y_tasks = (y_h + y_grain - 1u) / y_grain;
        }
        uint32_t c_grain   = 0u;
        uint32_t n_c_tasks = 0u;
        if (n_planes > 1u) {
            const uint32_t c_h = merge_src[1].h;
            c_grain            = (c_h + n_thr - 1u) / n_thr;
            if (c_grain < 64u) {
                c_grain = 64u;
            }
            n_c_tasks = (c_h + c_grain - 1u) / c_grain;
        }
        McdMaskMergeCtx mctx;
        memset(&mctx, 0, sizeof(mctx));
        mctx.src_planes  = merge_src;
        mctx.filt_planes = filt_planes;
        mctx.out_planes  = out_planes;
        mctx.mask_lut    = mask_lut;
        mctx.n_planes    = n_planes;
        mctx.x_ss        = x_ss;
        mctx.y_ss        = y_ss;
        mctx.bitdepth    = bitdepth;
        mctx.pmax        = pmax;
        mctx.full_range  = full_range;
        mctx.chroma_loc  = chroma_loc;
        mctx.n_y_tasks   = n_y_tasks;
        mctx.y_grain     = y_grain;
        mctx.c_grain     = c_grain;

        svt_mcd_pool_parallel_for(workers, n_y_tasks + n_c_tasks, 1u, mcd_mask_merge_worker, &mctx);
        const int err =
#ifdef _WIN32
            (int)InterlockedCompareExchange(&mctx.err_rc, 0, 0);
#else
            __atomic_load_n(&mctx.err_rc, __ATOMIC_ACQUIRE);
#endif
        if (err != MCD_SUCCESS) {
            rc = err;
        }
    } else if (skip_luma) {
        uint16_t       mask_lut[4096];
        const uint32_t pmax = (1u << bitdepth) - 1u;
        mcd_merge_build_lut(mask_lut, bitdepth, full_range);
        const McdPlane* yl = &merge_src[0];
        for (uint32_t p = 1u; p < n_planes; ++p) {
            for (uint32_t cy = 0; cy < merge_src[p].h; ++cy) {
                for (uint32_t cx = 0; cx < merge_src[p].w; ++cx) {
                    const uint32_t m = mcd_merge_chroma_u(yl, cx, cy, x_ss, y_ss, mask_lut, pmax, chroma_loc);
                    mcd_merge_pix_u(&merge_src[p], &filt_planes[p], &out_planes[p], cx, cy, m, pmax, bitdepth);
                }
            }
        }
    } else {
        rc = svt_mcd_simd_mask_merge(
            merge_src, filt_planes, out_planes, n_planes, x_ss, y_ss, bitdepth, full_range, chroma_loc);
        if (rc == MCD_ERR_PARAM) {
            rc = svt_mcd_simd_mask_merge_c(
                merge_src, filt_planes, out_planes, n_planes, x_ss, y_ss, bitdepth, full_range, chroma_loc);
        }
    }
    svt_mcd_buf_pool_release(buf_pool, luma_snapshot);
    return rc;
}

int svt_mcd_prefilter_mask_merge_pool(const McdPlane* src_planes, const McdPlane* filt_planes, McdPlane* out_planes,
                                      uint32_t n_planes, uint32_t x_ss, uint32_t y_ss, uint32_t bitdepth,
                                      bool full_range, uint32_t chroma_loc, McdBufPool* buf_pool, McdPool* workers) {
    return svt_mcd_prefilter_mask_merge_pool_ex(src_planes,
                                                filt_planes,
                                                out_planes,
                                                n_planes,
                                                x_ss,
                                                y_ss,
                                                bitdepth,
                                                full_range,
                                                chroma_loc,
                                                buf_pool,
                                                workers,
                                                false);
}

int svt_mcd_prefilter_mask_merge_ex(const McdPlane* src_planes, const McdPlane* filt_planes, McdPlane* out_planes,
                                    uint32_t n_planes, uint32_t x_ss, uint32_t y_ss, uint32_t bitdepth, bool full_range,
                                    uint32_t chroma_loc) {
    return svt_mcd_prefilter_mask_merge_pool(
        src_planes, filt_planes, out_planes, n_planes, x_ss, y_ss, bitdepth, full_range, chroma_loc, NULL, NULL);
}

int svt_mcd_prefilter_mask_merge(const McdPlane* src_planes, const McdPlane* filt_planes, McdPlane* out_planes,
                                 uint32_t n_planes, uint32_t x_ss, uint32_t y_ss, uint32_t bitdepth) {
    return svt_mcd_prefilter_mask_merge_ex(
        src_planes, filt_planes, out_planes, n_planes, x_ss, y_ss, bitdepth, false, 0u);
}

static void mcd_fullrange_apply_rows(const McdPlane* src, McdPlane* dst, const uint16_t* lut, uint32_t pmax,
                                     uint32_t y_start, uint32_t y_end) {
    if (!src->highbd) {
        for (uint32_t y = y_start; y < y_end; ++y) {
            const uint8_t* srow = (const uint8_t*)src->data + (size_t)y * src->stride;
            uint8_t*       drow = (uint8_t*)dst->data + (size_t)y * dst->stride;
            for (uint32_t x = 0; x < src->w; ++x) {
                drow[x] = (uint8_t)lut[srow[x]];
            }
        }
    } else {
        for (uint32_t y = y_start; y < y_end; ++y) {
            const uint16_t* srow = (const uint16_t*)src->data + (size_t)y * src->stride;
            uint16_t*       drow = (uint16_t*)dst->data + (size_t)y * dst->stride;
            for (uint32_t x = 0; x < src->w; ++x) {
                const uint16_t sv = srow[x] <= pmax ? srow[x] : (uint16_t)pmax;
                drow[x]           = lut[sv];
            }
        }
    }
}

typedef struct McdFrLutCtx {
    const McdPlane* src;
    McdPlane*       dst;
    const uint16_t* lut;
    uint32_t        pmax;
} McdFrLutCtx;

static void mcd_fr_lut_worker(void* arg, uint32_t y_start, uint32_t y_end, uint32_t worker_id) {
    (void)worker_id;
    const McdFrLutCtx* c = (const McdFrLutCtx*)arg;
    mcd_fullrange_apply_rows(c->src, c->dst, c->lut, c->pmax, y_start, y_end);
}

int svt_mcd_fullrange_lut_init(McdFullRangeLut* lut, uint32_t bitdepth, bool full_range, double slope, double smooth) {
    if (!lut || (bitdepth != 8u && bitdepth != 10u && bitdepth != 12u)) {
        return MCD_ERR_PARAM;
    }
    if (!isfinite(smooth) || smooth <= 0.0 || !isfinite(slope) || slope < 0.0 ||
        slope > (1.0 + 2.0 * smooth) / smooth) {
        return MCD_ERR_PARAM;
    }

    const uint32_t pmax       = (1u << bitdepth) - 1u;
    const float    pmax_f     = (float)pmax;
    const float    plane_min  = full_range ? 0.0f : (float)(16u << (bitdepth - 8u));
    const float    plane_max  = full_range ? pmax_f : (float)(235u << (bitdepth - 8u));
    const float    span       = plane_max - plane_min;
    const float    k          = (float)((slope - 1.0) * smooth);
    const float    c          = (float)smooth;
    const float    one_plus_c = 1.0f + c;

    // Match VapourSynth std.Expr / akarin.Expr float32 evaluation and round-to-nearest-even
    for (uint32_t x = 0; x <= pmax; ++x) {
        float luma = ((float)x - plane_min) / span;
        if (luma < 0.0f) {
            luma = 0.0f;
        } else if (luma > 1.0f) {
            luma = 1.0f;
        }
        const float yn = k * (one_plus_c - (one_plus_c * c) / (luma + c)) + luma * (1.0f - k);
        float       v  = yn * pmax_f;
        if (v < 0.0f) {
            v = 0.0f;
        } else if (v > pmax_f) {
            v = pmax_f;
        }
        lut->lut_y[x] = (uint16_t)mcd_merge_round_even((double)v);
    }

    if (!full_range) {
        const float neutral = (float)(128u << (bitdepth - 8u));
        const float span_c  = (float)(224u << (bitdepth - 8u));
        for (uint32_t x = 0; x <= pmax; ++x) {
            float v = (((float)x - neutral) / span_c + 0.5f) * pmax_f;
            if (v < 0.0f) {
                v = 0.0f;
            } else if (v > pmax_f) {
                v = pmax_f;
            }
            lut->lut_c[x] = (uint16_t)mcd_merge_round_even((double)v);
        }
    }

    lut->bitdepth   = bitdepth;
    lut->full_range = full_range;
    lut->valid      = true;
    return MCD_SUCCESS;
}

int svt_mcd_prefilter_full_range_lut(const McdFullRangeLut* lut, const McdPlane* src_planes, McdPlane* dst_planes,
                                     uint32_t n_planes, McdPool* workers) {
    if (!lut || !lut->valid || !src_planes || !dst_planes || (n_planes != 1u && n_planes != 3u)) {
        return MCD_ERR_PARAM;
    }
    const uint32_t bitdepth = lut->bitdepth;
    const bool     highbd   = (bitdepth > 8u);
    const uint32_t pmax     = (1u << bitdepth) - 1u;
    for (uint32_t p = 0; p < n_planes; ++p) {
        const McdPlane* s = &src_planes[p];
        const McdPlane* d = &dst_planes[p];
        if (!s->data || !d->data || s->w == 0u || s->h == 0u || s->stride < s->w || d->w != s->w || d->h != s->h ||
            d->stride < d->w || s->highbd != highbd || d->highbd != highbd) {
            return MCD_ERR_PARAM;
        }
    }

    {
        McdFrLutCtx fc = {&src_planes[0], &dst_planes[0], lut->lut_y, pmax};
        if (workers && src_planes[0].h >= 128u) {
            svt_mcd_pool_parallel_for(workers, src_planes[0].h, 64u, mcd_fr_lut_worker, &fc);
        } else {
            mcd_fullrange_apply_rows(&src_planes[0], &dst_planes[0], lut->lut_y, pmax, 0u, src_planes[0].h);
        }
    }

    if (n_planes > 1u) {
        if (lut->full_range) {
            const size_t esz = highbd ? sizeof(uint16_t) : sizeof(uint8_t);
            for (uint32_t p = 1u; p < n_planes; ++p) {
                const McdPlane* s = &src_planes[p];
                McdPlane*       d = &dst_planes[p];
                if (s->data == d->data && s->stride == d->stride) {
                    continue;
                }
                for (uint32_t y = 0; y < s->h; ++y) {
                    memcpy((uint8_t*)d->data + (size_t)y * d->stride * esz,
                           (const uint8_t*)s->data + (size_t)y * s->stride * esz,
                           (size_t)s->w * esz);
                }
            }
        } else {
            for (uint32_t p = 1u; p < n_planes; ++p) {
                McdFrLutCtx fc = {&src_planes[p], &dst_planes[p], lut->lut_c, pmax};
                if (workers && src_planes[p].h >= 128u) {
                    svt_mcd_pool_parallel_for(workers, src_planes[p].h, 64u, mcd_fr_lut_worker, &fc);
                } else {
                    mcd_fullrange_apply_rows(&src_planes[p], &dst_planes[p], lut->lut_c, pmax, 0u, src_planes[p].h);
                }
            }
        }
    }

    return MCD_SUCCESS;
}

int svt_mcd_prefilter_full_range(const McdPlane* src_planes, McdPlane* dst_planes, uint32_t n_planes, uint32_t bitdepth,
                                 bool full_range, double slope, double smooth) {
    McdFullRangeLut lut;
    int             rc = svt_mcd_fullrange_lut_init(&lut, bitdepth, full_range, slope, smooth);
    if (rc != MCD_SUCCESS) {
        return rc;
    }
    return svt_mcd_prefilter_full_range_lut(&lut, src_planes, dst_planes, n_planes, NULL);
}
