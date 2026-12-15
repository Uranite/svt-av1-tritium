/*
 * Copyright (c) 2006, A.G.Balakhnin aka Fizick
 * Copyright (c) 2024-2026, Fredrik Mellbin (MVUtensils)
 * Copyright (c) 2026, Simulp
 * Copyright (c) 2026, Uranite
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 *
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "mc_denoise.h"
#include "mc_denoise_internal.h"
#include "mc_denoise_simd.h"
#include "common_dsp_rtcd.h"
#include "svt_threads.h"

#define MCD_MAX_REFS (2u * MCD_MAX_TR)
#define MCD_OV_CACHE_SLOTS 8

typedef struct McdOverlapEntry {
    uint32_t nx;
    uint32_t ny;
    uint32_t ox;
    uint32_t oy;
    int16_t* wins;
} McdOverlapEntry;

struct McdOverlapCache {
    EbHandle        mutex;
    McdOverlapEntry entries[MCD_OV_CACHE_SLOTS];
    uint32_t        count;
};

struct McdDegrainScratch {
    uint16_t* weights[MCD_MAX_PLANES];
    size_t    weights_cap[MCD_MAX_PLANES];
};

int svt_mcd_degrain_scratch_create(McdDegrainScratch** out) {
    if (!out) {
        return MCD_ERR_PARAM;
    }
    *out = (McdDegrainScratch*)calloc(1, sizeof(McdDegrainScratch));
    return *out ? MCD_SUCCESS : MCD_ERR_NOMEM;
}

void svt_mcd_degrain_scratch_destroy(McdDegrainScratch** s) {
    if (!s || !*s) {
        return;
    }
    for (uint32_t p = 0; p < MCD_MAX_PLANES; ++p) {
        free((*s)->weights[p]);
    }
    free(*s);
    *s = NULL;
}

static inline int32_t mcd_floor_shr(int32_t v, uint32_t s) {
    if (s == 0u) {
        return v;
    }
    const int32_t m = (int32_t)(1u << s) - 1;
    return (v >= 0) ? (v >> s) : -((m - v) >> s);
}

static inline int32_t mcd_round_even(double v) {
    const double f = floor(v);
    const double d = v - f;
    int64_t      i = (int64_t)f;
    if (d > 0.5 || (d == 0.5 && (i & 1) != 0)) {
        ++i;
    }
    return (int32_t)i;
}

static inline uint32_t mcd_minu(uint32_t a, uint32_t b) {
    return a < b ? a : b;
}

static inline int64_t mcd_interp_thsad(int64_t thsad, int64_t thsad2, int32_t d, int32_t tr) {
    if (d <= 1 || tr <= 1 || thsad == thsad2) {
        return thsad;
    }
    if (d > tr) {
        d = tr;
    }
    const double x    = (double)(d - 1) * MCD_PI / (double)(tr - 1);
    const double lerp = (1.0 - cos(x)) * 0.5;
    return (int64_t)floor((double)thsad + lerp * (double)(thsad2 - thsad) + 0.5);
}

static inline uint16_t mcd_mvu_degrain_weight(int64_t thsad, int64_t block_sad) {
    if (thsad <= 0 || block_sad < 0 || block_sad >= thsad) {
        return 0u;
    }
    const double r = (double)block_sad / (double)thsad;
    return (uint16_t)(256.0 * (1.0 - r * r) / (1.0 + r * r));
}

static bool mcd_mvu_is_scene_change(const McdMeResult* g, int32_t thscd1, float thscd2, double thscd_scale) {
    const size_t n_blks = (size_t)g->n_blks_x * g->n_blks_y;
    if (n_blks == 0u) {
        return false;
    }
    const int64_t th1     = (int64_t)((double)thscd1 * thscd_scale + 0.5);
    const float   th2     = (float)((double)thscd2 * (double)n_blks / 100.0);
    size_t        changed = 0u;
    for (size_t i = 0; i < n_blks; ++i) {
        int64_t bsad = g->vecs[i].sad;
        if (bsad == 0 && g->vecs[i].sad_norm > 0) {
            bsad = (int64_t)((double)g->vecs[i].sad_norm * thscd_scale + 0.5);
        }
        if (bsad > th1) {
            ++changed;
        }
    }
    return (float)changed > th2;
}

static const McdPlane* mcd_coarse_luma_plane(const McdFrame* f, uint32_t max_lvl) {
    if (f->pyr_valid && f->pyr && max_lvl > 0u) {
        const McdPyramid* pyr  = (const McdPyramid*)f->pyr;
        uint32_t          pick = max_lvl - 1u;
        for (uint32_t lvl = 0u; lvl < max_lvl; ++lvl) {
            const McdPlane* pl = svt_mcd_pyramid_get(pyr, 0u, lvl);
            if (pl && pl->w <= 64u && pl->h <= 64u) {
                pick = lvl;
                break;
            }
        }
        return svt_mcd_pyramid_get(pyr, 0u, pick);
    }
    return &f->planes[0];
}

static double mcd_coarse_shift_mad(const uint16_t* a, const uint16_t* b, uint32_t w, uint32_t h, int32_t dx,
                                   int32_t dy) {
    const uint32_t ax0 = (dx < 0) ? (uint32_t)(-dx) : 0u;
    const uint32_t bx0 = (dx > 0) ? (uint32_t)dx : 0u;
    const uint32_t ay0 = (dy < 0) ? (uint32_t)(-dy) : 0u;
    const uint32_t by0 = (dy > 0) ? (uint32_t)dy : 0u;
    const uint32_t ow  = w - (ax0 + bx0);
    const uint32_t oh  = h - (ay0 + by0);
    if (ow == 0u || oh == 0u) {
        return 1e30;
    }
    uint64_t sum = 0u;
    for (uint32_t y = 0u; y < oh; ++y) {
        const uint16_t* ra = a + (size_t)(ay0 + y) * w + ax0;
        const uint16_t* rb = b + (size_t)(by0 + y) * w + bx0;
        for (uint32_t x = 0u; x < ow; ++x) {
            const uint32_t va = ra[x];
            const uint32_t vb = rb[x];
            sum += (va >= vb) ? (uint64_t)(va - vb) : (uint64_t)(vb - va);
        }
    }
    return (double)sum / (double)((uint64_t)ow * oh);
}

bool svt_mcd_coarse_is_scene_change(const McdFrame* a, const McdFrame* b) {
    if (!a || !b || a->bitdepth != b->bitdepth || a->bitdepth < 8u || a->bitdepth > 12u) {
        return false;
    }

    uint32_t max_lvl = 0u;
    if (a->pyr_valid && a->pyr && b->pyr_valid && b->pyr) {
        const uint32_t la = svt_mcd_pyramid_levels((const McdPyramid*)a->pyr);
        const uint32_t lb = svt_mcd_pyramid_levels((const McdPyramid*)b->pyr);
        max_lvl           = la < lb ? la : lb;
    }

    const McdPlane* pa = mcd_coarse_luma_plane(a, max_lvl);
    const McdPlane* pb = mcd_coarse_luma_plane(b, max_lvl);
    if (!pa || !pb || !pa->data || !pb->data || pa->w != pb->w || pa->h != pb->h || pa->highbd != pb->highbd ||
        pa->w < 2u || pa->h < 2u) {
        return false;
    }

    const uint32_t bd     = a->bitdepth;
    const uint32_t pmax   = (1u << bd) - 1u;
    const double   scale8 = (double)pmax / 255.0;
    const uint32_t w      = pa->w;
    const uint32_t h      = pa->h;
    const uint32_t step_x = (w > 64u) ? ((w + 63u) / 64u) : 1u;
    const uint32_t step_y = (h > 64u) ? ((h + 63u) / 64u) : 1u;
    const uint32_t sw     = (w + step_x - 1u) / step_x;
    const uint32_t sh     = (h + step_y - 1u) / step_y;
    const bool     highbd = pa->highbd;

    if (sw < 2u || sh < 2u || sw > 64u || sh > 64u) {
        return false;
    }

    // Constant dark letterbox bar thresholds (scaled from 8-bit)
    const uint32_t bar_range = (uint32_t)(2.0 * scale8 + 0.5);
    const double   bar_diff  = 1.0 * scale8;
    const double   bar_luma  = 24.0 * scale8;

    uint16_t buf_a[64u * 64u];
    uint16_t buf_b[64u * 64u];
    uint32_t hist_a[32] = {0};
    uint32_t hist_b[32] = {0};
    uint32_t act_rows   = 0u;

    for (uint32_t y = 0u; y < h; y += step_y) {
        uint32_t  min_a = pmax, max_a = 0u, rsum_a = 0u;
        uint32_t  min_b = pmax, max_b = 0u, rsum_b = 0u;
        uint16_t* da = buf_a + (size_t)act_rows * sw;
        uint16_t* db = buf_b + (size_t)act_rows * sw;
        uint32_t  sx = 0u;

        if (!highbd) {
            const uint8_t* ra = (const uint8_t*)pa->data + (size_t)y * pa->stride;
            const uint8_t* rb = (const uint8_t*)pb->data + (size_t)y * pb->stride;
            for (uint32_t x = 0u; x < w; x += step_x, ++sx) {
                const uint32_t va = ra[x];
                const uint32_t vb = rb[x];
                da[sx]            = (uint16_t)va;
                db[sx]            = (uint16_t)vb;
                if (va < min_a) min_a = va;
                if (va > max_a) max_a = va;
                if (vb < min_b) min_b = vb;
                if (vb > max_b) max_b = vb;
                rsum_a += va;
                rsum_b += vb;
            }
        } else {
            const uint16_t* ra = (const uint16_t*)pa->data + (size_t)y * pa->stride;
            const uint16_t* rb = (const uint16_t*)pb->data + (size_t)y * pb->stride;
            for (uint32_t x = 0u; x < w; x += step_x, ++sx) {
                const uint32_t va = ra[x] <= pmax ? ra[x] : pmax;
                const uint32_t vb = rb[x] <= pmax ? rb[x] : pmax;
                da[sx]            = (uint16_t)va;
                db[sx]            = (uint16_t)vb;
                if (va < min_a) min_a = va;
                if (va > max_a) max_a = va;
                if (vb < min_b) min_b = vb;
                if (vb > max_b) max_b = vb;
                rsum_a += va;
                rsum_b += vb;
            }
        }

        const double rmean_a = (double)rsum_a / (double)sw;
        const double rmean_b = (double)rsum_b / (double)sw;
        if ((max_a - min_a) <= bar_range && (max_b - min_b) <= bar_range && fabs(rmean_a - rmean_b) <= bar_diff &&
            rmean_a < bar_luma && rmean_b < bar_luma) {
            continue; // skip constant dark letterbox row
        }

        for (uint32_t i = 0u; i < sw; ++i) {
            ++hist_a[((uint32_t)da[i] * 32u) >> bd];
            ++hist_b[((uint32_t)db[i] * 32u) >> bd];
        }
        ++act_rows;
    }

    const uint32_t min_rows = sh < 4u ? sh : 4u;
    if (act_rows < min_rows) {
        return false;
    }

    const uint64_t act_cnt = (uint64_t)act_rows * sw;
    uint64_t       hdiff   = 0u;
    for (uint32_t i = 0u; i < 32u; ++i) {
        hdiff += (hist_a[i] >= hist_b[i]) ? (uint64_t)(hist_a[i] - hist_b[i]) : (uint64_t)(hist_b[i] - hist_a[i]);
    }
    const double hl1 = 0.5 * (double)hdiff / (double)act_cnt;

    // Coarse-to-fine global translation alignment so camera pans/shake do not trip SCD
    int32_t max_sx = (sw >= 12u) ? (int32_t)((sw - 4u) / 4u) : 0;
    int32_t max_sy = (act_rows >= 12u) ? (int32_t)((act_rows - 4u) / 4u) : 0;
    if (max_sx > 5) max_sx = 5;
    if (max_sy > 5) max_sy = 5;

    int32_t best_dx  = 0;
    int32_t best_dy  = 0;
    double  best_mad = mcd_coarse_shift_mad(buf_a, buf_b, sw, act_rows, 0, 0);

    if (max_sx > 0 || max_sy > 0) {
        for (int32_t dy = -max_sy; dy <= max_sy; dy += 2) {
            for (int32_t dx = -max_sx; dx <= max_sx; dx += 2) {
                if (dx == 0 && dy == 0) {
                    continue;
                }
                const double m = mcd_coarse_shift_mad(buf_a, buf_b, sw, act_rows, dx, dy);
                if (m < best_mad) {
                    best_mad = m;
                    best_dx  = dx;
                    best_dy  = dy;
                }
            }
        }
        const int32_t rdx0 = (best_dx - 1 < -max_sx) ? -max_sx : (best_dx - 1);
        const int32_t rdx1 = (best_dx + 1 > max_sx) ? max_sx : (best_dx + 1);
        const int32_t rdy0 = (best_dy - 1 < -max_sy) ? -max_sy : (best_dy - 1);
        const int32_t rdy1 = (best_dy + 1 > max_sy) ? max_sy : (best_dy + 1);
        for (int32_t dy = rdy0; dy <= rdy1; ++dy) {
            for (int32_t dx = rdx0; dx <= rdx1; ++dx) {
                if (dx == best_dx && dy == best_dy) {
                    continue;
                }
                const double m = mcd_coarse_shift_mad(buf_a, buf_b, sw, act_rows, dx, dy);
                if (m < best_mad) {
                    best_mad = m;
                    best_dx  = dx;
                    best_dy  = dy;
                }
            }
        }
    }

    const uint32_t ax0 = (best_dx < 0) ? (uint32_t)(-best_dx) : 0u;
    const uint32_t bx0 = (best_dx > 0) ? (uint32_t)best_dx : 0u;
    const uint32_t ay0 = (best_dy < 0) ? (uint32_t)(-best_dy) : 0u;
    const uint32_t by0 = (best_dy > 0) ? (uint32_t)best_dy : 0u;
    const uint32_t ow  = sw - (ax0 + bx0);
    const uint32_t oh  = act_rows - (ay0 + by0);
    if (ow == 0u || oh == 0u) {
        return false;
    }

    double sum_a = 0.0, sum_b = 0.0, sum_a2 = 0.0, sum_b2 = 0.0, sum_ab = 0.0;
    for (uint32_t y = 0u; y < oh; ++y) {
        const uint16_t* ra = buf_a + (size_t)(ay0 + y) * sw + ax0;
        const uint16_t* rb = buf_b + (size_t)(by0 + y) * sw + bx0;
        for (uint32_t x = 0u; x < ow; ++x) {
            const double da = (double)ra[x];
            const double db = (double)rb[x];
            sum_a += da;
            sum_b += db;
            sum_a2 += da * da;
            sum_b2 += db * db;
            sum_ab += da * db;
        }
    }

    const double inv_n  = 1.0 / (double)((uint64_t)ow * oh);
    const double mean_a = sum_a * inv_n;
    const double mean_b = sum_b * inv_n;
    const double var_a  = sum_a2 * inv_n - mean_a * mean_a;
    const double var_b  = sum_b2 * inv_n - mean_b * mean_b;
    const double sa     = var_a > 0.0 ? sqrt(var_a) : 0.0;
    const double sb     = var_b > 0.0 ? sqrt(var_b) : 0.0;
    const double cov    = sum_ab * inv_n - mean_a * mean_b;

    const double sigma_floor = 8.0 * scale8;
    double       sigma       = 0.5 * (sa + sb);
    if (sigma < sigma_floor) {
        sigma = sigma_floor;
    }
    const double nmad      = best_mad / sigma;
    const bool   ncc_valid = (sa > 2.0 * scale8 && sb > 2.0 * scale8);
    const double ncc       = ncc_valid ? (cov / (sa * sb)) : 1.0;

    if (ncc_valid && ncc < 0.45 && nmad > 0.75) {
        return true;
    }
    if (ncc_valid && ncc < 0.55 && nmad > 0.70 && hl1 > 0.25) {
        return true;
    }
    if (nmad > 0.95 && hl1 > 0.45) {
        return true;
    }
    return false;
}

static inline void mcd_mvu_normalise_weights(uint16_t* wsrc_out, uint16_t* wrefs, uint32_t n_refs) {
    int32_t wsrc = 256;
    int32_t wsum = 256 + 1;
    for (uint32_t r = 0; r < n_refs; ++r) {
        wsum += (int32_t)wrefs[r];
    }
    const double scale = 256.0 / (double)wsum;
    for (uint32_t r = 0; r < n_refs; ++r) {
        const int32_t w = (int32_t)((double)wrefs[r] * scale);
        wrefs[r]        = (uint16_t)w;
        wsrc -= w;
    }
    *wsrc_out = (uint16_t)(wsrc < 0 ? 0 : wsrc);
}

static int16_t* mcd_build_overlap_windows(uint32_t nx, uint32_t ny, uint32_t ox, uint32_t oy) {
    const size_t size = (size_t)nx * ny;
    int16_t*     wins = (int16_t*)malloc(size * 9u * sizeof(int16_t));
    float*       wx   = (float*)malloc((size_t)nx * 3u * sizeof(float));
    float*       wy   = (float*)malloc((size_t)ny * 3u * sizeof(float));
    if (!wins || !wx || !wy) {
        free(wins);
        free(wx);
        free(wy);
        return NULL;
    }

    float* wx_mid   = wx;
    float* wx_first = wx + nx;
    float* wx_last  = wx + 2u * nx;
    for (uint32_t i = 0; i < ox; ++i) {
        const float c = cosf((float)MCD_PI * ((float)i - (float)ox + 0.5f) / (float)(ox * 2u));
        wx_mid[i]     = c * c;
        wx_first[i]   = 1.0f;
        wx_last[i]    = wx_mid[i];
    }
    for (uint32_t i = ox; i < nx - ox; ++i) {
        wx_mid[i]   = 1.0f;
        wx_first[i] = 1.0f;
        wx_last[i]  = 1.0f;
    }
    for (uint32_t i = nx - ox; i < nx; ++i) {
        const float c = cosf((float)MCD_PI * ((float)i - (float)nx + (float)ox + 0.5f) / (float)(ox * 2u));
        wx_mid[i]     = c * c;
        wx_first[i]   = wx_mid[i];
        wx_last[i]    = 1.0f;
    }

    float* wy_mid   = wy;
    float* wy_first = wy + ny;
    float* wy_last  = wy + 2u * ny;
    for (uint32_t i = 0; i < oy; ++i) {
        const float c = cosf((float)MCD_PI * ((float)i - (float)oy + 0.5f) / (float)(oy * 2u));
        wy_mid[i]     = c * c;
        wy_first[i]   = 1.0f;
        wy_last[i]    = wy_mid[i];
    }
    for (uint32_t i = oy; i < ny - oy; ++i) {
        wy_mid[i]   = 1.0f;
        wy_first[i] = 1.0f;
        wy_last[i]  = 1.0f;
    }
    for (uint32_t i = ny - oy; i < ny; ++i) {
        const float c = cosf((float)MCD_PI * ((float)i - (float)ny + (float)oy + 0.5f) / (float)(oy * 2u));
        wy_mid[i]     = c * c;
        wy_first[i]   = wy_mid[i];
        wy_last[i]    = 1.0f;
    }

    int16_t* w[9];
    for (int k = 0; k < 9; ++k) {
        w[k] = wins + (size_t)k * size;
    }
    for (uint32_t j = 0; j < ny; ++j) {
        for (uint32_t i = 0; i < nx; ++i) {
            const size_t idx = (size_t)j * nx + i;
            w[0][idx]        = (int16_t)(int)(wy_first[j] * wx_first[i] * 2048.0f + 0.5f);
            w[1][idx]        = (int16_t)(int)(wy_first[j] * wx_mid[i] * 2048.0f + 0.5f);
            w[2][idx]        = (int16_t)(int)(wy_first[j] * wx_last[i] * 2048.0f + 0.5f);
            w[3][idx]        = (int16_t)(int)(wy_mid[j] * wx_first[i] * 2048.0f + 0.5f);
            w[4][idx]        = (int16_t)(int)(wy_mid[j] * wx_mid[i] * 2048.0f + 0.5f);
            w[5][idx]        = (int16_t)(int)(wy_mid[j] * wx_last[i] * 2048.0f + 0.5f);
            w[6][idx]        = (int16_t)(int)(wy_last[j] * wx_first[i] * 2048.0f + 0.5f);
            w[7][idx]        = (int16_t)(int)(wy_last[j] * wx_mid[i] * 2048.0f + 0.5f);
            w[8][idx]        = (int16_t)(int)(wy_last[j] * wx_last[i] * 2048.0f + 0.5f);
        }
    }

    free(wx);
    free(wy);
    return wins;
}

int svt_mcd_overlap_cache_create(McdOverlapCache** out) {
    if (!out) {
        return MCD_ERR_PARAM;
    }
    *out               = NULL;
    McdOverlapCache* c = (McdOverlapCache*)calloc(1, sizeof(*c));
    if (!c) {
        return MCD_ERR_NOMEM;
    }
    c->mutex = svt_create_mutex();
    if (!c->mutex) {
        free(c);
        return MCD_ERR_NOMEM;
    }
    *out = c;
    return MCD_SUCCESS;
}

void svt_mcd_overlap_cache_destroy(McdOverlapCache** c) {
    if (!c || !*c) {
        return;
    }
    for (uint32_t i = 0; i < (*c)->count; ++i) {
        free((*c)->entries[i].wins);
    }
    if ((*c)->mutex) {
        svt_destroy_mutex((*c)->mutex);
    }
    free(*c);
    *c = NULL;
}

static const int16_t* mcd_overlap_cache_get(McdOverlapCache* c, uint32_t nx, uint32_t ny, uint32_t ox, uint32_t oy,
                                            int16_t** own_out) {
    *own_out = NULL;
    if (c) {
        svt_block_on_mutex(c->mutex);
        for (uint32_t i = 0; i < c->count; ++i) {
            const McdOverlapEntry* e = &c->entries[i];
            if (e->nx == nx && e->ny == ny && e->ox == ox && e->oy == oy) {
                const int16_t* w = e->wins;
                svt_release_mutex(c->mutex);
                return w;
            }
        }
        svt_release_mutex(c->mutex);
    }

    int16_t* built = mcd_build_overlap_windows(nx, ny, ox, oy);
    if (!built) {
        return NULL;
    }
    if (c) {
        svt_block_on_mutex(c->mutex);
        for (uint32_t i = 0; i < c->count; ++i) {
            const McdOverlapEntry* e = &c->entries[i];
            if (e->nx == nx && e->ny == ny && e->ox == ox && e->oy == oy) {
                const int16_t* w = e->wins;
                svt_release_mutex(c->mutex);
                free(built);
                return w;
            }
        }
        if (c->count < MCD_OV_CACHE_SLOTS) {
            McdOverlapEntry* e = &c->entries[c->count++];
            e->nx              = nx;
            e->ny              = ny;
            e->ox              = ox;
            e->oy              = oy;
            e->wins            = built;
            svt_release_mutex(c->mutex);
            return built;
        }
        svt_release_mutex(c->mutex);
    }
    *own_out = built;
    return built;
}

static void mcd_copy_plane(const McdPlane* sp, McdPlane* dp) {
    if (sp->data == dp->data && sp->stride == dp->stride) {
        return;
    }
    const size_t   esz = sp->highbd ? sizeof(uint16_t) : sizeof(uint8_t);
    const uint8_t* s   = (const uint8_t*)sp->data;
    uint8_t*       d   = (uint8_t*)dp->data;
    for (uint32_t y = 0; y < sp->h; ++y) {
        memcpy(d + (size_t)y * dp->stride * esz, s + (size_t)y * sp->stride * esz, (size_t)sp->w * esz);
    }
}

static void mcd_limit_copy_u8(uint8_t* dst, int32_t dst_stride, const uint8_t* tmp, int32_t tmp_stride,
                              const uint8_t* src, int32_t src_stride, uint32_t bw, uint32_t bh, uint32_t pmax,
                              int32_t lim) {
    for (uint32_t y = 0; y < bh; ++y) {
        uint8_t*       drow = dst + (ptrdiff_t)y * dst_stride;
        const uint8_t* trow = tmp + (ptrdiff_t)y * tmp_stride;
        if (lim < 0) {
            memcpy(drow, trow, bw);
        } else {
            const uint8_t* srow = src + (ptrdiff_t)y * src_stride;
            for (uint32_t x = 0; x < bw; ++x) {
                int32_t       v  = (int32_t)trow[x];
                const int32_t s  = (int32_t)srow[x];
                const int32_t lo = (s > lim) ? (s - lim) : 0;
                const int32_t hi = (s + lim < (int32_t)pmax) ? (s + lim) : (int32_t)pmax;
                if (v < lo) v = lo;
                else if (v > hi) v = hi;
                drow[x] = (uint8_t)v;
            }
        }
    }
}

static void mcd_limit_copy_u16(uint16_t* dst, int32_t dst_stride, const uint16_t* tmp, int32_t tmp_stride,
                               const uint16_t* src, int32_t src_stride, uint32_t bw, uint32_t bh, uint32_t pmax,
                               int32_t lim) {
    for (uint32_t y = 0; y < bh; ++y) {
        uint16_t*       drow = dst + (ptrdiff_t)y * dst_stride;
        const uint16_t* trow = tmp + (ptrdiff_t)y * tmp_stride;
        if (lim < 0) {
            memcpy(drow, trow, (size_t)bw * sizeof(uint16_t));
        } else {
            const uint16_t* srow = src + (ptrdiff_t)y * src_stride;
            for (uint32_t x = 0; x < bw; ++x) {
                int32_t       v  = (int32_t)trow[x];
                const int32_t s  = (int32_t)srow[x];
                const int32_t lo = (s > lim) ? (s - lim) : 0;
                const int32_t hi = (s + lim < (int32_t)pmax) ? (s + lim) : (int32_t)pmax;
                if (v < lo) v = lo;
                else if (v > hi) v = hi;
                drow[x] = (uint16_t)v;
            }
        }
    }
}

typedef struct McdWeightJobCtx {
    uint16_t*                 out;
    const McdMeResult* const* results;
    const bool*               ref_sc;
    const int64_t*            thsad_r_p;
    double                    thscd_scale;
    uint32_t                  n_refs;
    uint32_t                  n_weights;
} McdWeightJobCtx;

static void mcd_compute_weights_range(void* ctx_ptr, uint32_t start, uint32_t end, uint32_t worker_id) {
    (void)worker_id;
    const McdWeightJobCtx* ctx       = (const McdWeightJobCtx*)ctx_ptr;
    const uint32_t         n_refs    = ctx->n_refs;
    const uint32_t         n_weights = ctx->n_weights;
    uint16_t*              out       = ctx->out + (size_t)start * n_weights;
    for (uint32_t b = start; b < end; ++b, out += n_weights) {
        for (uint32_t r = 0; r < n_refs; ++r) {
            const McdMeResult* g = ctx->results[r];
            if (ctx->ref_sc[r]) {
                out[1u + r] = 0u;
            } else {
                const McdVector* v    = &g->vecs[b];
                int64_t          bsad = v->sad;
                if (bsad == 0 && v->sad_norm > 0) {
                    bsad = (int64_t)((double)v->sad_norm * ctx->thscd_scale + 0.5);
                }
                out[1u + r] = mcd_mvu_degrain_weight(ctx->thsad_r_p[r], bsad);
            }
        }
        mcd_mvu_normalise_weights(&out[0], out + 1u, n_refs);
    }
}

typedef struct McdDegrainPlaneCtx {
    const McdPlane* sp;
    McdPlane*       dp;
    const uint16_t* wtable;
    const int16_t*  over_win;
    uint32_t        ssx, ssy;
    uint32_t        bw_p, bh_p, ox_p, oy_p;
    uint32_t        step_x_p, step_y_p, step_x_l, step_y_l;
    uint32_t        strip_stride;
    uint32_t        active_nby;
    int32_t         lim_p;
} McdDegrainPlaneCtx;

typedef struct McdDegrainStripe {
    uint32_t p;
    uint32_t by_start;
    uint32_t by_end;
} McdDegrainStripe;

typedef struct McdDegrainShared {
    const McdFrame*           center;
    const McdMeResult* const* results;
    const McdPelView        (*ref_views)[MCD_MAX_PLANES];
    const uint32_t*           ref_pel_val;
    const uint32_t*           ref_lpel;
    const uint32_t*           ref_vpel;
    const McdDegrainPlaneCtx* planes;
    const McdDegrainStripe*   stripes;
    uint32_t                  n_refs;
    uint32_t                  n_weights;
    uint32_t                  blk_w;
    uint32_t                  blk_h;
    uint32_t                  nbx;
    uint32_t                  nby;
    uint32_t                  pmax;
    bool                      highbd;
    size_t                    esz;
    size_t                    acc_esz;
    McdBufPool*               buf_pool;
    int                       err;
} McdDegrainShared;

static inline uint32_t mcd_compact_refs(const McdDegrainShared* sh, uint32_t p, size_t bidx, uint32_t x0_l,
                                        uint32_t y0_l, uint32_t valid_w, uint32_t valid_h, uint32_t ssx, uint32_t ssy,
                                        const uint16_t* w, const void** act_ptrs, int32_t* act_strides, uint16_t* act_w) {
    uint32_t n_act = 0u;
    for (uint32_t r = 0; r < sh->n_refs; ++r) {
        if (!w[1u + r]) {
            continue;
        }
        const McdVector*  v  = &sh->results[r]->vecs[bidx];
        const int32_t     vx = (sh->ref_vpel[r] == sh->ref_pel_val[r])
            ? v->x
            : (v->x * (int32_t)sh->ref_pel_val[r]) / (int32_t)sh->ref_vpel[r];
        const int32_t     vy = (sh->ref_vpel[r] == sh->ref_pel_val[r])
            ? v->y
            : (v->y * (int32_t)sh->ref_pel_val[r]) / (int32_t)sh->ref_vpel[r];
        const int32_t     fx = mcd_floor_shr(((int32_t)x0_l << sh->ref_lpel[r]) + vx, ssx);
        const int32_t     fy = mcd_floor_shr(((int32_t)y0_l << sh->ref_lpel[r]) + vy, ssy);
        const McdPelView* pv = &sh->ref_views[r][p];
        act_ptrs[n_act]      = mcd_pelview_locate(pv, fx, fy, valid_w, valid_h, pv->hpad, pv->vpad, &act_strides[n_act]);
        act_w[n_act]         = w[1u + r];
        ++n_act;
    }
    return n_act;
}

static void mcd_degrain_overlap_block_row(const McdDegrainShared* sh, const McdDegrainPlaneCtx* pc, uint32_t by,
                                          void* tmp_blk, void* strip) {
    const uint32_t nbx        = sh->nbx;
    const uint32_t nby        = sh->nby;
    const uint32_t y0_p       = by * pc->step_y_p;
    const uint32_t y0_l       = by * pc->step_y_l;
    const uint32_t valid_h    = mcd_minu(pc->bh_p, pc->sp->h - y0_p);
    const uint32_t wby        = (by == 0u) ? 0u : ((by == nby - 1u) ? 6u : 3u);
    const size_t   win_stride = (size_t)pc->bw_p * pc->bh_p;
    const uint32_t p          = (uint32_t)(pc - sh->planes);

    for (uint32_t bx = 0; bx < nbx; ++bx) {
        const uint32_t x0_p = bx * pc->step_x_p;
        if (x0_p >= pc->sp->w) {
            break;
        }
        const uint32_t  x0_l    = bx * pc->step_x_l;
        const uint32_t  valid_w = mcd_minu(pc->bw_p, pc->sp->w - x0_p);
        const uint32_t  wbx     = (bx == 0u) ? 0u : ((bx == nbx - 1u) ? 2u : 1u);
        const int16_t*  win_ptr = pc->over_win + (size_t)(wby + wbx) * win_stride;
        const size_t    bidx    = (size_t)by * nbx + bx;
        const uint16_t* w       = pc->wtable + bidx * sh->n_weights;

        const void* act_ptrs[MCD_MAX_REFS];
        int32_t     act_strides[MCD_MAX_REFS];
        uint16_t    act_w[MCD_MAX_REFS];
        const uint32_t n_act = mcd_compact_refs(
            sh, p, bidx, x0_l, y0_l, valid_w, valid_h, pc->ssx, pc->ssy, w, act_ptrs, act_strides, act_w);

        if (!sh->highbd) {
            const uint8_t* sptr = (const uint8_t*)pc->sp->data + (size_t)y0_p * pc->sp->stride + x0_p;
            if (n_act == 0u) {
                svt_mcd_simd_overlap_add_u8((uint16_t*)strip + x0_p,
                                            (int32_t)pc->strip_stride,
                                            sptr,
                                            (int32_t)pc->sp->stride,
                                            win_ptr,
                                            (int32_t)pc->bw_p,
                                            valid_w,
                                            valid_h);
            } else {
                svt_mcd_simd_degrain_blk_u8((uint8_t*)tmp_blk,
                                            (int32_t)pc->bw_p,
                                            sptr,
                                            (int32_t)pc->sp->stride,
                                            (const uint8_t* const*)act_ptrs,
                                            act_strides,
                                            n_act,
                                            w[0],
                                            act_w,
                                            valid_w,
                                            valid_h);
                svt_mcd_simd_overlap_add_u8((uint16_t*)strip + x0_p,
                                            (int32_t)pc->strip_stride,
                                            (const uint8_t*)tmp_blk,
                                            (int32_t)pc->bw_p,
                                            win_ptr,
                                            (int32_t)pc->bw_p,
                                            valid_w,
                                            valid_h);
            }
        } else {
            const uint16_t* sptr = (const uint16_t*)pc->sp->data + (size_t)y0_p * pc->sp->stride + x0_p;
            if (n_act == 0u) {
                svt_mcd_simd_overlap_add_u16((uint32_t*)strip + x0_p,
                                             (int32_t)pc->strip_stride,
                                             sptr,
                                             (int32_t)pc->sp->stride,
                                             win_ptr,
                                             (int32_t)pc->bw_p,
                                             valid_w,
                                             valid_h);
            } else {
                svt_mcd_simd_degrain_blk_u16((uint16_t*)tmp_blk,
                                             (int32_t)pc->bw_p,
                                             sptr,
                                             (int32_t)pc->sp->stride,
                                             (const uint16_t* const*)act_ptrs,
                                             act_strides,
                                             n_act,
                                             w[0],
                                             act_w,
                                             valid_w,
                                             valid_h);
                svt_mcd_simd_overlap_add_u16((uint32_t*)strip + x0_p,
                                             (int32_t)pc->strip_stride,
                                             (const uint16_t*)tmp_blk,
                                             (int32_t)pc->bw_p,
                                             win_ptr,
                                             (int32_t)pc->bw_p,
                                             valid_w,
                                             valid_h);
            }
        }
    }
}

static void mcd_degrain_stripe_job(void* ctx_ptr, uint32_t start, uint32_t end, uint32_t worker_id) {
    (void)worker_id;
    McdDegrainShared* sh = (McdDegrainShared*)ctx_ptr;
    uint8_t           tmp_stack[8192];
    const size_t      tmp_bytes = (size_t)sh->blk_w * sh->blk_h * sh->esz;
    void*             tmp_heap  = NULL;
    void*             tmp_blk   = tmp_stack;
    if (tmp_bytes > sizeof(tmp_stack)) {
        tmp_heap = svt_mcd_buf_pool_acquire(sh->buf_pool, tmp_bytes);
        if (!tmp_heap) {
            sh->err = MCD_ERR_NOMEM;
            return;
        }
        tmp_blk = tmp_heap;
    }

    void*  strip     = NULL;
    size_t strip_cap = 0;

    for (uint32_t si = start; si < end; ++si) {
        const McdDegrainStripe*   st = &sh->stripes[si];
        const McdDegrainPlaneCtx* pc = &sh->planes[st->p];

        if (pc->ox_p == 0u && pc->oy_p == 0u) {
            for (uint32_t by = st->by_start; by < st->by_end; ++by) {
                const uint32_t y0_p    = by * pc->step_y_p;
                const uint32_t y0_l    = by * pc->step_y_l;
                const uint32_t valid_h = mcd_minu(pc->bh_p, pc->sp->h - y0_p);

                for (uint32_t bx = 0; bx < sh->nbx; ++bx) {
                    const uint32_t x0_p = bx * pc->step_x_p;
                    if (x0_p >= pc->sp->w) {
                        break;
                    }
                    const uint32_t  x0_l    = bx * pc->step_x_l;
                    const uint32_t  valid_w = mcd_minu(pc->bw_p, pc->sp->w - x0_p);
                    const size_t    bidx    = (size_t)by * sh->nbx + bx;
                    const uint16_t* w       = pc->wtable + bidx * sh->n_weights;

                    const void* act_ptrs[MCD_MAX_REFS];
                    int32_t     act_strides[MCD_MAX_REFS];
                    uint16_t    act_w[MCD_MAX_REFS];
                    const uint32_t n_act = mcd_compact_refs(
                        sh, st->p, bidx, x0_l, y0_l, valid_w, valid_h, pc->ssx, pc->ssy, w, act_ptrs, act_strides, act_w);

                    if (!sh->highbd) {
                        const uint8_t* sptr = (const uint8_t*)pc->sp->data + (size_t)y0_p * pc->sp->stride + x0_p;
                        uint8_t*       dptr = (uint8_t*)pc->dp->data + (size_t)y0_p * pc->dp->stride + x0_p;
                        if (n_act == 0u) {
                            for (uint32_t y = 0; y < valid_h; ++y) {
                                memcpy(dptr + (size_t)y * pc->dp->stride, sptr + (size_t)y * pc->sp->stride, valid_w);
                            }
                        } else if (pc->lim_p < 0) {
                            svt_mcd_simd_degrain_blk_u8(dptr,
                                                        (int32_t)pc->dp->stride,
                                                        sptr,
                                                        (int32_t)pc->sp->stride,
                                                        (const uint8_t* const*)act_ptrs,
                                                        act_strides,
                                                        n_act,
                                                        w[0],
                                                        act_w,
                                                        valid_w,
                                                        valid_h);
                        } else {
                            svt_mcd_simd_degrain_blk_u8((uint8_t*)tmp_blk,
                                                        (int32_t)pc->bw_p,
                                                        sptr,
                                                        (int32_t)pc->sp->stride,
                                                        (const uint8_t* const*)act_ptrs,
                                                        act_strides,
                                                        n_act,
                                                        w[0],
                                                        act_w,
                                                        valid_w,
                                                        valid_h);
                            mcd_limit_copy_u8(dptr,
                                              (int32_t)pc->dp->stride,
                                              (const uint8_t*)tmp_blk,
                                              (int32_t)pc->bw_p,
                                              sptr,
                                              (int32_t)pc->sp->stride,
                                              valid_w,
                                              valid_h,
                                              sh->pmax,
                                              pc->lim_p);
                        }
                    } else {
                        const uint16_t* sptr = (const uint16_t*)pc->sp->data + (size_t)y0_p * pc->sp->stride + x0_p;
                        uint16_t*       dptr = (uint16_t*)pc->dp->data + (size_t)y0_p * pc->dp->stride + x0_p;
                        if (n_act == 0u) {
                            for (uint32_t y = 0; y < valid_h; ++y) {
                                memcpy(dptr + (size_t)y * pc->dp->stride,
                                       sptr + (size_t)y * pc->sp->stride,
                                       (size_t)valid_w * sizeof(uint16_t));
                            }
                        } else if (pc->lim_p < 0) {
                            svt_mcd_simd_degrain_blk_u16(dptr,
                                                         (int32_t)pc->dp->stride,
                                                         sptr,
                                                         (int32_t)pc->sp->stride,
                                                         (const uint16_t* const*)act_ptrs,
                                                         act_strides,
                                                         n_act,
                                                         w[0],
                                                         act_w,
                                                         valid_w,
                                                         valid_h);
                        } else {
                            svt_mcd_simd_degrain_blk_u16((uint16_t*)tmp_blk,
                                                         (int32_t)pc->bw_p,
                                                         sptr,
                                                         (int32_t)pc->sp->stride,
                                                         (const uint16_t* const*)act_ptrs,
                                                         act_strides,
                                                         n_act,
                                                         w[0],
                                                         act_w,
                                                         valid_w,
                                                         valid_h);
                            mcd_limit_copy_u16(dptr,
                                               (int32_t)pc->dp->stride,
                                               (const uint16_t*)tmp_blk,
                                               (int32_t)pc->bw_p,
                                               sptr,
                                               (int32_t)pc->sp->stride,
                                               valid_w,
                                               valid_h,
                                               sh->pmax,
                                               pc->lim_p);
                        }
                    }
                }
            }
        } else {
            const size_t need_strip = (size_t)pc->strip_stride * pc->bh_p * sh->acc_esz;
            if (need_strip > strip_cap) {
                svt_mcd_buf_pool_release(sh->buf_pool, strip);
                strip = svt_mcd_buf_pool_acquire(sh->buf_pool, need_strip);
                if (!strip) {
                    sh->err = MCD_ERR_NOMEM;
                    break;
                }
                strip_cap = need_strip;
            }
            memset(strip, 0, need_strip);

            if (st->by_start > 0u && pc->oy_p > 0u) {
                const uint32_t seed_rows = (pc->oy_p + pc->step_y_p - 1u) / pc->step_y_p;
                const uint32_t s_start   = (st->by_start > seed_rows) ? (st->by_start - seed_rows) : 0u;
                for (uint32_t sby = s_start; sby < st->by_start; ++sby) {
                    if (sby > s_start) {
                        memset((uint8_t*)strip + (size_t)pc->oy_p * pc->strip_stride * sh->acc_esz,
                               0,
                               (size_t)pc->step_y_p * pc->strip_stride * sh->acc_esz);
                    }
                    mcd_degrain_overlap_block_row(sh, pc, sby, tmp_blk, strip);
                    memmove(strip,
                            (const uint8_t*)strip + (size_t)pc->step_y_p * pc->strip_stride * sh->acc_esz,
                            (size_t)pc->oy_p * pc->strip_stride * sh->acc_esz);
                }
                memset((uint8_t*)strip + (size_t)pc->oy_p * pc->strip_stride * sh->acc_esz,
                       0,
                       (size_t)pc->step_y_p * pc->strip_stride * sh->acc_esz);
            }

            for (uint32_t by = st->by_start; by < st->by_end; ++by) {
                const uint32_t y0_p = by * pc->step_y_p;
                if (by > st->by_start) {
                    memset((uint8_t*)strip + (size_t)pc->oy_p * pc->strip_stride * sh->acc_esz,
                           0,
                           (size_t)pc->step_y_p * pc->strip_stride * sh->acc_esz);
                }
                mcd_degrain_overlap_block_row(sh, pc, by, tmp_blk, strip);

                const uint32_t rows_out = (by == sh->nby - 1u) ? pc->bh_p : pc->step_y_p;
                const uint32_t out_h    = mcd_minu(rows_out, pc->sp->h - y0_p);
                for (uint32_t ry = 0; ry < out_h; ++ry) {
                    const uint32_t y = y0_p + ry;
                    if (!sh->highbd) {
                        svt_mcd_simd_to_pixels_u8((uint8_t*)pc->dp->data + (size_t)y * pc->dp->stride,
                                                  (const uint16_t*)strip + (size_t)ry * pc->strip_stride,
                                                  (const uint8_t*)pc->sp->data + (size_t)y * pc->sp->stride,
                                                  pc->sp->w,
                                                  sh->pmax,
                                                  pc->lim_p);
                    } else {
                        svt_mcd_simd_to_pixels_u16((uint16_t*)pc->dp->data + (size_t)y * pc->dp->stride,
                                                   (const uint32_t*)strip + (size_t)ry * pc->strip_stride,
                                                   (const uint16_t*)pc->sp->data + (size_t)y * pc->sp->stride,
                                                   pc->sp->w,
                                                   sh->pmax,
                                                   pc->lim_p);
                    }
                }

                if (by + 1u < st->by_end && pc->oy_p > 0u) {
                    memmove(strip,
                            (const uint8_t*)strip + (size_t)pc->step_y_p * pc->strip_stride * sh->acc_esz,
                            (size_t)pc->oy_p * pc->strip_stride * sh->acc_esz);
                }
            }
        }
    }

    svt_mcd_buf_pool_release(sh->buf_pool, strip);
    svt_mcd_buf_pool_release(sh->buf_pool, tmp_heap);
}

int svt_mcd_degrain_frame_cfg_ex(const McdFrame* center, const McdFrame* const* refs, const McdMeResult* const* results,
                                 const int32_t* ref_deltas, uint32_t n_refs, const McdDegrainCfg* dcfg,
                                 McdOverlapCache* ov_cache, McdDegrainScratch* scratch, McdBufPool* buf_pool,
                                 McdPool* workers, McdPlane* dst_planes) {
    uint32_t       blk_w = 0, blk_h = 0, ov_x = 0, ov_y = 0, nbx = 0, nby = 0;
    uint16_t*      weights[MCD_MAX_PLANES]      = {NULL, NULL, NULL};
    uint16_t*      weights_own[MCD_MAX_PLANES]  = {NULL, NULL, NULL};
    int16_t*       over_win_own[MCD_MAX_PLANES] = {NULL, NULL, NULL};
    const int16_t* over_win[MCD_MAX_PLANES]     = {NULL, NULL, NULL};
    int            ret                          = MCD_SUCCESS;

    if (!center || !dcfg || !dst_planes || n_refs > MCD_MAX_REFS) {
        return MCD_ERR_PARAM;
    }
    if (n_refs != 0u && (!refs || !results)) {
        return MCD_ERR_PARAM;
    }

    const uint32_t n_planes = center->num_planes;
    if (n_planes != 1u && n_planes != 3u) {
        return MCD_ERR_PARAM;
    }
    const uint32_t bd = center->bitdepth;
    if (bd != 8u && bd != 10u && bd != 12u) {
        return MCD_ERR_PARAM;
    }
    if (center->x_ss > 1u || center->y_ss > 1u) {
        return MCD_ERR_PARAM;
    }
    const uint32_t pmax       = (1u << bd) - 1u;
    const bool     highbd     = (bd > 8u);
    const uint8_t  plane_mask = dcfg->plane_mask ? dcfg->plane_mask : 0x7u;

    for (uint32_t p = 0; p < n_planes; ++p) {
        const McdPlane* sp = &center->planes[p];
        const McdPlane* dp = &dst_planes[p];
        if (!sp->w || !sp->h || sp->stride < sp->w || !sp->data) {
            return MCD_ERR_PARAM;
        }
        if (dp->w != sp->w || dp->h != sp->h || dp->stride < dp->w || !dp->data) {
            return MCD_ERR_PARAM;
        }
        if (sp->highbd != highbd || dp->highbd != highbd) {
            return MCD_ERR_PARAM;
        }
    }

    if (n_refs == 0u) {
        for (uint32_t p = 0; p < n_planes; ++p) {
            mcd_copy_plane(&center->planes[p], &dst_planes[p]);
        }
        return MCD_SUCCESS;
    }

    for (uint32_t i = 0; i < n_refs; ++i) {
        const McdFrame*    r = refs[i];
        const McdMeResult* g = results[i];
        if (!r || !g || !r->pel_valid || !r->pel || !g->vecs) {
            return MCD_ERR_PARAM;
        }
        if (r->num_planes != n_planes || r->bitdepth != bd || r->x_ss != center->x_ss || r->y_ss != center->y_ss) {
            return MCD_ERR_PARAM;
        }
        for (uint32_t p = 0; p < n_planes; ++p) {
            const McdPlane* sp = &center->planes[p];
            const McdPlane* rp = &r->planes[p];
            if (rp->w != sp->w || rp->h != sp->h || rp->stride < rp->w || !rp->data || rp->highbd != highbd) {
                return MCD_ERR_PARAM;
            }
        }
        const uint32_t g_ov_y = g->overlap_v;
        if (i == 0u) {
            blk_w = g->blk_w;
            blk_h = g->blk_h;
            ov_x  = g->overlap;
            ov_y  = g_ov_y;
            nbx   = g->n_blks_x;
            nby   = g->n_blks_y;
            if (!blk_w || !blk_h || !nbx || !nby || ov_x >= blk_w || ov_y >= blk_h) {
                return MCD_ERR_PARAM;
            }
            if (n_planes == 3u &&
                ((ov_x & ((1u << center->x_ss) - 1u)) != 0 || (ov_y & ((1u << center->y_ss) - 1u)) != 0)) {
                return MCD_ERR_PARAM;
            }
            const uint32_t step_w = blk_w - ov_x;
            const uint32_t step_h = blk_h - ov_y;
            if ((uint64_t)(nbx - 1u) * step_w + blk_w < center->planes[0].w ||
                (uint64_t)(nby - 1u) * step_h + blk_h < center->planes[0].h) {
                return MCD_ERR_PARAM;
            }
        } else {
            if (g->blk_w != blk_w || g->blk_h != blk_h || g->overlap != ov_x || g_ov_y != ov_y || g->n_blks_x != nbx ||
                g->n_blks_y != nby || g->chroma != results[0]->chroma) {
                return MCD_ERR_PARAM;
            }
        }
    }

    const bool     chroma_sad = results[0]->chroma && (n_planes == 3u);
    const uint32_t sad_bd     = (results[0]->sad_bitdepth >= 8u && results[0]->sad_bitdepth <= 12u) ? results[0]->sad_bitdepth : bd;
    const uint32_t sad_pmax   = (1u << sad_bd) - 1u;
    const double   thscd_scale =
        ((double)blk_w * (double)blk_h / 64.0) *
        (chroma_sad ? (1.0 + 2.0 / (double)((1u << center->x_ss) * (1u << center->y_ss))) : 1.0) *
        ((double)sad_pmax / 255.0);

    int64_t thsad_r[MCD_MAX_REFS][3];
    for (uint32_t p = 0; p < 3u; ++p) {
        const int64_t t1 = (int64_t)((double)dcfg->thsad[p] * thscd_scale + 0.5);
        const int64_t t2 = (int64_t)((double)(dcfg->has_thsad2 ? dcfg->thsad2[p] : dcfg->thsad[p]) * thscd_scale + 0.5);
        for (uint32_t r = 0; r < n_refs; ++r) {
            const int32_t d = ref_deltas ? (ref_deltas[r] < 0 ? -ref_deltas[r] : ref_deltas[r]) : (int32_t)(r / 2u + 1u);
            thsad_r[r][p]   = mcd_interp_thsad(t1, t2, d, (int32_t)dcfg->tr);
        }
    }

    bool ref_sc[MCD_MAX_REFS];
    for (uint32_t r = 0; r < n_refs; ++r) {
        ref_sc[r] = mcd_mvu_is_scene_change(results[r], dcfg->thscd1, dcfg->thscd2, thscd_scale);
    }

    uint32_t       weight_set[3] = {0, 0, 0};
    const uint32_t n_weights     = n_refs + 1u;
    const size_t   n_blks        = (size_t)nbx * nby;
    for (uint32_t p = 0; p < n_planes; ++p) {
        if (!(plane_mask & (1u << p))) {
            continue;
        }
        weight_set[p] = p;
        for (uint32_t q = 0; q < p; ++q) {
            if (!(plane_mask & (1u << q))) {
                continue;
            }
            bool same = true;
            for (uint32_t r = 0; r < n_refs; ++r) {
                if (thsad_r[r][q] != thsad_r[r][p]) {
                    same = false;
                    break;
                }
            }
            if (same) {
                weight_set[p] = weight_set[q];
                break;
            }
        }
        if (weight_set[p] == p) {
            const size_t wbytes = n_blks * n_weights * sizeof(uint16_t);
            if (scratch) {
                if (wbytes > scratch->weights_cap[p]) {
                    uint16_t* grown = (uint16_t*)realloc(scratch->weights[p], wbytes);
                    if (!grown) {
                        ret = MCD_ERR_NOMEM;
                        goto cleanup;
                    }
                    scratch->weights[p]     = grown;
                    scratch->weights_cap[p] = wbytes;
                }
                weights[p] = scratch->weights[p];
            } else {
                weights_own[p] = (uint16_t*)malloc(wbytes);
                if (!weights_own[p]) {
                    ret = MCD_ERR_NOMEM;
                    goto cleanup;
                }
                weights[p] = weights_own[p];
            }
            int64_t thsad_r_p_buf[MCD_MAX_REFS];
            for (uint32_t r = 0; r < n_refs; ++r) {
                thsad_r_p_buf[r] = thsad_r[r][p];
            }
            McdWeightJobCtx wctx = {
                weights[p],
                results,
                ref_sc,
                thsad_r_p_buf,
                thscd_scale,
                n_refs,
                n_weights,
            };
            if (workers && n_blks >= 8192u && svt_mcd_pool_num_threads(workers) > 0u) {
                svt_mcd_pool_parallel_for(workers, (uint32_t)n_blks, 1024u, mcd_compute_weights_range, &wctx);
            } else {
                mcd_compute_weights_range(&wctx, 0u, (uint32_t)n_blks, 0u);
            }
        }
    }

    const size_t esz     = highbd ? sizeof(uint16_t) : sizeof(uint8_t);
    const size_t acc_esz = highbd ? sizeof(uint32_t) : sizeof(uint16_t);

    uint32_t   ref_pel_val[MCD_MAX_REFS];
    uint32_t   ref_lpel[MCD_MAX_REFS];
    uint32_t   ref_vpel[MCD_MAX_REFS];
    McdPelView ref_views[MCD_MAX_REFS][MCD_MAX_PLANES];
    for (uint32_t r = 0; r < n_refs; ++r) {
        const McdPelSet* ps = (const McdPelSet*)refs[r]->pel;
        ref_pel_val[r]      = svt_mcd_pelset_pel(ps);
        ref_lpel[r]         = (ref_pel_val[r] == 1u) ? 0u : ((ref_pel_val[r] == 2u) ? 1u : 2u);
        ref_vpel[r] =
            (results[r]->pel == 1u || results[r]->pel == 2u || results[r]->pel == 4u) ? results[r]->pel : ref_pel_val[r];
        for (uint32_t p = 0; p < n_planes; ++p) {
            svt_mcd_pelset_get_view(ps, p, &ref_views[r][p]);
        }
    }

    McdDegrainPlaneCtx pctx[MCD_MAX_PLANES];
    memset(pctx, 0, sizeof(pctx));
    uint32_t active_planes[MCD_MAX_PLANES];
    uint32_t n_act_p = 0u;

    for (uint32_t p = 0; p < n_planes; ++p) {
        const McdPlane* sp = &center->planes[p];
        McdPlane*       dp = &dst_planes[p];

        if (!(plane_mask & (1u << p))) {
            mcd_copy_plane(sp, dp);
            continue;
        }

        const uint32_t ssx      = p ? center->x_ss : 0u;
        const uint32_t ssy      = p ? center->y_ss : 0u;
        const uint32_t bw_p     = (blk_w >> ssx) > 0u ? (blk_w >> ssx) : 1u;
        const uint32_t bh_p     = (blk_h >> ssy) > 0u ? (blk_h >> ssy) : 1u;
        const uint32_t ox_p     = (nbx > 1u) ? (ov_x >> ssx) : 0u;
        const uint32_t oy_p     = (nby > 1u) ? (ov_y >> ssy) : 0u;
        const uint32_t step_x_p = bw_p - ox_p;
        const uint32_t step_y_p = bh_p - oy_p;

        int32_t lim_p = -1;
        if (dcfg->has_limit[p]) {
            const double scale = dcfg->full_range ? ((double)pmax / 255.0) : (double)(1u << (bd - 8u));
            lim_p              = mcd_round_even((double)dcfg->limit[p] * scale);
            if (lim_p < 0) {
                lim_p = 0;
            } else if (lim_p >= (int32_t)pmax) {
                lim_p = -1;
            }
        }

        if (ox_p > 0u || oy_p > 0u) {
            if (p == 2u && over_win[1]) {
                over_win[2] = over_win[1];
            } else {
                over_win[p] = mcd_overlap_cache_get(ov_cache, bw_p, bh_p, ox_p, oy_p, &over_win_own[p]);
                if (!over_win[p]) {
                    ret = MCD_ERR_NOMEM;
                    goto cleanup;
                }
            }
        }

        uint32_t active_nby = 0u;
        while (active_nby < nby && active_nby * step_y_p < sp->h) {
            ++active_nby;
        }
        if (active_nby == 0u) {
            continue;
        }

        pctx[p].sp           = sp;
        pctx[p].dp           = dp;
        pctx[p].wtable       = weights[weight_set[p]];
        pctx[p].over_win     = over_win[p];
        pctx[p].ssx          = ssx;
        pctx[p].ssy          = ssy;
        pctx[p].bw_p         = bw_p;
        pctx[p].bh_p         = bh_p;
        pctx[p].ox_p         = ox_p;
        pctx[p].oy_p         = oy_p;
        pctx[p].step_x_p     = step_x_p;
        pctx[p].step_y_p     = step_y_p;
        pctx[p].step_x_l     = blk_w - ov_x;
        pctx[p].step_y_l     = blk_h - ov_y;
        pctx[p].strip_stride = ((sp->w + bw_p + 15u) & ~15u);
        pctx[p].active_nby   = active_nby;
        pctx[p].lim_p        = lim_p;
        active_planes[n_act_p++] = p;
    }

    if (n_act_p > 0u) {
        McdDegrainStripe stripes[64];
        uint32_t         n_stripes     = 0u;
        const uint32_t   nt            = workers ? svt_mcd_pool_num_threads(workers) : 1u;
        const uint32_t   act_frames    = svt_mcd_pool_active_frames(workers);
        const uint32_t   max_per_plane = 64u / n_act_p;

        for (uint32_t i = 0; i < n_act_p; ++i) {
            const uint32_t p          = active_planes[i];
            const uint32_t active_nby = pctx[p].active_nby;
            uint32_t       n_st       = 1u;
            if (workers && nt > 0u && act_frames < nt && active_nby >= 32u) {
                n_st = active_nby / 32u;
                if (n_st > nt) {
                    n_st = nt;
                }
                if (n_st > max_per_plane) {
                    n_st = max_per_plane;
                }
                if (n_st < 1u) {
                    n_st = 1u;
                }
            }
            for (uint32_t s = 0; s < n_st; ++s) {
                const uint32_t b0 = (uint32_t)(((uint64_t)s * active_nby) / n_st);
                const uint32_t b1 = (uint32_t)(((uint64_t)(s + 1u) * active_nby) / n_st);
                if (b1 > b0) {
                    stripes[n_stripes].p        = p;
                    stripes[n_stripes].by_start = b0;
                    stripes[n_stripes].by_end   = b1;
                    ++n_stripes;
                }
            }
        }

        McdDegrainShared sh = {
            center,
            results,
            ref_views,
            ref_pel_val,
            ref_lpel,
            ref_vpel,
            pctx,
            stripes,
            n_refs,
            n_weights,
            blk_w,
            blk_h,
            nbx,
            nby,
            pmax,
            highbd,
            esz,
            acc_esz,
            buf_pool,
            MCD_SUCCESS,
        };
        if (workers && n_stripes > 1u && nt > 0u && act_frames < nt) {
            svt_mcd_pool_parallel_for(workers, n_stripes, 1u, mcd_degrain_stripe_job, &sh);
        } else {
            mcd_degrain_stripe_job(&sh, 0u, n_stripes, 0u);
        }
        if (sh.err != MCD_SUCCESS) {
            ret = sh.err;
            goto cleanup;
        }
    }

cleanup:
    for (uint32_t p = 0; p < MCD_MAX_PLANES; ++p) {
        free(weights_own[p]);
        free(over_win_own[p]);
    }
    return ret;
}

int svt_mcd_degrain_frame_cfg_cached(const McdFrame* center, const McdFrame* const* refs,
                                     const McdMeResult* const* results, const int32_t* ref_deltas, uint32_t n_refs,
                                     const McdDegrainCfg* dcfg, McdOverlapCache* ov_cache, McdPlane* dst_planes) {
    return svt_mcd_degrain_frame_cfg_ex(
        center, refs, results, ref_deltas, n_refs, dcfg, ov_cache, NULL, NULL, NULL, dst_planes);
}

int svt_mcd_degrain_frame_cfg(const McdFrame* center, const McdFrame* const* refs, const McdMeResult* const* results,
                              const int32_t* ref_deltas, uint32_t n_refs, const McdDegrainCfg* dcfg,
                              McdPlane* dst_planes) {
    return svt_mcd_degrain_frame_cfg_cached(center, refs, results, ref_deltas, n_refs, dcfg, NULL, dst_planes);
}

int svt_mcd_degrain_frame(const McdFrame* center, const McdFrame* const* refs, const McdMeResult* const* results,
                          uint32_t n_refs, const McdConfig* cfg, McdPlane* dst_planes) {
    if (!cfg) {
        return MCD_ERR_PARAM;
    }
    McdDegrainCfg dcfg;
    memset(&dcfg, 0, sizeof(dcfg));
    dcfg.tr         = (uint8_t)(cfg->tr ? cfg->tr : 1u);
    dcfg.plane_mask = 0x7u;
    for (int p = 0; p < 3; ++p) {
        dcfg.thsad[p]     = (int32_t)cfg->thsad;
        dcfg.thsad2[p]    = (int32_t)cfg->thsad;
        dcfg.limit[p]     = (float)cfg->limit;
        dcfg.has_limit[p] = (cfg->limit > 0u && cfg->limit <= 255u);
    }
    dcfg.thscd1 = (int32_t)cfg->thscd1;
    dcfg.thscd2 = (float)cfg->thscd2_pct;
    return svt_mcd_degrain_frame_cfg(center, refs, results, NULL, n_refs, &dcfg, dst_planes);
}


void svt_mcd_simd_degrain_blk_u8_c(uint8_t* dst, int32_t dst_stride, const uint8_t* src, int32_t src_stride,
                                   const uint8_t* const* refs, const int32_t* ref_strides, uint32_t n_refs,
                                   uint16_t wsrc, const uint16_t* wrefs, uint32_t bw, uint32_t bh) {
    for (uint32_t y = 0; y < bh; ++y) {
        const uint8_t* srow = src + (ptrdiff_t)y * src_stride;
        uint8_t*       drow = dst + (ptrdiff_t)y * dst_stride;
        for (uint32_t x = 0; x < bw; ++x) {
            uint16_t sum = (uint16_t)(128u + (uint16_t)srow[x] * wsrc);
            for (uint32_t r = 0; r < n_refs; ++r) {
                if (wrefs[r]) {
                    const uint8_t* rptr = refs[r] + (ptrdiff_t)y * ref_strides[r];
                    sum                 = (uint16_t)(sum + (uint16_t)rptr[x] * wrefs[r]);
                }
            }
            drow[x] = (uint8_t)(sum >> 8);
        }
    }
}

void svt_mcd_simd_degrain_blk_u16_c(uint16_t* dst, int32_t dst_stride, const uint16_t* src, int32_t src_stride,
                                    const uint16_t* const* refs, const int32_t* ref_strides, uint32_t n_refs,
                                    uint16_t wsrc, const uint16_t* wrefs, uint32_t bw, uint32_t bh) {
    for (uint32_t y = 0; y < bh; ++y) {
        const uint16_t* srow = src + (ptrdiff_t)y * src_stride;
        uint16_t*       drow = dst + (ptrdiff_t)y * dst_stride;
        for (uint32_t x = 0; x < bw; ++x) {
            uint32_t sum = 128u + (uint32_t)srow[x] * wsrc;
            for (uint32_t r = 0; r < n_refs; ++r) {
                if (wrefs[r]) {
                    const uint16_t* rptr = refs[r] + (ptrdiff_t)y * ref_strides[r];
                    sum += (uint32_t)rptr[x] * wrefs[r];
                }
            }
            drow[x] = (uint16_t)(sum >> 8);
        }
    }
}

void svt_mcd_simd_overlap_add_u8_c(uint16_t* dst, int32_t dst_stride, const uint8_t* src, int32_t src_stride,
                                   const int16_t* win, int32_t win_stride, uint32_t bw, uint32_t bh) {
    for (uint32_t y = 0; y < bh; ++y) {
        uint16_t*      drow = dst + (ptrdiff_t)y * dst_stride;
        const uint8_t* srow = src + (ptrdiff_t)y * src_stride;
        const int16_t* wrow = win + (ptrdiff_t)y * win_stride;
        for (uint32_t x = 0; x < bw; ++x) {
            drow[x] = (uint16_t)(drow[x] + (uint16_t)(((uint32_t)srow[x] * (uint32_t)(uint16_t)wrow[x]) >> 6));
        }
    }
}

void svt_mcd_simd_overlap_add_u16_c(uint32_t* dst, int32_t dst_stride, const uint16_t* src, int32_t src_stride,
                                    const int16_t* win, int32_t win_stride, uint32_t bw, uint32_t bh) {
    for (uint32_t y = 0; y < bh; ++y) {
        uint32_t*       drow = dst + (ptrdiff_t)y * dst_stride;
        const uint16_t* srow = src + (ptrdiff_t)y * src_stride;
        const int16_t*  wrow = win + (ptrdiff_t)y * win_stride;
        for (uint32_t x = 0; x < bw; ++x) {
            drow[x] += ((uint32_t)srow[x] * (uint32_t)(uint16_t)wrow[x]) >> 6;
        }
    }
}

void svt_mcd_simd_to_pixels_u8_c(uint8_t* dst, const uint16_t* acc, const uint8_t* src, uint32_t w, uint32_t pmax,
                                 int32_t lim) {
    for (uint32_t x = 0; x < w; ++x) {
        uint32_t v = ((uint32_t)acc[x] + 16u) >> 5;
        if (v > pmax) {
            v = pmax;
        }
        if (lim >= 0) {
            const int32_t s  = (int32_t)src[x];
            const int32_t lo = (s > lim) ? (s - lim) : 0;
            const int32_t hi = (s + lim < (int32_t)pmax) ? (s + lim) : (int32_t)pmax;
            if ((int32_t)v < lo) v = (uint32_t)lo;
            else if ((int32_t)v > hi) v = (uint32_t)hi;
        }
        dst[x] = (uint8_t)v;
    }
}

void svt_mcd_simd_to_pixels_u16_c(uint16_t* dst, const uint32_t* acc, const uint16_t* src, uint32_t w, uint32_t pmax,
                                  int32_t lim) {
    for (uint32_t x = 0; x < w; ++x) {
        uint32_t v = (acc[x] + 16u) >> 5;
        if (v > pmax) {
            v = pmax;
        }
        if (lim >= 0) {
            const int32_t s  = (int32_t)src[x];
            const int32_t lo = (s > lim) ? (s - lim) : 0;
            const int32_t hi = (s + lim < (int32_t)pmax) ? (s + lim) : (int32_t)pmax;
            if ((int32_t)v < lo) v = (uint32_t)lo;
            else if ((int32_t)v > hi) v = (uint32_t)hi;
        }
        dst[x] = (uint16_t)v;
    }
}
