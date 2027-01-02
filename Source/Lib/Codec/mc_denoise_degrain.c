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
#include "aom_dsp_rtcd.h"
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

static inline int32_t mcd_round_mv_int(int32_t mv, uint32_t pel) {
    if (pel <= 1u) {
        return mv;
    }
    const int32_t p    = (int32_t)pel;
    const int32_t half = (int32_t)(pel >> 1u);
    return (mv >= 0) ? ((mv + half) / p) : -((-mv + half) / p);
}

// Dimensionless post-ME scene-change detector: flags a cut when > thscd2% of non-flat blocks have
static inline uint32_t mcd_r2_cell_sum_u8_4x4(const uint8_t* p, uint32_t stride) {
    uint32_t s = 0u;
    s += (uint32_t)p[0] + p[1] + p[2] + p[3];
    p += stride;
    s += (uint32_t)p[0] + p[1] + p[2] + p[3];
    p += stride;
    s += (uint32_t)p[0] + p[1] + p[2] + p[3];
    p += stride;
    s += (uint32_t)p[0] + p[1] + p[2] + p[3];
    return s;
}

static inline uint32_t mcd_r2_cell_sum_u16_4x4(const uint16_t* p, uint32_t stride, uint32_t pmax) {
    uint32_t s = 0u;
    for (uint32_t sy = 0u; sy < 4u; ++sy) {
        const uint16_t v0 = p[0] <= pmax ? p[0] : (uint16_t)pmax;
        const uint16_t v1 = p[1] <= pmax ? p[1] : (uint16_t)pmax;
        const uint16_t v2 = p[2] <= pmax ? p[2] : (uint16_t)pmax;
        const uint16_t v3 = p[3] <= pmax ? p[3] : (uint16_t)pmax;
        s += (uint32_t)v0 + v1 + v2 + v3;
        p += stride;
    }
    return s;
}

void svt_mcd_simd_r2_accum_u8_cell4_c(const uint8_t* a, uint32_t sa_stride, const uint8_t* b, uint32_t sb_stride,
                                      uint32_t cw, uint32_t ch, uint64_t* out_sa, uint64_t* out_sb, uint64_t* out_sa2,
                                      uint64_t* out_sb2, uint64_t* out_sd2) {
    uint64_t       sa = 0u, sb = 0u, sa2 = 0u, sb2 = 0u, sd2 = 0u;
    const uint32_t ra_step = sa_stride << 2u;
    const uint32_t rb_step = sb_stride << 2u;
    for (uint32_t cy = 0u; cy < ch; ++cy) {
        const uint8_t* ra = a;
        const uint8_t* rb = b;
        for (uint32_t cx = 0u; cx < cw; ++cx) {
            const uint32_t va = mcd_r2_cell_sum_u8_4x4(ra, sa_stride);
            const uint32_t vb = mcd_r2_cell_sum_u8_4x4(rb, sb_stride);
            const int64_t  d  = (int64_t)va - (int64_t)vb;
            sa += va;
            sb += vb;
            sa2 += (uint64_t)va * va;
            sb2 += (uint64_t)vb * vb;
            sd2 += (uint64_t)(d * d);
            ra += 4u;
            rb += 4u;
        }
        a += ra_step;
        b += rb_step;
    }
    *out_sa  = sa;
    *out_sb  = sb;
    *out_sa2 = sa2;
    *out_sb2 = sb2;
    *out_sd2 = sd2;
}

void svt_mcd_simd_r2_accum_u16_cell4_c(const uint16_t* a, uint32_t sa_stride, const uint16_t* b, uint32_t sb_stride,
                                       uint32_t cw, uint32_t ch, uint32_t pmax, uint64_t* out_sa, uint64_t* out_sb,
                                       uint64_t* out_sa2, uint64_t* out_sb2, uint64_t* out_sd2) {
    uint64_t       sa = 0u, sb = 0u, sa2 = 0u, sb2 = 0u, sd2 = 0u;
    const uint32_t ra_step = sa_stride << 2u;
    const uint32_t rb_step = sb_stride << 2u;
    for (uint32_t cy = 0u; cy < ch; ++cy) {
        const uint16_t* ra = a;
        const uint16_t* rb = b;
        for (uint32_t cx = 0u; cx < cw; ++cx) {
            const uint32_t va = mcd_r2_cell_sum_u16_4x4(ra, sa_stride, pmax);
            const uint32_t vb = mcd_r2_cell_sum_u16_4x4(rb, sb_stride, pmax);
            const int64_t  d  = (int64_t)va - (int64_t)vb;
            sa += va;
            sb += vb;
            sa2 += (uint64_t)va * va;
            sb2 += (uint64_t)vb * vb;
            sd2 += (uint64_t)(d * d);
            ra += 4u;
            rb += 4u;
        }
        a += ra_step;
        b += rb_step;
    }
    *out_sa  = sa;
    *out_sb  = sb;
    *out_sa2 = sa2;
    *out_sb2 = sb2;
    *out_sd2 = sd2;
}

static inline void mcd_r2_accum_block_generic(const McdPlane* pa, const McdPlane* pb, uint32_t ex0, uint32_t ey0,
                                              uint32_t rx, uint32_t ry, uint32_t cw, uint32_t ch, uint32_t cell,
                                              uint32_t pmax, bool highbd, uint64_t* out_sa, uint64_t* out_sb,
                                              uint64_t* out_sa2, uint64_t* out_sb2, uint64_t* out_sd2) {
    uint64_t sa = 0u, sb = 0u, sa2 = 0u, sb2 = 0u, sd2 = 0u;
    for (uint32_t cy = 0u; cy < ch; ++cy) {
        const uint32_t ay0 = ey0 + cy * cell;
        const uint32_t by0 = ry + cy * cell;
        for (uint32_t cx = 0u; cx < cw; ++cx) {
            const uint32_t ax0 = ex0 + cx * cell;
            const uint32_t bx0 = rx + cx * cell;
            uint32_t       va = 0u, vb = 0u;
            if (!highbd) {
                for (uint32_t sy = 0u; sy < cell; ++sy) {
                    const uint8_t* ra = (const uint8_t*)pa->data + (size_t)(ay0 + sy) * pa->stride + ax0;
                    const uint8_t* rb = (const uint8_t*)pb->data + (size_t)(by0 + sy) * pb->stride + bx0;
                    for (uint32_t sx = 0u; sx < cell; ++sx) {
                        va += ra[sx];
                        vb += rb[sx];
                    }
                }
            } else {
                for (uint32_t sy = 0u; sy < cell; ++sy) {
                    const uint16_t* ra = (const uint16_t*)pa->data + (size_t)(ay0 + sy) * pa->stride + ax0;
                    const uint16_t* rb = (const uint16_t*)pb->data + (size_t)(by0 + sy) * pb->stride + bx0;
                    for (uint32_t sx = 0u; sx < cell; ++sx) {
                        va += ra[sx] <= pmax ? ra[sx] : pmax;
                        vb += rb[sx] <= pmax ? rb[sx] : pmax;
                    }
                }
            }
            const int64_t d = (int64_t)va - (int64_t)vb;
            sa += va;
            sb += vb;
            sa2 += (uint64_t)va * va;
            sb2 += (uint64_t)vb * vb;
            sd2 += (uint64_t)(d * d);
        }
    }
    *out_sa  = sa;
    *out_sb  = sb;
    *out_sa2 = sa2;
    *out_sb2 = sb2;
    *out_sd2 = sd2;
}

// MSE_mc >= 0.5 * (var_a + var_b) (i.e. R^2 <= 0: ME predicts no better than a constant mean).
// Uses prefiltered luma planes when available on both frames so film grain does not inflate MSE_mc.
bool svt_mcd_r2_is_scene_change(const McdFrame* center, const McdFrame* ref, const McdMeResult* g, float thscd2) {
    if (!center || !ref || !g || !g->vecs || thscd2 >= 100.0f) {
        return false;
    }
    if (center->bitdepth != ref->bitdepth || center->bitdepth < 8u || center->bitdepth > 12u) {
        return false;
    }
    const bool use_pre = center->prefiltered && center->fplanes[0].data && ref->prefiltered && ref->fplanes[0].data;
    const McdPlane* pa = use_pre ? &center->fplanes[0] : &center->planes[0];
    const McdPlane* pb = use_pre ? &ref->fplanes[0] : &ref->planes[0];
    if (!pa->data || !pb->data || pa->w != pb->w || pa->h != pb->h || pa->highbd != pb->highbd) {
        return false;
    }

    const uint32_t w      = pa->w;
    const uint32_t h      = pa->h;
    const uint32_t blk_w  = g->blk_w;
    const uint32_t blk_h  = g->blk_h;
    const uint32_t ov_x   = g->overlap;
    const uint32_t ov_y   = g->overlap_v;
    const uint32_t nbx    = g->n_blks_x;
    const uint32_t nby    = g->n_blks_y;
    const uint32_t pel    = g->pel ? g->pel : 1u;
    const bool     highbd = pa->highbd;

    if (!blk_w || !blk_h || !nbx || !nby || blk_w > w || blk_h > h || ov_x >= blk_w || ov_y >= blk_h) {
        return false;
    }

    const uint32_t pmax   = (1u << center->bitdepth) - 1u;
    const uint32_t step_w = blk_w - ov_x;
    const uint32_t step_h = blk_h - ov_y;
    // Always evaluate >= 16x16 regions with 4x4 cell averaging (16x grain variance reduction)
    // so heavy film grain does not inflate MSE_mc >= avg_var even after recalc to 8x8 or 4x4.
    const uint32_t eval_w  = (blk_w < 16u && w >= 16u) ? 16u : blk_w;
    const uint32_t eval_h  = (blk_h < 16u && h >= 16u) ? 16u : blk_h;
    const uint32_t cell    = (eval_w >= 16u && eval_h >= 16u && (eval_w & 3u) == 0u && (eval_h & 3u) == 0u) ? 4u
        : (eval_w >= 8u && eval_h >= 8u && (eval_w & 1u) == 0u && (eval_h & 1u) == 0u)                      ? 2u
                                                                                                            : 1u;
    const uint32_t cw      = eval_w / cell;
    const uint32_t ch      = eval_h / cell;
    const uint64_t n_cells = (uint64_t)cw * ch;
    // Tile the frame with non-redundant eval_w x eval_h regions (never leaves gaps).
    const uint32_t bstride_x = (eval_w > step_w && step_w > 0u) ? (eval_w / step_w) : 1u;
    const uint32_t bstride_y = (eval_h > step_h && step_h > 0u) ? (eval_h / step_h) : 1u;
    const int32_t  emax_x    = (int32_t)(w - eval_w);
    const int32_t  emax_y    = (int32_t)(h - eval_h);

    // Exact integer thresholds derived from 8-bit variance floor var_min = 4.0:
    //   nva = N*sa2 - sa^2 = N^2 * var(sum_ca), var(sum_ca) = (pmax*cell^2/255)^2 * var_8bit
    //   nva + nvb >= 2 * N^2 * 4.0 * (S / 255)^2
    //   mse >= avg_var  <=>  2 * N * sd2 >= nva + nvb  (S / 255 cancels identically)
    const double   s_ratio    = (double)((uint64_t)pmax * cell * cell) / 255.0;
    const double   var2_min_d = 8.0 * (double)n_cells * (double)n_cells * s_ratio * s_ratio;
    const bool     use_u64    = (n_cells <= 4096u);
    const uint64_t var2_min   = use_u64 ? (uint64_t)ceil(var2_min_d) : 0u;
    const uint64_t two_n      = 2u * n_cells;
    const double   inv_n      = 1.0 / (double)n_cells;

    uint64_t n_tex   = 0u;
    uint64_t changed = 0u;

    for (uint32_t by = 0u; by < nby; by += bstride_y) {
        uint32_t y0 = by * step_h;
        if (y0 + blk_h > h) {
            y0 = h - blk_h;
        }
        uint32_t ey0 = (y0 + (blk_h >> 1u) > (eval_h >> 1u)) ? (y0 + (blk_h >> 1u) - (eval_h >> 1u)) : 0u;
        if ((int32_t)ey0 > emax_y) {
            ey0 = (uint32_t)emax_y;
        }
        for (uint32_t bx = 0u; bx < nbx; bx += bstride_x) {
            uint32_t x0 = bx * step_w;
            if (x0 + blk_w > w) {
                x0 = w - blk_w;
            }
            uint32_t ex0 = (x0 + (blk_w >> 1u) > (eval_w >> 1u)) ? (x0 + (blk_w >> 1u) - (eval_w >> 1u)) : 0u;
            if ((int32_t)ex0 > emax_x) {
                ex0 = (uint32_t)emax_x;
            }
            const McdVector mv = g->vecs[(size_t)by * nbx + bx];
            int32_t         rx = (int32_t)ex0 + mcd_round_mv_int(mv.x, pel);
            int32_t         ry = (int32_t)ey0 + mcd_round_mv_int(mv.y, pel);
            if (rx < 0) {
                rx = 0;
            }
            if (ry < 0) {
                ry = 0;
            }
            if (rx > emax_x) {
                rx = emax_x;
            }
            if (ry > emax_y) {
                ry = emax_y;
            }

            uint64_t sa = 0u, sb = 0u, sa2 = 0u, sb2 = 0u, sd2 = 0u;
            if (cell == 4u && use_u64) {
                if (!highbd) {
                    const uint8_t* a = (const uint8_t*)pa->data + (size_t)ey0 * pa->stride + ex0;
                    const uint8_t* b = (const uint8_t*)pb->data + (size_t)ry * pb->stride + (uint32_t)rx;
                    svt_mcd_simd_r2_accum_u8_cell4(a, pa->stride, b, pb->stride, cw, ch, &sa, &sb, &sa2, &sb2, &sd2);
                } else {
                    const uint16_t* a = (const uint16_t*)pa->data + (size_t)ey0 * pa->stride + ex0;
                    const uint16_t* b = (const uint16_t*)pb->data + (size_t)ry * pb->stride + (uint32_t)rx;
                    svt_mcd_simd_r2_accum_u16_cell4(
                        a, pa->stride, b, pb->stride, cw, ch, pmax, &sa, &sb, &sa2, &sb2, &sd2);
                }
            } else if (use_u64) {
                mcd_r2_accum_block_generic(pa,
                                           pb,
                                           ex0,
                                           ey0,
                                           (uint32_t)rx,
                                           (uint32_t)ry,
                                           cw,
                                           ch,
                                           cell,
                                           pmax,
                                           highbd,
                                           &sa,
                                           &sb,
                                           &sa2,
                                           &sb2,
                                           &sd2);
            } else {
                double       dsa = 0.0, dsb = 0.0, dsa2 = 0.0, dsb2 = 0.0, dsd2 = 0.0;
                const double c_scale = 255.0 / (double)((uint64_t)pmax * cell * cell);
                for (uint32_t cy = 0u; cy < ch; ++cy) {
                    const uint32_t ay0 = ey0 + cy * cell;
                    const uint32_t by0 = (uint32_t)ry + cy * cell;
                    for (uint32_t cx = 0u; cx < cw; ++cx) {
                        const uint32_t ax0    = ex0 + cx * cell;
                        const uint32_t bx0    = (uint32_t)rx + cx * cell;
                        uint64_t       sum_ca = 0u, sum_cb = 0u;
                        if (!highbd) {
                            for (uint32_t sy = 0u; sy < cell; ++sy) {
                                const uint8_t* ra = (const uint8_t*)pa->data + (size_t)(ay0 + sy) * pa->stride + ax0;
                                const uint8_t* rb = (const uint8_t*)pb->data + (size_t)(by0 + sy) * pb->stride + bx0;
                                for (uint32_t sx = 0u; sx < cell; ++sx) {
                                    sum_ca += ra[sx];
                                    sum_cb += rb[sx];
                                }
                            }
                        } else {
                            for (uint32_t sy = 0u; sy < cell; ++sy) {
                                const uint16_t* ra = (const uint16_t*)pa->data + (size_t)(ay0 + sy) * pa->stride + ax0;
                                const uint16_t* rb = (const uint16_t*)pb->data + (size_t)(by0 + sy) * pb->stride + bx0;
                                for (uint32_t sx = 0u; sx < cell; ++sx) {
                                    sum_ca += ra[sx] <= pmax ? ra[sx] : pmax;
                                    sum_cb += rb[sx] <= pmax ? rb[sx] : pmax;
                                }
                            }
                        }
                        const double va = (double)sum_ca * c_scale;
                        const double vb = (double)sum_cb * c_scale;
                        const double d  = va - vb;
                        dsa += va;
                        dsb += vb;
                        dsa2 += va * va;
                        dsb2 += vb * vb;
                        dsd2 += d * d;
                    }
                }
                const double ma    = dsa * inv_n;
                const double mb    = dsb * inv_n;
                double       var_a = dsa2 * inv_n - ma * ma;
                double       var_b = dsb2 * inv_n - mb * mb;
                if (var_a < 0.0) {
                    var_a = 0.0;
                }
                if (var_b < 0.0) {
                    var_b = 0.0;
                }
                const double avg_var = 0.5 * (var_a + var_b);
                if (avg_var < 4.0) {
                    continue;
                }
                ++n_tex;
                if (dsd2 * inv_n >= avg_var) {
                    ++changed;
                }
                continue;
            }

            const uint64_t n_sa2 = n_cells * sa2;
            const uint64_t sa_sq = sa * sa;
            const uint64_t n_sb2 = n_cells * sb2;
            const uint64_t sb_sq = sb * sb;
            const uint64_t nva   = n_sa2 > sa_sq ? (n_sa2 - sa_sq) : 0u;
            const uint64_t nvb   = n_sb2 > sb_sq ? (n_sb2 - sb_sq) : 0u;
            const uint64_t var2  = nva + nvb;
            if (var2 < var2_min) {
                continue;
            }
            ++n_tex;
            if (two_n * sd2 >= var2) {
                ++changed;
            }
        }
    }

    if (n_tex == 0u || changed == 0u) {
        return false;
    }
    const float th2 = (float)((double)thscd2 * (double)n_tex / 100.0);
    return (float)changed > th2;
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
                if (v < lo) {
                    v = lo;
                } else if (v > hi) {
                    v = hi;
                }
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
                if (v < lo) {
                    v = lo;
                } else if (v > hi) {
                    v = hi;
                }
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
    uint8_t*        out8b;
    uint32_t        out8b_stride;
    uint8_t*        out2b;
    uint32_t        out2b_stride;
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
    const McdPelView (*ref_views)[MCD_MAX_PLANES];
    const McdPelBounds (*ref_bounds)[MCD_MAX_PLANES];
    const uint32_t*           ref_pel_val;
    const uint32_t*           ref_lpel;
    const uint32_t*           ref_vpel;
    const bool*               ref_same_pel;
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
#ifdef _WIN32
    volatile LONG             err;
#else
    int32_t                   err;
#endif
} McdDegrainShared;

static inline void mcd_degrain_set_err(McdDegrainShared* sh, int err) {
#ifdef _WIN32
    InterlockedCompareExchange(&sh->err, (LONG)err, (LONG)MCD_SUCCESS);
#else
    int32_t expected = MCD_SUCCESS;
    __atomic_compare_exchange_n(&sh->err, &expected, (int32_t)err, false, __ATOMIC_RELEASE, __ATOMIC_RELAXED);
#endif
}

static inline uint32_t mcd_compact_refs(const McdDegrainShared* sh, uint32_t p, size_t bidx, uint32_t x0_l,
                                        uint32_t y0_l, uint32_t valid_w, uint32_t valid_h, uint32_t bw_p, uint32_t bh_p,
                                        uint32_t ssx, uint32_t ssy, const uint16_t* w, const void** act_ptrs,
                                        int32_t* act_strides, uint16_t* act_w) {
    uint32_t n_act = 0u;
    for (uint32_t r = 0; r < sh->n_refs; ++r) {
        if (!w[1u + r]) {
            continue;
        }
        const McdVector* v = &sh->results[r]->vecs[bidx];
        const int32_t vx = sh->ref_same_pel[r] ? v->x : (v->x * (int32_t)sh->ref_pel_val[r]) / (int32_t)sh->ref_vpel[r];
        const int32_t vy = sh->ref_same_pel[r] ? v->y : (v->y * (int32_t)sh->ref_pel_val[r]) / (int32_t)sh->ref_vpel[r];
        const int32_t fx = mcd_floor_shr(((int32_t)x0_l << sh->ref_lpel[r]) + vx, ssx);
        const int32_t fy = mcd_floor_shr(((int32_t)y0_l << sh->ref_lpel[r]) + vy, ssy);
        const McdPelView* pv = &sh->ref_views[r][p];
        act_ptrs[n_act]      = (valid_w == bw_p && valid_h == bh_p)
            ? mcd_pelview_locate_clamped(pv, sh->ref_bounds[r][p], fx, fy, &act_strides[n_act])
            : mcd_pelview_locate(pv, fx, fy, valid_w, valid_h, pv->hpad, pv->vpad, &act_strides[n_act]);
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

        const void*    act_ptrs[MCD_MAX_REFS];
        int32_t        act_strides[MCD_MAX_REFS];
        uint16_t       act_w[MCD_MAX_REFS];
        const uint32_t n_act = mcd_compact_refs(sh,
                                                p,
                                                bidx,
                                                x0_l,
                                                y0_l,
                                                valid_w,
                                                valid_h,
                                                pc->bw_p,
                                                pc->bh_p,
                                                pc->ssx,
                                                pc->ssy,
                                                w,
                                                act_ptrs,
                                                act_strides,
                                                act_w);
        (void)tmp_blk;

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
                svt_mcd_simd_degrain_ov_u8((uint16_t*)strip + x0_p,
                                           (int32_t)pc->strip_stride,
                                           sptr,
                                           (int32_t)pc->sp->stride,
                                           (const uint8_t* const*)act_ptrs,
                                           act_strides,
                                           n_act,
                                           w[0],
                                           act_w,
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
                svt_mcd_simd_degrain_ov_u16((uint32_t*)strip + x0_p,
                                            (int32_t)pc->strip_stride,
                                            sptr,
                                            (int32_t)pc->sp->stride,
                                            (const uint16_t* const*)act_ptrs,
                                            act_strides,
                                            n_act,
                                            w[0],
                                            act_w,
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
            mcd_degrain_set_err(sh, MCD_ERR_NOMEM);
            return;
        }
        tmp_blk = tmp_heap;
    }

    void*     strip     = NULL;
    size_t    strip_cap = 0;
    uint16_t* pack_buf  = NULL;
    size_t    pack_cap  = 0;

    for (uint32_t si = start; si < end; ++si) {
        const McdDegrainStripe*   st         = &sh->stripes[si];
        const McdDegrainPlaneCtx* pc         = &sh->planes[st->p];
        const bool                use_packed = (pc->out8b != NULL);

        if (use_packed) {
            const size_t need_pack = (size_t)pc->strip_stride * pc->bh_p * sizeof(uint16_t);
            if (need_pack > pack_cap) {
                svt_mcd_buf_pool_release(sh->buf_pool, pack_buf);
                pack_buf = (uint16_t*)svt_mcd_buf_pool_acquire(sh->buf_pool, need_pack);
                if (!pack_buf) {
                    mcd_degrain_set_err(sh, MCD_ERR_NOMEM);
                    break;
                }
                pack_cap = need_pack;
            }
        }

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

                    const void*    act_ptrs[MCD_MAX_REFS];
                    int32_t        act_strides[MCD_MAX_REFS];
                    uint16_t       act_w[MCD_MAX_REFS];
                    const uint32_t n_act = mcd_compact_refs(sh,
                                                            st->p,
                                                            bidx,
                                                            x0_l,
                                                            y0_l,
                                                            valid_w,
                                                            valid_h,
                                                            pc->bw_p,
                                                            pc->bh_p,
                                                            pc->ssx,
                                                            pc->ssy,
                                                            w,
                                                            act_ptrs,
                                                            act_strides,
                                                            act_w);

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
                        uint16_t* dptr = use_packed ? (pack_buf + x0_p)
                                                    : ((uint16_t*)pc->dp->data + (size_t)y0_p * pc->dp->stride + x0_p);
                        const int32_t dstride = use_packed ? (int32_t)pc->strip_stride : (int32_t)pc->dp->stride;
                        if (n_act == 0u) {
                            for (uint32_t y = 0; y < valid_h; ++y) {
                                memcpy(dptr + (size_t)y * dstride,
                                       sptr + (size_t)y * pc->sp->stride,
                                       (size_t)valid_w * sizeof(uint16_t));
                            }
                        } else if (pc->lim_p < 0) {
                            svt_mcd_simd_degrain_blk_u16(dptr,
                                                         dstride,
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
                                               dstride,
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
                if (use_packed) {
                    svt_unpack_and_2bcompress(pack_buf,
                                              pc->strip_stride,
                                              pc->out8b + (size_t)y0_p * pc->out8b_stride,
                                              pc->out8b_stride,
                                              pc->out2b + (size_t)y0_p * pc->out2b_stride,
                                              pc->out2b_stride,
                                              pc->sp->w,
                                              valid_h);
                }
            }
        } else {
            const size_t need_strip = (size_t)pc->strip_stride * pc->bh_p * sh->acc_esz;
            if (need_strip > strip_cap) {
                svt_mcd_buf_pool_release(sh->buf_pool, strip);
                strip = svt_mcd_buf_pool_acquire(sh->buf_pool, need_strip);
                if (!strip) {
                    mcd_degrain_set_err(sh, MCD_ERR_NOMEM);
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
                if (use_packed) {
                    for (uint32_t ry = 0; ry < out_h; ++ry) {
                        const uint32_t y = y0_p + ry;
                        svt_mcd_simd_to_pixels_u16(pack_buf + (size_t)ry * pc->strip_stride,
                                                   (const uint32_t*)strip + (size_t)ry * pc->strip_stride,
                                                   (const uint16_t*)pc->sp->data + (size_t)y * pc->sp->stride,
                                                   pc->sp->w,
                                                   sh->pmax,
                                                   pc->lim_p);
                    }
                    svt_unpack_and_2bcompress(pack_buf,
                                              pc->strip_stride,
                                              pc->out8b + (size_t)y0_p * pc->out8b_stride,
                                              pc->out8b_stride,
                                              pc->out2b + (size_t)y0_p * pc->out2b_stride,
                                              pc->out2b_stride,
                                              pc->sp->w,
                                              out_h);
                } else {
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
                }

                if (by + 1u < st->by_end && pc->oy_p > 0u) {
                    memmove(strip,
                            (const uint8_t*)strip + (size_t)pc->step_y_p * pc->strip_stride * sh->acc_esz,
                            (size_t)pc->oy_p * pc->strip_stride * sh->acc_esz);
                }
            }
        }
    }

    svt_mcd_buf_pool_release(sh->buf_pool, pack_buf);
    svt_mcd_buf_pool_release(sh->buf_pool, strip);
    svt_mcd_buf_pool_release(sh->buf_pool, tmp_heap);
}

static int mcd_degrain_frame_cfg_impl(const McdFrame* center, const McdFrame* const* refs,
                                      const McdMeResult* const* results, const int32_t* ref_deltas, uint32_t n_refs,
                                      const McdDegrainCfg* dcfg, McdOverlapCache* ov_cache, McdDegrainScratch* scratch,
                                      McdBufPool* buf_pool, McdPool* workers, McdPlane* dst_planes,
                                      const McdPackedDst* packed_dst) {
    uint32_t       blk_w = 0, blk_h = 0, ov_x = 0, ov_y = 0, nbx = 0, nby = 0;
    uint16_t*      weights[MCD_MAX_PLANES]      = {NULL, NULL, NULL};
    uint16_t*      weights_own[MCD_MAX_PLANES]  = {NULL, NULL, NULL};
    int16_t*       over_win_own[MCD_MAX_PLANES] = {NULL, NULL, NULL};
    const int16_t* over_win[MCD_MAX_PLANES]     = {NULL, NULL, NULL};
    int            ret                          = MCD_SUCCESS;

    if (!center || !dcfg || (!dst_planes && !packed_dst) || (dst_planes && packed_dst) || n_refs > MCD_MAX_REFS) {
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
    if (packed_dst && bd != 10u) {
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
        if (!sp->w || !sp->h || sp->stride < sp->w || !sp->data) {
            return MCD_ERR_PARAM;
        }
        if (sp->highbd != highbd) {
            return MCD_ERR_PARAM;
        }
        if (dst_planes) {
            const McdPlane* dp = &dst_planes[p];
            if (dp->w != sp->w || dp->h != sp->h || dp->stride < dp->w || !dp->data || dp->highbd != highbd) {
                return MCD_ERR_PARAM;
            }
        } else {
            if (!packed_dst->out8b[p] || packed_dst->out8b_stride[p] < sp->w || !packed_dst->out2b[p] ||
                packed_dst->out2b_stride[p] < ((sp->w + 3u) >> 2)) {
                return MCD_ERR_PARAM;
            }
        }
    }

    if (n_refs == 0u) {
        for (uint32_t p = 0; p < n_planes; ++p) {
            if (packed_dst) {
                svt_unpack_and_2bcompress((uint16_t*)center->planes[p].data,
                                          center->planes[p].stride,
                                          packed_dst->out8b[p],
                                          packed_dst->out8b_stride[p],
                                          packed_dst->out2b[p],
                                          packed_dst->out2b_stride[p],
                                          center->planes[p].w,
                                          center->planes[p].h);
            } else {
                mcd_copy_plane(&center->planes[p], &dst_planes[p]);
            }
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

    const bool     chroma_sad  = results[0]->chroma && (n_planes == 3u);
    const uint32_t sad_bd      = (results[0]->sad_bitdepth >= 8u && results[0]->sad_bitdepth <= 12u)
        ? results[0]->sad_bitdepth
        : bd;
    const uint32_t sad_pmax    = (1u << sad_bd) - 1u;
    const double   thscd_scale = ((double)blk_w * (double)blk_h / 64.0) *
        (chroma_sad ? (1.0 + 2.0 / (double)((1u << center->x_ss) * (1u << center->y_ss))) : 1.0) *
        ((double)sad_pmax / 255.0);

    int64_t thsad_r[MCD_MAX_REFS][3];
    for (uint32_t p = 0; p < 3u; ++p) {
        const int64_t t1 = (int64_t)((double)dcfg->thsad[p] * thscd_scale + 0.5);
        const int64_t t2 = (int64_t)((double)(dcfg->has_thsad2 ? dcfg->thsad2[p] : dcfg->thsad[p]) * thscd_scale + 0.5);
        for (uint32_t r = 0; r < n_refs; ++r) {
            const int32_t d = ref_deltas ? (ref_deltas[r] < 0 ? -ref_deltas[r] : ref_deltas[r])
                                         : (int32_t)(r / 2u + 1u);
            thsad_r[r][p]   = mcd_interp_thsad(t1, t2, d, (int32_t)dcfg->tr);
        }
    }

    bool ref_sc[MCD_MAX_REFS];
    for (uint32_t r = 0; r < n_refs; ++r) {
        if (dcfg->thscd2 >= 100.0f) {
            ref_sc[r] = false;
        } else if (dcfg->thscd1 != 400) {
            ref_sc[r] = mcd_mvu_is_scene_change(results[r], dcfg->thscd1, dcfg->thscd2, thscd_scale);
        } else {
            ref_sc[r] = svt_mcd_r2_is_scene_change(center, refs[r], results[r], dcfg->thscd2);
        }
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

    uint32_t     ref_pel_val[MCD_MAX_REFS];
    uint32_t     ref_lpel[MCD_MAX_REFS];
    uint32_t     ref_vpel[MCD_MAX_REFS];
    bool         ref_same_pel[MCD_MAX_REFS];
    McdPelView   ref_views[MCD_MAX_REFS][MCD_MAX_PLANES];
    McdPelBounds ref_bounds[MCD_MAX_REFS][MCD_MAX_PLANES];
    for (uint32_t r = 0; r < n_refs; ++r) {
        const McdPelSet* ps = (const McdPelSet*)refs[r]->pel;
        ref_pel_val[r]      = svt_mcd_pelset_pel(ps);
        ref_lpel[r]         = (ref_pel_val[r] == 1u) ? 0u : ((ref_pel_val[r] == 2u) ? 1u : 2u);
        ref_vpel[r]     = (results[r]->pel == 1u || results[r]->pel == 2u || results[r]->pel == 4u) ? results[r]->pel
                                                                                                    : ref_pel_val[r];
        ref_same_pel[r] = (ref_vpel[r] == ref_pel_val[r]);
        for (uint32_t p = 0; p < n_planes; ++p) {
            const uint32_t ssx  = p ? center->x_ss : 0u;
            const uint32_t ssy  = p ? center->y_ss : 0u;
            const uint32_t bw_p = (blk_w >> ssx) > 0u ? (blk_w >> ssx) : 1u;
            const uint32_t bh_p = (blk_h >> ssy) > 0u ? (blk_h >> ssy) : 1u;
            svt_mcd_pelset_get_view(ps, p, &ref_views[r][p]);
            ref_bounds[r][p] = mcd_pelview_bounds(
                &ref_views[r][p], bw_p, bh_p, ref_views[r][p].hpad, ref_views[r][p].vpad);
        }
    }

    McdDegrainPlaneCtx pctx[MCD_MAX_PLANES];
    memset(pctx, 0, sizeof(pctx));
    uint32_t active_planes[MCD_MAX_PLANES];
    uint32_t n_act_p = 0u;

    for (uint32_t p = 0; p < n_planes; ++p) {
        const McdPlane* sp = &center->planes[p];
        McdPlane*       dp = dst_planes ? &dst_planes[p] : NULL;

        if (!(plane_mask & (1u << p))) {
            if (packed_dst) {
                svt_unpack_and_2bcompress((uint16_t*)sp->data,
                                          sp->stride,
                                          packed_dst->out8b[p],
                                          packed_dst->out8b_stride[p],
                                          packed_dst->out2b[p],
                                          packed_dst->out2b_stride[p],
                                          sp->w,
                                          sp->h);
            } else {
                mcd_copy_plane(sp, dp);
            }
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

        pctx[p].sp = sp;
        pctx[p].dp = dp;
        if (packed_dst) {
            pctx[p].out8b        = packed_dst->out8b[p];
            pctx[p].out8b_stride = packed_dst->out8b_stride[p];
            pctx[p].out2b        = packed_dst->out2b[p];
            pctx[p].out2b_stride = packed_dst->out2b_stride[p];
        }
        pctx[p].wtable           = weights[weight_set[p]];
        pctx[p].over_win         = over_win[p];
        pctx[p].ssx              = ssx;
        pctx[p].ssy              = ssy;
        pctx[p].bw_p             = bw_p;
        pctx[p].bh_p             = bh_p;
        pctx[p].ox_p             = ox_p;
        pctx[p].oy_p             = oy_p;
        pctx[p].step_x_p         = step_x_p;
        pctx[p].step_y_p         = step_y_p;
        pctx[p].step_x_l         = blk_w - ov_x;
        pctx[p].step_y_l         = blk_h - ov_y;
        pctx[p].strip_stride     = ((sp->w + bw_p + 15u) & ~15u);
        pctx[p].active_nby       = active_nby;
        pctx[p].lim_p            = lim_p;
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
            center, results, ref_views, ref_bounds, ref_pel_val, ref_lpel,    ref_vpel, ref_same_pel,
            pctx,   stripes, n_refs,    n_weights,  blk_w,       blk_h,       nbx,      nby,
            pmax,   highbd,  esz,       acc_esz,    buf_pool,    MCD_SUCCESS,
        };
        if (workers && n_stripes > 1u && nt > 0u && act_frames < nt) {
            svt_mcd_pool_parallel_for(workers, n_stripes, 1u, mcd_degrain_stripe_job, &sh);
        } else {
            mcd_degrain_stripe_job(&sh, 0u, n_stripes, 0u);
        }
        const int sh_err =
#ifdef _WIN32
            (int)InterlockedCompareExchange(&sh.err, 0, 0);
#else
            __atomic_load_n(&sh.err, __ATOMIC_ACQUIRE);
#endif
        if (sh_err != MCD_SUCCESS) {
            ret = sh_err;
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

int svt_mcd_degrain_frame_cfg_ex(const McdFrame* center, const McdFrame* const* refs, const McdMeResult* const* results,
                                 const int32_t* ref_deltas, uint32_t n_refs, const McdDegrainCfg* dcfg,
                                 McdOverlapCache* ov_cache, McdDegrainScratch* scratch, McdBufPool* buf_pool,
                                 McdPool* workers, McdPlane* dst_planes) {
    return mcd_degrain_frame_cfg_impl(
        center, refs, results, ref_deltas, n_refs, dcfg, ov_cache, scratch, buf_pool, workers, dst_planes, NULL);
}

int svt_mcd_degrain_frame_cfg_packed(const McdFrame* center, const McdFrame* const* refs,
                                     const McdMeResult* const* results, const int32_t* ref_deltas, uint32_t n_refs,
                                     const McdDegrainCfg* dcfg, McdOverlapCache* ov_cache, McdDegrainScratch* scratch,
                                     McdBufPool* buf_pool, McdPool* workers, const McdPackedDst* packed_dst) {
    return mcd_degrain_frame_cfg_impl(
        center, refs, results, ref_deltas, n_refs, dcfg, ov_cache, scratch, buf_pool, workers, NULL, packed_dst);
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

void svt_mcd_simd_degrain_ov_u8_c(uint16_t* dst, int32_t dst_stride, const uint8_t* src, int32_t src_stride,
                                  const uint8_t* const* refs, const int32_t* ref_strides, uint32_t n_refs,
                                  uint16_t wsrc, const uint16_t* wrefs, const int16_t* win, int32_t win_stride,
                                  uint32_t bw, uint32_t bh) {
    for (uint32_t y = 0; y < bh; ++y) {
        uint16_t*      drow = dst + (ptrdiff_t)y * dst_stride;
        const uint8_t* srow = src + (ptrdiff_t)y * src_stride;
        const int16_t* wrow = win + (ptrdiff_t)y * win_stride;
        for (uint32_t x = 0; x < bw; ++x) {
            uint16_t sum = (uint16_t)(128u + (uint16_t)srow[x] * wsrc);
            for (uint32_t r = 0; r < n_refs; ++r) {
                if (wrefs[r]) {
                    const uint8_t* rptr = refs[r] + (ptrdiff_t)y * ref_strides[r];
                    sum                 = (uint16_t)(sum + (uint16_t)rptr[x] * wrefs[r]);
                }
            }
            const uint8_t v = (uint8_t)(sum >> 8);
            drow[x]         = (uint16_t)(drow[x] + (uint16_t)(((uint32_t)v * (uint32_t)(uint16_t)wrow[x]) >> 6));
        }
    }
}

void svt_mcd_simd_degrain_ov_u16_c(uint32_t* dst, int32_t dst_stride, const uint16_t* src, int32_t src_stride,
                                   const uint16_t* const* refs, const int32_t* ref_strides, uint32_t n_refs,
                                   uint16_t wsrc, const uint16_t* wrefs, const int16_t* win, int32_t win_stride,
                                   uint32_t bw, uint32_t bh) {
    for (uint32_t y = 0; y < bh; ++y) {
        uint32_t*       drow = dst + (ptrdiff_t)y * dst_stride;
        const uint16_t* srow = src + (ptrdiff_t)y * src_stride;
        const int16_t*  wrow = win + (ptrdiff_t)y * win_stride;
        for (uint32_t x = 0; x < bw; ++x) {
            uint32_t sum = 128u + (uint32_t)srow[x] * wsrc;
            for (uint32_t r = 0; r < n_refs; ++r) {
                if (wrefs[r]) {
                    const uint16_t* rptr = refs[r] + (ptrdiff_t)y * ref_strides[r];
                    sum += (uint32_t)rptr[x] * wrefs[r];
                }
            }
            const uint16_t v = (uint16_t)(sum >> 8);
            drow[x] += ((uint32_t)v * (uint32_t)(uint16_t)wrow[x]) >> 6;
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
            if ((int32_t)v < lo) {
                v = (uint32_t)lo;
            } else if ((int32_t)v > hi) {
                v = (uint32_t)hi;
            }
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
            if ((int32_t)v < lo) {
                v = (uint32_t)lo;
            } else if ((int32_t)v > hi) {
                v = (uint32_t)hi;
            }
        }
        dst[x] = (uint16_t)v;
    }
}
