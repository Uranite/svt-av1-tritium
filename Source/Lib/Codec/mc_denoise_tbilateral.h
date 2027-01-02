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
#ifndef MC_DENOISE_TBILATERAL_H_
#define MC_DENOISE_TBILATERAL_H_

#include <stdbool.h>
#include <stdint.h>

#ifdef _MSC_VER
#include <intrin.h>
#endif

#include "mc_denoise.h"

#ifdef __cplusplus
extern "C" {
#endif

#define TBIL_MINS 0.00000000000001
#define TBIL_MAX_DIAMETER 31
#define TBIL_MAX_WINDOW (TBIL_MAX_DIAMETER * TBIL_MAX_DIAMETER)

typedef struct McdTbilCtx {
    McdTbilCfg cfg;
    uint32_t   bitdepth;
    int32_t    pixel_max;
    double*    spatial_weights[3];
    double*    diff_weights[3];
    double     cw_weight[3];
} McdTbilCtx;

int  svt_mcd_tbil_ctx_create(const McdTbilCfg* cfg, uint32_t bitdepth, McdTbilCtx** out);
void svt_mcd_tbil_ctx_destroy(McdTbilCtx** ctx);

// plane_idx 0..2 selects per-plane tables; no aliasing
int svt_mcd_tbil_plane_with_ctx(const McdTbilCtx* ctx, uint32_t plane_idx, const McdPlane* src, McdPlane* dst);

static inline uint32_t mcd_tbil_ctz64(uint64_t x) {
#ifdef _MSC_VER
    unsigned long idx = 0;
    _BitScanForward64(&idx, x);
    return (uint32_t)idx;
#else
    return (uint32_t)__builtin_ctzll(x);
#endif
}

// O(N) 2-level bitmask histogram weighted median; bit-exact with stable insertion sort
// because total and per-value hist[v] accumulate taps in exact raster order.
// Inputs are clamped to [0, 4095]; hist must have capacity >= min(max_val + 1, 4096) (4096 for full 12-bit).
// Never requires memset.
static inline int32_t mcd_tbil_wmed_bitmask(const int32_t* vals, const double* wts, int32_t n, int32_t fallback,
                                            bool cw, int32_t center_val, double cw_weight, double* hist) {
    uint64_t summary = 0;
    uint64_t mask[64];
    double   total = 0.0;

    for (int32_t i = 0; i < n; ++i) {
        const double   w    = wts[i];
        int32_t        vi   = vals[i];
        if (vi < 0) {
            vi = 0;
        } else if (vi > 4095) {
            vi = 4095;
        }
        const uint32_t v    = (uint32_t)vi;
        const uint32_t wi   = v >> 6;
        const uint64_t wbit = 1ull << wi;
        const uint64_t bbit = 1ull << (v & 63u);
        total += w;
        if (!(summary & wbit)) {
            summary |= wbit;
            mask[wi] = bbit;
            hist[v]  = w;
        } else if (!(mask[wi] & bbit)) {
            mask[wi] |= bbit;
            hist[v] = w;
        } else {
            hist[v] += w;
        }
    }
    if (total < TBIL_MINS) {
        return fallback;
    }
    if (cw) {
        int32_t cvi = center_val;
        if (cvi < 0) {
            cvi = 0;
        } else if (cvi > 4095) {
            cvi = 4095;
        }
        const uint32_t v    = (uint32_t)cvi;
        const uint32_t wi   = v >> 6;
        const uint64_t wbit = 1ull << wi;
        const uint64_t bbit = 1ull << (v & 63u);
        total += cw_weight;
        if (!(summary & wbit)) {
            summary |= wbit;
            mask[wi] = bbit;
            hist[v]  = cw_weight;
        } else if (!(mask[wi] & bbit)) {
            mask[wi] |= bbit;
            hist[v] = cw_weight;
        } else {
            hist[v] += cw_weight;
        }
    }

    const double half = total * 0.5;
    double       acc  = 0.0;
    int32_t      last = fallback;
    uint64_t     sm   = summary;
    while (sm) {
        const uint32_t wi = mcd_tbil_ctz64(sm);
        sm &= sm - 1ull;
        uint64_t m = mask[wi];
        while (m) {
            const uint32_t bi = mcd_tbil_ctz64(m);
            m &= m - 1ull;
            const uint32_t v = (wi << 6) | bi;
            acc += hist[v];
            last = (int32_t)v;
            if (acc > half) {
                return (int32_t)v;
            }
        }
    }
    return last;
}

#ifdef __cplusplus
}
#endif

#endif // MC_DENOISE_TBILATERAL_H_
