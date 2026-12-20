/*
 * Copyright (c) 2006, A.G.Balakhnin aka Fizick (MVTools)
 * Copyright (c) 2024-2026, Fredrik Mellbin (MVUtensils)
 * Copyright (c) 2026, Simulp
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

#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "mc_denoise.h"
#include "mc_denoise_internal.h"
#include "mc_denoise_simd.h"
#include "common_dsp_rtcd.h"

#define MCD_BADCOUNT_LIMIT 16

typedef struct McdRawVec {
    int32_t x;
    int32_t y;
    int64_t sad;
} McdRawVec;

struct McdMeScratch {
    McdRawVec* fld[2];
    uint32_t   cap;
    int32_t*   sort_tmp;
    uint32_t   sort_cap;
};


static inline int32_t me_clampi(int32_t v, int32_t lo, int32_t hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static inline int32_t me_imax(int32_t a, int32_t b) {
    return a > b ? a : b;
}

static inline int32_t me_imin(int32_t a, int32_t b) {
    return a < b ? a : b;
}

static inline int32_t me_median3(int32_t a, int32_t b, int32_t c) {
    return me_imax(me_imin(a, b), me_imin(me_imax(a, b), c));
}

static inline int32_t me_absi(int32_t v) {
    return v < 0 ? -v : v;
}

static inline uint32_t me_log2u(uint32_t v) {
    uint32_t r = 0;
    while (v > 1u) {
        v >>= 1;
        r++;
    }
    return r;
}

static uint32_t me_block_aligned_dim(uint32_t size, uint32_t blk, uint32_t ov) {
    if (size <= blk) {
        return blk;
    }
    const uint32_t step   = blk - ov;
    const uint32_t size_b = step * ((size - ov) / step) + ov;
    return (size_b < size) ? (size_b + step) : size;
}

static bool me_valid_blksize(uint32_t bw, uint32_t bh, bool satd) {
    if (satd && bw == 16u && bh == 2u) {
        return false;
    }
    return (bw == 4u && bh == 4u) || (bw == 8u && bh == 4u) || (bw == 8u && bh == 8u) || (bw == 16u && bh == 2u) ||
        (bw == 16u && bh == 8u) || (bw == 16u && bh == 16u) || (bw == 32u && bh == 16u) || (bw == 32u && bh == 32u) ||
        (bw == 64u && bh == 32u) || (bw == 64u && bh == 64u) || (bw == 128u && bh == 64u) ||
        (bw == 128u && bh == 128u);
}

static int32_t me_rescale_to_pel(int32_t v, uint32_t log_from, uint32_t log_to) {
    if (log_to >= log_from) {
        return v * (1 << (log_to - log_from));
    }
    const uint32_t shift = log_from - log_to;
    const int32_t  half  = 1 << (shift - 1u);
    return (v >= 0) ? ((v + half) >> shift) : -((half - v) >> shift);
}

static int me_cmp_i32(const void* a, const void* b) {
    const int32_t va = *(const int32_t*)a;
    const int32_t vb = *(const int32_t*)b;
    return (va > vb) - (va < vb);
}


uint64_t svt_mcd_simd_sad_u8u8_c(const uint8_t* a, int32_t sa, const uint8_t* b, int32_t sb, uint32_t w, uint32_t h,
                                 uint64_t bound) {
    uint64_t sum = 0;
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            const int d = (int)a[x] - (int)b[x];
            sum += (uint64_t)(d < 0 ? -d : d);
        }
        if (bound && sum >= bound) {
            return sum;
        }
        a += sa;
        b += sb;
    }
    return sum;
}

uint64_t svt_mcd_simd_sad_u16u16_c(const uint16_t* a, int32_t sa, const uint16_t* b, int32_t sb, uint32_t w, uint32_t h,
                                   uint64_t bound) {
    uint64_t sum = 0;
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            const int d = (int)a[x] - (int)b[x];
            sum += (uint64_t)(d < 0 ? -d : d);
        }
        if (bound && sum >= bound) {
            return sum;
        }
        a += sa;
        b += sb;
    }
    return sum;
}

uint64_t svt_mcd_simd_sad_u8u16_c(const uint8_t* a, int32_t sa, const uint16_t* b, int32_t sb, uint32_t w, uint32_t h,
                                  uint64_t bound) {
    uint64_t sum = 0;
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            const int d = (int)a[x] - (int)b[x];
            sum += (uint64_t)(d < 0 ? -d : d);
        }
        if (bound && sum >= bound) {
            return sum;
        }
        a += sa;
        b += sb;
    }
    return sum;
}

uint64_t svt_mcd_simd_sad_u16u8_c(const uint16_t* a, int32_t sa, const uint8_t* b, int32_t sb, uint32_t w, uint32_t h,
                                  uint64_t bound) {
    uint64_t sum = 0;
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            const int d = (int)a[x] - (int)b[x];
            sum += (uint64_t)(d < 0 ? -d : d);
        }
        if (bound && sum >= bound) {
            return sum;
        }
        a += sa;
        b += sb;
    }
    return sum;
}

// x264 4x4 hadamard satd: sum(|H*diff*H^T|) >> 1
static inline uint64_t me_satd_4x4(const int32_t d[16]) {
    int32_t  t[16];
    uint64_t sum = 0;

    for (int r = 0; r < 4; ++r) {
        const int32_t* x  = d + 4 * r;
        const int32_t  a0 = x[0] + x[1];
        const int32_t  a1 = x[0] - x[1];
        const int32_t  a2 = x[2] + x[3];
        const int32_t  a3 = x[2] - x[3];
        t[4 * r + 0]      = a0 + a2;
        t[4 * r + 1]      = a1 + a3;
        t[4 * r + 2]      = a0 - a2;
        t[4 * r + 3]      = a1 - a3;
    }
    for (int c = 0; c < 4; ++c) {
        const int32_t a0 = t[c] + t[4 + c];
        const int32_t a1 = t[c] - t[4 + c];
        const int32_t a2 = t[8 + c] + t[12 + c];
        const int32_t a3 = t[8 + c] - t[12 + c];
        const int32_t s0 = a0 + a2;
        const int32_t s1 = a1 + a3;
        const int32_t s2 = a0 - a2;
        const int32_t s3 = a1 - a3;
        sum += (uint64_t)(s0 < 0 ? -s0 : s0) + (uint64_t)(s1 < 0 ? -s1 : s1) + (uint64_t)(s2 < 0 ? -s2 : s2) +
            (uint64_t)(s3 < 0 ? -s3 : s3);
    }
    return sum >> 1;
}

uint64_t svt_mcd_simd_satd_u8u8_c(const uint8_t* a, int32_t sa, const uint8_t* b, int32_t sb, uint32_t w, uint32_t h,
                                  uint64_t bound) {
    uint64_t sum = 0;
    for (uint32_t y = 0; y + 4u <= h; y += 4u) {
        for (uint32_t x = 0; x + 4u <= w; x += 4u) {
            int32_t d[16];
            for (int r = 0; r < 4; ++r) {
                for (int c = 0; c < 4; ++c) {
                    d[4 * r + c] =
                        (int32_t)a[(ptrdiff_t)(y + (uint32_t)r) * sa + x + (uint32_t)c] -
                        (int32_t)b[(ptrdiff_t)(y + (uint32_t)r) * sb + x + (uint32_t)c];
                }
            }
            sum += me_satd_4x4(d);
        }
        if (bound && sum >= bound) {
            return sum;
        }
    }
    return sum;
}

uint64_t svt_mcd_simd_satd_u16u16_c(const uint16_t* a, int32_t sa, const uint16_t* b, int32_t sb, uint32_t w,
                                    uint32_t h, uint64_t bound) {
    uint64_t sum = 0;
    for (uint32_t y = 0; y + 4u <= h; y += 4u) {
        for (uint32_t x = 0; x + 4u <= w; x += 4u) {
            int32_t d[16];
            for (int r = 0; r < 4; ++r) {
                for (int c = 0; c < 4; ++c) {
                    d[4 * r + c] =
                        (int32_t)a[(ptrdiff_t)(y + (uint32_t)r) * sa + x + (uint32_t)c] -
                        (int32_t)b[(ptrdiff_t)(y + (uint32_t)r) * sb + x + (uint32_t)c];
                }
            }
            sum += me_satd_4x4(d);
        }
        if (bound && sum >= bound) {
            return sum;
        }
    }
    return sum;
}


#define CHECKMV_PENALTYNEW (1 << 1)
#define CHECKMV_UPDATEDIR (1 << 2)
#define CHECKMV_UPDATEBESTMV (1 << 3)

typedef struct McdMeLevelCtx {
    const McdPlane*  curp[3];
    const McdPlane*  refp[3];
    const McdPelSet* ref_pel; // non-null only at level 0 (pel >= 1)
    bool             pel_has_chroma;
    bool             highbd;
    bool             chroma;
    bool             use_satd;
    bool             smallest_plane;

    uint32_t blk_w, blk_h;
    uint32_t ov_x, ov_y;
    uint32_t bw_c, bh_c;
    uint32_t n_blks_x, n_blks_y;
    uint32_t pel, log_pel;
    uint32_t x_ss, y_ss;
    uint32_t eff_hpad, eff_vpad;
    uint32_t eff_hpad_c, eff_vpad_c;

    int32_t search_type;
    int32_t search_param;
    int64_t lsad;
    int32_t penalty_new;
    int32_t penalty_zero;
    int32_t pglobal;
    int64_t very_big_sad;

    int32_t   bx_origin[3];
    int32_t   by_origin[3];
    int32_t   dx_min, dx_max, dy_min, dy_max;
    int64_t   lambda;
    McdRawVec best_mv;
    int64_t   min_cost;
    McdRawVec predictor;
    McdRawVec global_mv_pred;

    McdRawVec* vectors;

    McdPelView   ref_view[3];
    McdPelBounds ref_bounds[3];
    const void*  cur_blk[3];
    int32_t     cur_stride[3];
    uint64_t (*sad_y_u8)(const uint8_t*, int32_t, const uint8_t*, int32_t, uint32_t, uint32_t, uint64_t);
    uint64_t (*sad_y_u16)(const uint16_t*, int32_t, const uint16_t*, int32_t, uint32_t, uint32_t, uint64_t);
    uint64_t (*sad_c_u8)(const uint8_t*, int32_t, const uint8_t*, int32_t, uint32_t, uint32_t, uint64_t);
    uint64_t (*sad_c_u16)(const uint16_t*, int32_t, const uint16_t*, int32_t, uint32_t, uint32_t, uint64_t);
} McdMeLevelCtx;

static inline bool me_is_vec_ok(const McdMeLevelCtx* lv, int32_t vx, int32_t vy) {
    return (vx >= lv->dx_min && vy >= lv->dy_min && vx < lv->dx_max && vy < lv->dy_max);
}

static inline McdRawVec me_clip_mv(const McdMeLevelCtx* lv, McdRawVec v) {
    McdRawVec out;
    out.x   = me_imin(me_imax(v.x, lv->dx_min), lv->dx_max - 1);
    out.y   = me_imin(me_imax(v.y, lv->dy_min), lv->dy_max - 1);
    out.sad = v.sad;
    return out;
}

static inline int64_t me_motion_dist(const McdMeLevelCtx* lv, int32_t vx, int32_t vy) {
    const int64_t dx = (int64_t)lv->predictor.x - vx;
    const int64_t dy = (int64_t)lv->predictor.y - vy;
    return (lv->lambda * (dx * dx + dy * dy)) >> 8;
}

static inline uint64_t me_eval_luma_noclamp(const McdMeLevelCtx* lv, int32_t vx, int32_t vy, uint64_t bound) {
    const void* r0 = NULL;
    int32_t     rs = 0;

    if (lv->ref_pel) {
        r0 = mcd_pelview_locate_fast(
            &lv->ref_view[0], (lv->bx_origin[0] << lv->log_pel) + vx, (lv->by_origin[0] << lv->log_pel) + vy, &rs);
    } else {
        const McdPlane* ref = lv->refp[0];
        const int32_t   rx  = lv->bx_origin[0] + vx;
        const int32_t   ry  = lv->by_origin[0] + vy;
        rs                  = (int32_t)ref->stride;
        r0                  = (const uint8_t*)ref->data + ((ptrdiff_t)ry * rs + rx) * (lv->highbd ? 2 : 1);
    }

    if (lv->highbd) {
        return lv->sad_y_u16(
            (const uint16_t*)lv->cur_blk[0], lv->cur_stride[0], (const uint16_t*)r0, rs, lv->blk_w, lv->blk_h, bound);
    }
    return lv->sad_y_u8(
        (const uint8_t*)lv->cur_blk[0], lv->cur_stride[0], (const uint8_t*)r0, rs, lv->blk_w, lv->blk_h, bound);
}

static inline uint64_t me_eval_luma(const McdMeLevelCtx* lv, int32_t vx, int32_t vy, uint64_t bound) {
    const void* r0 = NULL;
    int32_t     rs = 0;

    if (lv->ref_pel) {
        r0 = mcd_pelview_locate_clamped(&lv->ref_view[0],
                                        lv->ref_bounds[0],
                                        (lv->bx_origin[0] << lv->log_pel) + vx,
                                        (lv->by_origin[0] << lv->log_pel) + vy,
                                        &rs);
    } else {
        const McdPlane* ref = lv->refp[0];
        const int32_t   rx  = me_clampi(
            lv->bx_origin[0] + vx, -(int32_t)lv->eff_hpad, (int32_t)ref->w + (int32_t)lv->eff_hpad - (int32_t)lv->blk_w);
        const int32_t ry = me_clampi(
            lv->by_origin[0] + vy, -(int32_t)lv->eff_vpad, (int32_t)ref->h + (int32_t)lv->eff_vpad - (int32_t)lv->blk_h);
        rs = (int32_t)ref->stride;
        r0 = (const uint8_t*)ref->data + ((ptrdiff_t)ry * rs + rx) * (lv->highbd ? 2 : 1);
    }

    if (lv->highbd) {
        return lv->sad_y_u16((const uint16_t*)lv->cur_blk[0], lv->cur_stride[0], (const uint16_t*)r0, rs, lv->blk_w, lv->blk_h, bound);
    }
    return lv->sad_y_u8((const uint8_t*)lv->cur_blk[0], lv->cur_stride[0], (const uint8_t*)r0, rs, lv->blk_w, lv->blk_h, bound);
}

static inline uint64_t me_eval_chroma_plane(const McdMeLevelCtx* lv, uint32_t p, int32_t vx, int32_t vy,
                                            uint64_t bound) {
    const int32_t xbias = (vx < 0) ? ((1 << lv->x_ss) - 1) : 0;
    const int32_t ybias = (vy < 0) ? ((1 << lv->y_ss) - 1) : 0;
    const int32_t vxc   = (vx + xbias) >> lv->x_ss;
    const int32_t vyc   = (vy + ybias) >> lv->y_ss;
    const void*   r0    = NULL;
    int32_t       rs    = 0;

    if (lv->ref_pel && lv->pel_has_chroma) {
        r0 = mcd_pelview_locate_clamped(&lv->ref_view[p],
                                        lv->ref_bounds[p],
                                        (lv->bx_origin[p] << lv->log_pel) + vxc,
                                        (lv->by_origin[p] << lv->log_pel) + vyc,
                                        &rs);
    } else {
        const McdPlane* ref = lv->refp[p];
        const int32_t   ox  = vxc >> lv->log_pel;
        const int32_t   oy  = vyc >> lv->log_pel;
        const int32_t   rx  = me_clampi(lv->bx_origin[p] + ox,
                                        -(int32_t)lv->eff_hpad_c,
                                        (int32_t)ref->w + (int32_t)lv->eff_hpad_c - (int32_t)lv->bw_c);
        const int32_t   ry  = me_clampi(lv->by_origin[p] + oy,
                                        -(int32_t)lv->eff_vpad_c,
                                        (int32_t)ref->h + (int32_t)lv->eff_vpad_c - (int32_t)lv->bh_c);
        rs                  = (int32_t)ref->stride;
        r0                  = (const uint8_t*)ref->data + ((ptrdiff_t)ry * rs + rx) * (lv->highbd ? 2 : 1);
    }

    if (lv->highbd) {
        return lv->sad_c_u16((const uint16_t*)lv->cur_blk[p], lv->cur_stride[p], (const uint16_t*)r0, rs, lv->bw_c, lv->bh_c, bound);
    }
    return lv->sad_c_u8((const uint8_t*)lv->cur_blk[p], lv->cur_stride[p], (const uint8_t*)r0, rs, lv->bw_c, lv->bh_c, bound);
}

static inline int64_t me_raw_sad(const McdMeLevelCtx* lv, int32_t vx, int32_t vy) {
    int64_t s = (int64_t)me_eval_luma(lv, vx, vy, 0);
    if (lv->chroma) {
        s += (int64_t)me_eval_chroma_plane(lv, 1u, vx, vy, 0);
        s += (int64_t)me_eval_chroma_plane(lv, 2u, vx, vy, 0);
    }
    return s;
}

static inline void me_check_mv_flags(McdMeLevelCtx* lv, int32_t vx, int32_t vy, int flags, int32_t* dir, int32_t val) {
    if (!me_is_vec_ok(lv, vx, vy)) {
        return;
    }
    int64_t cost = me_motion_dist(lv, vx, vy);
    if (cost >= lv->min_cost) {
        return;
    }
    const uint64_t bound_y = (uint64_t)(lv->min_cost - cost);
    const int64_t  sad     = (int64_t)me_eval_luma_noclamp(lv, vx, vy, bound_y);
    cost += sad + ((flags & CHECKMV_PENALTYNEW) ? ((lv->penalty_new * sad) >> 8) : 0);
    if (cost >= lv->min_cost) {
        return;
    }
    int64_t saduv = 0;
    if (lv->chroma) {
        const uint64_t bu = (uint64_t)(lv->min_cost - cost);
        const int64_t  su = (int64_t)me_eval_chroma_plane(lv, 1u, vx, vy, bu);
        saduv += su;
        const int64_t cu = cost + su + ((flags & CHECKMV_PENALTYNEW) ? ((lv->penalty_new * su) >> 8) : 0);
        if (cu >= lv->min_cost) {
            return;
        }
        const uint64_t bv = (uint64_t)(lv->min_cost - cu);
        const int64_t  sv = (int64_t)me_eval_chroma_plane(lv, 2u, vx, vy, bv);
        saduv += sv;
        cost += saduv + ((flags & CHECKMV_PENALTYNEW) ? ((lv->penalty_new * saduv) >> 8) : 0);
        if (cost >= lv->min_cost) {
            return;
        }
    }
    if (flags & CHECKMV_UPDATEBESTMV) {
        lv->best_mv.x = vx;
        lv->best_mv.y = vy;
    }
    lv->min_cost    = cost;
    lv->best_mv.sad = sad + saduv;
    if (flags & CHECKMV_UPDATEDIR) {
        *dir = val;
    }
}

static inline void me_check_mv0(McdMeLevelCtx* lv, int32_t vx, int32_t vy) {
    me_check_mv_flags(lv, vx, vy, CHECKMV_UPDATEBESTMV, NULL, 0);
}

static inline void me_check_mv(McdMeLevelCtx* lv, int32_t vx, int32_t vy) {
    me_check_mv_flags(lv, vx, vy, CHECKMV_PENALTYNEW | CHECKMV_UPDATEBESTMV, NULL, 0);
}

static inline void me_check_mv2(McdMeLevelCtx* lv, int32_t vx, int32_t vy, int32_t* dir, int32_t val) {
    me_check_mv_flags(lv, vx, vy, CHECKMV_PENALTYNEW | CHECKMV_UPDATEDIR | CHECKMV_UPDATEBESTMV, dir, val);
}

static inline void me_check_mvdir(McdMeLevelCtx* lv, int32_t vx, int32_t vy, int32_t* dir, int32_t val) {
    me_check_mv_flags(lv, vx, vy, CHECKMV_PENALTYNEW | CHECKMV_UPDATEDIR, dir, val);
}


static void me_diamond_search(McdMeLevelCtx* lv, int32_t length) {
    enum { Right = 1, Left = 2, Down = 4, Up = 8 };
    int32_t direction = 15;
    while (direction > 0) {
        int32_t dx       = lv->best_mv.x;
        int32_t dy       = lv->best_mv.y;
        int32_t last_dir = direction;
        direction        = 0;

        if (last_dir & Right) me_check_mv2(lv, dx + length, dy, &direction, Right);
        if (last_dir & Left) me_check_mv2(lv, dx - length, dy, &direction, Left);
        if (last_dir & Down) me_check_mv2(lv, dx, dy + length, &direction, Down);
        if (last_dir & Up) me_check_mv2(lv, dx, dy - length, &direction, Up);

        if (direction) {
            last_dir = direction;
            dx       = lv->best_mv.x;
            dy       = lv->best_mv.y;
            if (last_dir & (Right | Left)) {
                me_check_mv2(lv, dx, dy + length, &direction, Down);
                me_check_mv2(lv, dx, dy - length, &direction, Up);
            } else {
                me_check_mv2(lv, dx + length, dy, &direction, Right);
                me_check_mv2(lv, dx - length, dy, &direction, Left);
            }
        } else {
            switch (last_dir) {
            case Right:
                me_check_mv2(lv, dx + length, dy + length, &direction, Right | Down);
                me_check_mv2(lv, dx + length, dy - length, &direction, Right | Up);
                break;
            case Left:
                me_check_mv2(lv, dx - length, dy + length, &direction, Left | Down);
                me_check_mv2(lv, dx - length, dy - length, &direction, Left | Up);
                break;
            case Down:
                me_check_mv2(lv, dx + length, dy + length, &direction, Right | Down);
                me_check_mv2(lv, dx - length, dy + length, &direction, Left | Down);
                break;
            case Up:
                me_check_mv2(lv, dx + length, dy - length, &direction, Right | Up);
                me_check_mv2(lv, dx - length, dy - length, &direction, Left | Up);
                break;
            case Right | Down:
                me_check_mv2(lv, dx + length, dy + length, &direction, Right | Down);
                me_check_mv2(lv, dx - length, dy + length, &direction, Left | Down);
                me_check_mv2(lv, dx + length, dy - length, &direction, Right | Up);
                break;
            case Left | Down:
                me_check_mv2(lv, dx + length, dy + length, &direction, Right | Down);
                me_check_mv2(lv, dx - length, dy + length, &direction, Left | Down);
                me_check_mv2(lv, dx - length, dy - length, &direction, Left | Up);
                break;
            case Right | Up:
                me_check_mv2(lv, dx + length, dy + length, &direction, Right | Down);
                me_check_mv2(lv, dx - length, dy - length, &direction, Left | Up);
                me_check_mv2(lv, dx + length, dy - length, &direction, Right | Up);
                break;
            case Left | Up:
                me_check_mv2(lv, dx - length, dy - length, &direction, Left | Up);
                me_check_mv2(lv, dx - length, dy + length, &direction, Left | Down);
                me_check_mv2(lv, dx + length, dy - length, &direction, Right | Up);
                break;
            default:
                me_check_mv2(lv, dx + length, dy + length, &direction, Right | Down);
                me_check_mv2(lv, dx - length, dy + length, &direction, Left | Down);
                me_check_mv2(lv, dx + length, dy - length, &direction, Right | Up);
                me_check_mv2(lv, dx - length, dy - length, &direction, Left | Up);
                break;
            }
        }
    }
}

static void me_expanding_search(McdMeLevelCtx* lv, int32_t r, int32_t s, int32_t mvx, int32_t mvy) {
    for (int32_t i = -r + s; i < r; i += s) {
        me_check_mv(lv, mvx + i, mvy - r);
        me_check_mv(lv, mvx + i, mvy + r);
    }
    for (int32_t j = -r + s; j < r; j += s) {
        me_check_mv(lv, mvx - r, mvy + j);
        me_check_mv(lv, mvx + r, mvy + j);
    }
    me_check_mv(lv, mvx - r, mvy - r);
    me_check_mv(lv, mvx - r, mvy + r);
    me_check_mv(lv, mvx + r, mvy - r);
    me_check_mv(lv, mvx + r, mvy + r);
}

static void me_hex2_search(McdMeLevelCtx* lv, int32_t me_range) {
    static const int32_t mod6m1[8]  = {5, 0, 1, 2, 3, 4, 5, 0};
    static const int32_t hex2[8][2] = {{-1, -2}, {-2, 0}, {-1, 2}, {1, 2}, {2, 0}, {1, -2}, {-1, -2}, {-2, 0}};
    int32_t              dir        = -2;
    int32_t              bmx        = lv->best_mv.x;
    int32_t              bmy        = lv->best_mv.y;

    if (me_range > 1) {
        me_check_mvdir(lv, bmx - 2, bmy, &dir, 0);
        me_check_mvdir(lv, bmx - 1, bmy + 2, &dir, 1);
        me_check_mvdir(lv, bmx + 1, bmy + 2, &dir, 2);
        me_check_mvdir(lv, bmx + 2, bmy, &dir, 3);
        me_check_mvdir(lv, bmx + 1, bmy - 2, &dir, 4);
        me_check_mvdir(lv, bmx - 1, bmy - 2, &dir, 5);

        if (dir != -2) {
            bmx += hex2[dir + 1][0];
            bmy += hex2[dir + 1][1];
            for (int32_t i = 1; i < me_range / 2 && me_is_vec_ok(lv, bmx, bmy); ++i) {
                const int32_t odir = mod6m1[dir + 1];
                dir                = -2;
                me_check_mvdir(lv, bmx + hex2[odir + 0][0], bmy + hex2[odir + 0][1], &dir, odir - 1);
                me_check_mvdir(lv, bmx + hex2[odir + 1][0], bmy + hex2[odir + 1][1], &dir, odir);
                me_check_mvdir(lv, bmx + hex2[odir + 2][0], bmy + hex2[odir + 2][1], &dir, odir + 1);
                if (dir == -2) {
                    break;
                }
                bmx += hex2[dir + 1][0];
                bmy += hex2[dir + 1][1];
            }
        }
        lv->best_mv.x = bmx;
        lv->best_mv.y = bmy;
    }
    me_expanding_search(lv, 1, 1, bmx, bmy);
}

static void me_cross_search(McdMeLevelCtx* lv, int32_t start, int32_t x_max, int32_t y_max, int32_t mvx, int32_t mvy) {
    for (int32_t i = start; i < x_max; i += 2) {
        me_check_mv(lv, mvx - i, mvy);
        me_check_mv(lv, mvx + i, mvy);
    }
    for (int32_t j = start; j < y_max; j += 2) {
        me_check_mv(lv, mvx, mvy - j);
        me_check_mv(lv, mvx, mvy + j);
    }
}

static void me_umh_search(McdMeLevelCtx* lv, int32_t me_range, int32_t omx, int32_t omy) {
    static const int32_t hex4[16][2] = {{-4, 2},
                                        {-4, 1},
                                        {-4, 0},
                                        {-4, -1},
                                        {-4, -2},
                                        {4, -2},
                                        {4, -1},
                                        {4, 0},
                                        {4, 1},
                                        {4, 2},
                                        {2, 3},
                                        {0, 4},
                                        {-2, 3},
                                        {-2, -3},
                                        {0, -4},
                                        {2, -3}};
    me_cross_search(lv, 1, me_range, me_range, omx, omy);
    int32_t i = 1;
    do {
        for (int j = 0; j < 16; ++j) {
            me_check_mv(lv, omx + hex4[j][0] * i, omy + hex4[j][1] * i);
        }
    } while (++i <= me_range / 4);
    me_hex2_search(lv, me_range);
}

static void me_refine(McdMeLevelCtx* lv) {
    switch (lv->search_type) {
    case MCD_SEARCH_LOGARITHMIC:
        for (int32_t i = lv->search_param; i > 0; i /= 2) {
            me_diamond_search(lv, i);
        }
        break;
    case MCD_SEARCH_EXHAUSTIVE: {
        const int32_t mvx = lv->best_mv.x;
        const int32_t mvy = lv->best_mv.y;
        for (int32_t i = 1; i <= lv->search_param; ++i) {
            me_expanding_search(lv, i, 1, mvx, mvy);
        }
        break;
    }
    case MCD_SEARCH_HEX2:
        me_hex2_search(lv, lv->search_param);
        break;
    case MCD_SEARCH_UMH:
        me_umh_search(lv, lv->search_param, lv->best_mv.x, lv->best_mv.y);
        break;
    case MCD_SEARCH_HORIZONTAL: {
        const int32_t mvx = lv->best_mv.x;
        const int32_t mvy = lv->best_mv.y;
        for (int32_t i = 1; i <= lv->search_param; ++i) {
            me_check_mv(lv, mvx - i, mvy);
            me_check_mv(lv, mvx + i, mvy);
        }
        break;
    }
    case MCD_SEARCH_VERTICAL: {
        const int32_t mvx = lv->best_mv.x;
        const int32_t mvy = lv->best_mv.y;
        for (int32_t i = 1; i <= lv->search_param; ++i) {
            me_check_mv(lv, mvx, mvy - i);
            me_check_mv(lv, mvx, mvy + i);
        }
        break;
    }
    default:
        me_hex2_search(lv, lv->search_param);
        break;
    }
}


static void me_fetch_predictors(McdMeLevelCtx* lv, int32_t blk_idx, int32_t blkx, int32_t blky, int32_t scan_dir,
                                McdRawVec preds[4]) {
    const McdRawVec zero = {0, 0, 0};
    const int32_t   nbx  = (int32_t)lv->n_blks_x;
    const int32_t   nby  = (int32_t)lv->n_blks_y;

    if ((scan_dir == 1 && blkx > 0) || (scan_dir == -1 && blkx < nbx - 1)) {
        preds[1] = me_clip_mv(lv, lv->vectors[blk_idx - scan_dir]);
    } else {
        preds[1] = me_clip_mv(lv, zero);
    }

    if (blky > 0) {
        preds[2] = me_clip_mv(lv, lv->vectors[blk_idx - nbx]);
    } else {
        preds[2] = me_clip_mv(lv, zero);
    }

    if ((blky < nby - 1) && ((scan_dir == 1 && blkx < nbx - 1) || (scan_dir == -1 && blkx > 0))) {
        preds[3] = me_clip_mv(lv, lv->vectors[blk_idx + nbx + scan_dir]);
    } else if ((blky > 0) && ((scan_dir == 1 && blkx < nbx - 1) || (scan_dir == -1 && blkx > 0))) {
        preds[3] = me_clip_mv(lv, lv->vectors[blk_idx - nbx + scan_dir]);
    } else {
        preds[3] = me_clip_mv(lv, zero);
    }

    if (blky > 0) {
        preds[0].x   = me_median3(preds[1].x, preds[2].x, preds[3].x);
        preds[0].y   = me_median3(preds[1].y, preds[2].y, preds[3].y);
        int64_t msad = preds[1].sad;
        if (preds[2].sad > msad) msad = preds[2].sad;
        if (preds[3].sad > msad) msad = preds[3].sad;
        preds[0].sad = msad;
    } else {
        preds[0] = preds[1];
    }

    if (lv->smallest_plane) {
        lv->predictor = preds[0];
    }
    int64_t denom = lv->lsad + (lv->predictor.sad >> 1);
    if (denom < 1) {
        denom = 1;
    }
    const double scale = (double)lv->lsad / (double)denom;
    lv->lambda         = (int64_t)((double)lv->lambda * scale * scale);
}

static void me_pseudo_epz_search(McdMeLevelCtx* lv, int32_t blk_idx, int32_t blkx, int32_t blky, int32_t scan_dir,
                                 int64_t bad_sad, int32_t bad_range, bool try_many, int64_t early_exit_sad,
                                 int32_t* bad_count) {
    McdRawVec best_many[8];
    int64_t   min_cost_many[8];
    memset(min_cost_many, 0, sizeof(min_cost_many));

    lv->best_mv.x     = 0;
    lv->best_mv.y     = 0;
    const int64_t sz  = me_raw_sad(lv, 0, 0);
    lv->best_mv.sad   = sz;
    lv->min_cost      = sz + ((lv->penalty_zero * sz) >> 8);

    if (try_many) {
        me_refine(lv);
        best_many[0]     = lv->best_mv;
        min_cost_many[0] = lv->min_cost;
    }

    lv->global_mv_pred = me_clip_mv(lv, lv->global_mv_pred);
    const int64_t sg   = (lv->global_mv_pred.x == 0 && lv->global_mv_pred.y == 0)
        ? sz
        : me_raw_sad(lv, lv->global_mv_pred.x, lv->global_mv_pred.y);
    int64_t       cost = sg + ((lv->pglobal * sg) >> 8);
    if (cost < lv->min_cost || try_many) {
        lv->best_mv.x   = lv->global_mv_pred.x;
        lv->best_mv.y   = lv->global_mv_pred.y;
        lv->best_mv.sad = sg;
        lv->min_cost    = cost;
    }
    if (try_many) {
        me_refine(lv);
        best_many[1]     = lv->best_mv;
        min_cost_many[1] = lv->min_cost;
    }

    McdRawVec preds[4];
    me_fetch_predictors(lv, blk_idx, blkx, blky, scan_dir, preds);

    const int64_t sp = (lv->predictor.x == 0 && lv->predictor.y == 0)
        ? sz
        : ((lv->predictor.x == lv->global_mv_pred.x && lv->predictor.y == lv->global_mv_pred.y)
               ? sg
               : me_raw_sad(lv, lv->predictor.x, lv->predictor.y));
    cost             = sp;
    if (cost < lv->min_cost || try_many) {
        lv->best_mv.x   = lv->predictor.x;
        lv->best_mv.y   = lv->predictor.y;
        lv->best_mv.sad = sp;
        lv->min_cost    = cost;
    }
    if (early_exit_sad > 0 && !try_many && lv->best_mv.sad <= early_exit_sad) {
        lv->vectors[blk_idx] = lv->best_mv;
        return;
    }
    if (try_many) {
        me_refine(lv);
        best_many[2]     = lv->best_mv;
        min_cost_many[2] = lv->min_cost;
    }

    for (int i = 0; i < 4; ++i) {
        if ((preds[i].x == 0 && preds[i].y == 0) ||
            (preds[i].x == lv->global_mv_pred.x && preds[i].y == lv->global_mv_pred.y) ||
            (preds[i].x == lv->predictor.x && preds[i].y == lv->predictor.y)) {
            preds[i].x = INT32_MIN;
        }
    }
    for (int i = 0; i < 4; ++i) {
        if (preds[i].x == INT32_MIN) {
            if (try_many) {
                min_cost_many[i + 3] = lv->very_big_sad + 1;
            }
            continue;
        }
        for (int j = i + 1; j < 4; ++j) {
            if (preds[j].x == preds[i].x && preds[j].y == preds[i].y) {
                preds[j].x = INT32_MIN;
            }
        }
        if (try_many) {
            lv->min_cost = lv->very_big_sad + 1;
        }
        me_check_mv0(lv, preds[i].x, preds[i].y);
        if (try_many) {
            me_refine(lv);
            best_many[i + 3]     = lv->best_mv;
            min_cost_many[i + 3] = lv->min_cost;
        }
    }

    if (try_many) {
        lv->min_cost = lv->very_big_sad + 1;
        for (int i = 0; i < 7; ++i) {
            if (min_cost_many[i] < lv->min_cost) {
                lv->best_mv  = best_many[i];
                lv->min_cost = min_cost_many[i];
            }
        }
    } else {
        me_refine(lv);
    }

    const int64_t found_sad = lv->best_mv.sad;
    if (blk_idx > 1 && found_sad > (bad_sad + bad_sad * (*bad_count) / MCD_BADCOUNT_LIMIT)) {
        (*bad_count)++;
        if (bad_range > 0) {
            me_umh_search(lv, bad_range << lv->log_pel, 0, 0);
        } else if (bad_range < 0) {
            const int32_t step = 1 << lv->log_pel;
            for (int32_t r = 1; r < (-bad_range) * step; r += step) {
                me_expanding_search(lv, r, step, 0, 0);
                if (lv->best_mv.sad < found_sad / 4) {
                    break;
                }
            }
        }
        const int32_t mvx = lv->best_mv.x;
        const int32_t mvy = lv->best_mv.y;
        for (int32_t r = 1; r < (int32_t)lv->pel; ++r) {
            me_expanding_search(lv, r, 1, mvx, mvy);
        }
    }

    lv->vectors[blk_idx] = lv->best_mv;
}

static void me_estimate_global_mv_doubled(const McdRawVec* vecs, uint32_t count, McdMeScratch* sc, McdRawVec* out_gmv) {
    if (count == 0) {
        out_gmv->x   = 0;
        out_gmv->y   = 0;
        out_gmv->sad = -1;
        return;
    }

    struct {
        int32_t val;
        int32_t cnt;
    } px[64], py[64];
    int32_t nx = 0, ny = 0;
    bool    ok = true;

    for (uint32_t i = 0; i < count && ok; ++i) {
        const int32_t vx = vecs[i].x;
        int32_t       j;
        for (j = 0; j < nx; ++j) {
            if (px[j].val == vx) {
                px[j].cnt++;
                break;
            }
        }
        if (j == nx) {
            if (nx >= 64) {
                ok = false;
            } else {
                px[nx].val = vx;
                px[nx].cnt = 1;
                nx++;
            }
        }
    }
    for (uint32_t i = 0; i < count && ok; ++i) {
        const int32_t vy = vecs[i].y;
        int32_t       j;
        for (j = 0; j < ny; ++j) {
            if (py[j].val == vy) {
                py[j].cnt++;
                break;
            }
        }
        if (j == ny) {
            if (ny >= 64) {
                ok = false;
            } else {
                py[ny].val = vy;
                py[ny].cnt = 1;
                ny++;
            }
        }
    }

    int32_t medianx = 0, mediany = 0;
    if (ok) {
        int32_t bc = px[0].cnt;
        medianx    = px[0].val;
        for (int32_t i = 1; i < nx; ++i) {
            if (px[i].cnt > bc) {
                bc      = px[i].cnt;
                medianx = px[i].val;
            }
        }
        bc      = py[0].cnt;
        mediany = py[0].val;
        for (int32_t i = 1; i < ny; ++i) {
            if (py[i].cnt > bc) {
                bc      = py[i].cnt;
                mediany = py[i].val;
            }
        }
    } else {
        int32_t* vals = NULL;
        int32_t* own  = NULL;
        if (sc && sc->sort_cap >= count) {
            vals = sc->sort_tmp;
        } else {
            own  = (int32_t*)malloc((size_t)count * sizeof(int32_t));
            vals = own;
        }
        if (vals) {
            for (uint32_t i = 0; i < count; ++i) vals[i] = vecs[i].x;
            qsort(vals, count, sizeof(int32_t), me_cmp_i32);
            medianx       = vals[0];
            int32_t bc = 1, cc = 1;
            for (uint32_t i = 1; i < count; ++i) {
                if (vals[i] == vals[i - 1]) {
                    if (++cc > bc) {
                        bc      = cc;
                        medianx = vals[i];
                    }
                } else {
                    cc = 1;
                }
            }
            for (uint32_t i = 0; i < count; ++i) vals[i] = vecs[i].y;
            qsort(vals, count, sizeof(int32_t), me_cmp_i32);
            mediany = vals[0];
            bc = 1, cc = 1;
            for (uint32_t i = 1; i < count; ++i) {
                if (vals[i] == vals[i - 1]) {
                    if (++cc > bc) {
                        bc      = cc;
                        mediany = vals[i];
                    }
                } else {
                    cc = 1;
                }
            }
            free(own);
        }
    }

    int64_t meanvx = 0, meanvy = 0;
    int32_t num = 0;
    for (uint32_t i = 0; i < count; ++i) {
        if (me_absi(vecs[i].x - medianx) < 6 && me_absi(vecs[i].y - mediany) < 6) {
            meanvx += vecs[i].x;
            meanvy += vecs[i].y;
            num++;
        }
    }
    if (num > 0) {
        out_gmv->x = (int32_t)(2 * meanvx / num);
        out_gmv->y = (int32_t)(2 * meanvy / num);
    } else {
        out_gmv->x = 2 * medianx;
        out_gmv->y = 2 * mediany;
    }
}

static void me_interp_from_parent(const McdRawVec* parent, uint32_t p_nbx, uint32_t p_nby, uint32_t p_log_pel,
                                  McdRawVec* child, uint32_t c_nbx, uint32_t c_nby, uint32_t c_log_pel, uint32_t blk_w,
                                  uint32_t blk_h, uint32_t ov_x, uint32_t ov_y) {
    int32_t norm_factor = 3 - (int32_t)c_log_pel + (int32_t)p_log_pel;
    int32_t mul_factor  = (norm_factor < 0) ? -norm_factor : 0;
    if (norm_factor < 0) {
        norm_factor = 0;
    }
    const int64_t normov = (int64_t)(blk_w - ov_x) * (int64_t)(blk_h - ov_y);
    const int64_t aoddx  = (int64_t)blk_w * 3 - (int64_t)ov_x * 2;
    const int64_t aevenx = (int64_t)blk_w * 3 - (int64_t)ov_x * 4;
    const int64_t aoddy  = (int64_t)blk_h * 3 - (int64_t)ov_y * 2;
    const int64_t aeveny = (int64_t)blk_h * 3 - (int64_t)ov_y * 4;

    uint32_t idx = 0;
    for (uint32_t l = 0; l < c_nby; ++l) {
        for (uint32_t k = 0; k < c_nbx; ++k, ++idx) {
            McdRawVec v1, v2, v3, v4;
            int32_t   i = (int32_t)k;
            int32_t   j = (int32_t)l;
            if (i >= (int32_t)(2u * p_nbx)) i = (int32_t)(2u * p_nbx) - 1;
            if (j >= (int32_t)(2u * p_nby)) j = (int32_t)(2u * p_nby) - 1;
            const int32_t offx = -1 + 2 * (i & 1);
            const int32_t offy = -1 + 2 * (j & 1);
            const int32_t pi   = i / 2;
            const int32_t pj   = j / 2;

            if ((i == 0) || (i >= (int32_t)(2u * p_nbx) - 1)) {
                if ((j == 0) || (j >= (int32_t)(2u * p_nby) - 1)) {
                    v1 = v2 = v3 = v4 = parent[(size_t)pj * p_nbx + (size_t)pi];
                } else {
                    v1 = v2 = parent[(size_t)pj * p_nbx + (size_t)pi];
                    v3 = v4 = parent[(size_t)(pj + offy) * p_nbx + (size_t)pi];
                }
            } else if ((j == 0) || (j >= (int32_t)(2u * p_nby) - 1)) {
                v1 = v2 = parent[(size_t)pj * p_nbx + (size_t)pi];
                v3 = v4 = parent[(size_t)pj * p_nbx + (size_t)(pi + offx)];
            } else {
                v1 = parent[(size_t)pj * p_nbx + (size_t)pi];
                v2 = parent[(size_t)pj * p_nbx + (size_t)(pi + offx)];
                v3 = parent[(size_t)(pj + offy) * p_nbx + (size_t)pi];
                v4 = parent[(size_t)(pj + offy) * p_nbx + (size_t)(pi + offx)];
            }

            int64_t vx, vy, temp_sad;
            if (ov_x == 0 && ov_y == 0) {
                vx       = 9 * (int64_t)v1.x + 3 * (int64_t)v2.x + 3 * (int64_t)v3.x + (int64_t)v4.x;
                vy       = 9 * (int64_t)v1.y + 3 * (int64_t)v2.y + 3 * (int64_t)v3.y + (int64_t)v4.y;
                temp_sad = 9 * v1.sad + 3 * v2.sad + 3 * v3.sad + v4.sad + 8;
            } else {
                const int64_t ax1 = (offx > 0) ? aoddx : aevenx;
                const int64_t ax2 = (int64_t)(blk_w - ov_x) * 4 - ax1;
                const int64_t ay1 = (offy > 0) ? aoddy : aeveny;
                const int64_t ay2 = (int64_t)(blk_h - ov_y) * 4 - ay1;
                const int64_t a11 = ax1 * ay1, a12 = ax1 * ay2, a21 = ax2 * ay1, a22 = ax2 * ay2;
                vx       = (a11 * v1.x + a21 * v2.x + a12 * v3.x + a22 * v4.x) / normov;
                vy       = (a11 * v1.y + a21 * v2.y + a12 * v3.y + a22 * v4.y) / normov;
                temp_sad = (a11 * v1.sad + a21 * v2.sad + a12 * v3.sad + a22 * v4.sad) / normov;
            }
            child[idx].x   = (int32_t)((vx >> norm_factor) * (1 << mul_factor));
            child[idx].y   = (int32_t)((vy >> norm_factor) * (1 << mul_factor));
            child[idx].sad = temp_sad >> 4;
        }
    }
}


static double me_thscd_scale_factor(uint32_t blk_w, uint32_t blk_h, bool chroma, uint32_t x_ss, uint32_t y_ss,
                                    uint32_t bitdepth) {
    const double luma_scale   = (double)(blk_w * blk_h) / 64.0;
    const double chroma_ratio = (double)((1u << x_ss) * (1u << y_ss));
    const double chroma_fac   = chroma ? (1.0 + 2.0 / chroma_ratio) : 1.0;
    const double depth_scale  = (double)((1u << bitdepth) - 1u) / 255.0;
    return luma_scale * chroma_fac * depth_scale;
}

static bool me_is_scene_change(const McdVector* vecs, uint32_t count, uint32_t blk_w, uint32_t blk_h, bool chroma,
                               uint32_t x_ss, uint32_t y_ss, uint32_t bitdepth, int32_t thscd1, float thscd2) {
    if (count == 0) {
        return false;
    }
    const double  scale    = me_thscd_scale_factor(blk_w, blk_h, chroma, x_ss, y_ss, bitdepth);
    const int64_t th1      = (int64_t)((double)thscd1 * scale + 0.5);
    const float   th2_blks = (float)((double)thscd2 * (double)count / 100.0);
    uint32_t      changed  = 0;
    for (uint32_t i = 0; i < count; ++i) {
        if (vecs[i].sad > th1) {
            changed++;
        }
    }
    if (changed == 0) {
        return false;
    }
    return ((float)changed > th2_blks);
}

static int32_t me_sad_to_norm(int64_t sad_raw, uint32_t blk_area, bool chroma, uint32_t x_ss, uint32_t y_ss,
                              uint32_t bitdepth) {
    if (sad_raw <= 0) {
        return 0;
    }
    if (!chroma) {
        const uint64_t pmax = (1ull << bitdepth) - 1u;
        return (int32_t)(((uint64_t)sad_raw * 255ull * 64ull + (pmax * blk_area) / 2u) / (pmax * blk_area));
    }
    return mcd_norm_sad((uint64_t)sad_raw, blk_area, x_ss, y_ss, bitdepth);
}


int svt_mcd_me_scratch_create(McdMeScratch** out) {
    if (!out) {
        return MCD_ERR_PARAM;
    }
    *out             = NULL;
    McdMeScratch* sc = (McdMeScratch*)calloc(1, sizeof(*sc));
    if (!sc) {
        return MCD_ERR_NOMEM;
    }
    *out = sc;
    return MCD_SUCCESS;
}

void svt_mcd_me_scratch_destroy(McdMeScratch** s) {
    if (!s || !*s) {
        return;
    }
    free((*s)->fld[0]);
    free((*s)->fld[1]);
    free((*s)->sort_tmp);
    free(*s);
    *s = NULL;
}

static int me_scratch_fit(McdMeScratch* sc, uint32_t n) {
    if (!sc || sc->cap >= n) {
        return MCD_SUCCESS;
    }
    for (int i = 0; i < 2; ++i) {
        McdRawVec* p = (McdRawVec*)realloc(sc->fld[i], (size_t)n * sizeof(McdRawVec));
        if (!p) {
            return MCD_ERR_NOMEM;
        }
        sc->fld[i] = p;
    }
    sc->cap = n;
    if (sc->sort_cap < n) {
        int32_t* sp = (int32_t*)realloc(sc->sort_tmp, (size_t)n * sizeof(int32_t));
        if (sp) {
            sc->sort_tmp = sp;
            sc->sort_cap = n;
        }
    }
    return MCD_SUCCESS;
}

static int me_frames_ok(const McdFrame* cur, const McdFrame* ref) {
    if (!cur || !ref || !cur->pyr || !ref->pyr) {
        return 0;
    }
    if (cur->num_planes != ref->num_planes || (cur->num_planes != 1u && cur->num_planes != 3u)) {
        return 0;
    }
    if (cur->planes[0].w != ref->planes[0].w || cur->planes[0].h != ref->planes[0].h ||
        cur->bitdepth != ref->bitdepth || cur->x_ss != ref->x_ss || cur->y_ss != ref->y_ss) {
        return 0;
    }
    return cur->planes[0].w > 0 && cur->planes[0].h > 0;
}

static McdPelSet* me_get_ref_pel(const McdFrame* ref, uint32_t hpad, uint32_t vpad, uint32_t want_planes, int* own,
                                 bool* has_chroma) {
    *own        = 0;
    *has_chroma = false;
    if (ref->me_pel_valid && ref->me_pel) {
        McdPelSet* p = (McdPelSet*)ref->me_pel;
        if (svt_mcd_pelset_hpad(p) >= hpad && svt_mcd_pelset_vpad(p) >= vpad) {
            if (want_planes > 1u) {
                const void* r0 = NULL;
                int32_t     st = 0;
                svt_mcd_pelset_locate(p, 1u, 0, 0, 1u, 1u, 1u, &r0, &st);
                *has_chroma = (r0 != NULL);
            }
            return p;
        }
    }
    const McdPlane* src = ref->prefiltered ? ref->fplanes : ref->planes;
    McdPelSet*      pel = NULL;
    if (svt_mcd_pelset_create_mvu(src, want_planes, ref->x_ss, ref->y_ss, ref->bitdepth, hpad, vpad, 2u, 2, NULL, &pel) !=
        MCD_SUCCESS) {
        return NULL;
    }
    *own        = 1;
    *has_chroma = (want_planes > 1u);
    return pel;
}


typedef struct McdMeFinestBandCtx {
    McdMeLevelCtx base_lv;
    McdRawVec*    fld_cur;
    uint32_t      cur_nbx;
    uint32_t      cur_nby;
    uint32_t      step_x;
    uint32_t      step_y;
    uint32_t      band_h;
    int64_t       lambda_lvl;
    int64_t       bad_sad_scaled;
    int32_t       badrange;
    int64_t       early_exit_sad;
    uint32_t      x_ss;
    uint32_t      y_ss;
    bool          meander;
    bool          chroma;
    bool          deferred_chroma;
    bool          try_many_lvl;
} McdMeFinestBandCtx;

static void mcd_me_finest_band_worker(void* ctx_ptr, uint32_t b_start, uint32_t b_end, uint32_t worker_id) {
    (void)worker_id;
    const McdMeFinestBandCtx* jc      = (const McdMeFinestBandCtx*)ctx_ptr;
    McdMeLevelCtx             lv      = jc->base_lv;
    const int32_t             hpad_s  = (int32_t)lv.eff_hpad;
    const int32_t             vpad_s  = (int32_t)lv.eff_vpad;
    const int32_t             ref_w   = (int32_t)lv.refp[0]->w;
    const int32_t             ref_h   = (int32_t)lv.refp[0]->h;
    const int32_t             esz     = lv.highbd ? 2 : 1;
    const uint32_t            cur_nbx = jc->cur_nbx;
    const uint32_t            blk_w   = lv.blk_w;
    const uint32_t            blk_h   = lv.blk_h;

    for (uint32_t bi = b_start; bi < b_end; ++bi) {
        const uint32_t by0 = bi * jc->band_h;
        const uint32_t by1 = (by0 + jc->band_h < jc->cur_nby) ? (by0 + jc->band_h) : jc->cur_nby;
        lv.vectors         = jc->fld_cur + (size_t)by0 * cur_nbx;
        lv.n_blks_y        = by1 - by0;
        int32_t bad_count  = 0;

        for (uint32_t blky = by0; blky < by1; ++blky) {
            const int32_t blky_local = (int32_t)(blky - by0);
            const int32_t scan_dir   = ((blky & 1u) == 0u || !jc->meander) ? 1 : -1;
            const int32_t blkx_init  = (scan_dir == 1) ? 0 : (int32_t)cur_nbx - 1;
            const int32_t y0         = (int32_t)(blky * jc->step_y);
            lv.by_origin[0]          = y0;
            if (jc->chroma) {
                lv.by_origin[1] = y0 >> jc->y_ss;
                lv.by_origin[2] = y0 >> jc->y_ss;
            }
            lv.dy_min = -((y0 + vpad_s) << lv.log_pel);
            lv.dy_max = (ref_h + vpad_s - y0 - (int32_t)blk_h) << lv.log_pel;
            if (lv.dy_max <= lv.dy_min) {
                lv.dy_max = lv.dy_min + 1;
            }

            for (uint32_t iblkx = 0; iblkx < cur_nbx; ++iblkx) {
                const int32_t blkx          = blkx_init + (int32_t)iblkx * scan_dir;
                const int32_t blk_idx_local = blky_local * (int32_t)cur_nbx + blkx;
                const int32_t x0            = blkx * (int32_t)jc->step_x;
                lv.bx_origin[0]             = x0;
                lv.cur_blk[0] = (const uint8_t*)lv.curp[0]->data +
                    ((ptrdiff_t)lv.by_origin[0] * lv.cur_stride[0] + lv.bx_origin[0]) * esz;
                if (jc->chroma) {
                    lv.bx_origin[1] = x0 >> jc->x_ss;
                    lv.bx_origin[2] = x0 >> jc->x_ss;
                    lv.cur_blk[1]   = (const uint8_t*)lv.curp[1]->data +
                        ((ptrdiff_t)lv.by_origin[1] * lv.cur_stride[1] + lv.bx_origin[1]) * esz;
                    lv.cur_blk[2]   = (const uint8_t*)lv.curp[2]->data +
                        ((ptrdiff_t)lv.by_origin[2] * lv.cur_stride[2] + lv.bx_origin[2]) * esz;
                }
                lv.dx_min = -((x0 + hpad_s) << lv.log_pel);
                lv.dx_max = (ref_w + hpad_s - x0 - (int32_t)blk_w) << lv.log_pel;
                if (lv.dx_max <= lv.dx_min) {
                    lv.dx_max = lv.dx_min + 1;
                }
                lv.lambda    = (blky_local == 0) ? 0 : jc->lambda_lvl;
                lv.predictor = me_clip_mv(&lv, lv.vectors[blk_idx_local]);

                me_pseudo_epz_search(&lv,
                                     blk_idx_local,
                                     blkx,
                                     blky_local,
                                     scan_dir,
                                     jc->bad_sad_scaled,
                                     jc->badrange,
                                     jc->try_many_lvl,
                                     jc->early_exit_sad,
                                     &bad_count);
                if (jc->deferred_chroma) {
                    const McdRawVec mv = lv.vectors[blk_idx_local];
                    lv.vectors[blk_idx_local].sad +=
                        (int64_t)me_eval_chroma_plane(&lv, 1u, mv.x, mv.y, 0) +
                        (int64_t)me_eval_chroma_plane(&lv, 2u, mv.x, mv.y, 0);
                }
            }
        }
    }
}

int svt_mcd_me_analyze_fast_ex(const McdFrame* cur, const McdFrame* ref, int32_t delta, const McdAnalyseCfg* acfg,
                               const McdDegrainCfg* dcfg, bool fast_encoder_me, McdMeScratch* scratch,
                               McdBufPool* buf_pool, McdPool* workers, McdMeResult** out) {
    McdMeResult* res        = NULL;
    McdVector*   vecs       = NULL;
    McdRawVec*   own_fld[2] = {NULL, NULL};
    McdRawVec*   fld_a      = NULL;
    McdRawVec*   fld_b      = NULL;
    McdPelSet*   pel        = NULL;
    int          pel_own    = 0;
    int          ret        = MCD_SUCCESS;
    (void)delta;

    if (out) {
        *out = NULL;
    }
    if (!cur || !ref || !acfg || !out || !me_frames_ok(cur, ref)) {
        return MCD_ERR_PARAM;
    }

    const uint32_t blk_w = (uint32_t)acfg->blksize;
    const uint32_t blk_h = (uint32_t)(acfg->blksizev > 0 ? acfg->blksizev : acfg->blksize);
    const uint32_t ov_x  = (uint32_t)acfg->overlap;
    const uint32_t ov_y  = (uint32_t)acfg->overlapv;
    const bool     satd  = acfg->satd && !(blk_w == 16u && blk_h == 2u);

    if (!me_valid_blksize(blk_w, blk_h, satd) || ov_x > blk_w / 2u || ov_y > blk_h / 2u) {
        return MCD_ERR_PARAM;
    }
    const bool chroma = acfg->chroma && (cur->num_planes == 3u);
    if (cur->num_planes == 3u && ((ov_x & ((1u << cur->x_ss) - 1u)) != 0 || (ov_y & ((1u << cur->y_ss) - 1u)) != 0)) {
        return MCD_ERR_PARAM;
    }

    const uint32_t w      = cur->planes[0].w;
    const uint32_t h      = cur->planes[0].h;
    const uint32_t w_b    = me_block_aligned_dim(w, blk_w, ov_x);
    const uint32_t h_b    = me_block_aligned_dim(h, blk_h, ov_y);
    const uint32_t step_x = blk_w - ov_x;
    const uint32_t step_y = blk_h - ov_y;
    const uint32_t nbx    = (w_b - ov_x) / step_x;
    const uint32_t nby    = (h_b - ov_y) / step_y;
    if (nbx == 0 || nby == 0 || nbx > UINT32_MAX / nby) {
        return MCD_ERR_PARAM;
    }
    const uint32_t n_blks = nbx * nby;

    uint32_t pyr_lev = svt_mcd_pyramid_levels((const McdPyramid*)cur->pyr);
    {
        const uint32_t rlev = svt_mcd_pyramid_levels((const McdPyramid*)ref->pyr);
        if (rlev < pyr_lev) {
            pyr_lev = rlev;
        }
    }
    if (pyr_lev == 0) {
        return MCD_ERR_PARAM;
    }

    uint32_t max_lev = 0;
    while ((w_b >> max_lev) >= blk_w && (h_b >> max_lev) >= blk_h) {
        max_lev++;
    }
    if (max_lev < 1u) {
        max_lev = 1u;
    }
    uint32_t n_levels;
    if (acfg->levels > 0) {
        n_levels = (uint32_t)acfg->levels;
        if (n_levels > max_lev) n_levels = max_lev;
        if (n_levels > pyr_lev) n_levels = pyr_lev;
    } else {
        int32_t want = (int32_t)max_lev + acfg->levels;
        if (want < 1) want = 1;
        n_levels = (uint32_t)want;
        if (n_levels > pyr_lev) n_levels = pyr_lev;
    }

    res  = (McdMeResult*)calloc(1, sizeof(*res));
    vecs = (McdVector*)svt_mcd_buf_pool_acquire(buf_pool, (size_t)n_blks * sizeof(*vecs));
    if (scratch) {
        if (me_scratch_fit(scratch, n_blks) != MCD_SUCCESS) {
            ret = MCD_ERR_NOMEM;
            goto fail;
        }
        fld_a = scratch->fld[0];
        fld_b = scratch->fld[1];
    } else {
        own_fld[0] = (McdRawVec*)calloc(n_blks, sizeof(McdRawVec));
        own_fld[1] = (McdRawVec*)calloc(n_blks, sizeof(McdRawVec));
        fld_a      = own_fld[0];
        fld_b      = own_fld[1];
    }
    if (!res || !vecs || !fld_a || !fld_b) {
        ret = MCD_ERR_NOMEM;
        goto fail;
    }

    const uint32_t pyr_hp_y   = svt_mcd_pyramid_plane_hpad((const McdPyramid*)ref->pyr, 0u);
    const uint32_t pyr_vp_y   = svt_mcd_pyramid_plane_vpad((const McdPyramid*)ref->pyr, 0u);
    const uint32_t hpad_req   = pyr_hp_y > 0u ? pyr_hp_y : 16u;
    const uint32_t vpad_req   = pyr_vp_y > 0u ? pyr_vp_y : 16u;
    bool           pel_chroma = false;
    pel = me_get_ref_pel(ref, hpad_req, vpad_req, chroma ? cur->num_planes : 1u, &pel_own, &pel_chroma);
    if (!pel) {
        ret = MCD_ERR_NOMEM;
        goto fail;
    }
    const uint32_t pel_val = svt_mcd_pelset_pel(pel);
    const uint32_t log_pel = me_log2u(pel_val);

    const int32_t pixel_max  = (1 << cur->bitdepth) - 1;
    const int64_t blk_area   = (int64_t)blk_w * (int64_t)blk_h;
    int64_t       lambda_raw = (int64_t)acfg->mvlambda * blk_area / 64;
    lambda_raw               = (int64_t)((double)lambda_raw * (double)pixel_max / 255.0 + 0.5);
    int64_t lsad_scaled      = (int64_t)((double)acfg->lsad * (double)pixel_max / 255.0 + 0.5);
    lsad_scaled              = lsad_scaled * blk_area / 64;
    int64_t bad_sad_scaled   = (int64_t)((double)acfg->badsad * (double)pixel_max / 255.0 + 0.5);
    bad_sad_scaled           = bad_sad_scaled * blk_area / 64;

    const int32_t pel_search = (acfg->pelsearch > 0) ? acfg->pelsearch : (int32_t)pel_val;
    const int32_t srch_param = me_imax(acfg->searchparam, 1);
    const int32_t pzero      = acfg->pzero_explicit ? acfg->pzero : acfg->pnew;
    const int32_t pglobal    = acfg->globalmv ? acfg->pglobal : pzero;

    McdRawVec  global_mv = {0, 0, -1};
    McdRawVec* fld_prev  = NULL;
    McdRawVec* fld_cur   = fld_a;
    uint32_t   prev_nbx = 0, prev_nby = 0, prev_log_pel = 0;

    for (int32_t lvl = (int32_t)n_levels - 1; lvl >= 0; --lvl) {
        const bool      is_coarsest  = (lvl == (int32_t)n_levels - 1);
        const bool      is_finest    = (lvl == 0);
        const uint32_t  cur_nbx = is_finest
            ? nbx
            : (uint32_t)me_imax(1, ((int32_t)(w_b >> (uint32_t)lvl) - (int32_t)ov_x) / (int32_t)step_x);
        const uint32_t  cur_nby = is_finest
            ? nby
            : (uint32_t)me_imax(1, ((int32_t)(h_b >> (uint32_t)lvl) - (int32_t)ov_y) / (int32_t)step_y);
        const uint32_t  cur_pel      = is_finest ? pel_val : 1u;
        const uint32_t  cur_lpel     = is_finest ? log_pel : 0u;
        const uint32_t  cur_scale    = 1u << (uint32_t)lvl;

        if (!is_coarsest) {
            if (acfg->globalmv) {
                me_estimate_global_mv_doubled(fld_prev, prev_nbx * prev_nby, scratch, &global_mv);
            }
            me_interp_from_parent(fld_prev,
                                  prev_nbx,
                                  prev_nby,
                                  prev_log_pel,
                                  fld_cur,
                                  cur_nbx,
                                  cur_nby,
                                  cur_lpel,
                                  blk_w,
                                  blk_h,
                                  ov_x,
                                  ov_y);
        } else {
            memset(fld_cur, 0, (size_t)cur_nbx * cur_nby * sizeof(McdRawVec));
        }

        McdMeLevelCtx lv;
        memset(&lv, 0, sizeof(lv));
        const bool lvl_chroma      = chroma && !fast_encoder_me;
        const bool deferred_chroma = is_finest && chroma && fast_encoder_me;
        const bool lvl_satd        = satd && (!fast_encoder_me || is_finest);
        for (uint32_t p = 0; p < cur->num_planes; ++p) {
            lv.curp[p] = svt_mcd_pyramid_get((const McdPyramid*)cur->pyr, p, (uint32_t)lvl);
            lv.refp[p] = svt_mcd_pyramid_get((const McdPyramid*)ref->pyr, p, (uint32_t)lvl);
        }
        lv.ref_pel        = is_finest ? pel : NULL;
        lv.pel_has_chroma = is_finest && pel_chroma;
        lv.highbd         = (cur->bitdepth > 8u);
        lv.chroma         = lvl_chroma;
        lv.use_satd       = lvl_satd;
        lv.smallest_plane = is_coarsest;
        lv.blk_w          = blk_w;
        lv.blk_h          = blk_h;
        lv.ov_x           = ov_x;
        lv.ov_y           = ov_y;
        lv.bw_c           = (uint32_t)me_imax(1, (int32_t)(blk_w >> cur->x_ss));
        lv.bh_c           = (uint32_t)me_imax(1, (int32_t)(blk_h >> cur->y_ss));
        lv.n_blks_x       = cur_nbx;
        lv.n_blks_y       = cur_nby;
        lv.pel            = cur_pel;
        lv.log_pel        = cur_lpel;
        lv.x_ss           = cur->x_ss;
        lv.y_ss           = cur->y_ss;
        {
            const uint32_t avail_h =
                is_finest ? svt_mcd_pelset_plane_hpad(pel, 0u) : svt_mcd_pyramid_plane_hpad((const McdPyramid*)ref->pyr, 0u);
            const uint32_t avail_v =
                is_finest ? svt_mcd_pelset_plane_vpad(pel, 0u) : svt_mcd_pyramid_plane_vpad((const McdPyramid*)ref->pyr, 0u);
            lv.eff_hpad = avail_h;
            lv.eff_vpad = avail_v;
            if (chroma) {
                const uint32_t avail_hc = (is_finest && pel_chroma)
                    ? svt_mcd_pelset_plane_hpad(pel, 1u)
                    : svt_mcd_pyramid_plane_hpad((const McdPyramid*)ref->pyr, 1u);
                const uint32_t avail_vc = (is_finest && pel_chroma)
                    ? svt_mcd_pelset_plane_vpad(pel, 1u)
                    : svt_mcd_pyramid_plane_vpad((const McdPyramid*)ref->pyr, 1u);
                lv.eff_hpad_c           = avail_hc;
                lv.eff_vpad_c           = avail_vc;
            }
        }
        lv.lsad           = lsad_scaled;
        lv.penalty_new    = acfg->pnew;
        lv.penalty_zero   = pzero;
        lv.pglobal        = pglobal;
        lv.very_big_sad   = blk_area * ((int64_t)1 << cur->bitdepth);
        lv.vectors        = fld_cur;
        lv.sad_y_u8       = lvl_satd ? svt_mcd_simd_satd_u8u8 : svt_mcd_simd_sad_u8u8;
        lv.sad_y_u16 =
            lvl_satd ? (cur->bitdepth <= 10u ? svt_mcd_simd_satd_u10u10 : svt_mcd_simd_satd_u16u16) : svt_mcd_simd_sad_u16u16;
        lv.sad_c_u8       = svt_mcd_simd_sad_u8u8;
        lv.sad_c_u16      = svt_mcd_simd_sad_u16u16;
        for (uint32_t p = 0; p < cur->num_planes; ++p) {
            lv.cur_stride[p] = (int32_t)lv.curp[p]->stride;
        }
        if (lv.ref_pel) {
            svt_mcd_pelset_get_view(lv.ref_pel, 0u, &lv.ref_view[0]);
            lv.ref_bounds[0] = mcd_pelview_bounds(&lv.ref_view[0], lv.blk_w, lv.blk_h, lv.eff_hpad, lv.eff_vpad);
            if (lv.pel_has_chroma && cur->num_planes >= 3u) {
                svt_mcd_pelset_get_view(lv.ref_pel, 1u, &lv.ref_view[1]);
                svt_mcd_pelset_get_view(lv.ref_pel, 2u, &lv.ref_view[2]);
                lv.ref_bounds[1] = mcd_pelview_bounds(&lv.ref_view[1], lv.bw_c, lv.bh_c, lv.eff_hpad_c, lv.eff_vpad_c);
                lv.ref_bounds[2] = mcd_pelview_bounds(&lv.ref_view[2], lv.bw_c, lv.bh_c, lv.eff_hpad_c, lv.eff_vpad_c);
            }
        }

        if (is_finest || acfg->search == MCD_SEARCH_HORIZONTAL || acfg->search == MCD_SEARCH_VERTICAL) {
            lv.search_type = acfg->search;
        } else {
            lv.search_type = fast_encoder_me ? MCD_SEARCH_HEX2 : MCD_SEARCH_EXHAUSTIVE;
        }
        lv.search_param = is_finest ? pel_search : (fast_encoder_me ? me_imin(srch_param, 2) : srch_param);

        lv.global_mv_pred.x   = global_mv.x * (1 << cur_lpel);
        lv.global_mv_pred.y   = global_mv.y * (1 << cur_lpel);
        lv.global_mv_pred.sad = global_mv.sad;

        int64_t lambda_lvl = lambda_raw / (int64_t)(cur_pel * cur_pel);
        if (acfg->plevel == 1) {
            lambda_lvl *= (int64_t)cur_scale;
        } else if (acfg->plevel == 2) {
            lambda_lvl *= (int64_t)cur_scale * (int64_t)cur_scale;
        }

        const bool try_many_lvl =
            (acfg->trymany == 2) || (acfg->trymany == 1 && !is_finest);
        const int64_t early_exit_sad = (fast_encoder_me && is_finest)
            ? (blk_area * ((int64_t)1 << (cur->bitdepth - 8u)) * (lvl_satd ? 2 : 1))
            : 0;
        const int32_t hpad_s = (int32_t)(lv.eff_hpad >> (uint32_t)lvl);
        const int32_t vpad_s = (int32_t)(lv.eff_vpad >> (uint32_t)lvl);
        const int32_t ref_w  = (int32_t)lv.refp[0]->w;
        const int32_t ref_h  = (int32_t)lv.refp[0]->h;

        if (fast_encoder_me && is_finest && n_levels > 1u && cur_nby >= 32u) {
            const uint32_t     band_h  = 32u;
            const uint32_t     n_bands = (cur_nby + band_h - 1u) / band_h;
            McdMeFinestBandCtx jc;
            memset(&jc, 0, sizeof(jc));
            jc.base_lv         = lv;
            jc.fld_cur         = fld_cur;
            jc.cur_nbx         = cur_nbx;
            jc.cur_nby         = cur_nby;
            jc.step_x          = step_x;
            jc.step_y          = step_y;
            jc.band_h          = band_h;
            jc.lambda_lvl      = lambda_lvl;
            jc.bad_sad_scaled  = bad_sad_scaled;
            jc.badrange        = acfg->badrange;
            jc.early_exit_sad  = early_exit_sad;
            jc.x_ss            = cur->x_ss;
            jc.y_ss            = cur->y_ss;
            jc.meander         = acfg->meander;
            jc.chroma          = chroma;
            jc.deferred_chroma = deferred_chroma;
            jc.try_many_lvl    = try_many_lvl;
            if (workers && svt_mcd_pool_num_threads(workers) > 0u && n_bands > 1u) {
                svt_mcd_pool_parallel_for(workers, n_bands, 1u, mcd_me_finest_band_worker, &jc);
            } else {
                mcd_me_finest_band_worker(&jc, 0u, n_bands, 0u);
            }
        } else {
            const int32_t esz       = lv.highbd ? 2 : 1;
            int32_t       bad_count = 0;
            for (uint32_t blky = 0; blky < cur_nby; ++blky) {
                const int32_t scan_dir  = ((blky & 1u) == 0u || !acfg->meander) ? 1 : -1;
                const int32_t blkx_init = (scan_dir == 1) ? 0 : (int32_t)cur_nbx - 1;
                const int32_t y0        = (int32_t)(blky * step_y);
                lv.by_origin[0]         = y0;
                if (chroma) {
                    lv.by_origin[1] = y0 >> cur->y_ss;
                    lv.by_origin[2] = y0 >> cur->y_ss;
                }
                lv.dy_min = -((y0 + vpad_s) << cur_lpel);
                lv.dy_max = (ref_h + vpad_s - y0 - (int32_t)blk_h) << cur_lpel;
                if (lv.dy_max <= lv.dy_min) {
                    lv.dy_max = lv.dy_min + 1;
                }

                for (uint32_t iblkx = 0; iblkx < cur_nbx; ++iblkx) {
                    const int32_t blkx    = blkx_init + (int32_t)iblkx * scan_dir;
                    const int32_t blk_idx = (int32_t)blky * (int32_t)cur_nbx + blkx;
                    const int32_t x0      = blkx * (int32_t)step_x;
                    lv.bx_origin[0]       = x0;
                    lv.cur_blk[0] = (const uint8_t*)lv.curp[0]->data +
                        ((ptrdiff_t)lv.by_origin[0] * lv.cur_stride[0] + lv.bx_origin[0]) * esz;
                    if (chroma) {
                        lv.bx_origin[1] = x0 >> cur->x_ss;
                        lv.bx_origin[2] = x0 >> cur->x_ss;
                        lv.cur_blk[1]   = (const uint8_t*)lv.curp[1]->data +
                            ((ptrdiff_t)lv.by_origin[1] * lv.cur_stride[1] + lv.bx_origin[1]) * esz;
                        lv.cur_blk[2]   = (const uint8_t*)lv.curp[2]->data +
                            ((ptrdiff_t)lv.by_origin[2] * lv.cur_stride[2] + lv.bx_origin[2]) * esz;
                    }
                    lv.dx_min = -((x0 + hpad_s) << cur_lpel);
                    lv.dx_max = (ref_w + hpad_s - x0 - (int32_t)blk_w) << cur_lpel;
                    if (lv.dx_max <= lv.dx_min) {
                        lv.dx_max = lv.dx_min + 1;
                    }
                    lv.lambda    = (blky == 0) ? 0 : lambda_lvl;
                    lv.predictor = me_clip_mv(&lv, fld_cur[blk_idx]);

                    me_pseudo_epz_search(&lv,
                                         blk_idx,
                                         blkx,
                                         (int32_t)blky,
                                         scan_dir,
                                         bad_sad_scaled,
                                         acfg->badrange,
                                         try_many_lvl,
                                         early_exit_sad,
                                         &bad_count);
                    if (deferred_chroma) {
                        const McdRawVec mv = lv.vectors[blk_idx];
                        lv.vectors[blk_idx].sad += (int64_t)me_eval_chroma_plane(&lv, 1u, mv.x, mv.y, 0) +
                            (int64_t)me_eval_chroma_plane(&lv, 2u, mv.x, mv.y, 0);
                    }
                }
            }
        }

        fld_prev     = fld_cur;
        fld_cur      = (fld_cur == fld_a) ? fld_b : fld_a;
        prev_nbx     = cur_nbx;
        prev_nby     = cur_nby;
        prev_log_pel = cur_lpel;
    }

    for (uint32_t i = 0; i < n_blks; ++i) {
        vecs[i].x        = fld_prev[i].x;
        vecs[i].y        = fld_prev[i].y;
        vecs[i].sad      = fld_prev[i].sad;
        vecs[i].sad_norm = me_sad_to_norm(fld_prev[i].sad, (uint32_t)blk_area, chroma, cur->x_ss, cur->y_ss, cur->bitdepth);
    }

    const int32_t thscd1 = dcfg ? dcfg->thscd1 : 400;
    const float   thscd2 = dcfg ? dcfg->thscd2 : 51.0f;

    res->blk_w        = blk_w;
    res->blk_h        = blk_h;
    res->overlap      = ov_x;
    res->overlap_v    = ov_y;
    res->pel          = pel_val;
    res->chroma       = chroma;
    res->n_blks_x     = nbx;
    res->n_blks_y     = nby;
    res->vecs         = vecs;
    res->scene_change = me_is_scene_change(vecs, n_blks, blk_w, blk_h, chroma, cur->x_ss, cur->y_ss, cur->bitdepth, thscd1, thscd2);
    res->pool         = buf_pool;
    res->sad_bitdepth = cur->bitdepth;
    vecs              = NULL;

fail:
    if (pel_own) {
        svt_mcd_pelset_destroy(&pel);
    }
    free(own_fld[0]);
    free(own_fld[1]);
    svt_mcd_buf_pool_release(buf_pool, vecs);
    if (ret != MCD_SUCCESS) {
        free(res);
        return ret;
    }
    *out = res;
    return MCD_SUCCESS;
}

int svt_mcd_me_analyze_cfg_ex(const McdFrame* cur, const McdFrame* ref, int32_t delta, const McdAnalyseCfg* acfg,
                              const McdDegrainCfg* dcfg, McdMeScratch* scratch, McdBufPool* buf_pool, McdMeResult** out) {
    return svt_mcd_me_analyze_fast_ex(cur, ref, delta, acfg, dcfg, false, scratch, buf_pool, NULL, out);
}

int svt_mcd_me_analyze_cfg(const McdFrame* cur, const McdFrame* ref, int32_t delta, const McdAnalyseCfg* acfg,
                           const McdDegrainCfg* dcfg, McdMeScratch* scratch, McdMeResult** out) {
    return svt_mcd_me_analyze_cfg_ex(cur, ref, delta, acfg, dcfg, scratch, NULL, out);
}


typedef struct McdRecalcJobCtx {
    McdMeLevelCtx     base_lv;
    const McdRecalcCfg* rcfg;
    const McdVector*  old_vecs;
    McdVector*        nv;
    uint32_t          old_bw, old_bh, old_stepx, old_stepy, old_nbx, old_nby, old_lpel;
    uint32_t          step_x, step_y;
    uint32_t          x_ss, y_ss, bitdepth;
    int64_t           blk_area;
    int64_t           lambda_lvl;
    int64_t           thsad_thresh;
    bool              deferred_chroma;
    bool              chroma;
} McdRecalcJobCtx;

static void mcd_recalc_row_worker(void* ctx_ptr, uint32_t by_start, uint32_t by_end, uint32_t worker_id) {
    (void)worker_id;
    const McdRecalcJobCtx* jc     = (const McdRecalcJobCtx*)ctx_ptr;
    const McdRecalcCfg*    rcfg   = jc->rcfg;
    McdMeLevelCtx          lv     = jc->base_lv;
    const int32_t          hpad_s = (int32_t)lv.eff_hpad;
    const int32_t          vpad_s = (int32_t)lv.eff_vpad;
    const int32_t          ref_w  = (int32_t)lv.refp[0]->w;
    const int32_t          ref_h  = (int32_t)lv.refp[0]->h;
    const int32_t          esz    = lv.highbd ? 2 : 1;
    const uint32_t         nbx    = lv.n_blks_x;
    const uint32_t         blk_w  = lv.blk_w;
    const uint32_t         blk_h  = lv.blk_h;

    for (uint32_t blky = by_start; blky < by_end; ++blky) {
        const int32_t scan_dir  = ((blky & 1u) == 0u || !rcfg->meander) ? 1 : -1;
        const int32_t blkx_init = (scan_dir == 1) ? 0 : (int32_t)nbx - 1;
        const int32_t y0        = (int32_t)(blky * jc->step_y);
        lv.by_origin[0]         = y0;
        if (jc->chroma) {
            lv.by_origin[1] = y0 >> jc->y_ss;
            lv.by_origin[2] = y0 >> jc->y_ss;
        }
        lv.dy_min = -((y0 + vpad_s) << lv.log_pel);
        lv.dy_max = (ref_h + vpad_s - y0 - (int32_t)blk_h) << lv.log_pel;
        if (lv.dy_max <= lv.dy_min) {
            lv.dy_max = lv.dy_min + 1;
        }

        for (uint32_t iblkx = 0; iblkx < nbx; ++iblkx) {
            const int32_t blkx = blkx_init + (int32_t)iblkx * scan_dir;
            const int32_t x0   = blkx * (int32_t)jc->step_x;
            lv.bx_origin[0]    = x0;
            lv.cur_blk[0] = (const uint8_t*)lv.curp[0]->data +
                ((ptrdiff_t)lv.by_origin[0] * lv.cur_stride[0] + lv.bx_origin[0]) * esz;
            if (jc->chroma) {
                lv.bx_origin[1] = x0 >> jc->x_ss;
                lv.bx_origin[2] = x0 >> jc->x_ss;
                lv.cur_blk[1]   = (const uint8_t*)lv.curp[1]->data +
                    ((ptrdiff_t)lv.by_origin[1] * lv.cur_stride[1] + lv.bx_origin[1]) * esz;
                lv.cur_blk[2]   = (const uint8_t*)lv.curp[2]->data +
                    ((ptrdiff_t)lv.by_origin[2] * lv.cur_stride[2] + lv.bx_origin[2]) * esz;
            }
            lv.dx_min = -((x0 + hpad_s) << lv.log_pel);
            lv.dx_max = (ref_w + hpad_s - x0 - (int32_t)blk_w) << lv.log_pel;
            if (lv.dx_max <= lv.dx_min) {
                lv.dx_max = lv.dx_min + 1;
            }
            lv.lambda = (blky == 0) ? 0 : jc->lambda_lvl;

            const int32_t center_x = (int32_t)(blk_w / 2u) + x0;
            const int32_t center_y = (int32_t)(blk_h / 2u) + y0;
            const int32_t bx_old   = (center_x - (int32_t)(jc->old_bw / 2u)) / (int32_t)jc->old_stepx;
            const int32_t by_old   = (center_y - (int32_t)(jc->old_bh / 2u)) / (int32_t)jc->old_stepy;
            const int32_t dx_old   = me_imax(0, center_x - ((int32_t)(jc->old_bw / 2u) + (int32_t)jc->old_stepx * bx_old));
            const int32_t dy_old   = me_imax(0, center_y - ((int32_t)(jc->old_bh / 2u) + (int32_t)jc->old_stepy * by_old));

            const int32_t bx1 = me_imin((int32_t)jc->old_nbx - 1, me_imax(0, bx_old));
            const int32_t bx2 = me_imin((int32_t)jc->old_nbx - 1, me_imax(0, bx_old + 1));
            const int32_t by1 = me_imin((int32_t)jc->old_nby - 1, me_imax(0, by_old));
            const int32_t by2 = me_imin((int32_t)jc->old_nby - 1, me_imax(0, by_old + 1));

            McdRawVec vold = {0, 0, 0};
            if (rcfg->smooth) {
                const McdVector v1 = jc->old_vecs[(size_t)by1 * jc->old_nbx + (size_t)bx1];
                const McdVector v2 = jc->old_vecs[(size_t)by1 * jc->old_nbx + (size_t)bx2];
                const McdVector v3 = jc->old_vecs[(size_t)by2 * jc->old_nbx + (size_t)bx1];
                const McdVector v4 = jc->old_vecs[(size_t)by2 * jc->old_nbx + (size_t)bx2];

                const int64_t sx  = (int64_t)jc->old_stepx;
                const int64_t sy  = (int64_t)jc->old_stepy;
                const int64_t v1x = (int64_t)v1.x * sx + (int64_t)dx_old * (v2.x - v1.x);
                const int64_t v1y = (int64_t)v1.y * sx + (int64_t)dx_old * (v2.y - v1.y);
                const int64_t v2x = (int64_t)v3.x * sx + (int64_t)dx_old * (v4.x - v3.x);
                const int64_t v2y = (int64_t)v3.y * sx + (int64_t)dx_old * (v4.y - v3.y);

                vold.x = (int32_t)((v1x + ((int64_t)dy_old * (v2x - v1x)) / sy) / sx);
                vold.y = (int32_t)((v1y + ((int64_t)dy_old * (v2y - v1y)) / sy) / sx);
            } else {
                const int32_t   pick_x = (dx_old * 2 < (int32_t)jc->old_stepx) ? bx1 : bx2;
                const int32_t   pick_y = (dy_old * 2 < (int32_t)jc->old_stepy) ? by1 : by2;
                const McdVector v      = jc->old_vecs[(size_t)pick_y * jc->old_nbx + (size_t)pick_x];
                vold.x                 = v.x;
                vold.y                 = v.y;
            }

            vold.x         = me_rescale_to_pel(vold.x, jc->old_lpel, lv.log_pel);
            vold.y         = me_rescale_to_pel(vold.y, jc->old_lpel, lv.log_pel);
            lv.predictor   = me_clip_mv(&lv, vold);
            lv.best_mv     = lv.predictor;
            lv.best_mv.sad = me_raw_sad(&lv, lv.predictor.x, lv.predictor.y);
            lv.min_cost    = lv.best_mv.sad;

            if (lv.best_mv.sad > jc->thsad_thresh) {
                me_refine(&lv);
            }
            if (jc->deferred_chroma) {
                lv.best_mv.sad += (int64_t)me_eval_chroma_plane(&lv, 1u, lv.best_mv.x, lv.best_mv.y, 0) +
                    (int64_t)me_eval_chroma_plane(&lv, 2u, lv.best_mv.x, lv.best_mv.y, 0);
            }

            const size_t dst_idx      = (size_t)blky * nbx + (size_t)blkx;
            jc->nv[dst_idx].x         = lv.best_mv.x;
            jc->nv[dst_idx].y         = lv.best_mv.y;
            jc->nv[dst_idx].sad       = lv.best_mv.sad;
            jc->nv[dst_idx].sad_norm  = me_sad_to_norm(
                lv.best_mv.sad, (uint32_t)jc->blk_area, jc->chroma, jc->x_ss, jc->y_ss, jc->bitdepth);
        }
    }
}

int svt_mcd_me_recalculate_cfg_ex(const McdFrame* cur, const McdFrame* ref, const McdRecalcCfg* rcfg,
                                  const McdDegrainCfg* dcfg, bool fast_encoder_me, McdMeScratch* scratch,
                                  McdPool* workers, McdMeResult* inout) {
    (void)scratch;
    McdVector* nv      = NULL;
    McdPelSet* pel     = NULL;
    int        pel_own = 0;
    int        ret     = MCD_SUCCESS;

    if (!cur || !ref || !rcfg || !inout || !inout->vecs || !me_frames_ok(cur, ref)) {
        return MCD_ERR_PARAM;
    }

    const uint32_t blk_w = (uint32_t)rcfg->blksize;
    const uint32_t blk_h = (uint32_t)(rcfg->blksizev > 0 ? rcfg->blksizev : rcfg->blksize);
    const uint32_t ov_x  = (uint32_t)rcfg->overlap;
    const uint32_t ov_y  = (uint32_t)rcfg->overlapv;
    const bool     satd  = rcfg->satd && !(blk_w == 16u && blk_h == 2u);

    if (!me_valid_blksize(blk_w, blk_h, satd) || ov_x > blk_w / 2u || ov_y > blk_h / 2u) {
        return MCD_ERR_PARAM;
    }
    const bool chroma = rcfg->chroma && (cur->num_planes == 3u);
    if (cur->num_planes == 3u && ((ov_x & ((1u << cur->x_ss) - 1u)) != 0 || (ov_y & ((1u << cur->y_ss) - 1u)) != 0)) {
        return MCD_ERR_PARAM;
    }

    const uint32_t old_bw    = inout->blk_w;
    const uint32_t old_bh    = inout->blk_h;
    const uint32_t old_ox    = inout->overlap;
    const uint32_t old_oy    = inout->overlap_v;
    const uint32_t old_stepx = old_bw - old_ox;
    const uint32_t old_stepy = old_bh - old_oy;
    const uint32_t old_nbx   = inout->n_blks_x;
    const uint32_t old_nby   = inout->n_blks_y;
    const uint32_t old_pel   = (inout->pel == 1u || inout->pel == 2u || inout->pel == 4u) ? inout->pel : 2u;
    const uint32_t old_lpel  = me_log2u(old_pel);

    if (old_stepx == 0 || old_stepy == 0 || old_nbx == 0 || old_nby == 0) {
        return MCD_ERR_PARAM;
    }

    const uint32_t w      = cur->planes[0].w;
    const uint32_t h      = cur->planes[0].h;
    const uint32_t w_b    = me_block_aligned_dim(w, blk_w, ov_x);
    const uint32_t h_b    = me_block_aligned_dim(h, blk_h, ov_y);
    const uint32_t step_x = blk_w - ov_x;
    const uint32_t step_y = blk_h - ov_y;
    const uint32_t nbx    = (w_b - ov_x) / step_x;
    const uint32_t nby    = (h_b - ov_y) / step_y;
    if (nbx == 0 || nby == 0 || nbx > UINT32_MAX / nby) {
        return MCD_ERR_PARAM;
    }
    const uint32_t n_blks = nbx * nby;

    McdBufPool* bp = (McdBufPool*)inout->pool;
    nv             = (McdVector*)svt_mcd_buf_pool_acquire(bp, (size_t)n_blks * sizeof(*nv));
    if (!nv) {
        return MCD_ERR_NOMEM;
    }

    const uint32_t pyr_hp_y   = svt_mcd_pyramid_plane_hpad((const McdPyramid*)ref->pyr, 0u);
    const uint32_t pyr_vp_y   = svt_mcd_pyramid_plane_vpad((const McdPyramid*)ref->pyr, 0u);
    const uint32_t hpad_req   = pyr_hp_y > 0u ? pyr_hp_y : 16u;
    const uint32_t vpad_req   = pyr_vp_y > 0u ? pyr_vp_y : 16u;
    bool           pel_chroma = false;
    pel = me_get_ref_pel(ref, hpad_req, vpad_req, chroma ? cur->num_planes : 1u, &pel_own, &pel_chroma);
    if (!pel) {
        ret = MCD_ERR_NOMEM;
        goto fail;
    }
    const uint32_t pel_val = svt_mcd_pelset_pel(pel);
    const uint32_t log_pel = me_log2u(pel_val);

    const int32_t pixel_max  = (1 << cur->bitdepth) - 1;
    const int64_t blk_area   = (int64_t)blk_w * (int64_t)blk_h;
    int64_t       lambda_raw = (int64_t)rcfg->mvlambda * blk_area / 64;
    lambda_raw               = (int64_t)((double)lambda_raw * (double)pixel_max / 255.0 + 0.5);
    const int64_t lambda_lvl = lambda_raw / (int64_t)(pel_val * pel_val);

    int64_t thsad_scaled = (int64_t)((double)rcfg->thsad * (double)pixel_max / 255.0 + 0.5);
    thsad_scaled         = thsad_scaled * blk_area / 64;
    if (!fast_encoder_me && chroma) {
        const int64_t ratio_uv = (int64_t)((1u << cur->x_ss) * (1u << cur->y_ss));
        thsad_scaled += (thsad_scaled / ratio_uv) * 2;
    }

    McdRecalcJobCtx jc;
    memset(&jc, 0, sizeof(jc));
    McdMeLevelCtx* lv = &jc.base_lv;
    for (uint32_t p = 0; p < cur->num_planes; ++p) {
        lv->curp[p] = svt_mcd_pyramid_get((const McdPyramid*)cur->pyr, p, 0u);
        lv->refp[p] = svt_mcd_pyramid_get((const McdPyramid*)ref->pyr, p, 0u);
    }
    lv->ref_pel        = pel;
    lv->pel_has_chroma = pel_chroma;
    lv->highbd         = (cur->bitdepth > 8u);
    lv->chroma         = fast_encoder_me ? false : chroma;
    lv->use_satd       = satd;
    lv->blk_w          = blk_w;
    lv->blk_h          = blk_h;
    lv->ov_x           = ov_x;
    lv->ov_y           = ov_y;
    lv->bw_c           = (uint32_t)me_imax(1, (int32_t)(blk_w >> cur->x_ss));
    lv->bh_c           = (uint32_t)me_imax(1, (int32_t)(blk_h >> cur->y_ss));
    lv->n_blks_x       = nbx;
    lv->n_blks_y       = nby;
    lv->pel            = pel_val;
    lv->log_pel        = log_pel;
    lv->x_ss           = cur->x_ss;
    lv->y_ss           = cur->y_ss;
    {
        const uint32_t avail_h = svt_mcd_pelset_plane_hpad(pel, 0u);
        const uint32_t avail_v = svt_mcd_pelset_plane_vpad(pel, 0u);
        lv->eff_hpad           = avail_h;
        lv->eff_vpad           = avail_v;
        if (chroma) {
            const uint32_t avail_hc = pel_chroma ? svt_mcd_pelset_plane_hpad(pel, 1u)
                                                 : svt_mcd_pyramid_plane_hpad((const McdPyramid*)ref->pyr, 1u);
            const uint32_t avail_vc = pel_chroma ? svt_mcd_pelset_plane_vpad(pel, 1u)
                                                 : svt_mcd_pyramid_plane_vpad((const McdPyramid*)ref->pyr, 1u);
            lv->eff_hpad_c          = avail_hc;
            lv->eff_vpad_c          = avail_vc;
        }
    }
    lv->penalty_new  = rcfg->pnew;
    lv->search_type  = rcfg->search;
    lv->search_param = me_imax(rcfg->searchparam, 1);
    lv->sad_y_u8     = satd ? svt_mcd_simd_satd_u8u8 : svt_mcd_simd_sad_u8u8;
    lv->sad_y_u16 =
        satd ? (cur->bitdepth <= 10u ? svt_mcd_simd_satd_u10u10 : svt_mcd_simd_satd_u16u16) : svt_mcd_simd_sad_u16u16;
    lv->sad_c_u8  = svt_mcd_simd_sad_u8u8;
    lv->sad_c_u16 = svt_mcd_simd_sad_u16u16;
    for (uint32_t p = 0; p < cur->num_planes; ++p) {
        lv->cur_stride[p] = (int32_t)lv->curp[p]->stride;
    }
    svt_mcd_pelset_get_view(lv->ref_pel, 0u, &lv->ref_view[0]);
    lv->ref_bounds[0] = mcd_pelview_bounds(&lv->ref_view[0], lv->blk_w, lv->blk_h, lv->eff_hpad, lv->eff_vpad);
    if (lv->pel_has_chroma && cur->num_planes >= 3u) {
        svt_mcd_pelset_get_view(lv->ref_pel, 1u, &lv->ref_view[1]);
        svt_mcd_pelset_get_view(lv->ref_pel, 2u, &lv->ref_view[2]);
        lv->ref_bounds[1] = mcd_pelview_bounds(&lv->ref_view[1], lv->bw_c, lv->bh_c, lv->eff_hpad_c, lv->eff_vpad_c);
        lv->ref_bounds[2] = mcd_pelview_bounds(&lv->ref_view[2], lv->bw_c, lv->bh_c, lv->eff_hpad_c, lv->eff_vpad_c);
    }

    jc.rcfg            = rcfg;
    jc.old_vecs        = inout->vecs;
    jc.nv              = nv;
    jc.old_bw          = old_bw;
    jc.old_bh          = old_bh;
    jc.old_stepx       = old_stepx;
    jc.old_stepy       = old_stepy;
    jc.old_nbx         = old_nbx;
    jc.old_nby         = old_nby;
    jc.old_lpel        = old_lpel;
    jc.step_x          = step_x;
    jc.step_y          = step_y;
    jc.x_ss            = cur->x_ss;
    jc.y_ss            = cur->y_ss;
    jc.bitdepth        = cur->bitdepth;
    jc.blk_area        = blk_area;
    jc.lambda_lvl      = lambda_lvl;
    jc.thsad_thresh    = thsad_scaled;
    jc.deferred_chroma = fast_encoder_me && chroma;
    jc.chroma          = chroma;

    if (workers && svt_mcd_pool_num_threads(workers) > 0u && nby >= 32u) {
        svt_mcd_pool_parallel_for(workers, nby, 16u, mcd_recalc_row_worker, &jc);
    } else {
        mcd_recalc_row_worker(&jc, 0u, nby, 0u);
    }

    const int32_t thscd1 = dcfg ? dcfg->thscd1 : 400;
    const float   thscd2 = dcfg ? dcfg->thscd2 : 51.0f;

    svt_mcd_buf_pool_release(bp, inout->vecs);
    inout->vecs         = nv;
    nv                  = NULL;
    inout->blk_w        = blk_w;
    inout->blk_h        = blk_h;
    inout->overlap      = ov_x;
    inout->overlap_v    = ov_y;
    inout->pel          = pel_val;
    inout->chroma       = chroma;
    inout->n_blks_x     = nbx;
    inout->n_blks_y     = nby;
    inout->scene_change = me_is_scene_change(
        inout->vecs, n_blks, blk_w, blk_h, chroma, cur->x_ss, cur->y_ss, cur->bitdepth, thscd1, thscd2);
    inout->sad_bitdepth = cur->bitdepth;

fail:
    if (pel_own) {
        svt_mcd_pelset_destroy(&pel);
    }
    svt_mcd_buf_pool_release(bp, nv);
    return ret;
}

int svt_mcd_me_recalculate_cfg(const McdFrame* cur, const McdFrame* ref, const McdRecalcCfg* rcfg,
                               const McdDegrainCfg* dcfg, McdMeScratch* scratch, McdMeResult* inout) {
    return svt_mcd_me_recalculate_cfg_ex(cur, ref, rcfg, dcfg, false, scratch, NULL, inout);
}

typedef struct McdInvJobCtx {
    McdMeLevelCtx  base_lv;
    const int32_t* seed_x;
    const int32_t* seed_y;
    const uint8_t* is_hole;
    McdVector*     vecs;
    uint32_t       step_x, step_y;
    uint32_t       x_ss, y_ss, bitdepth;
    int64_t        blk_area;
    int64_t        lambda_lvl;
    int64_t        refine_th_y;
    int32_t        eff_st;
    int32_t        base_sp;
    bool           chroma;
} McdInvJobCtx;

static void mcd_inv_row_worker(void* ctx_ptr, uint32_t by_start, uint32_t by_end, uint32_t worker_id) {
    (void)worker_id;
    const McdInvJobCtx* jc     = (const McdInvJobCtx*)ctx_ptr;
    McdMeLevelCtx       lv     = jc->base_lv;
    const int32_t       hpad_s = (int32_t)lv.eff_hpad;
    const int32_t       vpad_s = (int32_t)lv.eff_vpad;
    const int32_t       ref_w  = (int32_t)lv.refp[0]->w;
    const int32_t       ref_h  = (int32_t)lv.refp[0]->h;
    const int32_t       esz    = lv.highbd ? 2 : 1;
    const uint32_t      nbx    = lv.n_blks_x;
    const uint32_t      blk_w  = lv.blk_w;
    const uint32_t      blk_h  = lv.blk_h;

    for (uint32_t blky = by_start; blky < by_end; ++blky) {
        const int32_t y0 = (int32_t)(blky * jc->step_y);
        lv.by_origin[0]  = y0;
        if (jc->chroma) {
            lv.by_origin[1] = y0 >> jc->y_ss;
            lv.by_origin[2] = y0 >> jc->y_ss;
        }
        lv.dy_min = -((y0 + vpad_s) << lv.log_pel);
        lv.dy_max = (ref_h + vpad_s - y0 - (int32_t)blk_h) << lv.log_pel;
        if (lv.dy_max <= lv.dy_min) {
            lv.dy_max = lv.dy_min + 1;
        }

        for (uint32_t blkx = 0; blkx < nbx; ++blkx) {
            const size_t  idx = (size_t)blky * nbx + blkx;
            const int32_t x0  = (int32_t)(blkx * jc->step_x);
            lv.bx_origin[0]   = x0;
            lv.cur_blk[0] = (const uint8_t*)lv.curp[0]->data +
                ((ptrdiff_t)lv.by_origin[0] * lv.cur_stride[0] + lv.bx_origin[0]) * esz;
            if (jc->chroma) {
                lv.bx_origin[1] = x0 >> jc->x_ss;
                lv.bx_origin[2] = x0 >> jc->x_ss;
                lv.cur_blk[1]   = (const uint8_t*)lv.curp[1]->data +
                    ((ptrdiff_t)lv.by_origin[1] * lv.cur_stride[1] + lv.bx_origin[1]) * esz;
                lv.cur_blk[2]   = (const uint8_t*)lv.curp[2]->data +
                    ((ptrdiff_t)lv.by_origin[2] * lv.cur_stride[2] + lv.bx_origin[2]) * esz;
            }
            lv.dx_min = -((x0 + hpad_s) << lv.log_pel);
            lv.dx_max = (ref_w + hpad_s - x0 - (int32_t)blk_w) << lv.log_pel;
            if (lv.dx_max <= lv.dx_min) {
                lv.dx_max = lv.dx_min + 1;
            }

            const McdRawVec seed   = me_clip_mv(&lv, (McdRawVec){jc->seed_x[idx], jc->seed_y[idx], 0});
            const int64_t   s_seed = (int64_t)me_eval_luma(&lv, seed.x, seed.y, 0);
            lv.best_mv.x           = seed.x;
            lv.best_mv.y           = seed.y;
            lv.best_mv.sad         = s_seed;
            lv.min_cost            = s_seed;

            if (seed.x != 0 || seed.y != 0) {
                const int64_t s_zero = (int64_t)me_eval_luma(&lv, 0, 0, (uint64_t)s_seed);
                if (s_zero < s_seed) {
                    lv.best_mv.x   = 0;
                    lv.best_mv.y   = 0;
                    lv.best_mv.sad = s_zero;
                    lv.min_cost    = s_zero;
                }
            }

            lv.predictor = lv.best_mv;
            lv.lambda    = (blky == 0) ? 0 : jc->lambda_lvl;

            if (jc->is_hole[idx] != 0 || lv.best_mv.sad > jc->refine_th_y) {
                lv.search_type  = jc->eff_st;
                lv.search_param = jc->is_hole[idx] ? 4 : me_imin(jc->base_sp, 2);
                me_refine(&lv);
            }
            if (jc->chroma) {
                lv.best_mv.sad += (int64_t)me_eval_chroma_plane(&lv, 1u, lv.best_mv.x, lv.best_mv.y, 0) +
                    (int64_t)me_eval_chroma_plane(&lv, 2u, lv.best_mv.x, lv.best_mv.y, 0);
            }

            jc->vecs[idx].x   = lv.best_mv.x;
            jc->vecs[idx].y   = lv.best_mv.y;
            jc->vecs[idx].sad = lv.best_mv.sad;
            jc->vecs[idx].sad_norm =
                me_sad_to_norm(lv.best_mv.sad, (uint32_t)jc->blk_area, jc->chroma, jc->x_ss, jc->y_ss, jc->bitdepth);
        }
    }
}

static inline int32_t me_median4(int32_t a, int32_t b, int32_t c, int32_t d) {
    int32_t t;
    if (a > b) { t = a; a = b; b = t; }
    if (c > d) { t = c; c = d; d = t; }
    if (a > c) { t = a; a = c; c = t; }
    if (b > d) { t = b; b = d; d = t; }
    return (b + c) / 2;
}

static void me_refine_from_seeds(const McdFrame* cur, const McdFrame* ref, McdPelSet* pel, bool pel_chroma,
                                 uint32_t blk_w, uint32_t blk_h, uint32_t ov_x, uint32_t ov_y, uint32_t nbx,
                                 uint32_t nby, bool satd, bool chroma, const McdAnalyseCfg* acfg,
                                 const McdRecalcCfg* last_rcfg, const McdDegrainCfg* dcfg, const int32_t* seed_x,
                                 const int32_t* seed_y, const uint8_t* is_hole, McdBufPool* buf_pool,
                                 McdPool* workers, McdVector* vecs, McdMeResult* res) {
    const uint32_t pel_val    = svt_mcd_pelset_pel(pel);
    const uint32_t log_pel    = me_log2u(pel_val);
    const uint32_t step_x     = blk_w - ov_x;
    const uint32_t step_y     = blk_h - ov_y;
    const uint32_t n_blks     = nbx * nby;
    const int32_t  pixel_max  = (1 << cur->bitdepth) - 1;
    const int64_t  blk_area   = (int64_t)blk_w * (int64_t)blk_h;
    const int32_t  mvlambda   = last_rcfg ? last_rcfg->mvlambda : (acfg ? acfg->mvlambda : 1000);
    int64_t        lambda_raw = (int64_t)mvlambda * blk_area / 64;
    lambda_raw                = (int64_t)((double)lambda_raw * (double)pixel_max / 255.0 + 0.5);
    const int64_t  lambda_lvl = lambda_raw / (int64_t)(pel_val * pel_val);

    const int32_t ref_th_base = last_rcfg ? last_rcfg->thsad : (dcfg ? (dcfg->thsad[0] / 2) : 200);
    int64_t       refine_th_y = (int64_t)((double)ref_th_base * (double)pixel_max / 255.0 + 0.5) * blk_area / 64;
    if (!last_rcfg && refine_th_y < 1) {
        refine_th_y = 1;
    }

    const int32_t base_st = last_rcfg ? last_rcfg->search : (acfg ? acfg->search : MCD_SEARCH_HEX2);
    const int32_t eff_st =
        (base_st == MCD_SEARCH_HORIZONTAL || base_st == MCD_SEARCH_VERTICAL) ? base_st : MCD_SEARCH_HEX2;
    const int32_t base_sp = last_rcfg ? me_imax(last_rcfg->searchparam, 1) : (acfg ? me_imax(acfg->searchparam, 1) : 2);

    McdInvJobCtx jc;
    memset(&jc, 0, sizeof(jc));
    McdMeLevelCtx* lv = &jc.base_lv;
    for (uint32_t p = 0; p < cur->num_planes; ++p) {
        lv->curp[p] = svt_mcd_pyramid_get((const McdPyramid*)cur->pyr, p, 0u);
        lv->refp[p] = svt_mcd_pyramid_get((const McdPyramid*)ref->pyr, p, 0u);
    }
    lv->ref_pel        = pel;
    lv->pel_has_chroma = pel_chroma;
    lv->highbd         = (cur->bitdepth > 8u);
    lv->chroma         = false;
    lv->use_satd       = satd;
    lv->blk_w          = blk_w;
    lv->blk_h          = blk_h;
    lv->ov_x           = ov_x;
    lv->ov_y           = ov_y;
    lv->bw_c           = (uint32_t)me_imax(1, (int32_t)(blk_w >> cur->x_ss));
    lv->bh_c           = (uint32_t)me_imax(1, (int32_t)(blk_h >> cur->y_ss));
    lv->n_blks_x       = nbx;
    lv->n_blks_y       = nby;
    lv->pel            = pel_val;
    lv->log_pel        = log_pel;
    lv->x_ss           = cur->x_ss;
    lv->y_ss           = cur->y_ss;
    lv->eff_hpad       = svt_mcd_pelset_plane_hpad(pel, 0u);
    lv->eff_vpad       = svt_mcd_pelset_plane_vpad(pel, 0u);
    if (chroma) {
        lv->eff_hpad_c = pel_chroma ? svt_mcd_pelset_plane_hpad(pel, 1u)
                                    : svt_mcd_pyramid_plane_hpad((const McdPyramid*)ref->pyr, 1u);
        lv->eff_vpad_c = pel_chroma ? svt_mcd_pelset_plane_vpad(pel, 1u)
                                    : svt_mcd_pyramid_plane_vpad((const McdPyramid*)ref->pyr, 1u);
    }
    lv->penalty_new  = last_rcfg ? last_rcfg->pnew : (acfg ? acfg->pnew : 25);
    lv->search_type  = eff_st;
    lv->search_param = base_sp;
    lv->sad_y_u8     = satd ? svt_mcd_simd_satd_u8u8 : svt_mcd_simd_sad_u8u8;
    lv->sad_y_u16 =
        satd ? (cur->bitdepth <= 10u ? svt_mcd_simd_satd_u10u10 : svt_mcd_simd_satd_u16u16) : svt_mcd_simd_sad_u16u16;
    lv->sad_c_u8  = svt_mcd_simd_sad_u8u8;
    lv->sad_c_u16 = svt_mcd_simd_sad_u16u16;
    for (uint32_t p = 0; p < cur->num_planes; ++p) {
        lv->cur_stride[p] = (int32_t)lv->curp[p]->stride;
    }
    svt_mcd_pelset_get_view(lv->ref_pel, 0u, &lv->ref_view[0]);
    lv->ref_bounds[0] = mcd_pelview_bounds(&lv->ref_view[0], lv->blk_w, lv->blk_h, lv->eff_hpad, lv->eff_vpad);
    if (lv->pel_has_chroma && cur->num_planes >= 3u) {
        svt_mcd_pelset_get_view(lv->ref_pel, 1u, &lv->ref_view[1]);
        svt_mcd_pelset_get_view(lv->ref_pel, 2u, &lv->ref_view[2]);
        lv->ref_bounds[1] = mcd_pelview_bounds(&lv->ref_view[1], lv->bw_c, lv->bh_c, lv->eff_hpad_c, lv->eff_vpad_c);
        lv->ref_bounds[2] = mcd_pelview_bounds(&lv->ref_view[2], lv->bw_c, lv->bh_c, lv->eff_hpad_c, lv->eff_vpad_c);
    }

    jc.seed_x      = seed_x;
    jc.seed_y      = seed_y;
    jc.is_hole     = is_hole;
    jc.vecs        = vecs;
    jc.step_x      = step_x;
    jc.step_y      = step_y;
    jc.x_ss        = cur->x_ss;
    jc.y_ss        = cur->y_ss;
    jc.bitdepth    = cur->bitdepth;
    jc.blk_area    = blk_area;
    jc.lambda_lvl  = lambda_lvl;
    jc.refine_th_y = refine_th_y;
    jc.eff_st      = eff_st;
    jc.base_sp     = base_sp;
    jc.chroma      = chroma;

    if (workers && svt_mcd_pool_num_threads(workers) > 0u && nby >= 32u) {
        svt_mcd_pool_parallel_for(workers, nby, 16u, mcd_inv_row_worker, &jc);
    } else {
        mcd_inv_row_worker(&jc, 0u, nby, 0u);
    }

    const int32_t thscd1 = dcfg ? dcfg->thscd1 : 400;
    const float   thscd2 = dcfg ? dcfg->thscd2 : 51.0f;

    res->blk_w        = blk_w;
    res->blk_h        = blk_h;
    res->overlap      = ov_x;
    res->overlap_v    = ov_y;
    res->pel          = pel_val;
    res->chroma       = chroma;
    res->n_blks_x     = nbx;
    res->n_blks_y     = nby;
    res->vecs         = vecs;
    res->scene_change = me_is_scene_change(vecs, n_blks, blk_w, blk_h, chroma, cur->x_ss, cur->y_ss, cur->bitdepth, thscd1, thscd2);
    res->pool         = buf_pool;
    res->sad_bitdepth = cur->bitdepth;
}

int svt_mcd_me_invert_and_refine(const McdFrame* cur, const McdFrame* ref, const McdMeResult* fwd_res,
                                 const McdAnalyseCfg* acfg, const McdRecalcCfg* last_rcfg, const McdDegrainCfg* dcfg,
                                 McdBufPool* buf_pool, McdPool* workers, McdMeResult** out) {
    McdMeResult* res      = NULL;
    McdVector*   vecs     = NULL;
    int32_t*     seed_x   = NULL;
    int32_t*     seed_y   = NULL;
    int64_t*     seed_sad = NULL;
    uint8_t*     is_hole  = NULL;
    McdPelSet*   pel      = NULL;
    int          pel_own  = 0;
    int          ret      = MCD_SUCCESS;

    if (out) {
        *out = NULL;
    }
    if (!cur || !ref || !fwd_res || !fwd_res->vecs || !out || !me_frames_ok(cur, ref)) {
        return MCD_ERR_PARAM;
    }

    const uint32_t blk_w  = fwd_res->blk_w;
    const uint32_t blk_h  = fwd_res->blk_h;
    const uint32_t ov_x   = fwd_res->overlap;
    const uint32_t ov_y   = fwd_res->overlap_v;
    const uint32_t nbx    = fwd_res->n_blks_x;
    const uint32_t nby    = fwd_res->n_blks_y;
    const uint32_t step_x = blk_w - ov_x;
    const uint32_t step_y = blk_h - ov_y;
    const bool     satd   = last_rcfg ? (last_rcfg->satd && !(blk_w == 16u && blk_h == 2u))
                                      : (acfg ? (acfg->satd && !(blk_w == 16u && blk_h == 2u)) : false);
    const bool     chroma = (last_rcfg ? last_rcfg->chroma : (acfg ? acfg->chroma : true)) && (cur->num_planes == 3u);

    if (!blk_w || !blk_h || !nbx || !nby || nbx > UINT32_MAX / nby || step_x == 0 || step_y == 0) {
        return MCD_ERR_PARAM;
    }
    const uint32_t n_blks = nbx * nby;

    res      = (McdMeResult*)calloc(1, sizeof(*res));
    vecs     = (McdVector*)svt_mcd_buf_pool_acquire(buf_pool, (size_t)n_blks * sizeof(*vecs));
    seed_x   = (int32_t*)svt_mcd_buf_pool_acquire(buf_pool, (size_t)n_blks * sizeof(*seed_x));
    seed_y   = (int32_t*)svt_mcd_buf_pool_acquire(buf_pool, (size_t)n_blks * sizeof(*seed_y));
    seed_sad = (int64_t*)svt_mcd_buf_pool_acquire(buf_pool, (size_t)n_blks * sizeof(*seed_sad));
    is_hole  = (uint8_t*)svt_mcd_buf_pool_acquire(buf_pool, (size_t)n_blks * sizeof(*is_hole));
    if (!res || !vecs || !seed_x || !seed_y || !seed_sad || !is_hole) {
        ret = MCD_ERR_NOMEM;
        goto fail;
    }

    const uint32_t pyr_hp_y   = svt_mcd_pyramid_plane_hpad((const McdPyramid*)ref->pyr, 0u);
    const uint32_t pyr_vp_y   = svt_mcd_pyramid_plane_vpad((const McdPyramid*)ref->pyr, 0u);
    const uint32_t hpad_req   = pyr_hp_y > 0u ? pyr_hp_y : 16u;
    const uint32_t vpad_req   = pyr_vp_y > 0u ? pyr_vp_y : 16u;
    bool           pel_chroma = false;
    pel = me_get_ref_pel(ref, hpad_req, vpad_req, chroma ? cur->num_planes : 1u, &pel_own, &pel_chroma);
    if (!pel) {
        ret = MCD_ERR_NOMEM;
        goto fail;
    }
    const uint32_t pel_val  = svt_mcd_pelset_pel(pel);
    const uint32_t log_pel  = me_log2u(pel_val);
    const uint32_t fwd_pel  = (fwd_res->pel == 1u || fwd_res->pel == 2u || fwd_res->pel == 4u) ? fwd_res->pel : 2u;
    const uint32_t fwd_lpel = me_log2u(fwd_pel);
    const int32_t  half_pel = (int32_t)(fwd_pel >> 1);

    // Phase 1: deterministic scatter-invert + single-pass hole fill
    for (uint32_t i = 0; i < n_blks; ++i) {
        seed_sad[i] = INT64_MAX;
        seed_x[i]   = 0;
        seed_y[i]   = 0;
        is_hole[i]  = 1u;
    }
    for (uint32_t by = 0; by < nby; ++by) {
        for (uint32_t bx = 0; bx < nbx; ++bx) {
            const McdVector mv = fwd_res->vecs[(size_t)by * nbx + bx];
            const int32_t   dx = (mv.x >= 0) ? ((mv.x + half_pel) >> fwd_lpel) : -((-mv.x + half_pel) >> fwd_lpel);
            const int32_t   dy = (mv.y >= 0) ? ((mv.y + half_pel) >> fwd_lpel) : -((-mv.y + half_pel) >> fwd_lpel);
            const int32_t   px = (int32_t)(bx * step_x) + dx + (int32_t)(step_x >> 1);
            const int32_t   py = (int32_t)(by * step_y) + dy + (int32_t)(step_y >> 1);
            const int32_t   tbx =
                (px >= 0) ? (px / (int32_t)step_x) : -((-px + (int32_t)step_x - 1) / (int32_t)step_x);
            const int32_t tby =
                (py >= 0) ? (py / (int32_t)step_y) : -((-py + (int32_t)step_y - 1) / (int32_t)step_y);
            if (tbx >= 0 && tbx < (int32_t)nbx && tby >= 0 && tby < (int32_t)nby) {
                const size_t tidx = (size_t)tby * nbx + (size_t)tbx;
                if (mv.sad < seed_sad[tidx]) {
                    seed_sad[tidx] = mv.sad;
                    seed_x[tidx]   = -me_rescale_to_pel(mv.x, fwd_lpel, log_pel);
                    seed_y[tidx]   = -me_rescale_to_pel(mv.y, fwd_lpel, log_pel);
                    is_hole[tidx]  = 0u;
                }
            }
        }
    }
    for (uint32_t by = 0; by < nby; ++by) {
        for (uint32_t bx = 0; bx < nbx; ++bx) {
            const size_t idx = (size_t)by * nbx + bx;
            if (is_hole[idx] == 0u) {
                continue;
            }
            int32_t nx[4], ny[4];
            int32_t cnt = 0;
            if (bx > 0u && is_hole[idx - 1u] == 0u) {
                nx[cnt] = seed_x[idx - 1u];
                ny[cnt] = seed_y[idx - 1u];
                ++cnt;
            }
            if (bx + 1u < nbx && is_hole[idx + 1u] == 0u) {
                nx[cnt] = seed_x[idx + 1u];
                ny[cnt] = seed_y[idx + 1u];
                ++cnt;
            }
            if (by > 0u && is_hole[idx - nbx] == 0u) {
                nx[cnt] = seed_x[idx - nbx];
                ny[cnt] = seed_y[idx - nbx];
                ++cnt;
            }
            if (by + 1u < nby && is_hole[idx + nbx] == 0u) {
                nx[cnt] = seed_x[idx + nbx];
                ny[cnt] = seed_y[idx + nbx];
                ++cnt;
            }
            if (cnt == 1) {
                seed_x[idx] = nx[0];
                seed_y[idx] = ny[0];
            } else if (cnt == 2) {
                seed_x[idx] = (nx[0] + nx[1]) / 2;
                seed_y[idx] = (ny[0] + ny[1]) / 2;
            } else if (cnt == 3) {
                seed_x[idx] = me_median3(nx[0], nx[1], nx[2]);
                seed_y[idx] = me_median3(ny[0], ny[1], ny[2]);
            } else if (cnt == 4) {
                seed_x[idx] = me_median4(nx[0], nx[1], nx[2], nx[3]);
                seed_y[idx] = me_median4(ny[0], ny[1], ny[2], ny[3]);
            }
        }
    }

    me_refine_from_seeds(cur,
                         ref,
                         pel,
                         pel_chroma,
                         blk_w,
                         blk_h,
                         ov_x,
                         ov_y,
                         nbx,
                         nby,
                         satd,
                         chroma,
                         acfg,
                         last_rcfg,
                         dcfg,
                         seed_x,
                         seed_y,
                         is_hole,
                         buf_pool,
                         workers,
                         vecs,
                         res);
    vecs = NULL;

fail:
    if (pel_own) {
        svt_mcd_pelset_destroy(&pel);
    }
    svt_mcd_buf_pool_release(buf_pool, is_hole);
    svt_mcd_buf_pool_release(buf_pool, seed_sad);
    svt_mcd_buf_pool_release(buf_pool, seed_y);
    svt_mcd_buf_pool_release(buf_pool, seed_x);
    svt_mcd_buf_pool_release(buf_pool, vecs);
    if (ret != MCD_SUCCESS) {
        free(res);
        return ret;
    }
    *out = res;
    return MCD_SUCCESS;
}

int svt_mcd_me_chain_and_refine(const McdFrame* cur, const McdFrame* ref, const McdMeResult* fwd_a,
                                const McdMeResult* fwd_b, uint32_t d, const McdAnalyseCfg* acfg,
                                const McdRecalcCfg* last_rcfg, const McdDegrainCfg* dcfg, McdBufPool* buf_pool,
                                McdPool* workers, McdMeResult** out) {
    McdMeResult* res     = NULL;
    McdVector*   vecs    = NULL;
    int32_t*     seed_x  = NULL;
    int32_t*     seed_y  = NULL;
    uint8_t*     is_hole = NULL;
    McdPelSet*   pel     = NULL;
    int          pel_own = 0;
    int          ret     = MCD_SUCCESS;

    if (out) {
        *out = NULL;
    }
    if (d < 2u || !cur || !ref || !fwd_a || !fwd_b || !fwd_a->vecs || !fwd_b->vecs || !out || !me_frames_ok(cur, ref)) {
        return MCD_ERR_PARAM;
    }
    if (fwd_a->scene_change || fwd_b->scene_change) {
        return MCD_ERR_PARAM;
    }
    if (fwd_a->blk_w != fwd_b->blk_w || fwd_a->blk_h != fwd_b->blk_h || fwd_a->overlap != fwd_b->overlap ||
        fwd_a->overlap_v != fwd_b->overlap_v || fwd_a->n_blks_x != fwd_b->n_blks_x ||
        fwd_a->n_blks_y != fwd_b->n_blks_y) {
        return MCD_ERR_PARAM;
    }

    const uint32_t blk_w  = fwd_a->blk_w;
    const uint32_t blk_h  = fwd_a->blk_h;
    const uint32_t ov_x   = fwd_a->overlap;
    const uint32_t ov_y   = fwd_a->overlap_v;
    const uint32_t nbx    = fwd_a->n_blks_x;
    const uint32_t nby    = fwd_a->n_blks_y;
    const uint32_t step_x = blk_w - ov_x;
    const uint32_t step_y = blk_h - ov_y;
    const bool     satd   = last_rcfg ? (last_rcfg->satd && !(blk_w == 16u && blk_h == 2u))
                                      : (acfg ? (acfg->satd && !(blk_w == 16u && blk_h == 2u)) : false);
    const bool     chroma = (last_rcfg ? last_rcfg->chroma : (acfg ? acfg->chroma : true)) && (cur->num_planes == 3u);

    if (!blk_w || !blk_h || !nbx || !nby || nbx > UINT32_MAX / nby || step_x == 0 || step_y == 0) {
        return MCD_ERR_PARAM;
    }
    const uint32_t n_blks = nbx * nby;

    res     = (McdMeResult*)calloc(1, sizeof(*res));
    vecs    = (McdVector*)svt_mcd_buf_pool_acquire(buf_pool, (size_t)n_blks * sizeof(*vecs));
    seed_x  = (int32_t*)svt_mcd_buf_pool_acquire(buf_pool, (size_t)n_blks * sizeof(*seed_x));
    seed_y  = (int32_t*)svt_mcd_buf_pool_acquire(buf_pool, (size_t)n_blks * sizeof(*seed_y));
    is_hole = (uint8_t*)svt_mcd_buf_pool_acquire(buf_pool, (size_t)n_blks * sizeof(*is_hole));
    if (!res || !vecs || !seed_x || !seed_y || !is_hole) {
        ret = MCD_ERR_NOMEM;
        goto fail;
    }

    const uint32_t pyr_hp_y   = svt_mcd_pyramid_plane_hpad((const McdPyramid*)ref->pyr, 0u);
    const uint32_t pyr_vp_y   = svt_mcd_pyramid_plane_vpad((const McdPyramid*)ref->pyr, 0u);
    const uint32_t hpad_req   = pyr_hp_y > 0u ? pyr_hp_y : 16u;
    const uint32_t vpad_req   = pyr_vp_y > 0u ? pyr_vp_y : 16u;
    bool           pel_chroma = false;
    pel = me_get_ref_pel(ref, hpad_req, vpad_req, chroma ? cur->num_planes : 1u, &pel_own, &pel_chroma);
    if (!pel) {
        ret = MCD_ERR_NOMEM;
        goto fail;
    }
    const uint32_t pel_val    = svt_mcd_pelset_pel(pel);
    const uint32_t log_pel    = me_log2u(pel_val);
    const uint32_t fwd_a_pel  = (fwd_a->pel == 1u || fwd_a->pel == 2u || fwd_a->pel == 4u) ? fwd_a->pel : 2u;
    const uint32_t fwd_b_pel  = (fwd_b->pel == 1u || fwd_b->pel == 2u || fwd_b->pel == 4u) ? fwd_b->pel : 2u;
    const uint32_t fwd_a_lpel = me_log2u(fwd_a_pel);
    const uint32_t fwd_b_lpel = me_log2u(fwd_b_pel);
    const int32_t  half_a_pel = (int32_t)(fwd_a_pel >> 1);

    for (uint32_t by = 0; by < nby; ++by) {
        for (uint32_t bx = 0; bx < nbx; ++bx) {
            const size_t    idx = (size_t)by * nbx + bx;
            const McdVector mv1 = fwd_a->vecs[idx];
            const int32_t   dx  = (mv1.x >= 0) ? ((mv1.x + half_a_pel) >> fwd_a_lpel)
                                               : -((-mv1.x + half_a_pel) >> fwd_a_lpel);
            const int32_t   dy  = (mv1.y >= 0) ? ((mv1.y + half_a_pel) >> fwd_a_lpel)
                                               : -((-mv1.y + half_a_pel) >> fwd_a_lpel);
            const int32_t   px  = (int32_t)(bx * step_x) + dx + (int32_t)(step_x >> 1);
            const int32_t   py  = (int32_t)(by * step_y) + dy + (int32_t)(step_y >> 1);
            const int32_t   tbx =
                (px >= 0) ? (px / (int32_t)step_x) : -((-px + (int32_t)step_x - 1) / (int32_t)step_x);
            const int32_t tby =
                (py >= 0) ? (py / (int32_t)step_y) : -((-py + (int32_t)step_y - 1) / (int32_t)step_y);
            const int32_t mx1 = me_rescale_to_pel(mv1.x, fwd_a_lpel, log_pel);
            const int32_t my1 = me_rescale_to_pel(mv1.y, fwd_a_lpel, log_pel);
            if (tbx >= 0 && tbx < (int32_t)nbx && tby >= 0 && tby < (int32_t)nby) {
                const McdVector mv2 = fwd_b->vecs[(size_t)tby * nbx + (size_t)tbx];
                seed_x[idx]         = mx1 + me_rescale_to_pel(mv2.x, fwd_b_lpel, log_pel);
                seed_y[idx]         = my1 + me_rescale_to_pel(mv2.y, fwd_b_lpel, log_pel);
                is_hole[idx]        = 0u;
            } else {
                const int64_t den = (int64_t)(d - 1u);
                seed_x[idx]       = (int32_t)(((int64_t)mx1 * (int64_t)d) / den);
                seed_y[idx]       = (int32_t)(((int64_t)my1 * (int64_t)d) / den);
                is_hole[idx]      = 1u;
            }
        }
    }

    me_refine_from_seeds(cur,
                         ref,
                         pel,
                         pel_chroma,
                         blk_w,
                         blk_h,
                         ov_x,
                         ov_y,
                         nbx,
                         nby,
                         satd,
                         chroma,
                         acfg,
                         last_rcfg,
                         dcfg,
                         seed_x,
                         seed_y,
                         is_hole,
                         buf_pool,
                         workers,
                         vecs,
                         res);
    vecs = NULL;

fail:
    if (pel_own) {
        svt_mcd_pelset_destroy(&pel);
    }
    svt_mcd_buf_pool_release(buf_pool, is_hole);
    svt_mcd_buf_pool_release(buf_pool, seed_y);
    svt_mcd_buf_pool_release(buf_pool, seed_x);
    svt_mcd_buf_pool_release(buf_pool, vecs);
    if (ret != MCD_SUCCESS) {
        free(res);
        return ret;
    }
    *out = res;
    return MCD_SUCCESS;
}


int svt_mcd_me_analyze_s(const McdFrame* cur, const McdFrame* ref, int32_t delta, const McdConfig* cfg,
                         McdMeScratch* scratch, McdMeResult** out) {
    if (!cfg) {
        return MCD_ERR_PARAM;
    }
    McdPipelineConfig pipe;
    svt_mcd_pipeline_set_defaults(&pipe);
    pipe.analyse.blksize          = (int32_t)cfg->blksize;
    pipe.analyse.blksizev         = (int32_t)cfg->blksize;
    pipe.analyse.overlap          = (int32_t)(cfg->blksize >> 1);
    pipe.analyse.overlapv         = (int32_t)(cfg->blksize >> 1);
    pipe.analyse.overlap_explicit = true;
    pipe.analyse.satd             = cfg->satd;
    pipe.degrain.thscd1           = (int32_t)cfg->thscd1;
    pipe.degrain.thscd2           = (float)cfg->thscd2_pct;
    return svt_mcd_me_analyze_cfg(cur, ref, delta, &pipe.analyse, &pipe.degrain, scratch, out);
}

int svt_mcd_me_analyze(const McdFrame* cur, const McdFrame* ref, int32_t delta, const McdConfig* cfg,
                       McdMeResult** out) {
    return svt_mcd_me_analyze_s(cur, ref, delta, cfg, NULL, out);
}

int svt_mcd_me_recalculate_s(const McdFrame* cur, const McdFrame* ref, const McdConfig* cfg, McdMeScratch* scratch,
                             McdMeResult* inout) {
    if (!cfg || !inout || inout->blk_w < 8u) {
        return MCD_ERR_PARAM;
    }
    McdPipelineConfig pipe;
    svt_mcd_pipeline_set_defaults(&pipe);
    McdRecalcCfg rc;
    memset(&rc, 0, sizeof(rc));
    rc.thsad            = (int32_t)(cfg->thsad / 2u);
    rc.smooth           = true;
    rc.blksize          = (int32_t)(inout->blk_w >> 1);
    rc.blksizev         = (int32_t)(inout->blk_h >> 1);
    rc.overlap          = rc.blksize >> 1;
    rc.overlapv         = rc.blksizev >> 1;
    rc.overlap_explicit = true;
    rc.search           = MCD_SEARCH_HEX2;
    rc.searchparam      = 2;
    rc.mvlambda         = 1000;
    rc.chroma           = true;
    rc.pnew             = 25;
    rc.meander          = true;
    rc.satd             = cfg->satd;
    pipe.degrain.thscd1 = (int32_t)cfg->thscd1;
    pipe.degrain.thscd2 = (float)cfg->thscd2_pct;
    return svt_mcd_me_recalculate_cfg(cur, ref, &rc, &pipe.degrain, scratch, inout);
}

int svt_mcd_me_recalculate(const McdFrame* cur, const McdFrame* ref, const McdConfig* cfg, McdMeResult* inout) {
    return svt_mcd_me_recalculate_s(cur, ref, cfg, NULL, inout);
}

void svt_mcd_me_result_free(McdMeResult** r) {
    if (!r || !*r) {
        return;
    }
    svt_mcd_buf_pool_release((McdBufPool*)(*r)->pool, (*r)->vecs);
    free(*r);
    *r = NULL;
}
