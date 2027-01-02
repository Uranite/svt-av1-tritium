/*
 * Copyright (c) 2026, Uranite
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */
// SVE fetch and mask_merge; scalar mc_denoise_*.c is the oracle

#include "definitions.h"
#include "mc_denoise.h"
#include "mc_denoise_simd.h"
#include "mc_denoise_dfttest_ctx.h"
#include "common_dsp_rtcd.h"

#if HAVE_SVE

#include <arm_sve.h>
#if defined(_WIN32) && !defined(_CRT_SECURE_NO_WARNINGS)
#define _CRT_SECURE_NO_WARNINGS
#endif
#include <stdlib.h>
#include <string.h>

void svt_mcd_simd_fetch_u8_row_sve(const uint8_t* row, uint16_t* dst, uint32_t w) {
    const uint32_t vl16 = (uint32_t)svcnth();
    for (uint32_t x = 0; x < w; x += vl16) {
        const svbool_t pg = svwhilelt_b16(x, w);
        svst1_u16(pg, dst + x, svld1ub_u16(pg, row + x));
    }
}

static void mcd_merge_mask_row_sve(const McdPlane* yl, uint32_t ly, uint32_t* dst, const uint16_t* lut, uint32_t pmax) {
    if (yl->highbd) {
        const uint16_t* row = (const uint16_t*)yl->data + (size_t)ly * yl->stride;
        for (uint32_t x = 0; x < yl->w; ++x) {
            const uint32_t yv = row[x];
            dst[x]            = (uint32_t)lut[yv <= pmax ? yv : pmax];
        }
    } else {
        const uint8_t* row = (const uint8_t*)yl->data + (size_t)ly * yl->stride;
        for (uint32_t x = 0; x < yl->w; ++x) {
            const uint32_t yv = row[x];
            dst[x]            = (uint32_t)lut[yv <= pmax ? yv : pmax];
        }
    }
}

static inline svuint32_t mcd_h3_row_sve(svbool_t pg, const uint32_t* mrow, uint32_t twox_base) {
    const svuint32x2_t d0 = svld2_u32(pg, mrow + twox_base - 1u);
    const svuint32x2_t d1 = svld2_u32(pg, mrow + twox_base + 1u);
    const svuint32_t   ml = svget2_u32(d0, 0);
    const svuint32_t   mc = svget2_u32(d0, 1);
    const svuint32_t   mr = svget2_u32(d1, 0);
    return svadd_u32_x(pg, svadd_u32_x(pg, ml, svlsl_n_u32_x(pg, mc, 1)), mr);
}

static inline uint32_t mcd_h3_scalar_sve(const uint32_t* mrow, uint32_t twox, uint32_t lwm1) {
    const uint32_t xl = (twox > 0u) ? ((twox - 1u < lwm1) ? (twox - 1u) : lwm1) : 0u;
    const uint32_t xc = (twox < lwm1) ? twox : lwm1;
    const uint32_t xr = (twox + 1u < lwm1) ? (twox + 1u) : lwm1;
    return mrow[xl] + 2u * mrow[xc] + mrow[xr];
}

static void mcd_sve_merge_pix_step(svbool_t pg, const McdPlane* s, McdPlane* o, const uint8_t* srow,
                                   const uint8_t* frow, uint8_t* orow, uint32_t x, svuint32_t m, uint32_t pmax,
                                   uint32_t bitdepth) {
    svuint32_t sv, fv;
    if (s->highbd) {
        sv = svmin_n_u32_x(pg, svld1uh_u32(pg, (const uint16_t*)srow + x), pmax);
        fv = svmin_n_u32_x(pg, svld1uh_u32(pg, (const uint16_t*)frow + x), pmax);
    } else {
        sv = svld1ub_u32(pg, srow + x);
        fv = svld1ub_u32(pg, frow + x);
    }
    const svuint32_t inv_m = svsubr_n_u32_x(pg, m, pmax);
    const svuint32_t num   = svadd_n_u32_x(
        pg, svadd_u32_x(pg, svmul_u32_x(pg, fv, inv_m), svmul_u32_x(pg, sv, m)), pmax >> 1);
    const svuint32_t vbd = svdup_u32(bitdepth);
    svuint32_t       iv  = svlsr_u32_x(pg, svadd_n_u32_x(pg, svadd_u32_x(pg, num, svlsr_u32_x(pg, num, vbd)), 1u), vbd);
    iv                   = svmin_n_u32_x(pg, iv, pmax);
    if (o->highbd) {
        svst1h_u32(pg, (uint16_t*)orow + x, iv);
    } else {
        svst1b_u32(pg, orow + x, iv);
    }
}

static inline const uint32_t* mcd_cached_mask_row_sve(const McdPlane* yl, uint32_t ly, uint32_t* slot_ptr[4],
                                                      uint32_t slot_y[4], const uint32_t need[4], uint32_t n_need,
                                                      const uint16_t* lut, uint32_t pmax) {
    for (uint32_t k = 0; k < 4u; ++k) {
        if (slot_y[k] == ly) {
            return slot_ptr[k];
        }
    }
    uint32_t evict = 0u;
    for (uint32_t k = 0; k < 4u; ++k) {
        bool in_use = false;
        for (uint32_t j = 0; j < n_need; ++j) {
            if (slot_y[k] == need[j]) {
                in_use = true;
                break;
            }
        }
        if (!in_use) {
            evict = k;
            break;
        }
    }
    mcd_merge_mask_row_sve(yl, ly, slot_ptr[evict], lut, pmax);
    slot_y[evict] = ly;
    return slot_ptr[evict];
}

static void mcd_sve_merge_luma(const McdPlane* s, const McdPlane* f, McdPlane* o, const McdPlane* yl, uint32_t* mrows,
                               const uint16_t* lut, uint32_t pmax, uint32_t bitdepth) {
    const uint32_t vl32 = (uint32_t)svcntw();
    const size_t   px_b = s->highbd ? 2u : 1u;
    for (uint32_t y = 0; y < s->h; y++) {
        const uint8_t* srow = (const uint8_t*)s->data + (size_t)y * s->stride * px_b;
        const uint8_t* frow = (const uint8_t*)f->data + (size_t)y * f->stride * px_b;
        uint8_t*       orow = (uint8_t*)o->data + (size_t)y * o->stride * px_b;
        mcd_merge_mask_row_sve(yl, y, mrows, lut, pmax);
        for (uint32_t x = 0; x < s->w; x += vl32) {
            const svbool_t pg = svwhilelt_b32(x, s->w);
            mcd_sve_merge_pix_step(pg, s, o, srow, frow, orow, x, svld1_u32(pg, mrows + x), pmax, bitdepth);
        }
    }
}

static void mcd_sve_merge_chroma(const McdPlane* su, const McdPlane* fu, McdPlane* ou, const McdPlane* sv,
                                 const McdPlane* fv, McdPlane* ov, const McdPlane* yl, uint32_t* mrows,
                                 const uint16_t* lut, uint32_t pmax, uint32_t bitdepth, uint32_t chroma_loc) {
    const uint32_t lhm1        = yl->h - 1u;
    const uint32_t lwm1        = yl->w - 1u;
    const uint32_t vl32        = (uint32_t)svcntw();
    const size_t   px_b        = su->highbd ? 2u : 1u;
    uint32_t*      slot_ptr[4] = {mrows, mrows + yl->w, mrows + 2u * yl->w, mrows + 3u * yl->w};
    uint32_t       slot_y[4]   = {UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX};

    for (uint32_t y = 0; y < su->h; y++) {
        const uint8_t* surow = (const uint8_t*)su->data + (size_t)y * su->stride * px_b;
        const uint8_t* furow = (const uint8_t*)fu->data + (size_t)y * fu->stride * px_b;
        uint8_t*       ourow = (uint8_t*)ou->data + (size_t)y * ou->stride * px_b;
        const uint8_t* svrow = sv ? ((const uint8_t*)sv->data + (size_t)y * sv->stride * px_b) : NULL;
        const uint8_t* fvrow = fv ? ((const uint8_t*)fv->data + (size_t)y * fv->stride * px_b) : NULL;
        uint8_t*       ovrow = ov ? ((uint8_t*)ov->data + (size_t)y * ov->stride * px_b) : NULL;

        const uint32_t  twoy    = 2u * y;
        const uint32_t  y0      = (twoy > 0u) ? ((twoy - 1u < lhm1) ? (twoy - 1u) : lhm1) : 0u;
        const uint32_t  y1      = twoy < lhm1 ? twoy : lhm1;
        const uint32_t  y2      = (twoy + 1u < lhm1) ? (twoy + 1u) : lhm1;
        const uint32_t  y3      = (twoy + 2u < lhm1) ? (twoy + 2u) : lhm1;
        const uint32_t  need[4] = {y0, y1, y2, chroma_loc == 2u ? y2 : y3};
        const uint32_t  n_need  = chroma_loc == 2u ? 3u : 4u;
        const uint32_t* mrow0   = mcd_cached_mask_row_sve(yl, y0, slot_ptr, slot_y, need, n_need, lut, pmax);
        const uint32_t* mrow1   = mcd_cached_mask_row_sve(yl, y1, slot_ptr, slot_y, need, n_need, lut, pmax);
        const uint32_t* mrow2   = mcd_cached_mask_row_sve(yl, y2, slot_ptr, slot_y, need, n_need, lut, pmax);
        const uint32_t* mrow3   = (chroma_loc == 2u)
            ? NULL
            : mcd_cached_mask_row_sve(yl, y3, slot_ptr, slot_y, need, n_need, lut, pmax);

        uint32_t x = 0;
        if (su->w > 0u) {
            const uint32_t mh0 = mcd_h3_scalar_sve(mrow0, 0u, lwm1);
            const uint32_t mh1 = mcd_h3_scalar_sve(mrow1, 0u, lwm1);
            const uint32_t mh2 = mcd_h3_scalar_sve(mrow2, 0u, lwm1);
            uint32_t       m0;
            if (chroma_loc == 2u) {
                m0 = (mh0 + 2u * mh1 + mh2 + 8u) >> 4;
            } else {
                const uint32_t mh3 = mcd_h3_scalar_sve(mrow3, 0u, lwm1);
                m0                 = (mh0 + 3u * (mh1 + mh2) + mh3 + 16u) >> 5;
            }
            mcd_merge_pix_u(su, fu, ou, 0u, y, m0, pmax, bitdepth);
            if (sv) {
                mcd_merge_pix_u(sv, fv, ov, 0u, y, m0, pmax, bitdepth);
            }
            x = 1u;
        }
        const svbool_t pgfull = svptrue_b32();
        for (; x + vl32 <= su->w && 2u * (x + vl32) <= lwm1; x += vl32) {
            const uint32_t   twox = 2u * x;
            const svuint32_t mh0  = mcd_h3_row_sve(pgfull, mrow0, twox);
            const svuint32_t mh1  = mcd_h3_row_sve(pgfull, mrow1, twox);
            const svuint32_t mh2  = mcd_h3_row_sve(pgfull, mrow2, twox);
            svuint32_t       m;
            if (chroma_loc == 2u) {
                const svuint32_t mv = svadd_u32_x(pgfull, svadd_u32_x(pgfull, mh0, svlsl_n_u32_x(pgfull, mh1, 1)), mh2);
                m                   = svlsr_n_u32_x(pgfull, svadd_n_u32_x(pgfull, mv, 8u), 4);
            } else {
                const svuint32_t mh3 = mcd_h3_row_sve(pgfull, mrow3, twox);
                const svuint32_t mid = svadd_u32_x(pgfull, mh1, mh2);
                const svuint32_t mv  = svadd_u32_x(
                    pgfull, svadd_u32_x(pgfull, mh0, svmul_n_u32_x(pgfull, mid, 3u)), mh3);
                m = svlsr_n_u32_x(pgfull, svadd_n_u32_x(pgfull, mv, 16u), 5);
            }
            mcd_sve_merge_pix_step(pgfull, su, ou, surow, furow, ourow, x, m, pmax, bitdepth);
            if (sv) {
                mcd_sve_merge_pix_step(pgfull, sv, ov, svrow, fvrow, ovrow, x, m, pmax, bitdepth);
            }
        }
        for (; x < su->w; ++x) {
            const uint32_t m = mcd_merge_chroma_u(yl, x, y, 1u, 1u, lut, pmax, chroma_loc);
            mcd_merge_pix_u(su, fu, ou, x, y, m, pmax, bitdepth);
            if (sv) {
                mcd_merge_pix_u(sv, fv, ov, x, y, m, pmax, bitdepth);
            }
        }
    }
}

int svt_mcd_simd_mask_merge_sve(const McdPlane* src_planes, const McdPlane* filt_planes, McdPlane* out_planes,
                                uint32_t n_planes, uint32_t x_ss, uint32_t y_ss, uint32_t bitdepth, bool full_range,
                                uint32_t chroma_loc) {
    if (n_planes != 1 && n_planes != 3) {
        return MCD_ERR_PARAM;
    }
    if (n_planes == 3 && !((x_ss == 1 && y_ss == 1) || (x_ss == 0 && y_ss == 0))) {
        return MCD_ERR_PARAM;
    }
    if (bitdepth != 8 && bitdepth != 10 && bitdepth != 12) {
        return MCD_ERR_PARAM;
    }
    for (uint32_t p = 0; p < n_planes; p++) {
        const McdPlane* s = &src_planes[p];
        const McdPlane* f = &filt_planes[p];
        const McdPlane* o = &out_planes[p];
        if (!s->data || !f->data || !o->data || s->w == 0 || s->h == 0 || s->stride < s->w || f->w != s->w ||
            f->h != s->h || f->stride < f->w || o->w != s->w || o->h != s->h || o->stride < o->w ||
            s->highbd != (bitdepth > 8) || f->highbd != s->highbd || o->highbd != s->highbd) {
            return MCD_ERR_PARAM;
        }
    }
    if (n_planes == 3 && x_ss == 0 && y_ss == 0 &&
        (src_planes[1].w != src_planes[0].w || src_planes[1].h != src_planes[0].h ||
         src_planes[2].w != src_planes[0].w || src_planes[2].h != src_planes[0].h)) {
        return MCD_ERR_PARAM;
    }
    const uint32_t pmax = (1u << bitdepth) - 1;
    uint16_t       mask_lut[4096];
    mcd_merge_build_lut(mask_lut, bitdepth, full_range);
    const McdPlane* yl       = &src_planes[0];
    McdPlane        yl_snap  = *yl;
    void*           snap_buf = NULL;
    if (n_planes > 1u && out_planes[0].data == src_planes[0].data) {
        const size_t esz = yl->highbd ? sizeof(uint16_t) : sizeof(uint8_t);
        snap_buf         = malloc((size_t)yl->w * yl->h * esz);
        if (!snap_buf) {
            return MCD_ERR_NOMEM;
        }
        for (uint32_t y = 0; y < yl->h; ++y) {
            memcpy((uint8_t*)snap_buf + (size_t)y * yl->w * esz,
                   (const uint8_t*)yl->data + (size_t)y * yl->stride * esz,
                   (size_t)yl->w * esz);
        }
        yl_snap.data   = snap_buf;
        yl_snap.stride = yl->w;
        yl             = &yl_snap;
    }
    uint32_t     stack_rows[4u * 4100u];
    const size_t need_elems = ((n_planes == 3u && y_ss == 1u) ? 4u : 1u) * (size_t)yl->w;
    uint32_t*    heap_rows  = NULL;
    uint32_t*    mrows      = stack_rows;
    if (yl->w > 4100u) {
        if ((size_t)yl->w > SIZE_MAX / (4u * sizeof(uint32_t))) {
            free(snap_buf);
            return MCD_ERR_NOMEM;
        }
        heap_rows = (uint32_t*)malloc(need_elems * sizeof(uint32_t));
        if (!heap_rows) {
            free(snap_buf);
            return MCD_ERR_NOMEM;
        }
        mrows = heap_rows;
    }
    mcd_sve_merge_luma(&src_planes[0], &filt_planes[0], &out_planes[0], yl, mrows, mask_lut, pmax, bitdepth);
    if (n_planes == 3u) {
        if (x_ss == 0u && y_ss == 0u) {
            mcd_sve_merge_luma(&src_planes[1], &filt_planes[1], &out_planes[1], yl, mrows, mask_lut, pmax, bitdepth);
            mcd_sve_merge_luma(&src_planes[2], &filt_planes[2], &out_planes[2], yl, mrows, mask_lut, pmax, bitdepth);
        } else if (src_planes[1].w == src_planes[2].w && src_planes[1].h == src_planes[2].h) {
            mcd_sve_merge_chroma(&src_planes[1],
                                 &filt_planes[1],
                                 &out_planes[1],
                                 &src_planes[2],
                                 &filt_planes[2],
                                 &out_planes[2],
                                 yl,
                                 mrows,
                                 mask_lut,
                                 pmax,
                                 bitdepth,
                                 chroma_loc);
        } else {
            mcd_sve_merge_chroma(&src_planes[1],
                                 &filt_planes[1],
                                 &out_planes[1],
                                 NULL,
                                 NULL,
                                 NULL,
                                 yl,
                                 mrows,
                                 mask_lut,
                                 pmax,
                                 bitdepth,
                                 chroma_loc);
            mcd_sve_merge_chroma(&src_planes[2],
                                 &filt_planes[2],
                                 &out_planes[2],
                                 NULL,
                                 NULL,
                                 NULL,
                                 yl,
                                 mrows,
                                 mask_lut,
                                 pmax,
                                 bitdepth,
                                 chroma_loc);
        }
    }
    free(heap_rows);
    free(snap_buf);
    return MCD_SUCCESS;
}

#endif /* HAVE_SVE */
