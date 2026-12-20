/*
 * Copyright (c) 2026, Uranite
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */
#ifndef MC_DENOISE_INTERNAL_H_
#define MC_DENOISE_INTERNAL_H_

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "mc_denoise.h"
#include "mc_denoise_cas.h"
#include "mc_denoise_mem.h"
#include "mc_denoise_pool.h"
#include "mc_denoise_tbilateral.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct McdPelView {
    const void* ph_data[16];
    uint32_t    stride;
    uint32_t    w, h;
    uint32_t    hpad, vpad;
    uint32_t    pel, log_pel, fmask;
    bool        highbd;
} McdPelView;

bool svt_mcd_pelset_get_view(const McdPelSet* s, uint32_t plane, McdPelView* out);

typedef struct McdPelBounds {
    int32_t min_x;
    int32_t max_x;
    int32_t min_y;
    int32_t max_y;
} McdPelBounds;

static inline McdPelBounds mcd_pelview_bounds(const McdPelView* v, uint32_t w, uint32_t h, uint32_t eff_hpad,
                                              uint32_t eff_vpad) {
    if (eff_hpad > v->hpad) {
        eff_hpad = v->hpad;
    }
    if (eff_vpad > v->vpad) {
        eff_vpad = v->vpad;
    }
    const int32_t lo_x = -(int32_t)eff_hpad;
    int32_t       hi_x = (int32_t)v->w + (int32_t)eff_hpad - (int32_t)w;
    const int32_t lo_y = -(int32_t)eff_vpad;
    int32_t       hi_y = (int32_t)v->h + (int32_t)eff_vpad - (int32_t)h;
    if (hi_x < lo_x) {
        hi_x = lo_x;
    }
    if (hi_y < lo_y) {
        hi_y = lo_y;
    }
    const int32_t pel = (int32_t)v->pel;
    McdPelBounds  b   = {pel * lo_x, pel * hi_x + (pel - 1), pel * lo_y, pel * hi_y + (pel - 1)};
    return b;
}

static inline const void* mcd_pelview_locate_fast(const McdPelView* v, int32_t x_pel, int32_t y_pel,
                                                  int32_t* stride_out) {
    const uint32_t lpel  = v->log_pel;
    const uint32_t fmask = v->fmask;
    const int32_t  ix    = x_pel >> lpel;
    const int32_t  iy    = y_pel >> lpel;
    const uint32_t fx    = (uint32_t)x_pel & fmask;
    const uint32_t fy    = (uint32_t)y_pel & fmask;
    const uint32_t phase = fx | (fy << lpel);

    *stride_out = (int32_t)v->stride;
    return (const uint8_t*)v->ph_data[phase] +
        ((size_t)(iy + (int32_t)v->vpad) * v->stride + (uint32_t)(ix + (int32_t)v->hpad)) * (v->highbd ? 2u : 1u);
}

static inline const void* mcd_pelview_locate_clamped(const McdPelView* v, McdPelBounds b, int32_t x_pel, int32_t y_pel,
                                                     int32_t* stride_out) {
    if (x_pel < b.min_x) {
        x_pel = b.min_x;
    } else if (x_pel > b.max_x) {
        x_pel = b.max_x;
    }
    if (y_pel < b.min_y) {
        y_pel = b.min_y;
    } else if (y_pel > b.max_y) {
        y_pel = b.max_y;
    }
    return mcd_pelview_locate_fast(v, x_pel, y_pel, stride_out);
}

static inline const void* mcd_pelview_locate(const McdPelView* v, int32_t x_pel, int32_t y_pel, uint32_t w, uint32_t h,
                                             uint32_t eff_hpad, uint32_t eff_vpad, int32_t* stride_out) {
    const McdPelBounds b = mcd_pelview_bounds(v, w, h, eff_hpad, eff_vpad);
    return mcd_pelview_locate_clamped(v, b, x_pel, y_pel, stride_out);
}

int svt_mcd_pyramid_create_mvu_ex(const McdPlane* src_planes, uint32_t n_planes, uint32_t x_ss, uint32_t y_ss,
                                  uint32_t blk_w, uint32_t blk_h, uint32_t hpad, uint32_t vpad, uint32_t max_levels,
                                  int32_t rfilter, McdBufPool* buf_pool, McdPool* workers, McdPyramid** out);

int svt_mcd_pelset_create_mvu_ex(const McdPlane* src_planes, uint32_t n_planes, uint32_t x_ss, uint32_t y_ss,
                                 uint32_t bitdepth, uint32_t hpad, uint32_t vpad, uint32_t pel, int32_t sharp,
                                 const McdPlane* borrow_planes, bool adopt_borrow, McdBufPool* buf_pool,
                                 McdPool* workers, McdPelSet** out);

int svt_mcd_me_analyze_cfg_ex(const McdFrame* cur, const McdFrame* ref, int32_t delta, const McdAnalyseCfg* acfg,
                              const McdDegrainCfg* dcfg, McdMeScratch* scratch, McdBufPool* buf_pool,
                              McdMeResult** out);
int svt_mcd_me_analyze_fast_ex(const McdFrame* cur, const McdFrame* ref, int32_t delta, const McdAnalyseCfg* acfg,
                               const McdDegrainCfg* dcfg, bool fast_encoder_me, McdMeScratch* scratch,
                               McdBufPool* buf_pool, McdPool* workers, McdMeResult** out);
int svt_mcd_me_recalculate_cfg_ex(const McdFrame* cur, const McdFrame* ref, const McdRecalcCfg* rcfg,
                                  const McdDegrainCfg* dcfg, bool fast_encoder_me, McdMeScratch* scratch,
                                  McdPool* workers, McdMeResult* inout);
int svt_mcd_me_invert_and_refine(const McdFrame* cur, const McdFrame* ref, const McdMeResult* fwd_res,
                                 const McdAnalyseCfg* acfg, const McdRecalcCfg* last_rcfg, const McdDegrainCfg* dcfg,
                                 McdBufPool* buf_pool, McdPool* workers, McdMeResult** out);
int svt_mcd_me_chain_and_refine(const McdFrame* cur, const McdFrame* ref, const McdMeResult* fwd_a,
                                const McdMeResult* fwd_b, uint32_t d, const McdAnalyseCfg* acfg,
                                const McdRecalcCfg* last_rcfg, const McdDegrainCfg* dcfg, McdBufPool* buf_pool,
                                McdPool* workers, McdMeResult** out);

typedef struct McdDegrainScratch McdDegrainScratch;
int                              svt_mcd_degrain_scratch_create(McdDegrainScratch** out);
void                             svt_mcd_degrain_scratch_destroy(McdDegrainScratch** s);

typedef struct McdPackedDst {
    uint8_t* out8b[3];
    uint32_t out8b_stride[3];
    uint8_t* out2b[3];
    uint32_t out2b_stride[3];
} McdPackedDst;

int svt_mcd_degrain_frame_cfg_ex(const McdFrame* center, const McdFrame* const* refs, const McdMeResult* const* results,
                                 const int32_t* ref_deltas, uint32_t n_refs, const McdDegrainCfg* dcfg,
                                 McdOverlapCache* ov_cache, McdDegrainScratch* scratch, McdBufPool* buf_pool,
                                 McdPool* workers, McdPlane* dst_planes);

int svt_mcd_degrain_frame_cfg_packed(const McdFrame* center, const McdFrame* const* refs,
                                     const McdMeResult* const* results, const int32_t* ref_deltas, uint32_t n_refs,
                                     const McdDegrainCfg* dcfg, McdOverlapCache* ov_cache, McdDegrainScratch* scratch,
                                     McdBufPool* buf_pool, McdPool* workers, const McdPackedDst* packed_dst);

int svt_mcd_dfttest_plane_with_ctx_pool(const McdDftCtx* ctx, const McdPlane* src, McdPlane* dst, uint32_t bitdepth,
                                        McdBufPool* buf_pool, McdPool* workers);
int svt_mcd_dfttest_plane_with_ctx_pool_merge(const McdDftCtx* ctx, const McdPlane* src, McdPlane* dst,
                                              uint32_t bitdepth, McdBufPool* buf_pool, McdPool* workers,
                                              bool fuse_luma_merge, bool full_range);

int svt_mcd_tbil_plane_with_ctx_pool(const McdTbilCtx* ctx, uint32_t plane_idx, const McdPlane* src, McdPlane* dst,
                                     McdPool* workers);

int svt_mcd_cas_plane_pool(const McdPlane* src, McdPlane* dst, float sharpness, uint32_t bitdepth, McdPool* workers);

typedef struct McdFullRangeLut {
    uint16_t lut_y[4096];
    uint16_t lut_c[4096];
    uint32_t bitdepth;
    bool     full_range;
    bool     valid;
} McdFullRangeLut;

int svt_mcd_fullrange_lut_init(McdFullRangeLut* lut, uint32_t bitdepth, bool full_range, double slope, double smooth);
int svt_mcd_prefilter_full_range_lut(const McdFullRangeLut* lut, const McdPlane* src_planes, McdPlane* dst_planes,
                                     uint32_t n_planes, McdPool* workers);

int svt_mcd_prefilter_mask_merge_pool(const McdPlane* src_planes, const McdPlane* filt_planes, McdPlane* out_planes,
                                      uint32_t n_planes, uint32_t x_ss, uint32_t y_ss, uint32_t bitdepth,
                                      bool full_range, uint32_t chroma_loc, McdBufPool* buf_pool, McdPool* workers);
int svt_mcd_prefilter_mask_merge_pool_ex(const McdPlane* src_planes, const McdPlane* filt_planes, McdPlane* out_planes,
                                         uint32_t n_planes, uint32_t x_ss, uint32_t y_ss, uint32_t bitdepth,
                                         bool full_range, uint32_t chroma_loc, McdBufPool* buf_pool, McdPool* workers,
                                         bool skip_luma);

#ifdef __cplusplus
}
#endif

#endif // MC_DENOISE_INTERNAL_H_
