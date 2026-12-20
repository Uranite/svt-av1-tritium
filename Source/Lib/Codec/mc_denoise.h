/*
 * Copyright (c) 2026, Simulp
 * Copyright (c) 2026, Uranite
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */

#ifndef MC_DENOISE_H_
#define MC_DENOISE_H_

#include <stdint.h>
#include <stdbool.h>

#include "EbSvtAv1.h"
#include "mc_denoise_chain.h"

#ifdef __cplusplus
extern "C" {
#endif

#define MCD_MAX_PLANES 3

#define MCD_PI 3.14159265358979323846

// MCD_* are EbErrorType values; results cross the encoder API boundary unchanged
#define MCD_SUCCESS EB_ErrorNone
#define MCD_ERR_NOMEM EB_ErrorInsufficientResources
#define MCD_ERR_PARAM EB_ErrorBadParameter

typedef struct McdConfig {
    uint8_t  tr;
    uint32_t thsad; // normalized sad units
    uint32_t blksize;
    bool     prefilter;
    uint32_t sigma_pct;
    uint32_t thscd1;
    uint32_t thscd2_pct;
    uint32_t limit; // max output delta vs source, normalized 8-bit scale; 0 = unlimited
    bool     satd;
} McdConfig;

typedef struct McdPlane {
    uint32_t w, h;
    uint32_t stride; // samples per row (not bytes; uint16 units if highbd)
    bool     highbd;
    void*    data; // owns nothing; input planes -> encoder memory (read-only), module planes -> malloc'd
} McdPlane;

typedef struct McdFrame {
    McdPlane planes[3]; // [0]=Y, [1]=Cb, [2]=Cr
    uint32_t num_planes;
    uint32_t x_ss, y_ss;
    uint32_t bitdepth;
    // module caches, owned by mc_denoise.c glue
    bool     pre_done;
    McdPlane fplanes[3];
    bool     prefiltered;
    void*    pyr; // McdPyramid* over fplanes, for ME
    bool     pyr_valid;
    void*    pel; // McdPelSet* over comp or original pixels, for degrain
    bool     pel_valid;
    bool     pel_aliased; // true when pel shares me_pel (do not double-destroy)
    bool     comp_applied; // true when comp branch modified pixels in pel
    void*    me_pel; // McdPelSet* over prefiltered planes, shared read-only; built by glue, may be NULL
    bool     me_pel_valid;
} McdFrame;

// raw sad -> 8-bit-eq per-64-luma-sample units
static inline int32_t mcd_norm_sad(uint64_t sad_raw, uint32_t blk_area_luma, uint32_t x_ss, uint32_t y_ss,
                                   uint32_t bitdepth) {
    const uint64_t s    = (uint64_t)1 << (x_ss + y_ss);
    const uint64_t num  = s + 2;
    const uint64_t den  = s;
    const uint64_t pmax = (1ull << bitdepth) - 1;
    return (int32_t)((sad_raw * 255ull * 64ull * den + (pmax * blk_area_luma * num) / 2) /
                     (pmax * (uint64_t)blk_area_luma * num));
}

// mvtools degrain weight, r = sad/thsad in q16
static inline uint32_t mcd_degrain_weight(int32_t sad_norm, uint32_t thsad) {
    if (thsad == 0 || sad_norm >= (int32_t)thsad || sad_norm < 0) {
        return 0;
    }
    const uint64_t r  = ((uint64_t)(uint32_t)sad_norm << 16) / thsad;
    const uint64_t r2 = (r * r) >> 16;
    const uint64_t n  = 65536ull - r2;
    const uint64_t d  = 65536ull + r2;
    return (uint32_t)((256ull * n + d / 2) / d);
}

// scene-change: changed*100 > pct*n (strict > matching MVUtensils sum > th2; 100 disables SCD; pct==0 needs >=1)
static inline bool mcd_scene_change_decision(uint32_t changed, uint32_t n, uint32_t thscd2_pct) {
    if (!changed || !n) {
        return false;
    }
    return ((uint64_t)changed * 100 > (uint64_t)thscd2_pct * n);
}

static inline uint32_t mcd_block_aligned_dim(uint32_t dim, uint32_t blk, uint32_t ov) {
    if (blk <= ov || dim <= blk) {
        return blk;
    }
    const uint32_t step = blk - ov;
    const uint32_t n    = (dim - ov + step - 1u) / step;
    return ov + n * step;
}

typedef struct McdPyramid McdPyramid;

// bilinear pyramid (1,3,3,1)/8; level 0 aliases src unpadded, >=1 allocated with pad margin; _mvu aligns & subsamples padding per MVUtensils
int             svt_mcd_pyramid_create(const McdPlane* src_planes, uint32_t n_planes, uint32_t pad, uint32_t max_levels,
                                       McdPyramid** out);
int             svt_mcd_pyramid_create_ex(const McdPlane* src_planes, uint32_t n_planes, uint32_t hpad, uint32_t vpad,
                                          uint32_t max_levels, int32_t rfilter, McdPyramid** out);
int             svt_mcd_pyramid_create_mvu(const McdPlane* src_planes, uint32_t n_planes, uint32_t x_ss, uint32_t y_ss,
                                           uint32_t blk_w, uint32_t blk_h, uint32_t hpad, uint32_t vpad,
                                           uint32_t max_levels, int32_t rfilter, McdPyramid** out);
void            svt_mcd_pyramid_destroy(McdPyramid** p);
const McdPlane* svt_mcd_pyramid_get(const McdPyramid* p, uint32_t plane, uint32_t level);
uint32_t        svt_mcd_pyramid_levels(const McdPyramid* p);
uint32_t        svt_mcd_pyramid_hpad(const McdPyramid* p);
uint32_t        svt_mcd_pyramid_vpad(const McdPyramid* p);
uint32_t        svt_mcd_pyramid_plane_hpad(const McdPyramid* p, uint32_t plane);
uint32_t        svt_mcd_pyramid_plane_vpad(const McdPyramid* p, uint32_t plane);

typedef struct McdPelSet McdPelSet;

// sub-pel planes (pel 1/2/4; sharp 0=bilinear,1=bicubic,2=wiener); interp and fetch clamp to bitdepth/padded region
int svt_mcd_pelset_create(const McdPlane* src_planes, uint32_t n_planes, uint32_t bitdepth, uint32_t pad,
                          McdPelSet** out);
int svt_mcd_pelset_create_ex(const McdPlane* src_planes, uint32_t n_planes, uint32_t bitdepth, uint32_t hpad,
                             uint32_t vpad, uint32_t pel, int32_t sharp, const McdPlane* borrow0, McdPelSet** out);
int svt_mcd_pelset_create_mvu(const McdPlane* src_planes, uint32_t n_planes, uint32_t x_ss, uint32_t y_ss,
                              uint32_t bitdepth, uint32_t hpad, uint32_t vpad, uint32_t pel, int32_t sharp,
                              const McdPlane* borrow_planes, McdPelSet** out);

// adopts caller's padded plane-0 integer-phase buffer; caller owns it, must outlive pelset; NULL == plain create
int      svt_mcd_pelset_create_borrow0(const McdPlane* src_planes, uint32_t n_planes, uint32_t bitdepth, uint32_t pad,
                                       const McdPlane* borrow0, McdPelSet** out);
void     svt_mcd_pelset_destroy(McdPelSet** p);
uint32_t svt_mcd_pelset_pel(const McdPelSet* s);
uint32_t svt_mcd_pelset_hpad(const McdPelSet* s);
uint32_t svt_mcd_pelset_vpad(const McdPelSet* s);
uint32_t svt_mcd_pelset_plane_hpad(const McdPelSet* s, uint32_t plane);
uint32_t svt_mcd_pelset_plane_vpad(const McdPelSet* s, uint32_t plane);

// dst = uint16_t[w*h] native-depth; (x,y) in pelset sub-pel units
void svt_mcd_pelset_fetch(const McdPelSet* s, uint32_t plane, int32_t x_halfpel, int32_t y_halfpel, uint32_t w,
                          uint32_t h, uint16_t* dst);

void svt_mcd_pelset_fetch_pad(const McdPelSet* s, uint32_t plane, int32_t x_halfpel, int32_t y_halfpel, uint32_t w,
                              uint32_t h, uint32_t eff_pad, uint16_t* dst);

void svt_mcd_pelset_locate(const McdPelSet* s, uint32_t plane, int32_t x_halfpel, int32_t y_halfpel, uint32_t w,
                           uint32_t h, uint32_t eff_pad, const void** row0, int32_t* stride);

void svt_mcd_pelset_locate_hv(const McdPelSet* s, uint32_t plane, int32_t x_pel, int32_t y_pel, uint32_t w, uint32_t h,
                              uint32_t eff_hpad, uint32_t eff_vpad, const void** row0, int32_t* stride);

// dfttest prefilter: 16x16 block, step 4, hann window; sigma curve (0,4)(0.2,9)(1,15) scaled by sigma_pct/100; dst must not alias src
int svt_mcd_dfttest_plane(const McdPlane* src, McdPlane* dst, uint32_t sigma_pct, uint32_t bitdepth);

// tables depend only on sigma_pct; read-only, shareable across threads
typedef struct McdDftCtx McdDftCtx;
int                      svt_mcd_dfttest_ctx_create(uint32_t sigma_pct, McdDftCtx** out);
int                      svt_mcd_dfttest_ctx_create_cfg(const McdDftCfg* cfg, McdDftCtx** out);
void                     svt_mcd_dfttest_ctx_destroy(McdDftCtx** ctx);
// ctx must match the sigma_pct of the plain call
int svt_mcd_dfttest_plane_with_ctx(const McdDftCtx* ctx, const McdPlane* src, McdPlane* dst, uint32_t bitdepth);

// luma-masked merge (vs-jetpack Prefilter.DFTTEST + std.MaskedMerge): exact integer LUT (peak = full_range ? pmax : 235<<(bd-8)),
// zimg Bilinear 4-tap [1,3,3,1]/8 left-sited / 3-tap [1,2,1]/4 colocated chroma downsampling, and exact std.MaskedMerge rounding
int svt_mcd_prefilter_mask_merge(const McdPlane* src_planes, const McdPlane* filt_planes, McdPlane* out_planes,
                                 uint32_t n_planes, uint32_t x_ss, uint32_t y_ss, uint32_t bitdepth);
int svt_mcd_prefilter_mask_merge_ex(const McdPlane* src_planes, const McdPlane* filt_planes, McdPlane* out_planes,
                                    uint32_t n_planes, uint32_t x_ss, uint32_t y_ss, uint32_t bitdepth,
                                    bool full_range, uint32_t chroma_loc);

// vs-jetpack prefilter_to_full_range: limited->full range + shadow-boosting luma curve; dst may alias src
int svt_mcd_prefilter_full_range(const McdPlane* src_planes, McdPlane* dst_planes, uint32_t n_planes,
                                 uint32_t bitdepth, bool full_range, double slope, double smooth);

typedef struct McdVector {
    int32_t x, y; // sub-pel luma units (pel 1/2/4), relative to block origin
    int32_t sad_norm; // normalized sad (legacy compat)
    int64_t sad; // exact mvutensils raw sad (or satd+chroma sad when satd)
} McdVector;

typedef struct McdMeResult {
    uint32_t   blk_w, blk_h, overlap, overlap_v;
    uint32_t   pel;
    bool       chroma; // chroma sad included in vecs[].sad
    uint32_t   n_blks_x, n_blks_y;
    McdVector* vecs; // n_blks_x*n_blks_y, row-major
    bool       scene_change;
    void*      pool; // optional McdBufPool* owning vecs
    uint32_t   sad_bitdepth; // 0 = inherit center->bitdepth
} McdMeResult;

int svt_mcd_me_analyze(const McdFrame* cur, const McdFrame* ref, int32_t delta, const McdConfig* cfg,
                       McdMeResult** out);

typedef struct McdMeScratch McdMeScratch;
int                         svt_mcd_me_scratch_create(McdMeScratch** out);
void                        svt_mcd_me_scratch_destroy(McdMeScratch** s);
int svt_mcd_me_analyze_s(const McdFrame* cur, const McdFrame* ref, int32_t delta, const McdConfig* cfg,
                         McdMeScratch* scratch, McdMeResult** out);
int svt_mcd_me_analyze_cfg(const McdFrame* cur, const McdFrame* ref, int32_t delta, const McdAnalyseCfg* acfg,
                           const McdDegrainCfg* dcfg, McdMeScratch* scratch, McdMeResult** out);

int  svt_mcd_me_recalculate(const McdFrame* cur, const McdFrame* ref, const McdConfig* cfg, McdMeResult* inout);
int  svt_mcd_me_recalculate_s(const McdFrame* cur, const McdFrame* ref, const McdConfig* cfg, McdMeScratch* scratch,
                              McdMeResult* inout);
int  svt_mcd_me_recalculate_cfg(const McdFrame* cur, const McdFrame* ref, const McdRecalcCfg* rcfg,
                                const McdDegrainCfg* dcfg, McdMeScratch* scratch, McdMeResult* inout);
void svt_mcd_me_result_free(McdMeResult** r);

typedef struct McdOverlapCache McdOverlapCache;
int                            svt_mcd_overlap_cache_create(McdOverlapCache** out);
void                           svt_mcd_overlap_cache_destroy(McdOverlapCache** c);

// dimensionless post-ME scene-change detector: flags a cut when > thscd2% of non-flat blocks have
// MSE_mc >= 0.5 * (var_a + var_b) (i.e. R^2 <= 0, ME predicts no better than a constant mean)
bool svt_mcd_r2_is_scene_change(const McdFrame* center, const McdFrame* ref, const McdMeResult* g, float thscd2);

// temporal degrain of center vs n_refs; per-block mvutensils weight 256*(1-r^2)/(1+r^2), 0 on scene change; raised-cosine^2 overlap grid sums 2048; limit clamps |out-src|; dst must not alias the ref planes it reads, and may alias center only after refs' pel are built
int svt_mcd_degrain_frame(const McdFrame* center, const McdFrame* const* refs, const McdMeResult* const* results,
                          uint32_t n_refs, const McdConfig* cfg, McdPlane* dst_planes);
int svt_mcd_degrain_frame_cfg(const McdFrame* center, const McdFrame* const* refs, const McdMeResult* const* results,
                              const int32_t* ref_deltas, uint32_t n_refs, const McdDegrainCfg* dcfg,
                              McdPlane* dst_planes);
int svt_mcd_degrain_frame_cfg_cached(const McdFrame* center, const McdFrame* const* refs,
                                     const McdMeResult* const* results, const int32_t* ref_deltas, uint32_t n_refs,
                                     const McdDegrainCfg* dcfg, McdOverlapCache* ov_cache, McdPlane* dst_planes);

static inline int32_t mcd_simd_clampi(int32_t v, int32_t lo, int32_t hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static inline uint32_t mcd_merge_getu(const McdPlane* p, uint32_t x, uint32_t y) {
    return p->highbd ? (uint32_t)((const uint16_t*)p->data)[(size_t)y * p->stride + x]
                     : (uint32_t)((const uint8_t*)p->data)[(size_t)y * p->stride + x];
}

static inline uint32_t mcd_merge_round_even(double v) {
    if (v <= 0.0) {
        return 0u;
    }
    const uint32_t fl   = (uint32_t)v;
    const double   frac = v - (double)fl;
    if (frac > 0.5) {
        return fl + 1u;
    }
    if (frac < 0.5) {
        return fl;
    }
    return (fl & 1u) ? (fl + 1u) : fl;
}

// Exact vs-jetpack Prefilter.DFTTEST mask LUT (weight of src; 0 = full dftt, peak = dark retention)
static inline void mcd_merge_build_lut(uint16_t* lut, uint32_t bitdepth, bool full_range) {
    const uint32_t pmax  = (1u << bitdepth) - 1u;
    const uint32_t peak  = full_range ? pmax : (235u << (bitdepth - 8u));
    const double   lower = full_range ? 0.0 : (double)(16u << (bitdepth - 8u));
    const double   upper = full_range ? (double)((59u * pmax + 109u) / 219u) : (double)(75u << (bitdepth - 8u));
    const double   span  = upper - lower;
    const double   slope = (double)peak / span;
    for (uint32_t y = 0; y <= pmax; ++y) {
        if ((double)y < lower) {
            lut[y] = (uint16_t)peak;
        } else if ((double)y > upper) {
            lut[y] = 0u;
        } else {
            const double   v  = (double)peak - ((double)y - lower) * slope;
            const uint32_t iv = mcd_merge_round_even(v);
            lut[y]            = (uint16_t)(iv > pmax ? pmax : iv);
        }
    }
}

static inline uint32_t mcd_merge_mask_u(const McdPlane* yl, uint32_t x, uint32_t y, const uint16_t* lut,
                                        uint32_t pmax) {
    const uint32_t yv = mcd_merge_getu(yl, x, y);
    return (uint32_t)lut[yv <= pmax ? yv : pmax];
}

// Returns unshifted 4x horizontal sum [1, 2, 1] when x_ss == 1, or unscaled sample when x_ss == 0
static inline uint32_t mcd_merge_mask_h3_u(const McdPlane* yl, uint32_t cx, uint32_t ly, uint32_t x_ss,
                                           const uint16_t* lut, uint32_t pmax) {
    const uint32_t wm1 = yl->w - 1u;
    if (x_ss == 0u) {
        const uint32_t x = cx < wm1 ? cx : wm1;
        return mcd_merge_mask_u(yl, x, ly, lut, pmax);
    }
    const uint32_t two = 2u * cx;
    const uint32_t xl  = (two > 0u) ? ((two - 1u < wm1) ? (two - 1u) : wm1) : 0u;
    const uint32_t xc  = two < wm1 ? two : wm1;
    const uint32_t xr  = (two + 1u < wm1) ? (two + 1u) : wm1;
    return mcd_merge_mask_u(yl, xl, ly, lut, pmax) + 2u * mcd_merge_mask_u(yl, xc, ly, lut, pmax) +
           mcd_merge_mask_u(yl, xr, ly, lut, pmax);
}

static inline uint32_t mcd_merge_chroma_u(const McdPlane* yl, uint32_t cx, uint32_t cy, uint32_t x_ss, uint32_t y_ss,
                                          const uint16_t* lut, uint32_t pmax, uint32_t chroma_loc) {
    const uint32_t hm1 = yl->h - 1u;
    if (y_ss == 0u) {
        const uint32_t ly = cy < hm1 ? cy : hm1;
        const uint32_t mh = mcd_merge_mask_h3_u(yl, cx, ly, x_ss, lut, pmax);
        return x_ss ? ((mh + 2u) >> 2) : mh;
    }
    const uint32_t twoy = 2u * cy;
    if (chroma_loc == 2u) {
        // Top-left (colocated): 3-tap vertical [1, 2, 1] / 4
        const uint32_t yt = (twoy > 0u) ? ((twoy - 1u < hm1) ? (twoy - 1u) : hm1) : 0u;
        const uint32_t yc = twoy < hm1 ? twoy : hm1;
        const uint32_t yb = (twoy + 1u < hm1) ? (twoy + 1u) : hm1;
        const uint32_t mv = mcd_merge_mask_h3_u(yl, cx, yt, x_ss, lut, pmax) +
                            2u * mcd_merge_mask_h3_u(yl, cx, yc, x_ss, lut, pmax) +
                            mcd_merge_mask_h3_u(yl, cx, yb, x_ss, lut, pmax);
        return x_ss ? ((mv + 8u) >> 4) : ((mv + 2u) >> 2);
    }
    // Left-sited (default 4:2:0): 4-tap vertical [1, 3, 3, 1] / 8 matching zimg resize.Bilinear(src_left=-0.5)
    const uint32_t y0 = (twoy > 0u) ? ((twoy - 1u < hm1) ? (twoy - 1u) : hm1) : 0u;
    const uint32_t y1 = twoy < hm1 ? twoy : hm1;
    const uint32_t y2 = (twoy + 1u < hm1) ? (twoy + 1u) : hm1;
    const uint32_t y3 = (twoy + 2u < hm1) ? (twoy + 2u) : hm1;
    const uint32_t mv = mcd_merge_mask_h3_u(yl, cx, y0, x_ss, lut, pmax) +
                        3u * (mcd_merge_mask_h3_u(yl, cx, y1, x_ss, lut, pmax) +
                              mcd_merge_mask_h3_u(yl, cx, y2, x_ss, lut, pmax)) +
                        mcd_merge_mask_h3_u(yl, cx, y3, x_ss, lut, pmax);
    return x_ss ? ((mv + 16u) >> 5) : ((mv + 4u) >> 3);
}

// Exact VapourSynth std.MaskedMerge(dftt, src, mask): (dft*(pmax-m) + src*m + (pmax>>1)) / pmax
// Exact division by (2^bd - 1): (num + 1 + (num >> bd)) >> bd for all 0 <= num < 2^(2*bd) - 1
static inline void mcd_merge_pix_u(const McdPlane* s, const McdPlane* f, McdPlane* o, uint32_t x, uint32_t y,
                                   uint32_t m_src, uint32_t pmax, uint32_t bitdepth) {
    uint32_t sv = mcd_merge_getu(s, x, y);
    uint32_t fv = mcd_merge_getu(f, x, y);
    if (sv > pmax) sv = pmax;
    if (fv > pmax) fv = pmax;
    const uint32_t num = fv * (pmax - m_src) + sv * m_src + (pmax >> 1);
    uint32_t       iv  = (num + 1u + (num >> bitdepth)) >> bitdepth;
    if (iv > pmax) {
        iv = pmax;
    }
    if (o->highbd) {
        ((uint16_t*)o->data)[(size_t)y * o->stride + x] = (uint16_t)iv;
    } else {
        ((uint8_t*)o->data)[(size_t)y * o->stride + x] = (uint8_t)iv;
    }
}

#ifdef __cplusplus
}
#endif

#endif // MC_DENOISE_H_
