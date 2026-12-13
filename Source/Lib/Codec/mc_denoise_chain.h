/*
 * Copyright (c) 2026, Uranite
 *
 * This source code is subject to the terms of the BSD 3-Clause Clear License
 * and the Alliance for Open Media Patent License 1.0. If the BSD 3-Clause Clear
 * License was not distributed with this source code in the LICENSE file, you
 * can obtain it at https://www.aomedia.org/license. If the Alliance for Open
 * Media Patent License 1.0 was not distributed with this source code in the
 * PATENTS file, you can obtain it at
 * https://www.aomedia.org/license/patent-license.
 */
#ifndef MC_DENOISE_CHAIN_H_
#define MC_DENOISE_CHAIN_H_

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "EbSvtAv1Enc.h"

#ifdef __cplusplus
extern "C" {
#endif

#define MCD_MAX_TR 25 // matches MVUtensils kMaxDegrainRadius
#define MCD_MAX_RECALC 4
#define MCD_MAX_BRANCH_FILTERS 3
#define MCD_MAX_SLOC 16

typedef enum McdSpatialFilterKind {
    MCD_FILT_NONE       = 0,
    MCD_FILT_DFTTEST    = 1,
    MCD_FILT_TBILATERAL = 2,
    MCD_FILT_CAS        = 3,
    MCD_FILT_FULLRANGE  = 4,
} McdSpatialFilterKind;

typedef enum McdSearchType {
    MCD_SEARCH_LOGARITHMIC = 0,
    MCD_SEARCH_EXHAUSTIVE  = 1,
    MCD_SEARCH_HEX2        = 2,
    MCD_SEARCH_UMH         = 3,
    MCD_SEARCH_HORIZONTAL  = 4,
    MCD_SEARCH_VERTICAL    = 5,
} McdSearchType;

typedef struct McdCasCfg {
    float   sharpness;
    uint8_t plane_mask; // bit 0=Y, 1=U, 2=V
} McdCasCfg;

typedef struct McdTbilCfg {
    int32_t diameter[3];
    double  sdev[3];
    double  idev[3];
    double  cs[3];
    bool    d2;
    int32_t kern_s;
    int32_t kern_i;
    int32_t restype; // 0=mean, 1=median, 2=cw-median, 3=mlr
    uint8_t plane_mask; // bit 0=Y, 1=U, 2=V
} McdTbilCfg;

typedef struct McdFullRangeCfg {
    double slope;
    double smooth;
} McdFullRangeCfg;

typedef struct McdDftCfg {
    int32_t  ftype;
    float    sigma;
    float    sigma2;
    float    pmin;
    float    pmax;
    int32_t  sbsize;
    int32_t  sosize;
    int32_t  swin;
    float    sbeta;
    bool     zmean;
    float    f0beta;
    uint32_t sloc_count; // 0 = scalar sigma; >0 = piecewise-linear curve
    float    sloc_freq[MCD_MAX_SLOC];
    float    sloc_val[MCD_MAX_SLOC];
    uint8_t  plane_mask; // bit 0=Y, 1=U, 2=V
    bool     mask; // luma-mask merge (matches vs-jetpack Prefilter.DFTTEST)
    uint32_t legacy_sigma_pct; // nonzero = legacy vsdenoise sstring scaling
} McdDftCfg;

typedef struct McdSpatialFilterSpec {
    McdSpatialFilterKind kind;
    union {
        McdCasCfg       cas;
        McdTbilCfg      tbil;
        McdDftCfg       dft;
        McdFullRangeCfg fullrange;
    } u;
} McdSpatialFilterSpec;

typedef struct McdFilterBranch {
    McdSpatialFilterSpec filters[MCD_MAX_BRANCH_FILTERS];
    uint32_t             count;
} McdFilterBranch;

typedef struct McdSuperCfg {
    int32_t pel;
    int32_t hpad;
    int32_t vpad;
    bool    onelevel;
    int32_t sharp; // 0=bilinear, 1=bicubic, 2=wiener
    int32_t rfilter;
    bool    chroma;
} McdSuperCfg;

typedef struct McdAnalyseCfg {
    int32_t blksize;
    int32_t blksizev;
    int32_t overlap;
    int32_t overlapv;
    bool    overlap_explicit;
    int32_t levels; // 0 = auto
    int32_t search;
    int32_t searchparam;
    int32_t pelsearch; // 0 = inherit super.pel
    int32_t mvlambda;
    bool    chroma;
    int32_t lsad;
    int32_t plevel;
    bool    globalmv;
    int32_t pnew;
    int32_t pzero;
    bool    pzero_explicit;
    int32_t pglobal;
    int32_t badsad;
    int32_t badrange;
    bool    meander;
    int32_t trymany;
    bool    satd;
} McdAnalyseCfg;

typedef struct McdRecalcCfg {
    int32_t thsad;
    bool    smooth;
    int32_t blksize;
    int32_t blksizev;
    int32_t overlap;
    int32_t overlapv;
    bool    overlap_explicit;
    int32_t search;
    int32_t searchparam;
    int32_t mvlambda;
    bool    chroma;
    int32_t pnew;
    bool    meander;
    bool    satd;
} McdRecalcCfg;

typedef struct McdDegrainCfg {
    uint8_t tr;
    int32_t thsad[3]; // per-plane [Y, U, V]
    int32_t thsad2[3]; // cosine-interpolated far-delta thsad
    bool    has_thsad2;
    uint8_t plane_mask; // bit 0=Y, 1=U, 2=V
    float   limit[3]; // 8-bit normalized max delta; 0 = unlimited
    bool    has_limit[3];
    int32_t thscd1;
    float   thscd2;
    bool    full_range;
} McdDegrainCfg;

typedef struct McdPipelineConfig {
    McdFilterBranch pre;
    McdFilterBranch search;
    McdFilterBranch comp;
    McdSuperCfg     super_search;
    McdSuperCfg     super_comp;
    bool            super_comp_explicit;
    McdAnalyseCfg   analyse;
    McdRecalcCfg    recalc[MCD_MAX_RECALC];
    uint32_t        num_recalc;
    McdDegrainCfg   degrain;
} McdPipelineConfig;

void svt_mcd_pipeline_set_defaults(McdPipelineConfig* out);

// mutates only stages/keys present in chain; errbuf gets a diagnostic on error
EbErrorType svt_mcd_chain_parse(const char* chain, McdPipelineConfig* pipe, char* errbuf, size_t errbuf_sz);

EbErrorType svt_mcd_pipeline_resolve(const EbSvtAv1EncConfiguration* cfg, McdPipelineConfig* out, char* errbuf,
                                     size_t errbuf_sz);

EbErrorType svt_mcd_pipeline_validate_format(const McdPipelineConfig* pipe, uint32_t x_ss, uint32_t y_ss, char* errbuf,
                                             size_t errbuf_sz);

#ifdef __cplusplus
}
#endif

#endif // MC_DENOISE_CHAIN_H_
