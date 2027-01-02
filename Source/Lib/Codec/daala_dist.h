/*
* Copyright (c) 2016, Alliance for Open Media. All rights reserved
*
* This source code is subject to the terms of the BSD 2 Clause License and
* the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
* was not distributed with this source code in the LICENSE file, you can
* obtain it at www.aomedia.org/license/software. If the Alliance for Open
* Media Patent License 1.0 was not distributed with this source code in the
* PATENTS file, you can obtain it at www.aomedia.org/license/patent.
*/

#ifndef EbDaalaDist_h
#define EbDaalaDist_h

#include "definitions.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef int32_t od_coeff;

#define DAALA_MAX_8X8_TILES ((MAX_TX_SIZE / 8) * (MAX_TX_SIZE / 8))

typedef struct DaalaSourceTile {
    uint32_t vx[9];
    double   sqrt_vx[9];
} DaalaSourceTile;

typedef struct DaalaSourceCache {
    uint32_t        width;
    uint32_t        height;
    uint8_t         valid;
    DaalaSourceTile tiles[DAALA_MAX_8X8_TILES];
} DaalaSourceCache;

double svt_aom_daala_fast_pow_neg_1_3(double x);
double svt_aom_od_compute_dist(uint16_t* x, uint16_t* y, int bsize_w, int bsize_h, int qindex, int activity_masking);
double svt_aom_od_compute_dist_u8_strided(const uint8_t* x, uint32_t x_stride, const uint8_t* y, uint32_t y_stride,
                                          int bsize_w, int bsize_h, int qindex, int activity_masking);
double svt_aom_od_compute_dist_u10_strided(const uint16_t* x, uint32_t x_stride, const uint16_t* y, uint32_t y_stride,
                                           int bsize_w, int bsize_h, int qindex, int activity_masking);
double svt_aom_od_compute_dist_md(uint16_t* x, uint16_t* y, int bsize_w, int bsize_h);
double svt_aom_od_compute_dist_md_cached(uint16_t* x, uint16_t* y, int bsize_w, int bsize_h,
                                         DaalaSourceCache* src_cache);
double svt_aom_od_compute_dist_md_u8_strided(const uint8_t* x, uint32_t x_stride, const uint8_t* y, uint32_t y_stride,
                                             int bsize_w, int bsize_h, DaalaSourceCache* src_cache);
double svt_aom_od_compute_dist_md_u10_strided(const uint16_t* x, uint32_t x_stride, const uint16_t* y,
                                              uint32_t y_stride, int bsize_w, int bsize_h,
                                              DaalaSourceCache* src_cache);

#ifdef __cplusplus
}
#endif

#endif // EbDaalaDist_h
