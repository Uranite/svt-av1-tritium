/*
* Copyright (c) 2026, Alliance for Open Media. All rights reserved
*
* This source code is subject to the terms of the BSD 2 Clause License and
* the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
* was not distributed with this source code in the LICENSE file, you can
* obtain it at www.aomedia.org/license/software. If the Alliance for Open
* Media Patent License 1.0 was not distributed with this source code in the
* PATENTS file, you can obtain it at www.aomedia.org/license/patent.
*/

#include <arm_neon.h>
#include <string.h>
#include "daala_dist.h"
#include "common_dsp_rtcd.h"

#define OD_DIST_LP_MID (5)

static inline void store_s16x8_as_s32_neon(int32_t* dst, int16x8_t f16) {
    vst1q_s32(dst, vmovl_s16(vget_low_s16(f16)));
    vst1q_s32(dst + 4, vmovl_s16(vget_high_s16(f16)));
}

static inline int16x8_t filter_h_8_neon(int16x8_t e) {
    int16x8_t zero  = vdupq_n_s16(0);
    int16x8_t prev  = vextq_s16(zero, e, 7);
    int16x8_t next  = vextq_s16(e, zero, 1);
    prev            = vsetq_lane_s16(vgetq_lane_s16(e, 1), prev, 0);
    next            = vsetq_lane_s16(vgetq_lane_s16(e, 6), next, 7);
    int16x8_t cur_5 = vaddq_s16(vshlq_n_s16(e, 2), e);
    return vaddq_s16(vaddq_s16(cur_5, prev), next);
}

void svt_aom_od_compute_diff_and_filter_h_neon(const uint16_t* x, uint32_t x_stride, const uint16_t* y,
                                               uint32_t y_stride, int32_t* tmp, uint32_t tmp_stride, uint32_t width,
                                               uint32_t height) {
    if (width < 2) {
        return;
    }
    if (width == 8) {
        for (uint32_t i = 0; i < height; i++) {
            int16x8_t vx = vreinterpretq_s16_u16(vld1q_u16(x + i * x_stride));
            int16x8_t vy = vreinterpretq_s16_u16(vld1q_u16(y + i * y_stride));
            store_s16x8_as_s32_neon(tmp + i * tmp_stride, filter_h_8_neon(vsubq_s16(vx, vy)));
        }
        return;
    }
    for (uint32_t i = 0; i < height; i++) {
        const uint16_t* row_x   = x + i * x_stride;
        const uint16_t* row_y   = y + i * y_stride;
        int32_t*        row_tmp = tmp + i * tmp_stride;
        uint32_t        j       = 1;
        for (; j + 8 <= width - 1; j += 8) {
            int16x8_t ep = vsubq_s16(vreinterpretq_s16_u16(vld1q_u16(&row_x[j - 1])),
                                     vreinterpretq_s16_u16(vld1q_u16(&row_y[j - 1])));
            int16x8_t ec = vsubq_s16(vreinterpretq_s16_u16(vld1q_u16(&row_x[j])),
                                     vreinterpretq_s16_u16(vld1q_u16(&row_y[j])));
            int16x8_t en = vsubq_s16(vreinterpretq_s16_u16(vld1q_u16(&row_x[j + 1])),
                                     vreinterpretq_s16_u16(vld1q_u16(&row_y[j + 1])));
            int16x8_t c5 = vaddq_s16(vshlq_n_s16(ec, 2), ec);
            store_s16x8_as_s32_neon(&row_tmp[j], vaddq_s16(vaddq_s16(c5, ep), en));
        }
        for (; j < width - 1; j++) {
            int32_t ep = (int32_t)row_x[j - 1] - (int32_t)row_y[j - 1];
            int32_t ec = (int32_t)row_x[j] - (int32_t)row_y[j];
            int32_t en = (int32_t)row_x[j + 1] - (int32_t)row_y[j + 1];
            row_tmp[j] = OD_DIST_LP_MID * ec + ep + en;
        }
        int32_t e0         = (int32_t)row_x[0] - (int32_t)row_y[0];
        int32_t e1         = (int32_t)row_x[1] - (int32_t)row_y[1];
        row_tmp[0]         = OD_DIST_LP_MID * e0 + 2 * e1;
        int32_t el         = (int32_t)row_x[width - 1] - (int32_t)row_y[width - 1];
        int32_t ep         = (int32_t)row_x[width - 2] - (int32_t)row_y[width - 2];
        row_tmp[width - 1] = OD_DIST_LP_MID * el + 2 * ep;
    }
}

void svt_aom_od_compute_diff_and_filter_h_u8_neon(const uint8_t* x, uint32_t x_stride, const uint8_t* y,
                                                  uint32_t y_stride, int32_t* tmp, uint32_t tmp_stride, uint32_t width,
                                                  uint32_t height) {
    if (width < 2) {
        return;
    }
    if (width == 8) {
        for (uint32_t i = 0; i < height; i++) {
            int16x8_t e = vreinterpretq_s16_u16(vsubl_u8(vld1_u8(x + i * x_stride), vld1_u8(y + i * y_stride)));
            store_s16x8_as_s32_neon(tmp + i * tmp_stride, filter_h_8_neon(e));
        }
        return;
    }
    for (uint32_t i = 0; i < height; i++) {
        const uint8_t* row_x   = x + i * x_stride;
        const uint8_t* row_y   = y + i * y_stride;
        int32_t*       row_tmp = tmp + i * tmp_stride;
        uint32_t       j       = 1;
        for (; j + 8 <= width - 1; j += 8) {
            int16x8_t ep = vreinterpretq_s16_u16(vsubl_u8(vld1_u8(&row_x[j - 1]), vld1_u8(&row_y[j - 1])));
            int16x8_t ec = vreinterpretq_s16_u16(vsubl_u8(vld1_u8(&row_x[j]), vld1_u8(&row_y[j])));
            int16x8_t en = vreinterpretq_s16_u16(vsubl_u8(vld1_u8(&row_x[j + 1]), vld1_u8(&row_y[j + 1])));
            int16x8_t c5 = vaddq_s16(vshlq_n_s16(ec, 2), ec);
            store_s16x8_as_s32_neon(&row_tmp[j], vaddq_s16(vaddq_s16(c5, ep), en));
        }
        for (; j < width - 1; j++) {
            int32_t ep = (int32_t)row_x[j - 1] - (int32_t)row_y[j - 1];
            int32_t ec = (int32_t)row_x[j] - (int32_t)row_y[j];
            int32_t en = (int32_t)row_x[j + 1] - (int32_t)row_y[j + 1];
            row_tmp[j] = OD_DIST_LP_MID * ec + ep + en;
        }
        int32_t e0         = (int32_t)row_x[0] - (int32_t)row_y[0];
        int32_t e1         = (int32_t)row_x[1] - (int32_t)row_y[1];
        row_tmp[0]         = OD_DIST_LP_MID * e0 + 2 * e1;
        int32_t el         = (int32_t)row_x[width - 1] - (int32_t)row_y[width - 1];
        int32_t ep         = (int32_t)row_x[width - 2] - (int32_t)row_y[width - 2];
        row_tmp[width - 1] = OD_DIST_LP_MID * el + 2 * ep;
    }
}

void svt_aom_od_compute_diff_and_filter_h_u10_neon(const uint16_t* x, uint32_t x_stride, const uint16_t* y,
                                                   uint32_t y_stride, int32_t* tmp, uint32_t tmp_stride, uint32_t width,
                                                   uint32_t height) {
    if (width < 2) {
        return;
    }
    if (width == 8) {
        for (uint32_t i = 0; i < height; i++) {
            int16x8_t vx = vreinterpretq_s16_u16(vshrq_n_u16(vld1q_u16(x + i * x_stride), 2));
            int16x8_t vy = vreinterpretq_s16_u16(vshrq_n_u16(vld1q_u16(y + i * y_stride), 2));
            store_s16x8_as_s32_neon(tmp + i * tmp_stride, filter_h_8_neon(vsubq_s16(vx, vy)));
        }
        return;
    }
    for (uint32_t i = 0; i < height; i++) {
        const uint16_t* row_x   = x + i * x_stride;
        const uint16_t* row_y   = y + i * y_stride;
        int32_t*        row_tmp = tmp + i * tmp_stride;
        uint32_t        j       = 1;
        for (; j + 8 <= width - 1; j += 8) {
            int16x8_t ep = vsubq_s16(vreinterpretq_s16_u16(vshrq_n_u16(vld1q_u16(&row_x[j - 1]), 2)),
                                     vreinterpretq_s16_u16(vshrq_n_u16(vld1q_u16(&row_y[j - 1]), 2)));
            int16x8_t ec = vsubq_s16(vreinterpretq_s16_u16(vshrq_n_u16(vld1q_u16(&row_x[j]), 2)),
                                     vreinterpretq_s16_u16(vshrq_n_u16(vld1q_u16(&row_y[j]), 2)));
            int16x8_t en = vsubq_s16(vreinterpretq_s16_u16(vshrq_n_u16(vld1q_u16(&row_x[j + 1]), 2)),
                                     vreinterpretq_s16_u16(vshrq_n_u16(vld1q_u16(&row_y[j + 1]), 2)));
            int16x8_t c5 = vaddq_s16(vshlq_n_s16(ec, 2), ec);
            store_s16x8_as_s32_neon(&row_tmp[j], vaddq_s16(vaddq_s16(c5, ep), en));
        }
        for (; j < width - 1; j++) {
            int32_t ep = (int32_t)(row_x[j - 1] >> 2) - (int32_t)(row_y[j - 1] >> 2);
            int32_t ec = (int32_t)(row_x[j] >> 2) - (int32_t)(row_y[j] >> 2);
            int32_t en = (int32_t)(row_x[j + 1] >> 2) - (int32_t)(row_y[j + 1] >> 2);
            row_tmp[j] = OD_DIST_LP_MID * ec + ep + en;
        }
        int32_t e0         = (int32_t)(row_x[0] >> 2) - (int32_t)(row_y[0] >> 2);
        int32_t e1         = (int32_t)(row_x[1] >> 2) - (int32_t)(row_y[1] >> 2);
        row_tmp[0]         = OD_DIST_LP_MID * e0 + 2 * e1;
        int32_t el         = (int32_t)(row_x[width - 1] >> 2) - (int32_t)(row_y[width - 1] >> 2);
        int32_t ep         = (int32_t)(row_x[width - 2] >> 2) - (int32_t)(row_y[width - 2] >> 2);
        row_tmp[width - 1] = OD_DIST_LP_MID * el + 2 * ep;
    }
}

void svt_aom_od_filter_v_neon(const int32_t* tmp, uint32_t tmp_stride, int32_t* e_lp, uint32_t e_lp_stride,
                              uint32_t width, uint32_t height) {
    if (width == 0 || height < 2) {
        return;
    }
    for (uint32_t i = 0; i < height; i++) {
        const int32_t* row_curr = tmp + i * tmp_stride;
        int32_t*       row_lp   = e_lp + i * e_lp_stride;
        if (i == 0 || i == height - 1) {
            const int32_t* row_other = tmp + (i == 0 ? tmp_stride : (i - 1) * tmp_stride);
            uint32_t       j         = 0;
            for (; j + 4 <= width; j += 4) {
                int32x4_t t0 = vld1q_s32(&row_curr[j]);
                int32x4_t t1 = vld1q_s32(&row_other[j]);
                vst1q_s32(&row_lp[j], vaddq_s32(vaddq_s32(vshlq_n_s32(t0, 2), t0), vshlq_n_s32(t1, 1)));
            }
            for (; j < width; j++) {
                row_lp[j] = OD_DIST_LP_MID * row_curr[j] + 2 * row_other[j];
            }
        } else {
            const int32_t* row_prev = tmp + (i - 1) * tmp_stride;
            const int32_t* row_next = tmp + (i + 1) * tmp_stride;
            uint32_t       j        = 0;
            for (; j + 4 <= width; j += 4) {
                int32x4_t prev = vld1q_s32(&row_prev[j]);
                int32x4_t curr = vld1q_s32(&row_curr[j]);
                int32x4_t next = vld1q_s32(&row_next[j]);
                vst1q_s32(&row_lp[j], vaddq_s32(vaddq_s32(vshlq_n_s32(curr, 2), curr), vaddq_s32(prev, next)));
            }
            for (; j < width; j++) {
                row_lp[j] = OD_DIST_LP_MID * row_curr[j] + row_prev[j] + row_next[j];
            }
        }
    }
}

static inline uint32_t hsum_var_4x4_neon(uint16x8_t r01, uint16x8_t r23) {
    uint32_t sum = (uint32_t)vaddvq_u16(r01) + (uint32_t)vaddvq_u16(r23);
    uint32x4_t sq = vmlal_u16(vmull_u16(vget_low_u16(r01), vget_low_u16(r01)), vget_high_u16(r01), vget_high_u16(r01));
    sq            = vmlal_u16(sq, vget_low_u16(r23), vget_low_u16(r23));
    sq            = vmlal_u16(sq, vget_high_u16(r23), vget_high_u16(r23));
    int s2        = (int)vaddvq_u32(sq);
    int si        = (int)sum;
    return (uint32_t)((s2 - (si * si >> 4)) >> 4);
}

static inline uint32_t od_var_4x4_u16_neon(const uint16_t* x, uint32_t stride) {
    uint16x8_t r01 = vcombine_u16(vld1_u16(x + 0 * stride), vld1_u16(x + 1 * stride));
    uint16x8_t r23 = vcombine_u16(vld1_u16(x + 2 * stride), vld1_u16(x + 3 * stride));
    return hsum_var_4x4_neon(r01, r23);
}

static inline uint32_t od_var_4x4_u10_neon(const uint16_t* x, uint32_t stride) {
    uint16x8_t r01 = vshrq_n_u16(vcombine_u16(vld1_u16(x + 0 * stride), vld1_u16(x + 1 * stride)), 2);
    uint16x8_t r23 = vshrq_n_u16(vcombine_u16(vld1_u16(x + 2 * stride), vld1_u16(x + 3 * stride)), 2);
    return hsum_var_4x4_neon(r01, r23);
}

static inline uint32_t od_var_4x4_u8_neon(const uint8_t* x, uint32_t stride) {
    uint32_t row0, row1, row2, row3;
    memcpy(&row0, x + 0 * stride, sizeof(row0));
    memcpy(&row1, x + 1 * stride, sizeof(row1));
    memcpy(&row2, x + 2 * stride, sizeof(row2));
    memcpy(&row3, x + 3 * stride, sizeof(row3));
    uint8x8_t r01b = vreinterpret_u8_u32(vset_lane_u32(row1, vdup_n_u32(row0), 1));
    uint8x8_t r23b = vreinterpret_u8_u32(vset_lane_u32(row3, vdup_n_u32(row2), 1));
    return hsum_var_4x4_neon(vmovl_u8(r01b), vmovl_u8(r23b));
}

static inline uint64_t od_sum_sq_8x8_neon(const int32_t* e_lp, uint32_t e_lp_stride) {
    int64x2_t accum = vdupq_n_s64(0);
    for (int i = 0; i < 8; i++) {
        int32x4_t lo = vld1q_s32(e_lp + i * e_lp_stride);
        int32x4_t hi = vld1q_s32(e_lp + i * e_lp_stride + 4);
        accum        = vmlal_s32(accum, vget_low_s32(lo), vget_low_s32(lo));
        accum        = vmlal_s32(accum, vget_high_s32(lo), vget_high_s32(lo));
        accum        = vmlal_s32(accum, vget_low_s32(hi), vget_low_s32(hi));
        accum        = vmlal_s32(accum, vget_high_s32(hi), vget_high_s32(hi));
    }
    return (uint64_t)vaddvq_s64(accum);
}

void svt_aom_od_compute_var_8x8_neon(const uint16_t* x, uint32_t x_stride, uint32_t* varx) {
    int idx = 0;
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            varx[idx++] = od_var_4x4_u16_neon(x + 2 * i * x_stride + 2 * j, x_stride);
        }
    }
}

void svt_aom_od_compute_var_8x8_u8_neon(const uint8_t* x, uint32_t x_stride, uint32_t* varx) {
    int idx = 0;
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            varx[idx++] = od_var_4x4_u8_neon(x + 2 * i * x_stride + 2 * j, x_stride);
        }
    }
}

void svt_aom_od_compute_var_8x8_u10_neon(const uint16_t* x, uint32_t x_stride, uint32_t* varx) {
    int idx = 0;
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            varx[idx++] = od_var_4x4_u10_neon(x + 2 * i * x_stride + 2 * j, x_stride);
        }
    }
}

void svt_aom_od_compute_var_y_and_dist_8x8_neon(const uint16_t* y, uint32_t y_stride, const int32_t* e_lp,
                                                uint32_t e_lp_stride, uint32_t* vary, uint64_t* sum_e_lp_sq) {
    svt_aom_od_compute_var_8x8_neon(y, y_stride, vary);
    *sum_e_lp_sq = od_sum_sq_8x8_neon(e_lp, e_lp_stride);
}

void svt_aom_od_compute_var_y_and_dist_8x8_u8_neon(const uint8_t* y, uint32_t y_stride, const int32_t* e_lp,
                                                   uint32_t e_lp_stride, uint32_t* vary, uint64_t* sum_e_lp_sq) {
    svt_aom_od_compute_var_8x8_u8_neon(y, y_stride, vary);
    *sum_e_lp_sq = od_sum_sq_8x8_neon(e_lp, e_lp_stride);
}

void svt_aom_od_compute_var_y_and_dist_8x8_u10_neon(const uint16_t* y, uint32_t y_stride, const int32_t* e_lp,
                                                    uint32_t e_lp_stride, uint32_t* vary, uint64_t* sum_e_lp_sq) {
    svt_aom_od_compute_var_8x8_u10_neon(y, y_stride, vary);
    *sum_e_lp_sq = od_sum_sq_8x8_neon(e_lp, e_lp_stride);
}

void svt_aom_od_compute_var_and_dist_8x8_neon(const uint16_t* x, uint32_t x_stride, const uint16_t* y,
                                              uint32_t y_stride, const int32_t* e_lp, uint32_t e_lp_stride,
                                              uint32_t* varx, uint32_t* vary, uint64_t* sum_e_lp_sq) {
    int idx = 0;
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            varx[idx] = od_var_4x4_u16_neon(x + 2 * i * x_stride + 2 * j, x_stride);
            vary[idx] = od_var_4x4_u16_neon(y + 2 * i * y_stride + 2 * j, y_stride);
            idx++;
        }
    }
    *sum_e_lp_sq = od_sum_sq_8x8_neon(e_lp, e_lp_stride);
}
