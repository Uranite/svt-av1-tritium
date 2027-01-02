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

#include <smmintrin.h>
#include <limits.h>
#include "daala_dist.h"
#include "common_dsp_rtcd.h"

#define OD_DIST_LP_MID (5)

static inline __m128i filter_h_8_sse4_1(__m128i e) {
    __m128i prev  = _mm_insert_epi16(_mm_slli_si128(e, 2), _mm_extract_epi16(e, 1), 0);
    __m128i next  = _mm_insert_epi16(_mm_srli_si128(e, 2), _mm_extract_epi16(e, 6), 7);
    __m128i cur_5 = _mm_add_epi16(_mm_slli_epi16(e, 2), e);
    return _mm_add_epi16(_mm_add_epi16(cur_5, prev), next);
}

static inline void store_i16x8_as_i32_sse4_1(int32_t* dst, __m128i f16) {
    _mm_storeu_si128((__m128i*)dst, _mm_cvtepi16_epi32(f16));
    _mm_storeu_si128((__m128i*)(dst + 4), _mm_cvtepi16_epi32(_mm_srli_si128(f16, 8)));
}

void svt_aom_od_compute_diff_and_filter_h_sse4_1(const uint16_t* x, uint32_t x_stride, const uint16_t* y,
                                                 uint32_t y_stride, int32_t* tmp, uint32_t tmp_stride, uint32_t width,
                                                 uint32_t height) {
    if (width < 2) {
        return;
    }
    if (width == 8) {
        for (uint32_t i = 0; i < height; i++) {
            __m128i vx = _mm_loadu_si128((const __m128i*)(x + i * x_stride));
            __m128i vy = _mm_loadu_si128((const __m128i*)(y + i * y_stride));
            store_i16x8_as_i32_sse4_1(tmp + i * tmp_stride, filter_h_8_sse4_1(_mm_sub_epi16(vx, vy)));
        }
        return;
    }
    for (uint32_t i = 0; i < height; i++) {
        const uint16_t* row_x   = x + i * x_stride;
        const uint16_t* row_y   = y + i * y_stride;
        int32_t*        row_tmp = tmp + i * tmp_stride;
        uint32_t        j       = 1;
        for (; j + 8 <= width - 1; j += 8) {
            __m128i ep = _mm_sub_epi16(_mm_loadu_si128((const __m128i*)&row_x[j - 1]),
                                       _mm_loadu_si128((const __m128i*)&row_y[j - 1]));
            __m128i ec = _mm_sub_epi16(_mm_loadu_si128((const __m128i*)&row_x[j]),
                                       _mm_loadu_si128((const __m128i*)&row_y[j]));
            __m128i en = _mm_sub_epi16(_mm_loadu_si128((const __m128i*)&row_x[j + 1]),
                                       _mm_loadu_si128((const __m128i*)&row_y[j + 1]));
            __m128i c5 = _mm_add_epi16(_mm_slli_epi16(ec, 2), ec);
            store_i16x8_as_i32_sse4_1(&row_tmp[j], _mm_add_epi16(_mm_add_epi16(c5, ep), en));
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

void svt_aom_od_compute_diff_and_filter_h_u8_sse4_1(const uint8_t* x, uint32_t x_stride, const uint8_t* y,
                                                    uint32_t y_stride, int32_t* tmp, uint32_t tmp_stride,
                                                    uint32_t width, uint32_t height) {
    if (width < 2) {
        return;
    }
    if (width == 8) {
        for (uint32_t i = 0; i < height; i++) {
            __m128i vx = _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i*)(x + i * x_stride)));
            __m128i vy = _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i*)(y + i * y_stride)));
            store_i16x8_as_i32_sse4_1(tmp + i * tmp_stride, filter_h_8_sse4_1(_mm_sub_epi16(vx, vy)));
        }
        return;
    }
    for (uint32_t i = 0; i < height; i++) {
        const uint8_t* row_x   = x + i * x_stride;
        const uint8_t* row_y   = y + i * y_stride;
        int32_t*       row_tmp = tmp + i * tmp_stride;
        uint32_t       j       = 1;
        for (; j + 8 <= width - 1; j += 8) {
            __m128i ep = _mm_sub_epi16(_mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i*)&row_x[j - 1])),
                                       _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i*)&row_y[j - 1])));
            __m128i ec = _mm_sub_epi16(_mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i*)&row_x[j])),
                                       _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i*)&row_y[j])));
            __m128i en = _mm_sub_epi16(_mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i*)&row_x[j + 1])),
                                       _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i*)&row_y[j + 1])));
            __m128i c5 = _mm_add_epi16(_mm_slli_epi16(ec, 2), ec);
            store_i16x8_as_i32_sse4_1(&row_tmp[j], _mm_add_epi16(_mm_add_epi16(c5, ep), en));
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

void svt_aom_od_compute_diff_and_filter_h_u10_sse4_1(const uint16_t* x, uint32_t x_stride, const uint16_t* y,
                                                     uint32_t y_stride, int32_t* tmp, uint32_t tmp_stride,
                                                     uint32_t width, uint32_t height) {
    if (width < 2) {
        return;
    }
    if (width == 8) {
        for (uint32_t i = 0; i < height; i++) {
            __m128i vx = _mm_srli_epi16(_mm_loadu_si128((const __m128i*)(x + i * x_stride)), 2);
            __m128i vy = _mm_srli_epi16(_mm_loadu_si128((const __m128i*)(y + i * y_stride)), 2);
            store_i16x8_as_i32_sse4_1(tmp + i * tmp_stride, filter_h_8_sse4_1(_mm_sub_epi16(vx, vy)));
        }
        return;
    }
    for (uint32_t i = 0; i < height; i++) {
        const uint16_t* row_x   = x + i * x_stride;
        const uint16_t* row_y   = y + i * y_stride;
        int32_t*        row_tmp = tmp + i * tmp_stride;
        uint32_t        j       = 1;
        for (; j + 8 <= width - 1; j += 8) {
            __m128i ep = _mm_sub_epi16(_mm_srli_epi16(_mm_loadu_si128((const __m128i*)&row_x[j - 1]), 2),
                                       _mm_srli_epi16(_mm_loadu_si128((const __m128i*)&row_y[j - 1]), 2));
            __m128i ec = _mm_sub_epi16(_mm_srli_epi16(_mm_loadu_si128((const __m128i*)&row_x[j]), 2),
                                       _mm_srli_epi16(_mm_loadu_si128((const __m128i*)&row_y[j]), 2));
            __m128i en = _mm_sub_epi16(_mm_srli_epi16(_mm_loadu_si128((const __m128i*)&row_x[j + 1]), 2),
                                       _mm_srli_epi16(_mm_loadu_si128((const __m128i*)&row_y[j + 1]), 2));
            __m128i c5 = _mm_add_epi16(_mm_slli_epi16(ec, 2), ec);
            store_i16x8_as_i32_sse4_1(&row_tmp[j], _mm_add_epi16(_mm_add_epi16(c5, ep), en));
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

void svt_aom_od_filter_v_sse4_1(const int32_t* tmp, uint32_t tmp_stride, int32_t* e_lp, uint32_t e_lp_stride,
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
                __m128i t0   = _mm_loadu_si128((const __m128i*)&row_curr[j]);
                __m128i t1   = _mm_loadu_si128((const __m128i*)&row_other[j]);
                __m128i t0_5 = _mm_add_epi32(_mm_slli_epi32(t0, 2), t0);
                __m128i t1_2 = _mm_slli_epi32(t1, 1);
                _mm_storeu_si128((__m128i*)&row_lp[j], _mm_add_epi32(t0_5, t1_2));
            }
            for (; j < width; j++) {
                row_lp[j] = OD_DIST_LP_MID * row_curr[j] + 2 * row_other[j];
            }
        } else {
            const int32_t* row_prev = tmp + (i - 1) * tmp_stride;
            const int32_t* row_next = tmp + (i + 1) * tmp_stride;
            uint32_t       j        = 0;
            for (; j + 4 <= width; j += 4) {
                __m128i prev   = _mm_loadu_si128((const __m128i*)&row_prev[j]);
                __m128i curr   = _mm_loadu_si128((const __m128i*)&row_curr[j]);
                __m128i next   = _mm_loadu_si128((const __m128i*)&row_next[j]);
                __m128i curr_5 = _mm_add_epi32(_mm_slli_epi32(curr, 2), curr);
                __m128i res    = _mm_add_epi32(_mm_add_epi32(curr_5, prev), next);
                _mm_storeu_si128((__m128i*)&row_lp[j], res);
            }
            for (; j < width; j++) {
                row_lp[j] = OD_DIST_LP_MID * row_curr[j] + row_prev[j] + row_next[j];
            }
        }
    }
}

static inline uint32_t hsum_var_4x4_sse4_1(__m128i r01, __m128i r23) {
    __m128i ones    = _mm_set1_epi16(1);
    __m128i sum_all = _mm_add_epi32(_mm_madd_epi16(r01, ones), _mm_madd_epi16(r23, ones));
    sum_all         = _mm_add_epi32(sum_all, _mm_shuffle_epi32(sum_all, _MM_SHUFFLE(1, 0, 3, 2)));
    sum_all         = _mm_add_epi32(sum_all, _mm_shuffle_epi32(sum_all, _MM_SHUFFLE(2, 3, 0, 1)));
    int sum         = _mm_cvtsi128_si32(sum_all);

    __m128i sq_all = _mm_add_epi32(_mm_madd_epi16(r01, r01), _mm_madd_epi16(r23, r23));
    sq_all         = _mm_add_epi32(sq_all, _mm_shuffle_epi32(sq_all, _MM_SHUFFLE(1, 0, 3, 2)));
    sq_all         = _mm_add_epi32(sq_all, _mm_shuffle_epi32(sq_all, _MM_SHUFFLE(2, 3, 0, 1)));
    int s2         = _mm_cvtsi128_si32(sq_all);
    return (uint32_t)((s2 - (sum * sum >> 4)) >> 4);
}

static inline uint32_t od_var_4x4_u16_sse4_1(const uint16_t* x, uint32_t stride) {
    __m128i r01 = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i*)(x + 0 * stride)),
                                     _mm_loadl_epi64((const __m128i*)(x + 1 * stride)));
    __m128i r23 = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i*)(x + 2 * stride)),
                                     _mm_loadl_epi64((const __m128i*)(x + 3 * stride)));
    return hsum_var_4x4_sse4_1(r01, r23);
}

static inline uint32_t od_var_4x4_u10_sse4_1(const uint16_t* x, uint32_t stride) {
    __m128i r01 = _mm_srli_epi16(_mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i*)(x + 0 * stride)),
                                                    _mm_loadl_epi64((const __m128i*)(x + 1 * stride))),
                                 2);
    __m128i r23 = _mm_srli_epi16(_mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i*)(x + 2 * stride)),
                                                    _mm_loadl_epi64((const __m128i*)(x + 3 * stride))),
                                 2);
    return hsum_var_4x4_sse4_1(r01, r23);
}

static inline uint32_t od_var_4x4_u8_sse4_1(const uint8_t* x, uint32_t stride) {
    uint32_t r0 = *(const uint32_t*)(x + 0 * stride);
    uint32_t r1 = *(const uint32_t*)(x + 1 * stride);
    uint32_t r2 = *(const uint32_t*)(x + 2 * stride);
    uint32_t r3 = *(const uint32_t*)(x + 3 * stride);
    __m128i  r01 = _mm_cvtepu8_epi16(_mm_unpacklo_epi32(_mm_cvtsi32_si128((int)r0), _mm_cvtsi32_si128((int)r1)));
    __m128i  r23 = _mm_cvtepu8_epi16(_mm_unpacklo_epi32(_mm_cvtsi32_si128((int)r2), _mm_cvtsi32_si128((int)r3)));
    return hsum_var_4x4_sse4_1(r01, r23);
}

static inline uint64_t od_sum_sq_8x8_sse4_1(const int32_t* e_lp, uint32_t e_lp_stride) {
    __m128i accum = _mm_setzero_si128();
    for (int i = 0; i < 8; i++) {
        const int32_t* row   = e_lp + i * e_lp_stride;
        __m128i        lo    = _mm_loadu_si128((const __m128i*)&row[0]);
        __m128i        hi    = _mm_loadu_si128((const __m128i*)&row[4]);
        __m128i        sq_lo = _mm_mullo_epi32(lo, lo);
        __m128i        sq_hi = _mm_mullo_epi32(hi, hi);
        accum                = _mm_add_epi64(accum, _mm_cvtepi32_epi64(sq_lo));
        accum                = _mm_add_epi64(accum, _mm_cvtepi32_epi64(_mm_srli_si128(sq_lo, 8)));
        accum                = _mm_add_epi64(accum, _mm_cvtepi32_epi64(sq_hi));
        accum                = _mm_add_epi64(accum, _mm_cvtepi32_epi64(_mm_srli_si128(sq_hi, 8)));
    }
    DECLARE_ALIGNED(16, uint64_t, sum_val[2]);
    _mm_storeu_si128((__m128i*)sum_val, accum);
    return sum_val[0] + sum_val[1];
}

void svt_aom_od_compute_var_8x8_sse4_1(const uint16_t* x, uint32_t x_stride, uint32_t* varx) {
    int idx = 0;
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            varx[idx++] = od_var_4x4_u16_sse4_1(x + 2 * i * x_stride + 2 * j, x_stride);
        }
    }
}

void svt_aom_od_compute_var_8x8_u8_sse4_1(const uint8_t* x, uint32_t x_stride, uint32_t* varx) {
    int idx = 0;
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            varx[idx++] = od_var_4x4_u8_sse4_1(x + 2 * i * x_stride + 2 * j, x_stride);
        }
    }
}

void svt_aom_od_compute_var_8x8_u10_sse4_1(const uint16_t* x, uint32_t x_stride, uint32_t* varx) {
    int idx = 0;
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            varx[idx++] = od_var_4x4_u10_sse4_1(x + 2 * i * x_stride + 2 * j, x_stride);
        }
    }
}

void svt_aom_od_compute_var_y_and_dist_8x8_sse4_1(const uint16_t* y, uint32_t y_stride, const int32_t* e_lp,
                                                  uint32_t e_lp_stride, uint32_t* vary, uint64_t* sum_e_lp_sq) {
    svt_aom_od_compute_var_8x8_sse4_1(y, y_stride, vary);
    *sum_e_lp_sq = od_sum_sq_8x8_sse4_1(e_lp, e_lp_stride);
}

void svt_aom_od_compute_var_y_and_dist_8x8_u8_sse4_1(const uint8_t* y, uint32_t y_stride, const int32_t* e_lp,
                                                     uint32_t e_lp_stride, uint32_t* vary, uint64_t* sum_e_lp_sq) {
    svt_aom_od_compute_var_8x8_u8_sse4_1(y, y_stride, vary);
    *sum_e_lp_sq = od_sum_sq_8x8_sse4_1(e_lp, e_lp_stride);
}

void svt_aom_od_compute_var_y_and_dist_8x8_u10_sse4_1(const uint16_t* y, uint32_t y_stride, const int32_t* e_lp,
                                                      uint32_t e_lp_stride, uint32_t* vary, uint64_t* sum_e_lp_sq) {
    svt_aom_od_compute_var_8x8_u10_sse4_1(y, y_stride, vary);
    *sum_e_lp_sq = od_sum_sq_8x8_sse4_1(e_lp, e_lp_stride);
}

void svt_aom_od_compute_var_and_dist_8x8_sse4_1(const uint16_t* x, uint32_t x_stride, const uint16_t* y,
                                                uint32_t y_stride, const int32_t* e_lp, uint32_t e_lp_stride,
                                                uint32_t* varx, uint32_t* vary, uint64_t* sum_e_lp_sq) {
    int idx = 0;
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            varx[idx] = od_var_4x4_u16_sse4_1(x + 2 * i * x_stride + 2 * j, x_stride);
            vary[idx] = od_var_4x4_u16_sse4_1(y + 2 * i * y_stride + 2 * j, y_stride);
            idx++;
        }
    }
    *sum_e_lp_sq = od_sum_sq_8x8_sse4_1(e_lp, e_lp_stride);
}
