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

static inline __m128i filter_h_8_chunk_sse4_1(__m128i e, int16_t left_val, int16_t right_val) {
    __m128i prev  = _mm_insert_epi16(_mm_slli_si128(e, 2), left_val, 0);
    __m128i next  = _mm_insert_epi16(_mm_srli_si128(e, 2), right_val, 7);
    __m128i cur_5 = _mm_add_epi16(_mm_slli_epi16(e, 2), e);
    return _mm_add_epi16(_mm_add_epi16(cur_5, prev), next);
}

static inline __m128i filter_h_8_sse4_1(__m128i e) {
    return filter_h_8_chunk_sse4_1(e, (int16_t)_mm_extract_epi16(e, 1), (int16_t)_mm_extract_epi16(e, 6));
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
    if ((width & 7u) == 0) {
        for (uint32_t i = 0; i < height; i++) {
            const uint16_t* row_x   = x + i * x_stride;
            const uint16_t* row_y   = y + i * y_stride;
            int32_t*        row_tmp = tmp + i * tmp_stride;
            for (uint32_t j = 0; j < width; j += 8) {
                __m128i e = _mm_sub_epi16(_mm_loadu_si128((const __m128i*)&row_x[j]),
                                          _mm_loadu_si128((const __m128i*)&row_y[j]));
                int16_t lv = j == 0 ? (int16_t)((int32_t)row_x[1] - (int32_t)row_y[1])
                                    : (int16_t)((int32_t)row_x[j - 1] - (int32_t)row_y[j - 1]);
                int16_t rv = (j + 8 == width) ? (int16_t)((int32_t)row_x[width - 2] - (int32_t)row_y[width - 2])
                                              : (int16_t)((int32_t)row_x[j + 8] - (int32_t)row_y[j + 8]);
                store_i16x8_as_i32_sse4_1(&row_tmp[j], filter_h_8_chunk_sse4_1(e, lv, rv));
            }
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
    if ((width & 7u) == 0) {
        for (uint32_t i = 0; i < height; i++) {
            const uint8_t* row_x   = x + i * x_stride;
            const uint8_t* row_y   = y + i * y_stride;
            int32_t*       row_tmp = tmp + i * tmp_stride;
            for (uint32_t j = 0; j < width; j += 8) {
                __m128i e = _mm_sub_epi16(_mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i*)&row_x[j])),
                                          _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i*)&row_y[j])));
                int16_t lv = j == 0 ? (int16_t)((int32_t)row_x[1] - (int32_t)row_y[1])
                                    : (int16_t)((int32_t)row_x[j - 1] - (int32_t)row_y[j - 1]);
                int16_t rv = (j + 8 == width) ? (int16_t)((int32_t)row_x[width - 2] - (int32_t)row_y[width - 2])
                                              : (int16_t)((int32_t)row_x[j + 8] - (int32_t)row_y[j + 8]);
                store_i16x8_as_i32_sse4_1(&row_tmp[j], filter_h_8_chunk_sse4_1(e, lv, rv));
            }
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
    if ((width & 7u) == 0) {
        for (uint32_t i = 0; i < height; i++) {
            const uint16_t* row_x   = x + i * x_stride;
            const uint16_t* row_y   = y + i * y_stride;
            int32_t*        row_tmp = tmp + i * tmp_stride;
            for (uint32_t j = 0; j < width; j += 8) {
                __m128i e = _mm_sub_epi16(_mm_srli_epi16(_mm_loadu_si128((const __m128i*)&row_x[j]), 2),
                                          _mm_srli_epi16(_mm_loadu_si128((const __m128i*)&row_y[j]), 2));
                int16_t lv = j == 0 ? (int16_t)((int32_t)(row_x[1] >> 2) - (int32_t)(row_y[1] >> 2))
                                    : (int16_t)((int32_t)(row_x[j - 1] >> 2) - (int32_t)(row_y[j - 1] >> 2));
                int16_t rv = (j + 8 == width)
                    ? (int16_t)((int32_t)(row_x[width - 2] >> 2) - (int32_t)(row_y[width - 2] >> 2))
                    : (int16_t)((int32_t)(row_x[j + 8] >> 2) - (int32_t)(row_y[j + 8] >> 2));
                store_i16x8_as_i32_sse4_1(&row_tmp[j], filter_h_8_chunk_sse4_1(e, lv, rv));
            }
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

static inline void od_filter_v_edge_row_sse4_1(const int32_t* row_curr, const int32_t* row_other, int32_t* row_lp,
                                                 uint32_t width) {
    uint32_t j = 0;
    for (; j + 8 <= width; j += 8) {
        __m128i t0a = _mm_loadu_si128((const __m128i*)&row_curr[j]);
        __m128i t1a = _mm_loadu_si128((const __m128i*)&row_other[j]);
        __m128i t0b = _mm_loadu_si128((const __m128i*)&row_curr[j + 4]);
        __m128i t1b = _mm_loadu_si128((const __m128i*)&row_other[j + 4]);
        _mm_storeu_si128((__m128i*)&row_lp[j],
                         _mm_add_epi32(_mm_add_epi32(_mm_slli_epi32(t0a, 2), t0a), _mm_slli_epi32(t1a, 1)));
        _mm_storeu_si128((__m128i*)&row_lp[j + 4],
                         _mm_add_epi32(_mm_add_epi32(_mm_slli_epi32(t0b, 2), t0b), _mm_slli_epi32(t1b, 1)));
    }
    for (; j + 4 <= width; j += 4) {
        __m128i t0 = _mm_loadu_si128((const __m128i*)&row_curr[j]);
        __m128i t1 = _mm_loadu_si128((const __m128i*)&row_other[j]);
        _mm_storeu_si128((__m128i*)&row_lp[j],
                         _mm_add_epi32(_mm_add_epi32(_mm_slli_epi32(t0, 2), t0), _mm_slli_epi32(t1, 1)));
    }
    for (; j < width; j++) {
        row_lp[j] = OD_DIST_LP_MID * row_curr[j] + 2 * row_other[j];
    }
}

void svt_aom_od_filter_v_sse4_1(const int32_t* tmp, uint32_t tmp_stride, int32_t* e_lp, uint32_t e_lp_stride,
                                uint32_t width, uint32_t height) {
    if (width == 0 || height < 2) {
        return;
    }
    od_filter_v_edge_row_sse4_1(tmp, tmp + tmp_stride, e_lp, width);
    const int32_t* row_prev = tmp;
    const int32_t* row_curr = tmp + tmp_stride;
    const int32_t* row_next = row_curr + tmp_stride;
    int32_t*       row_lp   = e_lp + e_lp_stride;
    for (uint32_t i = 1; i < height - 1; i++) {
        uint32_t j = 0;
        for (; j + 8 <= width; j += 8) {
            __m128i pa = _mm_loadu_si128((const __m128i*)&row_prev[j]);
            __m128i ca = _mm_loadu_si128((const __m128i*)&row_curr[j]);
            __m128i na = _mm_loadu_si128((const __m128i*)&row_next[j]);
            __m128i pb = _mm_loadu_si128((const __m128i*)&row_prev[j + 4]);
            __m128i cb = _mm_loadu_si128((const __m128i*)&row_curr[j + 4]);
            __m128i nb = _mm_loadu_si128((const __m128i*)&row_next[j + 4]);
            _mm_storeu_si128((__m128i*)&row_lp[j],
                             _mm_add_epi32(_mm_add_epi32(_mm_add_epi32(_mm_slli_epi32(ca, 2), ca), pa), na));
            _mm_storeu_si128((__m128i*)&row_lp[j + 4],
                             _mm_add_epi32(_mm_add_epi32(_mm_add_epi32(_mm_slli_epi32(cb, 2), cb), pb), nb));
        }
        for (; j + 4 <= width; j += 4) {
            __m128i prev = _mm_loadu_si128((const __m128i*)&row_prev[j]);
            __m128i curr = _mm_loadu_si128((const __m128i*)&row_curr[j]);
            __m128i next = _mm_loadu_si128((const __m128i*)&row_next[j]);
            _mm_storeu_si128((__m128i*)&row_lp[j],
                             _mm_add_epi32(_mm_add_epi32(_mm_add_epi32(_mm_slli_epi32(curr, 2), curr), prev), next));
        }
        for (; j < width; j++) {
            row_lp[j] = OD_DIST_LP_MID * row_curr[j] + row_prev[j] + row_next[j];
        }
        row_prev = row_curr;
        row_curr = row_next;
        row_next += tmp_stride;
        row_lp += e_lp_stride;
    }
    od_filter_v_edge_row_sse4_1(row_curr, row_prev, row_lp, width);
}

static inline void od_store_var_row_sse4_1(__m128i s_prev, __m128i q_prev, __m128i s_curr, __m128i q_curr,
                                           uint32_t* dst) {
    __m128i sv  = _mm_add_epi32(s_prev, s_curr);
    __m128i qv  = _mm_add_epi32(q_prev, q_curr);
    sv          = _mm_add_epi32(sv, _mm_srli_si128(sv, 4));
    qv          = _mm_add_epi32(qv, _mm_srli_si128(qv, 4));
    __m128i sq  = _mm_srli_epi32(_mm_mullo_epi32(sv, sv), 4);
    __m128i var = _mm_srli_epi32(_mm_sub_epi32(qv, sq), 4);
    _mm_storel_epi64((__m128i*)dst, var);
    dst[2] = (uint32_t)_mm_extract_epi32(var, 2);
}

static inline uint64_t od_sum_sq_8x8_sse4_1(const int32_t* e_lp, uint32_t e_lp_stride) {
    __m128i accum = _mm_setzero_si128();
    for (int i = 0; i < 8; i++) {
        const int32_t* row  = e_lp + i * e_lp_stride;
        __m128i        lo   = _mm_loadu_si128((const __m128i*)&row[0]);
        __m128i        hi   = _mm_loadu_si128((const __m128i*)&row[4]);
        __m128i        lo_o = _mm_srli_epi64(lo, 32);
        __m128i        hi_o = _mm_srli_epi64(hi, 32);
        accum               = _mm_add_epi64(accum, _mm_mul_epi32(lo, lo));
        accum               = _mm_add_epi64(accum, _mm_mul_epi32(lo_o, lo_o));
        accum               = _mm_add_epi64(accum, _mm_mul_epi32(hi, hi));
        accum               = _mm_add_epi64(accum, _mm_mul_epi32(hi_o, hi_o));
    }
    DECLARE_ALIGNED(16, uint64_t, sum_val[2]);
    _mm_storeu_si128((__m128i*)sum_val, accum);
    return sum_val[0] + sum_val[1];
}

void svt_aom_od_compute_var_8x8_sse4_1(const uint16_t* x, uint32_t x_stride, uint32_t* varx) {
    const __m128i ones = _mm_set1_epi16(1);
    __m128i       a    = _mm_loadu_si128((const __m128i*)x);
    __m128i       b    = _mm_loadu_si128((const __m128i*)(x + x_stride));
    __m128i       sp   = _mm_add_epi32(_mm_madd_epi16(a, ones), _mm_madd_epi16(b, ones));
    __m128i       qp   = _mm_add_epi32(_mm_madd_epi16(a, a), _mm_madd_epi16(b, b));
    for (int i = 0; i < 3; i++) {
        x += 2 * x_stride;
        a          = _mm_loadu_si128((const __m128i*)x);
        b          = _mm_loadu_si128((const __m128i*)(x + x_stride));
        __m128i sc = _mm_add_epi32(_mm_madd_epi16(a, ones), _mm_madd_epi16(b, ones));
        __m128i qc = _mm_add_epi32(_mm_madd_epi16(a, a), _mm_madd_epi16(b, b));
        od_store_var_row_sse4_1(sp, qp, sc, qc, varx + 3 * i);
        sp = sc;
        qp = qc;
    }
}

void svt_aom_od_compute_var_8x8_u8_sse4_1(const uint8_t* x, uint32_t x_stride, uint32_t* varx) {
    const __m128i ones = _mm_set1_epi16(1);
    __m128i       a    = _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i*)x));
    __m128i       b    = _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i*)(x + x_stride)));
    __m128i       sp   = _mm_add_epi32(_mm_madd_epi16(a, ones), _mm_madd_epi16(b, ones));
    __m128i       qp   = _mm_add_epi32(_mm_madd_epi16(a, a), _mm_madd_epi16(b, b));
    for (int i = 0; i < 3; i++) {
        x += 2 * x_stride;
        a          = _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i*)x));
        b          = _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i*)(x + x_stride)));
        __m128i sc = _mm_add_epi32(_mm_madd_epi16(a, ones), _mm_madd_epi16(b, ones));
        __m128i qc = _mm_add_epi32(_mm_madd_epi16(a, a), _mm_madd_epi16(b, b));
        od_store_var_row_sse4_1(sp, qp, sc, qc, varx + 3 * i);
        sp = sc;
        qp = qc;
    }
}

void svt_aom_od_compute_var_8x8_u10_sse4_1(const uint16_t* x, uint32_t x_stride, uint32_t* varx) {
    const __m128i ones = _mm_set1_epi16(1);
    __m128i       a    = _mm_srli_epi16(_mm_loadu_si128((const __m128i*)x), 2);
    __m128i       b    = _mm_srli_epi16(_mm_loadu_si128((const __m128i*)(x + x_stride)), 2);
    __m128i       sp   = _mm_add_epi32(_mm_madd_epi16(a, ones), _mm_madd_epi16(b, ones));
    __m128i       qp   = _mm_add_epi32(_mm_madd_epi16(a, a), _mm_madd_epi16(b, b));
    for (int i = 0; i < 3; i++) {
        x += 2 * x_stride;
        a          = _mm_srli_epi16(_mm_loadu_si128((const __m128i*)x), 2);
        b          = _mm_srli_epi16(_mm_loadu_si128((const __m128i*)(x + x_stride)), 2);
        __m128i sc = _mm_add_epi32(_mm_madd_epi16(a, ones), _mm_madd_epi16(b, ones));
        __m128i qc = _mm_add_epi32(_mm_madd_epi16(a, a), _mm_madd_epi16(b, b));
        od_store_var_row_sse4_1(sp, qp, sc, qc, varx + 3 * i);
        sp = sc;
        qp = qc;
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
    svt_aom_od_compute_var_8x8_sse4_1(x, x_stride, varx);
    svt_aom_od_compute_var_8x8_sse4_1(y, y_stride, vary);
    *sum_e_lp_sq = od_sum_sq_8x8_sse4_1(e_lp, e_lp_stride);
}
