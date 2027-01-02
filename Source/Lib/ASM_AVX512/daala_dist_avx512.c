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

#include "definitions.h"

#if EN_AVX512_SUPPORT

#include <immintrin.h>
#include "daala_dist.h"
#include "common_dsp_rtcd.h"

#define OD_DIST_LP_MID (5)

static inline __m128i filter_h_8_avx512(__m128i e) {
    __m128i prev  = _mm_insert_epi16(_mm_slli_si128(e, 2), _mm_extract_epi16(e, 1), 0);
    __m128i next  = _mm_insert_epi16(_mm_srli_si128(e, 2), _mm_extract_epi16(e, 6), 7);
    __m128i cur_5 = _mm_add_epi16(_mm_slli_epi16(e, 2), e);
    return _mm_add_epi16(_mm_add_epi16(cur_5, prev), next);
}

static inline __m256i filter_h_16_chunk_avx512(__m256i e, int16_t left_val, int16_t right_val) {
    __m128i e_lo    = _mm256_castsi256_si128(e);
    __m128i e_hi    = _mm256_extracti128_si256(e, 1);
    __m128i prev_lo = _mm_insert_epi16(_mm_slli_si128(e_lo, 2), left_val, 0);
    __m128i prev_hi = _mm_alignr_epi8(e_hi, e_lo, 14);
    __m128i next_lo = _mm_alignr_epi8(e_hi, e_lo, 2);
    __m128i next_hi = _mm_insert_epi16(_mm_srli_si128(e_hi, 2), right_val, 7);
    __m256i prev    = _mm256_set_m128i(prev_hi, prev_lo);
    __m256i next    = _mm256_set_m128i(next_hi, next_lo);
    __m256i cur_5   = _mm256_add_epi16(_mm256_slli_epi16(e, 2), e);
    return _mm256_add_epi16(_mm256_add_epi16(cur_5, prev), next);
}

static inline __m512i filter_h_32_chunk_avx512(__m512i e, int16_t left_val, int16_t right_val, __m512i idx_prev,
                                               __m512i idx_next) {
    __m512i prev  = _mm512_mask_set1_epi16(_mm512_permutexvar_epi16(idx_prev, e), 1u, left_val);
    __m512i next  = _mm512_mask_set1_epi16(_mm512_permutexvar_epi16(idx_next, e), 0x80000000u, right_val);
    __m512i cur_5 = _mm512_add_epi16(_mm512_slli_epi16(e, 2), e);
    return _mm512_add_epi16(_mm512_add_epi16(cur_5, prev), next);
}

static inline void store_i16x8_as_i32_avx512(int32_t* dst, __m128i f16) {
    _mm256_storeu_si256((__m256i*)(void*)dst, _mm256_cvtepi16_epi32(f16));
}

static inline void store_i16x16_as_i32_avx512(int32_t* dst, __m256i f16) {
    _mm512_storeu_si512((void*)dst, _mm512_cvtepi16_epi32(f16));
}

static inline void store_i16x32_as_i32_avx512(int32_t* dst, __m512i f16) {
    _mm512_storeu_si512((void*)dst, _mm512_cvtepi16_epi32(_mm512_castsi512_si256(f16)));
    _mm512_storeu_si512((void*)(dst + 16), _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(f16, 1)));
}

static inline __m512i daala_idx_prev_32(void) {
    return _mm512_set_epi16(30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16, 15,
                            14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 0);
}

static inline __m512i daala_idx_next_32(void) {
    return _mm512_set_epi16(31, 31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17,
                            16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1);
}

void svt_aom_od_compute_diff_and_filter_h_avx512(const uint16_t* x, uint32_t x_stride, const uint16_t* y,
                                                 uint32_t y_stride, int32_t* tmp, uint32_t tmp_stride, uint32_t width,
                                                 uint32_t height) {
    if (width < 2) {
        return;
    }
    if (width == 8) {
        for (uint32_t i = 0; i < height; i++) {
            __m128i vx = _mm_loadu_si128((const __m128i*)(const void*)(x + i * x_stride));
            __m128i vy = _mm_loadu_si128((const __m128i*)(const void*)(y + i * y_stride));
            store_i16x8_as_i32_avx512(tmp + i * tmp_stride, filter_h_8_avx512(_mm_sub_epi16(vx, vy)));
        }
        return;
    }
    if (width == 16) {
        for (uint32_t i = 0; i < height; i++) {
            const uint16_t* row_x = x + i * x_stride;
            const uint16_t* row_y = y + i * y_stride;
            __m256i         e     = _mm256_sub_epi16(_mm256_loadu_si256((const __m256i*)(const void*)row_x),
                                                     _mm256_loadu_si256((const __m256i*)(const void*)row_y));
            int16_t         lv    = (int16_t)((int32_t)row_x[1] - (int32_t)row_y[1]);
            int16_t         rv    = (int16_t)((int32_t)row_x[14] - (int32_t)row_y[14]);
            store_i16x16_as_i32_avx512(tmp + i * tmp_stride, filter_h_16_chunk_avx512(e, lv, rv));
        }
        return;
    }
    if ((width & 31u) == 0) {
        const __m512i idx_prev = daala_idx_prev_32();
        const __m512i idx_next = daala_idx_next_32();
        for (uint32_t i = 0; i < height; i++) {
            const uint16_t* row_x   = x + i * x_stride;
            const uint16_t* row_y   = y + i * y_stride;
            int32_t*        row_tmp = tmp + i * tmp_stride;
            for (uint32_t j = 0; j < width; j += 32) {
                __m512i e = _mm512_sub_epi16(_mm512_loadu_si512((const void*)&row_x[j]),
                                             _mm512_loadu_si512((const void*)&row_y[j]));
                int16_t lv = j == 0 ? (int16_t)((int32_t)row_x[1] - (int32_t)row_y[1])
                                    : (int16_t)((int32_t)row_x[j - 1] - (int32_t)row_y[j - 1]);
                int16_t rv = (j + 32 == width) ? (int16_t)((int32_t)row_x[width - 2] - (int32_t)row_y[width - 2])
                                               : (int16_t)((int32_t)row_x[j + 32] - (int32_t)row_y[j + 32]);
                store_i16x32_as_i32_avx512(&row_tmp[j], filter_h_32_chunk_avx512(e, lv, rv, idx_prev, idx_next));
            }
        }
        return;
    }
    for (uint32_t i = 0; i < height; i++) {
        const uint16_t* row_x   = x + i * x_stride;
        const uint16_t* row_y   = y + i * y_stride;
        int32_t*        row_tmp = tmp + i * tmp_stride;
        uint32_t        j       = 1;
        for (; j + 32 <= width - 1; j += 32) {
            __m512i ep = _mm512_sub_epi16(_mm512_loadu_si512((const void*)&row_x[j - 1]),
                                          _mm512_loadu_si512((const void*)&row_y[j - 1]));
            __m512i ec = _mm512_sub_epi16(_mm512_loadu_si512((const void*)&row_x[j]),
                                          _mm512_loadu_si512((const void*)&row_y[j]));
            __m512i en = _mm512_sub_epi16(_mm512_loadu_si512((const void*)&row_x[j + 1]),
                                          _mm512_loadu_si512((const void*)&row_y[j + 1]));
            __m512i c5 = _mm512_add_epi16(_mm512_slli_epi16(ec, 2), ec);
            store_i16x32_as_i32_avx512(&row_tmp[j], _mm512_add_epi16(_mm512_add_epi16(c5, ep), en));
        }
        for (; j + 16 <= width - 1; j += 16) {
            __m256i ep = _mm256_sub_epi16(_mm256_loadu_si256((const __m256i*)(const void*)&row_x[j - 1]),
                                          _mm256_loadu_si256((const __m256i*)(const void*)&row_y[j - 1]));
            __m256i ec = _mm256_sub_epi16(_mm256_loadu_si256((const __m256i*)(const void*)&row_x[j]),
                                          _mm256_loadu_si256((const __m256i*)(const void*)&row_y[j]));
            __m256i en = _mm256_sub_epi16(_mm256_loadu_si256((const __m256i*)(const void*)&row_x[j + 1]),
                                          _mm256_loadu_si256((const __m256i*)(const void*)&row_y[j + 1]));
            __m256i c5 = _mm256_add_epi16(_mm256_slli_epi16(ec, 2), ec);
            store_i16x16_as_i32_avx512(&row_tmp[j], _mm256_add_epi16(_mm256_add_epi16(c5, ep), en));
        }
        for (; j + 8 <= width - 1; j += 8) {
            __m128i ep = _mm_sub_epi16(_mm_loadu_si128((const __m128i*)(const void*)&row_x[j - 1]),
                                       _mm_loadu_si128((const __m128i*)(const void*)&row_y[j - 1]));
            __m128i ec = _mm_sub_epi16(_mm_loadu_si128((const __m128i*)(const void*)&row_x[j]),
                                       _mm_loadu_si128((const __m128i*)(const void*)&row_y[j]));
            __m128i en = _mm_sub_epi16(_mm_loadu_si128((const __m128i*)(const void*)&row_x[j + 1]),
                                       _mm_loadu_si128((const __m128i*)(const void*)&row_y[j + 1]));
            __m128i c5 = _mm_add_epi16(_mm_slli_epi16(ec, 2), ec);
            store_i16x8_as_i32_avx512(&row_tmp[j], _mm_add_epi16(_mm_add_epi16(c5, ep), en));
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

void svt_aom_od_compute_diff_and_filter_h_u8_avx512(const uint8_t* x, uint32_t x_stride, const uint8_t* y,
                                                    uint32_t y_stride, int32_t* tmp, uint32_t tmp_stride,
                                                    uint32_t width, uint32_t height) {
    if (width < 2) {
        return;
    }
    if (width == 8) {
        for (uint32_t i = 0; i < height; i++) {
            __m128i vx = _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i*)(const void*)(x + i * x_stride)));
            __m128i vy = _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i*)(const void*)(y + i * y_stride)));
            store_i16x8_as_i32_avx512(tmp + i * tmp_stride, filter_h_8_avx512(_mm_sub_epi16(vx, vy)));
        }
        return;
    }
    if (width == 16) {
        for (uint32_t i = 0; i < height; i++) {
            const uint8_t* row_x = x + i * x_stride;
            const uint8_t* row_y = y + i * y_stride;
            __m256i        e     = _mm256_sub_epi16(
                _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(const void*)row_x)),
                _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(const void*)row_y)));
            int16_t lv = (int16_t)((int32_t)row_x[1] - (int32_t)row_y[1]);
            int16_t rv = (int16_t)((int32_t)row_x[14] - (int32_t)row_y[14]);
            store_i16x16_as_i32_avx512(tmp + i * tmp_stride, filter_h_16_chunk_avx512(e, lv, rv));
        }
        return;
    }
    if ((width & 31u) == 0) {
        const __m512i idx_prev = daala_idx_prev_32();
        const __m512i idx_next = daala_idx_next_32();
        for (uint32_t i = 0; i < height; i++) {
            const uint8_t* row_x   = x + i * x_stride;
            const uint8_t* row_y   = y + i * y_stride;
            int32_t*       row_tmp = tmp + i * tmp_stride;
            for (uint32_t j = 0; j < width; j += 32) {
                __m512i e = _mm512_sub_epi16(
                    _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(const void*)&row_x[j])),
                    _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(const void*)&row_y[j])));
                int16_t lv = j == 0 ? (int16_t)((int32_t)row_x[1] - (int32_t)row_y[1])
                                    : (int16_t)((int32_t)row_x[j - 1] - (int32_t)row_y[j - 1]);
                int16_t rv = (j + 32 == width) ? (int16_t)((int32_t)row_x[width - 2] - (int32_t)row_y[width - 2])
                                               : (int16_t)((int32_t)row_x[j + 32] - (int32_t)row_y[j + 32]);
                store_i16x32_as_i32_avx512(&row_tmp[j], filter_h_32_chunk_avx512(e, lv, rv, idx_prev, idx_next));
            }
        }
        return;
    }
    for (uint32_t i = 0; i < height; i++) {
        const uint8_t* row_x   = x + i * x_stride;
        const uint8_t* row_y   = y + i * y_stride;
        int32_t*       row_tmp = tmp + i * tmp_stride;
        uint32_t       j       = 1;
        for (; j + 32 <= width - 1; j += 32) {
            __m512i ep = _mm512_sub_epi16(
                _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(const void*)&row_x[j - 1])),
                _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(const void*)&row_y[j - 1])));
            __m512i ec = _mm512_sub_epi16(
                _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(const void*)&row_x[j])),
                _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(const void*)&row_y[j])));
            __m512i en = _mm512_sub_epi16(
                _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(const void*)&row_x[j + 1])),
                _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(const void*)&row_y[j + 1])));
            __m512i c5 = _mm512_add_epi16(_mm512_slli_epi16(ec, 2), ec);
            store_i16x32_as_i32_avx512(&row_tmp[j], _mm512_add_epi16(_mm512_add_epi16(c5, ep), en));
        }
        for (; j + 16 <= width - 1; j += 16) {
            __m256i ep = _mm256_sub_epi16(
                _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(const void*)&row_x[j - 1])),
                _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(const void*)&row_y[j - 1])));
            __m256i ec = _mm256_sub_epi16(
                _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(const void*)&row_x[j])),
                _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(const void*)&row_y[j])));
            __m256i en = _mm256_sub_epi16(
                _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(const void*)&row_x[j + 1])),
                _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(const void*)&row_y[j + 1])));
            __m256i c5 = _mm256_add_epi16(_mm256_slli_epi16(ec, 2), ec);
            store_i16x16_as_i32_avx512(&row_tmp[j], _mm256_add_epi16(_mm256_add_epi16(c5, ep), en));
        }
        for (; j + 8 <= width - 1; j += 8) {
            __m128i ep = _mm_sub_epi16(_mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i*)(const void*)&row_x[j - 1])),
                                       _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i*)(const void*)&row_y[j - 1])));
            __m128i ec = _mm_sub_epi16(_mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i*)(const void*)&row_x[j])),
                                       _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i*)(const void*)&row_y[j])));
            __m128i en = _mm_sub_epi16(_mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i*)(const void*)&row_x[j + 1])),
                                       _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i*)(const void*)&row_y[j + 1])));
            __m128i c5 = _mm_add_epi16(_mm_slli_epi16(ec, 2), ec);
            store_i16x8_as_i32_avx512(&row_tmp[j], _mm_add_epi16(_mm_add_epi16(c5, ep), en));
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

void svt_aom_od_compute_diff_and_filter_h_u10_avx512(const uint16_t* x, uint32_t x_stride, const uint16_t* y,
                                                     uint32_t y_stride, int32_t* tmp, uint32_t tmp_stride,
                                                     uint32_t width, uint32_t height) {
    if (width < 2) {
        return;
    }
    if (width == 8) {
        for (uint32_t i = 0; i < height; i++) {
            __m128i vx = _mm_srli_epi16(_mm_loadu_si128((const __m128i*)(const void*)(x + i * x_stride)), 2);
            __m128i vy = _mm_srli_epi16(_mm_loadu_si128((const __m128i*)(const void*)(y + i * y_stride)), 2);
            store_i16x8_as_i32_avx512(tmp + i * tmp_stride, filter_h_8_avx512(_mm_sub_epi16(vx, vy)));
        }
        return;
    }
    if (width == 16) {
        for (uint32_t i = 0; i < height; i++) {
            const uint16_t* row_x = x + i * x_stride;
            const uint16_t* row_y = y + i * y_stride;
            __m256i         e     = _mm256_sub_epi16(
                _mm256_srli_epi16(_mm256_loadu_si256((const __m256i*)(const void*)row_x), 2),
                _mm256_srli_epi16(_mm256_loadu_si256((const __m256i*)(const void*)row_y), 2));
            int16_t lv = (int16_t)((int32_t)(row_x[1] >> 2) - (int32_t)(row_y[1] >> 2));
            int16_t rv = (int16_t)((int32_t)(row_x[14] >> 2) - (int32_t)(row_y[14] >> 2));
            store_i16x16_as_i32_avx512(tmp + i * tmp_stride, filter_h_16_chunk_avx512(e, lv, rv));
        }
        return;
    }
    if ((width & 31u) == 0) {
        const __m512i idx_prev = daala_idx_prev_32();
        const __m512i idx_next = daala_idx_next_32();
        for (uint32_t i = 0; i < height; i++) {
            const uint16_t* row_x   = x + i * x_stride;
            const uint16_t* row_y   = y + i * y_stride;
            int32_t*        row_tmp = tmp + i * tmp_stride;
            for (uint32_t j = 0; j < width; j += 32) {
                __m512i e = _mm512_sub_epi16(_mm512_srli_epi16(_mm512_loadu_si512((const void*)&row_x[j]), 2),
                                             _mm512_srli_epi16(_mm512_loadu_si512((const void*)&row_y[j]), 2));
                int16_t lv = j == 0 ? (int16_t)((int32_t)(row_x[1] >> 2) - (int32_t)(row_y[1] >> 2))
                                    : (int16_t)((int32_t)(row_x[j - 1] >> 2) - (int32_t)(row_y[j - 1] >> 2));
                int16_t rv = (j + 32 == width)
                    ? (int16_t)((int32_t)(row_x[width - 2] >> 2) - (int32_t)(row_y[width - 2] >> 2))
                    : (int16_t)((int32_t)(row_x[j + 32] >> 2) - (int32_t)(row_y[j + 32] >> 2));
                store_i16x32_as_i32_avx512(&row_tmp[j], filter_h_32_chunk_avx512(e, lv, rv, idx_prev, idx_next));
            }
        }
        return;
    }
    for (uint32_t i = 0; i < height; i++) {
        const uint16_t* row_x   = x + i * x_stride;
        const uint16_t* row_y   = y + i * y_stride;
        int32_t*        row_tmp = tmp + i * tmp_stride;
        uint32_t        j       = 1;
        for (; j + 32 <= width - 1; j += 32) {
            __m512i ep = _mm512_sub_epi16(_mm512_srli_epi16(_mm512_loadu_si512((const void*)&row_x[j - 1]), 2),
                                          _mm512_srli_epi16(_mm512_loadu_si512((const void*)&row_y[j - 1]), 2));
            __m512i ec = _mm512_sub_epi16(_mm512_srli_epi16(_mm512_loadu_si512((const void*)&row_x[j]), 2),
                                          _mm512_srli_epi16(_mm512_loadu_si512((const void*)&row_y[j]), 2));
            __m512i en = _mm512_sub_epi16(_mm512_srli_epi16(_mm512_loadu_si512((const void*)&row_x[j + 1]), 2),
                                          _mm512_srli_epi16(_mm512_loadu_si512((const void*)&row_y[j + 1]), 2));
            __m512i c5 = _mm512_add_epi16(_mm512_slli_epi16(ec, 2), ec);
            store_i16x32_as_i32_avx512(&row_tmp[j], _mm512_add_epi16(_mm512_add_epi16(c5, ep), en));
        }
        for (; j + 16 <= width - 1; j += 16) {
            __m256i ep = _mm256_sub_epi16(
                _mm256_srli_epi16(_mm256_loadu_si256((const __m256i*)(const void*)&row_x[j - 1]), 2),
                _mm256_srli_epi16(_mm256_loadu_si256((const __m256i*)(const void*)&row_y[j - 1]), 2));
            __m256i ec = _mm256_sub_epi16(
                _mm256_srli_epi16(_mm256_loadu_si256((const __m256i*)(const void*)&row_x[j]), 2),
                _mm256_srli_epi16(_mm256_loadu_si256((const __m256i*)(const void*)&row_y[j]), 2));
            __m256i en = _mm256_sub_epi16(
                _mm256_srli_epi16(_mm256_loadu_si256((const __m256i*)(const void*)&row_x[j + 1]), 2),
                _mm256_srli_epi16(_mm256_loadu_si256((const __m256i*)(const void*)&row_y[j + 1]), 2));
            __m256i c5 = _mm256_add_epi16(_mm256_slli_epi16(ec, 2), ec);
            store_i16x16_as_i32_avx512(&row_tmp[j], _mm256_add_epi16(_mm256_add_epi16(c5, ep), en));
        }
        for (; j + 8 <= width - 1; j += 8) {
            __m128i ep = _mm_sub_epi16(_mm_srli_epi16(_mm_loadu_si128((const __m128i*)(const void*)&row_x[j - 1]), 2),
                                       _mm_srli_epi16(_mm_loadu_si128((const __m128i*)(const void*)&row_y[j - 1]), 2));
            __m128i ec = _mm_sub_epi16(_mm_srli_epi16(_mm_loadu_si128((const __m128i*)(const void*)&row_x[j]), 2),
                                       _mm_srli_epi16(_mm_loadu_si128((const __m128i*)(const void*)&row_y[j]), 2));
            __m128i en = _mm_sub_epi16(_mm_srli_epi16(_mm_loadu_si128((const __m128i*)(const void*)&row_x[j + 1]), 2),
                                       _mm_srli_epi16(_mm_loadu_si128((const __m128i*)(const void*)&row_y[j + 1]), 2));
            __m128i c5 = _mm_add_epi16(_mm_slli_epi16(ec, 2), ec);
            store_i16x8_as_i32_avx512(&row_tmp[j], _mm_add_epi16(_mm_add_epi16(c5, ep), en));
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

static inline void od_filter_v_edge_row_avx512(const int32_t* row_curr, const int32_t* row_other, int32_t* row_lp,
                                                 uint32_t width) {
    uint32_t j = 0;
    for (; j + 32 <= width; j += 32) {
        __m512i t0a = _mm512_loadu_si512((const void*)&row_curr[j]);
        __m512i t1a = _mm512_loadu_si512((const void*)&row_other[j]);
        __m512i t0b = _mm512_loadu_si512((const void*)&row_curr[j + 16]);
        __m512i t1b = _mm512_loadu_si512((const void*)&row_other[j + 16]);
        _mm512_storeu_si512(
            (void*)&row_lp[j],
            _mm512_add_epi32(_mm512_add_epi32(_mm512_slli_epi32(t0a, 2), t0a), _mm512_slli_epi32(t1a, 1)));
        _mm512_storeu_si512(
            (void*)&row_lp[j + 16],
            _mm512_add_epi32(_mm512_add_epi32(_mm512_slli_epi32(t0b, 2), t0b), _mm512_slli_epi32(t1b, 1)));
    }
    for (; j + 16 <= width; j += 16) {
        __m512i t0 = _mm512_loadu_si512((const void*)&row_curr[j]);
        __m512i t1 = _mm512_loadu_si512((const void*)&row_other[j]);
        _mm512_storeu_si512(
            (void*)&row_lp[j],
            _mm512_add_epi32(_mm512_add_epi32(_mm512_slli_epi32(t0, 2), t0), _mm512_slli_epi32(t1, 1)));
    }
    for (; j + 8 <= width; j += 8) {
        __m256i t0 = _mm256_loadu_si256((const __m256i*)(const void*)&row_curr[j]);
        __m256i t1 = _mm256_loadu_si256((const __m256i*)(const void*)&row_other[j]);
        _mm256_storeu_si256(
            (__m256i*)(void*)&row_lp[j],
            _mm256_add_epi32(_mm256_add_epi32(_mm256_slli_epi32(t0, 2), t0), _mm256_slli_epi32(t1, 1)));
    }
    for (; j < width; j++) {
        row_lp[j] = OD_DIST_LP_MID * row_curr[j] + 2 * row_other[j];
    }
}

void svt_aom_od_filter_v_avx512(const int32_t* tmp, uint32_t tmp_stride, int32_t* e_lp, uint32_t e_lp_stride,
                                uint32_t width, uint32_t height) {
    if (width == 0 || height < 2) {
        return;
    }
    od_filter_v_edge_row_avx512(tmp, tmp + tmp_stride, e_lp, width);
    const int32_t* row_prev = tmp;
    const int32_t* row_curr = tmp + tmp_stride;
    const int32_t* row_next = row_curr + tmp_stride;
    int32_t*       row_lp   = e_lp + e_lp_stride;
    for (uint32_t i = 1; i < height - 1; i++) {
        uint32_t j = 0;
        for (; j + 32 <= width; j += 32) {
            __m512i pa = _mm512_loadu_si512((const void*)&row_prev[j]);
            __m512i ca = _mm512_loadu_si512((const void*)&row_curr[j]);
            __m512i na = _mm512_loadu_si512((const void*)&row_next[j]);
            __m512i pb = _mm512_loadu_si512((const void*)&row_prev[j + 16]);
            __m512i cb = _mm512_loadu_si512((const void*)&row_curr[j + 16]);
            __m512i nb = _mm512_loadu_si512((const void*)&row_next[j + 16]);
            _mm512_storeu_si512(
                (void*)&row_lp[j],
                _mm512_add_epi32(_mm512_add_epi32(_mm512_add_epi32(_mm512_slli_epi32(ca, 2), ca), pa), na));
            _mm512_storeu_si512(
                (void*)&row_lp[j + 16],
                _mm512_add_epi32(_mm512_add_epi32(_mm512_add_epi32(_mm512_slli_epi32(cb, 2), cb), pb), nb));
        }
        for (; j + 16 <= width; j += 16) {
            __m512i prev = _mm512_loadu_si512((const void*)&row_prev[j]);
            __m512i curr = _mm512_loadu_si512((const void*)&row_curr[j]);
            __m512i next = _mm512_loadu_si512((const void*)&row_next[j]);
            _mm512_storeu_si512(
                (void*)&row_lp[j],
                _mm512_add_epi32(_mm512_add_epi32(_mm512_add_epi32(_mm512_slli_epi32(curr, 2), curr), prev), next));
        }
        for (; j + 8 <= width; j += 8) {
            __m256i prev = _mm256_loadu_si256((const __m256i*)(const void*)&row_prev[j]);
            __m256i curr = _mm256_loadu_si256((const __m256i*)(const void*)&row_curr[j]);
            __m256i next = _mm256_loadu_si256((const __m256i*)(const void*)&row_next[j]);
            _mm256_storeu_si256(
                (__m256i*)(void*)&row_lp[j],
                _mm256_add_epi32(_mm256_add_epi32(_mm256_add_epi32(_mm256_slli_epi32(curr, 2), curr), prev), next));
        }
        for (; j < width; j++) {
            row_lp[j] = OD_DIST_LP_MID * row_curr[j] + row_prev[j] + row_next[j];
        }
        row_prev = row_curr;
        row_curr = row_next;
        row_next += tmp_stride;
        row_lp += e_lp_stride;
    }
    od_filter_v_edge_row_avx512(row_curr, row_prev, row_lp, width);
}

static inline uint64_t od_sum_sq_8x8_avx512(const int32_t* e_lp, uint32_t e_lp_stride) {
    __m512i accum = _mm512_setzero_si512();
    for (int i = 0; i < 8; i += 2) {
        __m256i r0  = _mm256_loadu_si256((const __m256i*)(const void*)(e_lp + i * e_lp_stride));
        __m256i r1  = _mm256_loadu_si256((const __m256i*)(const void*)(e_lp + (i + 1) * e_lp_stride));
        __m512i v   = _mm512_inserti64x4(_mm512_castsi256_si512(r0), r1, 1);
        __m512i v_o = _mm512_srli_epi64(v, 32);
        accum       = _mm512_add_epi64(accum, _mm512_mul_epi32(v, v));
        accum       = _mm512_add_epi64(accum, _mm512_mul_epi32(v_o, v_o));
    }
    return (uint64_t)_mm512_reduce_add_epi64(accum);
}

static inline void od_store_var_row_avx512(__m128i s_prev, __m128i q_prev, __m128i s_curr, __m128i q_curr,
                                           uint32_t* dst) {
    __m128i sv  = _mm_add_epi32(s_prev, s_curr);
    __m128i qv  = _mm_add_epi32(q_prev, q_curr);
    sv          = _mm_add_epi32(sv, _mm_srli_si128(sv, 4));
    qv          = _mm_add_epi32(qv, _mm_srli_si128(qv, 4));
    __m128i sq  = _mm_srli_epi32(_mm_mullo_epi32(sv, sv), 4);
    __m128i var = _mm_srli_epi32(_mm_sub_epi32(qv, sq), 4);
    _mm_storel_epi64((__m128i*)(void*)dst, var);
    dst[2] = (uint32_t)_mm_extract_epi32(var, 2);
}

void svt_aom_od_compute_var_8x8_avx512(const uint16_t* x, uint32_t x_stride, uint32_t* varx) {
    const __m128i ones = _mm_set1_epi16(1);
    __m128i       a    = _mm_loadu_si128((const __m128i*)(const void*)x);
    __m128i       b    = _mm_loadu_si128((const __m128i*)(const void*)(x + x_stride));
    __m128i       sp   = _mm_add_epi32(_mm_madd_epi16(a, ones), _mm_madd_epi16(b, ones));
    __m128i       qp   = _mm_add_epi32(_mm_madd_epi16(a, a), _mm_madd_epi16(b, b));
    for (int i = 0; i < 3; i++) {
        x += 2 * x_stride;
        a          = _mm_loadu_si128((const __m128i*)(const void*)x);
        b          = _mm_loadu_si128((const __m128i*)(const void*)(x + x_stride));
        __m128i sc = _mm_add_epi32(_mm_madd_epi16(a, ones), _mm_madd_epi16(b, ones));
        __m128i qc = _mm_add_epi32(_mm_madd_epi16(a, a), _mm_madd_epi16(b, b));
        od_store_var_row_avx512(sp, qp, sc, qc, varx + 3 * i);
        sp = sc;
        qp = qc;
    }
}

void svt_aom_od_compute_var_8x8_u8_avx512(const uint8_t* x, uint32_t x_stride, uint32_t* varx) {
    const __m128i ones = _mm_set1_epi16(1);
    __m128i       a    = _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i*)(const void*)x));
    __m128i       b    = _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i*)(const void*)(x + x_stride)));
    __m128i       sp   = _mm_add_epi32(_mm_madd_epi16(a, ones), _mm_madd_epi16(b, ones));
    __m128i       qp   = _mm_add_epi32(_mm_madd_epi16(a, a), _mm_madd_epi16(b, b));
    for (int i = 0; i < 3; i++) {
        x += 2 * x_stride;
        a          = _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i*)(const void*)x));
        b          = _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i*)(const void*)(x + x_stride)));
        __m128i sc = _mm_add_epi32(_mm_madd_epi16(a, ones), _mm_madd_epi16(b, ones));
        __m128i qc = _mm_add_epi32(_mm_madd_epi16(a, a), _mm_madd_epi16(b, b));
        od_store_var_row_avx512(sp, qp, sc, qc, varx + 3 * i);
        sp = sc;
        qp = qc;
    }
}

void svt_aom_od_compute_var_8x8_u10_avx512(const uint16_t* x, uint32_t x_stride, uint32_t* varx) {
    const __m128i ones = _mm_set1_epi16(1);
    __m128i       a    = _mm_srli_epi16(_mm_loadu_si128((const __m128i*)(const void*)x), 2);
    __m128i       b    = _mm_srli_epi16(_mm_loadu_si128((const __m128i*)(const void*)(x + x_stride)), 2);
    __m128i       sp   = _mm_add_epi32(_mm_madd_epi16(a, ones), _mm_madd_epi16(b, ones));
    __m128i       qp   = _mm_add_epi32(_mm_madd_epi16(a, a), _mm_madd_epi16(b, b));
    for (int i = 0; i < 3; i++) {
        x += 2 * x_stride;
        a          = _mm_srli_epi16(_mm_loadu_si128((const __m128i*)(const void*)x), 2);
        b          = _mm_srli_epi16(_mm_loadu_si128((const __m128i*)(const void*)(x + x_stride)), 2);
        __m128i sc = _mm_add_epi32(_mm_madd_epi16(a, ones), _mm_madd_epi16(b, ones));
        __m128i qc = _mm_add_epi32(_mm_madd_epi16(a, a), _mm_madd_epi16(b, b));
        od_store_var_row_avx512(sp, qp, sc, qc, varx + 3 * i);
        sp = sc;
        qp = qc;
    }
}

void svt_aom_od_compute_var_y_and_dist_8x8_avx512(const uint16_t* y, uint32_t y_stride, const int32_t* e_lp,
                                                  uint32_t e_lp_stride, uint32_t* vary, uint64_t* sum_e_lp_sq) {
    svt_aom_od_compute_var_8x8_avx512(y, y_stride, vary);
    *sum_e_lp_sq = od_sum_sq_8x8_avx512(e_lp, e_lp_stride);
}

void svt_aom_od_compute_var_y_and_dist_8x8_u8_avx512(const uint8_t* y, uint32_t y_stride, const int32_t* e_lp,
                                                     uint32_t e_lp_stride, uint32_t* vary, uint64_t* sum_e_lp_sq) {
    svt_aom_od_compute_var_8x8_u8_avx512(y, y_stride, vary);
    *sum_e_lp_sq = od_sum_sq_8x8_avx512(e_lp, e_lp_stride);
}

void svt_aom_od_compute_var_y_and_dist_8x8_u10_avx512(const uint16_t* y, uint32_t y_stride, const int32_t* e_lp,
                                                      uint32_t e_lp_stride, uint32_t* vary, uint64_t* sum_e_lp_sq) {
    svt_aom_od_compute_var_8x8_u10_avx512(y, y_stride, vary);
    *sum_e_lp_sq = od_sum_sq_8x8_avx512(e_lp, e_lp_stride);
}

void svt_aom_od_compute_var_and_dist_8x8_avx512(const uint16_t* x, uint32_t x_stride, const uint16_t* y,
                                                uint32_t y_stride, const int32_t* e_lp, uint32_t e_lp_stride,
                                                uint32_t* varx, uint32_t* vary, uint64_t* sum_e_lp_sq) {
    svt_aom_od_compute_var_8x8_avx512(x, x_stride, varx);
    svt_aom_od_compute_var_8x8_avx512(y, y_stride, vary);
    *sum_e_lp_sq = od_sum_sq_8x8_avx512(e_lp, e_lp_stride);
}

#endif // EN_AVX512_SUPPORT
