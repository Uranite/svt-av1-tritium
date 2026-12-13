/*
 * Copyright (c) 2006, A.G.Balakhnin aka Fizick
 * Copyright (c) 2024-2026, Fredrik Mellbin (MVUtensils)
 * Copyright (c) 2026, Uranite
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */
// every kernel bit-identical to scalar C reference in mc_denoise_degrain.c

#include "definitions.h"

#if EN_AVX512_SUPPORT

#include <immintrin.h>
#include <stdint.h>
#include <stddef.h>

#include "mc_denoise.h"
#include "mc_denoise_simd.h"
#include "common_dsp_rtcd.h"

void svt_mcd_simd_degrain_blk_u8_avx512(uint8_t* dst, int32_t dst_stride, const uint8_t* src, int32_t src_stride,
                                        const uint8_t* const* refs, const int32_t* ref_strides, uint32_t n_refs,
                                        uint16_t wsrc, const uint16_t* wrefs, uint32_t bw, uint32_t bh) {
    if (bw < 32u) {
        svt_mcd_simd_degrain_blk_u8_avx2(
            dst, dst_stride, src, src_stride, refs, ref_strides, n_refs, wsrc, wrefs, bw, bh);
        return;
    }
    const __m512i v128  = _mm512_set1_epi16(128);
    const __m512i vwsrc = _mm512_set1_epi16((int16_t)wsrc);
    const __m256i y128  = _mm256_set1_epi16(128);
    const __m256i ywsrc = _mm256_set1_epi16((int16_t)wsrc);

    for (uint32_t y = 0; y < bh; ++y) {
        const uint8_t* srow = src + (ptrdiff_t)y * src_stride;
        uint8_t*       drow = dst + (ptrdiff_t)y * dst_stride;
        uint32_t       x    = 0;

        for (; x + 32u <= bw; x += 32u) {
            __m512i sv  = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(const void*)(srow + x)));
            __m512i sum = _mm512_add_epi16(v128, _mm512_mullo_epi16(sv, vwsrc));
            for (uint32_t r = 0; r < n_refs; ++r) {
                if (!wrefs[r]) {
                    continue;
                }
                const uint8_t* rptr = refs[r] + (ptrdiff_t)y * ref_strides[r] + x;
                __m512i        rv   = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(const void*)rptr));
                __m512i        vw   = _mm512_set1_epi16((int16_t)wrefs[r]);
                sum                 = _mm512_add_epi16(sum, _mm512_mullo_epi16(rv, vw));
            }
            sum = _mm512_srli_epi16(sum, 8);
            _mm256_storeu_si256((__m256i*)(void*)(drow + x), _mm512_cvtepi16_epi8(sum));
        }
        for (; x + 16u <= bw; x += 16u) {
            __m256i sv  = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(const void*)(srow + x)));
            __m256i sum = _mm256_add_epi16(y128, _mm256_mullo_epi16(sv, ywsrc));
            for (uint32_t r = 0; r < n_refs; ++r) {
                if (!wrefs[r]) {
                    continue;
                }
                const uint8_t* rptr = refs[r] + (ptrdiff_t)y * ref_strides[r] + x;
                __m256i        rv   = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(const void*)rptr));
                __m256i        vw   = _mm256_set1_epi16((int16_t)wrefs[r]);
                sum                 = _mm256_add_epi16(sum, _mm256_mullo_epi16(rv, vw));
            }
            sum = _mm256_srli_epi16(sum, 8);
            _mm_storeu_si128((__m128i*)(void*)(drow + x),
                             _mm_packus_epi16(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1)));
        }
        for (; x < bw; ++x) {
            uint16_t sum = (uint16_t)(128u + (uint16_t)srow[x] * wsrc);
            for (uint32_t r = 0; r < n_refs; ++r) {
                if (wrefs[r]) {
                    const uint8_t* rptr = refs[r] + (ptrdiff_t)y * ref_strides[r];
                    sum                 = (uint16_t)(sum + (uint16_t)rptr[x] * wrefs[r]);
                }
            }
            drow[x] = (uint8_t)(sum >> 8);
        }
    }
}

void svt_mcd_simd_degrain_blk_u16_avx512(uint16_t* dst, int32_t dst_stride, const uint16_t* src, int32_t src_stride,
                                         const uint16_t* const* refs, const int32_t* ref_strides, uint32_t n_refs,
                                         uint16_t wsrc, const uint16_t* wrefs, uint32_t bw, uint32_t bh) {
    if (bw < 16u) {
        svt_mcd_simd_degrain_blk_u16_avx2(
            dst, dst_stride, src, src_stride, refs, ref_strides, n_refs, wsrc, wrefs, bw, bh);
        return;
    }
    const __m512i v128  = _mm512_set1_epi32(128);
    const __m512i vwsrc = _mm512_set1_epi32((int32_t)wsrc);
    const __m256i y128  = _mm256_set1_epi32(128);
    const __m256i ywsrc = _mm256_set1_epi32((int32_t)wsrc);

    if (n_refs == 1u && (bw & 15u) == 0u) {
        const uint16_t* const r0  = refs[0];
        const int32_t         rs0 = ref_strides[0];
        const __m512i         vw0 = _mm512_set1_epi32((int32_t)wrefs[0]);
        for (uint32_t y = 0; y < bh; ++y) {
            const uint16_t* srow = src + (ptrdiff_t)y * src_stride;
            const uint16_t* rrow = r0 + (ptrdiff_t)y * rs0;
            uint16_t*       drow = dst + (ptrdiff_t)y * dst_stride;
            for (uint32_t x = 0; x < bw; x += 16u) {
                const __m512i sv  = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(const void*)(srow + x)));
                const __m512i rv  = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(const void*)(rrow + x)));
                __m512i       sum = _mm512_add_epi32(v128, _mm512_mullo_epi32(sv, vwsrc));
                sum               = _mm512_add_epi32(sum, _mm512_mullo_epi32(rv, vw0));
                sum               = _mm512_srli_epi32(sum, 8);
                _mm256_storeu_si256((__m256i*)(void*)(drow + x), _mm512_cvtepi32_epi16(sum));
            }
        }
        return;
    } else if (n_refs == 2u && (bw & 15u) == 0u) {
        const uint16_t* const r0  = refs[0];
        const uint16_t* const r1  = refs[1];
        const int32_t         rs0 = ref_strides[0];
        const int32_t         rs1 = ref_strides[1];
        const __m512i         vw0 = _mm512_set1_epi32((int32_t)wrefs[0]);
        const __m512i         vw1 = _mm512_set1_epi32((int32_t)wrefs[1]);
        for (uint32_t y = 0; y < bh; ++y) {
            const uint16_t* srow  = src + (ptrdiff_t)y * src_stride;
            const uint16_t* r0row = r0 + (ptrdiff_t)y * rs0;
            const uint16_t* r1row = r1 + (ptrdiff_t)y * rs1;
            uint16_t*       drow  = dst + (ptrdiff_t)y * dst_stride;
            for (uint32_t x = 0; x < bw; x += 16u) {
                const __m512i sv  = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(const void*)(srow + x)));
                const __m512i av  = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(const void*)(r0row + x)));
                const __m512i bv  = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(const void*)(r1row + x)));
                __m512i       sum = _mm512_add_epi32(v128, _mm512_mullo_epi32(sv, vwsrc));
                sum               = _mm512_add_epi32(sum, _mm512_mullo_epi32(av, vw0));
                sum               = _mm512_add_epi32(sum, _mm512_mullo_epi32(bv, vw1));
                sum               = _mm512_srli_epi32(sum, 8);
                _mm256_storeu_si256((__m256i*)(void*)(drow + x), _mm512_cvtepi32_epi16(sum));
            }
        }
        return;
    }

    for (uint32_t y = 0; y < bh; ++y) {
        const uint16_t* srow = src + (ptrdiff_t)y * src_stride;
        uint16_t*       drow = dst + (ptrdiff_t)y * dst_stride;
        uint32_t        x    = 0;

        for (; x + 16u <= bw; x += 16u) {
            __m512i sv  = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(const void*)(srow + x)));
            __m512i sum = _mm512_add_epi32(v128, _mm512_mullo_epi32(sv, vwsrc));
            for (uint32_t r = 0; r < n_refs; ++r) {
                if (!wrefs[r]) {
                    continue;
                }
                const uint16_t* rptr = refs[r] + (ptrdiff_t)y * ref_strides[r] + x;
                __m512i         rv   = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(const void*)rptr));
                __m512i         vw   = _mm512_set1_epi32((int32_t)wrefs[r]);
                sum                  = _mm512_add_epi32(sum, _mm512_mullo_epi32(rv, vw));
            }
            sum = _mm512_srli_epi32(sum, 8);
            _mm256_storeu_si256((__m256i*)(void*)(drow + x), _mm512_cvtepi32_epi16(sum));
        }
        for (; x + 8u <= bw; x += 8u) {
            __m256i sv  = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(const void*)(srow + x)));
            __m256i sum = _mm256_add_epi32(y128, _mm256_mullo_epi32(sv, ywsrc));
            for (uint32_t r = 0; r < n_refs; ++r) {
                if (!wrefs[r]) {
                    continue;
                }
                const uint16_t* rptr = refs[r] + (ptrdiff_t)y * ref_strides[r] + x;
                __m256i         rv   = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(const void*)rptr));
                __m256i         vw   = _mm256_set1_epi32((int32_t)wrefs[r]);
                sum                  = _mm256_add_epi32(sum, _mm256_mullo_epi32(rv, vw));
            }
            sum = _mm256_srli_epi32(sum, 8);
            _mm_storeu_si128((__m128i*)(void*)(drow + x),
                             _mm_packus_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1)));
        }
        for (; x < bw; ++x) {
            uint32_t sum = 128u + (uint32_t)srow[x] * wsrc;
            for (uint32_t r = 0; r < n_refs; ++r) {
                if (wrefs[r]) {
                    const uint16_t* rptr = refs[r] + (ptrdiff_t)y * ref_strides[r];
                    sum += (uint32_t)rptr[x] * wrefs[r];
                }
            }
            drow[x] = (uint16_t)(sum >> 8);
        }
    }
}

void svt_mcd_simd_overlap_add_u8_avx512(uint16_t* dst, int32_t dst_stride, const uint8_t* src, int32_t src_stride,
                                        const int16_t* win, int32_t win_stride, uint32_t bw, uint32_t bh) {
    if (bw < 32u) {
        svt_mcd_simd_overlap_add_u8_avx2(dst, dst_stride, src, src_stride, win, win_stride, bw, bh);
        return;
    }
    for (uint32_t y = 0; y < bh; ++y) {
        uint16_t*      drow = dst + (ptrdiff_t)y * dst_stride;
        const uint8_t* srow = src + (ptrdiff_t)y * src_stride;
        const int16_t* wrow = win + (ptrdiff_t)y * win_stride;
        uint32_t       x    = 0;

        for (; x + 32u <= bw; x += 32u) {
            __m512i s = _mm512_slli_epi16(
                _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(const void*)(srow + x))), 8);
            __m512i w = _mm512_slli_epi16(_mm512_loadu_si512((const void*)(wrow + x)), 2);
            __m512i d = _mm512_loadu_si512((const void*)(drow + x));
            d         = _mm512_adds_epu16(d, _mm512_mulhi_epu16(s, w));
            _mm512_storeu_si512((void*)(drow + x), d);
        }
        for (; x + 16u <= bw; x += 16u) {
            __m256i s = _mm256_slli_epi16(
                _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(const void*)(srow + x))), 8);
            __m256i w = _mm256_slli_epi16(_mm256_loadu_si256((const __m256i*)(const void*)(wrow + x)), 2);
            __m256i d = _mm256_loadu_si256((const __m256i*)(const void*)(drow + x));
            d         = _mm256_adds_epu16(d, _mm256_mulhi_epu16(s, w));
            _mm256_storeu_si256((__m256i*)(void*)(drow + x), d);
        }
        for (; x < bw; ++x) {
            drow[x] = (uint16_t)(drow[x] + (uint16_t)(((uint32_t)srow[x] * (uint32_t)(uint16_t)wrow[x]) >> 6));
        }
    }
}

void svt_mcd_simd_overlap_add_u16_avx512(uint32_t* dst, int32_t dst_stride, const uint16_t* src, int32_t src_stride,
                                         const int16_t* win, int32_t win_stride, uint32_t bw, uint32_t bh) {
    if (bw < 16u) {
        svt_mcd_simd_overlap_add_u16_avx2(dst, dst_stride, src, src_stride, win, win_stride, bw, bh);
        return;
    }
    for (uint32_t y = 0; y < bh; ++y) {
        uint32_t*       drow = dst + (ptrdiff_t)y * dst_stride;
        const uint16_t* srow = src + (ptrdiff_t)y * src_stride;
        const int16_t*  wrow = win + (ptrdiff_t)y * win_stride;
        uint32_t        x    = 0;

        for (; x + 16u <= bw; x += 16u) {
            __m512i s = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(const void*)(srow + x)));
            __m512i w = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(const void*)(wrow + x)));
            __m512i d = _mm512_loadu_si512((const void*)(drow + x));
            __m512i p = _mm512_srli_epi32(_mm512_mullo_epi32(s, w), 6);
            _mm512_storeu_si512((void*)(drow + x), _mm512_add_epi32(d, p));
        }
        for (; x + 8u <= bw; x += 8u) {
            __m256i s = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(const void*)(srow + x)));
            __m256i w = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(const void*)(wrow + x)));
            __m256i d = _mm256_loadu_si256((const __m256i*)(const void*)(drow + x));
            __m256i p = _mm256_srli_epi32(_mm256_mullo_epi32(s, w), 6);
            _mm256_storeu_si256((__m256i*)(void*)(drow + x), _mm256_add_epi32(d, p));
        }
        for (; x < bw; ++x) {
            drow[x] += ((uint32_t)srow[x] * (uint32_t)(uint16_t)wrow[x]) >> 6;
        }
    }
}

void svt_mcd_simd_to_pixels_u8_avx512(uint8_t* dst, const uint16_t* acc, const uint8_t* src, uint32_t w, uint32_t pmax,
                                      int32_t lim) {
    const __m512i c16     = _mm512_set1_epi16(16);
    const __m512i vpmax16 = _mm512_set1_epi16((int16_t)pmax);
    const __m256i vpmax8  = _mm256_set1_epi8((char)(uint8_t)pmax);
    const __m256i vlim8   = _mm256_set1_epi8((char)(uint8_t)(lim > 255 ? 255 : (lim < 0 ? 0 : lim)));
    uint32_t      x       = 0;

    for (; x + 32u <= w; x += 32u) {
        __m512i a  = _mm512_loadu_si512((const void*)(acc + x));
        __m512i v  = _mm512_min_epu16(_mm512_srli_epi16(_mm512_adds_epu16(a, c16), 5), vpmax16);
        __m256i o8 = _mm512_cvtepi16_epi8(v);
        if (lim >= 0) {
            __m256i s8 = _mm256_loadu_si256((const __m256i*)(const void*)(src + x));
            __m256i lo = _mm256_subs_epu8(s8, vlim8);
            __m256i hi = _mm256_min_epu8(_mm256_adds_epu8(s8, vlim8), vpmax8);
            o8         = _mm256_min_epu8(_mm256_max_epu8(o8, lo), hi);
        }
        _mm256_storeu_si256((__m256i*)(void*)(dst + x), o8);
    }
    for (; x < w; ++x) {
        uint32_t v = ((uint32_t)acc[x] + 16u) >> 5;
        if (v > pmax) {
            v = pmax;
        }
        if (lim >= 0) {
            const int32_t s  = (int32_t)src[x];
            const int32_t lo = (s > lim) ? (s - lim) : 0;
            const int32_t hi = (s + lim < (int32_t)pmax) ? (s + lim) : (int32_t)pmax;
            if ((int32_t)v < lo) {
                v = (uint32_t)lo;
            } else if ((int32_t)v > hi) {
                v = (uint32_t)hi;
            }
        }
        dst[x] = (uint8_t)v;
    }
}

void svt_mcd_simd_to_pixels_u16_avx512(uint16_t* dst, const uint32_t* acc, const uint16_t* src, uint32_t w,
                                       uint32_t pmax, int32_t lim) {
    const __m512i c16   = _mm512_set1_epi32(16);
    const __m512i vpmax = _mm512_set1_epi32((int32_t)pmax);
    const __m512i vlim  = _mm512_set1_epi32(lim);
    const __m512i zero  = _mm512_setzero_si512();
    uint32_t      x     = 0;

    for (; x + 16u <= w; x += 16u) {
        __m512i a = _mm512_loadu_si512((const void*)(acc + x));
        __m512i v = _mm512_min_epu32(_mm512_srli_epi32(_mm512_add_epi32(a, c16), 5), vpmax);
        if (lim >= 0) {
            __m512i s  = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(const void*)(src + x)));
            __m512i lo = _mm512_max_epi32(_mm512_sub_epi32(s, vlim), zero);
            __m512i hi = _mm512_min_epi32(_mm512_add_epi32(s, vlim), vpmax);
            v          = _mm512_min_epi32(_mm512_max_epi32(v, lo), hi);
        }
        _mm256_storeu_si256((__m256i*)(void*)(dst + x), _mm512_cvtepi32_epi16(v));
    }
    for (; x < w; ++x) {
        uint32_t v = (acc[x] + 16u) >> 5;
        if (v > pmax) {
            v = pmax;
        }
        if (lim >= 0) {
            const int32_t s  = (int32_t)src[x];
            const int32_t lo = (s > lim) ? (s - lim) : 0;
            const int32_t hi = (s + lim < (int32_t)pmax) ? (s + lim) : (int32_t)pmax;
            if ((int32_t)v < lo) {
                v = (uint32_t)lo;
            } else if ((int32_t)v > hi) {
                v = (uint32_t)hi;
            }
        }
        dst[x] = (uint16_t)v;
    }
}

#endif /* EN_AVX512_SUPPORT */
