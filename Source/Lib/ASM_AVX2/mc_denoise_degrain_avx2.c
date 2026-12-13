/*
 * Copyright (c) 2006, A.G.Balakhnin aka Fizick
 * Copyright (c) 2024-2026, Fredrik Mellbin (MVUtensils)
 * Copyright (c) 2026, Uranite
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */
// every kernel bit-identical to scalar C reference in mc_denoise_degrain.c

#include <immintrin.h>
#include <stdint.h>
#include <stddef.h>

#include "mc_denoise.h"
#include "mc_denoise_simd.h"
#include "common_dsp_rtcd.h"

void svt_mcd_simd_degrain_blk_u8_avx2(uint8_t* dst, int32_t dst_stride, const uint8_t* src, int32_t src_stride,
                                      const uint8_t* const* refs, const int32_t* ref_strides, uint32_t n_refs,
                                      uint16_t wsrc, const uint16_t* wrefs, uint32_t bw, uint32_t bh) {
    const __m256i v128  = _mm256_set1_epi16(128);
    const __m256i vwsrc = _mm256_set1_epi16((int16_t)wsrc);
    const __m128i s128  = _mm_set1_epi16(128);
    const __m128i swsrc = _mm_set1_epi16((int16_t)wsrc);

    for (uint32_t y = 0; y < bh; ++y) {
        const uint8_t* srow = src + (ptrdiff_t)y * src_stride;
        uint8_t*       drow = dst + (ptrdiff_t)y * dst_stride;
        uint32_t       x    = 0;

        for (; x + 16u <= bw; x += 16u) {
            __m256i sv  = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(const void*)(srow + x)));
            __m256i sum = _mm256_add_epi16(v128, _mm256_mullo_epi16(sv, vwsrc));
            for (uint32_t r = 0; r < n_refs; ++r) {
                if (!wrefs[r]) {
                    continue;
                }
                const uint8_t* rptr = refs[r] + (ptrdiff_t)y * ref_strides[r] + x;
                __m256i        rv   = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(const void*)rptr));
                __m256i        vw   = _mm256_set1_epi16((int16_t)wrefs[r]);
                sum                 = _mm256_add_epi16(sum, _mm256_mullo_epi16(rv, vw));
            }
            sum        = _mm256_srli_epi16(sum, 8);
            __m128i pk = _mm_packus_epi16(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
            _mm_storeu_si128((__m128i*)(void*)(drow + x), pk);
        }
        for (; x + 8u <= bw; x += 8u) {
            __m128i sv  = _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i*)(const void*)(srow + x)));
            __m128i sum = _mm_add_epi16(s128, _mm_mullo_epi16(sv, swsrc));
            for (uint32_t r = 0; r < n_refs; ++r) {
                if (!wrefs[r]) {
                    continue;
                }
                const uint8_t* rptr = refs[r] + (ptrdiff_t)y * ref_strides[r] + x;
                __m128i        rv   = _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i*)(const void*)rptr));
                __m128i        vw   = _mm_set1_epi16((int16_t)wrefs[r]);
                sum                 = _mm_add_epi16(sum, _mm_mullo_epi16(rv, vw));
            }
            sum = _mm_srli_epi16(sum, 8);
            _mm_storel_epi64((__m128i*)(void*)(drow + x), _mm_packus_epi16(sum, sum));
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

void svt_mcd_simd_degrain_blk_u16_avx2(uint16_t* dst, int32_t dst_stride, const uint16_t* src, int32_t src_stride,
                                       const uint16_t* const* refs, const int32_t* ref_strides, uint32_t n_refs,
                                       uint16_t wsrc, const uint16_t* wrefs, uint32_t bw, uint32_t bh) {
    const __m256i v128  = _mm256_set1_epi32(128);
    const __m256i vwsrc = _mm256_set1_epi32((int32_t)wsrc);
    const __m128i s128  = _mm_set1_epi32(128);
    const __m128i swsrc = _mm_set1_epi32((int32_t)wsrc);

    if (n_refs == 1u) {
        const uint16_t* const r0  = refs[0];
        const int32_t         rs0 = ref_strides[0];
        const __m256i         vw0 = _mm256_set1_epi32((int32_t)wrefs[0]);
        if (bw == 4u && (bh & 1u) == 0u) {
            for (uint32_t y = 0; y < bh; y += 2u) {
                const uint16_t* srow = src + (ptrdiff_t)y * src_stride;
                const uint16_t* rrow = r0 + (ptrdiff_t)y * rs0;
                uint16_t*       drow = dst + (ptrdiff_t)y * dst_stride;
                const __m128i   s2   = _mm_unpacklo_epi64(
                    _mm_loadl_epi64((const __m128i*)(const void*)srow),
                    _mm_loadl_epi64((const __m128i*)(const void*)(srow + src_stride)));
                const __m128i r2  = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i*)(const void*)rrow),
                                                       _mm_loadl_epi64((const __m128i*)(const void*)(rrow + rs0)));
                const __m256i sv  = _mm256_cvtepu16_epi32(s2);
                const __m256i rv  = _mm256_cvtepu16_epi32(r2);
                __m256i       sum = _mm256_add_epi32(v128, _mm256_mullo_epi32(sv, vwsrc));
                sum               = _mm256_add_epi32(sum, _mm256_mullo_epi32(rv, vw0));
                sum               = _mm256_srli_epi32(sum, 8);
                const __m128i pk  = _mm_packus_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
                _mm_storel_epi64((__m128i*)(void*)drow, pk);
                _mm_storel_epi64((__m128i*)(void*)(drow + dst_stride), _mm_unpackhi_epi64(pk, pk));
            }
            return;
        }
        if ((bw & 7u) == 0u) {
            for (uint32_t y = 0; y < bh; ++y) {
                const uint16_t* srow = src + (ptrdiff_t)y * src_stride;
                const uint16_t* rrow = r0 + (ptrdiff_t)y * rs0;
                uint16_t*       drow = dst + (ptrdiff_t)y * dst_stride;
                for (uint32_t x = 0; x < bw; x += 8u) {
                    const __m256i sv  = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(const void*)(srow + x)));
                    const __m256i rv  = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(const void*)(rrow + x)));
                    __m256i       sum = _mm256_add_epi32(v128, _mm256_mullo_epi32(sv, vwsrc));
                    sum               = _mm256_add_epi32(sum, _mm256_mullo_epi32(rv, vw0));
                    sum               = _mm256_srli_epi32(sum, 8);
                    const __m128i pk  = _mm_packus_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
                    _mm_storeu_si128((__m128i*)(void*)(drow + x), pk);
                }
            }
            return;
        }
    } else if (n_refs == 2u) {
        const uint16_t* const r0  = refs[0];
        const uint16_t* const r1  = refs[1];
        const int32_t         rs0 = ref_strides[0];
        const int32_t         rs1 = ref_strides[1];
        const __m256i         vw0 = _mm256_set1_epi32((int32_t)wrefs[0]);
        const __m256i         vw1 = _mm256_set1_epi32((int32_t)wrefs[1]);
        if (bw == 4u && (bh & 1u) == 0u) {
            for (uint32_t y = 0; y < bh; y += 2u) {
                const uint16_t* srow  = src + (ptrdiff_t)y * src_stride;
                const uint16_t* r0row = r0 + (ptrdiff_t)y * rs0;
                const uint16_t* r1row = r1 + (ptrdiff_t)y * rs1;
                uint16_t*       drow  = dst + (ptrdiff_t)y * dst_stride;
                const __m128i   s2    = _mm_unpacklo_epi64(
                    _mm_loadl_epi64((const __m128i*)(const void*)srow),
                    _mm_loadl_epi64((const __m128i*)(const void*)(srow + src_stride)));
                const __m128i a2  = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i*)(const void*)r0row),
                                                       _mm_loadl_epi64((const __m128i*)(const void*)(r0row + rs0)));
                const __m128i b2  = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i*)(const void*)r1row),
                                                       _mm_loadl_epi64((const __m128i*)(const void*)(r1row + rs1)));
                const __m256i sv  = _mm256_cvtepu16_epi32(s2);
                const __m256i av  = _mm256_cvtepu16_epi32(a2);
                const __m256i bv  = _mm256_cvtepu16_epi32(b2);
                __m256i       sum = _mm256_add_epi32(v128, _mm256_mullo_epi32(sv, vwsrc));
                sum               = _mm256_add_epi32(sum, _mm256_mullo_epi32(av, vw0));
                sum               = _mm256_add_epi32(sum, _mm256_mullo_epi32(bv, vw1));
                sum               = _mm256_srli_epi32(sum, 8);
                const __m128i pk  = _mm_packus_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
                _mm_storel_epi64((__m128i*)(void*)drow, pk);
                _mm_storel_epi64((__m128i*)(void*)(drow + dst_stride), _mm_unpackhi_epi64(pk, pk));
            }
            return;
        }
        if ((bw & 7u) == 0u) {
            for (uint32_t y = 0; y < bh; ++y) {
                const uint16_t* srow  = src + (ptrdiff_t)y * src_stride;
                const uint16_t* r0row = r0 + (ptrdiff_t)y * rs0;
                const uint16_t* r1row = r1 + (ptrdiff_t)y * rs1;
                uint16_t*       drow  = dst + (ptrdiff_t)y * dst_stride;
                for (uint32_t x = 0; x < bw; x += 8u) {
                    const __m256i sv = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(const void*)(srow + x)));
                    const __m256i av = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(const void*)(r0row + x)));
                    const __m256i bv = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(const void*)(r1row + x)));
                    __m256i       sum = _mm256_add_epi32(v128, _mm256_mullo_epi32(sv, vwsrc));
                    sum               = _mm256_add_epi32(sum, _mm256_mullo_epi32(av, vw0));
                    sum               = _mm256_add_epi32(sum, _mm256_mullo_epi32(bv, vw1));
                    sum               = _mm256_srli_epi32(sum, 8);
                    const __m128i pk  = _mm_packus_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
                    _mm_storeu_si128((__m128i*)(void*)(drow + x), pk);
                }
            }
            return;
        }
    }

    for (uint32_t y = 0; y < bh; ++y) {
        const uint16_t* srow = src + (ptrdiff_t)y * src_stride;
        uint16_t*       drow = dst + (ptrdiff_t)y * dst_stride;
        uint32_t        x    = 0;

        for (; x + 8u <= bw; x += 8u) {
            __m256i sv  = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(const void*)(srow + x)));
            __m256i sum = _mm256_add_epi32(v128, _mm256_mullo_epi32(sv, vwsrc));
            for (uint32_t r = 0; r < n_refs; ++r) {
                if (!wrefs[r]) {
                    continue;
                }
                const uint16_t* rptr = refs[r] + (ptrdiff_t)y * ref_strides[r] + x;
                __m256i         rv   = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(const void*)rptr));
                __m256i         vw   = _mm256_set1_epi32((int32_t)wrefs[r]);
                sum                  = _mm256_add_epi32(sum, _mm256_mullo_epi32(rv, vw));
            }
            sum        = _mm256_srli_epi32(sum, 8);
            __m128i pk = _mm_packus_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
            _mm_storeu_si128((__m128i*)(void*)(drow + x), pk);
        }
        for (; x + 4u <= bw; x += 4u) {
            __m128i sv  = _mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i*)(const void*)(srow + x)));
            __m128i sum = _mm_add_epi32(s128, _mm_mullo_epi32(sv, swsrc));
            for (uint32_t r = 0; r < n_refs; ++r) {
                if (!wrefs[r]) {
                    continue;
                }
                const uint16_t* rptr = refs[r] + (ptrdiff_t)y * ref_strides[r] + x;
                __m128i         rv   = _mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i*)(const void*)rptr));
                __m128i         vw   = _mm_set1_epi32((int32_t)wrefs[r]);
                sum                  = _mm_add_epi32(sum, _mm_mullo_epi32(rv, vw));
            }
            sum = _mm_srli_epi32(sum, 8);
            _mm_storel_epi64((__m128i*)(void*)(drow + x), _mm_packus_epi32(sum, sum));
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

void svt_mcd_simd_overlap_add_u8_avx2(uint16_t* dst, int32_t dst_stride, const uint8_t* src, int32_t src_stride,
                                      const int16_t* win, int32_t win_stride, uint32_t bw, uint32_t bh) {
    for (uint32_t y = 0; y < bh; ++y) {
        uint16_t*      drow = dst + (ptrdiff_t)y * dst_stride;
        const uint8_t* srow = src + (ptrdiff_t)y * src_stride;
        const int16_t* wrow = win + (ptrdiff_t)y * win_stride;
        uint32_t       x    = 0;

        for (; x + 16u <= bw; x += 16u) {
            __m256i s = _mm256_slli_epi16(
                _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(const void*)(srow + x))), 8);
            __m256i w = _mm256_slli_epi16(_mm256_loadu_si256((const __m256i*)(const void*)(wrow + x)), 2);
            __m256i d = _mm256_loadu_si256((const __m256i*)(const void*)(drow + x));
            d         = _mm256_adds_epu16(d, _mm256_mulhi_epu16(s, w));
            _mm256_storeu_si256((__m256i*)(void*)(drow + x), d);
        }
        for (; x + 8u <= bw; x += 8u) {
            __m128i s = _mm_unpacklo_epi8(_mm_setzero_si128(),
                                          _mm_loadl_epi64((const __m128i*)(const void*)(srow + x)));
            __m128i w = _mm_slli_epi16(_mm_loadu_si128((const __m128i*)(const void*)(wrow + x)), 2);
            __m128i d = _mm_loadu_si128((const __m128i*)(const void*)(drow + x));
            d         = _mm_adds_epu16(d, _mm_mulhi_epu16(s, w));
            _mm_storeu_si128((__m128i*)(void*)(drow + x), d);
        }
        for (; x < bw; ++x) {
            drow[x] = (uint16_t)(drow[x] + (uint16_t)(((uint32_t)srow[x] * (uint32_t)(uint16_t)wrow[x]) >> 6));
        }
    }
}

void svt_mcd_simd_overlap_add_u16_avx2(uint32_t* dst, int32_t dst_stride, const uint16_t* src, int32_t src_stride,
                                       const int16_t* win, int32_t win_stride, uint32_t bw, uint32_t bh) {
    for (uint32_t y = 0; y < bh; ++y) {
        uint32_t*       drow = dst + (ptrdiff_t)y * dst_stride;
        const uint16_t* srow = src + (ptrdiff_t)y * src_stride;
        const int16_t*  wrow = win + (ptrdiff_t)y * win_stride;
        uint32_t        x    = 0;

        for (; x + 8u <= bw; x += 8u) {
            __m256i s = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(const void*)(srow + x)));
            __m256i w = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(const void*)(wrow + x)));
            __m256i d = _mm256_loadu_si256((const __m256i*)(const void*)(drow + x));
            __m256i p = _mm256_srli_epi32(_mm256_mullo_epi32(s, w), 6);
            _mm256_storeu_si256((__m256i*)(void*)(drow + x), _mm256_add_epi32(d, p));
        }
        for (; x + 4u <= bw; x += 4u) {
            __m128i s = _mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i*)(const void*)(srow + x)));
            __m128i w = _mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i*)(const void*)(wrow + x)));
            __m128i d = _mm_loadu_si128((const __m128i*)(const void*)(drow + x));
            __m128i p = _mm_srli_epi32(_mm_mullo_epi32(s, w), 6);
            _mm_storeu_si128((__m128i*)(void*)(drow + x), _mm_add_epi32(d, p));
        }
        for (; x < bw; ++x) {
            drow[x] += ((uint32_t)srow[x] * (uint32_t)(uint16_t)wrow[x]) >> 6;
        }
    }
}

void svt_mcd_simd_to_pixels_u8_avx2(uint8_t* dst, const uint16_t* acc, const uint8_t* src, uint32_t w, uint32_t pmax,
                                    int32_t lim) {
    const __m256i c16     = _mm256_set1_epi16(16);
    const __m256i vpmax16 = _mm256_set1_epi16((int16_t)pmax);
    const __m128i vpmax8  = _mm_set1_epi8((char)(uint8_t)pmax);
    const __m128i vlim8   = _mm_set1_epi8((char)(uint8_t)(lim > 255 ? 255 : (lim < 0 ? 0 : lim)));
    uint32_t      x       = 0;

    for (; x + 16u <= w; x += 16u) {
        __m256i a  = _mm256_loadu_si256((const __m256i*)(const void*)(acc + x));
        __m256i v  = _mm256_min_epu16(_mm256_srli_epi16(_mm256_adds_epu16(a, c16), 5), vpmax16);
        __m128i o8 = _mm_packus_epi16(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
        if (lim >= 0) {
            __m128i s8 = _mm_loadu_si128((const __m128i*)(const void*)(src + x));
            __m128i lo = _mm_subs_epu8(s8, vlim8);
            __m128i hi = _mm_min_epu8(_mm_adds_epu8(s8, vlim8), vpmax8);
            o8         = _mm_min_epu8(_mm_max_epu8(o8, lo), hi);
        }
        _mm_storeu_si128((__m128i*)(void*)(dst + x), o8);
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

void svt_mcd_simd_to_pixels_u16_avx2(uint16_t* dst, const uint32_t* acc, const uint16_t* src, uint32_t w, uint32_t pmax,
                                     int32_t lim) {
    const __m256i c16   = _mm256_set1_epi32(16);
    const __m256i vpmax = _mm256_set1_epi32((int32_t)pmax);
    const __m256i vlim  = _mm256_set1_epi32(lim);
    const __m256i zero  = _mm256_setzero_si256();
    uint32_t      x     = 0;

    for (; x + 8u <= w; x += 8u) {
        __m256i a = _mm256_loadu_si256((const __m256i*)(const void*)(acc + x));
        __m256i v = _mm256_min_epu32(_mm256_srli_epi32(_mm256_add_epi32(a, c16), 5), vpmax);
        if (lim >= 0) {
            __m256i s  = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(const void*)(src + x)));
            __m256i lo = _mm256_max_epi32(_mm256_sub_epi32(s, vlim), zero);
            __m256i hi = _mm256_min_epi32(_mm256_add_epi32(s, vlim), vpmax);
            v          = _mm256_min_epi32(_mm256_max_epi32(v, lo), hi);
        }
        __m128i pk = _mm_packus_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
        _mm_storeu_si128((__m128i*)(void*)(dst + x), pk);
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
