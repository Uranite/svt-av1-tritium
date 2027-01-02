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
    const __m512i v128     = _mm512_set1_epi32(128);
    const __m512i vwsrc    = _mm512_set1_epi32((int32_t)wsrc);
    const __m512i msb_mask = _mm512_set1_epi16((short)0x8000);
    const __m256i y128     = _mm256_set1_epi32(128);
    const __m256i ywsrc    = _mm256_set1_epi32((int32_t)wsrc);

    // Compact non-zero references when n_refs <= 6
    const uint16_t* rp[6];
    int32_t         rs[6];
    uint16_t        rw[6];
    uint32_t        nz = 0u;
    if (n_refs <= 6u) {
        for (uint32_t r = 0; r < n_refs; ++r) {
            if (wrefs[r]) {
                rp[nz] = refs[r];
                rs[nz] = ref_strides[r];
                rw[nz] = wrefs[r];
                ++nz;
            }
        }
        if (nz == 1u && (bw & 31u) == 0u && wsrc < 32768u && rw[0] < 32768u &&
            ((uint32_t)wsrc + (uint32_t)rw[0] <= 512u)) {
            const __m512i wp_sr0 = _mm512_set1_epi32((int32_t)((uint32_t)wsrc | ((uint32_t)rw[0] << 16)));
            const __m512i vw0    = _mm512_set1_epi32((int32_t)rw[0]);
            for (uint32_t y = 0; y < bh; ++y) {
                const uint16_t* srow = src + (ptrdiff_t)y * src_stride;
                const uint16_t* rrow = rp[0] + (ptrdiff_t)y * rs[0];
                uint16_t*       drow = dst + (ptrdiff_t)y * dst_stride;
                for (uint32_t x = 0; x < bw; x += 32u) {
                    const __m512i sv = _mm512_loadu_si512((const void*)(srow + x));
                    const __m512i rv = _mm512_loadu_si512((const void*)(rrow + x));
                    if (_mm512_test_epi16_mask(_mm512_or_si512(sv, rv), msb_mask) == 0) {
                        const __m512i slo = _mm512_srli_epi32(
                            _mm512_add_epi32(v128, _mm512_madd_epi16(_mm512_unpacklo_epi16(sv, rv), wp_sr0)), 8);
                        const __m512i shi = _mm512_srli_epi32(
                            _mm512_add_epi32(v128, _mm512_madd_epi16(_mm512_unpackhi_epi16(sv, rv), wp_sr0)), 8);
                        _mm512_storeu_si512((void*)(drow + x), _mm512_packus_epi32(slo, shi));
                    } else {
                        __m512i lo = _mm512_add_epi32(
                            v128, _mm512_mullo_epi32(_mm512_cvtepu16_epi32(_mm512_castsi512_si256(sv)), vwsrc));
                        lo = _mm512_add_epi32(
                            lo, _mm512_mullo_epi32(_mm512_cvtepu16_epi32(_mm512_castsi512_si256(rv)), vw0));
                        __m512i hi = _mm512_add_epi32(
                            v128, _mm512_mullo_epi32(_mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(sv, 1)), vwsrc));
                        hi = _mm512_add_epi32(
                            hi, _mm512_mullo_epi32(_mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(rv, 1)), vw0));
                        _mm256_storeu_si256((__m256i*)(void*)(drow + x),
                                            _mm512_cvtepi32_epi16(_mm512_srli_epi32(lo, 8)));
                        _mm256_storeu_si256((__m256i*)(void*)(drow + x + 16u),
                                            _mm512_cvtepi32_epi16(_mm512_srli_epi32(hi, 8)));
                    }
                }
            }
            return;
        }
        if (nz == 2u && (bw & 31u) == 0u && wsrc < 32768u && rw[0] < 32768u && rw[1] < 32768u &&
            ((uint32_t)wsrc + (uint32_t)rw[0] + (uint32_t)rw[1] <= 512u)) {
            const __m512i ones16 = _mm512_set1_epi16(1);
            const __m512i wp_s1  = _mm512_set1_epi32((int32_t)((uint32_t)wsrc | (128u << 16)));
            const __m512i wp_01  = _mm512_set1_epi32((int32_t)((uint32_t)rw[0] | ((uint32_t)rw[1] << 16)));
            const __m512i vw0    = _mm512_set1_epi32((int32_t)rw[0]);
            const __m512i vw1    = _mm512_set1_epi32((int32_t)rw[1]);
            for (uint32_t y = 0; y < bh; ++y) {
                const uint16_t* srow = src + (ptrdiff_t)y * src_stride;
                const uint16_t* r0r  = rp[0] + (ptrdiff_t)y * rs[0];
                const uint16_t* r1r  = rp[1] + (ptrdiff_t)y * rs[1];
                uint16_t*       drow = dst + (ptrdiff_t)y * dst_stride;
                for (uint32_t x = 0; x < bw; x += 32u) {
                    const __m512i sv = _mm512_loadu_si512((const void*)(srow + x));
                    const __m512i av = _mm512_loadu_si512((const void*)(r0r + x));
                    const __m512i bv = _mm512_loadu_si512((const void*)(r1r + x));
                    if (_mm512_test_epi16_mask(_mm512_or_si512(_mm512_or_si512(sv, av), bv), msb_mask) == 0) {
                        const __m512i slo = _mm512_srli_epi32(
                            _mm512_add_epi32(_mm512_madd_epi16(_mm512_unpacklo_epi16(sv, ones16), wp_s1),
                                             _mm512_madd_epi16(_mm512_unpacklo_epi16(av, bv), wp_01)),
                            8);
                        const __m512i shi = _mm512_srli_epi32(
                            _mm512_add_epi32(_mm512_madd_epi16(_mm512_unpackhi_epi16(sv, ones16), wp_s1),
                                             _mm512_madd_epi16(_mm512_unpackhi_epi16(av, bv), wp_01)),
                            8);
                        _mm512_storeu_si512((void*)(drow + x), _mm512_packus_epi32(slo, shi));
                    } else {
                        __m512i lo = _mm512_add_epi32(
                            v128, _mm512_mullo_epi32(_mm512_cvtepu16_epi32(_mm512_castsi512_si256(sv)), vwsrc));
                        lo = _mm512_add_epi32(
                            lo, _mm512_mullo_epi32(_mm512_cvtepu16_epi32(_mm512_castsi512_si256(av)), vw0));
                        lo = _mm512_add_epi32(
                            lo, _mm512_mullo_epi32(_mm512_cvtepu16_epi32(_mm512_castsi512_si256(bv)), vw1));
                        __m512i hi = _mm512_add_epi32(
                            v128, _mm512_mullo_epi32(_mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(sv, 1)), vwsrc));
                        hi = _mm512_add_epi32(
                            hi, _mm512_mullo_epi32(_mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(av, 1)), vw0));
                        hi = _mm512_add_epi32(
                            hi, _mm512_mullo_epi32(_mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(bv, 1)), vw1));
                        _mm256_storeu_si256((__m256i*)(void*)(drow + x),
                                            _mm512_cvtepi32_epi16(_mm512_srli_epi32(lo, 8)));
                        _mm256_storeu_si256((__m256i*)(void*)(drow + x + 16u),
                                            _mm512_cvtepi32_epi16(_mm512_srli_epi32(hi, 8)));
                    }
                }
            }
            return;
        }
        refs        = rp;
        ref_strides = rs;
        wrefs       = rw;
        n_refs      = nz;
    }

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
            _mm_storeu_si128((__m128i*)(void*)(drow + x), _mm256_cvtepi32_epi16(sum));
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
    for (; x + 16u <= w; x += 16u) {
        __m256i a  = _mm256_loadu_si256((const __m256i*)(const void*)(acc + x));
        __m256i v  = _mm256_min_epu16(_mm256_srli_epi16(_mm256_adds_epu16(a, _mm256_set1_epi16(16)), 5),
                                      _mm256_set1_epi16((int16_t)pmax));
        __m128i o8 = _mm_packus_epi16(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
        if (lim >= 0) {
            __m128i s8     = _mm_loadu_si128((const __m128i*)(const void*)(src + x));
            __m128i vl     = _mm256_castsi256_si128(vlim8);
            __m128i lo     = _mm_subs_epu8(s8, vl);
            __m128i hi     = _mm_min_epu8(_mm_adds_epu8(s8, vl), _mm256_castsi256_si128(vpmax8));
            o8             = _mm_min_epu8(_mm_max_epu8(o8, lo), hi);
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
    for (; x + 8u <= w; x += 8u) {
        __m256i a = _mm256_loadu_si256((const __m256i*)(const void*)(acc + x));
        __m256i v = _mm256_min_epu32(_mm256_srli_epi32(_mm256_add_epi32(a, _mm256_set1_epi32(16)), 5),
                                     _mm256_set1_epi32((int32_t)pmax));
        if (lim >= 0) {
            __m256i s  = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(const void*)(src + x)));
            __m256i vl = _mm256_set1_epi32(lim);
            __m256i lo = _mm256_max_epi32(_mm256_sub_epi32(s, vl), _mm256_setzero_si256());
            __m256i hi = _mm256_min_epi32(_mm256_add_epi32(s, vl), _mm256_set1_epi32((int32_t)pmax));
            v          = _mm256_min_epi32(_mm256_max_epi32(v, lo), hi);
        }
        __m128i lo16 = _mm256_castsi256_si128(v);
        __m128i hi16 = _mm256_extracti128_si256(v, 1);
        _mm_storeu_si128((__m128i*)(void*)(dst + x), _mm_packus_epi32(lo16, hi16));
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

void svt_mcd_simd_degrain_ov_u8_avx512(uint16_t* dst, int32_t dst_stride, const uint8_t* src, int32_t src_stride,
                                       const uint8_t* const* refs, const int32_t* ref_strides, uint32_t n_refs,
                                       uint16_t wsrc, const uint16_t* wrefs, const int16_t* win, int32_t win_stride,
                                       uint32_t bw, uint32_t bh) {
    if (bw < 32u) {
        svt_mcd_simd_degrain_ov_u8_avx2(
            dst, dst_stride, src, src_stride, refs, ref_strides, n_refs, wsrc, wrefs, win, win_stride, bw, bh);
        return;
    }
    const __m512i v128  = _mm512_set1_epi16(128);
    const __m512i vwsrc = _mm512_set1_epi16((int16_t)wsrc);
    for (uint32_t y = 0; y < bh; ++y) {
        uint16_t*      drow = dst + (ptrdiff_t)y * dst_stride;
        const uint8_t* srow = src + (ptrdiff_t)y * src_stride;
        const int16_t* wrow = win + (ptrdiff_t)y * win_stride;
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
                sum = _mm512_add_epi16(sum, _mm512_mullo_epi16(rv, _mm512_set1_epi16((int16_t)wrefs[r])));
            }
            const __m512i pix = _mm512_slli_epi16(_mm512_srli_epi16(sum, 8), 8);
            const __m512i w   = _mm512_slli_epi16(_mm512_loadu_si512((const void*)(wrow + x)), 2);
            const __m512i d   = _mm512_loadu_si512((const void*)(drow + x));
            _mm512_storeu_si512((void*)(drow + x), _mm512_adds_epu16(d, _mm512_mulhi_epu16(pix, w)));
        }
        for (; x + 16u <= bw; x += 16u) {
            __m256i sv  = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(const void*)(srow + x)));
            __m256i sum = _mm256_add_epi16(_mm256_set1_epi16(128), _mm256_mullo_epi16(sv, _mm256_set1_epi16((int16_t)wsrc)));
            for (uint32_t r = 0; r < n_refs; ++r) {
                if (!wrefs[r]) {
                    continue;
                }
                const uint8_t* rptr = refs[r] + (ptrdiff_t)y * ref_strides[r] + x;
                __m256i        rv   = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(const void*)rptr));
                sum = _mm256_add_epi16(sum, _mm256_mullo_epi16(rv, _mm256_set1_epi16((int16_t)wrefs[r])));
            }
            const __m256i pix = _mm256_slli_epi16(_mm256_srli_epi16(sum, 8), 8);
            const __m256i w   = _mm256_slli_epi16(_mm256_loadu_si256((const __m256i*)(const void*)(wrow + x)), 2);
            const __m256i d   = _mm256_loadu_si256((const __m256i*)(const void*)(drow + x));
            _mm256_storeu_si256((__m256i*)(void*)(drow + x), _mm256_adds_epu16(d, _mm256_mulhi_epu16(pix, w)));
        }
        for (; x < bw; ++x) {
            uint16_t sum = (uint16_t)(128u + (uint16_t)srow[x] * wsrc);
            for (uint32_t r = 0; r < n_refs; ++r) {
                if (wrefs[r]) {
                    sum = (uint16_t)(sum + (uint16_t)refs[r][(ptrdiff_t)y * ref_strides[r] + x] * wrefs[r]);
                }
            }
            const uint32_t pix = (uint32_t)(sum >> 8);
            drow[x]            = (uint16_t)(drow[x] + (uint16_t)((pix * (uint32_t)(uint16_t)wrow[x]) >> 6));
        }
    }
}

void svt_mcd_simd_degrain_ov_u16_avx512(uint32_t* dst, int32_t dst_stride, const uint16_t* src, int32_t src_stride,
                                        const uint16_t* const* refs, const int32_t* ref_strides, uint32_t n_refs,
                                        uint16_t wsrc, const uint16_t* wrefs, const int16_t* win, int32_t win_stride,
                                        uint32_t bw, uint32_t bh) {
    if (bw < 16u) {
        svt_mcd_simd_degrain_ov_u16_avx2(
            dst, dst_stride, src, src_stride, refs, ref_strides, n_refs, wsrc, wrefs, win, win_stride, bw, bh);
        return;
    }
    const __m512i v128  = _mm512_set1_epi32(128);
    const __m512i vwsrc = _mm512_set1_epi32((int32_t)wsrc);
    for (uint32_t y = 0; y < bh; ++y) {
        uint32_t*       drow = dst + (ptrdiff_t)y * dst_stride;
        const uint16_t* srow = src + (ptrdiff_t)y * src_stride;
        const int16_t*  wrow = win + (ptrdiff_t)y * win_stride;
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
                sum = _mm512_add_epi32(sum, _mm512_mullo_epi32(rv, _mm512_set1_epi32((int32_t)wrefs[r])));
            }
            const __m512i pix = _mm512_srli_epi32(sum, 8);
            const __m512i w   = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(const void*)(wrow + x)));
            const __m512i d   = _mm512_loadu_si512((const void*)(drow + x));
            _mm512_storeu_si512((void*)(drow + x),
                                _mm512_add_epi32(d, _mm512_srli_epi32(_mm512_mullo_epi32(pix, w), 6)));
        }
        for (; x + 8u <= bw; x += 8u) {
            __m256i sv  = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(const void*)(srow + x)));
            __m256i sum = _mm256_add_epi32(_mm256_set1_epi32(128), _mm256_mullo_epi32(sv, _mm256_set1_epi32((int32_t)wsrc)));
            for (uint32_t r = 0; r < n_refs; ++r) {
                if (!wrefs[r]) {
                    continue;
                }
                const uint16_t* rptr = refs[r] + (ptrdiff_t)y * ref_strides[r] + x;
                __m256i         rv   = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(const void*)rptr));
                sum = _mm256_add_epi32(sum, _mm256_mullo_epi32(rv, _mm256_set1_epi32((int32_t)wrefs[r])));
            }
            const __m256i pix = _mm256_srli_epi32(sum, 8);
            const __m256i w   = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(const void*)(wrow + x)));
            const __m256i d   = _mm256_loadu_si256((const __m256i*)(const void*)(drow + x));
            _mm256_storeu_si256((__m256i*)(void*)(drow + x),
                                _mm256_add_epi32(d, _mm256_srli_epi32(_mm256_mullo_epi32(pix, w), 6)));
        }
        for (; x < bw; ++x) {
            uint32_t sum = 128u + (uint32_t)srow[x] * wsrc;
            for (uint32_t r = 0; r < n_refs; ++r) {
                if (wrefs[r]) {
                    sum += (uint32_t)refs[r][(ptrdiff_t)y * ref_strides[r] + x] * wrefs[r];
                }
            }
            const uint32_t pix = sum >> 8;
            drow[x] += (pix * (uint32_t)(uint16_t)wrow[x]) >> 6;
        }
    }
}

void svt_mcd_simd_r2_accum_u8_cell4_avx512(const uint8_t* a, uint32_t sa_stride, const uint8_t* b, uint32_t sb_stride,
                                           uint32_t cw, uint32_t ch, uint64_t* out_sa, uint64_t* out_sb,
                                           uint64_t* out_sa2, uint64_t* out_sb2, uint64_t* out_sd2) {
    if (cw < 64u) {
        svt_mcd_simd_r2_accum_u8_cell4_avx2(
            a, sa_stride, b, sb_stride, cw, ch, out_sa, out_sb, out_sa2, out_sb2, out_sd2);
        return;
    }
    const __m512i z    = _mm512_setzero_si512();
    __m512i       vsa  = z;
    __m512i       vsb  = z;
    __m512i       vsa2 = z;
    __m512i       vsb2 = z;
    __m512i       vsd2 = z;
    uint64_t      tsa = 0, tsb = 0, tsa2 = 0, tsb2 = 0, tsd2 = 0;

    for (uint32_t y = 0; y < ch; ++y) {
        const uint8_t* ra = a + (size_t)y * sa_stride;
        const uint8_t* rb = b + (size_t)y * sb_stride;
        uint32_t       x  = 0;
        for (; x + 64u <= cw; x += 64u) {
            const __m512i va = _mm512_loadu_si512((const void*)(ra + x));
            const __m512i vb = _mm512_loadu_si512((const void*)(rb + x));
            vsa              = _mm512_add_epi64(vsa, _mm512_sad_epu8(va, z));
            vsb              = _mm512_add_epi64(vsb, _mm512_sad_epu8(vb, z));

            const __m512i a_lo = _mm512_unpacklo_epi8(va, z);
            const __m512i a_hi = _mm512_unpackhi_epi8(va, z);
            const __m512i b_lo = _mm512_unpacklo_epi8(vb, z);
            const __m512i b_hi = _mm512_unpackhi_epi8(vb, z);
            const __m512i d_lo = _mm512_sub_epi16(a_lo, b_lo);
            const __m512i d_hi = _mm512_sub_epi16(a_hi, b_hi);
            const __m512i s_a2 = _mm512_add_epi32(_mm512_madd_epi16(a_lo, a_lo), _mm512_madd_epi16(a_hi, a_hi));
            const __m512i s_b2 = _mm512_add_epi32(_mm512_madd_epi16(b_lo, b_lo), _mm512_madd_epi16(b_hi, b_hi));
            const __m512i s_d2 = _mm512_add_epi32(_mm512_madd_epi16(d_lo, d_lo), _mm512_madd_epi16(d_hi, d_hi));
            vsa2 = _mm512_add_epi64(vsa2, _mm512_add_epi64(_mm512_unpacklo_epi32(s_a2, z), _mm512_unpackhi_epi32(s_a2, z)));
            vsb2 = _mm512_add_epi64(vsb2, _mm512_add_epi64(_mm512_unpacklo_epi32(s_b2, z), _mm512_unpackhi_epi32(s_b2, z)));
            vsd2 = _mm512_add_epi64(vsd2, _mm512_add_epi64(_mm512_unpacklo_epi32(s_d2, z), _mm512_unpackhi_epi32(s_d2, z)));
        }
        if (x < cw) {
            uint64_t a0 = 0, b0 = 0, a20 = 0, b20 = 0, d20 = 0;
            svt_mcd_simd_r2_accum_u8_cell4_avx2(ra + x, sa_stride, rb + x, sb_stride, cw - x, 1u, &a0, &b0, &a20, &b20,
                                                &d20);
            tsa += a0;
            tsb += b0;
            tsa2 += a20;
            tsb2 += b20;
            tsd2 += d20;
        }
    }
    *out_sa  = tsa + (uint64_t)_mm512_reduce_add_epi64(vsa);
    *out_sb  = tsb + (uint64_t)_mm512_reduce_add_epi64(vsb);
    *out_sa2 = tsa2 + (uint64_t)_mm512_reduce_add_epi64(vsa2);
    *out_sb2 = tsb2 + (uint64_t)_mm512_reduce_add_epi64(vsb2);
    *out_sd2 = tsd2 + (uint64_t)_mm512_reduce_add_epi64(vsd2);
}

void svt_mcd_simd_r2_accum_u16_cell4_avx512(const uint16_t* a, uint32_t sa_stride, const uint16_t* b,
                                            uint32_t sb_stride, uint32_t cw, uint32_t ch, uint32_t pmax,
                                            uint64_t* out_sa, uint64_t* out_sb, uint64_t* out_sa2, uint64_t* out_sb2,
                                            uint64_t* out_sd2) {
    if (pmax > 8191u) {
        svt_mcd_simd_r2_accum_u16_cell4_c(
            a, sa_stride, b, sb_stride, cw, ch, pmax, out_sa, out_sb, out_sa2, out_sb2, out_sd2);
        return;
    }
    if (cw < 32u) {
        svt_mcd_simd_r2_accum_u16_cell4_avx2(
            a, sa_stride, b, sb_stride, cw, ch, pmax, out_sa, out_sb, out_sa2, out_sb2, out_sd2);
        return;
    }
    const __m512i z    = _mm512_setzero_si512();
    __m512i       vsa  = z;
    __m512i       vsb  = z;
    __m512i       vsa2 = z;
    __m512i       vsb2 = z;
    __m512i       vsd2 = z;
    uint64_t      tsa = 0, tsb = 0, tsa2 = 0, tsb2 = 0, tsd2 = 0;

    for (uint32_t y = 0; y < ch; ++y) {
        const uint16_t* ra = a + (size_t)y * sa_stride;
        const uint16_t* rb = b + (size_t)y * sb_stride;
        uint32_t        x  = 0;
        for (; x + 32u <= cw; x += 32u) {
            const __m512i va   = _mm512_loadu_si512((const void*)(ra + x));
            const __m512i vb   = _mm512_loadu_si512((const void*)(rb + x));
            const __m512i d    = _mm512_sub_epi16(va, vb);
            const __m512i a_lo = _mm512_unpacklo_epi16(va, z);
            const __m512i a_hi = _mm512_unpackhi_epi16(va, z);
            const __m512i b_lo = _mm512_unpacklo_epi16(vb, z);
            const __m512i b_hi = _mm512_unpackhi_epi16(vb, z);
            const __m512i s_a  = _mm512_add_epi32(a_lo, a_hi);
            const __m512i s_b  = _mm512_add_epi32(b_lo, b_hi);
            const __m512i s_a2 = _mm512_madd_epi16(va, va);
            const __m512i s_b2 = _mm512_madd_epi16(vb, vb);
            const __m512i s_d2 = _mm512_madd_epi16(d, d);
            vsa  = _mm512_add_epi64(vsa, _mm512_add_epi64(_mm512_unpacklo_epi32(s_a, z), _mm512_unpackhi_epi32(s_a, z)));
            vsb  = _mm512_add_epi64(vsb, _mm512_add_epi64(_mm512_unpacklo_epi32(s_b, z), _mm512_unpackhi_epi32(s_b, z)));
            vsa2 = _mm512_add_epi64(vsa2, _mm512_add_epi64(_mm512_unpacklo_epi32(s_a2, z), _mm512_unpackhi_epi32(s_a2, z)));
            vsb2 = _mm512_add_epi64(vsb2, _mm512_add_epi64(_mm512_unpacklo_epi32(s_b2, z), _mm512_unpackhi_epi32(s_b2, z)));
            vsd2 = _mm512_add_epi64(vsd2, _mm512_add_epi64(_mm512_unpacklo_epi32(s_d2, z), _mm512_unpackhi_epi32(s_d2, z)));
        }
        if (x < cw) {
            uint64_t a0 = 0, b0 = 0, a20 = 0, b20 = 0, d20 = 0;
            svt_mcd_simd_r2_accum_u16_cell4_avx2(ra + x, sa_stride, rb + x, sb_stride, cw - x, 1u, pmax, &a0, &b0, &a20,
                                                 &b20, &d20);
            tsa += a0;
            tsb += b0;
            tsa2 += a20;
            tsb2 += b20;
            tsd2 += d20;
        }
    }
    *out_sa  = tsa + (uint64_t)_mm512_reduce_add_epi64(vsa);
    *out_sb  = tsb + (uint64_t)_mm512_reduce_add_epi64(vsb);
    *out_sa2 = tsa2 + (uint64_t)_mm512_reduce_add_epi64(vsa2);
    *out_sb2 = tsb2 + (uint64_t)_mm512_reduce_add_epi64(vsb2);
    *out_sd2 = tsd2 + (uint64_t)_mm512_reduce_add_epi64(vsd2);
}

#endif /* EN_AVX512_SUPPORT */
