/*
 * Copyright (c) 2006, A.G.Balakhnin aka Fizick (MVTools)
 * Copyright (c) 2024-2026, Fredrik Mellbin (MVUtensils)
 * Copyright (c) 2026, Uranite
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 2 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA.
 */
// bit-identical to scalar reference in mc_denoise_pel.c

#include "definitions.h"

#if EN_AVX512_SUPPORT

#include <immintrin.h>
#include <string.h>

#include "mc_denoise.h"
#include "mc_denoise_simd.h"
#include "common_dsp_rtcd.h"

static inline uint32_t pel512_minu(uint32_t a, uint32_t b) {
    return a < b ? a : b;
}

static inline __m256i pack_epi16_to_epu8_avx512(__m512i v) {
    return _mm512_cvtusepi16_epi8(_mm512_max_epi16(v, _mm512_setzero_si512()));
}

// rfilter 0=simple 1=bilinear 2=cubic
void svt_mcd_simd_reduce_row_u8_avx512(const uint8_t* src, uint32_t sstride, uint32_t src_w, uint32_t src_h, uint32_t y,
                                       uint32_t w2, uint32_t h2, int32_t rfilter, uint8_t* dst, uint8_t* tmp) {
    const uint32_t y0 = pel512_minu(2u * y, src_h - 1u);
    const uint32_t y1 = pel512_minu(2u * y + 1u, src_h - 1u);
    const uint8_t* r0 = src + (size_t)y0 * sstride;
    const uint8_t* r1 = src + (size_t)y1 * sstride;

    if (rfilter == 0) {
        const __m512i ones = _mm512_set1_epi8(1);
        const __m512i two  = _mm512_set1_epi16(2);
        uint32_t      x    = 0;
        for (; x + 32u <= w2 && 2u * (x + 32u) <= src_w; x += 32u) {
            const __m512i a = _mm512_maddubs_epi16(_mm512_loadu_si512((const void*)(r0 + 2u * x)), ones);
            const __m512i b = _mm512_maddubs_epi16(_mm512_loadu_si512((const void*)(r1 + 2u * x)), ones);
            const __m512i s = _mm512_srli_epi16(_mm512_add_epi16(_mm512_add_epi16(a, b), two), 2);
            _mm256_storeu_si256((__m256i*)(void*)(dst + x), pack_epi16_to_epu8_avx512(s));
        }
        for (; x < w2; ++x) {
            const uint32_t x0 = pel512_minu(2u * x, src_w - 1u);
            const uint32_t x1 = pel512_minu(2u * x + 1u, src_w - 1u);
            dst[x]            = (uint8_t)(((uint32_t)r0[x0] + r0[x1] + r1[x0] + r1[x1] + 2u) >> 2);
        }
        return;
    }

    const uint32_t sw2 = w2 * 2u;
    if (rfilter == 1) {
        if (y == 0 || y + 1u >= h2) {
            uint32_t x = 0;
            for (; x + 64u <= src_w; x += 64u) {
                const __m512i a = _mm512_loadu_si512((const void*)(r0 + x));
                const __m512i b = _mm512_loadu_si512((const void*)(r1 + x));
                _mm512_storeu_si512((void*)(tmp + x), _mm512_avg_epu8(a, b));
            }
            for (; x < src_w; ++x) {
                tmp[x] = (uint8_t)(((uint32_t)r0[x] + r1[x] + 1u) >> 1);
            }
        } else {
            const uint8_t* rm1 = src + (size_t)(2u * y - 1u) * sstride;
            const uint8_t* r2  = src + (size_t)pel512_minu(2u * y + 2u, src_h - 1u) * sstride;
            const __m512i  c3  = _mm512_set1_epi16(3);
            const __m512i  c4  = _mm512_set1_epi16(4);
            uint32_t       x   = 0;
            for (; x + 32u <= src_w; x += 32u) {
                const __m512i a0 = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(const void*)(rm1 + x)));
                const __m512i a1 = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(const void*)(r0 + x)));
                const __m512i a2 = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(const void*)(r1 + x)));
                const __m512i a3 = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(const void*)(r2 + x)));
                const __m512i s  = _mm512_add_epi16(_mm512_add_epi16(a0, a3),
                                                    _mm512_mullo_epi16(_mm512_add_epi16(a1, a2), c3));
                const __m512i v  = _mm512_srli_epi16(_mm512_add_epi16(s, c4), 3);
                _mm256_storeu_si256((__m256i*)(void*)(tmp + x), pack_epi16_to_epu8_avx512(v));
            }
            for (; x < src_w; ++x) {
                const uint32_t v = (uint32_t)rm1[x] + 3u * ((uint32_t)r0[x] + r1[x]) + r2[x];
                tmp[x]           = (uint8_t)((v + 4u) >> 3);
            }
        }
        for (uint32_t x = src_w; x < sw2; ++x) {
            tmp[x] = tmp[src_w - 1u];
        }
        dst[0]            = (uint8_t)(((uint32_t)tmp[0] + tmp[1] + 1u) >> 1);
        uint32_t      x   = 1u;
        const __m512i wlo = _mm512_set1_epi16(0x0301);
        const __m512i whi = _mm512_set1_epi16(0x0103);
        const __m512i c4  = _mm512_set1_epi16(4);
        for (; x + 32u < w2; x += 32u) {
            const __m512i v0 = _mm512_maddubs_epi16(_mm512_loadu_si512((const void*)(tmp + 2u * x - 1u)), wlo);
            const __m512i v1 = _mm512_maddubs_epi16(_mm512_loadu_si512((const void*)(tmp + 2u * x + 1u)), whi);
            const __m512i s  = _mm512_srli_epi16(_mm512_add_epi16(_mm512_add_epi16(v0, v1), c4), 3);
            _mm256_storeu_si256((__m256i*)(void*)(dst + x), pack_epi16_to_epu8_avx512(s));
        }
        for (; x + 1u < w2; ++x) {
            const uint32_t v = (uint32_t)tmp[2u * x - 1u] + 3u * ((uint32_t)tmp[2u * x] + tmp[2u * x + 1u]) +
                tmp[2u * x + 2u];
            dst[x] = (uint8_t)((v + 4u) >> 3);
        }
        if (w2 > 1u) {
            const uint32_t last = (w2 - 1u) * 2u;
            dst[w2 - 1u]        = (uint8_t)(((uint32_t)tmp[last] + tmp[last + 1u] + 1u) >> 1);
        }
        return;
    }

    if (y == 0 || y + 1u >= h2) {
        uint32_t x = 0;
        for (; x + 64u <= src_w; x += 64u) {
            const __m512i a = _mm512_loadu_si512((const void*)(r0 + x));
            const __m512i b = _mm512_loadu_si512((const void*)(r1 + x));
            _mm512_storeu_si512((void*)(tmp + x), _mm512_avg_epu8(a, b));
        }
        for (; x < src_w; ++x) {
            tmp[x] = (uint8_t)(((uint32_t)r0[x] + r1[x] + 1u) >> 1);
        }
    } else {
        const uint8_t* rm2 = src + (size_t)(2u * y - 2u) * sstride;
        const uint8_t* rm1 = src + (size_t)(2u * y - 1u) * sstride;
        const uint8_t* r2  = src + (size_t)pel512_minu(2u * y + 2u, src_h - 1u) * sstride;
        const uint8_t* r3  = src + (size_t)pel512_minu(2u * y + 3u, src_h - 1u) * sstride;
        const __m512i  c5  = _mm512_set1_epi16(5);
        const __m512i  c10 = _mm512_set1_epi16(10);
        const __m512i  c16 = _mm512_set1_epi16(16);
        uint32_t       x   = 0;
        for (; x + 32u <= src_w; x += 32u) {
            const __m512i a0 = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(const void*)(rm2 + x)));
            const __m512i a1 = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(const void*)(rm1 + x)));
            const __m512i a2 = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(const void*)(r0 + x)));
            const __m512i a3 = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(const void*)(r1 + x)));
            const __m512i a4 = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(const void*)(r2 + x)));
            const __m512i a5 = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(const void*)(r3 + x)));
            const __m512i s  = _mm512_add_epi16(
                _mm512_add_epi16(_mm512_add_epi16(a0, a5), _mm512_mullo_epi16(_mm512_add_epi16(a1, a4), c5)),
                _mm512_mullo_epi16(_mm512_add_epi16(a2, a3), c10));
            const __m512i v = _mm512_srli_epi16(_mm512_add_epi16(s, c16), 5);
            _mm256_storeu_si256((__m256i*)(void*)(tmp + x), pack_epi16_to_epu8_avx512(v));
        }
        for (; x < src_w; ++x) {
            const uint32_t v = (uint32_t)rm2[x] + r3[x] + 5u * ((uint32_t)rm1[x] + r2[x]) +
                10u * ((uint32_t)r0[x] + r1[x]);
            tmp[x] = (uint8_t)((v + 16u) >> 5);
        }
    }
    for (uint32_t x = src_w; x < sw2; ++x) {
        tmp[x] = tmp[src_w - 1u];
    }
    dst[0]            = (uint8_t)(((uint32_t)tmp[0] + tmp[1] + 1u) >> 1);
    uint32_t      x   = 1u;
    const __m512i w0  = _mm512_set1_epi16(0x0501);
    const __m512i w1  = _mm512_set1_epi16(0x0A0A);
    const __m512i w2v = _mm512_set1_epi16(0x0105);
    const __m512i c16 = _mm512_set1_epi16(16);
    for (; x + 32u < w2; x += 32u) {
        const __m512i v0 = _mm512_maddubs_epi16(_mm512_loadu_si512((const void*)(tmp + 2u * x - 2u)), w0);
        const __m512i v1 = _mm512_maddubs_epi16(_mm512_loadu_si512((const void*)(tmp + 2u * x)), w1);
        const __m512i v2 = _mm512_maddubs_epi16(_mm512_loadu_si512((const void*)(tmp + 2u * x + 2u)), w2v);
        const __m512i s  = _mm512_srli_epi16(_mm512_add_epi16(_mm512_add_epi16(_mm512_add_epi16(v0, v1), v2), c16), 5);
        _mm256_storeu_si256((__m256i*)(void*)(dst + x), pack_epi16_to_epu8_avx512(s));
    }
    for (; x + 1u < w2; ++x) {
        const uint32_t v = (uint32_t)tmp[2u * x - 2u] + tmp[2u * x + 3u] +
            5u * ((uint32_t)tmp[2u * x - 1u] + tmp[2u * x + 2u]) + 10u * ((uint32_t)tmp[2u * x] + tmp[2u * x + 1u]);
        dst[x] = (uint8_t)((v + 16u) >> 5);
    }
    if (w2 > 1u) {
        const uint32_t last = (w2 - 1u) * 2u;
        dst[w2 - 1u]        = (uint8_t)(((uint32_t)tmp[last] + tmp[last + 1u] + 1u) >> 1);
    }
}

void svt_mcd_simd_reduce_row_u16_avx512(const uint16_t* src, uint32_t sstride, uint32_t src_w, uint32_t src_h,
                                        uint32_t y, uint32_t w2, uint32_t h2, int32_t rfilter, uint16_t* dst,
                                        uint16_t* tmp) {
    const uint32_t  y0     = pel512_minu(2u * y, src_h - 1u);
    const uint32_t  y1     = pel512_minu(2u * y + 1u, src_h - 1u);
    const uint16_t* r0     = src + (size_t)y0 * sstride;
    const uint16_t* r1     = src + (size_t)y1 * sstride;
    const __m512i   mask16 = _mm512_set1_epi32(0xFFFF);

    if (rfilter == 0) {
        const __m512i c2 = _mm512_set1_epi32(2);
        uint32_t      x  = 0;
        for (; x + 16u <= w2 && 2u * (x + 16u) <= src_w; x += 16u) {
            const __m512i v0  = _mm512_loadu_si512((const void*)(r0 + 2u * x));
            const __m512i v1  = _mm512_loadu_si512((const void*)(r1 + 2u * x));
            const __m512i s0  = _mm512_add_epi32(_mm512_and_si512(v0, mask16), _mm512_srli_epi32(v0, 16));
            const __m512i s1  = _mm512_add_epi32(_mm512_and_si512(v1, mask16), _mm512_srli_epi32(v1, 16));
            const __m512i res = _mm512_srli_epi32(_mm512_add_epi32(_mm512_add_epi32(s0, s1), c2), 2);
            _mm256_storeu_si256((__m256i*)(void*)(dst + x), _mm512_cvtepi32_epi16(res));
        }
        for (; x < w2; ++x) {
            const uint32_t x0 = pel512_minu(2u * x, src_w - 1u);
            const uint32_t x1 = pel512_minu(2u * x + 1u, src_w - 1u);
            dst[x]            = (uint16_t)(((uint32_t)r0[x0] + r0[x1] + r1[x0] + r1[x1] + 2u) >> 2);
        }
        return;
    }

    const uint32_t sw2 = w2 * 2u;
    if (rfilter == 1) {
        if (y == 0 || y + 1u >= h2) {
            uint32_t x = 0;
            for (; x + 32u <= src_w; x += 32u) {
                const __m512i a = _mm512_loadu_si512((const void*)(r0 + x));
                const __m512i b = _mm512_loadu_si512((const void*)(r1 + x));
                _mm512_storeu_si512((void*)(tmp + x), _mm512_avg_epu16(a, b));
            }
            for (; x < src_w; ++x) {
                tmp[x] = (uint16_t)(((uint32_t)r0[x] + r1[x] + 1u) >> 1);
            }
        } else {
            const uint16_t* rm1 = src + (size_t)(2u * y - 1u) * sstride;
            const uint16_t* r2  = src + (size_t)pel512_minu(2u * y + 2u, src_h - 1u) * sstride;
            const __m512i   c3  = _mm512_set1_epi32(3);
            const __m512i   c4  = _mm512_set1_epi32(4);
            uint32_t        x   = 0;
            for (; x + 16u <= src_w; x += 16u) {
                const __m512i a0 = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(const void*)(rm1 + x)));
                const __m512i a1 = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(const void*)(r0 + x)));
                const __m512i a2 = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(const void*)(r1 + x)));
                const __m512i a3 = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(const void*)(r2 + x)));
                const __m512i s  = _mm512_add_epi32(_mm512_add_epi32(a0, a3),
                                                    _mm512_mullo_epi32(_mm512_add_epi32(a1, a2), c3));
                const __m512i v  = _mm512_srli_epi32(_mm512_add_epi32(s, c4), 3);
                _mm256_storeu_si256((__m256i*)(void*)(tmp + x), _mm512_cvtepi32_epi16(v));
            }
            for (; x < src_w; ++x) {
                const uint32_t v = (uint32_t)rm1[x] + 3u * ((uint32_t)r0[x] + r1[x]) + r2[x];
                tmp[x]           = (uint16_t)((v + 4u) >> 3);
            }
        }
        for (uint32_t x = src_w; x < sw2; ++x) {
            tmp[x] = tmp[src_w - 1u];
        }
        dst[0]           = (uint16_t)(((uint32_t)tmp[0] + tmp[1] + 1u) >> 1);
        uint32_t      x  = 1u;
        const __m512i c3 = _mm512_set1_epi32(3);
        const __m512i c4 = _mm512_set1_epi32(4);
        for (; x + 16u < w2; x += 16u) {
            const __m512i vl = _mm512_loadu_si512((const void*)(tmp + 2u * x - 1u));
            const __m512i vh = _mm512_loadu_si512((const void*)(tmp + 2u * x + 1u));
            const __m512i t0 = _mm512_and_si512(vl, mask16);
            const __m512i t1 = _mm512_srli_epi32(vl, 16);
            const __m512i t2 = _mm512_and_si512(vh, mask16);
            const __m512i t3 = _mm512_srli_epi32(vh, 16);
            const __m512i s  = _mm512_add_epi32(_mm512_add_epi32(t0, t3),
                                                _mm512_mullo_epi32(_mm512_add_epi32(t1, t2), c3));
            const __m512i v  = _mm512_srli_epi32(_mm512_add_epi32(s, c4), 3);
            _mm256_storeu_si256((__m256i*)(void*)(dst + x), _mm512_cvtepi32_epi16(v));
        }
        for (; x + 1u < w2; ++x) {
            const uint32_t v = (uint32_t)tmp[2u * x - 1u] + 3u * ((uint32_t)tmp[2u * x] + tmp[2u * x + 1u]) +
                tmp[2u * x + 2u];
            dst[x] = (uint16_t)((v + 4u) >> 3);
        }
        if (w2 > 1u) {
            const uint32_t last = (w2 - 1u) * 2u;
            dst[w2 - 1u]        = (uint16_t)(((uint32_t)tmp[last] + tmp[last + 1u] + 1u) >> 1);
        }
        return;
    }

    if (y == 0 || y + 1u >= h2) {
        uint32_t x = 0;
        for (; x + 32u <= src_w; x += 32u) {
            const __m512i a = _mm512_loadu_si512((const void*)(r0 + x));
            const __m512i b = _mm512_loadu_si512((const void*)(r1 + x));
            _mm512_storeu_si512((void*)(tmp + x), _mm512_avg_epu16(a, b));
        }
        for (; x < src_w; ++x) {
            tmp[x] = (uint16_t)(((uint32_t)r0[x] + r1[x] + 1u) >> 1);
        }
    } else {
        const uint16_t* rm2 = src + (size_t)(2u * y - 2u) * sstride;
        const uint16_t* rm1 = src + (size_t)(2u * y - 1u) * sstride;
        const uint16_t* r2  = src + (size_t)pel512_minu(2u * y + 2u, src_h - 1u) * sstride;
        const uint16_t* r3  = src + (size_t)pel512_minu(2u * y + 3u, src_h - 1u) * sstride;
        const __m512i   c5  = _mm512_set1_epi32(5);
        const __m512i   c10 = _mm512_set1_epi32(10);
        const __m512i   c16 = _mm512_set1_epi32(16);
        uint32_t        x   = 0;
        for (; x + 16u <= src_w; x += 16u) {
            const __m512i a0 = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(const void*)(rm2 + x)));
            const __m512i a1 = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(const void*)(rm1 + x)));
            const __m512i a2 = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(const void*)(r0 + x)));
            const __m512i a3 = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(const void*)(r1 + x)));
            const __m512i a4 = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(const void*)(r2 + x)));
            const __m512i a5 = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(const void*)(r3 + x)));
            const __m512i s  = _mm512_add_epi32(
                _mm512_add_epi32(_mm512_add_epi32(a0, a5), _mm512_mullo_epi32(_mm512_add_epi32(a1, a4), c5)),
                _mm512_mullo_epi32(_mm512_add_epi32(a2, a3), c10));
            const __m512i v = _mm512_srli_epi32(_mm512_add_epi32(s, c16), 5);
            _mm256_storeu_si256((__m256i*)(void*)(tmp + x), _mm512_cvtepi32_epi16(v));
        }
        for (; x < src_w; ++x) {
            const uint32_t v = (uint32_t)rm2[x] + r3[x] + 5u * ((uint32_t)rm1[x] + r2[x]) +
                10u * ((uint32_t)r0[x] + r1[x]);
            tmp[x] = (uint16_t)((v + 16u) >> 5);
        }
    }
    for (uint32_t x = src_w; x < sw2; ++x) {
        tmp[x] = tmp[src_w - 1u];
    }
    dst[0]            = (uint16_t)(((uint32_t)tmp[0] + tmp[1] + 1u) >> 1);
    uint32_t      x   = 1u;
    const __m512i c5  = _mm512_set1_epi32(5);
    const __m512i c10 = _mm512_set1_epi32(10);
    const __m512i c16 = _mm512_set1_epi32(16);
    for (; x + 16u < w2; x += 16u) {
        const __m512i p0 = _mm512_loadu_si512((const void*)(tmp + 2u * x - 2u));
        const __m512i p1 = _mm512_loadu_si512((const void*)(tmp + 2u * x));
        const __m512i p2 = _mm512_loadu_si512((const void*)(tmp + 2u * x + 2u));
        const __m512i t0 = _mm512_and_si512(p0, mask16);
        const __m512i t1 = _mm512_srli_epi32(p0, 16);
        const __m512i t2 = _mm512_and_si512(p1, mask16);
        const __m512i t3 = _mm512_srli_epi32(p1, 16);
        const __m512i t4 = _mm512_and_si512(p2, mask16);
        const __m512i t5 = _mm512_srli_epi32(p2, 16);
        const __m512i s  = _mm512_add_epi32(
            _mm512_add_epi32(_mm512_add_epi32(t0, t5), _mm512_mullo_epi32(_mm512_add_epi32(t1, t4), c5)),
            _mm512_mullo_epi32(_mm512_add_epi32(t2, t3), c10));
        const __m512i v = _mm512_srli_epi32(_mm512_add_epi32(s, c16), 5);
        _mm256_storeu_si256((__m256i*)(void*)(dst + x), _mm512_cvtepi32_epi16(v));
    }
    for (; x + 1u < w2; ++x) {
        const uint32_t v = (uint32_t)tmp[2u * x - 2u] + tmp[2u * x + 3u] +
            5u * ((uint32_t)tmp[2u * x - 1u] + tmp[2u * x + 2u]) + 10u * ((uint32_t)tmp[2u * x] + tmp[2u * x + 1u]);
        dst[x] = (uint16_t)((v + 16u) >> 5);
    }
    if (w2 > 1u) {
        const uint32_t last = (w2 - 1u) * 2u;
        dst[w2 - 1u]        = (uint16_t)(((uint32_t)tmp[last] + tmp[last + 1u] + 1u) >> 1);
    }
}

// sharp 0=bilinear 1=bicubic 2=wiener

void svt_mcd_simd_pel_refine_u8_avx512(const uint8_t* src, uint32_t sstride, uint32_t tw, uint32_t th, uint8_t* dst,
                                       uint32_t dstride, uint32_t maxval, int32_t mode) {
    const int32_t imax = (int32_t)maxval;
    if (maxval < 255u) {
        svt_mcd_simd_pel_refine_u8_c(src, sstride, tw, th, dst, dstride, maxval, mode);
        return;
    }

    switch (mode) {
    case MCD_PEL_BILIN_H:
        for (uint32_t y = 0; y < th; ++y) {
            const uint8_t* s = src + (size_t)y * sstride;
            uint8_t*       d = dst + (size_t)y * dstride;
            uint32_t       x = 0;
            for (; x + 64u < tw; x += 64u) {
                const __m512i a = _mm512_loadu_si512((const void*)(s + x));
                const __m512i b = _mm512_loadu_si512((const void*)(s + x + 1u));
                _mm512_storeu_si512((void*)(d + x), _mm512_avg_epu8(a, b));
            }
            for (; x + 1u < tw; ++x) {
                d[x] = (uint8_t)(((uint32_t)s[x] + s[x + 1u] + 1u) >> 1);
            }
            d[tw - 1u] = s[tw - 1u];
        }
        break;
    case MCD_PEL_BILIN_V:
        for (uint32_t y = 0; y + 1u < th; ++y) {
            const uint8_t* s0 = src + (size_t)y * sstride;
            const uint8_t* s1 = src + (size_t)(y + 1u) * sstride;
            uint8_t*       d  = dst + (size_t)y * dstride;
            uint32_t       x  = 0;
            for (; x + 64u <= tw; x += 64u) {
                const __m512i a = _mm512_loadu_si512((const void*)(s0 + x));
                const __m512i b = _mm512_loadu_si512((const void*)(s1 + x));
                _mm512_storeu_si512((void*)(d + x), _mm512_avg_epu8(a, b));
            }
            for (; x < tw; ++x) {
                d[x] = (uint8_t)(((uint32_t)s0[x] + s1[x] + 1u) >> 1);
            }
        }
        memcpy(dst + (size_t)(th - 1u) * dstride, src + (size_t)(th - 1u) * sstride, tw);
        break;
    case MCD_PEL_BILIN_D: {
        const __m512i c2 = _mm512_set1_epi16(2);
        for (uint32_t y = 0; y + 1u < th; ++y) {
            const uint8_t* s0 = src + (size_t)y * sstride;
            const uint8_t* s1 = src + (size_t)(y + 1u) * sstride;
            uint8_t*       d  = dst + (size_t)y * dstride;
            uint32_t       x  = 0;
            for (; x + 32u < tw; x += 32u) {
                const __m512i a0 = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(const void*)(s0 + x)));
                const __m512i a1 = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(const void*)(s0 + x + 1u)));
                const __m512i b0 = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(const void*)(s1 + x)));
                const __m512i b1 = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(const void*)(s1 + x + 1u)));
                const __m512i s  = _mm512_srli_epi16(
                    _mm512_add_epi16(_mm512_add_epi16(_mm512_add_epi16(a0, a1), _mm512_add_epi16(b0, b1)), c2), 2);
                _mm256_storeu_si256((__m256i*)(void*)(d + x), pack_epi16_to_epu8_avx512(s));
            }
            for (; x + 1u < tw; ++x) {
                d[x] = (uint8_t)(((uint32_t)s0[x] + s0[x + 1u] + s1[x] + s1[x + 1u] + 2u) >> 2);
            }
            d[tw - 1u] = (uint8_t)(((uint32_t)s0[tw - 1u] + s1[tw - 1u] + 1u) >> 1);
        }
        {
            const uint8_t* s0 = src + (size_t)(th - 1u) * sstride;
            uint8_t*       d  = dst + (size_t)(th - 1u) * dstride;
            for (uint32_t x = 0; x + 1u < tw; ++x) {
                d[x] = (uint8_t)(((uint32_t)s0[x] + s0[x + 1u] + 1u) >> 1);
            }
            d[tw - 1u] = s0[tw - 1u];
        }
        break;
    }
    case MCD_PEL_BICUB_H: {
        const __m512i c9 = _mm512_set1_epi16(9);
        const __m512i c8 = _mm512_set1_epi16(8);
        for (uint32_t y = 0; y < th; ++y) {
            const uint8_t* s = src + (size_t)y * sstride;
            uint8_t*       d = dst + (size_t)y * dstride;
            if (tw <= 4u) {
                for (uint32_t x = 0; x + 1u < tw; ++x) {
                    d[x] = (uint8_t)(((uint32_t)s[x] + s[x + 1u] + 1u) >> 1);
                }
                d[tw - 1u] = s[tw - 1u];
            } else {
                d[0]       = (uint8_t)(((uint32_t)s[0] + s[1] + 1u) >> 1);
                uint32_t x = 1u;
                for (; x + 32u <= tw - 3u; x += 32u) {
                    const __m512i s0 = _mm512_cvtepu8_epi16(
                        _mm256_loadu_si256((const __m256i*)(const void*)(s + x - 1u)));
                    const __m512i s1 = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(const void*)(s + x)));
                    const __m512i s2 = _mm512_cvtepu8_epi16(
                        _mm256_loadu_si256((const __m256i*)(const void*)(s + x + 1u)));
                    const __m512i s3 = _mm512_cvtepu8_epi16(
                        _mm256_loadu_si256((const __m256i*)(const void*)(s + x + 2u)));
                    const __m512i t = _mm512_sub_epi16(_mm512_mullo_epi16(_mm512_add_epi16(s1, s2), c9),
                                                       _mm512_add_epi16(s0, s3));
                    const __m512i v = _mm512_srai_epi16(_mm512_add_epi16(t, c8), 4);
                    _mm256_storeu_si256((__m256i*)(void*)(d + x), pack_epi16_to_epu8_avx512(v));
                }
                for (; x < tw - 3u; ++x) {
                    const int32_t v = (-(int32_t)s[x - 1u] - (int32_t)s[x + 2u] +
                                       9 * ((int32_t)s[x] + (int32_t)s[x + 1u]) + 8) >>
                        4;
                    d[x] = (uint8_t)mcd_simd_clampi(v, 0, imax);
                }
                for (; x + 1u < tw; ++x) {
                    d[x] = (uint8_t)(((uint32_t)s[x] + s[x + 1u] + 1u) >> 1);
                }
                d[tw - 1u] = s[tw - 1u];
            }
        }
        break;
    }
    case MCD_PEL_BICUB_V: {
        const __m512i c9 = _mm512_set1_epi16(9);
        const __m512i c8 = _mm512_set1_epi16(8);
        for (uint32_t y = 0; y < th; ++y) {
            uint8_t* d = dst + (size_t)y * dstride;
            if (y + 1u == th) {
                memcpy(d, src + (size_t)y * sstride, tw);
            } else if (y < 1u || y + 3u >= th) {
                const uint8_t* s0 = src + (size_t)y * sstride;
                const uint8_t* s1 = src + (size_t)(y + 1u) * sstride;
                uint32_t       x  = 0;
                for (; x + 64u <= tw; x += 64u) {
                    const __m512i a = _mm512_loadu_si512((const void*)(s0 + x));
                    const __m512i b = _mm512_loadu_si512((const void*)(s1 + x));
                    _mm512_storeu_si512((void*)(d + x), _mm512_avg_epu8(a, b));
                }
                for (; x < tw; ++x) {
                    d[x] = (uint8_t)(((uint32_t)s0[x] + s1[x] + 1u) >> 1);
                }
            } else {
                const uint8_t* r0 = src + (size_t)(y - 1u) * sstride;
                const uint8_t* r1 = src + (size_t)y * sstride;
                const uint8_t* r2 = src + (size_t)(y + 1u) * sstride;
                const uint8_t* r3 = src + (size_t)(y + 2u) * sstride;
                uint32_t       x  = 0;
                for (; x + 32u <= tw; x += 32u) {
                    const __m512i s0 = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(const void*)(r0 + x)));
                    const __m512i s1 = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(const void*)(r1 + x)));
                    const __m512i s2 = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(const void*)(r2 + x)));
                    const __m512i s3 = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(const void*)(r3 + x)));
                    const __m512i t  = _mm512_sub_epi16(_mm512_mullo_epi16(_mm512_add_epi16(s1, s2), c9),
                                                        _mm512_add_epi16(s0, s3));
                    const __m512i v  = _mm512_srai_epi16(_mm512_add_epi16(t, c8), 4);
                    _mm256_storeu_si256((__m256i*)(void*)(d + x), pack_epi16_to_epu8_avx512(v));
                }
                for (; x < tw; ++x) {
                    const int32_t v = (-(int32_t)r0[x] - (int32_t)r3[x] + 9 * ((int32_t)r1[x] + (int32_t)r2[x]) + 8) >>
                        4;
                    d[x] = (uint8_t)mcd_simd_clampi(v, 0, imax);
                }
            }
        }
        break;
    }
    case MCD_PEL_WIENER_H: {
        const __m512i c20 = _mm512_set1_epi16(20);
        const __m512i cm5 = _mm512_set1_epi16(-5);
        const __m512i c16 = _mm512_set1_epi16(16);
        for (uint32_t y = 0; y < th; ++y) {
            const uint8_t* s = src + (size_t)y * sstride;
            uint8_t*       d = dst + (size_t)y * dstride;
            if (tw <= 6u) {
                for (uint32_t x = 0; x + 1u < tw; ++x) {
                    d[x] = (uint8_t)(((uint32_t)s[x] + s[x + 1u] + 1u) >> 1);
                }
                d[tw - 1u] = s[tw - 1u];
            } else {
                d[0]       = (uint8_t)(((uint32_t)s[0] + s[1] + 1u) >> 1);
                d[1]       = (uint8_t)(((uint32_t)s[1] + s[2] + 1u) >> 1);
                uint32_t x = 2u;
                for (; x + 32u <= tw - 4u; x += 32u) {
                    const __m512i s0 = _mm512_cvtepu8_epi16(
                        _mm256_loadu_si256((const __m256i*)(const void*)(s + x - 2u)));
                    const __m512i s1 = _mm512_cvtepu8_epi16(
                        _mm256_loadu_si256((const __m256i*)(const void*)(s + x - 1u)));
                    const __m512i s2 = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(const void*)(s + x)));
                    const __m512i s3 = _mm512_cvtepu8_epi16(
                        _mm256_loadu_si256((const __m256i*)(const void*)(s + x + 1u)));
                    const __m512i s4 = _mm512_cvtepu8_epi16(
                        _mm256_loadu_si256((const __m256i*)(const void*)(s + x + 2u)));
                    const __m512i s5 = _mm512_cvtepu8_epi16(
                        _mm256_loadu_si256((const __m256i*)(const void*)(s + x + 3u)));
                    const __m512i t = _mm512_add_epi16(
                        _mm512_add_epi16(_mm512_add_epi16(s0, s5), _mm512_mullo_epi16(_mm512_add_epi16(s2, s3), c20)),
                        _mm512_mullo_epi16(_mm512_add_epi16(s1, s4), cm5));
                    const __m512i v = _mm512_srai_epi16(_mm512_add_epi16(t, c16), 5);
                    _mm256_storeu_si256((__m256i*)(void*)(d + x), pack_epi16_to_epu8_avx512(v));
                }
                for (; x < tw - 4u; ++x) {
                    const int32_t v = ((int32_t)s[x - 2u] - 5 * (int32_t)s[x - 1u] +
                                       20 * ((int32_t)s[x] + (int32_t)s[x + 1u]) - 5 * (int32_t)s[x + 2u] +
                                       (int32_t)s[x + 3u] + 16) >>
                        5;
                    d[x] = (uint8_t)mcd_simd_clampi(v, 0, imax);
                }
                for (; x + 1u < tw; ++x) {
                    d[x] = (uint8_t)(((uint32_t)s[x] + s[x + 1u] + 1u) >> 1);
                }
                d[tw - 1u] = s[tw - 1u];
            }
        }
        break;
    }
    case MCD_PEL_WIENER_V:
    default: {
        const __m512i c20 = _mm512_set1_epi16(20);
        const __m512i cm5 = _mm512_set1_epi16(-5);
        const __m512i c16 = _mm512_set1_epi16(16);
        for (uint32_t y = 0; y < th; ++y) {
            uint8_t* d = dst + (size_t)y * dstride;
            if (y + 1u == th) {
                memcpy(d, src + (size_t)y * sstride, tw);
            } else if (y < 2u || y + 4u >= th) {
                const uint8_t* s0 = src + (size_t)y * sstride;
                const uint8_t* s1 = src + (size_t)(y + 1u) * sstride;
                uint32_t       x  = 0;
                for (; x + 64u <= tw; x += 64u) {
                    const __m512i a = _mm512_loadu_si512((const void*)(s0 + x));
                    const __m512i b = _mm512_loadu_si512((const void*)(s1 + x));
                    _mm512_storeu_si512((void*)(d + x), _mm512_avg_epu8(a, b));
                }
                for (; x < tw; ++x) {
                    d[x] = (uint8_t)(((uint32_t)s0[x] + s1[x] + 1u) >> 1);
                }
            } else {
                const uint8_t* r0 = src + (size_t)(y - 2u) * sstride;
                const uint8_t* r1 = src + (size_t)(y - 1u) * sstride;
                const uint8_t* r2 = src + (size_t)y * sstride;
                const uint8_t* r3 = src + (size_t)(y + 1u) * sstride;
                const uint8_t* r4 = src + (size_t)(y + 2u) * sstride;
                const uint8_t* r5 = src + (size_t)(y + 3u) * sstride;
                uint32_t       x  = 0;
                for (; x + 32u <= tw; x += 32u) {
                    const __m512i s0 = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(const void*)(r0 + x)));
                    const __m512i s1 = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(const void*)(r1 + x)));
                    const __m512i s2 = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(const void*)(r2 + x)));
                    const __m512i s3 = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(const void*)(r3 + x)));
                    const __m512i s4 = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(const void*)(r4 + x)));
                    const __m512i s5 = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(const void*)(r5 + x)));
                    const __m512i t  = _mm512_add_epi16(
                        _mm512_add_epi16(_mm512_add_epi16(s0, s5), _mm512_mullo_epi16(_mm512_add_epi16(s2, s3), c20)),
                        _mm512_mullo_epi16(_mm512_add_epi16(s1, s4), cm5));
                    const __m512i v = _mm512_srai_epi16(_mm512_add_epi16(t, c16), 5);
                    _mm256_storeu_si256((__m256i*)(void*)(d + x), pack_epi16_to_epu8_avx512(v));
                }
                for (; x < tw; ++x) {
                    const int32_t v = ((int32_t)r0[x] - 5 * (int32_t)r1[x] + 20 * (int32_t)r2[x] + 20 * (int32_t)r3[x] -
                                       5 * (int32_t)r4[x] + (int32_t)r5[x] + 16) >>
                        5;
                    d[x] = (uint8_t)mcd_simd_clampi(v, 0, imax);
                }
            }
        }
        break;
    }
    }
}

void svt_mcd_simd_pel_refine_u16_avx512(const uint16_t* src, uint32_t sstride, uint32_t tw, uint32_t th, uint16_t* dst,
                                        uint32_t dstride, uint32_t maxval, int32_t mode) {
    const int32_t imax  = (int32_t)maxval;
    const __m512i vzero = _mm512_setzero_si512();
    const __m512i vmax  = _mm512_set1_epi32(imax);

    switch (mode) {
    case MCD_PEL_BILIN_H:
        for (uint32_t y = 0; y < th; ++y) {
            const uint16_t* s = src + (size_t)y * sstride;
            uint16_t*       d = dst + (size_t)y * dstride;
            uint32_t        x = 0;
            for (; x + 32u < tw; x += 32u) {
                const __m512i a = _mm512_loadu_si512((const void*)(s + x));
                const __m512i b = _mm512_loadu_si512((const void*)(s + x + 1u));
                _mm512_storeu_si512((void*)(d + x), _mm512_avg_epu16(a, b));
            }
            for (; x + 1u < tw; ++x) {
                d[x] = (uint16_t)(((uint32_t)s[x] + s[x + 1u] + 1u) >> 1);
            }
            d[tw - 1u] = s[tw - 1u];
        }
        break;
    case MCD_PEL_BILIN_V:
        for (uint32_t y = 0; y + 1u < th; ++y) {
            const uint16_t* s0 = src + (size_t)y * sstride;
            const uint16_t* s1 = src + (size_t)(y + 1u) * sstride;
            uint16_t*       d  = dst + (size_t)y * dstride;
            uint32_t        x  = 0;
            for (; x + 32u <= tw; x += 32u) {
                const __m512i a = _mm512_loadu_si512((const void*)(s0 + x));
                const __m512i b = _mm512_loadu_si512((const void*)(s1 + x));
                _mm512_storeu_si512((void*)(d + x), _mm512_avg_epu16(a, b));
            }
            for (; x < tw; ++x) {
                d[x] = (uint16_t)(((uint32_t)s0[x] + s1[x] + 1u) >> 1);
            }
        }
        memcpy(dst + (size_t)(th - 1u) * dstride, src + (size_t)(th - 1u) * sstride, tw * sizeof(uint16_t));
        break;
    case MCD_PEL_BILIN_D: {
        const __m512i c2 = _mm512_set1_epi32(2);
        for (uint32_t y = 0; y + 1u < th; ++y) {
            const uint16_t* s0 = src + (size_t)y * sstride;
            const uint16_t* s1 = src + (size_t)(y + 1u) * sstride;
            uint16_t*       d  = dst + (size_t)y * dstride;
            uint32_t        x  = 0;
            for (; x + 16u < tw; x += 16u) {
                const __m512i a0 = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(const void*)(s0 + x)));
                const __m512i a1 = _mm512_cvtepu16_epi32(
                    _mm256_loadu_si256((const __m256i*)(const void*)(s0 + x + 1u)));
                const __m512i b0 = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(const void*)(s1 + x)));
                const __m512i b1 = _mm512_cvtepu16_epi32(
                    _mm256_loadu_si256((const __m256i*)(const void*)(s1 + x + 1u)));
                const __m512i s = _mm512_srli_epi32(
                    _mm512_add_epi32(_mm512_add_epi32(_mm512_add_epi32(a0, a1), _mm512_add_epi32(b0, b1)), c2), 2);
                _mm256_storeu_si256((__m256i*)(void*)(d + x), _mm512_cvtepi32_epi16(s));
            }
            for (; x + 1u < tw; ++x) {
                d[x] = (uint16_t)(((uint32_t)s0[x] + s0[x + 1u] + s1[x] + s1[x + 1u] + 2u) >> 2);
            }
            d[tw - 1u] = (uint16_t)(((uint32_t)s0[tw - 1u] + s1[tw - 1u] + 1u) >> 1);
        }
        {
            const uint16_t* s0 = src + (size_t)(th - 1u) * sstride;
            uint16_t*       d  = dst + (size_t)(th - 1u) * dstride;
            for (uint32_t x = 0; x + 1u < tw; ++x) {
                d[x] = (uint16_t)(((uint32_t)s0[x] + s0[x + 1u] + 1u) >> 1);
            }
            d[tw - 1u] = s0[tw - 1u];
        }
        break;
    }
    case MCD_PEL_BICUB_H: {
        const __m512i c9 = _mm512_set1_epi32(9);
        const __m512i c8 = _mm512_set1_epi32(8);
        for (uint32_t y = 0; y < th; ++y) {
            const uint16_t* s = src + (size_t)y * sstride;
            uint16_t*       d = dst + (size_t)y * dstride;
            if (tw <= 4u) {
                for (uint32_t x = 0; x + 1u < tw; ++x) {
                    d[x] = (uint16_t)(((uint32_t)s[x] + s[x + 1u] + 1u) >> 1);
                }
                d[tw - 1u] = s[tw - 1u];
            } else {
                d[0]       = (uint16_t)(((uint32_t)s[0] + s[1] + 1u) >> 1);
                uint32_t x = 1u;
                for (; x + 16u <= tw - 3u; x += 16u) {
                    const __m512i s0 = _mm512_cvtepu16_epi32(
                        _mm256_loadu_si256((const __m256i*)(const void*)(s + x - 1u)));
                    const __m512i s1 = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(const void*)(s + x)));
                    const __m512i s2 = _mm512_cvtepu16_epi32(
                        _mm256_loadu_si256((const __m256i*)(const void*)(s + x + 1u)));
                    const __m512i s3 = _mm512_cvtepu16_epi32(
                        _mm256_loadu_si256((const __m256i*)(const void*)(s + x + 2u)));
                    const __m512i t = _mm512_sub_epi32(_mm512_mullo_epi32(_mm512_add_epi32(s1, s2), c9),
                                                       _mm512_add_epi32(s0, s3));
                    const __m512i v = _mm512_min_epi32(
                        _mm512_max_epi32(_mm512_srai_epi32(_mm512_add_epi32(t, c8), 4), vzero), vmax);
                    _mm256_storeu_si256((__m256i*)(void*)(d + x), _mm512_cvtepi32_epi16(v));
                }
                for (; x < tw - 3u; ++x) {
                    const int32_t v = (-(int32_t)s[x - 1u] - (int32_t)s[x + 2u] +
                                       9 * ((int32_t)s[x] + (int32_t)s[x + 1u]) + 8) >>
                        4;
                    d[x] = (uint16_t)mcd_simd_clampi(v, 0, imax);
                }
                for (; x + 1u < tw; ++x) {
                    d[x] = (uint16_t)(((uint32_t)s[x] + s[x + 1u] + 1u) >> 1);
                }
                d[tw - 1u] = s[tw - 1u];
            }
        }
        break;
    }
    case MCD_PEL_BICUB_V: {
        const __m512i c9 = _mm512_set1_epi32(9);
        const __m512i c8 = _mm512_set1_epi32(8);
        for (uint32_t y = 0; y < th; ++y) {
            uint16_t* d = dst + (size_t)y * dstride;
            if (y + 1u == th) {
                memcpy(d, src + (size_t)y * sstride, tw * sizeof(uint16_t));
            } else if (y < 1u || y + 3u >= th) {
                const uint16_t* s0 = src + (size_t)y * sstride;
                const uint16_t* s1 = src + (size_t)(y + 1u) * sstride;
                uint32_t        x  = 0;
                for (; x + 32u <= tw; x += 32u) {
                    const __m512i a = _mm512_loadu_si512((const void*)(s0 + x));
                    const __m512i b = _mm512_loadu_si512((const void*)(s1 + x));
                    _mm512_storeu_si512((void*)(d + x), _mm512_avg_epu16(a, b));
                }
                for (; x < tw; ++x) {
                    d[x] = (uint16_t)(((uint32_t)s0[x] + s1[x] + 1u) >> 1);
                }
            } else {
                const uint16_t* r0 = src + (size_t)(y - 1u) * sstride;
                const uint16_t* r1 = src + (size_t)y * sstride;
                const uint16_t* r2 = src + (size_t)(y + 1u) * sstride;
                const uint16_t* r3 = src + (size_t)(y + 2u) * sstride;
                uint32_t        x  = 0;
                for (; x + 16u <= tw; x += 16u) {
                    const __m512i s0 = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(const void*)(r0 + x)));
                    const __m512i s1 = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(const void*)(r1 + x)));
                    const __m512i s2 = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(const void*)(r2 + x)));
                    const __m512i s3 = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(const void*)(r3 + x)));
                    const __m512i t  = _mm512_sub_epi32(_mm512_mullo_epi32(_mm512_add_epi32(s1, s2), c9),
                                                        _mm512_add_epi32(s0, s3));
                    const __m512i v  = _mm512_min_epi32(
                        _mm512_max_epi32(_mm512_srai_epi32(_mm512_add_epi32(t, c8), 4), vzero), vmax);
                    _mm256_storeu_si256((__m256i*)(void*)(d + x), _mm512_cvtepi32_epi16(v));
                }
                for (; x < tw; ++x) {
                    const int32_t v = (-(int32_t)r0[x] - (int32_t)r3[x] + 9 * ((int32_t)r1[x] + (int32_t)r2[x]) + 8) >>
                        4;
                    d[x] = (uint16_t)mcd_simd_clampi(v, 0, imax);
                }
            }
        }
        break;
    }
    case MCD_PEL_WIENER_H: {
        const __m512i c20 = _mm512_set1_epi32(20);
        const __m512i cm5 = _mm512_set1_epi32(-5);
        const __m512i c16 = _mm512_set1_epi32(16);
        for (uint32_t y = 0; y < th; ++y) {
            const uint16_t* s = src + (size_t)y * sstride;
            uint16_t*       d = dst + (size_t)y * dstride;
            if (tw <= 6u) {
                for (uint32_t x = 0; x + 1u < tw; ++x) {
                    d[x] = (uint16_t)(((uint32_t)s[x] + s[x + 1u] + 1u) >> 1);
                }
                d[tw - 1u] = s[tw - 1u];
            } else {
                d[0]       = (uint16_t)(((uint32_t)s[0] + s[1] + 1u) >> 1);
                d[1]       = (uint16_t)(((uint32_t)s[1] + s[2] + 1u) >> 1);
                uint32_t x = 2u;
                for (; x + 16u <= tw - 4u; x += 16u) {
                    const __m512i s0 = _mm512_cvtepu16_epi32(
                        _mm256_loadu_si256((const __m256i*)(const void*)(s + x - 2u)));
                    const __m512i s1 = _mm512_cvtepu16_epi32(
                        _mm256_loadu_si256((const __m256i*)(const void*)(s + x - 1u)));
                    const __m512i s2 = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(const void*)(s + x)));
                    const __m512i s3 = _mm512_cvtepu16_epi32(
                        _mm256_loadu_si256((const __m256i*)(const void*)(s + x + 1u)));
                    const __m512i s4 = _mm512_cvtepu16_epi32(
                        _mm256_loadu_si256((const __m256i*)(const void*)(s + x + 2u)));
                    const __m512i s5 = _mm512_cvtepu16_epi32(
                        _mm256_loadu_si256((const __m256i*)(const void*)(s + x + 3u)));
                    const __m512i t = _mm512_add_epi32(
                        _mm512_add_epi32(_mm512_add_epi32(s0, s5), _mm512_mullo_epi32(_mm512_add_epi32(s2, s3), c20)),
                        _mm512_mullo_epi32(_mm512_add_epi32(s1, s4), cm5));
                    const __m512i v = _mm512_min_epi32(
                        _mm512_max_epi32(_mm512_srai_epi32(_mm512_add_epi32(t, c16), 5), vzero), vmax);
                    _mm256_storeu_si256((__m256i*)(void*)(d + x), _mm512_cvtepi32_epi16(v));
                }
                for (; x < tw - 4u; ++x) {
                    const int32_t v = ((int32_t)s[x - 2u] - 5 * (int32_t)s[x - 1u] +
                                       20 * ((int32_t)s[x] + (int32_t)s[x + 1u]) - 5 * (int32_t)s[x + 2u] +
                                       (int32_t)s[x + 3u] + 16) >>
                        5;
                    d[x] = (uint16_t)mcd_simd_clampi(v, 0, imax);
                }
                for (; x + 1u < tw; ++x) {
                    d[x] = (uint16_t)(((uint32_t)s[x] + s[x + 1u] + 1u) >> 1);
                }
                d[tw - 1u] = s[tw - 1u];
            }
        }
        break;
    }
    case MCD_PEL_WIENER_V:
    default: {
        const __m512i c20 = _mm512_set1_epi32(20);
        const __m512i cm5 = _mm512_set1_epi32(-5);
        const __m512i c16 = _mm512_set1_epi32(16);
        for (uint32_t y = 0; y < th; ++y) {
            uint16_t* d = dst + (size_t)y * dstride;
            if (y + 1u == th) {
                memcpy(d, src + (size_t)y * sstride, tw * sizeof(uint16_t));
            } else if (y < 2u || y + 4u >= th) {
                const uint16_t* s0 = src + (size_t)y * sstride;
                const uint16_t* s1 = src + (size_t)(y + 1u) * sstride;
                uint32_t        x  = 0;
                for (; x + 32u <= tw; x += 32u) {
                    const __m512i a = _mm512_loadu_si512((const void*)(s0 + x));
                    const __m512i b = _mm512_loadu_si512((const void*)(s1 + x));
                    _mm512_storeu_si512((void*)(d + x), _mm512_avg_epu16(a, b));
                }
                for (; x < tw; ++x) {
                    d[x] = (uint16_t)(((uint32_t)s0[x] + s1[x] + 1u) >> 1);
                }
            } else {
                const uint16_t* r0 = src + (size_t)(y - 2u) * sstride;
                const uint16_t* r1 = src + (size_t)(y - 1u) * sstride;
                const uint16_t* r2 = src + (size_t)y * sstride;
                const uint16_t* r3 = src + (size_t)(y + 1u) * sstride;
                const uint16_t* r4 = src + (size_t)(y + 2u) * sstride;
                const uint16_t* r5 = src + (size_t)(y + 3u) * sstride;
                uint32_t        x  = 0;
                for (; x + 16u <= tw; x += 16u) {
                    const __m512i s0 = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(const void*)(r0 + x)));
                    const __m512i s1 = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(const void*)(r1 + x)));
                    const __m512i s2 = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(const void*)(r2 + x)));
                    const __m512i s3 = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(const void*)(r3 + x)));
                    const __m512i s4 = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(const void*)(r4 + x)));
                    const __m512i s5 = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(const void*)(r5 + x)));
                    const __m512i t  = _mm512_add_epi32(
                        _mm512_add_epi32(_mm512_add_epi32(s0, s5), _mm512_mullo_epi32(_mm512_add_epi32(s2, s3), c20)),
                        _mm512_mullo_epi32(_mm512_add_epi32(s1, s4), cm5));
                    const __m512i v = _mm512_min_epi32(
                        _mm512_max_epi32(_mm512_srai_epi32(_mm512_add_epi32(t, c16), 5), vzero), vmax);
                    _mm256_storeu_si256((__m256i*)(void*)(d + x), _mm512_cvtepi32_epi16(v));
                }
                for (; x < tw; ++x) {
                    const int32_t v = ((int32_t)r0[x] - 5 * (int32_t)r1[x] + 20 * (int32_t)r2[x] + 20 * (int32_t)r3[x] -
                                       5 * (int32_t)r4[x] + (int32_t)r5[x] + 16) >>
                        5;
                    d[x] = (uint16_t)mcd_simd_clampi(v, 0, imax);
                }
            }
        }
        break;
    }
    }
}

void svt_mcd_simd_pel_quarters_u8_avx512(uint8_t* const p[16], uint32_t stride, uint32_t tw, uint32_t th) {
    const uint32_t last = tw - 1u;
    for (uint32_t y = 0; y < th; ++y) {
        const size_t   off = (size_t)y * stride;
        const uint8_t* p0  = p[0] + off;
        const uint8_t* p2  = p[2] + off;
        const uint8_t* p8  = p[8] + off;
        const uint8_t* p10 = p[10] + off;
        uint8_t*       d1  = p[1] + off;
        uint8_t*       d9  = p[9] + off;
        uint8_t*       d4  = p[4] + off;
        uint8_t*       d6  = p[6] + off;
        uint8_t*       d5  = p[5] + off;
        uint8_t*       d3  = p[3] + off;
        uint8_t*       d11 = p[11] + off;
        uint8_t*       d7  = p[7] + off;
        uint8_t*       d12 = p[12] + off;
        uint8_t*       d14 = p[14] + off;
        uint8_t*       d13 = p[13] + off;
        uint8_t*       d15 = p[15] + off;

        uint32_t x = 0;
        for (; x + 64u <= tw; x += 64u) {
            const __m512i v0  = _mm512_loadu_si512((const void*)(p0 + x));
            const __m512i v2  = _mm512_loadu_si512((const void*)(p2 + x));
            const __m512i v8  = _mm512_loadu_si512((const void*)(p8 + x));
            const __m512i v10 = _mm512_loadu_si512((const void*)(p10 + x));
            const __m512i vd4 = _mm512_avg_epu8(v0, v8);
            const __m512i vd6 = _mm512_avg_epu8(v2, v10);
            _mm512_storeu_si512((void*)(d1 + x), _mm512_avg_epu8(v0, v2));
            _mm512_storeu_si512((void*)(d9 + x), _mm512_avg_epu8(v8, v10));
            _mm512_storeu_si512((void*)(d4 + x), vd4);
            _mm512_storeu_si512((void*)(d6 + x), vd6);
            _mm512_storeu_si512((void*)(d5 + x), _mm512_avg_epu8(vd4, vd6));
        }
        for (; x < tw; ++x) {
            d1[x] = (uint8_t)(((uint32_t)p0[x] + p2[x] + 1u) >> 1);
            d9[x] = (uint8_t)(((uint32_t)p8[x] + p10[x] + 1u) >> 1);
            d4[x] = (uint8_t)(((uint32_t)p0[x] + p8[x] + 1u) >> 1);
            d6[x] = (uint8_t)(((uint32_t)p2[x] + p10[x] + 1u) >> 1);
            d5[x] = (uint8_t)(((uint32_t)d4[x] + d6[x] + 1u) >> 1);
        }

        x = 0;
        for (; x + 64u <= last; x += 64u) {
            _mm512_storeu_si512((void*)(d3 + x),
                                _mm512_avg_epu8(_mm512_loadu_si512((const void*)(p0 + x + 1u)),
                                                _mm512_loadu_si512((const void*)(p2 + x))));
            _mm512_storeu_si512((void*)(d11 + x),
                                _mm512_avg_epu8(_mm512_loadu_si512((const void*)(p8 + x + 1u)),
                                                _mm512_loadu_si512((const void*)(p10 + x))));
            _mm512_storeu_si512((void*)(d7 + x),
                                _mm512_avg_epu8(_mm512_loadu_si512((const void*)(d4 + x + 1u)),
                                                _mm512_loadu_si512((const void*)(d6 + x))));
        }
        for (; x < last; ++x) {
            d3[x]  = (uint8_t)(((uint32_t)p0[x + 1u] + p2[x] + 1u) >> 1);
            d11[x] = (uint8_t)(((uint32_t)p8[x + 1u] + p10[x] + 1u) >> 1);
            d7[x]  = (uint8_t)(((uint32_t)d4[x + 1u] + d6[x] + 1u) >> 1);
        }
        d3[last]  = (uint8_t)(((uint32_t)p0[last] + p2[last] + 1u) >> 1);
        d11[last] = (uint8_t)(((uint32_t)p8[last] + p10[last] + 1u) >> 1);
        d7[last]  = (uint8_t)(((uint32_t)d4[last] + d6[last] + 1u) >> 1);

        const uint8_t* p0n = (y + 1u < th) ? p0 + stride : p0;
        const uint8_t* p2n = (y + 1u < th) ? p2 + stride : p2;
        x                  = 0;
        for (; x + 64u <= tw; x += 64u) {
            const __m512i vd12 = _mm512_avg_epu8(_mm512_loadu_si512((const void*)(p0n + x)),
                                                 _mm512_loadu_si512((const void*)(p8 + x)));
            const __m512i vd14 = _mm512_avg_epu8(_mm512_loadu_si512((const void*)(p2n + x)),
                                                 _mm512_loadu_si512((const void*)(p10 + x)));
            _mm512_storeu_si512((void*)(d12 + x), vd12);
            _mm512_storeu_si512((void*)(d14 + x), vd14);
            _mm512_storeu_si512((void*)(d13 + x), _mm512_avg_epu8(vd12, vd14));
        }
        for (; x < tw; ++x) {
            d12[x] = (uint8_t)(((uint32_t)p0n[x] + p8[x] + 1u) >> 1);
            d14[x] = (uint8_t)(((uint32_t)p2n[x] + p10[x] + 1u) >> 1);
            d13[x] = (uint8_t)(((uint32_t)d12[x] + d14[x] + 1u) >> 1);
        }

        x = 0;
        for (; x + 64u <= last; x += 64u) {
            _mm512_storeu_si512((void*)(d15 + x),
                                _mm512_avg_epu8(_mm512_loadu_si512((const void*)(d12 + x + 1u)),
                                                _mm512_loadu_si512((const void*)(d14 + x))));
        }
        for (; x < last; ++x) {
            d15[x] = (uint8_t)(((uint32_t)d12[x + 1u] + d14[x] + 1u) >> 1);
        }
        d15[last] = (uint8_t)(((uint32_t)d12[last] + d14[last] + 1u) >> 1);
    }
}

void svt_mcd_simd_pel_quarters_u16_avx512(uint16_t* const p[16], uint32_t stride, uint32_t tw, uint32_t th) {
    const uint32_t last = tw - 1u;
    for (uint32_t y = 0; y < th; ++y) {
        const size_t    off = (size_t)y * stride;
        const uint16_t* p0  = p[0] + off;
        const uint16_t* p2  = p[2] + off;
        const uint16_t* p8  = p[8] + off;
        const uint16_t* p10 = p[10] + off;
        uint16_t*       d1  = p[1] + off;
        uint16_t*       d9  = p[9] + off;
        uint16_t*       d4  = p[4] + off;
        uint16_t*       d6  = p[6] + off;
        uint16_t*       d5  = p[5] + off;
        uint16_t*       d3  = p[3] + off;
        uint16_t*       d11 = p[11] + off;
        uint16_t*       d7  = p[7] + off;
        uint16_t*       d12 = p[12] + off;
        uint16_t*       d14 = p[14] + off;
        uint16_t*       d13 = p[13] + off;
        uint16_t*       d15 = p[15] + off;

        uint32_t x = 0;
        for (; x + 32u <= tw; x += 32u) {
            const __m512i v0  = _mm512_loadu_si512((const void*)(p0 + x));
            const __m512i v2  = _mm512_loadu_si512((const void*)(p2 + x));
            const __m512i v8  = _mm512_loadu_si512((const void*)(p8 + x));
            const __m512i v10 = _mm512_loadu_si512((const void*)(p10 + x));
            const __m512i vd4 = _mm512_avg_epu16(v0, v8);
            const __m512i vd6 = _mm512_avg_epu16(v2, v10);
            _mm512_storeu_si512((void*)(d1 + x), _mm512_avg_epu16(v0, v2));
            _mm512_storeu_si512((void*)(d9 + x), _mm512_avg_epu16(v8, v10));
            _mm512_storeu_si512((void*)(d4 + x), vd4);
            _mm512_storeu_si512((void*)(d6 + x), vd6);
            _mm512_storeu_si512((void*)(d5 + x), _mm512_avg_epu16(vd4, vd6));
        }
        for (; x < tw; ++x) {
            d1[x] = (uint16_t)(((uint32_t)p0[x] + p2[x] + 1u) >> 1);
            d9[x] = (uint16_t)(((uint32_t)p8[x] + p10[x] + 1u) >> 1);
            d4[x] = (uint16_t)(((uint32_t)p0[x] + p8[x] + 1u) >> 1);
            d6[x] = (uint16_t)(((uint32_t)p2[x] + p10[x] + 1u) >> 1);
            d5[x] = (uint16_t)(((uint32_t)d4[x] + d6[x] + 1u) >> 1);
        }

        x = 0;
        for (; x + 32u <= last; x += 32u) {
            _mm512_storeu_si512((void*)(d3 + x),
                                _mm512_avg_epu16(_mm512_loadu_si512((const void*)(p0 + x + 1u)),
                                                 _mm512_loadu_si512((const void*)(p2 + x))));
            _mm512_storeu_si512((void*)(d11 + x),
                                _mm512_avg_epu16(_mm512_loadu_si512((const void*)(p8 + x + 1u)),
                                                 _mm512_loadu_si512((const void*)(p10 + x))));
            _mm512_storeu_si512((void*)(d7 + x),
                                _mm512_avg_epu16(_mm512_loadu_si512((const void*)(d4 + x + 1u)),
                                                 _mm512_loadu_si512((const void*)(d6 + x))));
        }
        for (; x < last; ++x) {
            d3[x]  = (uint16_t)(((uint32_t)p0[x + 1u] + p2[x] + 1u) >> 1);
            d11[x] = (uint16_t)(((uint32_t)p8[x + 1u] + p10[x] + 1u) >> 1);
            d7[x]  = (uint16_t)(((uint32_t)d4[x + 1u] + d6[x] + 1u) >> 1);
        }
        d3[last]  = (uint16_t)(((uint32_t)p0[last] + p2[last] + 1u) >> 1);
        d11[last] = (uint16_t)(((uint32_t)p8[last] + p10[last] + 1u) >> 1);
        d7[last]  = (uint16_t)(((uint32_t)d4[last] + d6[last] + 1u) >> 1);

        const uint16_t* p0n = (y + 1u < th) ? p0 + stride : p0;
        const uint16_t* p2n = (y + 1u < th) ? p2 + stride : p2;
        x                   = 0;
        for (; x + 32u <= tw; x += 32u) {
            const __m512i vd12 = _mm512_avg_epu16(_mm512_loadu_si512((const void*)(p0n + x)),
                                                  _mm512_loadu_si512((const void*)(p8 + x)));
            const __m512i vd14 = _mm512_avg_epu16(_mm512_loadu_si512((const void*)(p2n + x)),
                                                  _mm512_loadu_si512((const void*)(p10 + x)));
            _mm512_storeu_si512((void*)(d12 + x), vd12);
            _mm512_storeu_si512((void*)(d14 + x), vd14);
            _mm512_storeu_si512((void*)(d13 + x), _mm512_avg_epu16(vd12, vd14));
        }
        for (; x < tw; ++x) {
            d12[x] = (uint16_t)(((uint32_t)p0n[x] + p8[x] + 1u) >> 1);
            d14[x] = (uint16_t)(((uint32_t)p2n[x] + p10[x] + 1u) >> 1);
            d13[x] = (uint16_t)(((uint32_t)d12[x] + d14[x] + 1u) >> 1);
        }

        x = 0;
        for (; x + 32u <= last; x += 32u) {
            _mm512_storeu_si512((void*)(d15 + x),
                                _mm512_avg_epu16(_mm512_loadu_si512((const void*)(d12 + x + 1u)),
                                                 _mm512_loadu_si512((const void*)(d14 + x))));
        }
        for (; x < last; ++x) {
            d15[x] = (uint16_t)(((uint32_t)d12[x + 1u] + d14[x] + 1u) >> 1);
        }
        d15[last] = (uint16_t)(((uint32_t)d12[last] + d14[last] + 1u) >> 1);
    }
}

void svt_mcd_simd_halfpel_h_u8_avx512(const uint8_t* src, uint32_t sstride, uint32_t w, uint32_t h, uint32_t pad,
                                      uint8_t* dst, uint32_t dstride, uint32_t maxval) {
    svt_mcd_simd_pel_refine_u8_avx512(src, sstride, w + 2u * pad, h + 2u * pad, dst, dstride, maxval, MCD_PEL_WIENER_H);
}

void svt_mcd_simd_halfpel_v_u8_avx512(const uint8_t* src, uint32_t sstride, uint32_t w, uint32_t h, uint32_t pad,
                                      uint8_t* dst, uint32_t dstride, uint32_t maxval) {
    svt_mcd_simd_pel_refine_u8_avx512(src, sstride, w + 2u * pad, h + 2u * pad, dst, dstride, maxval, MCD_PEL_WIENER_V);
}

void svt_mcd_simd_halfpel_h_u16_avx512(const uint16_t* src, uint32_t sstride, uint32_t w, uint32_t h, uint32_t pad,
                                       uint16_t* dst, uint32_t dstride, uint32_t maxval) {
    svt_mcd_simd_pel_refine_u16_avx512(
        src, sstride, w + 2u * pad, h + 2u * pad, dst, dstride, maxval, MCD_PEL_WIENER_H);
}

void svt_mcd_simd_halfpel_v_u16_avx512(const uint16_t* src, uint32_t sstride, uint32_t w, uint32_t h, uint32_t pad,
                                       uint16_t* dst, uint32_t dstride, uint32_t maxval) {
    svt_mcd_simd_pel_refine_u16_avx512(
        src, sstride, w + 2u * pad, h + 2u * pad, dst, dstride, maxval, MCD_PEL_WIENER_V);
}

#endif /* EN_AVX512_SUPPORT */
