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
// bit-identical to scalar C in mc_denoise_me.c, incl MVUtensils/x264 >>1 SATD normalization

#include <immintrin.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "mc_denoise.h"
#include "mc_denoise_simd.h"
#include "common_dsp_rtcd.h"

static inline uint64_t sad_hsum256_epi64(__m256i v) {
    __m128i s = _mm_add_epi64(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s         = _mm_add_epi64(s, _mm_unpackhi_epi64(s, s));
    return (uint64_t)_mm_cvtsi128_si64(s);
}

static inline uint64_t sad_hsum256_epi32(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s         = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s         = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return (uint64_t)(uint32_t)_mm_cvtsi128_si32(s);
}

uint64_t svt_mcd_simd_sad_u8u8_avx2(const uint8_t* a, int32_t sa, const uint8_t* b, int32_t sb, uint32_t w, uint32_t h,
                                    uint64_t bound) {
    if (w == 4u && h == 4u) {
        uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
        memcpy(&a0, a + 0 * (ptrdiff_t)sa, 4);
        memcpy(&a1, a + 1 * (ptrdiff_t)sa, 4);
        memcpy(&a2, a + 2 * (ptrdiff_t)sa, 4);
        memcpy(&a3, a + 3 * (ptrdiff_t)sa, 4);
        memcpy(&b0, b + 0 * (ptrdiff_t)sb, 4);
        memcpy(&b1, b + 1 * (ptrdiff_t)sb, 4);
        memcpy(&b2, b + 2 * (ptrdiff_t)sb, 4);
        memcpy(&b3, b + 3 * (ptrdiff_t)sb, 4);
        const __m128i va = _mm_set_epi32((int)a3, (int)a2, (int)a1, (int)a0);
        const __m128i vb = _mm_set_epi32((int)b3, (int)b2, (int)b1, (int)b0);
        const __m128i s  = _mm_sad_epu8(va, vb);
        return (uint64_t)_mm_cvtsi128_si64(_mm_add_epi64(s, _mm_unpackhi_epi64(s, s)));
    }
    if (w == 8u && (h & 3u) == 0u) {
        __m256i vacc = _mm256_setzero_si256();
        for (uint32_t y = 0; y < h; y += 4u) {
            const __m128i a01 = _mm_unpacklo_epi64(
                _mm_loadl_epi64((const __m128i*)(const void*)(a + 0 * (ptrdiff_t)sa)),
                _mm_loadl_epi64((const __m128i*)(const void*)(a + 1 * (ptrdiff_t)sa)));
            const __m128i a23 = _mm_unpacklo_epi64(
                _mm_loadl_epi64((const __m128i*)(const void*)(a + 2 * (ptrdiff_t)sa)),
                _mm_loadl_epi64((const __m128i*)(const void*)(a + 3 * (ptrdiff_t)sa)));
            const __m128i b01 = _mm_unpacklo_epi64(
                _mm_loadl_epi64((const __m128i*)(const void*)(b + 0 * (ptrdiff_t)sb)),
                _mm_loadl_epi64((const __m128i*)(const void*)(b + 1 * (ptrdiff_t)sb)));
            const __m128i b23 = _mm_unpacklo_epi64(
                _mm_loadl_epi64((const __m128i*)(const void*)(b + 2 * (ptrdiff_t)sb)),
                _mm_loadl_epi64((const __m128i*)(const void*)(b + 3 * (ptrdiff_t)sb)));
            const __m256i va = _mm256_inserti128_si256(_mm256_castsi128_si256(a01), a23, 1);
            const __m256i vb = _mm256_inserti128_si256(_mm256_castsi128_si256(b01), b23, 1);
            vacc             = _mm256_add_epi64(vacc, _mm256_sad_epu8(va, vb));
            a += 4 * (ptrdiff_t)sa;
            b += 4 * (ptrdiff_t)sb;
            if (bound && h > 8u && (y & 7u) == 4u && y + 4u < h) {
                const uint64_t so_far = sad_hsum256_epi64(vacc);
                if (so_far >= bound) {
                    return so_far;
                }
            }
        }
        return sad_hsum256_epi64(vacc);
    }
    if (w == 8u && (h & 1u) == 0u) {
        __m128i vacc = _mm_setzero_si128();
        for (uint32_t y = 0; y < h; y += 2u) {
            const __m128i va = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i*)(const void*)a),
                                                  _mm_loadl_epi64((const __m128i*)(const void*)(a + sa)));
            const __m128i vb = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i*)(const void*)b),
                                                  _mm_loadl_epi64((const __m128i*)(const void*)(b + sb)));
            vacc             = _mm_add_epi64(vacc, _mm_sad_epu8(va, vb));
            a += 2 * (ptrdiff_t)sa;
            b += 2 * (ptrdiff_t)sb;
            if (bound && h > 8u && (y & 7u) == 6u && y + 2u < h) {
                const uint64_t so_far = (uint64_t)_mm_cvtsi128_si64(
                    _mm_add_epi64(vacc, _mm_unpackhi_epi64(vacc, vacc)));
                if (so_far >= bound) {
                    return so_far;
                }
            }
        }
        return (uint64_t)_mm_cvtsi128_si64(_mm_add_epi64(vacc, _mm_unpackhi_epi64(vacc, vacc)));
    }
    if (w == 16u && (h & 1u) == 0u) {
        __m256i vacc = _mm256_setzero_si256();
        for (uint32_t y = 0; y < h; y += 2u) {
            const __m128i a0 = _mm_loadu_si128((const __m128i*)(const void*)a);
            const __m128i a1 = _mm_loadu_si128((const __m128i*)(const void*)(a + sa));
            const __m128i b0 = _mm_loadu_si128((const __m128i*)(const void*)b);
            const __m128i b1 = _mm_loadu_si128((const __m128i*)(const void*)(b + sb));
            const __m256i va = _mm256_inserti128_si256(_mm256_castsi128_si256(a0), a1, 1);
            const __m256i vb = _mm256_inserti128_si256(_mm256_castsi128_si256(b0), b1, 1);
            vacc             = _mm256_add_epi64(vacc, _mm256_sad_epu8(va, vb));
            a += 2 * (ptrdiff_t)sa;
            b += 2 * (ptrdiff_t)sb;
            if (bound && h > 8u && (y & 7u) == 6u && y + 2u < h) {
                const uint64_t so_far = sad_hsum256_epi64(vacc);
                if (so_far >= bound) {
                    return so_far;
                }
            }
        }
        return sad_hsum256_epi64(vacc);
    }
    __m256i  vacc256 = _mm256_setzero_si256();
    __m128i  vacc128 = _mm_setzero_si128();
    uint64_t tail    = 0;

    for (uint32_t y = 0; y < h; ++y) {
        uint32_t x = 0;
        for (; x + 32u <= w; x += 32u) {
            const __m256i va = _mm256_loadu_si256((const __m256i*)(const void*)(a + x));
            const __m256i vb = _mm256_loadu_si256((const __m256i*)(const void*)(b + x));
            vacc256          = _mm256_add_epi64(vacc256, _mm256_sad_epu8(va, vb));
        }
        if (x + 16u <= w) {
            const __m128i va = _mm_loadu_si128((const __m128i*)(const void*)(a + x));
            const __m128i vb = _mm_loadu_si128((const __m128i*)(const void*)(b + x));
            vacc128          = _mm_add_epi64(vacc128, _mm_sad_epu8(va, vb));
            x += 16u;
        }
        if (x + 8u <= w) {
            const __m128i va = _mm_loadl_epi64((const __m128i*)(const void*)(a + x));
            const __m128i vb = _mm_loadl_epi64((const __m128i*)(const void*)(b + x));
            tail += (uint64_t)_mm_cvtsi128_si64(_mm_sad_epu8(va, vb));
            x += 8u;
        }
        if (x + 4u <= w) {
            uint32_t ua, ub;
            memcpy(&ua, a + x, 4);
            memcpy(&ub, b + x, 4);
            tail += (uint64_t)_mm_cvtsi128_si64(_mm_sad_epu8(_mm_cvtsi32_si128((int)ua), _mm_cvtsi32_si128((int)ub)));
            x += 4u;
        }
        for (; x < w; ++x) {
            const int d = (int)a[x] - (int)b[x];
            tail += (uint64_t)(d < 0 ? -d : d);
        }
        if (bound && (y & 3u) == 3u && y + 1u < h) {
            const __m128i  v128   = _mm_add_epi64(vacc128, _mm_unpackhi_epi64(vacc128, vacc128));
            const uint64_t so_far = tail + sad_hsum256_epi64(vacc256) + (uint64_t)_mm_cvtsi128_si64(v128);
            if (so_far >= bound) {
                return so_far;
            }
        }
        a += sa;
        b += sb;
    }
    const __m128i v128 = _mm_add_epi64(vacc128, _mm_unpackhi_epi64(vacc128, vacc128));
    return tail + sad_hsum256_epi64(vacc256) + (uint64_t)_mm_cvtsi128_si64(v128);
}

uint64_t svt_mcd_simd_sad_u16u16_avx2(const uint16_t* a, int32_t sa, const uint16_t* b, int32_t sb, uint32_t w,
                                      uint32_t h, uint64_t bound) {
    // full-range u16 SAD: unsigned abs-diff + 0x8000 XOR bias + madd(1), cap 128x128 (MVUtensils SADWrapperU16_AVX2)
    if ((uint64_t)w * h > 32768ull) {
        return svt_mcd_simd_sad_u16u16_c(a, sa, b, sb, w, h, bound);
    }
    const __m256i ones = _mm256_set1_epi16(1);
    const __m256i bias = _mm256_set1_epi16((short)0x8000);
    if (w == 4u && h == 4u) {
        const __m128i a01  = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i*)(const void*)a),
                                                _mm_loadl_epi64((const __m128i*)(const void*)(a + sa)));
        const __m128i a23  = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i*)(const void*)(a + 2 * (ptrdiff_t)sa)),
                                                _mm_loadl_epi64((const __m128i*)(const void*)(a + 3 * (ptrdiff_t)sa)));
        const __m128i b01  = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i*)(const void*)b),
                                                _mm_loadl_epi64((const __m128i*)(const void*)(b + sb)));
        const __m128i b23  = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i*)(const void*)(b + 2 * (ptrdiff_t)sb)),
                                                _mm_loadl_epi64((const __m128i*)(const void*)(b + 3 * (ptrdiff_t)sb)));
        const __m256i va   = _mm256_inserti128_si256(_mm256_castsi128_si256(a01), a23, 1);
        const __m256i vb   = _mm256_inserti128_si256(_mm256_castsi128_si256(b01), b23, 1);
        const __m256i d    = _mm256_or_si256(_mm256_subs_epu16(va, vb), _mm256_subs_epu16(vb, va));
        const __m256i vacc = _mm256_madd_epi16(_mm256_xor_si256(d, bias), ones);
        return (uint64_t)((uint32_t)sad_hsum256_epi32(vacc) + 32768u * 16u);
    }
    if (w == 8u && h == 8u) {
        const __m128i a0   = _mm_loadu_si128((const __m128i*)(const void*)(a + 0 * (ptrdiff_t)sa));
        const __m128i a1   = _mm_loadu_si128((const __m128i*)(const void*)(a + 1 * (ptrdiff_t)sa));
        const __m128i b0   = _mm_loadu_si128((const __m128i*)(const void*)(b + 0 * (ptrdiff_t)sb));
        const __m128i b1   = _mm_loadu_si128((const __m128i*)(const void*)(b + 1 * (ptrdiff_t)sb));
        const __m128i a2   = _mm_loadu_si128((const __m128i*)(const void*)(a + 2 * (ptrdiff_t)sa));
        const __m128i a3   = _mm_loadu_si128((const __m128i*)(const void*)(a + 3 * (ptrdiff_t)sa));
        const __m128i b2   = _mm_loadu_si128((const __m128i*)(const void*)(b + 2 * (ptrdiff_t)sb));
        const __m128i b3   = _mm_loadu_si128((const __m128i*)(const void*)(b + 3 * (ptrdiff_t)sb));
        const __m256i va0  = _mm256_inserti128_si256(_mm256_castsi128_si256(a0), a1, 1);
        const __m256i vb0  = _mm256_inserti128_si256(_mm256_castsi128_si256(b0), b1, 1);
        const __m256i va1  = _mm256_inserti128_si256(_mm256_castsi128_si256(a2), a3, 1);
        const __m256i vb1  = _mm256_inserti128_si256(_mm256_castsi128_si256(b2), b3, 1);
        const __m256i d0   = _mm256_or_si256(_mm256_subs_epu16(va0, vb0), _mm256_subs_epu16(vb0, va0));
        const __m256i d1   = _mm256_or_si256(_mm256_subs_epu16(va1, vb1), _mm256_subs_epu16(vb1, va1));
        __m256i       acc0 = _mm256_madd_epi16(_mm256_xor_si256(d0, bias), ones);
        __m256i       acc1 = _mm256_madd_epi16(_mm256_xor_si256(d1, bias), ones);
        if (bound) {
            const uint32_t vsum = (uint32_t)sad_hsum256_epi32(_mm256_add_epi32(acc0, acc1)) + 32768u * 32u;
            if ((uint64_t)vsum >= bound) {
                return (uint64_t)vsum;
            }
        }
        const __m128i a4  = _mm_loadu_si128((const __m128i*)(const void*)(a + 4 * (ptrdiff_t)sa));
        const __m128i a5  = _mm_loadu_si128((const __m128i*)(const void*)(a + 5 * (ptrdiff_t)sa));
        const __m128i b4  = _mm_loadu_si128((const __m128i*)(const void*)(b + 4 * (ptrdiff_t)sb));
        const __m128i b5  = _mm_loadu_si128((const __m128i*)(const void*)(b + 5 * (ptrdiff_t)sb));
        const __m128i a6  = _mm_loadu_si128((const __m128i*)(const void*)(a + 6 * (ptrdiff_t)sa));
        const __m128i a7  = _mm_loadu_si128((const __m128i*)(const void*)(a + 7 * (ptrdiff_t)sa));
        const __m128i b6  = _mm_loadu_si128((const __m128i*)(const void*)(b + 6 * (ptrdiff_t)sb));
        const __m128i b7  = _mm_loadu_si128((const __m128i*)(const void*)(b + 7 * (ptrdiff_t)sb));
        const __m256i va2 = _mm256_inserti128_si256(_mm256_castsi128_si256(a4), a5, 1);
        const __m256i vb2 = _mm256_inserti128_si256(_mm256_castsi128_si256(b4), b5, 1);
        const __m256i va3 = _mm256_inserti128_si256(_mm256_castsi128_si256(a6), a7, 1);
        const __m256i vb3 = _mm256_inserti128_si256(_mm256_castsi128_si256(b6), b7, 1);
        const __m256i d2  = _mm256_or_si256(_mm256_subs_epu16(va2, vb2), _mm256_subs_epu16(vb2, va2));
        const __m256i d3  = _mm256_or_si256(_mm256_subs_epu16(va3, vb3), _mm256_subs_epu16(vb3, va3));
        acc0              = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_xor_si256(d2, bias), ones));
        acc1              = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_xor_si256(d3, bias), ones));
        return (uint64_t)((uint32_t)sad_hsum256_epi32(_mm256_add_epi32(acc0, acc1)) + 32768u * 64u);
    }
    if (w == 8u && (h & 1u) == 0u) {
        __m256i vacc = _mm256_setzero_si256();
        for (uint32_t y = 0; y < h; y += 2u) {
            const __m128i a0 = _mm_loadu_si128((const __m128i*)(const void*)a);
            const __m128i a1 = _mm_loadu_si128((const __m128i*)(const void*)(a + sa));
            const __m128i b0 = _mm_loadu_si128((const __m128i*)(const void*)b);
            const __m128i b1 = _mm_loadu_si128((const __m128i*)(const void*)(b + sb));
            const __m256i va = _mm256_inserti128_si256(_mm256_castsi128_si256(a0), a1, 1);
            const __m256i vb = _mm256_inserti128_si256(_mm256_castsi128_si256(b0), b1, 1);
            const __m256i d  = _mm256_or_si256(_mm256_subs_epu16(va, vb), _mm256_subs_epu16(vb, va));
            vacc             = _mm256_add_epi32(vacc, _mm256_madd_epi16(_mm256_xor_si256(d, bias), ones));
            a += 2 * (ptrdiff_t)sa;
            b += 2 * (ptrdiff_t)sb;
            if (bound && (y & 2u) == 2u && y + 2u < h) {
                const uint32_t vsum = (uint32_t)sad_hsum256_epi32(vacc) + 32768u * ((y + 2u) * 8u);
                if ((uint64_t)vsum >= bound) {
                    return (uint64_t)vsum;
                }
            }
        }
        return (uint64_t)((uint32_t)sad_hsum256_epi32(vacc) + 32768u * (h * 8u));
    }
    if (w == 16u && (h & 3u) == 0u) {
        __m256i acc0 = _mm256_setzero_si256();
        __m256i acc1 = _mm256_setzero_si256();
        for (uint32_t y = 0; y < h; y += 4u) {
            const __m256i a0 = _mm256_loadu_si256((const __m256i*)(const void*)a);
            const __m256i b0 = _mm256_loadu_si256((const __m256i*)(const void*)b);
            const __m256i a1 = _mm256_loadu_si256((const __m256i*)(const void*)(a + sa));
            const __m256i b1 = _mm256_loadu_si256((const __m256i*)(const void*)(b + sb));
            const __m256i a2 = _mm256_loadu_si256((const __m256i*)(const void*)(a + 2 * (ptrdiff_t)sa));
            const __m256i b2 = _mm256_loadu_si256((const __m256i*)(const void*)(b + 2 * (ptrdiff_t)sb));
            const __m256i a3 = _mm256_loadu_si256((const __m256i*)(const void*)(a + 3 * (ptrdiff_t)sa));
            const __m256i b3 = _mm256_loadu_si256((const __m256i*)(const void*)(b + 3 * (ptrdiff_t)sb));
            const __m256i d0 = _mm256_or_si256(_mm256_subs_epu16(a0, b0), _mm256_subs_epu16(b0, a0));
            const __m256i d1 = _mm256_or_si256(_mm256_subs_epu16(a1, b1), _mm256_subs_epu16(b1, a1));
            const __m256i d2 = _mm256_or_si256(_mm256_subs_epu16(a2, b2), _mm256_subs_epu16(b2, a2));
            const __m256i d3 = _mm256_or_si256(_mm256_subs_epu16(a3, b3), _mm256_subs_epu16(b3, a3));
            acc0             = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_xor_si256(d0, bias), ones));
            acc1             = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_xor_si256(d1, bias), ones));
            acc0             = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_xor_si256(d2, bias), ones));
            acc1             = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_xor_si256(d3, bias), ones));
            a += 4 * (ptrdiff_t)sa;
            b += 4 * (ptrdiff_t)sb;
            if (bound && y + 4u < h) {
                const uint32_t vsum = (uint32_t)sad_hsum256_epi32(_mm256_add_epi32(acc0, acc1)) +
                    32768u * ((y + 4u) * 16u);
                if ((uint64_t)vsum >= bound) {
                    return (uint64_t)vsum;
                }
            }
        }
        return (uint64_t)((uint32_t)sad_hsum256_epi32(_mm256_add_epi32(acc0, acc1)) + 32768u * (h * 16u));
    }
    const __m128i ones16 = _mm_set1_epi16(1);
    const __m128i bias16 = _mm_set1_epi16((short)0x8000);
    __m256i       vacc   = _mm256_setzero_si256();
    __m128i       vacc8  = _mm_setzero_si128();
    uint64_t      tail   = 0;
    uint32_t      vec_px = 0;

    for (uint32_t y = 0; y < h; ++y) {
        uint32_t x = 0;
        for (; x + 16u <= w; x += 16u) {
            const __m256i va = _mm256_loadu_si256((const __m256i*)(const void*)(a + x));
            const __m256i vb = _mm256_loadu_si256((const __m256i*)(const void*)(b + x));
            const __m256i d  = _mm256_or_si256(_mm256_subs_epu16(va, vb), _mm256_subs_epu16(vb, va));
            vacc             = _mm256_add_epi32(vacc, _mm256_madd_epi16(_mm256_xor_si256(d, bias), ones));
            vec_px += 16u;
        }
        if (x + 8u <= w) {
            const __m128i va = _mm_loadu_si128((const __m128i*)(const void*)(a + x));
            const __m128i vb = _mm_loadu_si128((const __m128i*)(const void*)(b + x));
            const __m128i d  = _mm_or_si128(_mm_subs_epu16(va, vb), _mm_subs_epu16(vb, va));
            vacc8            = _mm_add_epi32(vacc8, _mm_madd_epi16(_mm_xor_si128(d, bias16), ones16));
            vec_px += 8u;
            x += 8u;
        }
        for (; x < w; ++x) {
            const int d = (int)a[x] - (int)b[x];
            tail += (uint64_t)(d < 0 ? -d : d);
        }
        if (bound && (y & 3u) == 3u && y + 1u < h) {
            __m128i s8          = _mm_add_epi32(vacc8, _mm_shuffle_epi32(vacc8, _MM_SHUFFLE(1, 0, 3, 2)));
            s8                  = _mm_add_epi32(s8, _mm_shuffle_epi32(s8, _MM_SHUFFLE(2, 3, 0, 1)));
            const uint32_t vsum = (uint32_t)sad_hsum256_epi32(vacc) + (uint32_t)_mm_cvtsi128_si32(s8) + 32768u * vec_px;
            if (tail + (uint64_t)vsum >= bound) {
                return tail + (uint64_t)vsum;
            }
        }
        a += sa;
        b += sb;
    }
    __m128i s8          = _mm_add_epi32(vacc8, _mm_shuffle_epi32(vacc8, _MM_SHUFFLE(1, 0, 3, 2)));
    s8                  = _mm_add_epi32(s8, _mm_shuffle_epi32(s8, _MM_SHUFFLE(2, 3, 0, 1)));
    const uint32_t vsum = (uint32_t)sad_hsum256_epi32(vacc) + (uint32_t)_mm_cvtsi128_si32(s8) + 32768u * vec_px;
    return tail + (uint64_t)vsum;
}

uint64_t svt_mcd_simd_sad_u8u16_avx2(const uint8_t* a, int32_t sa, const uint16_t* b, int32_t sb, uint32_t w,
                                     uint32_t h, uint64_t bound) {
    if ((uint64_t)w * h * 65535ull >= 0x7fffffffull) {
        return svt_mcd_simd_sad_u8u16_c(a, sa, b, sb, w, h, bound);
    }
    const __m256i ones = _mm256_set1_epi16(1);
    const __m256i bias = _mm256_set1_epi16((short)0x8000);
    __m256i       vacc = _mm256_setzero_si256();
    uint64_t      tail = 0;
    uint32_t      vpx  = 0;
    for (uint32_t y = 0; y < h; ++y) {
        uint32_t x = 0;
        for (; x + 16u <= w; x += 16u) {
            const __m256i va = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(const void*)(a + x)));
            const __m256i vb = _mm256_loadu_si256((const __m256i*)(const void*)(b + x));
            const __m256i d  = _mm256_or_si256(_mm256_subs_epu16(va, vb), _mm256_subs_epu16(vb, va));
            vacc             = _mm256_add_epi32(vacc, _mm256_madd_epi16(_mm256_xor_si256(d, bias), ones));
            vpx += 16u;
        }
        for (; x < w; ++x) {
            const int d = (int)a[x] - (int)b[x];
            tail += (uint64_t)(d < 0 ? -d : d);
        }
        if (bound && (y & 3u) == 3u && y + 1u < h) {
            const uint32_t vsum = (uint32_t)sad_hsum256_epi32(vacc) + 32768u * vpx;
            if (tail + (uint64_t)vsum >= bound) {
                return tail + (uint64_t)vsum;
            }
        }
        a += sa;
        b += sb;
    }
    return tail + (uint64_t)(uint32_t)((uint32_t)sad_hsum256_epi32(vacc) + 32768u * vpx);
}

uint64_t svt_mcd_simd_sad_u16u8_avx2(const uint16_t* a, int32_t sa, const uint8_t* b, int32_t sb, uint32_t w,
                                     uint32_t h, uint64_t bound) {
    return svt_mcd_simd_sad_u8u16_avx2(b, sb, a, sa, w, h, bound);
}

static inline __m128i satd_4x4_u8_sse2(const uint8_t* s, int32_t sp, const uint8_t* r, int32_t rp) {
    const __m128i z = _mm_setzero_si128();
    uint32_t      s0, s1, s2, s3, r0, r1, r2, r3;
    memcpy(&s0, s + 0 * (ptrdiff_t)sp, 4);
    memcpy(&s1, s + 1 * (ptrdiff_t)sp, 4);
    memcpy(&s2, s + 2 * (ptrdiff_t)sp, 4);
    memcpy(&s3, s + 3 * (ptrdiff_t)sp, 4);
    memcpy(&r0, r + 0 * (ptrdiff_t)rp, 4);
    memcpy(&r1, r + 1 * (ptrdiff_t)rp, 4);
    memcpy(&r2, r + 2 * (ptrdiff_t)rp, 4);
    memcpy(&r3, r + 3 * (ptrdiff_t)rp, 4);
    const __m128i d0 = _mm_sub_epi16(_mm_unpacklo_epi8(_mm_cvtsi32_si128((int)s0), z),
                                     _mm_unpacklo_epi8(_mm_cvtsi32_si128((int)r0), z));
    const __m128i d1 = _mm_sub_epi16(_mm_unpacklo_epi8(_mm_cvtsi32_si128((int)s1), z),
                                     _mm_unpacklo_epi8(_mm_cvtsi32_si128((int)r1), z));
    const __m128i d2 = _mm_sub_epi16(_mm_unpacklo_epi8(_mm_cvtsi32_si128((int)s2), z),
                                     _mm_unpacklo_epi8(_mm_cvtsi32_si128((int)r2), z));
    const __m128i d3 = _mm_sub_epi16(_mm_unpacklo_epi8(_mm_cvtsi32_si128((int)s3), z),
                                     _mm_unpacklo_epi8(_mm_cvtsi32_si128((int)r3), z));
    const __m128i t0 = _mm_add_epi16(d0, d1), t1 = _mm_sub_epi16(d0, d1);
    const __m128i t2 = _mm_add_epi16(d2, d3), t3 = _mm_sub_epi16(d2, d3);
    const __m128i h0 = _mm_add_epi16(t0, t2), h1 = _mm_add_epi16(t1, t3);
    const __m128i h2 = _mm_sub_epi16(t0, t2), h3 = _mm_sub_epi16(t1, t3);
    const __m128i p0 = _mm_unpacklo_epi16(h0, h1), p1 = _mm_unpacklo_epi16(h2, h3);
    const __m128i lo = _mm_unpacklo_epi32(p0, p1), hi = _mm_unpackhi_epi32(p0, p1);
    const __m128i T0 = _mm_move_epi64(lo), T1 = _mm_srli_si128(lo, 8);
    const __m128i T2 = _mm_move_epi64(hi), T3 = _mm_srli_si128(hi, 8);
    const __m128i u0 = _mm_add_epi16(T0, T1), u1 = _mm_sub_epi16(T0, T1);
    const __m128i u2 = _mm_add_epi16(T2, T3), u3 = _mm_sub_epi16(T2, T3);
    const __m128i m0 = _mm_max_epi16(_mm_abs_epi16(u0), _mm_abs_epi16(u2));
    const __m128i m1 = _mm_max_epi16(_mm_abs_epi16(u1), _mm_abs_epi16(u3));
    return _mm_madd_epi16(_mm_add_epi16(m0, m1), _mm_set1_epi16(1));
}

static inline __m128i satd_8x4_u8_sse2(const uint8_t* s, int32_t sp, const uint8_t* r, int32_t rp) {
    const __m128i z  = _mm_setzero_si128();
    const __m128i d0 = _mm_sub_epi16(
        _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i*)(const void*)(s + 0 * (ptrdiff_t)sp)), z),
        _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i*)(const void*)(r + 0 * (ptrdiff_t)rp)), z));
    const __m128i d1 = _mm_sub_epi16(
        _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i*)(const void*)(s + 1 * (ptrdiff_t)sp)), z),
        _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i*)(const void*)(r + 1 * (ptrdiff_t)rp)), z));
    const __m128i d2 = _mm_sub_epi16(
        _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i*)(const void*)(s + 2 * (ptrdiff_t)sp)), z),
        _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i*)(const void*)(r + 2 * (ptrdiff_t)rp)), z));
    const __m128i d3 = _mm_sub_epi16(
        _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i*)(const void*)(s + 3 * (ptrdiff_t)sp)), z),
        _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i*)(const void*)(r + 3 * (ptrdiff_t)rp)), z));
    const __m128i t0 = _mm_add_epi16(d0, d1), t1 = _mm_sub_epi16(d0, d1);
    const __m128i t2 = _mm_add_epi16(d2, d3), t3 = _mm_sub_epi16(d2, d3);
    const __m128i h0 = _mm_add_epi16(t0, t2), h1 = _mm_add_epi16(t1, t3);
    const __m128i h2 = _mm_sub_epi16(t0, t2), h3 = _mm_sub_epi16(t1, t3);
    const __m128i lo01 = _mm_unpacklo_epi16(h0, h1), hi01 = _mm_unpackhi_epi16(h0, h1);
    const __m128i lo23 = _mm_unpacklo_epi16(h2, h3), hi23 = _mm_unpackhi_epi16(h2, h3);
    const __m128i loA = _mm_unpacklo_epi32(lo01, lo23), hiA = _mm_unpackhi_epi32(lo01, lo23);
    const __m128i loB = _mm_unpacklo_epi32(hi01, hi23), hiB = _mm_unpackhi_epi32(hi01, hi23);
    const __m128i r0 = _mm_unpacklo_epi64(loA, loB), r1 = _mm_unpackhi_epi64(loA, loB);
    const __m128i r2 = _mm_unpacklo_epi64(hiA, hiB), r3 = _mm_unpackhi_epi64(hiA, hiB);
    const __m128i u0 = _mm_add_epi16(r0, r1), u1 = _mm_sub_epi16(r0, r1);
    const __m128i u2 = _mm_add_epi16(r2, r3), u3 = _mm_sub_epi16(r2, r3);
    const __m128i m0 = _mm_max_epi16(_mm_abs_epi16(u0), _mm_abs_epi16(u2));
    const __m128i m1 = _mm_max_epi16(_mm_abs_epi16(u1), _mm_abs_epi16(u3));
    return _mm_madd_epi16(_mm_add_epi16(m0, m1), _mm_set1_epi16(1));
}

// 16x4 SATD: pmaddubsw/hmul + amax; ported from MVUtensils SADFunctions_AVX2.cpp
static inline __m256i satd_16x4_u8_avx2(const uint8_t* s, int32_t sp, const uint8_t* r, int32_t rp) {
    const __m256i hmul = _mm256_setr_epi8(
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1);
    const __m256i sw = _mm256_setr_epi8(
        2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13, 2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13);
    const __m256i evenmask = _mm256_setr_epi16(1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0);

    const __m256i sv0 = _mm256_broadcastsi128_si256(
        _mm_loadu_si128((const __m128i*)(const void*)(s + 0 * (ptrdiff_t)sp)));
    const __m256i rv0 = _mm256_broadcastsi128_si256(
        _mm_loadu_si128((const __m128i*)(const void*)(r + 0 * (ptrdiff_t)rp)));
    const __m256i R0 = _mm256_sub_epi16(_mm256_maddubs_epi16(sv0, hmul), _mm256_maddubs_epi16(rv0, hmul));

    const __m256i sv1 = _mm256_broadcastsi128_si256(
        _mm_loadu_si128((const __m128i*)(const void*)(s + 1 * (ptrdiff_t)sp)));
    const __m256i rv1 = _mm256_broadcastsi128_si256(
        _mm_loadu_si128((const __m128i*)(const void*)(r + 1 * (ptrdiff_t)rp)));
    const __m256i R1 = _mm256_sub_epi16(_mm256_maddubs_epi16(sv1, hmul), _mm256_maddubs_epi16(rv1, hmul));

    const __m256i sv2 = _mm256_broadcastsi128_si256(
        _mm_loadu_si128((const __m128i*)(const void*)(s + 2 * (ptrdiff_t)sp)));
    const __m256i rv2 = _mm256_broadcastsi128_si256(
        _mm_loadu_si128((const __m128i*)(const void*)(r + 2 * (ptrdiff_t)rp)));
    const __m256i R2 = _mm256_sub_epi16(_mm256_maddubs_epi16(sv2, hmul), _mm256_maddubs_epi16(rv2, hmul));

    const __m256i sv3 = _mm256_broadcastsi128_si256(
        _mm_loadu_si128((const __m128i*)(const void*)(s + 3 * (ptrdiff_t)sp)));
    const __m256i rv3 = _mm256_broadcastsi128_si256(
        _mm_loadu_si128((const __m128i*)(const void*)(r + 3 * (ptrdiff_t)rp)));
    const __m256i R3 = _mm256_sub_epi16(_mm256_maddubs_epi16(sv3, hmul), _mm256_maddubs_epi16(rv3, hmul));

    const __m256i t0 = _mm256_add_epi16(R0, R1), t1 = _mm256_sub_epi16(R0, R1);
    const __m256i t2 = _mm256_add_epi16(R2, R3), t3 = _mm256_sub_epi16(R2, R3);
    const __m256i V0 = _mm256_add_epi16(t0, t2), V1 = _mm256_add_epi16(t1, t3);
    const __m256i V2 = _mm256_sub_epi16(t0, t2), V3 = _mm256_sub_epi16(t1, t3);

    const __m256i a0 = _mm256_abs_epi16(V0), p0 = _mm256_max_epi16(a0, _mm256_shuffle_epi8(a0, sw));
    const __m256i a1 = _mm256_abs_epi16(V1), p1 = _mm256_max_epi16(a1, _mm256_shuffle_epi8(a1, sw));
    const __m256i a2 = _mm256_abs_epi16(V2), p2 = _mm256_max_epi16(a2, _mm256_shuffle_epi8(a2, sw));
    const __m256i a3 = _mm256_abs_epi16(V3), p3 = _mm256_max_epi16(a3, _mm256_shuffle_epi8(a3, sw));

    const __m256i m = _mm256_add_epi16(_mm256_add_epi16(p0, p1), _mm256_add_epi16(p2, p3));
    return _mm256_madd_epi16(m, evenmask);
}

static inline __m256i satd_4x4x4_u10_avx2_diff(__m256i d0, __m256i d1, __m256i d2, __m256i d3);

uint64_t svt_mcd_simd_satd_u8u8_avx2(const uint8_t* a, int32_t sa, const uint8_t* b, int32_t sb, uint32_t w, uint32_t h,
                                     uint64_t bound) {
    if (w == 8u && h == 8u) {
        const __m256i d0 = _mm256_sub_epi16(
            _mm256_cvtepu8_epi16(
                _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i*)(const void*)(a + 0 * (ptrdiff_t)sa)),
                                   _mm_loadl_epi64((const __m128i*)(const void*)(a + 4 * (ptrdiff_t)sa)))),
            _mm256_cvtepu8_epi16(
                _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i*)(const void*)(b + 0 * (ptrdiff_t)sb)),
                                   _mm_loadl_epi64((const __m128i*)(const void*)(b + 4 * (ptrdiff_t)sb)))));
        const __m256i d1 = _mm256_sub_epi16(
            _mm256_cvtepu8_epi16(
                _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i*)(const void*)(a + 1 * (ptrdiff_t)sa)),
                                   _mm_loadl_epi64((const __m128i*)(const void*)(a + 5 * (ptrdiff_t)sa)))),
            _mm256_cvtepu8_epi16(
                _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i*)(const void*)(b + 1 * (ptrdiff_t)sb)),
                                   _mm_loadl_epi64((const __m128i*)(const void*)(b + 5 * (ptrdiff_t)sb)))));
        const __m256i d2 = _mm256_sub_epi16(
            _mm256_cvtepu8_epi16(
                _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i*)(const void*)(a + 2 * (ptrdiff_t)sa)),
                                   _mm_loadl_epi64((const __m128i*)(const void*)(a + 6 * (ptrdiff_t)sa)))),
            _mm256_cvtepu8_epi16(
                _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i*)(const void*)(b + 2 * (ptrdiff_t)sb)),
                                   _mm_loadl_epi64((const __m128i*)(const void*)(b + 6 * (ptrdiff_t)sb)))));
        const __m256i d3 = _mm256_sub_epi16(
            _mm256_cvtepu8_epi16(
                _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i*)(const void*)(a + 3 * (ptrdiff_t)sa)),
                                   _mm_loadl_epi64((const __m128i*)(const void*)(a + 7 * (ptrdiff_t)sa)))),
            _mm256_cvtepu8_epi16(
                _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i*)(const void*)(b + 3 * (ptrdiff_t)sb)),
                                   _mm_loadl_epi64((const __m128i*)(const void*)(b + 7 * (ptrdiff_t)sb)))));
        return sad_hsum256_epi32(satd_4x4x4_u10_avx2_diff(d0, d1, d2, d3));
    }
    if (w == 16u && h == 16u) {
        __m256i acc256 = satd_16x4_u8_avx2(a + 0 * (ptrdiff_t)sa, sa, b + 0 * (ptrdiff_t)sb, sb);
        acc256 = _mm256_add_epi32(acc256, satd_16x4_u8_avx2(a + 4 * (ptrdiff_t)sa, sa, b + 4 * (ptrdiff_t)sb, sb));
        if (bound) {
            const uint64_t so_far = sad_hsum256_epi32(acc256);
            if (so_far >= bound) {
                return so_far;
            }
        }
        acc256 = _mm256_add_epi32(acc256, satd_16x4_u8_avx2(a + 8 * (ptrdiff_t)sa, sa, b + 8 * (ptrdiff_t)sb, sb));
        acc256 = _mm256_add_epi32(acc256, satd_16x4_u8_avx2(a + 12 * (ptrdiff_t)sa, sa, b + 12 * (ptrdiff_t)sb, sb));
        return sad_hsum256_epi32(acc256);
    }

    __m256i  acc256 = _mm256_setzero_si256();
    __m128i  acc128 = _mm_setzero_si128();
    uint64_t total  = 0;

    for (uint32_t y = 0; y + 4u <= h; y += 4u) {
        uint32_t x = 0;
        for (; x + 16u <= w; x += 16u) {
            acc256 = _mm256_add_epi32(acc256,
                                      satd_16x4_u8_avx2(a + (ptrdiff_t)y * sa + x, sa, b + (ptrdiff_t)y * sb + x, sb));
        }
        if (x + 8u <= w) {
            acc128 = _mm_add_epi32(acc128,
                                   satd_8x4_u8_sse2(a + (ptrdiff_t)y * sa + x, sa, b + (ptrdiff_t)y * sb + x, sb));
            x += 8u;
        }
        if (x + 4u <= w) {
            acc128 = _mm_add_epi32(acc128,
                                   satd_4x4_u8_sse2(a + (ptrdiff_t)y * sa + x, sa, b + (ptrdiff_t)y * sb + x, sb));
        }
        if (bound && (y & 7u) == 4u && y + 4u < h) {
            __m128i s128 = _mm_add_epi32(acc128, _mm_srli_si128(acc128, 8));
            s128         = _mm_add_epi32(s128, _mm_srli_si128(s128, 4));
            total        = sad_hsum256_epi32(acc256) + (uint64_t)(uint32_t)_mm_cvtsi128_si32(s128);
            if (total >= bound) {
                return total;
            }
        }
    }
    __m128i s128 = _mm_add_epi32(acc128, _mm_srli_si128(acc128, 8));
    s128         = _mm_add_epi32(s128, _mm_srli_si128(s128, 4));
    total        = sad_hsum256_epi32(acc256) + (uint64_t)(uint32_t)_mm_cvtsi128_si32(s128);
    return total;
}

static inline __m128i satd_4x4_u16_sse2(const uint16_t* s, int32_t sp, const uint16_t* r, int32_t rp) {
    const __m128i z  = _mm_setzero_si128();
    const __m128i d0 = _mm_sub_epi32(
        _mm_unpacklo_epi16(_mm_loadl_epi64((const __m128i*)(const void*)(s + 0 * (ptrdiff_t)sp)), z),
        _mm_unpacklo_epi16(_mm_loadl_epi64((const __m128i*)(const void*)(r + 0 * (ptrdiff_t)rp)), z));
    const __m128i d1 = _mm_sub_epi32(
        _mm_unpacklo_epi16(_mm_loadl_epi64((const __m128i*)(const void*)(s + 1 * (ptrdiff_t)sp)), z),
        _mm_unpacklo_epi16(_mm_loadl_epi64((const __m128i*)(const void*)(r + 1 * (ptrdiff_t)rp)), z));
    const __m128i d2 = _mm_sub_epi32(
        _mm_unpacklo_epi16(_mm_loadl_epi64((const __m128i*)(const void*)(s + 2 * (ptrdiff_t)sp)), z),
        _mm_unpacklo_epi16(_mm_loadl_epi64((const __m128i*)(const void*)(r + 2 * (ptrdiff_t)rp)), z));
    const __m128i d3 = _mm_sub_epi32(
        _mm_unpacklo_epi16(_mm_loadl_epi64((const __m128i*)(const void*)(s + 3 * (ptrdiff_t)sp)), z),
        _mm_unpacklo_epi16(_mm_loadl_epi64((const __m128i*)(const void*)(r + 3 * (ptrdiff_t)rp)), z));
    const __m128i t0 = _mm_add_epi32(d0, d1), t1 = _mm_sub_epi32(d0, d1);
    const __m128i t2 = _mm_add_epi32(d2, d3), t3 = _mm_sub_epi32(d2, d3);
    const __m128i h0 = _mm_add_epi32(t0, t2), h1 = _mm_add_epi32(t1, t3);
    const __m128i h2 = _mm_sub_epi32(t0, t2), h3 = _mm_sub_epi32(t1, t3);
    const __m128i p0 = _mm_unpacklo_epi32(h0, h1), p1 = _mm_unpacklo_epi32(h2, h3);
    const __m128i p2 = _mm_unpackhi_epi32(h0, h1), p3 = _mm_unpackhi_epi32(h2, h3);
    const __m128i T0 = _mm_unpacklo_epi64(p0, p1), T1 = _mm_unpackhi_epi64(p0, p1);
    const __m128i T2 = _mm_unpacklo_epi64(p2, p3), T3 = _mm_unpackhi_epi64(p2, p3);
    const __m128i u0 = _mm_add_epi32(T0, T1), u1 = _mm_sub_epi32(T0, T1);
    const __m128i u2 = _mm_add_epi32(T2, T3), u3 = _mm_sub_epi32(T2, T3);
    const __m128i m0 = _mm_max_epi32(_mm_abs_epi32(u0), _mm_abs_epi32(u2));
    const __m128i m1 = _mm_max_epi32(_mm_abs_epi32(u1), _mm_abs_epi32(u3));
    return _mm_add_epi32(m0, m1);
}

static inline __m256i satd_8x4_u16_avx2(const uint16_t* s, int32_t sp, const uint16_t* r, int32_t rp) {
    const __m256i d0 = _mm256_sub_epi32(
        _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(const void*)(s + 0 * (ptrdiff_t)sp))),
        _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(const void*)(r + 0 * (ptrdiff_t)rp))));
    const __m256i d1 = _mm256_sub_epi32(
        _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(const void*)(s + 1 * (ptrdiff_t)sp))),
        _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(const void*)(r + 1 * (ptrdiff_t)rp))));
    const __m256i d2 = _mm256_sub_epi32(
        _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(const void*)(s + 2 * (ptrdiff_t)sp))),
        _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(const void*)(r + 2 * (ptrdiff_t)rp))));
    const __m256i d3 = _mm256_sub_epi32(
        _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(const void*)(s + 3 * (ptrdiff_t)sp))),
        _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(const void*)(r + 3 * (ptrdiff_t)rp))));
    const __m256i t0 = _mm256_add_epi32(d0, d1), t1 = _mm256_sub_epi32(d0, d1);
    const __m256i t2 = _mm256_add_epi32(d2, d3), t3 = _mm256_sub_epi32(d2, d3);
    const __m256i h0 = _mm256_add_epi32(t0, t2), h1 = _mm256_add_epi32(t1, t3);
    const __m256i h2 = _mm256_sub_epi32(t0, t2), h3 = _mm256_sub_epi32(t1, t3);
    const __m256i p0 = _mm256_unpacklo_epi32(h0, h1), p1 = _mm256_unpacklo_epi32(h2, h3);
    const __m256i p2 = _mm256_unpackhi_epi32(h0, h1), p3 = _mm256_unpackhi_epi32(h2, h3);
    const __m256i T0 = _mm256_unpacklo_epi64(p0, p1), T1 = _mm256_unpackhi_epi64(p0, p1);
    const __m256i T2 = _mm256_unpacklo_epi64(p2, p3), T3 = _mm256_unpackhi_epi64(p2, p3);
    const __m256i u0 = _mm256_add_epi32(T0, T1), u1 = _mm256_sub_epi32(T0, T1);
    const __m256i u2 = _mm256_add_epi32(T2, T3), u3 = _mm256_sub_epi32(T2, T3);
    const __m256i m0 = _mm256_max_epi32(_mm256_abs_epi32(u0), _mm256_abs_epi32(u2));
    const __m256i m1 = _mm256_max_epi32(_mm256_abs_epi32(u1), _mm256_abs_epi32(u3));
    return _mm256_add_epi32(m0, m1);
}

static inline __m128i satd_4x4_u10_sse2(const uint16_t* s, int32_t sp, const uint16_t* r, int32_t rp) {
    const __m128i d0 = _mm_sub_epi16(_mm_loadl_epi64((const __m128i*)(const void*)(s + 0 * (ptrdiff_t)sp)),
                                     _mm_loadl_epi64((const __m128i*)(const void*)(r + 0 * (ptrdiff_t)rp)));
    const __m128i d1 = _mm_sub_epi16(_mm_loadl_epi64((const __m128i*)(const void*)(s + 1 * (ptrdiff_t)sp)),
                                     _mm_loadl_epi64((const __m128i*)(const void*)(r + 1 * (ptrdiff_t)rp)));
    const __m128i d2 = _mm_sub_epi16(_mm_loadl_epi64((const __m128i*)(const void*)(s + 2 * (ptrdiff_t)sp)),
                                     _mm_loadl_epi64((const __m128i*)(const void*)(r + 2 * (ptrdiff_t)rp)));
    const __m128i d3 = _mm_sub_epi16(_mm_loadl_epi64((const __m128i*)(const void*)(s + 3 * (ptrdiff_t)sp)),
                                     _mm_loadl_epi64((const __m128i*)(const void*)(r + 3 * (ptrdiff_t)rp)));
    const __m128i t0 = _mm_add_epi16(d0, d1), t1 = _mm_sub_epi16(d0, d1);
    const __m128i t2 = _mm_add_epi16(d2, d3), t3 = _mm_sub_epi16(d2, d3);
    const __m128i h0 = _mm_add_epi16(t0, t2), h1 = _mm_add_epi16(t1, t3);
    const __m128i h2 = _mm_sub_epi16(t0, t2), h3 = _mm_sub_epi16(t1, t3);
    const __m128i p0 = _mm_unpacklo_epi16(h0, h1), p2 = _mm_unpacklo_epi16(h2, h3);
    const __m128i q0 = _mm_unpacklo_epi32(p0, p2), q1 = _mm_unpackhi_epi32(p0, p2);
    const __m128i T0 = q0;
    const __m128i T1 = _mm_unpackhi_epi64(q0, q0);
    const __m128i T2 = q1;
    const __m128i T3 = _mm_unpackhi_epi64(q1, q1);
    const __m128i u0 = _mm_add_epi16(T0, T1), u1 = _mm_sub_epi16(T0, T1);
    const __m128i u2 = _mm_add_epi16(T2, T3), u3 = _mm_sub_epi16(T2, T3);
    const __m128i m0 = _mm_max_epi16(_mm_abs_epi16(u0), _mm_abs_epi16(u2));
    const __m128i m1 = _mm_max_epi16(_mm_abs_epi16(u1), _mm_abs_epi16(u3));
    return _mm_move_epi64(_mm_add_epi16(m0, m1));
}

static inline __m256i satd_4x4x4_u10_avx2_diff_ones(__m256i d0, __m256i d1, __m256i d2, __m256i d3, __m256i ones16) {
    const __m256i t0 = _mm256_add_epi16(d0, d1), t1 = _mm256_sub_epi16(d0, d1);
    const __m256i t2 = _mm256_add_epi16(d2, d3), t3 = _mm256_sub_epi16(d2, d3);
    const __m256i h0 = _mm256_add_epi16(t0, t2), h1 = _mm256_add_epi16(t1, t3);
    const __m256i h2 = _mm256_sub_epi16(t0, t2), h3 = _mm256_sub_epi16(t1, t3);
    const __m256i p0 = _mm256_unpacklo_epi16(h0, h1), p1 = _mm256_unpackhi_epi16(h0, h1);
    const __m256i p2 = _mm256_unpacklo_epi16(h2, h3), p3 = _mm256_unpackhi_epi16(h2, h3);
    const __m256i q0 = _mm256_unpacklo_epi32(p0, p2), q1 = _mm256_unpackhi_epi32(p0, p2);
    const __m256i q2 = _mm256_unpacklo_epi32(p1, p3), q3 = _mm256_unpackhi_epi32(p1, p3);
    const __m256i T0 = _mm256_unpacklo_epi64(q0, q2), T1 = _mm256_unpackhi_epi64(q0, q2);
    const __m256i T2 = _mm256_unpacklo_epi64(q1, q3), T3 = _mm256_unpackhi_epi64(q1, q3);
    const __m256i u0 = _mm256_add_epi16(T0, T1), u1 = _mm256_sub_epi16(T0, T1);
    const __m256i u2 = _mm256_add_epi16(T2, T3), u3 = _mm256_sub_epi16(T2, T3);
    const __m256i m0 = _mm256_max_epi16(_mm256_abs_epi16(u0), _mm256_abs_epi16(u2));
    const __m256i m1 = _mm256_max_epi16(_mm256_abs_epi16(u1), _mm256_abs_epi16(u3));
    return _mm256_madd_epi16(_mm256_add_epi16(m0, m1), ones16);
}

static inline __m256i satd_4x4x4_u10_avx2_diff(__m256i d0, __m256i d1, __m256i d2, __m256i d3) {
    return satd_4x4x4_u10_avx2_diff_ones(d0, d1, d2, d3, _mm256_set1_epi16(1));
}

static inline __m256i satd_16x4_u10_avx2_ones(const uint16_t* a, int32_t sa, const uint16_t* b, int32_t sb,
                                              __m256i ones16) {
    const __m256i d0 = _mm256_sub_epi16(_mm256_loadu_si256((const __m256i*)(const void*)(a + 0 * (ptrdiff_t)sa)),
                                        _mm256_loadu_si256((const __m256i*)(const void*)(b + 0 * (ptrdiff_t)sb)));
    const __m256i d1 = _mm256_sub_epi16(_mm256_loadu_si256((const __m256i*)(const void*)(a + 1 * (ptrdiff_t)sa)),
                                        _mm256_loadu_si256((const __m256i*)(const void*)(b + 1 * (ptrdiff_t)sb)));
    const __m256i d2 = _mm256_sub_epi16(_mm256_loadu_si256((const __m256i*)(const void*)(a + 2 * (ptrdiff_t)sa)),
                                        _mm256_loadu_si256((const __m256i*)(const void*)(b + 2 * (ptrdiff_t)sb)));
    const __m256i d3 = _mm256_sub_epi16(_mm256_loadu_si256((const __m256i*)(const void*)(a + 3 * (ptrdiff_t)sa)),
                                        _mm256_loadu_si256((const __m256i*)(const void*)(b + 3 * (ptrdiff_t)sb)));
    return satd_4x4x4_u10_avx2_diff_ones(d0, d1, d2, d3, ones16);
}

uint64_t svt_mcd_simd_satd_u16u16_avx2(const uint16_t* a, int32_t sa, const uint16_t* b, int32_t sb, uint32_t w,
                                       uint32_t h, uint64_t bound);

uint64_t svt_mcd_simd_satd_u10u10_avx2(const uint16_t* a, int32_t sa, const uint16_t* b, int32_t sb, uint32_t w,
                                       uint32_t h, uint64_t bound) {
    if ((uint64_t)w * h > 65536ull) {
        return svt_mcd_simd_satd_u16u16_avx2(a, sa, b, sb, w, h, bound);
    }
    if (w == 8u && h == 8u) {
        const __m128i d0lo = _mm_sub_epi16(_mm_loadu_si128((const __m128i*)(const void*)(a + 0 * (ptrdiff_t)sa)),
                                           _mm_loadu_si128((const __m128i*)(const void*)(b + 0 * (ptrdiff_t)sb)));
        const __m128i d1lo = _mm_sub_epi16(_mm_loadu_si128((const __m128i*)(const void*)(a + 1 * (ptrdiff_t)sa)),
                                           _mm_loadu_si128((const __m128i*)(const void*)(b + 1 * (ptrdiff_t)sb)));
        const __m128i d2lo = _mm_sub_epi16(_mm_loadu_si128((const __m128i*)(const void*)(a + 2 * (ptrdiff_t)sa)),
                                           _mm_loadu_si128((const __m128i*)(const void*)(b + 2 * (ptrdiff_t)sb)));
        const __m128i d3lo = _mm_sub_epi16(_mm_loadu_si128((const __m128i*)(const void*)(a + 3 * (ptrdiff_t)sa)),
                                           _mm_loadu_si128((const __m128i*)(const void*)(b + 3 * (ptrdiff_t)sb)));
        const __m128i d0hi = _mm_sub_epi16(_mm_loadu_si128((const __m128i*)(const void*)(a + 4 * (ptrdiff_t)sa)),
                                           _mm_loadu_si128((const __m128i*)(const void*)(b + 4 * (ptrdiff_t)sb)));
        const __m128i d1hi = _mm_sub_epi16(_mm_loadu_si128((const __m128i*)(const void*)(a + 5 * (ptrdiff_t)sa)),
                                           _mm_loadu_si128((const __m128i*)(const void*)(b + 5 * (ptrdiff_t)sb)));
        const __m128i d2hi = _mm_sub_epi16(_mm_loadu_si128((const __m128i*)(const void*)(a + 6 * (ptrdiff_t)sa)),
                                           _mm_loadu_si128((const __m128i*)(const void*)(b + 6 * (ptrdiff_t)sb)));
        const __m128i d3hi = _mm_sub_epi16(_mm_loadu_si128((const __m128i*)(const void*)(a + 7 * (ptrdiff_t)sa)),
                                           _mm_loadu_si128((const __m128i*)(const void*)(b + 7 * (ptrdiff_t)sb)));
        const __m256i d0   = _mm256_inserti128_si256(_mm256_castsi128_si256(d0lo), d0hi, 1);
        const __m256i d1   = _mm256_inserti128_si256(_mm256_castsi128_si256(d1lo), d1hi, 1);
        const __m256i d2   = _mm256_inserti128_si256(_mm256_castsi128_si256(d2lo), d2hi, 1);
        const __m256i d3   = _mm256_inserti128_si256(_mm256_castsi128_si256(d3lo), d3hi, 1);
        return sad_hsum256_epi32(satd_4x4x4_u10_avx2_diff(d0, d1, d2, d3));
    }
    if (w == 16u && h == 16u) {
        const __m256i ones16 = _mm256_set1_epi16(1);
        __m256i       acc0   = satd_16x4_u10_avx2_ones(a + 0 * (ptrdiff_t)sa, sa, b + 0 * (ptrdiff_t)sb, sb, ones16);
        if (bound) {
            const uint64_t s0 = sad_hsum256_epi32(acc0);
            if (s0 >= bound) {
                return s0;
            }
        }
        __m256i acc1 = satd_16x4_u10_avx2_ones(a + 4 * (ptrdiff_t)sa, sa, b + 4 * (ptrdiff_t)sb, sb, ones16);
        acc0         = _mm256_add_epi32(acc0, acc1);
        if (bound) {
            const uint64_t s1 = sad_hsum256_epi32(acc0);
            if (s1 >= bound) {
                return s1;
            }
        }
        acc1 = satd_16x4_u10_avx2_ones(a + 8 * (ptrdiff_t)sa, sa, b + 8 * (ptrdiff_t)sb, sb, ones16);
        acc0 = _mm256_add_epi32(acc0, acc1);
        if (bound) {
            const uint64_t s2 = sad_hsum256_epi32(acc0);
            if (s2 >= bound) {
                return s2;
            }
        }
        acc1 = satd_16x4_u10_avx2_ones(a + 12 * (ptrdiff_t)sa, sa, b + 12 * (ptrdiff_t)sb, sb, ones16);
        return sad_hsum256_epi32(_mm256_add_epi32(acc0, acc1));
    }

    const __m128i ones16 = _mm_set1_epi16(1);
    __m256i       acc256 = _mm256_setzero_si256();
    __m128i       acc128 = _mm_setzero_si128();

    for (uint32_t y = 0; y + 4u <= h; y += 4u) {
        const uint16_t* ay = a + (ptrdiff_t)y * sa;
        const uint16_t* by = b + (ptrdiff_t)y * sb;
        uint32_t        x  = 0;
        for (; x + 16u <= w; x += 16u) {
            const __m256i d0 = _mm256_sub_epi16(
                _mm256_loadu_si256((const __m256i*)(const void*)(ay + 0 * (ptrdiff_t)sa + x)),
                _mm256_loadu_si256((const __m256i*)(const void*)(by + 0 * (ptrdiff_t)sb + x)));
            const __m256i d1 = _mm256_sub_epi16(
                _mm256_loadu_si256((const __m256i*)(const void*)(ay + 1 * (ptrdiff_t)sa + x)),
                _mm256_loadu_si256((const __m256i*)(const void*)(by + 1 * (ptrdiff_t)sb + x)));
            const __m256i d2 = _mm256_sub_epi16(
                _mm256_loadu_si256((const __m256i*)(const void*)(ay + 2 * (ptrdiff_t)sa + x)),
                _mm256_loadu_si256((const __m256i*)(const void*)(by + 2 * (ptrdiff_t)sb + x)));
            const __m256i d3 = _mm256_sub_epi16(
                _mm256_loadu_si256((const __m256i*)(const void*)(ay + 3 * (ptrdiff_t)sa + x)),
                _mm256_loadu_si256((const __m256i*)(const void*)(by + 3 * (ptrdiff_t)sb + x)));
            acc256 = _mm256_add_epi32(acc256, satd_4x4x4_u10_avx2_diff(d0, d1, d2, d3));
        }
        if (x + 8u <= w) {
            const __m128i d0 = _mm_sub_epi16(
                _mm_loadu_si128((const __m128i*)(const void*)(ay + 0 * (ptrdiff_t)sa + x)),
                _mm_loadu_si128((const __m128i*)(const void*)(by + 0 * (ptrdiff_t)sb + x)));
            const __m128i d1 = _mm_sub_epi16(
                _mm_loadu_si128((const __m128i*)(const void*)(ay + 1 * (ptrdiff_t)sa + x)),
                _mm_loadu_si128((const __m128i*)(const void*)(by + 1 * (ptrdiff_t)sb + x)));
            const __m128i d2 = _mm_sub_epi16(
                _mm_loadu_si128((const __m128i*)(const void*)(ay + 2 * (ptrdiff_t)sa + x)),
                _mm_loadu_si128((const __m128i*)(const void*)(by + 2 * (ptrdiff_t)sb + x)));
            const __m128i d3 = _mm_sub_epi16(
                _mm_loadu_si128((const __m128i*)(const void*)(ay + 3 * (ptrdiff_t)sa + x)),
                _mm_loadu_si128((const __m128i*)(const void*)(by + 3 * (ptrdiff_t)sb + x)));
            const __m128i t0 = _mm_add_epi16(d0, d1), t1 = _mm_sub_epi16(d0, d1);
            const __m128i t2 = _mm_add_epi16(d2, d3), t3 = _mm_sub_epi16(d2, d3);
            const __m128i h0 = _mm_add_epi16(t0, t2), h1 = _mm_add_epi16(t1, t3);
            const __m128i h2 = _mm_sub_epi16(t0, t2), h3 = _mm_sub_epi16(t1, t3);
            const __m128i p0 = _mm_unpacklo_epi16(h0, h1), p1 = _mm_unpackhi_epi16(h0, h1);
            const __m128i p2 = _mm_unpacklo_epi16(h2, h3), p3 = _mm_unpackhi_epi16(h2, h3);
            const __m128i q0 = _mm_unpacklo_epi32(p0, p2), q1 = _mm_unpackhi_epi32(p0, p2);
            const __m128i q2 = _mm_unpacklo_epi32(p1, p3), q3 = _mm_unpackhi_epi32(p1, p3);
            const __m128i T0 = _mm_unpacklo_epi64(q0, q2), T1 = _mm_unpackhi_epi64(q0, q2);
            const __m128i T2 = _mm_unpacklo_epi64(q1, q3), T3 = _mm_unpackhi_epi64(q1, q3);
            const __m128i u0 = _mm_add_epi16(T0, T1), u1 = _mm_sub_epi16(T0, T1);
            const __m128i u2 = _mm_add_epi16(T2, T3), u3 = _mm_sub_epi16(T2, T3);
            const __m128i m0 = _mm_max_epi16(_mm_abs_epi16(u0), _mm_abs_epi16(u2));
            const __m128i m1 = _mm_max_epi16(_mm_abs_epi16(u1), _mm_abs_epi16(u3));
            acc128           = _mm_add_epi32(acc128, _mm_madd_epi16(_mm_add_epi16(m0, m1), ones16));
            x += 8u;
        }
        if (x + 4u <= w) {
            const __m128i s4 = satd_4x4_u10_sse2(ay + x, sa, by + x, sb);
            acc128           = _mm_add_epi32(acc128, _mm_madd_epi16(s4, ones16));
        }
        if (bound && y + 4u < h) {
            __m128i s128          = _mm_add_epi32(acc128, _mm_shuffle_epi32(acc128, _MM_SHUFFLE(1, 0, 3, 2)));
            s128                  = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, _MM_SHUFFLE(2, 3, 0, 1)));
            const uint64_t so_far = sad_hsum256_epi32(acc256) + (uint64_t)(uint32_t)_mm_cvtsi128_si32(s128);
            if (so_far >= bound) {
                return so_far;
            }
        }
    }
    __m128i s128 = _mm_add_epi32(acc128, _mm_shuffle_epi32(acc128, _MM_SHUFFLE(1, 0, 3, 2)));
    s128         = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, _MM_SHUFFLE(2, 3, 0, 1)));
    return sad_hsum256_epi32(acc256) + (uint64_t)(uint32_t)_mm_cvtsi128_si32(s128);
}

uint64_t svt_mcd_simd_satd_u16u16_avx2(const uint16_t* a, int32_t sa, const uint16_t* b, int32_t sb, uint32_t w,
                                       uint32_t h, uint64_t bound) {
    const __m256i z256   = _mm256_setzero_si256();
    const __m128i z128   = _mm_setzero_si128();
    __m256i       acc256 = _mm256_setzero_si256();
    __m128i       acc128 = _mm_setzero_si128();

    for (uint32_t y = 0; y + 4u <= h; y += 4u) {
        uint32_t x = 0;
        for (; x + 8u <= w; x += 8u) {
            const __m256i v = satd_8x4_u16_avx2(a + (ptrdiff_t)y * sa + x, sa, b + (ptrdiff_t)y * sb + x, sb);
            acc256 = _mm256_add_epi64(acc256,
                                      _mm256_add_epi64(_mm256_unpacklo_epi32(v, z256), _mm256_unpackhi_epi32(v, z256)));
        }
        if (x + 4u <= w) {
            const __m128i v = satd_4x4_u16_sse2(a + (ptrdiff_t)y * sa + x, sa, b + (ptrdiff_t)y * sb + x, sb);
            acc128 = _mm_add_epi64(acc128, _mm_add_epi64(_mm_unpacklo_epi32(v, z128), _mm_unpackhi_epi32(v, z128)));
        }
        if (bound) {
            const __m128i  s128   = _mm_add_epi64(acc128, _mm_unpackhi_epi64(acc128, acc128));
            const uint64_t so_far = sad_hsum256_epi64(acc256) + (uint64_t)_mm_cvtsi128_si64(s128);
            if (so_far >= bound) {
                return so_far;
            }
        }
    }
    const __m128i s128 = _mm_add_epi64(acc128, _mm_unpackhi_epi64(acc128, acc128));
    return sad_hsum256_epi64(acc256) + (uint64_t)_mm_cvtsi128_si64(s128);
}
