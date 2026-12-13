/*
 * MIT License
 *
 * Copyright (c) 2020, Holy Wu (VapourSynth-CAS)
 * Copyright (c) 2026, Uranite
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */
// -mavx512f,bw,dq,vl, -ffp-contract=off: float ops bit-match scalar C reference
#include "definitions.h"

#if EN_AVX512_SUPPORT

#include <immintrin.h>
#include <stdint.h>

#include "mc_denoise_cas.h"
#include "common_dsp_rtcd.h"

static inline __m512 cas_sharpen_avx512(__m512i a, __m512i b, __m512i c, __m512i d, __m512i e, __m512i f, __m512i g,
                                        __m512i h, __m512i i, __m512 vsharp, __m512i vlimit) {
    const __m512 vzero = _mm512_setzero_ps();
    const __m512 vone  = _mm512_set1_ps(1.0f);
    const __m512 vfour = _mm512_set1_ps(4.0f);

    __m512i mn  = _mm512_min_epi32(_mm512_min_epi32(_mm512_min_epi32(d, e), _mm512_min_epi32(f, b)), h);
    __m512i mn2 = _mm512_min_epi32(_mm512_min_epi32(_mm512_min_epi32(mn, a), _mm512_min_epi32(c, g)), i);
    mn          = _mm512_add_epi32(mn, mn2);

    __m512i mx  = _mm512_max_epi32(_mm512_max_epi32(_mm512_max_epi32(d, e), _mm512_max_epi32(f, b)), h);
    __m512i mx2 = _mm512_max_epi32(_mm512_max_epi32(_mm512_max_epi32(mx, a), _mm512_max_epi32(c, g)), i);
    mx          = _mm512_add_epi32(mx, mx2);

    __m512i dist = _mm512_min_epi32(mn, _mm512_sub_epi32(vlimit, mx));
    __m512  fmx  = _mm512_cvtepi32_ps(mx);
    __m512  amp  = _mm512_div_ps(_mm512_cvtepi32_ps(dist), fmx);
    amp          = _mm512_max_ps(amp, vzero);
    amp          = _mm512_min_ps(amp, vone);
    amp          = _mm512_sqrt_ps(amp);

    __m512 w    = _mm512_mul_ps(amp, vsharp);
    __m512 sum4 = _mm512_cvtepi32_ps(_mm512_add_epi32(_mm512_add_epi32(b, d), _mm512_add_epi32(f, h)));
    __m512 num  = _mm512_add_ps(_mm512_mul_ps(sum4, w), _mm512_cvtepi32_ps(e));
    __m512 den  = _mm512_add_ps(_mm512_mul_ps(vfour, w), vone);
    return _mm512_div_ps(num, den);
}

void svt_mcd_simd_cas_row_u8_avx512(const uint8_t* above, const uint8_t* cur, const uint8_t* below, uint8_t* dst, uint32_t width,
                           float sharp_weight, int32_t limit, int32_t peak) {
    const __m512  vsharp = _mm512_set1_ps(sharp_weight);
    const __m512  vhalf  = _mm512_set1_ps(0.5f);
    const __m512i vlimit = _mm512_set1_epi32(limit);
    const __m512i vzeroi = _mm512_setzero_si512();
    const __m512i vpeak  = _mm512_set1_epi32(peak);

    uint32_t x = 1;
    for (; x + 16 < width; x += 16) {
        __m512i a = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(const void*)(above + x - 1)));
        __m512i b = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(const void*)(above + x)));
        __m512i c = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(const void*)(above + x + 1)));
        __m512i d = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(const void*)(cur + x - 1)));
        __m512i e = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(const void*)(cur + x)));
        __m512i f = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(const void*)(cur + x + 1)));
        __m512i g = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(const void*)(below + x - 1)));
        __m512i h = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(const void*)(below + x)));
        __m512i i = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(const void*)(below + x + 1)));

        __m512  res = cas_sharpen_avx512(a, b, c, d, e, f, g, h, i, vsharp, vlimit);
        __m512i iv  = _mm512_cvttps_epi32(_mm512_add_ps(res, vhalf));
        iv          = _mm512_min_epi32(_mm512_max_epi32(iv, vzeroi), vpeak);

        __m128i p8 = _mm512_cvtusepi32_epi8(iv);
        _mm_storeu_si128((__m128i*)(void*)(dst + x), p8);
    }
    if (x + 1 < width) {
        svt_mcd_simd_cas_row_u8_c(above + x - 1, cur + x - 1, below + x - 1, dst + x - 1, width - x + 1, sharp_weight,
                                  limit, peak);
    }
}

void svt_mcd_simd_cas_row_u16_avx512(const uint16_t* above, const uint16_t* cur, const uint16_t* below, uint16_t* dst,
                            uint32_t width, float sharp_weight, int32_t limit, int32_t peak) {
    const __m512  vsharp = _mm512_set1_ps(sharp_weight);
    const __m512  vhalf  = _mm512_set1_ps(0.5f);
    const __m512i vlimit = _mm512_set1_epi32(limit);
    const __m512i vzeroi = _mm512_setzero_si512();
    const __m512i vpeak  = _mm512_set1_epi32(peak);

    uint32_t x = 1;
    for (; x + 16 < width; x += 16) {
        __m512i a = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(const void*)(above + x - 1)));
        __m512i b = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(const void*)(above + x)));
        __m512i c = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(const void*)(above + x + 1)));
        __m512i d = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(const void*)(cur + x - 1)));
        __m512i e = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(const void*)(cur + x)));
        __m512i f = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(const void*)(cur + x + 1)));
        __m512i g = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(const void*)(below + x - 1)));
        __m512i h = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(const void*)(below + x)));
        __m512i i = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(const void*)(below + x + 1)));

        __m512  res = cas_sharpen_avx512(a, b, c, d, e, f, g, h, i, vsharp, vlimit);
        __m512i iv  = _mm512_cvttps_epi32(_mm512_add_ps(res, vhalf));
        iv          = _mm512_min_epi32(_mm512_max_epi32(iv, vzeroi), vpeak);

        __m256i p16 = _mm512_cvtusepi32_epi16(iv);
        _mm256_storeu_si256((__m256i*)(void*)(dst + x), p16);
    }
    if (x + 1 < width) {
        svt_mcd_simd_cas_row_u16_c(above + x - 1, cur + x - 1, below + x - 1, dst + x - 1, width - x + 1, sharp_weight,
                                   limit, peak);
    }
}

#endif /* EN_AVX512_SUPPORT */
