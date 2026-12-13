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
// -mavx2, -ffp-contract=off: float ops bit-match scalar C reference
#include <immintrin.h>
#include <math.h>
#include <stdint.h>

#include "mc_denoise_cas.h"
#include "common_dsp_rtcd.h"

static inline __m256 cas_sharpen_avx2(__m256i a, __m256i b, __m256i c, __m256i d, __m256i e, __m256i f, __m256i g,
                                      __m256i h, __m256i i, __m256 vsharp, __m256i vlimit) {
    const __m256 vzero = _mm256_setzero_ps();
    const __m256 vone  = _mm256_set1_ps(1.0f);
    const __m256 vfour = _mm256_set1_ps(4.0f);

    __m256i mn  = _mm256_min_epi32(_mm256_min_epi32(_mm256_min_epi32(d, e), _mm256_min_epi32(f, b)), h);
    __m256i mn2 = _mm256_min_epi32(_mm256_min_epi32(_mm256_min_epi32(mn, a), _mm256_min_epi32(c, g)), i);
    mn          = _mm256_add_epi32(mn, mn2);

    __m256i mx  = _mm256_max_epi32(_mm256_max_epi32(_mm256_max_epi32(d, e), _mm256_max_epi32(f, b)), h);
    __m256i mx2 = _mm256_max_epi32(_mm256_max_epi32(_mm256_max_epi32(mx, a), _mm256_max_epi32(c, g)), i);
    mx          = _mm256_add_epi32(mx, mx2);

    __m256i dist = _mm256_min_epi32(mn, _mm256_sub_epi32(vlimit, mx));
    __m256  fmx  = _mm256_cvtepi32_ps(mx);
    __m256  amp  = _mm256_div_ps(_mm256_cvtepi32_ps(dist), fmx);
    // const 2nd operand -> NaN (mx==0) resolves to 0.0
    amp = _mm256_max_ps(amp, vzero);
    amp = _mm256_min_ps(amp, vone);
    amp = _mm256_sqrt_ps(amp);

    __m256 w    = _mm256_mul_ps(amp, vsharp);
    __m256 sum4 = _mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_add_epi32(b, d), _mm256_add_epi32(f, h)));
    __m256 num  = _mm256_add_ps(_mm256_mul_ps(sum4, w), _mm256_cvtepi32_ps(e));
    __m256 den  = _mm256_add_ps(_mm256_mul_ps(vfour, w), vone);
    return _mm256_div_ps(num, den);
}

void svt_mcd_simd_cas_row_u8_avx2(const uint8_t* above, const uint8_t* cur, const uint8_t* below, uint8_t* dst, uint32_t width,
                         float sharp_weight, int32_t limit, int32_t peak) {
    const __m256  vsharp = _mm256_set1_ps(sharp_weight);
    const __m256  vhalf  = _mm256_set1_ps(0.5f);
    const __m256i vlimit = _mm256_set1_epi32(limit);
    const __m256i vzeroi = _mm256_setzero_si256();
    const __m256i vpeak  = _mm256_set1_epi32(peak);

    uint32_t x = 1;
    for (; x + 8 < width; x += 8) {
        __m256i a = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(const void*)(above + x - 1)));
        __m256i b = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(const void*)(above + x)));
        __m256i c = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(const void*)(above + x + 1)));
        __m256i d = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(const void*)(cur + x - 1)));
        __m256i e = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(const void*)(cur + x)));
        __m256i f = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(const void*)(cur + x + 1)));
        __m256i g = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(const void*)(below + x - 1)));
        __m256i h = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(const void*)(below + x)));
        __m256i i = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(const void*)(below + x + 1)));

        __m256  res = cas_sharpen_avx2(a, b, c, d, e, f, g, h, i, vsharp, vlimit);
        __m256i iv  = _mm256_cvttps_epi32(_mm256_add_ps(res, vhalf));
        iv          = _mm256_min_epi32(_mm256_max_epi32(iv, vzeroi), vpeak);

        __m128i lo  = _mm256_castsi256_si128(iv);
        __m128i hi  = _mm256_extracti128_si256(iv, 1);
        __m128i p16 = _mm_packus_epi32(lo, hi);
        __m128i p8  = _mm_packus_epi16(p16, p16);
        _mm_storel_epi64((__m128i*)(void*)(dst + x), p8);
    }
    if (x + 1 < width) {
        svt_mcd_simd_cas_row_u8_c(above + x - 1, cur + x - 1, below + x - 1, dst + x - 1, width - x + 1, sharp_weight,
                                  limit, peak);
    }
}

void svt_mcd_simd_cas_row_u16_avx2(const uint16_t* above, const uint16_t* cur, const uint16_t* below, uint16_t* dst,
                          uint32_t width, float sharp_weight, int32_t limit, int32_t peak) {
    const __m256  vsharp = _mm256_set1_ps(sharp_weight);
    const __m256  vhalf  = _mm256_set1_ps(0.5f);
    const __m256i vlimit = _mm256_set1_epi32(limit);
    const __m256i vzeroi = _mm256_setzero_si256();
    const __m256i vpeak  = _mm256_set1_epi32(peak);

    uint32_t x = 1;
    for (; x + 8 < width; x += 8) {
        __m256i a = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(const void*)(above + x - 1)));
        __m256i b = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(const void*)(above + x)));
        __m256i c = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(const void*)(above + x + 1)));
        __m256i d = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(const void*)(cur + x - 1)));
        __m256i e = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(const void*)(cur + x)));
        __m256i f = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(const void*)(cur + x + 1)));
        __m256i g = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(const void*)(below + x - 1)));
        __m256i h = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(const void*)(below + x)));
        __m256i i = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(const void*)(below + x + 1)));

        __m256  res = cas_sharpen_avx2(a, b, c, d, e, f, g, h, i, vsharp, vlimit);
        __m256i iv  = _mm256_cvttps_epi32(_mm256_add_ps(res, vhalf));
        iv          = _mm256_min_epi32(_mm256_max_epi32(iv, vzeroi), vpeak);

        __m128i lo  = _mm256_castsi256_si128(iv);
        __m128i hi  = _mm256_extracti128_si256(iv, 1);
        __m128i p16 = _mm_packus_epi32(lo, hi);
        _mm_storeu_si128((__m128i*)(void*)(dst + x), p16);
    }
    if (x + 1 < width) {
        svt_mcd_simd_cas_row_u16_c(above + x - 1, cur + x - 1, below + x - 1, dst + x - 1, width - x + 1, sharp_weight,
                                   limit, peak);
    }
}
