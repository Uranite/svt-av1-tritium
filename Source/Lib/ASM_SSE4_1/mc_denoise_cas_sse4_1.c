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
// -msse4.1, -ffp-contract=off: float ops bit-match scalar C reference
#include <smmintrin.h>
#include <stdint.h>
#include <string.h>

#include "mc_denoise_cas.h"
#include "common_dsp_rtcd.h"

static inline __m128 cas_sharpen_sse4_1(__m128i a, __m128i b, __m128i c, __m128i d, __m128i e, __m128i f, __m128i g,
                                        __m128i h, __m128i i, __m128 vsharp, __m128i vlimit) {
    const __m128 vzero = _mm_setzero_ps();
    const __m128 vone  = _mm_set1_ps(1.0f);
    const __m128 vfour = _mm_set1_ps(4.0f);

    __m128i mn  = _mm_min_epi32(_mm_min_epi32(_mm_min_epi32(d, e), _mm_min_epi32(f, b)), h);
    __m128i mn2 = _mm_min_epi32(_mm_min_epi32(_mm_min_epi32(mn, a), _mm_min_epi32(c, g)), i);
    mn          = _mm_add_epi32(mn, mn2);

    __m128i mx  = _mm_max_epi32(_mm_max_epi32(_mm_max_epi32(d, e), _mm_max_epi32(f, b)), h);
    __m128i mx2 = _mm_max_epi32(_mm_max_epi32(_mm_max_epi32(mx, a), _mm_max_epi32(c, g)), i);
    mx          = _mm_add_epi32(mx, mx2);

    __m128i dist = _mm_min_epi32(mn, _mm_sub_epi32(vlimit, mx));
    __m128  fmx  = _mm_cvtepi32_ps(mx);
    __m128  amp  = _mm_div_ps(_mm_cvtepi32_ps(dist), fmx);
    // const 2nd operand -> NaN (mx==0) resolves to 0.0
    amp = _mm_max_ps(amp, vzero);
    amp = _mm_min_ps(amp, vone);
    amp = _mm_sqrt_ps(amp);

    __m128 w    = _mm_mul_ps(amp, vsharp);
    __m128 sum4 = _mm_cvtepi32_ps(_mm_add_epi32(_mm_add_epi32(b, d), _mm_add_epi32(f, h)));
    __m128 num  = _mm_add_ps(_mm_mul_ps(sum4, w), _mm_cvtepi32_ps(e));
    __m128 den  = _mm_add_ps(_mm_mul_ps(vfour, w), vone);
    return _mm_div_ps(num, den);
}

static inline __m128i load4_u8_epi32_sse4_1(const uint8_t* p) {
    uint32_t raw;
    memcpy(&raw, p, sizeof(raw));
    return _mm_cvtepu8_epi32(_mm_cvtsi32_si128((int32_t)raw));
}

void svt_mcd_simd_cas_row_u8_sse4_1(const uint8_t* above, const uint8_t* cur, const uint8_t* below, uint8_t* dst,
                                    uint32_t width, float sharp_weight, int32_t limit, int32_t peak) {
    const __m128  vsharp = _mm_set1_ps(sharp_weight);
    const __m128  vhalf  = _mm_set1_ps(0.5f);
    const __m128i vlimit = _mm_set1_epi32(limit);
    const __m128i vzeroi = _mm_setzero_si128();
    const __m128i vpeak  = _mm_set1_epi32(peak);

    uint32_t x = 1;
    for (; x + 4 < width; x += 4) {
        __m128i a = load4_u8_epi32_sse4_1(above + x - 1);
        __m128i b = load4_u8_epi32_sse4_1(above + x);
        __m128i c = load4_u8_epi32_sse4_1(above + x + 1);
        __m128i d = load4_u8_epi32_sse4_1(cur + x - 1);
        __m128i e = load4_u8_epi32_sse4_1(cur + x);
        __m128i f = load4_u8_epi32_sse4_1(cur + x + 1);
        __m128i g = load4_u8_epi32_sse4_1(below + x - 1);
        __m128i h = load4_u8_epi32_sse4_1(below + x);
        __m128i i = load4_u8_epi32_sse4_1(below + x + 1);

        __m128  res = cas_sharpen_sse4_1(a, b, c, d, e, f, g, h, i, vsharp, vlimit);
        __m128i iv  = _mm_cvttps_epi32(_mm_add_ps(res, vhalf));
        iv          = _mm_min_epi32(_mm_max_epi32(iv, vzeroi), vpeak);

        __m128i  p16  = _mm_packus_epi32(iv, iv);
        __m128i  p8   = _mm_packus_epi16(p16, p16);
        uint32_t out4 = (uint32_t)_mm_cvtsi128_si32(p8);
        memcpy(dst + x, &out4, sizeof(out4));
    }
    if (x + 1 < width) {
        svt_mcd_simd_cas_row_u8_c(
            above + x - 1, cur + x - 1, below + x - 1, dst + x - 1, width - x + 1, sharp_weight, limit, peak);
    }
}

void svt_mcd_simd_cas_row_u16_sse4_1(const uint16_t* above, const uint16_t* cur, const uint16_t* below, uint16_t* dst,
                                     uint32_t width, float sharp_weight, int32_t limit, int32_t peak) {
    const __m128  vsharp = _mm_set1_ps(sharp_weight);
    const __m128  vhalf  = _mm_set1_ps(0.5f);
    const __m128i vlimit = _mm_set1_epi32(limit);
    const __m128i vzeroi = _mm_setzero_si128();
    const __m128i vpeak  = _mm_set1_epi32(peak);

    uint32_t x = 1;
    for (; x + 4 < width; x += 4) {
        __m128i a = _mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i*)(const void*)(above + x - 1)));
        __m128i b = _mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i*)(const void*)(above + x)));
        __m128i c = _mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i*)(const void*)(above + x + 1)));
        __m128i d = _mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i*)(const void*)(cur + x - 1)));
        __m128i e = _mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i*)(const void*)(cur + x)));
        __m128i f = _mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i*)(const void*)(cur + x + 1)));
        __m128i g = _mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i*)(const void*)(below + x - 1)));
        __m128i h = _mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i*)(const void*)(below + x)));
        __m128i i = _mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i*)(const void*)(below + x + 1)));

        __m128  res = cas_sharpen_sse4_1(a, b, c, d, e, f, g, h, i, vsharp, vlimit);
        __m128i iv  = _mm_cvttps_epi32(_mm_add_ps(res, vhalf));
        iv          = _mm_min_epi32(_mm_max_epi32(iv, vzeroi), vpeak);

        __m128i p16 = _mm_packus_epi32(iv, iv);
        _mm_storel_epi64((__m128i*)(void*)(dst + x), p16);
    }
    if (x + 1 < width) {
        svt_mcd_simd_cas_row_u16_c(
            above + x - 1, cur + x - 1, below + x - 1, dst + x - 1, width - x + 1, sharp_weight, limit, peak);
    }
}
