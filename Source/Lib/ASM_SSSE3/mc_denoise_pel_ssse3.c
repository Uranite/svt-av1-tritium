/*
 * Copyright (c) 2006, A.G.Balakhnin aka Fizick (MVTools)
 * Copyright (c) 2024-2026, Fredrik Mellbin (MVUtensils)
 * Copyright (c) 2026, Uranite
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */
// bit-identical to scalar reference in mc_denoise_pel.c

#include <tmmintrin.h>
#include <string.h>

#include "mc_denoise.h"
#include "mc_denoise_simd.h"
#include "common_dsp_rtcd.h"

static inline uint32_t pel_minu(uint32_t a, uint32_t b) {
    return a < b ? a : b;
}

void svt_mcd_simd_reduce_row_u8_ssse3(const uint8_t* src, uint32_t sstride, uint32_t src_w, uint32_t src_h, uint32_t y,
                                      uint32_t w2, uint32_t h2, int32_t rfilter, uint8_t* dst, uint8_t* tmp) {
    const uint32_t y0 = pel_minu(2u * y, src_h - 1u);
    const uint32_t y1 = pel_minu(2u * y + 1u, src_h - 1u);
    const uint8_t* r0 = src + (size_t)y0 * sstride;
    const uint8_t* r1 = src + (size_t)y1 * sstride;
    const __m128i  z  = _mm_setzero_si128();

    if (rfilter == 0) {
        const __m128i ones = _mm_set1_epi8(1);
        const __m128i two  = _mm_set1_epi16(2);
        uint32_t      x    = 0;
        for (; x + 8u <= w2 && 2u * (x + 8u) <= src_w; x += 8u) {
            const __m128i a = _mm_maddubs_epi16(_mm_loadu_si128((const __m128i*)(const void*)(r0 + 2u * x)), ones);
            const __m128i b = _mm_maddubs_epi16(_mm_loadu_si128((const __m128i*)(const void*)(r1 + 2u * x)), ones);
            const __m128i s = _mm_srli_epi16(_mm_add_epi16(_mm_add_epi16(a, b), two), 2);
            _mm_storel_epi64((__m128i*)(void*)(dst + x), _mm_packus_epi16(s, s));
        }
        for (; x < w2; ++x) {
            const uint32_t x0 = pel_minu(2u * x, src_w - 1u);
            const uint32_t x1 = pel_minu(2u * x + 1u, src_w - 1u);
            dst[x]            = (uint8_t)(((uint32_t)r0[x0] + r0[x1] + r1[x0] + r1[x1] + 2u) >> 2);
        }
        return;
    }

    const uint32_t sw2 = w2 * 2u;
    if (rfilter == 1) {
        if (y == 0 || y + 1u >= h2) {
            uint32_t x = 0;
            for (; x + 16u <= src_w; x += 16u) {
                const __m128i a = _mm_loadu_si128((const __m128i*)(const void*)(r0 + x));
                const __m128i b = _mm_loadu_si128((const __m128i*)(const void*)(r1 + x));
                _mm_storeu_si128((__m128i*)(void*)(tmp + x), _mm_avg_epu8(a, b));
            }
            for (; x < src_w; ++x) {
                tmp[x] = (uint8_t)(((uint32_t)r0[x] + r1[x] + 1u) >> 1);
            }
        } else {
            const uint8_t* rm1 = src + (size_t)(2u * y - 1u) * sstride;
            const uint8_t* r2  = src + (size_t)pel_minu(2u * y + 2u, src_h - 1u) * sstride;
            const __m128i  c3  = _mm_set1_epi16(3);
            const __m128i  c4  = _mm_set1_epi16(4);
            uint32_t       x   = 0;
            for (; x + 8u <= src_w; x += 8u) {
                const __m128i a0 = _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i*)(const void*)(rm1 + x)), z);
                const __m128i a1 = _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i*)(const void*)(r0 + x)), z);
                const __m128i a2 = _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i*)(const void*)(r1 + x)), z);
                const __m128i a3 = _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i*)(const void*)(r2 + x)), z);
                const __m128i s  = _mm_add_epi16(_mm_add_epi16(a0, a3), _mm_mullo_epi16(_mm_add_epi16(a1, a2), c3));
                const __m128i v  = _mm_srli_epi16(_mm_add_epi16(s, c4), 3);
                _mm_storel_epi64((__m128i*)(void*)(tmp + x), _mm_packus_epi16(v, v));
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
        const __m128i wlo = _mm_set1_epi16(0x0301);
        const __m128i whi = _mm_set1_epi16(0x0103);
        const __m128i c4  = _mm_set1_epi16(4);
        for (; x + 8u < w2; x += 8u) {
            const __m128i v0 = _mm_maddubs_epi16(_mm_loadu_si128((const __m128i*)(const void*)(tmp + 2u * x - 1u)),
                                                 wlo);
            const __m128i v1 = _mm_maddubs_epi16(_mm_loadu_si128((const __m128i*)(const void*)(tmp + 2u * x + 1u)),
                                                 whi);
            const __m128i s  = _mm_srli_epi16(_mm_add_epi16(_mm_add_epi16(v0, v1), c4), 3);
            _mm_storel_epi64((__m128i*)(void*)(dst + x), _mm_packus_epi16(s, s));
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
        for (; x + 16u <= src_w; x += 16u) {
            const __m128i a = _mm_loadu_si128((const __m128i*)(const void*)(r0 + x));
            const __m128i b = _mm_loadu_si128((const __m128i*)(const void*)(r1 + x));
            _mm_storeu_si128((__m128i*)(void*)(tmp + x), _mm_avg_epu8(a, b));
        }
        for (; x < src_w; ++x) {
            tmp[x] = (uint8_t)(((uint32_t)r0[x] + r1[x] + 1u) >> 1);
        }
    } else {
        const uint8_t* rm2 = src + (size_t)(2u * y - 2u) * sstride;
        const uint8_t* rm1 = src + (size_t)(2u * y - 1u) * sstride;
        const uint8_t* r2  = src + (size_t)pel_minu(2u * y + 2u, src_h - 1u) * sstride;
        const uint8_t* r3  = src + (size_t)pel_minu(2u * y + 3u, src_h - 1u) * sstride;
        const __m128i  c5  = _mm_set1_epi16(5);
        const __m128i  c10 = _mm_set1_epi16(10);
        const __m128i  c16 = _mm_set1_epi16(16);
        uint32_t       x   = 0;
        for (; x + 8u <= src_w; x += 8u) {
            const __m128i a0 = _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i*)(const void*)(rm2 + x)), z);
            const __m128i a1 = _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i*)(const void*)(rm1 + x)), z);
            const __m128i a2 = _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i*)(const void*)(r0 + x)), z);
            const __m128i a3 = _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i*)(const void*)(r1 + x)), z);
            const __m128i a4 = _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i*)(const void*)(r2 + x)), z);
            const __m128i a5 = _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i*)(const void*)(r3 + x)), z);
            const __m128i s  = _mm_add_epi16(
                _mm_add_epi16(_mm_add_epi16(a0, a5), _mm_mullo_epi16(_mm_add_epi16(a1, a4), c5)),
                _mm_mullo_epi16(_mm_add_epi16(a2, a3), c10));
            const __m128i v = _mm_srli_epi16(_mm_add_epi16(s, c16), 5);
            _mm_storel_epi64((__m128i*)(void*)(tmp + x), _mm_packus_epi16(v, v));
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
    const __m128i w0  = _mm_set1_epi16(0x0501);
    const __m128i w1  = _mm_set1_epi16(0x0A0A);
    const __m128i w2v = _mm_set1_epi16(0x0105);
    const __m128i c16 = _mm_set1_epi16(16);
    for (; x + 8u < w2; x += 8u) {
        const __m128i v0 = _mm_maddubs_epi16(_mm_loadu_si128((const __m128i*)(const void*)(tmp + 2u * x - 2u)), w0);
        const __m128i v1 = _mm_maddubs_epi16(_mm_loadu_si128((const __m128i*)(const void*)(tmp + 2u * x)), w1);
        const __m128i v2 = _mm_maddubs_epi16(_mm_loadu_si128((const __m128i*)(const void*)(tmp + 2u * x + 2u)), w2v);
        const __m128i s  = _mm_srli_epi16(_mm_add_epi16(_mm_add_epi16(_mm_add_epi16(v0, v1), v2), c16), 5);
        _mm_storel_epi64((__m128i*)(void*)(dst + x), _mm_packus_epi16(s, s));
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

void svt_mcd_simd_pel_refine_u8_ssse3(const uint8_t* src, uint32_t sstride, uint32_t tw, uint32_t th, uint8_t* dst,
                                      uint32_t dstride, uint32_t maxval, int32_t mode) {
    const int32_t imax = (int32_t)maxval;
    if (maxval < 255u) {
        svt_mcd_simd_pel_refine_u8_c(src, sstride, tw, th, dst, dstride, maxval, mode);
        return;
    }
    const __m128i z    = _mm_setzero_si128();

    switch (mode) {
    case MCD_PEL_BILIN_H:
        for (uint32_t y = 0; y < th; ++y) {
            const uint8_t* s = src + (size_t)y * sstride;
            uint8_t*       d = dst + (size_t)y * dstride;
            uint32_t       x = 0;
            for (; x + 16u < tw; x += 16u) {
                const __m128i a = _mm_loadu_si128((const __m128i*)(const void*)(s + x));
                const __m128i b = _mm_loadu_si128((const __m128i*)(const void*)(s + x + 1u));
                _mm_storeu_si128((__m128i*)(void*)(d + x), _mm_avg_epu8(a, b));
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
            for (; x + 16u <= tw; x += 16u) {
                const __m128i a = _mm_loadu_si128((const __m128i*)(const void*)(s0 + x));
                const __m128i b = _mm_loadu_si128((const __m128i*)(const void*)(s1 + x));
                _mm_storeu_si128((__m128i*)(void*)(d + x), _mm_avg_epu8(a, b));
            }
            for (; x < tw; ++x) {
                d[x] = (uint8_t)(((uint32_t)s0[x] + s1[x] + 1u) >> 1);
            }
        }
        memcpy(dst + (size_t)(th - 1u) * dstride, src + (size_t)(th - 1u) * sstride, tw);
        break;
    case MCD_PEL_BILIN_D: {
        const __m128i c2 = _mm_set1_epi16(2);
        for (uint32_t y = 0; y + 1u < th; ++y) {
            const uint8_t* s0 = src + (size_t)y * sstride;
            const uint8_t* s1 = src + (size_t)(y + 1u) * sstride;
            uint8_t*       d  = dst + (size_t)y * dstride;
            uint32_t       x  = 0;
            for (; x + 8u < tw; x += 8u) {
                const __m128i a0 = _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i*)(const void*)(s0 + x)), z);
                const __m128i a1 = _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i*)(const void*)(s0 + x + 1u)), z);
                const __m128i b0 = _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i*)(const void*)(s1 + x)), z);
                const __m128i b1 = _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i*)(const void*)(s1 + x + 1u)), z);
                const __m128i s  = _mm_srli_epi16(
                    _mm_add_epi16(_mm_add_epi16(_mm_add_epi16(a0, a1), _mm_add_epi16(b0, b1)), c2), 2);
                _mm_storel_epi64((__m128i*)(void*)(d + x), _mm_packus_epi16(s, s));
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
        const __m128i wm1_9 = _mm_set1_epi16(0x09FF);
        const __m128i w9_m1 = _mm_set1_epi16(0xFF09);
        const __m128i c8    = _mm_set1_epi16(8);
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
                for (; x + 8u <= tw - 3u; x += 8u) {
                    const __m128i s_m1 = _mm_loadl_epi64((const __m128i*)(const void*)(s + x - 1u));
                    const __m128i s_0  = _mm_loadl_epi64((const __m128i*)(const void*)(s + x));
                    const __m128i s_1  = _mm_loadl_epi64((const __m128i*)(const void*)(s + x + 1u));
                    const __m128i s_2  = _mm_loadl_epi64((const __m128i*)(const void*)(s + x + 2u));
                    const __m128i p0   = _mm_maddubs_epi16(_mm_unpacklo_epi8(s_m1, s_0), wm1_9);
                    const __m128i p1   = _mm_maddubs_epi16(_mm_unpacklo_epi8(s_1, s_2), w9_m1);
                    const __m128i v    = _mm_srai_epi16(_mm_add_epi16(_mm_add_epi16(p0, p1), c8), 4);
                    _mm_storel_epi64((__m128i*)(void*)(d + x), _mm_packus_epi16(v, v));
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
        const __m128i wm1_9 = _mm_set1_epi16(0x09FF);
        const __m128i w9_m1 = _mm_set1_epi16(0xFF09);
        const __m128i c8    = _mm_set1_epi16(8);
        for (uint32_t y = 0; y < th; ++y) {
            uint8_t* d = dst + (size_t)y * dstride;
            if (y + 1u == th) {
                memcpy(d, src + (size_t)y * sstride, tw);
            } else if (y < 1u || y + 3u >= th) {
                const uint8_t* s0 = src + (size_t)y * sstride;
                const uint8_t* s1 = src + (size_t)(y + 1u) * sstride;
                uint32_t       x  = 0;
                for (; x + 16u <= tw; x += 16u) {
                    const __m128i a = _mm_loadu_si128((const __m128i*)(const void*)(s0 + x));
                    const __m128i b = _mm_loadu_si128((const __m128i*)(const void*)(s1 + x));
                    _mm_storeu_si128((__m128i*)(void*)(d + x), _mm_avg_epu8(a, b));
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
                for (; x + 8u <= tw; x += 8u) {
                    const __m128i s_0 = _mm_loadl_epi64((const __m128i*)(const void*)(r0 + x));
                    const __m128i s_1 = _mm_loadl_epi64((const __m128i*)(const void*)(r1 + x));
                    const __m128i s_2 = _mm_loadl_epi64((const __m128i*)(const void*)(r2 + x));
                    const __m128i s_3 = _mm_loadl_epi64((const __m128i*)(const void*)(r3 + x));
                    const __m128i p0  = _mm_maddubs_epi16(_mm_unpacklo_epi8(s_0, s_1), wm1_9);
                    const __m128i p1  = _mm_maddubs_epi16(_mm_unpacklo_epi8(s_2, s_3), w9_m1);
                    const __m128i v   = _mm_srai_epi16(_mm_add_epi16(_mm_add_epi16(p0, p1), c8), 4);
                    _mm_storel_epi64((__m128i*)(void*)(d + x), _mm_packus_epi16(v, v));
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
        const __m128i w1_m5  = _mm_set1_epi16(0xFB01);
        const __m128i w20_20 = _mm_set1_epi16(0x1414);
        const __m128i wm5_1  = _mm_set1_epi16(0x01FB);
        const __m128i c16    = _mm_set1_epi16(16);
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
                for (; x + 8u <= tw - 4u; x += 8u) {
                    const __m128i s0 = _mm_loadl_epi64((const __m128i*)(const void*)(s + x - 2u));
                    const __m128i s1 = _mm_loadl_epi64((const __m128i*)(const void*)(s + x - 1u));
                    const __m128i s2 = _mm_loadl_epi64((const __m128i*)(const void*)(s + x));
                    const __m128i s3 = _mm_loadl_epi64((const __m128i*)(const void*)(s + x + 1u));
                    const __m128i s4 = _mm_loadl_epi64((const __m128i*)(const void*)(s + x + 2u));
                    const __m128i s5 = _mm_loadl_epi64((const __m128i*)(const void*)(s + x + 3u));
                    const __m128i p0 = _mm_maddubs_epi16(_mm_unpacklo_epi8(s0, s1), w1_m5);
                    const __m128i p1 = _mm_maddubs_epi16(_mm_unpacklo_epi8(s2, s3), w20_20);
                    const __m128i p2 = _mm_maddubs_epi16(_mm_unpacklo_epi8(s4, s5), wm5_1);
                    const __m128i v  = _mm_srai_epi16(_mm_add_epi16(_mm_add_epi16(_mm_add_epi16(p0, p1), p2), c16), 5);
                    _mm_storel_epi64((__m128i*)(void*)(d + x), _mm_packus_epi16(v, v));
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
        const __m128i w1_m5  = _mm_set1_epi16(0xFB01);
        const __m128i w20_20 = _mm_set1_epi16(0x1414);
        const __m128i wm5_1  = _mm_set1_epi16(0x01FB);
        const __m128i c16    = _mm_set1_epi16(16);
        for (uint32_t y = 0; y < th; ++y) {
            uint8_t* d = dst + (size_t)y * dstride;
            if (y + 1u == th) {
                memcpy(d, src + (size_t)y * sstride, tw);
            } else if (y < 2u || y + 4u >= th) {
                const uint8_t* s0 = src + (size_t)y * sstride;
                const uint8_t* s1 = src + (size_t)(y + 1u) * sstride;
                uint32_t       x  = 0;
                for (; x + 16u <= tw; x += 16u) {
                    const __m128i a = _mm_loadu_si128((const __m128i*)(const void*)(s0 + x));
                    const __m128i b = _mm_loadu_si128((const __m128i*)(const void*)(s1 + x));
                    _mm_storeu_si128((__m128i*)(void*)(d + x), _mm_avg_epu8(a, b));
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
                for (; x + 8u <= tw; x += 8u) {
                    const __m128i s0 = _mm_loadl_epi64((const __m128i*)(const void*)(r0 + x));
                    const __m128i s1 = _mm_loadl_epi64((const __m128i*)(const void*)(r1 + x));
                    const __m128i s2 = _mm_loadl_epi64((const __m128i*)(const void*)(r2 + x));
                    const __m128i s3 = _mm_loadl_epi64((const __m128i*)(const void*)(r3 + x));
                    const __m128i s4 = _mm_loadl_epi64((const __m128i*)(const void*)(r4 + x));
                    const __m128i s5 = _mm_loadl_epi64((const __m128i*)(const void*)(r5 + x));
                    const __m128i p0 = _mm_maddubs_epi16(_mm_unpacklo_epi8(s0, s1), w1_m5);
                    const __m128i p1 = _mm_maddubs_epi16(_mm_unpacklo_epi8(s2, s3), w20_20);
                    const __m128i p2 = _mm_maddubs_epi16(_mm_unpacklo_epi8(s4, s5), wm5_1);
                    const __m128i v  = _mm_srai_epi16(_mm_add_epi16(_mm_add_epi16(_mm_add_epi16(p0, p1), p2), c16), 5);
                    _mm_storel_epi64((__m128i*)(void*)(d + x), _mm_packus_epi16(v, v));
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

void svt_mcd_simd_halfpel_h_u8_ssse3(const uint8_t* src, uint32_t sstride, uint32_t w, uint32_t h, uint32_t pad,
                                     uint8_t* dst, uint32_t dstride, uint32_t maxval) {
    svt_mcd_simd_pel_refine_u8_ssse3(src, sstride, w + 2u * pad, h + 2u * pad, dst, dstride, maxval, MCD_PEL_WIENER_H);
}

void svt_mcd_simd_halfpel_v_u8_ssse3(const uint8_t* src, uint32_t sstride, uint32_t w, uint32_t h, uint32_t pad,
                                     uint8_t* dst, uint32_t dstride, uint32_t maxval) {
    svt_mcd_simd_pel_refine_u8_ssse3(src, sstride, w + 2u * pad, h + 2u * pad, dst, dstride, maxval, MCD_PEL_WIENER_V);
}
