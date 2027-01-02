/*
 * Copyright (c) 2006, A.G.Balakhnin aka Fizick (MVTools)
 * Copyright (c) 2024-2026, Fredrik Mellbin (MVUtensils)
 * Copyright (c) 2026, Uranite
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */
// every kernel bit-identical to scalar C reference in mc_denoise_degrain.c

#include <emmintrin.h>
#include <stddef.h>
#include <stdint.h>

#include "mc_denoise.h"
#include "mc_denoise_simd.h"
#include "common_dsp_rtcd.h"

static inline __m128i mullo_epi32_sse2(__m128i a, __m128i b) {
    const __m128i p02 = _mm_mul_epu32(a, b);
    const __m128i p13 = _mm_mul_epu32(_mm_srli_si128(a, 4), _mm_srli_si128(b, 4));
    return _mm_unpacklo_epi32(_mm_shuffle_epi32(p02, _MM_SHUFFLE(0, 0, 2, 0)),
                              _mm_shuffle_epi32(p13, _MM_SHUFFLE(0, 0, 2, 0)));
}

static inline __m128i min_epi32_sse2(__m128i a, __m128i b) {
    const __m128i mask = _mm_cmpgt_epi32(a, b);
    return _mm_or_si128(_mm_and_si128(mask, b), _mm_andnot_si128(mask, a));
}

static inline __m128i max_epi32_sse2(__m128i a, __m128i b) {
    const __m128i mask = _mm_cmpgt_epi32(a, b);
    return _mm_or_si128(_mm_and_si128(mask, a), _mm_andnot_si128(mask, b));
}

static inline __m128i min_epu16_sse2(__m128i a, __m128i b) {
    return _mm_sub_epi16(a, _mm_subs_epu16(a, b));
}

static inline __m128i min_epu32_sse2(__m128i a, __m128i b) {
    const __m128i sign = _mm_set1_epi32((int32_t)0x80000000u);
    return _mm_xor_si128(min_epi32_sse2(_mm_xor_si128(a, sign), _mm_xor_si128(b, sign)), sign);
}

static inline __m128i pack_trunc_u16_sse2(__m128i v) {
    const __m128i s = _mm_srai_epi32(_mm_slli_epi32(v, 16), 16);
    return _mm_packs_epi32(s, s);
}

static inline __m128i packus_epi32_sse2(__m128i v) {
    const __m128i bias = _mm_set1_epi32(0x8000);
    const __m128i xorb = _mm_set1_epi16((short)0x8000);
    return _mm_xor_si128(_mm_packs_epi32(_mm_sub_epi32(v, bias), _mm_sub_epi32(v, bias)), xorb);
}

void svt_mcd_simd_degrain_blk_u8_sse2(uint8_t* dst, int32_t dst_stride, const uint8_t* src, int32_t src_stride,
                                      const uint8_t* const* refs, const int32_t* ref_strides, uint32_t n_refs,
                                      uint16_t wsrc, const uint16_t* wrefs, uint32_t bw, uint32_t bh) {
    const __m128i z     = _mm_setzero_si128();
    const __m128i s128  = _mm_set1_epi16(128);
    const __m128i swsrc = _mm_set1_epi16((int16_t)wsrc);

    for (uint32_t y = 0; y < bh; ++y) {
        const uint8_t* srow = src + (ptrdiff_t)y * src_stride;
        uint8_t*       drow = dst + (ptrdiff_t)y * dst_stride;
        uint32_t       x    = 0;

        for (; x + 8u <= bw; x += 8u) {
            __m128i sv  = _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i*)(const void*)(srow + x)), z);
            __m128i sum = _mm_add_epi16(s128, _mm_mullo_epi16(sv, swsrc));
            for (uint32_t r = 0; r < n_refs; ++r) {
                if (!wrefs[r]) {
                    continue;
                }
                const uint8_t* rptr = refs[r] + (ptrdiff_t)y * ref_strides[r] + x;
                __m128i        rv   = _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i*)(const void*)rptr), z);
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

void svt_mcd_simd_degrain_blk_u16_sse2(uint16_t* dst, int32_t dst_stride, const uint16_t* src, int32_t src_stride,
                                       const uint16_t* const* refs, const int32_t* ref_strides, uint32_t n_refs,
                                       uint16_t wsrc, const uint16_t* wrefs, uint32_t bw, uint32_t bh) {
    const __m128i z     = _mm_setzero_si128();
    const __m128i s128  = _mm_set1_epi32(128);
    const __m128i swsrc = _mm_set1_epi32((int32_t)wsrc);

    if (n_refs == 1u && (bw & 3u) == 0u) {
        const uint16_t* const r0  = refs[0];
        const int32_t         rs0 = ref_strides[0];
        const __m128i         vw0 = _mm_set1_epi32((int32_t)wrefs[0]);
        for (uint32_t y = 0; y < bh; ++y) {
            const uint16_t* srow = src + (ptrdiff_t)y * src_stride;
            const uint16_t* rrow = r0 + (ptrdiff_t)y * rs0;
            uint16_t*       drow = dst + (ptrdiff_t)y * dst_stride;
            for (uint32_t x = 0; x < bw; x += 4u) {
                const __m128i sv  = _mm_unpacklo_epi16(_mm_loadl_epi64((const __m128i*)(const void*)(srow + x)), z);
                const __m128i rv  = _mm_unpacklo_epi16(_mm_loadl_epi64((const __m128i*)(const void*)(rrow + x)), z);
                __m128i       sum = _mm_add_epi32(s128, mullo_epi32_sse2(sv, swsrc));
                sum               = _mm_add_epi32(sum, mullo_epi32_sse2(rv, vw0));
                sum               = _mm_srli_epi32(sum, 8);
                _mm_storel_epi64((__m128i*)(void*)(drow + x), pack_trunc_u16_sse2(sum));
            }
        }
        return;
    } else if (n_refs == 2u && (bw & 3u) == 0u) {
        const uint16_t* const r0  = refs[0];
        const uint16_t* const r1  = refs[1];
        const int32_t         rs0 = ref_strides[0];
        const int32_t         rs1 = ref_strides[1];
        const __m128i         vw0 = _mm_set1_epi32((int32_t)wrefs[0]);
        const __m128i         vw1 = _mm_set1_epi32((int32_t)wrefs[1]);
        for (uint32_t y = 0; y < bh; ++y) {
            const uint16_t* srow  = src + (ptrdiff_t)y * src_stride;
            const uint16_t* r0row = r0 + (ptrdiff_t)y * rs0;
            const uint16_t* r1row = r1 + (ptrdiff_t)y * rs1;
            uint16_t*       drow  = dst + (ptrdiff_t)y * dst_stride;
            for (uint32_t x = 0; x < bw; x += 4u) {
                const __m128i sv  = _mm_unpacklo_epi16(_mm_loadl_epi64((const __m128i*)(const void*)(srow + x)), z);
                const __m128i av  = _mm_unpacklo_epi16(_mm_loadl_epi64((const __m128i*)(const void*)(r0row + x)), z);
                const __m128i bv  = _mm_unpacklo_epi16(_mm_loadl_epi64((const __m128i*)(const void*)(r1row + x)), z);
                __m128i       sum = _mm_add_epi32(s128, mullo_epi32_sse2(sv, swsrc));
                sum               = _mm_add_epi32(sum, mullo_epi32_sse2(av, vw0));
                sum               = _mm_add_epi32(sum, mullo_epi32_sse2(bv, vw1));
                sum               = _mm_srli_epi32(sum, 8);
                _mm_storel_epi64((__m128i*)(void*)(drow + x), pack_trunc_u16_sse2(sum));
            }
        }
        return;
    }

    for (uint32_t y = 0; y < bh; ++y) {
        const uint16_t* srow = src + (ptrdiff_t)y * src_stride;
        uint16_t*       drow = dst + (ptrdiff_t)y * dst_stride;
        uint32_t        x    = 0;

        for (; x + 4u <= bw; x += 4u) {
            __m128i sv  = _mm_unpacklo_epi16(_mm_loadl_epi64((const __m128i*)(const void*)(srow + x)), z);
            __m128i sum = _mm_add_epi32(s128, mullo_epi32_sse2(sv, swsrc));
            for (uint32_t r = 0; r < n_refs; ++r) {
                if (!wrefs[r]) {
                    continue;
                }
                const uint16_t* rptr = refs[r] + (ptrdiff_t)y * ref_strides[r] + x;
                __m128i         rv   = _mm_unpacklo_epi16(_mm_loadl_epi64((const __m128i*)(const void*)rptr), z);
                __m128i         vw   = _mm_set1_epi32((int32_t)wrefs[r]);
                sum                  = _mm_add_epi32(sum, mullo_epi32_sse2(rv, vw));
            }
            sum = _mm_srli_epi32(sum, 8);
            _mm_storel_epi64((__m128i*)(void*)(drow + x), pack_trunc_u16_sse2(sum));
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

void svt_mcd_simd_overlap_add_u8_sse2(uint16_t* dst, int32_t dst_stride, const uint8_t* src, int32_t src_stride,
                                      const int16_t* win, int32_t win_stride, uint32_t bw, uint32_t bh) {
    for (uint32_t y = 0; y < bh; ++y) {
        uint16_t*      drow = dst + (ptrdiff_t)y * dst_stride;
        const uint8_t* srow = src + (ptrdiff_t)y * src_stride;
        const int16_t* wrow = win + (ptrdiff_t)y * win_stride;
        uint32_t       x    = 0;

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

void svt_mcd_simd_overlap_add_u16_sse2(uint32_t* dst, int32_t dst_stride, const uint16_t* src, int32_t src_stride,
                                       const int16_t* win, int32_t win_stride, uint32_t bw, uint32_t bh) {
    const __m128i z = _mm_setzero_si128();
    for (uint32_t y = 0; y < bh; ++y) {
        uint32_t*       drow = dst + (ptrdiff_t)y * dst_stride;
        const uint16_t* srow = src + (ptrdiff_t)y * src_stride;
        const int16_t*  wrow = win + (ptrdiff_t)y * win_stride;
        uint32_t        x    = 0;

        for (; x + 4u <= bw; x += 4u) {
            __m128i s = _mm_unpacklo_epi16(_mm_loadl_epi64((const __m128i*)(const void*)(srow + x)), z);
            __m128i w = _mm_unpacklo_epi16(_mm_loadl_epi64((const __m128i*)(const void*)(wrow + x)), z);
            __m128i d = _mm_loadu_si128((const __m128i*)(const void*)(drow + x));
            __m128i p = _mm_srli_epi32(mullo_epi32_sse2(s, w), 6);
            _mm_storeu_si128((__m128i*)(void*)(drow + x), _mm_add_epi32(d, p));
        }
        for (; x < bw; ++x) {
            drow[x] += ((uint32_t)srow[x] * (uint32_t)(uint16_t)wrow[x]) >> 6;
        }
    }
}

void svt_mcd_simd_to_pixels_u8_sse2(uint8_t* dst, const uint16_t* acc, const uint8_t* src, uint32_t w, uint32_t pmax,
                                    int32_t lim) {
    const __m128i c16     = _mm_set1_epi16(16);
    const __m128i vpmax16 = _mm_set1_epi16((int16_t)pmax);
    const __m128i vpmax8  = _mm_set1_epi8((char)(uint8_t)pmax);
    const __m128i vlim8   = _mm_set1_epi8((char)(uint8_t)(lim > 255 ? 255 : (lim < 0 ? 0 : lim)));
    uint32_t      x       = 0;

    for (; x + 16u <= w; x += 16u) {
        __m128i a0 = _mm_loadu_si128((const __m128i*)(const void*)(acc + x));
        __m128i a1 = _mm_loadu_si128((const __m128i*)(const void*)(acc + x + 8u));
        __m128i v0 = min_epu16_sse2(_mm_srli_epi16(_mm_adds_epu16(a0, c16), 5), vpmax16);
        __m128i v1 = min_epu16_sse2(_mm_srli_epi16(_mm_adds_epu16(a1, c16), 5), vpmax16);
        __m128i o8 = _mm_packus_epi16(v0, v1);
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

void svt_mcd_simd_to_pixels_u16_sse2(uint16_t* dst, const uint32_t* acc, const uint16_t* src, uint32_t w, uint32_t pmax,
                                     int32_t lim) {
    const __m128i c16   = _mm_set1_epi32(16);
    const __m128i vpmax = _mm_set1_epi32((int32_t)pmax);
    const __m128i vlim  = _mm_set1_epi32(lim);
    const __m128i zero  = _mm_setzero_si128();
    uint32_t      x     = 0;

    for (; x + 4u <= w; x += 4u) {
        __m128i a = _mm_loadu_si128((const __m128i*)(const void*)(acc + x));
        __m128i v = min_epu32_sse2(_mm_srli_epi32(_mm_add_epi32(a, c16), 5), vpmax);
        if (lim >= 0) {
            __m128i s  = _mm_unpacklo_epi16(_mm_loadl_epi64((const __m128i*)(const void*)(src + x)), zero);
            __m128i lo = max_epi32_sse2(_mm_sub_epi32(s, vlim), zero);
            __m128i hi = min_epi32_sse2(_mm_add_epi32(s, vlim), vpmax);
            v          = min_epi32_sse2(max_epi32_sse2(v, lo), hi);
        }
        _mm_storel_epi64((__m128i*)(void*)(dst + x), packus_epi32_sse2(v));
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

void svt_mcd_simd_degrain_ov_u8_sse2(uint16_t* dst, int32_t dst_stride, const uint8_t* src, int32_t src_stride,
                                     const uint8_t* const* refs, const int32_t* ref_strides, uint32_t n_refs,
                                     uint16_t wsrc, const uint16_t* wrefs, const int16_t* win, int32_t win_stride,
                                     uint32_t bw, uint32_t bh) {
    const __m128i zero  = _mm_setzero_si128();
    const __m128i v128  = _mm_set1_epi16(128);
    const __m128i vwsrc = _mm_set1_epi16((int16_t)wsrc);
    for (uint32_t y = 0; y < bh; ++y) {
        uint16_t*      drow = dst + (ptrdiff_t)y * dst_stride;
        const uint8_t* srow = src + (ptrdiff_t)y * src_stride;
        const int16_t* wrow = win + (ptrdiff_t)y * win_stride;
        uint32_t       x    = 0;
        for (; x + 8u <= bw; x += 8u) {
            __m128i sv  = _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i*)(const void*)(srow + x)), zero);
            __m128i sum = _mm_add_epi16(v128, _mm_mullo_epi16(sv, vwsrc));
            for (uint32_t r = 0; r < n_refs; ++r) {
                if (!wrefs[r]) {
                    continue;
                }
                const uint8_t* rptr = refs[r] + (ptrdiff_t)y * ref_strides[r] + x;
                __m128i        rv   = _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i*)(const void*)rptr), zero);
                sum                 = _mm_add_epi16(sum, _mm_mullo_epi16(rv, _mm_set1_epi16((int16_t)wrefs[r])));
            }
            const __m128i pix = _mm_slli_epi16(_mm_srli_epi16(sum, 8), 8);
            const __m128i w   = _mm_slli_epi16(_mm_loadu_si128((const __m128i*)(const void*)(wrow + x)), 2);
            const __m128i d   = _mm_loadu_si128((const __m128i*)(const void*)(drow + x));
            _mm_storeu_si128((__m128i*)(void*)(drow + x), _mm_add_epi16(d, _mm_mulhi_epu16(pix, w)));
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

void svt_mcd_simd_degrain_ov_u16_sse2(uint32_t* dst, int32_t dst_stride, const uint16_t* src, int32_t src_stride,
                                      const uint16_t* const* refs, const int32_t* ref_strides, uint32_t n_refs,
                                      uint16_t wsrc, const uint16_t* wrefs, const int16_t* win, int32_t win_stride,
                                      uint32_t bw, uint32_t bh) {
    const __m128i zero  = _mm_setzero_si128();
    const __m128i v128  = _mm_set1_epi32(128);
    const __m128i vwsrc = _mm_set1_epi32((int32_t)wsrc);
    for (uint32_t y = 0; y < bh; ++y) {
        uint32_t*       drow = dst + (ptrdiff_t)y * dst_stride;
        const uint16_t* srow = src + (ptrdiff_t)y * src_stride;
        const int16_t*  wrow = win + (ptrdiff_t)y * win_stride;
        uint32_t        x    = 0;
        for (; x + 4u <= bw; x += 4u) {
            __m128i sv  = _mm_unpacklo_epi16(_mm_loadl_epi64((const __m128i*)(const void*)(srow + x)), zero);
            __m128i sum = _mm_add_epi32(v128, mullo_epi32_sse2(sv, vwsrc));
            for (uint32_t r = 0; r < n_refs; ++r) {
                if (!wrefs[r]) {
                    continue;
                }
                const uint16_t* rptr = refs[r] + (ptrdiff_t)y * ref_strides[r] + x;
                __m128i         rv   = _mm_unpacklo_epi16(_mm_loadl_epi64((const __m128i*)(const void*)rptr), zero);
                sum                  = _mm_add_epi32(sum, mullo_epi32_sse2(rv, _mm_set1_epi32((int32_t)wrefs[r])));
            }
            const __m128i pix = _mm_srli_epi32(sum, 8);
            const __m128i w   = _mm_unpacklo_epi16(_mm_loadl_epi64((const __m128i*)(const void*)(wrow + x)), zero);
            const __m128i d   = _mm_loadu_si128((const __m128i*)(const void*)(drow + x));
            _mm_storeu_si128((__m128i*)(void*)(drow + x),
                             _mm_add_epi32(d, _mm_srli_epi32(mullo_epi32_sse2(pix, w), 6)));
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

void svt_mcd_simd_r2_accum_u8_cell4_sse2(const uint8_t* a, uint32_t sa_stride, const uint8_t* b, uint32_t sb_stride,
                                         uint32_t cw, uint32_t ch, uint64_t* out_sa, uint64_t* out_sb,
                                         uint64_t* out_sa2, uint64_t* out_sb2, uint64_t* out_sd2) {
    const __m128i zero     = _mm_setzero_si128();
    const __m128i ones_i16 = _mm_set1_epi16(1);
    uint64_t      sa = 0u, sb = 0u, sa2 = 0u, sb2 = 0u, sd2 = 0u;
    const size_t  ra_step = (size_t)sa_stride << 2u;
    const size_t  rb_step = (size_t)sb_stride << 2u;
    for (uint32_t cy = 0u; cy < ch; ++cy) {
        const uint8_t* ra = a;
        const uint8_t* rb = b;
        uint32_t       cx = 0u;
        for (; cx + 2u <= cw; cx += 2u) {
            __m128i sa_v = zero, sb_v = zero;
            for (uint32_t sy = 0u; sy < 4u; ++sy) {
                const __m128i pa = _mm_loadl_epi64((const __m128i*)(const void*)(ra + (size_t)sy * sa_stride));
                const __m128i pb = _mm_loadl_epi64((const __m128i*)(const void*)(rb + (size_t)sy * sb_stride));
                sa_v             = _mm_add_epi16(sa_v, _mm_unpacklo_epi8(pa, zero));
                sb_v             = _mm_add_epi16(sb_v, _mm_unpacklo_epi8(pb, zero));
            }
            const __m128i pa2 = _mm_madd_epi16(sa_v, ones_i16);
            const __m128i pb2 = _mm_madd_epi16(sb_v, ones_i16);
            uint32_t      ta[4], tb[4];
            _mm_storeu_si128((__m128i*)(void*)ta, pa2);
            _mm_storeu_si128((__m128i*)(void*)tb, pb2);
            for (uint32_t k = 0u; k < 2u; ++k) {
                const uint32_t va = ta[2u * k] + ta[2u * k + 1u];
                const uint32_t vb = tb[2u * k] + tb[2u * k + 1u];
                const int64_t  d  = (int64_t)va - (int64_t)vb;
                sa += va;
                sb += vb;
                sa2 += (uint64_t)va * va;
                sb2 += (uint64_t)vb * vb;
                sd2 += (uint64_t)(d * d);
            }
            ra += 8u;
            rb += 8u;
        }
        for (; cx < cw; ++cx) {
            uint32_t va = 0u, vb = 0u;
            for (uint32_t sy = 0u; sy < 4u; ++sy) {
                const uint8_t* pa = ra + (size_t)sy * sa_stride;
                const uint8_t* pb = rb + (size_t)sy * sb_stride;
                va += (uint32_t)pa[0] + pa[1] + pa[2] + pa[3];
                vb += (uint32_t)pb[0] + pb[1] + pb[2] + pb[3];
            }
            const int64_t d = (int64_t)va - (int64_t)vb;
            sa += va;
            sb += vb;
            sa2 += (uint64_t)va * va;
            sb2 += (uint64_t)vb * vb;
            sd2 += (uint64_t)(d * d);
            ra += 4u;
            rb += 4u;
        }
        a += ra_step;
        b += rb_step;
    }
    *out_sa  = sa;
    *out_sb  = sb;
    *out_sa2 = sa2;
    *out_sb2 = sb2;
    *out_sd2 = sd2;
}

void svt_mcd_simd_r2_accum_u16_cell4_sse2(const uint16_t* a, uint32_t sa_stride, const uint16_t* b, uint32_t sb_stride,
                                          uint32_t cw, uint32_t ch, uint32_t pmax, uint64_t* out_sa, uint64_t* out_sb,
                                          uint64_t* out_sa2, uint64_t* out_sb2, uint64_t* out_sd2) {
    if (pmax > 8191u) {
        svt_mcd_simd_r2_accum_u16_cell4_c(
            a, sa_stride, b, sb_stride, cw, ch, pmax, out_sa, out_sb, out_sa2, out_sb2, out_sd2);
        return;
    }
    const __m128i vpmax    = _mm_set1_epi16((short)pmax);
    const __m128i ones_i16 = _mm_set1_epi16(1);
    uint64_t      sa = 0u, sb = 0u, sa2 = 0u, sb2 = 0u, sd2 = 0u;
    const size_t  ra_step = (size_t)sa_stride << 2u;
    const size_t  rb_step = (size_t)sb_stride << 2u;
    for (uint32_t cy = 0u; cy < ch; ++cy) {
        const uint16_t* ra = a;
        const uint16_t* rb = b;
        uint32_t        cx = 0u;
        for (; cx + 2u <= cw; cx += 2u) {
            __m128i sa_v = _mm_setzero_si128(), sb_v = _mm_setzero_si128();
            for (uint32_t sy = 0u; sy < 4u; ++sy) {
                const __m128i ra_v = _mm_loadu_si128((const __m128i*)(const void*)(ra + (size_t)sy * sa_stride));
                const __m128i rb_v = _mm_loadu_si128((const __m128i*)(const void*)(rb + (size_t)sy * sb_stride));
                const __m128i pa   = _mm_sub_epi16(vpmax, _mm_subs_epu16(vpmax, ra_v));
                const __m128i pb   = _mm_sub_epi16(vpmax, _mm_subs_epu16(vpmax, rb_v));
                sa_v = _mm_add_epi16(sa_v, pa);
                sb_v = _mm_add_epi16(sb_v, pb);
            }
            const __m128i pa2 = _mm_madd_epi16(sa_v, ones_i16);
            const __m128i pb2 = _mm_madd_epi16(sb_v, ones_i16);
            uint32_t      ta[4], tb[4];
            _mm_storeu_si128((__m128i*)(void*)ta, pa2);
            _mm_storeu_si128((__m128i*)(void*)tb, pb2);
            for (uint32_t k = 0u; k < 2u; ++k) {
                const uint32_t va = ta[2u * k] + ta[2u * k + 1u];
                const uint32_t vb = tb[2u * k] + tb[2u * k + 1u];
                const int64_t  d  = (int64_t)va - (int64_t)vb;
                sa += va;
                sb += vb;
                sa2 += (uint64_t)va * va;
                sb2 += (uint64_t)vb * vb;
                sd2 += (uint64_t)(d * d);
            }
            ra += 8u;
            rb += 8u;
        }
        for (; cx < cw; ++cx) {
            uint32_t va = 0u, vb = 0u;
            for (uint32_t sy = 0u; sy < 4u; ++sy) {
                const uint16_t* pa = ra + (size_t)sy * sa_stride;
                const uint16_t* pb = rb + (size_t)sy * sb_stride;
                for (uint32_t sx = 0u; sx < 4u; ++sx) {
                    va += pa[sx] <= pmax ? pa[sx] : pmax;
                    vb += pb[sx] <= pmax ? pb[sx] : pmax;
                }
            }
            const int64_t d = (int64_t)va - (int64_t)vb;
            sa += va;
            sb += vb;
            sa2 += (uint64_t)va * va;
            sb2 += (uint64_t)vb * vb;
            sd2 += (uint64_t)(d * d);
            ra += 4u;
            rb += 4u;
        }
        a += ra_step;
        b += rb_step;
    }
    *out_sa  = sa;
    *out_sb  = sb;
    *out_sa2 = sa2;
    *out_sb2 = sb2;
    *out_sd2 = sd2;
}
