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
#include <string.h>

#include "mc_denoise.h"
#include "mc_denoise_simd.h"
#include "common_dsp_rtcd.h"

static inline __m128i mcd_load_u32_vec(const void* p) {
    int32_t v;
    memcpy(&v, p, sizeof(v));
    return _mm_cvtsi32_si128(v);
}

static inline void mcd_store_u32_vec(void* p, __m128i v) {
    const int32_t x = _mm_cvtsi128_si32(v);
    memcpy(p, &x, sizeof(x));
}

static inline __m128i mcd_load_4x4_u8(const uint8_t* p, int32_t s) {
    const __m128i r01 = _mm_unpacklo_epi32(mcd_load_u32_vec(p), mcd_load_u32_vec(p + s));
    const __m128i r23 = _mm_unpacklo_epi32(mcd_load_u32_vec(p + 2 * (ptrdiff_t)s),
                                           mcd_load_u32_vec(p + 3 * (ptrdiff_t)s));
    return _mm_unpacklo_epi64(r01, r23);
}

static inline void mcd_store_4x4_u8(uint8_t* p, int32_t s, __m128i v) {
    mcd_store_u32_vec(p, v);
    mcd_store_u32_vec(p + s, _mm_shuffle_epi32(v, _MM_SHUFFLE(1, 1, 1, 1)));
    mcd_store_u32_vec(p + 2 * (ptrdiff_t)s, _mm_shuffle_epi32(v, _MM_SHUFFLE(2, 2, 2, 2)));
    mcd_store_u32_vec(p + 3 * (ptrdiff_t)s, _mm_shuffle_epi32(v, _MM_SHUFFLE(3, 3, 3, 3)));
}

static inline __m128i mcd_load_8x2_u8(const uint8_t* p, int32_t s) {
    return _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i*)(const void*)p),
                              _mm_loadl_epi64((const __m128i*)(const void*)(p + s)));
}

static inline void mcd_store_8x2_u8(uint8_t* p, int32_t s, __m128i v) {
    _mm_storel_epi64((__m128i*)(void*)p, v);
    _mm_storel_epi64((__m128i*)(void*)(p + s), _mm_unpackhi_epi64(v, v));
}

static inline __m128i mcd_degrain_16px_u8_1ref(__m128i sv8, __m128i r0v8, __m256i v128, __m256i vwsrc, __m256i vw0) {
    __m256i sm = _mm256_add_epi16(v128, _mm256_mullo_epi16(_mm256_cvtepu8_epi16(sv8), vwsrc));
    sm         = _mm256_add_epi16(sm, _mm256_mullo_epi16(_mm256_cvtepu8_epi16(r0v8), vw0));
    sm         = _mm256_srli_epi16(sm, 8);
    return _mm_packus_epi16(_mm256_castsi256_si128(sm), _mm256_extracti128_si256(sm, 1));
}

static inline __m128i mcd_degrain_16px_u8_2ref(__m128i sv8, __m128i r0v8, __m128i r1v8, __m256i v128, __m256i vwsrc,
                                               __m256i vw0, __m256i vw1) {
    __m256i sm = _mm256_add_epi16(v128, _mm256_mullo_epi16(_mm256_cvtepu8_epi16(sv8), vwsrc));
    sm         = _mm256_add_epi16(sm, _mm256_mullo_epi16(_mm256_cvtepu8_epi16(r0v8), vw0));
    sm         = _mm256_add_epi16(sm, _mm256_mullo_epi16(_mm256_cvtepu8_epi16(r1v8), vw1));
    sm         = _mm256_srli_epi16(sm, 8);
    return _mm_packus_epi16(_mm256_castsi256_si128(sm), _mm256_extracti128_si256(sm, 1));
}

static inline bool mcd_degrain_blk_u8_1ref(uint8_t* dst, int32_t dst_stride, const uint8_t* src, int32_t src_stride,
                                           const uint8_t* r0, int32_t rs0, __m256i v128, __m256i vwsrc, uint16_t w0,
                                           uint32_t bw, uint32_t bh) {
    const __m256i vw0 = _mm256_set1_epi16((int16_t)w0);
    if (bw == 4u && (bh & 3u) == 0u) {
        for (uint32_t y = 0; y < bh; y += 4u) {
            const __m128i sv8 = mcd_load_4x4_u8(src + (ptrdiff_t)y * src_stride, src_stride);
            const __m128i r0v = mcd_load_4x4_u8(r0 + (ptrdiff_t)y * rs0, rs0);
            mcd_store_4x4_u8(
                dst + (ptrdiff_t)y * dst_stride, dst_stride, mcd_degrain_16px_u8_1ref(sv8, r0v, v128, vwsrc, vw0));
        }
        return true;
    }
    if (bw == 8u && (bh & 1u) == 0u) {
        for (uint32_t y = 0; y < bh; y += 2u) {
            const __m128i sv8 = mcd_load_8x2_u8(src + (ptrdiff_t)y * src_stride, src_stride);
            const __m128i r0v = mcd_load_8x2_u8(r0 + (ptrdiff_t)y * rs0, rs0);
            mcd_store_8x2_u8(
                dst + (ptrdiff_t)y * dst_stride, dst_stride, mcd_degrain_16px_u8_1ref(sv8, r0v, v128, vwsrc, vw0));
        }
        return true;
    }
    if ((bw & 15u) == 0u) {
        for (uint32_t y = 0; y < bh; ++y) {
            const uint8_t* srow = src + (ptrdiff_t)y * src_stride;
            const uint8_t* r0r  = r0 + (ptrdiff_t)y * rs0;
            uint8_t*       drow = dst + (ptrdiff_t)y * dst_stride;
            for (uint32_t x = 0; x < bw; x += 16u) {
                const __m128i sv8 = _mm_loadu_si128((const __m128i*)(const void*)(srow + x));
                const __m128i r0v = _mm_loadu_si128((const __m128i*)(const void*)(r0r + x));
                _mm_storeu_si128((__m128i*)(void*)(drow + x), mcd_degrain_16px_u8_1ref(sv8, r0v, v128, vwsrc, vw0));
            }
        }
        return true;
    }
    return false;
}

static inline bool mcd_degrain_blk_u8_2ref(uint8_t* dst, int32_t dst_stride, const uint8_t* src, int32_t src_stride,
                                           const uint8_t* r0, int32_t rs0, const uint8_t* r1, int32_t rs1, __m256i v128,
                                           __m256i vwsrc, uint16_t w0, uint16_t w1, uint32_t bw, uint32_t bh) {
    const __m256i vw0 = _mm256_set1_epi16((int16_t)w0);
    const __m256i vw1 = _mm256_set1_epi16((int16_t)w1);
    if (bw == 4u && (bh & 3u) == 0u) {
        for (uint32_t y = 0; y < bh; y += 4u) {
            const __m128i sv8 = mcd_load_4x4_u8(src + (ptrdiff_t)y * src_stride, src_stride);
            const __m128i r0v = mcd_load_4x4_u8(r0 + (ptrdiff_t)y * rs0, rs0);
            const __m128i r1v = mcd_load_4x4_u8(r1 + (ptrdiff_t)y * rs1, rs1);
            mcd_store_4x4_u8(dst + (ptrdiff_t)y * dst_stride,
                             dst_stride,
                             mcd_degrain_16px_u8_2ref(sv8, r0v, r1v, v128, vwsrc, vw0, vw1));
        }
        return true;
    }
    if (bw == 8u && (bh & 1u) == 0u) {
        for (uint32_t y = 0; y < bh; y += 2u) {
            const __m128i sv8 = mcd_load_8x2_u8(src + (ptrdiff_t)y * src_stride, src_stride);
            const __m128i r0v = mcd_load_8x2_u8(r0 + (ptrdiff_t)y * rs0, rs0);
            const __m128i r1v = mcd_load_8x2_u8(r1 + (ptrdiff_t)y * rs1, rs1);
            mcd_store_8x2_u8(dst + (ptrdiff_t)y * dst_stride,
                             dst_stride,
                             mcd_degrain_16px_u8_2ref(sv8, r0v, r1v, v128, vwsrc, vw0, vw1));
        }
        return true;
    }
    if ((bw & 15u) == 0u) {
        for (uint32_t y = 0; y < bh; ++y) {
            const uint8_t* srow = src + (ptrdiff_t)y * src_stride;
            const uint8_t* r0r  = r0 + (ptrdiff_t)y * rs0;
            const uint8_t* r1r  = r1 + (ptrdiff_t)y * rs1;
            uint8_t*       drow = dst + (ptrdiff_t)y * dst_stride;
            for (uint32_t x = 0; x < bw; x += 16u) {
                const __m128i sv8 = _mm_loadu_si128((const __m128i*)(const void*)(srow + x));
                const __m128i r0v = _mm_loadu_si128((const __m128i*)(const void*)(r0r + x));
                const __m128i r1v = _mm_loadu_si128((const __m128i*)(const void*)(r1r + x));
                _mm_storeu_si128((__m128i*)(void*)(drow + x),
                                 mcd_degrain_16px_u8_2ref(sv8, r0v, r1v, v128, vwsrc, vw0, vw1));
            }
        }
        return true;
    }
    return false;
}

static inline __m128i mcd_degrain_16px_u8(__m128i sv8, const __m128i rv8[6], uint32_t nz, __m256i v128, __m256i vwsrc,
                                          const __m256i vwr[6]) {
    __m256i sm = _mm256_add_epi16(v128, _mm256_mullo_epi16(_mm256_cvtepu8_epi16(sv8), vwsrc));
    for (uint32_t r = 0; r < nz; ++r) {
        sm = _mm256_add_epi16(sm, _mm256_mullo_epi16(_mm256_cvtepu8_epi16(rv8[r]), vwr[r]));
    }
    sm = _mm256_srli_epi16(sm, 8);
    return _mm_packus_epi16(_mm256_castsi256_si128(sm), _mm256_extracti128_si256(sm, 1));
}

static inline __m256i mcd_load_8x2_u16(const uint16_t* p, int32_t s) {
    return _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i*)(const void*)p)),
                                   _mm_loadu_si128((const __m128i*)(const void*)(p + s)),
                                   1);
}

static inline void mcd_store_8x2_u16(uint16_t* p, int32_t s, __m256i v) {
    _mm_storeu_si128((__m128i*)(void*)p, _mm256_castsi256_si128(v));
    _mm_storeu_si128((__m128i*)(void*)(p + s), _mm256_extracti128_si256(v, 1));
}

static inline __m256i mcd_load_4x4_u16(const uint16_t* p, int32_t s) {
    const __m128i r01 = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i*)(const void*)p),
                                           _mm_loadl_epi64((const __m128i*)(const void*)(p + s)));
    const __m128i r23 = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i*)(const void*)(p + 2 * (ptrdiff_t)s)),
                                           _mm_loadl_epi64((const __m128i*)(const void*)(p + 3 * (ptrdiff_t)s)));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(r01), r23, 1);
}

static inline void mcd_store_4x4_u16(uint16_t* p, int32_t s, __m256i v) {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    _mm_storel_epi64((__m128i*)(void*)p, lo);
    _mm_storel_epi64((__m128i*)(void*)(p + s), _mm_unpackhi_epi64(lo, lo));
    _mm_storel_epi64((__m128i*)(void*)(p + 2 * (ptrdiff_t)s), hi);
    _mm_storel_epi64((__m128i*)(void*)(p + 3 * (ptrdiff_t)s), _mm_unpackhi_epi64(hi, hi));
}

static inline __m256i mcd_degrain_16px_u16_1ref_madd(__m256i sv, __m256i r0v, __m256i v128, __m256i wp_sr0,
                                                     __m256i msb_mask, uint16_t wsrc, uint16_t w0) {
    if (_mm256_testz_si256(_mm256_or_si256(sv, r0v), msb_mask)) {
        const __m256i slo = _mm256_add_epi32(v128, _mm256_madd_epi16(_mm256_unpacklo_epi16(sv, r0v), wp_sr0));
        const __m256i shi = _mm256_add_epi32(v128, _mm256_madd_epi16(_mm256_unpackhi_epi16(sv, r0v), wp_sr0));
        return _mm256_packus_epi32(_mm256_srli_epi32(slo, 8), _mm256_srli_epi32(shi, 8));
    }

    const __m256i vwsrc = _mm256_set1_epi32((int32_t)wsrc);
    const __m256i vw0   = _mm256_set1_epi32((int32_t)w0);
    __m256i slo = _mm256_add_epi32(v128, _mm256_mullo_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(sv)), vwsrc));
    __m256i shi = _mm256_add_epi32(v128,
                                   _mm256_mullo_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(sv, 1)), vwsrc));
    slo         = _mm256_add_epi32(slo, _mm256_mullo_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(r0v)), vw0));
    shi = _mm256_add_epi32(shi, _mm256_mullo_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(r0v, 1)), vw0));
    const __m256i pk = _mm256_packus_epi32(_mm256_srli_epi32(slo, 8), _mm256_srli_epi32(shi, 8));
    return _mm256_permute4x64_epi64(pk, 0xD8);
}

static inline __m256i mcd_degrain_16px_u16_2ref_madd(__m256i sv, __m256i r0v, __m256i r1v, __m256i ones16,
                                                     __m256i wp_s1, __m256i wp_01, __m256i msb_mask, uint16_t wsrc,
                                                     uint16_t w0, uint16_t w1) {
    if (_mm256_testz_si256(_mm256_or_si256(_mm256_or_si256(sv, r0v), r1v), msb_mask)) {
        const __m256i slo = _mm256_add_epi32(_mm256_madd_epi16(_mm256_unpacklo_epi16(sv, ones16), wp_s1),
                                             _mm256_madd_epi16(_mm256_unpacklo_epi16(r0v, r1v), wp_01));
        const __m256i shi = _mm256_add_epi32(_mm256_madd_epi16(_mm256_unpackhi_epi16(sv, ones16), wp_s1),
                                             _mm256_madd_epi16(_mm256_unpackhi_epi16(r0v, r1v), wp_01));
        return _mm256_packus_epi32(_mm256_srli_epi32(slo, 8), _mm256_srli_epi32(shi, 8));
    }

    const __m256i v128  = _mm256_set1_epi32(128);
    const __m256i vwsrc = _mm256_set1_epi32((int32_t)wsrc);
    const __m256i vw0   = _mm256_set1_epi32((int32_t)w0);
    const __m256i vw1   = _mm256_set1_epi32((int32_t)w1);
    __m256i slo = _mm256_add_epi32(v128, _mm256_mullo_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(sv)), vwsrc));
    __m256i shi = _mm256_add_epi32(v128,
                                   _mm256_mullo_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(sv, 1)), vwsrc));
    slo         = _mm256_add_epi32(slo, _mm256_mullo_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(r0v)), vw0));
    shi = _mm256_add_epi32(shi, _mm256_mullo_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(r0v, 1)), vw0));
    slo = _mm256_add_epi32(slo, _mm256_mullo_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(r1v)), vw1));
    shi = _mm256_add_epi32(shi, _mm256_mullo_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(r1v, 1)), vw1));
    const __m256i pk = _mm256_packus_epi32(_mm256_srli_epi32(slo, 8), _mm256_srli_epi32(shi, 8));
    return _mm256_permute4x64_epi64(pk, 0xD8);
}

static inline bool mcd_degrain_blk_u16_1ref_madd(uint16_t* dst, int32_t dst_stride, const uint16_t* src,
                                                 int32_t src_stride, const uint16_t* r0, int32_t rs0, uint16_t wsrc,
                                                 uint16_t w0, uint32_t bw, uint32_t bh) {
    if (bw == 4u && (bh & 3u) == 0u) {
        const __m256i v128     = _mm256_set1_epi32(128);
        const __m256i msb_mask = _mm256_set1_epi16((short)0x8000);
        const __m256i wp_sr0   = _mm256_set1_epi32((int32_t)((uint32_t)wsrc | ((uint32_t)w0 << 16)));
        for (uint32_t y = 0; y < bh; y += 4u) {
            const __m256i sv  = mcd_load_4x4_u16(src + (ptrdiff_t)y * src_stride, src_stride);
            const __m256i r0v = mcd_load_4x4_u16(r0 + (ptrdiff_t)y * rs0, rs0);
            const __m256i res = mcd_degrain_16px_u16_1ref_madd(sv, r0v, v128, wp_sr0, msb_mask, wsrc, w0);
            mcd_store_4x4_u16(dst + (ptrdiff_t)y * dst_stride, dst_stride, res);
        }
        return true;
    }
    if (bw == 8u && (bh & 1u) == 0u) {
        const __m256i v128     = _mm256_set1_epi32(128);
        const __m256i msb_mask = _mm256_set1_epi16((short)0x8000);
        const __m256i wp_sr0   = _mm256_set1_epi32((int32_t)((uint32_t)wsrc | ((uint32_t)w0 << 16)));
        for (uint32_t y = 0; y < bh; y += 2u) {
            const __m256i sv  = mcd_load_8x2_u16(src + (ptrdiff_t)y * src_stride, src_stride);
            const __m256i r0v = mcd_load_8x2_u16(r0 + (ptrdiff_t)y * rs0, rs0);
            const __m256i res = mcd_degrain_16px_u16_1ref_madd(sv, r0v, v128, wp_sr0, msb_mask, wsrc, w0);
            mcd_store_8x2_u16(dst + (ptrdiff_t)y * dst_stride, dst_stride, res);
        }
        return true;
    }
    if ((bw & 15u) == 0u) {
        const __m256i v128     = _mm256_set1_epi32(128);
        const __m256i msb_mask = _mm256_set1_epi16((short)0x8000);
        const __m256i wp_sr0   = _mm256_set1_epi32((int32_t)((uint32_t)wsrc | ((uint32_t)w0 << 16)));
        for (uint32_t y = 0; y < bh; ++y) {
            const uint16_t* srow = src + (ptrdiff_t)y * src_stride;
            const uint16_t* r0r  = r0 + (ptrdiff_t)y * rs0;
            uint16_t*       drow = dst + (ptrdiff_t)y * dst_stride;
            for (uint32_t x = 0; x < bw; x += 16u) {
                const __m256i sv  = _mm256_loadu_si256((const __m256i*)(const void*)(srow + x));
                const __m256i r0v = _mm256_loadu_si256((const __m256i*)(const void*)(r0r + x));
                const __m256i res = mcd_degrain_16px_u16_1ref_madd(sv, r0v, v128, wp_sr0, msb_mask, wsrc, w0);
                _mm256_storeu_si256((__m256i*)(void*)(drow + x), res);
            }
        }
        return true;
    }
    return false;
}

static inline bool mcd_degrain_blk_u16_2ref_madd(uint16_t* dst, int32_t dst_stride, const uint16_t* src,
                                                 int32_t src_stride, const uint16_t* r0, int32_t rs0,
                                                 const uint16_t* r1, int32_t rs1, uint16_t wsrc, uint16_t w0,
                                                 uint16_t w1, uint32_t bw, uint32_t bh) {
    if (bw == 4u && (bh & 3u) == 0u) {
        const __m256i msb_mask = _mm256_set1_epi16((short)0x8000);
        const __m256i ones16   = _mm256_set1_epi16(1);
        const __m256i wp_s1    = _mm256_set1_epi32((int32_t)((uint32_t)wsrc | (128u << 16)));
        const __m256i wp_01    = _mm256_set1_epi32((int32_t)((uint32_t)w0 | ((uint32_t)w1 << 16)));
        for (uint32_t y = 0; y < bh; y += 4u) {
            const __m256i sv  = mcd_load_4x4_u16(src + (ptrdiff_t)y * src_stride, src_stride);
            const __m256i r0v = mcd_load_4x4_u16(r0 + (ptrdiff_t)y * rs0, rs0);
            const __m256i r1v = mcd_load_4x4_u16(r1 + (ptrdiff_t)y * rs1, rs1);
            const __m256i res = mcd_degrain_16px_u16_2ref_madd(
                sv, r0v, r1v, ones16, wp_s1, wp_01, msb_mask, wsrc, w0, w1);
            mcd_store_4x4_u16(dst + (ptrdiff_t)y * dst_stride, dst_stride, res);
        }
        return true;
    }
    if (bw == 8u && (bh & 1u) == 0u) {
        const __m256i msb_mask = _mm256_set1_epi16((short)0x8000);
        const __m256i ones16   = _mm256_set1_epi16(1);
        const __m256i wp_s1    = _mm256_set1_epi32((int32_t)((uint32_t)wsrc | (128u << 16)));
        const __m256i wp_01    = _mm256_set1_epi32((int32_t)((uint32_t)w0 | ((uint32_t)w1 << 16)));
        for (uint32_t y = 0; y < bh; y += 2u) {
            const __m256i sv  = mcd_load_8x2_u16(src + (ptrdiff_t)y * src_stride, src_stride);
            const __m256i r0v = mcd_load_8x2_u16(r0 + (ptrdiff_t)y * rs0, rs0);
            const __m256i r1v = mcd_load_8x2_u16(r1 + (ptrdiff_t)y * rs1, rs1);
            const __m256i res = mcd_degrain_16px_u16_2ref_madd(
                sv, r0v, r1v, ones16, wp_s1, wp_01, msb_mask, wsrc, w0, w1);
            mcd_store_8x2_u16(dst + (ptrdiff_t)y * dst_stride, dst_stride, res);
        }
        return true;
    }
    if ((bw & 15u) == 0u) {
        const __m256i msb_mask = _mm256_set1_epi16((short)0x8000);
        const __m256i ones16   = _mm256_set1_epi16(1);
        const __m256i wp_s1    = _mm256_set1_epi32((int32_t)((uint32_t)wsrc | (128u << 16)));
        const __m256i wp_01    = _mm256_set1_epi32((int32_t)((uint32_t)w0 | ((uint32_t)w1 << 16)));
        for (uint32_t y = 0; y < bh; ++y) {
            const uint16_t* srow = src + (ptrdiff_t)y * src_stride;
            const uint16_t* r0r  = r0 + (ptrdiff_t)y * rs0;
            const uint16_t* r1r  = r1 + (ptrdiff_t)y * rs1;
            uint16_t*       drow = dst + (ptrdiff_t)y * dst_stride;
            for (uint32_t x = 0; x < bw; x += 16u) {
                const __m256i sv  = _mm256_loadu_si256((const __m256i*)(const void*)(srow + x));
                const __m256i r0v = _mm256_loadu_si256((const __m256i*)(const void*)(r0r + x));
                const __m256i r1v = _mm256_loadu_si256((const __m256i*)(const void*)(r1r + x));
                const __m256i res = mcd_degrain_16px_u16_2ref_madd(
                    sv, r0v, r1v, ones16, wp_s1, wp_01, msb_mask, wsrc, w0, w1);
                _mm256_storeu_si256((__m256i*)(void*)(drow + x), res);
            }
        }
        return true;
    }
    return false;
}

static inline __m256i mcd_degrain_16px_u16_madd(__m256i sv, const __m256i rv[6], uint32_t nz, __m256i v128,
                                                __m256i ones16, __m256i wp_s1, __m256i wp_sr0, const __m256i wp_pair[3],
                                                uint16_t wsrc, const uint16_t rw[6], __m256i msb_mask) {
    __m256i orv = sv;
    for (uint32_t r = 0; r < nz; ++r) {
        orv = _mm256_or_si256(orv, rv[r]);
    }
    if (_mm256_testz_si256(orv, msb_mask)) {
        __m256i  slo, shi;
        uint32_t r0 = 0u;
        if ((nz & 1u) != 0u) {
            slo = _mm256_add_epi32(v128, _mm256_madd_epi16(_mm256_unpacklo_epi16(sv, rv[0]), wp_sr0));
            shi = _mm256_add_epi32(v128, _mm256_madd_epi16(_mm256_unpackhi_epi16(sv, rv[0]), wp_sr0));
            r0  = 1u;
        } else {
            slo = _mm256_madd_epi16(_mm256_unpacklo_epi16(sv, ones16), wp_s1);
            shi = _mm256_madd_epi16(_mm256_unpackhi_epi16(sv, ones16), wp_s1);
        }
        for (uint32_t p = 0u; r0 + 1u < nz; r0 += 2u, ++p) {
            slo = _mm256_add_epi32(slo, _mm256_madd_epi16(_mm256_unpacklo_epi16(rv[r0], rv[r0 + 1u]), wp_pair[p]));
            shi = _mm256_add_epi32(shi, _mm256_madd_epi16(_mm256_unpackhi_epi16(rv[r0], rv[r0 + 1u]), wp_pair[p]));
        }
        return _mm256_packus_epi32(_mm256_srli_epi32(slo, 8), _mm256_srli_epi32(shi, 8));
    }

    const __m256i vwsrc = _mm256_set1_epi32((int32_t)wsrc);
    __m256i slo = _mm256_add_epi32(v128, _mm256_mullo_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(sv)), vwsrc));
    __m256i shi = _mm256_add_epi32(v128,
                                   _mm256_mullo_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(sv, 1)), vwsrc));
    for (uint32_t r = 0; r < nz; ++r) {
        const __m256i vwr = _mm256_set1_epi32((int32_t)rw[r]);
        slo = _mm256_add_epi32(slo, _mm256_mullo_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(rv[r])), vwr));
        shi = _mm256_add_epi32(shi, _mm256_mullo_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(rv[r], 1)), vwr));
    }
    const __m256i pk = _mm256_packus_epi32(_mm256_srli_epi32(slo, 8), _mm256_srli_epi32(shi, 8));
    return _mm256_permute4x64_epi64(pk, 0xD8);
}

void svt_mcd_simd_degrain_blk_u8_avx2(uint8_t* dst, int32_t dst_stride, const uint8_t* src, int32_t src_stride,
                                      const uint8_t* const* refs, const int32_t* ref_strides, uint32_t n_refs,
                                      uint16_t wsrc, const uint16_t* wrefs, uint32_t bw, uint32_t bh) {
    const __m256i v128  = _mm256_set1_epi16(128);
    const __m256i vwsrc = _mm256_set1_epi16((int16_t)wsrc);
    const __m128i s128  = _mm_set1_epi16(128);
    const __m128i swsrc = _mm_set1_epi16((int16_t)wsrc);

    if (n_refs == 1u && wrefs[0] != 0u &&
        mcd_degrain_blk_u8_1ref(
            dst, dst_stride, src, src_stride, refs[0], ref_strides[0], v128, vwsrc, wrefs[0], bw, bh)) {
        return;
    }
    if (n_refs == 2u && wrefs[0] != 0u && wrefs[1] != 0u &&
        mcd_degrain_blk_u8_2ref(dst,
                                dst_stride,
                                src,
                                src_stride,
                                refs[0],
                                ref_strides[0],
                                refs[1],
                                ref_strides[1],
                                v128,
                                vwsrc,
                                wrefs[0],
                                wrefs[1],
                                bw,
                                bh)) {
        return;
    }

    if (n_refs <= 6u) {
        const uint8_t* rp[6];
        int32_t        rs[6];
        uint16_t       rw[6];
        uint32_t       nz = 0u;
        for (uint32_t r = 0; r < n_refs; ++r) {
            if (wrefs[r]) {
                rp[nz] = refs[r];
                rs[nz] = ref_strides[r];
                rw[nz] = wrefs[r];
                ++nz;
            }
        }
        if (nz == 1u &&
            mcd_degrain_blk_u8_1ref(dst, dst_stride, src, src_stride, rp[0], rs[0], v128, vwsrc, rw[0], bw, bh)) {
            return;
        }
        if (nz == 2u &&
            mcd_degrain_blk_u8_2ref(
                dst, dst_stride, src, src_stride, rp[0], rs[0], rp[1], rs[1], v128, vwsrc, rw[0], rw[1], bw, bh)) {
            return;
        }
        __m256i vwr[6];
        for (uint32_t r = 0; r < nz; ++r) {
            vwr[r] = _mm256_set1_epi16((int16_t)rw[r]);
        }
        if (bw == 4u && (bh & 3u) == 0u) {
            for (uint32_t y = 0; y < bh; y += 4u) {
                const __m128i sv8 = mcd_load_4x4_u8(src + (ptrdiff_t)y * src_stride, src_stride);
                __m128i       rv8[6];
                for (uint32_t r = 0; r < nz; ++r) {
                    rv8[r] = mcd_load_4x4_u8(rp[r] + (ptrdiff_t)y * rs[r], rs[r]);
                }
                mcd_store_4x4_u8(
                    dst + (ptrdiff_t)y * dst_stride, dst_stride, mcd_degrain_16px_u8(sv8, rv8, nz, v128, vwsrc, vwr));
            }
            return;
        }
        if (bw == 8u && (bh & 1u) == 0u) {
            for (uint32_t y = 0; y < bh; y += 2u) {
                const __m128i sv8 = mcd_load_8x2_u8(src + (ptrdiff_t)y * src_stride, src_stride);
                __m128i       rv8[6];
                for (uint32_t r = 0; r < nz; ++r) {
                    rv8[r] = mcd_load_8x2_u8(rp[r] + (ptrdiff_t)y * rs[r], rs[r]);
                }
                mcd_store_8x2_u8(
                    dst + (ptrdiff_t)y * dst_stride, dst_stride, mcd_degrain_16px_u8(sv8, rv8, nz, v128, vwsrc, vwr));
            }
            return;
        }
        for (uint32_t y = 0; y < bh; ++y) {
            const uint8_t* srow = src + (ptrdiff_t)y * src_stride;
            uint8_t*       drow = dst + (ptrdiff_t)y * dst_stride;
            uint32_t       x    = 0;

            for (; x + 16u <= bw; x += 16u) {
                const __m128i sv8 = _mm_loadu_si128((const __m128i*)(const void*)(srow + x));
                __m128i       rv8[6];
                for (uint32_t r = 0; r < nz; ++r) {
                    rv8[r] = _mm_loadu_si128((const __m128i*)(const void*)(rp[r] + (ptrdiff_t)y * rs[r] + x));
                }
                _mm_storeu_si128((__m128i*)(void*)(drow + x), mcd_degrain_16px_u8(sv8, rv8, nz, v128, vwsrc, vwr));
            }
            for (; x + 8u <= bw; x += 8u) {
                __m128i sv  = _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i*)(const void*)(srow + x)));
                __m128i sum = _mm_add_epi16(s128, _mm_mullo_epi16(sv, swsrc));
                for (uint32_t r = 0; r < nz; ++r) {
                    const uint8_t* rptr = rp[r] + (ptrdiff_t)y * rs[r] + x;
                    __m128i        rv   = _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i*)(const void*)rptr));
                    sum                 = _mm_add_epi16(sum, _mm_mullo_epi16(rv, _mm256_castsi256_si128(vwr[r])));
                }
                sum = _mm_srli_epi16(sum, 8);
                _mm_storel_epi64((__m128i*)(void*)(drow + x), _mm_packus_epi16(sum, sum));
            }
            for (; x < bw; ++x) {
                uint16_t sum = (uint16_t)(128u + (uint16_t)srow[x] * wsrc);
                for (uint32_t r = 0; r < nz; ++r) {
                    sum = (uint16_t)(sum + (uint16_t)rp[r][(ptrdiff_t)y * rs[r] + x] * rw[r]);
                }
                drow[x] = (uint8_t)(sum >> 8);
            }
        }
        return;
    }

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

static inline __m128i pack_trunc_u16_256(__m256i v) {
    const __m128i sh = _mm_setr_epi8(0, 1, 4, 5, 8, 9, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m128i lo = _mm_shuffle_epi8(_mm256_castsi256_si128(v), sh);
    const __m128i hi = _mm_shuffle_epi8(_mm256_extracti128_si256(v, 1), sh);
    return _mm_unpacklo_epi64(lo, hi);
}

static inline __m128i pack_trunc_u16_128(__m128i v) {
    const __m128i sh = _mm_setr_epi8(0, 1, 4, 5, 8, 9, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1);
    return _mm_shuffle_epi8(v, sh);
}

void svt_mcd_simd_degrain_blk_u16_avx2(uint16_t* dst, int32_t dst_stride, const uint16_t* src, int32_t src_stride,
                                       const uint16_t* const* refs, const int32_t* ref_strides, uint32_t n_refs,
                                       uint16_t wsrc, const uint16_t* wrefs, uint32_t bw, uint32_t bh) {
    if (n_refs == 1u && wrefs[0] != 0u && ((uint32_t)wsrc + (uint32_t)wrefs[0] <= 512u) &&
        mcd_degrain_blk_u16_1ref_madd(
            dst, dst_stride, src, src_stride, refs[0], ref_strides[0], wsrc, wrefs[0], bw, bh)) {
        return;
    }
    if (n_refs == 2u && wrefs[0] != 0u && wrefs[1] != 0u &&
        ((uint32_t)wsrc + (uint32_t)wrefs[0] + (uint32_t)wrefs[1] <= 512u) &&
        mcd_degrain_blk_u16_2ref_madd(dst,
                                      dst_stride,
                                      src,
                                      src_stride,
                                      refs[0],
                                      ref_strides[0],
                                      refs[1],
                                      ref_strides[1],
                                      wsrc,
                                      wrefs[0],
                                      wrefs[1],
                                      bw,
                                      bh)) {
        return;
    }

    if (n_refs <= 6u) {
        const uint16_t* rp[6];
        int32_t         rs[6];
        uint16_t        rw[6];
        uint32_t        nz    = 0u;
        uint64_t        sum_w = wsrc;
        for (uint32_t r = 0; r < n_refs; ++r) {
            if (wrefs[r]) {
                rp[nz] = refs[r];
                rs[nz] = ref_strides[r];
                rw[nz] = wrefs[r];
                sum_w += wrefs[r];
                ++nz;
            }
        }
        if (nz >= 1u && sum_w <= 512ull) {
            if (nz == 1u &&
                mcd_degrain_blk_u16_1ref_madd(dst, dst_stride, src, src_stride, rp[0], rs[0], wsrc, rw[0], bw, bh)) {
                return;
            }
            if (nz == 2u &&
                mcd_degrain_blk_u16_2ref_madd(
                    dst, dst_stride, src, src_stride, rp[0], rs[0], rp[1], rs[1], wsrc, rw[0], rw[1], bw, bh)) {
                return;
            }
            if ((bw == 4u && (bh & 3u) == 0u) || (bw == 8u && (bh & 1u) == 0u) || ((bw & 15u) == 0u)) {
                const __m256i v128     = _mm256_set1_epi32(128);
                const __m256i msb_mask = _mm256_set1_epi16((short)0x8000);
                const __m256i ones16   = _mm256_set1_epi16(1);
                const __m256i wp_s1    = _mm256_set1_epi32((int32_t)((uint32_t)wsrc | (128u << 16)));
                const __m256i wp_sr0   = _mm256_set1_epi32((int32_t)((uint32_t)wsrc | ((uint32_t)rw[0] << 16)));
                __m256i       wp_pair[3];
                {
                    const uint32_t r0 = (nz & 1u);
                    for (uint32_t p = 0u, r = r0; r + 1u < nz; r += 2u, ++p) {
                        wp_pair[p] = _mm256_set1_epi32((int32_t)((uint32_t)rw[r] | ((uint32_t)rw[r + 1u] << 16)));
                    }
                }

                if (bw == 4u && (bh & 3u) == 0u) {
                    for (uint32_t y = 0; y < bh; y += 4u) {
                        const __m256i sv = mcd_load_4x4_u16(src + (ptrdiff_t)y * src_stride, src_stride);
                        __m256i       rv[6];
                        for (uint32_t r = 0; r < nz; ++r) {
                            rv[r] = mcd_load_4x4_u16(rp[r] + (ptrdiff_t)y * rs[r], rs[r]);
                        }
                        const __m256i res = mcd_degrain_16px_u16_madd(
                            sv, rv, nz, v128, ones16, wp_s1, wp_sr0, wp_pair, wsrc, rw, msb_mask);
                        mcd_store_4x4_u16(dst + (ptrdiff_t)y * dst_stride, dst_stride, res);
                    }
                    return;
                }
                if (bw == 8u && (bh & 1u) == 0u) {
                    for (uint32_t y = 0; y < bh; y += 2u) {
                        const __m256i sv = mcd_load_8x2_u16(src + (ptrdiff_t)y * src_stride, src_stride);
                        __m256i       rv[6];
                        for (uint32_t r = 0; r < nz; ++r) {
                            rv[r] = mcd_load_8x2_u16(rp[r] + (ptrdiff_t)y * rs[r], rs[r]);
                        }
                        const __m256i res = mcd_degrain_16px_u16_madd(
                            sv, rv, nz, v128, ones16, wp_s1, wp_sr0, wp_pair, wsrc, rw, msb_mask);
                        mcd_store_8x2_u16(dst + (ptrdiff_t)y * dst_stride, dst_stride, res);
                    }
                    return;
                }
                for (uint32_t y = 0; y < bh; ++y) {
                    const uint16_t* srow = src + (ptrdiff_t)y * src_stride;
                    uint16_t*       drow = dst + (ptrdiff_t)y * dst_stride;
                    for (uint32_t x = 0; x < bw; x += 16u) {
                        const __m256i sv = _mm256_loadu_si256((const __m256i*)(const void*)(srow + x));
                        __m256i       rv[6];
                        for (uint32_t r = 0; r < nz; ++r) {
                            rv[r] = _mm256_loadu_si256((const __m256i*)(const void*)(rp[r] + (ptrdiff_t)y * rs[r] + x));
                        }
                        const __m256i res = mcd_degrain_16px_u16_madd(
                            sv, rv, nz, v128, ones16, wp_s1, wp_sr0, wp_pair, wsrc, rw, msb_mask);
                        _mm256_storeu_si256((__m256i*)(void*)(drow + x), res);
                    }
                }
                return;
            }
        }
    }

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
                const __m128i pk  = pack_trunc_u16_256(sum);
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
                    const __m128i pk  = pack_trunc_u16_256(sum);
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
                const __m128i pk  = pack_trunc_u16_256(sum);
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
                    const __m128i pk  = pack_trunc_u16_256(sum);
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
            __m128i pk = pack_trunc_u16_256(sum);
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
            _mm_storel_epi64((__m128i*)(void*)(drow + x), pack_trunc_u16_128(sum));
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
    if (bw == 4u && (bh & 3u) == 0u) {
        for (uint32_t y = 0; y < bh; y += 4u) {
            const __m128i s8  = mcd_load_4x4_u8(src + (ptrdiff_t)y * src_stride, src_stride);
            const __m256i s16 = _mm256_slli_epi16(_mm256_cvtepu8_epi16(s8), 8);
            const __m256i w16 = _mm256_slli_epi16(
                mcd_load_4x4_u16((const uint16_t*)win + (ptrdiff_t)y * win_stride, win_stride), 2);
            const __m256i p = _mm256_mulhi_epu16(s16, w16);
            const __m256i d = mcd_load_4x4_u16(dst + (ptrdiff_t)y * dst_stride, dst_stride);
            mcd_store_4x4_u16(dst + (ptrdiff_t)y * dst_stride, dst_stride, _mm256_adds_epu16(d, p));
        }
        return;
    }
    if (bw == 8u && (bh & 1u) == 0u) {
        for (uint32_t y = 0; y < bh; y += 2u) {
            const __m128i s8  = mcd_load_8x2_u8(src + (ptrdiff_t)y * src_stride, src_stride);
            const __m256i s16 = _mm256_slli_epi16(_mm256_cvtepu8_epi16(s8), 8);
            const __m256i w16 = _mm256_slli_epi16(
                mcd_load_8x2_u16((const uint16_t*)win + (ptrdiff_t)y * win_stride, win_stride), 2);
            const __m256i p = _mm256_mulhi_epu16(s16, w16);
            const __m256i d = mcd_load_8x2_u16(dst + (ptrdiff_t)y * dst_stride, dst_stride);
            mcd_store_8x2_u16(dst + (ptrdiff_t)y * dst_stride, dst_stride, _mm256_adds_epu16(d, p));
        }
        return;
    }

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
    if (bw == 4u && (bh & 1u) == 0u) {
        for (uint32_t y = 0; y < bh; y += 2u) {
            const uint16_t* srow = src + (ptrdiff_t)y * src_stride;
            const int16_t*  wrow = win + (ptrdiff_t)y * win_stride;
            uint32_t*       drow = dst + (ptrdiff_t)y * dst_stride;
            const __m128i   s = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i*)(const void*)srow),
                                                   _mm_loadl_epi64((const __m128i*)(const void*)(srow + src_stride)));
            const __m128i   w = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i*)(const void*)wrow),
                                                   _mm_loadl_epi64((const __m128i*)(const void*)(wrow + win_stride)));
            const __m128i   lo16 = _mm_mullo_epi16(s, w);
            const __m128i   hi16 = _mm_mulhi_epu16(s, w);
            const __m128i   p0   = _mm_srli_epi32(_mm_unpacklo_epi16(lo16, hi16), 6);
            const __m128i   p1   = _mm_srli_epi32(_mm_unpackhi_epi16(lo16, hi16), 6);
            const __m128i   d0   = _mm_loadu_si128((const __m128i*)(const void*)drow);
            const __m128i   d1   = _mm_loadu_si128((const __m128i*)(const void*)(drow + dst_stride));
            _mm_storeu_si128((__m128i*)(void*)drow, _mm_add_epi32(d0, p0));
            _mm_storeu_si128((__m128i*)(void*)(drow + dst_stride), _mm_add_epi32(d1, p1));
        }
        return;
    }
    if (bw == 8u && (bh & 1u) == 0u) {
        for (uint32_t y = 0; y < bh; y += 2u) {
            const uint16_t* srow = src + (ptrdiff_t)y * src_stride;
            const int16_t*  wrow = win + (ptrdiff_t)y * win_stride;
            uint32_t*       drow = dst + (ptrdiff_t)y * dst_stride;
            const __m256i   s0   = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(const void*)srow));
            const __m256i   w0   = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(const void*)wrow));
            const __m256i   d0   = _mm256_loadu_si256((const __m256i*)(const void*)drow);
            const __m256i s1 = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(const void*)(srow + src_stride)));
            const __m256i w1 = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(const void*)(wrow + win_stride)));
            const __m256i d1 = _mm256_loadu_si256((const __m256i*)(const void*)(drow + dst_stride));
            const __m256i p0 = _mm256_srli_epi32(_mm256_mullo_epi32(s0, w0), 6);
            const __m256i p1 = _mm256_srli_epi32(_mm256_mullo_epi32(s1, w1), 6);
            _mm256_storeu_si256((__m256i*)(void*)drow, _mm256_add_epi32(d0, p0));
            _mm256_storeu_si256((__m256i*)(void*)(drow + dst_stride), _mm256_add_epi32(d1, p1));
        }
        return;
    }

    for (uint32_t y = 0; y < bh; ++y) {
        uint32_t*       drow = dst + (ptrdiff_t)y * dst_stride;
        const uint16_t* srow = src + (ptrdiff_t)y * src_stride;
        const int16_t*  wrow = win + (ptrdiff_t)y * win_stride;
        uint32_t        x    = 0;

        for (; x + 16u <= bw; x += 16u) {
            const __m256i s    = _mm256_loadu_si256((const __m256i*)(const void*)(srow + x));
            const __m256i w    = _mm256_loadu_si256((const __m256i*)(const void*)(wrow + x));
            const __m256i lo16 = _mm256_mullo_epi16(s, w);
            const __m256i hi16 = _mm256_mulhi_epu16(s, w);
            const __m256i plo  = _mm256_srli_epi32(_mm256_unpacklo_epi16(lo16, hi16), 6);
            const __m256i phi  = _mm256_srli_epi32(_mm256_unpackhi_epi16(lo16, hi16), 6);
            const __m256i p0   = _mm256_permute2x128_si256(plo, phi, 0x20);
            const __m256i p1   = _mm256_permute2x128_si256(plo, phi, 0x31);
            const __m256i d0   = _mm256_loadu_si256((const __m256i*)(const void*)(drow + x));
            const __m256i d1   = _mm256_loadu_si256((const __m256i*)(const void*)(drow + x + 8u));
            _mm256_storeu_si256((__m256i*)(void*)(drow + x), _mm256_add_epi32(d0, p0));
            _mm256_storeu_si256((__m256i*)(void*)(drow + x + 8u), _mm256_add_epi32(d1, p1));
        }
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

static inline void mcd_ov_add_4x4_u16_vec(uint32_t* dst, int32_t dst_stride, __m256i res, const int16_t* win,
                                          int32_t win_stride) {
    const __m256i w16 = mcd_load_4x4_u16((const uint16_t*)win, win_stride);
    const __m256i p01 = _mm256_srli_epi32(_mm256_mullo_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(res)),
                                                             _mm256_cvtepu16_epi32(_mm256_castsi256_si128(w16))),
                                          6);
    const __m256i p23 = _mm256_srli_epi32(_mm256_mullo_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(res, 1)),
                                                             _mm256_cvtepu16_epi32(_mm256_extracti128_si256(w16, 1))),
                                          6);
    uint32_t*     d0  = dst;
    uint32_t*     d1  = dst + dst_stride;
    uint32_t*     d2  = dst + 2 * (ptrdiff_t)dst_stride;
    uint32_t*     d3  = dst + 3 * (ptrdiff_t)dst_stride;
    _mm_storeu_si128((__m128i*)(void*)d0,
                     _mm_add_epi32(_mm_loadu_si128((const __m128i*)(const void*)d0), _mm256_castsi256_si128(p01)));
    _mm_storeu_si128((__m128i*)(void*)d1,
                     _mm_add_epi32(_mm_loadu_si128((const __m128i*)(const void*)d1), _mm256_extracti128_si256(p01, 1)));
    _mm_storeu_si128((__m128i*)(void*)d2,
                     _mm_add_epi32(_mm_loadu_si128((const __m128i*)(const void*)d2), _mm256_castsi256_si128(p23)));
    _mm_storeu_si128((__m128i*)(void*)d3,
                     _mm_add_epi32(_mm_loadu_si128((const __m128i*)(const void*)d3), _mm256_extracti128_si256(p23, 1)));
}

static inline void mcd_ov_add_8x2_u16_vec(uint32_t* dst, int32_t dst_stride, __m256i res, const int16_t* win,
                                          int32_t win_stride) {
    const __m256i s0 = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(res));
    const __m256i s1 = _mm256_cvtepu16_epi32(_mm256_extracti128_si256(res, 1));
    const __m256i w0 = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(const void*)win));
    const __m256i w1 = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(const void*)(win + win_stride)));
    const __m256i p0 = _mm256_srli_epi32(_mm256_mullo_epi32(s0, w0), 6);
    const __m256i p1 = _mm256_srli_epi32(_mm256_mullo_epi32(s1, w1), 6);
    uint32_t*     d1 = dst + dst_stride;
    _mm256_storeu_si256((__m256i*)(void*)dst,
                        _mm256_add_epi32(_mm256_loadu_si256((const __m256i*)(const void*)dst), p0));
    _mm256_storeu_si256((__m256i*)(void*)d1, _mm256_add_epi32(_mm256_loadu_si256((const __m256i*)(const void*)d1), p1));
}

static inline void mcd_ov_add_16x1_u16_vec(uint32_t* dst, __m256i res, const int16_t* win) {
    const __m256i w    = _mm256_loadu_si256((const __m256i*)(const void*)win);
    const __m256i lo16 = _mm256_mullo_epi16(res, w);
    const __m256i hi16 = _mm256_mulhi_epu16(res, w);
    const __m256i plo  = _mm256_srli_epi32(_mm256_unpacklo_epi16(lo16, hi16), 6);
    const __m256i phi  = _mm256_srli_epi32(_mm256_unpackhi_epi16(lo16, hi16), 6);
    const __m256i p0   = _mm256_permute2x128_si256(plo, phi, 0x20);
    const __m256i p1   = _mm256_permute2x128_si256(plo, phi, 0x31);
    const __m256i d0   = _mm256_loadu_si256((const __m256i*)(const void*)dst);
    const __m256i d1   = _mm256_loadu_si256((const __m256i*)(const void*)(dst + 8u));
    _mm256_storeu_si256((__m256i*)(void*)dst, _mm256_add_epi32(d0, p0));
    _mm256_storeu_si256((__m256i*)(void*)(dst + 8u), _mm256_add_epi32(d1, p1));
}

static inline bool mcd_degrain_ov_u8_1ref(uint16_t* dst, int32_t dst_stride, const uint8_t* src, int32_t src_stride,
                                          const uint8_t* r0, int32_t rs0, __m256i v128, __m256i vwsrc, uint16_t w0,
                                          const int16_t* win, int32_t win_stride, uint32_t bw, uint32_t bh) {
    const __m256i vw0 = _mm256_set1_epi16((int16_t)w0);
    if (bw == 4u && (bh & 3u) == 0u) {
        for (uint32_t y = 0; y < bh; y += 4u) {
            const __m128i sv8 = mcd_load_4x4_u8(src + (ptrdiff_t)y * src_stride, src_stride);
            const __m128i r0v = mcd_load_4x4_u8(r0 + (ptrdiff_t)y * rs0, rs0);
            const __m128i o8  = mcd_degrain_16px_u8_1ref(sv8, r0v, v128, vwsrc, vw0);
            const __m256i s16 = _mm256_slli_epi16(_mm256_cvtepu8_epi16(o8), 8);
            const __m256i w16 = _mm256_slli_epi16(
                mcd_load_4x4_u16((const uint16_t*)win + (ptrdiff_t)y * win_stride, win_stride), 2);
            const __m256i d = mcd_load_4x4_u16(dst + (ptrdiff_t)y * dst_stride, dst_stride);
            mcd_store_4x4_u16(
                dst + (ptrdiff_t)y * dst_stride, dst_stride, _mm256_adds_epu16(d, _mm256_mulhi_epu16(s16, w16)));
        }
        return true;
    }
    if (bw == 8u && (bh & 1u) == 0u) {
        for (uint32_t y = 0; y < bh; y += 2u) {
            const __m128i sv8 = mcd_load_8x2_u8(src + (ptrdiff_t)y * src_stride, src_stride);
            const __m128i r0v = mcd_load_8x2_u8(r0 + (ptrdiff_t)y * rs0, rs0);
            const __m128i o8  = mcd_degrain_16px_u8_1ref(sv8, r0v, v128, vwsrc, vw0);
            const __m256i s16 = _mm256_slli_epi16(_mm256_cvtepu8_epi16(o8), 8);
            const __m256i w16 = _mm256_slli_epi16(
                mcd_load_8x2_u16((const uint16_t*)win + (ptrdiff_t)y * win_stride, win_stride), 2);
            const __m256i d = mcd_load_8x2_u16(dst + (ptrdiff_t)y * dst_stride, dst_stride);
            mcd_store_8x2_u16(
                dst + (ptrdiff_t)y * dst_stride, dst_stride, _mm256_adds_epu16(d, _mm256_mulhi_epu16(s16, w16)));
        }
        return true;
    }
    if ((bw & 15u) == 0u) {
        for (uint32_t y = 0; y < bh; ++y) {
            const uint8_t* srow = src + (ptrdiff_t)y * src_stride;
            const uint8_t* r0r  = r0 + (ptrdiff_t)y * rs0;
            const int16_t* wrow = win + (ptrdiff_t)y * win_stride;
            uint16_t*      drow = dst + (ptrdiff_t)y * dst_stride;
            for (uint32_t x = 0; x < bw; x += 16u) {
                const __m128i sv8 = _mm_loadu_si128((const __m128i*)(const void*)(srow + x));
                const __m128i r0v = _mm_loadu_si128((const __m128i*)(const void*)(r0r + x));
                const __m128i o8  = mcd_degrain_16px_u8_1ref(sv8, r0v, v128, vwsrc, vw0);
                const __m256i s16 = _mm256_slli_epi16(_mm256_cvtepu8_epi16(o8), 8);
                const __m256i w16 = _mm256_slli_epi16(_mm256_loadu_si256((const __m256i*)(const void*)(wrow + x)), 2);
                const __m256i d   = _mm256_loadu_si256((const __m256i*)(const void*)(drow + x));
                _mm256_storeu_si256((__m256i*)(void*)(drow + x), _mm256_adds_epu16(d, _mm256_mulhi_epu16(s16, w16)));
            }
        }
        return true;
    }
    return false;
}

static inline bool mcd_degrain_ov_u8_2ref(uint16_t* dst, int32_t dst_stride, const uint8_t* src, int32_t src_stride,
                                          const uint8_t* r0, int32_t rs0, const uint8_t* r1, int32_t rs1, __m256i v128,
                                          __m256i vwsrc, uint16_t w0, uint16_t w1, const int16_t* win,
                                          int32_t win_stride, uint32_t bw, uint32_t bh) {
    const __m256i vw0 = _mm256_set1_epi16((int16_t)w0);
    const __m256i vw1 = _mm256_set1_epi16((int16_t)w1);
    if (bw == 4u && (bh & 3u) == 0u) {
        for (uint32_t y = 0; y < bh; y += 4u) {
            const __m128i sv8 = mcd_load_4x4_u8(src + (ptrdiff_t)y * src_stride, src_stride);
            const __m128i r0v = mcd_load_4x4_u8(r0 + (ptrdiff_t)y * rs0, rs0);
            const __m128i r1v = mcd_load_4x4_u8(r1 + (ptrdiff_t)y * rs1, rs1);
            const __m128i o8  = mcd_degrain_16px_u8_2ref(sv8, r0v, r1v, v128, vwsrc, vw0, vw1);
            const __m256i s16 = _mm256_slli_epi16(_mm256_cvtepu8_epi16(o8), 8);
            const __m256i w16 = _mm256_slli_epi16(
                mcd_load_4x4_u16((const uint16_t*)win + (ptrdiff_t)y * win_stride, win_stride), 2);
            const __m256i d = mcd_load_4x4_u16(dst + (ptrdiff_t)y * dst_stride, dst_stride);
            mcd_store_4x4_u16(
                dst + (ptrdiff_t)y * dst_stride, dst_stride, _mm256_adds_epu16(d, _mm256_mulhi_epu16(s16, w16)));
        }
        return true;
    }
    if (bw == 8u && (bh & 1u) == 0u) {
        for (uint32_t y = 0; y < bh; y += 2u) {
            const __m128i sv8 = mcd_load_8x2_u8(src + (ptrdiff_t)y * src_stride, src_stride);
            const __m128i r0v = mcd_load_8x2_u8(r0 + (ptrdiff_t)y * rs0, rs0);
            const __m128i r1v = mcd_load_8x2_u8(r1 + (ptrdiff_t)y * rs1, rs1);
            const __m128i o8  = mcd_degrain_16px_u8_2ref(sv8, r0v, r1v, v128, vwsrc, vw0, vw1);
            const __m256i s16 = _mm256_slli_epi16(_mm256_cvtepu8_epi16(o8), 8);
            const __m256i w16 = _mm256_slli_epi16(
                mcd_load_8x2_u16((const uint16_t*)win + (ptrdiff_t)y * win_stride, win_stride), 2);
            const __m256i d = mcd_load_8x2_u16(dst + (ptrdiff_t)y * dst_stride, dst_stride);
            mcd_store_8x2_u16(
                dst + (ptrdiff_t)y * dst_stride, dst_stride, _mm256_adds_epu16(d, _mm256_mulhi_epu16(s16, w16)));
        }
        return true;
    }
    if ((bw & 15u) == 0u) {
        for (uint32_t y = 0; y < bh; ++y) {
            const uint8_t* srow = src + (ptrdiff_t)y * src_stride;
            const uint8_t* r0r  = r0 + (ptrdiff_t)y * rs0;
            const uint8_t* r1r  = r1 + (ptrdiff_t)y * rs1;
            const int16_t* wrow = win + (ptrdiff_t)y * win_stride;
            uint16_t*      drow = dst + (ptrdiff_t)y * dst_stride;
            for (uint32_t x = 0; x < bw; x += 16u) {
                const __m128i sv8 = _mm_loadu_si128((const __m128i*)(const void*)(srow + x));
                const __m128i r0v = _mm_loadu_si128((const __m128i*)(const void*)(r0r + x));
                const __m128i r1v = _mm_loadu_si128((const __m128i*)(const void*)(r1r + x));
                const __m128i o8  = mcd_degrain_16px_u8_2ref(sv8, r0v, r1v, v128, vwsrc, vw0, vw1);
                const __m256i s16 = _mm256_slli_epi16(_mm256_cvtepu8_epi16(o8), 8);
                const __m256i w16 = _mm256_slli_epi16(_mm256_loadu_si256((const __m256i*)(const void*)(wrow + x)), 2);
                const __m256i d   = _mm256_loadu_si256((const __m256i*)(const void*)(drow + x));
                _mm256_storeu_si256((__m256i*)(void*)(drow + x), _mm256_adds_epu16(d, _mm256_mulhi_epu16(s16, w16)));
            }
        }
        return true;
    }
    return false;
}

void svt_mcd_simd_degrain_ov_u8_avx2(uint16_t* dst, int32_t dst_stride, const uint8_t* src, int32_t src_stride,
                                     const uint8_t* const* refs, const int32_t* ref_strides, uint32_t n_refs,
                                     uint16_t wsrc, const uint16_t* wrefs, const int16_t* win, int32_t win_stride,
                                     uint32_t bw, uint32_t bh) {
    const __m256i v128  = _mm256_set1_epi16(128);
    const __m256i vwsrc = _mm256_set1_epi16((int16_t)wsrc);
    if (n_refs == 1u && wrefs[0] != 0u &&
        mcd_degrain_ov_u8_1ref(dst,
                               dst_stride,
                               src,
                               src_stride,
                               refs[0],
                               ref_strides[0],
                               v128,
                               vwsrc,
                               wrefs[0],
                               win,
                               win_stride,
                               bw,
                               bh)) {
        return;
    }
    if (n_refs == 2u && wrefs[0] != 0u && wrefs[1] != 0u &&
        mcd_degrain_ov_u8_2ref(dst,
                               dst_stride,
                               src,
                               src_stride,
                               refs[0],
                               ref_strides[0],
                               refs[1],
                               ref_strides[1],
                               v128,
                               vwsrc,
                               wrefs[0],
                               wrefs[1],
                               win,
                               win_stride,
                               bw,
                               bh)) {
        return;
    }
    if (n_refs <= 6u) {
        const uint8_t* rp[6];
        int32_t        rs[6];
        uint16_t       rw[6];
        uint32_t       nz = 0u;
        for (uint32_t r = 0; r < n_refs; ++r) {
            if (wrefs[r]) {
                rp[nz] = refs[r];
                rs[nz] = ref_strides[r];
                rw[nz] = wrefs[r];
                ++nz;
            }
        }
        if (nz == 1u &&
            mcd_degrain_ov_u8_1ref(
                dst, dst_stride, src, src_stride, rp[0], rs[0], v128, vwsrc, rw[0], win, win_stride, bw, bh)) {
            return;
        }
        if (nz == 2u &&
            mcd_degrain_ov_u8_2ref(dst,
                                   dst_stride,
                                   src,
                                   src_stride,
                                   rp[0],
                                   rs[0],
                                   rp[1],
                                   rs[1],
                                   v128,
                                   vwsrc,
                                   rw[0],
                                   rw[1],
                                   win,
                                   win_stride,
                                   bw,
                                   bh)) {
            return;
        }
        if (nz >= 3u && ((bw == 4u && (bh & 3u) == 0u) || (bw == 8u && (bh & 1u) == 0u) || ((bw & 15u) == 0u))) {
            __m256i vwr[6];
            for (uint32_t r = 0; r < nz; ++r) {
                vwr[r] = _mm256_set1_epi16((int16_t)rw[r]);
            }
            if (bw == 4u && (bh & 3u) == 0u) {
                for (uint32_t y = 0; y < bh; y += 4u) {
                    const __m128i sv8 = mcd_load_4x4_u8(src + (ptrdiff_t)y * src_stride, src_stride);
                    __m128i       rv8[6];
                    for (uint32_t r = 0; r < nz; ++r) {
                        rv8[r] = mcd_load_4x4_u8(rp[r] + (ptrdiff_t)y * rs[r], rs[r]);
                    }
                    const __m128i o8  = mcd_degrain_16px_u8(sv8, rv8, nz, v128, vwsrc, vwr);
                    const __m256i s16 = _mm256_slli_epi16(_mm256_cvtepu8_epi16(o8), 8);
                    const __m256i w16 = _mm256_slli_epi16(
                        mcd_load_4x4_u16((const uint16_t*)win + (ptrdiff_t)y * win_stride, win_stride), 2);
                    const __m256i d = mcd_load_4x4_u16(dst + (ptrdiff_t)y * dst_stride, dst_stride);
                    mcd_store_4x4_u16(dst + (ptrdiff_t)y * dst_stride,
                                      dst_stride,
                                      _mm256_adds_epu16(d, _mm256_mulhi_epu16(s16, w16)));
                }
                return;
            }
            if (bw == 8u && (bh & 1u) == 0u) {
                for (uint32_t y = 0; y < bh; y += 2u) {
                    const __m128i sv8 = mcd_load_8x2_u8(src + (ptrdiff_t)y * src_stride, src_stride);
                    __m128i       rv8[6];
                    for (uint32_t r = 0; r < nz; ++r) {
                        rv8[r] = mcd_load_8x2_u8(rp[r] + (ptrdiff_t)y * rs[r], rs[r]);
                    }
                    const __m128i o8  = mcd_degrain_16px_u8(sv8, rv8, nz, v128, vwsrc, vwr);
                    const __m256i s16 = _mm256_slli_epi16(_mm256_cvtepu8_epi16(o8), 8);
                    const __m256i w16 = _mm256_slli_epi16(
                        mcd_load_8x2_u16((const uint16_t*)win + (ptrdiff_t)y * win_stride, win_stride), 2);
                    const __m256i d = mcd_load_8x2_u16(dst + (ptrdiff_t)y * dst_stride, dst_stride);
                    mcd_store_8x2_u16(dst + (ptrdiff_t)y * dst_stride,
                                      dst_stride,
                                      _mm256_adds_epu16(d, _mm256_mulhi_epu16(s16, w16)));
                }
                return;
            }
            for (uint32_t y = 0; y < bh; ++y) {
                const uint8_t* srow = src + (ptrdiff_t)y * src_stride;
                const int16_t* wrow = win + (ptrdiff_t)y * win_stride;
                uint16_t*      drow = dst + (ptrdiff_t)y * dst_stride;
                for (uint32_t x = 0; x < bw; x += 16u) {
                    const __m128i sv8 = _mm_loadu_si128((const __m128i*)(const void*)(srow + x));
                    __m128i       rv8[6];
                    for (uint32_t r = 0; r < nz; ++r) {
                        rv8[r] = _mm_loadu_si128((const __m128i*)(const void*)(rp[r] + (ptrdiff_t)y * rs[r] + x));
                    }
                    const __m128i o8  = mcd_degrain_16px_u8(sv8, rv8, nz, v128, vwsrc, vwr);
                    const __m256i s16 = _mm256_slli_epi16(_mm256_cvtepu8_epi16(o8), 8);
                    const __m256i w16 = _mm256_slli_epi16(_mm256_loadu_si256((const __m256i*)(const void*)(wrow + x)),
                                                          2);
                    const __m256i d   = _mm256_loadu_si256((const __m256i*)(const void*)(drow + x));
                    _mm256_storeu_si256((__m256i*)(void*)(drow + x),
                                        _mm256_adds_epu16(d, _mm256_mulhi_epu16(s16, w16)));
                }
            }
            return;
        }
    }
    {
        const __m256i v128_256 = _mm256_set1_epi16(128);
        const __m256i vwsrc256 = _mm256_set1_epi16((int16_t)wsrc);
        const __m128i v128_128 = _mm_set1_epi16(128);
        const __m128i vwsrc128 = _mm_set1_epi16((int16_t)wsrc);
        for (uint32_t y = 0; y < bh; ++y) {
            uint16_t*      drow = dst + (ptrdiff_t)y * dst_stride;
            const uint8_t* srow = src + (ptrdiff_t)y * src_stride;
            const int16_t* wrow = win + (ptrdiff_t)y * win_stride;
            uint32_t       x    = 0;
            for (; x + 16u <= bw; x += 16u) {
                __m256i sv  = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(const void*)(srow + x)));
                __m256i sum = _mm256_add_epi16(v128_256, _mm256_mullo_epi16(sv, vwsrc256));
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
                _mm256_storeu_si256((__m256i*)(void*)(drow + x), _mm256_add_epi16(d, _mm256_mulhi_epu16(pix, w)));
            }
            for (; x + 8u <= bw; x += 8u) {
                __m128i sv  = _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i*)(const void*)(srow + x)));
                __m128i sum = _mm_add_epi16(v128_128, _mm_mullo_epi16(sv, vwsrc128));
                for (uint32_t r = 0; r < n_refs; ++r) {
                    if (!wrefs[r]) {
                        continue;
                    }
                    const uint8_t* rptr = refs[r] + (ptrdiff_t)y * ref_strides[r] + x;
                    __m128i        rv   = _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i*)(const void*)rptr));
                    sum = _mm_add_epi16(sum, _mm_mullo_epi16(rv, _mm_set1_epi16((int16_t)wrefs[r])));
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
}

static inline bool mcd_degrain_ov_u16_1ref_madd(uint32_t* dst, int32_t dst_stride, const uint16_t* src,
                                                int32_t src_stride, const uint16_t* r0, int32_t rs0, uint16_t wsrc,
                                                uint16_t w0, const int16_t* win, int32_t win_stride, uint32_t bw,
                                                uint32_t bh) {
    if (bw == 4u && (bh & 3u) == 0u) {
        const __m256i v128     = _mm256_set1_epi32(128);
        const __m256i msb_mask = _mm256_set1_epi16((short)0x8000);
        const __m256i wp_sr0   = _mm256_set1_epi32((int32_t)((uint32_t)wsrc | ((uint32_t)w0 << 16)));
        for (uint32_t y = 0; y < bh; y += 4u) {
            const __m256i sv  = mcd_load_4x4_u16(src + (ptrdiff_t)y * src_stride, src_stride);
            const __m256i r0v = mcd_load_4x4_u16(r0 + (ptrdiff_t)y * rs0, rs0);
            const __m256i res = mcd_degrain_16px_u16_1ref_madd(sv, r0v, v128, wp_sr0, msb_mask, wsrc, w0);
            mcd_ov_add_4x4_u16_vec(
                dst + (ptrdiff_t)y * dst_stride, dst_stride, res, win + (ptrdiff_t)y * win_stride, win_stride);
        }
        return true;
    }
    if (bw == 8u && (bh & 1u) == 0u) {
        const __m256i v128     = _mm256_set1_epi32(128);
        const __m256i msb_mask = _mm256_set1_epi16((short)0x8000);
        const __m256i wp_sr0   = _mm256_set1_epi32((int32_t)((uint32_t)wsrc | ((uint32_t)w0 << 16)));
        for (uint32_t y = 0; y < bh; y += 2u) {
            const __m256i sv  = mcd_load_8x2_u16(src + (ptrdiff_t)y * src_stride, src_stride);
            const __m256i r0v = mcd_load_8x2_u16(r0 + (ptrdiff_t)y * rs0, rs0);
            const __m256i res = mcd_degrain_16px_u16_1ref_madd(sv, r0v, v128, wp_sr0, msb_mask, wsrc, w0);
            mcd_ov_add_8x2_u16_vec(
                dst + (ptrdiff_t)y * dst_stride, dst_stride, res, win + (ptrdiff_t)y * win_stride, win_stride);
        }
        return true;
    }
    if ((bw & 15u) == 0u) {
        const __m256i v128     = _mm256_set1_epi32(128);
        const __m256i msb_mask = _mm256_set1_epi16((short)0x8000);
        const __m256i wp_sr0   = _mm256_set1_epi32((int32_t)((uint32_t)wsrc | ((uint32_t)w0 << 16)));
        for (uint32_t y = 0; y < bh; ++y) {
            const uint16_t* srow = src + (ptrdiff_t)y * src_stride;
            const uint16_t* r0r  = r0 + (ptrdiff_t)y * rs0;
            const int16_t*  wrow = win + (ptrdiff_t)y * win_stride;
            uint32_t*       drow = dst + (ptrdiff_t)y * dst_stride;
            for (uint32_t x = 0; x < bw; x += 16u) {
                const __m256i sv  = _mm256_loadu_si256((const __m256i*)(const void*)(srow + x));
                const __m256i r0v = _mm256_loadu_si256((const __m256i*)(const void*)(r0r + x));
                const __m256i res = mcd_degrain_16px_u16_1ref_madd(sv, r0v, v128, wp_sr0, msb_mask, wsrc, w0);
                mcd_ov_add_16x1_u16_vec(drow + x, res, wrow + x);
            }
        }
        return true;
    }
    return false;
}

static inline bool mcd_degrain_ov_u16_2ref_madd(uint32_t* dst, int32_t dst_stride, const uint16_t* src,
                                                int32_t src_stride, const uint16_t* r0, int32_t rs0, const uint16_t* r1,
                                                int32_t rs1, uint16_t wsrc, uint16_t w0, uint16_t w1,
                                                const int16_t* win, int32_t win_stride, uint32_t bw, uint32_t bh) {
    if (bw == 4u && (bh & 3u) == 0u) {
        const __m256i msb_mask = _mm256_set1_epi16((short)0x8000);
        const __m256i ones16   = _mm256_set1_epi16(1);
        const __m256i wp_s1    = _mm256_set1_epi32((int32_t)((uint32_t)wsrc | (128u << 16)));
        const __m256i wp_01    = _mm256_set1_epi32((int32_t)((uint32_t)w0 | ((uint32_t)w1 << 16)));
        for (uint32_t y = 0; y < bh; y += 4u) {
            const __m256i sv  = mcd_load_4x4_u16(src + (ptrdiff_t)y * src_stride, src_stride);
            const __m256i r0v = mcd_load_4x4_u16(r0 + (ptrdiff_t)y * rs0, rs0);
            const __m256i r1v = mcd_load_4x4_u16(r1 + (ptrdiff_t)y * rs1, rs1);
            const __m256i res = mcd_degrain_16px_u16_2ref_madd(
                sv, r0v, r1v, ones16, wp_s1, wp_01, msb_mask, wsrc, w0, w1);
            mcd_ov_add_4x4_u16_vec(
                dst + (ptrdiff_t)y * dst_stride, dst_stride, res, win + (ptrdiff_t)y * win_stride, win_stride);
        }
        return true;
    }
    if (bw == 8u && (bh & 1u) == 0u) {
        const __m256i msb_mask = _mm256_set1_epi16((short)0x8000);
        const __m256i ones16   = _mm256_set1_epi16(1);
        const __m256i wp_s1    = _mm256_set1_epi32((int32_t)((uint32_t)wsrc | (128u << 16)));
        const __m256i wp_01    = _mm256_set1_epi32((int32_t)((uint32_t)w0 | ((uint32_t)w1 << 16)));
        for (uint32_t y = 0; y < bh; y += 2u) {
            const __m256i sv  = mcd_load_8x2_u16(src + (ptrdiff_t)y * src_stride, src_stride);
            const __m256i r0v = mcd_load_8x2_u16(r0 + (ptrdiff_t)y * rs0, rs0);
            const __m256i r1v = mcd_load_8x2_u16(r1 + (ptrdiff_t)y * rs1, rs1);
            const __m256i res = mcd_degrain_16px_u16_2ref_madd(
                sv, r0v, r1v, ones16, wp_s1, wp_01, msb_mask, wsrc, w0, w1);
            mcd_ov_add_8x2_u16_vec(
                dst + (ptrdiff_t)y * dst_stride, dst_stride, res, win + (ptrdiff_t)y * win_stride, win_stride);
        }
        return true;
    }
    if ((bw & 15u) == 0u) {
        const __m256i msb_mask = _mm256_set1_epi16((short)0x8000);
        const __m256i ones16   = _mm256_set1_epi16(1);
        const __m256i wp_s1    = _mm256_set1_epi32((int32_t)((uint32_t)wsrc | (128u << 16)));
        const __m256i wp_01    = _mm256_set1_epi32((int32_t)((uint32_t)w0 | ((uint32_t)w1 << 16)));
        for (uint32_t y = 0; y < bh; ++y) {
            const uint16_t* srow = src + (ptrdiff_t)y * src_stride;
            const uint16_t* r0r  = r0 + (ptrdiff_t)y * rs0;
            const uint16_t* r1r  = r1 + (ptrdiff_t)y * rs1;
            const int16_t*  wrow = win + (ptrdiff_t)y * win_stride;
            uint32_t*       drow = dst + (ptrdiff_t)y * dst_stride;
            for (uint32_t x = 0; x < bw; x += 16u) {
                const __m256i sv  = _mm256_loadu_si256((const __m256i*)(const void*)(srow + x));
                const __m256i r0v = _mm256_loadu_si256((const __m256i*)(const void*)(r0r + x));
                const __m256i r1v = _mm256_loadu_si256((const __m256i*)(const void*)(r1r + x));
                const __m256i res = mcd_degrain_16px_u16_2ref_madd(
                    sv, r0v, r1v, ones16, wp_s1, wp_01, msb_mask, wsrc, w0, w1);
                mcd_ov_add_16x1_u16_vec(drow + x, res, wrow + x);
            }
        }
        return true;
    }
    return false;
}

void svt_mcd_simd_degrain_ov_u16_avx2(uint32_t* dst, int32_t dst_stride, const uint16_t* src, int32_t src_stride,
                                      const uint16_t* const* refs, const int32_t* ref_strides, uint32_t n_refs,
                                      uint16_t wsrc, const uint16_t* wrefs, const int16_t* win, int32_t win_stride,
                                      uint32_t bw, uint32_t bh) {
    if (n_refs == 1u && wrefs[0] != 0u && ((uint32_t)wsrc + (uint32_t)wrefs[0] <= 512u) &&
        mcd_degrain_ov_u16_1ref_madd(
            dst, dst_stride, src, src_stride, refs[0], ref_strides[0], wsrc, wrefs[0], win, win_stride, bw, bh)) {
        return;
    }
    if (n_refs == 2u && wrefs[0] != 0u && wrefs[1] != 0u &&
        ((uint32_t)wsrc + (uint32_t)wrefs[0] + (uint32_t)wrefs[1] <= 512u) &&
        mcd_degrain_ov_u16_2ref_madd(dst,
                                     dst_stride,
                                     src,
                                     src_stride,
                                     refs[0],
                                     ref_strides[0],
                                     refs[1],
                                     ref_strides[1],
                                     wsrc,
                                     wrefs[0],
                                     wrefs[1],
                                     win,
                                     win_stride,
                                     bw,
                                     bh)) {
        return;
    }
    if (n_refs <= 6u) {
        const uint16_t* rp[6];
        int32_t         rs[6];
        uint16_t        rw[6];
        uint32_t        nz    = 0u;
        uint64_t        sum_w = wsrc;
        for (uint32_t r = 0; r < n_refs; ++r) {
            if (wrefs[r]) {
                rp[nz] = refs[r];
                rs[nz] = ref_strides[r];
                rw[nz] = wrefs[r];
                sum_w += wrefs[r];
                ++nz;
            }
        }
        if (nz >= 1u && sum_w <= 512ull) {
            if (nz == 1u &&
                mcd_degrain_ov_u16_1ref_madd(
                    dst, dst_stride, src, src_stride, rp[0], rs[0], wsrc, rw[0], win, win_stride, bw, bh)) {
                return;
            }
            if (nz == 2u &&
                mcd_degrain_ov_u16_2ref_madd(dst,
                                             dst_stride,
                                             src,
                                             src_stride,
                                             rp[0],
                                             rs[0],
                                             rp[1],
                                             rs[1],
                                             wsrc,
                                             rw[0],
                                             rw[1],
                                             win,
                                             win_stride,
                                             bw,
                                             bh)) {
                return;
            }
            if ((bw == 4u && (bh & 3u) == 0u) || (bw == 8u && (bh & 1u) == 0u) || ((bw & 15u) == 0u)) {
                const __m256i v128     = _mm256_set1_epi32(128);
                const __m256i msb_mask = _mm256_set1_epi16((short)0x8000);
                const __m256i ones16   = _mm256_set1_epi16(1);
                const __m256i wp_s1    = _mm256_set1_epi32((int32_t)((uint32_t)wsrc | (128u << 16)));
                const __m256i wp_sr0   = _mm256_set1_epi32((int32_t)((uint32_t)wsrc | ((uint32_t)rw[0] << 16)));
                __m256i       wp_pair[3];
                {
                    const uint32_t r0 = (nz & 1u);
                    for (uint32_t p = 0u, r = r0; r + 1u < nz; r += 2u, ++p) {
                        wp_pair[p] = _mm256_set1_epi32((int32_t)((uint32_t)rw[r] | ((uint32_t)rw[r + 1u] << 16)));
                    }
                }
                if (bw == 4u && (bh & 3u) == 0u) {
                    for (uint32_t y = 0; y < bh; y += 4u) {
                        const __m256i sv = mcd_load_4x4_u16(src + (ptrdiff_t)y * src_stride, src_stride);
                        __m256i       rv[6];
                        for (uint32_t r = 0; r < nz; ++r) {
                            rv[r] = mcd_load_4x4_u16(rp[r] + (ptrdiff_t)y * rs[r], rs[r]);
                        }
                        const __m256i res = mcd_degrain_16px_u16_madd(
                            sv, rv, nz, v128, ones16, wp_s1, wp_sr0, wp_pair, wsrc, rw, msb_mask);
                        mcd_ov_add_4x4_u16_vec(dst + (ptrdiff_t)y * dst_stride,
                                               dst_stride,
                                               res,
                                               win + (ptrdiff_t)y * win_stride,
                                               win_stride);
                    }
                    return;
                }
                if (bw == 8u && (bh & 1u) == 0u) {
                    for (uint32_t y = 0; y < bh; y += 2u) {
                        const __m256i sv = mcd_load_8x2_u16(src + (ptrdiff_t)y * src_stride, src_stride);
                        __m256i       rv[6];
                        for (uint32_t r = 0; r < nz; ++r) {
                            rv[r] = mcd_load_8x2_u16(rp[r] + (ptrdiff_t)y * rs[r], rs[r]);
                        }
                        const __m256i res = mcd_degrain_16px_u16_madd(
                            sv, rv, nz, v128, ones16, wp_s1, wp_sr0, wp_pair, wsrc, rw, msb_mask);
                        mcd_ov_add_8x2_u16_vec(dst + (ptrdiff_t)y * dst_stride,
                                               dst_stride,
                                               res,
                                               win + (ptrdiff_t)y * win_stride,
                                               win_stride);
                    }
                    return;
                }
                for (uint32_t y = 0; y < bh; ++y) {
                    const uint16_t* srow = src + (ptrdiff_t)y * src_stride;
                    const int16_t*  wrow = win + (ptrdiff_t)y * win_stride;
                    uint32_t*       drow = dst + (ptrdiff_t)y * dst_stride;
                    for (uint32_t x = 0; x < bw; x += 16u) {
                        const __m256i sv = _mm256_loadu_si256((const __m256i*)(const void*)(srow + x));
                        __m256i       rv[6];
                        for (uint32_t r = 0; r < nz; ++r) {
                            rv[r] = _mm256_loadu_si256((const __m256i*)(const void*)(rp[r] + (ptrdiff_t)y * rs[r] + x));
                        }
                        const __m256i res = mcd_degrain_16px_u16_madd(
                            sv, rv, nz, v128, ones16, wp_s1, wp_sr0, wp_pair, wsrc, rw, msb_mask);
                        mcd_ov_add_16x1_u16_vec(drow + x, res, wrow + x);
                    }
                }
                return;
            }
        }
    }
    {
        const __m256i v128_32  = _mm256_set1_epi32(128);
        const __m256i vwsrc_32 = _mm256_set1_epi32((int32_t)wsrc);
        const __m128i v128_128 = _mm_set1_epi32(128);
        const __m128i vwsrc128 = _mm_set1_epi32((int32_t)wsrc);
        for (uint32_t y = 0; y < bh; ++y) {
            uint32_t*       drow = dst + (ptrdiff_t)y * dst_stride;
            const uint16_t* srow = src + (ptrdiff_t)y * src_stride;
            const int16_t*  wrow = win + (ptrdiff_t)y * win_stride;
            uint32_t        x    = 0;
            for (; x + 8u <= bw; x += 8u) {
                __m256i sv  = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(const void*)(srow + x)));
                __m256i sum = _mm256_add_epi32(v128_32, _mm256_mullo_epi32(sv, vwsrc_32));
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
            for (; x + 4u <= bw; x += 4u) {
                __m128i sv  = _mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i*)(const void*)(srow + x)));
                __m128i sum = _mm_add_epi32(v128_128, _mm_mullo_epi32(sv, vwsrc128));
                for (uint32_t r = 0; r < n_refs; ++r) {
                    if (!wrefs[r]) {
                        continue;
                    }
                    const uint16_t* rptr = refs[r] + (ptrdiff_t)y * ref_strides[r] + x;
                    __m128i         rv   = _mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i*)(const void*)rptr));
                    sum = _mm_add_epi32(sum, _mm_mullo_epi32(rv, _mm_set1_epi32((int32_t)wrefs[r])));
                }
                const __m128i pix = _mm_srli_epi32(sum, 8);
                const __m128i w   = _mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i*)(const void*)(wrow + x)));
                const __m128i d   = _mm_loadu_si128((const __m128i*)(const void*)(drow + x));
                _mm_storeu_si128((__m128i*)(void*)(drow + x),
                                 _mm_add_epi32(d, _mm_srli_epi32(_mm_mullo_epi32(pix, w), 6)));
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
}

static inline uint64_t mcd_hsum_epi64(__m128i v) {
    return (uint64_t)_mm_cvtsi128_si64(v) + (uint64_t)_mm_cvtsi128_si64(_mm_unpackhi_epi64(v, v));
}

static inline void mcd_r2_accum_4cells(__m128i va, __m128i vb, __m128i mask32, __m128i* acc_sa, __m128i* acc_sb,
                                       __m128i* acc_sa2, __m128i* acc_sb2, __m128i* acc_sd2) {
    const __m128i va_hi = _mm_srli_epi64(va, 32);
    const __m128i vb_hi = _mm_srli_epi64(vb, 32);
    *acc_sa             = _mm_add_epi64(*acc_sa, _mm_add_epi64(_mm_and_si128(va, mask32), va_hi));
    *acc_sb             = _mm_add_epi64(*acc_sb, _mm_add_epi64(_mm_and_si128(vb, mask32), vb_hi));
    *acc_sa2            = _mm_add_epi64(*acc_sa2, _mm_add_epi64(_mm_mul_epu32(va, va), _mm_mul_epu32(va_hi, va_hi)));
    *acc_sb2            = _mm_add_epi64(*acc_sb2, _mm_add_epi64(_mm_mul_epu32(vb, vb), _mm_mul_epu32(vb_hi, vb_hi)));
    const __m128i ad    = _mm_sub_epi32(_mm_max_epu32(va, vb), _mm_min_epu32(va, vb));
    const __m128i ad_hi = _mm_srli_epi64(ad, 32);
    *acc_sd2            = _mm_add_epi64(*acc_sd2, _mm_add_epi64(_mm_mul_epu32(ad, ad), _mm_mul_epu32(ad_hi, ad_hi)));
}

static inline __m128i mcd_r2_cell4_sum4_u8(const uint8_t* p, uint32_t stride, __m128i ones_u8, __m128i ones_i16) {
    const __m128i r0 = _mm_maddubs_epi16(_mm_loadu_si128((const __m128i*)(const void*)p), ones_u8);
    const __m128i r1 = _mm_maddubs_epi16(_mm_loadu_si128((const __m128i*)(const void*)(p + stride)), ones_u8);
    const __m128i r2 = _mm_maddubs_epi16(_mm_loadu_si128((const __m128i*)(const void*)(p + 2u * (size_t)stride)),
                                         ones_u8);
    const __m128i r3 = _mm_maddubs_epi16(_mm_loadu_si128((const __m128i*)(const void*)(p + 3u * (size_t)stride)),
                                         ones_u8);
    const __m128i s  = _mm_add_epi16(_mm_add_epi16(r0, r1), _mm_add_epi16(r2, r3));
    return _mm_madd_epi16(s, ones_i16);
}

static inline __m128i mcd_r2_cell4_sum4_u16(const uint16_t* p, uint32_t stride, __m256i vpmax, __m256i ones16) {
    const __m256i r0 = _mm256_min_epu16(_mm256_loadu_si256((const __m256i*)(const void*)p), vpmax);
    const __m256i r1 = _mm256_min_epu16(_mm256_loadu_si256((const __m256i*)(const void*)(p + stride)), vpmax);
    const __m256i r2 = _mm256_min_epu16(_mm256_loadu_si256((const __m256i*)(const void*)(p + 2u * (size_t)stride)),
                                        vpmax);
    const __m256i r3 = _mm256_min_epu16(_mm256_loadu_si256((const __m256i*)(const void*)(p + 3u * (size_t)stride)),
                                        vpmax);
    const __m256i s  = _mm256_add_epi16(_mm256_add_epi16(r0, r1), _mm256_add_epi16(r2, r3));
    const __m256i p2 = _mm256_madd_epi16(s, ones16);
    const __m256i h  = _mm256_hadd_epi32(p2, p2);
    return _mm_unpacklo_epi64(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1));
}

void svt_mcd_simd_r2_accum_u8_cell4_avx2(const uint8_t* a, uint32_t sa_stride, const uint8_t* b, uint32_t sb_stride,
                                         uint32_t cw, uint32_t ch, uint64_t* out_sa, uint64_t* out_sb,
                                         uint64_t* out_sa2, uint64_t* out_sb2, uint64_t* out_sd2) {
    const __m128i ones_u8  = _mm_set1_epi8(1);
    const __m128i ones_i16 = _mm_set1_epi16(1);
    const __m128i mask32   = _mm_set_epi32(0, -1, 0, -1);
    __m128i       acc_sa   = _mm_setzero_si128();
    __m128i       acc_sb   = _mm_setzero_si128();
    __m128i       acc_sa2  = _mm_setzero_si128();
    __m128i       acc_sb2  = _mm_setzero_si128();
    __m128i       acc_sd2  = _mm_setzero_si128();
    uint64_t      t_sa = 0u, t_sb = 0u, t_sa2 = 0u, t_sb2 = 0u, t_sd2 = 0u;
    const size_t  ra_step = (size_t)sa_stride << 2u;
    const size_t  rb_step = (size_t)sb_stride << 2u;

    for (uint32_t cy = 0u; cy < ch; ++cy) {
        const uint8_t* ra = a;
        const uint8_t* rb = b;
        uint32_t       cx = 0u;
        for (; cx + 4u <= cw; cx += 4u) {
            const __m128i va = mcd_r2_cell4_sum4_u8(ra, sa_stride, ones_u8, ones_i16);
            const __m128i vb = mcd_r2_cell4_sum4_u8(rb, sb_stride, ones_u8, ones_i16);
            mcd_r2_accum_4cells(va, vb, mask32, &acc_sa, &acc_sb, &acc_sa2, &acc_sb2, &acc_sd2);
            ra += 16u;
            rb += 16u;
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
            t_sa += va;
            t_sb += vb;
            t_sa2 += (uint64_t)va * va;
            t_sb2 += (uint64_t)vb * vb;
            t_sd2 += (uint64_t)(d * d);
            ra += 4u;
            rb += 4u;
        }
        a += ra_step;
        b += rb_step;
    }
    *out_sa  = t_sa + mcd_hsum_epi64(acc_sa);
    *out_sb  = t_sb + mcd_hsum_epi64(acc_sb);
    *out_sa2 = t_sa2 + mcd_hsum_epi64(acc_sa2);
    *out_sb2 = t_sb2 + mcd_hsum_epi64(acc_sb2);
    *out_sd2 = t_sd2 + mcd_hsum_epi64(acc_sd2);
}

void svt_mcd_simd_r2_accum_u16_cell4_avx2(const uint16_t* a, uint32_t sa_stride, const uint16_t* b, uint32_t sb_stride,
                                          uint32_t cw, uint32_t ch, uint32_t pmax, uint64_t* out_sa, uint64_t* out_sb,
                                          uint64_t* out_sa2, uint64_t* out_sb2, uint64_t* out_sd2) {
    if (pmax > 8191u) {
        svt_mcd_simd_r2_accum_u16_cell4_c(
            a, sa_stride, b, sb_stride, cw, ch, pmax, out_sa, out_sb, out_sa2, out_sb2, out_sd2);
        return;
    }
    const __m256i vpmax   = _mm256_set1_epi16((short)pmax);
    const __m256i ones16  = _mm256_set1_epi16(1);
    const __m128i mask32  = _mm_set_epi32(0, -1, 0, -1);
    __m128i       acc_sa  = _mm_setzero_si128();
    __m128i       acc_sb  = _mm_setzero_si128();
    __m128i       acc_sa2 = _mm_setzero_si128();
    __m128i       acc_sb2 = _mm_setzero_si128();
    __m128i       acc_sd2 = _mm_setzero_si128();
    uint64_t      t_sa = 0u, t_sb = 0u, t_sa2 = 0u, t_sb2 = 0u, t_sd2 = 0u;
    const size_t  ra_step = (size_t)sa_stride << 2u;
    const size_t  rb_step = (size_t)sb_stride << 2u;

    for (uint32_t cy = 0u; cy < ch; ++cy) {
        const uint16_t* ra = a;
        const uint16_t* rb = b;
        uint32_t        cx = 0u;
        for (; cx + 4u <= cw; cx += 4u) {
            const __m128i va = mcd_r2_cell4_sum4_u16(ra, sa_stride, vpmax, ones16);
            const __m128i vb = mcd_r2_cell4_sum4_u16(rb, sb_stride, vpmax, ones16);
            mcd_r2_accum_4cells(va, vb, mask32, &acc_sa, &acc_sb, &acc_sa2, &acc_sb2, &acc_sd2);
            ra += 16u;
            rb += 16u;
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
            t_sa += va;
            t_sb += vb;
            t_sa2 += (uint64_t)va * va;
            t_sb2 += (uint64_t)vb * vb;
            t_sd2 += (uint64_t)(d * d);
            ra += 4u;
            rb += 4u;
        }
        a += ra_step;
        b += rb_step;
    }
    *out_sa  = t_sa + mcd_hsum_epi64(acc_sa);
    *out_sb  = t_sb + mcd_hsum_epi64(acc_sb);
    *out_sa2 = t_sa2 + mcd_hsum_epi64(acc_sa2);
    *out_sb2 = t_sb2 + mcd_hsum_epi64(acc_sb2);
    *out_sd2 = t_sd2 + mcd_hsum_epi64(acc_sd2);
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
