/*
 * Copyright (c) 2006, A.G.Balakhnin aka Fizick (MVTools)
 * Copyright (c) 2024-2026, Fredrik Mellbin (MVUtensils)
 * Copyright (c) 2026, Uranite
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */
// bit-identical to scalar C in mc_denoise_me.c, incl MVUtensils/x264 >>1 SATD normalization

#include <emmintrin.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "mc_denoise.h"
#include "mc_denoise_simd.h"
#include "common_dsp_rtcd.h"

static inline uint64_t sad_hsum128_epi64_sse2(__m128i v) {
    const __m128i s = _mm_add_epi64(v, _mm_unpackhi_epi64(v, v));
    return (uint64_t)_mm_cvtsi128_si64(s);
}

static inline uint64_t sad_hsum128_epi32_sse2(__m128i v) {
    __m128i s = _mm_add_epi32(v, _mm_shuffle_epi32(v, _MM_SHUFFLE(1, 0, 3, 2)));
    s         = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return (uint64_t)(uint32_t)_mm_cvtsi128_si32(s);
}

static inline __m128i abs_epi16_sse2(__m128i x) {
    const __m128i sign = _mm_srai_epi16(x, 15);
    return _mm_sub_epi16(_mm_xor_si128(x, sign), sign);
}

static inline __m128i abs_epi32_sse2(__m128i x) {
    const __m128i sign = _mm_srai_epi32(x, 31);
    return _mm_sub_epi32(_mm_xor_si128(x, sign), sign);
}

static inline __m128i max_epi32_sse2(__m128i a, __m128i b) {
    const __m128i mask = _mm_cmpgt_epi32(a, b);
    return _mm_or_si128(_mm_and_si128(mask, a), _mm_andnot_si128(mask, b));
}

uint64_t svt_mcd_simd_sad_u8u8_sse2(const uint8_t* a, int32_t sa, const uint8_t* b, int32_t sb, uint32_t w, uint32_t h,
                           uint64_t bound) {
    __m128i  vacc = _mm_setzero_si128();
    uint64_t tail = 0;

    for (uint32_t y = 0; y < h; ++y) {
        uint32_t x = 0;
        for (; x + 16u <= w; x += 16u) {
            const __m128i va = _mm_loadu_si128((const __m128i*)(const void*)(a + x));
            const __m128i vb = _mm_loadu_si128((const __m128i*)(const void*)(b + x));
            vacc             = _mm_add_epi64(vacc, _mm_sad_epu8(va, vb));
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
            const uint64_t so_far = tail + sad_hsum128_epi64_sse2(vacc);
            if (so_far >= bound) {
                return so_far;
            }
        }
        a += sa;
        b += sb;
    }
    return tail + sad_hsum128_epi64_sse2(vacc);
}

uint64_t svt_mcd_simd_sad_u16u16_sse2(const uint16_t* a, int32_t sa, const uint16_t* b, int32_t sb, uint32_t w, uint32_t h,
                             uint64_t bound) {
    if ((uint64_t)w * h > 32768ull) {
        return svt_mcd_simd_sad_u16u16_c(a, sa, b, sb, w, h, bound);
    }
    const __m128i ones = _mm_set1_epi16(1);
    const __m128i bias = _mm_set1_epi16((short)0x8000);
    if (w == 4u && h == 4u) {
        const __m128i a01 = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i*)(const void*)a),
                                               _mm_loadl_epi64((const __m128i*)(const void*)(a + sa)));
        const __m128i a23 = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i*)(const void*)(a + 2 * (ptrdiff_t)sa)),
                                               _mm_loadl_epi64((const __m128i*)(const void*)(a + 3 * (ptrdiff_t)sa)));
        const __m128i b01 = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i*)(const void*)b),
                                               _mm_loadl_epi64((const __m128i*)(const void*)(b + sb)));
        const __m128i b23 = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i*)(const void*)(b + 2 * (ptrdiff_t)sb)),
                                               _mm_loadl_epi64((const __m128i*)(const void*)(b + 3 * (ptrdiff_t)sb)));
        const __m128i d0  = _mm_or_si128(_mm_subs_epu16(a01, b01), _mm_subs_epu16(b01, a01));
        const __m128i d1  = _mm_or_si128(_mm_subs_epu16(a23, b23), _mm_subs_epu16(b23, a23));
        const __m128i s   = _mm_add_epi32(_mm_madd_epi16(_mm_xor_si128(d0, bias), ones),
                                          _mm_madd_epi16(_mm_xor_si128(d1, bias), ones));
        return (uint64_t)((uint32_t)sad_hsum128_epi32_sse2(s) + 32768u * 16u);
    }
    if (w == 8u && (h & 1u) == 0u) {
        __m128i acc0 = _mm_setzero_si128();
        __m128i acc1 = _mm_setzero_si128();
        for (uint32_t y = 0; y < h; y += 2u) {
            const __m128i a0 = _mm_loadu_si128((const __m128i*)(const void*)a);
            const __m128i b0 = _mm_loadu_si128((const __m128i*)(const void*)b);
            const __m128i a1 = _mm_loadu_si128((const __m128i*)(const void*)(a + sa));
            const __m128i b1 = _mm_loadu_si128((const __m128i*)(const void*)(b + sb));
            const __m128i d0 = _mm_or_si128(_mm_subs_epu16(a0, b0), _mm_subs_epu16(b0, a0));
            const __m128i d1 = _mm_or_si128(_mm_subs_epu16(a1, b1), _mm_subs_epu16(b1, a1));
            acc0             = _mm_add_epi32(acc0, _mm_madd_epi16(_mm_xor_si128(d0, bias), ones));
            acc1             = _mm_add_epi32(acc1, _mm_madd_epi16(_mm_xor_si128(d1, bias), ones));
            a += 2 * (ptrdiff_t)sa;
            b += 2 * (ptrdiff_t)sb;
            if (bound && (y & 2u) == 2u && y + 2u < h) {
                const uint32_t vsum =
                    (uint32_t)sad_hsum128_epi32_sse2(_mm_add_epi32(acc0, acc1)) + 32768u * ((y + 2u) * 8u);
                if ((uint64_t)vsum >= bound) {
                    return (uint64_t)vsum;
                }
            }
        }
        return (uint64_t)((uint32_t)sad_hsum128_epi32_sse2(_mm_add_epi32(acc0, acc1)) + 32768u * (h * 8u));
    }
    __m128i       vacc   = _mm_setzero_si128();
    uint64_t      tail   = 0;
    uint32_t      vec_px = 0;

    for (uint32_t y = 0; y < h; ++y) {
        uint32_t x = 0;
        for (; x + 8u <= w; x += 8u) {
            const __m128i va = _mm_loadu_si128((const __m128i*)(const void*)(a + x));
            const __m128i vb = _mm_loadu_si128((const __m128i*)(const void*)(b + x));
            const __m128i d  = _mm_or_si128(_mm_subs_epu16(va, vb), _mm_subs_epu16(vb, va));
            vacc             = _mm_add_epi32(vacc, _mm_madd_epi16(_mm_xor_si128(d, bias), ones));
            vec_px += 8u;
        }
        for (; x < w; ++x) {
            const int d = (int)a[x] - (int)b[x];
            tail += (uint64_t)(d < 0 ? -d : d);
        }
        if (bound && (y & 3u) == 3u && y + 1u < h) {
            const uint32_t vsum = (uint32_t)sad_hsum128_epi32_sse2(vacc) + 32768u * vec_px;
            if (tail + (uint64_t)vsum >= bound) {
                return tail + (uint64_t)vsum;
            }
        }
        a += sa;
        b += sb;
    }
    return tail + (uint64_t)(uint32_t)((uint32_t)sad_hsum128_epi32_sse2(vacc) + 32768u * vec_px);
}

uint64_t svt_mcd_simd_sad_u8u16_sse2(const uint8_t* a, int32_t sa, const uint16_t* b, int32_t sb, uint32_t w, uint32_t h,
                            uint64_t bound) {
    if ((uint64_t)w * h * 65535ull >= 0x7fffffffull) {
        return svt_mcd_simd_sad_u8u16_c(a, sa, b, sb, w, h, bound);
    }
    const __m128i z    = _mm_setzero_si128();
    const __m128i ones = _mm_set1_epi16(1);
    const __m128i bias = _mm_set1_epi16((short)0x8000);
    __m128i       vacc = z;
    uint64_t      tail = 0;
    uint32_t      vpx  = 0;

    for (uint32_t y = 0; y < h; ++y) {
        uint32_t x = 0;
        for (; x + 8u <= w; x += 8u) {
            const __m128i va = _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i*)(const void*)(a + x)), z);
            const __m128i vb = _mm_loadu_si128((const __m128i*)(const void*)(b + x));
            const __m128i d  = _mm_or_si128(_mm_subs_epu16(va, vb), _mm_subs_epu16(vb, va));
            vacc             = _mm_add_epi32(vacc, _mm_madd_epi16(_mm_xor_si128(d, bias), ones));
            vpx += 8u;
        }
        for (; x < w; ++x) {
            const int d = (int)a[x] - (int)b[x];
            tail += (uint64_t)(d < 0 ? -d : d);
        }
        if (bound && (y & 3u) == 3u && y + 1u < h) {
            const uint32_t vsum = (uint32_t)sad_hsum128_epi32_sse2(vacc) + 32768u * vpx;
            if (tail + (uint64_t)vsum >= bound) {
                return tail + (uint64_t)vsum;
            }
        }
        a += sa;
        b += sb;
    }
    return tail + (uint64_t)(uint32_t)((uint32_t)sad_hsum128_epi32_sse2(vacc) + 32768u * vpx);
}

uint64_t svt_mcd_simd_sad_u16u8_sse2(const uint16_t* a, int32_t sa, const uint8_t* b, int32_t sb, uint32_t w, uint32_t h,
                            uint64_t bound) {
    return svt_mcd_simd_sad_u8u16_sse2(b, sb, a, sa, w, h, bound);
}

static inline __m128i satd_4x4_u8_sse2_impl(const uint8_t* s, int32_t sp, const uint8_t* r, int32_t rp) {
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
    const __m128i d0 =
        _mm_sub_epi16(_mm_unpacklo_epi8(_mm_cvtsi32_si128((int)s0), z), _mm_unpacklo_epi8(_mm_cvtsi32_si128((int)r0), z));
    const __m128i d1 =
        _mm_sub_epi16(_mm_unpacklo_epi8(_mm_cvtsi32_si128((int)s1), z), _mm_unpacklo_epi8(_mm_cvtsi32_si128((int)r1), z));
    const __m128i d2 =
        _mm_sub_epi16(_mm_unpacklo_epi8(_mm_cvtsi32_si128((int)s2), z), _mm_unpacklo_epi8(_mm_cvtsi32_si128((int)r2), z));
    const __m128i d3 =
        _mm_sub_epi16(_mm_unpacklo_epi8(_mm_cvtsi32_si128((int)s3), z), _mm_unpacklo_epi8(_mm_cvtsi32_si128((int)r3), z));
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
    const __m128i m0 = _mm_max_epi16(abs_epi16_sse2(u0), abs_epi16_sse2(u2));
    const __m128i m1 = _mm_max_epi16(abs_epi16_sse2(u1), abs_epi16_sse2(u3));
    return _mm_madd_epi16(_mm_add_epi16(m0, m1), _mm_set1_epi16(1));
}

static inline __m128i satd_8x4_u8_sse2_impl(const uint8_t* s, int32_t sp, const uint8_t* r, int32_t rp) {
    const __m128i z    = _mm_setzero_si128();
    const __m128i d0   = _mm_sub_epi16(_mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i*)(const void*)(s + 0 * (ptrdiff_t)sp)), z),
                                       _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i*)(const void*)(r + 0 * (ptrdiff_t)rp)), z));
    const __m128i d1   = _mm_sub_epi16(_mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i*)(const void*)(s + 1 * (ptrdiff_t)sp)), z),
                                       _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i*)(const void*)(r + 1 * (ptrdiff_t)rp)), z));
    const __m128i d2   = _mm_sub_epi16(_mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i*)(const void*)(s + 2 * (ptrdiff_t)sp)), z),
                                       _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i*)(const void*)(r + 2 * (ptrdiff_t)rp)), z));
    const __m128i d3   = _mm_sub_epi16(_mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i*)(const void*)(s + 3 * (ptrdiff_t)sp)), z),
                                       _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i*)(const void*)(r + 3 * (ptrdiff_t)rp)), z));
    const __m128i t0   = _mm_add_epi16(d0, d1), t1 = _mm_sub_epi16(d0, d1);
    const __m128i t2   = _mm_add_epi16(d2, d3), t3 = _mm_sub_epi16(d2, d3);
    const __m128i h0   = _mm_add_epi16(t0, t2), h1 = _mm_add_epi16(t1, t3);
    const __m128i h2   = _mm_sub_epi16(t0, t2), h3 = _mm_sub_epi16(t1, t3);
    const __m128i lo01 = _mm_unpacklo_epi16(h0, h1), hi01 = _mm_unpackhi_epi16(h0, h1);
    const __m128i lo23 = _mm_unpacklo_epi16(h2, h3), hi23 = _mm_unpackhi_epi16(h2, h3);
    const __m128i loA  = _mm_unpacklo_epi32(lo01, lo23), hiA = _mm_unpackhi_epi32(lo01, lo23);
    const __m128i loB  = _mm_unpacklo_epi32(hi01, hi23), hiB = _mm_unpackhi_epi32(hi01, hi23);
    const __m128i r0   = _mm_unpacklo_epi64(loA, loB), r1 = _mm_unpackhi_epi64(loA, loB);
    const __m128i r2   = _mm_unpacklo_epi64(hiA, hiB), r3 = _mm_unpackhi_epi64(hiA, hiB);
    const __m128i u0   = _mm_add_epi16(r0, r1), u1 = _mm_sub_epi16(r0, r1);
    const __m128i u2   = _mm_add_epi16(r2, r3), u3 = _mm_sub_epi16(r2, r3);
    const __m128i m0   = _mm_max_epi16(abs_epi16_sse2(u0), abs_epi16_sse2(u2));
    const __m128i m1   = _mm_max_epi16(abs_epi16_sse2(u1), abs_epi16_sse2(u3));
    return _mm_madd_epi16(_mm_add_epi16(m0, m1), _mm_set1_epi16(1));
}

uint64_t svt_mcd_simd_satd_u8u8_sse2(const uint8_t* a, int32_t sa, const uint8_t* b, int32_t sb, uint32_t w, uint32_t h,
                            uint64_t bound) {
    __m128i acc = _mm_setzero_si128();
    for (uint32_t y = 0; y + 4u <= h; y += 4u) {
        uint32_t x = 0;
        for (; x + 8u <= w; x += 8u) {
            acc = _mm_add_epi32(
                acc, satd_8x4_u8_sse2_impl(a + (ptrdiff_t)y * sa + x, sa, b + (ptrdiff_t)y * sb + x, sb));
        }
        if (x + 4u <= w) {
            acc = _mm_add_epi32(
                acc, satd_4x4_u8_sse2_impl(a + (ptrdiff_t)y * sa + x, sa, b + (ptrdiff_t)y * sb + x, sb));
        }
        if (bound && y + 4u < h) {
            const uint64_t total = sad_hsum128_epi32_sse2(acc);
            if (total >= bound) {
                return total;
            }
        }
    }
    return sad_hsum128_epi32_sse2(acc);
}

static inline __m128i satd_4x4_u16_sse2_impl(const uint16_t* s, int32_t sp, const uint16_t* r, int32_t rp) {
    const __m128i z  = _mm_setzero_si128();
    const __m128i d0 = _mm_sub_epi32(_mm_unpacklo_epi16(_mm_loadl_epi64((const __m128i*)(const void*)(s + 0 * (ptrdiff_t)sp)), z),
                                     _mm_unpacklo_epi16(_mm_loadl_epi64((const __m128i*)(const void*)(r + 0 * (ptrdiff_t)rp)), z));
    const __m128i d1 = _mm_sub_epi32(_mm_unpacklo_epi16(_mm_loadl_epi64((const __m128i*)(const void*)(s + 1 * (ptrdiff_t)sp)), z),
                                     _mm_unpacklo_epi16(_mm_loadl_epi64((const __m128i*)(const void*)(r + 1 * (ptrdiff_t)rp)), z));
    const __m128i d2 = _mm_sub_epi32(_mm_unpacklo_epi16(_mm_loadl_epi64((const __m128i*)(const void*)(s + 2 * (ptrdiff_t)sp)), z),
                                     _mm_unpacklo_epi16(_mm_loadl_epi64((const __m128i*)(const void*)(r + 2 * (ptrdiff_t)rp)), z));
    const __m128i d3 = _mm_sub_epi32(_mm_unpacklo_epi16(_mm_loadl_epi64((const __m128i*)(const void*)(s + 3 * (ptrdiff_t)sp)), z),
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
    const __m128i m0 = max_epi32_sse2(abs_epi32_sse2(u0), abs_epi32_sse2(u2));
    const __m128i m1 = max_epi32_sse2(abs_epi32_sse2(u1), abs_epi32_sse2(u3));
    return _mm_add_epi32(m0, m1);
}

uint64_t svt_mcd_simd_satd_u16u16_sse2(const uint16_t* a, int32_t sa, const uint16_t* b, int32_t sb, uint32_t w, uint32_t h,
                              uint64_t bound) {
    const __m128i z   = _mm_setzero_si128();
    __m128i       acc = z;
    for (uint32_t y = 0; y + 4u <= h; y += 4u) {
        for (uint32_t x = 0; x + 4u <= w; x += 4u) {
            const __m128i v = satd_4x4_u16_sse2_impl(a + (ptrdiff_t)y * sa + x, sa, b + (ptrdiff_t)y * sb + x, sb);
            acc             = _mm_add_epi64(acc, _mm_add_epi64(_mm_unpacklo_epi32(v, z), _mm_unpackhi_epi32(v, z)));
        }
        if (bound && y + 4u < h) {
            const uint64_t so_far = sad_hsum128_epi64_sse2(acc);
            if (so_far >= bound) {
                return so_far;
            }
        }
    }
    return sad_hsum128_epi64_sse2(acc);
}

static inline __m128i satd_4x4_u10_sse2_impl(const uint16_t* s, int32_t sp, const uint16_t* r, int32_t rp) {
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
    const __m128i T0 = q0, T1 = _mm_unpackhi_epi64(q0, q0);
    const __m128i T2 = q1, T3 = _mm_unpackhi_epi64(q1, q1);
    const __m128i u0 = _mm_add_epi16(T0, T1), u1 = _mm_sub_epi16(T0, T1);
    const __m128i u2 = _mm_add_epi16(T2, T3), u3 = _mm_sub_epi16(T2, T3);
    const __m128i m0 = _mm_max_epi16(abs_epi16_sse2(u0), abs_epi16_sse2(u2));
    const __m128i m1 = _mm_max_epi16(abs_epi16_sse2(u1), abs_epi16_sse2(u3));
    return _mm_move_epi64(_mm_add_epi16(m0, m1));
}

static inline __m128i satd_8x4_u10_sse2_impl(const uint16_t* s, int32_t sp, const uint16_t* r, int32_t rp) {
    const __m128i d0 = _mm_sub_epi16(_mm_loadu_si128((const __m128i*)(const void*)(s + 0 * (ptrdiff_t)sp)),
                                     _mm_loadu_si128((const __m128i*)(const void*)(r + 0 * (ptrdiff_t)rp)));
    const __m128i d1 = _mm_sub_epi16(_mm_loadu_si128((const __m128i*)(const void*)(s + 1 * (ptrdiff_t)sp)),
                                     _mm_loadu_si128((const __m128i*)(const void*)(r + 1 * (ptrdiff_t)rp)));
    const __m128i d2 = _mm_sub_epi16(_mm_loadu_si128((const __m128i*)(const void*)(s + 2 * (ptrdiff_t)sp)),
                                     _mm_loadu_si128((const __m128i*)(const void*)(r + 2 * (ptrdiff_t)rp)));
    const __m128i d3 = _mm_sub_epi16(_mm_loadu_si128((const __m128i*)(const void*)(s + 3 * (ptrdiff_t)sp)),
                                     _mm_loadu_si128((const __m128i*)(const void*)(r + 3 * (ptrdiff_t)rp)));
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
    const __m128i m0 = _mm_max_epi16(abs_epi16_sse2(u0), abs_epi16_sse2(u2));
    const __m128i m1 = _mm_max_epi16(abs_epi16_sse2(u1), abs_epi16_sse2(u3));
    return _mm_add_epi16(m0, m1);
}

uint64_t svt_mcd_simd_satd_u10u10_sse2(const uint16_t* a, int32_t sa, const uint16_t* b, int32_t sb, uint32_t w,
                                       uint32_t h, uint64_t bound) {
    if ((uint64_t)w * h > 65536ull) {
        return svt_mcd_simd_satd_u16u16_sse2(a, sa, b, sb, w, h, bound);
    }
    const __m128i ones16 = _mm_set1_epi16(1);
    __m128i       acc    = _mm_setzero_si128();
    for (uint32_t y = 0; y + 4u <= h; y += 4u) {
        const uint16_t* ay = a + (ptrdiff_t)y * sa;
        const uint16_t* by = b + (ptrdiff_t)y * sb;
        uint32_t        x  = 0;
        for (; x + 8u <= w; x += 8u) {
            acc = _mm_add_epi32(acc, _mm_madd_epi16(satd_8x4_u10_sse2_impl(ay + x, sa, by + x, sb), ones16));
        }
        if (x + 4u <= w) {
            acc = _mm_add_epi32(acc, _mm_madd_epi16(satd_4x4_u10_sse2_impl(ay + x, sa, by + x, sb), ones16));
        }
        if (bound && y + 4u < h) {
            const uint64_t so_far = sad_hsum128_epi32_sse2(acc);
            if (so_far >= bound) {
                return so_far;
            }
        }
    }
    return sad_hsum128_epi32_sse2(acc);
}
