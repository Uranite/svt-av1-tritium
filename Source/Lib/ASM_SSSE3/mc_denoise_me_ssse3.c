/*
 * Copyright (c) 2006, A.G.Balakhnin aka Fizick (MVTools)
 * Copyright (c) 2024-2026, Fredrik Mellbin (MVUtensils)
 * Copyright (c) 2026, Uranite
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */
// bit-identical to scalar C in mc_denoise_me.c, incl MVUtensils/x264 >>1 SATD normalization

#include <tmmintrin.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "mc_denoise.h"
#include "mc_denoise_simd.h"
#include "common_dsp_rtcd.h"

static inline uint64_t sad_hsum128_epi64_ssse3(__m128i v) {
    const __m128i s = _mm_add_epi64(v, _mm_unpackhi_epi64(v, v));
    return (uint64_t)_mm_cvtsi128_si64(s);
}

static inline uint64_t sad_hsum128_epi32_ssse3(__m128i v) {
    __m128i s = _mm_add_epi32(v, _mm_shuffle_epi32(v, _MM_SHUFFLE(1, 0, 3, 2)));
    s         = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return (uint64_t)(uint32_t)_mm_cvtsi128_si32(s);
}

static inline __m128i max_epi32_ssse3(__m128i a, __m128i b) {
    const __m128i mask = _mm_cmpgt_epi32(a, b);
    return _mm_or_si128(_mm_and_si128(mask, a), _mm_andnot_si128(mask, b));
}

static inline __m128i satd_4x4_u8_ssse3(const uint8_t* s, int32_t sp, const uint8_t* r, int32_t rp) {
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

static inline __m128i satd_8x4_u8_ssse3(const uint8_t* s, int32_t sp, const uint8_t* r, int32_t rp) {
    const __m128i hmul = _mm_setr_epi8(1, 1, 1, 1, 1, 1, 1, 1, 1, -1, 1, -1, 1, -1, 1, -1);
    const __m128i sw   = _mm_setr_epi8(2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13);
    const __m128i ev   = _mm_setr_epi16(1, 0, 1, 0, 1, 0, 1, 0);

    const __m128i ls0 = _mm_loadl_epi64((const __m128i*)(const void*)(s + 0 * (ptrdiff_t)sp));
    const __m128i lr0 = _mm_loadl_epi64((const __m128i*)(const void*)(r + 0 * (ptrdiff_t)rp));
    const __m128i R0  = _mm_sub_epi16(_mm_maddubs_epi16(_mm_unpacklo_epi64(ls0, ls0), hmul),
                                      _mm_maddubs_epi16(_mm_unpacklo_epi64(lr0, lr0), hmul));

    const __m128i ls1 = _mm_loadl_epi64((const __m128i*)(const void*)(s + 1 * (ptrdiff_t)sp));
    const __m128i lr1 = _mm_loadl_epi64((const __m128i*)(const void*)(r + 1 * (ptrdiff_t)rp));
    const __m128i R1  = _mm_sub_epi16(_mm_maddubs_epi16(_mm_unpacklo_epi64(ls1, ls1), hmul),
                                      _mm_maddubs_epi16(_mm_unpacklo_epi64(lr1, lr1), hmul));

    const __m128i ls2 = _mm_loadl_epi64((const __m128i*)(const void*)(s + 2 * (ptrdiff_t)sp));
    const __m128i lr2 = _mm_loadl_epi64((const __m128i*)(const void*)(r + 2 * (ptrdiff_t)rp));
    const __m128i R2  = _mm_sub_epi16(_mm_maddubs_epi16(_mm_unpacklo_epi64(ls2, ls2), hmul),
                                      _mm_maddubs_epi16(_mm_unpacklo_epi64(lr2, lr2), hmul));

    const __m128i ls3 = _mm_loadl_epi64((const __m128i*)(const void*)(s + 3 * (ptrdiff_t)sp));
    const __m128i lr3 = _mm_loadl_epi64((const __m128i*)(const void*)(r + 3 * (ptrdiff_t)rp));
    const __m128i R3  = _mm_sub_epi16(_mm_maddubs_epi16(_mm_unpacklo_epi64(ls3, ls3), hmul),
                                      _mm_maddubs_epi16(_mm_unpacklo_epi64(lr3, lr3), hmul));

    const __m128i t0 = _mm_add_epi16(R0, R1), t1 = _mm_sub_epi16(R0, R1);
    const __m128i t2 = _mm_add_epi16(R2, R3), t3 = _mm_sub_epi16(R2, R3);
    const __m128i V0 = _mm_add_epi16(t0, t2), V1 = _mm_add_epi16(t1, t3);
    const __m128i V2 = _mm_sub_epi16(t0, t2), V3 = _mm_sub_epi16(t1, t3);

    const __m128i a0 = _mm_abs_epi16(V0), p0 = _mm_max_epi16(a0, _mm_shuffle_epi8(a0, sw));
    const __m128i a1 = _mm_abs_epi16(V1), p1 = _mm_max_epi16(a1, _mm_shuffle_epi8(a1, sw));
    const __m128i a2 = _mm_abs_epi16(V2), p2 = _mm_max_epi16(a2, _mm_shuffle_epi8(a2, sw));
    const __m128i a3 = _mm_abs_epi16(V3), p3 = _mm_max_epi16(a3, _mm_shuffle_epi8(a3, sw));

    const __m128i m = _mm_add_epi16(_mm_add_epi16(p0, p1), _mm_add_epi16(p2, p3));
    return _mm_madd_epi16(m, ev);
}

uint64_t svt_mcd_simd_satd_u8u8_ssse3(const uint8_t* a, int32_t sa, const uint8_t* b, int32_t sb, uint32_t w,
                                      uint32_t h, uint64_t bound) {
    __m128i acc = _mm_setzero_si128();
    for (uint32_t y = 0; y + 4u <= h; y += 4u) {
        uint32_t x = 0;
        for (; x + 8u <= w; x += 8u) {
            acc = _mm_add_epi32(acc, satd_8x4_u8_ssse3(a + (ptrdiff_t)y * sa + x, sa, b + (ptrdiff_t)y * sb + x, sb));
        }
        if (x + 4u <= w) {
            acc = _mm_add_epi32(acc, satd_4x4_u8_ssse3(a + (ptrdiff_t)y * sa + x, sa, b + (ptrdiff_t)y * sb + x, sb));
        }
        if (bound && y + 4u < h) {
            const uint64_t total = sad_hsum128_epi32_ssse3(acc);
            if (total >= bound) {
                return total;
            }
        }
    }
    return sad_hsum128_epi32_ssse3(acc);
}

static inline __m128i satd_4x4_u16_ssse3(const uint16_t* s, int32_t sp, const uint16_t* r, int32_t rp) {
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
    const __m128i m0 = max_epi32_ssse3(_mm_abs_epi32(u0), _mm_abs_epi32(u2));
    const __m128i m1 = max_epi32_ssse3(_mm_abs_epi32(u1), _mm_abs_epi32(u3));
    return _mm_add_epi32(m0, m1);
}

uint64_t svt_mcd_simd_satd_u16u16_ssse3(const uint16_t* a, int32_t sa, const uint16_t* b, int32_t sb, uint32_t w,
                                        uint32_t h, uint64_t bound) {
    const __m128i z   = _mm_setzero_si128();
    __m128i       acc = z;
    for (uint32_t y = 0; y + 4u <= h; y += 4u) {
        for (uint32_t x = 0; x + 4u <= w; x += 4u) {
            const __m128i v = satd_4x4_u16_ssse3(a + (ptrdiff_t)y * sa + x, sa, b + (ptrdiff_t)y * sb + x, sb);
            acc             = _mm_add_epi64(acc, _mm_add_epi64(_mm_unpacklo_epi32(v, z), _mm_unpackhi_epi32(v, z)));
        }
        if (bound && y + 4u < h) {
            const uint64_t so_far = sad_hsum128_epi64_ssse3(acc);
            if (so_far >= bound) {
                return so_far;
            }
        }
    }
    return sad_hsum128_epi64_ssse3(acc);
}

static inline __m128i satd_4x4_u10_ssse3(const uint16_t* s, int32_t sp, const uint16_t* r, int32_t rp) {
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
    const __m128i m0 = _mm_max_epi16(_mm_abs_epi16(u0), _mm_abs_epi16(u2));
    const __m128i m1 = _mm_max_epi16(_mm_abs_epi16(u1), _mm_abs_epi16(u3));
    return _mm_move_epi64(_mm_add_epi16(m0, m1));
}

static inline __m128i satd_8x4_u10_ssse3(const uint16_t* s, int32_t sp, const uint16_t* r, int32_t rp) {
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
    const __m128i m0 = _mm_max_epi16(_mm_abs_epi16(u0), _mm_abs_epi16(u2));
    const __m128i m1 = _mm_max_epi16(_mm_abs_epi16(u1), _mm_abs_epi16(u3));
    return _mm_add_epi16(m0, m1);
}

uint64_t svt_mcd_simd_satd_u10u10_ssse3(const uint16_t* a, int32_t sa, const uint16_t* b, int32_t sb, uint32_t w,
                                        uint32_t h, uint64_t bound) {
    if ((uint64_t)w * h > 65536ull) {
        return svt_mcd_simd_satd_u16u16_ssse3(a, sa, b, sb, w, h, bound);
    }
    const __m128i ones16 = _mm_set1_epi16(1);
    __m128i       acc    = _mm_setzero_si128();
    for (uint32_t y = 0; y + 4u <= h; y += 4u) {
        const uint16_t* ay = a + (ptrdiff_t)y * sa;
        const uint16_t* by = b + (ptrdiff_t)y * sb;
        uint32_t        x  = 0;
        for (; x + 8u <= w; x += 8u) {
            acc = _mm_add_epi32(acc, _mm_madd_epi16(satd_8x4_u10_ssse3(ay + x, sa, by + x, sb), ones16));
        }
        if (x + 4u <= w) {
            acc = _mm_add_epi32(acc, _mm_madd_epi16(satd_4x4_u10_ssse3(ay + x, sa, by + x, sb), ones16));
        }
        if (bound && y + 4u < h) {
            const uint64_t so_far = sad_hsum128_epi32_ssse3(acc);
            if (so_far >= bound) {
                return so_far;
            }
        }
    }
    return sad_hsum128_epi32_ssse3(acc);
}
