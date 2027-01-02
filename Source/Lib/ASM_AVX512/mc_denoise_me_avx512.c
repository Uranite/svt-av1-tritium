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

#include "definitions.h"

#if EN_AVX512_SUPPORT

#include <immintrin.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "mc_denoise.h"
#include "mc_denoise_simd.h"
#include "common_dsp_rtcd.h"

uint64_t svt_mcd_simd_sad_u8u8_avx512(const uint8_t* a, int32_t sa, const uint8_t* b, int32_t sb, uint32_t w,
                                      uint32_t h, uint64_t bound) {
    if (w < 64u) {
        return svt_mcd_simd_sad_u8u8_avx2(a, sa, b, sb, w, h, bound);
    }
    __m512i  vacc = _mm512_setzero_si512();
    uint64_t tail = 0;
    for (uint32_t y = 0; y < h; ++y) {
        uint32_t x = 0;
        for (; x + 64u <= w; x += 64u) {
            const __m512i va = _mm512_loadu_si512((const void*)(a + x));
            const __m512i vb = _mm512_loadu_si512((const void*)(b + x));
            vacc             = _mm512_add_epi64(vacc, _mm512_sad_epu8(va, vb));
        }
        if (x < w) {
            const uint32_t   rem = w - x;
            const __mmask64  mk  = (rem >= 64u) ? ~(uint64_t)0 : ((1ull << rem) - 1ull);
            const __m512i    va  = _mm512_maskz_loadu_epi8(mk, a + x);
            const __m512i    vb  = _mm512_maskz_loadu_epi8(mk, b + x);
            vacc                 = _mm512_add_epi64(vacc, _mm512_sad_epu8(va, vb));
        }
        if (bound && y + 1u < h) {
            const uint64_t so_far = tail + (uint64_t)_mm512_reduce_add_epi64(vacc);
            if (so_far >= bound) {
                return so_far;
            }
        }
        a += sa;
        b += sb;
    }
    return tail + (uint64_t)_mm512_reduce_add_epi64(vacc);
}

uint64_t svt_mcd_simd_sad_u16u16_avx512(const uint16_t* a, int32_t sa, const uint16_t* b, int32_t sb, uint32_t w,
                                        uint32_t h, uint64_t bound) {
    if (w < 32u || (uint64_t)w * h > 32768ull) {
        return svt_mcd_simd_sad_u16u16_avx2(a, sa, b, sb, w, h, bound);
    }
    const __m512i z    = _mm512_setzero_si512();
    __m512i       vacc = z;
    uint64_t      tail = 0;
    for (uint32_t y = 0; y < h; ++y) {
        uint32_t x = 0;
        for (; x + 32u <= w; x += 32u) {
            const __m512i va = _mm512_loadu_si512((const void*)(a + x));
            const __m512i vb = _mm512_loadu_si512((const void*)(b + x));
            const __m512i d  = _mm512_or_si512(_mm512_subs_epu16(va, vb), _mm512_subs_epu16(vb, va));
            vacc             = _mm512_add_epi32(vacc, _mm512_unpacklo_epi16(d, z));
            vacc             = _mm512_add_epi32(vacc, _mm512_unpackhi_epi16(d, z));
        }
        if (x < w) {
            const uint32_t  rem = w - x;
            const __mmask32 mk  = (rem >= 32u) ? ~(uint32_t)0 : ((1u << rem) - 1u);
            const __m512i   va  = _mm512_maskz_loadu_epi16(mk, a + x);
            const __m512i   vb  = _mm512_maskz_loadu_epi16(mk, b + x);
            const __m512i   d   = _mm512_or_si512(_mm512_subs_epu16(va, vb), _mm512_subs_epu16(vb, va));
            vacc                = _mm512_add_epi32(vacc, _mm512_unpacklo_epi16(d, z));
            vacc                = _mm512_add_epi32(vacc, _mm512_unpackhi_epi16(d, z));
        }
        if (bound && (y & 3u) == 3u && y + 1u < h) {
            const uint64_t so_far = tail + (uint64_t)(uint32_t)_mm512_reduce_add_epi32(vacc);
            if (so_far >= bound) {
                return so_far;
            }
        }
        a += sa;
        b += sb;
    }
    return tail + (uint64_t)(uint32_t)_mm512_reduce_add_epi32(vacc);
}

uint64_t svt_mcd_simd_sad_u8u16_avx512(const uint8_t* a, int32_t sa, const uint16_t* b, int32_t sb, uint32_t w,
                                       uint32_t h, uint64_t bound) {
    if (w < 32u || (uint64_t)w * h > 32768ull) {
        return svt_mcd_simd_sad_u8u16_avx2(a, sa, b, sb, w, h, bound);
    }
    const __m512i z    = _mm512_setzero_si512();
    __m512i       vacc = z;
    uint64_t      tail = 0;
    for (uint32_t y = 0; y < h; ++y) {
        uint32_t x = 0;
        for (; x + 32u <= w; x += 32u) {
            const __m512i va = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(const void*)(a + x)));
            const __m512i vb = _mm512_loadu_si512((const void*)(b + x));
            const __m512i d  = _mm512_or_si512(_mm512_subs_epu16(va, vb), _mm512_subs_epu16(vb, va));
            vacc             = _mm512_add_epi32(vacc, _mm512_unpacklo_epi16(d, z));
            vacc             = _mm512_add_epi32(vacc, _mm512_unpackhi_epi16(d, z));
        }
        if (x < w) {
            const uint32_t  rem = w - x;
            const __mmask32 mk  = (rem >= 32u) ? ~(uint32_t)0 : ((1u << rem) - 1u);
            const __m512i   va  = _mm512_cvtepu8_epi16(_mm256_maskz_loadu_epi8(mk, a + x));
            const __m512i   vb  = _mm512_maskz_loadu_epi16(mk, b + x);
            const __m512i   d   = _mm512_or_si512(_mm512_subs_epu16(va, vb), _mm512_subs_epu16(vb, va));
            vacc                = _mm512_add_epi32(vacc, _mm512_unpacklo_epi16(d, z));
            vacc                = _mm512_add_epi32(vacc, _mm512_unpackhi_epi16(d, z));
        }
        if (bound && (y & 3u) == 3u && y + 1u < h) {
            const uint64_t so_far = tail + (uint64_t)(uint32_t)_mm512_reduce_add_epi32(vacc);
            if (so_far >= bound) {
                return so_far;
            }
        }
        a += sa;
        b += sb;
    }
    return tail + (uint64_t)(uint32_t)_mm512_reduce_add_epi32(vacc);
}

uint64_t svt_mcd_simd_sad_u16u8_avx512(const uint16_t* a, int32_t sa, const uint8_t* b, int32_t sb, uint32_t w,
                                       uint32_t h, uint64_t bound) {
    return svt_mcd_simd_sad_u8u16_avx512(b, sb, a, sa, w, h, bound);
}

static inline __m512i satd_32x4_u8_arrange(const uint8_t* p) {
    const __m256i m  = _mm256_loadu_si256((const __m256i*)(const void*)p);
    const __m256i lo = _mm256_broadcastsi128_si256(_mm256_castsi256_si128(m));
    const __m256i hi = _mm256_broadcastsi128_si256(_mm256_extracti128_si256(m, 1));
    return _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
}

static inline __m512i satd_32x4_u8_z(const uint8_t* s, int32_t sp, const uint8_t* r, int32_t rp) {
    const __m256i hmul256 = _mm256_setr_epi8(
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1);
    const __m512i hmul  = _mm512_broadcast_i64x4(hmul256);
    const __m256i sw256 = _mm256_setr_epi8(
        2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13, 2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13);
    const __m512i sw     = _mm512_broadcast_i64x4(sw256);
    const __m256i ev256  = _mm256_setr_epi16(1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0);
    const __m512i evmask = _mm512_broadcast_i64x4(ev256);

    const __m512i R0 = _mm512_sub_epi16(_mm512_maddubs_epi16(satd_32x4_u8_arrange(s + 0 * (ptrdiff_t)sp), hmul),
                                        _mm512_maddubs_epi16(satd_32x4_u8_arrange(r + 0 * (ptrdiff_t)rp), hmul));
    const __m512i R1 = _mm512_sub_epi16(_mm512_maddubs_epi16(satd_32x4_u8_arrange(s + 1 * (ptrdiff_t)sp), hmul),
                                        _mm512_maddubs_epi16(satd_32x4_u8_arrange(r + 1 * (ptrdiff_t)rp), hmul));
    const __m512i R2 = _mm512_sub_epi16(_mm512_maddubs_epi16(satd_32x4_u8_arrange(s + 2 * (ptrdiff_t)sp), hmul),
                                        _mm512_maddubs_epi16(satd_32x4_u8_arrange(r + 2 * (ptrdiff_t)rp), hmul));
    const __m512i R3 = _mm512_sub_epi16(_mm512_maddubs_epi16(satd_32x4_u8_arrange(s + 3 * (ptrdiff_t)sp), hmul),
                                        _mm512_maddubs_epi16(satd_32x4_u8_arrange(r + 3 * (ptrdiff_t)rp), hmul));

    const __m512i t0 = _mm512_add_epi16(R0, R1), t1 = _mm512_sub_epi16(R0, R1);
    const __m512i t2 = _mm512_add_epi16(R2, R3), t3 = _mm512_sub_epi16(R2, R3);
    const __m512i V0 = _mm512_add_epi16(t0, t2), V1 = _mm512_add_epi16(t1, t3);
    const __m512i V2 = _mm512_sub_epi16(t0, t2), V3 = _mm512_sub_epi16(t1, t3);

    const __m512i a0 = _mm512_abs_epi16(V0), p0 = _mm512_max_epi16(a0, _mm512_shuffle_epi8(a0, sw));
    const __m512i a1 = _mm512_abs_epi16(V1), p1 = _mm512_max_epi16(a1, _mm512_shuffle_epi8(a1, sw));
    const __m512i a2 = _mm512_abs_epi16(V2), p2 = _mm512_max_epi16(a2, _mm512_shuffle_epi8(a2, sw));
    const __m512i a3 = _mm512_abs_epi16(V3), p3 = _mm512_max_epi16(a3, _mm512_shuffle_epi8(a3, sw));

    const __m512i m = _mm512_add_epi16(_mm512_add_epi16(p0, p1), _mm512_add_epi16(p2, p3));
    return _mm512_madd_epi16(m, evmask);
}

uint64_t svt_mcd_simd_satd_u8u8_avx512(const uint8_t* a, int32_t sa, const uint8_t* b, int32_t sb, uint32_t w,
                                       uint32_t h, uint64_t bound) {
    if (w < 32u) {
        return svt_mcd_simd_satd_u8u8_avx2(a, sa, b, sb, w, h, bound);
    }
    __m512i  acc  = _mm512_setzero_si512();
    uint64_t tail = 0;
    for (uint32_t y = 0; y + 4u <= h; y += 4u) {
        uint32_t x = 0;
        for (; x + 32u <= w; x += 32u) {
            acc = _mm512_add_epi32(acc, satd_32x4_u8_z(a + (ptrdiff_t)y * sa + x, sa, b + (ptrdiff_t)y * sb + x, sb));
        }
        if (x < w) {
            tail += svt_mcd_simd_satd_u8u8_avx2(
                a + (ptrdiff_t)y * sa + x, sa, b + (ptrdiff_t)y * sb + x, sb, w - x, 4u, 0);
        }
        if (bound && y + 4u < h) {
            const uint64_t so_far = tail + (uint64_t)(uint32_t)_mm512_reduce_add_epi32(acc);
            if (so_far >= bound) {
                return so_far;
            }
        }
    }
    return tail + (uint64_t)(uint32_t)_mm512_reduce_add_epi32(acc);
}

static inline __m512i satd_16x4_u16_z(const uint16_t* s, int32_t sp, const uint16_t* r, int32_t rp) {
    const __m512i d0 = _mm512_sub_epi32(
        _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(const void*)(s + 0 * (ptrdiff_t)sp))),
        _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(const void*)(r + 0 * (ptrdiff_t)rp))));
    const __m512i d1 = _mm512_sub_epi32(
        _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(const void*)(s + 1 * (ptrdiff_t)sp))),
        _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(const void*)(r + 1 * (ptrdiff_t)rp))));
    const __m512i d2 = _mm512_sub_epi32(
        _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(const void*)(s + 2 * (ptrdiff_t)sp))),
        _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(const void*)(r + 2 * (ptrdiff_t)rp))));
    const __m512i d3 = _mm512_sub_epi32(
        _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(const void*)(s + 3 * (ptrdiff_t)sp))),
        _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(const void*)(r + 3 * (ptrdiff_t)rp))));
    const __m512i t0 = _mm512_add_epi32(d0, d1), t1 = _mm512_sub_epi32(d0, d1);
    const __m512i t2 = _mm512_add_epi32(d2, d3), t3 = _mm512_sub_epi32(d2, d3);
    const __m512i h0 = _mm512_add_epi32(t0, t2), h1 = _mm512_add_epi32(t1, t3);
    const __m512i h2 = _mm512_sub_epi32(t0, t2), h3 = _mm512_sub_epi32(t1, t3);
    const __m512i p0 = _mm512_unpacklo_epi32(h0, h1), p1 = _mm512_unpacklo_epi32(h2, h3);
    const __m512i p2 = _mm512_unpackhi_epi32(h0, h1), p3 = _mm512_unpackhi_epi32(h2, h3);
    const __m512i T0 = _mm512_unpacklo_epi64(p0, p1), T1 = _mm512_unpackhi_epi64(p0, p1);
    const __m512i T2 = _mm512_unpacklo_epi64(p2, p3), T3 = _mm512_unpackhi_epi64(p2, p3);
    const __m512i u0 = _mm512_add_epi32(T0, T1), u1 = _mm512_sub_epi32(T0, T1);
    const __m512i u2 = _mm512_add_epi32(T2, T3), u3 = _mm512_sub_epi32(T2, T3);
    const __m512i m0 = _mm512_max_epi32(_mm512_abs_epi32(u0), _mm512_abs_epi32(u2));
    const __m512i m1 = _mm512_max_epi32(_mm512_abs_epi32(u1), _mm512_abs_epi32(u3));
    return _mm512_add_epi32(m0, m1);
}

uint64_t svt_mcd_simd_satd_u16u16_avx512(const uint16_t* a, int32_t sa, const uint16_t* b, int32_t sb, uint32_t w,
                                         uint32_t h, uint64_t bound) {
    if (w < 16u) {
        return svt_mcd_simd_satd_u16u16_avx2(a, sa, b, sb, w, h, bound);
    }
    const __m512i z    = _mm512_setzero_si512();
    __m512i       acc  = z;
    uint64_t      tail = 0;
    for (uint32_t y = 0; y + 4u <= h; y += 4u) {
        uint32_t x = 0;
        for (; x + 16u <= w; x += 16u) {
            const __m512i v = satd_16x4_u16_z(a + (ptrdiff_t)y * sa + x, sa, b + (ptrdiff_t)y * sb + x, sb);
            acc = _mm512_add_epi64(acc, _mm512_add_epi64(_mm512_unpacklo_epi32(v, z), _mm512_unpackhi_epi32(v, z)));
        }
        if (x < w) {
            tail += svt_mcd_simd_satd_u16u16_avx2(
                a + (ptrdiff_t)y * sa + x, sa, b + (ptrdiff_t)y * sb + x, sb, w - x, 4u, 0);
        }
        if (bound && y + 4u < h) {
            const uint64_t so_far = tail + (uint64_t)_mm512_reduce_add_epi64(acc);
            if (so_far >= bound) {
                return so_far;
            }
        }
    }
    return tail + (uint64_t)_mm512_reduce_add_epi64(acc);
}

static inline __m512i satd_32x4_u10_z(const uint16_t* s, int32_t sp, const uint16_t* r, int32_t rp) {
    const __m512i d0 = _mm512_sub_epi16(_mm512_loadu_si512((const void*)(s + 0 * (ptrdiff_t)sp)),
                                        _mm512_loadu_si512((const void*)(r + 0 * (ptrdiff_t)rp)));
    const __m512i d1 = _mm512_sub_epi16(_mm512_loadu_si512((const void*)(s + 1 * (ptrdiff_t)sp)),
                                        _mm512_loadu_si512((const void*)(r + 1 * (ptrdiff_t)rp)));
    const __m512i d2 = _mm512_sub_epi16(_mm512_loadu_si512((const void*)(s + 2 * (ptrdiff_t)sp)),
                                        _mm512_loadu_si512((const void*)(r + 2 * (ptrdiff_t)rp)));
    const __m512i d3 = _mm512_sub_epi16(_mm512_loadu_si512((const void*)(s + 3 * (ptrdiff_t)sp)),
                                        _mm512_loadu_si512((const void*)(r + 3 * (ptrdiff_t)rp)));
    const __m512i t0 = _mm512_add_epi16(d0, d1), t1 = _mm512_sub_epi16(d0, d1);
    const __m512i t2 = _mm512_add_epi16(d2, d3), t3 = _mm512_sub_epi16(d2, d3);
    const __m512i h0 = _mm512_add_epi16(t0, t2), h1 = _mm512_add_epi16(t1, t3);
    const __m512i h2 = _mm512_sub_epi16(t0, t2), h3 = _mm512_sub_epi16(t1, t3);
    const __m512i p0 = _mm512_unpacklo_epi16(h0, h1), p1 = _mm512_unpackhi_epi16(h0, h1);
    const __m512i p2 = _mm512_unpacklo_epi16(h2, h3), p3 = _mm512_unpackhi_epi16(h2, h3);
    const __m512i q0 = _mm512_unpacklo_epi32(p0, p2), q1 = _mm512_unpackhi_epi32(p0, p2);
    const __m512i q2 = _mm512_unpacklo_epi32(p1, p3), q3 = _mm512_unpackhi_epi32(p1, p3);
    const __m512i T0 = _mm512_unpacklo_epi64(q0, q2), T1 = _mm512_unpackhi_epi64(q0, q2);
    const __m512i T2 = _mm512_unpacklo_epi64(q1, q3), T3 = _mm512_unpackhi_epi64(q1, q3);
    const __m512i u0 = _mm512_add_epi16(T0, T1), u1 = _mm512_sub_epi16(T0, T1);
    const __m512i u2 = _mm512_add_epi16(T2, T3), u3 = _mm512_sub_epi16(T2, T3);
    const __m512i m0 = _mm512_max_epi16(_mm512_abs_epi16(u0), _mm512_abs_epi16(u2));
    const __m512i m1 = _mm512_max_epi16(_mm512_abs_epi16(u1), _mm512_abs_epi16(u3));
    return _mm512_madd_epi16(_mm512_add_epi16(m0, m1), _mm512_set1_epi16(1));
}

uint64_t svt_mcd_simd_satd_u10u10_avx512(const uint16_t* a, int32_t sa, const uint16_t* b, int32_t sb, uint32_t w,
                                         uint32_t h, uint64_t bound) {
    if (w < 32u || (uint64_t)w * h > 65536ull) {
        return svt_mcd_simd_satd_u10u10_avx2(a, sa, b, sb, w, h, bound);
    }
    __m512i  acc  = _mm512_setzero_si512();
    uint64_t tail = 0;
    for (uint32_t y = 0; y + 4u <= h; y += 4u) {
        const uint16_t* ay = a + (ptrdiff_t)y * sa;
        const uint16_t* by = b + (ptrdiff_t)y * sb;
        uint32_t        x  = 0;
        for (; x + 32u <= w; x += 32u) {
            acc = _mm512_add_epi32(acc, satd_32x4_u10_z(ay + x, sa, by + x, sb));
        }
        if (x + 4u <= w) {
            tail += svt_mcd_simd_satd_u10u10_avx2(ay + x, sa, by + x, sb, w - x, 4u, 0);
        }
        if (bound && y + 4u < h) {
            const uint64_t so_far = tail + (uint64_t)(uint32_t)_mm512_reduce_add_epi32(acc);
            if (so_far >= bound) {
                return so_far;
            }
        }
    }
    return tail + (uint64_t)(uint32_t)_mm512_reduce_add_epi32(acc);
}

#endif /* EN_AVX512_SUPPORT */
