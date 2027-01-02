/*
 * Copyright (c) 2006, A.G.Balakhnin aka Fizick (MVTools)
 * Copyright (c) 2024-2026, Fredrik Mellbin (MVUtensils)
 * Copyright (c) 2026, Uranite
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */
// bit-identical to scalar C in mc_denoise_me.c, incl MVUtensils/x264 >>1 SATD normalization

#include <arm_neon.h>
#include <stddef.h>
#include <stdint.h>

#include "mc_denoise.h"
#include "mc_denoise_simd.h"
#include "common_dsp_rtcd.h"

uint64_t svt_mcd_simd_sad_u8u8_neon(const uint8_t* a, int32_t sa, const uint8_t* b, int32_t sb, uint32_t w, uint32_t h,
                                    uint64_t bound) {
    uint64x2_t acc64 = vdupq_n_u64(0);
    uint64_t   tail  = 0;

    for (uint32_t y = 0; y < h; ++y) {
        uint32x4_t acc32 = vdupq_n_u32(0);
        uint32_t   x     = 0;
        while (x + 16u <= w) {
            uint16x8_t acc16 = vdupq_n_u16(0);
            for (int k = 0; k < 16 && x + 16u <= w; ++k, x += 16u) {
                const uint8x16_t va = vld1q_u8(a + x);
                const uint8x16_t vb = vld1q_u8(b + x);
                acc16               = vpadalq_u8(acc16, vabdq_u8(va, vb));
            }
            acc32 = vpadalq_u16(acc32, acc16);
        }
        if (x + 8u <= w) {
            const uint8x8_t va = vld1_u8(a + x);
            const uint8x8_t vb = vld1_u8(b + x);
            tail += (uint64_t)vaddlv_u16(vpaddl_u8(vabd_u8(va, vb)));
            x += 8u;
        }
        for (; x < w; ++x) {
            const int d = (int)a[x] - (int)b[x];
            tail += (uint64_t)(d < 0 ? -d : d);
        }
        acc64 = vpadalq_u32(acc64, acc32);
        if (bound && y + 1u < h) {
            const uint64_t so_far = tail + vaddvq_u64(acc64);
            if (so_far >= bound) {
                return so_far;
            }
        }
        a += sa;
        b += sb;
    }
    return tail + vaddvq_u64(acc64);
}

uint64_t svt_mcd_simd_sad_u16u16_neon(const uint16_t* a, int32_t sa, const uint16_t* b, int32_t sb, uint32_t w,
                                      uint32_t h, uint64_t bound) {
    uint64x2_t acc64 = vdupq_n_u64(0);
    uint64_t   tail  = 0;

    if (w == 4u) {
        uint32_t y = 0;
        for (; y + 4u <= h; y += 4u) {
            const uint16x4_t a0      = vld1_u16(a + 0 * (ptrdiff_t)sa);
            const uint16x4_t b0      = vld1_u16(b + 0 * (ptrdiff_t)sb);
            const uint16x4_t a1      = vld1_u16(a + 1 * (ptrdiff_t)sa);
            const uint16x4_t b1      = vld1_u16(b + 1 * (ptrdiff_t)sb);
            const uint16x4_t a2      = vld1_u16(a + 2 * (ptrdiff_t)sa);
            const uint16x4_t b2      = vld1_u16(b + 2 * (ptrdiff_t)sb);
            const uint16x4_t a3      = vld1_u16(a + 3 * (ptrdiff_t)sa);
            const uint16x4_t b3      = vld1_u16(b + 3 * (ptrdiff_t)sb);
            uint32x4_t       row_acc = vabdl_u16(a0, b0);
            row_acc                  = vabal_u16(row_acc, a1, b1);
            row_acc                  = vabal_u16(row_acc, a2, b2);
            row_acc                  = vabal_u16(row_acc, a3, b3);
            acc64                    = vpadalq_u32(acc64, row_acc);
            a += 4 * (ptrdiff_t)sa;
            b += 4 * (ptrdiff_t)sb;
            if (bound && y + 4u < h) {
                const uint64_t so_far = vaddvq_u64(acc64);
                if (so_far >= bound) {
                    return so_far;
                }
            }
        }
        for (; y < h; ++y) {
            const uint32x4_t row_acc = vabdl_u16(vld1_u16(a), vld1_u16(b));
            acc64                    = vpadalq_u32(acc64, row_acc);
            if (bound && y + 1u < h) {
                const uint64_t so_far = vaddvq_u64(acc64);
                if (so_far >= bound) {
                    return so_far;
                }
            }
            a += sa;
            b += sb;
        }
        return vaddvq_u64(acc64);
    }

    if (w == 8u) {
        uint32_t y = 0;
        for (; y + 2u <= h; y += 2u) {
            const uint16x8_t d0    = vabdq_u16(vld1q_u16(a), vld1q_u16(b));
            const uint16x8_t d1    = vabdq_u16(vld1q_u16(a + sa), vld1q_u16(b + sb));
            uint32x4_t       acc32 = vpaddlq_u16(d0);
            acc32                  = vpadalq_u16(acc32, d1);
            acc64                  = vpadalq_u32(acc64, acc32);
            a += 2 * (ptrdiff_t)sa;
            b += 2 * (ptrdiff_t)sb;
            if (bound && y + 2u < h) {
                const uint64_t so_far = vaddvq_u64(acc64);
                if (so_far >= bound) {
                    return so_far;
                }
            }
        }
        if (y < h) {
            const uint32x4_t acc32 = vpaddlq_u16(vabdq_u16(vld1q_u16(a), vld1q_u16(b)));
            acc64                  = vpadalq_u32(acc64, acc32);
        }
        return vaddvq_u64(acc64);
    }

    for (uint32_t y = 0; y < h; ++y) {
        uint32x4_t acc32 = vdupq_n_u32(0);
        uint32_t   x     = 0;
        for (; x + 8u <= w; x += 8u) {
            const uint16x8_t va = vld1q_u16(a + x);
            const uint16x8_t vb = vld1q_u16(b + x);
            acc32               = vpadalq_u16(acc32, vabdq_u16(va, vb));
        }
        if (x + 4u <= w) {
            const uint16x4_t va = vld1_u16(a + x);
            const uint16x4_t vb = vld1_u16(b + x);
            tail += (uint64_t)vaddlv_u16(vabd_u16(va, vb));
            x += 4u;
        }
        for (; x < w; ++x) {
            const int d = (int)a[x] - (int)b[x];
            tail += (uint64_t)(d < 0 ? -d : d);
        }
        acc64 = vpadalq_u32(acc64, acc32);
        if (bound && y + 1u < h) {
            const uint64_t so_far = tail + vaddvq_u64(acc64);
            if (so_far >= bound) {
                return so_far;
            }
        }
        a += sa;
        b += sb;
    }
    return tail + vaddvq_u64(acc64);
}

uint64_t svt_mcd_simd_sad_u8u16_neon(const uint8_t* a, int32_t sa, const uint16_t* b, int32_t sb, uint32_t w,
                                     uint32_t h, uint64_t bound) {
    uint64x2_t acc64 = vdupq_n_u64(0);
    uint64_t   tail  = 0;

    for (uint32_t y = 0; y < h; ++y) {
        uint32x4_t acc32 = vdupq_n_u32(0);
        uint32_t   x     = 0;
        for (; x + 8u <= w; x += 8u) {
            const uint16x8_t va = vmovl_u8(vld1_u8(a + x));
            const uint16x8_t vb = vld1q_u16(b + x);
            acc32               = vpadalq_u16(acc32, vabdq_u16(va, vb));
        }
        for (; x < w; ++x) {
            const int d = (int)a[x] - (int)b[x];
            tail += (uint64_t)(d < 0 ? -d : d);
        }
        acc64 = vpadalq_u32(acc64, acc32);
        if (bound && y + 1u < h) {
            const uint64_t so_far = tail + vaddvq_u64(acc64);
            if (so_far >= bound) {
                return so_far;
            }
        }
        a += sa;
        b += sb;
    }
    return tail + vaddvq_u64(acc64);
}

uint64_t svt_mcd_simd_sad_u16u8_neon(const uint16_t* a, int32_t sa, const uint8_t* b, int32_t sb, uint32_t w,
                                     uint32_t h, uint64_t bound) {
    return svt_mcd_simd_sad_u8u16_neon(b, sb, a, sa, w, h, bound);
}

static inline uint32_t satd_4x4_u8_neon(const uint8_t* s, int32_t sp, const uint8_t* r, int32_t rp) {
    const int16x4_t d0 = vreinterpret_s16_u16(vget_low_u16(vsubl_u8(
        vcreate_u8((uint64_t)(uint32_t)s[0] | ((uint64_t)s[1] << 8) | ((uint64_t)s[2] << 16) | ((uint64_t)s[3] << 24)),
        vcreate_u8((uint64_t)(uint32_t)r[0] | ((uint64_t)r[1] << 8) | ((uint64_t)r[2] << 16) |
                   ((uint64_t)r[3] << 24)))));
    const uint8_t * s1 = s + (ptrdiff_t)sp, *r1 = r + (ptrdiff_t)rp;
    const int16x4_t d1 = vreinterpret_s16_u16(
        vget_low_u16(vsubl_u8(vcreate_u8((uint64_t)(uint32_t)s1[0] | ((uint64_t)s1[1] << 8) | ((uint64_t)s1[2] << 16) |
                                         ((uint64_t)s1[3] << 24)),
                              vcreate_u8((uint64_t)(uint32_t)r1[0] | ((uint64_t)r1[1] << 8) | ((uint64_t)r1[2] << 16) |
                                         ((uint64_t)r1[3] << 24)))));
    const uint8_t * s2 = s + 2 * (ptrdiff_t)sp, *r2 = r + 2 * (ptrdiff_t)rp;
    const int16x4_t d2 = vreinterpret_s16_u16(
        vget_low_u16(vsubl_u8(vcreate_u8((uint64_t)(uint32_t)s2[0] | ((uint64_t)s2[1] << 8) | ((uint64_t)s2[2] << 16) |
                                         ((uint64_t)s2[3] << 24)),
                              vcreate_u8((uint64_t)(uint32_t)r2[0] | ((uint64_t)r2[1] << 8) | ((uint64_t)r2[2] << 16) |
                                         ((uint64_t)r2[3] << 24)))));
    const uint8_t * s3 = s + 3 * (ptrdiff_t)sp, *r3 = r + 3 * (ptrdiff_t)rp;
    const int16x4_t d3 = vreinterpret_s16_u16(
        vget_low_u16(vsubl_u8(vcreate_u8((uint64_t)(uint32_t)s3[0] | ((uint64_t)s3[1] << 8) | ((uint64_t)s3[2] << 16) |
                                         ((uint64_t)s3[3] << 24)),
                              vcreate_u8((uint64_t)(uint32_t)r3[0] | ((uint64_t)r3[1] << 8) | ((uint64_t)r3[2] << 16) |
                                         ((uint64_t)r3[3] << 24)))));

    const int16x4_t t0 = vadd_s16(d0, d1), t1 = vsub_s16(d0, d1);
    const int16x4_t t2 = vadd_s16(d2, d3), t3 = vsub_s16(d2, d3);
    const int16x4_t h0 = vadd_s16(t0, t2), h1 = vadd_s16(t1, t3);
    const int16x4_t h2 = vsub_s16(t0, t2), h3 = vsub_s16(t1, t3);

    const int16x4_t p0 = vtrn1_s16(h0, h1), p1 = vtrn2_s16(h0, h1);
    const int16x4_t p2 = vtrn1_s16(h2, h3), p3 = vtrn2_s16(h2, h3);
    const int16x4_t T0 = vreinterpret_s16_s32(vtrn1_s32(vreinterpret_s32_s16(p0), vreinterpret_s32_s16(p2)));
    const int16x4_t T1 = vreinterpret_s16_s32(vtrn1_s32(vreinterpret_s32_s16(p1), vreinterpret_s32_s16(p3)));
    const int16x4_t T2 = vreinterpret_s16_s32(vtrn2_s32(vreinterpret_s32_s16(p0), vreinterpret_s32_s16(p2)));
    const int16x4_t T3 = vreinterpret_s16_s32(vtrn2_s32(vreinterpret_s32_s16(p1), vreinterpret_s32_s16(p3)));

    const int16x4_t  u0 = vadd_s16(T0, T1), u1 = vsub_s16(T0, T1);
    const int16x4_t  u2 = vadd_s16(T2, T3), u3 = vsub_s16(T2, T3);
    const int16x4_t  c0 = vadd_s16(u0, u2), c1 = vadd_s16(u1, u3);
    const int16x4_t  c2 = vsub_s16(u0, u2), c3 = vsub_s16(u1, u3);
    const uint16x4_t s01 = vadd_u16(vreinterpret_u16_s16(vabs_s16(c0)), vreinterpret_u16_s16(vabs_s16(c1)));
    const uint16x4_t s23 = vadd_u16(vreinterpret_u16_s16(vabs_s16(c2)), vreinterpret_u16_s16(vabs_s16(c3)));
    return (uint32_t)vaddlv_u16(vadd_u16(s01, s23)) >> 1;
}

static inline uint32_t satd_8x4_u8_neon(const uint8_t* s, int32_t sp, const uint8_t* r, int32_t rp) {
    const int16x8_t d0 = vreinterpretq_s16_u16(
        vsubl_u8(vld1_u8(s + 0 * (ptrdiff_t)sp), vld1_u8(r + 0 * (ptrdiff_t)rp)));
    const int16x8_t d1 = vreinterpretq_s16_u16(
        vsubl_u8(vld1_u8(s + 1 * (ptrdiff_t)sp), vld1_u8(r + 1 * (ptrdiff_t)rp)));
    const int16x8_t d2 = vreinterpretq_s16_u16(
        vsubl_u8(vld1_u8(s + 2 * (ptrdiff_t)sp), vld1_u8(r + 2 * (ptrdiff_t)rp)));
    const int16x8_t d3 = vreinterpretq_s16_u16(
        vsubl_u8(vld1_u8(s + 3 * (ptrdiff_t)sp), vld1_u8(r + 3 * (ptrdiff_t)rp)));

    const int16x8_t t0 = vaddq_s16(d0, d1), t1 = vsubq_s16(d0, d1);
    const int16x8_t t2 = vaddq_s16(d2, d3), t3 = vsubq_s16(d2, d3);
    const int16x8_t h0 = vaddq_s16(t0, t2), h1 = vaddq_s16(t1, t3);
    const int16x8_t h2 = vsubq_s16(t0, t2), h3 = vsubq_s16(t1, t3);

    const int16x8_t p0 = vtrn1q_s16(h0, h1), p1 = vtrn2q_s16(h0, h1);
    const int16x8_t p2 = vtrn1q_s16(h2, h3), p3 = vtrn2q_s16(h2, h3);
    const int16x8_t T0 = vreinterpretq_s16_s32(vtrn1q_s32(vreinterpretq_s32_s16(p0), vreinterpretq_s32_s16(p2)));
    const int16x8_t T1 = vreinterpretq_s16_s32(vtrn1q_s32(vreinterpretq_s32_s16(p1), vreinterpretq_s32_s16(p3)));
    const int16x8_t T2 = vreinterpretq_s16_s32(vtrn2q_s32(vreinterpretq_s32_s16(p0), vreinterpretq_s32_s16(p2)));
    const int16x8_t T3 = vreinterpretq_s16_s32(vtrn2q_s32(vreinterpretq_s32_s16(p1), vreinterpretq_s32_s16(p3)));

    const int16x8_t  u0 = vaddq_s16(T0, T1), u1 = vsubq_s16(T0, T1);
    const int16x8_t  u2 = vaddq_s16(T2, T3), u3 = vsubq_s16(T2, T3);
    const int16x8_t  c0 = vaddq_s16(u0, u2), c1 = vaddq_s16(u1, u3);
    const int16x8_t  c2 = vsubq_s16(u0, u2), c3 = vsubq_s16(u1, u3);
    const uint16x8_t s01 = vaddq_u16(vreinterpretq_u16_s16(vabsq_s16(c0)), vreinterpretq_u16_s16(vabsq_s16(c1)));
    const uint16x8_t s23 = vaddq_u16(vreinterpretq_u16_s16(vabsq_s16(c2)), vreinterpretq_u16_s16(vabsq_s16(c3)));
    return (uint32_t)vaddlvq_u16(vaddq_u16(s01, s23)) >> 1;
}

uint64_t svt_mcd_simd_satd_u8u8_neon(const uint8_t* a, int32_t sa, const uint8_t* b, int32_t sb, uint32_t w, uint32_t h,
                                     uint64_t bound) {
    uint64_t total = 0;
    for (uint32_t y = 0; y + 4u <= h; y += 4u) {
        uint32_t x = 0;
        for (; x + 8u <= w; x += 8u) {
            total += satd_8x4_u8_neon(a + (ptrdiff_t)y * sa + x, sa, b + (ptrdiff_t)y * sb + x, sb);
        }
        if (x + 4u <= w) {
            total += satd_4x4_u8_neon(a + (ptrdiff_t)y * sa + x, sa, b + (ptrdiff_t)y * sb + x, sb);
        }
        if (bound && y + 4u < h && total >= bound) {
            return total;
        }
    }
    return total;
}

static inline uint64_t satd_4x4_u16_neon(const uint16_t* s, int32_t sp, const uint16_t* r, int32_t rp) {
    const int32x4_t d0 = vreinterpretq_s32_u32(
        vsubl_u16(vld1_u16(s + 0 * (ptrdiff_t)sp), vld1_u16(r + 0 * (ptrdiff_t)rp)));
    const int32x4_t d1 = vreinterpretq_s32_u32(
        vsubl_u16(vld1_u16(s + 1 * (ptrdiff_t)sp), vld1_u16(r + 1 * (ptrdiff_t)rp)));
    const int32x4_t d2 = vreinterpretq_s32_u32(
        vsubl_u16(vld1_u16(s + 2 * (ptrdiff_t)sp), vld1_u16(r + 2 * (ptrdiff_t)rp)));
    const int32x4_t d3 = vreinterpretq_s32_u32(
        vsubl_u16(vld1_u16(s + 3 * (ptrdiff_t)sp), vld1_u16(r + 3 * (ptrdiff_t)rp)));

    const int32x4_t t0 = vaddq_s32(d0, d1), t1 = vsubq_s32(d0, d1);
    const int32x4_t t2 = vaddq_s32(d2, d3), t3 = vsubq_s32(d2, d3);
    const int32x4_t h0 = vaddq_s32(t0, t2), h1 = vaddq_s32(t1, t3);
    const int32x4_t h2 = vsubq_s32(t0, t2), h3 = vsubq_s32(t1, t3);

    const int32x4_t p0 = vtrn1q_s32(h0, h1), p1 = vtrn2q_s32(h0, h1);
    const int32x4_t p2 = vtrn1q_s32(h2, h3), p3 = vtrn2q_s32(h2, h3);
    const int32x4_t T0 = vreinterpretq_s32_s64(vtrn1q_s64(vreinterpretq_s64_s32(p0), vreinterpretq_s64_s32(p2)));
    const int32x4_t T1 = vreinterpretq_s32_s64(vtrn1q_s64(vreinterpretq_s64_s32(p1), vreinterpretq_s64_s32(p3)));
    const int32x4_t T2 = vreinterpretq_s32_s64(vtrn2q_s64(vreinterpretq_s64_s32(p0), vreinterpretq_s64_s32(p2)));
    const int32x4_t T3 = vreinterpretq_s32_s64(vtrn2q_s64(vreinterpretq_s64_s32(p1), vreinterpretq_s64_s32(p3)));

    const int32x4_t  u0 = vaddq_s32(T0, T1), u1 = vsubq_s32(T0, T1);
    const int32x4_t  u2 = vaddq_s32(T2, T3), u3 = vsubq_s32(T2, T3);
    const int32x4_t  c0 = vaddq_s32(u0, u2), c1 = vaddq_s32(u1, u3);
    const int32x4_t  c2 = vsubq_s32(u0, u2), c3 = vsubq_s32(u1, u3);
    const uint32x4_t s01 = vaddq_u32(vreinterpretq_u32_s32(vabsq_s32(c0)), vreinterpretq_u32_s32(vabsq_s32(c1)));
    const uint32x4_t s23 = vaddq_u32(vreinterpretq_u32_s32(vabsq_s32(c2)), vreinterpretq_u32_s32(vabsq_s32(c3)));
    return (vaddlvq_u32(s01) + vaddlvq_u32(s23)) >> 1;
}

uint64_t svt_mcd_simd_satd_u16u16_neon(const uint16_t* a, int32_t sa, const uint16_t* b, int32_t sb, uint32_t w,
                                       uint32_t h, uint64_t bound) {
    uint64_t total = 0;
    for (uint32_t y = 0; y + 4u <= h; y += 4u) {
        for (uint32_t x = 0; x + 4u <= w; x += 4u) {
            total += satd_4x4_u16_neon(a + (ptrdiff_t)y * sa + x, sa, b + (ptrdiff_t)y * sb + x, sb);
        }
        if (bound && y + 4u < h && total >= bound) {
            return total;
        }
    }
    return total;
}

static inline uint64_t satd_8x4_u10_neon(const uint16_t* s, int32_t sp, const uint16_t* r, int32_t rp) {
    const int16x8_t d0 = vreinterpretq_s16_u16(
        vsubq_u16(vld1q_u16(s + 0 * (ptrdiff_t)sp), vld1q_u16(r + 0 * (ptrdiff_t)rp)));
    const int16x8_t d1 = vreinterpretq_s16_u16(
        vsubq_u16(vld1q_u16(s + 1 * (ptrdiff_t)sp), vld1q_u16(r + 1 * (ptrdiff_t)rp)));
    const int16x8_t d2 = vreinterpretq_s16_u16(
        vsubq_u16(vld1q_u16(s + 2 * (ptrdiff_t)sp), vld1q_u16(r + 2 * (ptrdiff_t)rp)));
    const int16x8_t d3 = vreinterpretq_s16_u16(
        vsubq_u16(vld1q_u16(s + 3 * (ptrdiff_t)sp), vld1q_u16(r + 3 * (ptrdiff_t)rp)));

    const int16x8_t t0 = vaddq_s16(d0, d1), t1 = vsubq_s16(d0, d1);
    const int16x8_t t2 = vaddq_s16(d2, d3), t3 = vsubq_s16(d2, d3);
    const int16x8_t h0 = vaddq_s16(t0, t2), h1 = vaddq_s16(t1, t3);
    const int16x8_t h2 = vsubq_s16(t0, t2), h3 = vsubq_s16(t1, t3);

    const int16x8_t p0 = vtrn1q_s16(h0, h1), p1 = vtrn2q_s16(h0, h1);
    const int16x8_t p2 = vtrn1q_s16(h2, h3), p3 = vtrn2q_s16(h2, h3);
    const int16x8_t T0 = vreinterpretq_s16_s32(vtrn1q_s32(vreinterpretq_s32_s16(p0), vreinterpretq_s32_s16(p2)));
    const int16x8_t T1 = vreinterpretq_s16_s32(vtrn1q_s32(vreinterpretq_s32_s16(p1), vreinterpretq_s32_s16(p3)));
    const int16x8_t T2 = vreinterpretq_s16_s32(vtrn2q_s32(vreinterpretq_s32_s16(p0), vreinterpretq_s32_s16(p2)));
    const int16x8_t T3 = vreinterpretq_s16_s32(vtrn2q_s32(vreinterpretq_s32_s16(p1), vreinterpretq_s32_s16(p3)));

    const int16x8_t  u0 = vaddq_s16(T0, T1), u1 = vsubq_s16(T0, T1);
    const int16x8_t  u2 = vaddq_s16(T2, T3), u3 = vsubq_s16(T2, T3);
    const int16x8_t  c0 = vaddq_s16(u0, u2), c1 = vaddq_s16(u1, u3);
    const int16x8_t  c2 = vsubq_s16(u0, u2), c3 = vsubq_s16(u1, u3);
    const uint16x8_t s01 = vaddq_u16(vreinterpretq_u16_s16(vabsq_s16(c0)), vreinterpretq_u16_s16(vabsq_s16(c1)));
    const uint16x8_t s23 = vaddq_u16(vreinterpretq_u16_s16(vabsq_s16(c2)), vreinterpretq_u16_s16(vabsq_s16(c3)));
    return (uint64_t)(vaddlvq_u16(s01) + vaddlvq_u16(s23)) >> 1;
}

uint64_t svt_mcd_simd_satd_u10u10_neon(const uint16_t* a, int32_t sa, const uint16_t* b, int32_t sb, uint32_t w,
                                       uint32_t h, uint64_t bound) {
    uint64_t total = 0;
    for (uint32_t y = 0; y + 4u <= h; y += 4u) {
        const uint16_t* row_a = a + (ptrdiff_t)y * sa;
        const uint16_t* row_b = b + (ptrdiff_t)y * sb;
        uint32_t        x     = 0;
        for (; x + 8u <= w; x += 8u) {
            total += satd_8x4_u10_neon(row_a + x, sa, row_b + x, sb);
        }
        if (x + 4u <= w) {
            total += satd_4x4_u16_neon(row_a + x, sa, row_b + x, sb);
        }
        if (bound && y + 4u < h && total >= bound) {
            return total;
        }
    }
    return total;
}
