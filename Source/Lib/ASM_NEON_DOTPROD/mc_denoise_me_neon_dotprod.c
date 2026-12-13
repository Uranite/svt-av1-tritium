/*
 * Copyright (c) 2006, A.G.Balakhnin aka Fizick (MVTools)
 * Copyright (c) 2024-2026, Fredrik Mellbin (MVUtensils)
 * Copyright (c) 2026, Uranite
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */
// bit-identical to scalar C in mc_denoise_me.c

#include <arm_neon.h>
#include <stddef.h>
#include <stdint.h>

#include "mc_denoise.h"
#include "mc_denoise_simd.h"
#include "common_dsp_rtcd.h"

#if HAVE_NEON_DOTPROD
uint64_t svt_mcd_simd_sad_u8u8_neon_dotprod(const uint8_t* a, int32_t sa, const uint8_t* b, int32_t sb, uint32_t w,
                                            uint32_t h, uint64_t bound) {
    const uint8x16_t ones  = vdupq_n_u8(1);
    uint64x2_t       acc64 = vdupq_n_u64(0);
    uint64_t         tail  = 0;

    for (uint32_t y = 0; y < h; ++y) {
        uint32x4_t acc32 = vdupq_n_u32(0);
        uint32_t   x     = 0;
        for (; x + 16u <= w; x += 16u) {
            const uint8x16_t diff = vabdq_u8(vld1q_u8(a + x), vld1q_u8(b + x));
            acc32                 = vdotq_u32(acc32, diff, ones);
        }
        if (x + 8u <= w) {
            const uint8x8_t diff = vabd_u8(vld1_u8(a + x), vld1_u8(b + x));
            tail += (uint64_t)vaddlv_u16(vpaddl_u8(diff));
            x += 8u;
        }
        for (; x < w; ++x) {
            const int d = (int)a[x] - (int)b[x];
            tail += (uint64_t)(d < 0 ? -d : d);
        }
        acc64 = vpadalq_u32(acc64, acc32);
        if (bound) {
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
#endif // HAVE_NEON_DOTPROD
