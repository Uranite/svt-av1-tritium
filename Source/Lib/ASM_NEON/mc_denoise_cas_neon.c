/*
 * MIT License
 *
 * Copyright (c) 2020, Holy Wu (VapourSynth-CAS)
 * Copyright (c) 2026, Uranite
 *
 * SPDX-License-Identifier: MIT
 */
// NEON CAS; compiled with -ffp-contract=off (no FMA) to bit-match scalar C reference
#include <arm_neon.h>
#include <stdint.h>
#include <string.h>

#include "mc_denoise_cas.h"
#include "common_dsp_rtcd.h"

static inline float32x4_t cas_sharpen_neon(int32x4_t a, int32x4_t b, int32x4_t c, int32x4_t d, int32x4_t e, int32x4_t f,
                                           int32x4_t g, int32x4_t h, int32x4_t i, float32x4_t vsharp,
                                           int32x4_t vlimit) {
    const float32x4_t vzero = vdupq_n_f32(0.0f);
    const float32x4_t vone  = vdupq_n_f32(1.0f);
    const float32x4_t vfour = vdupq_n_f32(4.0f);

    int32x4_t mn  = vminq_s32(vminq_s32(vminq_s32(d, e), vminq_s32(f, b)), h);
    int32x4_t mn2 = vminq_s32(vminq_s32(vminq_s32(mn, a), vminq_s32(c, g)), i);
    mn            = vaddq_s32(mn, mn2);

    int32x4_t mx  = vmaxq_s32(vmaxq_s32(vmaxq_s32(d, e), vmaxq_s32(f, b)), h);
    int32x4_t mx2 = vmaxq_s32(vmaxq_s32(vmaxq_s32(mx, a), vmaxq_s32(c, g)), i);
    mx            = vaddq_s32(mx, mx2);

    int32x4_t   dist = vminq_s32(mn, vsubq_s32(vlimit, mx));
    float32x4_t fmx  = vcvtq_f32_s32(mx);
    float32x4_t amp  = vdivq_f32(vcvtq_f32_s32(dist), fmx);
    // vmaxnmq/vminnmq map NaN (when mx==0) to 0.0f
    amp = vmaxnmq_f32(amp, vzero);
    amp = vminnmq_f32(amp, vone);
    amp = vsqrtq_f32(amp);

    float32x4_t w    = vmulq_f32(amp, vsharp);
    float32x4_t sum4 = vcvtq_f32_s32(vaddq_s32(vaddq_s32(b, d), vaddq_s32(f, h)));
    float32x4_t num  = vaddq_f32(vmulq_f32(sum4, w), vcvtq_f32_s32(e));
    float32x4_t den  = vaddq_f32(vmulq_f32(vfour, w), vone);
    return vdivq_f32(num, den);
}

static inline int32x4_t cas_u8_to_s32(uint8x8_t v8) {
    return vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(vmovl_u8(v8))));
}

void svt_mcd_simd_cas_row_u8_neon(const uint8_t* above, const uint8_t* cur, const uint8_t* below, uint8_t* dst,
                                  uint32_t width, float sharp_weight, int32_t limit, int32_t peak) {
    const float32x4_t vsharp = vdupq_n_f32(sharp_weight);
    const float32x4_t vhalf  = vdupq_n_f32(0.5f);
    const int32x4_t   vlimit = vdupq_n_s32(limit);
    const int32x4_t   vzeroi = vdupq_n_s32(0);
    const int32x4_t   vpeak  = vdupq_n_s32(peak);

    uint32_t x = 1;
    for (; x + 8 < width; x += 8) {
        const uint8x8_t ar0 = vld1_u8(above + x - 1);
        const uint8x8_t ar1 = vld1_u8(above + x + 1);
        const uint8x8_t cr0 = vld1_u8(cur + x - 1);
        const uint8x8_t cr1 = vld1_u8(cur + x + 1);
        const uint8x8_t br0 = vld1_u8(below + x - 1);
        const uint8x8_t br1 = vld1_u8(below + x + 1);

        const float32x4_t r0 = cas_sharpen_neon(cas_u8_to_s32(ar0),
                                                cas_u8_to_s32(vext_u8(ar0, ar0, 1)),
                                                cas_u8_to_s32(ar1),
                                                cas_u8_to_s32(cr0),
                                                cas_u8_to_s32(vext_u8(cr0, cr0, 1)),
                                                cas_u8_to_s32(cr1),
                                                cas_u8_to_s32(br0),
                                                cas_u8_to_s32(vext_u8(br0, br0, 1)),
                                                cas_u8_to_s32(br1),
                                                vsharp,
                                                vlimit);
        const float32x4_t r1 = cas_sharpen_neon(cas_u8_to_s32(vext_u8(ar1, ar1, 2)),
                                                cas_u8_to_s32(vext_u8(ar1, ar1, 3)),
                                                cas_u8_to_s32(vext_u8(ar1, ar1, 4)),
                                                cas_u8_to_s32(vext_u8(cr1, cr1, 2)),
                                                cas_u8_to_s32(vext_u8(cr1, cr1, 3)),
                                                cas_u8_to_s32(vext_u8(cr1, cr1, 4)),
                                                cas_u8_to_s32(vext_u8(br1, br1, 2)),
                                                cas_u8_to_s32(vext_u8(br1, br1, 3)),
                                                cas_u8_to_s32(vext_u8(br1, br1, 4)),
                                                vsharp,
                                                vlimit);

        int32x4_t iv0 = vminq_s32(vmaxq_s32(vcvtq_s32_f32(vaddq_f32(r0, vhalf)), vzeroi), vpeak);
        int32x4_t iv1 = vminq_s32(vmaxq_s32(vcvtq_s32_f32(vaddq_f32(r1, vhalf)), vzeroi), vpeak);
        vst1_u8(dst + x, vqmovn_u16(vcombine_u16(vqmovun_s32(iv0), vqmovun_s32(iv1))));
    }
    for (; x + 6 < width; x += 4) {
        const uint8x8_t ar = vld1_u8(above + x - 1);
        const uint8x8_t cr = vld1_u8(cur + x - 1);
        const uint8x8_t br = vld1_u8(below + x - 1);

        const float32x4_t res = cas_sharpen_neon(cas_u8_to_s32(ar), cas_u8_to_s32(vext_u8(ar, ar, 1)),
                                                 cas_u8_to_s32(vext_u8(ar, ar, 2)), cas_u8_to_s32(cr),
                                                 cas_u8_to_s32(vext_u8(cr, cr, 1)), cas_u8_to_s32(vext_u8(cr, cr, 2)),
                                                 cas_u8_to_s32(br), cas_u8_to_s32(vext_u8(br, br, 1)),
                                                 cas_u8_to_s32(vext_u8(br, br, 2)), vsharp, vlimit);
        int32x4_t         iv  = vminq_s32(vmaxq_s32(vcvtq_s32_f32(vaddq_f32(res, vhalf)), vzeroi), vpeak);
        const uint16x4_t  p16 = vqmovun_s32(iv);
        const uint8x8_t   p8  = vqmovn_u16(vcombine_u16(p16, p16));
        const uint32_t    out4 = vget_lane_u32(vreinterpret_u32_u8(p8), 0);
        memcpy(dst + x, &out4, sizeof(out4));
    }
    if (x + 1 < width) {
        svt_mcd_simd_cas_row_u8_c(
            above + x - 1, cur + x - 1, below + x - 1, dst + x - 1, width - x + 1, sharp_weight, limit, peak);
    }
}

void svt_mcd_simd_cas_row_u16_neon(const uint16_t* above, const uint16_t* cur, const uint16_t* below, uint16_t* dst,
                                   uint32_t width, float sharp_weight, int32_t limit, int32_t peak) {
    const float32x4_t vsharp = vdupq_n_f32(sharp_weight);
    const float32x4_t vhalf  = vdupq_n_f32(0.5f);
    const int32x4_t   vlimit = vdupq_n_s32(limit);
    const int32x4_t   vzeroi = vdupq_n_s32(0);
    const int32x4_t   vpeak  = vdupq_n_s32(peak);

    uint32_t x = 1;
    for (; x + 4 < width; x += 4) {
        const int32x4_t a = vreinterpretq_s32_u32(vmovl_u16(vld1_u16(above + x - 1)));
        const int32x4_t b = vreinterpretq_s32_u32(vmovl_u16(vld1_u16(above + x)));
        const int32x4_t c = vreinterpretq_s32_u32(vmovl_u16(vld1_u16(above + x + 1)));
        const int32x4_t d = vreinterpretq_s32_u32(vmovl_u16(vld1_u16(cur + x - 1)));
        const int32x4_t e = vreinterpretq_s32_u32(vmovl_u16(vld1_u16(cur + x)));
        const int32x4_t f = vreinterpretq_s32_u32(vmovl_u16(vld1_u16(cur + x + 1)));
        const int32x4_t g = vreinterpretq_s32_u32(vmovl_u16(vld1_u16(below + x - 1)));
        const int32x4_t h = vreinterpretq_s32_u32(vmovl_u16(vld1_u16(below + x)));
        const int32x4_t i = vreinterpretq_s32_u32(vmovl_u16(vld1_u16(below + x + 1)));

        const float32x4_t res = cas_sharpen_neon(a, b, c, d, e, f, g, h, i, vsharp, vlimit);
        int32x4_t         iv  = vcvtq_s32_f32(vaddq_f32(res, vhalf));
        iv                    = vminq_s32(vmaxq_s32(iv, vzeroi), vpeak);

        vst1_u16(dst + x, vqmovun_s32(iv));
    }
    if (x + 1 < width) {
        svt_mcd_simd_cas_row_u16_c(
            above + x - 1, cur + x - 1, below + x - 1, dst + x - 1, width - x + 1, sharp_weight, limit, peak);
    }
}
