/*
 * Copyright (c) 2022-2025, AmusementClub (vs-dfttest2)
 * Copyright (c) 2026, Uranite
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */
// Native R2C streaming DFTTest SVE kernel (up to 16 lanes); compiled with -ffp-contract=off (no FMA)
#include <arm_sve.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "mc_denoise.h"
#include "mc_denoise_simd.h"
#include "mc_denoise_dfttest_ctx.h"
#include "common_dsp_rtcd.h"

#if HAVE_SVE
#define MCD_SVE_DFT_EPS (1e-15f)
#define MCD_SVE_DFT_MAX_LANES 16u

static inline uint32_t mcd_sve_dft_lanes(void) {
    const uint32_t vl = (uint32_t)svcntw();
    return vl < MCD_SVE_DFT_MAX_LANES ? vl : MCD_SVE_DFT_MAX_LANES;
}

// Separate add/sub/mul (no FMA) matching MCD_DEFINE_FFT16_KERNELS in mc_denoise_dfttest_ctx.h
static inline void mcd_sve_rdft16(const float* in, uint32_t in_stride, float* re, uint32_t re_stride, float* im,
                                  uint32_t im_stride, svbool_t pg) {
    const svfloat32_t c1 = svdup_n_f32(MCD_DFT_C1);
    const svfloat32_t s1 = svdup_n_f32(MCD_DFT_S1);
    const svfloat32_t c4 = svdup_n_f32(MCD_DFT_C4);
    const svfloat32_t z  = svdup_n_f32(0.0f);

    const svfloat32_t x0  = svld1_f32(pg, in + 0u * in_stride);
    const svfloat32_t x1  = svld1_f32(pg, in + 1u * in_stride);
    const svfloat32_t x2  = svld1_f32(pg, in + 2u * in_stride);
    const svfloat32_t x3  = svld1_f32(pg, in + 3u * in_stride);
    const svfloat32_t x4  = svld1_f32(pg, in + 4u * in_stride);
    const svfloat32_t x5  = svld1_f32(pg, in + 5u * in_stride);
    const svfloat32_t x6  = svld1_f32(pg, in + 6u * in_stride);
    const svfloat32_t x7  = svld1_f32(pg, in + 7u * in_stride);
    const svfloat32_t x8  = svld1_f32(pg, in + 8u * in_stride);
    const svfloat32_t x9  = svld1_f32(pg, in + 9u * in_stride);
    const svfloat32_t x10 = svld1_f32(pg, in + 10u * in_stride);
    const svfloat32_t x11 = svld1_f32(pg, in + 11u * in_stride);
    const svfloat32_t x12 = svld1_f32(pg, in + 12u * in_stride);
    const svfloat32_t x13 = svld1_f32(pg, in + 13u * in_stride);
    const svfloat32_t x14 = svld1_f32(pg, in + 14u * in_stride);
    const svfloat32_t x15 = svld1_f32(pg, in + 15u * in_stride);

    svfloat32_t t0, t1, t2, t3;
    t0                    = svadd_f32_x(pg, x0, x8);
    t1                    = svsub_f32_x(pg, x0, x8);
    t2                    = svadd_f32_x(pg, x4, x12);
    t3                    = svsub_f32_x(pg, x4, x12);
    const svfloat32_t e00 = svadd_f32_x(pg, t0, t2), e02 = svsub_f32_x(pg, t0, t2);
    const svfloat32_t e01r = t1, e01i = svsub_f32_x(pg, z, t3);

    t0                    = svadd_f32_x(pg, x2, x10);
    t1                    = svsub_f32_x(pg, x2, x10);
    t2                    = svadd_f32_x(pg, x6, x14);
    t3                    = svsub_f32_x(pg, x6, x14);
    const svfloat32_t e20 = svadd_f32_x(pg, t0, t2), e22 = svsub_f32_x(pg, t0, t2);
    const svfloat32_t e21r = t1, e21i = svsub_f32_x(pg, z, t3);

    t0                    = svadd_f32_x(pg, x1, x9);
    t1                    = svsub_f32_x(pg, x1, x9);
    t2                    = svadd_f32_x(pg, x5, x13);
    t3                    = svsub_f32_x(pg, x5, x13);
    const svfloat32_t o10 = svadd_f32_x(pg, t0, t2), o12 = svsub_f32_x(pg, t0, t2);
    const svfloat32_t o11r = t1, o11i = svsub_f32_x(pg, z, t3);

    t0                    = svadd_f32_x(pg, x3, x11);
    t1                    = svsub_f32_x(pg, x3, x11);
    t2                    = svadd_f32_x(pg, x7, x15);
    t3                    = svsub_f32_x(pg, x7, x15);
    const svfloat32_t o30 = svadd_f32_x(pg, t0, t2), o32 = svsub_f32_x(pg, t0, t2);
    const svfloat32_t o31r = t1, o31i = svsub_f32_x(pg, z, t3);

    const svfloat32_t h0  = svadd_f32_x(pg, e00, e20), h4 = svsub_f32_x(pg, e00, e20);
    const svfloat32_t h2r = e02, h2i = svsub_f32_x(pg, z, e22);
    const svfloat32_t er  = svmul_f32_x(pg, svadd_f32_x(pg, e21r, e21i), c4);
    const svfloat32_t ei  = svmul_f32_x(pg, svsub_f32_x(pg, e21i, e21r), c4);
    const svfloat32_t h1r = svadd_f32_x(pg, e01r, er), h1i = svadd_f32_x(pg, e01i, ei);
    const svfloat32_t h3r = svsub_f32_x(pg, e01r, er), h3i = svsub_f32_x(pg, ei, e01i);

    const svfloat32_t g0  = svadd_f32_x(pg, o10, o30), g4 = svsub_f32_x(pg, o10, o30);
    const svfloat32_t g2r = o12, g2i = svsub_f32_x(pg, z, o32);
    const svfloat32_t or_ = svmul_f32_x(pg, svadd_f32_x(pg, o31r, o31i), c4);
    const svfloat32_t oi  = svmul_f32_x(pg, svsub_f32_x(pg, o31i, o31r), c4);
    const svfloat32_t g1r = svadd_f32_x(pg, o11r, or_), g1i = svadd_f32_x(pg, o11i, oi);
    const svfloat32_t g3r = svsub_f32_x(pg, o11r, or_), g3i = svsub_f32_x(pg, oi, o11i);

    svst1_f32(pg, re + 0u * re_stride, svadd_f32_x(pg, h0, g0));
    svst1_f32(pg, im + 0u * im_stride, z);
    svst1_f32(pg, re + 8u * re_stride, svsub_f32_x(pg, h0, g0));
    svst1_f32(pg, im + 8u * im_stride, z);
    svst1_f32(pg, re + 4u * re_stride, h4);
    svst1_f32(pg, im + 4u * im_stride, svsub_f32_x(pg, z, g4));

    const svfloat32_t w1r = svadd_f32_x(pg, svmul_f32_x(pg, g1r, c1), svmul_f32_x(pg, g1i, s1));
    const svfloat32_t w1i = svsub_f32_x(pg, svmul_f32_x(pg, g1i, c1), svmul_f32_x(pg, g1r, s1));
    svst1_f32(pg, re + 1u * re_stride, svadd_f32_x(pg, h1r, w1r));
    svst1_f32(pg, im + 1u * im_stride, svadd_f32_x(pg, h1i, w1i));
    svst1_f32(pg, re + 7u * re_stride, svsub_f32_x(pg, h1r, w1r));
    svst1_f32(pg, im + 7u * im_stride, svsub_f32_x(pg, w1i, h1i));

    const svfloat32_t w2r = svmul_f32_x(pg, svadd_f32_x(pg, g2r, g2i), c4);
    const svfloat32_t w2i = svmul_f32_x(pg, svsub_f32_x(pg, g2i, g2r), c4);
    svst1_f32(pg, re + 2u * re_stride, svadd_f32_x(pg, h2r, w2r));
    svst1_f32(pg, im + 2u * im_stride, svadd_f32_x(pg, h2i, w2i));
    svst1_f32(pg, re + 6u * re_stride, svsub_f32_x(pg, h2r, w2r));
    svst1_f32(pg, im + 6u * im_stride, svsub_f32_x(pg, w2i, h2i));

    const svfloat32_t w3r = svadd_f32_x(pg, svmul_f32_x(pg, g3r, s1), svmul_f32_x(pg, g3i, c1));
    const svfloat32_t w3i = svsub_f32_x(pg, svmul_f32_x(pg, g3i, s1), svmul_f32_x(pg, g3r, c1));
    svst1_f32(pg, re + 3u * re_stride, svadd_f32_x(pg, h3r, w3r));
    svst1_f32(pg, im + 3u * im_stride, svadd_f32_x(pg, h3i, w3i));
    svst1_f32(pg, re + 5u * re_stride, svsub_f32_x(pg, h3r, w3r));
    svst1_f32(pg, im + 5u * im_stride, svsub_f32_x(pg, w3i, h3i));
}

#define MCD_SVE_IRDFT8(pg, h0, h1r, h1i, h2r, h2i, h3r, h3i, h4, c4, z, out_ptr, stride, off)            \
    do {                                                                                                 \
        const svfloat32_t _e0   = svadd_f32_x((pg), (h0), (h4));                                         \
        const svfloat32_t _e2   = svadd_f32_x((pg), (h2r), (h2r));                                       \
        const svfloat32_t _e1r  = svadd_f32_x((pg), (h1r), (h3r));                                       \
        const svfloat32_t _e1i  = svsub_f32_x((pg), (h1i), (h3i));                                       \
        const svfloat32_t _e1r2 = svadd_f32_x((pg), _e1r, _e1r);                                         \
        const svfloat32_t _e1i2 = svadd_f32_x((pg), _e1i, _e1i);                                         \
        const svfloat32_t _s0   = svadd_f32_x((pg), _e0, _e2);                                           \
        const svfloat32_t _s1   = svsub_f32_x((pg), _e0, _e2);                                           \
        svst1_f32((pg), (out_ptr) + ((off) + 0u) * (stride), svadd_f32_x((pg), _s0, _e1r2));             \
        svst1_f32((pg), (out_ptr) + ((off) + 8u) * (stride), svsub_f32_x((pg), _s0, _e1r2));             \
        svst1_f32((pg), (out_ptr) + ((off) + 4u) * (stride), svsub_f32_x((pg), _s1, _e1i2));             \
        svst1_f32((pg), (out_ptr) + ((off) + 12u) * (stride), svadd_f32_x((pg), _s1, _e1i2));            \
        const svfloat32_t _d0   = svsub_f32_x((pg), (h0), (h4));                                         \
        const svfloat32_t _d2   = svsub_f32_x((pg), (z), svadd_f32_x((pg), (h2i), (h2i)));               \
        const svfloat32_t _p1r  = svsub_f32_x((pg), (h1r), (h3r));                                       \
        const svfloat32_t _p1i  = svadd_f32_x((pg), (h1i), (h3i));                                       \
        const svfloat32_t _t1r  = svmul_f32_x((pg), svsub_f32_x((pg), _p1r, _p1i), (c4));                \
        const svfloat32_t _t1i  = svmul_f32_x((pg), svadd_f32_x((pg), _p1r, _p1i), (c4));                \
        const svfloat32_t _t1r2 = svadd_f32_x((pg), _t1r, _t1r);                                         \
        const svfloat32_t _t1i2 = svadd_f32_x((pg), _t1i, _t1i);                                         \
        const svfloat32_t _u0   = svadd_f32_x((pg), _d0, _d2);                                           \
        const svfloat32_t _u1   = svsub_f32_x((pg), _d0, _d2);                                           \
        svst1_f32((pg), (out_ptr) + ((off) + 2u) * (stride), svadd_f32_x((pg), _u0, _t1r2));             \
        svst1_f32((pg), (out_ptr) + ((off) + 10u) * (stride), svsub_f32_x((pg), _u0, _t1r2));            \
        svst1_f32((pg), (out_ptr) + ((off) + 6u) * (stride), svsub_f32_x((pg), _u1, _t1i2));             \
        svst1_f32((pg), (out_ptr) + ((off) + 14u) * (stride), svadd_f32_x((pg), _u1, _t1i2));            \
    } while (0)

static inline void mcd_sve_irdft16(const float* re, uint32_t re_stride, const float* im, uint32_t im_stride,
                                   float* out, uint32_t out_stride, svbool_t pg) {
    const svfloat32_t c1 = svdup_n_f32(MCD_DFT_C1);
    const svfloat32_t s1 = svdup_n_f32(MCD_DFT_S1);
    const svfloat32_t c4 = svdup_n_f32(MCD_DFT_C4);
    const svfloat32_t z  = svdup_n_f32(0.0f);

    const svfloat32_t r0 = svld1_f32(pg, re + 0u * re_stride);
    const svfloat32_t r1 = svld1_f32(pg, re + 1u * re_stride);
    const svfloat32_t r2 = svld1_f32(pg, re + 2u * re_stride);
    const svfloat32_t r3 = svld1_f32(pg, re + 3u * re_stride);
    const svfloat32_t r4 = svld1_f32(pg, re + 4u * re_stride);
    const svfloat32_t r5 = svld1_f32(pg, re + 5u * re_stride);
    const svfloat32_t r6 = svld1_f32(pg, re + 6u * re_stride);
    const svfloat32_t r7 = svld1_f32(pg, re + 7u * re_stride);
    const svfloat32_t r8 = svld1_f32(pg, re + 8u * re_stride);
    const svfloat32_t i1 = svld1_f32(pg, im + 1u * im_stride);
    const svfloat32_t i2 = svld1_f32(pg, im + 2u * im_stride);
    const svfloat32_t i3 = svld1_f32(pg, im + 3u * im_stride);
    const svfloat32_t i4 = svld1_f32(pg, im + 4u * im_stride);
    const svfloat32_t i5 = svld1_f32(pg, im + 5u * im_stride);
    const svfloat32_t i6 = svld1_f32(pg, im + 6u * im_stride);
    const svfloat32_t i7 = svld1_f32(pg, im + 7u * im_stride);

    const svfloat32_t h0  = svadd_f32_x(pg, r0, r8);
    const svfloat32_t g0  = svsub_f32_x(pg, r0, r8);
    const svfloat32_t h4  = svadd_f32_x(pg, r4, r4);
    const svfloat32_t g4  = svsub_f32_x(pg, z, svadd_f32_x(pg, i4, i4));
    const svfloat32_t h1r = svadd_f32_x(pg, r1, r7), h1i = svsub_f32_x(pg, i1, i7);
    const svfloat32_t q1r = svsub_f32_x(pg, r1, r7), q1i = svadd_f32_x(pg, i1, i7);
    const svfloat32_t g1r = svsub_f32_x(pg, svmul_f32_x(pg, q1r, c1), svmul_f32_x(pg, q1i, s1));
    const svfloat32_t g1i = svadd_f32_x(pg, svmul_f32_x(pg, q1r, s1), svmul_f32_x(pg, q1i, c1));
    const svfloat32_t h2r = svadd_f32_x(pg, r2, r6), h2i = svsub_f32_x(pg, i2, i6);
    const svfloat32_t q2r = svsub_f32_x(pg, r2, r6), q2i = svadd_f32_x(pg, i2, i6);
    const svfloat32_t g2r = svmul_f32_x(pg, svsub_f32_x(pg, q2r, q2i), c4);
    const svfloat32_t g2i = svmul_f32_x(pg, svadd_f32_x(pg, q2r, q2i), c4);
    const svfloat32_t h3r = svadd_f32_x(pg, r3, r5), h3i = svsub_f32_x(pg, i3, i5);
    const svfloat32_t q3r = svsub_f32_x(pg, r3, r5), q3i = svadd_f32_x(pg, i3, i5);
    const svfloat32_t g3r = svsub_f32_x(pg, svmul_f32_x(pg, q3r, s1), svmul_f32_x(pg, q3i, c1));
    const svfloat32_t g3i = svadd_f32_x(pg, svmul_f32_x(pg, q3r, c1), svmul_f32_x(pg, q3i, s1));

    MCD_SVE_IRDFT8(pg, h0, h1r, h1i, h2r, h2i, h3r, h3i, h4, c4, z, out, out_stride, 0u);
    MCD_SVE_IRDFT8(pg, g0, g1r, g1i, g2r, g2i, g3r, g3i, g4, c4, z, out, out_stride, 1u);
}
#undef MCD_SVE_IRDFT8

#define MCD_SVE_DFT4_C(pg, ar, ai, br, bi, cr, ci, dr, di, inv, y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i) \
    do {                                                                                                \
        const svfloat32_t _t0r = svadd_f32_x((pg), (ar), (cr)), _t0i = svadd_f32_x((pg), (ai), (ci));   \
        const svfloat32_t _t1r = svsub_f32_x((pg), (ar), (cr)), _t1i = svsub_f32_x((pg), (ai), (ci));   \
        const svfloat32_t _t2r = svadd_f32_x((pg), (br), (dr)), _t2i = svadd_f32_x((pg), (bi), (di));   \
        const svfloat32_t _t3r = svsub_f32_x((pg), (br), (dr)), _t3i = svsub_f32_x((pg), (bi), (di));   \
        (y0r)                  = svadd_f32_x((pg), _t0r, _t2r);                                         \
        (y0i)                  = svadd_f32_x((pg), _t0i, _t2i);                                         \
        (y2r)                  = svsub_f32_x((pg), _t0r, _t2r);                                         \
        (y2i)                  = svsub_f32_x((pg), _t0i, _t2i);                                         \
        if (!(inv)) {                                                                                   \
            (y1r) = svadd_f32_x((pg), _t1r, _t3i);                                                      \
            (y1i) = svsub_f32_x((pg), _t1i, _t3r);                                                      \
            (y3r) = svsub_f32_x((pg), _t1r, _t3i);                                                      \
            (y3i) = svadd_f32_x((pg), _t1i, _t3r);                                                      \
        } else {                                                                                        \
            (y1r) = svsub_f32_x((pg), _t1r, _t3i);                                                      \
            (y1i) = svadd_f32_x((pg), _t1i, _t3r);                                                      \
            (y3r) = svadd_f32_x((pg), _t1r, _t3i);                                                      \
            (y3i) = svsub_f32_x((pg), _t1i, _t3r);                                                      \
        }                                                                                               \
    } while (0)

#define MCD_SVE_DFT8_MERGE(pg, a0r, a0i, a1r, a1i, a2r, a2i, a3r, a3i, b0r, b0i, b1r, b1i, b2r, b2i, b3r, b3i, inv, \
                           c4, z, hr_buf, hi_buf, stride)                                                           \
    do {                                                                                                            \
        svfloat32_t _tr, _ti;                                                                                       \
        svst1_f32((pg), (hr_buf) + 0u * (stride), svadd_f32_x((pg), (a0r), (b0r)));                                 \
        svst1_f32((pg), (hi_buf) + 0u * (stride), svadd_f32_x((pg), (a0i), (b0i)));                                 \
        svst1_f32((pg), (hr_buf) + 4u * (stride), svsub_f32_x((pg), (a0r), (b0r)));                                 \
        svst1_f32((pg), (hi_buf) + 4u * (stride), svsub_f32_x((pg), (a0i), (b0i)));                                 \
        _tr = (inv) ? svsub_f32_x((pg), (z), (b2i)) : (b2i);                                                        \
        _ti = (inv) ? (b2r) : svsub_f32_x((pg), (z), (b2r));                                                        \
        svst1_f32((pg), (hr_buf) + 2u * (stride), svadd_f32_x((pg), (a2r), _tr));                                   \
        svst1_f32((pg), (hi_buf) + 2u * (stride), svadd_f32_x((pg), (a2i), _ti));                                   \
        svst1_f32((pg), (hr_buf) + 6u * (stride), svsub_f32_x((pg), (a2r), _tr));                                   \
        svst1_f32((pg), (hi_buf) + 6u * (stride), svsub_f32_x((pg), (a2i), _ti));                                   \
        if (!(inv)) {                                                                                               \
            _tr = svmul_f32_x((pg), svadd_f32_x((pg), (b1r), (b1i)), (c4));                                         \
            _ti = svmul_f32_x((pg), svsub_f32_x((pg), (b1i), (b1r)), (c4));                                         \
            svst1_f32((pg), (hr_buf) + 1u * (stride), svadd_f32_x((pg), (a1r), _tr));                               \
            svst1_f32((pg), (hi_buf) + 1u * (stride), svadd_f32_x((pg), (a1i), _ti));                               \
            svst1_f32((pg), (hr_buf) + 5u * (stride), svsub_f32_x((pg), (a1r), _tr));                               \
            svst1_f32((pg), (hi_buf) + 5u * (stride), svsub_f32_x((pg), (a1i), _ti));                               \
            _tr = svmul_f32_x((pg), svsub_f32_x((pg), (b3i), (b3r)), (c4));                                         \
            _ti = svsub_f32_x((pg), (z), svmul_f32_x((pg), svadd_f32_x((pg), (b3r), (b3i)), (c4)));                 \
            svst1_f32((pg), (hr_buf) + 3u * (stride), svadd_f32_x((pg), (a3r), _tr));                               \
            svst1_f32((pg), (hi_buf) + 3u * (stride), svadd_f32_x((pg), (a3i), _ti));                               \
            svst1_f32((pg), (hr_buf) + 7u * (stride), svsub_f32_x((pg), (a3r), _tr));                               \
            svst1_f32((pg), (hi_buf) + 7u * (stride), svsub_f32_x((pg), (a3i), _ti));                               \
        } else {                                                                                                    \
            _tr = svmul_f32_x((pg), svsub_f32_x((pg), (b1r), (b1i)), (c4));                                         \
            _ti = svmul_f32_x((pg), svadd_f32_x((pg), (b1r), (b1i)), (c4));                                         \
            svst1_f32((pg), (hr_buf) + 1u * (stride), svadd_f32_x((pg), (a1r), _tr));                               \
            svst1_f32((pg), (hi_buf) + 1u * (stride), svadd_f32_x((pg), (a1i), _ti));                               \
            svst1_f32((pg), (hr_buf) + 5u * (stride), svsub_f32_x((pg), (a1r), _tr));                               \
            svst1_f32((pg), (hi_buf) + 5u * (stride), svsub_f32_x((pg), (a1i), _ti));                               \
            _tr = svsub_f32_x((pg), (z), svmul_f32_x((pg), svadd_f32_x((pg), (b3r), (b3i)), (c4)));                 \
            _ti = svmul_f32_x((pg), svsub_f32_x((pg), (b3r), (b3i)), (c4));                                         \
            svst1_f32((pg), (hr_buf) + 3u * (stride), svadd_f32_x((pg), (a3r), _tr));                               \
            svst1_f32((pg), (hi_buf) + 3u * (stride), svadd_f32_x((pg), (a3i), _ti));                               \
            svst1_f32((pg), (hr_buf) + 7u * (stride), svsub_f32_x((pg), (a3r), _tr));                               \
            svst1_f32((pg), (hi_buf) + 7u * (stride), svsub_f32_x((pg), (a3i), _ti));                               \
        }                                                                                                           \
    } while (0)

static inline void mcd_sve_dft16_c(float* re, float* im, uint32_t stride, int inv, svbool_t pg) {
    const svfloat32_t c1 = svdup_n_f32(MCD_DFT_C1);
    const svfloat32_t s1 = svdup_n_f32(MCD_DFT_S1);
    const svfloat32_t c4 = svdup_n_f32(MCD_DFT_C4);
    const svfloat32_t z  = svdup_n_f32(0.0f);

    svfloat32_t a0r, a0i, a1r, a1i, a2r, a2i, a3r, a3i;
    svfloat32_t b0r, b0i, b1r, b1i, b2r, b2i, b3r, b3i;
    svfloat32_t d0r, d0i, d1r, d1i, d2r, d2i, d3r, d3i;
    svfloat32_t f0r, f0i, f1r, f1i, f2r, f2i, f3r, f3i;

    MCD_SVE_DFT4_C(pg,
                   svld1_f32(pg, re + 0u * stride), svld1_f32(pg, im + 0u * stride),
                   svld1_f32(pg, re + 4u * stride), svld1_f32(pg, im + 4u * stride),
                   svld1_f32(pg, re + 8u * stride), svld1_f32(pg, im + 8u * stride),
                   svld1_f32(pg, re + 12u * stride), svld1_f32(pg, im + 12u * stride),
                   inv, a0r, a0i, a1r, a1i, a2r, a2i, a3r, a3i);
    MCD_SVE_DFT4_C(pg,
                   svld1_f32(pg, re + 2u * stride), svld1_f32(pg, im + 2u * stride),
                   svld1_f32(pg, re + 6u * stride), svld1_f32(pg, im + 6u * stride),
                   svld1_f32(pg, re + 10u * stride), svld1_f32(pg, im + 10u * stride),
                   svld1_f32(pg, re + 14u * stride), svld1_f32(pg, im + 14u * stride),
                   inv, b0r, b0i, b1r, b1i, b2r, b2i, b3r, b3i);
    MCD_SVE_DFT4_C(pg,
                   svld1_f32(pg, re + 1u * stride), svld1_f32(pg, im + 1u * stride),
                   svld1_f32(pg, re + 5u * stride), svld1_f32(pg, im + 5u * stride),
                   svld1_f32(pg, re + 9u * stride), svld1_f32(pg, im + 9u * stride),
                   svld1_f32(pg, re + 13u * stride), svld1_f32(pg, im + 13u * stride),
                   inv, d0r, d0i, d1r, d1i, d2r, d2i, d3r, d3i);
    MCD_SVE_DFT4_C(pg,
                   svld1_f32(pg, re + 3u * stride), svld1_f32(pg, im + 3u * stride),
                   svld1_f32(pg, re + 7u * stride), svld1_f32(pg, im + 7u * stride),
                   svld1_f32(pg, re + 11u * stride), svld1_f32(pg, im + 11u * stride),
                   svld1_f32(pg, re + 15u * stride), svld1_f32(pg, im + 15u * stride),
                   inv, f0r, f0i, f1r, f1i, f2r, f2i, f3r, f3i);

    float hr[8 * MCD_SVE_DFT_MAX_LANES], hi[8 * MCD_SVE_DFT_MAX_LANES];
    float gr[8 * MCD_SVE_DFT_MAX_LANES], gi[8 * MCD_SVE_DFT_MAX_LANES];
    MCD_SVE_DFT8_MERGE(pg, a0r, a0i, a1r, a1i, a2r, a2i, a3r, a3i,
                       b0r, b0i, b1r, b1i, b2r, b2i, b3r, b3i, inv, c4, z, hr, hi, MCD_SVE_DFT_MAX_LANES);
    MCD_SVE_DFT8_MERGE(pg, d0r, d0i, d1r, d1i, d2r, d2i, d3r, d3i,
                       f0r, f0i, f1r, f1i, f2r, f2i, f3r, f3i, inv, c4, z, gr, gi, MCD_SVE_DFT_MAX_LANES);

    svfloat32_t tr, ti;
    {
        const svfloat32_t h0r = svld1_f32(pg, hr + 0u * MCD_SVE_DFT_MAX_LANES);
        const svfloat32_t h0i = svld1_f32(pg, hi + 0u * MCD_SVE_DFT_MAX_LANES);
        const svfloat32_t g0r = svld1_f32(pg, gr + 0u * MCD_SVE_DFT_MAX_LANES);
        const svfloat32_t g0i = svld1_f32(pg, gi + 0u * MCD_SVE_DFT_MAX_LANES);
        svst1_f32(pg, re + 0u * stride, svadd_f32_x(pg, h0r, g0r));
        svst1_f32(pg, im + 0u * stride, svadd_f32_x(pg, h0i, g0i));
        svst1_f32(pg, re + 8u * stride, svsub_f32_x(pg, h0r, g0r));
        svst1_f32(pg, im + 8u * stride, svsub_f32_x(pg, h0i, g0i));
    }
    {
        const svfloat32_t h4r = svld1_f32(pg, hr + 4u * MCD_SVE_DFT_MAX_LANES);
        const svfloat32_t h4i = svld1_f32(pg, hi + 4u * MCD_SVE_DFT_MAX_LANES);
        const svfloat32_t g4r = svld1_f32(pg, gr + 4u * MCD_SVE_DFT_MAX_LANES);
        const svfloat32_t g4i = svld1_f32(pg, gi + 4u * MCD_SVE_DFT_MAX_LANES);
        tr = inv ? svsub_f32_x(pg, z, g4i) : g4i;
        ti = inv ? g4r : svsub_f32_x(pg, z, g4r);
        svst1_f32(pg, re + 4u * stride, svadd_f32_x(pg, h4r, tr));
        svst1_f32(pg, im + 4u * stride, svadd_f32_x(pg, h4i, ti));
        svst1_f32(pg, re + 12u * stride, svsub_f32_x(pg, h4r, tr));
        svst1_f32(pg, im + 12u * stride, svsub_f32_x(pg, h4i, ti));
    }

#define MCD_SVE_LOAD_HG(k, hkr, hki, gkr, gki)                            \
    const svfloat32_t hkr = svld1_f32(pg, hr + (k) * MCD_SVE_DFT_MAX_LANES); \
    const svfloat32_t hki = svld1_f32(pg, hi + (k) * MCD_SVE_DFT_MAX_LANES); \
    const svfloat32_t gkr = svld1_f32(pg, gr + (k) * MCD_SVE_DFT_MAX_LANES); \
    const svfloat32_t gki = svld1_f32(pg, gi + (k) * MCD_SVE_DFT_MAX_LANES)

    if (!inv) {
        { MCD_SVE_LOAD_HG(1u, hkr, hki, gkr, gki);
          tr = svadd_f32_x(pg, svmul_f32_x(pg, gkr, c1), svmul_f32_x(pg, gki, s1));
          ti = svsub_f32_x(pg, svmul_f32_x(pg, gki, c1), svmul_f32_x(pg, gkr, s1));
          svst1_f32(pg, re + 1u * stride, svadd_f32_x(pg, hkr, tr)); svst1_f32(pg, im + 1u * stride, svadd_f32_x(pg, hki, ti));
          svst1_f32(pg, re + 9u * stride, svsub_f32_x(pg, hkr, tr)); svst1_f32(pg, im + 9u * stride, svsub_f32_x(pg, hki, ti)); }
        { MCD_SVE_LOAD_HG(2u, hkr, hki, gkr, gki);
          tr = svmul_f32_x(pg, svadd_f32_x(pg, gkr, gki), c4);
          ti = svmul_f32_x(pg, svsub_f32_x(pg, gki, gkr), c4);
          svst1_f32(pg, re + 2u * stride, svadd_f32_x(pg, hkr, tr)); svst1_f32(pg, im + 2u * stride, svadd_f32_x(pg, hki, ti));
          svst1_f32(pg, re + 10u * stride, svsub_f32_x(pg, hkr, tr)); svst1_f32(pg, im + 10u * stride, svsub_f32_x(pg, hki, ti)); }
        { MCD_SVE_LOAD_HG(3u, hkr, hki, gkr, gki);
          tr = svadd_f32_x(pg, svmul_f32_x(pg, gkr, s1), svmul_f32_x(pg, gki, c1));
          ti = svsub_f32_x(pg, svmul_f32_x(pg, gki, s1), svmul_f32_x(pg, gkr, c1));
          svst1_f32(pg, re + 3u * stride, svadd_f32_x(pg, hkr, tr)); svst1_f32(pg, im + 3u * stride, svadd_f32_x(pg, hki, ti));
          svst1_f32(pg, re + 11u * stride, svsub_f32_x(pg, hkr, tr)); svst1_f32(pg, im + 11u * stride, svsub_f32_x(pg, hki, ti)); }
        { MCD_SVE_LOAD_HG(5u, hkr, hki, gkr, gki);
          tr = svsub_f32_x(pg, svmul_f32_x(pg, gki, c1), svmul_f32_x(pg, gkr, s1));
          ti = svsub_f32_x(pg, z, svadd_f32_x(pg, svmul_f32_x(pg, gkr, c1), svmul_f32_x(pg, gki, s1)));
          svst1_f32(pg, re + 5u * stride, svadd_f32_x(pg, hkr, tr)); svst1_f32(pg, im + 5u * stride, svadd_f32_x(pg, hki, ti));
          svst1_f32(pg, re + 13u * stride, svsub_f32_x(pg, hkr, tr)); svst1_f32(pg, im + 13u * stride, svsub_f32_x(pg, hki, ti)); }
        { MCD_SVE_LOAD_HG(6u, hkr, hki, gkr, gki);
          tr = svmul_f32_x(pg, svsub_f32_x(pg, gki, gkr), c4);
          ti = svsub_f32_x(pg, z, svmul_f32_x(pg, svadd_f32_x(pg, gkr, gki), c4));
          svst1_f32(pg, re + 6u * stride, svadd_f32_x(pg, hkr, tr)); svst1_f32(pg, im + 6u * stride, svadd_f32_x(pg, hki, ti));
          svst1_f32(pg, re + 14u * stride, svsub_f32_x(pg, hkr, tr)); svst1_f32(pg, im + 14u * stride, svsub_f32_x(pg, hki, ti)); }
        { MCD_SVE_LOAD_HG(7u, hkr, hki, gkr, gki);
          tr = svsub_f32_x(pg, svmul_f32_x(pg, gki, s1), svmul_f32_x(pg, gkr, c1));
          ti = svsub_f32_x(pg, z, svadd_f32_x(pg, svmul_f32_x(pg, gkr, s1), svmul_f32_x(pg, gki, c1)));
          svst1_f32(pg, re + 7u * stride, svadd_f32_x(pg, hkr, tr)); svst1_f32(pg, im + 7u * stride, svadd_f32_x(pg, hki, ti));
          svst1_f32(pg, re + 15u * stride, svsub_f32_x(pg, hkr, tr)); svst1_f32(pg, im + 15u * stride, svsub_f32_x(pg, hki, ti)); }
    } else {
        { MCD_SVE_LOAD_HG(1u, hkr, hki, gkr, gki);
          tr = svsub_f32_x(pg, svmul_f32_x(pg, gkr, c1), svmul_f32_x(pg, gki, s1));
          ti = svadd_f32_x(pg, svmul_f32_x(pg, gkr, s1), svmul_f32_x(pg, gki, c1));
          svst1_f32(pg, re + 1u * stride, svadd_f32_x(pg, hkr, tr)); svst1_f32(pg, im + 1u * stride, svadd_f32_x(pg, hki, ti));
          svst1_f32(pg, re + 9u * stride, svsub_f32_x(pg, hkr, tr)); svst1_f32(pg, im + 9u * stride, svsub_f32_x(pg, hki, ti)); }
        { MCD_SVE_LOAD_HG(2u, hkr, hki, gkr, gki);
          tr = svmul_f32_x(pg, svsub_f32_x(pg, gkr, gki), c4);
          ti = svmul_f32_x(pg, svadd_f32_x(pg, gkr, gki), c4);
          svst1_f32(pg, re + 2u * stride, svadd_f32_x(pg, hkr, tr)); svst1_f32(pg, im + 2u * stride, svadd_f32_x(pg, hki, ti));
          svst1_f32(pg, re + 10u * stride, svsub_f32_x(pg, hkr, tr)); svst1_f32(pg, im + 10u * stride, svsub_f32_x(pg, hki, ti)); }
        { MCD_SVE_LOAD_HG(3u, hkr, hki, gkr, gki);
          tr = svsub_f32_x(pg, svmul_f32_x(pg, gkr, s1), svmul_f32_x(pg, gki, c1));
          ti = svadd_f32_x(pg, svmul_f32_x(pg, gkr, c1), svmul_f32_x(pg, gki, s1));
          svst1_f32(pg, re + 3u * stride, svadd_f32_x(pg, hkr, tr)); svst1_f32(pg, im + 3u * stride, svadd_f32_x(pg, hki, ti));
          svst1_f32(pg, re + 11u * stride, svsub_f32_x(pg, hkr, tr)); svst1_f32(pg, im + 11u * stride, svsub_f32_x(pg, hki, ti)); }
        { MCD_SVE_LOAD_HG(5u, hkr, hki, gkr, gki);
          tr = svsub_f32_x(pg, z, svadd_f32_x(pg, svmul_f32_x(pg, gkr, s1), svmul_f32_x(pg, gki, c1)));
          ti = svsub_f32_x(pg, svmul_f32_x(pg, gkr, c1), svmul_f32_x(pg, gki, s1));
          svst1_f32(pg, re + 5u * stride, svadd_f32_x(pg, hkr, tr)); svst1_f32(pg, im + 5u * stride, svadd_f32_x(pg, hki, ti));
          svst1_f32(pg, re + 13u * stride, svsub_f32_x(pg, hkr, tr)); svst1_f32(pg, im + 13u * stride, svsub_f32_x(pg, hki, ti)); }
        { MCD_SVE_LOAD_HG(6u, hkr, hki, gkr, gki);
          tr = svsub_f32_x(pg, z, svmul_f32_x(pg, svadd_f32_x(pg, gkr, gki), c4));
          ti = svmul_f32_x(pg, svsub_f32_x(pg, gkr, gki), c4);
          svst1_f32(pg, re + 6u * stride, svadd_f32_x(pg, hkr, tr)); svst1_f32(pg, im + 6u * stride, svadd_f32_x(pg, hki, ti));
          svst1_f32(pg, re + 14u * stride, svsub_f32_x(pg, hkr, tr)); svst1_f32(pg, im + 14u * stride, svsub_f32_x(pg, hki, ti)); }
        { MCD_SVE_LOAD_HG(7u, hkr, hki, gkr, gki);
          tr = svsub_f32_x(pg, z, svadd_f32_x(pg, svmul_f32_x(pg, gkr, c1), svmul_f32_x(pg, gki, s1)));
          ti = svsub_f32_x(pg, svmul_f32_x(pg, gkr, s1), svmul_f32_x(pg, gki, c1));
          svst1_f32(pg, re + 7u * stride, svadd_f32_x(pg, hkr, tr)); svst1_f32(pg, im + 7u * stride, svadd_f32_x(pg, hki, ti));
          svst1_f32(pg, re + 15u * stride, svsub_f32_x(pg, hkr, tr)); svst1_f32(pg, im + 15u * stride, svsub_f32_x(pg, hki, ti)); }
    }
#undef MCD_SVE_LOAD_HG
}
#undef MCD_SVE_DFT4_C
#undef MCD_SVE_DFT8_MERGE

static inline void mcd_filter_r2c_sve(float* rp, float* imp, svfloat32_t gf, int32_t idx, bool zm, int32_t ft,
                                      const struct McdDftCtx* ctx, svbool_t pg, uint32_t active) {
    const svfloat32_t eps  = svdup_n_f32(MCD_SVE_DFT_EPS);
    const svfloat32_t zero = svdup_n_f32(0.0f);
    const svfloat32_t one  = svdup_n_f32(1.0f);
    const svfloat32_t vsig = svdup_n_f32(ctx->r2c_sigma[idx]);
    const svfloat32_t r0   = svld1_f32(pg, rp);
    const svfloat32_t i0   = svld1_f32(pg, imp);
    const svfloat32_t wr   = zm ? svmul_f32_x(pg, gf, svdup_n_f32(ctx->r2c_wfre[idx])) : zero;
    const svfloat32_t wi   = zm ? svmul_f32_x(pg, gf, svdup_n_f32(ctx->r2c_wfim[idx])) : zero;
    const svfloat32_t real = zm ? svsub_f32_x(pg, r0, wr) : r0;
    const svfloat32_t imag = zm ? svsub_f32_x(pg, i0, wi) : i0;
    svfloat32_t       mult;

    if (ft == 0) {
        const svfloat32_t psd = svadd_f32_x(pg, svmul_f32_x(pg, real, real), svmul_f32_x(pg, imag, imag));
        const svfloat32_t num = svsub_f32_x(pg, psd, vsig);
        const svfloat32_t div = svdiv_f32_x(pg, num, svadd_f32_x(pg, psd, eps));
        mult                  = svsel_f32(svcmpgt_f32(pg, num, zero), div, zero);
    } else if (ft == 2) {
        mult = vsig;
    } else {
        const svfloat32_t psd = svadd_f32_x(pg, svmul_f32_x(pg, real, real), svmul_f32_x(pg, imag, imag));
        if (ft == 1) {
            mult = svsel_f32(svcmplt_f32(pg, psd, vsig), zero, one);
        } else if (ft == 3) {
            const svbool_t ge = svcmpge_f32(pg, psd, svdup_n_f32(ctx->pmin_s));
            const svbool_t le = svcmple_f32(pg, psd, svdup_n_f32(ctx->pmax_s));
            mult              = svsel_f32(svand_b_z(pg, ge, le), vsig, svdup_n_f32(ctx->sigma2_s));
        } else if (ft == 4) {
            const svfloat32_t vpmin = svdup_n_f32(ctx->pmin_s);
            const svfloat32_t vpmax = svdup_n_f32(ctx->pmax_s);
            const svfloat32_t den   = svadd_f32_x(
                pg, svmul_f32_x(pg, svadd_f32_x(pg, psd, vpmin), svadd_f32_x(pg, psd, vpmax)), eps);
            const svfloat32_t ratio = svmul_f32_x(pg, psd, svdiv_f32_x(pg, vpmax, den));
            mult                    = svmul_f32_x(
                pg, vsig, svsqrt_f32_x(pg, svsel_f32(svcmpgt_f32(pg, ratio, zero), ratio, zero)));
        } else if (ft == 6) {
            const svfloat32_t num = svsub_f32_x(pg, psd, vsig);
            const svfloat32_t div = svdiv_f32_x(pg, num, svadd_f32_x(pg, psd, eps));
            mult                  = svsel_f32(
                svcmpgt_f32(pg, num, zero),
                svsqrt_f32_x(pg, svsel_f32(svcmpgt_f32(pg, div, zero), div, zero)),
                zero);
        } else if (ft == 5) {
            float num_a[MCD_SVE_DFT_MAX_LANES], den_a[MCD_SVE_DFT_MAX_LANES], out_a[MCD_SVE_DFT_MAX_LANES];
            svst1_f32(pg, num_a, svsub_f32_x(pg, psd, vsig));
            svst1_f32(pg, den_a, svadd_f32_x(pg, psd, eps));
            for (uint32_t lane = 0; lane < active; ++lane) {
                out_a[lane] = (num_a[lane] > 0.0f) ? powf(num_a[lane] / den_a[lane], ctx->pmin_s) : 0.0f;
            }
            mult = svld1_f32(pg, out_a);
        } else {
            mult = one;
        }
    }
    svst1_f32(pg, rp, zm ? svadd_f32_x(pg, svmul_f32_x(pg, real, mult), wr) : svmul_f32_x(pg, real, mult));
    svst1_f32(pg, imp, zm ? svadd_f32_x(pg, svmul_f32_x(pg, imag, mult), wi) : svmul_f32_x(pg, imag, mult));
}

static void mcd_dfttest_group_r2c_sve(const struct McdDftCtx* ctx, const float* pad_ring, uint32_t pad_pitch,
                                      int32_t bx, int32_t by, bool ring_wrap, int32_t off_x, int32_t off_y,
                                      uint32_t active, uint32_t lanes, uint32_t w, uint32_t y_start, uint32_t y_end,
                                      float* acc_ring, uint32_t acc_pitch, bool pad_coords) {
    const int32_t   st       = ctx->step;
    const svbool_t  pg_act   = svwhilelt_b32(0u, active);
    const svint32_t lane_idx = svindex_s32(0, st);
    const uint32_t  col_sz   = MCD_DFT_N * MCD_SVE_DFT_MAX_LANES;
    float           col_re[MCD_DFT_HALF][MCD_DFT_N * MCD_SVE_DFT_MAX_LANES];
    float           col_im[MCD_DFT_HALF][MCD_DFT_N * MCD_SVE_DFT_MAX_LANES];
    svfloat32_t     dc = svdup_n_f32(0.0f);

    for (uint32_t y = 0; y < MCD_DFT_N; ++y) {
        const uint32_t ry   = ring_wrap ? (((uint32_t)(by + (int32_t)y)) & 15u) : (uint32_t)(by + (int32_t)y);
        const float*   prow = pad_ring + (size_t)ry * pad_pitch + bx;
        const float*   wrow = ctx->win + y * MCD_DFT_N;
        float          in_buf[MCD_DFT_N * MCD_SVE_DFT_MAX_LANES];
        if (st == 4 && active == lanes) {
            for (uint32_t q = 0; q < 4u; ++q) {
                const uint32_t      x = q * 4u;
                const svfloat32x4_t d = svld4_f32(pg_act, prow + x);
                svst1_f32(pg_act, in_buf + (x + 0u) * MCD_SVE_DFT_MAX_LANES,
                          svmul_f32_x(pg_act, svget4_f32(d, 0), svdup_n_f32(wrow[x + 0u])));
                svst1_f32(pg_act, in_buf + (x + 1u) * MCD_SVE_DFT_MAX_LANES,
                          svmul_f32_x(pg_act, svget4_f32(d, 1), svdup_n_f32(wrow[x + 1u])));
                svst1_f32(pg_act, in_buf + (x + 2u) * MCD_SVE_DFT_MAX_LANES,
                          svmul_f32_x(pg_act, svget4_f32(d, 2), svdup_n_f32(wrow[x + 2u])));
                svst1_f32(pg_act, in_buf + (x + 3u) * MCD_SVE_DFT_MAX_LANES,
                          svmul_f32_x(pg_act, svget4_f32(d, 3), svdup_n_f32(wrow[x + 3u])));
            }
        } else {
            for (uint32_t x = 0; x < MCD_DFT_N; ++x) {
                const svfloat32_t src = svld1_gather_s32index_f32(pg_act, prow + x, lane_idx);
                svst1_f32(pg_act, in_buf + x * MCD_SVE_DFT_MAX_LANES,
                          svmul_f32_x(pg_act, src, svdup_n_f32(wrow[x])));
            }
        }
        mcd_sve_rdft16(in_buf, MCD_SVE_DFT_MAX_LANES, &col_re[0][y * MCD_SVE_DFT_MAX_LANES], col_sz,
                       &col_im[0][y * MCD_SVE_DFT_MAX_LANES], col_sz, pg_act);
        dc = svadd_f32_x(pg_act, dc, svld1_f32(pg_act, &col_re[0][y * MCD_SVE_DFT_MAX_LANES]));
    }

    const bool        zm = ctx->zmean && (ctx->wfre[0] != 0.0f);
    const int32_t     ft = ctx->filter_type;
    const svfloat32_t gf = zm ? svdiv_f32_x(pg_act, dc, svdup_n_f32(ctx->wfre[0])) : svdup_n_f32(0.0f);

    for (uint32_t kx = 0; kx < MCD_DFT_HALF; ++kx) {
        const int32_t base = (int32_t)(kx * MCD_DFT_N);
        if (kx == 0u || kx == 8u) {
            float a[MCD_DFT_HALF * MCD_SVE_DFT_MAX_LANES];
            float b[MCD_DFT_HALF * MCD_SVE_DFT_MAX_LANES];
            mcd_sve_rdft16(col_re[kx], MCD_SVE_DFT_MAX_LANES, a, MCD_SVE_DFT_MAX_LANES, b, MCD_SVE_DFT_MAX_LANES,
                           pg_act);
            if (!ctx->bypass) {
                for (uint32_t ky = 0; ky < MCD_DFT_HALF; ++ky) {
                    mcd_filter_r2c_sve(a + ky * MCD_SVE_DFT_MAX_LANES, b + ky * MCD_SVE_DFT_MAX_LANES, gf,
                                       base + (int32_t)ky, zm, ft, ctx, pg_act, active);
                }
            }
            mcd_sve_irdft16(a, MCD_SVE_DFT_MAX_LANES, b, MCD_SVE_DFT_MAX_LANES, col_re[kx], MCD_SVE_DFT_MAX_LANES,
                            pg_act);
            const svfloat32_t z = svdup_n_f32(0.0f);
            for (uint32_t y = 0; y < MCD_DFT_N; ++y) {
                svst1_f32(pg_act, col_im[kx] + y * MCD_SVE_DFT_MAX_LANES, z);
            }
        } else {
            mcd_sve_dft16_c(col_re[kx], col_im[kx], MCD_SVE_DFT_MAX_LANES, 0, pg_act);
            if (!ctx->bypass) {
                for (uint32_t ky = 0; ky < MCD_DFT_N; ++ky) {
                    mcd_filter_r2c_sve(col_re[kx] + ky * MCD_SVE_DFT_MAX_LANES,
                                       col_im[kx] + ky * MCD_SVE_DFT_MAX_LANES, gf, base + (int32_t)ky, zm, ft, ctx,
                                       pg_act, active);
                }
            }
            mcd_sve_dft16_c(col_re[kx], col_im[kx], MCD_SVE_DFT_MAX_LANES, 1, pg_act);
        }
    }

    const int32_t  ox0        = pad_coords ? bx : (bx - off_x);
    const bool     fast_store = (st == 4) &&
        (pad_coords || (ox0 >= 0 && ox0 + (int32_t)(4u * (active - 1u) + MCD_DFT_N) <= (int32_t)w));
    const svbool_t pg4 = svwhilelt_b32(0u, 4u);

    for (uint32_t y = 0; y < MCD_DFT_N; ++y) {
        const int32_t oy = by + (int32_t)y - off_y;
        if (!pad_coords && (oy < (int32_t)y_start || oy >= (int32_t)y_end)) {
            continue;
        }
        float out_buf[MCD_DFT_N * MCD_SVE_DFT_MAX_LANES];
        mcd_sve_irdft16(&col_re[0][y * MCD_SVE_DFT_MAX_LANES], col_sz, &col_im[0][y * MCD_SVE_DFT_MAX_LANES], col_sz,
                        out_buf, MCD_SVE_DFT_MAX_LANES, pg_act);
        const float*   wrow = ctx->win + y * MCD_DFT_N;
        const uint32_t ay   = ring_wrap ? (((uint32_t)(by + (int32_t)y)) & 15u) : (uint32_t)oy;
        float*         ar   = acc_ring + (size_t)ay * acc_pitch;

        if (fast_store) {
            float qtmp[4][4u * MCD_SVE_DFT_MAX_LANES];
            for (uint32_t q = 0; q < 4u; ++q) {
                const uint32_t    x0 = q * 4u;
                const svfloat32_t v0 = svmul_f32_x(
                    pg_act, svld1_f32(pg_act, out_buf + (x0 + 0u) * MCD_SVE_DFT_MAX_LANES), svdup_n_f32(wrow[x0 + 0u]));
                const svfloat32_t v1 = svmul_f32_x(
                    pg_act, svld1_f32(pg_act, out_buf + (x0 + 1u) * MCD_SVE_DFT_MAX_LANES), svdup_n_f32(wrow[x0 + 1u]));
                const svfloat32_t v2 = svmul_f32_x(
                    pg_act, svld1_f32(pg_act, out_buf + (x0 + 2u) * MCD_SVE_DFT_MAX_LANES), svdup_n_f32(wrow[x0 + 2u]));
                const svfloat32_t v3 = svmul_f32_x(
                    pg_act, svld1_f32(pg_act, out_buf + (x0 + 3u) * MCD_SVE_DFT_MAX_LANES), svdup_n_f32(wrow[x0 + 3u]));
                svst4_f32(pg_act, qtmp[q], svcreate4_f32(v0, v1, v2, v3));
            }
            for (uint32_t b = 0; b < active; ++b) {
                float* const dst4 = ar + ox0 + 4u * b;
                for (uint32_t q = 0; q < 4u; ++q) {
                    const svfloat32_t cur = svld1_f32(pg4, dst4 + q * 4u);
                    const svfloat32_t add = svld1_f32(pg4, &qtmp[q][4u * b]);
                    svst1_f32(pg4, dst4 + q * 4u, svadd_f32_x(pg4, cur, add));
                }
            }
        } else {
            for (uint32_t x = 0; x < MCD_DFT_N; ++x) {
                const svfloat32_t v = svmul_f32_x(
                    pg_act, svld1_f32(pg_act, out_buf + x * MCD_SVE_DFT_MAX_LANES), svdup_n_f32(wrow[x]));
                svst1_f32(pg_act, out_buf + x * MCD_SVE_DFT_MAX_LANES, v);
            }
            for (uint32_t b = 0; b < active; ++b) {
                const int32_t obx = bx + st * (int32_t)b;
                if (pad_coords) {
                    float* dst = ar + obx;
                    for (uint32_t x = 0; x < MCD_DFT_N; ++x) {
                        dst[x] += out_buf[x * MCD_SVE_DFT_MAX_LANES + b];
                    }
                } else {
                    for (uint32_t x = 0; x < MCD_DFT_N; ++x) {
                        const int32_t ox = obx + (int32_t)x - off_x;
                        if (ox >= 0 && ox < (int32_t)w) {
                            ar[ox] += out_buf[x * MCD_SVE_DFT_MAX_LANES + b];
                        }
                    }
                }
            }
        }
    }
}

void svt_mcd_simd_dft_store_band_sve(McdPlane* dst, const float* acc, uint32_t w, uint32_t y_start, uint32_t y_end,
                                     float oscale, uint32_t pmax) {
    const svfloat32_t voscale = svdup_n_f32(oscale);
    const svfloat32_t vhalf   = svdup_n_f32(0.5f);
    const svfloat32_t fzero   = svdup_n_f32(0.0f);
    const svfloat32_t fpmax   = svdup_n_f32((float)pmax);
    const uint32_t    vl32    = (uint32_t)svcntw();
    if (dst->highbd) {
        uint16_t* d = (uint16_t*)dst->data;
        for (uint32_t y = y_start; y < y_end; ++y) {
            uint16_t*    dr = d + (size_t)y * dst->stride;
            const float* ar = acc + (size_t)y * w;
            for (uint32_t x = 0; x < w; x += vl32) {
                const svbool_t    pg = svwhilelt_b32(x, w);
                const svfloat32_t f  = svminnm_f32_x(
                    pg, svmaxnm_f32_x(pg, svadd_f32_x(pg, svmul_f32_x(pg, svld1_f32(pg, ar + x), voscale), vhalf), fzero),
                    fpmax);
                svst1h_u32(pg, dr + x, svreinterpret_u32_s32(svcvt_s32_f32_x(pg, f)));
            }
        }
    } else {
        uint8_t* d = (uint8_t*)dst->data;
        for (uint32_t y = y_start; y < y_end; ++y) {
            uint8_t*     dr = d + (size_t)y * dst->stride;
            const float* ar = acc + (size_t)y * w;
            for (uint32_t x = 0; x < w; x += vl32) {
                const svbool_t    pg = svwhilelt_b32(x, w);
                const svfloat32_t f  = svminnm_f32_x(
                    pg, svmaxnm_f32_x(pg, svadd_f32_x(pg, svmul_f32_x(pg, svld1_f32(pg, ar + x), voscale), vhalf), fzero),
                    fpmax);
                svst1b_u32(pg, dr + x, svreinterpret_u32_s32(svcvt_s32_f32_x(pg, f)));
            }
        }
    }
}

void svt_mcd_simd_dft_store_merge_band_sve(McdPlane* dst, const McdPlane* src, const float* acc,
                                           const uint16_t* mask_lut, uint32_t w, uint32_t y_start, uint32_t y_end,
                                           float oscale, uint32_t pmax, uint32_t bitdepth) {
    const svfloat32_t voscale = svdup_n_f32(oscale);
    const svfloat32_t vhalf_f = svdup_n_f32(0.5f);
    const svfloat32_t fzero   = svdup_n_f32(0.0f);
    const svfloat32_t fpmax   = svdup_n_f32((float)pmax);
    const svuint32_t  vpmaxu  = svdup_n_u32(pmax);
    const svuint32_t  vhalf_u = svdup_n_u32(pmax >> 1);
    const svuint32_t  v1u     = svdup_n_u32(1);
    const uint32_t    vl32    = (uint32_t)svcntw();
    if (dst->highbd) {
        for (uint32_t y = y_start; y < y_end; ++y) {
            const uint16_t* sr = (const uint16_t*)src->data + (size_t)y * src->stride;
            uint16_t*       dr = (uint16_t*)dst->data + (size_t)y * dst->stride;
            const float*    ar = acc + (size_t)y * w;
            for (uint32_t x = 0; x < w; x += vl32) {
                const svbool_t    pg  = svwhilelt_b32(x, w);
                const svfloat32_t f   = svminnm_f32_x(
                    pg, svmaxnm_f32_x(pg, svadd_f32_x(pg, svmul_f32_x(pg, svld1_f32(pg, ar + x), voscale), vhalf_f), fzero),
                    fpmax);
                const svuint32_t  fv  = svreinterpret_u32_s32(svcvt_s32_f32_x(pg, f));
                const svuint32_t  sv  = svmin_u32_x(pg, svld1uh_u32(pg, sr + x), vpmaxu);
                const svuint32_t  m   = svld1uh_gather_u32index_u32(pg, mask_lut, sv);
                const svuint32_t  num = svadd_u32_x(
                    pg, svadd_u32_x(pg, svmul_u32_x(pg, fv, svsub_u32_x(pg, vpmaxu, m)), svmul_u32_x(pg, sv, m)), vhalf_u);
                const svuint32_t  iv  = svmin_u32_x(
                    pg,
                    svlsr_n_u32_x(pg, svadd_u32_x(pg, svadd_u32_x(pg, num, v1u), svlsr_n_u32_x(pg, num, bitdepth)),
                                  bitdepth),
                    vpmaxu);
                svst1h_u32(pg, dr + x, iv);
            }
        }
    } else {
        for (uint32_t y = y_start; y < y_end; ++y) {
            const uint8_t* sr = (const uint8_t*)src->data + (size_t)y * src->stride;
            uint8_t*       dr = (uint8_t*)dst->data + (size_t)y * dst->stride;
            const float*   ar = acc + (size_t)y * w;
            for (uint32_t x = 0; x < w; x += vl32) {
                const svbool_t    pg  = svwhilelt_b32(x, w);
                const svfloat32_t f   = svminnm_f32_x(
                    pg, svmaxnm_f32_x(pg, svadd_f32_x(pg, svmul_f32_x(pg, svld1_f32(pg, ar + x), voscale), vhalf_f), fzero),
                    fpmax);
                const svuint32_t  fv  = svreinterpret_u32_s32(svcvt_s32_f32_x(pg, f));
                const svuint32_t  sv  = svld1ub_u32(pg, sr + x);
                const svuint32_t  m   = svld1uh_gather_u32index_u32(pg, mask_lut, sv);
                const svuint32_t  num = svadd_u32_x(
                    pg, svadd_u32_x(pg, svmul_u32_x(pg, fv, svsub_u32_x(pg, vpmaxu, m)), svmul_u32_x(pg, sv, m)), vhalf_u);
                const svuint32_t  iv  = svmin_u32_x(
                    pg,
                    svlsr_n_u32_x(pg, svadd_u32_x(pg, svadd_u32_x(pg, num, v1u), svlsr_n_u32_x(pg, num, bitdepth)),
                                  bitdepth),
                    vpmaxu);
                svst1b_u32(pg, dr + x, iv);
            }
        }
    }
}

static void mcd_dft_flush_row_sve(const McdPlane* src, McdPlane* dst, const float* arow, uint32_t oy, uint32_t w,
                                  float oscale, uint32_t pmax, uint32_t bitdepth, const uint16_t* mask_lut) {
    McdPlane drow;
    drow.w      = w;
    drow.h      = 1u;
    drow.stride = dst->stride;
    drow.highbd = dst->highbd;
    drow.data   = dst->highbd ? (void*)((uint16_t*)dst->data + (size_t)oy * dst->stride)
                              : (void*)((uint8_t*)dst->data + (size_t)oy * dst->stride);
    if (mask_lut) {
        McdPlane srow;
        srow.w      = w;
        srow.h      = 1u;
        srow.stride = src->stride;
        srow.highbd = src->highbd;
        srow.data   = src->highbd ? (void*)((const uint16_t*)src->data + (size_t)oy * src->stride)
                                  : (void*)((const uint8_t*)src->data + (size_t)oy * src->stride);
        svt_mcd_simd_dft_store_merge_band_sve(&drow, &srow, arow, mask_lut, w, 0u, 1u, oscale, pmax, bitdepth);
    } else {
        svt_mcd_simd_dft_store_band_sve(&drow, arow, w, 0u, 1u, oscale, pmax);
    }
}

int svt_mcd_simd_dfttest_stream_band_sve(const struct McdDftCtx* ctx, const McdPlane* src, McdPlane* dst,
                                         uint32_t bitdepth, uint32_t y_start, uint32_t y_end, const uint16_t* mask_lut,
                                         struct McdDftScratch* sc) {
    if (!ctx || !src || !dst || !src->data || !dst->data || dst->data == src->data) {
        return MCD_ERR_PARAM;
    }
    if (ctx->sbsize != MCD_DFT_N) {
        return svt_mcd_simd_dfttest_stream_band_c(ctx, src, dst, bitdepth, y_start, y_end, mask_lut, sc);
    }
    const uint32_t lanes     = mcd_sve_dft_lanes();
    const uint32_t w         = src->w;
    const uint32_t h         = src->h;
    const int32_t  st        = ctx->step;
    const uint32_t margin    = (uint32_t)(((MCD_DFT_N - st) > st) ? (MCD_DFT_N - st) : st);
    const uint32_t rem_w     = w % MCD_DFT_N;
    const uint32_t rem_h     = h % MCD_DFT_N;
    const uint32_t pw        = w + (rem_w ? MCD_DFT_N - rem_w : 0u) + 2u * margin;
    const uint32_t ph        = h + (rem_h ? MCD_DFT_N - rem_h : 0u) + 2u * margin;
    const uint32_t pdw       = pw + (uint32_t)st * (lanes - 1u);
    const uint32_t pad_pitch = (pdw + 15u) & ~15u;
    const uint32_t acc_pitch = (pw + 15u) & ~15u;
    const int32_t  off_x     = (int32_t)((pw - w) / 2u);
    const int32_t  off_y     = (int32_t)((ph - h) / 2u);
    const uint32_t pmax      = (1u << bitdepth) - 1u;
    const float    iscale    = 1.0f / (float)(1u << (bitdepth - 8u));
    const float    oscale    = (float)(1u << (bitdepth - 8u));

    if (pdw < pw || pad_pitch < pdw || acc_pitch < pw ||
        (size_t)MCD_DFT_N > SIZE_MAX / (size_t)pad_pitch / sizeof(float)) {
        return MCD_ERR_NOMEM;
    }

    const size_t pad_floats = (size_t)MCD_DFT_N * pad_pitch;
    const size_t acc_floats = (size_t)MCD_DFT_N * acc_pitch;
    const bool   own_sc     = (sc == NULL);
    if (own_sc) {
        sc = svt_mcd_dft_scratch_acquire_ring(ctx, pdw, 0u, pad_floats, acc_floats, 0u);
        if (!sc) {
            return MCD_ERR_NOMEM;
        }
    } else if (sc->xmap_cap < pdw || sc->pad_cap < pad_floats || sc->acc_cap < acc_floats) {
        return MCD_ERR_PARAM;
    }

    int32_t* xmap     = sc->xmap;
    float*   pad_ring = sc->pad;
    float*   acc_ring = sc->acc;
    for (uint32_t x = 0; x < pdw; ++x) {
        xmap[x] = mcd_dft_mirror((int32_t)x - off_x, w);
    }

    const svfloat32_t viscale = svdup_n_f32(iscale);
    const uint32_t    vl32    = (uint32_t)svcntw();
    const uint32_t    ux0     = (uint32_t)off_x;
    const uint32_t    ux1     = ux0 + w;

    const int32_t  min_by = (int32_t)y_start + off_y - (MCD_DFT_N - 1);
    const uint32_t by_lo  = (min_by <= 0) ? 0u : (uint32_t)(((min_by + st - 1) / st) * st);
    const uint32_t by_hi  = (uint32_t)((int32_t)y_end + off_y);
    uint32_t       next_y = by_lo;
    uint32_t       by     = by_lo;

    memset(acc_ring, 0, acc_floats * sizeof(float));

    for (; by < by_hi && by + MCD_DFT_N <= ph; by += (uint32_t)st) {
        for (; next_y < by + MCD_DFT_N; ++next_y) {
            const uint32_t sy   = (uint32_t)mcd_dft_mirror((int32_t)next_y - off_y, h);
            float*         prow = pad_ring + (size_t)(next_y & 15u) * pad_pitch;
            const size_t   srow = (size_t)sy * src->stride;
            if (src->highbd) {
                const uint16_t* s = (const uint16_t*)src->data + srow;
                uint32_t        x = 0;
                for (; x < ux0; ++x) prow[x] = (float)s[(uint32_t)xmap[x]] * iscale;
                for (; x + vl32 <= ux1; x += vl32) {
                    const svbool_t    pg = svptrue_b32();
                    const svfloat32_t fv = svcvt_f32_u32_x(pg, svld1uh_u32(pg, s + (x - ux0)));
                    svst1_f32(pg, prow + x, svmul_f32_x(pg, fv, viscale));
                }
                for (; x < ux1; ++x) prow[x] = (float)s[x - ux0] * iscale;
                for (; x < pdw; ++x) prow[x] = (float)s[(uint32_t)xmap[x]] * iscale;
            } else {
                const uint8_t* s = (const uint8_t*)src->data + srow;
                uint32_t       x = 0;
                for (; x < ux0; ++x) prow[x] = (float)s[(uint32_t)xmap[x]] * iscale;
                for (; x + vl32 <= ux1; x += vl32) {
                    const svbool_t    pg = svptrue_b32();
                    const svfloat32_t fv = svcvt_f32_u32_x(pg, svld1ub_u32(pg, s + (x - ux0)));
                    svst1_f32(pg, prow + x, svmul_f32_x(pg, fv, viscale));
                }
                for (; x < ux1; ++x) prow[x] = (float)s[x - ux0] * iscale;
                for (; x < pdw; ++x) prow[x] = (float)s[(uint32_t)xmap[x]] * iscale;
            }
        }
        for (uint32_t bx = 0; bx + MCD_DFT_N <= pw;) {
            uint32_t active = 0;
            while (active < lanes && bx + (uint32_t)st * active + MCD_DFT_N <= pw) {
                ++active;
            }
            mcd_dfttest_group_r2c_sve(ctx,
                                      pad_ring,
                                      pad_pitch,
                                      (int32_t)bx,
                                      (int32_t)by,
                                      true,
                                      off_x,
                                      off_y,
                                      active,
                                      lanes,
                                      w,
                                      y_start,
                                      y_end,
                                      acc_ring,
                                      acc_pitch,
                                      true);
            bx += (uint32_t)st * active;
        }
        for (uint32_t y = by; y < by + (uint32_t)st; ++y) {
            float*        arow = acc_ring + (size_t)(y & 15u) * acc_pitch;
            const int32_t oy   = (int32_t)y - off_y;
            if (oy >= (int32_t)y_start && oy < (int32_t)y_end) {
                mcd_dft_flush_row_sve(src, dst, arow + off_x, (uint32_t)oy, w, oscale, pmax, bitdepth, mask_lut);
            }
            memset(arow, 0, (size_t)pw * sizeof(float));
        }
    }
    for (uint32_t y = by; y < by_hi && y < ph; ++y) {
        const int32_t oy = (int32_t)y - off_y;
        if (oy >= (int32_t)y_start && oy < (int32_t)y_end) {
            const float* arow = acc_ring + (size_t)(y & 15u) * acc_pitch;
            mcd_dft_flush_row_sve(src, dst, arow + off_x, (uint32_t)oy, w, oscale, pmax, bitdepth, mask_lut);
        }
    }

    if (own_sc) {
        svt_mcd_dft_scratch_release(ctx, sc);
    }
    return MCD_SUCCESS;
}

int svt_mcd_simd_dfttest_plane_with_ctx_sve(const struct McdDftCtx* ctx, const McdPlane* src, McdPlane* dst,
                                            uint32_t bitdepth) {
    if (!ctx || !src || !dst || !src->data || (bitdepth != 8u && bitdepth != 10u && bitdepth != 12u) ||
        src->highbd != (bitdepth > 8u)) {
        return MCD_ERR_PARAM;
    }
    if (ctx->sbsize != MCD_DFT_N) {
        return svt_mcd_simd_dfttest_plane_with_ctx_c(ctx, src, dst, bitdepth);
    }
    const uint32_t w = src->w;
    const uint32_t h = src->h;
    if (w == 0u || h == 0u || src->stride < w || w > INT32_MAX || h > INT32_MAX) {
        return MCD_ERR_PARAM;
    }

    const size_t elem_size = src->highbd ? sizeof(uint16_t) : sizeof(uint8_t);
    if ((size_t)w > SIZE_MAX / h / elem_size) {
        return MCD_ERR_NOMEM;
    }

    if (!dst->data) {
        dst->data = malloc((size_t)w * h * elem_size);
        if (!dst->data) {
            return MCD_ERR_NOMEM;
        }
        dst->w      = w;
        dst->h      = h;
        dst->stride = w;
        dst->highbd = src->highbd;
    } else if (dst->w != w || dst->h != h || dst->stride < w || dst->highbd != src->highbd || dst->data == src->data) {
        return MCD_ERR_PARAM;
    }

    return svt_mcd_simd_dfttest_stream_band_sve(ctx, src, dst, bitdepth, 0u, h, NULL, NULL);
}
#endif // HAVE_SVE
