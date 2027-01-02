/*
 * Copyright (c) 2022-2025, AmusementClub (vs-dfttest2)
 * Copyright (c) 2026, Simulp
 * Copyright (c) 2026, Uranite
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 */
#ifndef MC_DENOISE_DFTTEST_CTX_H_
#define MC_DENOISE_DFTTEST_CTX_H_

#include <stdbool.h>
#include <stdint.h>

#include "mc_denoise.h"

#define MCD_DFT_N 16
#define MCD_DFT_STEP 4
#define MCD_DFT_PAD 16
#define MCD_DFT_N2 (MCD_DFT_N * MCD_DFT_N)
#define MCD_DFT_HALF 9
#define MCD_DFT_R2C_N (MCD_DFT_HALF * MCD_DFT_N)

typedef struct McdDftScratch {
    int32_t*              xmap;
    uint32_t              xmap_cap;
    int32_t*              ymap;
    uint32_t              ymap_cap;
    float*                pad;
    size_t                pad_cap;
    float*                acc;
    size_t                acc_cap;
    float*                fft;
    size_t                fft_cap;
    struct McdDftScratch* next;
} McdDftScratch;

struct McdDftScratchPool;

// vs-dfttest2 filter_type: 0 wiener, 1 hard-thresh, 2 const-mult, 3 psd-switch, 4 smooth-psd, 5 gen-wiener (f0beta in pmin_s), 6 sqrt-wiener
struct McdDftCtx {
    // sbsize==16 inline tables, read directly by scalar/SIMD kernels
    float    twr[8], twi[8]; // fwd twiddles e^{-2*pi*i*k/16}
    uint8_t  brev[MCD_DFT_N];
    float    win[MCD_DFT_N2]; // analysis = synthesis window
    float    wscale; // sum of win^2 over block
    float    wfre[MCD_DFT_N2]; // DFT(win): zmean profile, real part
    float    wfim[MCD_DFT_N2]; // DFT(win): imaginary part
    float    sigma2[MCD_DFT_N2]; // per-coefficient sigma, scaled
    // Column-major [kx][ky] R2C tables (kx=0..8, ky=0..15) for sequential SIMD access
    float    r2c_wfre[MCD_DFT_R2C_N];
    float    r2c_wfim[MCD_DFT_R2C_N];
    float    r2c_sigma[MCD_DFT_R2C_N];
    uint32_t sigma_pct; // legacy indicator, nonzero = active

    McdDftCfg                 cfg;
    int32_t                   sbsize;
    int32_t                   step;
    int32_t                   filter_type;
    bool                      zmean;
    bool                      bypass;
    float                     sigma2_s; // wscale-scaled sigma2
    float                     pmin_s; // wscale-scaled pmin; raw f0beta for ft=5
    float                     pmax_s; // wscale-scaled pmax
    float*                    win_dyn; // sbsize^2; NULL if sbsize==16
    float*                    wfre_dyn; // sbsize^2; NULL if sbsize==16
    float*                    wfim_dyn; // sbsize^2; NULL if sbsize==16
    float*                    sigma_dyn; // sbsize^2; NULL if sbsize==16
    float*                    gen_twr; // precomputed twiddles/DFT matrix for sbsize != 16
    float*                    gen_twi;
    uint8_t*                  gen_brev;
    bool                      gen_pow2;
    struct McdDftScratchPool* scratch_pool;
};

McdDftScratch* svt_mcd_dft_scratch_acquire(const struct McdDftCtx* ctx, uint32_t pdw, uint32_t ph, uint32_t w,
                                           uint32_t h, size_t fft_floats);
McdDftScratch* svt_mcd_dft_scratch_acquire_ring(const struct McdDftCtx* ctx, uint32_t xmap_n, uint32_t ymap_n,
                                                size_t pad_floats, size_t acc_floats, size_t fft_floats);
void           svt_mcd_dft_scratch_release(const struct McdDftCtx* ctx, McdDftScratch* s);

// Whole-sample reflection matching vs-dfttest2
static inline int32_t mcd_dft_mirror(int32_t i, uint32_t w) {
    if (w <= 1u) {
        return 0;
    }
    while (i < 0 || i >= (int32_t)w) {
        if (i < 0) {
            i = -i;
        } else {
            i = 2 * (int32_t)w - 2 - i;
        }
    }
    return i;
}

/*
 * Native radix-4/2 Cooley-Tukey 16-point R2C/C2C FFT generator.
 * Uses only separate mul/add/sub operations (no FMA contraction) so scalar C
 * and all SIMD widths produce identical IEEE-754 results when built with
 * -ffp-contract=off.
 */
#define MCD_DFT_C1 0.92387953251128675613f /* cos(pi/8) */
#define MCD_DFT_S1 0.38268343236508977173f /* sin(pi/8) */
#define MCD_DFT_C4 0.70710678118654752440f /* cos(pi/4) */

#define MCD_DEFINE_FFT16_KERNELS(PFX, VEC, VADD, VSUB, VMUL, VSET1, VZERO)                                       \
    static inline void PFX##_rdft16(const VEC in[16], VEC re[9], VEC im[9]) {                                    \
        const VEC c1 = VSET1(MCD_DFT_C1);                                                                        \
        const VEC s1 = VSET1(MCD_DFT_S1);                                                                        \
        const VEC c4 = VSET1(MCD_DFT_C4);                                                                        \
        const VEC z  = VZERO();                                                                                  \
        VEC       t0, t1, t2, t3;                                                                                \
        /* 4-pt real DFTs on stride-4 groups (0,4,8,12), (2,6,10,14), (1,5,9,13), (3,7,11,15) */                 \
        t0 = VADD(in[0], in[8]);  t1 = VSUB(in[0], in[8]);  t2 = VADD(in[4], in[12]);  t3 = VSUB(in[4], in[12]); \
        const VEC e00 = VADD(t0, t2), e02 = VSUB(t0, t2), e01r = t1, e01i = VSUB(z, t3);                         \
        t0 = VADD(in[2], in[10]); t1 = VSUB(in[2], in[10]); t2 = VADD(in[6], in[14]);  t3 = VSUB(in[6], in[14]); \
        const VEC e20 = VADD(t0, t2), e22 = VSUB(t0, t2), e21r = t1, e21i = VSUB(z, t3);                         \
        t0 = VADD(in[1], in[9]);  t1 = VSUB(in[1], in[9]);  t2 = VADD(in[5], in[13]);  t3 = VSUB(in[5], in[13]); \
        const VEC o10 = VADD(t0, t2), o12 = VSUB(t0, t2), o11r = t1, o11i = VSUB(z, t3);                         \
        t0 = VADD(in[3], in[11]); t1 = VSUB(in[3], in[11]); t2 = VADD(in[7], in[15]);  t3 = VSUB(in[7], in[15]); \
        const VEC o30 = VADD(t0, t2), o32 = VSUB(t0, t2), o31r = t1, o31i = VSUB(z, t3);                         \
        /* Even 8-pt DFT H[0..4] */                                                                              \
        const VEC h0  = VADD(e00, e20), h4 = VSUB(e00, e20);                                                     \
        const VEC h2r = e02, h2i = VSUB(z, e22);                                                                 \
        const VEC er  = VMUL(VADD(e21r, e21i), c4);                                                              \
        const VEC ei  = VMUL(VSUB(e21i, e21r), c4);                                                              \
        const VEC h1r = VADD(e01r, er), h1i = VADD(e01i, ei);                                                    \
        const VEC h3r = VSUB(e01r, er), h3i = VSUB(ei, e01i);                                                    \
        /* Odd 8-pt DFT G[0..4] */                                                                               \
        const VEC g0  = VADD(o10, o30), g4 = VSUB(o10, o30);                                                     \
        const VEC g2r = o12, g2i = VSUB(z, o32);                                                                 \
        const VEC or_ = VMUL(VADD(o31r, o31i), c4);                                                              \
        const VEC oi  = VMUL(VSUB(o31i, o31r), c4);                                                              \
        const VEC g1r = VADD(o11r, or_), g1i = VADD(o11i, oi);                                                   \
        const VEC g3r = VSUB(o11r, or_), g3i = VSUB(oi, o11i);                                                   \
        /* Final 16-pt combine using Hermitian symmetry X[8-k] = conj(H[k] - W16^k * G[k]) */                    \
        re[0] = VADD(h0, g0); im[0] = z;                                                                         \
        re[8] = VSUB(h0, g0); im[8] = z;                                                                         \
        re[4] = h4;           im[4] = VSUB(z, g4);                                                               \
        const VEC w1r = VADD(VMUL(g1r, c1), VMUL(g1i, s1));                                                      \
        const VEC w1i = VSUB(VMUL(g1i, c1), VMUL(g1r, s1));                                                      \
        re[1] = VADD(h1r, w1r); im[1] = VADD(h1i, w1i);                                                          \
        re[7] = VSUB(h1r, w1r); im[7] = VSUB(w1i, h1i);                                                          \
        const VEC w2r = VMUL(VADD(g2r, g2i), c4);                                                                \
        const VEC w2i = VMUL(VSUB(g2i, g2r), c4);                                                                \
        re[2] = VADD(h2r, w2r); im[2] = VADD(h2i, w2i);                                                          \
        re[6] = VSUB(h2r, w2r); im[6] = VSUB(w2i, h2i);                                                          \
        const VEC w3r = VADD(VMUL(g3r, s1), VMUL(g3i, c1));                                                      \
        const VEC w3i = VSUB(VMUL(g3i, s1), VMUL(g3r, c1));                                                      \
        re[3] = VADD(h3r, w3r); im[3] = VADD(h3i, w3i);                                                          \
        re[5] = VSUB(h3r, w3r); im[5] = VSUB(w3i, h3i);                                                          \
    }                                                                                                            \
    static inline void PFX##_irdft8(VEC h0, VEC h1r, VEC h1i, VEC h2r, VEC h2i, VEC h3r, VEC h3i, VEC h4,        \
                                    VEC c4, VEC* o0, VEC* o1, VEC* o2, VEC* o3, VEC* o4, VEC* o5, VEC* o6,       \
                                    VEC* o7) {                                                                   \
        const VEC e0   = VADD(h0, h4);                                                                           \
        const VEC e2   = VADD(h2r, h2r);                                                                         \
        const VEC e1r  = VADD(h1r, h3r);                                                                         \
        const VEC e1i  = VSUB(h1i, h3i);                                                                         \
        const VEC e1r2 = VADD(e1r, e1r);                                                                         \
        const VEC e1i2 = VADD(e1i, e1i);                                                                         \
        const VEC s0   = VADD(e0, e2);                                                                           \
        const VEC s1   = VSUB(e0, e2);                                                                           \
        *o0 = VADD(s0, e1r2); *o4 = VSUB(s0, e1r2);                                                              \
        *o2 = VSUB(s1, e1i2); *o6 = VADD(s1, e1i2);                                                              \
        const VEC d0   = VSUB(h0, h4);                                                                           \
        const VEC d2   = VSUB(VZERO(), VADD(h2i, h2i));                                                          \
        const VEC p1r  = VSUB(h1r, h3r);                                                                         \
        const VEC p1i  = VADD(h1i, h3i);                                                                         \
        const VEC t1r  = VMUL(VSUB(p1r, p1i), c4);                                                               \
        const VEC t1i  = VMUL(VADD(p1r, p1i), c4);                                                               \
        const VEC t1r2 = VADD(t1r, t1r);                                                                         \
        const VEC t1i2 = VADD(t1i, t1i);                                                                         \
        const VEC u0   = VADD(d0, d2);                                                                           \
        const VEC u1   = VSUB(d0, d2);                                                                           \
        *o1 = VADD(u0, t1r2); *o5 = VSUB(u0, t1r2);                                                              \
        *o3 = VSUB(u1, t1i2); *o7 = VADD(u1, t1i2);                                                              \
    }                                                                                                            \
    static inline void PFX##_irdft16(const VEC re[9], const VEC im[9], VEC out[16]) {                            \
        const VEC c1  = VSET1(MCD_DFT_C1);                                                                       \
        const VEC s1  = VSET1(MCD_DFT_S1);                                                                       \
        const VEC c4  = VSET1(MCD_DFT_C4);                                                                       \
        const VEC h0  = VADD(re[0], re[8]);                                                                      \
        const VEC g0  = VSUB(re[0], re[8]);                                                                      \
        const VEC h4  = VADD(re[4], re[4]);                                                                      \
        const VEC g4  = VSUB(VZERO(), VADD(im[4], im[4]));                                                       \
        const VEC h1r = VADD(re[1], re[7]), h1i = VSUB(im[1], im[7]);                                            \
        const VEC q1r = VSUB(re[1], re[7]), q1i = VADD(im[1], im[7]);                                            \
        const VEC g1r = VSUB(VMUL(q1r, c1), VMUL(q1i, s1));                                                      \
        const VEC g1i = VADD(VMUL(q1r, s1), VMUL(q1i, c1));                                                      \
        const VEC h2r = VADD(re[2], re[6]), h2i = VSUB(im[2], im[6]);                                            \
        const VEC q2r = VSUB(re[2], re[6]), q2i = VADD(im[2], im[6]);                                            \
        const VEC g2r = VMUL(VSUB(q2r, q2i), c4);                                                                \
        const VEC g2i = VMUL(VADD(q2r, q2i), c4);                                                                \
        const VEC h3r = VADD(re[3], re[5]), h3i = VSUB(im[3], im[5]);                                            \
        const VEC q3r = VSUB(re[3], re[5]), q3i = VADD(im[3], im[5]);                                            \
        const VEC g3r = VSUB(VMUL(q3r, s1), VMUL(q3i, c1));                                                      \
        const VEC g3i = VADD(VMUL(q3r, c1), VMUL(q3i, s1));                                                      \
        PFX##_irdft8(h0, h1r, h1i, h2r, h2i, h3r, h3i, h4, c4,                                                   \
                     &out[0], &out[2], &out[4], &out[6], &out[8], &out[10], &out[12], &out[14]);                 \
        PFX##_irdft8(g0, g1r, g1i, g2r, g2i, g3r, g3i, g4, c4,                                                   \
                     &out[1], &out[3], &out[5], &out[7], &out[9], &out[11], &out[13], &out[15]);                 \
    }                                                                                                            \
    static inline void PFX##_dft4_c(VEC ar, VEC ai, VEC br, VEC bi, VEC cr, VEC ci, VEC dr, VEC di,              \
                                    int inv, VEC* y0r, VEC* y0i, VEC* y1r, VEC* y1i, VEC* y2r, VEC* y2i,         \
                                    VEC* y3r, VEC* y3i) {                                                        \
        const VEC t0r = VADD(ar, cr), t0i = VADD(ai, ci);                                                        \
        const VEC t1r = VSUB(ar, cr), t1i = VSUB(ai, ci);                                                        \
        const VEC t2r = VADD(br, dr), t2i = VADD(bi, di);                                                        \
        const VEC t3r = VSUB(br, dr), t3i = VSUB(bi, di);                                                        \
        *y0r = VADD(t0r, t2r); *y0i = VADD(t0i, t2i);                                                            \
        *y2r = VSUB(t0r, t2r); *y2i = VSUB(t0i, t2i);                                                            \
        if (!inv) {                                                                                              \
            *y1r = VADD(t1r, t3i); *y1i = VSUB(t1i, t3r);                                                        \
            *y3r = VSUB(t1r, t3i); *y3i = VADD(t1i, t3r);                                                        \
        } else {                                                                                                 \
            *y1r = VSUB(t1r, t3i); *y1i = VADD(t1i, t3r);                                                        \
            *y3r = VADD(t1r, t3i); *y3i = VSUB(t1i, t3r);                                                        \
        }                                                                                                        \
    }                                                                                                            \
    static inline void PFX##_dft8_merge(VEC a0r, VEC a0i, VEC a1r, VEC a1i, VEC a2r, VEC a2i, VEC a3r, VEC a3i,  \
                                        VEC b0r, VEC b0i, VEC b1r, VEC b1i, VEC b2r, VEC b2i, VEC b3r, VEC b3i,  \
                                        int inv, VEC c4, VEC hr[8], VEC hi[8]) {                                 \
        const VEC z = VZERO();                                                                                   \
        VEC       tr, ti;                                                                                        \
        hr[0] = VADD(a0r, b0r); hi[0] = VADD(a0i, b0i);                                                          \
        hr[4] = VSUB(a0r, b0r); hi[4] = VSUB(a0i, b0i);                                                          \
        tr = inv ? VSUB(z, b2i) : b2i;                                                                           \
        ti = inv ? b2r : VSUB(z, b2r);                                                                           \
        hr[2] = VADD(a2r, tr); hi[2] = VADD(a2i, ti);                                                            \
        hr[6] = VSUB(a2r, tr); hi[6] = VSUB(a2i, ti);                                                            \
        if (!inv) {                                                                                              \
            tr = VMUL(VADD(b1r, b1i), c4); ti = VMUL(VSUB(b1i, b1r), c4);                                        \
            hr[1] = VADD(a1r, tr); hi[1] = VADD(a1i, ti);                                                        \
            hr[5] = VSUB(a1r, tr); hi[5] = VSUB(a1i, ti);                                                        \
            tr = VMUL(VSUB(b3i, b3r), c4); ti = VSUB(z, VMUL(VADD(b3r, b3i), c4));                               \
            hr[3] = VADD(a3r, tr); hi[3] = VADD(a3i, ti);                                                        \
            hr[7] = VSUB(a3r, tr); hi[7] = VSUB(a3i, ti);                                                        \
        } else {                                                                                                 \
            tr = VMUL(VSUB(b1r, b1i), c4); ti = VMUL(VADD(b1r, b1i), c4);                                        \
            hr[1] = VADD(a1r, tr); hi[1] = VADD(a1i, ti);                                                        \
            hr[5] = VSUB(a1r, tr); hi[5] = VSUB(a1i, ti);                                                        \
            tr = VSUB(z, VMUL(VADD(b3r, b3i), c4)); ti = VMUL(VSUB(b3r, b3i), c4);                               \
            hr[3] = VADD(a3r, tr); hi[3] = VADD(a3i, ti);                                                        \
            hr[7] = VSUB(a3r, tr); hi[7] = VSUB(a3i, ti);                                                        \
        }                                                                                                        \
    }                                                                                                            \
    static inline void PFX##_dft16_c(VEC re[16], VEC im[16], int inv) {                                          \
        const VEC c1 = VSET1(MCD_DFT_C1);                                                                        \
        const VEC s1 = VSET1(MCD_DFT_S1);                                                                        \
        const VEC c4 = VSET1(MCD_DFT_C4);                                                                        \
        const VEC z  = VZERO();                                                                                  \
        VEC a0r, a0i, a1r, a1i, a2r, a2i, a3r, a3i;                                                              \
        VEC b0r, b0i, b1r, b1i, b2r, b2i, b3r, b3i;                                                              \
        VEC d0r, d0i, d1r, d1i, d2r, d2i, d3r, d3i;                                                              \
        VEC f0r, f0i, f1r, f1i, f2r, f2i, f3r, f3i;                                                              \
        PFX##_dft4_c(re[0], im[0], re[4], im[4], re[8], im[8], re[12], im[12], inv,                              \
                     &a0r, &a0i, &a1r, &a1i, &a2r, &a2i, &a3r, &a3i);                                            \
        PFX##_dft4_c(re[2], im[2], re[6], im[6], re[10], im[10], re[14], im[14], inv,                            \
                     &b0r, &b0i, &b1r, &b1i, &b2r, &b2i, &b3r, &b3i);                                            \
        PFX##_dft4_c(re[1], im[1], re[5], im[5], re[9], im[9], re[13], im[13], inv,                              \
                     &d0r, &d0i, &d1r, &d1i, &d2r, &d2i, &d3r, &d3i);                                            \
        PFX##_dft4_c(re[3], im[3], re[7], im[7], re[11], im[11], re[15], im[15], inv,                            \
                     &f0r, &f0i, &f1r, &f1i, &f2r, &f2i, &f3r, &f3i);                                            \
        VEC hr[8], hi[8], gr[8], gi[8], tr, ti;                                                                  \
        PFX##_dft8_merge(a0r, a0i, a1r, a1i, a2r, a2i, a3r, a3i,                                                 \
                         b0r, b0i, b1r, b1i, b2r, b2i, b3r, b3i, inv, c4, hr, hi);                               \
        PFX##_dft8_merge(d0r, d0i, d1r, d1i, d2r, d2i, d3r, d3i,                                                 \
                         f0r, f0i, f1r, f1i, f2r, f2i, f3r, f3i, inv, c4, gr, gi);                               \
        /* Final 16-pt butterflies */                                                                            \
        re[0] = VADD(hr[0], gr[0]); im[0] = VADD(hi[0], gi[0]);                                                  \
        re[8] = VSUB(hr[0], gr[0]); im[8] = VSUB(hi[0], gi[0]);                                                  \
        tr = inv ? VSUB(z, gi[4]) : gi[4]; ti = inv ? gr[4] : VSUB(z, gr[4]);                                    \
        re[4]  = VADD(hr[4], tr); im[4]  = VADD(hi[4], ti);                                                      \
        re[12] = VSUB(hr[4], tr); im[12] = VSUB(hi[4], ti);                                                      \
        if (!inv) {                                                                                              \
            tr = VADD(VMUL(gr[1], c1), VMUL(gi[1], s1)); ti = VSUB(VMUL(gi[1], c1), VMUL(gr[1], s1));            \
            re[1] = VADD(hr[1], tr); im[1] = VADD(hi[1], ti);                                                    \
            re[9] = VSUB(hr[1], tr); im[9] = VSUB(hi[1], ti);                                                    \
            tr = VMUL(VADD(gr[2], gi[2]), c4); ti = VMUL(VSUB(gi[2], gr[2]), c4);                                \
            re[2]  = VADD(hr[2], tr); im[2]  = VADD(hi[2], ti);                                                  \
            re[10] = VSUB(hr[2], tr); im[10] = VSUB(hi[2], ti);                                                  \
            tr = VADD(VMUL(gr[3], s1), VMUL(gi[3], c1)); ti = VSUB(VMUL(gi[3], s1), VMUL(gr[3], c1));            \
            re[3]  = VADD(hr[3], tr); im[3]  = VADD(hi[3], ti);                                                  \
            re[11] = VSUB(hr[3], tr); im[11] = VSUB(hi[3], ti);                                                  \
            tr = VSUB(VMUL(gi[5], c1), VMUL(gr[5], s1)); ti = VSUB(z, VADD(VMUL(gr[5], c1), VMUL(gi[5], s1)));   \
            re[5]  = VADD(hr[5], tr); im[5]  = VADD(hi[5], ti);                                                  \
            re[13] = VSUB(hr[5], tr); im[13] = VSUB(hi[5], ti);                                                  \
            tr = VMUL(VSUB(gi[6], gr[6]), c4); ti = VSUB(z, VMUL(VADD(gr[6], gi[6]), c4));                       \
            re[6]  = VADD(hr[6], tr); im[6]  = VADD(hi[6], ti);                                                  \
            re[14] = VSUB(hr[6], tr); im[14] = VSUB(hi[6], ti);                                                  \
            tr = VSUB(VMUL(gi[7], s1), VMUL(gr[7], c1)); ti = VSUB(z, VADD(VMUL(gr[7], s1), VMUL(gi[7], c1)));   \
            re[7]  = VADD(hr[7], tr); im[7]  = VADD(hi[7], ti);                                                  \
            re[15] = VSUB(hr[7], tr); im[15] = VSUB(hi[7], ti);                                                  \
        } else {                                                                                                 \
            tr = VSUB(VMUL(gr[1], c1), VMUL(gi[1], s1)); ti = VADD(VMUL(gr[1], s1), VMUL(gi[1], c1));            \
            re[1] = VADD(hr[1], tr); im[1] = VADD(hi[1], ti);                                                    \
            re[9] = VSUB(hr[1], tr); im[9] = VSUB(hi[1], ti);                                                    \
            tr = VMUL(VSUB(gr[2], gi[2]), c4); ti = VMUL(VADD(gr[2], gi[2]), c4);                                \
            re[2]  = VADD(hr[2], tr); im[2]  = VADD(hi[2], ti);                                                  \
            re[10] = VSUB(hr[2], tr); im[10] = VSUB(hi[2], ti);                                                  \
            tr = VSUB(VMUL(gr[3], s1), VMUL(gi[3], c1)); ti = VADD(VMUL(gr[3], c1), VMUL(gi[3], s1));            \
            re[3]  = VADD(hr[3], tr); im[3]  = VADD(hi[3], ti);                                                  \
            re[11] = VSUB(hr[3], tr); im[11] = VSUB(hi[3], ti);                                                  \
            tr = VSUB(z, VADD(VMUL(gr[5], s1), VMUL(gi[5], c1))); ti = VSUB(VMUL(gr[5], c1), VMUL(gi[5], s1));   \
            re[5]  = VADD(hr[5], tr); im[5]  = VADD(hi[5], ti);                                                  \
            re[13] = VSUB(hr[5], tr); im[13] = VSUB(hi[5], ti);                                                  \
            tr = VSUB(z, VMUL(VADD(gr[6], gi[6]), c4)); ti = VMUL(VSUB(gr[6], gi[6]), c4);                       \
            re[6]  = VADD(hr[6], tr); im[6]  = VADD(hi[6], ti);                                                  \
            re[14] = VSUB(hr[6], tr); im[14] = VSUB(hi[6], ti);                                                  \
            tr = VSUB(z, VADD(VMUL(gr[7], c1), VMUL(gi[7], s1))); ti = VSUB(VMUL(gr[7], s1), VMUL(gi[7], c1));   \
            re[7]  = VADD(hr[7], tr); im[7]  = VADD(hi[7], ti);                                                  \
            re[15] = VSUB(hr[7], tr); im[15] = VSUB(hi[7], ti);                                                  \
        }                                                                                                        \
    }

#endif // MC_DENOISE_DFTTEST_CTX_H_
