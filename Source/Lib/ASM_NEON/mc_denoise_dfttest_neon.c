/*
 * Copyright (c) 2022-2025, AmusementClub (vs-dfttest2)
 * Copyright (c) 2026, Uranite
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */
// Native R2C 4-block streaming DFTTest NEON kernel; compiled with -ffp-contract=off (no FMA)
#include <arm_neon.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "mc_denoise.h"
#include "mc_denoise_simd.h"
#include "mc_denoise_dfttest_ctx.h"
#include "common_dsp_rtcd.h"

#define MCD_NEON_DFT_EPS (1e-15f)
#define MCD_NEON_DFT_LANES 4

static inline float32x4_t mcd_neon_zero_f32(void) {
    return vdupq_n_f32(0.0f);
}

MCD_DEFINE_FFT16_KERNELS(mcd_neon, float32x4_t, vaddq_f32, vsubq_f32, vmulq_f32, vdupq_n_f32, mcd_neon_zero_f32)

static inline void mcd_transpose4x4_neon(float32x4_t c0, float32x4_t c1, float32x4_t c2, float32x4_t c3,
                                         float32x4_t out[4]) {
    const float32x4_t p0 = vtrn1q_f32(c0, c1);
    const float32x4_t p1 = vtrn2q_f32(c0, c1);
    const float32x4_t p2 = vtrn1q_f32(c2, c3);
    const float32x4_t p3 = vtrn2q_f32(c2, c3);
    out[0]               = vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(p0), vreinterpretq_f64_f32(p2)));
    out[1]               = vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(p1), vreinterpretq_f64_f32(p3)));
    out[2]               = vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(p0), vreinterpretq_f64_f32(p2)));
    out[3]               = vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(p1), vreinterpretq_f64_f32(p3)));
}

static inline void mcd_filter_r2c_neon(float32x4_t* r, float32x4_t* im, float32x4_t gf, int32_t idx, bool zm,
                                       int32_t ft, const struct McdDftCtx* ctx) {
    const float32x4_t eps  = vdupq_n_f32(MCD_NEON_DFT_EPS);
    const float32x4_t zero = vdupq_n_f32(0.0f);
    const float32x4_t one  = vdupq_n_f32(1.0f);
    const float32x4_t vsig = vdupq_n_f32(ctx->r2c_sigma[idx]);
    const float32x4_t wr   = zm ? vmulq_f32(gf, vdupq_n_f32(ctx->r2c_wfre[idx])) : zero;
    const float32x4_t wi   = zm ? vmulq_f32(gf, vdupq_n_f32(ctx->r2c_wfim[idx])) : zero;
    const float32x4_t real = zm ? vsubq_f32(*r, wr) : *r;
    const float32x4_t imag = zm ? vsubq_f32(*im, wi) : *im;
    float32x4_t       mult;

    if (ft == 0) {
        const float32x4_t psd = vaddq_f32(vmulq_f32(real, real), vmulq_f32(imag, imag));
        const float32x4_t num = vsubq_f32(psd, vsig);
        const float32x4_t div = vdivq_f32(num, vaddq_f32(psd, eps));
        mult                  = vbslq_f32(vcgtq_f32(num, zero), div, zero);
    } else if (ft == 2) {
        mult = vsig;
    } else {
        const float32x4_t psd = vaddq_f32(vmulq_f32(real, real), vmulq_f32(imag, imag));
        if (ft == 1) {
            mult = vbslq_f32(vcltq_f32(psd, vsig), zero, one);
        } else if (ft == 3) {
            const uint32x4_t ge = vcgeq_f32(psd, vdupq_n_f32(ctx->pmin_s));
            const uint32x4_t le = vcleq_f32(psd, vdupq_n_f32(ctx->pmax_s));
            mult                = vbslq_f32(vandq_u32(ge, le), vsig, vdupq_n_f32(ctx->sigma2_s));
        } else if (ft == 4) {
            const float32x4_t vpmin = vdupq_n_f32(ctx->pmin_s);
            const float32x4_t vpmax = vdupq_n_f32(ctx->pmax_s);
            const float32x4_t den   = vaddq_f32(vmulq_f32(vaddq_f32(psd, vpmin), vaddq_f32(psd, vpmax)), eps);
            const float32x4_t ratio = vmulq_f32(psd, vdivq_f32(vpmax, den));
            mult                    = vmulq_f32(vsig, vsqrtq_f32(vbslq_f32(vcgtq_f32(ratio, zero), ratio, zero)));
        } else if (ft == 6) {
            const float32x4_t num = vsubq_f32(psd, vsig);
            const float32x4_t div = vdivq_f32(num, vaddq_f32(psd, eps));
            mult = vbslq_f32(vcgtq_f32(num, zero), vsqrtq_f32(vbslq_f32(vcgtq_f32(div, zero), div, zero)), zero);
        } else if (ft == 5) {
            float num_a[4], den_a[4], out_a[4];
            vst1q_f32(num_a, vsubq_f32(psd, vsig));
            vst1q_f32(den_a, vaddq_f32(psd, eps));
            for (int lane = 0; lane < 4; ++lane) {
                out_a[lane] = (num_a[lane] > 0.0f) ? powf(num_a[lane] / den_a[lane], ctx->pmin_s) : 0.0f;
            }
            mult = vld1q_f32(out_a);
        } else {
            mult = one;
        }
    }
    *r  = zm ? vaddq_f32(vmulq_f32(real, mult), wr) : vmulq_f32(real, mult);
    *im = zm ? vaddq_f32(vmulq_f32(imag, mult), wi) : vmulq_f32(imag, mult);
}

static void mcd_dfttest_group_r2c_neon(const struct McdDftCtx* ctx, const float* pad_ring, uint32_t pad_pitch,
                                       int32_t bx, int32_t by, bool ring_wrap, int32_t off_x, int32_t off_y,
                                       uint32_t active, uint32_t w, uint32_t y_start, uint32_t y_end, float* acc_ring,
                                       uint32_t acc_pitch, bool pad_coords) {
    const int32_t st = ctx->step;
    float32x4_t   col_re[MCD_DFT_HALF][MCD_DFT_N];
    float32x4_t   col_im[MCD_DFT_HALF][MCD_DFT_N];
    float32x4_t   dc = vdupq_n_f32(0.0f);

    for (uint32_t y = 0; y < MCD_DFT_N; ++y) {
        const uint32_t ry   = ring_wrap ? (((uint32_t)(by + (int32_t)y)) & 15u) : (uint32_t)(by + (int32_t)y);
        const float*   prow = pad_ring + (size_t)ry * pad_pitch + bx;
        const float*   wrow = ctx->win + y * MCD_DFT_N;
        float32x4_t    in[MCD_DFT_N], r[MCD_DFT_HALF], im[MCD_DFT_HALF];
        if (st == 4 && active == MCD_NEON_DFT_LANES) {
            for (uint32_t q = 0; q < 4u; ++q) {
                const uint32_t      x = q * 4u;
                const float32x4x4_t d = vld4q_f32(prow + x);
                in[x + 0u]            = vmulq_f32(d.val[0], vdupq_n_f32(wrow[x + 0u]));
                in[x + 1u]            = vmulq_f32(d.val[1], vdupq_n_f32(wrow[x + 1u]));
                in[x + 2u]            = vmulq_f32(d.val[2], vdupq_n_f32(wrow[x + 2u]));
                in[x + 3u]            = vmulq_f32(d.val[3], vdupq_n_f32(wrow[x + 3u]));
            }
        } else {
            for (uint32_t x = 0; x < MCD_DFT_N; ++x) {
                const float* p      = prow + x;
                const float  arr[4] = {p[0], p[st], p[2 * st], p[3 * st]};
                in[x]               = vmulq_f32(vld1q_f32(arr), vdupq_n_f32(wrow[x]));
            }
        }
        mcd_neon_rdft16(in, r, im);
        dc = vaddq_f32(dc, r[0]);
        for (uint32_t kx = 0; kx < MCD_DFT_HALF; ++kx) {
            col_re[kx][y] = r[kx];
            col_im[kx][y] = im[kx];
        }
    }

    const bool        zm = ctx->zmean && (ctx->wfre[0] != 0.0f);
    const int32_t     ft = ctx->filter_type;
    const float32x4_t gf = zm ? vdivq_f32(dc, vdupq_n_f32(ctx->wfre[0])) : vdupq_n_f32(0.0f);

    for (uint32_t kx = 0; kx < MCD_DFT_HALF; ++kx) {
        const int32_t base = (int32_t)(kx * MCD_DFT_N);
        if (kx == 0u || kx == 8u) {
            float32x4_t a[MCD_DFT_HALF], b[MCD_DFT_HALF];
            mcd_neon_rdft16(col_re[kx], a, b);
            if (!ctx->bypass) {
                for (uint32_t ky = 0; ky < MCD_DFT_HALF; ++ky) {
                    mcd_filter_r2c_neon(&a[ky], &b[ky], gf, base + (int32_t)ky, zm, ft, ctx);
                }
            }
            mcd_neon_irdft16(a, b, col_re[kx]);
            const float32x4_t z = vdupq_n_f32(0.0f);
            for (uint32_t y = 0; y < MCD_DFT_N; ++y) {
                col_im[kx][y] = z;
            }
        } else {
            mcd_neon_dft16_c(col_re[kx], col_im[kx], 0);
            if (!ctx->bypass) {
                for (uint32_t ky = 0; ky < MCD_DFT_N; ++ky) {
                    mcd_filter_r2c_neon(&col_re[kx][ky], &col_im[kx][ky], gf, base + (int32_t)ky, zm, ft, ctx);
                }
            }
            mcd_neon_dft16_c(col_re[kx], col_im[kx], 1);
        }
    }

    const int32_t ox0        = pad_coords ? bx : (bx - off_x);
    const bool    fast_store = (st == 4) &&
        (pad_coords || (ox0 >= 0 && ox0 + (int32_t)(4u * (active - 1u) + MCD_DFT_N) <= (int32_t)w));

    for (uint32_t y = 0; y < MCD_DFT_N; ++y) {
        const int32_t oy = by + (int32_t)y - off_y;
        if (!pad_coords && (oy < (int32_t)y_start || oy >= (int32_t)y_end)) {
            continue;
        }
        float32x4_t rr[MCD_DFT_HALF], ii[MCD_DFT_HALF], out[MCD_DFT_N];
        for (uint32_t kx = 0; kx < MCD_DFT_HALF; ++kx) {
            rr[kx] = col_re[kx][y];
            ii[kx] = col_im[kx][y];
        }
        mcd_neon_irdft16(rr, ii, out);
        const float*   wrow = ctx->win + y * MCD_DFT_N;
        const uint32_t ay   = ring_wrap ? (((uint32_t)(by + (int32_t)y)) & 15u) : (uint32_t)oy;
        float*         ar   = acc_ring + (size_t)ay * acc_pitch;

        if (fast_store) {
            float32x4_t q0[4], q1[4], q2[4], q3[4];
            mcd_transpose4x4_neon(vmulq_f32(out[0], vdupq_n_f32(wrow[0])),
                                  vmulq_f32(out[1], vdupq_n_f32(wrow[1])),
                                  vmulq_f32(out[2], vdupq_n_f32(wrow[2])),
                                  vmulq_f32(out[3], vdupq_n_f32(wrow[3])),
                                  q0);
            mcd_transpose4x4_neon(vmulq_f32(out[4], vdupq_n_f32(wrow[4])),
                                  vmulq_f32(out[5], vdupq_n_f32(wrow[5])),
                                  vmulq_f32(out[6], vdupq_n_f32(wrow[6])),
                                  vmulq_f32(out[7], vdupq_n_f32(wrow[7])),
                                  q1);
            mcd_transpose4x4_neon(vmulq_f32(out[8], vdupq_n_f32(wrow[8])),
                                  vmulq_f32(out[9], vdupq_n_f32(wrow[9])),
                                  vmulq_f32(out[10], vdupq_n_f32(wrow[10])),
                                  vmulq_f32(out[11], vdupq_n_f32(wrow[11])),
                                  q2);
            mcd_transpose4x4_neon(vmulq_f32(out[12], vdupq_n_f32(wrow[12])),
                                  vmulq_f32(out[13], vdupq_n_f32(wrow[13])),
                                  vmulq_f32(out[14], vdupq_n_f32(wrow[14])),
                                  vmulq_f32(out[15], vdupq_n_f32(wrow[15])),
                                  q3);
            for (uint32_t b = 0; b < active; ++b) {
                float* dst = ar + ox0 + 4u * b;
                vst1q_f32(dst + 0, vaddq_f32(vld1q_f32(dst + 0), q0[b]));
                vst1q_f32(dst + 4, vaddq_f32(vld1q_f32(dst + 4), q1[b]));
                vst1q_f32(dst + 8, vaddq_f32(vld1q_f32(dst + 8), q2[b]));
                vst1q_f32(dst + 12, vaddq_f32(vld1q_f32(dst + 12), q3[b]));
            }
        } else {
            float rows[MCD_DFT_N][MCD_NEON_DFT_LANES];
            for (uint32_t x = 0; x < MCD_DFT_N; ++x) {
                vst1q_f32(rows[x], vmulq_f32(out[x], vdupq_n_f32(wrow[x])));
            }
            for (uint32_t b = 0; b < active; ++b) {
                const int32_t obx = bx + st * (int32_t)b;
                if (pad_coords) {
                    float* dst = ar + obx;
                    for (uint32_t x = 0; x < MCD_DFT_N; ++x) {
                        dst[x] += rows[x][b];
                    }
                } else {
                    for (uint32_t x = 0; x < MCD_DFT_N; ++x) {
                        const int32_t ox = obx + (int32_t)x - off_x;
                        if (ox >= 0 && ox < (int32_t)w) {
                            ar[ox] += rows[x][b];
                        }
                    }
                }
            }
        }
    }
}

static inline int32_t mcd_dft_f2i_neon(float a, float oscale, uint32_t pmax) {
    const float f = a * oscale + 0.5f;
    if (!(f > 0.0f)) {
        return 0;
    }
    const float fpmax = (float)pmax;
    if (f >= fpmax) {
        return (int32_t)pmax;
    }
    return (int32_t)f;
}

void svt_mcd_simd_dft_store_band_neon(McdPlane* dst, const float* acc, uint32_t w, uint32_t y_start, uint32_t y_end,
                                      float oscale, uint32_t pmax) {
    const float32x4_t voscale = vdupq_n_f32(oscale);
    const float32x4_t vhalf   = vdupq_n_f32(0.5f);
    const float32x4_t fzero   = vdupq_n_f32(0.0f);
    const float32x4_t fpmax   = vdupq_n_f32((float)pmax);
    if (dst->highbd) {
        uint16_t* d = (uint16_t*)dst->data;
        for (uint32_t y = y_start; y < y_end; ++y) {
            uint16_t*    dr = d + (size_t)y * dst->stride;
            const float* ar = acc + (size_t)y * w;
            uint32_t     x  = 0;
            for (; x + 4u <= w; x += 4u) {
                const float32x4_t f  = vminnmq_f32(
                    vmaxnmq_f32(vaddq_f32(vmulq_f32(vld1q_f32(ar + x), voscale), vhalf), fzero), fpmax);
                const int32x4_t   iv = vcvtq_s32_f32(f);
                vst1_u16(dr + x, vmovn_u32(vreinterpretq_u32_s32(iv)));
            }
            for (; x < w; ++x) {
                dr[x] = (uint16_t)mcd_dft_f2i_neon(ar[x], oscale, pmax);
            }
        }
    } else {
        uint8_t* d = (uint8_t*)dst->data;
        for (uint32_t y = y_start; y < y_end; ++y) {
            uint8_t*     dr = d + (size_t)y * dst->stride;
            const float* ar = acc + (size_t)y * w;
            uint32_t     x  = 0;
            for (; x + 8u <= w; x += 8u) {
                const float32x4_t f0  = vminnmq_f32(
                    vmaxnmq_f32(vaddq_f32(vmulq_f32(vld1q_f32(ar + x), voscale), vhalf), fzero), fpmax);
                const float32x4_t f1  = vminnmq_f32(
                    vmaxnmq_f32(vaddq_f32(vmulq_f32(vld1q_f32(ar + x + 4u), voscale), vhalf), fzero), fpmax);
                const int32x4_t   iv0 = vcvtq_s32_f32(f0);
                const int32x4_t   iv1 = vcvtq_s32_f32(f1);
                const uint16x8_t  p16 = vcombine_u16(vmovn_u32(vreinterpretq_u32_s32(iv0)),
                                                     vmovn_u32(vreinterpretq_u32_s32(iv1)));
                vst1_u8(dr + x, vmovn_u16(p16));
            }
            for (; x < w; ++x) {
                dr[x] = (uint8_t)mcd_dft_f2i_neon(ar[x], oscale, pmax);
            }
        }
    }
}

void svt_mcd_simd_dft_store_merge_band_neon(McdPlane* dst, const McdPlane* src, const float* acc,
                                            const uint16_t* mask_lut, uint32_t w, uint32_t y_start, uint32_t y_end,
                                            float oscale, uint32_t pmax, uint32_t bitdepth) {
    const float32x4_t voscale = vdupq_n_f32(oscale);
    const float32x4_t vhalf_f = vdupq_n_f32(0.5f);
    const float32x4_t fzero   = vdupq_n_f32(0.0f);
    const float32x4_t fpmax   = vdupq_n_f32((float)pmax);
    const uint32x4_t  vpmaxu  = vdupq_n_u32(pmax);
    const uint32x4_t  vhalf_u = vdupq_n_u32(pmax >> 1);
    const uint32x4_t  v1u     = vdupq_n_u32(1);
    const int32x4_t   vnegbd  = vdupq_n_s32(-(int32_t)bitdepth);
    const uint32_t    half    = pmax >> 1;
    if (dst->highbd) {
        for (uint32_t y = y_start; y < y_end; ++y) {
            const uint16_t* sr = (const uint16_t*)src->data + (size_t)y * src->stride;
            uint16_t*       dr = (uint16_t*)dst->data + (size_t)y * dst->stride;
            const float*    ar = acc + (size_t)y * w;
            uint32_t        x  = 0;
            for (; x + 4u <= w; x += 4u) {
                const float32x4_t f  = vminnmq_f32(
                    vmaxnmq_f32(vaddq_f32(vmulq_f32(vld1q_f32(ar + x), voscale), vhalf_f), fzero), fpmax);
                const uint32x4_t  fv = vreinterpretq_u32_s32(vcvtq_s32_f32(f));
                const uint32x4_t  sv = vminq_u32(vmovl_u16(vld1_u16(sr + x)), vpmaxu);
                uint32_t          idx[4];
                vst1q_u32(idx, sv);
                const uint32_t   ma[4] = {mask_lut[idx[0]], mask_lut[idx[1]], mask_lut[idx[2]], mask_lut[idx[3]]};
                const uint32x4_t m     = vld1q_u32(ma);
                const uint32x4_t num   = vaddq_u32(
                    vaddq_u32(vmulq_u32(fv, vsubq_u32(vpmaxu, m)), vmulq_u32(sv, m)), vhalf_u);
                const uint32x4_t iv = vminq_u32(
                    vshlq_u32(vaddq_u32(vaddq_u32(num, v1u), vshlq_u32(num, vnegbd)), vnegbd), vpmaxu);
                vst1_u16(dr + x, vmovn_u32(iv));
            }
            for (; x < w; ++x) {
                const uint32_t fv  = (uint32_t)mcd_dft_f2i_neon(ar[x], oscale, pmax);
                const uint32_t sv  = sr[x] <= pmax ? sr[x] : pmax;
                const uint32_t m   = mask_lut[sv];
                const uint32_t num = fv * (pmax - m) + sv * m + half;
                const uint32_t iv  = (num + 1u + (num >> bitdepth)) >> bitdepth;
                dr[x]              = (uint16_t)(iv > pmax ? pmax : iv);
            }
        }
    } else {
        for (uint32_t y = y_start; y < y_end; ++y) {
            const uint8_t* sr = (const uint8_t*)src->data + (size_t)y * src->stride;
            uint8_t*       dr = (uint8_t*)dst->data + (size_t)y * dst->stride;
            const float*   ar = acc + (size_t)y * w;
            uint32_t       x  = 0;
            for (; x + 4u <= w; x += 4u) {
                const float32x4_t f  = vminnmq_f32(
                    vmaxnmq_f32(vaddq_f32(vmulq_f32(vld1q_f32(ar + x), voscale), vhalf_f), fzero), fpmax);
                const uint32x4_t  fv = vreinterpretq_u32_s32(vcvtq_s32_f32(f));
                const uint32_t    sa[4] = {sr[x], sr[x + 1u], sr[x + 2u], sr[x + 3u]};
                const uint32x4_t  sv    = vld1q_u32(sa);
                const uint32_t    ma[4] = {mask_lut[sa[0]], mask_lut[sa[1]], mask_lut[sa[2]], mask_lut[sa[3]]};
                const uint32x4_t  m     = vld1q_u32(ma);
                const uint32x4_t  num   = vaddq_u32(
                    vaddq_u32(vmulq_u32(fv, vsubq_u32(vpmaxu, m)), vmulq_u32(sv, m)), vhalf_u);
                const uint32x4_t iv = vminq_u32(
                    vshlq_u32(vaddq_u32(vaddq_u32(num, v1u), vshlq_u32(num, vnegbd)), vnegbd), vpmaxu);
                const uint16x4_t p16 = vmovn_u32(iv);
                const uint8x8_t  p8  = vmovn_u16(vcombine_u16(p16, p16));
                dr[x + 0u]           = vget_lane_u8(p8, 0);
                dr[x + 1u]           = vget_lane_u8(p8, 1);
                dr[x + 2u]           = vget_lane_u8(p8, 2);
                dr[x + 3u]           = vget_lane_u8(p8, 3);
            }
            for (; x < w; ++x) {
                const uint32_t fv  = (uint32_t)mcd_dft_f2i_neon(ar[x], oscale, pmax);
                const uint32_t sv  = sr[x];
                const uint32_t m   = mask_lut[sv];
                const uint32_t num = fv * (pmax - m) + sv * m + half;
                const uint32_t iv  = (num + 1u + (num >> bitdepth)) >> bitdepth;
                dr[x]              = (uint8_t)(iv > pmax ? pmax : iv);
            }
        }
    }
}

static void mcd_dft_flush_row_neon(const McdPlane* src, McdPlane* dst, const float* arow, uint32_t oy, uint32_t w,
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
        svt_mcd_simd_dft_store_merge_band_neon(&drow, &srow, arow, mask_lut, w, 0u, 1u, oscale, pmax, bitdepth);
    } else {
        svt_mcd_simd_dft_store_band_neon(&drow, arow, w, 0u, 1u, oscale, pmax);
    }
}

int svt_mcd_simd_dfttest_stream_band_neon(const struct McdDftCtx* ctx, const McdPlane* src, McdPlane* dst,
                                          uint32_t bitdepth, uint32_t y_start, uint32_t y_end, const uint16_t* mask_lut,
                                          struct McdDftScratch* sc) {
    if (!ctx || !src || !dst || !src->data || !dst->data || dst->data == src->data) {
        return MCD_ERR_PARAM;
    }
    if (ctx->sbsize != MCD_DFT_N) {
        return svt_mcd_simd_dfttest_stream_band_c(ctx, src, dst, bitdepth, y_start, y_end, mask_lut, sc);
    }
    const uint32_t w         = src->w;
    const uint32_t h         = src->h;
    const int32_t  st        = ctx->step;
    const uint32_t margin    = (uint32_t)(((MCD_DFT_N - st) > st) ? (MCD_DFT_N - st) : st);
    const uint32_t rem_w     = w % MCD_DFT_N;
    const uint32_t rem_h     = h % MCD_DFT_N;
    const uint32_t pw        = w + (rem_w ? MCD_DFT_N - rem_w : 0u) + 2u * margin;
    const uint32_t ph        = h + (rem_h ? MCD_DFT_N - rem_h : 0u) + 2u * margin;
    const uint32_t pdw       = pw + (uint32_t)st * (MCD_NEON_DFT_LANES - 1u);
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

    const int32_t  min_by = (int32_t)y_start + off_y - (MCD_DFT_N - 1);
    const uint32_t by_lo  = (min_by <= 0) ? 0u : (uint32_t)(((min_by + st - 1) / st) * st);
    const uint32_t by_hi  = (uint32_t)((int32_t)y_end + off_y);
    uint32_t       next_y = by_lo;
    uint32_t       by     = by_lo;

    memset(acc_ring, 0, acc_floats * sizeof(float));

    for (; by < by_hi && by + MCD_DFT_N <= ph; by += (uint32_t)st) {
        for (; next_y < by + MCD_DFT_N; ++next_y) {
            const uint32_t    sy   = (uint32_t)mcd_dft_mirror((int32_t)next_y - off_y, h);
            float*            prow = pad_ring + (size_t)(next_y & 15u) * pad_pitch;
            const size_t      srow = (size_t)sy * src->stride;
            const uint32_t    ux0  = (uint32_t)off_x;
            const float32x4_t visc = vdupq_n_f32(iscale);
            if (src->highbd) {
                const uint16_t* s = (const uint16_t*)src->data + srow;
                for (uint32_t x = 0; x < ux0; ++x) prow[x] = (float)s[(uint32_t)xmap[x]] * iscale;
                uint32_t x = 0;
                for (; x + 8u <= w; x += 8u) {
                    const uint16x8_t raw = vld1q_u16(s + x);
                    vst1q_f32(prow + ux0 + x, vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(raw))), visc));
                    vst1q_f32(prow + ux0 + x + 4u, vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(raw))), visc));
                }
                for (; x < w; ++x) prow[ux0 + x] = (float)s[x] * iscale;
                for (uint32_t px = ux0 + w; px < pdw; ++px) prow[px] = (float)s[(uint32_t)xmap[px]] * iscale;
            } else {
                const uint8_t* s = (const uint8_t*)src->data + srow;
                for (uint32_t x = 0; x < ux0; ++x) prow[x] = (float)s[(uint32_t)xmap[x]] * iscale;
                uint32_t x = 0;
                for (; x + 8u <= w; x += 8u) {
                    const uint16x8_t u16 = vmovl_u8(vld1_u8(s + x));
                    vst1q_f32(prow + ux0 + x, vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16))), visc));
                    vst1q_f32(prow + ux0 + x + 4u, vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(u16))), visc));
                }
                for (; x < w; ++x) prow[ux0 + x] = (float)s[x] * iscale;
                for (uint32_t px = ux0 + w; px < pdw; ++px) prow[px] = (float)s[(uint32_t)xmap[px]] * iscale;
            }
        }
        for (uint32_t bx = 0; bx + MCD_DFT_N <= pw;) {
            uint32_t active = 0;
            while (active < MCD_NEON_DFT_LANES && bx + (uint32_t)st * active + MCD_DFT_N <= pw) {
                ++active;
            }
            mcd_dfttest_group_r2c_neon(ctx,
                                       pad_ring,
                                       pad_pitch,
                                       (int32_t)bx,
                                       (int32_t)by,
                                       true,
                                       off_x,
                                       off_y,
                                       active,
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
                mcd_dft_flush_row_neon(src, dst, arow + off_x, (uint32_t)oy, w, oscale, pmax, bitdepth, mask_lut);
            }
            memset(arow, 0, (size_t)pw * sizeof(float));
        }
    }
    for (uint32_t y = by; y < by_hi && y < ph; ++y) {
        const int32_t oy = (int32_t)y - off_y;
        if (oy >= (int32_t)y_start && oy < (int32_t)y_end) {
            const float* arow = acc_ring + (size_t)(y & 15u) * acc_pitch;
            mcd_dft_flush_row_neon(src, dst, arow + off_x, (uint32_t)oy, w, oscale, pmax, bitdepth, mask_lut);
        }
    }

    if (own_sc) {
        svt_mcd_dft_scratch_release(ctx, sc);
    }
    return MCD_SUCCESS;
}

int svt_mcd_simd_dfttest_plane_with_ctx_neon(const struct McdDftCtx* ctx, const McdPlane* src, McdPlane* dst,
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

    return svt_mcd_simd_dfttest_stream_band_neon(ctx, src, dst, bitdepth, 0u, h, NULL, NULL);
}
