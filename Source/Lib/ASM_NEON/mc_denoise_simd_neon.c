/*
 * Copyright (c) 2026, Uranite
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */
// NEON fetch and mask_merge; scalar mc_denoise_*.c is the oracle

#include <arm_neon.h>
#if defined(_WIN32) && !defined(_CRT_SECURE_NO_WARNINGS)
#define _CRT_SECURE_NO_WARNINGS
#endif
#include <stdlib.h>
#include <string.h>

#include "mc_denoise.h"
#include "mc_denoise_simd.h"
#include "mc_denoise_dfttest_ctx.h"
#include "common_dsp_rtcd.h"

void svt_mcd_simd_fetch_u8_row_neon(const uint8_t* row, uint16_t* dst, uint32_t w) {
    uint32_t x = 0;
    for (; x + 16u <= w; x += 16u) {
        const uint8x16_t v = vld1q_u8(row + x);
        vst1q_u16(dst + x, vmovl_u8(vget_low_u8(v)));
        vst1q_u16(dst + x + 8u, vmovl_high_u8(v));
    }
    for (; x + 8u <= w; x += 8u) {
        vst1q_u16(dst + x, vmovl_u8(vld1_u8(row + x)));
    }
    for (; x < w; ++x) {
        dst[x] = (uint16_t)row[x];
    }
}

static void mcd_merge_mask_row128_neon(const McdPlane* yl, uint32_t ly, uint32_t* dst, const uint16_t* lut,
                                       uint32_t pmax, bool pad_edges) {
    if (yl->highbd) {
        const uint16_t* row = (const uint16_t*)yl->data + (size_t)ly * yl->stride;
        for (uint32_t x = 0; x < yl->w; ++x) {
            const uint32_t yv = row[x];
            dst[x]            = (uint32_t)lut[yv <= pmax ? yv : pmax];
        }
    } else {
        const uint8_t* row = (const uint8_t*)yl->data + (size_t)ly * yl->stride;
        for (uint32_t x = 0; x < yl->w; ++x) {
            const uint32_t yv = row[x];
            dst[x]            = (uint32_t)lut[yv <= pmax ? yv : pmax];
        }
    }
    if (pad_edges && yl->w > 0u) {
        dst[-1]        = dst[0];
        dst[yl->w]     = dst[yl->w - 1u];
        dst[yl->w + 1] = dst[yl->w - 1u];
    }
}

static inline uint32x4_t mcd_h3_row128_neon_fast(const uint32_t* mrow, uint32_t x) {
    const uint32x4x2_t d  = vld2q_u32(mrow + 2u * x);
    const uint32x4_t   gc = d.val[0];
    const uint32x4_t   gr = d.val[1];
    const uint32x4_t   gl = vextq_u32(vdupq_n_u32(mrow[(ptrdiff_t)(2u * x) - 1]), gr, 3);
    return vaddq_u32(vaddq_u32(gl, vshlq_n_u32(gc, 1)), gr);
}

static inline uint32x4_t mcd_blend_pix128_neon(const uint8_t* srow, const uint8_t* frow, uint32_t x, uint32x4_t m,
                                               uint32x4_t inv_m, uint32x4_t vpmax, uint32x4_t vhalf, uint32x4_t v1u,
                                               int32x4_t vnegbd, bool highbd) {
    uint32x4_t sv, fv;
    if (highbd) {
        sv = vminq_u32(vmovl_u16(vld1_u16((const uint16_t*)srow + x)), vpmax);
        fv = vminq_u32(vmovl_u16(vld1_u16((const uint16_t*)frow + x)), vpmax);
    } else {
        uint32_t sr, fr;
        memcpy(&sr, srow + x, sizeof(sr));
        memcpy(&fr, frow + x, sizeof(fr));
        sv = vmovl_u16(vget_low_u16(vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(sr)))));
        fv = vmovl_u16(vget_low_u16(vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(fr)))));
    }
    const uint32x4_t num = vaddq_u32(vaddq_u32(vmulq_u32(fv, inv_m), vmulq_u32(sv, m)), vhalf);
    const uint32x4_t iv  = vshlq_u32(vaddq_u32(vaddq_u32(num, v1u), vshlq_u32(num, vnegbd)), vnegbd);
    return vminq_u32(iv, vpmax);
}

static inline void mcd_store_pix128_neon(uint8_t* orow, uint32_t x, uint32x4_t iv, bool highbd) {
    if (highbd) {
        vst1_u16((uint16_t*)orow + x, vmovn_u32(iv));
    } else {
        const uint16x4_t p16  = vmovn_u32(iv);
        const uint8x8_t  p8   = vmovn_u16(vcombine_u16(p16, p16));
        const uint32_t   out4 = vget_lane_u32(vreinterpret_u32_u8(p8), 0);
        memcpy(orow + x, &out4, sizeof(out4));
    }
}

static void mcd_neon_merge_luma128(const McdPlane* s, const McdPlane* f, McdPlane* o, const McdPlane* yl,
                                   uint32_t* mrow, const uint16_t* lut, uint32_t pmax, uint32_t bitdepth) {
    const uint32x4_t vpmax  = vdupq_n_u32(pmax);
    const uint32x4_t vhalf  = vdupq_n_u32(pmax >> 1);
    const uint32x4_t v1u    = vdupq_n_u32(1);
    const int32x4_t  vnegbd = vdupq_n_s32(-(int32_t)bitdepth);
    const size_t     esz    = s->highbd ? 2u : 1u;

    for (uint32_t y = 0; y < s->h; y++) {
        const uint8_t* srow = (const uint8_t*)s->data + (size_t)y * s->stride * esz;
        const uint8_t* frow = (const uint8_t*)f->data + (size_t)y * f->stride * esz;
        uint8_t*       orow = (uint8_t*)o->data + (size_t)y * o->stride * esz;
        mcd_merge_mask_row128_neon(yl, y, mrow, lut, pmax, false);

        uint32_t x = 0;
        for (; x + 4u <= s->w; x += 4u) {
            const uint32x4_t m     = vld1q_u32(mrow + x);
            const uint32x4_t inv_m = vsubq_u32(vpmax, m);
            const uint32x4_t iv = mcd_blend_pix128_neon(srow, frow, x, m, inv_m, vpmax, vhalf, v1u, vnegbd, s->highbd);
            mcd_store_pix128_neon(orow, x, iv, s->highbd);
        }
        for (; x < s->w; x++) {
            const uint32_t m = mcd_merge_mask_u(yl, x, y, lut, pmax);
            mcd_merge_pix_u(s, f, o, x, y, m, pmax, bitdepth);
        }
    }
}

static void mcd_neon_merge_chroma_pair128(const McdPlane* su, const McdPlane* fu, McdPlane* ou, const McdPlane* sv,
                                          const McdPlane* fv, McdPlane* ov, const McdPlane* yl, uint32_t* mrows_base,
                                          uint32_t row_stride, const uint16_t* lut, uint32_t pmax, uint32_t bitdepth,
                                          uint32_t chroma_loc) {
    const uint32x4_t vpmax   = vdupq_n_u32(pmax);
    const uint32x4_t vhalf   = vdupq_n_u32(pmax >> 1);
    const uint32x4_t v1u     = vdupq_n_u32(1);
    const uint32x4_t v8u     = vdupq_n_u32(8);
    const uint32x4_t v16u    = vdupq_n_u32(16);
    const int32x4_t  vnegbd  = vdupq_n_s32(-(int32_t)bitdepth);
    const uint32_t   lhm1    = yl->h - 1u;
    const size_t     esz     = su->highbd ? 2u : 1u;
    const uint32_t   vec_end = (yl->w >= 8u && su->w >= 4u) ? ((yl->w - 8u) / 2u + 1u) : 0u;

    uint32_t* slot_ptr[4] = {
        mrows_base + 1u,
        mrows_base + row_stride + 1u,
        mrows_base + 2u * row_stride + 1u,
        mrows_base + 3u * row_stride + 1u,
    };
    uint32_t cached_ly[4] = {UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX};

    for (uint32_t y = 0; y < su->h; y++) {
        const uint32_t twoy  = 2u * y;
        const uint32_t ly[4] = {
            (twoy > 0u) ? ((twoy - 1u < lhm1) ? (twoy - 1u) : lhm1) : 0u,
            (twoy < lhm1) ? twoy : lhm1,
            (twoy + 1u < lhm1) ? (twoy + 1u) : lhm1,
            (twoy + 2u < lhm1) ? (twoy + 2u) : lhm1,
        };
        const uint32_t  need_rows = (chroma_loc == 2u) ? 3u : 4u;
        const uint32_t* mr[4]     = {NULL, NULL, NULL, NULL};

        for (uint32_t k = 0; k < need_rows; ++k) {
            uint32_t found = UINT32_MAX;
            for (uint32_t s = 0; s < 4u; ++s) {
                if (cached_ly[s] == ly[k]) {
                    found = s;
                    break;
                }
            }
            if (found != UINT32_MAX) {
                mr[k] = slot_ptr[found];
            }
        }
        for (uint32_t k = 0; k < need_rows; ++k) {
            if (!mr[k]) {
                uint32_t evict = 0u;
                for (uint32_t s = 0; s < 4u; ++s) {
                    bool in_use = false;
                    for (uint32_t j = 0; j < need_rows; ++j) {
                        if (cached_ly[s] == ly[j]) {
                            in_use = true;
                            break;
                        }
                    }
                    if (!in_use) {
                        evict = s;
                        break;
                    }
                }
                mcd_merge_mask_row128_neon(yl, ly[k], slot_ptr[evict], lut, pmax, true);
                cached_ly[evict] = ly[k];
                mr[k]            = slot_ptr[evict];
            }
        }

        const uint8_t* surow = (const uint8_t*)su->data + (size_t)y * su->stride * esz;
        const uint8_t* furow = (const uint8_t*)fu->data + (size_t)y * fu->stride * esz;
        uint8_t*       ourow = (uint8_t*)ou->data + (size_t)y * ou->stride * esz;
        const uint8_t* svrow = (const uint8_t*)sv->data + (size_t)y * sv->stride * esz;
        const uint8_t* fvrow = (const uint8_t*)fv->data + (size_t)y * fv->stride * esz;
        uint8_t*       ovrow = (uint8_t*)ov->data + (size_t)y * ov->stride * esz;

        uint32_t x = 0;
        for (; x + 4u <= su->w && x < vec_end; x += 4u) {
            const uint32x4_t mh0 = mcd_h3_row128_neon_fast(mr[0], x);
            const uint32x4_t mh1 = mcd_h3_row128_neon_fast(mr[1], x);
            const uint32x4_t mh2 = mcd_h3_row128_neon_fast(mr[2], x);
            uint32x4_t       m;
            if (chroma_loc == 2u) {
                const uint32x4_t mv = vaddq_u32(vaddq_u32(mh0, vshlq_n_u32(mh1, 1)), mh2);
                m                   = vshrq_n_u32(vaddq_u32(mv, v8u), 4);
            } else {
                const uint32x4_t mh3  = mcd_h3_row128_neon_fast(mr[3], x);
                const uint32x4_t mid  = vaddq_u32(mh1, mh2);
                const uint32x4_t mid3 = vaddq_u32(mid, vshlq_n_u32(mid, 1));
                const uint32x4_t mv   = vaddq_u32(vaddq_u32(mh0, mid3), mh3);
                m                     = vshrq_n_u32(vaddq_u32(mv, v16u), 5);
            }
            const uint32x4_t inv_m = vsubq_u32(vpmax, m);
            const uint32x4_t iu    = mcd_blend_pix128_neon(
                surow, furow, x, m, inv_m, vpmax, vhalf, v1u, vnegbd, su->highbd);
            const uint32x4_t iv = mcd_blend_pix128_neon(
                svrow, fvrow, x, m, inv_m, vpmax, vhalf, v1u, vnegbd, sv->highbd);
            mcd_store_pix128_neon(ourow, x, iu, ou->highbd);
            mcd_store_pix128_neon(ovrow, x, iv, ov->highbd);
        }
        for (; x < su->w; x++) {
            const uint32_t m = mcd_merge_chroma_u(yl, x, y, 1u, 1u, lut, pmax, chroma_loc);
            mcd_merge_pix_u(su, fu, ou, x, y, m, pmax, bitdepth);
            mcd_merge_pix_u(sv, fv, ov, x, y, m, pmax, bitdepth);
        }
    }
}

int svt_mcd_simd_mask_merge_neon(const McdPlane* src_planes, const McdPlane* filt_planes, McdPlane* out_planes,
                                 uint32_t n_planes, uint32_t x_ss, uint32_t y_ss, uint32_t bitdepth, bool full_range,
                                 uint32_t chroma_loc) {
    if (n_planes != 1 && n_planes != 3) {
        return MCD_ERR_PARAM;
    }
    if (n_planes == 3 && !((x_ss == 1 && y_ss == 1) || (x_ss == 0 && y_ss == 0))) {
        return MCD_ERR_PARAM;
    }
    if (bitdepth != 8 && bitdepth != 10 && bitdepth != 12) {
        return MCD_ERR_PARAM;
    }
    for (uint32_t p = 0; p < n_planes; p++) {
        const McdPlane* s = &src_planes[p];
        const McdPlane* f = &filt_planes[p];
        const McdPlane* o = &out_planes[p];
        if (!s->data || !f->data || !o->data || s->w == 0 || s->h == 0 || s->stride < s->w || f->w != s->w ||
            f->h != s->h || f->stride < f->w || o->w != s->w || o->h != s->h || o->stride < o->w ||
            s->highbd != (bitdepth > 8) || f->highbd != s->highbd || o->highbd != s->highbd) {
            return MCD_ERR_PARAM;
        }
    }
    if (n_planes == 3 &&
        (src_planes[1].w != src_planes[2].w || src_planes[1].h != src_planes[2].h ||
         (x_ss == 0 && y_ss == 0 && (src_planes[1].w != src_planes[0].w || src_planes[1].h != src_planes[0].h)))) {
        return MCD_ERR_PARAM;
    }
    const uint32_t pmax = (1u << bitdepth) - 1;
    uint16_t       mask_lut[4096];
    mcd_merge_build_lut(mask_lut, bitdepth, full_range);
    const McdPlane* yl       = &src_planes[0];
    McdPlane        yl_snap  = *yl;
    void*           snap_buf = NULL;
    if (n_planes > 1u && out_planes[0].data == src_planes[0].data) {
        const size_t esz = yl->highbd ? sizeof(uint16_t) : sizeof(uint8_t);
        snap_buf         = malloc((size_t)yl->w * yl->h * esz);
        if (!snap_buf) {
            return MCD_ERR_NOMEM;
        }
        for (uint32_t y = 0; y < yl->h; ++y) {
            memcpy((uint8_t*)snap_buf + (size_t)y * yl->w * esz,
                   (const uint8_t*)yl->data + (size_t)y * yl->stride * esz,
                   (size_t)yl->w * esz);
        }
        yl_snap.data   = snap_buf;
        yl_snap.stride = yl->w;
        yl             = &yl_snap;
    }
    const uint32_t        row_stride = yl->w + 4u;
    const size_t          need_elems = ((n_planes == 3u && y_ss == 1u) ? 4u : 1u) * (size_t)row_stride;
    _Alignas(16) uint32_t stack_rows[4u * 4100u];
    uint32_t*             heap_rows = NULL;
    uint32_t*             mrows     = stack_rows;
    if (need_elems > sizeof(stack_rows) / sizeof(stack_rows[0])) {
        heap_rows = (uint32_t*)malloc(need_elems * sizeof(uint32_t));
        if (!heap_rows) {
            free(snap_buf);
            return MCD_ERR_NOMEM;
        }
        mrows = heap_rows;
    }

    mcd_neon_merge_luma128(&src_planes[0], &filt_planes[0], &out_planes[0], yl, mrows, mask_lut, pmax, bitdepth);
    if (n_planes == 3u) {
        if (x_ss == 0u && y_ss == 0u) {
            mcd_neon_merge_luma128(&src_planes[1], &filt_planes[1], &out_planes[1], yl, mrows, mask_lut, pmax, bitdepth);
            mcd_neon_merge_luma128(&src_planes[2], &filt_planes[2], &out_planes[2], yl, mrows, mask_lut, pmax, bitdepth);
        } else {
            mcd_neon_merge_chroma_pair128(&src_planes[1],
                                          &filt_planes[1],
                                          &out_planes[1],
                                          &src_planes[2],
                                          &filt_planes[2],
                                          &out_planes[2],
                                          yl,
                                          mrows,
                                          row_stride,
                                          mask_lut,
                                          pmax,
                                          bitdepth,
                                          chroma_loc);
        }
    }
    free(heap_rows);
    free(snap_buf);
    return MCD_SUCCESS;
}
