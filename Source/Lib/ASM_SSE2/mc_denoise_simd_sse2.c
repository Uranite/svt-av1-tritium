/*
 * Copyright (c) 2026, Uranite
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */
// compiled -msse2 (Source/Lib/ASM_SSE2/CMakeLists.txt); scalar mc_denoise_*.c is the oracle

#include <emmintrin.h>
#if defined(_WIN32) && !defined(_CRT_SECURE_NO_WARNINGS)
#define _CRT_SECURE_NO_WARNINGS
#endif
#include <stdlib.h>
#include <string.h>

#include "mc_denoise.h"
#include "mc_denoise_simd.h"
#include "mc_denoise_dfttest_ctx.h"
#include "common_dsp_rtcd.h"

static inline __m128i mullo_epi32_sse2(__m128i a, __m128i b) {
    const __m128i p02 = _mm_mul_epu32(a, b);
    const __m128i p13 = _mm_mul_epu32(_mm_srli_si128(a, 4), _mm_srli_si128(b, 4));
    return _mm_unpacklo_epi32(_mm_shuffle_epi32(p02, _MM_SHUFFLE(0, 0, 2, 0)),
                              _mm_shuffle_epi32(p13, _MM_SHUFFLE(0, 0, 2, 0)));
}

static inline __m128i min_epi32_sse2(__m128i a, __m128i b) {
    const __m128i mask = _mm_cmpgt_epi32(a, b);
    return _mm_or_si128(_mm_and_si128(mask, b), _mm_andnot_si128(mask, a));
}

static inline __m128i packus_epi32_sse2(__m128i v) {
    const __m128i bias = _mm_set1_epi32(0x8000);
    const __m128i xorb = _mm_set1_epi16((short)0x8000);
    return _mm_xor_si128(_mm_packs_epi32(_mm_sub_epi32(v, bias), _mm_sub_epi32(v, bias)), xorb);
}

void svt_mcd_simd_fetch_u8_row_sse2(const uint8_t* row, uint16_t* dst, uint32_t w) {
    const __m128i z = _mm_setzero_si128();
    uint32_t      x = 0;
    for (; x + 8u <= w; x += 8u) {
        _mm_storeu_si128((__m128i*)(void*)(dst + x),
                         _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i*)(const void*)(row + x)), z));
    }
    for (; x < w; ++x) {
        dst[x] = (uint16_t)row[x];
    }
}

static void mcd_merge_mask_row128_sse2(const McdPlane* yl, uint32_t ly, uint32_t* dst, const uint16_t* lut,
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

static inline __m128i mcd_h3_row128_fast_sse2(const uint32_t* mrow, uint32_t x) {
    const __m128i d0 = _mm_loadu_si128((const __m128i*)(const void*)(mrow + 2u * x));
    const __m128i d1 = _mm_loadu_si128((const __m128i*)(const void*)(mrow + 2u * x + 4u));
    const __m128i gc = _mm_castps_si128(
        _mm_shuffle_ps(_mm_castsi128_ps(d0), _mm_castsi128_ps(d1), _MM_SHUFFLE(2, 0, 2, 0)));
    const __m128i gr = _mm_castps_si128(
        _mm_shuffle_ps(_mm_castsi128_ps(d0), _mm_castsi128_ps(d1), _MM_SHUFFLE(3, 1, 3, 1)));
    const __m128i m1 = _mm_cvtsi32_si128((int)mrow[(ptrdiff_t)(2u * x) - 1]);
    const __m128i gl = _mm_or_si128(_mm_slli_si128(gr, 4), m1);
    return _mm_add_epi32(_mm_add_epi32(gl, _mm_slli_epi32(gc, 1)), gr);
}

static inline __m128i mcd_blend_pix128_sse2(const uint8_t* srow, const uint8_t* frow, uint32_t x, __m128i m,
                                            __m128i inv_m, __m128i vpmaxi, __m128i vhalf, __m128i v1i, __m128i z,
                                            uint32_t bitdepth, bool highbd) {
    __m128i sv, fv;
    if (highbd) {
        sv = min_epi32_sse2(
            _mm_unpacklo_epi16(_mm_loadl_epi64((const __m128i*)(const void*)((const uint16_t*)srow + x)), z), vpmaxi);
        fv = min_epi32_sse2(
            _mm_unpacklo_epi16(_mm_loadl_epi64((const __m128i*)(const void*)((const uint16_t*)frow + x)), z), vpmaxi);
    } else {
        uint32_t sr, fr;
        memcpy(&sr, srow + x, sizeof(sr));
        memcpy(&fr, frow + x, sizeof(fr));
        sv = _mm_unpacklo_epi16(_mm_unpacklo_epi8(_mm_cvtsi32_si128((int32_t)sr), z), z);
        fv = _mm_unpacklo_epi16(_mm_unpacklo_epi8(_mm_cvtsi32_si128((int32_t)fr), z), z);
    }
    const __m128i num = _mm_add_epi32(_mm_add_epi32(mullo_epi32_sse2(fv, inv_m), mullo_epi32_sse2(sv, m)), vhalf);
    const __m128i iv  = _mm_srli_epi32(_mm_add_epi32(_mm_add_epi32(num, v1i), _mm_srli_epi32(num, (int)bitdepth)),
                                       (int)bitdepth);
    return min_epi32_sse2(iv, vpmaxi);
}

static inline void mcd_store_pix128_sse2(uint8_t* orow, uint32_t x, __m128i iv, bool highbd) {
    if (highbd) {
        _mm_storel_epi64((__m128i*)(void*)((uint16_t*)orow + x), packus_epi32_sse2(iv));
    } else {
        const __m128i  p16  = _mm_packs_epi32(iv, iv);
        const uint32_t out4 = (uint32_t)_mm_cvtsi128_si32(_mm_packus_epi16(p16, p16));
        memcpy(orow + x, &out4, sizeof(out4));
    }
}

static void mcd_merge_luma128_sse2(const McdPlane* s, const McdPlane* f, McdPlane* o, const McdPlane* yl,
                                   uint32_t* mrow, const uint16_t* lut, uint32_t pmax, uint32_t bitdepth) {
    const __m128i z      = _mm_setzero_si128();
    const __m128i vpmaxi = _mm_set1_epi32((int)pmax);
    const __m128i vhalf  = _mm_set1_epi32((int)(pmax >> 1));
    const __m128i v1i    = _mm_set1_epi32(1);
    const size_t  esz    = s->highbd ? 2u : 1u;

    for (uint32_t y = 0; y < s->h; y++) {
        const uint8_t* srow = (const uint8_t*)s->data + (size_t)y * s->stride * esz;
        const uint8_t* frow = (const uint8_t*)f->data + (size_t)y * f->stride * esz;
        uint8_t*       orow = (uint8_t*)o->data + (size_t)y * o->stride * esz;
        mcd_merge_mask_row128_sse2(yl, y, mrow, lut, pmax, false);

        uint32_t x = 0;
        for (; x + 4u <= s->w; x += 4u) {
            const __m128i m     = _mm_loadu_si128((const __m128i*)(const void*)(mrow + x));
            const __m128i inv_m = _mm_sub_epi32(vpmaxi, m);
            const __m128i iv    = mcd_blend_pix128_sse2(
                srow, frow, x, m, inv_m, vpmaxi, vhalf, v1i, z, bitdepth, s->highbd);
            mcd_store_pix128_sse2(orow, x, iv, s->highbd);
        }
        for (; x < s->w; x++) {
            const uint32_t m = mcd_merge_mask_u(yl, x, y, lut, pmax);
            mcd_merge_pix_u(s, f, o, x, y, m, pmax, bitdepth);
        }
    }
}

static void mcd_merge_chroma_pair128_sse2(const McdPlane* su, const McdPlane* fu, McdPlane* ou, const McdPlane* sv,
                                          const McdPlane* fv, McdPlane* ov, const McdPlane* yl, uint32_t* mrows_base,
                                          uint32_t row_stride, const uint16_t* lut, uint32_t pmax, uint32_t bitdepth,
                                          uint32_t chroma_loc) {
    const __m128i  z       = _mm_setzero_si128();
    const __m128i  vpmaxi  = _mm_set1_epi32((int)pmax);
    const __m128i  vhalf   = _mm_set1_epi32((int)(pmax >> 1));
    const __m128i  v1i     = _mm_set1_epi32(1);
    const __m128i  v8i     = _mm_set1_epi32(8);
    const __m128i  v16i    = _mm_set1_epi32(16);
    const uint32_t lhm1    = yl->h - 1u;
    const size_t   esz     = su->highbd ? 2u : 1u;
    const uint32_t vec_end = (yl->w >= 8u && su->w >= 4u) ? ((yl->w - 8u) / 2u + 1u) : 0u;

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
                mcd_merge_mask_row128_sse2(yl, ly[k], slot_ptr[evict], lut, pmax, true);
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
            const __m128i mh0 = mcd_h3_row128_fast_sse2(mr[0], x);
            const __m128i mh1 = mcd_h3_row128_fast_sse2(mr[1], x);
            const __m128i mh2 = mcd_h3_row128_fast_sse2(mr[2], x);
            __m128i       m;
            if (chroma_loc == 2u) {
                const __m128i mv = _mm_add_epi32(_mm_add_epi32(mh0, _mm_slli_epi32(mh1, 1)), mh2);
                m                = _mm_srli_epi32(_mm_add_epi32(mv, v8i), 4);
            } else {
                const __m128i mh3  = mcd_h3_row128_fast_sse2(mr[3], x);
                const __m128i mid  = _mm_add_epi32(mh1, mh2);
                const __m128i mid3 = _mm_add_epi32(mid, _mm_slli_epi32(mid, 1));
                const __m128i mv   = _mm_add_epi32(_mm_add_epi32(mh0, mid3), mh3);
                m                  = _mm_srli_epi32(_mm_add_epi32(mv, v16i), 5);
            }
            const __m128i inv_m = _mm_sub_epi32(vpmaxi, m);
            const __m128i iu    = mcd_blend_pix128_sse2(
                surow, furow, x, m, inv_m, vpmaxi, vhalf, v1i, z, bitdepth, su->highbd);
            const __m128i iv = mcd_blend_pix128_sse2(
                svrow, fvrow, x, m, inv_m, vpmaxi, vhalf, v1i, z, bitdepth, sv->highbd);
            mcd_store_pix128_sse2(ourow, x, iu, ou->highbd);
            mcd_store_pix128_sse2(ovrow, x, iv, ov->highbd);
        }
        for (; x < su->w; x++) {
            const uint32_t m = mcd_merge_chroma_u(yl, x, y, 1u, 1u, lut, pmax, chroma_loc);
            mcd_merge_pix_u(su, fu, ou, x, y, m, pmax, bitdepth);
            mcd_merge_pix_u(sv, fv, ov, x, y, m, pmax, bitdepth);
        }
    }
}

int svt_mcd_simd_mask_merge_sse2(const McdPlane* src_planes, const McdPlane* filt_planes, McdPlane* out_planes,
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

    mcd_merge_luma128_sse2(&src_planes[0], &filt_planes[0], &out_planes[0], yl, mrows, mask_lut, pmax, bitdepth);
    if (n_planes == 3u) {
        if (x_ss == 0u && y_ss == 0u) {
            mcd_merge_luma128_sse2(&src_planes[1], &filt_planes[1], &out_planes[1], yl, mrows, mask_lut, pmax, bitdepth);
            mcd_merge_luma128_sse2(&src_planes[2], &filt_planes[2], &out_planes[2], yl, mrows, mask_lut, pmax, bitdepth);
        } else {
            mcd_merge_chroma_pair128_sse2(&src_planes[1],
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
