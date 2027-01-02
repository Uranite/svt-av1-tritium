/*
 * Copyright (c) 2026, Simulp
 * Copyright (c) 2026, Uranite
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */
// compiled -mavx512f,bw,dq,vl / /arch:AVX512 (Source/Lib/ASM_AVX512/CMakeLists.txt); scalar mc_denoise_*.c is the oracle
// integer kernels bit-identical to scalar (lane-wise int, order-independent); dfttest float lane-wise IEEE, no FMA/reassociation

#include "definitions.h"

#if EN_AVX512_SUPPORT

#include <immintrin.h>
// for the CRT secure-API macros on Windows
#if defined(_WIN32) && !defined(_CRT_SECURE_NO_WARNINGS)
#define _CRT_SECURE_NO_WARNINGS
#endif
#include <stdlib.h>
#include <string.h>

#include "common_dsp_rtcd.h"
#include "mc_denoise.h"
#include "mc_denoise_simd.h"
#include "mc_denoise_dfttest_ctx.h"
#include "svt_threads.h"

void svt_mcd_simd_fetch_u8_row_avx512(const uint8_t* row, uint16_t* dst, uint32_t w) {
    uint32_t x = 0;
    for (; x + 32u <= w; x += 32u) {
        _mm512_storeu_si512((void*)(dst + x),
                            _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(const void*)(row + x))));
    }
    if (x + 16u <= w) {
        _mm256_storeu_si256((__m256i*)(void*)(dst + x),
                            _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(const void*)(row + x))));
        x += 16u;
    }
    for (; x < w; ++x) {
        dst[x] = (uint16_t)row[x];
    }
}

static void mcd_merge_mask_row512(const McdPlane* yl, uint32_t ly, uint32_t* dst, const uint16_t* lut, uint32_t pmax,
                                  bool pad_edges) {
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

static inline __m512i mcd_h3_row512_fast(const uint32_t* mrow, uint32_t x, __m512i idx_even, __m512i idx_odd) {
    const __m512i d0 = _mm512_loadu_si512((const void*)(mrow + 2u * x));
    const __m512i d1 = _mm512_loadu_si512((const void*)(mrow + 2u * x + 16u));
    const __m512i gc = _mm512_permutex2var_epi32(d0, idx_even, d1);
    const __m512i gr = _mm512_permutex2var_epi32(d0, idx_odd, d1);
    const __m512i gl = _mm512_alignr_epi32(gr, _mm512_set1_epi32((int)mrow[(ptrdiff_t)(2u * x) - 1]), 15);
    return _mm512_add_epi32(_mm512_add_epi32(gl, _mm512_slli_epi32(gc, 1)), gr);
}

static inline __m512i mcd_blend_pix512(const uint8_t* srow, const uint8_t* frow, uint32_t x, __m512i m, __m512i inv_m,
                                       __m512i vpmaxi, __m512i vhalf, __m512i v1i, uint32_t bitdepth, bool highbd) {
    __m512i sv, fv;
    if (highbd) {
        sv = _mm512_min_epi32(
            _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(const void*)((const uint16_t*)srow + x))),
            vpmaxi);
        fv = _mm512_min_epi32(
            _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(const void*)((const uint16_t*)frow + x))),
            vpmaxi);
    } else {
        sv = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(const void*)(srow + x)));
        fv = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(const void*)(frow + x)));
    }
    const __m512i num = _mm512_add_epi32(_mm512_add_epi32(_mm512_mullo_epi32(fv, inv_m), _mm512_mullo_epi32(sv, m)),
                                         vhalf);
    const __m512i iv  = _mm512_srli_epi32(
        _mm512_add_epi32(_mm512_add_epi32(num, v1i), _mm512_srli_epi32(num, (int)bitdepth)), (int)bitdepth);
    return _mm512_min_epi32(iv, vpmaxi);
}

static inline void mcd_store_pix512(uint8_t* orow, uint32_t x, __m512i iv, bool highbd) {
    if (highbd) {
        _mm256_storeu_si256((__m256i*)(void*)((uint16_t*)orow + x), _mm512_cvtusepi32_epi16(iv));
    } else {
        _mm_storeu_si128((__m128i*)(void*)(orow + x), _mm512_cvtusepi32_epi8(iv));
    }
}

static void mcd_merge_luma512(const McdPlane* s, const McdPlane* f, McdPlane* o, const McdPlane* yl, uint32_t* mrow,
                              const uint16_t* lut, uint32_t pmax, uint32_t bitdepth) {
    const __m512i vpmaxi = _mm512_set1_epi32((int)pmax);
    const __m512i vhalf  = _mm512_set1_epi32((int)(pmax >> 1));
    const __m512i v1i    = _mm512_set1_epi32(1);
    const size_t  esz    = s->highbd ? 2u : 1u;

    for (uint32_t y = 0; y < s->h; y++) {
        const uint8_t* srow = (const uint8_t*)s->data + (size_t)y * s->stride * esz;
        const uint8_t* frow = (const uint8_t*)f->data + (size_t)y * f->stride * esz;
        uint8_t*       orow = (uint8_t*)o->data + (size_t)y * o->stride * esz;
        mcd_merge_mask_row512(yl, y, mrow, lut, pmax, false);

        uint32_t x = 0;
        for (; x + 16u <= s->w; x += 16u) {
            const __m512i m     = _mm512_loadu_si512((const void*)(mrow + x));
            const __m512i inv_m = _mm512_sub_epi32(vpmaxi, m);
            const __m512i iv    = mcd_blend_pix512(srow, frow, x, m, inv_m, vpmaxi, vhalf, v1i, bitdepth, s->highbd);
            mcd_store_pix512(orow, x, iv, s->highbd);
        }
        for (; x < s->w; x++) {
            const uint32_t m = mcd_merge_mask_u(yl, x, y, lut, pmax);
            mcd_merge_pix_u(s, f, o, x, y, m, pmax, bitdepth);
        }
    }
}

static void mcd_merge_chroma_pair512(const McdPlane* su, const McdPlane* fu, McdPlane* ou, const McdPlane* sv,
                                     const McdPlane* fv, McdPlane* ov, const McdPlane* yl, uint32_t* mrows_base,
                                     uint32_t row_stride, const uint16_t* lut, uint32_t pmax, uint32_t bitdepth,
                                     uint32_t chroma_loc) {
    const __m512i  vpmaxi   = _mm512_set1_epi32((int)pmax);
    const __m512i  vhalf    = _mm512_set1_epi32((int)(pmax >> 1));
    const __m512i  v1i      = _mm512_set1_epi32(1);
    const __m512i  v8i      = _mm512_set1_epi32(8);
    const __m512i  v16i     = _mm512_set1_epi32(16);
    const __m512i  idx_even = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    const __m512i  idx_odd  = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
    const uint32_t lhm1     = yl->h - 1u;
    const size_t   esz      = su->highbd ? 2u : 1u;
    const uint32_t vec_end  = (yl->w >= 32u && su->w >= 16u) ? ((yl->w - 32u) / 2u + 1u) : 0u;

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
                mcd_merge_mask_row512(yl, ly[k], slot_ptr[evict], lut, pmax, true);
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
        for (; x + 16u <= su->w && x < vec_end; x += 16u) {
            const __m512i mh0 = mcd_h3_row512_fast(mr[0], x, idx_even, idx_odd);
            const __m512i mh1 = mcd_h3_row512_fast(mr[1], x, idx_even, idx_odd);
            const __m512i mh2 = mcd_h3_row512_fast(mr[2], x, idx_even, idx_odd);
            __m512i       m;
            if (chroma_loc == 2u) {
                const __m512i mv = _mm512_add_epi32(_mm512_add_epi32(mh0, _mm512_slli_epi32(mh1, 1)), mh2);
                m                = _mm512_srli_epi32(_mm512_add_epi32(mv, v8i), 4);
            } else {
                const __m512i mh3  = mcd_h3_row512_fast(mr[3], x, idx_even, idx_odd);
                const __m512i mid  = _mm512_add_epi32(mh1, mh2);
                const __m512i mid3 = _mm512_add_epi32(mid, _mm512_slli_epi32(mid, 1));
                const __m512i mv   = _mm512_add_epi32(_mm512_add_epi32(mh0, mid3), mh3);
                m                  = _mm512_srli_epi32(_mm512_add_epi32(mv, v16i), 5);
            }
            const __m512i inv_m = _mm512_sub_epi32(vpmaxi, m);
            const __m512i iu    = mcd_blend_pix512(surow, furow, x, m, inv_m, vpmaxi, vhalf, v1i, bitdepth, su->highbd);
            const __m512i iv    = mcd_blend_pix512(svrow, fvrow, x, m, inv_m, vpmaxi, vhalf, v1i, bitdepth, sv->highbd);
            mcd_store_pix512(ourow, x, iu, ou->highbd);
            mcd_store_pix512(ovrow, x, iv, ov->highbd);
        }
        for (; x < su->w; x++) {
            const uint32_t m = mcd_merge_chroma_u(yl, x, y, 1u, 1u, lut, pmax, chroma_loc);
            mcd_merge_pix_u(su, fu, ou, x, y, m, pmax, bitdepth);
            mcd_merge_pix_u(sv, fv, ov, x, y, m, pmax, bitdepth);
        }
    }
}

int svt_mcd_simd_mask_merge_avx512(const McdPlane* src_planes, const McdPlane* filt_planes, McdPlane* out_planes,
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
    _Alignas(64) uint32_t stack_rows[4u * 4100u];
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

    mcd_merge_luma512(&src_planes[0], &filt_planes[0], &out_planes[0], yl, mrows, mask_lut, pmax, bitdepth);
    if (n_planes == 3u) {
        if (x_ss == 0u && y_ss == 0u) {
            mcd_merge_luma512(&src_planes[1], &filt_planes[1], &out_planes[1], yl, mrows, mask_lut, pmax, bitdepth);
            mcd_merge_luma512(&src_planes[2], &filt_planes[2], &out_planes[2], yl, mrows, mask_lut, pmax, bitdepth);
        } else {
            mcd_merge_chroma_pair512(&src_planes[1],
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
#endif /* EN_AVX512_SUPPORT */
