/*
 * Copyright (c) 2026, Simulp
 * Copyright (c) 2026, Uranite
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */
// mc-denoise encoder glue; bridges mc_denoise.* into the PA stage
// concurrency: s->mutex guards bookkeeping only; prefilter/ME/degrain/write-back run outside it
// determinism: arrivals ordered on the watermark; heads release only when head + tr <= watermark
// refs: denoise takes refs on center + neighbours under s->mutex; a recycling arrival installs a fresh McdBufs rather than reuse a live reader's
// eager builds: helper pool runs the same build_mutex-serialized builders as the lazy path, so each cache is built once, bit-identical
// search planes padded >=64/side, edge-replicated, data at visible origin; luma-mask merge in place over dfttest output; 10-bit split packed in / unpacked out at the edges
// overlays receive their paired base picture's denoised pixels during write-back; low-delay/avif disables the hold queue
#include <inttypes.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

#include "mc_denoise.h"
#include "mc_denoise_cas.h"
#include "mc_denoise_tbilateral.h"
#include "mc_denoise_glue.h"
#include "mc_denoise_internal.h"

#include "aom_dsp_rtcd.h"
#include "definitions.h"
#include "encode_context.h"
#include "pcs.h"
#include "pic_buffer_desc.h"
#include "pic_operators.h"
#include "sequence_control_set.h"
#include "svt_log.h"
#include "svt_malloc.h"
#include "svt_threads.h"
#include "common_dsp_rtcd.h"

#define MCD_STRIDE_ALIGN 16 // plane stride grid alignment, samples
#define MCD_FREE_BUFS_MAX 8
#define MCD_BUF_POOL_MAX_BYTES (512ull * 1024ull * 1024ull)

typedef enum McdStageState {
    MCD_STAGE_UNBUILT  = 0,
    MCD_STAGE_BUILDING = 1,
    MCD_STAGE_READY    = 2,
    MCD_STAGE_FAILED   = 3,
} McdStageState;

struct SvtMcdState;
struct McdBufs;

typedef struct McdBgBuildJob {
    struct SvtMcdState* s;
    struct McdBufs*     b;
} McdBgBuildJob;

typedef struct McdBufs {
    uint64_t        picture_number;
    bool            valid;
    bool            denoised; // one denoise turn done; only a neighbour afterwards
    McdFrame        frame; // planes[] alias pix_buf
    McdFrame        search_frame; // 8-bit MSB planes/pyr/me_pel when s->search_8bit is true
    void*           pix_buf[3]; // copies pooled via buf_pool
    size_t          pix_bytes[3]; // 0 when pix_buf[p] not owned
    void*           search_pix_buf[3]; // 8-bit MSB search copy, recycled after pyr build
    bool            pix_padded;
    bool            pel_borrows_pix;
    void*           fplane_buf[3]; // padded prefiltered search planes
    void*           out_buf[3];
    McdMeResult*    fwd_me[MCD_MAX_TR]; // cached forward ME: this -> (this + d) for d = 1..tr
    McdStageState   fwd_me_st[MCD_MAX_TR];
    int             fwd_me_rc[MCD_MAX_TR];
    bool            fwd_me_sc[MCD_MAX_TR];
    McdMutex        state_mu; // guards DAG stage states and frame validity flags
    McdCond         state_cv;
    bool            sync_init;
    McdStageState   pre_st;
    McdStageState   search_st;
    McdStageState   me_pel_st;
    McdStageState   comp_st;
    int             pre_rc;
    int             search_rc;
    int             me_pel_rc;
    int             comp_rc;
    int32_t         refs; // guarded by SvtMcdState.state_mu
    struct McdBufs* free_next; // freelist link guarded by SvtMcdState.state_mu
    bool            build_queued; // true while an eager bg job holds an extra ref
    McdBgBuildJob   bg_job;
} McdBufs;

typedef struct McdSlot {
    McdBufs* buf; // slot holds one owning reference
} McdSlot;

typedef struct McdHold {
    EbObjectWrapper*                wrapper;
    struct PictureParentControlSet* pcs;
    uint64_t                        picture_number;
} McdHold;

// popped (owned) denoise job: refs on center/neighbours, taken under s->state_mu
typedef struct McdPopped {
    EbObjectWrapper*                wrapper;
    struct PictureParentControlSet* pcs;
    uint64_t                        picture_number;
    McdBufs*                        center;
    McdBufs*                        neigh[2 * MCD_MAX_TR];
    int32_t                         neigh_delta[2 * MCD_MAX_TR];
    uint32_t                        n_neigh;
    bool                            no_hold;
} McdPopped;

#define MCD_ME_POOL_MAX 16 // removes per-frame ME/degrain scratch churn; take/put under state_mu

typedef struct SvtMcdState {
    McdMutex          state_mu;
    McdMutex          work_mu;
    McdCond           wm_cv;
    McdCond           done_cv;
    bool              sync_init;
    bool              budget_mode;
    size_t            est_frame_bytes;
    McdPipelineConfig pipe;
    uint32_t          pad_search_h;
    uint32_t          pad_search_v;
    uint32_t          pad_comp_h;
    uint32_t          pad_comp_v;
    bool              share_search_comp_pel;
    bool              search_8bit;
    bool              fast_me;
    bool              full_range;
    uint32_t          chroma_sample_position;
    size_t            mem_budget;
    uint32_t          ring_len;
    McdSlot*          ring;
    McdHold           hold[SVT_MCD_MAX_RELEASED];
    uint32_t          hold_count;
    uint64_t          newest;
    bool              newest_valid;
    // largest N with every picture 0..N through the arrival hook; heads release once head + tr <= it
    uint64_t watermark;
    bool     watermark_valid;
    // window over (watermark, watermark+64]: out-of-order settles record a bit here instead of freezing the watermark
    uint64_t         settled_bits;
    uint32_t         in_flight; // denoises running outside state_mu
    uint32_t         in_copy; // pixel copies running outside state_mu
    bool             closing;
    McdBufPool*      buf_pool; // destroyed LAST in svt_mcd_state_destroy
    McdPool*         pool;
    McdOverlapCache* ov_cache;
    McdDftCtx*       pre_dft_ctx[MCD_MAX_BRANCH_FILTERS];
    McdDftCtx*       search_dft_ctx[MCD_MAX_BRANCH_FILTERS];
    McdDftCtx*       comp_dft_ctx[MCD_MAX_BRANCH_FILTERS];
    McdTbilCtx*      pre_tbil_ctx[MCD_MAX_BRANCH_FILTERS];
    McdTbilCtx*      search_tbil_ctx[MCD_MAX_BRANCH_FILTERS];
    McdTbilCtx*      comp_tbil_ctx[MCD_MAX_BRANCH_FILTERS];
    McdFullRangeLut  pre_fr_lut[MCD_MAX_BRANCH_FILTERS];
    McdFullRangeLut  search_fr_lut[MCD_MAX_BRANCH_FILTERS];
    McdFullRangeLut  comp_fr_lut[MCD_MAX_BRANCH_FILTERS];
    // scratch pools, guarded by state_mu
    McdMeScratch*      me_pool[MCD_ME_POOL_MAX];
    uint32_t           me_pool_n;
    McdDegrainScratch* degrain_pool[MCD_ME_POOL_MAX];
    uint32_t           degrain_pool_n;
    McdBufs*           free_bufs;
    uint32_t           free_bufs_n;
    uint32_t           bg_live; // outstanding eager bg jobs, guarded by state_mu
    // MCD_STATS=1 atomic telemetry (zero overhead when disabled)
    bool             stats_enabled;
    _Atomic uint64_t stat_frames;
    _Atomic uint64_t stat_t_pre_us;
    _Atomic uint64_t stat_t_search_us;
    _Atomic uint64_t stat_t_pel_us;
    _Atomic uint64_t stat_t_me_us;
    _Atomic uint64_t stat_t_degrain_us;
    _Atomic uint64_t stat_t_total_us;
} SvtMcdState;

static inline void mcd_stat_add(SvtMcdState* s, _Atomic uint64_t* dst, uint64_t t0) {
    if (s && s->stats_enabled) {
        atomic_fetch_add_explicit(dst, svt_mcd_now_us() - t0, memory_order_relaxed);
    }
}

static inline bool mcd_lock_init(SvtMcdState* s) {
    if (!svt_mcd_mutex_init(&s->state_mu) || !svt_mcd_mutex_init(&s->work_mu) || !svt_mcd_cond_init(&s->wm_cv) ||
        !svt_mcd_cond_init(&s->done_cv)) {
        svt_mcd_cond_destroy(&s->done_cv);
        svt_mcd_cond_destroy(&s->wm_cv);
        svt_mcd_mutex_destroy(&s->work_mu);
        svt_mcd_mutex_destroy(&s->state_mu);
        return false;
    }
    s->sync_init = true;
    return true;
}

static inline void mcd_lock_destroy(SvtMcdState* s) {
    if (!s->sync_init) {
        return;
    }
    svt_mcd_cond_destroy(&s->done_cv);
    svt_mcd_cond_destroy(&s->wm_cv);
    svt_mcd_mutex_destroy(&s->work_mu);
    svt_mcd_mutex_destroy(&s->state_mu);
    s->sync_init = false;
}

static inline void mcd_lock(SvtMcdState* s) {
    svt_mcd_mutex_lock(&s->state_mu);
}

static inline void mcd_unlock(SvtMcdState* s) {
    svt_mcd_mutex_unlock(&s->state_mu);
}

static inline void mcd_wait_wm(SvtMcdState* s) {
    svt_mcd_cond_wait(&s->wm_cv, &s->state_mu);
}

static inline void mcd_signal_wm(SvtMcdState* s) {
    svt_mcd_cond_broadcast(&s->wm_cv);
}

static void* mcd_alloc_zeroed(size_t bytes) {
    void* p = NULL;
    EB_CALLOC_NO_CHECK(p, 1, bytes);
    return p;
}

static uint32_t mcd_align_stride(uint32_t samples) {
    return (samples + (MCD_STRIDE_ALIGN - 1)) & ~(MCD_STRIDE_ALIGN - 1);
}

static int mcd_alloc_padded_plane(SvtMcdState* s, uint32_t w, uint32_t h, bool highbd, McdPlane* pl, void** base,
                                  uint32_t hpad, uint32_t vpad) {
    const uint32_t stride = mcd_align_stride(w + 2u * hpad);
    const size_t   esz    = highbd ? sizeof(uint16_t) : sizeof(uint8_t);
    uint8_t* buf = (uint8_t*)svt_mcd_buf_pool_acquire(s ? s->buf_pool : NULL, (size_t)stride * (h + 2u * vpad) * esz);
    if (!buf) {
        return MCD_ERR_NOMEM;
    }
    *base      = buf;
    pl->w      = w;
    pl->h      = h;
    pl->stride = stride;
    pl->highbd = highbd;
    pl->data   = buf + ((size_t)vpad * stride + hpad) * esz;
    return MCD_SUCCESS;
}

static void mcd_free_padded(SvtMcdState* s, void** buf) {
    if (buf && *buf) {
        svt_mcd_buf_pool_release(s ? s->buf_pool : NULL, *buf);
        *buf = NULL;
    }
}

static void mcd_extend_and_replicate(const McdPlane* pl, uint32_t w_real, uint32_t h_real, uint32_t hpad,
                                     uint32_t vpad) {
    const uint32_t stride = pl->stride;
    const size_t   esz    = pl->highbd ? sizeof(uint16_t) : sizeof(uint8_t);
    uint8_t*       vis    = (uint8_t*)pl->data;

    for (uint32_t y = 0; y < h_real; ++y) {
        uint8_t* row = vis + (size_t)y * stride * esz;
        if (pl->highbd) {
            uint16_t*      r16   = (uint16_t*)row;
            const uint16_t first = r16[0];
            const uint16_t last  = r16[w_real - 1u];
            for (uint32_t x = 1; x <= hpad; ++x) {
                r16[-(int32_t)x] = first;
            }
            for (uint32_t x = w_real; x < pl->w + hpad; ++x) {
                r16[x] = last;
            }
        } else {
            if (hpad) {
                memset(row - hpad, row[0], hpad);
            }
            if (pl->w + hpad > w_real) {
                memset(row + w_real, row[w_real - 1u], pl->w + hpad - w_real);
            }
        }
    }
    const size_t   rowb     = (size_t)(pl->w + 2u * hpad) * esz;
    const uint8_t* firstrow = vis - (size_t)hpad * esz;
    const uint8_t* lastrow  = vis + (size_t)(h_real - 1u) * stride * esz - (size_t)hpad * esz;
    for (uint32_t y = h_real; y < pl->h + vpad; ++y) {
        memcpy(vis + (size_t)y * stride * esz - (size_t)hpad * esz, lastrow, rowb);
    }
    uint8_t* base = vis - ((size_t)vpad * stride + hpad) * esz;
    for (uint32_t y = 0; y < vpad; ++y) {
        memcpy(base + (size_t)y * stride * esz, firstrow, rowb);
    }
}

static inline McdFrame* mcd_bufs_search_frame(SvtMcdState* s, McdBufs* b) {
    return s->search_8bit ? &b->search_frame : &b->frame;
}

static void mcd_bufs_free_caches(SvtMcdState* s, McdBufs* b) {
    if (b->frame.pyr_valid) {
        svt_mcd_pyramid_destroy((McdPyramid**)&b->frame.pyr);
        b->frame.pyr_valid = false;
        b->frame.pyr       = NULL;
    }
    if (b->frame.pel_valid) {
        if (!b->frame.pel_aliased) {
            svt_mcd_pelset_destroy((McdPelSet**)&b->frame.pel);
        }
        b->frame.pel_valid    = false;
        b->frame.pel_aliased  = false;
        b->frame.comp_applied = false;
        b->frame.pel          = NULL;
    }
    if (b->frame.me_pel_valid) {
        svt_mcd_pelset_destroy((McdPelSet**)&b->frame.me_pel);
        b->frame.me_pel_valid = false;
        b->frame.me_pel       = NULL;
    }
    if (b->search_frame.pyr_valid) {
        svt_mcd_pyramid_destroy((McdPyramid**)&b->search_frame.pyr);
        b->search_frame.pyr_valid = false;
        b->search_frame.pyr       = NULL;
    }
    if (b->search_frame.me_pel_valid) {
        svt_mcd_pelset_destroy((McdPelSet**)&b->search_frame.me_pel);
        b->search_frame.me_pel_valid = false;
        b->search_frame.me_pel       = NULL;
    }
    b->search_frame.prefiltered = false;
    b->search_frame.pre_done    = false;
    for (uint32_t p = 0; p < 3; ++p) {
        mcd_free_padded(s, &b->fplane_buf[p]);
        svt_mcd_buf_pool_release(s ? s->buf_pool : NULL, b->search_pix_buf[p]);
        b->search_pix_buf[p] = NULL;
        svt_mcd_buf_pool_release(s ? s->buf_pool : NULL, b->out_buf[p]);
        b->out_buf[p] = NULL;
    }
    for (uint32_t d = 0; d < MCD_MAX_TR; ++d) {
        if (b->fwd_me[d]) {
            svt_mcd_me_result_free(&b->fwd_me[d]);
        }
    }
    b->frame.prefiltered = false;
}

// precondition: b->refs == 1 (owning slot only), or unowned freelist reset
static void mcd_bufs_reset(SvtMcdState* s, McdBufs* b) {
    // clear denoised and DAG states under b->state_mu first
    svt_mcd_mutex_lock(&b->state_mu);
    b->denoised        = false;
    b->pel_borrows_pix = false;
    b->pre_st          = MCD_STAGE_UNBUILT;
    b->search_st       = MCD_STAGE_UNBUILT;
    b->me_pel_st       = MCD_STAGE_UNBUILT;
    b->comp_st         = MCD_STAGE_UNBUILT;
    b->pre_rc          = MCD_SUCCESS;
    b->search_rc       = MCD_SUCCESS;
    b->me_pel_rc       = MCD_SUCCESS;
    b->comp_rc         = MCD_SUCCESS;
    for (uint32_t d = 0; d < MCD_MAX_TR; ++d) {
        b->fwd_me_st[d] = MCD_STAGE_UNBUILT;
        b->fwd_me_rc[d] = MCD_SUCCESS;
        b->fwd_me_sc[d] = false;
    }
    svt_mcd_mutex_unlock(&b->state_mu);
    mcd_bufs_free_caches(s, b);
    for (uint32_t p = 0; p < 3; ++p) {
        svt_mcd_buf_pool_release(s ? s->buf_pool : NULL, b->pix_buf[p]);
        b->pix_buf[p]   = NULL;
        b->pix_bytes[p] = 0;
    }
    b->pix_padded = false;
    b->valid      = false;
}

static void mcd_bufs_release_search_caches(SvtMcdState* s, McdBufs* b) {
    if (!b) {
        return;
    }
    svt_mcd_mutex_lock(&b->state_mu);
    if (!b->pix_buf[0] || b->search_st == MCD_STAGE_BUILDING || b->me_pel_st == MCD_STAGE_BUILDING ||
        b->frame.pel_aliased) {
        svt_mcd_mutex_unlock(&b->state_mu);
        return;
    }
    if (b->frame.pyr_valid) {
        svt_mcd_pyramid_destroy((McdPyramid**)&b->frame.pyr);
        b->frame.pyr_valid = false;
        b->frame.pyr       = NULL;
    }
    if (b->frame.me_pel_valid) {
        svt_mcd_pelset_destroy((McdPelSet**)&b->frame.me_pel);
        b->frame.me_pel_valid = false;
        b->frame.me_pel       = NULL;
    }
    if (b->search_frame.pyr_valid) {
        svt_mcd_pyramid_destroy((McdPyramid**)&b->search_frame.pyr);
        b->search_frame.pyr_valid = false;
        b->search_frame.pyr       = NULL;
    }
    if (b->search_frame.me_pel_valid) {
        svt_mcd_pelset_destroy((McdPelSet**)&b->search_frame.me_pel);
        b->search_frame.me_pel_valid = false;
        b->search_frame.me_pel       = NULL;
    }
    for (uint32_t p = 0; p < 3; ++p) {
        mcd_free_padded(s, &b->fplane_buf[p]);
        svt_mcd_buf_pool_release(s ? s->buf_pool : NULL, b->search_pix_buf[p]);
        b->search_pix_buf[p] = NULL;
    }
    b->frame.prefiltered        = false;
    b->search_frame.prefiltered = false;
    b->search_frame.pre_done    = false;
    b->search_st                = MCD_STAGE_UNBUILT;
    b->me_pel_st                = MCD_STAGE_UNBUILT;
    b->search_rc                = MCD_SUCCESS;
    b->me_pel_rc                = MCD_SUCCESS;
    svt_mcd_mutex_unlock(&b->state_mu);
}

static void mcd_bufs_release_comp_pel(SvtMcdState* s, McdBufs* b) {
    (void)s;
    if (!b) {
        return;
    }
    svt_mcd_mutex_lock(&b->state_mu);
    if (!b->pix_buf[0] || b->comp_st == MCD_STAGE_BUILDING || !b->frame.pel_valid) {
        svt_mcd_mutex_unlock(&b->state_mu);
        return;
    }
    if (b->frame.pel_aliased) {
        if (b->frame.me_pel_valid) {
            svt_mcd_pelset_destroy((McdPelSet**)&b->frame.me_pel);
            b->frame.me_pel_valid = false;
            b->frame.me_pel       = NULL;
            b->me_pel_st          = MCD_STAGE_UNBUILT;
            b->me_pel_rc          = MCD_SUCCESS;
        }
        b->frame.pel_aliased = false;
        b->frame.pel         = NULL;
    } else {
        svt_mcd_pelset_destroy((McdPelSet**)&b->frame.pel);
    }
    b->frame.pel_valid    = false;
    b->frame.comp_applied = false;
    b->pel_borrows_pix    = false;
    b->comp_st            = MCD_STAGE_UNBUILT;
    b->comp_rc            = MCD_SUCCESS;
    svt_mcd_mutex_unlock(&b->state_mu);
}

static void mcd_bufs_release_fwd_me(SvtMcdState* s, McdBufs* b) {
    (void)s;
    if (!b) {
        return;
    }
    svt_mcd_mutex_lock(&b->state_mu);
    bool building = false;
    for (uint32_t d = 0; d < MCD_MAX_TR; ++d) {
        if (b->fwd_me_st[d] == MCD_STAGE_BUILDING) {
            building = true;
            break;
        }
    }
    if (building) {
        svt_mcd_mutex_unlock(&b->state_mu);
        return;
    }
    for (uint32_t d = 0; d < MCD_MAX_TR; ++d) {
        if (b->fwd_me[d]) {
            svt_mcd_me_result_free(&b->fwd_me[d]);
        }
        b->fwd_me_st[d] = MCD_STAGE_UNBUILT;
        b->fwd_me_rc[d] = MCD_SUCCESS;
        b->fwd_me_sc[d] = false;
    }
    svt_mcd_cond_broadcast(&b->state_cv);
    svt_mcd_mutex_unlock(&b->state_mu);
}

static size_t mcd_live_slab_bytes(SvtMcdState* s) {
    return svt_mcd_buf_pool_live_bytes(s->buf_pool);
}

static uint64_t mcd_padded_planes_bytes(uint32_t w0, uint32_t h0, uint32_t num_planes, uint32_t x_ss, uint32_t y_ss,
                                        uint32_t hpad0, uint32_t vpad0, uint64_t esz, uint32_t max_planes) {
    const uint32_t n   = (max_planes < num_planes) ? max_planes : num_planes;
    uint64_t       sum = 0;
    for (uint32_t p = 0; p < n; ++p) {
        const uint32_t pw     = (p > 0u) ? ((w0 + x_ss) >> x_ss) : w0;
        const uint32_t ph     = (p > 0u) ? ((h0 + y_ss) >> y_ss) : h0;
        const uint32_t hpad   = (p > 0u && num_planes > 1u) ? ((hpad0 >> x_ss) > 0u ? (hpad0 >> x_ss) : 1u) : hpad0;
        const uint32_t vpad   = (p > 0u && num_planes > 1u) ? ((vpad0 >> y_ss) > 0u ? (vpad0 >> y_ss) : 1u) : vpad0;
        const uint64_t stride = ((uint64_t)pw + 2ull * hpad + 15ull) & ~15ull;
        const uint64_t rows   = (uint64_t)ph + 2ull * vpad;
        sum += stride * rows * esz;
    }
    return sum;
}

static uint32_t mcd_aligned_luma_w(const SvtMcdState* s, uint32_t w0);
static uint32_t mcd_aligned_luma_h(const SvtMcdState* s, uint32_t h0);

static size_t mcd_estimate_frame_bytes(const SvtMcdState* s, const EbSvtAv1EncConfiguration* cfg, uint32_t bd) {
    const uint32_t w0   = cfg->source_width;
    const uint32_t h0   = cfg->source_height;
    const uint32_t x_ss = (cfg->encoder_color_format == EB_YUV444) ? 0u : 1u;
    const uint32_t y_ss = (cfg->encoder_color_format == EB_YUV444 || cfg->encoder_color_format == EB_YUV422) ? 0u : 1u;
    const uint32_t num_planes = (cfg->encoder_color_format == EB_YUV400) ? 1u : 3u;
    const uint64_t esz        = (bd > 8u) ? 2ull : 1ull;
    const uint64_t search_esz = s->search_8bit ? 1ull : esz;
    const uint32_t w0_aln     = mcd_aligned_luma_w(s, w0);
    const uint32_t h0_aln     = mcd_aligned_luma_h(s, h0);

    uint64_t pix_bytes = 0;
    for (uint32_t p = 0; p < num_planes; ++p) {
        const uint32_t pw = (p > 0u) ? ((w0 + x_ss) >> x_ss) : w0;
        const uint32_t ph = (p > 0u) ? ((h0 + y_ss) >> y_ss) : h0;
        pix_bytes += (uint64_t)pw * ph * esz;
    }

    const uint64_t fplane_sum = mcd_padded_planes_bytes(
        w0_aln, h0_aln, num_planes, x_ss, y_ss, s->pad_search_h, s->pad_search_v, search_esz, num_planes);
    const uint32_t search_phases = (uint32_t)s->pipe.super_search.pel * (uint32_t)s->pipe.super_search.pel;
    const uint32_t me_planes     = (!s->share_search_comp_pel)
        ? 1u
        : ((s->pipe.super_search.chroma && num_planes == 3u) ? 3u : 1u);
    const uint64_t me_plane_sum  = mcd_padded_planes_bytes(
        w0_aln, h0_aln, num_planes, x_ss, y_ss, s->pad_search_h, s->pad_search_v, search_esz, me_planes);
    const uint64_t me_pel_sum = me_plane_sum * (uint64_t)(search_phases > 0u ? (search_phases - 1u) : 0u);
    const uint64_t pyr_est    = fplane_sum / 2ull;

    uint64_t   comp_pel_sum = 0;
    const bool can_share    = s->share_search_comp_pel && (s->pipe.super_search.chroma || num_planes == 1u);
    if (!can_share) {
        const uint32_t comp_phases    = (uint32_t)s->pipe.super_comp.pel * (uint32_t)s->pipe.super_comp.pel;
        const uint64_t comp_plane_sum = mcd_padded_planes_bytes(
            w0_aln, h0_aln, num_planes, x_ss, y_ss, s->pad_comp_h, s->pad_comp_v, esz, num_planes);
        comp_pel_sum = comp_plane_sum * (uint64_t)comp_phases;
    }

    return (size_t)(pix_bytes + fplane_sum + pyr_est + me_pel_sum + comp_pel_sum);
}

static size_t mcd_search_reserve_per_frame(const SvtMcdState* s, const McdBufs* b) {
    const McdFrame* f          = &b->frame;
    const uint64_t  luma_bytes = (uint64_t)f->planes[0].w * f->planes[0].h * (f->planes[0].highbd ? 2u : 1u);
    const uint32_t  phases     = (uint32_t)s->pipe.super_search.pel * (uint32_t)s->pipe.super_search.pel;
    const uint32_t  me_planes  = (!s->share_search_comp_pel)
        ? 1u
        : ((s->pipe.super_search.chroma && f->num_planes == 3u) ? 3u : 1u);
    const uint64_t  per_frame  = luma_bytes * ((uint64_t)me_planes * phases + 6ull);
    return (size_t)per_frame;
}

static size_t mcd_comp_pel_bytes_est(const SvtMcdState* s, const McdBufs* b) {
    const McdFrame* f         = &b->frame;
    const uint32_t  phases    = (uint32_t)s->pipe.super_comp.pel * (uint32_t)s->pipe.super_comp.pel;
    uint64_t        plane_sum = 0;
    for (uint32_t p = 0; p < f->num_planes; ++p) {
        const McdPlane* pl     = &f->planes[p];
        const uint32_t  hpad   = (p > 0u && f->num_planes > 1u)
            ? ((s->pad_comp_h >> f->x_ss) > 0u ? (s->pad_comp_h >> f->x_ss) : 1u)
            : s->pad_comp_h;
        const uint32_t  vpad   = (p > 0u && f->num_planes > 1u)
            ? ((s->pad_comp_v >> f->y_ss) > 0u ? (s->pad_comp_v >> f->y_ss) : 1u)
            : s->pad_comp_v;
        const uint64_t  stride = ((uint64_t)pl->w + 2ull * hpad + 15ull) & ~15ull;
        const uint64_t  rows   = (uint64_t)pl->h + 2ull * vpad;
        const uint64_t  esz    = pl->highbd ? 2ull : 1ull;
        plane_sum += stride * rows * esz;
    }
    return (size_t)(plane_sum * phases);
}

static size_t mcd_comp_pel_reserve_for_frame(const SvtMcdState* s, McdBufs* b) {
    if (!b) {
        return 0;
    }
    const bool can_share = s->share_search_comp_pel && (s->pipe.super_search.chroma || b->frame.num_planes == 1u);
    if (can_share) {
        return 0;
    }
    svt_mcd_mutex_lock(&b->state_mu);
    const bool has_pel = b->frame.pel_valid;
    svt_mcd_mutex_unlock(&b->state_mu);
    return has_pel ? 0 : mcd_comp_pel_bytes_est(s, b);
}

static void mcd_trim_caches_for_budget(SvtMcdState* s, McdBufs* const* frames, uint32_t n_frames, size_t reserve) {
    if (!s->mem_budget) {
        return;
    }
    size_t live = mcd_live_slab_bytes(s);
    if (live + reserve <= s->mem_budget) {
        return;
    }
    for (uint32_t i = 0; i < n_frames && live + reserve > s->mem_budget; ++i) {
        mcd_bufs_release_comp_pel(s, frames[i]);
        live = mcd_live_slab_bytes(s);
    }
    for (uint32_t i = 0; i < n_frames && live + reserve > s->mem_budget; ++i) {
        mcd_bufs_release_fwd_me(s, frames[i]);
        live = mcd_live_slab_bytes(s);
    }
}

static void mcd_bufs_destroy(SvtMcdState* s, McdBufs* b) {
    mcd_bufs_reset(s, b);
    if (b->sync_init) {
        svt_mcd_cond_destroy(&b->state_cv);
        svt_mcd_mutex_destroy(&b->state_mu);
        b->sync_init = false;
    }
    EB_FREE(b);
}

// state lock held; recycles onto freelist or frees on last ref
static void mcd_bufs_unref(SvtMcdState* s, McdBufs* b) {
    if (b && --b->refs == 0) {
        if (!s->closing && s->free_bufs_n < MCD_FREE_BUFS_MAX) {
            mcd_bufs_reset(s, b);
            b->build_queued = false;
            b->free_next    = s->free_bufs;
            s->free_bufs    = b;
            ++s->free_bufs_n;
        } else {
            mcd_bufs_destroy(s, b);
        }
    }
}

static McdBufs* mcd_bufs_alloc(SvtMcdState* s) {
    if (s->free_bufs) {
        McdBufs* b   = s->free_bufs;
        s->free_bufs = b->free_next;
        b->free_next = NULL;
        --s->free_bufs_n;
        b->refs         = 1;
        b->valid        = false;
        b->denoised     = false;
        b->build_queued = false;
        b->pre_st       = MCD_STAGE_UNBUILT;
        b->search_st    = MCD_STAGE_UNBUILT;
        b->me_pel_st    = MCD_STAGE_UNBUILT;
        b->comp_st      = MCD_STAGE_UNBUILT;
        b->pre_rc       = MCD_SUCCESS;
        b->search_rc    = MCD_SUCCESS;
        b->me_pel_rc    = MCD_SUCCESS;
        b->comp_rc      = MCD_SUCCESS;
        for (uint32_t d = 0; d < MCD_MAX_TR; ++d) {
            b->fwd_me_st[d] = MCD_STAGE_UNBUILT;
            b->fwd_me_rc[d] = MCD_SUCCESS;
            b->fwd_me_sc[d] = false;
        }
        return b;
    }
    McdBufs* b = (McdBufs*)mcd_alloc_zeroed(sizeof(*b));
    if (!b) {
        return NULL;
    }
    if (!svt_mcd_mutex_init(&b->state_mu) || !svt_mcd_cond_init(&b->state_cv)) {
        svt_mcd_cond_destroy(&b->state_cv);
        svt_mcd_mutex_destroy(&b->state_mu);
        EB_FREE(b);
        return NULL;
    }
    b->sync_init = true;
    b->refs      = 1;
    b->bg_job.s  = s;
    b->bg_job.b  = b;
    return b;
}

static McdMeScratch* mcd_me_pool_take(SvtMcdState* s) {
    if (s->me_pool_n > 0) {
        return s->me_pool[--s->me_pool_n];
    }
    McdMeScratch* sc = NULL;
    if (svt_mcd_me_scratch_create(&sc) != MCD_SUCCESS) {
        return NULL;
    }
    return sc;
}

static void mcd_me_pool_put(SvtMcdState* s, McdMeScratch* sc) {
    if (!sc) {
        return;
    }
    if (s->me_pool_n < MCD_ME_POOL_MAX) {
        s->me_pool[s->me_pool_n++] = sc;
    } else {
        svt_mcd_me_scratch_destroy(&sc);
    }
}

static McdDegrainScratch* mcd_degrain_pool_take(SvtMcdState* s) {
    if (s->degrain_pool_n > 0) {
        return s->degrain_pool[--s->degrain_pool_n];
    }
    McdDegrainScratch* sc = NULL;
    if (svt_mcd_degrain_scratch_create(&sc) != MCD_SUCCESS) {
        return NULL;
    }
    return sc;
}

static void mcd_degrain_pool_put(SvtMcdState* s, McdDegrainScratch* sc) {
    if (!sc) {
        return;
    }
    if (s->degrain_pool_n < MCD_ME_POOL_MAX) {
        s->degrain_pool[s->degrain_pool_n++] = sc;
    } else {
        svt_mcd_degrain_scratch_destroy(&sc);
    }
}

// recycle copies once provably dead: denoise done (only a neighbour now) and all DAG stages built
// locking: s->state_mu held; takes b->state_mu; only nesting is s->state_mu -> b->state_mu
static void mcd_bufs_maybe_recycle_pix(SvtMcdState* s, McdBufs* b) {
    svt_mcd_mutex_lock(&b->state_mu);
    const int dead = !b->pel_borrows_pix && b->denoised && b->pre_st == MCD_STAGE_READY &&
        b->search_st == MCD_STAGE_READY && b->me_pel_st == MCD_STAGE_READY && b->comp_st == MCD_STAGE_READY;
    if (dead) {
        for (uint32_t p = 0; p < 3; ++p) {
            svt_mcd_buf_pool_release(s->buf_pool, b->pix_buf[p]);
            b->pix_buf[p]   = NULL;
            b->pix_bytes[p] = 0;
        }
        // planes[].data dangle by design; stage states short-circuit dereferences
    }
    svt_mcd_mutex_unlock(&b->state_mu);
}

typedef struct McdGeom {
    uint32_t w[3], h[3];
    uint32_t x_ss, y_ss;
    uint32_t bitdepth;
    bool     highbd;
    bool     has_chroma;
} McdGeom;

static void mcd_geom_from_pic(McdGeom* g, const EbPictureBufferDesc* pic, const SequenceControlSet* scs) {
    const uint32_t vis_w = (scs && pic->width > scs->pad_right) ? (pic->width - scs->pad_right) : pic->width;
    const uint32_t vis_h = (scs && pic->height > scs->pad_bottom) ? (pic->height - scs->pad_bottom) : pic->height;
    g->bitdepth          = pic->bit_depth;
    g->highbd            = pic->bit_depth > 8;
    g->x_ss              = (pic->color_format == EB_YUV444) ? 0 : 1;
    g->y_ss              = (pic->color_format == EB_YUV444 || pic->color_format == EB_YUV422) ? 0 : 1;
    g->w[0]              = vis_w;
    g->h[0]              = vis_h;
    g->has_chroma        = (pic->u_buffer != NULL && pic->v_buffer != NULL);
    g->w[1]              = (vis_w + g->x_ss) >> g->x_ss;
    g->h[1]              = (vis_h + g->y_ss) >> g->y_ss;
    g->w[2]              = g->w[1];
    g->h[2]              = g->h[1];
}

static uint32_t mcd_aligned_luma_w(const SvtMcdState* s, uint32_t w0);
static uint32_t mcd_aligned_luma_h(const SvtMcdState* s, uint32_t h0);

// runs outside the state mutex; pool buffers pre-taken under it (10-bit pack costly)
static int mcd_bufs_copy_pixels(SvtMcdState* s, McdBufs* b, const EbPictureBufferDesc* pic,
                                const SequenceControlSet* scs) {
    // invalidate first: mid-copy OOM must not leave stale picture_number over dangling planes
    b->valid = false;
    McdGeom g;
    mcd_geom_from_pic(&g, pic, scs);

    mcd_bufs_free_caches(s, b);
    b->pre_st    = MCD_STAGE_UNBUILT;
    b->search_st = MCD_STAGE_UNBUILT;
    b->me_pel_st = MCD_STAGE_UNBUILT;
    b->comp_st   = MCD_STAGE_UNBUILT;
    b->pre_rc    = MCD_SUCCESS;
    b->search_rc = MCD_SUCCESS;
    b->me_pel_rc = MCD_SUCCESS;
    b->comp_rc   = MCD_SUCCESS;
    for (uint32_t d = 0; d < MCD_MAX_TR; ++d) {
        b->fwd_me_st[d] = MCD_STAGE_UNBUILT;
        b->fwd_me_rc[d] = MCD_SUCCESS;
        b->fwd_me_sc[d] = false;
    }

    b->frame.num_planes   = g.has_chroma ? 3 : 1;
    b->frame.x_ss         = g.x_ss;
    b->frame.y_ss         = g.y_ss;
    b->frame.bitdepth     = g.bitdepth;
    b->frame.pre_done     = false;
    b->frame.prefiltered  = false;
    b->frame.pyr_valid    = false;
    b->frame.pel_valid    = false;
    b->frame.pel_aliased  = false;
    b->frame.comp_applied = false;
    b->frame.me_pel_valid = false;
    b->pel_borrows_pix    = false;

    memset(&b->search_frame, 0, sizeof(b->search_frame));
    if (s->search_8bit) {
        b->search_frame.num_planes = b->frame.num_planes;
        b->search_frame.x_ss       = g.x_ss;
        b->search_frame.y_ss       = g.y_ss;
        b->search_frame.bitdepth   = 8u;
    }

    const uint32_t w0_aln         = mcd_aligned_luma_w(s, g.w[0]);
    const uint32_t h0_aln         = mcd_aligned_luma_h(s, g.h[0]);
    const bool     use_padded_pix = (s->pipe.pre.count == 0u && s->pipe.comp.count == 0u && !s->share_search_comp_pel &&
                                     w0_aln == g.w[0] && h0_aln == g.h[0]);
    b->pix_padded                 = use_padded_pix;

    for (uint32_t p = 0; p < b->frame.num_planes; ++p) {
        const uint32_t w      = g.w[p];
        const uint32_t h      = g.h[p];
        const size_t   esz    = g.highbd ? sizeof(uint16_t) : sizeof(uint8_t);
        const uint32_t phpad  = use_padded_pix
            ? ((p > 0u && b->frame.num_planes > 1u) ? ((s->pad_comp_h >> g.x_ss) > 0u ? (s->pad_comp_h >> g.x_ss) : 1u)
                                                    : s->pad_comp_h)
            : 0u;
        const uint32_t pvpad  = use_padded_pix
            ? ((p > 0u && b->frame.num_planes > 1u) ? ((s->pad_comp_v >> g.y_ss) > 0u ? (s->pad_comp_v >> g.y_ss) : 1u)
                                                    : s->pad_comp_v)
            : 0u;
        const uint32_t stride = use_padded_pix ? mcd_align_stride(w + 2u * phpad) : w;
        const uint32_t rows   = use_padded_pix ? (h + 2u * pvpad) : h;
        const size_t   bytes  = (size_t)stride * rows * esz;

        if (!b->pix_buf[p] || b->pix_bytes[p] != bytes) {
            svt_mcd_buf_pool_release(s->buf_pool, b->pix_buf[p]);
            b->pix_buf[p]   = svt_mcd_buf_pool_acquire(s->buf_pool, bytes);
            b->pix_bytes[p] = b->pix_buf[p] ? bytes : 0;
        }
        // uninitialized ok: plane fully overwritten below before any read
        if (!b->pix_buf[p]) {
            return MCD_ERR_NOMEM;
        }

        McdPlane* pl = &b->frame.planes[p];
        pl->w        = w;
        pl->h        = h;
        pl->stride   = stride;
        pl->highbd   = g.highbd;
        pl->data     = use_padded_pix ? (void*)((uint8_t*)b->pix_buf[p] + ((size_t)pvpad * stride + phpad) * esz)
                                      : b->pix_buf[p];

        if (!g.highbd) {
            const uint8_t* src        = pic->buffer[p];
            const uint32_t src_stride = pic->stride[p];
            uint8_t*       dst        = (uint8_t*)pl->data;
            for (uint32_t y = 0; y < h; ++y) {
                memcpy(dst + (size_t)y * stride, src + (size_t)y * src_stride, w);
            }
        } else {
            const uint32_t w_m4       = w & ~3u;
            const uint32_t h_even     = h & ~1u;
            const uint32_t inc_stride = pic->stride_bit_inc[p] >> 2;
            uint16_t*      dst        = (uint16_t*)pl->data;
            if (w_m4 > 0u && h_even > 0u) {
                // compressed_packmsb_32x2h (AVX2/SSE4.1/NEON) processes 2 rows per step and requires w % 4 == 0
                svt_aom_compressed_pack_sb(
                    pic->buffer[p], pic->stride[p], pic->buffer_bit_inc[p], inc_stride, dst, stride, w_m4, h_even);
            }
            if (w > w_m4 && h_even > 0u) {
                const uint32_t k_idx = w_m4 >> 2;
                for (uint32_t y = 0; y < h_even; ++y) {
                    const uint8_t* row8   = pic->buffer[p] + (size_t)y * pic->stride[p];
                    const uint8_t  four2b = pic->buffer_bit_inc[p][(size_t)y * inc_stride + k_idx];
                    uint16_t*      dst16  = dst + (size_t)y * stride;
                    for (uint32_t r = 0; r < w - w_m4; ++r) {
                        const uint8_t lsb2 = (uint8_t)((four2b >> (6u - 2u * r)) & 3u);
                        dst16[w_m4 + r]    = (uint16_t)(((uint16_t)row8[w_m4 + r] << 2) | lsb2);
                    }
                }
            }
            if (h > h_even) {
                const uint32_t y     = h_even;
                const uint8_t* row8  = pic->buffer[p] + (size_t)y * pic->stride[p];
                const uint8_t* row2b = pic->buffer_bit_inc[p] + (size_t)y * inc_stride;
                uint16_t*      dst16 = dst + (size_t)y * stride;
                for (uint32_t x = 0; x < w; ++x) {
                    const uint8_t four2b = row2b[x >> 2];
                    const uint8_t lsb2   = (uint8_t)((four2b >> (6u - 2u * (x & 3u))) & 3u);
                    dst16[x]             = (uint16_t)(((uint16_t)row8[x] << 2) | lsb2);
                }
            }
        }
        if (use_padded_pix) {
            mcd_extend_and_replicate(pl, w, h, phpad, pvpad);
        }
        if (s->search_8bit && s->pipe.pre.count == 0u && g.bitdepth == 10u) {
            b->search_pix_buf[p] = svt_mcd_buf_pool_acquire(s->buf_pool, (size_t)w * h);
            if (!b->search_pix_buf[p]) {
                return MCD_ERR_NOMEM;
            }
            McdPlane* spl              = &b->search_frame.planes[p];
            spl->w                     = w;
            spl->h                     = h;
            spl->stride                = w;
            spl->highbd                = false;
            spl->data                  = b->search_pix_buf[p];
            const uint8_t* src8        = pic->buffer[p];
            const uint32_t src8_stride = pic->stride[p];
            uint8_t*       dst8        = (uint8_t*)spl->data;
            for (uint32_t y = 0; y < h; ++y) {
                memcpy(dst8 + (size_t)y * w, src8 + (size_t)y * src8_stride, w);
            }
        }
    }
    return MCD_SUCCESS;
}

static void mcd_copy_pic_denoised(const EbPictureBufferDesc* src_pic, EbPictureBufferDesc* dst_pic,
                                  const McdFrame* fr) {
    for (uint32_t p = 0; p < fr->num_planes; ++p) {
        const McdPlane* pl         = &fr->planes[p];
        const uint8_t*  src        = src_pic->buffer[p];
        uint8_t*        dst        = dst_pic->buffer[p];
        const uint32_t  src_stride = src_pic->stride[p];
        const uint32_t  dst_stride = dst_pic->stride[p];
        for (uint32_t y = 0; y < pl->h; ++y) {
            memcpy(dst + (size_t)y * dst_stride, src + (size_t)y * src_stride, pl->w);
        }
        if (pl->highbd && src_pic->buffer_bit_inc[p] && dst_pic->buffer_bit_inc[p]) {
            const uint32_t src_inc_stride = src_pic->stride_bit_inc[p] >> 2;
            const uint32_t dst_inc_stride = dst_pic->stride_bit_inc[p] >> 2;
            const uint32_t inc_bytes      = (pl->w + 3u) >> 2;
            const uint8_t* sinc           = src_pic->buffer_bit_inc[p];
            uint8_t*       dinc           = dst_pic->buffer_bit_inc[p];
            for (uint32_t y = 0; y < pl->h; ++y) {
                memcpy(dinc + (size_t)y * dst_inc_stride, sinc + (size_t)y * src_inc_stride, inc_bytes);
            }
        }
    }
}

static void mcd_write_back(McdBufs* b, EbPictureBufferDesc* pic) {
    for (uint32_t p = 0; p < b->frame.num_planes; ++p) {
        const McdPlane* pl = &b->frame.planes[p];
        if (!pl->highbd) {
            uint8_t*       dst        = pic->buffer[p];
            const uint32_t dst_stride = pic->stride[p];
            const uint8_t* src        = (const uint8_t*)b->out_buf[p];
            for (uint32_t y = 0; y < pl->h; ++y) {
                memcpy(dst + (size_t)y * dst_stride, src + (size_t)y * pl->w, pl->w);
            }
        } else {
            svt_unpack_and_2bcompress((uint16_t*)b->out_buf[p],
                                      pl->w,
                                      pic->buffer[p],
                                      pic->stride[p],
                                      pic->buffer_bit_inc[p],
                                      pic->stride_bit_inc[p] >> 2,
                                      pl->w,
                                      pl->h);
        }
    }
}

// builders serialize on build_mutex, so a shared ref frame builds each cache once; validity flags are read/written under it

static void mcd_copy_plane_core(const McdPlane* src, McdPlane* dst) {
    const size_t   esz = src->highbd ? sizeof(uint16_t) : sizeof(uint8_t);
    const uint8_t* sp  = (const uint8_t*)src->data;
    uint8_t*       dp  = (uint8_t*)dst->data;
    for (uint32_t y = 0; y < src->h; ++y) {
        memcpy(dp + (size_t)y * dst->stride * esz, sp + (size_t)y * src->stride * esz, (size_t)src->w * esz);
    }
}

// src_planes and dst_planes must not alias
static int mcd_run_spatial_filter(const SvtMcdState* s, const McdSpatialFilterSpec* spec, const McdDftCtx* cached_dft,
                                  const McdTbilCtx* cached_tbil, const McdFullRangeLut* cached_fr_lut,
                                  const McdPlane* src_planes, McdPlane* dst_planes, uint32_t n_planes, uint32_t x_ss,
                                  uint32_t y_ss, uint32_t bitdepth) {
    McdBufPool* bp      = s ? s->buf_pool : NULL;
    McdPool*    workers = s ? s->pool : NULL;

    if (spec->kind == MCD_FILT_DFTTEST) {
        const McdDftCfg* dcfg     = &spec->u.dft;
        McdDftCtx*       temp_ctx = NULL;
        const McdDftCtx* use_ctx  = cached_dft;
        if (!use_ctx) {
            if (svt_mcd_dfttest_ctx_create_cfg(dcfg, &temp_ctx) != MCD_SUCCESS) {
                return MCD_ERR_NOMEM;
            }
            use_ctx = temp_ctx;
        }
        int        rc         = MCD_SUCCESS;
        const bool full_range = s ? s->full_range : false;
        const bool fuse_luma  = dcfg->mask && ((dcfg->plane_mask & 0x1u) != 0u);
        for (uint32_t p = 0; p < n_planes; ++p) {
            if (dcfg->plane_mask & (1u << p)) {
                rc = svt_mcd_dfttest_plane_with_ctx_pool_merge(
                    use_ctx, &src_planes[p], &dst_planes[p], bitdepth, bp, workers, fuse_luma && (p == 0u), full_range);
                if (rc != MCD_SUCCESS) {
                    break;
                }
            } else {
                mcd_copy_plane_core(&src_planes[p], &dst_planes[p]);
            }
        }
        svt_mcd_dfttest_ctx_destroy(&temp_ctx);
        if (rc == MCD_SUCCESS && dcfg->mask) {
            const uint32_t merge_planes = (dcfg->plane_mask == 0x1u) ? 1u : n_planes;
            if (!(fuse_luma && merge_planes == 1u)) {
                rc = svt_mcd_prefilter_mask_merge_pool_ex(src_planes,
                                                          dst_planes,
                                                          dst_planes,
                                                          merge_planes,
                                                          x_ss,
                                                          y_ss,
                                                          bitdepth,
                                                          full_range,
                                                          s ? s->chroma_sample_position : 0u,
                                                          bp,
                                                          workers,
                                                          fuse_luma);
            }
        }
        return rc;
    }
    if (spec->kind == MCD_FILT_CAS) {
        const McdCasCfg* ccfg = &spec->u.cas;
        for (uint32_t p = 0; p < n_planes; ++p) {
            if (ccfg->plane_mask & (1u << p)) {
                int rc = svt_mcd_cas_plane_pool(&src_planes[p], &dst_planes[p], ccfg->sharpness, bitdepth, workers);
                if (rc != MCD_SUCCESS) {
                    return rc;
                }
            } else {
                mcd_copy_plane_core(&src_planes[p], &dst_planes[p]);
            }
        }
        return MCD_SUCCESS;
    }
    if (spec->kind == MCD_FILT_TBILATERAL) {
        const McdTbilCfg* tcfg     = &spec->u.tbil;
        McdTbilCtx*       temp_ctx = NULL;
        const McdTbilCtx* use_ctx  = (cached_tbil && cached_tbil->bitdepth == bitdepth) ? cached_tbil : NULL;
        if (!use_ctx) {
            if (svt_mcd_tbil_ctx_create(tcfg, bitdepth, &temp_ctx) != MCD_SUCCESS) {
                return MCD_ERR_NOMEM;
            }
            use_ctx = temp_ctx;
        }
        int rc = MCD_SUCCESS;
        for (uint32_t p = 0; p < n_planes; ++p) {
            if (tcfg->plane_mask & (1u << p)) {
                rc = svt_mcd_tbil_plane_with_ctx_pool(use_ctx, p, &src_planes[p], &dst_planes[p], workers);
                if (rc != MCD_SUCCESS) {
                    break;
                }
            } else {
                mcd_copy_plane_core(&src_planes[p], &dst_planes[p]);
            }
        }
        svt_mcd_tbil_ctx_destroy(&temp_ctx);
        return rc;
    }
    if (spec->kind == MCD_FILT_FULLRANGE) {
        const bool fr = s ? s->full_range : false;
        if (cached_fr_lut && cached_fr_lut->valid && cached_fr_lut->bitdepth == bitdepth &&
            cached_fr_lut->full_range == fr) {
            return svt_mcd_prefilter_full_range_lut(cached_fr_lut, src_planes, dst_planes, n_planes, workers);
        }
        return svt_mcd_prefilter_full_range(
            src_planes, dst_planes, n_planes, bitdepth, fr, spec->u.fullrange.slope, spec->u.fullrange.smooth);
    }
    for (uint32_t p = 0; p < n_planes; ++p) {
        mcd_copy_plane_core(&src_planes[p], &dst_planes[p]);
    }
    return MCD_SUCCESS;
}

// dst_planes may alias src_planes
static int mcd_run_spatial_branch(const SvtMcdState* s, const McdFilterBranch* branch, McdDftCtx* const* dft_ctxs,
                                  McdTbilCtx* const* tbil_ctxs, const McdFullRangeLut* fr_luts,
                                  const McdPlane* src_planes, McdPlane* dst_planes, uint32_t n_planes, uint32_t x_ss,
                                  uint32_t y_ss, uint32_t bitdepth) {
    if (branch->count == 0) {
        if (src_planes != dst_planes) {
            for (uint32_t p = 0; p < n_planes; ++p) {
                mcd_copy_plane_core(&src_planes[p], &dst_planes[p]);
            }
        }
        return MCD_SUCCESS;
    }

    McdBufPool* bp             = s ? s->buf_pool : NULL;
    void*       tmp_base[2][3] = {{0}};
    McdPlane    tmp_pl[2][3];
    int         rc = MCD_SUCCESS;

    const bool     in_place  = (src_planes == dst_planes);
    const uint32_t need_tmps = (branch->count > 1 || in_place) ? (branch->count > 1 ? 2u : 1u) : 0u;
    for (uint32_t t = 0; t < need_tmps; ++t) {
        for (uint32_t p = 0; p < n_planes; ++p) {
            const size_t esz   = src_planes[p].highbd ? sizeof(uint16_t) : sizeof(uint8_t);
            const size_t bytes = (size_t)src_planes[p].w * src_planes[p].h * esz;
            tmp_base[t][p]     = svt_mcd_buf_pool_acquire(bp, bytes);
            if (!tmp_base[t][p]) {
                rc = MCD_ERR_NOMEM;
                goto cleanup;
            }
            tmp_pl[t][p].w      = src_planes[p].w;
            tmp_pl[t][p].h      = src_planes[p].h;
            tmp_pl[t][p].stride = src_planes[p].w;
            tmp_pl[t][p].highbd = src_planes[p].highbd;
            tmp_pl[t][p].data   = tmp_base[t][p];
        }
    }

    const McdPlane* cur_in = src_planes;
    for (uint32_t i = 0; i < branch->count; ++i) {
        const bool is_last = (i + 1 == branch->count);
        McdPlane*  cur_out = (is_last && !in_place) ? dst_planes : tmp_pl[i & 1u];
        rc                 = mcd_run_spatial_filter(s,
                                                    &branch->filters[i],
                                                    dft_ctxs ? dft_ctxs[i] : NULL,
                                                    tbil_ctxs ? tbil_ctxs[i] : NULL,
                                                    fr_luts ? &fr_luts[i] : NULL,
                                                    cur_in,
                                                    cur_out,
                                                    n_planes,
                                                    x_ss,
                                                    y_ss,
                                                    bitdepth);
        if (rc != MCD_SUCCESS) {
            goto cleanup;
        }
        cur_in = cur_out;
    }
    if (in_place) {
        for (uint32_t p = 0; p < n_planes; ++p) {
            mcd_copy_plane_core(&cur_in[p], &dst_planes[p]);
        }
    }

cleanup:
    for (uint32_t t = 0; t < 2; ++t) {
        for (uint32_t p = 0; p < 3; ++p) {
            svt_mcd_buf_pool_release(bp, tmp_base[t][p]);
        }
    }
    return rc;
}

static uint32_t mcd_aligned_luma_w(const SvtMcdState* s, uint32_t w0) {
    uint32_t w_aln = mcd_block_aligned_dim(w0, (uint32_t)s->pipe.analyse.blksize, (uint32_t)s->pipe.analyse.overlap);
    for (uint32_t r = 0; r < s->pipe.num_recalc; ++r) {
        const uint32_t rw = mcd_block_aligned_dim(
            w0, (uint32_t)s->pipe.recalc[r].blksize, (uint32_t)s->pipe.recalc[r].overlap);
        if (rw > w_aln) {
            w_aln = rw;
        }
    }
    return w_aln;
}

static uint32_t mcd_aligned_luma_h(const SvtMcdState* s, uint32_t h0) {
    const int32_t abh   = s->pipe.analyse.blksizev > 0 ? s->pipe.analyse.blksizev : s->pipe.analyse.blksize;
    const int32_t aov   = s->pipe.analyse.overlapv;
    uint32_t      h_aln = mcd_block_aligned_dim(h0, (uint32_t)abh, (uint32_t)aov);
    for (uint32_t r = 0; r < s->pipe.num_recalc; ++r) {
        const int32_t  rbh = s->pipe.recalc[r].blksizev > 0 ? s->pipe.recalc[r].blksizev : s->pipe.recalc[r].blksize;
        const int32_t  rov = s->pipe.recalc[r].overlapv;
        const uint32_t rh  = mcd_block_aligned_dim(h0, (uint32_t)rbh, (uint32_t)rov);
        if (rh > h_aln) {
            h_aln = rh;
        }
    }
    return h_aln;
}

static int mcd_bufs_ensure_pre(SvtMcdState* s, McdBufs* b) {
    svt_mcd_mutex_lock(&b->state_mu);
    while (b->pre_st == MCD_STAGE_BUILDING) {
        svt_mcd_cond_wait(&b->state_cv, &b->state_mu);
    }
    if (b->pre_st == MCD_STAGE_READY) {
        svt_mcd_mutex_unlock(&b->state_mu);
        return MCD_SUCCESS;
    }
    b->pre_st = MCD_STAGE_BUILDING;
    svt_mcd_mutex_unlock(&b->state_mu);

    const uint64_t t0 = s->stats_enabled ? svt_mcd_now_us() : 0;
    McdFrame*      fr = &b->frame;
    int            rc = MCD_SUCCESS;
    if (s->pipe.pre.count > 0) {
        rc = mcd_run_spatial_branch(s,
                                    &s->pipe.pre,
                                    s->pre_dft_ctx,
                                    s->pre_tbil_ctx,
                                    s->pre_fr_lut,
                                    fr->planes,
                                    fr->planes,
                                    fr->num_planes,
                                    fr->x_ss,
                                    fr->y_ss,
                                    fr->bitdepth);
    }
    mcd_stat_add(s, &s->stat_t_pre_us, t0);

    svt_mcd_mutex_lock(&b->state_mu);
    fr->pre_done = (rc == MCD_SUCCESS);
    b->pre_rc    = rc;
    b->pre_st    = (rc == MCD_SUCCESS) ? MCD_STAGE_READY : MCD_STAGE_FAILED;
    svt_mcd_cond_broadcast(&b->state_cv);
    svt_mcd_mutex_unlock(&b->state_mu);
    return rc;
}

static int mcd_bufs_ensure_search(SvtMcdState* s, McdBufs* b) {
    int rc = mcd_bufs_ensure_pre(s, b);
    if (rc != MCD_SUCCESS) {
        return rc;
    }

    svt_mcd_mutex_lock(&b->state_mu);
    while (b->search_st == MCD_STAGE_BUILDING) {
        svt_mcd_cond_wait(&b->state_cv, &b->state_mu);
    }
    if (b->search_st == MCD_STAGE_READY) {
        svt_mcd_mutex_unlock(&b->state_mu);
        return MCD_SUCCESS;
    }
    b->search_st = MCD_STAGE_BUILDING;
    svt_mcd_mutex_unlock(&b->state_mu);

    const uint64_t t0 = s->stats_enabled ? svt_mcd_now_us() : 0;
    McdFrame*      fr = mcd_bufs_search_frame(s, b);
    if (s->search_8bit) {
        fr->num_planes = b->frame.num_planes;
        fr->x_ss       = b->frame.x_ss;
        fr->y_ss       = b->frame.y_ss;
        fr->bitdepth   = 8u;
        if (!b->search_pix_buf[0]) {
            const uint32_t shift = b->frame.bitdepth - 8u;
            for (uint32_t p = 0; p < fr->num_planes; ++p) {
                const McdPlane* src_pl = &b->frame.planes[p];
                b->search_pix_buf[p]   = svt_mcd_buf_pool_acquire(s->buf_pool, (size_t)src_pl->w * src_pl->h);
                if (!b->search_pix_buf[p]) {
                    rc = MCD_ERR_NOMEM;
                    goto done;
                }
                fr->planes[p].w      = src_pl->w;
                fr->planes[p].h      = src_pl->h;
                fr->planes[p].stride = src_pl->w;
                fr->planes[p].highbd = false;
                fr->planes[p].data   = b->search_pix_buf[p];
                const uint16_t* s16  = (const uint16_t*)src_pl->data;
                uint8_t*        d8   = (uint8_t*)fr->planes[p].data;
                for (uint32_t y = 0; y < src_pl->h; ++y) {
                    const uint16_t* srow = s16 + (size_t)y * src_pl->stride;
                    uint8_t*        drow = d8 + (size_t)y * src_pl->w;
                    for (uint32_t x = 0; x < src_pl->w; ++x) {
                        drow[x] = (uint8_t)(srow[x] >> shift);
                    }
                }
            }
        }
    }
    const uint32_t w0_aln = mcd_aligned_luma_w(s, fr->planes[0].w);
    const uint32_t h0_aln = mcd_aligned_luma_h(s, fr->planes[0].h);
    McdPlane       fvis[3];

    for (uint32_t p = 0; p < fr->num_planes; ++p) {
        const uint32_t w_aln_p = (p > 0u) ? (w0_aln >> fr->x_ss) : w0_aln;
        const uint32_t h_aln_p = (p > 0u) ? (h0_aln >> fr->y_ss) : h0_aln;
        uint32_t       phpad   = (p > 0u && fr->num_planes > 1u) ? (s->pad_search_h >> fr->x_ss) : s->pad_search_h;
        uint32_t       pvpad   = (p > 0u && fr->num_planes > 1u) ? (s->pad_search_v >> fr->y_ss) : s->pad_search_v;
        if (phpad == 0u) {
            phpad = 1u;
        }
        if (pvpad == 0u) {
            pvpad = 1u;
        }
        rc = mcd_alloc_padded_plane(
            s, w_aln_p, h_aln_p, fr->planes[p].highbd, &fr->fplanes[p], &b->fplane_buf[p], phpad, pvpad);
        if (rc != MCD_SUCCESS) {
            goto done;
        }
        fvis[p]   = fr->fplanes[p];
        fvis[p].w = fr->planes[p].w;
        fvis[p].h = fr->planes[p].h;
    }

    rc = mcd_run_spatial_branch(s,
                                &s->pipe.search,
                                s->search_dft_ctx,
                                s->search_tbil_ctx,
                                s->search_fr_lut,
                                fr->planes,
                                fvis,
                                fr->num_planes,
                                fr->x_ss,
                                fr->y_ss,
                                fr->bitdepth);
    if (rc != MCD_SUCCESS) {
        goto done;
    }

    for (uint32_t p = 0; p < fr->num_planes; ++p) {
        uint32_t phpad = (p > 0u && fr->num_planes > 1u) ? (s->pad_search_h >> fr->x_ss) : s->pad_search_h;
        uint32_t pvpad = (p > 0u && fr->num_planes > 1u) ? (s->pad_search_v >> fr->y_ss) : s->pad_search_v;
        if (phpad == 0u) {
            phpad = 1u;
        }
        if (pvpad == 0u) {
            pvpad = 1u;
        }
        mcd_extend_and_replicate(&fr->fplanes[p], fr->planes[p].w, fr->planes[p].h, phpad, pvpad);
    }
    fr->prefiltered = true;

    {
        const uint32_t max_levels   = s->pipe.super_search.onelevel ? 1u : 12u;
        const int32_t  abh          = s->pipe.analyse.blksizev > 0 ? s->pipe.analyse.blksizev : s->pipe.analyse.blksize;
        const uint32_t n_planes_pyr = (s->pipe.super_search.chroma && fr->num_planes == 3u) ? 3u : 1u;
        rc                          = svt_mcd_pyramid_create_mvu_ex(fr->fplanes,
                                                                    n_planes_pyr,
                                                                    fr->x_ss,
                                                                    fr->y_ss,
                                                                    (uint32_t)s->pipe.analyse.blksize,
                                                                    (uint32_t)abh,
                                                                    s->pad_search_h,
                                                                    s->pad_search_v,
                                                                    max_levels,
                                                                    s->pipe.super_search.rfilter,
                                                                    s->buf_pool,
                                                                    s->pool,
                                                                    (McdPyramid**)&fr->pyr);
    }

done:
    if (s->search_8bit) {
        for (uint32_t p = 0; p < 3u; ++p) {
            svt_mcd_buf_pool_release(s->buf_pool, b->search_pix_buf[p]);
            b->search_pix_buf[p] = NULL;
            fr->planes[p].data   = NULL;
        }
    }
    if (rc != MCD_SUCCESS) {
        if (fr->pyr) {
            svt_mcd_pyramid_destroy((McdPyramid**)&fr->pyr);
        }
        fr->pyr_valid   = false;
        fr->pyr         = NULL;
        fr->prefiltered = false;
        for (uint32_t p = 0; p < 3u; ++p) {
            mcd_free_padded(s, &b->fplane_buf[p]);
        }
    } else {
        fr->pyr_valid = true;
    }
    mcd_stat_add(s, &s->stat_t_search_us, t0);

    svt_mcd_mutex_lock(&b->state_mu);
    b->search_rc = rc;
    b->search_st = (rc == MCD_SUCCESS) ? MCD_STAGE_READY : MCD_STAGE_FAILED;
    svt_mcd_cond_broadcast(&b->state_cv);
    svt_mcd_mutex_unlock(&b->state_mu);
    return rc;
}

static int mcd_bufs_ensure_me_pel(SvtMcdState* s, McdBufs* b) {
    int rc = mcd_bufs_ensure_search(s, b);
    if (rc != MCD_SUCCESS) {
        return rc;
    }

    svt_mcd_mutex_lock(&b->state_mu);
    while (b->me_pel_st == MCD_STAGE_BUILDING) {
        svt_mcd_cond_wait(&b->state_cv, &b->state_mu);
    }
    if (b->me_pel_st == MCD_STAGE_READY) {
        svt_mcd_mutex_unlock(&b->state_mu);
        return MCD_SUCCESS;
    }
    b->me_pel_st = MCD_STAGE_BUILDING;
    svt_mcd_mutex_unlock(&b->state_mu);

    const uint64_t  t0          = s->stats_enabled ? svt_mcd_now_us() : 0;
    McdFrame*       fr          = mcd_bufs_search_frame(s, b);
    const McdPlane* src         = fr->prefiltered ? fr->fplanes : fr->planes;
    const uint32_t  n_planes_me = (!s->share_search_comp_pel)
        ? 1u
        : ((s->pipe.super_search.chroma && fr->num_planes == 3u) ? 3u : 1u);
    const McdPlane* borrow      = (b->fplane_buf[0] != NULL) ? fr->fplanes : NULL;
    rc                          = svt_mcd_pelset_create_mvu_ex(src,
                                                               n_planes_me,
                                                               fr->x_ss,
                                                               fr->y_ss,
                                                               fr->bitdepth,
                                                               s->pad_search_h,
                                                               s->pad_search_v,
                                                               (uint32_t)s->pipe.super_search.pel,
                                                               s->pipe.super_search.sharp,
                                                               borrow,
                                                               false,
                                                               s->buf_pool,
                                                               s->pool,
                                                               (McdPelSet**)&fr->me_pel);
    mcd_stat_add(s, &s->stat_t_pel_us, t0);

    svt_mcd_mutex_lock(&b->state_mu);
    fr->me_pel_valid = (rc == MCD_SUCCESS);
    b->me_pel_rc     = rc;
    b->me_pel_st     = (rc == MCD_SUCCESS) ? MCD_STAGE_READY : MCD_STAGE_FAILED;
    svt_mcd_cond_broadcast(&b->state_cv);
    svt_mcd_mutex_unlock(&b->state_mu);
    return rc;
}

static int mcd_bufs_ensure_comp_pel(SvtMcdState* s, McdBufs* b) {
    const bool can_share = s->share_search_comp_pel && (s->pipe.super_search.chroma || b->frame.num_planes == 1u);
    if (can_share) {
        int rc = mcd_bufs_ensure_me_pel(s, b);
        if (rc != MCD_SUCCESS) {
            return rc;
        }
        svt_mcd_mutex_lock(&b->state_mu);
        if (b->comp_st != MCD_STAGE_READY) {
            b->frame.pel          = b->frame.me_pel;
            b->frame.pel_valid    = true;
            b->frame.pel_aliased  = true;
            b->frame.comp_applied = false;
            b->comp_rc            = MCD_SUCCESS;
            b->comp_st            = MCD_STAGE_READY;
            svt_mcd_cond_broadcast(&b->state_cv);
        }
        svt_mcd_mutex_unlock(&b->state_mu);
        return MCD_SUCCESS;
    }

    int rc = mcd_bufs_ensure_pre(s, b);
    if (rc != MCD_SUCCESS) {
        return rc;
    }

    svt_mcd_mutex_lock(&b->state_mu);
    while (b->comp_st == MCD_STAGE_BUILDING) {
        svt_mcd_cond_wait(&b->state_cv, &b->state_mu);
    }
    if (b->comp_st == MCD_STAGE_READY) {
        svt_mcd_mutex_unlock(&b->state_mu);
        return MCD_SUCCESS;
    }
    b->comp_st = MCD_STAGE_BUILDING;
    svt_mcd_mutex_unlock(&b->state_mu);

    const uint64_t t0          = s->stats_enabled ? svt_mcd_now_us() : 0;
    McdFrame*      fr          = &b->frame;
    const uint32_t w0_aln      = mcd_aligned_luma_w(s, fr->planes[0].w);
    const uint32_t h0_aln      = mcd_aligned_luma_h(s, fr->planes[0].h);
    const bool     need_comp   = (s->pipe.comp.count > 0);
    const bool     need_aln    = (w0_aln != fr->planes[0].w) || (h0_aln != fr->planes[0].h);
    void*          comp_buf[3] = {NULL, NULL, NULL};
    McdPlane       comp_pl[3];
    bool           pelset_called = false;

    if (need_comp || need_aln) {
        McdPlane cvis[3];
        for (uint32_t p = 0; p < fr->num_planes; ++p) {
            const uint32_t w_aln_p = (p > 0u) ? (w0_aln >> fr->x_ss) : w0_aln;
            const uint32_t h_aln_p = (p > 0u) ? (h0_aln >> fr->y_ss) : h0_aln;
            const uint32_t phpad   = (p > 0u) ? ((s->pad_comp_h >> fr->x_ss) > 0u ? (s->pad_comp_h >> fr->x_ss) : 1u)
                                              : s->pad_comp_h;
            const uint32_t pvpad   = (p > 0u) ? ((s->pad_comp_v >> fr->y_ss) > 0u ? (s->pad_comp_v >> fr->y_ss) : 1u)
                                              : s->pad_comp_v;
            rc                     = mcd_alloc_padded_plane(
                s, w_aln_p, h_aln_p, fr->planes[p].highbd, &comp_pl[p], &comp_buf[p], phpad, pvpad);
            if (rc != MCD_SUCCESS) {
                break;
            }
            cvis[p]   = comp_pl[p];
            cvis[p].w = fr->planes[p].w;
            cvis[p].h = fr->planes[p].h;
        }
        if (rc == MCD_SUCCESS) {
            rc = mcd_run_spatial_branch(s,
                                        &s->pipe.comp,
                                        s->comp_dft_ctx,
                                        s->comp_tbil_ctx,
                                        s->comp_fr_lut,
                                        fr->planes,
                                        cvis,
                                        fr->num_planes,
                                        fr->x_ss,
                                        fr->y_ss,
                                        fr->bitdepth);
        }
        if (rc == MCD_SUCCESS) {
            for (uint32_t p = 0; p < fr->num_planes; ++p) {
                const uint32_t phpad = (p > 0u) ? ((s->pad_comp_h >> fr->x_ss) > 0u ? (s->pad_comp_h >> fr->x_ss) : 1u)
                                                : s->pad_comp_h;
                const uint32_t pvpad = (p > 0u) ? ((s->pad_comp_v >> fr->y_ss) > 0u ? (s->pad_comp_v >> fr->y_ss) : 1u)
                                                : s->pad_comp_v;
                mcd_extend_and_replicate(&comp_pl[p], fr->planes[p].w, fr->planes[p].h, phpad, pvpad);
            }
            pelset_called = true;
            rc            = svt_mcd_pelset_create_mvu_ex(comp_pl,
                                                         fr->num_planes,
                                                         fr->x_ss,
                                                         fr->y_ss,
                                                         fr->bitdepth,
                                                         s->pad_comp_h,
                                                         s->pad_comp_v,
                                                         (uint32_t)s->pipe.super_comp.pel,
                                                         s->pipe.super_comp.sharp,
                                                         comp_pl,
                                                         true,
                                                         s->buf_pool,
                                                         s->pool,
                                                         (McdPelSet**)&fr->pel);
        }
        if (!pelset_called || rc == MCD_ERR_PARAM) {
            for (uint32_t p = 0; p < 3u; ++p) {
                mcd_free_padded(s, &comp_buf[p]);
            }
        }
    } else {
        const McdPlane* borrow_pl = b->pix_padded ? fr->planes : NULL;
        rc                        = svt_mcd_pelset_create_mvu_ex(fr->planes,
                                                                 fr->num_planes,
                                                                 fr->x_ss,
                                                                 fr->y_ss,
                                                                 fr->bitdepth,
                                                                 s->pad_comp_h,
                                                                 s->pad_comp_v,
                                                                 (uint32_t)s->pipe.super_comp.pel,
                                                                 s->pipe.super_comp.sharp,
                                                                 borrow_pl,
                                                                 false,
                                                                 s->buf_pool,
                                                                 s->pool,
                                                                 (McdPelSet**)&fr->pel);
    }
    mcd_stat_add(s, &s->stat_t_pel_us, t0);

    svt_mcd_mutex_lock(&b->state_mu);
    if (rc == MCD_SUCCESS) {
        fr->pel_valid      = true;
        fr->pel_aliased    = false;
        fr->comp_applied   = need_comp;
        b->pel_borrows_pix = !need_comp && !need_aln && b->pix_padded;
        b->comp_rc         = MCD_SUCCESS;
        b->comp_st         = MCD_STAGE_READY;
    } else {
        fr->pel_valid      = false;
        fr->pel_aliased    = false;
        fr->comp_applied   = false;
        b->pel_borrows_pix = false;
        fr->pel            = NULL;
        b->comp_rc         = rc;
        b->comp_st         = MCD_STAGE_FAILED;
    }
    svt_mcd_cond_broadcast(&b->state_cv);
    svt_mcd_mutex_unlock(&b->state_mu);
    return rc;
}

static void mcd_bg_build_fn(void* ctx) {
    McdBgBuildJob* job = (McdBgBuildJob*)ctx;
    SvtMcdState*   s   = job->s;
    McdBufs*       b   = job->b;

    mcd_lock(s);
    const bool stop = s->closing;
    mcd_unlock(s);

    if (!stop) {
        svt_mcd_pool_frame_enter(s->pool);
        if (mcd_bufs_ensure_pre(s, b) == MCD_SUCCESS && mcd_bufs_ensure_search(s, b) == MCD_SUCCESS &&
            mcd_bufs_ensure_me_pel(s, b) == MCD_SUCCESS) {
            (void)mcd_bufs_ensure_comp_pel(s, b);
        }
        svt_mcd_pool_frame_leave(s->pool);
    }

    mcd_lock(s);
    b->build_queued = false;
    --s->bg_live;
    mcd_bufs_unref(s, b);
    mcd_unlock(s);
}

static void mcd_bg_cancel_fn(void* ctx) {
    McdBgBuildJob* job = (McdBgBuildJob*)ctx;
    SvtMcdState*   s   = job->s;
    McdBufs*       b   = job->b;
    mcd_lock(s);
    b->build_queued = false;
    --s->bg_live;
    mcd_bufs_unref(s, b);
    mcd_unlock(s);
}

// state_mu held; submits an eager background build job onto s->pool when not in budget-managed mode
static void mcd_build_post(SvtMcdState* s, McdBufs* b) {
    const uint32_t n_thr = s->pool ? svt_mcd_pool_num_threads(s->pool) : 0u;
    if (n_thr == 0u || b->build_queued || s->closing || s->budget_mode) {
        return;
    }
    // Cap queued speculative builds so retired frames cannot pile up behind busy foreground work.
    if (s->bg_live >= n_thr) {
        return;
    }
    b->build_queued = true;
    ++b->refs;
    if (!svt_mcd_pool_submit_bg(s->pool, mcd_bg_build_fn, &b->bg_job)) {
        b->build_queued = false;
        mcd_bufs_unref(s, b);
    } else {
        ++s->bg_live;
    }
}

typedef struct McdNeighSlot {
    McdBufs*     neigh;
    int32_t      delta;
    McdMeResult* res;
    int          build_rc;
    int          me_rc;
    bool         borrowed;
} McdNeighSlot;

typedef struct McdNeighJobCtx {
    SvtMcdState*  s;
    McdBufs*      center;
    McdNeighSlot* slots;
    McdBufs**     chain_bufs;
    uint32_t      n_chain_bufs;
    bool          no_hold;
    bool          build_comp_inline;
} McdNeighJobCtx;

static McdBufs* mcd_find_chain_buf(McdBufs* const* chain_bufs, uint32_t n_chain_bufs, uint64_t pic_num) {
    for (uint32_t i = 0; i < n_chain_bufs; ++i) {
        if (chain_bufs[i] && chain_bufs[i]->picture_number == pic_num) {
            return chain_bufs[i];
        }
    }
    return NULL;
}

static int mcd_bufs_ensure_fwd_me(SvtMcdState* s, McdBufs* src_b, McdBufs* dst_b, uint32_t d,
                                  McdBufs* const* chain_bufs, uint32_t n_chain_bufs, McdMeResult** out_res,
                                  bool* out_sc, int* out_me_rc) {
    const uint32_t di = d - 1u;
    *out_res          = NULL;
    *out_sc           = false;
    *out_me_rc        = MCD_SUCCESS;

    svt_mcd_mutex_lock(&src_b->state_mu);
    while (src_b->fwd_me_st[di] == MCD_STAGE_BUILDING) {
        svt_mcd_cond_wait(&src_b->state_cv, &src_b->state_mu);
    }
    if (src_b->fwd_me_st[di] == MCD_STAGE_READY) {
        *out_res   = src_b->fwd_me[di];
        *out_sc    = src_b->fwd_me_sc[di];
        *out_me_rc = src_b->fwd_me_rc[di];
        svt_mcd_mutex_unlock(&src_b->state_mu);
        return MCD_SUCCESS;
    }
    if (src_b->fwd_me_st[di] == MCD_STAGE_FAILED) {
        const int frc = src_b->fwd_me_rc[di];
        svt_mcd_mutex_unlock(&src_b->state_mu);
        return frc;
    }
    svt_mcd_mutex_unlock(&src_b->state_mu);

    McdMeResult* fwd_a     = NULL;
    McdMeResult* fwd_b     = NULL;
    bool         sc_a      = false;
    bool         sc_b      = false;
    int          me_rc_a   = MCD_SUCCESS;
    int          me_rc_b   = MCD_SUCCESS;
    bool         can_chain = false;
    if (d >= 2u && chain_bufs && s->fast_me) {
        McdBufs* mid_b = mcd_find_chain_buf(chain_bufs, n_chain_bufs, src_b->picture_number + (uint64_t)(d - 1u));
        if (mid_b && mid_b != src_b && mid_b != dst_b) {
            const int rc_b = mcd_bufs_ensure_fwd_me(
                s, mid_b, dst_b, 1u, chain_bufs, n_chain_bufs, &fwd_b, &sc_b, &me_rc_b);
            if (rc_b == MCD_SUCCESS && !sc_b && me_rc_b == MCD_SUCCESS && fwd_b) {
                const int rc_a = mcd_bufs_ensure_fwd_me(
                    s, src_b, mid_b, d - 1u, chain_bufs, n_chain_bufs, &fwd_a, &sc_a, &me_rc_a);
                if (rc_a == MCD_SUCCESS && !sc_a && me_rc_a == MCD_SUCCESS && fwd_a) {
                    can_chain = true;
                }
            }
        }
    }

    svt_mcd_mutex_lock(&src_b->state_mu);
    while (src_b->fwd_me_st[di] == MCD_STAGE_BUILDING) {
        svt_mcd_cond_wait(&src_b->state_cv, &src_b->state_mu);
    }
    if (src_b->fwd_me_st[di] == MCD_STAGE_READY) {
        *out_res   = src_b->fwd_me[di];
        *out_sc    = src_b->fwd_me_sc[di];
        *out_me_rc = src_b->fwd_me_rc[di];
        svt_mcd_mutex_unlock(&src_b->state_mu);
        return MCD_SUCCESS;
    }
    if (src_b->fwd_me_st[di] == MCD_STAGE_FAILED) {
        const int frc = src_b->fwd_me_rc[di];
        svt_mcd_mutex_unlock(&src_b->state_mu);
        return frc;
    }
    src_b->fwd_me_st[di] = MCD_STAGE_BUILDING;
    svt_mcd_mutex_unlock(&src_b->state_mu);

    int          build_rc = mcd_bufs_ensure_search(s, src_b);
    McdMeResult* res      = NULL;
    bool         sc_cut   = false;
    int          me_rc    = MCD_SUCCESS;

    if (build_rc == MCD_SUCCESS) {
        build_rc = mcd_bufs_ensure_search(s, dst_b);
    }
    if (build_rc == MCD_SUCCESS) {
        McdFrame* sfr_src = mcd_bufs_search_frame(s, src_b);
        McdFrame* sfr_dst = mcd_bufs_search_frame(s, dst_b);
        build_rc          = mcd_bufs_ensure_me_pel(s, dst_b);
        if (build_rc == MCD_SUCCESS) {
            if (can_chain) {
                const McdRecalcCfg* last_rcfg = (s->pipe.num_recalc > 0u) ? &s->pipe.recalc[s->pipe.num_recalc - 1u]
                                                                          : NULL;
                me_rc                         = svt_mcd_me_chain_and_refine(sfr_src,
                                                                            sfr_dst,
                                                                            fwd_a,
                                                                            fwd_b,
                                                                            d,
                                                                            &s->pipe.analyse,
                                                                            last_rcfg,
                                                                            &s->pipe.degrain,
                                                                            s->buf_pool,
                                                                            s->pool,
                                                                            &res);
            }
            if (!can_chain || me_rc == MCD_ERR_PARAM) {
                mcd_lock(s);
                McdMeScratch* sc = mcd_me_pool_take(s);
                mcd_unlock(s);

                me_rc = svt_mcd_me_analyze_fast_ex(sfr_src,
                                                   sfr_dst,
                                                   -(int32_t)d,
                                                   &s->pipe.analyse,
                                                   &s->pipe.degrain,
                                                   s->fast_me,
                                                   sc,
                                                   s->buf_pool,
                                                   s->pool,
                                                   &res);
                for (uint32_t r = 0; me_rc == MCD_SUCCESS && r < s->pipe.num_recalc; ++r) {
                    me_rc = svt_mcd_me_recalculate_cfg_ex(
                        sfr_src, sfr_dst, &s->pipe.recalc[r], &s->pipe.degrain, s->fast_me, sc, s->pool, res);
                }

                mcd_lock(s);
                mcd_me_pool_put(s, sc);
                mcd_unlock(s);
            }

            if (me_rc != MCD_SUCCESS) {
                svt_mcd_me_result_free(&res);
            }
        }
    }

    svt_mcd_mutex_lock(&src_b->state_mu);
    if (build_rc != MCD_SUCCESS) {
        src_b->fwd_me[di]    = NULL;
        src_b->fwd_me_sc[di] = false;
        src_b->fwd_me_rc[di] = build_rc;
        src_b->fwd_me_st[di] = MCD_STAGE_FAILED;
    } else {
        src_b->fwd_me[di]    = res;
        src_b->fwd_me_sc[di] = sc_cut;
        src_b->fwd_me_rc[di] = me_rc;
        src_b->fwd_me_st[di] = MCD_STAGE_READY;
        *out_res             = res;
        *out_sc              = sc_cut;
        *out_me_rc           = me_rc;
    }
    svt_mcd_cond_broadcast(&src_b->state_cv);
    svt_mcd_mutex_unlock(&src_b->state_mu);
    return build_rc;
}

static void mcd_neigh_job_worker(void* ctx_ptr, uint32_t start, uint32_t end, uint32_t worker_id) {
    (void)worker_id;
    McdNeighJobCtx* ctx     = (McdNeighJobCtx*)ctx_ptr;
    SvtMcdState*    s       = ctx->s;
    McdFrame*       sfr_cur = mcd_bufs_search_frame(s, ctx->center);

    for (uint32_t k = start; k < end; ++k) {
        McdNeighSlot* sl      = &ctx->slots[k];
        McdBufs*      neigh   = sl->neigh;
        McdFrame*     sfr_ref = mcd_bufs_search_frame(s, neigh);

        if (!ctx->no_hold && s->fast_me && sl->delta < 0) {
            // forward-MV cache is fast-mode only; default analyzes each direction directly
            const uint32_t d       = (uint32_t)(-sl->delta);
            McdMeResult*   fwd_res = NULL;
            bool           fwd_sc  = false;
            int            me_rc   = MCD_SUCCESS;
            int            rc      = mcd_bufs_ensure_fwd_me(
                s, ctx->center, neigh, d, ctx->chain_bufs, ctx->n_chain_bufs, &fwd_res, &fwd_sc, &me_rc);
            if (rc != MCD_SUCCESS) {
                sl->build_rc = rc;
                continue;
            }
            if (fwd_sc) {
                sl->build_rc = MCD_SUCCESS;
                sl->me_rc    = MCD_SUCCESS;
                sl->res      = NULL;
                continue;
            }
            if (me_rc != MCD_SUCCESS) {
                sl->build_rc = MCD_SUCCESS;
                sl->me_rc    = me_rc;
                sl->res      = NULL;
                continue;
            }
            if (ctx->build_comp_inline) {
                rc = mcd_bufs_ensure_comp_pel(s, neigh);
                if (rc != MCD_SUCCESS) {
                    sl->build_rc = rc;
                    continue;
                }
                mcd_lock(s);
                mcd_bufs_maybe_recycle_pix(s, neigh);
                mcd_unlock(s);
            }
            sl->build_rc = MCD_SUCCESS;
            sl->me_rc    = MCD_SUCCESS;
            sl->res      = fwd_res;
            sl->borrowed = true;
            continue;
        }

        if (!ctx->no_hold && s->fast_me && sl->delta > 0) {
            // inverted-MV reuse is fast-mode only; default analyzes each direction directly
            const uint32_t d       = (uint32_t)sl->delta;
            McdMeResult*   fwd_res = NULL;
            bool           fwd_sc  = false;
            int            me_rc   = MCD_SUCCESS;
            int            rc      = mcd_bufs_ensure_fwd_me(
                s, neigh, ctx->center, d, ctx->chain_bufs, ctx->n_chain_bufs, &fwd_res, &fwd_sc, &me_rc);
            if (rc != MCD_SUCCESS) {
                sl->build_rc = rc;
                continue;
            }
            if (fwd_sc) {
                sl->build_rc = MCD_SUCCESS;
                sl->me_rc    = MCD_SUCCESS;
                sl->res      = NULL;
                continue;
            }
            if (ctx->build_comp_inline) {
                rc = mcd_bufs_ensure_comp_pel(s, neigh);
            }
            if (rc == MCD_SUCCESS) {
                rc = mcd_bufs_ensure_me_pel(s, neigh);
            }
            if (rc != MCD_SUCCESS) {
                sl->build_rc = rc;
                continue;
            }
            sl->build_rc = MCD_SUCCESS;
            if (ctx->build_comp_inline) {
                mcd_lock(s);
                mcd_bufs_maybe_recycle_pix(s, neigh);
                mcd_unlock(s);
            }

            McdMeResult* rev_res = NULL;
            if (me_rc == MCD_SUCCESS && fwd_res) {
                const McdRecalcCfg* last_rcfg = (s->pipe.num_recalc > 0u) ? &s->pipe.recalc[s->pipe.num_recalc - 1u]
                                                                          : NULL;
                rc                            = svt_mcd_me_invert_and_refine(sfr_cur,
                                                                             sfr_ref,
                                                                             fwd_res,
                                                                             &s->pipe.analyse,
                                                                             last_rcfg,
                                                                             &s->pipe.degrain,
                                                                             s->buf_pool,
                                                                             s->pool,
                                                                             &rev_res);
            } else {
                mcd_lock(s);
                McdMeScratch* sc = mcd_me_pool_take(s);
                mcd_unlock(s);
                rc = svt_mcd_me_analyze_fast_ex(sfr_cur,
                                                sfr_ref,
                                                sl->delta,
                                                &s->pipe.analyse,
                                                &s->pipe.degrain,
                                                s->fast_me,
                                                sc,
                                                s->buf_pool,
                                                s->pool,
                                                &rev_res);
                for (uint32_t r = 0; rc == MCD_SUCCESS && r < s->pipe.num_recalc; ++r) {
                    rc = svt_mcd_me_recalculate_cfg_ex(
                        sfr_cur, sfr_ref, &s->pipe.recalc[r], &s->pipe.degrain, s->fast_me, sc, s->pool, rev_res);
                }
                mcd_lock(s);
                mcd_me_pool_put(s, sc);
                mcd_unlock(s);
            }
            if (rc != MCD_SUCCESS) {
                svt_mcd_me_result_free(&rev_res);
                sl->me_rc = rc;
                sl->res   = NULL;
            } else {
                sl->me_rc = MCD_SUCCESS;
                sl->res   = rev_res;
            }
            sl->borrowed = false;
            continue;
        }

        int rc = mcd_bufs_ensure_search(s, neigh);
        if (rc != MCD_SUCCESS) {
            sl->build_rc = rc;
            continue;
        }
        if (ctx->build_comp_inline) {
            rc = mcd_bufs_ensure_comp_pel(s, neigh);
        }
        if (rc == MCD_SUCCESS) {
            rc = mcd_bufs_ensure_me_pel(s, neigh);
        }
        if (rc != MCD_SUCCESS) {
            sl->build_rc = rc;
            continue;
        }
        sl->build_rc = MCD_SUCCESS;

        mcd_lock(s);
        if (ctx->build_comp_inline) {
            mcd_bufs_maybe_recycle_pix(s, neigh);
        }
        McdMeScratch* sc = mcd_me_pool_take(s);
        mcd_unlock(s);

        McdMeResult* res = NULL;
        rc               = svt_mcd_me_analyze_fast_ex(sfr_cur,
                                                      sfr_ref,
                                                      sl->delta,
                                                      &s->pipe.analyse,
                                                      &s->pipe.degrain,
                                                      s->fast_me,
                                                      sc,
                                                      s->buf_pool,
                                                      s->pool,
                                                      &res);
        for (uint32_t r = 0; rc == MCD_SUCCESS && r < s->pipe.num_recalc; ++r) {
            rc = svt_mcd_me_recalculate_cfg_ex(
                sfr_cur, sfr_ref, &s->pipe.recalc[r], &s->pipe.degrain, s->fast_me, sc, s->pool, res);
        }

        mcd_lock(s);
        mcd_me_pool_put(s, sc);
        mcd_unlock(s);

        if (rc != MCD_SUCCESS) {
            svt_mcd_me_result_free(&res);
            sl->me_rc = rc;
            sl->res   = NULL;
        } else {
            sl->me_rc = MCD_SUCCESS;
            sl->res   = res;
        }
        sl->borrowed = false;
    }
}

// runs outside s->state_mu (pop refs keep buffers alive); MCD_ERR_PARAM = nothing to denoise, other MCD = picture untouched
static int mcd_denoise_center(SvtMcdState* s, McdPopped* pop) {
    const uint64_t t_total0 = s->stats_enabled ? svt_mcd_now_us() : 0;
    McdBufs*       center   = pop->center;
    McdFrame*      fr       = &center->frame;
    svt_mcd_pool_frame_enter(s->pool);
    int rc = mcd_bufs_ensure_pre(s, center);
    if (rc == MCD_SUCCESS) {
        rc = mcd_bufs_ensure_search(s, center);
    }
    if (rc) {
        svt_mcd_pool_frame_leave(s->pool);
        mcd_stat_add(s, &s->stat_t_total_us, t_total0);
        return rc;
    }

    McdNeighSlot slots[2 * MCD_MAX_TR];
    uint32_t     n_compat = 0;
    for (uint32_t i = 0; i < pop->n_neigh; ++i) {
        McdBufs* neigh = pop->neigh[i];
        if (neigh->frame.planes[0].w != fr->planes[0].w || neigh->frame.planes[0].h != fr->planes[0].h ||
            neigh->frame.bitdepth != fr->bitdepth || neigh->frame.x_ss != fr->x_ss || neigh->frame.y_ss != fr->y_ss ||
            neigh->frame.num_planes != fr->num_planes) {
            continue; // dynamic format/resolution mismatch: skip this neighbour
        }
        slots[n_compat].neigh    = neigh;
        slots[n_compat].delta    = pop->neigh_delta[i];
        slots[n_compat].res      = NULL;
        slots[n_compat].build_rc = MCD_SUCCESS;
        slots[n_compat].me_rc    = MCD_SUCCESS;
        slots[n_compat].borrowed = false;
        ++n_compat;
    }

    const McdFrame*    refs[2 * MCD_MAX_TR];
    const McdMeResult* results[2 * MCD_MAX_TR];
    McdMeResult*       own[2 * MCD_MAX_TR];
    bool               is_owned[2 * MCD_MAX_TR];
    int32_t            ref_deltas[2 * MCD_MAX_TR];
    uint32_t           n_refs = 0;

    if (n_compat > 0) {
        McdBufs* chain_bufs[2 * MCD_MAX_TR + 1];
        McdBufs* trim_frames[2 * MCD_MAX_TR + 1];
        uint32_t n_trim       = 0;
        chain_bufs[0]         = center;
        trim_frames[n_trim++] = center;
        for (uint32_t k = 0; k < n_compat; ++k) {
            chain_bufs[k + 1u]    = slots[k].neigh;
            trim_frames[n_trim++] = slots[k].neigh;
        }
        bool build_comp_inline = !s->budget_mode;
        if (s->budget_mode) {
            const size_t search_reserve = (size_t)n_compat * mcd_search_reserve_per_frame(s, center);
            size_t       comp_reserve   = 0;
            for (uint32_t k = 0; k < n_compat; ++k) {
                comp_reserve += mcd_comp_pel_reserve_for_frame(s, slots[k].neigh);
            }
            mcd_trim_caches_for_budget(s, trim_frames, n_trim, search_reserve);
            build_comp_inline = (s->mem_budget == 0 ||
                                 mcd_live_slab_bytes(s) + search_reserve + comp_reserve <= s->mem_budget);
        }
        const uint64_t t_me0 = s->stats_enabled ? svt_mcd_now_us() : 0;
        McdNeighJobCtx nctx  = {s, center, slots, chain_bufs, n_compat + 1u, pop->no_hold, build_comp_inline};
        svt_mcd_pool_parallel_for_nested(s->pool, n_compat, 1u, mcd_neigh_job_worker, &nctx);
        mcd_stat_add(s, &s->stat_t_me_us, t_me0);

        if (!build_comp_inline) {
            size_t comp_reserve = 0;
            for (uint32_t k = 0; k < n_compat; ++k) {
                if (slots[k].build_rc == MCD_SUCCESS && slots[k].me_rc == MCD_SUCCESS && slots[k].res) {
                    comp_reserve += mcd_comp_pel_reserve_for_frame(s, slots[k].neigh);
                }
            }
            if (s->mem_budget > 0 && mcd_live_slab_bytes(s) + comp_reserve > s->mem_budget) {
                mcd_bufs_release_search_caches(s, center);
                for (uint32_t k = 0; k < n_compat; ++k) {
                    if (mcd_live_slab_bytes(s) + comp_reserve <= s->mem_budget) {
                        break;
                    }
                    mcd_bufs_release_search_caches(s, slots[k].neigh);
                }
            }
            for (uint32_t k = 0; k < n_compat; ++k) {
                if (slots[k].build_rc == MCD_SUCCESS && slots[k].me_rc == MCD_SUCCESS && slots[k].res) {
                    const int crc = mcd_bufs_ensure_comp_pel(s, slots[k].neigh);
                    if (crc != MCD_SUCCESS) {
                        slots[k].build_rc = crc;
                    } else {
                        mcd_lock(s);
                        mcd_bufs_maybe_recycle_pix(s, slots[k].neigh);
                        mcd_unlock(s);
                    }
                }
            }
            if (s->mem_budget > 0) {
                size_t live = mcd_live_slab_bytes(s);
                for (uint32_t k = 0; k < n_compat && live > s->mem_budget; ++k) {
                    mcd_bufs_release_fwd_me(s, slots[k].neigh);
                    live = mcd_live_slab_bytes(s);
                }
            }
        }

        // past-then-future order preserved deterministically
        for (uint32_t k = 0; k < n_compat; ++k) {
            if (slots[k].build_rc != MCD_SUCCESS) {
                rc = slots[k].build_rc;
                for (uint32_t j = 0; j < n_compat; ++j) {
                    if (!slots[j].borrowed) {
                        svt_mcd_me_result_free(&slots[j].res);
                    }
                }
                svt_mcd_pool_frame_leave(s->pool);
                mcd_stat_add(s, &s->stat_t_total_us, t_total0);
                return rc;
            }
            if (slots[k].me_rc != MCD_SUCCESS) {
                SVT_WARN("MC denoiser: motion analysis failed for picture %" PRIu64 " delta=%d (rc=%d), skipping ref\n",
                         pop->picture_number,
                         slots[k].delta,
                         slots[k].me_rc);
                continue;
            }
            if (!slots[k].res) {
                continue; // coarse scene-change detector discarded this neighbor
            }
            refs[n_refs]       = &slots[k].neigh->frame;
            results[n_refs]    = slots[k].res;
            own[n_refs]        = slots[k].res;
            is_owned[n_refs]   = !slots[k].borrowed;
            ref_deltas[n_refs] = slots[k].delta;
            slots[k].res       = NULL;
            ++n_refs;
        }
    }

    if (n_refs == 0 && s->pipe.pre.count == 0) {
        svt_mcd_pool_frame_leave(s->pool);
        mcd_stat_add(s, &s->stat_t_total_us, t_total0);
        return MCD_ERR_PARAM; // no neighbours and no pre-filter
    }

    {
        const bool direct_u8_wb  = !fr->planes[0].highbd && pop->pcs && pop->pcs->enhanced_pic;
        const bool direct_10b_wb = fr->planes[0].highbd && fr->bitdepth == 10u && pop->pcs && pop->pcs->enhanced_pic &&
            pop->pcs->enhanced_pic->buffer_bit_inc[0] != NULL;
        McdPlane     dst[3];
        McdPackedDst packed;
        memset(&packed, 0, sizeof(packed));
        for (uint32_t p = 0; p < fr->num_planes; ++p) {
            if (direct_u8_wb) {
                dst[p].w      = fr->planes[p].w;
                dst[p].h      = fr->planes[p].h;
                dst[p].stride = pop->pcs->enhanced_pic->stride[p];
                dst[p].highbd = false;
                dst[p].data   = pop->pcs->enhanced_pic->buffer[p];
            } else if (direct_10b_wb) {
                packed.out8b[p]        = pop->pcs->enhanced_pic->buffer[p];
                packed.out8b_stride[p] = pop->pcs->enhanced_pic->stride[p];
                packed.out2b[p]        = pop->pcs->enhanced_pic->buffer_bit_inc[p];
                packed.out2b_stride[p] = pop->pcs->enhanced_pic->stride_bit_inc[p] >> 2;
            } else {
                const size_t esz = fr->planes[p].highbd ? sizeof(uint16_t) : sizeof(uint8_t);
                if (!center->out_buf[p]) {
                    center->out_buf[p] = svt_mcd_buf_pool_acquire(s->buf_pool,
                                                                  (size_t)fr->planes[p].w * fr->planes[p].h * esz);
                }
                if (!center->out_buf[p]) {
                    rc = MCD_ERR_NOMEM;
                    goto fail;
                }
                dst[p].w      = fr->planes[p].w;
                dst[p].h      = fr->planes[p].h;
                dst[p].stride = fr->planes[p].w;
                dst[p].highbd = fr->planes[p].highbd;
                dst[p].data   = center->out_buf[p];
            }
        }

        mcd_lock(s);
        McdDegrainScratch* dsc = mcd_degrain_pool_take(s);
        mcd_unlock(s);

        const uint64_t t_dg0 = s->stats_enabled ? svt_mcd_now_us() : 0;
        if (direct_10b_wb) {
            rc = svt_mcd_degrain_frame_cfg_packed(fr,
                                                  refs,
                                                  results,
                                                  ref_deltas,
                                                  n_refs,
                                                  &s->pipe.degrain,
                                                  s->ov_cache,
                                                  dsc,
                                                  s->buf_pool,
                                                  s->pool,
                                                  &packed);
        } else {
            rc = svt_mcd_degrain_frame_cfg_ex(
                fr, refs, results, ref_deltas, n_refs, &s->pipe.degrain, s->ov_cache, dsc, s->buf_pool, s->pool, dst);
        }
        mcd_stat_add(s, &s->stat_t_degrain_us, t_dg0);

        mcd_lock(s);
        mcd_degrain_pool_put(s, dsc);
        mcd_unlock(s);

        if (rc == MCD_SUCCESS) {
            if (!direct_u8_wb && !direct_10b_wb) {
                mcd_write_back(center, pop->pcs->enhanced_pic);
            }
            if (pop->pcs->overlay_ppcs_ptr && pop->pcs->overlay_ppcs_ptr->enhanced_pic) {
                mcd_copy_pic_denoised(pop->pcs->enhanced_pic, pop->pcs->overlay_ppcs_ptr->enhanced_pic, &center->frame);
            }
        }
        for (uint32_t p = 0; p < 3u; ++p) {
            if (center->out_buf[p]) {
                svt_mcd_buf_pool_release(s->buf_pool, center->out_buf[p]);
                center->out_buf[p] = NULL;
            }
        }
    }

fail:
    svt_mcd_pool_frame_leave(s->pool);
    for (uint32_t i = 0; i < n_refs; ++i) {
        if (is_owned[i]) {
            svt_mcd_me_result_free(&own[i]);
        }
    }
    if (s->budget_mode && s->mem_budget > 0 && mcd_live_slab_bytes(s) > s->mem_budget) {
        mcd_bufs_release_fwd_me(s, center);
    }
    if (s->stats_enabled) {
        atomic_fetch_add_explicit(&s->stat_frames, 1u, memory_order_relaxed);
        mcd_stat_add(s, &s->stat_t_total_us, t_total0);
    }
    return rc;
}

static EbErrorType mcd_init_branch_contexts(const McdFilterBranch* branch, uint32_t bd, bool full_range,
                                            McdDftCtx** dft_ctxs, McdTbilCtx** tbil_ctxs, McdFullRangeLut* fr_luts) {
    for (uint32_t i = 0; i < branch->count; ++i) {
        if (branch->filters[i].kind == MCD_FILT_DFTTEST) {
            if (svt_mcd_dfttest_ctx_create_cfg(&branch->filters[i].u.dft, &dft_ctxs[i]) != MCD_SUCCESS) {
                return EB_ErrorInsufficientResources;
            }
        } else if (branch->filters[i].kind == MCD_FILT_TBILATERAL) {
            if (svt_mcd_tbil_ctx_create(&branch->filters[i].u.tbil, bd, &tbil_ctxs[i]) != MCD_SUCCESS) {
                return EB_ErrorInsufficientResources;
            }
        } else if (branch->filters[i].kind == MCD_FILT_FULLRANGE) {
            if (svt_mcd_fullrange_lut_init(&fr_luts[i],
                                           bd,
                                           full_range,
                                           branch->filters[i].u.fullrange.slope,
                                           branch->filters[i].u.fullrange.smooth) != MCD_SUCCESS) {
                return EB_ErrorInsufficientResources;
            }
        }
    }
    return EB_ErrorNone;
}

EbErrorType svt_mcd_state_create(void** state_ptr, const EbSvtAv1EncConfiguration* cfg) {
    SvtMcdState* s = NULL;

    *state_ptr = NULL;
    EB_MALLOC(s, sizeof(*s));
    memset(s, 0, sizeof(*s));

    {
        char        errbuf[256] = {0};
        EbErrorType prc         = svt_mcd_pipeline_resolve(cfg, &s->pipe, errbuf, sizeof(errbuf));
        if (prc == EB_ErrorNone) {
            const uint32_t x_ss = (cfg->encoder_color_format == EB_YUV420 || cfg->encoder_color_format == EB_YUV422)
                ? 1u
                : 0u;
            const uint32_t y_ss = (cfg->encoder_color_format == EB_YUV420) ? 1u : 0u;
            prc                 = svt_mcd_pipeline_validate_format(&s->pipe, x_ss, y_ss, errbuf, sizeof(errbuf));
        }
        if (prc != EB_ErrorNone) {
            SVT_ERROR("mc-denoise pipeline error: %s\n", errbuf[0] ? errbuf : "invalid configuration");
            EB_FREE(s);
            return prc;
        }
    }

    const uint32_t bd        = cfg->encoder_bit_depth >= 8 ? cfg->encoder_bit_depth : 8u;
    s->stats_enabled         = (getenv("MCD_STATS") != NULL);
    s->fast_me               = (cfg->mc_denoise_fast != 0);
    s->search_8bit           = (bd > 8u) && (cfg->mc_denoise_fast != 0);
    const uint32_t search_bd = s->search_8bit ? 8u : bd;
    s->pad_search_h          = (uint32_t)s->pipe.super_search.hpad;
    s->pad_search_v          = (uint32_t)s->pipe.super_search.vpad;
    s->pad_comp_h            = (uint32_t)s->pipe.super_comp.hpad;
    s->pad_comp_v            = (uint32_t)s->pipe.super_comp.vpad;
    s->share_search_comp_pel = !s->search_8bit &&
        (s->pipe.search.count == 0 && s->pipe.comp.count == 0 && s->pipe.super_search.pel == s->pipe.super_comp.pel &&
         s->pipe.super_search.sharp == s->pipe.super_comp.sharp &&
         s->pipe.super_search.hpad == s->pipe.super_comp.hpad && s->pipe.super_search.vpad == s->pipe.super_comp.vpad &&
         s->pipe.super_search.chroma == s->pipe.super_comp.chroma);
    s->full_range             = (cfg->color_range == EB_CR_FULL_RANGE);
    s->chroma_sample_position = (uint32_t)cfg->chroma_sample_position;

    s->ring_len = 2u * (uint32_t)s->pipe.degrain.tr + 1u;
    EB_MALLOC_NO_CHECK(s->ring, sizeof(McdSlot) * s->ring_len);
    if (!s->ring) {
        EB_FREE(s);
        return EB_ErrorInsufficientResources;
    }
    memset(s->ring, 0, sizeof(McdSlot) * s->ring_len);

    if (!mcd_lock_init(s)) {
        EB_FREE(s->ring);
        EB_FREE(s);
        return EB_ErrorInsufficientResources;
    }

    const uint64_t frame_bytes = (uint64_t)cfg->source_width * (uint64_t)cfg->source_height * (bd > 8u ? 2ull : 1ull);
    const uint64_t want_pool   = frame_bytes * (uint64_t)(s->ring_len + 4u) * 16ull;
    uint64_t       live_budget = want_pool;
    if (live_budget < 512ull * 1024ull * 1024ull) {
        live_budget = 512ull * 1024ull * 1024ull;
    }
    if (live_budget > 4ull * 1024ull * 1024ull * 1024ull) {
        live_budget = 4ull * 1024ull * 1024ull * 1024ull;
    }
    if (cfg->mc_denoise_mem_limit) {
        live_budget = (uint64_t)cfg->mc_denoise_mem_limit * 1024ull * 1024ull;
    }
    if (live_budget < 64ull * 1024ull * 1024ull) {
        live_budget = 64ull * 1024ull * 1024ull;
    }
    s->mem_budget             = (size_t)live_budget;
    s->est_frame_bytes        = mcd_estimate_frame_bytes(s, cfg, bd);
    const uint64_t est_window = cfg->mc_denoise_mem_limit
        ? ((uint64_t)(s->ring_len + 4u) * (uint64_t)s->est_frame_bytes * 2ull)
        : ((uint64_t)(s->ring_len + 2u) * (uint64_t)s->est_frame_bytes);
    s->budget_mode            = (est_window > live_budget);
    uint64_t pool_cap         = MCD_BUF_POOL_MAX_BYTES;
    if (want_pool > pool_cap) {
        pool_cap = want_pool;
    }
    const uint64_t hard_cap = 1536ull * 1024ull * 1024ull;
    if (pool_cap > hard_cap) {
        pool_cap = hard_cap;
    }
    if (s->budget_mode) {
        const uint64_t cache_cap = live_budget / 4ull;
        if (pool_cap > cache_cap) {
            pool_cap = cache_cap;
        }
        if (pool_cap < 128ull * 1024ull * 1024ull) {
            pool_cap = (live_budget < 128ull * 1024ull * 1024ull) ? live_budget : (128ull * 1024ull * 1024ull);
        }
    }
    if (svt_mcd_buf_pool_create(pool_cap, &s->buf_pool) != MCD_SUCCESS) {
        mcd_lock_destroy(s);
        EB_FREE(s->ring);
        EB_FREE(s);
        return EB_ErrorInsufficientResources;
    }

    uint32_t pool_threads = 0u;
    if (cfg->level_of_parallelism != 1) {
        const uint32_t cpus = svt_mcd_cpu_count();
        pool_threads        = cpus / 2u;
        if (cfg->level_of_parallelism > 1u && cfg->level_of_parallelism < pool_threads) {
            pool_threads = cfg->level_of_parallelism;
        }
        if (pool_threads < 2u) {
            pool_threads = 2u;
        }
        if (pool_threads > 8u) {
            pool_threads = 8u;
        }
    }
    if (svt_mcd_pool_create(pool_threads, &s->pool) != MCD_SUCCESS) {
        svt_mcd_buf_pool_destroy(&s->buf_pool);
        mcd_lock_destroy(s);
        EB_FREE(s->ring);
        EB_FREE(s);
        return EB_ErrorInsufficientResources;
    }

    EbErrorType rc = svt_mcd_overlap_cache_create(&s->ov_cache) == MCD_SUCCESS ? EB_ErrorNone
                                                                               : EB_ErrorInsufficientResources;
    if (rc == EB_ErrorNone) {
        rc = mcd_init_branch_contexts(&s->pipe.pre, bd, s->full_range, s->pre_dft_ctx, s->pre_tbil_ctx, s->pre_fr_lut);
        if (rc == EB_ErrorNone) {
            rc = mcd_init_branch_contexts(
                &s->pipe.search, search_bd, s->full_range, s->search_dft_ctx, s->search_tbil_ctx, s->search_fr_lut);
        }
        if (rc == EB_ErrorNone) {
            rc = mcd_init_branch_contexts(
                &s->pipe.comp, bd, s->full_range, s->comp_dft_ctx, s->comp_tbil_ctx, s->comp_fr_lut);
        }
    }
    if (rc != EB_ErrorNone) {
        for (uint32_t i = 0; i < MCD_MAX_BRANCH_FILTERS; ++i) {
            svt_mcd_dfttest_ctx_destroy(&s->pre_dft_ctx[i]);
            svt_mcd_dfttest_ctx_destroy(&s->search_dft_ctx[i]);
            svt_mcd_dfttest_ctx_destroy(&s->comp_dft_ctx[i]);
            svt_mcd_tbil_ctx_destroy(&s->pre_tbil_ctx[i]);
            svt_mcd_tbil_ctx_destroy(&s->search_tbil_ctx[i]);
            svt_mcd_tbil_ctx_destroy(&s->comp_tbil_ctx[i]);
        }
        svt_mcd_overlap_cache_destroy(&s->ov_cache);
        svt_mcd_pool_destroy(&s->pool, NULL);
        svt_mcd_buf_pool_destroy(&s->buf_pool);
        mcd_lock_destroy(s);
        EB_FREE(s->ring);
        EB_FREE(s);
        *state_ptr = NULL;
        return rc;
    }

    *state_ptr = s;
    return EB_ErrorNone;
}

void svt_mcd_state_destroy(void** state_ptr) {
    SvtMcdState* s = (SvtMcdState*)*state_ptr;
    if (!s) {
        return;
    }

    mcd_lock(s);
    s->closing = true;
    while (s->in_flight > 0) {
        svt_mcd_cond_wait(&s->done_cv, &s->state_mu);
    }
    while (s->in_copy > 0) {
        mcd_wait_wm(s);
    }
    mcd_unlock(s);

    // Stop unified worker pool & cancel any queued bg builds before freeing ring/buffers
    svt_mcd_pool_destroy(&s->pool, mcd_bg_cancel_fn);

    for (uint32_t i = 0; i < s->ring_len; ++i) {
        mcd_bufs_unref(s, s->ring[i].buf);
        s->ring[i].buf = NULL;
    }
    while (s->free_bufs) {
        McdBufs* b   = s->free_bufs;
        s->free_bufs = b->free_next;
        b->free_next = NULL;
        mcd_bufs_destroy(s, b);
    }
    s->free_bufs_n = 0;
    for (uint32_t i = 0; i < s->me_pool_n; ++i) {
        svt_mcd_me_scratch_destroy(&s->me_pool[i]);
    }
    s->me_pool_n = 0;
    for (uint32_t i = 0; i < s->degrain_pool_n; ++i) {
        svt_mcd_degrain_scratch_destroy(&s->degrain_pool[i]);
    }
    s->degrain_pool_n = 0;
    svt_mcd_overlap_cache_destroy(&s->ov_cache);
    for (uint32_t i = 0; i < MCD_MAX_BRANCH_FILTERS; ++i) {
        svt_mcd_dfttest_ctx_destroy(&s->pre_dft_ctx[i]);
        svt_mcd_dfttest_ctx_destroy(&s->search_dft_ctx[i]);
        svt_mcd_dfttest_ctx_destroy(&s->comp_dft_ctx[i]);
        svt_mcd_tbil_ctx_destroy(&s->pre_tbil_ctx[i]);
        svt_mcd_tbil_ctx_destroy(&s->search_tbil_ctx[i]);
        svt_mcd_tbil_ctx_destroy(&s->comp_tbil_ctx[i]);
    }

    if (s->stats_enabled) {
        McdBufPoolStats ps;
        memset(&ps, 0, sizeof(ps));
        svt_mcd_buf_pool_get_stats(s->buf_pool, &ps);
        SVT_INFO("MC denoiser stats: frames=%" PRIu64 " pre_us=%" PRIu64 " search_us=%" PRIu64 " pel_us=%" PRIu64
                 " me_us=%" PRIu64 " degrain_us=%" PRIu64 " total_us=%" PRIu64,
                 atomic_load_explicit(&s->stat_frames, memory_order_relaxed),
                 atomic_load_explicit(&s->stat_t_pre_us, memory_order_relaxed),
                 atomic_load_explicit(&s->stat_t_search_us, memory_order_relaxed),
                 atomic_load_explicit(&s->stat_t_pel_us, memory_order_relaxed),
                 atomic_load_explicit(&s->stat_t_me_us, memory_order_relaxed),
                 atomic_load_explicit(&s->stat_t_degrain_us, memory_order_relaxed),
                 atomic_load_explicit(&s->stat_t_total_us, memory_order_relaxed));
        SVT_INFO("MC denoiser pool stats: hits=%" PRIu64 " misses=%" PRIu64 " evictions=%" PRIu64
                 " peak_bytes=%zu live_peak=%zu\n",
                 ps.hits,
                 ps.misses,
                 ps.evictions,
                 ps.peak_cached_bytes,
                 ps.peak_live_bytes);
    }

    // Destroy slab pool LAST after every slab owner has released back to it
    svt_mcd_buf_pool_destroy(&s->buf_pool);
    EB_FREE(s->ring);
    mcd_lock_destroy(s);
    EB_FREE(s);
    *state_ptr = NULL;
}

// s->mutex held; refs center + settled neighbours in past-then-future order
static void mcd_pop_resolve(SvtMcdState* s, McdPopped* pop) {
    pop->center  = NULL;
    pop->n_neigh = 0;
    {
        McdBufs* b = s->ring[pop->picture_number % s->ring_len].buf;
        if (b && b->valid && b->picture_number == pop->picture_number) {
            ++b->refs;
            pop->center = b;
        }
    }
    for (int32_t pass = 0; pass < 2; ++pass) {
        for (uint32_t d = 1; d <= s->pipe.degrain.tr; ++d) {
            const int64_t neigh_num = (int64_t)pop->picture_number + (pass == 0 ? -(int64_t)d : (int64_t)d);
            if (neigh_num < 0) {
                continue; // start of stream: fewer refs
            }
            McdBufs* cand = s->ring[(uint64_t)neigh_num % s->ring_len].buf;
            if (cand && cand->valid && cand->picture_number == (uint64_t)neigh_num && cand != pop->center) {
                ++cand->refs;
                pop->neigh[pop->n_neigh]       = cand;
                pop->neigh_delta[pop->n_neigh] = (pass == 0) ? (int32_t)d : -(int32_t)d;
                ++pop->n_neigh;
            }
        }
    }
    ++s->in_flight;
}

static void mcd_hold_push(SvtMcdState* s, EbObjectWrapper* wrapper, struct PictureParentControlSet* pcs,
                          uint64_t picture_number) {
    uint32_t pos = s->hold_count;
    while (pos > 0 && s->hold[pos - 1].picture_number > picture_number) {
        s->hold[pos] = s->hold[pos - 1];
        --pos;
    }
    s->hold[pos].wrapper        = wrapper;
    s->hold[pos].pcs            = pcs;
    s->hold[pos].picture_number = picture_number;
    ++s->hold_count;
}

static void mcd_release_head(SvtMcdState* s, EbObjectWrapper** out_wrappers, struct PictureParentControlSet** out_pcs,
                             uint32_t* n_out);

// never emits past the caller's output array
static void mcd_release_ready_heads(SvtMcdState* s, EbObjectWrapper** out_wrappers,
                                    struct PictureParentControlSet** out_pcs, uint32_t* n_out) {
    while (s->hold_count > 0 && *n_out < SVT_MCD_MAX_EMITTED && s->watermark_valid &&
           s->hold[0].picture_number + s->pipe.degrain.tr <= s->watermark) {
        mcd_release_head(s, out_wrappers, out_pcs, n_out);
    }
}

// state mutex held; queue must be non-empty
static void mcd_hold_pop(SvtMcdState* s, McdPopped* pop) {
    McdHold* head       = &s->hold[0];
    pop->wrapper        = head->wrapper;
    pop->pcs            = head->pcs;
    pop->picture_number = head->picture_number;
    pop->no_hold        = false;
    --s->hold_count;
    memmove(&s->hold[0], &s->hold[1], sizeof(McdHold) * s->hold_count);
    mcd_pop_resolve(s, pop);
}

static int mcd_run_popped_denoise(SvtMcdState* s, McdPopped* pop) {
    int result = 0;
    if (s->budget_mode) {
        svt_mcd_mutex_lock(&s->work_mu);
    }
    if (pop->center && pop->pcs && pop->pcs->enhanced_pic) {
        const int rc = mcd_denoise_center(s, pop);
        if (rc != MCD_SUCCESS && rc != MCD_ERR_PARAM) {
            SVT_ERROR("MC denoiser: failed to denoise picture %" PRIu64 " (rc=%d), passing it through undenoised\n",
                      pop->picture_number,
                      rc);
            result = 0;
        } else {
            // ERR_PARAM = undenoised pass-through (never retried), so recyclable too
            result = 1;
        }
    }
    if (s->budget_mode) {
        svt_mcd_mutex_unlock(&s->work_mu);
    }
    return result;
}

// s->state_mu held; emits and unrefs one already-denoised popped entry
static void mcd_finish_popped_locked(SvtMcdState* s, McdPopped* pop, int denoised, EbObjectWrapper** out_wrappers,
                                     struct PictureParentControlSet** out_pcs, uint32_t* n_out) {
    if (pop->center) {
        pop->center->denoised = denoised;
        mcd_bufs_maybe_recycle_pix(s, pop->center);
    }

    out_wrappers[*n_out] = pop->wrapper;
    out_pcs[*n_out]      = pop->pcs;
    ++(*n_out);
    if (--s->in_flight == 0 && s->closing) {
        svt_mcd_cond_broadcast(&s->done_cv);
    }
    if (pop->center) {
        mcd_bufs_unref(s, pop->center);
    }
    for (uint32_t i = 0; i < pop->n_neigh; ++i) {
        mcd_bufs_unref(s, pop->neigh[i]);
    }
    const uint64_t tr = (uint64_t)s->pipe.degrain.tr;
    for (uint32_t i = 0; i < s->ring_len; ++i) {
        McdBufs* b = s->ring[i].buf;
        if (b && b->valid && b->refs == 1 && b->picture_number + tr <= pop->picture_number) {
            mcd_bufs_reset(s, b);
        }
    }
}

// runs the denoise outside state_mu, then finishes under it
static void mcd_release_popped(SvtMcdState* s, McdPopped* pop, EbObjectWrapper** out_wrappers,
                               struct PictureParentControlSet** out_pcs, uint32_t* n_out) {
    mcd_unlock(s);
    const int denoised = mcd_run_popped_denoise(s, pop);
    mcd_lock(s);
    mcd_finish_popped_locked(s, pop, denoised, out_wrappers, out_pcs, n_out);
}

static void mcd_release_head(SvtMcdState* s, EbObjectWrapper** out_wrappers, struct PictureParentControlSet** out_pcs,
                             uint32_t* n_out) {
    McdPopped pop;
    mcd_hold_pop(s, &pop);
    mcd_release_popped(s, &pop, out_wrappers, out_pcs, n_out);
}

typedef struct McdEosCtx {
    SvtMcdState* s;
    McdPopped*   pops;
    int*         denoised;
} McdEosCtx;

static void mcd_eos_worker(void* ctx_ptr, uint32_t start, uint32_t end, uint32_t worker_id) {
    (void)worker_id;
    McdEosCtx* ctx = (McdEosCtx*)ctx_ptr;
    for (uint32_t i = start; i < end; ++i) {
        ctx->denoised[i] = mcd_run_popped_denoise(ctx->s, &ctx->pops[i]);
    }
}

// drain on the EOS-flagged pcs only; FIFO-ordered after every real picture, so tail neighbours match a serial arrival
static void mcd_eos_flush(SvtMcdState* s, EbObjectWrapper** out_wrappers, struct PictureParentControlSet** out_pcs,
                          uint32_t* n_out) {
    const uint32_t quota = SVT_MCD_MAX_EMITTED - *n_out;
    const uint32_t n_pop = (s->hold_count < quota) ? s->hold_count : quota;
    if (n_pop == 0u) {
        return;
    }
    if (n_pop == 1u || s->budget_mode || !s->pool || svt_mcd_pool_num_threads(s->pool) == 0u) {
        for (uint32_t i = 0; i < n_pop; ++i) {
            mcd_release_head(s, out_wrappers, out_pcs, n_out);
        }
        return;
    }

    McdPopped pops[SVT_MCD_MAX_RELEASED];
    int       denoised[SVT_MCD_MAX_RELEASED];
    for (uint32_t i = 0; i < n_pop; ++i) {
        mcd_hold_pop(s, &pops[i]);
        denoised[i] = 0;
    }
    mcd_unlock(s);
    McdEosCtx ctx = {s, pops, denoised};
    svt_mcd_pool_parallel_for_nested(s->pool, n_pop, 1u, mcd_eos_worker, &ctx);
    mcd_lock(s);
    for (uint32_t i = 0; i < n_pop; ++i) {
        mcd_finish_popped_locked(s, &pops[i], denoised[i], out_wrappers, out_pcs, n_out);
    }
}

// settle a number that passed the hook without a copy; ordered arrivals advance the watermark, out-of-order record a bit
static void mcd_settle_ordered(SvtMcdState* s, uint64_t picture_number) {
    bool changed = false;
    if (!s->watermark_valid) {
        if (picture_number == 0) {
            s->watermark       = 0;
            s->watermark_valid = true;
            changed            = true;
            // drain settles recorded before picture 0
            while (s->settled_bits & 1) {
                ++s->watermark;
                s->settled_bits >>= 1;
            }
        } else if (picture_number < 64) {
            s->settled_bits |= 1ull << picture_number;
        }
    } else if (picture_number > s->watermark) {
        const uint64_t prev = s->watermark;
        const uint64_t off  = picture_number - (s->watermark + 1);
        if (off < 64) {
            s->settled_bits |= 1ull << off;
        }
        while (s->settled_bits & 1) {
            ++s->watermark;
            s->settled_bits >>= 1;
        }
        changed = (s->watermark != prev);
    }
    if (changed) {
        mcd_signal_wm(s);
    }
}

uint32_t svt_mcd_pa_arrival(void* state, struct PictureParentControlSet* pcs, EbObjectWrapper* pcs_wrapper,
                            EbObjectWrapper** out_wrappers, struct PictureParentControlSet** out_pcs) {
    SvtMcdState*        s     = (SvtMcdState*)state;
    SequenceControlSet* scs   = pcs->scs;
    uint32_t            n_out = 0;

    mcd_lock(s);

    // flush on the EOS-flagged pcs only; the terminating-flag fallback raced in-flight pictures (nondeterministic output / deadlocks)
    const bool eos = pcs->end_of_sequence_flag;
    // low-delay and single-frame AVIF disable future-frame holding; video/all-intra hold up to tr future frames so frame 0 is denoised
    const bool no_hold = (scs->static_config.pred_structure == LOW_DELAY) || scs->static_config.avif;

    if (!pcs->is_overlay) {
        // Copy pixels concurrently before waiting on watermark so PA arrivals overlap 10-bit packing & pool acquisition
        McdBufs* b       = mcd_bufs_alloc(s);
        int      copy_rc = MCD_ERR_NOMEM;
        if (b) {
            ++s->in_copy;
            mcd_unlock(s);
            copy_rc = mcd_bufs_copy_pixels(s, b, pcs->enhanced_pic, scs);
            mcd_lock(s);
            if (--s->in_copy == 0 && s->closing) {
                mcd_signal_wm(s);
            }
        }

        // ordered arrival: install in picture order so releases are PA-timing-independent; predecessor is always en route, so no deadlock
        while (s->watermark_valid ? s->watermark + 1 < pcs->picture_number : pcs->picture_number != 0) {
            mcd_wait_wm(s);
        }

        if (!b) {
            // OOM allocating McdBufs: pass the picture through undenoised rather than drop it
            while (!no_hold && s->hold_count >= SVT_MCD_MAX_RELEASED && n_out < SVT_MCD_MAX_EMITTED) {
                mcd_release_head(s, out_wrappers, out_pcs, &n_out);
            }
            if (!no_hold && s->hold_count < SVT_MCD_MAX_RELEASED) {
                mcd_hold_push(s, pcs_wrapper, pcs, pcs->picture_number);
            } else {
                out_wrappers[n_out] = pcs_wrapper;
                out_pcs[n_out]      = pcs;
                ++n_out;
            }
            mcd_settle_ordered(s, pcs->picture_number);
            mcd_release_ready_heads(s, out_wrappers, out_pcs, &n_out);
            if (eos && s->hold_count > 0) {
                mcd_eos_flush(s, out_wrappers, out_pcs, &n_out);
            }
            mcd_unlock(s);
            return n_out;
        }

        if (copy_rc == MCD_SUCCESS) {
            McdSlot* sl = &s->ring[pcs->picture_number % s->ring_len];
            if (sl->buf) {
                mcd_bufs_unref(s, sl->buf);
                sl->buf = NULL;
            }
            sl->buf           = b;
            b->picture_number = pcs->picture_number;
            b->valid          = true;
            if (!s->newest_valid || pcs->picture_number > s->newest) {
                s->newest       = pcs->picture_number;
                s->newest_valid = true;
            }
            // ordered arrivals: watermark steps onto it
            mcd_settle_ordered(s, pcs->picture_number);

            // pixels are final, so overlap the eager build with the current head when within memory budget
            if (!no_hold) {
                mcd_build_post(s, b);
            }

            if (no_hold) {
                McdPopped pop;
                pop.wrapper        = pcs_wrapper;
                pop.pcs            = pcs;
                pop.picture_number = pcs->picture_number;
                pop.no_hold        = true;
                mcd_pop_resolve(s, &pop);
                mcd_release_popped(s, &pop, out_wrappers, out_pcs, &n_out);
            } else {
                // capacity guard: ordered arrivals hold <= tr+1
                while (s->hold_count >= SVT_MCD_MAX_RELEASED && n_out < SVT_MCD_MAX_EMITTED) {
                    mcd_release_head(s, out_wrappers, out_pcs, &n_out);
                }
                if (s->hold_count <= SVT_MCD_MAX_RELEASED - 1) {
                    mcd_hold_push(s, pcs_wrapper, pcs, pcs->picture_number);
                    mcd_release_ready_heads(s, out_wrappers, out_pcs, &n_out);
                } else {
                    out_wrappers[n_out] = pcs_wrapper;
                    out_pcs[n_out]      = pcs;
                    ++n_out;
                }
            }
        } else {
            // copy failed (OOM): release unused McdBufs and pass through undenoised
            mcd_bufs_unref(s, b);
            out_wrappers[n_out] = pcs_wrapper;
            out_pcs[n_out]      = pcs;
            ++n_out;
            mcd_settle_ordered(s, pcs->picture_number);
            mcd_release_ready_heads(s, out_wrappers, out_pcs, &n_out);
        }
    } else {
        // overlays carry no input pixels: forward untouched, no slot, but settle their number
        // wait for the FIFO-ahead twin to settle first, else an EOS overlay can flush while the twin's copy runs
        while (!s->watermark_valid || s->watermark < pcs->picture_number) {
            mcd_wait_wm(s);
        }
        out_wrappers[n_out] = pcs_wrapper;
        out_pcs[n_out]      = pcs;
        ++n_out;
        mcd_settle_ordered(s, pcs->picture_number);
        mcd_release_ready_heads(s, out_wrappers, out_pcs, &n_out);
    }

    if (eos && s->hold_count > 0) {
        mcd_eos_flush(s, out_wrappers, out_pcs, &n_out);
    }

    mcd_unlock(s);
    return n_out;
}
