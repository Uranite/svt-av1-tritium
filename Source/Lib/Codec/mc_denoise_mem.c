/*
 * Copyright (c) 2026, Uranite
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */
#include <assert.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
#else
#include <pthread.h>
#endif

#include "mc_denoise.h"
#include "mc_denoise_mem.h"
#include "svt_malloc.h"

#define MCD_BUF_POOL_SLOTS 1024u
#define MCD_SLAB_ALIGN 64u
#define MCD_SLAB_HDR_SIZE 64u
#define MCD_SLAB_MAGIC 0x4D4344534C414231ull /* "MCDSLAB1" */

typedef struct McdSlabHdr {
    uint64_t magic;
    size_t   cap;
    uint8_t  pad[MCD_SLAB_HDR_SIZE - sizeof(uint64_t) - sizeof(size_t)];
} McdSlabHdr;

typedef struct McdSlabEntry {
    void*    raw;
    size_t   cap;
    uint64_t stamp;
} McdSlabEntry;

struct McdBufPool {
#ifdef _WIN32
    CRITICAL_SECTION mu;
#else
    pthread_mutex_t mu;
#endif
    bool         mu_init;
    size_t          max_cached_bytes;
    size_t          cached_bytes;
    size_t          peak_cached_bytes;
    _Atomic size_t  live_bytes;
    _Atomic size_t  peak_live_bytes;
    uint64_t     stamp;
    uint64_t     hits;
    uint64_t     misses;
    uint64_t     evictions;
    uint32_t     count;
    McdSlabEntry entries[MCD_BUF_POOL_SLOTS];
};

static inline void mcd_pool_lock(McdBufPool* p) {
#ifdef _WIN32
    EnterCriticalSection(&p->mu);
#else
    pthread_mutex_lock(&p->mu);
#endif
}

static inline void mcd_pool_unlock(McdBufPool* p) {
#ifdef _WIN32
    LeaveCriticalSection(&p->mu);
#else
    pthread_mutex_unlock(&p->mu);
#endif
}

static size_t mcd_align_slab_bytes(size_t bytes) {
    if (bytes < MCD_SLAB_ALIGN) {
        return MCD_SLAB_ALIGN;
    }
    if (bytes > SIZE_MAX - (MCD_SLAB_ALIGN - 1u) - MCD_SLAB_HDR_SIZE) {
        return 0;
    }
    return (bytes + (MCD_SLAB_ALIGN - 1u)) & ~(size_t)(MCD_SLAB_ALIGN - 1u);
}

int svt_mcd_buf_pool_create(size_t max_cached_bytes, McdBufPool** out) {
    if (!out) {
        return MCD_ERR_PARAM;
    }
    *out          = NULL;
    McdBufPool* p = (McdBufPool*)calloc(1, sizeof(*p));
    if (!p) {
        return MCD_ERR_NOMEM;
    }
#ifdef _WIN32
    InitializeCriticalSection(&p->mu);
    p->mu_init = true;
#else
    if (pthread_mutex_init(&p->mu, NULL) != 0) {
        free(p);
        return MCD_ERR_NOMEM;
    }
    p->mu_init = true;
#endif
    p->max_cached_bytes = max_cached_bytes;
    *out                = p;
    return MCD_SUCCESS;
}

void svt_mcd_buf_pool_destroy(McdBufPool** pool) {
    if (!pool || !*pool) {
        return;
    }
    McdBufPool* p = *pool;
    for (uint32_t i = 0; i < p->count; ++i) {
        svt_aom_free(p->entries[i].raw);
        p->entries[i].raw = NULL;
    }
    p->count        = 0;
    p->cached_bytes = 0;
    if (p->mu_init) {
#ifdef _WIN32
        DeleteCriticalSection(&p->mu);
#else
        pthread_mutex_destroy(&p->mu);
#endif
        p->mu_init = false;
    }
    free(p);
    *pool = NULL;
}

static inline void mcd_pool_live_add(McdBufPool* pool, size_t add) {
    const size_t cur = atomic_fetch_add_explicit(&pool->live_bytes, add, memory_order_relaxed) + add;
    size_t       pk  = atomic_load_explicit(&pool->peak_live_bytes, memory_order_relaxed);
    while (cur > pk && !atomic_compare_exchange_weak_explicit(
                           &pool->peak_live_bytes, &pk, cur, memory_order_relaxed, memory_order_relaxed)) {
    }
}

static inline void mcd_pool_live_sub(McdBufPool* pool, size_t sub) {
    size_t cur = atomic_load_explicit(&pool->live_bytes, memory_order_relaxed);
    while (cur >= sub && !atomic_compare_exchange_weak_explicit(
                             &pool->live_bytes, &cur, cur - sub, memory_order_relaxed, memory_order_relaxed)) {
    }
}

void* svt_mcd_buf_pool_acquire(McdBufPool* pool, size_t bytes) {
    const size_t aligned = mcd_align_slab_bytes(bytes);
    if (aligned == 0) {
        return NULL;
    }

    if (pool && pool->max_cached_bytes > 0) {
        const size_t max_slack = aligned + (aligned >> 2) + 4096u;
        mcd_pool_lock(pool);
        int32_t best_idx = -1;
        size_t  best_cap = SIZE_MAX;
        for (uint32_t i = 0; i < pool->count; ++i) {
            const size_t cap = pool->entries[i].cap;
            if (cap >= aligned && cap <= max_slack && cap < best_cap) {
                best_cap = cap;
                best_idx = (int32_t)i;
                if (cap == aligned) {
                    break;
                }
            }
        }
        if (best_idx >= 0) {
            void*          raw  = pool->entries[best_idx].raw;
            const uint32_t last = --pool->count;
            if ((uint32_t)best_idx != last) {
                pool->entries[best_idx] = pool->entries[last];
            }
            pool->entries[last].raw   = NULL;
            pool->entries[last].cap   = 0;
            pool->entries[last].stamp = 0;
            pool->cached_bytes -= best_cap;
            mcd_pool_live_add(pool, best_cap);
            ++pool->hits;
            mcd_pool_unlock(pool);
            return (uint8_t*)raw + MCD_SLAB_HDR_SIZE;
        }
        ++pool->misses;
        mcd_pool_unlock(pool);
    }

    uint8_t* raw = (uint8_t*)svt_aom_memalign(MCD_SLAB_ALIGN, aligned + MCD_SLAB_HDR_SIZE);
    if (!raw) {
        return NULL;
    }
    McdSlabHdr* hdr = (McdSlabHdr*)raw;
    hdr->magic      = MCD_SLAB_MAGIC;
    hdr->cap        = aligned;
    if (pool) {
        mcd_pool_live_add(pool, aligned);
    }
    return raw + MCD_SLAB_HDR_SIZE;
}

void svt_mcd_buf_pool_release(McdBufPool* pool, void* ptr) {
    if (!ptr) {
        return;
    }
    uint8_t*          raw = (uint8_t*)ptr - MCD_SLAB_HDR_SIZE;
    const McdSlabHdr* hdr = (const McdSlabHdr*)raw;
    assert(hdr->magic == MCD_SLAB_MAGIC);
    const size_t cap = hdr->cap;

    if (!pool || pool->max_cached_bytes == 0 || cap > pool->max_cached_bytes / 2u) {
        if (pool) {
            mcd_pool_live_sub(pool, cap);
        }
        svt_aom_free(raw);
        return;
    }

    void*    evicted[MCD_BUF_POOL_SLOTS];
    uint32_t n_evicted = 0;

    mcd_pool_lock(pool);
    mcd_pool_live_sub(pool, cap);
    while (pool->count >= MCD_BUF_POOL_SLOTS ||
           (pool->count > 0 && pool->cached_bytes + cap > pool->max_cached_bytes)) {
        uint32_t oldest_idx   = 0;
        uint64_t oldest_stamp = pool->entries[0].stamp;
        for (uint32_t i = 1; i < pool->count; ++i) {
            if (pool->entries[i].stamp < oldest_stamp) {
                oldest_stamp = pool->entries[i].stamp;
                oldest_idx   = i;
            }
        }
        evicted[n_evicted++] = pool->entries[oldest_idx].raw;
        pool->cached_bytes -= pool->entries[oldest_idx].cap;
        ++pool->evictions;
        const uint32_t last = --pool->count;
        if (oldest_idx != last) {
            pool->entries[oldest_idx] = pool->entries[last];
        }
        pool->entries[last].raw   = NULL;
        pool->entries[last].cap   = 0;
        pool->entries[last].stamp = 0;
    }

    const uint32_t idx        = pool->count++;
    pool->entries[idx].raw    = raw;
    pool->entries[idx].cap    = cap;
    pool->entries[idx].stamp  = ++pool->stamp;
    pool->cached_bytes += cap;
    if (pool->cached_bytes > pool->peak_cached_bytes) {
        pool->peak_cached_bytes = pool->cached_bytes;
    }
    mcd_pool_unlock(pool);

    for (uint32_t i = 0; i < n_evicted; ++i) {
        svt_aom_free(evicted[i]);
    }
}

size_t svt_mcd_buf_pool_live_bytes(const McdBufPool* pool) {
    return pool ? atomic_load_explicit(&pool->live_bytes, memory_order_relaxed) : 0;
}

void svt_mcd_buf_pool_get_stats(const McdBufPool* pool, McdBufPoolStats* out) {
    if (!out) {
        return;
    }
    memset(out, 0, sizeof(*out));
    if (!pool) {
        return;
    }
    McdBufPool* p = (McdBufPool*)pool;
    mcd_pool_lock(p);
    out->hits              = p->hits;
    out->misses            = p->misses;
    out->evictions         = p->evictions;
    out->cached_bytes      = p->cached_bytes;
    out->peak_cached_bytes = p->peak_cached_bytes;
    out->live_bytes        = atomic_load_explicit(&p->live_bytes, memory_order_relaxed);
    out->peak_live_bytes   = atomic_load_explicit(&p->peak_live_bytes, memory_order_relaxed);
    mcd_pool_unlock(p);
}
