/*
 * Copyright (c) 2026, Uranite
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */
#include <stdlib.h>
#include <string.h>

#ifndef _WIN32
#include <time.h>
#include <unistd.h>
#endif

#include "mc_denoise.h"
#include "mc_denoise_pool.h"
#include "svt_malloc.h"
#include "svt_threads.h"

#define MCD_POOL_MAX_THREADS 16u
#define MCD_POOL_BG_CAP 256u

bool svt_mcd_mutex_init(McdMutex* m) {
    if (!m) {
        return false;
    }
    m->init = false;
#ifdef _WIN32
    InitializeCriticalSection(&m->cs);
    m->init = true;
    return true;
#else
    if (pthread_mutex_init(&m->mu, NULL) != 0) {
        return false;
    }
    m->init = true;
    return true;
#endif
}

void svt_mcd_mutex_destroy(McdMutex* m) {
    if (!m || !m->init) {
        return;
    }
#ifdef _WIN32
    DeleteCriticalSection(&m->cs);
#else
    pthread_mutex_destroy(&m->mu);
#endif
    m->init = false;
}

void svt_mcd_mutex_lock(McdMutex* m) {
#ifdef _WIN32
    EnterCriticalSection(&m->cs);
#else
    pthread_mutex_lock(&m->mu);
#endif
}

void svt_mcd_mutex_unlock(McdMutex* m) {
#ifdef _WIN32
    LeaveCriticalSection(&m->cs);
#else
    pthread_mutex_unlock(&m->mu);
#endif
}

bool svt_mcd_cond_init(McdCond* c) {
    if (!c) {
        return false;
    }
    c->init = false;
#ifdef _WIN32
    InitializeConditionVariable(&c->cv);
    c->init = true;
    return true;
#else
    if (pthread_cond_init(&c->cv, NULL) != 0) {
        return false;
    }
    c->init = true;
    return true;
#endif
}

void svt_mcd_cond_destroy(McdCond* c) {
    if (!c || !c->init) {
        return;
    }
#ifndef _WIN32
    pthread_cond_destroy(&c->cv);
#endif
    c->init = false;
}

void svt_mcd_cond_wait(McdCond* c, McdMutex* m) {
#ifdef _WIN32
    SleepConditionVariableCS(&c->cv, &m->cs, INFINITE);
#else
    pthread_cond_wait(&c->cv, &m->mu);
#endif
}

void svt_mcd_cond_signal(McdCond* c) {
#ifdef _WIN32
    WakeConditionVariable(&c->cv);
#else
    pthread_cond_signal(&c->cv);
#endif
}

void svt_mcd_cond_broadcast(McdCond* c) {
#ifdef _WIN32
    WakeAllConditionVariable(&c->cv);
#else
    pthread_cond_broadcast(&c->cv);
#endif
}

uint64_t svt_mcd_now_us(void) {
#ifdef _WIN32
    static LARGE_INTEGER freq;
    static volatile LONG freq_init = 0;
    if (!freq_init) {
        LARGE_INTEGER f;
        QueryPerformanceFrequency(&f);
        freq = f;
        InterlockedExchange(&freq_init, 1);
    }
    LARGE_INTEGER now;
    QueryPerformanceCounter(&now);
    return (uint64_t)(((uint64_t)now.QuadPart * 1000000ull) / (uint64_t)freq.QuadPart);
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000ull + (uint64_t)ts.tv_nsec / 1000ull;
#endif
}

uint32_t svt_mcd_cpu_count(void) {
#ifdef _WIN32
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    return si.dwNumberOfProcessors > 0 ? (uint32_t)si.dwNumberOfProcessors : 1u;
#else
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return n > 0 ? (uint32_t)n : 1u;
#endif
}

typedef struct McdParJob {
    McdParFn fn;
    void*    ctx;
    uint32_t total;
    uint32_t grain;
#ifdef _WIN32
    volatile LONG next_idx;
#else
    uint32_t next_idx;
#endif
    uint8_t _pad_next[60];
#ifdef _WIN32
    volatile LONG done_items;
#else
    uint32_t done_items;
#endif
    uint8_t           _pad_done[60];
    uint32_t          active_workers;
    uint64_t          steal_mask;
    bool              is_leaf;
    bool              linked;
    struct McdParJob* prev;
    struct McdParJob* next;
} McdParJob;

typedef struct McdBgTask {
    McdBgFn fn;
    void*   ctx;
} McdBgTask;

typedef struct McdWorkerArg {
    McdPool* pool;
    uint32_t worker_id;
} McdWorkerArg;

struct McdPool {
    McdMutex     lock;
    McdCond      work_cv;
    McdCond      done_cv;
    McdParJob*   par_head;
    McdParJob*   par_tail;
    McdBgTask    bg_ring[MCD_POOL_BG_CAP];
    uint32_t     bg_head;
    uint32_t     bg_tail;
    uint32_t     bg_count;
    EbHandle     threads[MCD_POOL_MAX_THREADS];
    McdWorkerArg worker_args[MCD_POOL_MAX_THREADS];
    uint32_t     num_threads;
    bool         shutdown;
#ifdef _WIN32
    volatile LONG active_frames;
#else
    uint32_t active_frames;
#endif
};

static inline uint32_t mcd_atomic_fetch_add_u32(
#ifdef _WIN32
    volatile LONG* p,
#else
    uint32_t* p,
#endif
    uint32_t add) {
#ifdef _WIN32
    return (uint32_t)InterlockedExchangeAdd(p, (LONG)add);
#else
    return __atomic_fetch_add(p, add, __ATOMIC_ACQ_REL);
#endif
}

static inline uint32_t mcd_atomic_load_u32(
#ifdef _WIN32
    const volatile LONG* p
#else
    const uint32_t* p
#endif
) {
#ifdef _WIN32
    return (uint32_t)InterlockedCompareExchange((volatile LONG*)p, 0, 0);
#else
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
#endif
}

static void mcd_par_link(McdPool* pool, McdParJob* job) {
    job->prev   = pool->par_tail;
    job->next   = NULL;
    job->linked = true;
    if (pool->par_tail) {
        pool->par_tail->next = job;
    } else {
        pool->par_head = job;
    }
    pool->par_tail = job;
}

static void mcd_par_unlink(McdPool* pool, McdParJob* job) {
    if (!job->linked) {
        return;
    }
    if (job->prev) {
        job->prev->next = job->next;
    } else {
        pool->par_head = job->next;
    }
    if (job->next) {
        job->next->prev = job->prev;
    } else {
        pool->par_tail = job->prev;
    }
    job->prev   = NULL;
    job->next   = NULL;
    job->linked = false;
}

static void mcd_run_job_chunks(McdParJob* job, uint32_t worker_id) {
    const uint32_t total = job->total;
    const uint32_t grain = job->grain;
    for (;;) {
        const uint32_t start = mcd_atomic_fetch_add_u32(&job->next_idx, grain);
        if (start >= total) {
            break;
        }
        uint32_t end = start + grain;
        if (end > total) {
            end = total;
        }
        job->fn(job->ctx, start, end, worker_id);
        mcd_atomic_fetch_add_u32(&job->done_items, end - start);
    }
}

static void mcd_run_one_chunk(McdParJob* job, uint32_t worker_id) {
    const uint32_t total = job->total;
    const uint32_t grain = job->grain;
    const uint32_t start = mcd_atomic_fetch_add_u32(&job->next_idx, grain);
    if (start >= total) {
        return;
    }
    uint32_t end = start + grain;
    if (end > total) {
        end = total;
    }
    job->fn(job->ctx, start, end, worker_id);
    mcd_atomic_fetch_add_u32(&job->done_items, end - start);
}

static McdParJob* mcd_find_stealable_job(McdPool* pool, bool leaf_only) {
    for (McdParJob* j = pool->par_head; j != NULL; j = j->next) {
        if (j->is_leaf && mcd_atomic_load_u32(&j->next_idx) < j->total) {
            return j;
        }
    }
    if (!leaf_only) {
        for (McdParJob* j = pool->par_head; j != NULL; j = j->next) {
            if (!j->is_leaf && mcd_atomic_load_u32(&j->next_idx) < j->total) {
                return j;
            }
        }
    }
    return NULL;
}

static THREAD_FUNC_RETURN mcd_pool_worker(void* arg) {
    McdWorkerArg*  wa   = (McdWorkerArg*)arg;
    McdPool*       pool = wa->pool;
    const uint32_t wid  = wa->worker_id;

    svt_mcd_mutex_lock(&pool->lock);
    for (;;) {
        McdParJob* job = mcd_find_stealable_job(pool, false);
        if (job) {
            ++job->active_workers;
            svt_mcd_mutex_unlock(&pool->lock);

            mcd_run_job_chunks(job, wid);

            svt_mcd_mutex_lock(&pool->lock);
            --job->active_workers;
            if (job->active_workers == 0 && mcd_atomic_load_u32(&job->done_items) >= job->total) {
                svt_mcd_cond_broadcast(&pool->done_cv);
            }
            continue;
        }

        if (pool->bg_count > 0 && !pool->shutdown) {
            McdBgTask task = pool->bg_ring[pool->bg_head];
            pool->bg_head  = (pool->bg_head + 1u) % MCD_POOL_BG_CAP;
            --pool->bg_count;
            svt_mcd_mutex_unlock(&pool->lock);

            task.fn(task.ctx);

            svt_mcd_mutex_lock(&pool->lock);
            continue;
        }

        if (pool->shutdown) {
            break;
        }

        svt_mcd_cond_wait(&pool->work_cv, &pool->lock);
    }
    svt_mcd_mutex_unlock(&pool->lock);
    return 0;
}

int svt_mcd_pool_create(uint32_t num_threads, McdPool** out) {
    if (!out) {
        return MCD_ERR_PARAM;
    }
    *out = NULL;
    if (num_threads > MCD_POOL_MAX_THREADS) {
        num_threads = MCD_POOL_MAX_THREADS;
    }

    McdPool* pool = (McdPool*)calloc(1, sizeof(*pool));
    if (!pool) {
        return MCD_ERR_NOMEM;
    }
    if (!svt_mcd_mutex_init(&pool->lock) || !svt_mcd_cond_init(&pool->work_cv) || !svt_mcd_cond_init(&pool->done_cv)) {
        svt_mcd_cond_destroy(&pool->done_cv);
        svt_mcd_cond_destroy(&pool->work_cv);
        svt_mcd_mutex_destroy(&pool->lock);
        free(pool);
        return MCD_ERR_NOMEM;
    }

    for (uint32_t i = 0; i < num_threads; ++i) {
        char name[16];
        svt_format_thread_name(name, sizeof(name), "mcd_wrk", i);
        pool->worker_args[i].pool      = pool;
        pool->worker_args[i].worker_id = i + 1u;
        pool->threads[i]               = svt_create_thread(mcd_pool_worker, &pool->worker_args[i], name);
        EB_NO_THROW_ADD_MEM(pool->threads[i], 1, EB_THREAD);
        if (!pool->threads[i]) {
            break;
        }
        ++pool->num_threads;
    }

    *out = pool;
    return MCD_SUCCESS;
}

void svt_mcd_pool_destroy(McdPool** pool_ptr, McdBgFn cancel_bg_fn) {
    if (!pool_ptr || !*pool_ptr) {
        return;
    }
    McdPool* pool = *pool_ptr;

    svt_mcd_mutex_lock(&pool->lock);
    pool->shutdown = true;
    svt_mcd_cond_broadcast(&pool->work_cv);
    svt_mcd_mutex_unlock(&pool->lock);

    for (uint32_t i = 0; i < pool->num_threads; ++i) {
        EB_DESTROY_THREAD(pool->threads[i]);
    }
    pool->num_threads = 0;

    svt_mcd_mutex_lock(&pool->lock);
    while (pool->bg_count > 0) {
        McdBgTask task = pool->bg_ring[pool->bg_head];
        pool->bg_head  = (pool->bg_head + 1u) % MCD_POOL_BG_CAP;
        --pool->bg_count;
        if (cancel_bg_fn) {
            svt_mcd_mutex_unlock(&pool->lock);
            cancel_bg_fn(task.ctx);
            svt_mcd_mutex_lock(&pool->lock);
        }
    }
    svt_mcd_mutex_unlock(&pool->lock);

    svt_mcd_cond_destroy(&pool->done_cv);
    svt_mcd_cond_destroy(&pool->work_cv);
    svt_mcd_mutex_destroy(&pool->lock);
    free(pool);
    *pool_ptr = NULL;
}

uint32_t svt_mcd_pool_num_threads(const McdPool* pool) {
    return pool ? pool->num_threads : 0u;
}

void svt_mcd_pool_frame_enter(McdPool* pool) {
    if (!pool) {
        return;
    }
#ifdef _WIN32
    InterlockedIncrement(&pool->active_frames);
#else
    __atomic_fetch_add(&pool->active_frames, 1u, __ATOMIC_RELAXED);
#endif
}

void svt_mcd_pool_frame_leave(McdPool* pool) {
    if (!pool) {
        return;
    }
#ifdef _WIN32
    InterlockedDecrement(&pool->active_frames);
#else
    __atomic_fetch_sub(&pool->active_frames, 1u, __ATOMIC_RELAXED);
#endif
}

uint32_t svt_mcd_pool_active_frames(const McdPool* pool) {
    if (!pool) {
        return 0u;
    }
#ifdef _WIN32
    const LONG v = InterlockedCompareExchange((volatile LONG*)&pool->active_frames, 0, 0);
    return v > 0 ? (uint32_t)v : 0u;
#else
    return __atomic_load_n(&pool->active_frames, __ATOMIC_RELAXED);
#endif
}

bool svt_mcd_pool_submit_bg(McdPool* pool, McdBgFn fn, void* ctx) {
    if (!pool || !fn || pool->num_threads == 0) {
        return false;
    }
    svt_mcd_mutex_lock(&pool->lock);
    if (pool->shutdown || pool->bg_count >= MCD_POOL_BG_CAP) {
        svt_mcd_mutex_unlock(&pool->lock);
        return false;
    }
    pool->bg_ring[pool->bg_tail].fn  = fn;
    pool->bg_ring[pool->bg_tail].ctx = ctx;
    pool->bg_tail                    = (pool->bg_tail + 1u) % MCD_POOL_BG_CAP;
    ++pool->bg_count;
    svt_mcd_cond_signal(&pool->work_cv);
    svt_mcd_mutex_unlock(&pool->lock);
    return true;
}

static void mcd_pool_parallel_for_impl(McdPool* pool, uint32_t total, uint32_t grain, McdParFn fn, void* ctx,
                                       bool is_leaf) {
    if (!fn || total == 0u) {
        return;
    }
    if (grain == 0u) {
        grain = 1u;
    }
    if (!pool || pool->num_threads == 0u || total <= grain) {
        fn(ctx, 0u, total, 0u);
        return;
    }

    McdParJob job;
    memset(&job, 0, sizeof(job));
    job.fn      = fn;
    job.ctx     = ctx;
    job.total   = total;
    job.grain   = grain;
    job.is_leaf = is_leaf;

    svt_mcd_mutex_lock(&pool->lock);
    mcd_par_link(pool, &job);
    svt_mcd_cond_broadcast(&pool->work_cv);
    if (is_leaf) {
        // Wake waiting callers in outer jobs so they can help drain new leaf compute chunks.
        svt_mcd_cond_broadcast(&pool->done_cv);
    }
    svt_mcd_mutex_unlock(&pool->lock);

    mcd_run_job_chunks(&job, 0u);

    svt_mcd_mutex_lock(&pool->lock);
    mcd_par_unlink(pool, &job);
    while (mcd_atomic_load_u32(&job.done_items) < total || job.active_workers > 0u) {
        McdParJob* other = mcd_find_stealable_job(pool, true);
        if (other) {
            uint32_t steal_bit = 64u;
            for (uint32_t b = 0u; b < 64u; ++b) {
                if (!(other->steal_mask & (1ull << b))) {
                    other->steal_mask |= (1ull << b);
                    steal_bit = b;
                    break;
                }
            }
            const uint32_t steal_wid = (steal_bit < 64u) ? (pool->num_threads + 1u + steal_bit) : UINT32_MAX;
            ++other->active_workers;
            svt_mcd_mutex_unlock(&pool->lock);

            mcd_run_one_chunk(other, steal_wid);

            svt_mcd_mutex_lock(&pool->lock);
            if (steal_bit < 64u) {
                other->steal_mask &= ~(1ull << steal_bit);
            }
            --other->active_workers;
            if (other->active_workers == 0u && mcd_atomic_load_u32(&other->done_items) >= other->total) {
                svt_mcd_cond_broadcast(&pool->done_cv);
            }
            continue;
        }
        svt_mcd_cond_wait(&pool->done_cv, &pool->lock);
    }
    svt_mcd_mutex_unlock(&pool->lock);
}

void svt_mcd_pool_parallel_for(McdPool* pool, uint32_t total, uint32_t grain, McdParFn fn, void* ctx) {
    mcd_pool_parallel_for_impl(pool, total, grain, fn, ctx, true);
}

void svt_mcd_pool_parallel_for_nested(McdPool* pool, uint32_t total, uint32_t grain, McdParFn fn, void* ctx) {
    mcd_pool_parallel_for_impl(pool, total, grain, fn, ctx, false);
}
