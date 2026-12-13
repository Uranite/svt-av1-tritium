/*
 * Copyright (c) 2026, Uranite
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */
#ifndef MC_DENOISE_POOL_H_
#define MC_DENOISE_POOL_H_

#include <stdbool.h>
#include <stdint.h>

#ifdef _WIN32
#include <windows.h>
#else
#include <pthread.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct McdMutex {
#ifdef _WIN32
    CRITICAL_SECTION cs;
#else
    pthread_mutex_t mu;
#endif
    bool init;
} McdMutex;

typedef struct McdCond {
#ifdef _WIN32
    CONDITION_VARIABLE cv;
#else
    pthread_cond_t cv;
#endif
    bool init;
} McdCond;

bool svt_mcd_mutex_init(McdMutex* m);
void svt_mcd_mutex_destroy(McdMutex* m);
void svt_mcd_mutex_lock(McdMutex* m);
void svt_mcd_mutex_unlock(McdMutex* m);

bool svt_mcd_cond_init(McdCond* c);
void svt_mcd_cond_destroy(McdCond* c);
void svt_mcd_cond_wait(McdCond* c, McdMutex* m);
void svt_mcd_cond_signal(McdCond* c);
void svt_mcd_cond_broadcast(McdCond* c);

uint64_t svt_mcd_now_us(void);
uint32_t svt_mcd_cpu_count(void);

typedef struct McdPool McdPool;

typedef void (*McdParFn)(void* ctx, uint32_t start, uint32_t end, uint32_t worker_id);
typedef void (*McdBgFn)(void* ctx);

// num_threads == 0 creates a valid inline-only pool with 0 worker threads (--lp 1).
int      svt_mcd_pool_create(uint32_t num_threads, McdPool** out);
void     svt_mcd_pool_destroy(McdPool** pool, McdBgFn cancel_bg_fn);
uint32_t svt_mcd_pool_num_threads(const McdPool* pool);

void     svt_mcd_pool_frame_enter(McdPool* pool);
void     svt_mcd_pool_frame_leave(McdPool* pool);
uint32_t svt_mcd_pool_active_frames(const McdPool* pool);

// Submits a background task executed at lower priority than synchronous parallel_for work.
// Returns false if num_threads == 0, shutting down, or queue full.
bool svt_mcd_pool_submit_bg(McdPool* pool, McdBgFn fn, void* ctx);

// Splits [0, total) in chunks of `grain` across workers + caller for pure-compute leaf loops.
void svt_mcd_pool_parallel_for(McdPool* pool, uint32_t total, uint32_t grain, McdParFn fn, void* ctx);

// Same split for outer orchestration loops whose callbacks may wait on external condition variables
// or spawn nested leaf parallel_for calls; waiting callers only steal leaf jobs to avoid lock inversion.
void svt_mcd_pool_parallel_for_nested(McdPool* pool, uint32_t total, uint32_t grain, McdParFn fn, void* ctx);

#ifdef __cplusplus
}
#endif

#endif // MC_DENOISE_POOL_H_
