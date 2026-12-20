/*
 * Copyright (c) 2026, Uranite
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */
#ifndef MC_DENOISE_MEM_H_
#define MC_DENOISE_MEM_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct McdBufPool McdBufPool;

typedef struct McdBufPoolStats {
    uint64_t hits;
    uint64_t misses;
    uint64_t evictions;
    size_t   cached_bytes;
    size_t   peak_cached_bytes;
    size_t   live_bytes;
    size_t   peak_live_bytes;
} McdBufPoolStats;

// Creates a thread-safe 64-byte aligned size-class slab pool.
// max_cached_bytes == 0 disables caching (every acquire/release passes through).
int  svt_mcd_buf_pool_create(size_t max_cached_bytes, McdBufPool** out);
void svt_mcd_buf_pool_destroy(McdBufPool** pool);

// Acquires a 64-byte aligned buffer of at least `bytes`. Uninitialized contents.
// Safe with pool == NULL (transparently falls back to svt_aom_memalign).
void* svt_mcd_buf_pool_acquire(McdBufPool* pool, size_t bytes);

// Releases a buffer acquired from svt_mcd_buf_pool_acquire(pool, ...).
// Safe with ptr == NULL or pool == NULL. Never mix with malloc/free.
void svt_mcd_buf_pool_release(McdBufPool* pool, void* ptr);

// Lock-free read of currently live (checked-out) slab bytes.
size_t svt_mcd_buf_pool_live_bytes(const McdBufPool* pool);

void svt_mcd_buf_pool_get_stats(const McdBufPool* pool, McdBufPoolStats* out);

#ifdef __cplusplus
}
#endif

#endif // MC_DENOISE_MEM_H_
