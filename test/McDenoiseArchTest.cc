/*
 * Copyright (c) 2026, Uranite
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

#include "gtest/gtest.h"

extern "C" {
#include "common_dsp_rtcd.h"
#include "mc_denoise.h"
#include "mc_denoise_internal.h"
}

namespace {

uint32_t lcg(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

McdTbilCfg make_tbil_cfg(int diameter, int restype, int d2) {
    McdTbilCfg c;
    std::memset(&c, 0, sizeof(c));
    for (int i = 0; i < 3; ++i) {
        c.diameter[i] = diameter;
        c.sdev[i] = 1.4;
        c.idev[i] = 38.0;
        c.cs[i] = 3.0;
    }
    c.d2 = (d2 != 0);
    c.kern_s = 2;
    c.kern_i = 2;
    c.restype = restype;
    c.plane_mask = 0x7u;
    return c;
}

McdDftCfg make_dft_cfg(int sbsize, int sosize) {
    McdDftCfg c;
    std::memset(&c, 0, sizeof(c));
    c.ftype = 0;
    c.sigma = 10.0f;
    c.sigma2 = 2.0f;
    c.pmin = 10.0f;
    c.pmax = 500.0f;
    c.sbsize = sbsize;
    c.sosize = sosize;
    c.swin = 0;
    c.sbeta = 2.5f;
    c.zmean = true;
    c.f0beta = 1.0f;
    c.plane_mask = 0x7u;
    c.mask = false;
    return c;
}

TEST(McDenoiseArch, BufPoolAlignmentStatsEvictionAndConcurrency) {
    McdBufPool* cap_pool = nullptr;
    ASSERT_EQ(svt_mcd_buf_pool_create(4096u, &cap_pool), MCD_SUCCESS);
    ASSERT_NE(cap_pool, nullptr);

    void* a1 = svt_mcd_buf_pool_acquire(cap_pool, 1024u);
    void* a2 = svt_mcd_buf_pool_acquire(cap_pool, 3072u);
    ASSERT_NE(a1, nullptr);
    ASSERT_NE(a2, nullptr);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(a1) & 63u, 0u);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(a2) & 63u, 0u);

    svt_mcd_buf_pool_release(cap_pool, a1);
    void* a1_reused = svt_mcd_buf_pool_acquire(cap_pool, 1000u);
    EXPECT_NE(a1_reused, nullptr);
    svt_mcd_buf_pool_release(cap_pool, a1_reused);
    svt_mcd_buf_pool_release(cap_pool, a2);

    // Push three 2048B slabs into a 4096B cache to verify peak_cached_bytes ==
    // 4096 and LRU eviction
    void* b1 = svt_mcd_buf_pool_acquire(cap_pool, 2048u);
    void* b2 = svt_mcd_buf_pool_acquire(cap_pool, 2048u);
    void* b3 = svt_mcd_buf_pool_acquire(cap_pool, 2048u);
    ASSERT_NE(b1, nullptr);
    ASSERT_NE(b2, nullptr);
    ASSERT_NE(b3, nullptr);
    svt_mcd_buf_pool_release(cap_pool, b1);
    svt_mcd_buf_pool_release(cap_pool, b2);
    svt_mcd_buf_pool_release(cap_pool, b3);

    McdBufPoolStats st{};
    svt_mcd_buf_pool_get_stats(cap_pool, &st);
    EXPECT_GE(st.hits, 1u);
    EXPECT_GE(st.misses, 3u);
    EXPECT_GE(st.evictions, 1u);
    EXPECT_GE(st.peak_cached_bytes, 4096u);
    svt_mcd_buf_pool_destroy(&cap_pool);
    EXPECT_EQ(cap_pool, nullptr);

    // Concurrent acquire/release stress across worker threads
    McdBufPool* conc_pool = nullptr;
    ASSERT_EQ(svt_mcd_buf_pool_create(8ull * 1024ull * 1024ull, &conc_pool),
              MCD_SUCCESS);
    std::vector<std::thread> ths;
    for (int t = 0; t < 4; ++t) {
        ths.emplace_back([conc_pool, t]() {
            for (int i = 0; i < 64; ++i) {
                const size_t sz =
                    static_cast<size_t>(512u + ((t * 17 + i * 131) & 16383u));
                void* p = svt_mcd_buf_pool_acquire(conc_pool, sz);
                ASSERT_NE(p, nullptr);
                EXPECT_EQ(reinterpret_cast<uintptr_t>(p) & 63u, 0u);
                std::memset(p, (t + i) & 0xFF, 64);
                svt_mcd_buf_pool_release(conc_pool, p);
            }
        });
    }
    for (auto& th : ths) {
        th.join();
    }
    svt_mcd_buf_pool_destroy(&conc_pool);

    // NULL pool fallback path must allocate and release cleanly
    void* fb = svt_mcd_buf_pool_acquire(nullptr, 512u);
    ASSERT_NE(fb, nullptr);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(fb) & 63u, 0u);
    svt_mcd_buf_pool_release(nullptr, fb);
}

struct NestCtx {
    McdPool* pool;
    std::atomic<int>* hits;
    int outer_count;
    int inner_count;
};

void inner_worker(void* ctx_ptr, uint32_t start, uint32_t end, uint32_t) {
    auto* ctx = static_cast<NestCtx*>(ctx_ptr);
    for (uint32_t j = start; j < end; ++j) {
        ctx->hits[j].fetch_add(1, std::memory_order_relaxed);
    }
}

void outer_worker(void* ctx_ptr, uint32_t start, uint32_t end, uint32_t) {
    auto* ctx = static_cast<NestCtx*>(ctx_ptr);
    for (uint32_t i = start; i < end; ++i) {
        NestCtx sub{ctx->pool,
                    ctx->hits + static_cast<size_t>(i) * ctx->inner_count,
                    0,
                    ctx->inner_count};
        svt_mcd_pool_parallel_for(ctx->pool,
                                  static_cast<uint32_t>(ctx->inner_count),
                                  1u,
                                  inner_worker,
                                  &sub);
    }
}

struct BgItem {
    std::atomic<int>* ran;
    std::atomic<int>* canceled;
    bool slow;
};

void bg_task_fn(void* ctx_ptr) {
    auto* it = static_cast<BgItem*>(ctx_ptr);
    if (it->slow) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    it->ran->fetch_add(1, std::memory_order_relaxed);
}

void bg_cancel_fn(void* ctx_ptr) {
    auto* it = static_cast<BgItem*>(ctx_ptr);
    it->canceled->fetch_add(1, std::memory_order_relaxed);
}

TEST(McDenoiseArch, ThreadPoolNestedParallelForInlineAndCancelBg) {
    // Inline pool (--lp 1)
    McdPool* inline_pool = nullptr;
    ASSERT_EQ(svt_mcd_pool_create(0u, &inline_pool), MCD_SUCCESS);
    EXPECT_EQ(svt_mcd_pool_num_threads(inline_pool), 0u);
    std::atomic<int> inline_hits[12];
    for (auto& h : inline_hits)
        h.store(0);
    NestCtx in_ctx{inline_pool, inline_hits, 3, 4};
    svt_mcd_pool_parallel_for_nested(
        inline_pool, 3u, 1u, outer_worker, &in_ctx);
    for (auto& h : inline_hits)
        EXPECT_EQ(h.load(), 1);
    BgItem dummy{};
    EXPECT_FALSE(svt_mcd_pool_submit_bg(inline_pool, bg_task_fn, &dummy));
    svt_mcd_pool_destroy(&inline_pool, nullptr);

    // Multi-thread pool with nested parallel_for
    McdPool* pool = nullptr;
    ASSERT_EQ(svt_mcd_pool_create(4u, &pool), MCD_SUCCESS);
    EXPECT_EQ(svt_mcd_pool_num_threads(pool), 4u);

    constexpr int kOuter = 16, kInner = 8;
    std::vector<std::atomic<int>> hits(kOuter * kInner);
    for (auto& h : hits)
        h.store(0);
    NestCtx ctx{pool, hits.data(), kOuter, kInner};
    svt_mcd_pool_parallel_for_nested(pool, kOuter, 1u, outer_worker, &ctx);
    for (int idx = 0; idx < kOuter * kInner; ++idx) {
        EXPECT_EQ(hits[idx].load(), 1) << "idx=" << idx;
    }

    // Background submission + destroy cancellation accounting
    std::atomic<int> ran{0}, canceled{0};
    constexpr int kBg = 24;
    std::vector<BgItem> items(kBg);
    int submitted = 0;
    for (int i = 0; i < kBg; ++i) {
        items[i] = BgItem{&ran, &canceled, true};
        if (svt_mcd_pool_submit_bg(pool, bg_task_fn, &items[i])) {
            ++submitted;
        }
    }
    EXPECT_GT(submitted, 0);
    svt_mcd_pool_destroy(&pool, bg_cancel_fn);
    EXPECT_EQ(ran.load() + canceled.load(), submitted);
}

struct StageSync {
    McdMutex mu;
    McdCond cv;
    int state = 0;  // 0=unbuilt, 1=building, 2=ready
    McdPool* pool = nullptr;
};

void leaf_compute_worker(void* ctx_ptr, uint32_t start, uint32_t end,
                         uint32_t) {
    auto* arr = static_cast<std::atomic<int>*>(ctx_ptr);
    for (uint32_t i = start; i < end; ++i) {
        arr[i].fetch_add(1, std::memory_order_relaxed);
    }
}

void stage_bg_worker(void* ctx_ptr) {
    auto* st = static_cast<StageSync*>(ctx_ptr);
    svt_mcd_mutex_lock(&st->mu);
    if (st->state != 0) {
        svt_mcd_mutex_unlock(&st->mu);
        return;
    }
    st->state = 1;
    svt_mcd_mutex_unlock(&st->mu);

    std::atomic<int> leaves[32];
    for (auto& x : leaves)
        x.store(0);
    svt_mcd_pool_parallel_for(st->pool, 32u, 1u, leaf_compute_worker, leaves);
    for (auto& x : leaves)
        EXPECT_EQ(x.load(), 1);

    svt_mcd_mutex_lock(&st->mu);
    st->state = 2;
    svt_mcd_cond_broadcast(&st->cv);
    svt_mcd_mutex_unlock(&st->mu);
}

void stage_wait_outer_worker(void* ctx_ptr, uint32_t start, uint32_t end,
                             uint32_t) {
    auto* st = static_cast<StageSync*>(ctx_ptr);
    for (uint32_t i = start; i < end; ++i) {
        svt_mcd_mutex_lock(&st->mu);
        while (st->state == 1) {
            svt_mcd_cond_wait(&st->cv, &st->mu);
        }
        const bool need_build = (st->state == 0);
        if (need_build) {
            st->state = 1;
        }
        svt_mcd_mutex_unlock(&st->mu);
        if (need_build) {
            std::atomic<int> leaves[16];
            for (auto& x : leaves)
                x.store(0);
            svt_mcd_pool_parallel_for(
                st->pool, 16u, 1u, leaf_compute_worker, leaves);
            svt_mcd_mutex_lock(&st->mu);
            st->state = 2;
            svt_mcd_cond_broadcast(&st->cv);
            svt_mcd_mutex_unlock(&st->mu);
        }
        std::atomic<int> post_leaves[16];
        for (auto& x : post_leaves)
            x.store(0);
        svt_mcd_pool_parallel_for(
            st->pool, 16u, 1u, leaf_compute_worker, post_leaves);
        for (auto& x : post_leaves)
            EXPECT_EQ(x.load(), 1);
    }
}

TEST(McDenoiseArch, ThreadPoolLeafStealPreventsStageCvDeadlock) {
    McdPool* pool = nullptr;
    ASSERT_EQ(svt_mcd_pool_create(2u, &pool), MCD_SUCCESS);

    constexpr int kRounds = 24;
    StageSync stages[kRounds];
    for (int r = 0; r < kRounds; ++r) {
        ASSERT_TRUE(svt_mcd_mutex_init(&stages[r].mu));
        ASSERT_TRUE(svt_mcd_cond_init(&stages[r].cv));
        stages[r].pool = pool;
    }

    for (int r = 0; r < kRounds; ++r) {
        svt_mcd_pool_submit_bg(pool, stage_bg_worker, &stages[r]);
        svt_mcd_pool_parallel_for_nested(
            pool, 6u, 1u, stage_wait_outer_worker, &stages[r]);
        EXPECT_EQ(stages[r].state, 2);
    }

    svt_mcd_pool_destroy(&pool, nullptr);
    for (int r = 0; r < kRounds; ++r) {
        svt_mcd_cond_destroy(&stages[r].cv);
        svt_mcd_mutex_destroy(&stages[r].mu);
    }
}

static int32_t reference_insertion_wmed(const int32_t* vals, const double* wts,
                                        int32_t n, int32_t fallback, bool cw,
                                        int32_t center_val, double cw_weight) {
    struct Entry {
        int32_t val;
        double wt;
    };
    std::vector<Entry> arr;
    arr.reserve(static_cast<size_t>(n) + (cw ? 1u : 0u));
    double total = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        arr.push_back(Entry{vals[i], wts[i]});
        total += wts[i];
    }
    if (total < TBIL_MINS) {
        return fallback;
    }
    if (cw) {
        arr.push_back(Entry{center_val, cw_weight});
        total += cw_weight;
    }
    std::stable_sort(
        arr.begin(), arr.end(), [](const Entry& a, const Entry& b) {
            return a.val < b.val;
        });
    const double half = total * 0.5;
    double acc = 0.0;
    int32_t last = fallback;
    for (const auto& e : arr) {
        acc += e.wt;
        last = e.val;
        if (acc > half) {
            return e.val;
        }
    }
    return last;
}

static void ensure_arch_test_rtcd() {
#if defined(ARCH_X86_64) || defined(ARCH_AARCH64)
    svt_aom_setup_common_rtcd_internal(svt_aom_get_cpu_flags_to_use());
#else
    svt_aom_setup_common_rtcd_internal(0);
#endif
}

TEST(McDenoiseArch, TbilateralBitmaskAndGeneralMedianParityAndParallel) {
    ensure_arch_test_rtcd();
    // 1. Direct oracle test of O(N) mcd_tbil_wmed_bitmask vs stable
    // insertion-sort oracle across 8/10/12-bit + ties
    uint32_t seed = 0xCAFEBEEFu;
    std::vector<double> hist(4096, 0.0);
    for (int trial = 0; trial < 200; ++trial) {
        const int32_t maxv =
            (trial % 3 == 0) ? 255 : ((trial % 3 == 1) ? 1023 : 4095);
        const int32_t n =
            (trial % 4 == 0)
                ? 9
                : ((trial % 4 == 1) ? 25 : ((trial % 4 == 2) ? 49 : 121));
        int32_t vals[121];
        double wts[121];
        for (int32_t i = 0; i < n; ++i) {
            vals[i] = static_cast<int32_t>(lcg(seed) %
                                           static_cast<uint32_t>(maxv + 1));
            wts[i] = (trial % 10 == 0)
                         ? 0.0
                         : (0.125 * static_cast<double>(lcg(seed) & 15u));
        }
        const int32_t fallback =
            static_cast<int32_t>(lcg(seed) % static_cast<uint32_t>(maxv + 1));
        const bool cw = (trial & 1) != 0;
        const int32_t center_val = vals[n / 2];
        const double cw_weight = 1.0 + 0.25 * static_cast<double>(trial & 7);

        const int32_t ref = reference_insertion_wmed(
            vals, wts, n, fallback, cw, center_val, cw_weight);
        const int32_t got = mcd_tbil_wmed_bitmask(
            vals, wts, n, fallback, cw, center_val, cw_weight, hist.data());
        EXPECT_EQ(got, ref) << "trial=" << trial;
    }

    // 2. Full plane TBilateral across diameters 5, 7, 11, restypes 0/1/2, d2
    // 0/1, 8/10/12-bit: parallel == serial & SIMD == C
    McdPool* pool = nullptr;
    ASSERT_EQ(svt_mcd_pool_create(4u, &pool), MCD_SUCCESS);

    const uint32_t w = 53, h = 41;
    for (int bd : {8, 10, 12}) {
        const uint32_t maxv = (1u << bd) - 1u;
        const bool hbd = (bd > 8);
        std::vector<uint8_t> s8(w * h), ser8(w * h), par8(w * h);
        std::vector<uint16_t> s16(w * h), ser16(w * h), par16(w * h);
        for (size_t i = 0; i < w * h; ++i) {
            uint32_t v = lcg(seed) & maxv;
            if (!hbd) {
                s8[i] = static_cast<uint8_t>(v);
            } else {
                s16[i] = static_cast<uint16_t>(v);
            }
        }
        McdPlane spl{w,
                     h,
                     w,
                     hbd,
                     hbd ? static_cast<void*>(s16.data())
                         : static_cast<void*>(s8.data())};
        McdPlane dser{w,
                      h,
                      w,
                      hbd,
                      hbd ? static_cast<void*>(ser16.data())
                          : static_cast<void*>(ser8.data())};
        McdPlane dpar{w,
                      h,
                      w,
                      hbd,
                      hbd ? static_cast<void*>(par16.data())
                          : static_cast<void*>(par8.data())};

        for (int diam : {5, 7, 11}) {
            for (int restype : {0, 1, 2}) {
                for (int d2 : {0, 1}) {
                    McdTbilCfg cfg = make_tbil_cfg(diam, restype, d2);
                    McdTbilCtx* ctx = nullptr;
                    ASSERT_EQ(svt_mcd_tbil_ctx_create(
                                  &cfg, static_cast<uint32_t>(bd), &ctx),
                              MCD_SUCCESS);
                    ASSERT_EQ(svt_mcd_tbil_plane_with_ctx(ctx, 0u, &spl, &dser),
                              MCD_SUCCESS);
                    ASSERT_EQ(svt_mcd_tbil_plane_with_ctx_pool(
                                  ctx, 0u, &spl, &dpar, pool),
                              MCD_SUCCESS);
                    if (!hbd) {
                        EXPECT_EQ(ser8, par8)
                            << "bd=" << bd << " diam=" << diam
                            << " rt=" << restype << " d2=" << d2;
                    } else {
                        EXPECT_EQ(ser16, par16)
                            << "bd=" << bd << " diam=" << diam
                            << " rt=" << restype << " d2=" << d2;
                    }
                    svt_mcd_tbil_ctx_destroy(&ctx);
                }
            }
        }
    }

    // 3. Direct C vs RTCD med_row check on diameter 11 (ensures no d2/CW
    // mismatch between _c and AVX2/AVX512)
    McdTbilCfg cfg11 = make_tbil_cfg(11, 2, 1);
    McdTbilCtx* ctx11 = nullptr;
    ASSERT_EQ(svt_mcd_tbil_ctx_create(&cfg11, 10u, &ctx11), MCD_SUCCESS);
    const uint32_t rw = 48, pad = 5, stride = rw + 2 * pad, th = 11 + 8;
    std::vector<uint16_t> padded(stride * th);
    for (size_t i = 0; i < padded.size(); ++i) {
        padded[i] = static_cast<uint16_t>(lcg(seed) & 1023u);
    }
    std::vector<uint16_t> out_simd(rw, 0), out_c(rw, 0);
    const uint16_t* top = padded.data() + pad;
    const uint16_t* cur = top + 5 * stride;
    const double* dw_ctr =
        ctx11->diff_weights[0] + ctx11->pixel_max * (ctx11->cfg.d2 ? 2 : 1);
    svt_mcd_simd_tbil_med_row_u16(top,
                                  cur,
                                  out_simd.data(),
                                  stride,
                                  rw,
                                  ctx11->cfg.diameter[0],
                                  ctx11->spatial_weights[0],
                                  dw_ctr,
                                  ctx11->cfg.d2,
                                  ctx11->cfg.restype == 2,
                                  ctx11->cw_weight[0],
                                  ctx11->pixel_max,
                                  hist.data());
    svt_mcd_simd_tbil_med_row_u16_c(top,
                                    cur,
                                    out_c.data(),
                                    stride,
                                    rw,
                                    ctx11->cfg.diameter[0],
                                    ctx11->spatial_weights[0],
                                    dw_ctr,
                                    ctx11->cfg.d2,
                                    ctx11->cfg.restype == 2,
                                    ctx11->cw_weight[0],
                                    ctx11->pixel_max,
                                    hist.data());
    uint32_t max_diff = 0;
    uint64_t sum_diff = 0;
    size_t n_diff = 0;
    for (size_t i = 0; i < out_c.size(); ++i) {
        const uint32_t a = out_c[i], b = out_simd[i];
        const uint32_t d = a > b ? a - b : b - a;
        if (d > 0) {
            ++n_diff;
            sum_diff += d;
            if (d > max_diff) max_diff = d;
        }
    }
    const double n = static_cast<double>(out_c.size());
    EXPECT_LE(max_diff, 1u);
    EXPECT_LE(static_cast<double>(sum_diff) / n, 0.05);
    EXPECT_LE(static_cast<double>(n_diff) / n, 0.05);
    svt_mcd_tbil_ctx_destroy(&ctx11);
    svt_mcd_pool_destroy(&pool, nullptr);
}

TEST(McDenoiseArch, DfttestRowBandNon16AndFullRangeLutParity) {
    ensure_arch_test_rtcd();
    McdPool* pool = nullptr;
    McdBufPool* bp = nullptr;
    ASSERT_EQ(svt_mcd_pool_create(4u, &pool), MCD_SUCCESS);
    ASSERT_EQ(svt_mcd_buf_pool_create(16ull * 1024ull * 1024ull, &bp),
              MCD_SUCCESS);

    uint32_t seed = 0x13572468u;
    const uint32_t w = 73, h = 65;

    for (int bd : {8, 10}) {
        const uint32_t maxv = (1u << bd) - 1u;
        const bool hbd = (bd > 8);
        std::vector<uint8_t> s8(w * h), ser8(w * h), par8(w * h);
        std::vector<uint16_t> s16(w * h), ser16(w * h), par16(w * h);
        for (size_t i = 0; i < w * h; ++i) {
            uint32_t v = lcg(seed) & maxv;
            if (!hbd) {
                s8[i] = static_cast<uint8_t>(v);
            } else {
                s16[i] = static_cast<uint16_t>(v);
            }
        }
        McdPlane spl{w,
                     h,
                     w,
                     hbd,
                     hbd ? static_cast<void*>(s16.data())
                         : static_cast<void*>(s8.data())};
        McdPlane dser{w,
                      h,
                      w,
                      hbd,
                      hbd ? static_cast<void*>(ser16.data())
                          : static_cast<void*>(ser8.data())};
        McdPlane dpar{w,
                      h,
                      w,
                      hbd,
                      hbd ? static_cast<void*>(par16.data())
                          : static_cast<void*>(par8.data())};

        const int sb_list[] = {8, 12, 16, 32};
        const int so_list[] = {4, 6, 12, 16};
        for (int idx = 0; idx < 4; ++idx) {
            McdDftCfg dcfg = make_dft_cfg(sb_list[idx], so_list[idx]);
            McdDftCtx* dctx = nullptr;
            ASSERT_EQ(svt_mcd_dfttest_ctx_create_cfg(&dcfg, &dctx),
                      MCD_SUCCESS);
            ASSERT_EQ(svt_mcd_dfttest_plane_with_ctx(
                          dctx, &spl, &dser, static_cast<uint32_t>(bd)),
                      MCD_SUCCESS);
            ASSERT_EQ(
                svt_mcd_dfttest_plane_with_ctx_pool(
                    dctx, &spl, &dpar, static_cast<uint32_t>(bd), bp, pool),
                MCD_SUCCESS);
            if (!hbd) {
                EXPECT_EQ(ser8, par8)
                    << "bd=" << bd << " sbsize=" << sb_list[idx];
            } else {
                EXPECT_EQ(ser16, par16)
                    << "bd=" << bd << " sbsize=" << sb_list[idx];
            }
            svt_mcd_dfttest_ctx_destroy(&dctx);
        }
    }

    // FullRange LUT vs direct prefilter_full_range across 8/10/12-bit and
    // full/limited
    for (int bd : {8, 10, 12}) {
        const uint32_t maxv = (1u << bd) - 1u;
        const bool hbd = (bd > 8);
        const uint32_t cw = w >> 1, ch = h >> 1;
        std::vector<uint8_t> y8(w * h), u8(cw * ch), v8(cw * ch);
        std::vector<uint16_t> y16(w * h), u16(cw * ch), v16(cw * ch);
        for (size_t i = 0; i < w * h; ++i) {
            uint32_t val = static_cast<uint32_t>(i) & maxv;
            if (!hbd)
                y8[i] = static_cast<uint8_t>(val);
            else
                y16[i] = static_cast<uint16_t>(val);
        }
        for (size_t i = 0; i < cw * ch; ++i) {
            uint32_t val = static_cast<uint32_t>(i * 7u) & maxv;
            if (!hbd) {
                u8[i] = static_cast<uint8_t>(val);
                v8[i] = static_cast<uint8_t>(val ^ 13u);
            } else {
                u16[i] = static_cast<uint16_t>(val);
                v16[i] = static_cast<uint16_t>(val ^ 13u);
            }
        }
        for (bool fr : {false, true}) {
            std::vector<uint8_t> oy8_d(w * h), ou8_d(cw * ch), ov8_d(cw * ch),
                oy8_l(w * h), ou8_l(cw * ch), ov8_l(cw * ch);
            std::vector<uint16_t> oy16_d(w * h), ou16_d(cw * ch),
                ov16_d(cw * ch), oy16_l(w * h), ou16_l(cw * ch),
                ov16_l(cw * ch);
            McdPlane src[3] = {
                {w,
                 h,
                 w,
                 hbd,
                 hbd ? static_cast<void*>(y16.data())
                     : static_cast<void*>(y8.data())},
                {cw,
                 ch,
                 cw,
                 hbd,
                 hbd ? static_cast<void*>(u16.data())
                     : static_cast<void*>(u8.data())},
                {cw,
                 ch,
                 cw,
                 hbd,
                 hbd ? static_cast<void*>(v16.data())
                     : static_cast<void*>(v8.data())},
            };
            McdPlane d_dir[3] = {
                {w,
                 h,
                 w,
                 hbd,
                 hbd ? static_cast<void*>(oy16_d.data())
                     : static_cast<void*>(oy8_d.data())},
                {cw,
                 ch,
                 cw,
                 hbd,
                 hbd ? static_cast<void*>(ou16_d.data())
                     : static_cast<void*>(ou8_d.data())},
                {cw,
                 ch,
                 cw,
                 hbd,
                 hbd ? static_cast<void*>(ov16_d.data())
                     : static_cast<void*>(ov8_d.data())},
            };
            McdPlane d_lut[3] = {
                {w,
                 h,
                 w,
                 hbd,
                 hbd ? static_cast<void*>(oy16_l.data())
                     : static_cast<void*>(oy8_l.data())},
                {cw,
                 ch,
                 cw,
                 hbd,
                 hbd ? static_cast<void*>(ou16_l.data())
                     : static_cast<void*>(ou8_l.data())},
                {cw,
                 ch,
                 cw,
                 hbd,
                 hbd ? static_cast<void*>(ov16_l.data())
                     : static_cast<void*>(ov8_l.data())},
            };
            McdFullRangeLut lut{};
            ASSERT_EQ(svt_mcd_fullrange_lut_init(
                          &lut, static_cast<uint32_t>(bd), fr, 2.0, 0.0625),
                      MCD_SUCCESS);
            ASSERT_EQ(
                svt_mcd_prefilter_full_range(
                    src, d_dir, 3u, static_cast<uint32_t>(bd), fr, 2.0, 0.0625),
                MCD_SUCCESS);
            ASSERT_EQ(
                svt_mcd_prefilter_full_range_lut(&lut, src, d_lut, 3u, pool),
                MCD_SUCCESS);
            if (!hbd) {
                EXPECT_EQ(oy8_d, oy8_l);
                EXPECT_EQ(ou8_d, ou8_l);
                EXPECT_EQ(ov8_d, ov8_l);
            } else {
                EXPECT_EQ(oy16_d, oy16_l);
                EXPECT_EQ(ou16_d, ou16_l);
                EXPECT_EQ(ov16_d, ov16_l);
            }
        }
    }

    svt_mcd_buf_pool_destroy(&bp);
    svt_mcd_pool_destroy(&pool, nullptr);
}

TEST(McDenoiseArch, DegrainParallelStripesZeroRefAndCompactionParity) {
    ensure_arch_test_rtcd();
    McdPool* pool = nullptr;
    McdBufPool* bp = nullptr;
    McdDegrainScratch* dsc = nullptr;
    McdOverlapCache* ovc = nullptr;
    ASSERT_EQ(svt_mcd_pool_create(4u, &pool), MCD_SUCCESS);
    ASSERT_EQ(svt_mcd_buf_pool_create(32ull * 1024ull * 1024ull, &bp),
              MCD_SUCCESS);
    ASSERT_EQ(svt_mcd_degrain_scratch_create(&dsc), MCD_SUCCESS);
    ASSERT_EQ(svt_mcd_overlap_cache_create(&ovc), MCD_SUCCESS);

    const uint32_t w = 160, h = 144;
    uint32_t seed = 0x99887766u;

    for (int bd : {8, 10, 12}) {
        const bool hbd = (bd > 8);
        const uint32_t maxv = (1u << bd) - 1u;
        const size_t esz = hbd ? 2u : 1u;
        const uint32_t pad = 32u;

        auto make_frame = [&](int offset) {
            struct Owned {
                McdFrame fr{};
                std::vector<uint8_t> b[3];
                McdPelSet* pel = nullptr;
            } out;
            out.fr.num_planes = 3;
            out.fr.x_ss = 1;
            out.fr.y_ss = 1;
            out.fr.bitdepth = static_cast<uint32_t>(bd);
            out.fr.prefiltered = true;
            for (uint32_t p = 0; p < 3; ++p) {
                const uint32_t pw = p ? (w >> 1) : w;
                const uint32_t ph = p ? (h >> 1) : h;
                const uint32_t stride = ((pw + 2u * pad) + 15u) & ~15u;
                out.b[p].assign(
                    static_cast<size_t>(stride) * (ph + 2u * pad) * esz, 0);
                uint8_t* vis = out.b[p].data() +
                               (static_cast<size_t>(pad) * stride + pad) * esz;
                for (uint32_t y = 0; y < ph; ++y) {
                    for (uint32_t x = 0; x < pw; ++x) {
                        uint32_t v = ((x * 5u + y * 11u +
                                       static_cast<uint32_t>(offset * 17) +
                                       (lcg(seed) & 31u)) &
                                      maxv);
                        if (hbd)
                            reinterpret_cast<uint16_t*>(vis)[y * stride + x] =
                                static_cast<uint16_t>(v);
                        else
                            vis[y * stride + x] = static_cast<uint8_t>(v);
                    }
                    if (hbd) {
                        auto* row =
                            reinterpret_cast<uint16_t*>(vis) + y * stride;
                        for (uint32_t i = 1; i <= pad; ++i) {
                            row[-static_cast<int>(i)] = row[0];
                            row[pw - 1 + i] = row[pw - 1];
                        }
                    } else {
                        std::memset(
                            vis + y * stride - pad, vis[y * stride], pad);
                        std::memset(vis + y * stride + pw,
                                    vis[y * stride + pw - 1],
                                    pad);
                    }
                }
                const size_t rowb = static_cast<size_t>(pw + 2u * pad) * esz;
                for (uint32_t y = 0; y < pad; ++y) {
                    std::memcpy(
                        out.b[p].data() + static_cast<size_t>(y) * stride * esz,
                        vis - pad * esz,
                        rowb);
                    std::memcpy(
                        vis + static_cast<size_t>(ph + y) * stride * esz -
                            pad * esz,
                        vis + static_cast<size_t>(ph - 1) * stride * esz -
                            pad * esz,
                        rowb);
                }
                out.fr.planes[p] = McdPlane{pw, ph, stride, hbd, vis};
                out.fr.fplanes[p] = out.fr.planes[p];
            }
            EXPECT_EQ(svt_mcd_pelset_create_mvu_ex(out.fr.planes,
                                                   3u,
                                                   1u,
                                                   1u,
                                                   static_cast<uint32_t>(bd),
                                                   pad,
                                                   pad,
                                                   2u,
                                                   2,
                                                   nullptr,
                                                   false,
                                                   bp,
                                                   pool,
                                                   &out.pel),
                      MCD_SUCCESS);
            out.fr.pel = out.pel;
            out.fr.pel_valid = (out.pel != nullptr);
            return out;
        };

        auto f_cur = make_frame(0);
        auto f_r0 = make_frame(1);
        auto f_r1 = make_frame(-2);

        for (uint32_t ov : {0u, 8u}) {
            const uint32_t bw = 16u, bh = 16u, step = bw - ov;
            const uint32_t nbx = (w - ov + step - 1u) / step;
            const uint32_t nby = (h - ov + step - 1u) / step;
            const uint32_t nb = nbx * nby;
            std::vector<McdVector> v0(nb), v1(nb);
            for (uint32_t by = 0; by < nby; ++by) {
                for (uint32_t bx = 0; bx < nbx; ++bx) {
                    const size_t idx = static_cast<size_t>(by) * nbx + bx;
                    v0[idx].x = static_cast<int32_t>((bx % 5u) - 2);
                    v0[idx].y = static_cast<int32_t>((by % 3u) - 1);
                    v1[idx].x = -v0[idx].x;
                    v1[idx].y = -v0[idx].y;
                    // Mix normal blocks, single-ref-dropped blocks
                    // (compaction), and all-zero-ref blocks (fast path)
                    if (by % 5u == 2u) {
                        v0[idx].sad = 1000000;
                        v1[idx].sad = 1000000;
                    } else if ((bx + by) % 3u == 0u) {
                        v0[idx].sad = 40 * (1 << (bd - 8));
                        v1[idx].sad = 1000000;
                    } else {
                        v0[idx].sad = 30 * (1 << (bd - 8));
                        v1[idx].sad = 50 * (1 << (bd - 8));
                    }
                    v0[idx].sad_norm = 0;
                    v1[idx].sad_norm = 0;
                }
            }
            McdMeResult r0{bw,
                           bh,
                           ov,
                           ov,
                           2u,
                           true,
                           nbx,
                           nby,
                           v0.data(),
                           false,
                           nullptr,
                           0u};
            McdMeResult r1{bw,
                           bh,
                           ov,
                           ov,
                           2u,
                           true,
                           nbx,
                           nby,
                           v1.data(),
                           false,
                           nullptr,
                           0u};
            const McdFrame* refs[2] = {&f_r0.fr, &f_r1.fr};
            const McdMeResult* ress[2] = {&r0, &r1};
            const int32_t deltas[2] = {1, -1};

            McdDegrainCfg dcfg{};
            dcfg.tr = 1;
            dcfg.plane_mask = 0x7u;
            dcfg.thscd1 = 400;
            dcfg.thscd2 = 100.0f;
            for (int p = 0; p < 3; ++p) {
                dcfg.thsad[p] = 400;
                dcfg.limit[p] = 200.0f;
                dcfg.has_limit[p] = true;
            }

            std::vector<uint8_t> ser_b[3], par_b[3];
            McdPlane dst_ser[3]{}, dst_par[3]{};
            for (uint32_t p = 0; p < 3; ++p) {
                const uint32_t pw = p ? (w >> 1) : w;
                const uint32_t ph = p ? (h >> 1) : h;
                ser_b[p].assign(static_cast<size_t>(pw) * ph * esz, 0);
                par_b[p].assign(static_cast<size_t>(pw) * ph * esz, 0);
                dst_ser[p] = McdPlane{pw, ph, pw, hbd, ser_b[p].data()};
                dst_par[p] = McdPlane{pw, ph, pw, hbd, par_b[p].data()};
            }

            ASSERT_EQ(svt_mcd_degrain_frame_cfg(
                          &f_cur.fr, refs, ress, deltas, 2u, &dcfg, dst_ser),
                      MCD_SUCCESS);
            ASSERT_EQ(svt_mcd_degrain_frame_cfg_ex(&f_cur.fr,
                                                   refs,
                                                   ress,
                                                   deltas,
                                                   2u,
                                                   &dcfg,
                                                   ovc,
                                                   dsc,
                                                   bp,
                                                   pool,
                                                   dst_par),
                      MCD_SUCCESS);
            for (uint32_t p = 0; p < 3; ++p) {
                EXPECT_EQ(ser_b[p], par_b[p])
                    << "bd=" << bd << " ov=" << ov << " plane=" << p;
            }
        }

        svt_mcd_pelset_destroy(&f_cur.pel);
        svt_mcd_pelset_destroy(&f_r0.pel);
        svt_mcd_pelset_destroy(&f_r1.pel);
    }

    svt_mcd_overlap_cache_destroy(&ovc);
    svt_mcd_degrain_scratch_destroy(&dsc);
    svt_mcd_buf_pool_destroy(&bp);
    svt_mcd_pool_destroy(&pool, nullptr);
}

TEST(McDenoiseArch, MaskMergePoolParallelMatchesSerialBitExact) {
    ensure_arch_test_rtcd();
    McdPool* pool = nullptr;
    McdBufPool* bp = nullptr;
    ASSERT_EQ(svt_mcd_pool_create(4u, &pool), MCD_SUCCESS);
    ASSERT_EQ(svt_mcd_buf_pool_create(16ull * 1024ull * 1024ull, &bp),
              MCD_SUCCESS);

    const uint32_t w = 288u, h = 192u, cw = w >> 1, ch = h >> 1;
    uint32_t seed = 0x42424242u;

    for (int bd : {8, 10}) {
        const bool hbd = (bd > 8);
        const uint32_t maxv = (1u << bd) - 1u;
        for (bool fr : {false, true}) {
            std::vector<uint8_t> sy8(w * h), su8(cw * ch), sv8(cw * ch);
            std::vector<uint8_t> fy8(w * h), fu8(cw * ch), fv8(cw * ch);
            std::vector<uint8_t> oy8_s(w * h), ou8_s(cw * ch), ov8_s(cw * ch);
            std::vector<uint8_t> oy8_p(w * h), ou8_p(cw * ch), ov8_p(cw * ch);
            std::vector<uint16_t> sy16(w * h), su16(cw * ch), sv16(cw * ch);
            std::vector<uint16_t> fy16(w * h), fu16(cw * ch), fv16(cw * ch);
            std::vector<uint16_t> oy16_s(w * h), ou16_s(cw * ch),
                ov16_s(cw * ch);
            std::vector<uint16_t> oy16_p(w * h), ou16_p(cw * ch),
                ov16_p(cw * ch);

            for (size_t i = 0; i < w * h; ++i) {
                const uint32_t sv = lcg(seed) & maxv;
                const uint32_t fv = lcg(seed) & maxv;
                if (!hbd) {
                    sy8[i] = static_cast<uint8_t>(sv);
                    fy8[i] = static_cast<uint8_t>(fv);
                } else {
                    sy16[i] = static_cast<uint16_t>(sv);
                    fy16[i] = static_cast<uint16_t>(fv);
                }
            }
            for (size_t i = 0; i < cw * ch; ++i) {
                const uint32_t sv = lcg(seed) & maxv;
                const uint32_t fv = lcg(seed) & maxv;
                if (!hbd) {
                    su8[i] = static_cast<uint8_t>(sv);
                    fu8[i] = static_cast<uint8_t>(fv);
                    sv8[i] = static_cast<uint8_t>(sv ^ 5u);
                    fv8[i] = static_cast<uint8_t>(fv ^ 3u);
                } else {
                    su16[i] = static_cast<uint16_t>(sv);
                    fu16[i] = static_cast<uint16_t>(fv);
                    sv16[i] = static_cast<uint16_t>(sv ^ 5u);
                    fv16[i] = static_cast<uint16_t>(fv ^ 3u);
                }
            }

            McdPlane src[3] = {
                {w,
                 h,
                 w,
                 hbd,
                 hbd ? static_cast<void*>(sy16.data())
                     : static_cast<void*>(sy8.data())},
                {cw,
                 ch,
                 cw,
                 hbd,
                 hbd ? static_cast<void*>(su16.data())
                     : static_cast<void*>(su8.data())},
                {cw,
                 ch,
                 cw,
                 hbd,
                 hbd ? static_cast<void*>(sv16.data())
                     : static_cast<void*>(sv8.data())},
            };
            McdPlane flt[3] = {
                {w,
                 h,
                 w,
                 hbd,
                 hbd ? static_cast<void*>(fy16.data())
                     : static_cast<void*>(fy8.data())},
                {cw,
                 ch,
                 cw,
                 hbd,
                 hbd ? static_cast<void*>(fu16.data())
                     : static_cast<void*>(fu8.data())},
                {cw,
                 ch,
                 cw,
                 hbd,
                 hbd ? static_cast<void*>(fv16.data())
                     : static_cast<void*>(fv8.data())},
            };
            McdPlane oser[3] = {
                {w,
                 h,
                 w,
                 hbd,
                 hbd ? static_cast<void*>(oy16_s.data())
                     : static_cast<void*>(oy8_s.data())},
                {cw,
                 ch,
                 cw,
                 hbd,
                 hbd ? static_cast<void*>(ou16_s.data())
                     : static_cast<void*>(ou8_s.data())},
                {cw,
                 ch,
                 cw,
                 hbd,
                 hbd ? static_cast<void*>(ov16_s.data())
                     : static_cast<void*>(ov8_s.data())},
            };
            McdPlane opar[3] = {
                {w,
                 h,
                 w,
                 hbd,
                 hbd ? static_cast<void*>(oy16_p.data())
                     : static_cast<void*>(oy8_p.data())},
                {cw,
                 ch,
                 cw,
                 hbd,
                 hbd ? static_cast<void*>(ou16_p.data())
                     : static_cast<void*>(ou8_p.data())},
                {cw,
                 ch,
                 cw,
                 hbd,
                 hbd ? static_cast<void*>(ov16_p.data())
                     : static_cast<void*>(ov8_p.data())},
            };

            ASSERT_EQ(
                svt_mcd_prefilter_mask_merge_pool(src,
                                                  flt,
                                                  oser,
                                                  3u,
                                                  1u,
                                                  1u,
                                                  static_cast<uint32_t>(bd),
                                                  fr,
                                                  0u,
                                                  bp,
                                                  nullptr),
                MCD_SUCCESS);
            ASSERT_EQ(
                svt_mcd_prefilter_mask_merge_pool(src,
                                                  flt,
                                                  opar,
                                                  3u,
                                                  1u,
                                                  1u,
                                                  static_cast<uint32_t>(bd),
                                                  fr,
                                                  0u,
                                                  bp,
                                                  pool),
                MCD_SUCCESS);

            if (!hbd) {
                EXPECT_EQ(oy8_s, oy8_p);
                EXPECT_EQ(ou8_s, ou8_p);
                EXPECT_EQ(ov8_s, ov8_p);
            } else {
                EXPECT_EQ(oy16_s, oy16_p);
                EXPECT_EQ(ou16_s, ou16_p);
                EXPECT_EQ(ov16_s, ov16_p);
            }
        }
    }

    svt_mcd_buf_pool_destroy(&bp);
    svt_mcd_pool_destroy(&pool, nullptr);
}

}  // namespace
