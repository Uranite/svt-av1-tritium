/*
 * Copyright (c) 2026, Uranite
 * GPL-2.0-or-later
 */
#include <atomic>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "common_dsp_rtcd.h"
#include "gtest/gtest.h"
#include "mc_denoise_internal.h"
#include "mc_denoise_pool.h"
#include "mc_denoise_tbilateral.h"

namespace {

static EbCpuFlags mcd_test_hw_cpu_flags() {
#if defined(ARCH_X86_64) || defined(ARCH_AARCH64)
    return svt_aom_get_cpu_flags_to_use();
#else
    return 0;
#endif
}

struct ScopedRtcdRestore {
    ~ScopedRtcdRestore() {
        svt_aom_setup_common_rtcd_internal(mcd_test_hw_cpu_flags());
    }
};

static uint32_t lcg(uint32_t* s) {
    *s = (*s) * 1664525u + 1013904223u;
    return *s;
}

template <typename T>
static void expect_near_u(const std::vector<T>& ref,
                          const std::vector<T>& got,
                          const std::string& ctx = "") {
    ASSERT_EQ(ref.size(), got.size()) << ctx;
    uint32_t max_diff = 0;
    uint64_t sum_diff = 0;
    size_t n_diff = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const uint32_t a = ref[i], b = got[i];
        const uint32_t d = a > b ? a - b : b - a;
        if (d > 0) {
            ++n_diff;
            sum_diff += d;
            if (d > max_diff) max_diff = d;
        }
    }
    const double n = ref.empty() ? 1.0 : static_cast<double>(ref.size());
    const double mean_diff = static_cast<double>(sum_diff) / n;
    const double frac_diff = static_cast<double>(n_diff) / n;
    EXPECT_LE(max_diff, 1u) << ctx << " max_diff=" << max_diff
                            << " mean=" << mean_diff << " frac=" << frac_diff;
    if (ref.size() >= 32u) {
        EXPECT_LE(mean_diff, 0.05) << ctx << " mean=" << mean_diff;
        EXPECT_LE(frac_diff, 0.05) << ctx << " frac=" << frac_diff;
    }
}

static McdTbilCfg make_cfg(int32_t diam, double sdev, double idev, double cs,
                           int32_t restype, bool d2 = false) {
    McdTbilCfg c;
    memset(&c, 0, sizeof(c));
    for (int i = 0; i < 3; ++i) {
        c.diameter[i] = diam;
        c.sdev[i] = sdev;
        c.idev[i] = idev;
        c.cs[i] = cs;
    }
    c.d2 = d2;
    c.kern_s = 2;
    c.kern_i = 2;
    c.restype = restype;
    c.plane_mask = 0x7;
    return c;
}

TEST(McDenoiseTbilateralTest, Avx2MatchesScalarWithin1LsbAcrossModesAndDepths) {
    const uint32_t widths[] = {5, 9, 13, 16, 23, 35};
    const uint32_t bitdepths[] = {8, 10, 12};
    uint32_t seed = 0x13579BDFu;

    const McdTbilCfg configs[] = {
        make_cfg(3, 1.0, 50.0, 3.0, 2, false), /* user's exact target config */
        make_cfg(3, 1.0, 50.0, 3.0, 1, false),
        make_cfg(3, 1.0, 50.0, 3.0, 2, true),
        make_cfg(3, 1.4, 12.0, 1.0, 0, false),
        make_cfg(5, 1.4, 12.0, 1.0, 0, false),
        make_cfg(5, 1.4, 12.0, 1.0, 0, true),
    };

    for (uint32_t bd : bitdepths) {
        const uint32_t peak = (1u << bd) - 1u;
        const bool highbd = bd > 8;
        for (const McdTbilCfg& cfg : configs) {
            McdTbilCtx* ctx = nullptr;
            ASSERT_EQ(svt_mcd_tbil_ctx_create(&cfg, bd, &ctx), MCD_SUCCESS);
            for (uint32_t w : widths) {
                const uint32_t h = 9;
                if (!highbd) {
                    std::vector<uint8_t> src(w * h);
                    for (size_t i = 0; i < src.size(); ++i) {
                        src[i] = (uint8_t)(lcg(&seed) & 0xFFu);
                    }
                    std::vector<uint8_t> dc(w * h, 0), ds(w * h, 0);
                    McdPlane ps{w, h, w, false, src.data()};
                    McdPlane pdc{w, h, w, false, dc.data()};
                    McdPlane pds{w, h, w, false, ds.data()};
                    svt_aom_setup_common_rtcd_internal(0);
                    ASSERT_EQ(svt_mcd_tbil_plane_with_ctx(ctx, 0, &ps, &pdc),
                              MCD_SUCCESS);
                    svt_aom_setup_common_rtcd_internal(mcd_test_hw_cpu_flags());
                    ASSERT_EQ(svt_mcd_tbil_plane_with_ctx(ctx, 0, &ps, &pds),
                              MCD_SUCCESS);
                    expect_near_u(dc, ds,
                                  "bd=" + std::to_string(bd) +
                                      " w=" + std::to_string(w) +
                                      " rt=" + std::to_string(cfg.restype) +
                                      " d2=" + std::to_string(cfg.d2));
                } else {
                    std::vector<uint16_t> src(w * h);
                    for (size_t i = 0; i < src.size(); ++i) {
                        src[i] = (uint16_t)(lcg(&seed) % (peak + 1u));
                    }
                    std::vector<uint16_t> dc(w * h, 0), ds(w * h, 0);
                    McdPlane ps{w, h, w, true, src.data()};
                    McdPlane pdc{w, h, w, true, dc.data()};
                    McdPlane pds{w, h, w, true, ds.data()};
                    svt_aom_setup_common_rtcd_internal(0);
                    ASSERT_EQ(svt_mcd_tbil_plane_with_ctx(ctx, 0, &ps, &pdc),
                              MCD_SUCCESS);
                    svt_aom_setup_common_rtcd_internal(mcd_test_hw_cpu_flags());
                    ASSERT_EQ(svt_mcd_tbil_plane_with_ctx(ctx, 0, &ps, &pds),
                              MCD_SUCCESS);
                    expect_near_u(dc, ds,
                                  "bd=" + std::to_string(bd) +
                                      " w=" + std::to_string(w) +
                                      " rt=" + std::to_string(cfg.restype) +
                                      " d2=" + std::to_string(cfg.d2));
                }
            }
            svt_mcd_tbil_ctx_destroy(&ctx);
        }
    }
}

TEST(McDenoiseTbilateralTest,
     AllResTypesPreserveConstantPlaneAndSuppressImpulse) {
    const uint32_t w = 16, h = 16;
    for (int32_t rt = 0; rt <= 3; ++rt) {
        McdTbilCfg cfg = make_cfg(3, 1.0, 50.0, 1.0, rt, false);
        McdTbilCtx* ctx = nullptr;
        ASSERT_EQ(svt_mcd_tbil_ctx_create(&cfg, 8, &ctx), MCD_SUCCESS);

        std::vector<uint8_t> flat(w * h, 120), out(w * h, 0);
        McdPlane ps{w, h, w, false, flat.data()};
        McdPlane pd{w, h, w, false, out.data()};
        svt_aom_setup_common_rtcd_internal(mcd_test_hw_cpu_flags());
        ASSERT_EQ(svt_mcd_tbil_plane_with_ctx(ctx, 0, &ps, &pd), MCD_SUCCESS);
        EXPECT_EQ(flat, out) << "restype=" << rt;

        /* +10 impulse at (8,8) attenuated toward 120 */
        flat[8 * w + 8] = 130;
        ASSERT_EQ(svt_mcd_tbil_plane_with_ctx(ctx, 0, &ps, &pd), MCD_SUCCESS);
        EXPECT_LT(out[8 * w + 8], 130) << "restype=" << rt;
        EXPECT_GE(out[8 * w + 8], 120) << "restype=" << rt;

        svt_mcd_tbil_ctx_destroy(&ctx);
    }
}

TEST(McDenoiseTbilateralTest, CwMedianUsesZeroDiffWeightAndValidatesParams) {
    // 5x5 constant 100 with center impulse 120: high cs in restype=2 should
    // preserve 120 while restype=1 outputs 100
    const uint32_t w = 9, h = 9;
    std::vector<uint8_t> src(w * h, 100), out_med(w * h, 0), out_cw(w * h, 0);
    src[4 * w + 4] = 120;
    McdPlane ps{w, h, w, false, src.data()};
    McdPlane p_med{w, h, w, false, out_med.data()};
    McdPlane p_cw{w, h, w, false, out_cw.data()};

    McdTbilCfg cfg_med = make_cfg(3, 1.4, 25.0, 2.0, 1, false);
    McdTbilCfg cfg_cw = make_cfg(3, 1.4, 25.0, 2.0, 2, false);
    McdTbilCtx* ctx_med = nullptr;
    McdTbilCtx* ctx_cw = nullptr;
    ASSERT_EQ(svt_mcd_tbil_ctx_create(&cfg_med, 8, &ctx_med), MCD_SUCCESS);
    ASSERT_EQ(svt_mcd_tbil_ctx_create(&cfg_cw, 8, &ctx_cw), MCD_SUCCESS);
    svt_aom_setup_common_rtcd_internal(mcd_test_hw_cpu_flags());
    ASSERT_EQ(svt_mcd_tbil_plane_with_ctx(ctx_med, 0, &ps, &p_med),
              MCD_SUCCESS);
    ASSERT_EQ(svt_mcd_tbil_plane_with_ctx(ctx_cw, 0, &ps, &p_cw), MCD_SUCCESS);
    EXPECT_EQ(out_med[4 * w + 4], 100);
    EXPECT_EQ(out_cw[4 * w + 4], 120);
    svt_mcd_tbil_ctx_destroy(&ctx_med);
    svt_mcd_tbil_ctx_destroy(&ctx_cw);

    // Direct API validation
    McdTbilCtx* bad = nullptr;
    McdTbilCfg c = make_cfg(3, 1.0, 7.0, 1.0, 0, false);
    c.sdev[0] = 0.0;
    EXPECT_EQ(svt_mcd_tbil_ctx_create(&c, 8, &bad), MCD_ERR_PARAM);
    c = make_cfg(3, 1.0, 7.0, 1.0, 0, false);
    c.idev[1] = -1.0;
    EXPECT_EQ(svt_mcd_tbil_ctx_create(&c, 8, &bad), MCD_ERR_PARAM);
    c = make_cfg(3, 1.0, 7.0, 1.0, 0, false);
    c.cs[2] = -0.5;
    EXPECT_EQ(svt_mcd_tbil_ctx_create(&c, 8, &bad), MCD_ERR_PARAM);
    c = make_cfg(3, 1.0, 7.0, 1.0, 0, false);
    c.kern_s = 10;
    EXPECT_EQ(svt_mcd_tbil_ctx_create(&c, 8, &bad), MCD_ERR_PARAM);
    c = make_cfg(3, 1.0, 7.0, 1.0, 0, false);
    c.restype = 4;
    EXPECT_EQ(svt_mcd_tbil_ctx_create(&c, 8, &bad), MCD_ERR_PARAM);
}

TEST(McDenoiseTbilateralTest, AllSimdTiersMatchScalarWithin1Lsb) {
    ScopedRtcdRestore rtcd_restore;
    struct Tier {
        EbCpuFlags flags;
        const char* name;
    };
#if defined(ARCH_X86_64)
    const Tier tiers[] = {
        {EB_CPU_FLAGS_SSE2, "SSE2"},
        {EB_CPU_FLAGS_SSE2 | EB_CPU_FLAGS_SSE4_1, "SSE4_1"},
        {EB_CPU_FLAGS_SSE2 | EB_CPU_FLAGS_AVX2, "AVX2"},
        {EB_CPU_FLAGS_SSE2 | EB_CPU_FLAGS_AVX2 | EB_CPU_FLAGS_AVX512F,
         "AVX512"},
    };
    const EbCpuFlags hw_flags = svt_aom_get_cpu_flags_to_use();
#elif defined(ARCH_AARCH64)
    const Tier tiers[] = {
        {EB_CPU_FLAGS_NEON, "NEON"},
        {EB_CPU_FLAGS_NEON | EB_CPU_FLAGS_NEON_DOTPROD |
             EB_CPU_FLAGS_NEON_I8MM | EB_CPU_FLAGS_SVE,
         "SVE"},
    };
    const EbCpuFlags hw_flags = svt_aom_get_cpu_flags_to_use();
#else
    const Tier tiers[] = {{0, "C"}};
    const EbCpuFlags hw_flags = 0;
#endif
    uint32_t seed = 0x24681357u;
    const uint32_t w = 19u, h = 9u;
    const McdTbilCfg configs[] = {
        make_cfg(3, 1.0, 50.0, 3.0, 2, false),
        make_cfg(3, 1.0, 50.0, 3.0, 1, false),
        make_cfg(3, 1.4, 12.0, 1.0, 0, true),
        make_cfg(5, 1.4, 12.0, 1.0, 0, false),
    };
    for (uint32_t bd : {8u, 12u}) {
        const uint32_t peak = (1u << bd) - 1u;
        for (const McdTbilCfg& cfg : configs) {
            McdTbilCtx* ctx = nullptr;
            ASSERT_EQ(svt_mcd_tbil_ctx_create(&cfg, bd, &ctx), MCD_SUCCESS);
            if (bd == 8u) {
                std::vector<uint8_t> src(w * h), dc(w * h), ds(w * h);
                for (size_t i = 0; i < src.size(); ++i) {
                    src[i] = (uint8_t)(lcg(&seed) & 0xFFu);
                }
                McdPlane ps{w, h, w, false, src.data()},
                    pdc{w, h, w, false, dc.data()},
                    pds{w, h, w, false, ds.data()};
                svt_aom_setup_common_rtcd_internal(0);
                ASSERT_EQ(svt_mcd_tbil_plane_with_ctx(ctx, 0, &ps, &pdc),
                          MCD_SUCCESS);
                for (const Tier& t : tiers) {
                    if ((hw_flags & t.flags) != t.flags) {
                        continue;
                    }
                    SCOPED_TRACE(t.name);
                    svt_aom_setup_common_rtcd_internal(t.flags);
                    ASSERT_EQ(svt_mcd_tbil_plane_with_ctx(ctx, 0, &ps, &pds),
                              MCD_SUCCESS);
                    expect_near_u(dc, ds, t.name);
                }
            } else {
                std::vector<uint16_t> src(w * h), dc(w * h), ds(w * h);
                for (size_t i = 0; i < src.size(); ++i) {
                    src[i] = (uint16_t)(lcg(&seed) % (peak + 1u));
                }
                McdPlane ps{w, h, w, true, src.data()},
                    pdc{w, h, w, true, dc.data()},
                    pds{w, h, w, true, ds.data()};
                svt_aom_setup_common_rtcd_internal(0);
                ASSERT_EQ(svt_mcd_tbil_plane_with_ctx(ctx, 0, &ps, &pdc),
                          MCD_SUCCESS);
                for (const Tier& t : tiers) {
                    if ((hw_flags & t.flags) != t.flags) {
                        continue;
                    }
                    SCOPED_TRACE(t.name);
                    svt_aom_setup_common_rtcd_internal(t.flags);
                    ASSERT_EQ(svt_mcd_tbil_plane_with_ctx(ctx, 0, &ps, &pds),
                              MCD_SUCCESS);
                    expect_near_u(dc, ds, t.name);
                }
            }
            svt_mcd_tbil_ctx_destroy(&ctx);
        }
    }
    svt_aom_setup_common_rtcd_internal(hw_flags);
}

TEST(McDenoiseTbilateralTest, ClampsOutOfRangeU16SamplesWithoutOob) {
    ScopedRtcdRestore restore;
    const uint32_t w = 24u, h = 16u;
    const uint32_t pmax = 1023u;
    std::vector<uint16_t> raw((size_t)w * h), clamped((size_t)w * h);
    uint32_t seed = 0x7777u;
    for (size_t i = 0; i < raw.size(); ++i) {
        const uint16_t v = (i % 5u == 0u) ? 65535u : (uint16_t)(lcg(&seed) % 2000u);
        raw[i] = v;
        clamped[i] = v > pmax ? (uint16_t)pmax : v;
    }
    McdTbilCfg cfg = make_cfg(5, 1.4, 15.0, 1.0, 1, true);
    McdTbilCtx* ctx = nullptr;
    ASSERT_EQ(svt_mcd_tbil_ctx_create(&cfg, 10u, &ctx), MCD_SUCCESS);

    std::vector<uint16_t> d_raw((size_t)w * h), d_clamp((size_t)w * h);
    McdPlane pr{w, h, w, true, raw.data()}, pc{w, h, w, true, clamped.data()};
    McdPlane odr{w, h, w, true, d_raw.data()}, odc{w, h, w, true, d_clamp.data()};
    ASSERT_EQ(svt_mcd_tbil_plane_with_ctx(ctx, 0, &pr, &odr), MCD_SUCCESS);
    ASSERT_EQ(svt_mcd_tbil_plane_with_ctx(ctx, 0, &pc, &odc), MCD_SUCCESS);
    EXPECT_EQ(d_raw, d_clamp);
    svt_mcd_tbil_ctx_destroy(&ctx);
}

TEST(McDenoiseTbilateralTest, LargeDiameterAnd12BitDiam3MatchScalar) {
    ScopedRtcdRestore restore;
    const EbCpuFlags hw = mcd_test_hw_cpu_flags();
    const EbCpuFlags tiers[] = {
#if defined(ARCH_X86_64)
        EB_CPU_FLAGS_SSE2,
        EB_CPU_FLAGS_SSE4_1,
        EB_CPU_FLAGS_AVX2,
#elif defined(ARCH_AARCH64)
        EB_CPU_FLAGS_NEON,
#endif
    };
    uint32_t seed = 0xabcdef01u;
    const uint32_t w = 29u, h = 23u;

    // diameter > 15 (!d2)
    {
        McdTbilCfg cfg = make_cfg(17, 2.0, 20.0, 1.0, 1, false);
        McdTbilCtx* ctx = nullptr;
        ASSERT_EQ(svt_mcd_tbil_ctx_create(&cfg, 8u, &ctx), MCD_SUCCESS);
        std::vector<uint8_t> src((size_t)w * h), ref((size_t)w * h), got((size_t)w * h);
        for (uint8_t& v : src) v = (uint8_t)(lcg(&seed) & 0xFFu);
        McdPlane ps{w, h, w, false, src.data()}, pr{w, h, w, false, ref.data()},
            pg{w, h, w, false, got.data()};
        svt_aom_setup_common_rtcd_internal(0u);
        ASSERT_EQ(svt_mcd_tbil_plane_with_ctx(ctx, 0, &ps, &pr), MCD_SUCCESS);
        for (EbCpuFlags fl : tiers) {
            if ((hw & fl) != fl) continue;
            svt_aom_setup_common_rtcd_internal(fl);
            ASSERT_EQ(svt_mcd_tbil_plane_with_ctx(ctx, 0, &ps, &pg), MCD_SUCCESS);
            expect_near_u(ref, got, "diam=17 !d2");
        }
        svt_mcd_tbil_ctx_destroy(&ctx);
    }

    // diameter == 3, 12-bit (skips hist allocation)
    {
        McdTbilCfg cfg = make_cfg(3, 1.2, 40.0, 2.0, 2, false);
        McdTbilCtx* ctx = nullptr;
        ASSERT_EQ(svt_mcd_tbil_ctx_create(&cfg, 12u, &ctx), MCD_SUCCESS);
        std::vector<uint16_t> src((size_t)w * h), ref((size_t)w * h), got((size_t)w * h);
        for (uint16_t& v : src) v = (uint16_t)(lcg(&seed) & 0xFFFu);
        McdPlane ps{w, h, w, true, src.data()}, pr{w, h, w, true, ref.data()},
            pg{w, h, w, true, got.data()};
        svt_aom_setup_common_rtcd_internal(0u);
        ASSERT_EQ(svt_mcd_tbil_plane_with_ctx(ctx, 0, &ps, &pr), MCD_SUCCESS);
        for (EbCpuFlags fl : tiers) {
            if ((hw & fl) != fl) continue;
            svt_aom_setup_common_rtcd_internal(fl);
            ASSERT_EQ(svt_mcd_tbil_plane_with_ctx(ctx, 0, &ps, &pg), MCD_SUCCESS);
            expect_near_u(ref, got, "diam=3 12b");
        }
        svt_mcd_tbil_ctx_destroy(&ctx);
    }
}

struct TbilContentionCtx {
    const McdTbilCtx* tbil;
    McdPool*          pool;
    const McdPlane*   src;
    std::vector<std::vector<uint16_t>>* outs;
    uint32_t          w;
    uint32_t          h;
    std::atomic<int>  rc;
};

static void tbil_nested_job_fn(void* arg, uint32_t start, uint32_t end, uint32_t) {
    TbilContentionCtx* c = static_cast<TbilContentionCtx*>(arg);
    for (uint32_t i = start; i < end; ++i) {
        McdPlane pd{c->w, c->h, c->w, true, (*c->outs)[i].data()};
        const int r = svt_mcd_tbil_plane_with_ctx_pool(c->tbil, 0, c->src, &pd, c->pool);
        if (r != MCD_SUCCESS) {
            c->rc.store(r, std::memory_order_relaxed);
        }
    }
}

TEST(McDenoiseTbilateralTest, PoolNestedContention12BitDiam5MatchesScalar) {
    ScopedRtcdRestore restore;
    const uint32_t w = 48u, h = 36u, n_jobs = 12u;
    uint32_t seed = 0x55aa33ccu;
    std::vector<uint16_t> src((size_t)w * h), ref((size_t)w * h);
    for (uint16_t& v : src) {
        v = (uint16_t)(lcg(&seed) & 0xFFFu);
    }
    McdTbilCfg cfg = make_cfg(5, 1.4, 30.0, 1.5, 2, true);
    McdTbilCtx* ctx = nullptr;
    ASSERT_EQ(svt_mcd_tbil_ctx_create(&cfg, 12u, &ctx), MCD_SUCCESS);

    McdPlane ps{w, h, w, true, src.data()};
    McdPlane pr{w, h, w, true, ref.data()};
    svt_aom_setup_common_rtcd_internal(0u);
    ASSERT_EQ(svt_mcd_tbil_plane_with_ctx(ctx, 0, &ps, &pr), MCD_SUCCESS);

    svt_aom_setup_common_rtcd_internal(mcd_test_hw_cpu_flags());
    std::vector<uint16_t> st_ref((size_t)w * h, 0u);
    McdPlane pst{w, h, w, true, st_ref.data()};
    ASSERT_EQ(svt_mcd_tbil_plane_with_ctx(ctx, 0, &ps, &pst), MCD_SUCCESS);
    expect_near_u(ref, st_ref, "12b diam=5 ST vs scalar");

    McdPool* pool = nullptr;
    ASSERT_EQ(svt_mcd_pool_create(4u, &pool), MCD_SUCCESS);
    std::vector<std::vector<uint16_t>> outs(n_jobs, std::vector<uint16_t>((size_t)w * h, 0u));
    TbilContentionCtx c;
    c.tbil = ctx;
    c.pool = pool;
    c.src  = &ps;
    c.outs = &outs;
    c.w    = w;
    c.h    = h;
    c.rc.store(MCD_SUCCESS, std::memory_order_relaxed);
    svt_mcd_pool_parallel_for_nested(pool, n_jobs, 1u, tbil_nested_job_fn, &c);
    EXPECT_EQ(c.rc.load(), MCD_SUCCESS);
    for (uint32_t i = 0; i < n_jobs; ++i) {
        EXPECT_EQ(st_ref, outs[i]) << "same-ISA ST vs MT job=" << i;
        expect_near_u(ref, outs[i], "job=" + std::to_string(i));
    }
    svt_mcd_pool_destroy(&pool, nullptr);
    svt_mcd_tbil_ctx_destroy(&ctx);
}

}  // namespace
