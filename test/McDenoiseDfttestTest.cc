/*
 * Copyright (c) 2026, Uranite
 * GPL-3.0-or-later
 */
#include <cstdint>
#include <cstring>
#include <vector>

#include "common_dsp_rtcd.h"
#include "gtest/gtest.h"
#include "mc_denoise.h"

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

static McdDftCfg default_dft_cfg() {
    McdDftCfg c;
    memset(&c, 0, sizeof(c));
    c.ftype = 0;
    c.sigma = 8.0f;
    c.sigma2 = 2.0f;
    c.pmin = 10.0f;
    c.pmax = 500.0f;
    c.sbsize = 16;
    c.sosize = 12;
    c.swin = 0;
    c.sbeta = 2.5f;
    c.zmean = true;
    c.f0beta = 1.0f;
    c.plane_mask = 0x7;
    c.mask = false;
    return c;
}

TEST(McDenoiseDfttestTest,
     Avx2MatchesScalarBitExactAcrossAllFilterTypesAndSteps) {
    const uint32_t w = 37, h = 23;
    uint32_t seed = 0x55AA1234u;

    std::vector<uint8_t> src8(w * h);
    std::vector<uint16_t> src10(w * h);
    for (size_t i = 0; i < w * h; ++i) {
        src8[i] = (uint8_t)(lcg(&seed) & 0xFFu);
        src10[i] = (uint16_t)(lcg(&seed) & 0x3FFu);
    }

    struct Case {
        int32_t ftype;
        float f0beta;
        int32_t sosize;
        int32_t swin;
        bool zmean;
    };
    const Case cases[] = {
        {0, 1.0f, 12, 0, true},
        {0, 0.5f, 12, 4, true},
        {0, 1.5f, 8, 2, false},
        {1, 1.0f, 12, 1, true},
        {2, 1.0f, 8, 7, false},
        {3, 1.0f, 12, 3, true},
        {4, 1.0f, 8, 10, true},
    };

    for (const Case& tc : cases) {
        McdDftCfg cfg = default_dft_cfg();
        cfg.ftype = tc.ftype;
        cfg.f0beta = tc.f0beta;
        cfg.sosize = tc.sosize;
        cfg.swin = tc.swin;
        cfg.zmean = tc.zmean;
        if (tc.ftype == 2) {
            cfg.sigma = 0.5f;
        }
        McdDftCtx* ctx = nullptr;
        ASSERT_EQ(svt_mcd_dfttest_ctx_create_cfg(&cfg, &ctx), MCD_SUCCESS);

        std::vector<uint8_t> d8_c(w * h, 0), d8_s(w * h, 0);
        McdPlane p8s{w, h, w, false, src8.data()};
        McdPlane p8c{w, h, w, false, d8_c.data()};
        McdPlane p8v{w, h, w, false, d8_s.data()};
        svt_aom_setup_common_rtcd_internal(0);
        ASSERT_EQ(svt_mcd_dfttest_plane_with_ctx(ctx, &p8s, &p8c, 8),
                  MCD_SUCCESS);
        svt_aom_setup_common_rtcd_internal(mcd_test_hw_cpu_flags());
        ASSERT_EQ(svt_mcd_dfttest_plane_with_ctx(ctx, &p8s, &p8v, 8),
                  MCD_SUCCESS);
        EXPECT_EQ(d8_c, d8_s)
            << "8-bit ftype=" << tc.ftype << " f0beta=" << tc.f0beta
            << " sosize=" << tc.sosize;

        std::vector<uint16_t> d10_c(w * h, 0), d10_s(w * h, 0);
        McdPlane p10s{w, h, w, true, src10.data()};
        McdPlane p10c{w, h, w, true, d10_c.data()};
        McdPlane p10v{w, h, w, true, d10_s.data()};
        svt_aom_setup_common_rtcd_internal(0);
        ASSERT_EQ(svt_mcd_dfttest_plane_with_ctx(ctx, &p10s, &p10c, 10),
                  MCD_SUCCESS);
        svt_aom_setup_common_rtcd_internal(mcd_test_hw_cpu_flags());
        ASSERT_EQ(svt_mcd_dfttest_plane_with_ctx(ctx, &p10s, &p10v, 10),
                  MCD_SUCCESS);
        EXPECT_EQ(d10_c, d10_s)
            << "10-bit ftype=" << tc.ftype << " f0beta=" << tc.f0beta;

        svt_mcd_dfttest_ctx_destroy(&ctx);
    }
}

TEST(McDenoiseDfttestTest, UnityGainWhenSigmaZeroAcrossBlockSizesAndWindows) {
    const uint32_t w = 24, h = 20;
    uint32_t seed = 0x11223344u;
    std::vector<uint8_t> src(w * h);
    for (size_t i = 0; i < src.size(); ++i) {
        src[i] = (uint8_t)(lcg(&seed) & 0xFFu);
    }
    const int32_t sbsizes[] = {8, 12, 16, 32};
    for (int32_t sb : sbsizes) {
        McdDftCfg cfg = default_dft_cfg();
        cfg.sigma = 0.0f;
        cfg.sbsize = sb;
        cfg.sosize = sb / 2;
        cfg.swin = (sb == 12) ? 4 : 0;
        McdDftCtx* ctx = nullptr;
        ASSERT_EQ(svt_mcd_dfttest_ctx_create_cfg(&cfg, &ctx), MCD_SUCCESS);
        std::vector<uint8_t> dst(w * h, 0);
        McdPlane ps{w, h, w, false, src.data()};
        McdPlane pd{w, h, w, false, dst.data()};
        svt_aom_setup_common_rtcd_internal(mcd_test_hw_cpu_flags());
        ASSERT_EQ(svt_mcd_dfttest_plane_with_ctx(ctx, &ps, &pd, 8),
                  MCD_SUCCESS);
        EXPECT_EQ(src, dst) << "sbsize=" << sb;
        svt_mcd_dfttest_ctx_destroy(&ctx);
    }
}

TEST(McDenoiseDfttestTest, ConstantSlocationMatchesScalarSigmaBitExact) {
    const uint32_t w = 32, h = 24;
    uint32_t seed = 0xCAFEBABEu;
    std::vector<uint8_t> src(w * h);
    for (size_t i = 0; i < src.size(); ++i) {
        src[i] = (uint8_t)(lcg(&seed) & 0xFFu);
    }

    McdDftCfg cfg_scalar = default_dft_cfg();
    cfg_scalar.sigma = 8.0f;
    cfg_scalar.sloc_count = 0;

    McdDftCfg cfg_sloc = default_dft_cfg();
    cfg_sloc.sigma = 0.0f;
    cfg_sloc.sloc_count = 2;
    cfg_sloc.sloc_freq[0] = 0.0f;
    cfg_sloc.sloc_val[0] = 8.0f;
    cfg_sloc.sloc_freq[1] = 1.0f;
    cfg_sloc.sloc_val[1] = 8.0f;

    McdDftCtx* ctx_scalar = nullptr;
    McdDftCtx* ctx_sloc = nullptr;
    ASSERT_EQ(svt_mcd_dfttest_ctx_create_cfg(&cfg_scalar, &ctx_scalar),
              MCD_SUCCESS);
    ASSERT_EQ(svt_mcd_dfttest_ctx_create_cfg(&cfg_sloc, &ctx_sloc),
              MCD_SUCCESS);

    std::vector<uint8_t> dst_scalar(w * h, 0), dst_sloc(w * h, 0);
    McdPlane ps{w, h, w, false, src.data()};
    McdPlane p_scalar{w, h, w, false, dst_scalar.data()};
    McdPlane p_sloc{w, h, w, false, dst_sloc.data()};
    svt_aom_setup_common_rtcd_internal(mcd_test_hw_cpu_flags());
    ASSERT_EQ(svt_mcd_dfttest_plane_with_ctx(ctx_scalar, &ps, &p_scalar, 8),
              MCD_SUCCESS);
    ASSERT_EQ(svt_mcd_dfttest_plane_with_ctx(ctx_sloc, &ps, &p_sloc, 8),
              MCD_SUCCESS);
    EXPECT_EQ(dst_scalar, dst_sloc);

    svt_mcd_dfttest_ctx_destroy(&ctx_scalar);
    svt_mcd_dfttest_ctx_destroy(&ctx_sloc);
}

TEST(McDenoiseDfttestTest,
     CenteredTilePhaseAndWholeSampleReflectionAcrossNonMod16Sizes) {
    // 48x36 mirrors 1080p chroma parity where (pad - size)/2 % 4 == 2; check
    // SIMD == scalar bit-exact
    const uint32_t dims[][2] = {{1, 1}, {2, 3}, {48, 36}, {60, 44}, {35, 29}};
    uint32_t seed = 0x2468ACE0u;

    McdDftCfg cfg = default_dft_cfg();
    cfg.sloc_count = 3;
    cfg.sloc_freq[0] = 0.0f;
    cfg.sloc_val[0] = 4.0f;
    cfg.sloc_freq[1] = 0.2f;
    cfg.sloc_val[1] = 9.0f;
    cfg.sloc_freq[2] = 1.0f;
    cfg.sloc_val[2] = 15.0f;
    McdDftCtx* ctx = nullptr;
    ASSERT_EQ(svt_mcd_dfttest_ctx_create_cfg(&cfg, &ctx), MCD_SUCCESS);

    for (const auto& d : dims) {
        const uint32_t w = d[0], h = d[1];
        std::vector<uint8_t> src(w * h), d_c(w * h), d_s(w * h);
        for (size_t i = 0; i < src.size(); ++i) {
            src[i] = (uint8_t)(lcg(&seed) & 0xFFu);
        }
        McdPlane ps{w, h, w, false, src.data()};
        McdPlane pc{w, h, w, false, d_c.data()};
        McdPlane pv{w, h, w, false, d_s.data()};
        svt_aom_setup_common_rtcd_internal(0);
        ASSERT_EQ(svt_mcd_dfttest_plane_with_ctx(ctx, &ps, &pc, 8),
                  MCD_SUCCESS);
        svt_aom_setup_common_rtcd_internal(mcd_test_hw_cpu_flags());
        ASSERT_EQ(svt_mcd_dfttest_plane_with_ctx(ctx, &ps, &pv, 8),
                  MCD_SUCCESS);
        EXPECT_EQ(d_c, d_s) << "dim=" << w << "x" << h;
    }

    svt_mcd_dfttest_ctx_destroy(&ctx);
}

TEST(McDenoiseDfttestTest,
     RejectsNonDivisorHighOverlapAndValidatesFullRangePrefilter) {
    McdDftCfg bad_cfg = default_dft_cfg();
    McdDftCtx* bad_ctx = nullptr;
    bad_cfg.sbsize = 16;
    bad_cfg.sosize = 10;  // > 8 and 16 % 6 != 0
    EXPECT_EQ(svt_mcd_dfttest_ctx_create_cfg(&bad_cfg, &bad_ctx),
              MCD_ERR_PARAM);
    EXPECT_EQ(bad_ctx, nullptr);

    // 8-bit limited range: 16->0, 235->255, dark luma boosted above linear,
    // chroma 16/128/240 -> 0/128/255
    {
        const uint32_t w = 6, h = 2;
        std::vector<uint8_t> y{
            16, 32, 125, 235, 0, 255, 16, 32, 125, 235, 0, 255};
        std::vector<uint8_t> u{16, 128, 240, 16, 128, 240};
        std::vector<uint8_t> v{240, 128, 16, 240, 128, 16};
        std::vector<uint8_t> oy(y.size()), ou(u.size()), ov(v.size());
        McdPlane sp[3] = {{w, h, w, false, y.data()},
                          {3, h, 3, false, u.data()},
                          {3, h, 3, false, v.data()}};
        McdPlane dp[3] = {{w, h, w, false, oy.data()},
                          {3, h, 3, false, ou.data()},
                          {3, h, 3, false, ov.data()}};

        ASSERT_EQ(
            svt_mcd_prefilter_full_range(sp, dp, 3, 8, false, 2.0, 0.0625),
            MCD_SUCCESS);
        EXPECT_EQ(oy[0], 0u);
        EXPECT_GT(oy[1],
                  19u);  // linear full range of 32 is ~19; curve boosts shadows
        EXPECT_EQ(oy[3], 255u);
        EXPECT_EQ(oy[4], 0u);
        EXPECT_EQ(oy[5], 255u);
        EXPECT_EQ(ou[0], 0u);
        EXPECT_EQ(ou[1], 128u);
        EXPECT_EQ(ou[2], 255u);

        // Full-range input leaves chroma untouched and still applies shadow
        // curve to luma
        std::vector<uint8_t> u_orig = u;
        ASSERT_EQ(svt_mcd_prefilter_full_range(sp, dp, 3, 8, true, 2.0, 0.0625),
                  MCD_SUCCESS);
        EXPECT_EQ(ou, u_orig);
        EXPECT_GT(oy[1], 32u);
    }

    // 10-bit limited range + in-place aliasing
    {
        const uint32_t w = 4, h = 1;
        std::vector<uint16_t> y{64, 128, 502, 940};
        std::vector<uint16_t> u{64, 512};
        std::vector<uint16_t> v{960, 512};
        McdPlane pl[3] = {{w, h, w, true, y.data()},
                          {2, h, 2, true, u.data()},
                          {2, h, 2, true, v.data()}};
        ASSERT_EQ(
            svt_mcd_prefilter_full_range(pl, pl, 3, 10, false, 2.0, 0.0625),
            MCD_SUCCESS);
        EXPECT_EQ(y[0], 0u);
        EXPECT_GT(y[1], 75u);
        EXPECT_EQ(y[3], 1023u);
        EXPECT_EQ(u[0], 0u);
        EXPECT_EQ(u[1], 512u);
        EXPECT_EQ(v[0], 1023u);
    }
}

TEST(McDenoiseDfttestTest, AllSimdTiersMatchScalarBitExact) {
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
    const uint32_t w = 29u, h = 21u;
    uint32_t seed = 0x778899AAu;
    std::vector<uint8_t> src8(w * h), c8(w * h), s8(w * h);
    std::vector<uint16_t> src10(w * h), c10(w * h), s10(w * h);
    for (size_t i = 0; i < w * h; ++i) {
        src8[i] = (uint8_t)(lcg(&seed) & 0xFFu);
        src10[i] = (uint16_t)(lcg(&seed) & 0x3FFu);
    }
    McdDftCfg cfg = default_dft_cfg();
    McdDftCtx* ctx = nullptr;
    ASSERT_EQ(svt_mcd_dfttest_ctx_create_cfg(&cfg, &ctx), MCD_SUCCESS);

    McdPlane p8s{w, h, w, false, src8.data()}, p8c{w, h, w, false, c8.data()},
        p8v{w, h, w, false, s8.data()};
    McdPlane p10s{w, h, w, true, src10.data()}, p10c{w, h, w, true, c10.data()},
        p10v{w, h, w, true, s10.data()};
    svt_aom_setup_common_rtcd_internal(0);
    ASSERT_EQ(svt_mcd_dfttest_plane_with_ctx(ctx, &p8s, &p8c, 8), MCD_SUCCESS);
    ASSERT_EQ(svt_mcd_dfttest_plane_with_ctx(ctx, &p10s, &p10c, 10),
              MCD_SUCCESS);

    for (const Tier& t : tiers) {
        if ((hw_flags & t.flags) != t.flags) {
            continue;
        }
        SCOPED_TRACE(t.name);
        svt_aom_setup_common_rtcd_internal(t.flags);
        ASSERT_EQ(svt_mcd_dfttest_plane_with_ctx(ctx, &p8s, &p8v, 8),
                  MCD_SUCCESS);
        ASSERT_EQ(svt_mcd_dfttest_plane_with_ctx(ctx, &p10s, &p10v, 10),
                  MCD_SUCCESS);
        EXPECT_EQ(c8, s8);
        EXPECT_EQ(c10, s10);
    }
    svt_mcd_dfttest_ctx_destroy(&ctx);
    svt_aom_setup_common_rtcd_internal(hw_flags);
}

TEST(McDenoiseDfttestTest,
     Step8Avx2MatchesScalarBitExactAcrossDepthsAndNonMod16Sizes) {
    ScopedRtcdRestore rtcd_restore;
    const EbCpuFlags hw_flags = mcd_test_hw_cpu_flags();
    const uint32_t dims[][2] = {{29u, 21u}, {48u, 36u}, {145u, 73u}};
    uint32_t seed = 0x31415926u;

    McdDftCfg cfg = default_dft_cfg();
    cfg.sbsize = 16;
    cfg.sosize = 8;
    cfg.sloc_count = 3;
    cfg.sloc_freq[0] = 0.0f;
    cfg.sloc_val[0] = 4.0f;
    cfg.sloc_freq[1] = 0.2f;
    cfg.sloc_val[1] = 9.0f;
    cfg.sloc_freq[2] = 1.0f;
    cfg.sloc_val[2] = 15.0f;
    McdDftCtx* ctx = nullptr;
    ASSERT_EQ(svt_mcd_dfttest_ctx_create_cfg(&cfg, &ctx), MCD_SUCCESS);

    for (const auto& d : dims) {
        const uint32_t w = d[0], h = d[1];
        std::vector<uint8_t> s8(w * h), c8(w * h), v8(w * h);
        std::vector<uint16_t> s10(w * h), c10(w * h), v10(w * h);
        for (size_t i = 0; i < w * h; ++i) {
            s8[i] = static_cast<uint8_t>(lcg(&seed) & 0xFFu);
            s10[i] = static_cast<uint16_t>(lcg(&seed) & 0x3FFu);
        }
        McdPlane p8s{w, h, w, false, s8.data()}, p8c{w, h, w, false, c8.data()},
            p8v{w, h, w, false, v8.data()};
        McdPlane p10s{w, h, w, true, s10.data()},
            p10c{w, h, w, true, c10.data()}, p10v{w, h, w, true, v10.data()};

        svt_aom_setup_common_rtcd_internal(0);
        ASSERT_EQ(svt_mcd_dfttest_plane_with_ctx(ctx, &p8s, &p8c, 8),
                  MCD_SUCCESS);
        ASSERT_EQ(svt_mcd_dfttest_plane_with_ctx(ctx, &p10s, &p10c, 10),
                  MCD_SUCCESS);

        svt_aom_setup_common_rtcd_internal(hw_flags);
        ASSERT_EQ(svt_mcd_dfttest_plane_with_ctx(ctx, &p8s, &p8v, 8),
                  MCD_SUCCESS);
        ASSERT_EQ(svt_mcd_dfttest_plane_with_ctx(ctx, &p10s, &p10v, 10),
                  MCD_SUCCESS);
        EXPECT_EQ(c8, v8) << "8-bit dim=" << w << "x" << h;
        EXPECT_EQ(c10, v10) << "10-bit dim=" << w << "x" << h;
    }

    svt_mcd_dfttest_ctx_destroy(&ctx);
}

}  // namespace
