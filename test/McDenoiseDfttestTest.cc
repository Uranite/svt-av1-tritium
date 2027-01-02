/*
 * Copyright (c) 2026, Uranite
 * GPL-3.0-or-later
 */
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "common_dsp_rtcd.h"
#include "gtest/gtest.h"
#include "mc_denoise.h"
#include "mc_denoise_internal.h"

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
     Avx2MatchesScalarWithin1LsbAcrossAllFilterTypesAndSteps) {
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
        expect_near_u(d8_c, d8_s,
                      "8-bit ftype=" + std::to_string(tc.ftype) +
                          " f0beta=" + std::to_string(tc.f0beta) +
                          " sosize=" + std::to_string(tc.sosize));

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
        expect_near_u(d10_c, d10_s,
                      "10-bit ftype=" + std::to_string(tc.ftype) +
                          " f0beta=" + std::to_string(tc.f0beta));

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
        expect_near_u(d_c, d_s,
                      "dim=" + std::to_string(w) + "x" + std::to_string(h));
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

TEST(McDenoiseDfttestTest, AllSimdTiersMatchScalarWithin1Lsb) {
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
        expect_near_u(c8, s8, t.name);
        expect_near_u(c10, s10, t.name);
    }
    svt_mcd_dfttest_ctx_destroy(&ctx);
    svt_aom_setup_common_rtcd_internal(hw_flags);
}

TEST(McDenoiseDfttestTest,
     Step8Avx2MatchesScalarWithin1LsbAcrossDepthsAndNonMod16Sizes) {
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
        expect_near_u(c8, v8,
                      "8-bit dim=" + std::to_string(w) + "x" +
                          std::to_string(h));
        expect_near_u(c10, v10,
                      "10-bit dim=" + std::to_string(w) + "x" +
                          std::to_string(h));
    }

    svt_mcd_dfttest_ctx_destroy(&ctx);
}

TEST(McDenoiseDfttestTest,
     StreamBandMatchesScalarWithin1LsbAcrossTiersParamsAndBands) {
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

    struct Dim {
        uint32_t w, h;
    };
    const Dim dims[] = {
        {1u, 1u}, {2u, 3u}, {17u, 15u}, {32u, 32u}, {48u, 36u}, {53u, 37u}};

    struct Param {
        int32_t sbsize, sosize, ftype, swin;
        float f0beta, sigma;
        bool zmean, use_sloc, fuse_merge;
    };
    const Param params[] = {
        {16, 12, 0, 0, 1.0f, 8.0f, true, false, false},   // step=4 wiener
        {16, 8, 0, 0, 1.0f, 0.0f, true, true, false},     // step=8 sloc
        {16, 0, 0, 7, 1.0f, 8.0f, true, false, false},    // step=16 no overlap
        {16, 8, 0, 4, 0.5f, 8.0f, true, false, true},     // f0beta=0.5 + merge
        {16, 12, 0, 0, 1.5f, 8.0f, false, false, false},  // f0beta=1.5 no zmean
        {16, 8, 1, 0, 1.0f, 10.0f, true, false, false},   // hard thresh
        {16, 8, 2, 7, 1.0f, 0.5f, false, false, false},   // const mult
        {16, 12, 3, 3, 1.0f, 8.0f, true, false, false},   // psd switch
        {16, 8, 4, 2, 1.0f, 8.0f, true, false, false},    // smooth psd
        {12, 6, 0, 4, 1.0f, 8.0f, true, false, false},    // non-16 sbsize=12
        {8, 4, 0, 0, 1.0f, 8.0f, true, false, true},      // non-16 sbsize=8 + merge
    };

    const uint32_t depths[] = {8u, 10u, 12u};
    uint32_t seed = 0x9E3779B9u;

    for (uint32_t bd : depths) {
        const uint32_t pmax = (1u << bd) - 1u;
        const bool hbd = (bd > 8u);
        uint16_t mask_lut[4097];
        for (uint32_t i = 0; i < 4096u; ++i) {
            mask_lut[i] = static_cast<uint16_t>((i <= pmax) ? (i / 3u) : 0u);
        }
        mask_lut[4096] = 0u;  // guard element for 16-bit gather reads

        for (const Dim& d : dims) {
            const uint32_t w = d.w, h = d.h;
            const uint32_t sstride = w + 7u;
            const uint32_t dstride = w + 5u;
            std::vector<uint8_t> s8, r8, b8, t8;
            std::vector<uint16_t> s16, r16, b16, t16;
            if (!hbd) {
                s8.resize(static_cast<size_t>(sstride) * h, 0x33u);
                r8.resize(static_cast<size_t>(dstride) * h, 0xA5u);
                b8.resize(static_cast<size_t>(dstride) * h, 0xA5u);
                t8.resize(static_cast<size_t>(dstride) * h, 0xA5u);
                for (uint32_t y = 0; y < h; ++y)
                    for (uint32_t x = 0; x < w; ++x)
                        s8[static_cast<size_t>(y) * sstride + x] =
                            static_cast<uint8_t>(lcg(&seed) & pmax);
            } else {
                s16.resize(static_cast<size_t>(sstride) * h, 0x155u);
                r16.resize(static_cast<size_t>(dstride) * h, 0x3A5u);
                b16.resize(static_cast<size_t>(dstride) * h, 0x3A5u);
                t16.resize(static_cast<size_t>(dstride) * h, 0x3A5u);
                for (uint32_t y = 0; y < h; ++y)
                    for (uint32_t x = 0; x < w; ++x)
                        s16[static_cast<size_t>(y) * sstride + x] =
                            static_cast<uint16_t>(lcg(&seed) & pmax);
            }

            McdPlane ps{w, h, sstride, hbd,
                        hbd ? static_cast<void*>(s16.data())
                            : static_cast<void*>(s8.data())};
            McdPlane pr{w, h, dstride, hbd,
                        hbd ? static_cast<void*>(r16.data())
                            : static_cast<void*>(r8.data())};
            McdPlane pb{w, h, dstride, hbd,
                        hbd ? static_cast<void*>(b16.data())
                            : static_cast<void*>(b8.data())};
            McdPlane pt{w, h, dstride, hbd,
                        hbd ? static_cast<void*>(t16.data())
                            : static_cast<void*>(t8.data())};

            for (const Param& p : params) {
                McdDftCfg cfg = default_dft_cfg();
                cfg.sbsize = p.sbsize;
                cfg.sosize = p.sosize;
                cfg.ftype = p.ftype;
                cfg.swin = p.swin;
                cfg.f0beta = p.f0beta;
                cfg.sigma = p.sigma;
                cfg.zmean = p.zmean;
                if (p.use_sloc) {
                    cfg.sloc_count = 3;
                    cfg.sloc_freq[0] = 0.0f;
                    cfg.sloc_val[0] = 4.0f;
                    cfg.sloc_freq[1] = 0.2f;
                    cfg.sloc_val[1] = 9.0f;
                    cfg.sloc_freq[2] = 1.0f;
                    cfg.sloc_val[2] = 15.0f;
                }
                const uint16_t* lut = p.fuse_merge ? mask_lut : nullptr;

                McdDftCtx* ctx = nullptr;
                ASSERT_EQ(svt_mcd_dfttest_ctx_create_cfg(&cfg, &ctx),
                          MCD_SUCCESS);

                // Scalar full-frame reference
                if (!hbd) {
                    std::fill(r8.begin(), r8.end(), 0xA5u);
                    std::fill(b8.begin(), b8.end(), 0xA5u);
                } else {
                    std::fill(r16.begin(), r16.end(), 0x3A5u);
                    std::fill(b16.begin(), b16.end(), 0x3A5u);
                }
                svt_aom_setup_common_rtcd_internal(0);
                ASSERT_EQ(svt_mcd_simd_dfttest_stream_band_c(
                              ctx, &ps, &pr, bd, 0u, h, lut, nullptr),
                          MCD_SUCCESS);

                // Scalar split-band parity against full-frame
                if (h >= 3u) {
                    const uint32_t y1 = h / 3u;
                    const uint32_t y2 = (2u * h) / 3u;
                    ASSERT_EQ(svt_mcd_simd_dfttest_stream_band_c(
                                  ctx, &ps, &pb, bd, 0u, y1, lut, nullptr),
                              MCD_SUCCESS);
                    ASSERT_EQ(svt_mcd_simd_dfttest_stream_band_c(
                                  ctx, &ps, &pb, bd, y1, y2, lut, nullptr),
                              MCD_SUCCESS);
                    ASSERT_EQ(svt_mcd_simd_dfttest_stream_band_c(
                                  ctx, &ps, &pb, bd, y2, h, lut, nullptr),
                              MCD_SUCCESS);
                    if (!hbd) {
                        EXPECT_EQ(r8, b8) << "scalar split bd=" << bd
                                          << " " << w << "x" << h
                                          << " sb=" << p.sbsize
                                          << " so=" << p.sosize;
                    } else {
                        EXPECT_EQ(r16, b16) << "scalar split bd=" << bd
                                            << " " << w << "x" << h
                                            << " sb=" << p.sbsize
                                            << " so=" << p.sosize;
                    }
                }

                // SIMD tier full + split-band parity against scalar
                for (const Tier& t : tiers) {
                    if ((hw_flags & t.flags) != t.flags) {
                        continue;
                    }
                    SCOPED_TRACE(t.name);
                    if (!hbd) {
                        std::fill(t8.begin(), t8.end(), 0xA5u);
                    } else {
                        std::fill(t16.begin(), t16.end(), 0x3A5u);
                    }
                    svt_aom_setup_common_rtcd_internal(t.flags);
                    ASSERT_EQ(svt_mcd_simd_dfttest_stream_band(
                                  ctx, &ps, &pt, bd, 0u, h, lut, nullptr),
                              MCD_SUCCESS);
                    if (!hbd) {
                        expect_near_u(r8, t8,
                                      "bd=" + std::to_string(bd) + " " +
                                          std::to_string(w) + "x" +
                                          std::to_string(h) +
                                          " sb=" + std::to_string(p.sbsize) +
                                          " so=" + std::to_string(p.sosize) +
                                          " ft=" + std::to_string(p.ftype) +
                                          " merge=" +
                                          std::to_string(p.fuse_merge));
                    } else {
                        expect_near_u(r16, t16,
                                      "bd=" + std::to_string(bd) + " " +
                                          std::to_string(w) + "x" +
                                          std::to_string(h) +
                                          " sb=" + std::to_string(p.sbsize) +
                                          " so=" + std::to_string(p.sosize) +
                                          " ft=" + std::to_string(p.ftype) +
                                          " merge=" +
                                          std::to_string(p.fuse_merge));
                    }
                    if (h >= 3u) {
                        const uint32_t y1 = h / 2u;
                        if (!hbd) {
                            std::fill(t8.begin(), t8.end(), 0xA5u);
                        } else {
                            std::fill(t16.begin(), t16.end(), 0x3A5u);
                        }
                        ASSERT_EQ(svt_mcd_simd_dfttest_stream_band(
                                      ctx, &ps, &pt, bd, 0u, y1, lut, nullptr),
                                  MCD_SUCCESS);
                        ASSERT_EQ(svt_mcd_simd_dfttest_stream_band(
                                      ctx, &ps, &pt, bd, y1, h, lut, nullptr),
                                  MCD_SUCCESS);
                        if (!hbd) {
                            expect_near_u(r8, t8,
                                          "split bd=" + std::to_string(bd) +
                                              " " + std::to_string(w) + "x" +
                                              std::to_string(h) + " sb=" +
                                              std::to_string(p.sbsize) + " so=" +
                                              std::to_string(p.sosize));
                        } else {
                            expect_near_u(r16, t16,
                                          "split bd=" + std::to_string(bd) +
                                              " " + std::to_string(w) + "x" +
                                              std::to_string(h) + " sb=" +
                                              std::to_string(p.sbsize) + " so=" +
                                              std::to_string(p.sosize));
                        }
                    }
                }

                svt_mcd_dfttest_ctx_destroy(&ctx);
            }
        }
    }
}

TEST(McDenoiseDfttestTest, RejectsInPlaceDstEqSrcAndAutoAllocatesDst) {
    ScopedRtcdRestore restore;
    McdDftCfg cfg = default_dft_cfg();
    McdDftCtx* ctx = nullptr;
    ASSERT_EQ(svt_mcd_dfttest_ctx_create_cfg(&cfg, &ctx), MCD_SUCCESS);

    const uint32_t w = 32u, h = 24u;
    std::vector<uint8_t> buf((size_t)w * h, 100u);
    McdPlane same{w, h, w, false, buf.data()};
    McdPlane auto_dst{0u, 0u, 0u, false, nullptr};

    const EbCpuFlags hw = mcd_test_hw_cpu_flags();
    const EbCpuFlags tiers[] = {
        0u,
#if defined(ARCH_X86_64)
        EB_CPU_FLAGS_SSE2,
        EB_CPU_FLAGS_SSE4_1,
        EB_CPU_FLAGS_AVX2,
#endif
    };
    for (EbCpuFlags fl : tiers) {
        if ((hw & fl) != fl) continue;
        svt_aom_setup_common_rtcd_internal(fl);
        EXPECT_EQ(svt_mcd_simd_dfttest_plane_with_ctx(ctx, &same, &same, 8u),
                  MCD_ERR_PARAM);
        EXPECT_EQ(svt_mcd_simd_dfttest_stream_band(
                      ctx, &same, &same, 8u, 0u, h, nullptr, nullptr),
                  MCD_ERR_PARAM);
        EXPECT_EQ(svt_mcd_simd_dfttest_plane_with_ctx(ctx, &same, &auto_dst, 8u),
                  MCD_SUCCESS);
        EXPECT_NE(auto_dst.data, nullptr);
        std::free(auto_dst.data);
        auto_dst.data = nullptr;
    }
    EXPECT_EQ(svt_mcd_dfttest_plane_with_ctx_pool_merge(
                  ctx, &same, &same, 8u, nullptr, nullptr, true, false),
              MCD_ERR_PARAM);
    svt_mcd_dfttest_ctx_destroy(&ctx);
}

TEST(McDenoiseDfttestTest, StoreAndMergeBandClampNanInfExactLutAndTiers) {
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

    const uint32_t w = 37u, h = 4u;
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    const float ninf = -std::numeric_limits<float>::infinity();

    std::vector<float> acc((size_t)w * h);
    for (size_t i = 0; i < acc.size(); ++i) {
        if (i % 7u == 0u) acc[i] = qnan;
        else if (i % 7u == 1u) acc[i] = pinf;
        else if (i % 7u == 2u) acc[i] = ninf;
        else if (i % 7u == 3u) acc[i] = -50.0f;
        else if (i % 7u == 4u) acc[i] = 10000.0f;
        else acc[i] = (float)(i * 3u % 260u);
    }

    // Exact 4096-element LUT to catch any 2-byte OOB gather past mask_lut[pmax]
    std::vector<uint16_t> lut(4096u);
    for (uint32_t i = 0; i < 4096u; ++i) {
        lut[i] = (uint16_t)((i * 37u) & 0x3FFu);
    }

    // 8-bit and 12-bit (pmax=4095 right at end of exact 4096-element LUT)
    for (uint32_t bd : {8u, 12u}) {
        const bool hbd = bd > 8u;
        const uint32_t pmax = (1u << bd) - 1u;
        const float oscale = (float)(1u << (bd - 8u));
        std::vector<uint16_t> s16((size_t)w * h), r16((size_t)w * h),
            t16((size_t)w * h);
        std::vector<uint8_t> s8((size_t)w * h), r8((size_t)w * h),
            t8((size_t)w * h);
        for (size_t i = 0; i < (size_t)w * h; ++i) {
            const uint32_t v = (i % 3u == 0u) ? pmax : (uint32_t)(i * 19u % (pmax + 1u));
            if (hbd) s16[i] = (uint16_t)v;
            else s8[i] = (uint8_t)v;
        }
        McdPlane ps{w, h, w, hbd, hbd ? (void*)s16.data() : (void*)s8.data()};
        McdPlane pr{w, h, w, hbd, hbd ? (void*)r16.data() : (void*)r8.data()};
        McdPlane pt{w, h, w, hbd, hbd ? (void*)t16.data() : (void*)t8.data()};

        svt_aom_setup_common_rtcd_internal(0u);
        svt_mcd_simd_dft_store_band(&pr, acc.data(), w, 0u, h, oscale, pmax);
        for (EbCpuFlags fl : tiers) {
            if ((hw & fl) != fl) continue;
            svt_aom_setup_common_rtcd_internal(fl);
            svt_mcd_simd_dft_store_band(&pt, acc.data(), w, 0u, h, oscale, pmax);
            if (hbd) EXPECT_EQ(r16, t16) << "store bd=" << bd;
            else EXPECT_EQ(r8, t8) << "store bd=" << bd;
        }

        svt_aom_setup_common_rtcd_internal(0u);
        svt_mcd_simd_dft_store_merge_band(
            &pr, &ps, acc.data(), lut.data(), w, 0u, h, oscale, pmax, bd);
        for (EbCpuFlags fl : tiers) {
            if ((hw & fl) != fl) continue;
            svt_aom_setup_common_rtcd_internal(fl);
            svt_mcd_simd_dft_store_merge_band(
                &pt, &ps, acc.data(), lut.data(), w, 0u, h, oscale, pmax, bd);
            if (hbd) EXPECT_EQ(r16, t16) << "merge bd=" << bd;
            else EXPECT_EQ(r8, t8) << "merge bd=" << bd;
        }
    }
}

TEST(McDenoiseDfttestTest, Non16SbsizeMatchesScalarAndRejectsShortStrideMerge) {
    ScopedRtcdRestore restore;
    const uint32_t w = 33u, h = 21u;
    std::vector<uint8_t> src((size_t)w * h), ref((size_t)w * h),
        got((size_t)w * h);
    uint32_t seed = 0x51a7u;
    for (uint8_t& v : src) v = (uint8_t)(lcg(&seed) & 0xFFu);

    McdDftCfg cfg = default_dft_cfg();
    cfg.sbsize = 8;
    cfg.sosize = 6;
    McdDftCtx* ctx = nullptr;
    ASSERT_EQ(svt_mcd_dfttest_ctx_create_cfg(&cfg, &ctx), MCD_SUCCESS);

    McdPlane ps{w, h, w, false, src.data()};
    McdPlane pr{w, h, w, false, ref.data()};
    McdPlane pg{w, h, w, false, got.data()};
    ASSERT_EQ(svt_mcd_simd_dfttest_plane_with_ctx_c(ctx, &ps, &pr, 8u),
              MCD_SUCCESS);
    ASSERT_EQ(svt_mcd_simd_dfttest_plane_with_ctx(ctx, &ps, &pg, 8u),
              MCD_SUCCESS);
    expect_near_u(ref, got, "Non16Sbsize");
    svt_mcd_dfttest_ctx_destroy(&ctx);

    McdPlane bad{w, h, w - 1u, false, src.data()};
    EXPECT_EQ(svt_mcd_simd_mask_merge_c(&bad, &ps, &pg, 1u, 0u, 0u, 8u, false, 0u),
              MCD_ERR_PARAM);
}

TEST(McDenoiseDfttestTest, MaskMerge444MatchesScalarAcrossTiers) {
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
    const uint32_t w = 37u, h = 19u;
    uint32_t seed = 0x13572468u;
    for (uint32_t bd : {8u, 10u}) {
        const bool hbd = bd > 8u;
        const uint32_t peak = (1u << bd) - 1u;
        const uint32_t x_ss = 0u, y_ss = 0u;  // 4:4:4
        const size_t esz = hbd ? 2u : 1u;
        std::vector<uint8_t> s[3], f[3], ref[3], got[3];
        McdPlane ps[3], pf[3], pr[3], pg[3];
        for (int p = 0; p < 3; ++p) {
            s[p].resize((size_t)w * h * esz);
            f[p].resize((size_t)w * h * esz);
            ref[p].resize((size_t)w * h * esz);
            got[p].resize((size_t)w * h * esz);
            for (uint32_t i = 0; i < w * h; ++i) {
                const uint32_t vs = lcg(&seed) % (peak + 1u);
                const uint32_t vf = lcg(&seed) % (peak + 1u);
                if (hbd) {
                    reinterpret_cast<uint16_t*>(s[p].data())[i] = (uint16_t)vs;
                    reinterpret_cast<uint16_t*>(f[p].data())[i] = (uint16_t)vf;
                } else {
                    s[p][i] = (uint8_t)vs;
                    f[p][i] = (uint8_t)vf;
                }
            }
            ps[p] = {w, h, w, hbd, s[p].data()};
            pf[p] = {w, h, w, hbd, f[p].data()};
            pr[p] = {w, h, w, hbd, ref[p].data()};
            pg[p] = {w, h, w, hbd, got[p].data()};
        }
        ASSERT_EQ(svt_mcd_simd_mask_merge_c(ps, pf, pr, 3u, x_ss, y_ss, bd, false, 0u),
                  MCD_SUCCESS);
        for (EbCpuFlags fl : tiers) {
            if ((hw & fl) != fl) continue;
            svt_aom_setup_common_rtcd_internal(fl);
            ASSERT_EQ(svt_mcd_simd_mask_merge(ps, pf, pg, 3u, x_ss, y_ss, bd, false, 0u),
                      MCD_SUCCESS);
            for (int p = 0; p < 3; ++p) {
                EXPECT_EQ(ref[p], got[p]) << "bd=" << bd << " p=" << p;
            }
        }
    }
}

}  // namespace
