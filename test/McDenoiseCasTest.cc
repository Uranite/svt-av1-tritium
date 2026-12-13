/*
 * MIT License
 *
 * Copyright (c) 2026, Uranite
 */
#include <cmath>
#include <cstdint>
#include <vector>

#include "common_dsp_rtcd.h"
#include "gtest/gtest.h"
#include "mc_denoise_cas.h"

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

TEST(McDenoiseCasTest, Avx2MatchesScalarBitExactAcrossDepthsAndWidths) {
    const uint32_t widths[] = {3, 7, 15, 16, 17, 33, 64, 71};
    const uint32_t bitdepths[] = {8, 10, 12};
    const float sharps[] = {0.0f, 0.2f, 0.5f, 1.0f};
    uint32_t seed = 0xCAFEBABEu;

    for (uint32_t bd : bitdepths) {
        const uint32_t peak = (1u << bd) - 1u;
        const bool highbd = bd > 8;
        for (uint32_t w : widths) {
            const uint32_t h = 11;
            if (!highbd) {
                std::vector<uint8_t> src(w * h);
                for (size_t i = 0; i < src.size(); ++i) {
                    src[i] = (i % 19 == 0) ? 0u : (uint8_t)(lcg(&seed) & 0xFFu);
                }
                std::vector<uint8_t> dst_c(w * h, 0), dst_simd(w * h, 0);
                McdPlane ps{w, h, w, false, src.data()};
                McdPlane pdc{w, h, w, false, dst_c.data()};
                McdPlane pds{w, h, w, false, dst_simd.data()};
                for (float sh : sharps) {
                    svt_aom_setup_common_rtcd_internal(0);
                    ASSERT_EQ(svt_mcd_cas_plane(&ps, &pdc, sh, bd),
                              MCD_SUCCESS);
                    svt_aom_setup_common_rtcd_internal(mcd_test_hw_cpu_flags());
                    ASSERT_EQ(svt_mcd_cas_plane(&ps, &pds, sh, bd),
                              MCD_SUCCESS);
                    EXPECT_EQ(dst_c, dst_simd)
                        << "bd=" << bd << " w=" << w << " sh=" << sh;
                }
            } else {
                std::vector<uint16_t> src(w * h);
                for (size_t i = 0; i < src.size(); ++i) {
                    src[i] = (i % 19 == 0)
                                 ? 0u
                                 : (uint16_t)(lcg(&seed) % (peak + 1u));
                }
                std::vector<uint16_t> dst_c(w * h, 0), dst_simd(w * h, 0);
                McdPlane ps{w, h, w, true, src.data()};
                McdPlane pdc{w, h, w, true, dst_c.data()};
                McdPlane pds{w, h, w, true, dst_simd.data()};
                for (float sh : sharps) {
                    svt_aom_setup_common_rtcd_internal(0);
                    ASSERT_EQ(svt_mcd_cas_plane(&ps, &pdc, sh, bd),
                              MCD_SUCCESS);
                    svt_aom_setup_common_rtcd_internal(mcd_test_hw_cpu_flags());
                    ASSERT_EQ(svt_mcd_cas_plane(&ps, &pds, sh, bd),
                              MCD_SUCCESS);
                    EXPECT_EQ(dst_c, dst_simd)
                        << "bd=" << bd << " w=" << w << " sh=" << sh;
                }
            }
        }
    }
}

TEST(McDenoiseCasTest, ConstantPlaneIsUnchangedAndZeroStaysZero) {
    const uint32_t w = 24, h = 16;
    for (uint8_t val : {uint8_t(0), uint8_t(128), uint8_t(255)}) {
        std::vector<uint8_t> src(w * h, val), dst(w * h, 42);
        McdPlane ps{w, h, w, false, src.data()};
        McdPlane pd{w, h, w, false, dst.data()};
        svt_aom_setup_common_rtcd_internal(mcd_test_hw_cpu_flags());
        ASSERT_EQ(svt_mcd_cas_plane(&ps, &pd, 0.5f, 8), MCD_SUCCESS);
        EXPECT_EQ(src, dst) << "val=" << int(val);
    }
}

TEST(McDenoiseCasTest, IncreasesLocalContrastOnEdge) {
    const uint32_t w = 16, h = 16;
    std::vector<uint8_t> src(w * h, 64), dst(w * h, 0);
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 8; x < w; ++x) {
            src[y * w + x] = (x == 8) ? 110 : 180;
        }
    }
    McdPlane ps{w, h, w, false, src.data()};
    McdPlane pd{w, h, w, false, dst.data()};
    svt_aom_setup_common_rtcd_internal(mcd_test_hw_cpu_flags());
    ASSERT_EQ(svt_mcd_cas_plane(&ps, &pd, 1.0f, 8), MCD_SUCCESS);
    // x=8 step: dark 64 | bright 180; x=7 (64) adj 110 -> cas pushes down/held
    EXPECT_LE(dst[8 * w + 7], src[8 * w + 7]);
    EXPECT_GE(dst[8 * w + 9], src[8 * w + 9]);
}

TEST(McDenoiseCasTest, RejectsNanSharpness) {
    const uint32_t w = 8, h = 8;
    std::vector<uint8_t> src(w * h, 100), dst(w * h, 0);
    McdPlane ps{w, h, w, false, src.data()};
    McdPlane pd{w, h, w, false, dst.data()};
    EXPECT_EQ(svt_mcd_cas_plane(&ps, &pd, std::nanf(""), 8), MCD_ERR_PARAM);
    EXPECT_EQ(svt_mcd_cas_plane(&ps, &pd, -0.1f, 8), MCD_ERR_PARAM);
    EXPECT_EQ(svt_mcd_cas_plane(&ps, &pd, 1.1f, 8), MCD_ERR_PARAM);
}

TEST(McDenoiseCasTest, AllSimdTiersMatchScalarBitExact) {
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
    uint32_t seed = 0x1234ABCDu;
    for (uint32_t bd : {8u, 12u}) {
        const uint32_t peak = (1u << bd) - 1u;
        const uint32_t w = 37u, h = 9u;
        if (bd == 8u) {
            std::vector<uint8_t> src(w * h), dc(w * h), ds(w * h);
            for (size_t i = 0; i < src.size(); ++i) {
                src[i] = (i % 17 == 0) ? 0u : (uint8_t)(lcg(&seed) & 0xFFu);
            }
            McdPlane ps{w, h, w, false, src.data()},
                pdc{w, h, w, false, dc.data()}, pds{w, h, w, false, ds.data()};
            svt_aom_setup_common_rtcd_internal(0);
            ASSERT_EQ(svt_mcd_cas_plane(&ps, &pdc, 0.45f, bd), MCD_SUCCESS);
            for (const Tier& t : tiers) {
                if ((hw_flags & t.flags) != t.flags) {
                    continue;
                }
                SCOPED_TRACE(t.name);
                svt_aom_setup_common_rtcd_internal(t.flags);
                ASSERT_EQ(svt_mcd_cas_plane(&ps, &pds, 0.45f, bd), MCD_SUCCESS);
                EXPECT_EQ(dc, ds);
            }
        } else {
            std::vector<uint16_t> src(w * h), dc(w * h), ds(w * h);
            for (size_t i = 0; i < src.size(); ++i) {
                src[i] =
                    (i % 17 == 0) ? 0u : (uint16_t)(lcg(&seed) % (peak + 1u));
            }
            McdPlane ps{w, h, w, true, src.data()},
                pdc{w, h, w, true, dc.data()}, pds{w, h, w, true, ds.data()};
            svt_aom_setup_common_rtcd_internal(0);
            ASSERT_EQ(svt_mcd_cas_plane(&ps, &pdc, 0.45f, bd), MCD_SUCCESS);
            for (const Tier& t : tiers) {
                if ((hw_flags & t.flags) != t.flags) {
                    continue;
                }
                SCOPED_TRACE(t.name);
                svt_aom_setup_common_rtcd_internal(t.flags);
                ASSERT_EQ(svt_mcd_cas_plane(&ps, &pds, 0.45f, bd), MCD_SUCCESS);
                EXPECT_EQ(dc, ds);
            }
        }
    }
    svt_aom_setup_common_rtcd_internal(hw_flags);
}

}  // namespace
