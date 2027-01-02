/*
 * Copyright (c) 2026, Simulp
 * Copyright (c) 2026, Uranite
 *
 * This source code is subject to the terms of the BSD 3-Clause Clear License
 * and the Alliance for Open Media Patent License 1.0. If the BSD 3-Clause Clear
 * License was not distributed with this source code in the LICENSE file, you
 * can obtain it at https://www.aomedia.org/license. If the Alliance for Open
 * Media Patent License 1.0 was not distributed with this source code in the
 * PATENTS file, you can obtain it at
 * https://www.aomedia.org/license/patent-license.
 */

#include <stdint.h>
#include <string.h>

#include <algorithm>
#include <vector>

#include "gtest/gtest.h"

#include "aom_dsp_rtcd.h"
#include "mc_denoise.h"
#include "mc_denoise_simd.h"
#include "random.h"

namespace {

using svt_av1_test_tool::SVTRandom;

static EbCpuFlags get_hw_cpu_flags() {
#if defined(ARCH_X86_64) || defined(ARCH_AARCH64)
    return svt_aom_get_cpu_flags_to_use();
#else
    return 0;
#endif
}

/* pelset/dfttest/mask-merge reach simd via RTCD; test env must init them (see
 * test/TestEnv.c) */
class McDenoiseSimdTest : public ::testing::Test {
  protected:
    void SetUp() override {
        svt_aom_setup_common_rtcd_internal(get_hw_cpu_flags());
    }
    void TearDown() override {
        svt_aom_setup_common_rtcd_internal(get_hw_cpu_flags());
    }
};

void check_depth(uint32_t bitdepth) {
    const uint32_t maxval = (1u << bitdepth) - 1u;
    uint8_t pixels8[8] = {0};
    uint16_t pixels16[8] = {0};
    const uint32_t stride = 8;
    McdPlane plane;
    McdPelSet* pel = nullptr;
    uint16_t out[8];

    plane.w = 8;
    plane.h = 1;
    plane.stride = stride;
    plane.highbd = bitdepth > 8;
    plane.data = bitdepth > 8 ? (void*)pixels16 : (void*)pixels8;

    if (bitdepth > 8) {
        pixels16[2] = (uint16_t)maxval;
        pixels16[3] = (uint16_t)maxval;
    } else {
        pixels8[2] = (uint8_t)maxval;
        pixels8[3] = (uint8_t)maxval;
    }
    ASSERT_EQ(MCD_SUCCESS,
              svt_mcd_pelset_create(&plane, 1, bitdepth, 32, &pel));
    for (int32_t xphase = 0; xphase <= 1; xphase++) {
        svt_mcd_pelset_fetch(pel, 0, xphase, 0, 8, 1, out);
        for (uint32_t x = 0; x < 8; x++) {
            EXPECT_LE(out[x], maxval)
                << bitdepth << "-bit phase " << xphase << " sample " << x;
        }
    }
    svt_mcd_pelset_destroy(&pel);
}

/* 6-tap Wiener (1,-5,20,20,-5,1)/32 for pelset phase planes; clamped to 8-bit;
 * interior coords only */
uint32_t wiener_h(const uint8_t* p, uint32_t stride, uint32_t x, uint32_t y) {
    const int32_t v =
        (int32_t)p[y * stride + x - 2] - 5 * (int32_t)p[y * stride + x - 1] +
        20 * (int32_t)p[y * stride + x] + 20 * (int32_t)p[y * stride + x + 1] -
        5 * (int32_t)p[y * stride + x + 2] + (int32_t)p[y * stride + x + 3];
    const int32_t r = (v + 16) >> 5;
    return (uint32_t)(r < 0 ? 0 : (r > 255 ? 255 : r));
}

uint32_t wiener_v(const uint8_t* p, uint32_t stride, uint32_t x, uint32_t y) {
    const int32_t v =
        (int32_t)p[(y - 2) * stride + x] -
        5 * (int32_t)p[(y - 1) * stride + x] + 20 * (int32_t)p[y * stride + x] +
        20 * (int32_t)p[(y + 1) * stride + x] -
        5 * (int32_t)p[(y + 2) * stride + x] + (int32_t)p[(y + 3) * stride + x];
    const int32_t r = (v + 16) >> 5;
    return (uint32_t)(r < 0 ? 0 : (r > 255 ? 255 : r));
}

struct PlaneSet {
    std::vector<uint8_t> buf[3];
    McdPlane p[3];
};

void fill_planes(PlaneSet& ps, uint32_t bitdepth, uint32_t seed) {
    static const uint32_t dims[3][2] = {{32, 16}, {16, 8}, {16, 8}};
    const uint32_t maxval = (1u << bitdepth) - 1u;
    const bool hb = bitdepth > 8;

    SVTRandom rnd(0, (int)maxval, seed);
    for (int i = 0; i < 3; i++) {
        const uint32_t w = dims[i][0];
        const uint32_t h = dims[i][1];
        const size_t n = (size_t)w * h;

        ps.buf[i].assign(n * (hb ? 2 : 1), 0);
        if (hb) {
            uint16_t* d = (uint16_t*)ps.buf[i].data();
            for (size_t k = 0; k < n; k++) {
                d[k] = (uint16_t)rnd.random();
            }
        } else {
            uint8_t* d = ps.buf[i].data();
            for (size_t k = 0; k < n; k++) {
                d[k] = (uint8_t)rnd.random();
            }
        }
        ps.p[i].w = w;
        ps.p[i].h = h;
        ps.p[i].stride = w;
        ps.p[i].highbd = hb;
        ps.p[i].data = ps.buf[i].data();
    }
}

TEST(McDenoisePelRange, LocateHandlesNullOutputs) {
    int32_t stride = 7;
    const void* row = reinterpret_cast<const void*>(uintptr_t(1));

    svt_mcd_pelset_locate(nullptr, 0, 0, 0, 1, 1, 0, nullptr, &stride);
    EXPECT_EQ(0, stride);
    svt_mcd_pelset_locate(nullptr, 0, 0, 0, 1, 1, 0, &row, nullptr);
    EXPECT_EQ(nullptr, row);
}

TEST_F(McDenoiseSimdTest, HalfPelSamplesStayWithinNativeBitDepth) {
    check_depth(8);
    check_depth(10);
    check_depth(12);
}

TEST_F(McDenoiseSimdTest, HalfPelMatchesScalarReference) {
    const uint32_t w = 16;
    const uint32_t h = 16;
    std::vector<uint8_t> src((size_t)w * h);
    std::vector<uint8_t> vphase((size_t)w * h);
    McdPlane plane = {w, h, w, false, src.data()};
    McdPelSet* pel = nullptr;

    SVTRandom rnd(0, 255, 0x12345678u);
    for (size_t i = 0; i < src.size(); i++) {
        src[i] = (uint8_t)rnd.random();
    }
    ASSERT_EQ(MCD_SUCCESS, svt_mcd_pelset_create(&plane, 1, 8, 8, &pel));

    /* interior rows only; wiener_v reads y-2..y+3 */
    for (uint32_t y = 2; y + 4 <= h; y++) {
        for (uint32_t x = 0; x < w; x++) {
            vphase[(size_t)y * w + x] = (uint8_t)wiener_v(src.data(), w, x, y);
        }
    }

    for (uint32_t y = 2; y + 4 <= h; y++) {
        for (uint32_t x = 2; x + 4 <= w; x++) {
            uint16_t out = 0;
            svt_mcd_pelset_fetch(
                pel, 0, 2 * (int32_t)x, 2 * (int32_t)y, 1, 1, &out);
            EXPECT_EQ(src[(size_t)y * w + x], out)
                << "integer " << x << "," << y;
            svt_mcd_pelset_fetch(
                pel, 0, 2 * (int32_t)x + 1, 2 * (int32_t)y, 1, 1, &out);
            EXPECT_EQ(wiener_h(src.data(), w, x, y), out)
                << "xhalf " << x << "," << y;
            svt_mcd_pelset_fetch(
                pel, 0, 2 * (int32_t)x, 2 * (int32_t)y + 1, 1, 1, &out);
            EXPECT_EQ(wiener_v(src.data(), w, x, y), out)
                << "yhalf " << x << "," << y;
            svt_mcd_pelset_fetch(
                pel, 0, 2 * (int32_t)x + 1, 2 * (int32_t)y + 1, 1, 1, &out);
            EXPECT_EQ(wiener_h(vphase.data(), w, x, y), out)
                << "xyhalf " << x << "," << y;
        }
    }
    svt_mcd_pelset_destroy(&pel);
}

/* 12-bit dfttest path previously assumed 10-bit (pmax=1023) and clamped output
 */
TEST_F(McDenoiseSimdTest, TwelveBitOutputKeepsNativeRange) {
    const uint32_t w = 32;
    const uint32_t h = 32;
    const uint32_t bd = 12;
    const uint32_t maxval = (1u << bd) - 1u;
    std::vector<uint16_t> srcbuf((size_t)w * h);
    std::vector<uint16_t> dstbuf((size_t)w * h);
    McdPlane src = {w, h, w, true, srcbuf.data()};
    McdPlane dst = {w, h, w, true, dstbuf.data()};
    uint32_t mn = maxval;
    uint32_t mx = 0;

    for (uint32_t y = 0; y < h; y++) {
        for (uint32_t x = 0; x < w; x++) {
            srcbuf[(size_t)y * w + x] =
                (uint16_t)(3000u + ((x * 7u + y * 13u) % 96u));
        }
    }

    ASSERT_EQ(MCD_SUCCESS, svt_mcd_dfttest_plane(&src, &dst, 50, bd));
    for (size_t i = 0; i < srcbuf.size(); i++) {
        mn = std::min(mn, (uint32_t)dstbuf[i]);
        mx = std::max(mx, (uint32_t)dstbuf[i]);
    }
    EXPECT_GT(mn, 1023u) << "12-bit output was clamped to 10-bit range";
    EXPECT_LE(mx, maxval);
}

#if defined(ARCH_X86_64)
template <typename Sample>
void compare_dft_scalar_and_avx2(uint32_t w, uint32_t h, uint32_t bitdepth,
                                 uint32_t sigma_pct, uint32_t seed) {
    const uint32_t src_stride = w + 5;
    const uint32_t dst_stride = w + 3;
    const uint32_t pmax = (1u << bitdepth) - 1u;
    std::vector<Sample> srcbuf((size_t)src_stride * h, (Sample)0);
    std::vector<Sample> scalarbuf((size_t)dst_stride * h, (Sample)0xa5);
    std::vector<Sample> simdbuf((size_t)dst_stride * h, (Sample)0xa5);
    for (uint32_t y = 0; y < h; y++) {
        for (uint32_t x = 0; x < w; x++) {
            srcbuf[(size_t)y * src_stride + x] =
                (Sample)((seed + 173u * x + 257u * y + 29u * x * y) %
                         (pmax + 1u));
        }
    }

    McdPlane src = {w, h, src_stride, bitdepth > 8, srcbuf.data()};
    McdPlane scalar = {w, h, dst_stride, bitdepth > 8, scalarbuf.data()};
    McdPlane simd = {w, h, dst_stride, bitdepth > 8, simdbuf.data()};
    McdDftCtx* ctx = nullptr;
    ASSERT_EQ(MCD_SUCCESS, svt_mcd_dfttest_ctx_create(sigma_pct, &ctx));
    ASSERT_NE(nullptr, ctx);

    EXPECT_EQ(
        MCD_SUCCESS,
        svt_mcd_simd_dfttest_plane_with_ctx_c(ctx, &src, &scalar, bitdepth));
    EXPECT_EQ(MCD_SUCCESS,
              svt_mcd_simd_dfttest_plane_with_ctx(ctx, &src, &simd, bitdepth));
    ASSERT_EQ(scalarbuf.size(), simdbuf.size());
    uint32_t max_diff = 0;
    uint64_t sum_diff = 0;
    size_t n_diff = 0;
    for (size_t i = 0; i < scalarbuf.size(); ++i) {
        const uint32_t a = scalarbuf[i], b = simdbuf[i];
        const uint32_t d = a > b ? a - b : b - a;
        if (d > 0) {
            ++n_diff;
            sum_diff += d;
            if (d > max_diff) max_diff = d;
        }
    }
    const double n = static_cast<double>(scalarbuf.size());
    const double mean_diff = static_cast<double>(sum_diff) / n;
    const double frac_diff = static_cast<double>(n_diff) / n;
    EXPECT_LE(max_diff, 1u)
        << "size=" << w << "x" << h << " bd=" << bitdepth
        << " sigma=" << sigma_pct << " max_diff=" << max_diff
        << " mean=" << mean_diff << " frac=" << frac_diff;
    if (scalarbuf.size() >= 32u) {
        EXPECT_LE(mean_diff, 0.05) << "size=" << w << "x" << h
                                   << " bd=" << bitdepth;
        EXPECT_LE(frac_diff, 0.05) << "size=" << w << "x" << h
                                   << " bd=" << bitdepth;
    }
    svt_mcd_dfttest_ctx_destroy(&ctx);
}

TEST_F(McDenoiseSimdTest, Avx2DftMatchesScalarAcrossDepthsAndTails) {
    const EbCpuFlags available = get_hw_cpu_flags();
    if (!(available & EB_CPU_FLAGS_AVX2)) {
        GTEST_SKIP() << "AVX2 is unavailable on this host";
    }

    struct RestoreRtcd {
        ~RestoreRtcd() {
            svt_aom_setup_common_rtcd_internal(get_hw_cpu_flags());
        }
    } restore;
#if EN_AVX512_SUPPORT
    if (available & EB_CPU_FLAGS_AVX512F) {
        svt_aom_setup_common_rtcd_internal(available);
        ASSERT_EQ(svt_mcd_simd_dfttest_plane_with_ctx_avx512,
                  svt_mcd_simd_dfttest_plane_with_ctx);
    }
#endif
    /* omit AVX-512 flags to select AVX2 DFT even in an AVX-512 build */
#if !CONFIG_X86_AVX2_IS_GUARANTEED
    svt_aom_setup_common_rtcd_internal(0);
    ASSERT_EQ(svt_mcd_simd_dfttest_plane_with_ctx_c,
              svt_mcd_simd_dfttest_plane_with_ctx);
#endif
    svt_aom_setup_common_rtcd_internal(EB_CPU_FLAGS_AVX2);
    ASSERT_EQ(svt_mcd_simd_dfttest_plane_with_ctx_avx2,
              svt_mcd_simd_dfttest_plane_with_ctx);

    struct FrameSize {
        uint32_t w;
        uint32_t h;
    };
    const FrameSize sizes[] = {{1, 1},
                               {3, 2},
                               {19, 7},
                               {20, 9},
                               {21, 11},
                               {51, 17},
                               {52, 19},
                               {53, 13}};
    const uint32_t depths[] = {8, 10, 12};
    const uint32_t sigmas[] = {0, 50};

    for (uint32_t bd : depths) {
        for (uint32_t sigma : sigmas) {
            for (const FrameSize& frame : sizes) {
                /* plane 0 mono/luma; planes 1-2 ceil-divided 4:2:0 chroma */
                for (uint32_t plane = 0; plane < 3; plane++) {
                    const uint32_t w = plane == 0 ? frame.w : (frame.w + 1) / 2;
                    const uint32_t h = plane == 0 ? frame.h : (frame.h + 1) / 2;
                    const uint32_t seed =
                        0x51a7u + 29u * bd + 7u * sigma + plane;
                    if (bd == 8) {
                        compare_dft_scalar_and_avx2<uint8_t>(
                            w, h, bd, sigma, seed);
                    } else {
                        compare_dft_scalar_and_avx2<uint16_t>(
                            w, h, bd, sigma, seed);
                    }
                }
            }
        }
    }
}
#endif

/* in-place merge (out aliases src/filt) must equal out-of-place; out==src needs
 * luma snapshot (chroma masks read neighbouring luma) */
TEST_F(McDenoiseSimdTest, InPlaceMatchesOutOfPlace) {
    for (uint32_t bd = 8; bd <= 12; bd += 2) {
        for (int alias = 0; alias <= 1; alias++) {
            PlaneSet src_ref, filt_ref, out_ref;
            PlaneSet src_alias, filt_alias, out_alias;

            fill_planes(src_ref, bd, 0x1111u + bd);
            fill_planes(filt_ref, bd, 0x2222u + bd);
            fill_planes(out_ref, bd, 0x3333u + bd);
            ASSERT_EQ(MCD_SUCCESS,
                      svt_mcd_prefilter_mask_merge(
                          src_ref.p, filt_ref.p, out_ref.p, 3, 1, 1, bd));

            fill_planes(src_alias, bd, 0x1111u + bd);
            fill_planes(filt_alias, bd, 0x2222u + bd);
            fill_planes(out_alias, bd, 0x3333u + bd);
            McdPlane* dst = alias == 0 ? src_alias.p : filt_alias.p;
            ASSERT_EQ(MCD_SUCCESS,
                      svt_mcd_prefilter_mask_merge(
                          src_alias.p, filt_alias.p, dst, 3, 1, 1, bd));

            for (int p = 0; p < 3; p++) {
                const std::vector<uint8_t>& got =
                    alias == 0 ? src_alias.buf[p] : filt_alias.buf[p];
                EXPECT_EQ(out_ref.buf[p].size(), got.size());
                EXPECT_EQ(0,
                          memcmp(out_ref.buf[p].data(),
                                 got.data(),
                                 std::min(out_ref.buf[p].size(), got.size())))
                    << "bd=" << bd << " plane=" << p
                    << " alias=" << (alias == 0 ? "src" : "filt");
            }
        }
    }
}

TEST_F(McDenoiseSimdTest, MaskMergeDispatchMatchesScalar) {
#if defined(ARCH_X86_64) || defined(ARCH_AARCH64)
    const EbCpuFlags cpu_flags = get_hw_cpu_flags();
#else
    const EbCpuFlags cpu_flags = 0;
#endif

    for (uint32_t bd = 8; bd <= 12; bd += 2) {
        PlaneSet src, filt, scalar_out, dispatch_out;
        fill_planes(src, bd, 0x7711u + bd);
        fill_planes(filt, bd, 0x8822u + bd);
        fill_planes(scalar_out, bd, 0x9933u + bd);
        fill_planes(dispatch_out, bd, 0x9933u + bd);

        ASSERT_EQ(MCD_SUCCESS,
                  svt_mcd_simd_mask_merge_c(
                      src.p, filt.p, scalar_out.p, 3, 1, 1, bd, false, 0u));

        svt_aom_setup_common_rtcd_internal(cpu_flags);
        ASSERT_EQ(MCD_SUCCESS,
                  svt_mcd_prefilter_mask_merge(
                      src.p, filt.p, dispatch_out.p, 3, 1, 1, bd));
        for (int p = 0; p < 3; p++) {
            EXPECT_EQ(scalar_out.buf[p].size(), dispatch_out.buf[p].size());
            EXPECT_EQ(0,
                      memcmp(scalar_out.buf[p].data(),
                             dispatch_out.buf[p].data(),
                             scalar_out.buf[p].size()))
                << "bitdepth=" << bd << " plane=" << p;
        }
    }
}

/* mixed-depth RTCD C entries must be terminal scalar; previously recursed via
 * RTCD pointer */
TEST_F(McDenoiseSimdTest, MixedDepthSadCDispatchDoesNotRecurse) {
    const uint32_t w = 19;
    const uint32_t h = 7;
    const int32_t s8 = 23;
    const int32_t s16 = 24;
    std::vector<uint8_t> low((size_t)s8 * h);
    std::vector<uint16_t> high((size_t)s16 * h);
    uint64_t expected = 0;
    for (uint32_t y = 0; y < h; y++) {
        for (uint32_t x = 0; x < w; x++) {
            const uint8_t a = (uint8_t)((17 * x + 31 * y + 3) & 255);
            const uint16_t b = (uint16_t)((113 * x + 227 * y + 59) & 4095);
            low[(size_t)y * s8 + x] = a;
            high[(size_t)y * s16 + x] = b;
            expected += a > b ? a - b : b - a;
        }
    }

    EXPECT_EQ(
        expected,
        svt_mcd_simd_sad_u8u16_c(low.data(), s8, high.data(), s16, w, h, 0));
    EXPECT_EQ(
        expected,
        svt_mcd_simd_sad_u16u8_c(high.data(), s16, low.data(), s8, w, h, 0));

#if !CONFIG_X86_AVX2_IS_GUARANTEED
    svt_aom_setup_common_rtcd_internal(0);
    EXPECT_EQ(
        expected,
        svt_mcd_simd_sad_u8u16(low.data(), s8, high.data(), s16, w, h, 0));
    EXPECT_EQ(
        expected,
        svt_mcd_simd_sad_u16u8(high.data(), s16, low.data(), s8, w, h, 0));
#endif

#if defined(ARCH_X86_64) || defined(ARCH_AARCH64)
    svt_aom_setup_common_rtcd_internal(get_hw_cpu_flags());
#else
    svt_aom_setup_common_rtcd_internal(0);
#endif
    EXPECT_EQ(
        expected,
        svt_mcd_simd_sad_u8u16(low.data(), s8, high.data(), s16, w, h, 0));
    EXPECT_EQ(
        expected,
        svt_mcd_simd_sad_u16u8(high.data(), s16, low.data(), s8, w, h, 0));
}

TEST_F(McDenoiseSimdTest, PyramidRfilterAvx2MatchesScalarBitExact) {
    const uint32_t bitdepths[] = {8, 10, 12};
    const uint32_t dims[][2] = {{64, 48}, {71, 39}, {19, 17}};
    for (uint32_t bd : bitdepths) {
        const bool hb = bd > 8;
        const uint32_t maxval = (1u << bd) - 1u;
        SVTRandom rnd(0, (int)maxval, 0x51a0u + bd);
        for (const auto& d : dims) {
            const uint32_t w = d[0], h = d[1];
            std::vector<uint8_t> buf((size_t)w * h * (hb ? 2u : 1u));
            if (hb) {
                uint16_t* p = (uint16_t*)buf.data();
                for (size_t i = 0; i < (size_t)w * h; ++i)
                    p[i] = (uint16_t)rnd.random();
            } else {
                for (size_t i = 0; i < (size_t)w * h; ++i)
                    buf[i] = (uint8_t)rnd.random();
            }
            McdPlane src = {w, h, w, hb, buf.data()};
            for (int32_t rf = 0; rf <= 2; ++rf) {
                McdPyramid* pyr_simd = nullptr;
                McdPyramid* pyr_c = nullptr;
#if defined(ARCH_X86_64) || defined(ARCH_AARCH64)
                svt_aom_setup_common_rtcd_internal(get_hw_cpu_flags());
#endif
                ASSERT_EQ(MCD_SUCCESS,
                          svt_mcd_pyramid_create_ex(
                              &src, 1, 16, 8, 4, rf, &pyr_simd));
                svt_aom_setup_common_rtcd_internal(0);
                ASSERT_EQ(
                    MCD_SUCCESS,
                    svt_mcd_pyramid_create_ex(&src, 1, 16, 8, 4, rf, &pyr_c));
#if defined(ARCH_X86_64) || defined(ARCH_AARCH64)
                svt_aom_setup_common_rtcd_internal(get_hw_cpu_flags());
#endif
                ASSERT_EQ(svt_mcd_pyramid_levels(pyr_c),
                          svt_mcd_pyramid_levels(pyr_simd));
                for (uint32_t l = 1; l < svt_mcd_pyramid_levels(pyr_c); ++l) {
                    const McdPlane* ps = svt_mcd_pyramid_get(pyr_simd, 0, l);
                    const McdPlane* pc = svt_mcd_pyramid_get(pyr_c, 0, l);
                    ASSERT_NE(nullptr, ps);
                    ASSERT_NE(nullptr, pc);
                    ASSERT_EQ(pc->w, ps->w);
                    ASSERT_EQ(pc->h, ps->h);
                    const size_t esz = hb ? 2u : 1u;
                    for (uint32_t y = 0; y < pc->h; ++y) {
                        EXPECT_EQ(0,
                                  memcmp((const uint8_t*)pc->data +
                                             (size_t)y * pc->stride * esz,
                                         (const uint8_t*)ps->data +
                                             (size_t)y * ps->stride * esz,
                                         (size_t)pc->w * esz))
                            << "bd=" << bd << " dim=" << w << "x" << h
                            << " rf=" << rf << " lvl=" << l << " y=" << y;
                    }
                }
                svt_mcd_pyramid_destroy(&pyr_simd);
                svt_mcd_pyramid_destroy(&pyr_c);
            }
        }
    }
}

TEST_F(McDenoiseSimdTest, PelSetSharpAndPel124Avx2MatchesScalarBitExact) {
    const uint32_t bitdepths[] = {8, 10, 12};
    const uint32_t pels[] = {1, 2, 4};
    for (uint32_t bd : bitdepths) {
        const bool hb = bd > 8;
        const uint32_t maxval = (1u << bd) - 1u;
        const uint32_t w = 37, h = 23;
        std::vector<uint8_t> buf((size_t)w * h * (hb ? 2u : 1u));
        SVTRandom rnd(0, (int)maxval, 0x9911u + bd);
        if (hb) {
            uint16_t* p = (uint16_t*)buf.data();
            for (size_t i = 0; i < (size_t)w * h; ++i)
                p[i] = (uint16_t)rnd.random();
        } else {
            for (size_t i = 0; i < (size_t)w * h; ++i)
                buf[i] = (uint8_t)rnd.random();
        }
        McdPlane src = {w, h, w, hb, buf.data()};
        for (uint32_t pel : pels) {
            for (int32_t sharp = 0; sharp <= 2; ++sharp) {
                McdPelSet* ps_simd = nullptr;
                McdPelSet* ps_c = nullptr;
#if defined(ARCH_X86_64) || defined(ARCH_AARCH64)
                svt_aom_setup_common_rtcd_internal(get_hw_cpu_flags());
#endif
                ASSERT_EQ(
                    MCD_SUCCESS,
                    svt_mcd_pelset_create_ex(
                        &src, 1, bd, 12, 8, pel, sharp, nullptr, &ps_simd));
                svt_aom_setup_common_rtcd_internal(0);
                ASSERT_EQ(MCD_SUCCESS,
                          svt_mcd_pelset_create_ex(
                              &src, 1, bd, 12, 8, pel, sharp, nullptr, &ps_c));
#if defined(ARCH_X86_64) || defined(ARCH_AARCH64)
                svt_aom_setup_common_rtcd_internal(get_hw_cpu_flags());
#endif
                EXPECT_EQ(pel, svt_mcd_pelset_pel(ps_simd));
                std::vector<uint16_t> out_simd((size_t)w * h);
                std::vector<uint16_t> out_c((size_t)w * h);
                for (uint32_t fy = 0; fy < pel; ++fy) {
                    for (uint32_t fx = 0; fx < pel; ++fx) {
                        svt_mcd_pelset_fetch(ps_simd,
                                             0,
                                             (int32_t)fx,
                                             (int32_t)fy,
                                             w,
                                             h,
                                             out_simd.data());
                        svt_mcd_pelset_fetch(ps_c,
                                             0,
                                             (int32_t)fx,
                                             (int32_t)fy,
                                             w,
                                             h,
                                             out_c.data());
                        EXPECT_EQ(out_c, out_simd)
                            << "bd=" << bd << " pel=" << pel
                            << " sharp=" << sharp << " phase=" << fx << ","
                            << fy;
                        for (uint16_t v : out_simd) {
                            EXPECT_LE(v, maxval);
                        }
                    }
                }
                svt_mcd_pelset_destroy(&ps_simd);
                svt_mcd_pelset_destroy(&ps_c);
            }
        }
    }
}

TEST_F(McDenoiseSimdTest, MvuPyramidMatchesSuperPyramidGeometryAndPadding) {
    // 240x136 4:2:0 (matches 1080p aspect ratio L0 after
    // BlockAlignedDimension(135, 16, 8) = 136)
    const uint32_t w = 240, h = 136;
    std::vector<uint8_t> ybuf((size_t)w * h, 128),
        ubuf((size_t)(w / 2) * (h / 2), 64),
        vbuf((size_t)(w / 2) * (h / 2), 192);
    McdPlane src[3] = {
        {w, h, w, false, ybuf.data()},
        {w / 2, h / 2, w / 2, false, ubuf.data()},
        {w / 2, h / 2, w / 2, false, vbuf.data()},
    };
    McdPyramid* pyr = nullptr;
    ASSERT_EQ(
        MCD_SUCCESS,
        svt_mcd_pyramid_create_mvu(src, 3, 1, 1, 16, 16, 16, 16, 12, 1, &pyr));
    EXPECT_EQ(16u, svt_mcd_pyramid_plane_hpad(pyr, 0));
    EXPECT_EQ(8u, svt_mcd_pyramid_plane_hpad(pyr, 1));
    EXPECT_EQ(8u, svt_mcd_pyramid_plane_vpad(pyr, 2));

    // Levels stop before luma drops below blksize=16:
    // L0: 240x136 (uv 120x68), L1: 120x68 (uv 60x34), L2: 60x34 (uv 30x18), L3:
    // 30x18 (uv 16x10) -> L4 height (10) < 16
    ASSERT_EQ(4u, svt_mcd_pyramid_levels(pyr));
    EXPECT_EQ(240u, svt_mcd_pyramid_get(pyr, 0, 0)->w);
    EXPECT_EQ(136u, svt_mcd_pyramid_get(pyr, 0, 0)->h);
    EXPECT_EQ(120u, svt_mcd_pyramid_get(pyr, 0, 1)->w);
    EXPECT_EQ(68u, svt_mcd_pyramid_get(pyr, 0, 1)->h);
    EXPECT_EQ(60u, svt_mcd_pyramid_get(pyr, 0, 2)->w);
    EXPECT_EQ(34u, svt_mcd_pyramid_get(pyr, 0, 2)->h);
    EXPECT_EQ(30u, svt_mcd_pyramid_get(pyr, 1, 2)->w);
    EXPECT_EQ(18u, svt_mcd_pyramid_get(pyr, 1, 2)->h);
    EXPECT_EQ(30u, svt_mcd_pyramid_get(pyr, 0, 3)->w);
    EXPECT_EQ(18u, svt_mcd_pyramid_get(pyr, 0, 3)->h);
    svt_mcd_pyramid_destroy(&pyr);
}

TEST_F(McDenoiseSimdTest,
       HalfPelBicubicAndWienerBordersMatchMvutensilsAcrossSimd) {
    const uint32_t bitdepths[] = {8, 10, 12};
    const uint32_t dims[][2] = {
        {37, 23}, {7, 7}, {4, 4}, {3, 3}, {2, 2}, {1, 1}};
    const int32_t modes[] = {
        MCD_PEL_BICUB_H, MCD_PEL_BICUB_V, MCD_PEL_WIENER_H, MCD_PEL_WIENER_V};

    for (uint32_t bd : bitdepths) {
        const uint32_t maxval = (1u << bd) - 1u;
        SVTRandom rnd(0, (int)maxval, 0x3377u + bd);
        for (const auto& d : dims) {
            const uint32_t tw = d[0], th = d[1];
            const uint32_t stride = tw + 5u;
            if (bd == 8u) {
                std::vector<uint8_t> src((size_t)stride * th, 0),
                    dst_c((size_t)stride * th, 0x5A),
                    dst_s((size_t)stride * th, 0x5A);
                for (uint32_t y = 0; y < th; ++y) {
                    for (uint32_t x = 0; x < tw; ++x) {
                        src[(size_t)y * stride + x] = (uint8_t)rnd.random();
                    }
                }
                for (int32_t mode : modes) {
                    std::fill(dst_c.begin(), dst_c.end(), 0x5A);
                    std::fill(dst_s.begin(), dst_s.end(), 0x5A);
                    svt_mcd_simd_pel_refine_u8_c(src.data(),
                                                 stride,
                                                 tw,
                                                 th,
                                                 dst_c.data(),
                                                 stride,
                                                 maxval,
                                                 mode);
                    svt_aom_setup_common_rtcd_internal(get_hw_cpu_flags());
                    svt_mcd_simd_pel_refine_u8(src.data(),
                                               stride,
                                               tw,
                                               th,
                                               dst_s.data(),
                                               stride,
                                               maxval,
                                               mode);
                    EXPECT_EQ(dst_c, dst_s)
                        << "bd=8 tw=" << tw << " th=" << th << " mode=" << mode;
                    if (tw >= 7u &&
                        (mode == MCD_PEL_WIENER_H || mode == MCD_PEL_BICUB_H)) {
                        EXPECT_EQ(
                            dst_c[0],
                            (uint8_t)(((uint32_t)src[0] + src[1] + 1u) >> 1));
                        EXPECT_EQ(dst_c[tw - 1u], src[tw - 1u]);
                        EXPECT_EQ(dst_c[tw - 2u],
                                  (uint8_t)(((uint32_t)src[tw - 2u] +
                                             src[tw - 1u] + 1u) >>
                                            1));
                        if (mode == MCD_PEL_WIENER_H) {
                            EXPECT_EQ(
                                dst_c[1],
                                (uint8_t)(((uint32_t)src[1] + src[2] + 1u) >>
                                          1));
                            EXPECT_EQ(dst_c[tw - 4u],
                                      (uint8_t)(((uint32_t)src[tw - 4u] +
                                                 src[tw - 3u] + 1u) >>
                                                1));
                        }
                    }
                    if (th >= 7u &&
                        (mode == MCD_PEL_WIENER_V || mode == MCD_PEL_BICUB_V)) {
                        EXPECT_EQ(
                            dst_c[0],
                            (uint8_t)(((uint32_t)src[0] + src[stride] + 1u) >>
                                      1));
                        EXPECT_EQ(dst_c[(size_t)(th - 1u) * stride],
                                  src[(size_t)(th - 1u) * stride]);
                        EXPECT_EQ(
                            dst_c[(size_t)(th - 2u) * stride],
                            (uint8_t)(((uint32_t)
                                           src[(size_t)(th - 2u) * stride] +
                                       src[(size_t)(th - 1u) * stride] + 1u) >>
                                      1));
                    }
                }
            } else {
                std::vector<uint16_t> src((size_t)stride * th, 0),
                    dst_c((size_t)stride * th, 0x123),
                    dst_s((size_t)stride * th, 0x123);
                for (uint32_t y = 0; y < th; ++y) {
                    for (uint32_t x = 0; x < tw; ++x) {
                        src[(size_t)y * stride + x] = (uint16_t)rnd.random();
                    }
                }
                for (int32_t mode : modes) {
                    std::fill(dst_c.begin(), dst_c.end(), 0x123);
                    std::fill(dst_s.begin(), dst_s.end(), 0x123);
                    svt_mcd_simd_pel_refine_u16_c(src.data(),
                                                  stride,
                                                  tw,
                                                  th,
                                                  dst_c.data(),
                                                  stride,
                                                  maxval,
                                                  mode);
                    svt_aom_setup_common_rtcd_internal(get_hw_cpu_flags());
                    svt_mcd_simd_pel_refine_u16(src.data(),
                                                stride,
                                                tw,
                                                th,
                                                dst_s.data(),
                                                stride,
                                                maxval,
                                                mode);
                    EXPECT_EQ(dst_c, dst_s) << "bd=" << bd << " tw=" << tw
                                            << " th=" << th << " mode=" << mode;
                    if (tw >= 7u && mode == MCD_PEL_WIENER_H) {
                        EXPECT_EQ(
                            dst_c[0],
                            (uint16_t)(((uint32_t)src[0] + src[1] + 1u) >> 1));
                        EXPECT_EQ(
                            dst_c[1],
                            (uint16_t)(((uint32_t)src[1] + src[2] + 1u) >> 1));
                        EXPECT_EQ(dst_c[tw - 1u], src[tw - 1u]);
                    }
                }
            }
        }
    }
}

TEST_F(McDenoiseSimdTest, MaskMergeFullRangeAndChromaLocMatchesScalar) {
#if defined(ARCH_X86_64) || defined(ARCH_AARCH64)
    const EbCpuFlags cpu_flags = get_hw_cpu_flags();
#else
    const EbCpuFlags cpu_flags = 0;
#endif
    for (uint32_t bd = 8; bd <= 12; bd += 2) {
        for (int fr = 0; fr <= 1; ++fr) {
            for (uint32_t cloc : {0u, 1u, 2u}) {
                PlaneSet src, filt, scalar_out, dispatch_out;
                fill_planes(
                    src, bd, 0x4123u + bd + (uint32_t)fr * 11u + cloc * 3u);
                fill_planes(
                    filt, bd, 0x5234u + bd + (uint32_t)fr * 17u + cloc * 5u);
                fill_planes(scalar_out, bd, 0x6345u + bd);
                fill_planes(dispatch_out, bd, 0x6345u + bd);

                ASSERT_EQ(MCD_SUCCESS,
                          svt_mcd_simd_mask_merge_c(src.p,
                                                    filt.p,
                                                    scalar_out.p,
                                                    3,
                                                    1,
                                                    1,
                                                    bd,
                                                    fr != 0,
                                                    cloc));

                svt_aom_setup_common_rtcd_internal(cpu_flags);
                ASSERT_EQ(MCD_SUCCESS,
                          svt_mcd_prefilter_mask_merge_ex(src.p,
                                                          filt.p,
                                                          dispatch_out.p,
                                                          3,
                                                          1,
                                                          1,
                                                          bd,
                                                          fr != 0,
                                                          cloc));
                for (int p = 0; p < 3; p++) {
                    EXPECT_EQ(scalar_out.buf[p], dispatch_out.buf[p])
                        << "bd=" << bd << " full_range=" << fr
                        << " cloc=" << cloc << " plane=" << p;
                }
            }
        }
    }

    // Verify vs-jetpack Prefilter.DFTTEST mask peak: limited-range uses
    // peak=235 (out=16), full-range uses peak=255 (out=0)
    for (int fr = 0; fr <= 1; ++fr) {
        std::vector<uint8_t> sbuf(32 * 16, 0), fbuf(32 * 16, 200),
            obuf(32 * 16, 0xAA);
        McdPlane sp{32, 16, 32, false, sbuf.data()};
        McdPlane fp{32, 16, 32, false, fbuf.data()};
        McdPlane op{32, 16, 32, false, obuf.data()};
        svt_aom_setup_common_rtcd_internal(cpu_flags);
        ASSERT_EQ(MCD_SUCCESS,
                  svt_mcd_prefilter_mask_merge_ex(
                      &sp, &fp, &op, 1, 0, 0, 8, fr != 0, 0u));
        const uint8_t expected = (fr == 0) ? 16u : 0u;
        for (uint8_t v : obuf) {
            EXPECT_EQ(expected, v) << "fr=" << fr;
        }
    }

    // Verify left-sited 4-tap [1,3,3,1]/8 vs colocated 3-tap [1,2,1]/4 vertical
    // chroma mask downsampling
    for (uint32_t cloc : {0u, 2u}) {
        std::vector<uint8_t> sy(8 * 8, 255), su(4 * 4, 0), sv(4 * 4, 0);
        std::vector<uint8_t> fy(8 * 8, 255), fu(4 * 4, 255), fv(4 * 4, 255);
        std::vector<uint8_t> oy(8 * 8, 0), ou(4 * 4, 0), ov(4 * 4, 0);
        sy[2 * 8 + 2] = 0;  // dark impulse at Y(2,2) -> mask = 255 (100% src=0)
                            // in full range
        McdPlane sp[3] = {{8, 8, 8, false, sy.data()},
                          {4, 4, 4, false, su.data()},
                          {4, 4, 4, false, sv.data()}};
        McdPlane fp[3] = {{8, 8, 8, false, fy.data()},
                          {4, 4, 4, false, fu.data()},
                          {4, 4, 4, false, fv.data()}};
        McdPlane op[3] = {{8, 8, 8, false, oy.data()},
                          {4, 4, 4, false, ou.data()},
                          {4, 4, 4, false, ov.data()}};
        svt_aom_setup_common_rtcd_internal(cpu_flags);
        ASSERT_EQ(MCD_SUCCESS,
                  svt_mcd_prefilter_mask_merge_ex(
                      sp, fp, op, 3, 1, 1, 8, true, cloc));
        if (cloc == 0u) {
            // H weight at cx=1 is 1/2; V weights at cy=0,1 are 1/8 and 3/8 ->
            // total src weights 1/16 and 3/16
            EXPECT_EQ(ou[0 * 4 + 1],
                      239u);  // 255 - round(255/16) = 255 - 16 = 239
            EXPECT_EQ(ou[1 * 4 + 1],
                      207u);  // 255 - round(3*255/16) = 255 - 48 = 207
        } else {
            // Colocated: H weight 1/2, V weight 1/2 at cy=1 -> 1/4 src weight
            // at (1,1)
            EXPECT_EQ(ou[0 * 4 + 1], 255u);
            EXPECT_EQ(ou[1 * 4 + 1],
                      191u);  // 255 - round(255/4) = 255 - 64 = 191
        }
    }
}

TEST_F(McDenoiseSimdTest, AllSimdTiersMatchScalarBitExact) {
    struct Tier {
        EbCpuFlags flags;
        const char* name;
    };
#if defined(ARCH_X86_64)
    const Tier tiers[] = {
        {EB_CPU_FLAGS_SSE2, "SSE2"},
        {EB_CPU_FLAGS_SSE2 | EB_CPU_FLAGS_SSSE3, "SSSE3"},
        {EB_CPU_FLAGS_SSE2 | EB_CPU_FLAGS_SSSE3 | EB_CPU_FLAGS_SSE4_1,
         "SSE4_1"},
        {EB_CPU_FLAGS_SSE2 | EB_CPU_FLAGS_SSSE3 | EB_CPU_FLAGS_SSE4_1 |
             EB_CPU_FLAGS_AVX2,
         "AVX2"},
        {EB_CPU_FLAGS_SSE2 | EB_CPU_FLAGS_SSSE3 | EB_CPU_FLAGS_SSE4_1 |
             EB_CPU_FLAGS_AVX2 | EB_CPU_FLAGS_AVX512F,
         "AVX512"},
    };
    const EbCpuFlags hw_flags = get_hw_cpu_flags();
#elif defined(ARCH_AARCH64)
    const Tier tiers[] = {
        {EB_CPU_FLAGS_NEON, "NEON"},
        {EB_CPU_FLAGS_NEON | EB_CPU_FLAGS_NEON_DOTPROD, "NEON_DOTPROD"},
        {EB_CPU_FLAGS_NEON | EB_CPU_FLAGS_NEON_I8MM, "NEON_I8MM"},
        {EB_CPU_FLAGS_NEON | EB_CPU_FLAGS_NEON_DOTPROD |
             EB_CPU_FLAGS_NEON_I8MM | EB_CPU_FLAGS_SVE,
         "SVE"},
        {EB_CPU_FLAGS_NEON | EB_CPU_FLAGS_NEON_DOTPROD |
             EB_CPU_FLAGS_NEON_I8MM | EB_CPU_FLAGS_SVE | EB_CPU_FLAGS_SVE2,
         "SVE2"},
    };
    const EbCpuFlags hw_flags = get_hw_cpu_flags();
#else
    const Tier tiers[] = {{0, "C"}};
    const EbCpuFlags hw_flags = 0;
#endif

    SVTRandom rnd(8, false, 0x9E3779B9u);
    SVTRandom rnd10(10, false, 0x12345678u);
    SVTRandom rnd12(12, false, 0x87654321u);

    for (const Tier& tier : tiers) {
        if ((hw_flags & tier.flags) != tier.flags) {
            continue;
        }
        SCOPED_TRACE(tier.name);
        svt_aom_setup_common_rtcd_internal(tier.flags);

        // 1. SAD / SATD
        for (uint32_t w : {4u, 7u, 8u, 15u, 16u, 32u, 37u, 64u}) {
            for (uint32_t h : {1u, 4u, 8u}) {
                const uint32_t sa = w + 5u;
                const uint32_t sb = w + 7u;
                std::vector<uint8_t> a8((size_t)sa * h), b8((size_t)sb * h);
                std::vector<uint16_t> a16((size_t)sa * h), b16((size_t)sb * h);
                for (size_t i = 0; i < a8.size(); ++i) {
                    a8[i] = rnd.random();
                    a16[i] = (uint16_t)rnd12.random();
                }
                for (size_t i = 0; i < b8.size(); ++i) {
                    b8[i] = rnd.random();
                    b16[i] = (uint16_t)rnd12.random();
                }
                EXPECT_EQ(svt_mcd_simd_sad_u8u8_c(a8.data(),
                                                  (int32_t)sa,
                                                  b8.data(),
                                                  (int32_t)sb,
                                                  w,
                                                  h,
                                                  0),
                          svt_mcd_simd_sad_u8u8(a8.data(),
                                                (int32_t)sa,
                                                b8.data(),
                                                (int32_t)sb,
                                                w,
                                                h,
                                                0));
                EXPECT_EQ(svt_mcd_simd_sad_u16u16_c(a16.data(),
                                                    (int32_t)sa,
                                                    b16.data(),
                                                    (int32_t)sb,
                                                    w,
                                                    h,
                                                    0),
                          svt_mcd_simd_sad_u16u16(a16.data(),
                                                  (int32_t)sa,
                                                  b16.data(),
                                                  (int32_t)sb,
                                                  w,
                                                  h,
                                                  0));
                EXPECT_EQ(svt_mcd_simd_sad_u8u16_c(a8.data(),
                                                   (int32_t)sa,
                                                   b16.data(),
                                                   (int32_t)sb,
                                                   w,
                                                   h,
                                                   0),
                          svt_mcd_simd_sad_u8u16(a8.data(),
                                                 (int32_t)sa,
                                                 b16.data(),
                                                 (int32_t)sb,
                                                 w,
                                                 h,
                                                 0));
                EXPECT_EQ(svt_mcd_simd_sad_u16u8_c(a16.data(),
                                                   (int32_t)sa,
                                                   b8.data(),
                                                   (int32_t)sb,
                                                   w,
                                                   h,
                                                   0),
                          svt_mcd_simd_sad_u16u8(a16.data(),
                                                 (int32_t)sa,
                                                 b8.data(),
                                                 (int32_t)sb,
                                                 w,
                                                 h,
                                                 0));
                EXPECT_GE(svt_mcd_simd_sad_u8u8(a8.data(),
                                                (int32_t)sa,
                                                b8.data(),
                                                (int32_t)sb,
                                                w,
                                                h,
                                                1),
                          1u);
                EXPECT_GE(svt_mcd_simd_sad_u16u16(a16.data(),
                                                  (int32_t)sa,
                                                  b16.data(),
                                                  (int32_t)sb,
                                                  w,
                                                  h,
                                                  1),
                          1u);
                EXPECT_GE(svt_mcd_simd_sad_u8u16(a8.data(),
                                                 (int32_t)sa,
                                                 b16.data(),
                                                 (int32_t)sb,
                                                 w,
                                                 h,
                                                 1),
                          1u);
                EXPECT_GE(svt_mcd_simd_sad_u16u8(a16.data(),
                                                 (int32_t)sa,
                                                 b8.data(),
                                                 (int32_t)sb,
                                                 w,
                                                 h,
                                                 1),
                          1u);
                if (h >= 4u) {
                    EXPECT_EQ(svt_mcd_simd_satd_u8u8_c(a8.data(),
                                                       (int32_t)sa,
                                                       b8.data(),
                                                       (int32_t)sb,
                                                       w,
                                                       h,
                                                       0),
                              svt_mcd_simd_satd_u8u8(a8.data(),
                                                     (int32_t)sa,
                                                     b8.data(),
                                                     (int32_t)sb,
                                                     w,
                                                     h,
                                                     0));
                    EXPECT_EQ(svt_mcd_simd_satd_u16u16_c(a16.data(),
                                                         (int32_t)sa,
                                                         b16.data(),
                                                         (int32_t)sb,
                                                         w,
                                                         h,
                                                         0),
                              svt_mcd_simd_satd_u16u16(a16.data(),
                                                       (int32_t)sa,
                                                       b16.data(),
                                                       (int32_t)sb,
                                                       w,
                                                       h,
                                                       0));
                    EXPECT_GE(svt_mcd_simd_satd_u8u8(a8.data(),
                                                     (int32_t)sa,
                                                     b8.data(),
                                                     (int32_t)sb,
                                                     w,
                                                     h,
                                                     1),
                              1u);
                    EXPECT_GE(svt_mcd_simd_satd_u16u16(a16.data(),
                                                       (int32_t)sa,
                                                       b16.data(),
                                                       (int32_t)sb,
                                                       w,
                                                       h,
                                                       1),
                              1u);
                    std::vector<uint16_t> a10((size_t)sa * h),
                        b10((size_t)sb * h);
                    for (size_t i = 0; i < a10.size(); ++i) {
                        a10[i] = (uint16_t)(a16[i] & 1023u);
                    }
                    for (size_t i = 0; i < b10.size(); ++i) {
                        b10[i] = (uint16_t)(b16[i] & 1023u);
                    }
                    EXPECT_EQ(svt_mcd_simd_satd_u16u16_c(a10.data(),
                                                         (int32_t)sa,
                                                         b10.data(),
                                                         (int32_t)sb,
                                                         w,
                                                         h,
                                                         0),
                              svt_mcd_simd_satd_u10u10(a10.data(),
                                                       (int32_t)sa,
                                                       b10.data(),
                                                       (int32_t)sb,
                                                       w,
                                                       h,
                                                       0));
                    EXPECT_GE(svt_mcd_simd_satd_u10u10(a10.data(),
                                                       (int32_t)sa,
                                                       b10.data(),
                                                       (int32_t)sb,
                                                       w,
                                                       h,
                                                       1),
                              1u);
                }
            }
        }

        // 2. fetch_u8_row
        for (uint32_t w : {1u, 7u, 8u, 15u, 16u, 31u, 32u, 37u, 64u, 71u}) {
            std::vector<uint8_t> row(w);
            std::vector<uint16_t> d_c(w, 0xFFFFu), d_s(w, 0xFFFFu);
            for (uint32_t i = 0; i < w; ++i) {
                row[i] = rnd.random();
            }
            svt_mcd_simd_fetch_u8_row_c(row.data(), d_c.data(), w);
            svt_mcd_simd_fetch_u8_row(row.data(), d_s.data(), w);
            EXPECT_EQ(d_c, d_s) << "w=" << w;
        }

        // 3. reduce_row, pel_refine, halfpel, pel_quarters
        for (uint32_t src_w : {17u, 32u, 65u}) {
            const uint32_t src_h = 13u;
            const uint32_t sstride = src_w + 4u;
            const uint32_t w2 = (src_w + 1u) / 2u;
            const uint32_t h2 = (src_h + 1u) / 2u;
            std::vector<uint8_t> s8((size_t)sstride * src_h);
            std::vector<uint16_t> s16((size_t)sstride * src_h);
            for (size_t i = 0; i < s8.size(); ++i) {
                s8[i] = rnd.random();
                s16[i] = (uint16_t)rnd10.random();
            }
            for (int32_t rf = 0; rf <= 2; ++rf) {
                for (uint32_t y : {0u, 1u, h2 / 2u, h2 - 1u}) {
                    std::vector<uint8_t> dc8(w2), ds8(w2), tmpc8(w2 * 2u),
                        tmps8(w2 * 2u);
                    std::vector<uint16_t> dc16(w2), ds16(w2), tmpc16(w2 * 2u),
                        tmps16(w2 * 2u);
                    svt_mcd_simd_reduce_row_u8_c(s8.data(),
                                                 sstride,
                                                 src_w,
                                                 src_h,
                                                 y,
                                                 w2,
                                                 h2,
                                                 rf,
                                                 dc8.data(),
                                                 tmpc8.data());
                    svt_mcd_simd_reduce_row_u8(s8.data(),
                                               sstride,
                                               src_w,
                                               src_h,
                                               y,
                                               w2,
                                               h2,
                                               rf,
                                               ds8.data(),
                                               tmps8.data());
                    EXPECT_EQ(dc8, ds8);

                    svt_mcd_simd_reduce_row_u16_c(s16.data(),
                                                  sstride,
                                                  src_w,
                                                  src_h,
                                                  y,
                                                  w2,
                                                  h2,
                                                  rf,
                                                  dc16.data(),
                                                  tmpc16.data());
                    svt_mcd_simd_reduce_row_u16(s16.data(),
                                                sstride,
                                                src_w,
                                                src_h,
                                                y,
                                                w2,
                                                h2,
                                                rf,
                                                ds16.data(),
                                                tmps16.data());
                    EXPECT_EQ(dc16, ds16);
                }
            }
        }

        for (uint32_t tw : {3u, 7u, 8u, 16u, 37u}) {
            const uint32_t th = 9u;
            const uint32_t stride = tw + 4u;
            std::vector<uint8_t> s8((size_t)stride * th),
                dc8((size_t)stride * th), ds8((size_t)stride * th);
            std::vector<uint16_t> s16((size_t)stride * th),
                dc16((size_t)stride * th), ds16((size_t)stride * th);
            for (size_t i = 0; i < s8.size(); ++i) {
                s8[i] = rnd.random();
                s16[i] = (uint16_t)rnd12.random();
            }
            for (int32_t mode = MCD_PEL_BILIN_H; mode <= MCD_PEL_WIENER_V;
                 ++mode) {
                svt_mcd_simd_pel_refine_u8_c(
                    s8.data(), stride, tw, th, dc8.data(), stride, 255u, mode);
                svt_mcd_simd_pel_refine_u8(
                    s8.data(), stride, tw, th, ds8.data(), stride, 255u, mode);
                EXPECT_EQ(dc8, ds8) << "mode=" << mode << " tw=" << tw;

                svt_mcd_simd_pel_refine_u16_c(s16.data(),
                                              stride,
                                              tw,
                                              th,
                                              dc16.data(),
                                              stride,
                                              4095u,
                                              mode);
                svt_mcd_simd_pel_refine_u16(s16.data(),
                                            stride,
                                            tw,
                                            th,
                                            ds16.data(),
                                            stride,
                                            4095u,
                                            mode);
                EXPECT_EQ(dc16, ds16) << "mode=" << mode << " tw=" << tw;
            }
            // halfpel_h / halfpel_v + pel_quarters
            svt_mcd_simd_halfpel_h_u8_c(s8.data(),
                                        stride,
                                        tw - 2u,
                                        th - 2u,
                                        1u,
                                        dc8.data(),
                                        stride,
                                        255u);
            svt_mcd_simd_halfpel_h_u8(s8.data(),
                                      stride,
                                      tw - 2u,
                                      th - 2u,
                                      1u,
                                      ds8.data(),
                                      stride,
                                      255u);
            EXPECT_EQ(dc8, ds8);
            svt_mcd_simd_halfpel_v_u8_c(s8.data(),
                                        stride,
                                        tw - 2u,
                                        th - 2u,
                                        1u,
                                        dc8.data(),
                                        stride,
                                        255u);
            svt_mcd_simd_halfpel_v_u8(s8.data(),
                                      stride,
                                      tw - 2u,
                                      th - 2u,
                                      1u,
                                      ds8.data(),
                                      stride,
                                      255u);
            EXPECT_EQ(dc8, ds8);
            svt_mcd_simd_halfpel_h_u16_c(s16.data(),
                                         stride,
                                         tw - 2u,
                                         th - 2u,
                                         1u,
                                         dc16.data(),
                                         stride,
                                         4095u);
            svt_mcd_simd_halfpel_h_u16(s16.data(),
                                       stride,
                                       tw - 2u,
                                       th - 2u,
                                       1u,
                                       ds16.data(),
                                       stride,
                                       4095u);
            EXPECT_EQ(dc16, ds16);
            svt_mcd_simd_halfpel_v_u16_c(s16.data(),
                                         stride,
                                         tw - 2u,
                                         th - 2u,
                                         1u,
                                         dc16.data(),
                                         stride,
                                         4095u);
            svt_mcd_simd_halfpel_v_u16(s16.data(),
                                       stride,
                                       tw - 2u,
                                       th - 2u,
                                       1u,
                                       ds16.data(),
                                       stride,
                                       4095u);
            EXPECT_EQ(dc16, ds16);

            std::vector<std::vector<uint8_t>> qc8(
                16, std::vector<uint8_t>((size_t)stride * th, 0));
            std::vector<std::vector<uint8_t>> qs8(
                16, std::vector<uint8_t>((size_t)stride * th, 0));
            std::vector<std::vector<uint16_t>> qc16(
                16, std::vector<uint16_t>((size_t)stride * th, 0));
            std::vector<std::vector<uint16_t>> qs16(
                16, std::vector<uint16_t>((size_t)stride * th, 0));
            uint8_t* pc8[16];
            uint8_t* ps8[16];
            uint16_t* pc16[16];
            uint16_t* ps16[16];
            for (int k : {0, 2, 8, 10}) {
                for (size_t i = 0; i < (size_t)stride * th; ++i) {
                    qc8[k][i] = qs8[k][i] = rnd.random();
                    qc16[k][i] = qs16[k][i] = (uint16_t)rnd10.random();
                }
            }
            for (int k = 0; k < 16; ++k) {
                pc8[k] = qc8[k].data();
                ps8[k] = qs8[k].data();
                pc16[k] = qc16[k].data();
                ps16[k] = qs16[k].data();
            }
            svt_mcd_simd_pel_quarters_u8_c(pc8, stride, tw, th);
            svt_mcd_simd_pel_quarters_u8(ps8, stride, tw, th);
            svt_mcd_simd_pel_quarters_u16_c(pc16, stride, tw, th);
            svt_mcd_simd_pel_quarters_u16(ps16, stride, tw, th);
            for (int k = 0; k < 16; ++k) {
                EXPECT_EQ(qc8[k], qs8[k]) << "q=" << k;
                EXPECT_EQ(qc16[k], qs16[k]) << "q=" << k;
            }
        }

        // 4. degrain_blk, overlap_add, to_pixels
        for (uint32_t bw : {4u, 7u, 8u, 16u, 32u, 37u}) {
            const uint32_t bh = 8u;
            const int32_t stride = (int32_t)(bw + 4u);
            std::vector<uint8_t> s8((size_t)stride * bh),
                dc8((size_t)stride * bh), ds8((size_t)stride * bh);
            std::vector<uint16_t> s16((size_t)stride * bh),
                dc16((size_t)stride * bh), ds16((size_t)stride * bh);
            std::vector<int16_t> win((size_t)stride * bh);
            std::vector<std::vector<uint8_t>> r8(
                6, std::vector<uint8_t>((size_t)stride * bh));
            std::vector<std::vector<uint16_t>> r16(
                6, std::vector<uint16_t>((size_t)stride * bh));
            const uint8_t* pr8[6];
            const uint16_t* pr16[6];
            int32_t rstr[6];
            for (size_t i = 0; i < (size_t)stride * bh; ++i) {
                s8[i] = rnd.random();
                s16[i] = (uint16_t)rnd12.random();
                win[i] = (int16_t)(rnd.random() % 65u);
                for (int r = 0; r < 6; ++r) {
                    r8[r][i] = rnd.random();
                    r16[r][i] = (uint16_t)rnd12.random();
                }
            }
            for (int r = 0; r < 6; ++r) {
                pr8[r] = r8[r].data();
                pr16[r] = r16[r].data();
                rstr[r] = stride;
            }
            const uint16_t wrefs[6] = {32, 24, 48, 16, 40, 24};
            const uint16_t wsrc = 72;
            for (uint32_t nr : {1u, 2u, 3u, 4u, 5u, 6u}) {
                svt_mcd_simd_degrain_blk_u8_c(dc8.data(),
                                              stride,
                                              s8.data(),
                                              stride,
                                              pr8,
                                              rstr,
                                              nr,
                                              wsrc,
                                              wrefs,
                                              bw,
                                              bh);
                svt_mcd_simd_degrain_blk_u8(ds8.data(),
                                            stride,
                                            s8.data(),
                                            stride,
                                            pr8,
                                            rstr,
                                            nr,
                                            wsrc,
                                            wrefs,
                                            bw,
                                            bh);
                EXPECT_EQ(dc8, ds8) << "bw=" << bw << " nr=" << nr;
                svt_mcd_simd_degrain_blk_u16_c(dc16.data(),
                                               stride,
                                               s16.data(),
                                               stride,
                                               pr16,
                                               rstr,
                                               nr,
                                               wsrc,
                                               wrefs,
                                               bw,
                                               bh);
                svt_mcd_simd_degrain_blk_u16(ds16.data(),
                                             stride,
                                             s16.data(),
                                             stride,
                                             pr16,
                                             rstr,
                                             nr,
                                             wsrc,
                                             wrefs,
                                             bw,
                                             bh);
                EXPECT_EQ(dc16, ds16) << "bw=" << bw << " nr=" << nr;
            }

            if (bw == 4u || bw == 8u || bw == 16u) {
                std::vector<uint16_t> hs16 = s16;
                hs16[3] = 40000u;  // triggers >= 32768 fallback in u16 vpmaddwd
                                   // kernel
                for (uint32_t nr : {1u, 2u, 3u, 4u, 5u, 6u}) {
                    svt_mcd_simd_degrain_blk_u16_c(dc16.data(),
                                                   stride,
                                                   hs16.data(),
                                                   stride,
                                                   pr16,
                                                   rstr,
                                                   nr,
                                                   wsrc,
                                                   wrefs,
                                                   bw,
                                                   bh);
                    svt_mcd_simd_degrain_blk_u16(ds16.data(),
                                                 stride,
                                                 hs16.data(),
                                                 stride,
                                                 pr16,
                                                 rstr,
                                                 nr,
                                                 wsrc,
                                                 wrefs,
                                                 bw,
                                                 bh);
                    EXPECT_EQ(dc16, ds16) << "high bw=" << bw << " nr=" << nr;
                }
            }

            std::vector<uint16_t> ac8((size_t)stride * bh, 17u),
                as8((size_t)stride * bh, 17u);
            std::vector<uint32_t> ac16((size_t)stride * bh, 17u),
                as16((size_t)stride * bh, 17u);
            svt_mcd_simd_overlap_add_u8_c(ac8.data(),
                                          stride,
                                          s8.data(),
                                          stride,
                                          win.data(),
                                          stride,
                                          bw,
                                          bh);
            svt_mcd_simd_overlap_add_u8(as8.data(),
                                        stride,
                                        s8.data(),
                                        stride,
                                        win.data(),
                                        stride,
                                        bw,
                                        bh);
            EXPECT_EQ(ac8, as8);
            svt_mcd_simd_overlap_add_u16_c(ac16.data(),
                                           stride,
                                           s16.data(),
                                           stride,
                                           win.data(),
                                           stride,
                                           bw,
                                           bh);
            svt_mcd_simd_overlap_add_u16(as16.data(),
                                         stride,
                                         s16.data(),
                                         stride,
                                         win.data(),
                                         stride,
                                         bw,
                                         bh);
            EXPECT_EQ(ac16, as16);

            for (int32_t lim : {-1, 0, 12, 255}) {
                svt_mcd_simd_to_pixels_u8_c(
                    dc8.data(), ac8.data(), s8.data(), bw, 255u, lim);
                svt_mcd_simd_to_pixels_u8(
                    ds8.data(), ac8.data(), s8.data(), bw, 255u, lim);
                EXPECT_EQ(dc8, ds8);
                svt_mcd_simd_to_pixels_u16_c(
                    dc16.data(), ac16.data(), s16.data(), bw, 4095u, lim);
                svt_mcd_simd_to_pixels_u16(
                    ds16.data(), ac16.data(), s16.data(), bw, 4095u, lim);
                EXPECT_EQ(dc16, ds16);
            }
        }

        // 5. mask_merge
        for (uint32_t bd : {8u, 10u, 12u}) {
            for (uint32_t cloc : {0u, 1u, 2u}) {
                PlaneSet src, filt, scalar_out, dispatch_out;
                fill_planes(src, bd, 0x1111u + bd + cloc);
                fill_planes(filt, bd, 0x2222u + bd + cloc);
                fill_planes(scalar_out, bd, 0x3333u);
                fill_planes(dispatch_out, bd, 0x3333u);
                ASSERT_EQ(
                    MCD_SUCCESS,
                    svt_mcd_simd_mask_merge_c(
                        src.p, filt.p, scalar_out.p, 3, 1, 1, bd, true, cloc));
                ASSERT_EQ(MCD_SUCCESS,
                          svt_mcd_simd_mask_merge(src.p,
                                                  filt.p,
                                                  dispatch_out.p,
                                                  3,
                                                  1,
                                                  1,
                                                  bd,
                                                  true,
                                                  cloc));
                for (int p = 0; p < 3; ++p) {
                    EXPECT_EQ(scalar_out.buf[p], dispatch_out.buf[p]);
                }
            }
        }
    }

    svt_aom_setup_common_rtcd_internal(hw_flags);
}

TEST(McDenoisePelRange, SatdU10U10MatchesScalarBitExact) {
    SVTRandom rnd(10, true);
    for (uint32_t w : {4u, 7u, 8u, 12u, 16u, 20u, 32u, 37u, 64u}) {
        for (uint32_t h : {4u, 7u, 8u, 12u, 16u, 32u}) {
            const uint32_t sa = w + 5u;
            const uint32_t sb = w + 7u;
            std::vector<uint16_t> a((size_t)sa * h), b((size_t)sb * h);
            for (uint32_t y = 0; y < h; ++y) {
                for (uint32_t x = 0; x < w; ++x) {
                    a[(size_t)y * sa + x] = (uint16_t)(rnd.random() & 1023u);
                    b[(size_t)y * sb + x] = (uint16_t)(rnd.random() & 1023u);
                }
            }
            const uint64_t ref = svt_mcd_simd_satd_u16u16_c(
                a.data(), (int32_t)sa, b.data(), (int32_t)sb, w, h, 0);
            EXPECT_EQ(
                ref,
                svt_mcd_simd_satd_u10u10(
                    a.data(), (int32_t)sa, b.data(), (int32_t)sb, w, h, 0))
                << w << "x" << h;
            if (ref > 0) {
                EXPECT_EQ(ref,
                          svt_mcd_simd_satd_u10u10(a.data(),
                                                   (int32_t)sa,
                                                   b.data(),
                                                   (int32_t)sb,
                                                   w,
                                                   h,
                                                   ref + 1u));
                EXPECT_GE(svt_mcd_simd_satd_u10u10(a.data(),
                                                   (int32_t)sa,
                                                   b.data(),
                                                   (int32_t)sb,
                                                   w,
                                                   h,
                                                   ref / 2u),
                          ref / 2u);
            }
            // Extreme checkerboard +/-1023 to stress signed int16_t Hadamard
            // range
            for (uint32_t y = 0; y < h; ++y) {
                for (uint32_t x = 0; x < w; ++x) {
                    const bool hi = ((x ^ y) & 1u) != 0u;
                    a[(size_t)y * sa + x] = hi ? 1023u : 0u;
                    b[(size_t)y * sb + x] = hi ? 0u : 1023u;
                }
            }
            EXPECT_EQ(
                svt_mcd_simd_satd_u16u16_c(
                    a.data(), (int32_t)sa, b.data(), (int32_t)sb, w, h, 0),
                svt_mcd_simd_satd_u10u10(
                    a.data(), (int32_t)sa, b.data(), (int32_t)sb, w, h, 0))
                << "extreme " << w << "x" << h;
        }
    }
}

}  // namespace
