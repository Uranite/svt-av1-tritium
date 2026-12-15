/*
 * Copyright (c) 2026, Simulp
 *
 * This source code is subject to the terms of the BSD 3-Clause Clear License
 * and the Alliance for Open Media Patent License 1.0. If the BSD 3-Clause Clear
 * License was not distributed with this source code in the LICENSE file, you
 * can obtain it at https://www.aomedia.org/license. If the Alliance for Open
 * Media Patent License 1.0 was not distributed with this source code in the
 * PATENTS file, you can obtain it at
 * https://www.aomedia.org/license/patent-license.
 */

/* mcd_scene_change_decision contract matches MVUtensils strict > (sum > th2): 100% disables SCD; 0% needs >=1 block */

#include <stdint.h>
#include <vector>

#include "gtest/gtest.h"

#include "mc_denoise.h"

namespace {

TEST(McDenoiseSceneChange, ZeroThresholdRequiresOneChangedBlock) {
    EXPECT_EQ(0, mcd_scene_change_decision(0, 100, 0));
    EXPECT_EQ(0, mcd_scene_change_decision(0, 1, 0));
    EXPECT_EQ(1, mcd_scene_change_decision(1, 100, 0));
    EXPECT_EQ(1, mcd_scene_change_decision(1, 1, 0));
}

TEST(McDenoiseSceneChange, HundredPercentDisablesSceneChangeDetection) {
    EXPECT_EQ(0, mcd_scene_change_decision(99, 100, 100));
    EXPECT_EQ(0, mcd_scene_change_decision(100, 100, 100));
    EXPECT_EQ(0, mcd_scene_change_decision(0, 1, 100));
    EXPECT_EQ(0, mcd_scene_change_decision(1, 1, 100));
}

TEST(McDenoiseSceneChange, RequiresStrictlyGreaterThanPercentage) {
    EXPECT_EQ(0, mcd_scene_change_decision(51, 100, 51));
    EXPECT_EQ(1, mcd_scene_change_decision(52, 100, 51));

    EXPECT_EQ(0, mcd_scene_change_decision(102, 200, 51));
    EXPECT_EQ(1, mcd_scene_change_decision(103, 200, 51));

    EXPECT_EQ(0, mcd_scene_change_decision(50, 100, 50));
    EXPECT_EQ(1, mcd_scene_change_decision(51, 100, 50));
}

TEST(McDenoiseSceneChange, NonIntegralBoundaryRequiresStrictExceed) {
    // 51% of 3 == 1.53 -> 1 fails, 2 passes
    EXPECT_EQ(0, mcd_scene_change_decision(1, 3, 51));
    EXPECT_EQ(1, mcd_scene_change_decision(2, 3, 51));

    // 1% of 3 == 0.03 -> 1 block suffices
    EXPECT_EQ(1, mcd_scene_change_decision(1, 3, 1));
}

/* default cfg 1080p grid (blksize 16, overlap 8): 239*134=32026 blocks; 51% = 16333.26 -> > needs 16334 */
TEST(McDenoiseSceneChange, DefaultThresholdOn1080pGrid) {
    const uint32_t n = 239u * 134u;
    EXPECT_EQ(0, mcd_scene_change_decision(16333, n, 51));
    EXPECT_EQ(1, mcd_scene_change_decision(16334, n, 51));
}

TEST(McDenoiseSceneChange, EmptyGridIsNotASceneChange) {
    EXPECT_EQ(0, mcd_scene_change_decision(0, 0, 0));
    EXPECT_EQ(0, mcd_scene_change_decision(0, 0, 51));
    EXPECT_EQ(0, mcd_scene_change_decision(0, 0, 100));
}

namespace {
McdFrame make_luma_frame_u16(std::vector<uint16_t>& buf, uint32_t w, uint32_t h, uint32_t bd) {
    McdFrame f{};
    f.num_planes        = 1u;
    f.bitdepth          = bd;
    f.planes[0].w       = w;
    f.planes[0].h       = h;
    f.planes[0].stride  = w;
    f.planes[0].highbd  = true;
    f.planes[0].data    = buf.data();
    return f;
}
} // namespace

TEST(McDenoiseSceneChange, CoarseScdDetectsDarkHdrCutAndIsSymmetric) {
    const uint32_t        w = 96, h = 40;
    std::vector<uint16_t> a(w * h), b(w * h), a_noisy(w * h);
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            // Scene A: dark HDR gradient bright on left, dark on right (10-bit [64..200])
            const uint16_t va = (uint16_t)(64u + ((w - 1u - x) * 136u) / w);
            // Scene B: dark HDR gradient bright on bottom-right, dark on top-left
            const uint16_t vb = (uint16_t)(64u + (y * 120u) / h);
            a[y * w + x]      = va;
            b[y * w + x]      = vb;
            a_noisy[y * w + x] = (uint16_t)(va + (((x * 7u + y * 13u) & 7u)));
        }
    }
    const McdFrame fa  = make_luma_frame_u16(a, w, h, 10u);
    const McdFrame fb  = make_luma_frame_u16(b, w, h, 10u);
    const McdFrame fan = make_luma_frame_u16(a_noisy, w, h, 10u);

    EXPECT_FALSE(svt_mcd_coarse_is_scene_change(&fa, &fa));
    EXPECT_FALSE(svt_mcd_coarse_is_scene_change(&fa, &fan));
    EXPECT_TRUE(svt_mcd_coarse_is_scene_change(&fa, &fb));
    EXPECT_TRUE(svt_mcd_coarse_is_scene_change(&fb, &fa));
}

TEST(McDenoiseSceneChange, CoarseScdHandlesLetterboxAndBlackToScene) {
    const uint32_t        w = 96, h = 60, bar = 12;
    std::vector<uint16_t> a(w * h, 64u), b(w * h, 64u), black(w * h, 64u);
    for (uint32_t y = bar; y < h - bar; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            a[y * w + x] = (uint16_t)(64u + ((x < w / 2u) ? 140u : 10u));
            b[y * w + x] = (uint16_t)(64u + ((y < h / 2u) ? 140u : 10u));
        }
    }
    const McdFrame fa = make_luma_frame_u16(a, w, h, 10u);
    const McdFrame fb = make_luma_frame_u16(b, w, h, 10u);
    const McdFrame fk = make_luma_frame_u16(black, w, h, 10u);

    EXPECT_TRUE(svt_mcd_coarse_is_scene_change(&fa, &fb));
    EXPECT_TRUE(svt_mcd_coarse_is_scene_change(&fk, &fa));
    EXPECT_TRUE(svt_mcd_coarse_is_scene_change(&fa, &fk));
    EXPECT_FALSE(svt_mcd_coarse_is_scene_change(&fk, &fk));
}

TEST(McDenoiseSceneChange, CoarseScdIgnoresFastGlobalCameraPan) {
    const uint32_t        w = 64, h = 36;
    std::vector<uint16_t> a(w * h), b(w * h);
    auto                  pattern = [](int32_t x, int32_t y) -> uint16_t {
        // High-contrast vertical bars + horizontal variation (panning 4 coarse px flips co-located sign)
        const int32_t sx = ((x / 4) & 1) ? 450 : 120;
        const int32_t sy = ((y / 6) & 1) ? 80 : 0;
        return (uint16_t)(sx + sy);
    };
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            a[y * w + x] = pattern((int32_t)x, (int32_t)y);
            b[y * w + x] = pattern((int32_t)x + 4, (int32_t)y - 1);
        }
    }
    const McdFrame fa = make_luma_frame_u16(a, w, h, 10u);
    const McdFrame fb = make_luma_frame_u16(b, w, h, 10u);

    EXPECT_FALSE(svt_mcd_coarse_is_scene_change(&fa, &fb));
    EXPECT_FALSE(svt_mcd_coarse_is_scene_change(&fb, &fa));
}

}  // namespace
