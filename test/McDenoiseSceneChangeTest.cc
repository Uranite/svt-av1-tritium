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

/* mcd_scene_change_decision contract matches MVUtensils strict > (sum > th2):
 * 100% disables SCD; 0% needs >=1 block */

#include <stdint.h>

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

/* default cfg 1080p grid (blksize 16, overlap 8): 239*134=32026 blocks; 51% =
 * 16333.26 -> > needs 16334 */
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

}  // namespace
