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

#include <cmath>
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

McdMeResult make_uniform_me(std::vector<McdVector>& vecs, uint32_t w, uint32_t h, uint32_t bs, uint32_t ov,
                            int32_t dx, int32_t dy, uint32_t pel) {
    const uint32_t step = bs - ov;
    const uint32_t nbx  = (w - ov + step - 1u) / step;
    const uint32_t nby  = (h - ov + step - 1u) / step;
    vecs.assign((size_t)nbx * nby, McdVector{dx * (int32_t)pel, dy * (int32_t)pel, 0, 0});
    McdMeResult g{};
    g.blk_w    = bs;
    g.blk_h    = bs;
    g.overlap  = ov;
    g.overlap_v = ov;
    g.pel      = pel;
    g.n_blks_x = nbx;
    g.n_blks_y = nby;
    g.vecs     = vecs.data();
    return g;
}
} // namespace

TEST(McDenoiseSceneChange, R2ScdDetectsDarkHdrCutAndIsSymmetric) {
    const uint32_t        w = 128, h = 64;
    std::vector<uint16_t> a(w * h), b(w * h), a_noisy(w * h);
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            const uint16_t va  = (uint16_t)(64u + ((w - 1u - x) * 180u) / w);
            const uint16_t vb  = (uint16_t)(64u + (y * 180u) / h);
            a[y * w + x]       = va;
            b[y * w + x]       = vb;
            a_noisy[y * w + x] = (uint16_t)(va + (((x * 7u + y * 13u) & 7u)));
        }
    }
    const McdFrame         fa  = make_luma_frame_u16(a, w, h, 10u);
    const McdFrame         fb  = make_luma_frame_u16(b, w, h, 10u);
    const McdFrame         fan = make_luma_frame_u16(a_noisy, w, h, 10u);
    std::vector<McdVector> vecs;
    const McdMeResult      g = make_uniform_me(vecs, w, h, 16u, 8u, 0, 0, 1u);

    EXPECT_FALSE(svt_mcd_r2_is_scene_change(&fa, &fa, &g, 51.0f));
    EXPECT_FALSE(svt_mcd_r2_is_scene_change(&fa, &fan, &g, 51.0f));
    EXPECT_TRUE(svt_mcd_r2_is_scene_change(&fa, &fb, &g, 51.0f));
    EXPECT_TRUE(svt_mcd_r2_is_scene_change(&fb, &fa, &g, 51.0f));
    EXPECT_FALSE(svt_mcd_r2_is_scene_change(&fa, &fb, &g, 100.0f));
}

TEST(McDenoiseSceneChange, R2ScdHandlesLetterboxBlackToSceneAndPan) {
    const uint32_t        w = 128, h = 64, bar = 12;
    std::vector<uint16_t> a(w * h, 64u), b(w * h, 64u), black(w * h, 64u);
    auto                  pat = [](int32_t x, int32_t y) -> uint16_t {
        const int32_t sx = ((x / 4) & 1) ? 450 : 120;
        const int32_t sy = ((y / 6) & 1) ? 80 : 0;
        return (uint16_t)(sx + sy);
    };
    for (uint32_t y = bar; y < h - bar; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            a[y * w + x] = pat((int32_t)x, (int32_t)y);
            b[y * w + x] = pat((int32_t)x + 6, (int32_t)y - 2);
        }
    }
    const McdFrame         fa = make_luma_frame_u16(a, w, h, 10u);
    const McdFrame         fb = make_luma_frame_u16(b, w, h, 10u);
    const McdFrame         fk = make_luma_frame_u16(black, w, h, 10u);
    std::vector<McdVector> vecs0, vecs_pan;
    const McdMeResult      g0  = make_uniform_me(vecs0, w, h, 16u, 8u, 0, 0, 1u);
    const McdMeResult      gp  = make_uniform_me(vecs_pan, w, h, 16u, 8u, -6, 2, 2u);

    EXPECT_TRUE(svt_mcd_r2_is_scene_change(&fk, &fa, &g0, 51.0f));
    EXPECT_TRUE(svt_mcd_r2_is_scene_change(&fa, &fk, &g0, 51.0f));
    EXPECT_FALSE(svt_mcd_r2_is_scene_change(&fk, &fk, &g0, 51.0f));
    EXPECT_FALSE(svt_mcd_r2_is_scene_change(&fa, &fb, &gp, 51.0f));
}

TEST(McDenoiseSceneChange, R2ScdDetectsSameLayoutDifferentEdges) {
    const uint32_t        w = 128, h = 64;
    std::vector<uint16_t> a(w * h), b(w * h);
    for (uint32_t y = 0; y < h; ++y) {
        const double sky_gnd = (y < h / 2u) ? 165.0 : 45.0;
        for (uint32_t x = 0; x < w; ++x) {
            const double tex_a = 35.0 * (((x / 4u) & 1u) ? 1.0 : -1.0) * (((y / 3u) & 1u) ? 1.0 : -1.0);
            const double tex_b = 35.0 * sin((x + y) * 0.55) * cos((x - y) * 0.35);
            const double va    = sky_gnd + tex_a;
            const double vb    = sky_gnd + tex_b;
            a[y * w + x]       = (uint16_t)(va < 0.0 ? 0.0 : (va > 255.0 ? 1023.0 : va * 4.0));
            b[y * w + x]       = (uint16_t)(vb < 0.0 ? 0.0 : (vb > 255.0 ? 1023.0 : vb * 4.0));
        }
    }
    const McdFrame         fa = make_luma_frame_u16(a, w, h, 10u);
    const McdFrame         fb = make_luma_frame_u16(b, w, h, 10u);
    std::vector<McdVector> vecs;
    const McdMeResult      g = make_uniform_me(vecs, w, h, 16u, 8u, 0, 0, 1u);

    EXPECT_TRUE(svt_mcd_r2_is_scene_change(&fa, &fb, &g, 51.0f));
    EXPECT_TRUE(svt_mcd_r2_is_scene_change(&fb, &fa, &g, 51.0f));
}

}  // namespace
