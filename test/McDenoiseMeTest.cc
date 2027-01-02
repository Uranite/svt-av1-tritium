/*
 * Copyright (c) 2026, Uranite
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "gtest/gtest.h"

extern "C" {
#include "mc_denoise.h"
#include "mc_denoise_internal.h"
#include "common_dsp_rtcd.h"
}

namespace {

static EbCpuFlags mcd_test_hw_cpu_flags() {
#if defined(ARCH_X86_64) || defined(ARCH_AARCH64)
    return svt_aom_get_cpu_flags_to_use();
#else
    return 0;
#endif
}

static uint32_t lcg_next(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

struct PaddedFrame {
    uint32_t w, h, bitdepth, hpad, vpad;
    bool highbd;
    std::vector<uint8_t> buf[3];
    McdFrame fr;
    McdPyramid* pyr = nullptr;
    McdPelSet* pel = nullptr;

    PaddedFrame(uint32_t w_, uint32_t h_, uint32_t bd_, uint32_t hpad_,
                uint32_t vpad_)
        : w(w_),
          h(h_),
          bitdepth(bd_),
          hpad(hpad_),
          vpad(vpad_),
          highbd(bd_ > 8u) {
        std::memset(&fr, 0, sizeof(fr));
        fr.num_planes = 3;
        fr.x_ss = 1;
        fr.y_ss = 1;
        fr.bitdepth = bitdepth;
        fr.prefiltered = true;

        const size_t esz = highbd ? 2u : 1u;
        for (uint32_t p = 0; p < 3; ++p) {
            const uint32_t pw = p ? (w >> 1) : w;
            const uint32_t ph = p ? (h >> 1) : h;
            const uint32_t stride = ((pw + 2u * hpad) + 15u) & ~15u;
            buf[p].assign((size_t)stride * (ph + 2u * vpad) * esz, 0);
            McdPlane pl;
            pl.w = pw;
            pl.h = ph;
            pl.stride = stride;
            pl.highbd = highbd;
            pl.data = buf[p].data() + ((size_t)vpad * stride + hpad) * esz;
            fr.planes[p] = pl;
            fr.fplanes[p] = pl;
        }
    }

    ~PaddedFrame() {
        svt_mcd_pyramid_destroy(&pyr);
        svt_mcd_pelset_destroy(&pel);
    }

    void replicate_margins() {
        const size_t esz = highbd ? 2u : 1u;
        for (uint32_t p = 0; p < 3; ++p) {
            const McdPlane& pl = fr.fplanes[p];
            uint8_t* vis = static_cast<uint8_t*>(pl.data);
            for (uint32_t y = 0; y < pl.h; ++y) {
                uint8_t* row = vis + (size_t)y * pl.stride * esz;
                if (highbd) {
                    uint16_t* r16 = reinterpret_cast<uint16_t*>(row);
                    uint16_t f = r16[0];
                    uint16_t l = r16[pl.w - 1];
                    for (uint32_t x = 1; x <= hpad; ++x) {
                        r16[-(int32_t)x] = f;
                        r16[pl.w - 1 + x] = l;
                    }
                } else {
                    std::memset(row - hpad, row[0], hpad);
                    std::memset(row + pl.w, row[pl.w - 1], hpad);
                }
            }
            uint8_t* base = vis - ((size_t)vpad * pl.stride + hpad) * esz;
            const size_t rowb = (size_t)(pl.w + 2u * hpad) * esz;
            const uint8_t* f0 = vis - (size_t)hpad * esz;
            const uint8_t* fl =
                vis + (size_t)(pl.h - 1) * pl.stride * esz - (size_t)hpad * esz;
            for (uint32_t y = 0; y < vpad; ++y) {
                std::memcpy(base + (size_t)y * pl.stride * esz, f0, rowb);
                std::memcpy(const_cast<uint8_t*>(fl) +
                                (size_t)(y + 1) * pl.stride * esz,
                            fl,
                            rowb);
            }
        }
    }

    void fill_shifted_texture(double shift_x, double shift_y) {
        const double maxv = static_cast<double>((1u << bitdepth) - 1u);
        for (uint32_t p = 0; p < 3; ++p) {
            const McdPlane& pl = fr.fplanes[p];
            const double sx = p ? shift_x * 0.5 : shift_x;
            const double sy = p ? shift_y * 0.5 : shift_y;
            for (uint32_t y = 0; y < pl.h; ++y) {
                for (uint32_t x = 0; x < pl.w; ++x) {
                    const double fx = (double)x + sx;
                    const double fy = (double)y + sy;
                    double v = 0.5 +
                               0.22 * std::sin(fx * 0.21 + 0.3) *
                                   std::cos(fy * 0.17 - 0.5) +
                               0.15 * std::sin((fx * 0.37 + fy * 0.29)) +
                               0.10 * std::cos((fx * 0.53 - fy * 0.41));
                    if (v < 0.0)
                        v = 0.0;
                    if (v > 1.0)
                        v = 1.0;
                    uint32_t iv = static_cast<uint32_t>(v * maxv + 0.5);
                    if (highbd) {
                        static_cast<uint16_t*>(
                            pl.data)[(size_t)y * pl.stride + x] =
                            static_cast<uint16_t>(iv);
                    } else {
                        static_cast<uint8_t*>(
                            pl.data)[(size_t)y * pl.stride + x] =
                            static_cast<uint8_t>(iv);
                    }
                }
            }
        }
        replicate_margins();
    }

    void build_caches(uint32_t pel_val = 2, int32_t sharp = 2,
                      int32_t rfilter = 2) {
        svt_mcd_pyramid_destroy(&pyr);
        svt_mcd_pelset_destroy(&pel);
        ASSERT_EQ(svt_mcd_pyramid_create_ex(
                      fr.fplanes, 3, hpad, vpad, 12, rfilter, &pyr),
                  MCD_SUCCESS);
        ASSERT_EQ(svt_mcd_pelset_create_ex(fr.fplanes,
                                           3,
                                           bitdepth,
                                           hpad,
                                           vpad,
                                           pel_val,
                                           sharp,
                                           &fr.fplanes[0],
                                           &pel),
                  MCD_SUCCESS);
        fr.pyr = pyr;
        fr.pyr_valid = true;
        fr.me_pel = pel;
        fr.me_pel_valid = true;
    }
};

struct RtcdGuard {
    RtcdGuard() {
        svt_aom_setup_common_rtcd_internal(mcd_test_hw_cpu_flags());
    }
    ~RtcdGuard() {
        svt_aom_setup_common_rtcd_internal(mcd_test_hw_cpu_flags());
    }
};

TEST(McDenoiseMeTest, SadAndSatdAvx2MatchesScalarExact) {
    RtcdGuard guard;

    const uint32_t dims[][2] = {
        {4, 4},
        {8, 4},
        {8, 8},
        {16, 2},
        {16, 8},
        {16, 16},
        {32, 16},
        {32, 32},
        {64, 32},
        {64, 64},
        {128, 128},
    };

    uint32_t seed = 0x13579BDFu;
    std::vector<uint8_t> a8(256 * 130), b8(256 * 130);
    std::vector<uint16_t> a16(256 * 130), b16(256 * 130);

    for (size_t i = 0; i < a8.size(); ++i) {
        a8[i] = static_cast<uint8_t>(lcg_next(seed) >> 24);
        b8[i] = static_cast<uint8_t>(lcg_next(seed) >> 24);
        a16[i] = static_cast<uint16_t>(lcg_next(seed) >> 16);
        b16[i] = static_cast<uint16_t>(lcg_next(seed) >> 16);
    }

    for (const auto& d : dims) {
        const uint32_t w = d[0];
        const uint32_t h = d[1];
        const int32_t cs = (int32_t)w + 17;
        const int32_t rs = (int32_t)w + 23;

        svt_aom_setup_common_rtcd_internal(0);
        const uint64_t sad8_c =
            svt_mcd_simd_sad_u8u8(a8.data(), cs, b8.data(), rs, w, h, 0);
        const uint64_t sad16_c =
            svt_mcd_simd_sad_u16u16(a16.data(), cs, b16.data(), rs, w, h, 0);

        svt_aom_setup_common_rtcd_internal(mcd_test_hw_cpu_flags());
        const uint64_t sad8_a =
            svt_mcd_simd_sad_u8u8(a8.data(), cs, b8.data(), rs, w, h, 0);
        const uint64_t sad16_a =
            svt_mcd_simd_sad_u16u16(a16.data(), cs, b16.data(), rs, w, h, 0);
        EXPECT_EQ(sad8_a, sad8_c) << "sad_u8u8 " << w << "x" << h;
        EXPECT_EQ(sad16_a, sad16_c) << "sad_u16u16 " << w << "x" << h;

        if (sad8_c > 10) {
            EXPECT_GE(svt_mcd_simd_sad_u8u8(
                          a8.data(), cs, b8.data(), rs, w, h, sad8_c / 2),
                      sad8_c / 2);
            EXPECT_EQ(svt_mcd_simd_sad_u8u8(
                          a8.data(), cs, b8.data(), rs, w, h, sad8_c + 1),
                      sad8_c);
        }
        if (sad16_c > 10) {
            EXPECT_GE(svt_mcd_simd_sad_u16u16(
                          a16.data(), cs, b16.data(), rs, w, h, sad16_c / 2),
                      sad16_c / 2);
            EXPECT_EQ(svt_mcd_simd_sad_u16u16(
                          a16.data(), cs, b16.data(), rs, w, h, sad16_c + 1),
                      sad16_c);
        }

        if ((w % 4u) == 0 && (h % 4u) == 0) {
            std::vector<uint16_t> a12(a16.size()), b12(b16.size());
            for (size_t i = 0; i < a12.size(); ++i) {
                a12[i] = a16[i] & 0x0FFFu;
                b12[i] = b16[i] & 0x0FFFu;
            }
            svt_aom_setup_common_rtcd_internal(0);
            const uint64_t satd8_c =
                svt_mcd_simd_satd_u8u8(a8.data(), cs, b8.data(), rs, w, h, 0);
            const uint64_t satd12_c = svt_mcd_simd_satd_u16u16(
                a12.data(), cs, b12.data(), rs, w, h, 0);

            svt_aom_setup_common_rtcd_internal(mcd_test_hw_cpu_flags());
            const uint64_t satd8_a =
                svt_mcd_simd_satd_u8u8(a8.data(), cs, b8.data(), rs, w, h, 0);
            const uint64_t satd12_a = svt_mcd_simd_satd_u16u16(
                a12.data(), cs, b12.data(), rs, w, h, 0);
            EXPECT_EQ(satd8_a, satd8_c) << "satd_u8u8 " << w << "x" << h;
            EXPECT_EQ(satd12_a, satd12_c) << "satd_u16u16 " << w << "x" << h;
        }
    }
}

TEST(McDenoiseMeTest, SyntheticTranslationAllSearchModesAndPel) {
    RtcdGuard guard;
    const uint32_t W = 128, H = 96;

    for (int st = 0; st <= 5; ++st) {
        const double sx = (st == MCD_SEARCH_VERTICAL) ? 0.0 : 3.5;
        const double sy = (st == MCD_SEARCH_HORIZONTAL) ? 0.0 : -2.5;

        PaddedFrame cur(W, H, 8, 64, 64);
        PaddedFrame ref(W, H, 8, 64, 64);
        cur.fill_shifted_texture(0.0, 0.0);
        ref.fill_shifted_texture(-sx,
                                 -sy); /* ref(x + sx, y + sy) == cur(x, y) */
        cur.build_caches(2, 2, 2);
        ref.build_caches(2, 2, 2);

        McdPipelineConfig pipe;
        svt_mcd_pipeline_set_defaults(&pipe);
        pipe.analyse.blksize = 16;
        pipe.analyse.blksizev = 16;
        pipe.analyse.overlap = 8;
        pipe.analyse.overlapv = 8;
        pipe.analyse.overlap_explicit = true;
        pipe.analyse.search = st;
        pipe.analyse.searchparam = 4;
        pipe.analyse.pelsearch = 4;
        pipe.analyse.satd = (st & 1) != 0;
        pipe.analyse.trymany = st % 3;
        pipe.analyse.meander = (st % 2) == 0;

        McdMeResult* res = nullptr;
        ASSERT_EQ(svt_mcd_me_analyze_cfg(&cur.fr,
                                         &ref.fr,
                                         1,
                                         &pipe.analyse,
                                         &pipe.degrain,
                                         nullptr,
                                         &res),
                  MCD_SUCCESS);
        ASSERT_NE(res, nullptr);
        EXPECT_FALSE(res->scene_change);

        // interior block median MV == (sx*2,sy*2) within 1 half-pel
        const int32_t exp_x = static_cast<int32_t>(std::lround(sx * 2.0));
        const int32_t exp_y = static_cast<int32_t>(std::lround(sy * 2.0));
        uint32_t ok = 0, tot = 0;
        for (uint32_t by = 2; by + 2 < res->n_blks_y; ++by) {
            for (uint32_t bx = 2; bx + 2 < res->n_blks_x; ++bx) {
                const McdVector& v = res->vecs[by * res->n_blks_x + bx];
                if (std::abs(v.x - exp_x) <= 1 && std::abs(v.y - exp_y) <= 1) {
                    ok++;
                }
                tot++;
            }
        }
        EXPECT_GT(ok * 10u, tot * 8u)
            << "search=" << st << " ok=" << ok << "/" << tot;
        svt_mcd_me_result_free(&res);
    }

    {
        const uint32_t W2 = 100, H2 = 76;
        const double sx = 2.25, sy = -1.75;
        PaddedFrame cur(W2, H2, 10, 80, 80);
        PaddedFrame ref(W2, H2, 10, 80, 80);
        cur.fill_shifted_texture(0.0, 0.0);
        ref.fill_shifted_texture(-sx, -sy);
        cur.build_caches(4, 2, 2);
        ref.build_caches(4, 2, 2);

        McdPipelineConfig pipe;
        svt_mcd_pipeline_set_defaults(&pipe);
        pipe.analyse.blksize = 32;
        pipe.analyse.blksizev = 32;
        pipe.analyse.overlap = 16;
        pipe.analyse.overlapv = 16;
        pipe.analyse.overlap_explicit = true;
        pipe.analyse.search = MCD_SEARCH_EXHAUSTIVE;
        pipe.analyse.searchparam = 3;

        McdMeResult* res = nullptr;
        ASSERT_EQ(svt_mcd_me_analyze_cfg(&cur.fr,
                                         &ref.fr,
                                         1,
                                         &pipe.analyse,
                                         &pipe.degrain,
                                         nullptr,
                                         &res),
                  MCD_SUCCESS);
        EXPECT_EQ(res->pel, 4u);

        McdRecalcCfg rc1 = {};
        rc1.thsad = 0; /* force refine every block */
        rc1.smooth = true;
        rc1.blksize = 16;
        rc1.blksizev = 16;
        rc1.overlap = 8;
        rc1.overlapv = 8;
        rc1.overlap_explicit = true;
        rc1.search = MCD_SEARCH_EXHAUSTIVE;
        rc1.searchparam = 3;
        rc1.mvlambda = 1000;
        rc1.chroma = true;
        rc1.pnew = 25;
        rc1.meander = true;
        rc1.satd = true;
        ASSERT_EQ(svt_mcd_me_recalculate_cfg(
                      &cur.fr, &ref.fr, &rc1, &pipe.degrain, nullptr, res),
                  MCD_SUCCESS);
        EXPECT_EQ(res->blk_w, 16u);
        EXPECT_EQ(res->blk_h, 16u);
        EXPECT_EQ(res->pel, 4u);

        McdRecalcCfg rc2 = rc1;
        rc2.smooth = false;
        rc2.blksize = 8;
        rc2.blksizev = 8;
        rc2.overlap = 4;
        rc2.overlapv = 4;
        rc2.satd = false;
        ASSERT_EQ(svt_mcd_me_recalculate_cfg(
                      &cur.fr, &ref.fr, &rc2, &pipe.degrain, nullptr, res),
                  MCD_SUCCESS);
        EXPECT_EQ(res->blk_w, 8u);

        const int32_t exp_x = static_cast<int32_t>(std::lround(sx * 4.0));
        const int32_t exp_y = static_cast<int32_t>(std::lround(sy * 4.0));
        uint32_t ok = 0, tot = 0;
        for (uint32_t by = 3; by + 3 < res->n_blks_y; ++by) {
            for (uint32_t bx = 3; bx + 3 < res->n_blks_x; ++bx) {
                const McdVector& v = res->vecs[by * res->n_blks_x + bx];
                if (std::abs(v.x - exp_x) <= 1 && std::abs(v.y - exp_y) <= 1) {
                    ok++;
                }
                tot++;
            }
        }
        EXPECT_GT(ok * 10u, tot * 8u) << "qpel recalc ok=" << ok << "/" << tot;
        svt_mcd_me_result_free(&res);
    }
}

TEST(McDenoiseMeTest, AnalyseAndRecalcAvx2MatchesScalarBitExact) {
    RtcdGuard guard;

    for (uint32_t bd : {8u, 10u}) {
        PaddedFrame cur(112, 84, bd, 80, 80);
        PaddedFrame ref(112, 84, bd, 80, 80);
        cur.fill_shifted_texture(0.0, 0.0);
        ref.fill_shifted_texture(-2.5, 1.5);
        cur.build_caches(2, 2, 2);
        ref.build_caches(2, 2, 2);

        McdPipelineConfig pipe;
        svt_mcd_pipeline_set_defaults(&pipe);
        pipe.analyse.blksize = 32;
        pipe.analyse.blksizev = 32;
        pipe.analyse.overlap = 16;
        pipe.analyse.overlapv = 16;
        pipe.analyse.overlap_explicit = true;
        pipe.analyse.search = MCD_SEARCH_EXHAUSTIVE;
        pipe.analyse.searchparam = 3;

        McdRecalcCfg rc = {};
        rc.thsad = 200;
        rc.smooth = true;
        rc.blksize = 16;
        rc.blksizev = 16;
        rc.overlap = 8;
        rc.overlapv = 8;
        rc.overlap_explicit = true;
        rc.search = MCD_SEARCH_EXHAUSTIVE;
        rc.searchparam = 3;
        rc.mvlambda = 1000;
        rc.chroma = true;
        rc.pnew = 25;
        rc.meander = true;
        rc.satd = true;

        svt_aom_setup_common_rtcd_internal(0);
        McdMeResult* res_c = nullptr;
        ASSERT_EQ(svt_mcd_me_analyze_cfg(&cur.fr,
                                         &ref.fr,
                                         1,
                                         &pipe.analyse,
                                         &pipe.degrain,
                                         nullptr,
                                         &res_c),
                  MCD_SUCCESS);
        ASSERT_EQ(svt_mcd_me_recalculate_cfg(
                      &cur.fr, &ref.fr, &rc, &pipe.degrain, nullptr, res_c),
                  MCD_SUCCESS);

        svt_aom_setup_common_rtcd_internal(mcd_test_hw_cpu_flags());
        McdMeResult* res_a = nullptr;
        ASSERT_EQ(svt_mcd_me_analyze_cfg(&cur.fr,
                                         &ref.fr,
                                         1,
                                         &pipe.analyse,
                                         &pipe.degrain,
                                         nullptr,
                                         &res_a),
                  MCD_SUCCESS);
        ASSERT_EQ(svt_mcd_me_recalculate_cfg(
                      &cur.fr, &ref.fr, &rc, &pipe.degrain, nullptr, res_a),
                  MCD_SUCCESS);

        ASSERT_EQ(res_a->n_blks_x, res_c->n_blks_x);
        ASSERT_EQ(res_a->n_blks_y, res_c->n_blks_y);
        EXPECT_EQ(res_a->scene_change, res_c->scene_change);
        const uint32_t n = res_a->n_blks_x * res_a->n_blks_y;
        for (uint32_t i = 0; i < n; ++i) {
            ASSERT_EQ(res_a->vecs[i].x, res_c->vecs[i].x)
                << "bd=" << bd << " blk=" << i;
            ASSERT_EQ(res_a->vecs[i].y, res_c->vecs[i].y)
                << "bd=" << bd << " blk=" << i;
            ASSERT_EQ(res_a->vecs[i].sad, res_c->vecs[i].sad)
                << "bd=" << bd << " blk=" << i;
            ASSERT_EQ(res_a->vecs[i].sad_norm, res_c->vecs[i].sad_norm)
                << "bd=" << bd << " blk=" << i;
        }
        svt_mcd_me_result_free(&res_c);
        svt_mcd_me_result_free(&res_a);
    }
}

TEST(McDenoiseMeTest, EnforcesSymmetricHpadVpadSearchBounds) {
    RtcdGuard guard;
    const uint32_t W = 64, H = 64;
    const uint32_t hpad = 16, vpad = 16;

    std::vector<uint8_t> cur_y(W * H, 16), ref_y(W * H, 200);
    // High-contrast vertical stripe shifted +24px right (outside +hpad=16) so
    // an unconstrained search would reach +24
    for (uint32_t y = 0; y < H; ++y) {
        for (uint32_t x = 0; x < 16; ++x) {
            cur_y[y * W + x] = 240;
            ref_y[y * W + x + 24] = 240;
        }
    }

    auto make_frame = [&](const std::vector<uint8_t>& y_data,
                          McdFrame* out_fr,
                          std::vector<uint8_t>* buf,
                          McdPyramid** out_pyr,
                          McdPelSet** out_pel) {
        std::memset(out_fr, 0, sizeof(*out_fr));
        out_fr->num_planes = 1;
        out_fr->bitdepth = 8;
        const uint32_t stride = W + 2u * hpad;
        buf->assign((size_t)stride * (H + 2u * vpad), 0);
        for (uint32_t y = 0; y < H; ++y) {
            std::memcpy(buf->data() + (size_t)(vpad + y) * stride + hpad,
                        y_data.data() + (size_t)y * W,
                        W);
        }
        McdPlane pl{
            W, H, stride, false, buf->data() + (size_t)vpad * stride + hpad};
        out_fr->planes[0] = out_fr->fplanes[0] = pl;
        out_fr->prefiltered = true;
        ASSERT_EQ(svt_mcd_pyramid_create_mvu(
                      &pl, 1, 0, 0, 16, 16, hpad, vpad, 12, 1, out_pyr),
                  MCD_SUCCESS);
        ASSERT_EQ(svt_mcd_pelset_create_mvu(
                      &pl, 1, 0, 0, 8, hpad, vpad, 2, 2, &pl, out_pel),
                  MCD_SUCCESS);
        out_fr->pyr = *out_pyr;
        out_fr->pyr_valid = true;
        out_fr->me_pel = *out_pel;
        out_fr->me_pel_valid = true;
    };

    McdFrame cur_fr, ref_fr;
    std::vector<uint8_t> cur_buf, ref_buf;
    McdPyramid* cur_pyr = nullptr;
    McdPyramid* ref_pyr = nullptr;
    McdPelSet* cur_pel = nullptr;
    McdPelSet* ref_pel = nullptr;
    make_frame(cur_y, &cur_fr, &cur_buf, &cur_pyr, &cur_pel);
    make_frame(ref_y, &ref_fr, &ref_buf, &ref_pyr, &ref_pel);

    McdPipelineConfig pipe;
    svt_mcd_pipeline_set_defaults(&pipe);
    pipe.super_search.chroma = false;
    pipe.analyse.chroma = false;
    pipe.analyse.blksize = 16;
    pipe.analyse.blksizev = 16;
    pipe.analyse.overlap = 0;
    pipe.analyse.overlapv = 0;
    pipe.analyse.overlap_explicit = true;
    pipe.analyse.search = MCD_SEARCH_EXHAUSTIVE;
    pipe.analyse.searchparam = 16;

    McdMeResult* res = nullptr;
    ASSERT_EQ(
        svt_mcd_me_analyze_cfg(
            &cur_fr, &ref_fr, 1, &pipe.analyse, &pipe.degrain, nullptr, &res),
        MCD_SUCCESS);
    ASSERT_NE(res, nullptr);
    const uint32_t n = res->n_blks_x * res->n_blks_y;
    for (uint32_t by = 0; by < res->n_blks_y; ++by) {
        const int32_t y0 = (int32_t)by * 16;
        const int32_t dy_min = -((y0 + (int32_t)vpad) * 2);
        const int32_t dy_max = ((int32_t)H + (int32_t)vpad - y0 - 16) * 2;
        for (uint32_t bx = 0; bx < res->n_blks_x; ++bx) {
            const int32_t x0 = (int32_t)bx * 16;
            const int32_t dx_min = -((x0 + (int32_t)hpad) * 2);
            const int32_t dx_max = ((int32_t)W + (int32_t)hpad - x0 - 16) * 2;
            const McdVector& v = res->vecs[by * res->n_blks_x + bx];
            EXPECT_GE(v.x, dx_min);
            EXPECT_LE(v.x, dx_max);
            EXPECT_GE(v.y, dy_min);
            EXPECT_LE(v.y, dy_max);
        }
    }
    EXPECT_GT(n, 0u);

    svt_mcd_me_result_free(&res);
    svt_mcd_pyramid_destroy(&cur_pyr);
    svt_mcd_pyramid_destroy(&ref_pyr);
    svt_mcd_pelset_destroy(&cur_pel);
    svt_mcd_pelset_destroy(&ref_pel);
}

TEST(McDenoiseMeTest,
     CoarseGridUsesAlignedDimensionNotRoundedUpPyramidAndMatchesSimd) {
    RtcdGuard guard;
    // 240x136 -> L1=120x68, L2=60x34, L3=30x18 (PlaneDimensionLuma rounds
    // 34/2+1=18 vs 136>>3=17). With blksize=16, overlap=8, step=8 at L3:
    // (17-8)/8=1 vs (18-8)/8=1; at 240x192 vs 240x184: Use 240x194 (h_b=200: L3
    // h=25->(25-8)/8=2 vs PlaneDimensionLuma 200->100->50->26->(26-8)/8=2; try
    // 240x138 -> h_b=144, L3 h_b>>3=18, PlaneDimensionLuma 144->72->36->18; try
    // 240x150 -> h_b=152, L3 h_b>>3=19 -> (19-8)/8=1 vs PlaneDimensionLuma
    // 152->76->38->20 -> (20-8)/8=1; try 240x190 -> h_b=192: 192->96->48->24,
    // L4 12; try 240x182 -> h_b=184 -> L1=92, L2=46, L3=24 (PlaneDimensionLuma:
    // (46/2+1)=24 vs h_b>>3=23 -> (24-8)/8=2 vs (23-8)/8=1)!
    const uint32_t W = 240, H = 182;
    PaddedFrame cur(W, H, 8, 16, 16), ref(W, H, 8, 16, 16);
    cur.fill_shifted_texture(0.0, 0.0);
    ref.fill_shifted_texture(2.5, -1.5);
    cur.build_caches(2, 2, 1);
    ref.build_caches(2, 2, 1);

    McdPipelineConfig pipe;
    svt_mcd_pipeline_set_defaults(&pipe);
    pipe.analyse.blksize = 16;
    pipe.analyse.blksizev = 16;
    pipe.analyse.overlap = 8;
    pipe.analyse.overlapv = 8;
    pipe.analyse.overlap_explicit = true;

    McdMeResult *res_simd = nullptr, *res_c = nullptr;
    ASSERT_EQ(svt_mcd_me_analyze_cfg(&cur.fr,
                                     &ref.fr,
                                     1,
                                     &pipe.analyse,
                                     &pipe.degrain,
                                     nullptr,
                                     &res_simd),
              MCD_SUCCESS);
    svt_aom_setup_common_rtcd_internal(0);
    ASSERT_EQ(
        svt_mcd_me_analyze_cfg(
            &cur.fr, &ref.fr, 1, &pipe.analyse, &pipe.degrain, nullptr, &res_c),
        MCD_SUCCESS);
    svt_aom_setup_common_rtcd_internal(mcd_test_hw_cpu_flags());

    ASSERT_EQ(res_simd->n_blks_x, res_c->n_blks_x);
    ASSERT_EQ(res_simd->n_blks_y, res_c->n_blks_y);
    const uint32_t n = res_simd->n_blks_x * res_simd->n_blks_y;
    for (uint32_t i = 0; i < n; ++i) {
        EXPECT_EQ(res_simd->vecs[i].x, res_c->vecs[i].x);
        EXPECT_EQ(res_simd->vecs[i].y, res_c->vecs[i].y);
        EXPECT_EQ(res_simd->vecs[i].sad, res_c->vecs[i].sad);
    }
    svt_mcd_me_result_free(&res_simd);
    svt_mcd_me_result_free(&res_c);
}

TEST(McDenoiseMeTest,
     NonSquareBlksizeWithoutExplicitOverlapAndZeroOverlapVWork) {
    RtcdGuard guard;
    const uint32_t W = 64, H = 48;
    PaddedFrame cur(W, H, 8, 16, 16), ref(W, H, 8, 16, 16);
    cur.fill_shifted_texture(0.0, 0.0);
    ref.fill_shifted_texture(1.0, 0.5);
    cur.build_caches(2, 2, 1);
    ref.build_caches(2, 2, 1);

    McdPipelineConfig pipe;
    svt_mcd_pipeline_set_defaults(&pipe);
    char err[256] = {0};
    ASSERT_EQ(svt_mcd_chain_parse("analyse(blksize=16|8);recalc(blksize=8|4)",
                                  &pipe,
                                  err,
                                  sizeof(err)),
              EB_ErrorNone)
        << err;
    EXPECT_FALSE(pipe.analyse.overlap_explicit);
    EXPECT_EQ(pipe.analyse.overlap, 8);
    EXPECT_EQ(pipe.analyse.overlapv, 4);
    EXPECT_EQ(pipe.recalc[0].overlap, 4);
    EXPECT_EQ(pipe.recalc[0].overlapv, 2);

    McdMeResult* res = nullptr;
    ASSERT_EQ(
        svt_mcd_me_analyze_cfg(
            &cur.fr, &ref.fr, 1, &pipe.analyse, &pipe.degrain, nullptr, &res),
        MCD_SUCCESS);
    EXPECT_EQ(res->blk_w, 16u);
    EXPECT_EQ(res->blk_h, 8u);
    EXPECT_EQ(res->overlap, 8u);
    EXPECT_EQ(res->overlap_v, 4u);
    ASSERT_EQ(
        svt_mcd_me_recalculate_cfg(
            &cur.fr, &ref.fr, &pipe.recalc[0], &pipe.degrain, nullptr, res),
        MCD_SUCCESS);
    EXPECT_EQ(res->blk_w, 8u);
    EXPECT_EQ(res->blk_h, 4u);
    EXPECT_EQ(res->overlap, 4u);
    EXPECT_EQ(res->overlap_v, 2u);
    svt_mcd_me_result_free(&res);

    // Asymmetric overlap > 0 horizontal, overlapv == 0 vertical through analyse
    // + degrain
    svt_mcd_pipeline_set_defaults(&pipe);
    ASSERT_EQ(svt_mcd_chain_parse(
                  "analyse(blksize=16,overlap=8|0)", &pipe, err, sizeof(err)),
              EB_ErrorNone)
        << err;
    EXPECT_EQ(pipe.analyse.overlap, 8);
    EXPECT_EQ(pipe.analyse.overlapv, 0);
    ASSERT_EQ(
        svt_mcd_me_analyze_cfg(
            &cur.fr, &ref.fr, 1, &pipe.analyse, &pipe.degrain, nullptr, &res),
        MCD_SUCCESS);
    EXPECT_EQ(res->overlap, 8u);
    EXPECT_EQ(res->overlap_v, 0u);

    std::vector<uint8_t> out_y(W * H), out_u((W / 2) * (H / 2)),
        out_v((W / 2) * (H / 2));
    McdPlane dst[3] = {
        {W, H, W, false, out_y.data()},
        {W / 2, H / 2, W / 2, false, out_u.data()},
        {W / 2, H / 2, W / 2, false, out_v.data()},
    };
    ref.fr.pel = ref.pel;
    ref.fr.pel_valid = true;
    const McdFrame* refs[1] = {&ref.fr};
    const McdMeResult* results[1] = {res};
    const int32_t deltas[1] = {1};
    ASSERT_EQ(svt_mcd_degrain_frame_cfg(
                  &cur.fr, refs, results, deltas, 1, &pipe.degrain, dst),
              MCD_SUCCESS);
    svt_mcd_me_result_free(&res);
}

TEST(McDenoiseMeTest,
     ParallelRecalcAndInvertAndRefineMatchSerialAndSimdParity) {
    RtcdGuard guard;
    const uint32_t W = 320, H = 288;
    const double sx = 2.5, sy = -1.5;

    PaddedFrame cur(W, H, 8, 32, 32);
    PaddedFrame ref(W, H, 8, 32, 32);
    cur.fill_shifted_texture(0.0, 0.0);
    ref.fill_shifted_texture(-sx, -sy); /* ref(x + sx, y + sy) == cur(x, y) */
    cur.build_caches(2, 2, 1);
    ref.build_caches(2, 2, 1);

    McdPool* pool = nullptr;
    McdBufPool* bp = nullptr;
    ASSERT_EQ(svt_mcd_pool_create(4u, &pool), MCD_SUCCESS);
    ASSERT_EQ(svt_mcd_buf_pool_create(32ull * 1024ull * 1024ull, &bp),
              MCD_SUCCESS);

    McdPipelineConfig pipe;
    svt_mcd_pipeline_set_defaults(&pipe);
    pipe.analyse.blksize = 16;
    pipe.analyse.blksizev = 16;
    pipe.analyse.overlap = 8;
    pipe.analyse.overlapv = 8;
    pipe.analyse.overlap_explicit = true;
    pipe.analyse.satd = true;
    pipe.analyse.mvlambda = 100;

    McdRecalcCfg rcfg{};
    rcfg.thsad = 200;
    rcfg.smooth = true;
    rcfg.blksize = 8;
    rcfg.blksizev = 8;
    rcfg.overlap = 4;
    rcfg.overlapv = 4;
    rcfg.overlap_explicit = true;
    rcfg.search = MCD_SEARCH_HEX2;
    rcfg.searchparam = 2;
    rcfg.mvlambda = 100;
    rcfg.chroma = true;
    rcfg.pnew = 25;
    rcfg.meander = true;
    rcfg.satd = true;

    McdMeResult *rec_ser = nullptr, *rec_par = nullptr, *rec_c = nullptr;
    ASSERT_EQ(svt_mcd_me_analyze_fast_ex(&cur.fr,
                                         &ref.fr,
                                         1,
                                         &pipe.analyse,
                                         &pipe.degrain,
                                         true,
                                         nullptr,
                                         bp,
                                         nullptr,
                                         &rec_ser),
              MCD_SUCCESS);
    ASSERT_EQ(svt_mcd_me_analyze_fast_ex(&cur.fr,
                                         &ref.fr,
                                         1,
                                         &pipe.analyse,
                                         &pipe.degrain,
                                         true,
                                         nullptr,
                                         bp,
                                         pool,
                                         &rec_par),
              MCD_SUCCESS);
    ASSERT_EQ(svt_mcd_me_recalculate_cfg_ex(&cur.fr,
                                            &ref.fr,
                                            &rcfg,
                                            &pipe.degrain,
                                            true,
                                            nullptr,
                                            nullptr,
                                            rec_ser),
              MCD_SUCCESS);
    ASSERT_EQ(svt_mcd_me_recalculate_cfg_ex(&cur.fr,
                                            &ref.fr,
                                            &rcfg,
                                            &pipe.degrain,
                                            true,
                                            nullptr,
                                            pool,
                                            rec_par),
              MCD_SUCCESS);

    ASSERT_EQ(rec_ser->n_blks_x, rec_par->n_blks_x);
    ASSERT_EQ(rec_ser->n_blks_y, rec_par->n_blks_y);
    const uint32_t n_rec = rec_ser->n_blks_x * rec_ser->n_blks_y;
    for (uint32_t i = 0; i < n_rec; ++i) {
        EXPECT_EQ(rec_ser->vecs[i].x, rec_par->vecs[i].x);
        EXPECT_EQ(rec_ser->vecs[i].y, rec_par->vecs[i].y);
        EXPECT_EQ(rec_ser->vecs[i].sad, rec_par->vecs[i].sad);
    }

    svt_aom_setup_common_rtcd_internal(0);
    ASSERT_EQ(svt_mcd_me_analyze_fast_ex(&cur.fr,
                                         &ref.fr,
                                         1,
                                         &pipe.analyse,
                                         &pipe.degrain,
                                         true,
                                         nullptr,
                                         bp,
                                         pool,
                                         &rec_c),
              MCD_SUCCESS);
    ASSERT_EQ(
        svt_mcd_me_recalculate_cfg_ex(
            &cur.fr, &ref.fr, &rcfg, &pipe.degrain, true, nullptr, pool, rec_c),
        MCD_SUCCESS);
    svt_aom_setup_common_rtcd_internal(mcd_test_hw_cpu_flags());
    for (uint32_t i = 0; i < n_rec; ++i) {
        EXPECT_EQ(rec_par->vecs[i].x, rec_c->vecs[i].x);
        EXPECT_EQ(rec_par->vecs[i].y, rec_c->vecs[i].y);
        EXPECT_EQ(rec_par->vecs[i].sad, rec_c->vecs[i].sad);
    }

    // Forward ME ref -> cur, then invert_and_refine to recover cur -> ref
    McdMeResult* fwd = nullptr;
    ASSERT_EQ(svt_mcd_me_analyze_fast_ex(&ref.fr,
                                         &cur.fr,
                                         -1,
                                         &pipe.analyse,
                                         &pipe.degrain,
                                         true,
                                         nullptr,
                                         bp,
                                         pool,
                                         &fwd),
              MCD_SUCCESS);
    ASSERT_EQ(
        svt_mcd_me_recalculate_cfg_ex(
            &ref.fr, &cur.fr, &rcfg, &pipe.degrain, true, nullptr, pool, fwd),
        MCD_SUCCESS);

    McdMeResult *inv_ser = nullptr, *inv_par = nullptr, *inv_c = nullptr;
    ASSERT_EQ(svt_mcd_me_invert_and_refine(&cur.fr,
                                           &ref.fr,
                                           fwd,
                                           &pipe.analyse,
                                           &rcfg,
                                           &pipe.degrain,
                                           bp,
                                           nullptr,
                                           &inv_ser),
              MCD_SUCCESS);
    ASSERT_EQ(svt_mcd_me_invert_and_refine(&cur.fr,
                                           &ref.fr,
                                           fwd,
                                           &pipe.analyse,
                                           &rcfg,
                                           &pipe.degrain,
                                           bp,
                                           pool,
                                           &inv_par),
              MCD_SUCCESS);

    svt_aom_setup_common_rtcd_internal(0);
    ASSERT_EQ(svt_mcd_me_invert_and_refine(&cur.fr,
                                           &ref.fr,
                                           fwd,
                                           &pipe.analyse,
                                           &rcfg,
                                           &pipe.degrain,
                                           bp,
                                           pool,
                                           &inv_c),
              MCD_SUCCESS);
    svt_aom_setup_common_rtcd_internal(mcd_test_hw_cpu_flags());

    ASSERT_EQ(inv_ser->n_blks_x, inv_par->n_blks_x);
    ASSERT_EQ(inv_ser->n_blks_y, inv_par->n_blks_y);
    for (uint32_t i = 0; i < n_rec; ++i) {
        EXPECT_EQ(inv_ser->vecs[i].x, inv_par->vecs[i].x);
        EXPECT_EQ(inv_ser->vecs[i].y, inv_par->vecs[i].y);
        EXPECT_EQ(inv_ser->vecs[i].sad, inv_par->vecs[i].sad);
        EXPECT_EQ(inv_par->vecs[i].x, inv_c->vecs[i].x);
        EXPECT_EQ(inv_par->vecs[i].y, inv_c->vecs[i].y);
        EXPECT_EQ(inv_par->vecs[i].sad, inv_c->vecs[i].sad);
    }

    const int32_t exp_x = static_cast<int32_t>(std::lround(sx * 2.0));
    const int32_t exp_y = static_cast<int32_t>(std::lround(sy * 2.0));
    std::vector<int32_t> xs, ys;
    for (uint32_t by = 2; by + 2 < inv_par->n_blks_y; ++by) {
        for (uint32_t bx = 2; bx + 2 < inv_par->n_blks_x; ++bx) {
            const McdVector& v =
                inv_par->vecs[(size_t)by * inv_par->n_blks_x + bx];
            xs.push_back(v.x);
            ys.push_back(v.y);
        }
    }
    std::sort(xs.begin(), xs.end());
    std::sort(ys.begin(), ys.end());
    EXPECT_NEAR(xs[xs.size() / 2], exp_x, 1);
    EXPECT_NEAR(ys[ys.size() / 2], exp_y, 1);

    svt_mcd_me_result_free(&rec_ser);
    svt_mcd_me_result_free(&rec_par);
    svt_mcd_me_result_free(&rec_c);
    svt_mcd_me_result_free(&fwd);
    svt_mcd_me_result_free(&inv_ser);
    svt_mcd_me_result_free(&inv_par);
    svt_mcd_me_result_free(&inv_c);
    svt_mcd_buf_pool_destroy(&bp);
    svt_mcd_pool_destroy(&pool, nullptr);
}

TEST(McDenoiseMeTest,
     ChainAndRefineAndFinestBandParallelMatchSerialAndSimdParity) {
    RtcdGuard guard;
    const uint32_t
        W = 320,
        H = 560;  // blksize=16 overlap=8 -> nby=69 (>= 2 bands of 32)
    McdPool* pool = nullptr;
    McdBufPool* bp = nullptr;
    ASSERT_EQ(svt_mcd_pool_create(4u, &pool), MCD_SUCCESS);
    ASSERT_EQ(svt_mcd_buf_pool_create(64ull * 1024ull * 1024ull, &bp),
              MCD_SUCCESS);

    McdPipelineConfig pipe;
    svt_mcd_pipeline_set_defaults(&pipe);
    pipe.analyse.blksize = 16;
    pipe.analyse.blksizev = 16;
    pipe.analyse.overlap = 8;
    pipe.analyse.overlapv = 8;
    pipe.analyse.overlap_explicit = true;
    pipe.analyse.satd = true;
    pipe.analyse.mvlambda = 100;

    McdRecalcCfg rcfg{};
    rcfg.thsad = 200;
    rcfg.smooth = true;
    rcfg.blksize = 16;
    rcfg.blksizev = 16;
    rcfg.overlap = 8;
    rcfg.overlapv = 8;
    rcfg.overlap_explicit = true;
    rcfg.search = MCD_SEARCH_HEX2;
    rcfg.searchparam = 2;
    rcfg.mvlambda = 100;
    rcfg.chroma = true;
    rcfg.pnew = 25;
    rcfg.meander = true;
    rcfg.satd = true;

    for (uint32_t bd : {8u, 10u}) {
        const double sx1 = 1.5, sy1 = -1.0;
        const double sx2 = 3.0, sy2 = -2.0;

        PaddedFrame f0(W, H, bd, 32, 32);
        PaddedFrame f1(W, H, bd, 32, 32);
        PaddedFrame f2(W, H, bd, 32, 32);
        f0.fill_shifted_texture(0.0, 0.0);
        f1.fill_shifted_texture(-sx1, -sy1);
        f2.fill_shifted_texture(-sx2, -sy2);
        f0.build_caches(2, 2, 1);
        f1.build_caches(2, 2, 1);
        f2.build_caches(2, 2, 1);

        McdMeResult *a_ser = nullptr, *a_par = nullptr, *a_c = nullptr,
                    *b_par = nullptr;
        ASSERT_EQ(svt_mcd_me_analyze_fast_ex(&f0.fr,
                                             &f1.fr,
                                             -1,
                                             &pipe.analyse,
                                             &pipe.degrain,
                                             true,
                                             nullptr,
                                             bp,
                                             nullptr,
                                             &a_ser),
                  MCD_SUCCESS);
        ASSERT_EQ(svt_mcd_me_analyze_fast_ex(&f0.fr,
                                             &f1.fr,
                                             -1,
                                             &pipe.analyse,
                                             &pipe.degrain,
                                             true,
                                             nullptr,
                                             bp,
                                             pool,
                                             &a_par),
                  MCD_SUCCESS);
        ASSERT_EQ(svt_mcd_me_analyze_fast_ex(&f1.fr,
                                             &f2.fr,
                                             -1,
                                             &pipe.analyse,
                                             &pipe.degrain,
                                             true,
                                             nullptr,
                                             bp,
                                             pool,
                                             &b_par),
                  MCD_SUCCESS);

        svt_aom_setup_common_rtcd_internal(0);
        ASSERT_EQ(svt_mcd_me_analyze_fast_ex(&f0.fr,
                                             &f1.fr,
                                             -1,
                                             &pipe.analyse,
                                             &pipe.degrain,
                                             true,
                                             nullptr,
                                             bp,
                                             pool,
                                             &a_c),
                  MCD_SUCCESS);
        svt_aom_setup_common_rtcd_internal(mcd_test_hw_cpu_flags());

        const uint32_t n_blks = a_ser->n_blks_x * a_ser->n_blks_y;
        ASSERT_GE(a_ser->n_blks_y, 64u);
        for (uint32_t i = 0; i < n_blks; ++i) {
            EXPECT_EQ(a_ser->vecs[i].x, a_par->vecs[i].x)
                << "bd=" << bd << " i=" << i;
            EXPECT_EQ(a_ser->vecs[i].y, a_par->vecs[i].y)
                << "bd=" << bd << " i=" << i;
            EXPECT_EQ(a_ser->vecs[i].sad, a_par->vecs[i].sad)
                << "bd=" << bd << " i=" << i;
            EXPECT_EQ(a_par->vecs[i].x, a_c->vecs[i].x)
                << "bd=" << bd << " i=" << i;
            EXPECT_EQ(a_par->vecs[i].y, a_c->vecs[i].y)
                << "bd=" << bd << " i=" << i;
            EXPECT_EQ(a_par->vecs[i].sad, a_c->vecs[i].sad)
                << "bd=" << bd << " i=" << i;
        }

        McdMeResult *ch_ser = nullptr, *ch_par = nullptr, *ch_c = nullptr;
        ASSERT_EQ(svt_mcd_me_chain_and_refine(&f0.fr,
                                              &f2.fr,
                                              a_par,
                                              b_par,
                                              2u,
                                              &pipe.analyse,
                                              &rcfg,
                                              &pipe.degrain,
                                              bp,
                                              nullptr,
                                              &ch_ser),
                  MCD_SUCCESS);
        ASSERT_EQ(svt_mcd_me_chain_and_refine(&f0.fr,
                                              &f2.fr,
                                              a_par,
                                              b_par,
                                              2u,
                                              &pipe.analyse,
                                              &rcfg,
                                              &pipe.degrain,
                                              bp,
                                              pool,
                                              &ch_par),
                  MCD_SUCCESS);

        svt_aom_setup_common_rtcd_internal(0);
        ASSERT_EQ(svt_mcd_me_chain_and_refine(&f0.fr,
                                              &f2.fr,
                                              a_par,
                                              b_par,
                                              2u,
                                              &pipe.analyse,
                                              &rcfg,
                                              &pipe.degrain,
                                              bp,
                                              pool,
                                              &ch_c),
                  MCD_SUCCESS);
        svt_aom_setup_common_rtcd_internal(mcd_test_hw_cpu_flags());

        for (uint32_t i = 0; i < n_blks; ++i) {
            EXPECT_EQ(ch_ser->vecs[i].x, ch_par->vecs[i].x)
                << "bd=" << bd << " i=" << i;
            EXPECT_EQ(ch_ser->vecs[i].y, ch_par->vecs[i].y)
                << "bd=" << bd << " i=" << i;
            EXPECT_EQ(ch_ser->vecs[i].sad, ch_par->vecs[i].sad)
                << "bd=" << bd << " i=" << i;
            EXPECT_EQ(ch_par->vecs[i].x, ch_c->vecs[i].x)
                << "bd=" << bd << " i=" << i;
            EXPECT_EQ(ch_par->vecs[i].y, ch_c->vecs[i].y)
                << "bd=" << bd << " i=" << i;
            EXPECT_EQ(ch_par->vecs[i].sad, ch_c->vecs[i].sad)
                << "bd=" << bd << " i=" << i;
        }

        const int32_t exp_x = static_cast<int32_t>(std::lround(sx2 * 2.0));
        const int32_t exp_y = static_cast<int32_t>(std::lround(sy2 * 2.0));
        std::vector<int32_t> xs, ys;
        for (uint32_t by = 2; by + 2 < ch_par->n_blks_y; ++by) {
            for (uint32_t bx = 2; bx + 2 < ch_par->n_blks_x; ++bx) {
                const McdVector& v =
                    ch_par->vecs[(size_t)by * ch_par->n_blks_x + bx];
                xs.push_back(v.x);
                ys.push_back(v.y);
            }
        }
        std::sort(xs.begin(), xs.end());
        std::sort(ys.begin(), ys.end());
        EXPECT_NEAR(xs[xs.size() / 2], exp_x, 1);
        EXPECT_NEAR(ys[ys.size() / 2], exp_y, 1);

        svt_mcd_me_result_free(&a_ser);
        svt_mcd_me_result_free(&a_par);
        svt_mcd_me_result_free(&a_c);
        svt_mcd_me_result_free(&b_par);
        svt_mcd_me_result_free(&ch_ser);
        svt_mcd_me_result_free(&ch_par);
        svt_mcd_me_result_free(&ch_c);
    }

    svt_mcd_buf_pool_destroy(&bp);
    svt_mcd_pool_destroy(&pool, nullptr);
}

TEST(McDenoiseMeTest, SatdImpulseTailReduceRfilterAndPelRefineMaxval) {
    RtcdGuard guard;
    const EbCpuFlags hw = mcd_test_hw_cpu_flags();
    const EbCpuFlags tiers[] = {
#if defined(ARCH_X86_64)
        EB_CPU_FLAGS_SSE2,
        EB_CPU_FLAGS_SSSE3,
        EB_CPU_FLAGS_SSE4_1,
        EB_CPU_FLAGS_AVX2,
#elif defined(ARCH_AARCH64)
        EB_CPU_FLAGS_NEON,
#endif
    };

    // 1. SATD impulse/block parity for 4x4, 8x4, and 12x4 (w % 8 == 4 tail)
    uint32_t seed = 0x2027u;
    for (uint32_t w : {4u, 8u, 12u}) {
        const uint32_t h = 4u;
        std::vector<uint8_t> a8((size_t)w * h, 0u), b8((size_t)w * h, 0u);
        std::vector<uint16_t> a10((size_t)w * h, 0u), b10((size_t)w * h, 0u);
        std::vector<uint16_t> a16((size_t)w * h, 0u), b16((size_t)w * h, 0u);
        a8[0] = 255u;
        a10[0] = 1023u;
        a16[0] = 65535u;
        for (size_t i = 1; i < (size_t)w * h; ++i) {
            a8[i] = (uint8_t)(lcg_next(seed) & 0xFFu);
            b8[i] = (uint8_t)(lcg_next(seed) & 0xFFu);
            a10[i] = (uint16_t)(lcg_next(seed) & 0x3FFu);
            b10[i] = (uint16_t)(lcg_next(seed) & 0x3FFu);
            a16[i] = (uint16_t)(lcg_next(seed) & 0xFFFFu);
            b16[i] = (uint16_t)(lcg_next(seed) & 0xFFFFu);
        }
        svt_aom_setup_common_rtcd_internal(0u);
        const uint64_t r8 = svt_mcd_simd_satd_u8u8(a8.data(), (int32_t)w, b8.data(), (int32_t)w, w, h, 0u);
        const uint64_t r10 = svt_mcd_simd_satd_u10u10(a10.data(), (int32_t)w, b10.data(), (int32_t)w, w, h, 0u);
        const uint64_t r16 = svt_mcd_simd_satd_u16u16(a16.data(), (int32_t)w, b16.data(), (int32_t)w, w, h, 0u);
        for (EbCpuFlags fl : tiers) {
            if ((hw & fl) != fl) continue;
            svt_aom_setup_common_rtcd_internal(fl);
            EXPECT_EQ(r8, svt_mcd_simd_satd_u8u8(a8.data(), (int32_t)w, b8.data(), (int32_t)w, w, h, 0u)) << "w=" << w;
            EXPECT_EQ(r10, svt_mcd_simd_satd_u10u10(a10.data(), (int32_t)w, b10.data(), (int32_t)w, w, h, 0u)) << "w=" << w;
            EXPECT_EQ(r16, svt_mcd_simd_satd_u16u16(a16.data(), (int32_t)w, b16.data(), (int32_t)w, w, h, 0u)) << "w=" << w;
        }
    }

    // 2. reduce_row_u8 across rfilter = 0, 1, 2
    {
        const uint32_t sw = 40u, sh = 16u, w2 = 20u, h2 = 8u;
        std::vector<uint8_t> src((size_t)sw * sh);
        for (uint8_t& v : src) v = (uint8_t)(lcg_next(seed) & 0xFFu);
        std::vector<uint8_t> ref(w2), got(w2), tmp(sw);
        for (int32_t rf = 0; rf <= 2; ++rf) {
            for (uint32_t y : {0u, 3u, h2 - 1u}) {
                svt_aom_setup_common_rtcd_internal(0u);
                svt_mcd_simd_reduce_row_u8(src.data(), sw, sw, sh, y, w2, h2, rf, ref.data(), tmp.data());
                for (EbCpuFlags fl : tiers) {
                    if ((hw & fl) != fl) continue;
                    svt_aom_setup_common_rtcd_internal(fl);
                    svt_mcd_simd_reduce_row_u8(src.data(), sw, sw, sh, y, w2, h2, rf, got.data(), tmp.data());
                    EXPECT_EQ(ref, got) << "rf=" << rf << " y=" << y;
                }
            }
        }
    }

    // 3. pel_refine_u8 with maxval < 255
    {
        const uint32_t tw = 24u, th = 12u, maxval = 200u;
        std::vector<uint8_t> src((size_t)tw * th), ref((size_t)tw * th), got((size_t)tw * th);
        for (uint8_t& v : src) v = (uint8_t)(lcg_next(seed) % (maxval + 1u));
        for (int32_t mode = 0; mode <= 6; ++mode) {
            svt_aom_setup_common_rtcd_internal(0u);
            svt_mcd_simd_pel_refine_u8(src.data(), tw, tw, th, ref.data(), tw, maxval, mode);
            for (EbCpuFlags fl : tiers) {
                if ((hw & fl) != fl) continue;
                svt_aom_setup_common_rtcd_internal(fl);
                svt_mcd_simd_pel_refine_u8(src.data(), tw, tw, th, got.data(), tw, maxval, mode);
                EXPECT_EQ(ref, got) << "mode=" << mode;
            }
        }
    }
}

}  // namespace
