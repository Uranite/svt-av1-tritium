/*
 * Copyright (c) 2026, Uranite
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "gtest/gtest.h"

extern "C" {
#include "mc_denoise.h"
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

struct TestFrame {
    uint32_t w, h, bitdepth, hpad, vpad;
    bool highbd;
    std::vector<uint8_t> buf[3];
    McdFrame fr;
    McdPyramid* pyr = nullptr;
    McdPelSet* pel = nullptr;

    TestFrame(uint32_t w_, uint32_t h_, uint32_t bd_, uint32_t hpad_ = 80,
              uint32_t vpad_ = 80)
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

    ~TestFrame() {
        svt_mcd_pyramid_destroy(&pyr);
        svt_mcd_pelset_destroy(&pel);
    }

    void replicate() {
        const size_t esz = highbd ? 2u : 1u;
        for (uint32_t p = 0; p < 3; ++p) {
            const McdPlane& pl = fr.fplanes[p];
            uint8_t* vis = static_cast<uint8_t*>(pl.data);
            for (uint32_t y = 0; y < pl.h; ++y) {
                uint8_t* row = vis + (size_t)y * pl.stride * esz;
                if (highbd) {
                    uint16_t* r16 = reinterpret_cast<uint16_t*>(row);
                    for (uint32_t x = 1; x <= hpad; ++x) {
                        r16[-(int32_t)x] = r16[0];
                        r16[pl.w - 1 + x] = r16[pl.w - 1];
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

    void fill_pattern(double sx, double sy, uint32_t& seed, int32_t noise_amp) {
        const int32_t maxv = (1 << bitdepth) - 1;
        for (uint32_t p = 0; p < 3; ++p) {
            const McdPlane& pl = fr.fplanes[p];
            for (uint32_t y = 0; y < pl.h; ++y) {
                for (uint32_t x = 0; x < pl.w; ++x) {
                    const double fx = (double)x + (p ? sx * 0.5 : sx);
                    const double fy = (double)y + (p ? sy * 0.5 : sy);
                    double v =
                        0.5 + 0.25 * std::sin(fx * 0.19) * std::cos(fy * 0.15) +
                        0.15 * std::sin(fx * 0.31 + fy * 0.23);
                    int32_t iv = static_cast<int32_t>(v * maxv + 0.5);
                    if (noise_amp > 0) {
                        int32_t n = static_cast<int32_t>(
                                        lcg_next(seed) %
                                        (uint32_t)(2 * noise_amp + 1)) -
                                    noise_amp;
                        iv += n;
                    }
                    if (iv < 0)
                        iv = 0;
                    if (iv > maxv)
                        iv = maxv;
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
        replicate();
    }

    void build(uint32_t pel_val = 2) {
        svt_mcd_pyramid_destroy(&pyr);
        svt_mcd_pelset_destroy(&pel);
        ASSERT_EQ(
            svt_mcd_pyramid_create_ex(fr.fplanes, 3, hpad, vpad, 12, 2, &pyr),
            MCD_SUCCESS);
        ASSERT_EQ(svt_mcd_pelset_create_ex(fr.fplanes,
                                           3,
                                           bitdepth,
                                           hpad,
                                           vpad,
                                           pel_val,
                                           2,
                                           &fr.fplanes[0],
                                           &pel),
                  MCD_SUCCESS);
        fr.pyr = pyr;
        fr.pyr_valid = true;
        fr.pel = pel;
        fr.pel_valid = true;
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

TEST(McDenoiseDegrainTest,
     Avx2MatchesScalarBitExactAcrossTrOverlapLimitAndDepths) {
    RtcdGuard guard;
    const uint32_t W = 102, H = 78;

    struct Case {
        uint32_t bd;
        uint8_t tr;
        int32_t bw, bh, ox, oy;
        int32_t thsad, thsad2;
        float limit;
        uint8_t plane_mask;
    };
    const Case cases[] = {
        {8, 1, 16, 16, 8, 8, 300, 300, 0.0f, 0x7},
        {8, 3, 32, 16, 16, 8, 350, 150, 12.0f, 0x7},
        {8, 6, 16, 16, 0, 0, 400, 200, 0.0f, 0x1},
        {10, 3, 32, 32, 16, 16, 350, 200, 10.0f, 0x7},
        {10, 2, 16, 8, 8, 4, 250, 250, 0.0f, 0x7},
        {12, 2, 16, 16, 8, 8, 300, 150, 8.0f, 0x7},
    };

    for (const auto& tc : cases) {
        uint32_t seed = 0xCAFEBABEu + tc.bd * 13u + tc.tr;
        TestFrame center(W, H, tc.bd);
        center.fill_pattern(0.0, 0.0, seed, 1 << (tc.bd - 6));
        center.build(2);

        const uint32_t n_refs = (uint32_t)tc.tr * 2u;
        std::vector<TestFrame*> ref_objs;
        std::vector<const McdFrame*> refs(n_refs);
        std::vector<McdMeResult*> res_own(n_refs, nullptr);
        std::vector<const McdMeResult*> results(n_refs);
        std::vector<int32_t> deltas(n_refs);

        McdPipelineConfig pipe;
        svt_mcd_pipeline_set_defaults(&pipe);
        pipe.analyse.blksize = tc.bw;
        pipe.analyse.blksizev = tc.bh;
        pipe.analyse.overlap = tc.ox;
        pipe.analyse.overlapv = tc.oy;
        pipe.analyse.overlap_explicit = true;
        pipe.degrain.tr = tc.tr;
        pipe.degrain.plane_mask = tc.plane_mask;
        pipe.degrain.has_thsad2 = (tc.thsad2 != tc.thsad);
        for (int p = 0; p < 3; ++p) {
            pipe.degrain.thsad[p] = tc.thsad;
            pipe.degrain.thsad2[p] = tc.thsad2;
            pipe.degrain.limit[p] = tc.limit;
            pipe.degrain.has_limit[p] = (tc.limit > 0.0f);
        }

        for (uint32_t r = 0; r < n_refs; ++r) {
            const int32_t d = (int32_t)(r / 2u + 1u);
            deltas[r] = (r & 1u) ? -d : d;
            TestFrame* rf = new TestFrame(W, H, tc.bd);
            rf->fill_pattern(
                0.5 * deltas[r], -0.25 * deltas[r], seed, 1 << (tc.bd - 6));
            rf->build(2);
            ref_objs.push_back(rf);
            refs[r] = &rf->fr;
            ASSERT_EQ(svt_mcd_me_analyze_cfg(&center.fr,
                                             &rf->fr,
                                             deltas[r],
                                             &pipe.analyse,
                                             &pipe.degrain,
                                             nullptr,
                                             &res_own[r]),
                      MCD_SUCCESS);
            results[r] = res_own[r];
        }

        const size_t esz = (tc.bd > 8u) ? 2u : 1u;
        std::vector<uint8_t> dst_c[3], dst_a[3];
        McdPlane pl_c[3], pl_a[3];
        for (uint32_t p = 0; p < 3; ++p) {
            const McdPlane& sp = center.fr.planes[p];
            dst_c[p].assign((size_t)sp.w * sp.h * esz, 0);
            dst_a[p].assign((size_t)sp.w * sp.h * esz, 0);
            pl_c[p] = {sp.w, sp.h, sp.w, sp.highbd, dst_c[p].data()};
            pl_a[p] = {sp.w, sp.h, sp.w, sp.highbd, dst_a[p].data()};
        }

        svt_aom_setup_common_rtcd_internal(0);
        ASSERT_EQ(svt_mcd_degrain_frame_cfg(&center.fr,
                                            refs.data(),
                                            results.data(),
                                            deltas.data(),
                                            n_refs,
                                            &pipe.degrain,
                                            pl_c),
                  MCD_SUCCESS);

        svt_aom_setup_common_rtcd_internal(mcd_test_hw_cpu_flags());
        ASSERT_EQ(svt_mcd_degrain_frame_cfg(&center.fr,
                                            refs.data(),
                                            results.data(),
                                            deltas.data(),
                                            n_refs,
                                            &pipe.degrain,
                                            pl_a),
                  MCD_SUCCESS);

        for (uint32_t p = 0; p < 3; ++p) {
            EXPECT_EQ(dst_a[p], dst_c[p])
                << "bd=" << tc.bd << " tr=" << (int)tc.tr << " p=" << p;
        }

        const uint32_t pmax = (1u << tc.bd) - 1u;
        const int32_t lim =
            (tc.limit > 0.0f)
                ? (int32_t)(tc.limit * (double)(1u << (tc.bd - 8u)) + 0.5)
                : 0;
        for (uint32_t p = 0; p < 3; ++p) {
            const McdPlane& sp = center.fr.planes[p];
            for (uint32_t y = 0; y < sp.h; ++y) {
                for (uint32_t x = 0; x < sp.w; ++x) {
                    const int32_t sv =
                        sp.highbd ? static_cast<const uint16_t*>(
                                        sp.data)[(size_t)y * sp.stride + x]
                                  : static_cast<const uint8_t*>(
                                        sp.data)[(size_t)y * sp.stride + x];
                    const int32_t dv =
                        sp.highbd ? reinterpret_cast<const uint16_t*>(
                                        dst_a[p].data())[(size_t)y * sp.w + x]
                                  : dst_a[p][(size_t)y * sp.w + x];
                    if ((tc.plane_mask & (1u << p)) == 0) {
                        ASSERT_EQ(dv, sv)
                            << "skipped plane modified at p=" << p;
                    } else if (lim > 0) {
                        ASSERT_LE(std::abs(dv - sv), lim)
                            << "limit exceeded at bd=" << tc.bd << " p=" << p;
                    }
                }
            }
        }

        for (auto* r : res_own)
            svt_mcd_me_result_free(&r);
        for (auto* f : ref_objs)
            delete f;
    }
}

TEST(McDenoiseDegrainTest, ReducesTemporalNoiseAndSupportsInPlaceAliasing) {
    RtcdGuard guard;
    const uint32_t W = 96, H = 64;
    uint32_t seed = 0x55AA1234u;

    TestFrame clean(W, H, 8);
    clean.fill_pattern(0.0, 0.0, seed, 0);

    TestFrame center(W, H, 8);
    center.fill_pattern(0.0, 0.0, seed, 12);
    center.build(2);

    const uint32_t n_refs = 4;
    std::vector<TestFrame*> ref_objs;
    std::vector<const McdFrame*> refs(n_refs);
    std::vector<McdMeResult*> res_own(n_refs, nullptr);
    std::vector<const McdMeResult*> results(n_refs);
    int32_t deltas[4] = {1, -1, 2, -2};

    McdPipelineConfig pipe;
    svt_mcd_pipeline_set_defaults(&pipe);
    pipe.degrain.tr = 2;
    pipe.degrain.thscd1 = 1500;
    pipe.degrain.thsad[0] = pipe.degrain.thsad[1] = pipe.degrain.thsad[2] = 800;
    pipe.degrain.thsad2[0] = pipe.degrain.thsad2[1] = pipe.degrain.thsad2[2] =
        800;
    pipe.degrain.limit[0] = pipe.degrain.limit[1] = pipe.degrain.limit[2] =
        16.0f;
    pipe.degrain.has_limit[0] = pipe.degrain.has_limit[1] =
        pipe.degrain.has_limit[2] = true;

    for (uint32_t r = 0; r < n_refs; ++r) {
        TestFrame* rf = new TestFrame(W, H, 8);
        rf->fill_pattern(0.0, 0.0, seed, 12);
        rf->build(2);
        ref_objs.push_back(rf);
        refs[r] = &rf->fr;
        ASSERT_EQ(svt_mcd_me_analyze_cfg(&center.fr,
                                         &rf->fr,
                                         deltas[r],
                                         &pipe.analyse,
                                         &pipe.degrain,
                                         nullptr,
                                         &res_own[r]),
                  MCD_SUCCESS);
        ASSERT_FALSE(res_own[r]->scene_change);
        results[r] = res_own[r];
    }

    std::vector<uint8_t> out_oop[3];
    McdPlane pl_oop[3];
    for (uint32_t p = 0; p < 3; ++p) {
        const McdPlane& sp = center.fr.planes[p];
        out_oop[p].assign((size_t)sp.w * sp.h, 0);
        pl_oop[p] = {sp.w, sp.h, sp.w, false, out_oop[p].data()};
    }
    ASSERT_EQ(svt_mcd_degrain_frame_cfg(&center.fr,
                                        refs.data(),
                                        results.data(),
                                        deltas,
                                        n_refs,
                                        &pipe.degrain,
                                        pl_oop),
              MCD_SUCCESS);

    double mse_before = 0.0, mse_after = 0.0;
    for (uint32_t y = 0; y < H; ++y) {
        const uint8_t* cl =
            static_cast<const uint8_t*>(clean.fr.planes[0].data) +
            (size_t)y * clean.fr.planes[0].stride;
        const uint8_t* no =
            static_cast<const uint8_t*>(center.fr.planes[0].data) +
            (size_t)y * center.fr.planes[0].stride;
        const uint8_t* dn = out_oop[0].data() + (size_t)y * W;
        for (uint32_t x = 0; x < W; ++x) {
            const double d0 = (double)no[x] - (double)cl[x];
            const double d1 = (double)dn[x] - (double)cl[x];
            mse_before += d0 * d0;
            mse_after += d1 * d1;
        }
    }
    EXPECT_LT(mse_after, mse_before * 0.55)
        << "mse_before=" << mse_before << " mse_after=" << mse_after;

    // in-place aliasing (dst==planes) w/ limit>0 must match out-of-place
    // bit-exact
    ASSERT_EQ(svt_mcd_degrain_frame_cfg(&center.fr,
                                        refs.data(),
                                        results.data(),
                                        deltas,
                                        n_refs,
                                        &pipe.degrain,
                                        center.fr.planes),
              MCD_SUCCESS);
    for (uint32_t p = 0; p < 3; ++p) {
        const McdPlane& sp = center.fr.planes[p];
        for (uint32_t y = 0; y < sp.h; ++y) {
            const uint8_t* ip =
                static_cast<const uint8_t*>(sp.data) + (size_t)y * sp.stride;
            const uint8_t* op = out_oop[p].data() + (size_t)y * sp.w;
            ASSERT_EQ(std::memcmp(ip, op, sp.w), 0)
                << "in-place mismatch p=" << p << " y=" << y;
        }
    }

    for (auto* r : res_own)
        svt_mcd_me_result_free(&r);
    for (auto* f : ref_objs)
        delete f;
}

TEST(McDenoiseDegrainTest, CompAppliedKeepsCenterFromPlanesAndUsesPelForRefs) {
    RtcdGuard guard;
    const uint32_t W = 32, H = 32;
    TestFrame center(W, H, 8);
    for (uint32_t p = 0; p < 3; ++p) {
        const McdPlane& pl = center.fr.planes[p];
        std::memset(pl.data, (p == 0) ? 40 : 128, (size_t)pl.stride * pl.h);
    }
    center.replicate();
    center.build(2);

    McdPipelineConfig pipe;
    svt_mcd_pipeline_set_defaults(&pipe);

    std::vector<uint8_t> out_buf[3];
    McdPlane dst[3];
    for (uint32_t p = 0; p < 3; ++p) {
        const McdPlane& sp = center.fr.planes[p];
        out_buf[p].assign((size_t)sp.w * sp.h, 0);
        dst[p] = {sp.w, sp.h, sp.w, false, out_buf[p].data()};
    }

    // With 0 refs (scene change / no neighbours), center stays original
    // center->planes (40, 128)
    ASSERT_EQ(svt_mcd_degrain_frame_cfg(
                  &center.fr, nullptr, nullptr, nullptr, 0, &pipe.degrain, dst),
              MCD_SUCCESS);
    for (uint8_t v : out_buf[0]) {
        EXPECT_EQ(v, 40u);
    }
    for (uint8_t v : out_buf[1]) {
        EXPECT_EQ(v, 128u);
    }
    for (uint8_t v : out_buf[2]) {
        EXPECT_EQ(v, 128u);
    }

    // With a matching neighbour whose comp pel holds 100 (while center->planes
    // holds 40), output blends toward 100
    TestFrame ref(W, H, 8);
    for (uint32_t p = 0; p < 3; ++p) {
        const McdPlane& pl = ref.fr.planes[p];
        std::memset(pl.data, (p == 0) ? 40 : 128, (size_t)pl.stride * pl.h);
    }
    ref.replicate();
    ref.build(2);
    McdPlane comp_pl[3];
    std::vector<uint8_t> comp_buf[3];
    for (uint32_t p = 0; p < 3; ++p) {
        const McdPlane& sp = ref.fr.planes[p];
        comp_buf[p].assign((size_t)sp.w * sp.h, (p == 0) ? 100u : 200u);
        comp_pl[p] = {sp.w, sp.h, sp.w, false, comp_buf[p].data()};
    }
    McdPelSet* comp_pel = nullptr;
    ASSERT_EQ(svt_mcd_pelset_create_mvu(
                  comp_pl, 3, 1, 1, 8, 16, 16, 2, 2, nullptr, &comp_pel),
              MCD_SUCCESS);
    ref.fr.pel = comp_pel;
    ref.fr.pel_valid = true;
    ref.fr.comp_applied = true;

    McdMeResult* res = nullptr;
    ASSERT_EQ(svt_mcd_me_analyze_cfg(&center.fr,
                                     &ref.fr,
                                     1,
                                     &pipe.analyse,
                                     &pipe.degrain,
                                     nullptr,
                                     &res),
              MCD_SUCCESS);
    const McdFrame* refs[1] = {&ref.fr};
    const McdMeResult* results[1] = {res};
    const int32_t deltas[1] = {1};
    pipe.degrain.plane_mask = 0x1;
    ASSERT_EQ(svt_mcd_degrain_frame_cfg(
                  &center.fr, refs, results, deltas, 1, &pipe.degrain, dst),
              MCD_SUCCESS);
    for (uint8_t v : out_buf[0]) {
        EXPECT_GT(v, 60u);
    }
    for (uint8_t v : out_buf[1]) {
        EXPECT_EQ(v, 128u);
    }
    svt_mcd_me_result_free(&res);
    svt_mcd_pelset_destroy(&comp_pel);
}

TEST(McDenoiseDegrainTest, FullRangeAndLimitedRangeLimit255Behavior) {
    RtcdGuard guard;
    const uint32_t W = 32, H = 32;
    TestFrame center(W, H, 10), ref(W, H, 10);
    for (uint32_t p = 0; p < 3; ++p) {
        const McdPlane& cp = center.fr.planes[p];
        const McdPlane& rp = ref.fr.planes[p];
        for (uint32_t y = 0; y < cp.h; ++y) {
            std::fill_n(
                (uint16_t*)cp.data + (size_t)y * cp.stride, cp.w, (uint16_t)0);
            std::fill_n((uint16_t*)rp.data + (size_t)y * rp.stride,
                        rp.w,
                        (uint16_t)1023);
        }
    }
    center.replicate();
    ref.replicate();
    center.build(2);
    ref.build(2);

    McdPipelineConfig pipe;
    svt_mcd_pipeline_set_defaults(&pipe);
    pipe.degrain.thsad[0] = pipe.degrain.thsad[1] = pipe.degrain.thsad[2] =
        100000;
    pipe.degrain.thsad2[0] = pipe.degrain.thsad2[1] = pipe.degrain.thsad2[2] =
        100000;

    // Synthesize zero-SAD match so reference weight = 128 -> uncapped output ~
    // 512
    McdMeResult* res = nullptr;
    ASSERT_EQ(svt_mcd_me_analyze_cfg(&center.fr,
                                     &ref.fr,
                                     1,
                                     &pipe.analyse,
                                     &pipe.degrain,
                                     nullptr,
                                     &res),
              MCD_SUCCESS);
    for (uint32_t i = 0; i < res->n_blks_x * res->n_blks_y; ++i) {
        res->vecs[i].x = 0;
        res->vecs[i].y = 0;
        res->vecs[i].sad = 0;
        res->vecs[i].sad_norm = 0;
    }
    res->scene_change = false;

    const McdFrame* refs[1] = {&ref.fr};
    const McdMeResult* results[1] = {res};
    const int32_t deltas[1] = {1};

    std::vector<uint16_t> out_y((size_t)W * H),
        out_u((size_t)(W / 2) * (H / 2)), out_v((size_t)(W / 2) * (H / 2));
    McdPlane dst[3] = {
        {W, H, W, true, out_y.data()},
        {W / 2, H / 2, W / 2, true, out_u.data()},
        {W / 2, H / 2, W / 2, true, out_v.data()},
    };

    // Limited range + limit=255 -> scales to 1020 (< 1023)
    // With limit=10 on 10-bit: limited scales to 40, full scales to
    // round_even(10 * 1023 / 255) = 40 With limit=1 on 10-bit: limited -> 4,
    // full -> round_even(1023/255 = 4.01176) = 4; test limit=128 -> limited:
    // 128*4=512, full: round_even(128 * 1023 / 255 = 513.50588) = 514!
    for (int p = 0; p < 3; ++p) {
        pipe.degrain.limit[p] = 128.0f;
        pipe.degrain.has_limit[p] = true;
    }
    // Raise ref so uncapped diff is ~512? No, make ref=1023 -> 512; make two
    // refs or set ref=1023 -> Wait: w0=128, w1=128 gives 512, which is < 514.
    // Test limit=64 -> limited=256, full=round_even(64*1023/255 = 256.75) =
    // 257!
    for (int p = 0; p < 3; ++p) {
        pipe.degrain.limit[p] = 64.0f;
    }
    pipe.degrain.full_range = false;
    ASSERT_EQ(svt_mcd_degrain_frame_cfg(
                  &center.fr, refs, results, deltas, 1, &pipe.degrain, dst),
              MCD_SUCCESS);
    EXPECT_EQ(out_y[0], 256u);

    pipe.degrain.full_range = true;
    ASSERT_EQ(svt_mcd_degrain_frame_cfg(
                  &center.fr, refs, results, deltas, 1, &pipe.degrain, dst),
              MCD_SUCCESS);
    EXPECT_EQ(out_y[0], 257u);

    // Full range + limit=255 disables clamping (255 * 1023/255 = 1023 == pmax)
    for (int p = 0; p < 3; ++p) {
        pipe.degrain.limit[p] = 255.0f;
    }
    ASSERT_EQ(svt_mcd_degrain_frame_cfg(
                  &center.fr, refs, results, deltas, 1, &pipe.degrain, dst),
              MCD_SUCCESS);
    EXPECT_GT(out_y[0], 500u);

    svt_mcd_me_result_free(&res);
}

TEST(McDenoiseDegrainTest, FractionalLimitRoundingToZeroClampsToSource) {
    RtcdGuard guard;
    const uint32_t W = 32, H = 32;
    const uint32_t bitdepths[] = {8u, 10u};
    const int32_t overlaps[] = {0, 4};

    for (uint32_t bd : bitdepths) {
        const bool highbd = bd > 8u;
        const float lim_f =
            (bd == 8u) ? 0.4f : 0.1f;  // scales to 0.4 -> round_even = 0
        TestFrame center(W, H, bd), ref(W, H, bd);
        for (uint32_t p = 0; p < 3; ++p) {
            const McdPlane& cp = center.fr.planes[p];
            const McdPlane& rp = ref.fr.planes[p];
            for (uint32_t y = 0; y < cp.h; ++y) {
                if (!highbd) {
                    std::fill_n((uint8_t*)cp.data + (size_t)y * cp.stride,
                                cp.w,
                                (uint8_t)40);
                    std::fill_n((uint8_t*)rp.data + (size_t)y * rp.stride,
                                rp.w,
                                (uint8_t)200);
                } else {
                    std::fill_n((uint16_t*)cp.data + (size_t)y * cp.stride,
                                cp.w,
                                (uint16_t)160);
                    std::fill_n((uint16_t*)rp.data + (size_t)y * rp.stride,
                                rp.w,
                                (uint16_t)800);
                }
            }
        }
        center.replicate();
        ref.replicate();
        center.build(2);
        ref.build(2);

        for (int32_t ov : overlaps) {
            McdPipelineConfig pipe;
            svt_mcd_pipeline_set_defaults(&pipe);
            pipe.analyse.blksize = 16;
            pipe.analyse.blksizev = 16;
            pipe.analyse.overlap = ov;
            pipe.analyse.overlapv = ov;
            pipe.degrain.thsad[0] = pipe.degrain.thsad[1] =
                pipe.degrain.thsad[2] = 100000;
            pipe.degrain.thsad2[0] = pipe.degrain.thsad2[1] =
                pipe.degrain.thsad2[2] = 100000;
            for (int p = 0; p < 3; ++p) {
                pipe.degrain.limit[p] = lim_f;
                pipe.degrain.has_limit[p] = true;
            }

            McdMeResult* res = nullptr;
            ASSERT_EQ(svt_mcd_me_analyze_cfg(&center.fr,
                                             &ref.fr,
                                             1,
                                             &pipe.analyse,
                                             &pipe.degrain,
                                             nullptr,
                                             &res),
                      MCD_SUCCESS);
            for (uint32_t i = 0; i < res->n_blks_x * res->n_blks_y; ++i) {
                res->vecs[i].x = 0;
                res->vecs[i].y = 0;
                res->vecs[i].sad = 0;
            }
            res->scene_change = false;

            const McdFrame* refs[1] = {&ref.fr};
            const McdMeResult* results[1] = {res};
            const int32_t deltas[1] = {1};

            std::vector<uint8_t> out_buf[3];
            McdPlane dst[3];
            const size_t esz = highbd ? 2u : 1u;
            for (uint32_t p = 0; p < 3; ++p) {
                const McdPlane& sp = center.fr.planes[p];
                out_buf[p].assign((size_t)sp.w * sp.h * esz, 0);
                dst[p] = {sp.w, sp.h, sp.w, highbd, out_buf[p].data()};
            }

            for (int use_simd : {0, 1}) {
                svt_aom_setup_common_rtcd_internal(
                    use_simd ? mcd_test_hw_cpu_flags() : 0);
                ASSERT_EQ(svt_mcd_degrain_frame_cfg(&center.fr,
                                                    refs,
                                                    results,
                                                    deltas,
                                                    1,
                                                    &pipe.degrain,
                                                    dst),
                          MCD_SUCCESS);
                for (uint32_t p = 0; p < 3; ++p) {
                    const McdPlane& sp = center.fr.planes[p];
                    for (uint32_t y = 0; y < sp.h; ++y) {
                        for (uint32_t x = 0; x < sp.w; ++x) {
                            const uint32_t sv =
                                highbd
                                    ? ((const uint16_t*)
                                           sp.data)[(size_t)y * sp.stride + x]
                                    : ((const uint8_t*)
                                           sp.data)[(size_t)y * sp.stride + x];
                            const uint32_t dv =
                                highbd
                                    ? ((const uint16_t*)dst[p]
                                           .data)[(size_t)y * dst[p].stride + x]
                                    : ((const uint8_t*)dst[p]
                                           .data)[(size_t)y * dst[p].stride +
                                                  x];
                            ASSERT_EQ(dv, sv)
                                << "bd=" << bd << " ov=" << ov
                                << " simd=" << use_simd << " p=" << p;
                        }
                    }
                }
            }
            svt_mcd_me_result_free(&res);
        }
    }
}

TEST(McDenoiseDegrainTest, HonorsDegrainThscdDirectlyAndValidatesInputs) {
    RtcdGuard guard;
    const uint32_t W = 32, H = 32;
    TestFrame center(W, H, 8), ref(W, H, 8);
    for (uint32_t p = 0; p < 3; ++p) {
        const McdPlane& cp = center.fr.planes[p];
        const McdPlane& rp = ref.fr.planes[p];
        std::memset(cp.data, 40, (size_t)cp.stride * cp.h);
        std::memset(rp.data, 120, (size_t)rp.stride * rp.h);
    }
    center.replicate();
    ref.replicate();
    center.build(2);
    ref.build(2);

    McdPipelineConfig pipe;
    svt_mcd_pipeline_set_defaults(&pipe);
    pipe.degrain.thsad[0] = pipe.degrain.thsad[1] = pipe.degrain.thsad[2] =
        5000;
    pipe.degrain.thsad2[0] = pipe.degrain.thsad2[1] = pipe.degrain.thsad2[2] =
        5000;
    pipe.degrain.thscd1 = 10000;
    pipe.degrain.thscd2 = 100.0f;

    McdMeResult* res = nullptr;
    ASSERT_EQ(svt_mcd_me_analyze_cfg(&center.fr,
                                     &ref.fr,
                                     1,
                                     &pipe.analyse,
                                     &pipe.degrain,
                                     nullptr,
                                     &res),
              MCD_SUCCESS);
    // Simulate ME having used a strict threshold (scene_change=true), while
    // Degrain uses permissive thscd1/thscd2
    res->scene_change = true;
    for (uint32_t i = 0; i < res->n_blks_x * res->n_blks_y; ++i) {
        res->vecs[i].x = 0;
        res->vecs[i].y = 0;
        res->vecs[i].sad = 500;
    }

    const McdFrame* refs[1] = {&ref.fr};
    const McdMeResult* results[1] = {res};
    const int32_t deltas[1] = {1};

    std::vector<uint8_t> out_y((size_t)W * H), out_u((size_t)(W / 2) * (H / 2)),
        out_v((size_t)(W / 2) * (H / 2));
    McdPlane dst[3] = {
        {W, H, W, false, out_y.data()},
        {W / 2, H / 2, W / 2, false, out_u.data()},
        {W / 2, H / 2, W / 2, false, out_v.data()},
    };

    pipe.degrain.thscd1 = 100;
    pipe.degrain.thscd2 = 51.0f;
    ASSERT_EQ(svt_mcd_degrain_frame_cfg(
                  &center.fr, refs, results, deltas, 1, &pipe.degrain, dst),
              MCD_SUCCESS);
    EXPECT_GT(out_y[0], 50u);  // 500 < scaled thscd1 -> NOT a scene change
                               // under degrain's thscd1=100!

    // Lower thscd1 so sad=500 triggers scene change even if res->scene_change
    // was false
    res->scene_change = false;
    pipe.degrain.thscd1 = 10;
    pipe.degrain.thscd2 = 10.0f;
    ASSERT_EQ(svt_mcd_degrain_frame_cfg(
                  &center.fr, refs, results, deltas, 1, &pipe.degrain, dst),
              MCD_SUCCESS);
    EXPECT_EQ(out_y[0], 40u);  // scene change -> stays original center

    // Reject odd overlap on 4:2:0
    res->overlap = 3;
    EXPECT_EQ(svt_mcd_degrain_frame_cfg(
                  &center.fr, refs, results, deltas, 1, &pipe.degrain, dst),
              MCD_ERR_PARAM);
    res->overlap = pipe.analyse.overlap;

    // Reject mismatched dp->highbd on 8-bit
    dst[0].highbd = true;
    EXPECT_EQ(svt_mcd_degrain_frame_cfg(
                  &center.fr, refs, results, deltas, 1, &pipe.degrain, dst),
              MCD_ERR_PARAM);

    svt_mcd_me_result_free(&res);
}

TEST(McDenoiseDegrainTest, EdgeWeightsAndTr4OverlapMatchScalarAcrossTiers) {
    RtcdGuard guard;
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

    const uint32_t bw = 20u, bh = 8u;
    uint32_t seed = 0xdeadbeefu;

    // 1. degrain_blk_u16 with edge weights (w >= 32768 and sum_w > 512)
    {
        std::vector<uint16_t> src((size_t)bw * bh), r0((size_t)bw * bh), r1((size_t)bw * bh);
        for (size_t i = 0; i < src.size(); ++i) {
            src[i] = (uint16_t)(lcg_next(seed) & 0x3FFu);
            r0[i]  = (uint16_t)(lcg_next(seed) & 0x3FFu);
            r1[i]  = (uint16_t)(lcg_next(seed) & 0x3FFu);
        }
        const uint16_t* refs[2] = {r0.data(), r1.data()};
        const int32_t rstrides[2] = {(int32_t)bw, (int32_t)bw};
        const uint16_t wrefs_cases[2][2] = {{32768u, 0u}, {300u, 300u}};
        const uint16_t wsrc_cases[2] = {0u, 200u};
        std::vector<uint16_t> ref_out((size_t)bw * bh), got_out((size_t)bw * bh);
        for (int c = 0; c < 2; ++c) {
            svt_aom_setup_common_rtcd_internal(0u);
            svt_mcd_simd_degrain_blk_u16(ref_out.data(), (int32_t)bw, src.data(),
                                         (int32_t)bw, refs, rstrides, 2u,
                                         wsrc_cases[c], wrefs_cases[c], bw, bh);
            for (EbCpuFlags fl : tiers) {
                if ((hw & fl) != fl) continue;
                svt_aom_setup_common_rtcd_internal(fl);
                svt_mcd_simd_degrain_blk_u16(got_out.data(), (int32_t)bw, src.data(),
                                             (int32_t)bw, refs, rstrides, 2u,
                                             wsrc_cases[c], wrefs_cases[c], bw, bh);
                EXPECT_EQ(ref_out, got_out) << "case=" << c;
            }
        }
    }

    // 2. degrain_ov_u8 / degrain_ov_u16 with tr=4 (n_refs=8 > 6)
    {
        const uint32_t n_refs = 8u;
        std::vector<uint8_t> s8((size_t)bw * bh);
        std::vector<uint16_t> s16((size_t)bw * bh);
        std::vector<std::vector<uint8_t>> r8(n_refs, std::vector<uint8_t>((size_t)bw * bh));
        std::vector<std::vector<uint16_t>> r16(n_refs, std::vector<uint16_t>((size_t)bw * bh));
        const uint8_t* rp8[8];
        const uint16_t* rp16[8];
        int32_t rs[8];
        uint16_t wr[8];
        for (uint32_t r = 0; r < n_refs; ++r) {
            rp8[r] = r8[r].data();
            rp16[r] = r16[r].data();
            rs[r] = (int32_t)bw;
            wr[r] = (uint16_t)(16u + r * 3u);
            for (size_t i = 0; i < (size_t)bw * bh; ++i) {
                r8[r][i] = (uint8_t)(lcg_next(seed) & 0xFFu);
                r16[r][i] = (uint16_t)(lcg_next(seed) & 0x3FFu);
            }
        }
        std::vector<int16_t> win((size_t)bw * bh);
        for (size_t i = 0; i < win.size(); ++i) {
            win[i] = (int16_t)(lcg_next(seed) % 2048u);
        }
        for (size_t i = 0; i < (size_t)bw * bh; ++i) {
            s8[i] = (uint8_t)(lcg_next(seed) & 0xFFu);
            s16[i] = (uint16_t)(lcg_next(seed) & 0x3FFu);
        }
        std::vector<uint16_t> d8_ref((size_t)bw * bh, 17u), d8_got((size_t)bw * bh, 17u);
        std::vector<uint32_t> d16_ref((size_t)bw * bh, 19u), d16_got((size_t)bw * bh, 19u);

        svt_aom_setup_common_rtcd_internal(0u);
        svt_mcd_simd_degrain_ov_u8(d8_ref.data(), (int32_t)bw, s8.data(), (int32_t)bw,
                                   rp8, rs, n_refs, 64u, wr, win.data(), (int32_t)bw, bw, bh);
        svt_mcd_simd_degrain_ov_u16(d16_ref.data(), (int32_t)bw, s16.data(), (int32_t)bw,
                                    rp16, rs, n_refs, 64u, wr, win.data(), (int32_t)bw, bw, bh);
        for (EbCpuFlags fl : tiers) {
            if ((hw & fl) != fl) continue;
            std::fill(d8_got.begin(), d8_got.end(), 17u);
            std::fill(d16_got.begin(), d16_got.end(), 19u);
            svt_aom_setup_common_rtcd_internal(fl);
            svt_mcd_simd_degrain_ov_u8(d8_got.data(), (int32_t)bw, s8.data(), (int32_t)bw,
                                       rp8, rs, n_refs, 64u, wr, win.data(), (int32_t)bw, bw, bh);
            svt_mcd_simd_degrain_ov_u16(d16_got.data(), (int32_t)bw, s16.data(), (int32_t)bw,
                                        rp16, rs, n_refs, 64u, wr, win.data(), (int32_t)bw, bw, bh);
            EXPECT_EQ(d8_ref, d8_got) << "degrain_ov_u8 tr=4";
            EXPECT_EQ(d16_ref, d16_got) << "degrain_ov_u16 tr=4";
        }
    }
}

}  // namespace
