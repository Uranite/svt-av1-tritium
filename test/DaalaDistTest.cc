/*
 * Copyright (c) 2019, Alliance for Open Media. All rights reserved
 *
 * This source code is subject to the terms of the BSD 2 Clause License and
 * the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
 * was not distributed with this source code in the LICENSE file, you can
 * obtain it at https://www.aomedia.org/license/software-license. If the
 * Alliance for Open Media Patent License 1.0 was not distributed with this
 * source code in the PATENTS file, you can obtain it at
 * https://www.aomedia.org/license/patent-license.
 */

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

#include "gtest/gtest.h"
#include "definitions.h"
#include "random.h"
#include "svt_time.h"
#include "svt_malloc.h"
#include "util.h"
#include "utility.h"
#include "common_dsp_rtcd.h"
#include "daala_dist.h"
#include "mode_decision.h"

using svt_av1_test_tool::SVTRandom;
extern "C" void setup_test_env();

namespace {

// Test 1: svt_aom_od_compute_diff_and_filter_h
typedef void (*ComputeDiffAndFilterHFunc)(const uint16_t *x, uint32_t x_stride,
                                          const uint16_t *y, uint32_t y_stride,
                                          int32_t *tmp, uint32_t tmp_stride,
                                          uint32_t width, uint32_t height);

typedef std::tuple<uint32_t, uint32_t, ComputeDiffAndFilterHFunc,
                   ComputeDiffAndFilterHFunc>
    DiffFilterHParam;

class DaalaDiffFilterHTest : public ::testing::TestWithParam<DiffFilterHParam> {
  protected:
    DaalaDiffFilterHTest() {
        width_ = std::get<0>(GetParam());
        height_ = std::get<1>(GetParam());
        ref_func_ = std::get<2>(GetParam());
        tst_func_ = std::get<3>(GetParam());
    }

    void SetUp() override {
        x_stride_ = width_ + 8;
        y_stride_ = width_ + 16;
        tmp_stride_ = width_ + 4;

        x_ = (uint16_t *)svt_aom_memalign(
            32, sizeof(uint16_t) * x_stride_ * height_);
        y_ = (uint16_t *)svt_aom_memalign(
            32, sizeof(uint16_t) * y_stride_ * height_);
        tmp_ref_ = (int32_t *)svt_aom_memalign(
            32, sizeof(int32_t) * tmp_stride_ * (height_ + 1));
        tmp_tst_ = (int32_t *)svt_aom_memalign(
            32, sizeof(int32_t) * tmp_stride_ * (height_ + 1));
    }

    void TearDown() override {
        svt_aom_free(x_);
        svt_aom_free(y_);
        svt_aom_free(tmp_ref_);
        svt_aom_free(tmp_tst_);
    }

    void RunCheck() {
        SVTRandom rnd(0, 255);
        const int32_t kGuard = 0x5A3C1E2D;
        for (uint32_t i = 0; i < height_; i++) {
            for (uint32_t j = 0; j < width_; j++) {
                x_[i * x_stride_ + j] = rnd.random();
                y_[i * y_stride_ + j] = rnd.random();
            }
        }
        std::fill(tmp_ref_, tmp_ref_ + tmp_stride_ * (height_ + 1), kGuard);
        std::fill(tmp_tst_, tmp_tst_ + tmp_stride_ * (height_ + 1), kGuard);

        ref_func_(x_,
                  x_stride_,
                  y_,
                  y_stride_,
                  tmp_ref_,
                  tmp_stride_,
                  width_,
                  height_);
        tst_func_(x_,
                  x_stride_,
                  y_,
                  y_stride_,
                  tmp_tst_,
                  tmp_stride_,
                  width_,
                  height_);

        for (uint32_t i = 0; i < height_; i++) {
            for (uint32_t j = 0; j < width_; j++) {
                ASSERT_EQ(tmp_ref_[i * tmp_stride_ + j],
                          tmp_tst_[i * tmp_stride_ + j])
                    << "Mismatch at row " << i << ", col " << j;
            }
            for (uint32_t j = width_; j < tmp_stride_; j++) {
                ASSERT_EQ(tmp_tst_[i * tmp_stride_ + j], kGuard)
                    << "Write past row width at row " << i << ", col " << j;
            }
        }
        for (uint32_t j = 0; j < tmp_stride_; j++) {
            ASSERT_EQ(tmp_tst_[height_ * tmp_stride_ + j], kGuard)
                << "Write past row height at guard row col " << j;
        }
    }

    void RunSpeed() {
        SVTRandom rnd(0, 255);
        for (uint32_t i = 0; i < height_; i++) {
            for (uint32_t j = 0; j < width_; j++) {
                x_[i * x_stride_ + j] = rnd.random();
                y_[i * y_stride_ + j] = rnd.random();
            }
        }

        uint64_t start_sec, start_usec;
        uint64_t finish_sec, finish_usec;

        svt_av1_get_time(&start_sec, &start_usec);
        for (int k = 0; k < 100000; k++) {
            ref_func_(x_,
                      x_stride_,
                      y_,
                      y_stride_,
                      tmp_ref_,
                      tmp_stride_,
                      width_,
                      height_);
        }
        svt_av1_get_time(&finish_sec, &finish_usec);
        double ref_time = svt_av1_compute_overall_elapsed_time_ms(
            start_sec, start_usec, finish_sec, finish_usec);

        svt_av1_get_time(&start_sec, &start_usec);
        for (int k = 0; k < 100000; k++) {
            tst_func_(x_,
                      x_stride_,
                      y_,
                      y_stride_,
                      tmp_tst_,
                      tmp_stride_,
                      width_,
                      height_);
        }
        svt_av1_get_time(&finish_sec, &finish_usec);
        double tst_time = svt_av1_compute_overall_elapsed_time_ms(
            start_sec, start_usec, finish_sec, finish_usec);

        printf(
            "DaalaDiffFilterH [%ux%u]: Ref = %6.2f ms, Test = %6.2f ms "
            "(Speedup: %.2f)\n",
            width_,
            height_,
            ref_time,
            tst_time,
            tst_time > 0 ? (ref_time / tst_time) : 0.0);
    }

    uint32_t width_, height_;
    uint16_t *x_, *y_;
    int32_t *tmp_ref_, *tmp_tst_;
    uint32_t x_stride_, y_stride_, tmp_stride_;
    ComputeDiffAndFilterHFunc ref_func_;
    ComputeDiffAndFilterHFunc tst_func_;
};

TEST_P(DaalaDiffFilterHTest, Correctness) {
    RunCheck();
}

TEST_P(DaalaDiffFilterHTest, Speed) {
    RunSpeed();
}

// Test 2: svt_aom_od_filter_v
typedef void (*FilterVFunc)(const int32_t *tmp, uint32_t tmp_stride,
                            int32_t *e_lp, uint32_t e_lp_stride, uint32_t width,
                            uint32_t height);

typedef std::tuple<uint32_t, uint32_t, FilterVFunc, FilterVFunc> FilterVParam;

class DaalaFilterVTest : public ::testing::TestWithParam<FilterVParam> {
  protected:
    DaalaFilterVTest() {
        width_ = std::get<0>(GetParam());
        height_ = std::get<1>(GetParam());
        ref_func_ = std::get<2>(GetParam());
        tst_func_ = std::get<3>(GetParam());
    }

    void SetUp() override {
        tmp_stride_ = width_ + 8;
        e_lp_stride_ = width_ + 16;

        tmp_ = (int32_t *)svt_aom_memalign(
            32, sizeof(int32_t) * tmp_stride_ * height_);
        e_lp_ref_ = (int32_t *)svt_aom_memalign(
            32, sizeof(int32_t) * e_lp_stride_ * (height_ + 1));
        e_lp_tst_ = (int32_t *)svt_aom_memalign(
            32, sizeof(int32_t) * e_lp_stride_ * (height_ + 1));
    }

    void TearDown() override {
        svt_aom_free(tmp_);
        svt_aom_free(e_lp_ref_);
        svt_aom_free(e_lp_tst_);
    }

    void RunCheck() {
        SVTRandom rnd(-1000, 1000);
        const int32_t kGuard = 0x5A3C1E2D;
        for (uint32_t i = 0; i < height_; i++) {
            for (uint32_t j = 0; j < width_; j++) {
                tmp_[i * tmp_stride_ + j] = rnd.random();
            }
        }
        std::fill(e_lp_ref_, e_lp_ref_ + e_lp_stride_ * (height_ + 1), kGuard);
        std::fill(e_lp_tst_, e_lp_tst_ + e_lp_stride_ * (height_ + 1), kGuard);

        ref_func_(tmp_, tmp_stride_, e_lp_ref_, e_lp_stride_, width_, height_);
        tst_func_(tmp_, tmp_stride_, e_lp_tst_, e_lp_stride_, width_, height_);

        for (uint32_t i = 0; i < height_; i++) {
            for (uint32_t j = 0; j < width_; j++) {
                ASSERT_EQ(e_lp_ref_[i * e_lp_stride_ + j],
                          e_lp_tst_[i * e_lp_stride_ + j])
                    << "Mismatch at row " << i << ", col " << j;
            }
            for (uint32_t j = width_; j < e_lp_stride_; j++) {
                ASSERT_EQ(e_lp_tst_[i * e_lp_stride_ + j], kGuard)
                    << "Write past row width at row " << i << ", col " << j;
            }
        }
        for (uint32_t j = 0; j < e_lp_stride_; j++) {
            ASSERT_EQ(e_lp_tst_[height_ * e_lp_stride_ + j], kGuard)
                << "Write past row height at guard row col " << j;
        }
    }

    void RunSpeed() {
        SVTRandom rnd(-1000, 1000);
        for (uint32_t i = 0; i < height_; i++) {
            for (uint32_t j = 0; j < width_; j++) {
                tmp_[i * tmp_stride_ + j] = rnd.random();
            }
        }

        uint64_t start_sec, start_usec;
        uint64_t finish_sec, finish_usec;

        svt_av1_get_time(&start_sec, &start_usec);
        for (int k = 0; k < 100000; k++) {
            ref_func_(
                tmp_, tmp_stride_, e_lp_ref_, e_lp_stride_, width_, height_);
        }
        svt_av1_get_time(&finish_sec, &finish_usec);
        double ref_time = svt_av1_compute_overall_elapsed_time_ms(
            start_sec, start_usec, finish_sec, finish_usec);

        svt_av1_get_time(&start_sec, &start_usec);
        for (int k = 0; k < 100000; k++) {
            tst_func_(
                tmp_, tmp_stride_, e_lp_tst_, e_lp_stride_, width_, height_);
        }
        svt_av1_get_time(&finish_sec, &finish_usec);
        double tst_time = svt_av1_compute_overall_elapsed_time_ms(
            start_sec, start_usec, finish_sec, finish_usec);

        printf(
            "DaalaFilterV [%ux%u]: Ref = %6.2f ms, Test = %6.2f ms (Speedup: "
            "%.2f)\n",
            width_,
            height_,
            ref_time,
            tst_time,
            tst_time > 0 ? (ref_time / tst_time) : 0.0);
    }

    uint32_t width_, height_;
    int32_t *tmp_;
    int32_t *e_lp_ref_, *e_lp_tst_;
    uint32_t tmp_stride_, e_lp_stride_;
    FilterVFunc ref_func_;
    FilterVFunc tst_func_;
};

TEST_P(DaalaFilterVTest, Correctness) {
    RunCheck();
}

TEST_P(DaalaFilterVTest, Speed) {
    RunSpeed();
}

// Test 3: svt_aom_od_compute_var_and_dist_8x8
typedef void (*ComputeVarDist8x8Func)(const uint16_t *x, uint32_t x_stride,
                                      const uint16_t *y, uint32_t y_stride,
                                      const int32_t *e_lp, uint32_t e_lp_stride,
                                      uint32_t *varx, uint32_t *vary,
                                      uint64_t *sum_e_lp_sq);

typedef std::tuple<ComputeVarDist8x8Func, ComputeVarDist8x8Func>
    VarDist8x8Param;

class DaalaVarDist8x8Test : public ::testing::TestWithParam<VarDist8x8Param> {
  protected:
    DaalaVarDist8x8Test() {
        ref_func_ = std::get<0>(GetParam());
        tst_func_ = std::get<1>(GetParam());
    }

    void SetUp() override {
        x_stride_ = 16;
        y_stride_ = 24;
        e_lp_stride_ = 12;

        x_ = (uint16_t *)svt_aom_memalign(32, sizeof(uint16_t) * x_stride_ * 8);
        y_ = (uint16_t *)svt_aom_memalign(32, sizeof(uint16_t) * y_stride_ * 8);
        e_lp_ =
            (int32_t *)svt_aom_memalign(32, sizeof(int32_t) * e_lp_stride_ * 8);
    }

    void TearDown() override {
        svt_aom_free(x_);
        svt_aom_free(y_);
        svt_aom_free(e_lp_);
    }

    void RunCheck() {
        SVTRandom rnd_p(0, 255);
        SVTRandom rnd_e(-10000, 10000);
        for (int i = 0; i < 8; i++) {
            for (int j = 0; j < 8; j++) {
                x_[i * x_stride_ + j] = rnd_p.random();
                y_[i * y_stride_ + j] = rnd_p.random();
                e_lp_[i * e_lp_stride_ + j] = rnd_e.random();
            }
        }

        uint32_t varx_ref[9] = {0};
        uint32_t vary_ref[9] = {0};
        uint64_t sum_ref = 0;

        uint32_t varx_tst[9] = {0};
        uint32_t vary_tst[9] = {0};
        uint64_t sum_tst = 0;

        ref_func_(x_,
                  x_stride_,
                  y_,
                  y_stride_,
                  e_lp_,
                  e_lp_stride_,
                  varx_ref,
                  vary_ref,
                  &sum_ref);
        tst_func_(x_,
                  x_stride_,
                  y_,
                  y_stride_,
                  e_lp_,
                  e_lp_stride_,
                  varx_tst,
                  vary_tst,
                  &sum_tst);

        ASSERT_EQ(sum_ref, sum_tst) << "Sum of squares mismatch";
        for (int k = 0; k < 9; k++) {
            ASSERT_EQ(varx_ref[k], varx_tst[k])
                << "VarX mismatch at index " << k;
            ASSERT_EQ(vary_ref[k], vary_tst[k])
                << "VarY mismatch at index " << k;
        }
    }

    void RunSpeed() {
        SVTRandom rnd_p(0, 255);
        SVTRandom rnd_e(-10000, 10000);
        for (int i = 0; i < 8; i++) {
            for (int j = 0; j < 8; j++) {
                x_[i * x_stride_ + j] = rnd_p.random();
                y_[i * y_stride_ + j] = rnd_p.random();
                e_lp_[i * e_lp_stride_ + j] = rnd_e.random();
            }
        }

        uint32_t varx_ref[9] = {0};
        uint32_t vary_ref[9] = {0};
        uint64_t sum_ref = 0;

        uint32_t varx_tst[9] = {0};
        uint32_t vary_tst[9] = {0};
        uint64_t sum_tst = 0;

        uint64_t start_sec, start_usec;
        uint64_t finish_sec, finish_usec;

        svt_av1_get_time(&start_sec, &start_usec);
        for (int k = 0; k < 200000; k++) {
            ref_func_(x_,
                      x_stride_,
                      y_,
                      y_stride_,
                      e_lp_,
                      e_lp_stride_,
                      varx_ref,
                      vary_ref,
                      &sum_ref);
        }
        svt_av1_get_time(&finish_sec, &finish_usec);
        double ref_time = svt_av1_compute_overall_elapsed_time_ms(
            start_sec, start_usec, finish_sec, finish_usec);

        svt_av1_get_time(&start_sec, &start_usec);
        for (int k = 0; k < 200000; k++) {
            tst_func_(x_,
                      x_stride_,
                      y_,
                      y_stride_,
                      e_lp_,
                      e_lp_stride_,
                      varx_tst,
                      vary_tst,
                      &sum_tst);
        }
        svt_av1_get_time(&finish_sec, &finish_usec);
        double tst_time = svt_av1_compute_overall_elapsed_time_ms(
            start_sec, start_usec, finish_sec, finish_usec);

        printf(
            "DaalaVarDist8x8: Ref = %6.2f ms, Test = %6.2f ms (Speedup: "
            "%.2f)\n",
            ref_time,
            tst_time,
            tst_time > 0 ? (ref_time / tst_time) : 0.0);
    }

    uint16_t *x_, *y_;
    int32_t *e_lp_;
    uint32_t x_stride_, y_stride_, e_lp_stride_;
    ComputeVarDist8x8Func ref_func_;
    ComputeVarDist8x8Func tst_func_;
};

TEST_P(DaalaVarDist8x8Test, Correctness) {
    RunCheck();
}

TEST_P(DaalaVarDist8x8Test, Speed) {
    RunSpeed();
}

class DaalaFullDistTest : public ::testing::Test {
  protected:
    void SetUp() override { setup_test_env(); }
    static void fill_flat(uint16_t *x, uint16_t *y, int w, int h, int delta) {
        for (int i = 0; i < w * h; i++) {
            x[i] = 128;
            y[i] = (uint16_t)(128 + delta);
        }
    }
    static void fill_textured(uint16_t *x, uint16_t *y, int w, int h, int delta) {
        for (int i = 0; i < h; i++) {
            for (int j = 0; j < w; j++) {
                uint16_t base = ((i ^ j) & 1) ? 100 : 150;
                x[i * w + j] = base;
                y[i * w + j] = (uint16_t)(base + delta);
            }
        }
    }
};

TEST_F(DaalaFullDistTest, IdenticalIsZero) {
    const int sizes[] = {8, 16, 32};
    for (int s : sizes) {
        uint16_t x[MAX_TX_SQUARE] = {0};
        uint16_t y[MAX_TX_SQUARE] = {0};
        for (int i = 0; i < s * s; i++) {
            x[i] = y[i] = (uint16_t)((i * 37 + (i >> 3) * 11) & 0xFF);
        }
        for (int q : {0, 99, 210, 255}) {
            for (int masking : {0, 1}) {
                ASSERT_DOUBLE_EQ(svt_aom_od_compute_dist(x, y, s, s, q, masking), 0.0)
                    << "size=" << s << " q=" << q << " masking=" << masking;
            }
        }
    }
}

TEST_F(DaalaFullDistTest, QindexKnots) {
    uint16_t x[8 * 8];
    uint16_t y[8 * 8];
    fill_flat(x, y, 8, 8, 10);
    const int qindexes[] = {0, 16, 43, 99, 128, 209, 210, 255};
    double    prev       = 0.0;
    for (int q : qindexes) {
        double d = svt_aom_od_compute_dist(x, y, 8, 8, q, 1);
        ASSERT_TRUE(std::isfinite(d));
        ASSERT_GE(d, 0.0);
        ASSERT_GT(d, 0.0) << "q=" << q;
        if (prev > 0.0) {
            ASSERT_LE(d, prev + 1e-6) << "q=" << q;
        }
        prev = d;
    }
}

TEST_F(DaalaFullDistTest, TextureVsFlat) {
    uint16_t flat_x[16 * 16];
    uint16_t flat_y[16 * 16];
    uint16_t tex_x[16 * 16];
    uint16_t tex_y[16 * 16];
    fill_flat(flat_x, flat_y, 16, 16, 10);
    fill_textured(tex_x, tex_y, 16, 16, 10);
    const double flat_d = svt_aom_od_compute_dist(flat_x, flat_y, 16, 16, 100, 1);
    const double tex_d  = svt_aom_od_compute_dist(tex_x, tex_y, 16, 16, 100, 1);
    ASSERT_TRUE(std::isfinite(flat_d));
    ASSERT_TRUE(std::isfinite(tex_d));
    ASSERT_GT(flat_d, tex_d);
    ASSERT_DOUBLE_EQ(svt_aom_od_compute_dist(flat_x, flat_y, 16, 16, 100, 1), flat_d);
}

TEST_F(DaalaFullDistTest, ActivityMaskingDiffers) {
    uint16_t x[32 * 32];
    uint16_t y[32 * 32];
    fill_textured(x, y, 32, 32, 12);
    const double d0 = svt_aom_od_compute_dist(x, y, 32, 32, 100, 0);
    const double d1 = svt_aom_od_compute_dist(x, y, 32, 32, 100, 1);
    ASSERT_TRUE(std::isfinite(d0));
    ASSERT_TRUE(std::isfinite(d1));
    ASSERT_NE(d0, d1);
}

class DaalaWrapperDimensionTest : public ::testing::Test {
  protected:
    void SetUp() override { setup_test_env(); }
    static uint64_t reference(uint16_t *src, uint16_t *rec, uint32_t w, uint32_t h, uint32_t bit_depth,
                              int32_t qindex, int activity_masking) {
        const uint32_t cw = (w + 7u) & ~7u;
        const uint32_t ch = (h + 7u) & ~7u;
        uint16_t       xp[MAX_TX_SQUARE];
        uint16_t       yp[MAX_TX_SQUARE];
        const uint32_t shift = bit_depth > 8 ? bit_depth - 8 : 0;
        for (uint32_t i = 0; i < h; i++) {
            for (uint32_t j = 0; j < w; j++) {
                uint16_t sv = src[i * w + j];
                uint16_t rv = rec[i * w + j];
                if (bit_depth > 8) {
                    sv >>= shift;
                    rv >>= shift;
                }
                xp[i * cw + j] = sv;
                yp[i * cw + j] = rv;
            }
            for (uint32_t j = w; j < cw; j++) {
                xp[i * cw + j] = xp[i * cw + w - 1];
                yp[i * cw + j] = yp[i * cw + w - 1];
            }
        }
        for (uint32_t i = h; i < ch; i++) {
            for (uint32_t j = 0; j < cw; j++) {
                xp[i * cw + j] = xp[(h - 1) * cw + j];
                yp[i * cw + j] = yp[(h - 1) * cw + j];
            }
        }
        double d = svt_aom_od_compute_dist(xp, yp, (int)cw, (int)ch, qindex, activity_masking);
        d *= (double)(w * h) / (double)(cw * ch);
        uint64_t out = (uint64_t)d;
        if (bit_depth > 8) {
            out <<= 2 * (bit_depth - 8);
        }
        return out;
    }
};

TEST_F(DaalaWrapperDimensionTest, EdgeReplicationAndNormalization) {
    struct Dim {
        uint32_t w, h;
    };
    const Dim dims[] = {
        {4, 4}, {4, 8}, {8, 4}, {4, 16}, {8, 12}, {12, 8}, {12, 12}, {20, 20}, {63, 63}, {60, 4}, {4, 60}};
    const uint32_t guard = 0xA5A55A5Au;
    for (bool hbd : {false, true}) {
        for (const Dim &d : dims) {
            const uint32_t w       = d.w;
            const uint32_t h       = d.h;
            const uint32_t stride  = ((w + 7u) & ~7u) + 24u;
            const uint32_t rows    = h + 8u;
            const uint32_t offset  = 4u * stride + 4u;
            const size_t   elems   = (size_t)stride * rows;
            const size_t   bytes   = elems * (hbd ? sizeof(uint16_t) : sizeof(uint8_t));
            uint8_t       *src_buf = (uint8_t *)svt_aom_memalign(32, bytes);
            uint8_t       *rec_buf = (uint8_t *)svt_aom_memalign(32, bytes);
            uint16_t       src_ref[MAX_TX_SQUARE];
            uint16_t       rec_ref[MAX_TX_SQUARE];
            if (hbd) {
                std::fill((uint16_t *)src_buf, (uint16_t *)(src_buf + bytes), (uint16_t)guard);
                std::fill((uint16_t *)rec_buf, (uint16_t *)(rec_buf + bytes), (uint16_t)guard);
            } else {
                std::fill(src_buf, src_buf + bytes, (uint8_t)(guard & 0xFFu));
                std::fill(rec_buf, rec_buf + bytes, (uint8_t)(guard & 0xFFu));
            }
            for (uint32_t i = 0; i < h; i++) {
                for (uint32_t j = 0; j < w; j++) {
                    uint32_t v = (uint32_t)(((i * 73u + j * 29u + 17u) ^ (i * 5u)) & 0xFFu);
                    uint16_t sv = hbd ? (uint16_t)((v << 2) | (v & 3u)) : (uint16_t)v;
                    uint16_t rv = hbd ? (uint16_t)((((v + 13u) & 0xFFu) << 2) | ((v + 13u) & 3u))
                                      : (uint16_t)((v + 13u) & 0xFFu);
                    if (hbd) {
                        ((uint16_t *)src_buf)[offset + i * stride + j] = sv;
                        ((uint16_t *)rec_buf)[offset + i * stride + j] = rv;
                    } else {
                        src_buf[offset + i * stride + j] = (uint8_t)sv;
                        rec_buf[offset + i * stride + j] = (uint8_t)rv;
                    }
                    src_ref[i * w + j] = sv;
                    rec_ref[i * w + j] = rv;
                }
            }
            const uint32_t bit_depth = hbd ? EB_TEN_BIT : EB_EIGHT_BIT;
            uint64_t       got       = svt_spatial_full_distortion_daala_kernel(
                src_buf, offset, stride, rec_buf, offset, stride, w, h, bit_depth, 100, 1);
            uint64_t expected = reference(src_ref, rec_ref, w, h, bit_depth, 100, 1);
            ASSERT_EQ(got, expected) << "dims=" << w << "x" << h << " hbd=" << hbd;
            ASSERT_EQ(svt_spatial_full_distortion_daala_kernel(
                          src_buf, offset, stride, src_buf, offset, stride, w, h, bit_depth, 100, 1),
                      0u);
            for (uint32_t i = 0; i < rows; i++) {
                for (uint32_t j = 0; j < stride; j++) {
                    const bool active = i >= 4u && i < 4u + h && j >= 4u && j < 4u + w;
                    if (active) {
                        continue;
                    }
                    if (hbd) {
                        ASSERT_EQ(((uint16_t *)src_buf)[i * stride + j], (uint16_t)guard);
                        ASSERT_EQ(((uint16_t *)rec_buf)[i * stride + j], (uint16_t)guard);
                    } else {
                        ASSERT_EQ(src_buf[i * stride + j], (uint8_t)(guard & 0xFFu));
                        ASSERT_EQ(rec_buf[i * stride + j], (uint8_t)(guard & 0xFFu));
                    }
                }
            }
            svt_aom_free(src_buf);
            svt_aom_free(rec_buf);
        }
    }
}

TEST_F(DaalaWrapperDimensionTest, ZeroDimensions) {
    uint8_t dummy[64] = {0};
    ASSERT_EQ(svt_spatial_full_distortion_daala_kernel(
                  dummy, 0, 8, dummy, 0, 8, 0, 8, EB_EIGHT_BIT, 100, 1),
              0u);
    ASSERT_EQ(svt_spatial_full_distortion_daala_kernel(
                  dummy, 0, 8, dummy, 0, 8, 8, 0, EB_EIGHT_BIT, 100, 1),
              0u);
}

class DaalaHbdScalingTest : public ::testing::Test {
  protected:
    void SetUp() override { setup_test_env(); }
    static void fill_scaled(uint8_t *src8, uint8_t *rec8, uint16_t *src10, uint16_t *rec10, int w, int h,
                            int stride8, int stride10) {
        for (int i = 0; i < h; i++) {
            for (int j = 0; j < w; j++) {
                uint8_t sv = (uint8_t)((i * 37 + j * 11 + 5) & 0xFF);
                uint8_t rv = (uint8_t)((i * 19 + j * 23 + 91) & 0xFF);
                src8[i * stride8 + j] = sv;
                rec8[i * stride8 + j] = rv;
                src10[i * stride10 + j] = (uint16_t)((sv << 2) | 3);
                rec10[i * stride10 + j] = (uint16_t)((rv << 2) | 2);
            }
        }
    }
};

TEST_F(DaalaHbdScalingTest, RawBitDepthContract) {
    uint8_t  src8[12 * 12], rec8[12 * 12];
    uint16_t src10[12 * 12], rec10[12 * 12];
    fill_scaled(src8, rec8, src10, rec10, 12, 12, 12, 12);
    for (int q : {0, 99, 255}) {
        uint64_t d8 = svt_spatial_full_distortion_daala_kernel(
            src8, 0, 12, rec8, 0, 12, 12, 12, EB_EIGHT_BIT, q, 1);
        uint64_t d10 = svt_spatial_full_distortion_daala_kernel(
            (uint8_t *)src10, 0, 12, (uint8_t *)rec10, 0, 12, 12, 12, EB_TEN_BIT, q, 1);
        ASSERT_EQ(d10, d8 << 4) << "q=" << q;
        ASSERT_EQ(svt_aom_daala_to_md_scale(d10), d8 << 8) << "q=" << q;
    }
}

TEST_F(DaalaHbdScalingTest, MdNoActivityContract) {
    // Zero area returns 0.
    uint8_t dummy[64] = {};
    ASSERT_EQ(svt_spatial_full_distortion_daala_md_kernel(
                  dummy, 0, 8, dummy, 0, 8, 0, 8, EB_EIGHT_BIT),
              0u);
    ASSERT_EQ(svt_spatial_full_distortion_daala_md_kernel(
                  dummy, 0, 8, dummy, 0, 8, 8, 0, EB_EIGHT_BIT),
              0u);

    // Non-multiple-of-8 12x12 input: identical = 0, deterministic, HBD == d8 << 4.
    uint8_t  src8[12 * 12], rec8[12 * 12];
    uint16_t src10[12 * 12], rec10[12 * 12];
    fill_scaled(src8, rec8, src10, rec10, 12, 12, 12, 12);

    ASSERT_EQ(svt_spatial_full_distortion_daala_md_kernel(
                  src8, 0, 12, src8, 0, 12, 12, 12, EB_EIGHT_BIT),
              0u);
    ASSERT_EQ(svt_spatial_full_distortion_daala_md_kernel(
                  (uint8_t *)src10, 0, 12, (uint8_t *)src10, 0, 12, 12, 12, EB_TEN_BIT),
              0u);

    uint64_t d8_a = svt_spatial_full_distortion_daala_md_kernel(
        src8, 0, 12, rec8, 0, 12, 12, 12, EB_EIGHT_BIT);
    uint64_t d8_b = svt_spatial_full_distortion_daala_md_kernel(
        src8, 0, 12, rec8, 0, 12, 12, 12, EB_EIGHT_BIT);
    uint64_t d10 = svt_spatial_full_distortion_daala_md_kernel(
        (uint8_t *)src10, 0, 12, (uint8_t *)rec10, 0, 12, 12, 12, EB_TEN_BIT);
    ASSERT_GT(d8_a, 0u);
    ASSERT_EQ(d8_a, d8_b);
    ASSERT_EQ(d10, d8_a << 4);
    ASSERT_EQ(svt_aom_daala_to_md_scale(d10), d8_a << 8);

    // Non-multiple-of-8 padding ignores garbage outside (area_width, area_height).
    uint8_t src_pad[16 * 16], rec_pad[16 * 16];
    memset(src_pad, 0xFE, sizeof(src_pad));
    memset(rec_pad, 0x01, sizeof(rec_pad));
    for (int i = 0; i < 12; ++i) {
        memcpy(src_pad + i * 16, src8 + i * 12, 12);
        memcpy(rec_pad + i * 16, rec8 + i * 12, 12);
    }
    uint64_t d8_pad = svt_spatial_full_distortion_daala_md_kernel(
        src_pad, 0, 16, rec_pad, 0, 16, 12, 12, EB_EIGHT_BIT);
    ASSERT_EQ(d8_pad, d8_a);

    // MD path is activity-invariant: flat vs. textured blocks with identical error and zero
    // variance difference produce the exact same MD score, while standard od_compute_dist
    // scales down the higher-variance block.
    uint16_t smooth_x[64], smooth_y[64], tex_x[64], tex_y[64];
    for (int i = 0; i < 64; ++i) {
        smooth_x[i] = 128;
        smooth_y[i] = 132;
        int pat     = ((i ^ (i >> 3)) & 1) ? 40 : -40;
        tex_x[i]    = (uint16_t)(128 + pat);
        tex_y[i]    = (uint16_t)(128 + pat + 4);
    }
    const double std_smooth = svt_aom_od_compute_dist(smooth_x, smooth_y, 8, 8, 99, 1);
    const double std_tex    = svt_aom_od_compute_dist(tex_x, tex_y, 8, 8, 99, 1);
    const double md_smooth  = svt_aom_od_compute_dist_md(smooth_x, smooth_y, 8, 8);
    const double md_tex     = svt_aom_od_compute_dist_md(tex_x, tex_y, 8, 8);
    ASSERT_GT(std_smooth, std_tex);
    ASSERT_DOUBLE_EQ(md_smooth, md_tex);
}

TEST_F(DaalaFullDistTest, FastPowAccuracy) {
    double max_rel_1_3 = 0.0;
    for (int e = -2; e <= 16; ++e) {
        const double base = std::ldexp(1.0, e);
        for (int s = 0; s <= 256; ++s) {
            const double x = base * (1.0 + (double)s / 256.0);
            if (x < 0.25 || x > 65536.25) {
                continue;
            }
            const double ref3 = std::pow(x, -1.0 / 3.0);
            const double got3 = svt_aom_daala_fast_pow_neg_1_3(x);
            max_rel_1_3       = std::max(max_rel_1_3, std::fabs(got3 - ref3) / ref3);
        }
    }
    EXPECT_LT(max_rel_1_3, 1e-4) << "max_rel_1_3=" << max_rel_1_3;

    // Out-of-range fallback matches std::pow.
    for (double x : {0.01, 1e9}) {
        EXPECT_NEAR(svt_aom_daala_fast_pow_neg_1_3(x), std::pow(x, -1.0 / 3.0), 1e-12 * std::pow(x, -1.0 / 3.0));
    }
}

TEST_F(DaalaHbdScalingTest, CachedAndStridedParity) {
    struct Dim {
        uint32_t w, h;
    };
    const Dim dims[] = {{8, 8}, {16, 8}, {8, 32}, {16, 16}, {32, 32}, {64, 64}, {4, 4}, {12, 8}, {20, 12}, {63, 63}};
    SVTRandom rnd(0, 255);
    for (const Dim &d : dims) {
        const uint32_t w       = d.w;
        const uint32_t h       = d.h;
        const uint32_t s_str   = w + 19u;
        const uint32_t r_str   = w + 23u;
        const uint32_t s_off   = 2u * s_str + 3u;
        const uint32_t r_off   = 1u * r_str + 5u;
        const uint32_t s_elems = s_str * (h + 4u);
        const uint32_t r_elems = r_str * (h + 4u);

        uint8_t  *src8  = (uint8_t *)svt_aom_memalign(32, s_elems);
        uint8_t  *rec8  = (uint8_t *)svt_aom_memalign(32, r_elems);
        uint16_t *src10 = (uint16_t *)svt_aom_memalign(32, s_elems * sizeof(uint16_t));
        uint16_t *rec10 = (uint16_t *)svt_aom_memalign(32, r_elems * sizeof(uint16_t));
        memset(src8, 0xA5, s_elems);
        memset(rec8, 0x5A, r_elems);
        for (uint32_t i = 0; i < s_elems; ++i) src10[i] = 0x3FFu;
        for (uint32_t i = 0; i < r_elems; ++i) rec10[i] = 0x155u;

        for (uint32_t i = 0; i < h; ++i) {
            for (uint32_t j = 0; j < w; ++j) {
                uint8_t sv              = (uint8_t)rnd.random();
                src8[s_off + i * s_str + j]  = sv;
                src10[s_off + i * s_str + j] = (uint16_t)((sv << 2) | (j & 3u));
            }
        }

        DaalaSourceCache cache8, cache10;
        cache8.valid  = 0;
        cache10.valid = 0;
        for (int trial = 0; trial < 3; ++trial) {
            for (uint32_t i = 0; i < h; ++i) {
                for (uint32_t j = 0; j < w; ++j) {
                    uint8_t rv              = (uint8_t)rnd.random();
                    rec8[r_off + i * r_str + j]  = rv;
                    rec10[r_off + i * r_str + j] = (uint16_t)((rv << 2) | ((i + trial) & 3u));
                }
            }
            const uint64_t ref8 = svt_spatial_full_distortion_daala_md_kernel(
                src8, s_off, s_str, rec8, r_off, r_str, w, h, EB_EIGHT_BIT);
            const uint64_t got8 = svt_spatial_full_distortion_daala_md_cached_kernel(
                src8, s_off, s_str, rec8, r_off, r_str, w, h, EB_EIGHT_BIT, &cache8);
            ASSERT_EQ(got8, ref8) << "8b " << w << "x" << h << " trial=" << trial;
            ASSERT_EQ(cache8.valid, 1u);

            const uint64_t ref10 = svt_spatial_full_distortion_daala_md_kernel(
                (uint8_t *)src10, s_off, s_str, (uint8_t *)rec10, r_off, r_str, w, h, EB_TEN_BIT);
            const uint64_t got10 = svt_spatial_full_distortion_daala_md_cached_kernel(
                (uint8_t *)src10, s_off, s_str, (uint8_t *)rec10, r_off, r_str, w, h, EB_TEN_BIT, &cache10);
            ASSERT_EQ(got10, ref10) << "10b " << w << "x" << h << " trial=" << trial;
            ASSERT_EQ(got10, got8 << 4) << "hbd " << w << "x" << h << " trial=" << trial;
            ASSERT_EQ(cache10.valid, 1u);
        }

        if ((w & 7u) == 0 && (h & 7u) == 0 && w >= 8 && h >= 8) {
            uint16_t xbuf[MAX_TX_SQUARE], ybuf[MAX_TX_SQUARE];
            for (uint32_t i = 0; i < h; ++i) {
                for (uint32_t j = 0; j < w; ++j) {
                    xbuf[i * w + j] = src8[s_off + i * s_str + j];
                    ybuf[i * w + j] = rec8[r_off + i * r_str + j];
                }
            }
            const double d_ref = svt_aom_od_compute_dist_md(xbuf, ybuf, (int)w, (int)h);
            const double d_u8 = svt_aom_od_compute_dist_md_u8_strided(
                src8 + s_off, s_str, rec8 + r_off, r_str, (int)w, (int)h, NULL);
            const double d_u10 = svt_aom_od_compute_dist_md_u10_strided(
                src10 + s_off, s_str, rec10 + r_off, r_str, (int)w, (int)h, NULL);
            ASSERT_DOUBLE_EQ(d_u8, d_ref);
            ASSERT_DOUBLE_EQ(d_u10, d_ref);
        }

        svt_aom_free(src8);
        svt_aom_free(rec8);
        svt_aom_free(src10);
        svt_aom_free(rec10);
    }
}

#ifdef ARCH_X86_64
typedef void (*ComputeDiffAndFilterHU8Func)(const uint8_t *x, uint32_t x_stride, const uint8_t *y, uint32_t y_stride,
                                            int32_t *tmp, uint32_t tmp_stride, uint32_t width, uint32_t height);
typedef std::tuple<uint32_t, uint32_t, ComputeDiffAndFilterHU8Func, ComputeDiffAndFilterHU8Func> DiffFilterHU8Param;

class DaalaDiffFilterHU8Test : public ::testing::TestWithParam<DiffFilterHU8Param> {
  protected:
    void SetUp() override {
        width_      = std::get<0>(GetParam());
        height_     = std::get<1>(GetParam());
        ref_func_   = std::get<2>(GetParam());
        tst_func_   = std::get<3>(GetParam());
        x_stride_   = width_ + 9;
        y_stride_   = width_ + 17;
        tmp_stride_ = width_ + 5;
        x_          = (uint8_t *)svt_aom_memalign(32, (size_t)x_stride_ * height_);
        y_          = (uint8_t *)svt_aom_memalign(32, (size_t)y_stride_ * height_);
        tmp_ref_    = (int32_t *)svt_aom_memalign(32, sizeof(int32_t) * tmp_stride_ * (height_ + 1));
        tmp_tst_    = (int32_t *)svt_aom_memalign(32, sizeof(int32_t) * tmp_stride_ * (height_ + 1));
    }
    void TearDown() override {
        svt_aom_free(x_);
        svt_aom_free(y_);
        svt_aom_free(tmp_ref_);
        svt_aom_free(tmp_tst_);
    }
    uint32_t                    width_, height_, x_stride_, y_stride_, tmp_stride_;
    uint8_t                    *x_, *y_;
    int32_t                    *tmp_ref_, *tmp_tst_;
    ComputeDiffAndFilterHU8Func ref_func_, tst_func_;
};

TEST_P(DaalaDiffFilterHU8Test, Correctness) {
    SVTRandom     rnd(0, 255);
    const int32_t kGuard = 0x5A3C1E2D;
    for (uint32_t i = 0; i < height_; ++i) {
        for (uint32_t j = 0; j < width_; ++j) {
            x_[i * x_stride_ + j] = (uint8_t)rnd.random();
            y_[i * y_stride_ + j] = (uint8_t)rnd.random();
        }
    }
    std::fill(tmp_ref_, tmp_ref_ + tmp_stride_ * (height_ + 1), kGuard);
    std::fill(tmp_tst_, tmp_tst_ + tmp_stride_ * (height_ + 1), kGuard);
    ref_func_(x_, x_stride_, y_, y_stride_, tmp_ref_, tmp_stride_, width_, height_);
    tst_func_(x_, x_stride_, y_, y_stride_, tmp_tst_, tmp_stride_, width_, height_);
    for (uint32_t i = 0; i < height_; ++i) {
        for (uint32_t j = 0; j < width_; ++j) {
            ASSERT_EQ(tmp_ref_[i * tmp_stride_ + j], tmp_tst_[i * tmp_stride_ + j]);
        }
        for (uint32_t j = width_; j < tmp_stride_; ++j) {
            ASSERT_EQ(tmp_tst_[i * tmp_stride_ + j], kGuard);
        }
    }
    for (uint32_t j = 0; j < tmp_stride_; ++j) {
        ASSERT_EQ(tmp_tst_[height_ * tmp_stride_ + j], kGuard);
    }
}

TEST_P(DaalaDiffFilterHU8Test, Speed) {
    SVTRandom rnd(0, 255);
    for (uint32_t i = 0; i < height_; ++i) {
        for (uint32_t j = 0; j < width_; ++j) {
            x_[i * x_stride_ + j] = (uint8_t)rnd.random();
            y_[i * y_stride_ + j] = (uint8_t)rnd.random();
        }
    }
    uint64_t s0, u0, s1, u1;
    svt_av1_get_time(&s0, &u0);
    for (int k = 0; k < 100000; ++k) ref_func_(x_, x_stride_, y_, y_stride_, tmp_ref_, tmp_stride_, width_, height_);
    svt_av1_get_time(&s1, &u1);
    const double ref_ms = svt_av1_compute_overall_elapsed_time_ms(s0, u0, s1, u1);
    svt_av1_get_time(&s0, &u0);
    for (int k = 0; k < 100000; ++k) tst_func_(x_, x_stride_, y_, y_stride_, tmp_tst_, tmp_stride_, width_, height_);
    svt_av1_get_time(&s1, &u1);
    const double tst_ms = svt_av1_compute_overall_elapsed_time_ms(s0, u0, s1, u1);
    printf("DaalaDiffFilterHU8 [%ux%u]: Ref = %6.2f ms, Test = %6.2f ms (Speedup: %.2f)\n",
           width_,
           height_,
           ref_ms,
           tst_ms,
           tst_ms > 0 ? ref_ms / tst_ms : 0.0);
}

TEST(DaalaAuxKernelsTest, VarAndVarYDistParity) {
    SVTRandom      rnd10(0, 1023);
    SVTRandom      rnde(-100000, 100000);
    const uint32_t xs = 19, ys = 23, es = 13;
    uint16_t       x16[xs * 8], y16[ys * 8], x10[xs * 8], y10[ys * 8];
    uint8_t        x8[xs * 8], y8[ys * 8];
    int32_t        e_lp[es * 8];
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            uint16_t xv      = (uint16_t)rnd10.random();
            uint16_t yv      = (uint16_t)rnd10.random();
            x10[i * xs + j]  = xv;
            y10[i * ys + j]  = yv;
            x16[i * xs + j]  = xv >> 2;
            y16[i * ys + j]  = yv >> 2;
            x8[i * xs + j]   = (uint8_t)(xv >> 2);
            y8[i * ys + j]   = (uint8_t)(yv >> 2);
            e_lp[i * es + j] = rnde.random();
        }
    }

    uint32_t vref[9], vtst[9];
    uint64_t sref = 0, stst = 0;
    auto     chk_v = [&](const char *name) {
        for (int k = 0; k < 9; ++k) ASSERT_EQ(vref[k], vtst[k]) << name << " k=" << k;
    };

    const uint32_t dims[][2] = {
        {1, 1}, {2, 2}, {7, 4}, {8, 8}, {12, 8}, {15, 3}, {16, 16}, {17, 5}, {20, 12},
        {31, 4}, {32, 32}, {33, 6}, {64, 64}};
    for (const auto &dm : dims) {
        const uint32_t w = dm[0], h = dm[1], xst = w + 11, yst = w + 15, tst = w + 7;
        const int32_t  kGuard = 0x5A3C1E2D;
        uint16_t      *xa     = (uint16_t *)svt_aom_memalign(32, sizeof(uint16_t) * (xst * h + 3));
        uint16_t      *ya     = (uint16_t *)svt_aom_memalign(32, sizeof(uint16_t) * (yst * h + 5));
        int32_t       *tr     = (int32_t *)svt_aom_memalign(32, sizeof(int32_t) * tst * (h + 1));
        int32_t       *tt     = (int32_t *)svt_aom_memalign(32, sizeof(int32_t) * tst * (h + 1));
        uint16_t      *xo     = xa + 1;
        uint16_t      *yo     = ya + 3;
        for (uint32_t i = 0; i < h; ++i) {
            for (uint32_t j = 0; j < w; ++j) {
                xo[i * xst + j] = (uint16_t)rnd10.random();
                yo[i * yst + j] = (uint16_t)rnd10.random();
            }
        }
        std::fill(tr, tr + tst * (h + 1), kGuard);
        svt_aom_od_compute_diff_and_filter_h_u10_c(xo, xst, yo, yst, tr, tst, w, h);
        for (int impl = 0; impl < 2; ++impl) {
            std::fill(tt, tt + tst * (h + 1), kGuard);
            if (impl == 0) {
                svt_aom_od_compute_diff_and_filter_h_u10_sse4_1(xo, xst, yo, yst, tt, tst, w, h);
            } else {
                svt_aom_od_compute_diff_and_filter_h_u10_avx2(xo, xst, yo, yst, tt, tst, w, h);
            }
            for (uint32_t i = 0; i < h; ++i) {
                for (uint32_t j = 0; j < w; ++j) ASSERT_EQ(tr[i * tst + j], tt[i * tst + j]);
                for (uint32_t j = w; j < tst; ++j) ASSERT_EQ(tt[i * tst + j], kGuard);
            }
            for (uint32_t j = 0; j < tst; ++j) ASSERT_EQ(tt[h * tst + j], kGuard);
        }
        svt_aom_free(xa);
        svt_aom_free(ya);
        svt_aom_free(tr);
        svt_aom_free(tt);
    }

    svt_aom_od_compute_var_8x8_c(x16, xs, vref);
    svt_aom_od_compute_var_8x8_sse4_1(x16, xs, vtst);
    chk_v("var_8x8_sse4_1");
    svt_aom_od_compute_var_8x8_avx2(x16, xs, vtst);
    chk_v("var_8x8_avx2");

    svt_aom_od_compute_var_8x8_u8_c(x8, xs, vref);
    svt_aom_od_compute_var_8x8_u8_sse4_1(x8, xs, vtst);
    chk_v("var_8x8_u8_sse4_1");
    svt_aom_od_compute_var_8x8_u8_avx2(x8, xs, vtst);
    chk_v("var_8x8_u8_avx2");

    svt_aom_od_compute_var_8x8_u10_c(x10, xs, vref);
    svt_aom_od_compute_var_8x8_u10_sse4_1(x10, xs, vtst);
    chk_v("var_8x8_u10_sse4_1");
    svt_aom_od_compute_var_8x8_u10_avx2(x10, xs, vtst);
    chk_v("var_8x8_u10_avx2");

    svt_aom_od_compute_var_y_and_dist_8x8_c(y16, ys, e_lp, es, vref, &sref);
    svt_aom_od_compute_var_y_and_dist_8x8_sse4_1(y16, ys, e_lp, es, vtst, &stst);
    chk_v("var_y_dist_sse4_1");
    ASSERT_EQ(sref, stst);
    svt_aom_od_compute_var_y_and_dist_8x8_avx2(y16, ys, e_lp, es, vtst, &stst);
    chk_v("var_y_dist_avx2");
    ASSERT_EQ(sref, stst);

    svt_aom_od_compute_var_y_and_dist_8x8_u8_c(y8, ys, e_lp, es, vref, &sref);
    svt_aom_od_compute_var_y_and_dist_8x8_u8_sse4_1(y8, ys, e_lp, es, vtst, &stst);
    chk_v("var_y_dist_u8_sse4_1");
    ASSERT_EQ(sref, stst);
    svt_aom_od_compute_var_y_and_dist_8x8_u8_avx2(y8, ys, e_lp, es, vtst, &stst);
    chk_v("var_y_dist_u8_avx2");
    ASSERT_EQ(sref, stst);

    svt_aom_od_compute_var_y_and_dist_8x8_u10_c(y10, ys, e_lp, es, vref, &sref);
    svt_aom_od_compute_var_y_and_dist_8x8_u10_sse4_1(y10, ys, e_lp, es, vtst, &stst);
    chk_v("var_y_dist_u10_sse4_1");
    ASSERT_EQ(sref, stst);
    svt_aom_od_compute_var_y_and_dist_8x8_u10_avx2(y10, ys, e_lp, es, vtst, &stst);
    chk_v("var_y_dist_u10_avx2");
    ASSERT_EQ(sref, stst);
}

TEST(DaalaAuxKernelsTest, EdgeCasesOverflowAndUnaligned) {
    // Deterministic edge patterns: zero, max 8-bit/10-bit, checkerboard, large e_lp (> sqrt(INT32_MAX)).
    const uint32_t xs = 17, ys = 19, es = 11;
    uint8_t        x8_buf[xs * 8 + 7], y8_buf[ys * 8 + 7];
    uint16_t       x10_buf[xs * 8 + 5], y10_buf[ys * 8 + 5];
    uint16_t       x16_buf[xs * 8 + 5], y16_buf[ys * 8 + 5];
    int32_t        e_buf[es * 8 + 3];
    // Deliberately unaligned sub-pointers.
    uint8_t  *x8  = x8_buf + 3;
    uint8_t  *y8  = y8_buf + 5;
    uint16_t *x10 = x10_buf + 1;
    uint16_t *y10 = y10_buf + 3;
    uint16_t *x16 = x16_buf + 1;
    uint16_t *y16 = y16_buf + 3;
    int32_t  *e   = e_buf + 1;

    for (int pat = 0; pat < 4; ++pat) {
        for (uint32_t i = 0; i < 8; ++i) {
            for (uint32_t j = 0; j < 8; ++j) {
                uint8_t  vx8 = 0, vy8 = 0;
                uint16_t vx10 = 0, vy10 = 0;
                int32_t  ev = 0;
                if (pat == 1) {
                    vx8 = 255; vy8 = 0;
                    vx10 = 1023; vy10 = 0;
                    ev = 50127;
                } else if (pat == 2) {
                    vx8 = ((i ^ j) & 1) ? 255 : 0;
                    vy8 = ((i ^ j) & 1) ? 0 : 255;
                    vx10 = ((i ^ j) & 1) ? 1023 : 0;
                    vy10 = ((i ^ j) & 1) ? 0 : 1023;
                    ev = ((i ^ j) & 1) ? -50127 : 50127;
                } else if (pat == 3) {
                    vx8 = 255; vy8 = 255;
                    vx10 = 1023; vy10 = 1023;
                    ev = (i & 1) ? -1000000 : 1000000;
                }
                x8[i * xs + j]  = vx8;
                y8[i * ys + j]  = vy8;
                x10[i * xs + j] = vx10;
                y10[i * ys + j] = vy10;
                x16[i * xs + j] = vx10;
                y16[i * ys + j] = vy10;
                e[i * es + j]   = ev;
            }
        }
        uint32_t vx_ref[9], vy_ref[9], vx_tst[9], vy_tst[9];
        uint64_t s_ref = 0, s_tst = 0;
        svt_aom_od_compute_var_and_dist_8x8_c(x16, xs, y16, ys, e, es, vx_ref, vy_ref, &s_ref);
        svt_aom_od_compute_var_and_dist_8x8_sse4_1(x16, xs, y16, ys, e, es, vx_tst, vy_tst, &s_tst);
        ASSERT_EQ(s_ref, s_tst) << "sse4_1 pat=" << pat;
        for (int k = 0; k < 9; ++k) {
            ASSERT_EQ(vx_ref[k], vx_tst[k]);
            ASSERT_EQ(vy_ref[k], vy_tst[k]);
        }
        svt_aom_od_compute_var_and_dist_8x8_avx2(x16, xs, y16, ys, e, es, vx_tst, vy_tst, &s_tst);
        ASSERT_EQ(s_ref, s_tst) << "avx2 pat=" << pat;
        for (int k = 0; k < 9; ++k) {
            ASSERT_EQ(vx_ref[k], vx_tst[k]);
            ASSERT_EQ(vy_ref[k], vy_tst[k]);
        }

        svt_aom_od_compute_var_y_and_dist_8x8_u8_c(y8, ys, e, es, vy_ref, &s_ref);
        svt_aom_od_compute_var_y_and_dist_8x8_u8_sse4_1(y8, ys, e, es, vy_tst, &s_tst);
        ASSERT_EQ(s_ref, s_tst);
        for (int k = 0; k < 9; ++k) ASSERT_EQ(vy_ref[k], vy_tst[k]);
        svt_aom_od_compute_var_y_and_dist_8x8_u8_avx2(y8, ys, e, es, vy_tst, &s_tst);
        ASSERT_EQ(s_ref, s_tst);
        for (int k = 0; k < 9; ++k) ASSERT_EQ(vy_ref[k], vy_tst[k]);

        svt_aom_od_compute_var_y_and_dist_8x8_u10_c(y10, ys, e, es, vy_ref, &s_ref);
        svt_aom_od_compute_var_y_and_dist_8x8_u10_sse4_1(y10, ys, e, es, vy_tst, &s_tst);
        ASSERT_EQ(s_ref, s_tst);
        for (int k = 0; k < 9; ++k) ASSERT_EQ(vy_ref[k], vy_tst[k]);
        svt_aom_od_compute_var_y_and_dist_8x8_u10_avx2(y10, ys, e, es, vy_tst, &s_tst);
        ASSERT_EQ(s_ref, s_tst);
        for (int k = 0; k < 9; ++k) ASSERT_EQ(vy_ref[k], vy_tst[k]);
    }
}

TEST(DaalaAuxKernelsTest, StridedStdDistParityAndSpeed) {
    setup_test_env();
    SVTRandom rnd(0, 255);
    const uint32_t dims[][2] = {{8, 8}, {16, 8}, {16, 16}, {32, 32}, {64, 64}};
    for (const auto &dm : dims) {
        const uint32_t w = dm[0], h = dm[1];
        const uint32_t s_str = w + 19, r_str = w + 23;
        uint8_t       *s8  = (uint8_t *)svt_aom_memalign(32, s_str * h);
        uint8_t       *r8  = (uint8_t *)svt_aom_memalign(32, r_str * h);
        uint16_t      *s10 = (uint16_t *)svt_aom_memalign(32, sizeof(uint16_t) * s_str * h);
        uint16_t      *r10 = (uint16_t *)svt_aom_memalign(32, sizeof(uint16_t) * r_str * h);
        uint16_t       sb[MAX_TX_SQUARE], rb[MAX_TX_SQUARE];
        for (uint32_t i = 0; i < h; ++i) {
            for (uint32_t j = 0; j < w; ++j) {
                uint8_t sv = (uint8_t)rnd.random();
                uint8_t rv = (uint8_t)rnd.random();
                s8[i * s_str + j]  = sv;
                r8[i * r_str + j]  = rv;
                s10[i * s_str + j] = (uint16_t)((sv << 2) | (j & 3u));
                r10[i * r_str + j] = (uint16_t)((rv << 2) | (i & 3u));
                sb[i * w + j]      = sv;
                rb[i * w + j]      = rv;
            }
        }
        for (int q : {0, 43, 99, 128, 210, 255}) {
            for (int act : {0, 1}) {
                const double d_ref = svt_aom_od_compute_dist(sb, rb, (int)w, (int)h, q, act);
                const double d_u8  = svt_aom_od_compute_dist_u8_strided(s8, s_str, r8, r_str, (int)w, (int)h, q, act);
                const double d_u10 =
                    svt_aom_od_compute_dist_u10_strided(s10, s_str, r10, r_str, (int)w, (int)h, q, act);
                ASSERT_DOUBLE_EQ(d_u8, d_ref) << w << "x" << h << " q=" << q << " act=" << act;
                ASSERT_DOUBLE_EQ(d_u10, d_ref) << w << "x" << h << " q=" << q << " act=" << act;
            }
        }
        svt_aom_free(s8);
        svt_aom_free(r8);
        svt_aom_free(s10);
        svt_aom_free(r10);
    }

    // Microbenchmark var_8x8_u8 and var_8x8_u10 (C vs SSE4.1 vs AVX2)
    uint8_t  x8[16 * 8];
    uint16_t x10[16 * 8];
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            uint8_t v        = (uint8_t)rnd.random();
            x8[i * 16 + j]   = v;
            x10[i * 16 + j]  = (uint16_t)(v << 2);
        }
    }
    uint32_t out[9];
    uint64_t s0, u0, s1, u1;
    const int iters = 500000;
    svt_av1_get_time(&s0, &u0);
    for (int k = 0; k < iters; ++k) svt_aom_od_compute_var_8x8_u8_c(x8, 16, out);
    svt_av1_get_time(&s1, &u1);
    const double c8_ms = svt_av1_compute_overall_elapsed_time_ms(s0, u0, s1, u1);
    svt_av1_get_time(&s0, &u0);
    for (int k = 0; k < iters; ++k) svt_aom_od_compute_var_8x8_u8_sse4_1(x8, 16, out);
    svt_av1_get_time(&s1, &u1);
    const double sse8_ms = svt_av1_compute_overall_elapsed_time_ms(s0, u0, s1, u1);
    svt_av1_get_time(&s0, &u0);
    for (int k = 0; k < iters; ++k) svt_aom_od_compute_var_8x8_u8_avx2(x8, 16, out);
    svt_av1_get_time(&s1, &u1);
    const double avx8_ms = svt_av1_compute_overall_elapsed_time_ms(s0, u0, s1, u1);
    printf("DaalaVar8x8U8: C = %6.2f ms, SSE4.1 = %6.2f ms (%.2fx), AVX2 = %6.2f ms (%.2fx)\n",
           c8_ms, sse8_ms, sse8_ms > 0 ? c8_ms / sse8_ms : 0.0, avx8_ms, avx8_ms > 0 ? c8_ms / avx8_ms : 0.0);
}

#if EN_AVX512_SUPPORT
TEST(DaalaAvx512Test, RuntimeParityIfSupported) {
    if (!(svt_aom_get_cpu_flags() & EB_CPU_FLAGS_AVX512F)) {
        GTEST_SKIP() << "Host CPU does not support AVX-512F";
    }
    SVTRandom      rnd10(0, 1023);
    SVTRandom      rnde(-100000, 100000);
    const uint32_t dims[][2] = {{1, 1}, {7, 4}, {8, 8}, {12, 8}, {16, 16}, {20, 12}, {32, 32}, {48, 16}, {64, 64}, {128, 32}};
    for (const auto &dm : dims) {
        const uint32_t w = dm[0], h = dm[1], xs = w + 11, ys = w + 15, ts = w + 7;
        const int32_t  kGuard = 0x5A3C1E2D;
        uint8_t       *x8     = (uint8_t *)svt_aom_memalign(64, (size_t)xs * h);
        uint8_t       *y8     = (uint8_t *)svt_aom_memalign(64, (size_t)ys * h);
        uint16_t      *x16    = (uint16_t *)svt_aom_memalign(64, sizeof(uint16_t) * xs * h);
        uint16_t      *y16    = (uint16_t *)svt_aom_memalign(64, sizeof(uint16_t) * ys * h);
        int32_t       *tr     = (int32_t *)svt_aom_memalign(64, sizeof(int32_t) * ts * (h + 1));
        int32_t       *tt     = (int32_t *)svt_aom_memalign(64, sizeof(int32_t) * ts * (h + 1));
        for (uint32_t i = 0; i < h; ++i) {
            for (uint32_t j = 0; j < w; ++j) {
                uint16_t xv     = (uint16_t)rnd10.random();
                uint16_t yv     = (uint16_t)rnd10.random();
                x16[i * xs + j] = xv;
                y16[i * ys + j] = yv;
                x8[i * xs + j]  = (uint8_t)(xv >> 2);
                y8[i * ys + j]  = (uint8_t)(yv >> 2);
            }
        }
        auto check_buf = [&](const char *name) {
            for (uint32_t i = 0; i < h; ++i) {
                for (uint32_t j = 0; j < w; ++j) ASSERT_EQ(tr[i * ts + j], tt[i * ts + j]) << name;
                for (uint32_t j = w; j < ts; ++j) ASSERT_EQ(tt[i * ts + j], kGuard) << name;
            }
            for (uint32_t j = 0; j < ts; ++j) ASSERT_EQ(tt[h * ts + j], kGuard) << name;
        };
        std::fill(tr, tr + ts * (h + 1), kGuard);
        std::fill(tt, tt + ts * (h + 1), kGuard);
        svt_aom_od_compute_diff_and_filter_h_c(x16, xs, y16, ys, tr, ts, w, h);
        svt_aom_od_compute_diff_and_filter_h_avx512(x16, xs, y16, ys, tt, ts, w, h);
        check_buf("diff_h_avx512");

        std::fill(tr, tr + ts * (h + 1), kGuard);
        std::fill(tt, tt + ts * (h + 1), kGuard);
        svt_aom_od_compute_diff_and_filter_h_u8_c(x8, xs, y8, ys, tr, ts, w, h);
        svt_aom_od_compute_diff_and_filter_h_u8_avx512(x8, xs, y8, ys, tt, ts, w, h);
        check_buf("diff_h_u8_avx512");

        std::fill(tr, tr + ts * (h + 1), kGuard);
        std::fill(tt, tt + ts * (h + 1), kGuard);
        svt_aom_od_compute_diff_and_filter_h_u10_c(x16, xs, y16, ys, tr, ts, w, h);
        svt_aom_od_compute_diff_and_filter_h_u10_avx512(x16, xs, y16, ys, tt, ts, w, h);
        check_buf("diff_h_u10_avx512");

        if (h >= 2) {
            std::fill(tr, tr + ts * (h + 1), kGuard);
            std::fill(tt, tt + ts * (h + 1), kGuard);
            int32_t *src_t = (int32_t *)svt_aom_memalign(64, sizeof(int32_t) * xs * h);
            for (uint32_t i = 0; i < h; ++i)
                for (uint32_t j = 0; j < w; ++j) src_t[i * xs + j] = rnde.random();
            svt_aom_od_filter_v_c(src_t, xs, tr, ts, w, h);
            svt_aom_od_filter_v_avx512(src_t, xs, tt, ts, w, h);
            check_buf("filter_v_avx512");
            svt_aom_free(src_t);
        }

        svt_aom_free(x8);
        svt_aom_free(y8);
        svt_aom_free(x16);
        svt_aom_free(y16);
        svt_aom_free(tr);
        svt_aom_free(tt);
    }

    uint8_t  x8[16 * 8], y8[16 * 8];
    uint16_t x16[16 * 8], y16[16 * 8];
    int32_t  e_lp[16 * 8];
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            uint16_t xv      = (uint16_t)rnd10.random();
            uint16_t yv      = (uint16_t)rnd10.random();
            x16[i * 16 + j]  = xv;
            y16[i * 16 + j]  = yv;
            x8[i * 16 + j]   = (uint8_t)(xv >> 2);
            y8[i * 16 + j]   = (uint8_t)(yv >> 2);
            e_lp[i * 16 + j] = rnde.random();
        }
    }
    uint32_t vr0[9], vr1[9], vt0[9], vt1[9];
    uint64_t sr = 0, st = 0;
    svt_aom_od_compute_var_and_dist_8x8_c(x16, 16, y16, 16, e_lp, 16, vr0, vr1, &sr);
    svt_aom_od_compute_var_and_dist_8x8_avx512(x16, 16, y16, 16, e_lp, 16, vt0, vt1, &st);
    ASSERT_EQ(sr, st);
    for (int k = 0; k < 9; ++k) {
        ASSERT_EQ(vr0[k], vt0[k]);
        ASSERT_EQ(vr1[k], vt1[k]);
    }
    svt_aom_od_compute_var_8x8_c(x16, 16, vr0);
    svt_aom_od_compute_var_8x8_avx512(x16, 16, vt0);
    for (int k = 0; k < 9; ++k) ASSERT_EQ(vr0[k], vt0[k]);
    svt_aom_od_compute_var_8x8_u8_c(x8, 16, vr0);
    svt_aom_od_compute_var_8x8_u8_avx512(x8, 16, vt0);
    for (int k = 0; k < 9; ++k) ASSERT_EQ(vr0[k], vt0[k]);
    svt_aom_od_compute_var_8x8_u10_c(x16, 16, vr0);
    svt_aom_od_compute_var_8x8_u10_avx512(x16, 16, vt0);
    for (int k = 0; k < 9; ++k) ASSERT_EQ(vr0[k], vt0[k]);
    svt_aom_od_compute_var_y_and_dist_8x8_c(y16, 16, e_lp, 16, vr0, &sr);
    svt_aom_od_compute_var_y_and_dist_8x8_avx512(y16, 16, e_lp, 16, vt0, &st);
    ASSERT_EQ(sr, st);
    for (int k = 0; k < 9; ++k) ASSERT_EQ(vr0[k], vt0[k]);
    svt_aom_od_compute_var_y_and_dist_8x8_u8_c(y8, 16, e_lp, 16, vr0, &sr);
    svt_aom_od_compute_var_y_and_dist_8x8_u8_avx512(y8, 16, e_lp, 16, vt0, &st);
    ASSERT_EQ(sr, st);
    for (int k = 0; k < 9; ++k) ASSERT_EQ(vr0[k], vt0[k]);
    svt_aom_od_compute_var_y_and_dist_8x8_u10_c(y16, 16, e_lp, 16, vr0, &sr);
    svt_aom_od_compute_var_y_and_dist_8x8_u10_avx512(y16, 16, e_lp, 16, vt0, &st);
    ASSERT_EQ(sr, st);
    for (int k = 0; k < 9; ++k) ASSERT_EQ(vr0[k], vt0[k]);
}
#endif
#endif

// These suites are only instantiated below on x86_64 (SSE4_1/AVX2). Tell
// gtest that leaving them uninstantiated on other architectures (e.g. ARM64)
// is intentional, otherwise the verification test fails there.
GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(DaalaDiffFilterHTest);
GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(DaalaFilterVTest);
GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(DaalaVarDist8x8Test);
#ifdef ARCH_X86_64
GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(DaalaDiffFilterHU8Test);
#endif

// Instantiate test suites for x86_64
#ifdef ARCH_X86_64
INSTANTIATE_TEST_SUITE_P(
    SSE4_1, DaalaDiffFilterHTest,
    ::testing::Values(
        std::make_tuple(8, 8, svt_aom_od_compute_diff_and_filter_h_c,
                        svt_aom_od_compute_diff_and_filter_h_sse4_1),
        std::make_tuple(7, 4, svt_aom_od_compute_diff_and_filter_h_c,
                        svt_aom_od_compute_diff_and_filter_h_sse4_1),
        std::make_tuple(12, 8, svt_aom_od_compute_diff_and_filter_h_c,
                        svt_aom_od_compute_diff_and_filter_h_sse4_1),
        std::make_tuple(16, 16, svt_aom_od_compute_diff_and_filter_h_c,
                        svt_aom_od_compute_diff_and_filter_h_sse4_1),
        std::make_tuple(20, 12, svt_aom_od_compute_diff_and_filter_h_c,
                        svt_aom_od_compute_diff_and_filter_h_sse4_1),
        std::make_tuple(32, 32, svt_aom_od_compute_diff_and_filter_h_c,
                        svt_aom_od_compute_diff_and_filter_h_sse4_1),
        std::make_tuple(64, 64, svt_aom_od_compute_diff_and_filter_h_c,
                        svt_aom_od_compute_diff_and_filter_h_sse4_1),
        std::make_tuple(128, 128, svt_aom_od_compute_diff_and_filter_h_c,
                        svt_aom_od_compute_diff_and_filter_h_sse4_1)));

INSTANTIATE_TEST_SUITE_P(
    AVX2, DaalaDiffFilterHTest,
    ::testing::Values(
        std::make_tuple(8, 8, svt_aom_od_compute_diff_and_filter_h_c,
                        svt_aom_od_compute_diff_and_filter_h_avx2),
        std::make_tuple(16, 16, svt_aom_od_compute_diff_and_filter_h_c,
                        svt_aom_od_compute_diff_and_filter_h_avx2),
        std::make_tuple(7, 4, svt_aom_od_compute_diff_and_filter_h_c,
                        svt_aom_od_compute_diff_and_filter_h_avx2),
        std::make_tuple(12, 8, svt_aom_od_compute_diff_and_filter_h_c,
                        svt_aom_od_compute_diff_and_filter_h_avx2),
        std::make_tuple(20, 12, svt_aom_od_compute_diff_and_filter_h_c,
                        svt_aom_od_compute_diff_and_filter_h_avx2),
        std::make_tuple(32, 32, svt_aom_od_compute_diff_and_filter_h_c,
                        svt_aom_od_compute_diff_and_filter_h_avx2),
        std::make_tuple(64, 64, svt_aom_od_compute_diff_and_filter_h_c,
                        svt_aom_od_compute_diff_and_filter_h_avx2),
        std::make_tuple(128, 128, svt_aom_od_compute_diff_and_filter_h_c,
                        svt_aom_od_compute_diff_and_filter_h_avx2)));

INSTANTIATE_TEST_SUITE_P(
    SSE4_1, DaalaFilterVTest,
    ::testing::Values(std::make_tuple(8, 8, svt_aom_od_filter_v_c,
                                      svt_aom_od_filter_v_sse4_1),
                      std::make_tuple(7, 4, svt_aom_od_filter_v_c,
                                      svt_aom_od_filter_v_sse4_1),
                      std::make_tuple(12, 8, svt_aom_od_filter_v_c,
                                      svt_aom_od_filter_v_sse4_1),
                      std::make_tuple(16, 16, svt_aom_od_filter_v_c,
                                      svt_aom_od_filter_v_sse4_1),
                      std::make_tuple(20, 12, svt_aom_od_filter_v_c,
                                      svt_aom_od_filter_v_sse4_1),
                      std::make_tuple(32, 32, svt_aom_od_filter_v_c,
                                      svt_aom_od_filter_v_sse4_1),
                      std::make_tuple(64, 64, svt_aom_od_filter_v_c,
                                      svt_aom_od_filter_v_sse4_1),
                      std::make_tuple(128, 128, svt_aom_od_filter_v_c,
                                      svt_aom_od_filter_v_sse4_1)));

INSTANTIATE_TEST_SUITE_P(
    AVX2, DaalaFilterVTest,
    ::testing::Values(std::make_tuple(8, 8, svt_aom_od_filter_v_c,
                                      svt_aom_od_filter_v_avx2),
                      std::make_tuple(7, 4, svt_aom_od_filter_v_c,
                                      svt_aom_od_filter_v_avx2),
                      std::make_tuple(12, 8, svt_aom_od_filter_v_c,
                                      svt_aom_od_filter_v_avx2),
                      std::make_tuple(16, 16, svt_aom_od_filter_v_c,
                                      svt_aom_od_filter_v_avx2),
                      std::make_tuple(20, 12, svt_aom_od_filter_v_c,
                                      svt_aom_od_filter_v_avx2),
                      std::make_tuple(32, 32, svt_aom_od_filter_v_c,
                                      svt_aom_od_filter_v_avx2),
                      std::make_tuple(64, 64, svt_aom_od_filter_v_c,
                                      svt_aom_od_filter_v_avx2),
                      std::make_tuple(128, 128, svt_aom_od_filter_v_c,
                                      svt_aom_od_filter_v_avx2)));

INSTANTIATE_TEST_SUITE_P(SSE4_1, DaalaVarDist8x8Test,
                         ::testing::Values(std::make_tuple(
                             svt_aom_od_compute_var_and_dist_8x8_c,
                             svt_aom_od_compute_var_and_dist_8x8_sse4_1)));

INSTANTIATE_TEST_SUITE_P(AVX2, DaalaVarDist8x8Test,
                         ::testing::Values(std::make_tuple(
                             svt_aom_od_compute_var_and_dist_8x8_c,
                             svt_aom_od_compute_var_and_dist_8x8_avx2)));

INSTANTIATE_TEST_SUITE_P(
    SSE4_1, DaalaDiffFilterHU8Test,
    ::testing::Values(
        std::make_tuple(8, 8, svt_aom_od_compute_diff_and_filter_h_u8_c, svt_aom_od_compute_diff_and_filter_h_u8_sse4_1),
        std::make_tuple(7, 4, svt_aom_od_compute_diff_and_filter_h_u8_c, svt_aom_od_compute_diff_and_filter_h_u8_sse4_1),
        std::make_tuple(12, 8, svt_aom_od_compute_diff_and_filter_h_u8_c, svt_aom_od_compute_diff_and_filter_h_u8_sse4_1),
        std::make_tuple(16, 16, svt_aom_od_compute_diff_and_filter_h_u8_c, svt_aom_od_compute_diff_and_filter_h_u8_sse4_1),
        std::make_tuple(20, 12, svt_aom_od_compute_diff_and_filter_h_u8_c, svt_aom_od_compute_diff_and_filter_h_u8_sse4_1),
        std::make_tuple(32, 32, svt_aom_od_compute_diff_and_filter_h_u8_c, svt_aom_od_compute_diff_and_filter_h_u8_sse4_1),
        std::make_tuple(64, 64, svt_aom_od_compute_diff_and_filter_h_u8_c, svt_aom_od_compute_diff_and_filter_h_u8_sse4_1)));

INSTANTIATE_TEST_SUITE_P(
    AVX2, DaalaDiffFilterHU8Test,
    ::testing::Values(
        std::make_tuple(8, 8, svt_aom_od_compute_diff_and_filter_h_u8_c, svt_aom_od_compute_diff_and_filter_h_u8_avx2),
        std::make_tuple(7, 4, svt_aom_od_compute_diff_and_filter_h_u8_c, svt_aom_od_compute_diff_and_filter_h_u8_avx2),
        std::make_tuple(12, 8, svt_aom_od_compute_diff_and_filter_h_u8_c, svt_aom_od_compute_diff_and_filter_h_u8_avx2),
        std::make_tuple(16, 16, svt_aom_od_compute_diff_and_filter_h_u8_c, svt_aom_od_compute_diff_and_filter_h_u8_avx2),
        std::make_tuple(20, 12, svt_aom_od_compute_diff_and_filter_h_u8_c, svt_aom_od_compute_diff_and_filter_h_u8_avx2),
        std::make_tuple(32, 32, svt_aom_od_compute_diff_and_filter_h_u8_c, svt_aom_od_compute_diff_and_filter_h_u8_avx2),
        std::make_tuple(64, 64, svt_aom_od_compute_diff_and_filter_h_u8_c, svt_aom_od_compute_diff_and_filter_h_u8_avx2)));
#endif

}  // namespace
