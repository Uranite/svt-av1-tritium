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

#include <cstdint>
#include <string>
#include <vector>

#include "DummyVideoSource.h"
#include "EbSvtAv1Enc.h"
#include "gtest/gtest.h"

namespace {

#if CONFIG_ENABLE_GPL_MVUTENSILS

constexpr uint32_t kWidth = 322;
constexpr uint32_t kHeight = 242;
struct McDenoiseParam {
    const char* name;
    PredStructure pred_structure;
    uint8_t bit_depth;
    uint32_t level_of_parallelism;
    bool enable_overlays;
    uint32_t frame_count;
    const char* chain;
    int32_t film_grain_level;
    uint64_t use_cpu_flags;
};

bool encode_mc_denoise(const McDenoiseParam& prm,
                       std::vector<uint8_t>* bitstream) {
    EbComponentType* enc = nullptr;
    bool enc_initialized = false;
    bool eos = false;

    auto cleanup = [&]() {
        if (enc_initialized) {
            svt_av1_enc_deinit(enc);
        }
        if (enc) {
            svt_av1_enc_deinit_handle(enc);
        }
    };

    EbSvtAv1EncConfiguration cfg{};
    if (svt_av1_enc_init_handle(&enc, &cfg) != EB_ErrorNone) {
        return false;
    }
    cfg.source_width = kWidth;
    cfg.source_height = kHeight;
    cfg.frame_rate_numerator = 30;
    cfg.frame_rate_denominator = 1;
    cfg.encoder_bit_depth = prm.bit_depth;
    cfg.encoder_color_format = EB_YUV420;
    cfg.enc_mode = 10;
    cfg.pred_structure = prm.pred_structure;
    cfg.intra_period_length = prm.pred_structure == ALL_INTRA ? 0 : -1;
    cfg.hierarchical_levels = 3;
    cfg.level_of_parallelism = prm.level_of_parallelism;
    cfg.enable_overlays = prm.enable_overlays;
    cfg.rate_control_mode = SVT_AV1_RC_MODE_CQP_OR_CRF;
    cfg.qp = 32;
    cfg.enable_tf = 0;
    cfg.mc_denoise = 1;
    cfg.mc_denoise_tr = 2;
    cfg.mc_denoise_prefilter = 0;
    std::string chain_buf;
    if (prm.chain && prm.chain[0]) {
        chain_buf = prm.chain;
        cfg.mc_denoise_chain = &chain_buf[0];
    }
    if (prm.film_grain_level != 0) {
        cfg.film_grain_denoise_strength = prm.film_grain_level;
    }
    if (prm.use_cpu_flags != UINT64_MAX) {
        cfg.use_cpu_flags = prm.use_cpu_flags;
    }

    if (svt_av1_enc_set_parameter(enc, &cfg) != EB_ErrorNone ||
        svt_av1_enc_init(enc) != EB_ErrorNone) {
        cleanup();
        return false;
    }
    enc_initialized = true;

    svt_av1_video_source::DummyVideoSource src(
        IMG_FMT_420, kWidth, kHeight, prm.bit_depth);
    if (src.open_source(0, prm.frame_count) != EB_ErrorNone) {
        cleanup();
        return false;
    }

    bool output_ok = true;
    auto consume_packet = [&](EbBufferHeaderType** pkt) {
        eos = ((*pkt)->flags & EB_BUFFERFLAG_EOS) != 0;
        if ((*pkt)->n_filled_len > 0) {
            bitstream->insert(bitstream->end(),
                              (*pkt)->p_buffer,
                              (*pkt)->p_buffer + (*pkt)->n_filled_len);
        }
        svt_av1_enc_release_out_buffer(pkt);
    };
    auto drain_available = [&]() {
        while (!eos && output_ok) {
            EbBufferHeaderType* pkt = nullptr;
            const EbErrorType rc = svt_av1_enc_get_packet(enc, &pkt, false);
            if (rc == EB_NoErrorEmptyQueue) {
                return;
            }
            if (rc != EB_ErrorNone || !pkt) {
                output_ok = false;
                if (pkt) {
                    svt_av1_enc_release_out_buffer(&pkt);
                }
                return;
            }
            consume_packet(&pkt);
        }
    };

    bool input_ok = true;
    for (uint32_t fi = 0; fi < prm.frame_count; ++fi) {
        EbSvtIOFormat* frame = src.get_next_frame();
        if (!frame) {
            input_ok = false;
            break;
        }
        EbBufferHeaderType in{};
        in.size = sizeof(in);
        in.p_buffer = reinterpret_cast<uint8_t*>(frame);
        in.n_filled_len = src.get_frame_size();
        in.pts = fi;
        in.pic_type = EB_AV1_INVALID_PICTURE;
        if (svt_av1_enc_send_picture(enc, &in) != EB_ErrorNone) {
            input_ok = false;
            break;
        }
        if (prm.pred_structure != LOW_DELAY) {
            // low-delay get_packet blocks even when pic_send_done false; others
            // drain safely
            drain_available();
        }
    }

    EbBufferHeaderType eos_hdr{};
    eos_hdr.size = sizeof(eos_hdr);
    eos_hdr.flags = EB_BUFFERFLAG_EOS;
    eos_hdr.pic_type = EB_AV1_INVALID_PICTURE;
    if (svt_av1_enc_send_picture(enc, &eos_hdr) != EB_ErrorNone) {
        input_ok = false;
    }
    // after EOS, blocking reads safe for all prediction structures
    while (!eos && output_ok && input_ok) {
        EbBufferHeaderType* pkt = nullptr;
        if (svt_av1_enc_get_packet(enc, &pkt, true) != EB_ErrorNone || !pkt) {
            output_ok = false;
            if (pkt) {
                svt_av1_enc_release_out_buffer(&pkt);
            }
            break;
        }
        consume_packet(&pkt);
    }

    src.close_source();
    cleanup();
    return input_ok && output_ok && eos && !bitstream->empty();
}

class McDenoiseOrderingApiTest
    : public ::testing::TestWithParam<McDenoiseParam> {};

TEST_P(McDenoiseOrderingApiTest,
       RepeatedEncodeHasIdenticalBitstreamAndCompletes) {
    const McDenoiseParam& prm = GetParam();
    std::vector<uint8_t> first;
    std::vector<uint8_t> second;

    ASSERT_TRUE(encode_mc_denoise(prm, &first))
        << prm.name << " first encode did not complete";
    ASSERT_TRUE(encode_mc_denoise(prm, &second))
        << prm.name << " second encode did not complete";
    EXPECT_EQ(first, second)
        << prm.name << " produced different output across identical runs";
}

static constexpr const char* kTargetUserChain =
    "pre=tbilateral(diameter=3,sdev=1.0,idev=50.0,cs=3.0,restype=2);"
    "comp=cas(sharpness=0.2);"
    "super(hpad=16,vpad=16,rfilter=2);"
    "analyse(blksize=32,overlap=16,search=3,searchparam=3,truemotion=1);"
    "recalc(blksize=16,overlap=8,search=3,searchparam=3,dct=10);"
    "degrain(tr=3,thsad=350,thscd1=400)";

INSTANTIATE_TEST_SUITE_P(
    McDenoiseOrdering, McDenoiseOrderingApiTest,
    ::testing::Values(McDenoiseParam{"LowDelayMultiThread8Bit",
                                     LOW_DELAY,
                                     8,
                                     4,
                                     false,
                                     8,
                                     nullptr,
                                     0,
                                     UINT64_MAX},
                      McDenoiseParam{"LowDelayMultiThread10Bit",
                                     LOW_DELAY,
                                     10,
                                     4,
                                     false,
                                     8,
                                     nullptr,
                                     0,
                                     UINT64_MAX},
                      McDenoiseParam{"AllIntraSingleThread10Bit",
                                     ALL_INTRA,
                                     10,
                                     1,
                                     false,
                                     16,
                                     nullptr,
                                     0,
                                     UINT64_MAX},
                      McDenoiseParam{"AllIntraMultiThread8Bit",
                                     ALL_INTRA,
                                     8,
                                     4,
                                     false,
                                     16,
                                     nullptr,
                                     0,
                                     UINT64_MAX},
                      McDenoiseParam{"RandomAccessOverlays8Bit",
                                     RANDOM_ACCESS,
                                     8,
                                     4,
                                     true,
                                     40,
                                     nullptr,
                                     0,
                                     UINT64_MAX},
                      McDenoiseParam{"TargetUserChain8Bit",
                                     RANDOM_ACCESS,
                                     8,
                                     4,
                                     false,
                                     12,
                                     kTargetUserChain,
                                     0,
                                     UINT64_MAX},
                      McDenoiseParam{"TargetUserChain10Bit",
                                     RANDOM_ACCESS,
                                     10,
                                     4,
                                     false,
                                     12,
                                     kTargetUserChain,
                                     0,
                                     UINT64_MAX}),
    [](const ::testing::TestParamInfo<McDenoiseParam>& info) {
        return info.param.name;
    });

TEST(McDenoisePipelineApiTest, TargetUserChainWithAutoFilmGrainCompletes) {
    McDenoiseParam prm{"TargetChainFilmGrain",
                       RANDOM_ACCESS,
                       10,
                       4,
                       false,
                       10,
                       kTargetUserChain,
                       -1,
                       UINT64_MAX};
    std::vector<uint8_t> bs;
    ASSERT_TRUE(encode_mc_denoise(prm, &bs));
    EXPECT_FALSE(bs.empty());
}

TEST(McDenoisePipelineApiTest, TargetUserChainWithManualFilmGrainCompletes) {
    McDenoiseParam prm{"TargetChainManualFilmGrain",
                       RANDOM_ACCESS,
                       10,
                       4,
                       false,
                       10,
                       kTargetUserChain,
                       8,
                       UINT64_MAX};
    std::vector<uint8_t> bs;
    ASSERT_TRUE(encode_mc_denoise(prm, &bs));
    EXPECT_FALSE(bs.empty());
}

TEST(McDenoisePipelineApiTest, TargetUserChainSimdMatchesScalarBitExact) {
    McDenoiseParam p_simd{"ChainSimd",
                          RANDOM_ACCESS,
                          8,
                          2,
                          false,
                          8,
                          kTargetUserChain,
                          0,
                          UINT64_MAX};
    McDenoiseParam p_c{
        "ChainScalar", RANDOM_ACCESS, 8, 2, false, 8, kTargetUserChain, 0, 0};
    std::vector<uint8_t> bs_simd, bs_c;
    ASSERT_TRUE(encode_mc_denoise(p_simd, &bs_simd));
    ASSERT_TRUE(encode_mc_denoise(p_c, &bs_c));
    EXPECT_EQ(bs_simd, bs_c);
}

TEST(McDenoisePipelineApiTest,
     DefaultDfttestPrefilterSimdMatchesScalarBitExact) {
    const char* chain =
        "search=dfttest(slocation=0.0:4.0|0.2:9.0|1.0:15.0,mask=1)";
    McDenoiseParam p_simd{
        "DftSimd", RANDOM_ACCESS, 10, 2, false, 8, chain, 0, UINT64_MAX};
    McDenoiseParam p_c{
        "DftScalar", RANDOM_ACCESS, 10, 2, false, 8, chain, 0, 0};
    std::vector<uint8_t> bs_simd, bs_c;
    ASSERT_TRUE(encode_mc_denoise(p_simd, &bs_simd));
    ASSERT_TRUE(encode_mc_denoise(p_c, &bs_c));
    EXPECT_EQ(bs_simd, bs_c);
}

TEST(McDenoisePipelineApiTest,
     FastMode10BitSimdMatchesScalarAndValidatesRange) {
    {
        EbComponentType* enc = nullptr;
        EbSvtAv1EncConfiguration cfg{};
        ASSERT_EQ(svt_av1_enc_init_handle(&enc, &cfg), EB_ErrorNone);
        cfg.source_width = kWidth;
        cfg.source_height = kHeight;
        cfg.encoder_bit_depth = 10;
        cfg.encoder_color_format = EB_YUV420;
        cfg.mc_denoise = 1;
        cfg.mc_denoise_fast = 2;
        EXPECT_EQ(svt_av1_enc_set_parameter(enc, &cfg), EB_ErrorBadParameter);
        svt_av1_enc_deinit_handle(enc);
    }

    auto run_fast10 = [](uint64_t cpu_flags,
                         std::vector<uint8_t>* bitstream) -> bool {
        EbComponentType* enc = nullptr;
        bool enc_initialized = false;
        bool eos = false;
        auto cleanup = [&]() {
            if (enc_initialized)
                svt_av1_enc_deinit(enc);
            if (enc)
                svt_av1_enc_deinit_handle(enc);
        };
        EbSvtAv1EncConfiguration cfg{};
        if (svt_av1_enc_init_handle(&enc, &cfg) != EB_ErrorNone)
            return false;
        cfg.source_width = kWidth;
        cfg.source_height = kHeight;
        cfg.frame_rate_numerator = 30;
        cfg.frame_rate_denominator = 1;
        cfg.encoder_bit_depth = 10;
        cfg.encoder_color_format = EB_YUV420;
        cfg.enc_mode = 10;
        cfg.pred_structure = RANDOM_ACCESS;
        cfg.hierarchical_levels = 3;
        cfg.level_of_parallelism = 2;
        cfg.rate_control_mode = SVT_AV1_RC_MODE_CQP_OR_CRF;
        cfg.qp = 32;
        cfg.enable_tf = 0;
        cfg.mc_denoise = 1;
        cfg.mc_denoise_tr = 1;
        cfg.mc_denoise_prefilter = 1;
        cfg.mc_denoise_fast = 1;
        if (cpu_flags != UINT64_MAX)
            cfg.use_cpu_flags = cpu_flags;
        if (svt_av1_enc_set_parameter(enc, &cfg) != EB_ErrorNone ||
            svt_av1_enc_init(enc) != EB_ErrorNone) {
            cleanup();
            return false;
        }
        enc_initialized = true;
        svt_av1_video_source::DummyVideoSource src(
            IMG_FMT_420, kWidth, kHeight, 10);
        if (src.open_source(0, 8) != EB_ErrorNone) {
            cleanup();
            return false;
        }
        bool ok = true;
        auto drain = [&](bool block) {
            while (!eos && ok) {
                EbBufferHeaderType* pkt = nullptr;
                const EbErrorType rc = svt_av1_enc_get_packet(enc, &pkt, block);
                if (rc == EB_NoErrorEmptyQueue)
                    return;
                if (rc != EB_ErrorNone || !pkt) {
                    ok = false;
                    if (pkt)
                        svt_av1_enc_release_out_buffer(&pkt);
                    return;
                }
                eos = (pkt->flags & EB_BUFFERFLAG_EOS) != 0;
                if (pkt->n_filled_len > 0) {
                    bitstream->insert(bitstream->end(),
                                      pkt->p_buffer,
                                      pkt->p_buffer + pkt->n_filled_len);
                }
                svt_av1_enc_release_out_buffer(&pkt);
            }
        };
        for (uint32_t fi = 0; fi < 8 && ok; ++fi) {
            EbSvtIOFormat* frame = src.get_next_frame();
            if (!frame) {
                ok = false;
                break;
            }
            EbBufferHeaderType in{};
            in.size = sizeof(in);
            in.p_buffer = reinterpret_cast<uint8_t*>(frame);
            in.n_filled_len = src.get_frame_size();
            in.pts = fi;
            in.pic_type = EB_AV1_INVALID_PICTURE;
            if (svt_av1_enc_send_picture(enc, &in) != EB_ErrorNone)
                ok = false;
            drain(false);
        }
        EbBufferHeaderType eos_hdr{};
        eos_hdr.size = sizeof(eos_hdr);
        eos_hdr.flags = EB_BUFFERFLAG_EOS;
        eos_hdr.pic_type = EB_AV1_INVALID_PICTURE;
        if (svt_av1_enc_send_picture(enc, &eos_hdr) != EB_ErrorNone)
            ok = false;
        drain(true);
        src.close_source();
        cleanup();
        return ok && eos && !bitstream->empty();
    };

    std::vector<uint8_t> bs_simd1, bs_simd2, bs_c;
    ASSERT_TRUE(run_fast10(UINT64_MAX, &bs_simd1));
    ASSERT_TRUE(run_fast10(UINT64_MAX, &bs_simd2));
    ASSERT_TRUE(run_fast10(0, &bs_c));
    EXPECT_EQ(bs_simd1, bs_simd2);
    EXPECT_EQ(bs_simd1, bs_c);
}

static bool encode_with_custom_tr(uint32_t tr, uint32_t lp, int32_t lookahead,
                                  uint32_t hier_levels, bool overlays,
                                  PredStructure pred, uint32_t frames,
                                  std::vector<uint8_t>* bitstream,
                                  bool perturb_frame0 = false,
                                  std::vector<uint8_t>* first_pkt = nullptr) {
    EbComponentType* enc = nullptr;
    bool enc_initialized = false;
    bool eos = false;
    auto cleanup = [&]() {
        if (enc_initialized)
            svt_av1_enc_deinit(enc);
        if (enc)
            svt_av1_enc_deinit_handle(enc);
    };

    EbSvtAv1EncConfiguration cfg{};
    if (svt_av1_enc_init_handle(&enc, &cfg) != EB_ErrorNone)
        return false;
    cfg.source_width = 128;
    cfg.source_height = 96;
    cfg.frame_rate_numerator = 30;
    cfg.frame_rate_denominator = 1;
    cfg.encoder_bit_depth = 8;
    cfg.encoder_color_format = EB_YUV420;
    cfg.enc_mode = 10;
    cfg.pred_structure = pred;
    cfg.intra_period_length = pred == ALL_INTRA ? 0 : -1;
    cfg.hierarchical_levels = hier_levels;
    if (lookahead >= 0) {
        cfg.look_ahead_distance = (uint32_t)lookahead;
    }
    cfg.level_of_parallelism = lp;
    cfg.enable_overlays = overlays;
    cfg.rate_control_mode = SVT_AV1_RC_MODE_CQP_OR_CRF;
    cfg.qp = perturb_frame0 ? 16 : 32;
    cfg.enable_tf = 0;
    cfg.mc_denoise = tr > 0 ? 1 : 0;
    cfg.mc_denoise_tr = tr > 0 ? tr : 1;
    cfg.mc_denoise_prefilter = 1;

    if (svt_av1_enc_set_parameter(enc, &cfg) != EB_ErrorNone ||
        svt_av1_enc_init(enc) != EB_ErrorNone) {
        cleanup();
        return false;
    }
    enc_initialized = true;

    svt_av1_video_source::DummyVideoSource src(IMG_FMT_420, 128, 96, 8);
    if (src.open_source(0, frames) != EB_ErrorNone) {
        cleanup();
        return false;
    }

    bool ok = true;
    auto drain = [&](bool block) {
        while (!eos && ok) {
            EbBufferHeaderType* pkt = nullptr;
            const EbErrorType rc = svt_av1_enc_get_packet(enc, &pkt, block);
            if (rc == EB_NoErrorEmptyQueue)
                return;
            if (rc != EB_ErrorNone || !pkt) {
                ok = false;
                if (pkt)
                    svt_av1_enc_release_out_buffer(&pkt);
                return;
            }
            eos = (pkt->flags & EB_BUFFERFLAG_EOS) != 0;
            if (pkt->n_filled_len > 0) {
                if (first_pkt && first_pkt->empty()) {
                    first_pkt->assign(pkt->p_buffer,
                                      pkt->p_buffer + pkt->n_filled_len);
                }
                bitstream->insert(bitstream->end(),
                                  pkt->p_buffer,
                                  pkt->p_buffer + pkt->n_filled_len);
            }
            svt_av1_enc_release_out_buffer(&pkt);
        }
    };

    for (uint32_t fi = 0; fi < frames; ++fi) {
        EbSvtIOFormat* frame = src.get_next_frame();
        if (!frame) {
            ok = false;
            break;
        }
        if (perturb_frame0 && fi == 0) {
            for (uint32_t y = 0; y < 96; ++y) {
                uint8_t* row = frame->luma + y * frame->y_stride;
                for (uint32_t x = 0; x < 128; ++x) {
                    const int32_t delta = ((x + y) & 1u) ? -4 : 4;
                    int32_t v = (int32_t)row[x] + delta;
                    if (v < 0)
                        v = 0;
                    if (v > 255)
                        v = 255;
                    row[x] = (uint8_t)v;
                }
            }
        }
        EbBufferHeaderType in{};
        in.size = sizeof(in);
        in.p_buffer = reinterpret_cast<uint8_t*>(frame);
        in.n_filled_len = src.get_frame_size();
        in.pts = fi;
        in.pic_type = EB_AV1_INVALID_PICTURE;
        if (svt_av1_enc_send_picture(enc, &in) != EB_ErrorNone) {
            ok = false;
            break;
        }
        if (pred != LOW_DELAY)
            drain(false);
    }

    EbBufferHeaderType eos_hdr{};
    eos_hdr.size = sizeof(eos_hdr);
    eos_hdr.flags = EB_BUFFERFLAG_EOS;
    eos_hdr.pic_type = EB_AV1_INVALID_PICTURE;
    if (svt_av1_enc_send_picture(enc, &eos_hdr) != EB_ErrorNone)
        ok = false;
    drain(true);

    src.close_source();
    cleanup();
    return ok && eos && !bitstream->empty();
}

TEST(McDenoisePipelineApiTest, HighTrTightPoolDoesNotDeadlock) {
    std::vector<uint8_t> bs_no_ov, bs_ov;
    ASSERT_TRUE(
        encode_with_custom_tr(25, 1, 0, 2, false, RANDOM_ACCESS, 8, &bs_no_ov));
    EXPECT_FALSE(bs_no_ov.empty());
    ASSERT_TRUE(
        encode_with_custom_tr(12, 1, 0, 2, true, RANDOM_ACCESS, 8, &bs_ov));
    EXPECT_FALSE(bs_ov.empty());
}

TEST(McDenoisePipelineApiTest, AllIntraHoldsFutureFramesForFrameZero) {
    std::vector<uint8_t> bs_off, bs_tr1, bs_tr2;
    std::vector<uint8_t> pkt0_off, pkt0_tr1, pkt0_tr2;
    ASSERT_TRUE(encode_with_custom_tr(
        0, 1, -1, 3, false, ALL_INTRA, 5, &bs_off, true, &pkt0_off));
    ASSERT_TRUE(encode_with_custom_tr(
        1, 1, -1, 3, false, ALL_INTRA, 5, &bs_tr1, true, &pkt0_tr1));
    ASSERT_TRUE(encode_with_custom_tr(
        2, 1, -1, 3, false, ALL_INTRA, 5, &bs_tr2, true, &pkt0_tr2));
    ASSERT_FALSE(pkt0_off.empty());
    ASSERT_FALSE(pkt0_tr1.empty());
    ASSERT_FALSE(pkt0_tr2.empty());
    EXPECT_NE(pkt0_off, pkt0_tr1);
    EXPECT_NE(pkt0_tr1, pkt0_tr2);
}

static constexpr const char* kFlagshipTargetChain =
    "pre=tbilateral(diameter=11,sdev=1.4,idev=40.0,cs=3.0,restype=2,d2=1);"
    "comp=cas(sharpness=0.25);"
    "super(pel=4,hpad=16,vpad=16,rfilter=2);"
    "analyse(blksize=64,overlap=32,search=3,searchparam=2,truemotion=1);"
    "recalc(blksize=32,overlap=16,search=3,searchparam=2);"
    "recalc(blksize=16,overlap=8,search=3,searchparam=2);"
    "recalc(blksize=8,overlap=4,search=3,searchparam=2);"
    "recalc(blksize=4,overlap=2,search=3,searchparam=2);"
    "degrain(tr=3,thsad=350,thscd1=400)";

TEST(McDenoisePipelineApiTest, FlagshipTargetChainDeterminismAndSimdParity) {
    std::vector<uint8_t> bs_lp1, bs_lp4, bs_c;
    McDenoiseParam p_lp1{"FlagshipLp1",
                         RANDOM_ACCESS,
                         10,
                         1,
                         false,
                         10,
                         kFlagshipTargetChain,
                         0,
                         UINT64_MAX};
    McDenoiseParam p_lp4{"FlagshipLp4",
                         RANDOM_ACCESS,
                         10,
                         4,
                         false,
                         10,
                         kFlagshipTargetChain,
                         0,
                         UINT64_MAX};
    McDenoiseParam p_c{"FlagshipScalar",
                       RANDOM_ACCESS,
                       10,
                       4,
                       false,
                       10,
                       kFlagshipTargetChain,
                       0,
                       0};

    ASSERT_TRUE(encode_mc_denoise(p_lp1, &bs_lp1));
    ASSERT_TRUE(encode_mc_denoise(p_lp4, &bs_lp4));
    ASSERT_TRUE(encode_mc_denoise(p_c, &bs_c));
    EXPECT_EQ(bs_lp1, bs_lp4);
    EXPECT_EQ(bs_lp4, bs_c);
}

TEST(McDenoisePipelineApiTest,
     OverlaysReceiveDenoisedPixelsAndStayDeterministic) {
    std::vector<uint8_t> bs_off, bs_lp1, bs_lp4;
    ASSERT_TRUE(encode_with_custom_tr(
        0, 1, 0, 3, true, RANDOM_ACCESS, 16, &bs_off, true));
    ASSERT_TRUE(encode_with_custom_tr(
        2, 1, 0, 3, true, RANDOM_ACCESS, 16, &bs_lp1, true));
    ASSERT_TRUE(encode_with_custom_tr(
        2, 4, 0, 3, true, RANDOM_ACCESS, 16, &bs_lp4, true));
    EXPECT_FALSE(bs_lp1.empty());
    EXPECT_EQ(bs_lp1, bs_lp4);
    EXPECT_NE(bs_off, bs_lp1);
}

#else /* !CONFIG_ENABLE_GPL_MVUTENSILS */

TEST(McDenoiseDisabledApiTest, RejectsMcDenoiseInBsdCleanBuild) {
    EbComponentType* enc = nullptr;
    EbSvtAv1EncConfiguration cfg{};
    ASSERT_EQ(svt_av1_enc_init_handle(&enc, &cfg), EB_ErrorNone);
    cfg.source_width = 320;
    cfg.source_height = 240;
    cfg.mc_denoise = 1;
    EXPECT_EQ(svt_av1_enc_set_parameter(enc, &cfg), EB_ErrorBadParameter);
    svt_av1_enc_deinit_handle(enc);
}

#endif /* CONFIG_ENABLE_GPL_MVUTENSILS */

}  // namespace
