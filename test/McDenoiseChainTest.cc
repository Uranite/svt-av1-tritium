/*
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
#include <cstring>

#include "gtest/gtest.h"
#include "mc_denoise_chain.h"

namespace {

TEST(McDenoiseChainTest, ParsesTargetTbilateralCasRecalcPipeline) {
    const char* chain =
        "pre=tbilateral(diameter=3,sdev=1.0,idev=50.0,cs=3.0,restype=2);"
        "comp=cas(sharpness=0.2);"
        "super(hpad=16,vpad=16,rfilter=2);"
        "analyse(blksize=32,overlap=16,search=3,searchparam=3,truemotion=1);"
        "recalc(blksize=16,overlap=8,search=3,searchparam=3,dct=10);"
        "degrain(tr=3,thsad=350,thscd1=400)";

    McdPipelineConfig pipe;
    svt_mcd_pipeline_set_defaults(&pipe);
    char err[256] = {0};
    ASSERT_EQ(svt_mcd_chain_parse(chain, &pipe, err, sizeof(err)), EB_ErrorNone)
        << err;

    ASSERT_EQ(pipe.pre.count, 1u);
    EXPECT_EQ(pipe.pre.filters[0].kind, MCD_FILT_TBILATERAL);
    EXPECT_EQ(pipe.pre.filters[0].u.tbil.diameter[0], 3);
    EXPECT_DOUBLE_EQ(pipe.pre.filters[0].u.tbil.sdev[0], 1.0);
    EXPECT_DOUBLE_EQ(pipe.pre.filters[0].u.tbil.idev[0], 50.0);
    EXPECT_DOUBLE_EQ(pipe.pre.filters[0].u.tbil.cs[0], 3.0);
    EXPECT_EQ(pipe.pre.filters[0].u.tbil.restype, 2);

    ASSERT_EQ(pipe.comp.count, 1u);
    EXPECT_EQ(pipe.comp.filters[0].kind, MCD_FILT_CAS);
    EXPECT_FLOAT_EQ(pipe.comp.filters[0].u.cas.sharpness, 0.2f);

    EXPECT_EQ(pipe.search.count, 0u);
    EXPECT_EQ(pipe.super_search.hpad, 16);
    EXPECT_EQ(pipe.super_search.vpad, 16);
    EXPECT_EQ(pipe.super_search.rfilter, 2);
    EXPECT_EQ(pipe.super_comp.rfilter, 2);

    EXPECT_EQ(pipe.analyse.blksize, 32);
    EXPECT_EQ(pipe.analyse.overlap, 16);
    EXPECT_EQ(pipe.analyse.search, 3);
    EXPECT_EQ(pipe.analyse.searchparam, 3);
    EXPECT_FALSE(pipe.analyse.satd);

    ASSERT_EQ(pipe.num_recalc, 1u);
    EXPECT_EQ(pipe.recalc[0].blksize, 16);
    EXPECT_EQ(pipe.recalc[0].overlap, 8);
    EXPECT_EQ(pipe.recalc[0].search, 3);
    EXPECT_EQ(pipe.recalc[0].searchparam, 3);
    EXPECT_TRUE(pipe.recalc[0].satd);

    EXPECT_EQ(pipe.degrain.tr, 3);
    EXPECT_EQ(pipe.degrain.thsad[0], 350);
    EXPECT_EQ(pipe.degrain.thscd1, 400);
}

TEST(McDenoiseChainTest, SupportsZeroAndMultipleRecalcPasses) {
    McdPipelineConfig pipe;
    char err[256] = {0};

    svt_mcd_pipeline_set_defaults(&pipe);
    ASSERT_EQ(svt_mcd_chain_parse("analyse(blksize=32);recalc(blksize=16);"
                                  "recalc(blksize=8);recalc(blksize=4)",
                                  &pipe,
                                  err,
                                  sizeof(err)),
              EB_ErrorNone)
        << err;
    ASSERT_EQ(pipe.num_recalc, 3u);
    EXPECT_EQ(pipe.recalc[0].blksize, 16);
    EXPECT_EQ(pipe.recalc[1].blksize, 8);
    EXPECT_EQ(pipe.recalc[2].blksize, 4);

    ASSERT_EQ(svt_mcd_chain_parse("recalc(none)", &pipe, err, sizeof(err)),
              EB_ErrorNone)
        << err;
    EXPECT_EQ(pipe.num_recalc, 0u);
}

TEST(McDenoiseChainTest, FlatFlagsUseUpstreamScalesAndGuardBlksize4) {
    EbSvtAv1EncConfiguration cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.mc_denoise = 1;
    cfg.mc_denoise_tr = 2;
    cfg.mc_denoise_thsad = 300;
    cfg.mc_denoise_blksize = 4;
    cfg.mc_denoise_prefilter = 1;
    cfg.mc_denoise_limit = 2.5f;

    McdPipelineConfig pipe;
    char err[256] = {0};
    ASSERT_EQ(svt_mcd_pipeline_resolve(&cfg, &pipe, err, sizeof(err)),
              EB_ErrorNone)
        << err;
    ASSERT_EQ(pipe.search.count, 1u);
    EXPECT_EQ(pipe.search.filters[0].u.dft.sloc_count, 3u);
    EXPECT_FLOAT_EQ(pipe.search.filters[0].u.dft.sloc_val[2], 15.0f);
    EXPECT_TRUE(pipe.search.filters[0].u.dft.mask);
    EXPECT_EQ(pipe.analyse.blksize, 4);
    EXPECT_EQ(pipe.num_recalc, 0u);
    EXPECT_FLOAT_EQ(pipe.degrain.thscd2, 51.0f);
    EXPECT_TRUE(pipe.degrain.has_limit[0]);
    EXPECT_FLOAT_EQ(pipe.degrain.limit[0], 2.5f);

    EXPECT_EQ(svt_av1_enc_parse_parameter(&cfg, "mc-denoise-tr", "3"),
              EB_ErrorNone);
    EXPECT_EQ(cfg.mc_denoise_tr, 3u);
    EXPECT_EQ(svt_av1_enc_parse_parameter(&cfg, "mc-denoise-thsad", "250"),
              EB_ErrorNone);
    EXPECT_EQ(cfg.mc_denoise_thsad, 250u);
    EXPECT_EQ(svt_av1_enc_parse_parameter(&cfg, "mc-denoise-blksize", "32"),
              EB_ErrorNone);
    EXPECT_EQ(cfg.mc_denoise_blksize, 32u);
    EXPECT_EQ(svt_av1_enc_parse_parameter(&cfg, "mc-denoise-prefilter", "0"),
              EB_ErrorNone);
    EXPECT_EQ(cfg.mc_denoise_prefilter, 0u);
    EXPECT_EQ(svt_av1_enc_parse_parameter(&cfg, "mc-denoise-limit", "3.5"),
              EB_ErrorNone);
    EXPECT_FLOAT_EQ(cfg.mc_denoise_limit, 3.5f);
    EXPECT_EQ(svt_av1_enc_parse_parameter(&cfg, "mc-denoise-fast", "1"),
              EB_ErrorNone);
    EXPECT_EQ(cfg.mc_denoise_fast, 1u);
    EXPECT_EQ(svt_av1_enc_parse_parameter(&cfg, "mc-denoise-fast", "0"),
              EB_ErrorNone);
    EXPECT_EQ(cfg.mc_denoise_fast, 0u);

    // low-level knobs chain-only
    EXPECT_EQ(svt_av1_enc_parse_parameter(&cfg, "mc-denoise-thsad2", "250"),
              EB_ErrorBadParameter);
    EXPECT_EQ(svt_av1_enc_parse_parameter(&cfg, "mc-denoise-overlap", "4"),
              EB_ErrorBadParameter);
    EXPECT_EQ(svt_av1_enc_parse_parameter(&cfg, "mc-denoise-planes", "3"),
              EB_ErrorBadParameter);
}

TEST(McDenoiseChainTest, ChainCoversHiddenMcDegrainKnobs) {
    EbSvtAv1EncConfiguration cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.mc_denoise = 1;
    char chain[] =
        "analyse(blksize=32,overlap=12);"
        "recalc(blksize=16,overlap=6,thsad=175);"
        "recalc(blksize=8,overlap=3,thsad=175);"
        "degrain(tr=3,thsad=400,thsad2=250,thscd1=450,thscd2=52.5,planes=0)";
    cfg.mc_denoise_chain = chain;

    McdPipelineConfig pipe;
    char err[256] = {0};
    ASSERT_EQ(svt_mcd_pipeline_resolve(&cfg, &pipe, err, sizeof(err)),
              EB_ErrorNone)
        << err;
    EXPECT_EQ(pipe.analyse.blksize, 32);
    EXPECT_EQ(pipe.analyse.overlap, 12);
    ASSERT_EQ(pipe.num_recalc, 2u);
    EXPECT_EQ(pipe.recalc[0].blksize, 16);
    EXPECT_EQ(pipe.recalc[0].overlap, 6);
    EXPECT_EQ(pipe.recalc[0].thsad, 175);
    EXPECT_EQ(pipe.recalc[1].blksize, 8);
    EXPECT_EQ(pipe.recalc[1].overlap, 3);
    EXPECT_EQ(pipe.recalc[1].thsad, 175);
    EXPECT_EQ(pipe.degrain.tr, 3u);
    EXPECT_TRUE(pipe.degrain.has_thsad2);
    EXPECT_EQ(pipe.degrain.thsad2[0], 250);
    EXPECT_EQ(pipe.degrain.thscd1, 450);
    EXPECT_FLOAT_EQ(pipe.degrain.thscd2, 52.5f);
    EXPECT_EQ(pipe.degrain.plane_mask, 1u);
}

TEST(McDenoiseChainTest, RejectsInvalidChains) {
    McdPipelineConfig pipe;
    char err[256] = {0};

    svt_mcd_pipeline_set_defaults(&pipe);
    EXPECT_EQ(svt_mcd_chain_parse("bogus(a=1)", &pipe, err, sizeof(err)),
              EB_ErrorBadParameter);

    svt_mcd_pipeline_set_defaults(&pipe);
    EXPECT_EQ(svt_mcd_chain_parse(
                  "pre=tbilateral(diameter=4)", &pipe, err, sizeof(err)),
              EB_ErrorBadParameter);

    svt_mcd_pipeline_set_defaults(&pipe);
    EXPECT_EQ(
        svt_mcd_chain_parse(
            "analyse(blksize=16);recalc(blksize=32)", &pipe, err, sizeof(err)),
        EB_ErrorBadParameter);

    svt_mcd_pipeline_set_defaults(&pipe);
    EXPECT_EQ(svt_mcd_chain_parse("degrain(tr=26)", &pipe, err, sizeof(err)),
              EB_ErrorBadParameter);

    svt_mcd_pipeline_set_defaults(&pipe);
    EXPECT_EQ(svt_mcd_chain_parse(
                  "analyse(blksize=16,blksizev=4)", &pipe, err, sizeof(err)),
              EB_ErrorBadParameter);

    svt_mcd_pipeline_set_defaults(&pipe);
    EXPECT_EQ(
        svt_mcd_chain_parse("analyse(blksize=16,blksizev=2,overlap=0,dct=10)",
                            &pipe,
                            err,
                            sizeof(err)),
        EB_ErrorBadParameter);

    svt_mcd_pipeline_set_defaults(&pipe);
    EXPECT_EQ(svt_mcd_chain_parse("super(rfilter=3)", &pipe, err, sizeof(err)),
              EB_ErrorBadParameter);

    svt_mcd_pipeline_set_defaults(&pipe);
    EXPECT_EQ(
        svt_mcd_chain_parse(
            "search=dfttest(sbsize=16,sosize=10)", &pipe, err, sizeof(err)),
        EB_ErrorBadParameter);

    svt_mcd_pipeline_set_defaults(&pipe);
    EXPECT_EQ(svt_mcd_chain_parse(
                  "super(chroma=0);analyse(chroma=1)", &pipe, err, sizeof(err)),
              EB_ErrorBadParameter);

    svt_mcd_pipeline_set_defaults(&pipe);
    ASSERT_EQ(svt_mcd_chain_parse(
                  "analyse(blksize=16,overlap=3)", &pipe, err, sizeof(err)),
              EB_ErrorNone);
    EXPECT_EQ(svt_mcd_pipeline_validate_format(&pipe, 1, 1, err, sizeof(err)),
              EB_ErrorBadParameter);

    // mvutensils requires overlap/pad divisibility on subsampled YUV even when
    // chroma=0
    svt_mcd_pipeline_set_defaults(&pipe);
    ASSERT_EQ(
        svt_mcd_chain_parse(
            "analyse(chroma=0,blksize=16,overlap=3)", &pipe, err, sizeof(err)),
        EB_ErrorNone);
    EXPECT_EQ(svt_mcd_pipeline_validate_format(&pipe, 1, 1, err, sizeof(err)),
              EB_ErrorBadParameter);
    EXPECT_EQ(svt_mcd_pipeline_validate_format(&pipe, 0, 0, err, sizeof(err)),
              EB_ErrorNone);

    svt_mcd_pipeline_set_defaults(&pipe);
    ASSERT_EQ(
        svt_mcd_chain_parse(
            "recalc(chroma=0,blksize=8,overlap=3)", &pipe, err, sizeof(err)),
        EB_ErrorNone);
    EXPECT_EQ(svt_mcd_pipeline_validate_format(&pipe, 1, 1, err, sizeof(err)),
              EB_ErrorBadParameter);
    EXPECT_EQ(svt_mcd_pipeline_validate_format(&pipe, 0, 0, err, sizeof(err)),
              EB_ErrorNone);

    svt_mcd_pipeline_set_defaults(&pipe);
    ASSERT_EQ(svt_mcd_chain_parse("super(chroma=0,hpad=15);analyse(chroma=0)",
                                  &pipe,
                                  err,
                                  sizeof(err)),
              EB_ErrorNone);
    EXPECT_EQ(svt_mcd_pipeline_validate_format(&pipe, 1, 1, err, sizeof(err)),
              EB_ErrorBadParameter);
    EXPECT_EQ(svt_mcd_pipeline_validate_format(&pipe, 0, 0, err, sizeof(err)),
              EB_ErrorNone);

    // upstream mvutensils/vs-jetpack reject limit <= 0
    svt_mcd_pipeline_set_defaults(&pipe);
    EXPECT_EQ(svt_mcd_chain_parse("degrain(limit=0)", &pipe, err, sizeof(err)),
              EB_ErrorBadParameter);
    svt_mcd_pipeline_set_defaults(&pipe);
    EXPECT_EQ(svt_mcd_chain_parse("degrain(limitc=0)", &pipe, err, sizeof(err)),
              EB_ErrorBadParameter);
}

TEST(McDenoiseChainTest, DfttestDefaultsMatchVsDfttest2) {
    McdPipelineConfig pipe;
    svt_mcd_pipeline_set_defaults(&pipe);
    char err[256] = {0};
    ASSERT_EQ(
        svt_mcd_chain_parse(
            "search=dfttest(sigma=6.0,slocation=0.0:4.0|0.2:9.0|1.0:15.0)",
            &pipe,
            err,
            sizeof(err)),
        EB_ErrorNone)
        << err;
    ASSERT_EQ(pipe.search.count, 1u);
    const McdDftCfg& d = pipe.search.filters[0].u.dft;
    EXPECT_FALSE(d.mask);
    EXPECT_EQ(d.ftype, 0);
    EXPECT_EQ(d.sbsize, 16);
    EXPECT_EQ(d.sosize, 12);
    EXPECT_EQ(d.sloc_count, 3u);
    EXPECT_FLOAT_EQ(d.sloc_freq[1], 0.2f);
    EXPECT_FLOAT_EQ(d.sloc_val[1], 9.0f);
}

TEST(McDenoiseChainTest, ValidatesThscd1MaxAndLimit255AndNonSquareOverlap) {
    McdPipelineConfig pipe;
    char err[256] = {0};

    svt_mcd_pipeline_set_defaults(&pipe);
    EXPECT_EQ(svt_mcd_chain_parse(
                  "degrain(thscd1=16320,limit=255)", &pipe, err, sizeof(err)),
              EB_ErrorNone)
        << err;
    EXPECT_EQ(pipe.degrain.thscd1, 16320);
    EXPECT_TRUE(pipe.degrain.has_limit[0]);

    svt_mcd_pipeline_set_defaults(&pipe);
    EXPECT_EQ(
        svt_mcd_chain_parse("degrain(thscd1=16321)", &pipe, err, sizeof(err)),
        EB_ErrorBadParameter);

    svt_mcd_pipeline_set_defaults(&pipe);
    ASSERT_EQ(svt_mcd_chain_parse("analyse(blksize=16|8);recalc(blksize=8|4)",
                                  &pipe,
                                  err,
                                  sizeof(err)),
              EB_ErrorNone)
        << err;
    EXPECT_EQ(pipe.analyse.overlap, 8);
    EXPECT_EQ(pipe.analyse.overlapv, 4);
    EXPECT_EQ(pipe.recalc[0].overlap, 4);
    EXPECT_EQ(pipe.recalc[0].overlapv, 2);

    // TBilateral double precision parsing
    svt_mcd_pipeline_set_defaults(&pipe);
    ASSERT_EQ(svt_mcd_chain_parse("pre=tbilateral(sdev=1.4,idev=7.0,cs=1.0)",
                                  &pipe,
                                  err,
                                  sizeof(err)),
              EB_ErrorNone)
        << err;
    EXPECT_DOUBLE_EQ(pipe.pre.filters[0].u.tbil.sdev[0], 1.4);
    EXPECT_DOUBLE_EQ(pipe.pre.filters[0].u.tbil.idev[0], 7.0);
    EXPECT_DOUBLE_EQ(pipe.pre.filters[0].u.tbil.cs[0], 1.0);
}

TEST(McDenoiseChainTest, PrefilterZeroResolvesToFullRangeCurve) {
    EbSvtAv1EncConfiguration cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.mc_denoise = 1;
    cfg.mc_denoise_prefilter = 0;

    McdPipelineConfig pipe;
    char err[256] = {0};
    ASSERT_EQ(svt_mcd_pipeline_resolve(&cfg, &pipe, err, sizeof(err)),
              EB_ErrorNone)
        << err;
    ASSERT_EQ(pipe.search.count, 1u);
    EXPECT_EQ(pipe.search.filters[0].kind, MCD_FILT_FULLRANGE);
    EXPECT_DOUBLE_EQ(pipe.search.filters[0].u.fullrange.slope, 2.0);
    EXPECT_DOUBLE_EQ(pipe.search.filters[0].u.fullrange.smooth, 0.0625);

    svt_mcd_pipeline_set_defaults(&pipe);
    ASSERT_EQ(
        svt_mcd_chain_parse(
            "search=fullrange(slope=1.5,smooth=0.1)", &pipe, err, sizeof(err)),
        EB_ErrorNone)
        << err;
    EXPECT_DOUBLE_EQ(pipe.search.filters[0].u.fullrange.slope, 1.5);
    EXPECT_DOUBLE_EQ(pipe.search.filters[0].u.fullrange.smooth, 0.1);

    svt_mcd_pipeline_set_defaults(&pipe);
    EXPECT_EQ(svt_mcd_chain_parse(
                  "search=fullrange(smooth=0)", &pipe, err, sizeof(err)),
              EB_ErrorBadParameter);
    svt_mcd_pipeline_set_defaults(&pipe);
    EXPECT_EQ(svt_mcd_chain_parse(
                  "search=fullrange(slope=999)", &pipe, err, sizeof(err)),
              EB_ErrorBadParameter);
}

TEST(McDenoiseChainTest, FlatDefaultLimit255IsUnlimitedAndBlksize4SkipsRecalc) {
    EbSvtAv1EncConfiguration cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.mc_denoise = 1;
    cfg.mc_denoise_tr = 1;
    cfg.mc_denoise_thsad = 400;
    cfg.mc_denoise_blksize = 4;
    cfg.mc_denoise_limit = 255.0f;

    McdPipelineConfig pipe;
    char err[256] = {0};
    ASSERT_EQ(svt_mcd_pipeline_resolve(&cfg, &pipe, err, sizeof(err)),
              EB_ErrorNone)
        << err;
    for (int i = 0; i < 3; ++i) {
        EXPECT_FALSE(pipe.degrain.has_limit[i]);
    }
    EXPECT_EQ(pipe.num_recalc, 0u);

    svt_mcd_pipeline_set_defaults(&pipe);
    ASSERT_EQ(
        svt_mcd_chain_parse("degrain(limit=255)", &pipe, err, sizeof(err)),
        EB_ErrorNone)
        << err;
    for (int i = 0; i < 3; ++i) {
        EXPECT_TRUE(pipe.degrain.has_limit[i]);
        EXPECT_FLOAT_EQ(pipe.degrain.limit[i], 255.0f);
    }
}

}  // namespace
