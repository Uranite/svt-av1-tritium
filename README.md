# SVT-AV1-Tritium

SVT-AV1-Tritium is a fork of SVT-AV1-HDR created to reunite the fragmented feature sets of the two main SVT-AV1 forks, SVT-AV1-HDR and SVT-AV1-Essential, into one encoder.

SVT-AV1-Tritium is built on SVT-AV1-HDR, which is the Scalable Video Technology for AV1 (SVT-AV1 Encoder) with perceptual enhancements for psychovisually optimal SDR and HDR AV1 encoding. The goal is to create the best encoding implementation for perceptual quality with AV1, with additional optimizations for HDR content and content with film grain.

## Downloads

Currently, there are [HandBrake](https://github.com/Uranite/HandBrake-SVT-AV1-Tritium?tab=readme-ov-file#downloads-and-build-status) and [ffmpeg](https://github.com/Uranite/FFmpeg-Builds-SVT-AV1-Tritium) builds with SVT-AV1-Tritium available.

Additionally, standalone EncApp builds optimized with LTO + PGO can be found [here](https://github.com/Uranite/svt-av1-tritium/releases), provided by [build-svt-av1](https://github.com/Akatmks/build-svt-av1).

## Quick Overview

SVT-AV1-Tritium inherits most of SVT-AV1-HDR's defaults, which were chosen to strike a good balance between **detail retention** and **artifact prevention** across a wide variety of content (e.g. live action, animation and screen recordings).

For the majority of use cases, only three parameters are required to be adjusted: tuning mode, CRF and preset.

Some popular use case examples:
- Prioritize even further detail retention over artifact prevention (tune VQ):  
  `--tune 0 --crf xx (any, start with 35) --preset x (2 to 6 recommended)`
- Prioritize film grain retention (tune Film Grain):  
  `--tune 6 --crf xx (20 to 40 recommended, start with 30) --preset x (1 or 2 *HIGHLY* recommended)`
- Still image coding (tune IQ + AVIF):  
  `--tune 3 --crf xx (any, start with 30) --preset x (2 to 6 recommended) --avif 1`

If desired, additional parameters (described down below) are available for further tweaking and hypertuning of the encoding process.

Note: SVT-AV1-Tritium allocates bits in a very different way than (mainline) SVT-AV1, so adjusting the CRF value is expected to match a certain bitrate or file size target.

## Information

Unlike its predecessor (SVT-AV1-PSY), SVT-AV1-HDR features a more relaxed development cycle, and so are its expectations:

- New versions are only used for source code tagging purposes -- no first-party binaries will be provided
- Rebases onto SVT-AV1 are only guaranteed on **major** version changes (e.g. 4.0, 5.0, etc.)
- However, minor or patch version releases might still happen in practice
- Major releases don't have any set dates to ensure the integration of SVT-AV1-HDR's features with the rebased mainline code is solid

For additional docs (build instructions, documentation, usage, etc.), see the [SVT-AV1 README](README_mainline.md).

## Feature Additions

### SVT-AV1-Tritium

- `--mc-denoise` *0 and 1*

Motion-compensated temporal denoising applied to the input before encoding, using MVUtensils for motion estimation and temporal degraining with a DFTTest spatial prefilter. The default is 0. Requires a build with `-DENABLE_GPL_MVUTENSILS=ON`, which makes the resulting binaries GPL-3.0-or-later.

- `--mc-denoise-chain` *string*

Semicolon-separated stage chain (`pre=`, `search=`, `comp=`, `super`, `super_comp`, `analyse`, `recalc`, `degrain`) that overrides the flat `--mc-denoise-*` options. See [Docs/Parameters.md](Docs/Parameters.md) and [Docs/Appendix-Mc-Denoise.md](Docs/Appendix-Mc-Denoise.md) for the full reference.

### From [SVT-AV1-HDR-Personalized](https://github.com/Clybius/svt-av1-hdr-personalized)

- `--enable-daala` *0 to 4*

Enables the Daala perceptual distortion metric, which uses frequency-domain masking to better preserve fine textures and grain.

- **1**: CDEF
- **2**: 1 + TX Search + MDS3 Selection
- **3**: 2 + DCT TX
- **4**: 3 + MDS0 + IFS RD + OBMC

- `--enable-daala-rd` *0 to 1*

Enables the Daala distortion metric in model RD curvfit decisions (inter-intra mode search and rate-distortion costs), independent of `--enable-daala`.

- `--enable-daala-filtering` *0 to 3*

Uses the Daala distortion metric for in-loop filtering decisions: **1** loop restoration, **2** + temporal filtering, **3** + deblocking.

### From [SVT-AV1-Essential](https://github.com/nekotrix/SVT-AV1-Essential)

- `--enable-dlf 3`

3 forces the most accurate loop filter for every encoding scenario, with important consequences in compute time at faster presets.

- `--scd` *0 and 1*

(Re-)introduce keyframes on scene changes, for more accurate seeking and lowered quality inconsistencies. The feature was tuned for the highest accuracy following a [testing](https://gist.github.com/nekotrix/a025a48448ce05c3af9bd162dda70f66) round. 

- `--min-keyint` *-1 to keyint*

The minimum amount of frames before a new keyframe can be introduced by the SCD feature, which helps prevent cases of keyframes spamming.
-1 sets an automatic minimum keyframes placement of a multiple of the mini-gop length.
0 disables all limitations on SCD and is not recommended.

- `--auto-tiling` *0 and 1*

Automatically sets tiles appropriate for the source input resolution, which in turn improves decoding performance with minimal effect on efficiency. The feature was tuned following a [testing](https://wiki.x266.mov/blog/svt-av1-fourth-deep-dive-p2#tiles) round 

- `FFMS2 support` ([discussion](https://github.com/nekotrix/SVT-AV1-Essential/discussions/7))

You can now feed the standalone encoder regular video files like MP4s, MKVs, M2TSs and many others without having to rely on piping with FFmpeg or VSPipe. Though you need to compile the encoder with FFMS2 support enabled.

- `--crop` *W:H[:X[:Y]]*

Crops the input video before encoding, which is handy for trimming letterboxed or pillarboxed black bars without an extra pass. The format is `W:H[:X[:Y]]`, where `W` and `H` are the cropped dimensions and `X` and `Y` are the top-left offset; any omitted offset is auto-centered.
Dimensions and offsets must be even.
Like FFMS2 itself, this requires an FFMS2-enabled build and therefore only works with container inputs (MP4s, MKVs, M2TSs, etc.) rather than raw yuv/y4m or piped input.

- `--zones`

In CRF/CQP mode, allows setting different quality levels for the specified frame ranges.  
For example, `--zones 0,100,20;101,200,40` applies a CRF/CQP value of 20 to frames 0-100, a CRF/CQP value of 40 to frames 101-200, while maintaining the original quality level for all other frames.

- **`--enable-alt-dlf`** *0 to 3*

Proposes different DLF trade-offs, typically resulting in weaker deblocking but improved fidelity. May gradually cause higher distortion, especially at high presets.  
It is recommended to pair it with `--enable-dlf 3` to force the best DLF quality level, which can improve results at the cost of speed.

- `--low-memory` *0 to 2*

This parameter sets options that reduce RAM usage of the encoding instance significantly.
Enabling low-memory can have some impact on encoding speeds and perceptual quality.
It is most effective in CRF/CQP Random Access mode.

- `--hide-banner` *0 and 1*

Hides the encoder parameters banner that is normally printed at the start of an encode. This helps keep the console output cleaner if you are scripting or wrapping the encoder.

- `--pin` *0 to core count*

Pins the encoder threads to the first N logical processors of the machine. This gives better control over CPU core usage. Default is 0 (unpinned).

- **`--webm`**

Outputs the bitstream in a WebM container instead of IVF, including the encoder version and command-line settings as track tags. A `.webm` output extension selects WebM automatically. Requires building with `--use-webm-io` (`enable-webm` in `build.bat`).

- **Automatic output fallback**

When no output path is given, the encoder derives one from the input file name (`<input>_tritium.ivf`, `.obu`, or `.webm` depending on the selected format).

- `--fgs-seed` *comma-separated seeds, or -1*

Sets the film grain random seed(s) used for grain synthesis. Multiple seeds are cycled in display order; `-1` selects the built-in seed pool, which reduces repeating grain patterns. Default is unset (legacy seed).

- `--film-grain -1`

Enables automatic film grain analysis: the encoder estimates the grain strength from the source and applies film grain synthesis automatically. `0` disables film grain, and `1` to `50` set a manual denoising strength. Use it with `--fgs-seed -1` to reduce repeating grain patterns across frames.

- `--fgs-multiplier` *0 to 2*

Scales the synthesized grain amplitude for automatic film grain (`--film-grain -1`) only. The default is 1; `0` disables grain synthesis.


### SVT-AV1-HDR

- `PQ-optimized Variance Boost curve`

A custom curve specifically designed for HDR video and images with a Perceptual Quantizer (PQ) transfer. It can manually be turned on by setting `--variance-boost-curve 3`, or automatically by setting the corresponding CICP value `--transfer-characteristics 16`.

- `Film Grain tune (tune 6)`

An opinionated tune optimized for film grain retention and temporal consistency. The recommended CRF range to use tune 6 is 20 to 40.

Tune 6 is equivalent to setting these parameters: `--tune 0 --enable-tf 0 --enable-restoration 0 --enable-cdef 0 --complex-hvs 1 --tx-bias 1 --ac-bias 4.00`.

- `High Profile / 4:4:4`

Allows encoding in High Profile, 4:4:4 (no chroma subsampling). Perfect for screen recordings and high-quality AVIFs. Enabled automatically when source is a 4:4:4 Y4M or with `--color-format 444` if it's a raw YUV.

- `--enable-qmpsnr` *0 and 1*

Uses quantization matrices in the distortion computation for RD search, providing visual gains especially for images. A feature from libaom. Default is 1 for tune IQ, 0 otherwise.

- `--cdef-scaling` *1 (0.06x) to 30 (2x)*

Controls how 'strongly' the CDEF (Constrained Directional Enhancement Filter) is applied to the output. Lower values make output sharper, at the expense of ringing artifacts. Higher values make output smoother, with fewer ringing artifacts. Values of 10-12 have been reported to be useful by multiple people.

- `--photon-noise` *0 to 100000*

Generates a physically motivated photon-noise film grain table from a simulated camera ISO sensitivity. The table is applied as `--fgs-table` during the encode.

- `--photon-noise-chroma` *0 and 1*

Applies the photon-noise table to the chroma planes using luma scaling, default is 0.

- `--noise` *0 to 200*

Generates and adds noise table with specified strength value to be used as fgs-table during the encode. 50 is roughly equivalent to `--film-grain 50`.

- `--noise-chroma` *-1 to 200*

Adds chroma noise with strength based on `--noise` setting (-1) or sets a strength value independently (0-100), default is -1 (chroma strength is ~60% of `--noise`).

- `--noise-chroma-from-luma` *0 and 1*

Apply noise to chroma planes based on the luma plane. When enabled, chroma noise will appear on grayscale content, default is 0.

- `--noise-size` *-1 to 13*

Set grain size for generated noise table, default is -1 (auto, based on input resolution).

- `--enable-alt-cdef 4`

Predicts the frame's CDEF strength palette, damping and regional strength indices from source analysis and frame quantizer. Tune IQ uses it by default.

### From SVT-AV1-Essential

- `--enable-alt-cdef` *0 to 3*

Limits the CDEF search to weaker strengths and combines absolute and squared error for luma at high fidelity to help retain fine detail.

- `--enable-tf 3`

Extends temporal filtering to all frames, not just keyframes and alt-refs. Functionally serves as a noise-reduction mechanism.

### From SVT-AV1-PSY

- `--variance-boost-strength` *1 to 4* (**[Merged to Mainline](https://gitlab.com/AOMediaCodec/SVT-AV1/-/merge_requests/2195)**)

Provides control over our augmented AQ Modes 0 and 2 which can utilize variance information in each frame for more consistent quality under high/low contrast scenes. Four curve options are provided, and the default is curve 2. 1: mild, 2: gentle, 3: medium, 4: aggressive.

- `--variance-octile` *1 to 8* (**[Merged to Mainline](https://gitlab.com/AOMediaCodec/SVT-AV1/-/merge_requests/2195)**)

Controls how "selective" the algorithm is when boosting superblocks, based on their low/high 8x8 variance ratio. A value of 1 is the least selective, and will readily boost a superblock if only 1/8th of the superblock is low variance. Conversely, a value of 8 will only boost if the *entire* superblock is low variance. Lower values increase bitrate. The default value is 5.

- `--variance-boost-curve` *0 to 3* (**[Merged to Mainline](https://gitlab.com/AOMediaCodec/SVT-AV1/-/merge_requests/2357)**)

Enables different kinds of Variance Boost curves, with different bit allocation and visual characteristics. The default is 0.

- `--ac-bias` *0.0 to 8.0* (**[Merged to Mainline](https://gitlab.com/AOMediaCodec/SVT-AV1/-/merge_requests/2513)**)

Configures psychovisual rate distortion strength to improve perceived quality by measuring and attempting to preserve the visual energy distribution of high-frequency details and textures. The default is 1.0.

- `--tx-bias` *0 to 3*

Configure psychovisually-oriented pathways that bias towards sharpness and detail retention, at the possible expense of increased blocking and banding.

- `--tf-strength` *0 to 4* (**[Merged to Mainline](https://gitlab.com/AOMediaCodec/SVT-AV1/-/merge_requests/2352)**)

Manually adjust temporal filtering strength to adjust the trade-off between fewer artifacts in motion and fine detail retention. Each increment is a 2x increase in temporal filtering strength; the default value of 1 is 4x weaker than mainline SVT-AV1's default temporal filter (which would be equivalent to 3 here).

- `--kf-tf-strength` *0 to 4*

Manually adjust temporal filtering strength specifically on keyframes. Each increment is a 2x increase in temporal filtering strength; a value of 1 is 4x weaker than mainline SVT-AV1's default temporal filter (which would be equivalent to 3 here). The default value is 1, which reduces alt-ref temporal filtering strength by 4x on keyframes.

- `--noise-norm-strength` *0 to 4*

In a scenario where a video frame contains areas with fine textures or flat regions, noise normalization helps maintain visual quality by boosting certain AC coefficients. The default value is 1.

- `--qp-scale-compress-strength` *0.0 to 8.0* (**[Merged to Mainline (strengths 0 to 3)](https://gitlab.com/AOMediaCodec/SVT-AV1/-/merge_requests/2461)**)

Increases video quality temporal consistency, especially with clips that contain film grain and/or contain fast-moving objects.

- `--chroma-qm-min` & `--chroma-qm-max` *0 to 15* (**[Merged to Mainline](https://gitlab.com/AOMediaCodec/SVT-AV1/-/merge_requests/2442)**)

Set the minimum & maximum quantization matrices for chroma planes. The defaults are 8 and 15, respectively. These options decouple chroma quantization matrix control from the luma quantization matrix options currently available, allowing for more control over chroma quality.

- `Tune IQ` (**[Ported to libaom](https://aomedia.googlesource.com/aom/+/refs/tags/v3.12.0)**, **[Merged to Mainline](https://gitlab.com/AOMediaCodec/SVT-AV1/-/merge_requests/2489)**)

A new tune, optimized for still images based on SSIMULACRA2 performance on the CID22 Validation test set. Not recommended for use outside of all-intra encoding.

- `Extended CRF` (**[Merged to Mainline: quarter-step](https://gitlab.com/AOMediaCodec/SVT-AV1/-/merge_requests/2503)**, **[extension to 70](https://gitlab.com/AOMediaCodec/SVT-AV1/-/merge_requests/2522)**)

Provides a more versatile and granular way to set CRF. Range has been extended to 70 (from 63) to help with ultra-low bitrate encodes, and can now be set in quarter-step (0.25) increments.

- `--hbd-mds` *-1 to 2* (**[Merged to Mainline](https://gitlab.com/AOMediaCodec/SVT-AV1/-/merge_requests/2644)**)

This setting is short for High Bit Depth - Mode DecisionS. It controls the bit-depth at which internal operations are performed at.

-1 follows the default preset behavior, 0 forces 8-bit mode decision for everything, 1 forces 10-bit, 2 is adaptive 8/10-bit based on scenario. Default is -1, following default preset behavior.

- `Presets -2 & -3`

Terrifically slow encoding modes for research purposes.

- `--sharpness` *0 to 7* (**[Merged to Mainline](https://gitlab.com/AOMediaCodec/SVT-AV1/-/merge_requests/2346)**)

A parameter for modifying loopfilter deblock sharpness and rate distortion to improve visual fidelity. The default is 1.

- `--dolby-vision-rpu` *path to file*

Set the path to a Dolby Vision RPU for encoding Dolby Vision video. SVT-AV1-Tritium needs to be built with the `enable-libdovi` flag enabled in build.sh (see `./Build/linux/build.sh --help` for more info) (Thank you @quietvoid !)

- `--hdr10plus-json` *path to file*

Set the path to an HDR10+ JSON file for encoding HDR10+ video. SVT-AV1-Tritium needs to be built with the `enable-hdr10plus` flag enabled in build.sh (see `./Build/linux/build.sh --help` for more info) (Thank you @quietvoid !)

- `Detailed progress` (**[Merged to Mainline](https://gitlab.com/AOMediaCodec/SVT-AV1/-/merge_requests/2511)**)

A new progress mode that provides more detailed information about the encoding process.

- `--fgs-table` *path to file* (**[Merged to Mainline](https://gitlab.com/AOMediaCodec/SVT-AV1/-/commit/ae7ce1abc5f3f7913624f728ae123f8b8c1e30de)**)

Argument for providing a film grain table for synthetic film grain (similar to aomenc's '--film-grain-table=' argument).

- `--enable-dlf 2` (**[Merged to Mainline](https://gitlab.com/AOMediaCodec/SVT-AV1/-/merge_requests/2468)**)

Enables a more accurate loop filter that prevents blocking, for a modest increase in compute time (most noticeable at presets 7 to 9).

- `Higher-quality presets for 8K and 16K`

Lowers the minimum available preset from 5 to 2 for higher-quality 8K and 16K encoding (64 GB of RAM recommended per encoding instance).

- `--luminance-qp-bias` *0 to 100* (**[Merged to Mainline](https://gitlab.com/AOMediaCodec/SVT-AV1/-/merge_requests/2348)**)

Enables frame-level luminance bias to improve quality in dark scenes by adjusting frame-level QP based on average luminance across each frame.

- `--max-tx-size` *32 and 64* (**[Merged to Mainline](https://gitlab.com/AOMediaCodec/SVT-AV1/-/merge_requests/2507)**)

Restricts available transform sizes to a maximum of 32x32 or 64x64 pixels. Can help slightly improve detail retention at high fidelity CRFs.

- `--adaptive-film-grain` *0 and 1* (**[Merged to Mainline](https://gitlab.com/AOMediaCodec/SVT-AV1/-/merge_requests/2347)**)

Adaptively varies the film grain blocksize based on the resolution of the input video. Often greatly improves the consistency of film grain in the output video, reducing grain patterns. Disabled by default.

- `Odd dimension encoding support` (**[Merged to Mainline](https://gitlab.com/AOMediaCodec/SVT-AV1/-/merge_requests/2350)**)

Allows the encoder to accept content with odd width and/or height (e.g. 1920x817px). Gone are the "Source Width/Height must be even for YUV_420 colorspace" messages.

- `Reduced minimum width/height requirements` (**[Merged to Mainline](https://gitlab.com/AOMediaCodec/SVT-AV1/-/merge_requests/2356)**)

Allows the encoder to accept content with width and/or height as small as 4 pixels (e.g. 32x18px).

- `--enable-tf 2` (**[Merged to Mainline](https://gitlab.com/AOMediaCodec/SVT-AV1/-/merge_requests/2352)**)

Adaptively varies temporal filtering strength based on 64x64 block error. This can slightly improve visual fidelity in scenes with fast motion or fine detail. Setting this to 2 will override `--tf-strength` and `--kf-tf-strength`, as their values will be automatically determined by the encoder.

- `--alt-ssim-tuning` *0 and 1*

Enables VQ psychovisual optimizations from tune 0, as well as changing SSIM rate-distortion calculations by utilizing an alternative per-pixel variance function across 4X4, 8X8, and 16X16 blocks. The per-block lambda scaling factors are anchored to a fixed reference instead of a per-superblock geometric mean, so absolute block activity - not just activity relative to a superblock mean - drives lambda and bits can move freely across superblock boundaries and frames. Currently only operates on tune 2. The default is 0.

- `Enhanced Content Detection` (**[Merged to Mainline](https://gitlab.com/AOMediaCodec/SVT-AV1/-/merge_requests/2494)**)

A smarter content detection algorithm to optimize the encoder for either screen or photographic content based on the image. This helps Tune IQ achieve better visual fidelity on still images.

- `--noise-adaptive-filtering` *0 to 4*

Controls noise detection which disables CDEF/restoration when noise level is high enough. [0: off, 1: both CDEF and restoration noise-adaptive filtering are on, 2: default tune behavior, 3: noise-adaptive CDEF only, 4: noise-adaptive restoration only] The default is 2.

### From [SVT-AV1-PSYEX](https://github.com/BlueSwordM/svt-av1-psyex)

- `--low-q-taper` *0 and 1*

Prevents the encoder from choosing extremely low quantizers for blocks/keyframes, tapering off the quantizers chosen below q11; this can greatly increase efficiency at very low CRF. The default is 0 (off).

### Modified Defaults

SVT-AV1-Tritium includes SVT-AV1-HDR's Modified Defaults:

- Set default encoding preset to 4.
- Default 10-bit color depth when given a 10-bit input.
- Disable film grain denoising by default, as it often harms visual fidelity. (**[Merged to Mainline](https://gitlab.com/AOMediaCodec/SVT-AV1/-/commit/8b39b41df9e07bbcdbd19ea618762c5db3353c03)**)
- Enable quantization matrices by default.
- Set minimum chroma QM level to 8 by default to prevent the encoder from picking suboptimal chroma QMs.
- `--enable-variance-boost` enabled by default.
- `--keyint -2` (the default) uses a ~10s GOP size instead of ~5s.
- `--sharpness 1` by default to prioritize encoder sharpness.
- Sharp transform optimizations (`--sharp-tx 1`) are enabled by default to supercharge SVT-AV1-HDR ac-bias optimizations. It is recommended to disable it if you don't use `--ac-bias`, which is set to 1.0 by default.
- `--tf-strength 1` by default for much lower alt-ref temporal filtering to decrease blur for cleaner encoding.
- `--kf-tf-strength 1` controls are available to the user and are set to 1 by default to remove KF artifacts.

SVT-AV1-Tritium Defaults:

- `--scd 1` by default.
- `--auto-tiling 1` by default.
- `--adaptive-film-grain 0` by default.
- `--qm-min 4` by default (SVT-AV1-HDR uses 6).
- `--qm-max 15` by default (SVT-AV1-HDR uses 10).

### Other Changes

- `--color-help` (**[Merged to Mainline](https://gitlab.com/AOMediaCodec/SVT-AV1/-/merge_requests/2351)**)

Prints the information found in Appendix A.2 of the user guide in order to help users more easily understand the Color Description Options in SvtAv1EncApp.

## License

Up to v0.8.7, SVT-AV1 is licensed under the BSD-2-clause license and the
Alliance for Open Media Patent License 1.0. See [LICENSE](LICENSE-BSD2.md) and
[PATENTS](PATENTS.md) for details. Starting from v0.9, SVT-AV1 is licensed
under the BSD-3-clause clear license and the Alliance for Open Media Patent
License 1.0. See [LICENSE](LICENSE.md) and [PATENTS](PATENTS.md) for details.

SVT-AV1-Tritium binaries shipped with the motion-compensated denoiser
(`--mc-denoise`) additionally include GPL-licensed code, so their effective
license is GPL-3.0-or-later; see [LICENSE-GPLv3.txt](LICENSE-GPLv3.txt) for
details. Builds with `-DENABLE_GPL_MVUTENSILS=OFF` exclude the denoiser and
remain under the licenses above.
