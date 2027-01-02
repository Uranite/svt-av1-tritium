/*
* Copyright (c) 2016, Alliance for Open Media. All rights reserved
*
* This source code is subject to the terms of the BSD 2 Clause License and
* the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
* was not distributed with this source code in the LICENSE file, you can
* obtain it at www.aomedia.org/license/software. If the Alliance for Open
* Media Patent License 1.0 was not distributed with this source code in the
* PATENTS file, you can obtain it at www.aomedia.org/license/patent.
*/

#include <math.h>
#include <limits.h>
#include <string.h>
#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif
#include "daala_dist.h"
#include "common_dsp_rtcd.h"

#define OD_MINI(a, b) ((a) < (b) ? (a) : (b))
#define OD_DIST_LP_MID (5)
#define OD_DIST_LP_NORM (OD_DIST_LP_MID + 2)
#define OD_DIST_LP_INV (1.0 / (OD_DIST_LP_NORM * OD_DIST_LP_NORM * OD_DIST_LP_NORM * OD_DIST_LP_NORM))
#define OD_CAL_ACT_SQ (1.95 * 1.95)
#define OD_CAL_NOACT_SQ (1.62 * 1.62)

static inline uint32_t od_compute_var_4x4_u16(const uint16_t* x, uint32_t stride) {
    int sum = 0;
    int s2  = 0;
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) {
            int t = x[i * stride + j];
            sum += t;
            s2 += t * t;
        }
    }
    return (uint32_t)((s2 - (sum * sum >> 4)) >> 4);
}

static inline uint32_t od_compute_var_4x4_u8(const uint8_t* x, uint32_t stride) {
    int sum = 0;
    int s2  = 0;
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) {
            int t = x[i * stride + j];
            sum += t;
            s2 += t * t;
        }
    }
    return (uint32_t)((s2 - (sum * sum >> 4)) >> 4);
}

static inline uint32_t od_compute_var_4x4_u10(const uint16_t* x, uint32_t stride) {
    int sum = 0;
    int s2  = 0;
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) {
            int t = x[i * stride + j] >> 2;
            sum += t;
            s2 += t * t;
        }
    }
    return (uint32_t)((s2 - (sum * sum >> 4)) >> 4);
}

static inline uint64_t od_sum_sq_8x8(const int32_t* e_lp, uint32_t e_lp_stride) {
    uint64_t sum = 0;
    for (int i = 0; i < 8; i++) {
        for (int j = 0; j < 8; j++) {
            int64_t v = e_lp[i * e_lp_stride + j];
            sum += (uint64_t)(v * v);
        }
    }
    return sum;
}

void svt_aom_od_compute_diff_and_filter_h_c(const uint16_t* x, uint32_t x_stride, const uint16_t* y, uint32_t y_stride,
                                            int32_t* tmp, uint32_t tmp_stride, uint32_t width, uint32_t height) {
    if (width < 2) {
        return;
    }
    for (uint32_t i = 0; i < height; i++) {
        const uint16_t* row_x   = x + i * x_stride;
        const uint16_t* row_y   = y + i * y_stride;
        int32_t*        row_tmp = tmp + i * tmp_stride;
        int32_t         e_prev  = (int32_t)row_x[0] - (int32_t)row_y[0];
        int32_t         e_curr  = (int32_t)row_x[1] - (int32_t)row_y[1];
        row_tmp[0]              = OD_DIST_LP_MID * e_prev + 2 * e_curr;
        for (uint32_t j = 1; j < width - 1; j++) {
            int32_t e_next = (int32_t)row_x[j + 1] - (int32_t)row_y[j + 1];
            row_tmp[j]     = OD_DIST_LP_MID * e_curr + e_prev + e_next;
            e_prev         = e_curr;
            e_curr         = e_next;
        }
        row_tmp[width - 1] = OD_DIST_LP_MID * e_curr + 2 * e_prev;
    }
}

void svt_aom_od_compute_diff_and_filter_h_u8_c(const uint8_t* x, uint32_t x_stride, const uint8_t* y, uint32_t y_stride,
                                               int32_t* tmp, uint32_t tmp_stride, uint32_t width, uint32_t height) {
    if (width < 2) {
        return;
    }
    for (uint32_t i = 0; i < height; i++) {
        const uint8_t* row_x   = x + i * x_stride;
        const uint8_t* row_y   = y + i * y_stride;
        int32_t*       row_tmp = tmp + i * tmp_stride;
        int32_t        e_prev  = (int32_t)row_x[0] - (int32_t)row_y[0];
        int32_t        e_curr  = (int32_t)row_x[1] - (int32_t)row_y[1];
        row_tmp[0]             = OD_DIST_LP_MID * e_prev + 2 * e_curr;
        for (uint32_t j = 1; j < width - 1; j++) {
            int32_t e_next = (int32_t)row_x[j + 1] - (int32_t)row_y[j + 1];
            row_tmp[j]     = OD_DIST_LP_MID * e_curr + e_prev + e_next;
            e_prev         = e_curr;
            e_curr         = e_next;
        }
        row_tmp[width - 1] = OD_DIST_LP_MID * e_curr + 2 * e_prev;
    }
}

void svt_aom_od_compute_diff_and_filter_h_u10_c(const uint16_t* x, uint32_t x_stride, const uint16_t* y,
                                                uint32_t y_stride, int32_t* tmp, uint32_t tmp_stride, uint32_t width,
                                                uint32_t height) {
    if (width < 2) {
        return;
    }
    for (uint32_t i = 0; i < height; i++) {
        const uint16_t* row_x   = x + i * x_stride;
        const uint16_t* row_y   = y + i * y_stride;
        int32_t*        row_tmp = tmp + i * tmp_stride;
        int32_t         e_prev  = (int32_t)(row_x[0] >> 2) - (int32_t)(row_y[0] >> 2);
        int32_t         e_curr  = (int32_t)(row_x[1] >> 2) - (int32_t)(row_y[1] >> 2);
        row_tmp[0]              = OD_DIST_LP_MID * e_prev + 2 * e_curr;
        for (uint32_t j = 1; j < width - 1; j++) {
            int32_t e_next = (int32_t)(row_x[j + 1] >> 2) - (int32_t)(row_y[j + 1] >> 2);
            row_tmp[j]     = OD_DIST_LP_MID * e_curr + e_prev + e_next;
            e_prev         = e_curr;
            e_curr         = e_next;
        }
        row_tmp[width - 1] = OD_DIST_LP_MID * e_curr + 2 * e_prev;
    }
}

void svt_aom_od_filter_v_c(const int32_t* tmp, uint32_t tmp_stride, int32_t* e_lp, uint32_t e_lp_stride, uint32_t width,
                           uint32_t height) {
    for (uint32_t j = 0; j < width; j++) {
        e_lp[j]                              = OD_DIST_LP_MID * tmp[j] + 2 * tmp[tmp_stride + j];
        e_lp[(height - 1) * e_lp_stride + j] = OD_DIST_LP_MID * tmp[(height - 1) * tmp_stride + j] +
            2 * tmp[(height - 2) * tmp_stride + j];
    }
    for (uint32_t i = 1; i < height - 1; i++) {
        for (uint32_t j = 0; j < width; j++) {
            e_lp[i * e_lp_stride + j] = OD_DIST_LP_MID * tmp[i * tmp_stride + j] + tmp[(i - 1) * tmp_stride + j] +
                tmp[(i + 1) * tmp_stride + j];
        }
    }
}

void svt_aom_od_compute_var_8x8_c(const uint16_t* x, uint32_t x_stride, uint32_t* varx) {
    int idx = 0;
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            varx[idx++] = od_compute_var_4x4_u16(x + 2 * i * x_stride + 2 * j, x_stride);
        }
    }
}

void svt_aom_od_compute_var_8x8_u8_c(const uint8_t* x, uint32_t x_stride, uint32_t* varx) {
    int idx = 0;
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            varx[idx++] = od_compute_var_4x4_u8(x + 2 * i * x_stride + 2 * j, x_stride);
        }
    }
}

void svt_aom_od_compute_var_8x8_u10_c(const uint16_t* x, uint32_t x_stride, uint32_t* varx) {
    int idx = 0;
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            varx[idx++] = od_compute_var_4x4_u10(x + 2 * i * x_stride + 2 * j, x_stride);
        }
    }
}

void svt_aom_od_compute_var_y_and_dist_8x8_c(const uint16_t* y, uint32_t y_stride, const int32_t* e_lp,
                                             uint32_t e_lp_stride, uint32_t* vary, uint64_t* sum_e_lp_sq) {
    int idx = 0;
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            vary[idx++] = od_compute_var_4x4_u16(y + 2 * i * y_stride + 2 * j, y_stride);
        }
    }
    *sum_e_lp_sq = od_sum_sq_8x8(e_lp, e_lp_stride);
}

void svt_aom_od_compute_var_y_and_dist_8x8_u8_c(const uint8_t* y, uint32_t y_stride, const int32_t* e_lp,
                                                uint32_t e_lp_stride, uint32_t* vary, uint64_t* sum_e_lp_sq) {
    int idx = 0;
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            vary[idx++] = od_compute_var_4x4_u8(y + 2 * i * y_stride + 2 * j, y_stride);
        }
    }
    *sum_e_lp_sq = od_sum_sq_8x8(e_lp, e_lp_stride);
}

void svt_aom_od_compute_var_y_and_dist_8x8_u10_c(const uint16_t* y, uint32_t y_stride, const int32_t* e_lp,
                                                 uint32_t e_lp_stride, uint32_t* vary, uint64_t* sum_e_lp_sq) {
    int idx = 0;
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            vary[idx++] = od_compute_var_4x4_u10(y + 2 * i * y_stride + 2 * j, y_stride);
        }
    }
    *sum_e_lp_sq = od_sum_sq_8x8(e_lp, e_lp_stride);
}

void svt_aom_od_compute_var_and_dist_8x8_c(const uint16_t* x, uint32_t x_stride, const uint16_t* y, uint32_t y_stride,
                                           const int32_t* e_lp, uint32_t e_lp_stride, uint32_t* varx, uint32_t* vary,
                                           uint64_t* sum_e_lp_sq) {
    int idx = 0;
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            varx[idx] = od_compute_var_4x4_u16(x + 2 * i * x_stride + 2 * j, x_stride);
            vary[idx] = od_compute_var_4x4_u16(y + 2 * i * y_stride + 2 * j, y_stride);
            idx++;
        }
    }
    *sum_e_lp_sq = od_sum_sq_8x8(e_lp, e_lp_stride);
}

static const double k_pow_neg_1_6_exp[29] = {
    1.5874010519681994, 1.4142135623730951, 1.2599210498948732, 1.122462048309373,
    1, 0.89089871814033927, 0.79370052598409979, 0.70710678118654757,
    0.6299605249474366, 0.56123102415468651, 0.5, 0.44544935907016969,
    0.3968502629920499, 0.35355339059327379, 0.3149802624737183, 0.28061551207734325,
    0.25, 0.22272467953508485, 0.19842513149602498, 0.17677669529663689,
    0.15749013123685915, 0.14030775603867165, 0.125, 0.11136233976754242,
    0.099212565748012488, 0.088388347648318447, 0.078745065618429574, 0.070153878019335827,
    0.0625,
};
static const double k_pow_neg_1_6_man[129] = {
    1, 0.99870381736431069, 0.99741930464517525, 0.99614626821031782,
    0.99488451908746955, 0.99363387281791626, 0.99239414931571135, 0.9911651727322931,
    0.98994677132626141, 0.98873877733808024, 0.9875410268694863, 0.98635335976739313,
    0.9851756195120922, 0.98400765310956417, 0.98284931098771877, 0.98170044689639491,
    0.98056091781096, 0.979430583839353, 0.97830930813242756, 0.97719695679745477,
    0.97609339881465418, 0.97499850595662796, 0.97391215271057696, 0.97283421620318589,
    0.97176457612806966, 0.97070311467567538, 0.96964971646554332, 0.96860426848083159,
    0.96756666000501512, 0.96653678256067399, 0.96551452985028785, 0.96449979769896022,
    0.96349248399899612, 0.96249248865626402, 0.96149971353827224, 0.96051406242389537,
    0.95953544095468901, 0.95856375658773263, 0.95759891854994383, 0.95664083779380982,
    0.95568942695448322, 0.95474460030819364, 0.95380627373192572, 0.95287436466431852,
    0.95194879206774219, 0.9510294763915107, 0.9501163395361889, 0.9492093048189556,
    0.94830829693998686, 0.94741324194982235, 0.94652406721768056, 0.94564070140069223,
    0.9447630744140173, 0.94389111740181808, 0.94302476270905744, 0.94216394385409619,
    0.94130859550206014, 0.94045865343895396, 0.93961405454649538, 0.93877473677764556,
    0.93794063913281478, 0.93711170163671842, 0.93628786531586539, 0.9354690721766552,
    0.93465526518406716, 0.93384638824092026, 0.9330423861676872, 0.93224320468284416,
    0.93144879038373984, 0.93065909072796715, 0.92987405401522194, 0.92909362936963413,
    0.92831776672255584, 0.92754641679579286, 0.92677953108526667, 0.92601706184509158,
    0.92525896207205793, 0.92450518549050542, 0.92375568653757778, 0.92301042034884573,
    0.92226934274428762, 0.92153241021461796, 0.92079957990795214, 0.92007080961679921,
    0.9193460577653717, 0.91862528339720395, 0.91790844616306999, 0.91719550630919278,
    0.91648642466573504, 0.91578116263556597, 0.91507968218329327, 0.91438194582455534,
    0.91368791661556559, 0.91299755814290073, 0.91231083451352801, 0.91162771034506374,
    0.91094815075625657, 0.91027212135768998, 0.90959958824269815, 0.9089305179784879,
    0.90826487759746355, 0.90760263458874635, 0.90694375688988615, 0.90628821287875794,
    0.90563597136563956, 0.90498700158546497, 0.90434127319024959, 0.90369875624168172,
    0.90305942120387694, 0.90242323893629073, 0.90179018068678451, 0.90116021808484315,
    0.90053332313493728, 0.89990946821002948, 0.89928862604521831, 0.89867076973151849,
    0.89805587270977216, 0.89744390876468971, 0.89683485201901569, 0.89622867692781605,
    0.89562535827288614, 0.89502487115727369, 0.89442719099991586, 0.89383229353038651,
    0.89324015478375163, 0.8926507510955296, 0.89206405909675468, 0.89148005570914002,
    0.89089871814033927,
};
static const double k_pow_neg_1_3_exp[29] = {
    2.5198420997897464, 2, 1.5874010519681994, 1.2599210498948732,
    1, 0.79370052598409979, 0.6299605249474366, 0.5,
    0.3968502629920499, 0.3149802624737183, 0.25, 0.19842513149602498,
    0.15749013123685915, 0.125, 0.099212565748012488, 0.078745065618429574,
    0.0625, 0.049606282874006244, 0.039372532809214801, 0.03125,
    0.024803141437003122, 0.019686266404607401, 0.015625, 0.012401570718501561,
    0.0098431332023037003, 0.0078125, 0.0062007853592507805, 0.0049215666011518501,
    0.00390625,
};
static const double k_pow_neg_1_3_man[129] = {
    1, 0.9974093148180464, 0.99484526927886496, 0.99230738766934257,
    0.98979520631990547, 0.9873082732111309, 0.98484614759605427, 0.98240839963743642,
    0.97999461005928923, 0.97760436981200183, 0.97523727975043961, 0.97289295032442435,
    0.97057100128103468, 0.96827106137819241, 0.96599276810903345, 0.96373576743658151,
    0.96149971353827224, 0.9592842685598959, 0.95708910237854916, 0.95491389237420665,
    0.95275832320954357, 0.95062208661765679, 0.9485048811973501, 0.94640641221566701,
    0.94432639141736685, 0.94226453684105738, 0.94022057264170866, 0.93819422891928683,
    0.93618524155326055, 0.93419335204273957, 0.93221830735202249, 0.93025985976133518,
    0.92831776672255584, 0.92639179071972855, 0.92448169913417966, 0.92258726411405478,
    0.92070826244810955, 0.91884447544358605, 0.91699568880802207, 0.91516169253484225,
    0.9133422807925885, 0.91153725181765244, 0.9097464078103813, 0.90796955483442854,
    0.90620650271923342, 0.90445706496551104, 0.90272105865364649, 0.90099830435488493,
    0.89928862604521831, 0.89759185102187256, 0.89590780982230034, 0.89423633614559317,
    0.89257726677622606, 0.89093044151005263, 0.88929570308247419, 0.88767289709870445,
    0.88606187196606101, 0.8844624788282105, 0.88287457150130433, 0.88129800641193778,
    0.879732642536873, 0.87817834134446604, 0.87663496673774011, 0.87510238499905213,
    0.87358046473629891, 0.87206907683061152, 0.87056809438549143, 0.8690773926773393,
    0.86759684910733215, 0.86612634315460657, 0.86466575633070386, 0.86321497213523901,
    0.86177387601275346, 0.86034235531071468, 0.85892029923862667, 0.85750759882821614,
    0.85610414689466185, 0.85470983799883382, 0.85332456841051174, 0.85194823607255288,
    0.85058074056598032, 0.84922198307596286, 0.84787186635866119, 0.8465302947089125,
    0.84519717392873017, 0.84387241129659318, 0.84255591553750153, 0.84124759679377648,
    0.83994736659658209, 0.83865513783814893, 0.83737082474467694, 0.83609434284990003,
    0.8348256089692927, 0.83356454117489942, 0.83231105877076994, 0.83106508226898346,
    0.82982653336624346, 0.82859533492102899, 0.82737141093128597, 0.82615468651264234,
    0.82494508787713539, 0.82374254231243338, 0.82254697816154088, 0.82135832480297288,
    0.82017651263138547, 0.81900147303865034, 0.81783313839536154, 0.81667144203276243,
    0.8155163182250813, 0.81436770217226573, 0.81322552998310349, 0.81208973865872203,
    0.81096026607645333, 0.80983705097405811, 0.80872003293429662, 0.80760915236983988,
    0.80650435050851044, 0.80540556937884478, 0.80431275179596973, 0.80322584134778374,
    0.80214478238143572, 0.80106951999009446, 0.80000000000000004, 0.79893616895779107,
    0.79787797411810057, 0.79682536343141319, 0.79577828553217811, 0.79473668972717137,
    0.79370052598409979,
};

static inline double daala_fast_pow_lut(double x, const double exp_tbl[29], const double man_tbl[129],
                                        double fallback_exp) {
    uint64_t bits;
    memcpy(&bits, &x, sizeof(bits));
    const int e = (int)((bits >> 52) & 0x7FFu) - 1023;
    if (e >= -4 && e <= 24) {
        const uint64_t mant = bits & ((1ULL << 52) - 1ULL);
        const uint32_t idx  = (uint32_t)(mant >> (52 - 7));
        const double   frac = (double)(mant & ((1ULL << (52 - 7)) - 1ULL)) * (1.0 / (double)(1ULL << (52 - 7)));
        const double   m0   = man_tbl[idx];
        return exp_tbl[e + 4] * (m0 + frac * (man_tbl[idx + 1] - m0));
    }
    return pow(x, fallback_exp);
}

double svt_aom_daala_fast_pow_neg_1_6(double x) {
    return daala_fast_pow_lut(x, k_pow_neg_1_6_exp, k_pow_neg_1_6_man, -1.0 / 6.0);
}

double svt_aom_daala_fast_pow_neg_1_3(double x) {
    return daala_fast_pow_lut(x, k_pow_neg_1_3_exp, k_pow_neg_1_3_man, -1.0 / 3.0);
}

static inline void daala_sqrt9(const double in[9], double out[9]) {
#if defined(__AVX2__)
    _mm256_storeu_pd(&out[0], _mm256_sqrt_pd(_mm256_loadu_pd(&in[0])));
    _mm256_storeu_pd(&out[4], _mm256_sqrt_pd(_mm256_loadu_pd(&in[4])));
    out[8] = sqrt(in[8]);
#elif defined(__SSE2__)
    _mm_storeu_pd(&out[0], _mm_sqrt_pd(_mm_loadu_pd(&in[0])));
    _mm_storeu_pd(&out[2], _mm_sqrt_pd(_mm_loadu_pd(&in[2])));
    _mm_storeu_pd(&out[4], _mm_sqrt_pd(_mm_loadu_pd(&in[4])));
    _mm_storeu_pd(&out[6], _mm_sqrt_pd(_mm_loadu_pd(&in[6])));
    out[8] = sqrt(in[8]);
#elif defined(__aarch64__)
    vst1q_f64(&out[0], vsqrtq_f64(vld1q_f64(&in[0])));
    vst1q_f64(&out[2], vsqrtq_f64(vld1q_f64(&in[2])));
    vst1q_f64(&out[4], vsqrtq_f64(vld1q_f64(&in[4])));
    vst1q_f64(&out[6], vsqrtq_f64(vld1q_f64(&in[6])));
    out[8] = sqrt(in[8]);
#else
    for (int k = 0; k < 9; k++) {
        out[k] = sqrt(in[k]);
    }
#endif
}

static inline double daala_vardist_from_vars(const uint32_t vx[9], const uint32_t vy[9]) {
    double prod[9];
    double roots[9];
    double sum = 0.0;
    for (int k = 0; k < 9; k++) {
        prod[k] = (double)vx[k] * (double)vy[k];
        sum += (double)vx[k] + (double)vy[k];
    }
    daala_sqrt9(prod, roots);
    double rsum = 0.0;
    for (int k = 0; k < 9; k++) {
        rsum += roots[k];
    }
    return sum - 2.0 * rsum;
}

static inline double daala_vardist_from_cached(const DaalaSourceTile* tile, const uint32_t vy[9]) {
    double vd[9];
    double sq_y[9];
    for (int k = 0; k < 9; k++) {
        vd[k] = (double)vy[k];
    }
    daala_sqrt9(vd, sq_y);
    double vardist = 0.0;
    for (int k = 0; k < 9; k++) {
        double d = tile->sqrt_vx[k] - sq_y[k];
        vardist += d * d;
    }
    return vardist;
}

static inline void daala_populate_src_tile(DaalaSourceTile* tile, const uint32_t vx[9]) {
    double mean_var = 0.0;
    double dvx[9];
    for (int k = 0; k < 9; k++) {
        tile->vx[k] = vx[k];
        dvx[k]      = (double)vx[k];
        mean_var += 1.0 / (1.0 + dvx[k]);
    }
    daala_sqrt9(dvx, tile->sqrt_vx);
    const double var_stat = 9.0 / mean_var;
    tile->act_sq          = OD_CAL_ACT_SQ * svt_aom_daala_fast_pow_neg_1_6(0.25 + var_stat);
}

static double daala_activity_qscale(int qindex) {
    return 2.2 + (1.7 - 2.2) * (qindex - 99) / (210 - 99) +
        (qindex < 99 ? 2.5 * (qindex - 99) / 99 * (qindex - 99) / 99 : 0);
}

static double daala_tile_score_uncached(const uint32_t varx_arr[9], const uint32_t vary_arr[9], uint64_t sum_e_lp_sq,
                                        int activity_masking, int soft_md) {
    uint32_t min_var  = UINT_MAX;
    double   mean_var = 0.0;
    for (int k = 0; k < 9; k++) {
        uint32_t vx = varx_arr[k];
        min_var     = OD_MINI(min_var, vx);
        mean_var += 1.0 / (1.0 + (double)vx);
    }
    const double vardist = daala_vardist_from_vars(varx_arr, vary_arr);
    double       act_sq;
    if (activity_masking) {
        const double var_stat = 9.0 / mean_var;
        act_sq = OD_CAL_ACT_SQ * (soft_md ? svt_aom_daala_fast_pow_neg_1_6(0.25 + var_stat)
                                          : svt_aom_daala_fast_pow_neg_1_3(0.25 + var_stat));
    } else {
        act_sq = OD_CAL_NOACT_SQ * svt_aom_daala_fast_pow_neg_1_3(0.25 + (double)min_var);
    }
    return act_sq * ((double)sum_e_lp_sq * OD_DIST_LP_INV + vardist);
}

double svt_aom_od_compute_dist(uint16_t* x, uint16_t* y, int bsize_w, int bsize_h, int qindex, int activity_masking) {
    assert(bsize_w >= 8 && bsize_h >= 8 && (bsize_w % 8) == 0 && (bsize_h % 8) == 0);

    DECLARE_ALIGNED(16, od_coeff, tmp[MAX_TX_SQUARE]);
    DECLARE_ALIGNED(16, od_coeff, e_lp[MAX_TX_SQUARE]);

    svt_aom_od_compute_diff_and_filter_h(x, bsize_w, y, bsize_w, tmp, bsize_w, bsize_w, bsize_h);
    svt_aom_od_filter_v(tmp, bsize_w, e_lp, bsize_w, bsize_w, bsize_h);

    double sum = 0.0;
    for (int i = 0; i < bsize_h; i += 8) {
        for (int j = 0; j < bsize_w; j += 8) {
            uint32_t varx_arr[9];
            uint32_t vary_arr[9];
            uint64_t sum_e_lp_sq;
            svt_aom_od_compute_var_and_dist_8x8(&x[i * bsize_w + j],
                                                bsize_w,
                                                &y[i * bsize_w + j],
                                                bsize_w,
                                                &e_lp[i * bsize_w + j],
                                                bsize_w,
                                                varx_arr,
                                                vary_arr,
                                                &sum_e_lp_sq);
            sum += daala_tile_score_uncached(varx_arr, vary_arr, sum_e_lp_sq, activity_masking, 0);
        }
    }

    if (activity_masking) {
        sum *= daala_activity_qscale(qindex);
    } else {
        sum *= qindex >= 128 ? 1.4 + (0.9 - 1.4) * (qindex - 128) / (209 - 128)
            : qindex <= 43   ? 1.5 + (2.0 - 1.5) * (qindex - 43) / (16 - 43)
                             : 1.5 + (1.4 - 1.5) * (qindex - 43) / (128 - 43);
    }
    return sum;
}

double svt_aom_od_compute_dist_md_cached(uint16_t* x, uint16_t* y, int bsize_w, int bsize_h,
                                         DaalaSourceCache* src_cache) {
    assert(bsize_w >= 8 && bsize_h >= 8 && (bsize_w % 8) == 0 && (bsize_h % 8) == 0);

    DECLARE_ALIGNED(16, od_coeff, tmp[MAX_TX_SQUARE]);
    DECLARE_ALIGNED(16, od_coeff, e_lp[MAX_TX_SQUARE]);

    svt_aom_od_compute_diff_and_filter_h(x, bsize_w, y, bsize_w, tmp, bsize_w, bsize_w, bsize_h);
    svt_aom_od_filter_v(tmp, bsize_w, e_lp, bsize_w, bsize_w, bsize_h);

    double     sum       = 0.0;
    const bool use_cache = src_cache != NULL && src_cache->valid && src_cache->width == (uint32_t)bsize_w &&
        src_cache->height == (uint32_t)bsize_h;
    const bool populate  = src_cache != NULL && !use_cache;
    int        tidx      = 0;

    for (int i = 0; i < bsize_h; i += 8) {
        for (int j = 0; j < bsize_w; j += 8, tidx++) {
            uint32_t vary_arr[9];
            uint64_t sum_e_lp_sq;
            if (use_cache) {
                const DaalaSourceTile* tile = &src_cache->tiles[tidx];
                svt_aom_od_compute_var_y_and_dist_8x8(
                    &y[i * bsize_w + j], bsize_w, &e_lp[i * bsize_w + j], bsize_w, vary_arr, &sum_e_lp_sq);
                sum += tile->act_sq * ((double)sum_e_lp_sq * OD_DIST_LP_INV + daala_vardist_from_cached(tile, vary_arr));
            } else {
                uint32_t varx_arr[9];
                svt_aom_od_compute_var_and_dist_8x8(&x[i * bsize_w + j],
                                                    bsize_w,
                                                    &y[i * bsize_w + j],
                                                    bsize_w,
                                                    &e_lp[i * bsize_w + j],
                                                    bsize_w,
                                                    varx_arr,
                                                    vary_arr,
                                                    &sum_e_lp_sq);
                if (populate) {
                    DaalaSourceTile* tile = &src_cache->tiles[tidx];
                    daala_populate_src_tile(tile, varx_arr);
                    sum += tile->act_sq * ((double)sum_e_lp_sq * OD_DIST_LP_INV + daala_vardist_from_cached(tile, vary_arr));
                } else {
                    sum += daala_tile_score_uncached(varx_arr, vary_arr, sum_e_lp_sq, 1, 1);
                }
            }
        }
    }
    if (populate) {
        src_cache->width  = (uint32_t)bsize_w;
        src_cache->height = (uint32_t)bsize_h;
        src_cache->valid  = 1;
    }
    return sum;
}

double svt_aom_od_compute_dist_md(uint16_t* x, uint16_t* y, int bsize_w, int bsize_h) {
    return svt_aom_od_compute_dist_md_cached(x, y, bsize_w, bsize_h, NULL);
}

double svt_aom_od_compute_dist_md_u8_strided(const uint8_t* x, uint32_t x_stride, const uint8_t* y, uint32_t y_stride,
                                             int bsize_w, int bsize_h, DaalaSourceCache* src_cache) {
    assert(bsize_w >= 8 && bsize_h >= 8 && (bsize_w % 8) == 0 && (bsize_h % 8) == 0);

    DECLARE_ALIGNED(16, od_coeff, tmp[MAX_TX_SQUARE]);
    DECLARE_ALIGNED(16, od_coeff, e_lp[MAX_TX_SQUARE]);

    svt_aom_od_compute_diff_and_filter_h_u8(x, x_stride, y, y_stride, tmp, bsize_w, bsize_w, bsize_h);
    svt_aom_od_filter_v(tmp, bsize_w, e_lp, bsize_w, bsize_w, bsize_h);

    double     sum       = 0.0;
    const bool use_cache = src_cache != NULL && src_cache->valid && src_cache->width == (uint32_t)bsize_w &&
        src_cache->height == (uint32_t)bsize_h;
    const bool populate  = src_cache != NULL && !use_cache;
    int        tidx      = 0;

    for (int i = 0; i < bsize_h; i += 8) {
        for (int j = 0; j < bsize_w; j += 8, tidx++) {
            uint32_t vary_arr[9];
            uint64_t sum_e_lp_sq;
            svt_aom_od_compute_var_y_and_dist_8x8_u8(
                &y[i * y_stride + j], y_stride, &e_lp[i * bsize_w + j], bsize_w, vary_arr, &sum_e_lp_sq);
            if (use_cache) {
                const DaalaSourceTile* tile = &src_cache->tiles[tidx];
                sum += tile->act_sq * ((double)sum_e_lp_sq * OD_DIST_LP_INV + daala_vardist_from_cached(tile, vary_arr));
            } else {
                uint32_t varx_arr[9];
                svt_aom_od_compute_var_8x8_u8(&x[i * x_stride + j], x_stride, varx_arr);
                if (populate) {
                    DaalaSourceTile* tile = &src_cache->tiles[tidx];
                    daala_populate_src_tile(tile, varx_arr);
                    sum += tile->act_sq * ((double)sum_e_lp_sq * OD_DIST_LP_INV + daala_vardist_from_cached(tile, vary_arr));
                } else {
                    sum += daala_tile_score_uncached(varx_arr, vary_arr, sum_e_lp_sq, 1, 1);
                }
            }
        }
    }
    if (populate) {
        src_cache->width  = (uint32_t)bsize_w;
        src_cache->height = (uint32_t)bsize_h;
        src_cache->valid  = 1;
    }
    return sum;
}

double svt_aom_od_compute_dist_md_u10_strided(const uint16_t* x, uint32_t x_stride, const uint16_t* y,
                                              uint32_t y_stride, int bsize_w, int bsize_h,
                                              DaalaSourceCache* src_cache) {
    assert(bsize_w >= 8 && bsize_h >= 8 && (bsize_w % 8) == 0 && (bsize_h % 8) == 0);

    DECLARE_ALIGNED(16, od_coeff, tmp[MAX_TX_SQUARE]);
    DECLARE_ALIGNED(16, od_coeff, e_lp[MAX_TX_SQUARE]);

    svt_aom_od_compute_diff_and_filter_h_u10(x, x_stride, y, y_stride, tmp, bsize_w, bsize_w, bsize_h);
    svt_aom_od_filter_v(tmp, bsize_w, e_lp, bsize_w, bsize_w, bsize_h);

    double     sum       = 0.0;
    const bool use_cache = src_cache != NULL && src_cache->valid && src_cache->width == (uint32_t)bsize_w &&
        src_cache->height == (uint32_t)bsize_h;
    const bool populate  = src_cache != NULL && !use_cache;
    int        tidx      = 0;

    for (int i = 0; i < bsize_h; i += 8) {
        for (int j = 0; j < bsize_w; j += 8, tidx++) {
            uint32_t vary_arr[9];
            uint64_t sum_e_lp_sq;
            svt_aom_od_compute_var_y_and_dist_8x8_u10(
                &y[i * y_stride + j], y_stride, &e_lp[i * bsize_w + j], bsize_w, vary_arr, &sum_e_lp_sq);
            if (use_cache) {
                const DaalaSourceTile* tile = &src_cache->tiles[tidx];
                sum += tile->act_sq * ((double)sum_e_lp_sq * OD_DIST_LP_INV + daala_vardist_from_cached(tile, vary_arr));
            } else {
                uint32_t varx_arr[9];
                svt_aom_od_compute_var_8x8_u10(&x[i * x_stride + j], x_stride, varx_arr);
                if (populate) {
                    DaalaSourceTile* tile = &src_cache->tiles[tidx];
                    daala_populate_src_tile(tile, varx_arr);
                    sum += tile->act_sq * ((double)sum_e_lp_sq * OD_DIST_LP_INV + daala_vardist_from_cached(tile, vary_arr));
                } else {
                    sum += daala_tile_score_uncached(varx_arr, vary_arr, sum_e_lp_sq, 1, 1);
                }
            }
        }
    }
    if (populate) {
        src_cache->width  = (uint32_t)bsize_w;
        src_cache->height = (uint32_t)bsize_h;
        src_cache->valid  = 1;
    }
    return sum;
}
