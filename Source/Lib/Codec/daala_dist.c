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
#define OD_MD_GAIN (0.6915f) // calibrated to match y_sse median across 4-clip CRF 30 probe
#define OD_CAL_MD_SQ ((double)OD_MD_GAIN * OD_CAL_ACT_SQ)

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

double svt_aom_daala_fast_pow_neg_1_3(double x) {
    uint64_t bits;
    memcpy(&bits, &x, sizeof(bits));
    const int e = (int)((bits >> 52) & 0x7FFu) - 1023;
    if (e >= -4 && e <= 24) {
        const uint64_t mant = bits & ((1ULL << 52) - 1ULL);
        const uint32_t idx  = (uint32_t)(mant >> (52 - 7));
        const double   frac = (double)(mant & ((1ULL << (52 - 7)) - 1ULL)) * (1.0 / (double)(1ULL << (52 - 7)));
        const double   m0   = k_pow_neg_1_3_man[idx];
        return k_pow_neg_1_3_exp[e + 4] * (m0 + frac * (k_pow_neg_1_3_man[idx + 1] - m0));
    }
    return pow(x, -1.0 / 3.0);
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
    double dvx[9];
    for (int k = 0; k < 9; k++) {
        tile->vx[k] = vx[k];
        dvx[k]      = (double)vx[k];
    }
    daala_sqrt9(dvx, tile->sqrt_vx);
}

static double daala_activity_qscale(int qindex) {
    return 2.2 + (1.7 - 2.2) * (qindex - 99) / (210 - 99) +
        (qindex < 99 ? 2.5 * (qindex - 99) / 99 * (qindex - 99) / 99 : 0);
}

static double daala_tile_score_uncached(const uint32_t varx_arr[9], const uint32_t vary_arr[9], uint64_t sum_e_lp_sq,
                                        int activity_masking) {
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
        act_sq                = OD_CAL_ACT_SQ * svt_aom_daala_fast_pow_neg_1_3(0.25 + var_stat);
    } else {
        act_sq = OD_CAL_NOACT_SQ * svt_aom_daala_fast_pow_neg_1_3(0.25 + (double)min_var);
    }
    return act_sq * ((double)sum_e_lp_sq * OD_DIST_LP_INV + vardist);
}

static inline double daala_tile_score_md_uncached(const uint32_t varx_arr[9], const uint32_t vary_arr[9],
                                                  uint64_t sum_e_lp_sq) {
    return OD_CAL_MD_SQ * ((double)sum_e_lp_sq * OD_DIST_LP_INV + daala_vardist_from_vars(varx_arr, vary_arr));
}

static double daala_dist_qscale(int qindex, int activity_masking) {
    if (activity_masking) {
        return daala_activity_qscale(qindex);
    }
    return qindex >= 128 ? 1.4 + (0.9 - 1.4) * (qindex - 128) / (209 - 128)
        : qindex <= 43   ? 1.5 + (2.0 - 1.5) * (qindex - 43) / (16 - 43)
                         : 1.5 + (1.4 - 1.5) * (qindex - 43) / (128 - 43);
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
            sum += daala_tile_score_uncached(varx_arr, vary_arr, sum_e_lp_sq, activity_masking);
        }
    }

    return sum * daala_dist_qscale(qindex, activity_masking);
}

double svt_aom_od_compute_dist_u8_strided(const uint8_t* x, uint32_t x_stride, const uint8_t* y, uint32_t y_stride,
                                          int bsize_w, int bsize_h, int qindex, int activity_masking) {
    assert(bsize_w >= 8 && bsize_h >= 8 && (bsize_w % 8) == 0 && (bsize_h % 8) == 0);

    DECLARE_ALIGNED(16, od_coeff, tmp[MAX_TX_SQUARE]);
    DECLARE_ALIGNED(16, od_coeff, e_lp[MAX_TX_SQUARE]);

    svt_aom_od_compute_diff_and_filter_h_u8(x, x_stride, y, y_stride, tmp, bsize_w, bsize_w, bsize_h);
    svt_aom_od_filter_v(tmp, bsize_w, e_lp, bsize_w, bsize_w, bsize_h);

    double sum = 0.0;
    for (int i = 0; i < bsize_h; i += 8) {
        for (int j = 0; j < bsize_w; j += 8) {
            uint32_t varx_arr[9];
            uint32_t vary_arr[9];
            uint64_t sum_e_lp_sq;
            svt_aom_od_compute_var_8x8_u8(&x[i * x_stride + j], x_stride, varx_arr);
            svt_aom_od_compute_var_y_and_dist_8x8_u8(
                &y[i * y_stride + j], y_stride, &e_lp[i * bsize_w + j], bsize_w, vary_arr, &sum_e_lp_sq);
            sum += daala_tile_score_uncached(varx_arr, vary_arr, sum_e_lp_sq, activity_masking);
        }
    }

    return sum * daala_dist_qscale(qindex, activity_masking);
}

double svt_aom_od_compute_dist_u10_strided(const uint16_t* x, uint32_t x_stride, const uint16_t* y, uint32_t y_stride,
                                           int bsize_w, int bsize_h, int qindex, int activity_masking) {
    assert(bsize_w >= 8 && bsize_h >= 8 && (bsize_w % 8) == 0 && (bsize_h % 8) == 0);

    DECLARE_ALIGNED(16, od_coeff, tmp[MAX_TX_SQUARE]);
    DECLARE_ALIGNED(16, od_coeff, e_lp[MAX_TX_SQUARE]);

    svt_aom_od_compute_diff_and_filter_h_u10(x, x_stride, y, y_stride, tmp, bsize_w, bsize_w, bsize_h);
    svt_aom_od_filter_v(tmp, bsize_w, e_lp, bsize_w, bsize_w, bsize_h);

    double sum = 0.0;
    for (int i = 0; i < bsize_h; i += 8) {
        for (int j = 0; j < bsize_w; j += 8) {
            uint32_t varx_arr[9];
            uint32_t vary_arr[9];
            uint64_t sum_e_lp_sq;
            svt_aom_od_compute_var_8x8_u10(&x[i * x_stride + j], x_stride, varx_arr);
            svt_aom_od_compute_var_y_and_dist_8x8_u10(
                &y[i * y_stride + j], y_stride, &e_lp[i * bsize_w + j], bsize_w, vary_arr, &sum_e_lp_sq);
            sum += daala_tile_score_uncached(varx_arr, vary_arr, sum_e_lp_sq, activity_masking);
        }
    }

    return sum * daala_dist_qscale(qindex, activity_masking);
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
                sum += OD_CAL_MD_SQ * ((double)sum_e_lp_sq * OD_DIST_LP_INV + daala_vardist_from_cached(tile, vary_arr));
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
                    sum += OD_CAL_MD_SQ *
                        ((double)sum_e_lp_sq * OD_DIST_LP_INV + daala_vardist_from_cached(tile, vary_arr));
                } else {
                    sum += daala_tile_score_md_uncached(varx_arr, vary_arr, sum_e_lp_sq);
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
                sum += OD_CAL_MD_SQ * ((double)sum_e_lp_sq * OD_DIST_LP_INV + daala_vardist_from_cached(tile, vary_arr));
            } else {
                uint32_t varx_arr[9];
                svt_aom_od_compute_var_8x8_u8(&x[i * x_stride + j], x_stride, varx_arr);
                if (populate) {
                    DaalaSourceTile* tile = &src_cache->tiles[tidx];
                    daala_populate_src_tile(tile, varx_arr);
                    sum += OD_CAL_MD_SQ *
                        ((double)sum_e_lp_sq * OD_DIST_LP_INV + daala_vardist_from_cached(tile, vary_arr));
                } else {
                    sum += daala_tile_score_md_uncached(varx_arr, vary_arr, sum_e_lp_sq);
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
                sum += OD_CAL_MD_SQ * ((double)sum_e_lp_sq * OD_DIST_LP_INV + daala_vardist_from_cached(tile, vary_arr));
            } else {
                uint32_t varx_arr[9];
                svt_aom_od_compute_var_8x8_u10(&x[i * x_stride + j], x_stride, varx_arr);
                if (populate) {
                    DaalaSourceTile* tile = &src_cache->tiles[tidx];
                    daala_populate_src_tile(tile, varx_arr);
                    sum += OD_CAL_MD_SQ *
                        ((double)sum_e_lp_sq * OD_DIST_LP_INV + daala_vardist_from_cached(tile, vary_arr));
                } else {
                    sum += daala_tile_score_md_uncached(varx_arr, vary_arr, sum_e_lp_sq);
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
