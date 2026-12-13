/*
 * Copyright (c) 2022-2025, AmusementClub (vs-dfttest2)
 * Copyright (c) 2026, Simulp
 * Copyright (c) 2026, Uranite
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 */
#ifndef MC_DENOISE_DFTTEST_CTX_H_
#define MC_DENOISE_DFTTEST_CTX_H_

#include <stdbool.h>
#include <stdint.h>

#include "mc_denoise.h"

#define MCD_DFT_N 16
#define MCD_DFT_STEP 4
#define MCD_DFT_PAD 16
#define MCD_DFT_N2 (MCD_DFT_N * MCD_DFT_N)

typedef struct McdDftScratch {
    int32_t*              xmap;
    uint32_t              xmap_cap;
    int32_t*              ymap;
    uint32_t              ymap_cap;
    float*                pad;
    size_t                pad_cap;
    float*                acc;
    size_t                acc_cap;
    float*                fft;
    size_t                fft_cap;
    struct McdDftScratch* next;
} McdDftScratch;

struct McdDftScratchPool;

// vs-dfttest2 filter_type: 0 wiener, 1 hard-thresh, 2 const-mult, 3 psd-switch, 4 smooth-psd, 5 gen-wiener (f0beta in pmin_s), 6 sqrt-wiener
struct McdDftCtx {
    // sbsize==16 inline tables, read directly by AVX2/AVX-512
    float    twr[8], twi[8]; // fwd twiddles e^{-2*pi*i*k/16}
    uint8_t  brev[MCD_DFT_N];
    float    win[MCD_DFT_N2]; // analysis = synthesis window
    float    wscale; // sum of win^2 over block
    float    wfre[MCD_DFT_N2]; // DFT(win): zmean profile, real part
    float    wfim[MCD_DFT_N2]; // DFT(win): imaginary part
    float    sigma2[MCD_DFT_N2]; // per-coefficient sigma, scaled
    uint32_t sigma_pct; // legacy indicator, nonzero = active

    McdDftCfg                 cfg;
    int32_t                   sbsize;
    int32_t                   step;
    int32_t                   filter_type;
    bool                      zmean;
    bool                      bypass;
    float                     sigma2_s; // wscale-scaled sigma2
    float                     pmin_s; // wscale-scaled pmin; raw f0beta for ft=5
    float                     pmax_s; // wscale-scaled pmax
    float*                    win_dyn; // sbsize^2; NULL if sbsize==16
    float*                    wfre_dyn; // sbsize^2; NULL if sbsize==16
    float*                    wfim_dyn; // sbsize^2; NULL if sbsize==16
    float*                    sigma_dyn; // sbsize^2; NULL if sbsize==16
    float*                    gen_twr; // precomputed twiddles/DFT matrix for sbsize != 16
    float*                    gen_twi;
    uint8_t*                  gen_brev;
    bool                      gen_pow2;
    struct McdDftScratchPool* scratch_pool;
};

McdDftScratch* svt_mcd_dft_scratch_acquire(const struct McdDftCtx* ctx, uint32_t pdw, uint32_t ph, uint32_t w,
                                           uint32_t h, size_t fft_floats);
void svt_mcd_dft_scratch_release(const struct McdDftCtx* ctx, McdDftScratch* s);

#endif // MC_DENOISE_DFTTEST_CTX_H_
