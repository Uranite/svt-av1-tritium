/*
 * Copyright (c) 2026, Simulp
 * Copyright (c) 2026, Uranite
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */
// simd kernels bit-identical to scalar; float lane-wise IEEE, no FMA/reassociation
#ifndef MC_DENOISE_SIMD_H_
#define MC_DENOISE_SIMD_H_

#include <stdint.h>
#include "mc_denoise.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum McdPelRefineMode {
    MCD_PEL_BILIN_H  = 0,
    MCD_PEL_BILIN_V  = 1,
    MCD_PEL_BILIN_D  = 2,
    MCD_PEL_BICUB_H  = 3,
    MCD_PEL_BICUB_V  = 4,
    MCD_PEL_WIENER_H = 5,
    MCD_PEL_WIENER_V = 6,
} McdPelRefineMode;

#ifdef __cplusplus
}
#endif

#endif // MC_DENOISE_SIMD_H_
