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
#ifndef MC_DENOISE_GLUE_H_
#define MC_DENOISE_GLUE_H_

#include "EbSvtAv1Enc.h"
#if CONFIG_ENABLE_GPL_MVUTENSILS
#include "mc_denoise.h"
#endif

#ifdef __cplusplus
extern "C" {
#endif

struct EbObjectWrapper;
struct PictureParentControlSet;

#if CONFIG_ENABLE_GPL_MVUTENSILS

#define SVT_MCD_MAX_RELEASED (2 * MCD_MAX_TR + 2)

// emit bound one larger than queue bound (interleaved push/drain)
#define SVT_MCD_MAX_EMITTED (2 * MCD_MAX_TR + 3)

// only mc_denoise* cfg fields read; *state_ptr must be NULL
EbErrorType svt_mcd_state_create(void** state_ptr, const EbSvtAv1EncConfiguration* cfg);

// safe with *state_ptr == NULL
void svt_mcd_state_destroy(void** state_ptr);

// PA arrival hook: copies planes; returns # pictures to run through the PA body (<= SVT_MCD_MAX_RELEASED); forwards released wrappers/pcs to the PA results fifo; overlays untouched
uint32_t svt_mcd_pa_arrival(void* state, struct PictureParentControlSet* pcs, struct EbObjectWrapper* pcs_wrapper,
                            struct EbObjectWrapper** out_wrappers, struct PictureParentControlSet** out_pcs);

#else /* !CONFIG_ENABLE_GPL_MVUTENSILS (BSD-clean build) */

#define SVT_MCD_MAX_RELEASED 1
#define SVT_MCD_MAX_EMITTED 1

static inline EbErrorType svt_mcd_state_create(void** state_ptr, const EbSvtAv1EncConfiguration* cfg) {
    (void)cfg;
    if (state_ptr) {
        *state_ptr = NULL;
    }
    return EB_ErrorBadParameter;
}

static inline void svt_mcd_state_destroy(void** state_ptr) {
    if (state_ptr) {
        *state_ptr = NULL;
    }
}

static inline uint32_t svt_mcd_pa_arrival(void* state, struct PictureParentControlSet* pcs,
                                          struct EbObjectWrapper* pcs_wrapper, struct EbObjectWrapper** out_wrappers,
                                          struct PictureParentControlSet** out_pcs) {
    (void)state;
    out_wrappers[0] = pcs_wrapper;
    out_pcs[0]      = pcs;
    return 1;
}

#endif /* CONFIG_ENABLE_GPL_MVUTENSILS */

#ifdef __cplusplus
}
#endif

#endif // MC_DENOISE_GLUE_H_
