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
#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "mc_denoise_chain.h"

static void mcd_set_err(char* buf, size_t sz, const char* fmt, ...) {
    if (!buf || sz == 0) {
        return;
    }
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sz, fmt, ap);
    va_end(ap);
}

static bool mcd_streq_ci(const char* a, const char* b) {
    while (*a && *b) {
        if (tolower((unsigned char)*a) != tolower((unsigned char)*b)) {
            return false;
        }
        ++a;
        ++b;
    }
    return *a == '\0' && *b == '\0';
}

static const char* mcd_skip_ws(const char* p) {
    while (*p && isspace((unsigned char)*p)) {
        ++p;
    }
    return p;
}

static size_t mcd_trim_len(const char* s, size_t len) {
    while (len > 0 && isspace((unsigned char)s[len - 1])) {
        --len;
    }
    return len;
}

static bool mcd_parse_i32(const char* s, int32_t* out) {
    if (!s || !*s) {
        return false;
    }
    char* end = NULL;
    errno     = 0;
    long v    = strtol(s, &end, 10);
    if (errno != 0 || end == s) {
        return false;
    }
    end = (char*)mcd_skip_ws(end);
    if (*end != '\0' || v < INT32_MIN || v > INT32_MAX) {
        return false;
    }
    *out = (int32_t)v;
    return true;
}

static bool mcd_parse_f64(const char* s, double* out) {
    if (!s || !*s) {
        return false;
    }
    char*  end = NULL;
    errno      = 0;
    double v   = strtod(s, &end);
    if (errno != 0 || end == s || !isfinite(v)) {
        return false;
    }
    end = (char*)mcd_skip_ws(end);
    if (*end != '\0') {
        return false;
    }
    *out = v;
    return true;
}

static bool mcd_parse_f32(const char* s, float* out) {
    double v = 0.0;
    if (!mcd_parse_f64(s, &v)) {
        return false;
    }
    *out = (float)v;
    return isfinite(*out);
}

static bool mcd_parse_bool(const char* s, bool* out) {
    if (mcd_streq_ci(s, "1") || mcd_streq_ci(s, "true") || mcd_streq_ci(s, "on") || mcd_streq_ci(s, "yes")) {
        *out = true;
        return true;
    }
    if (mcd_streq_ci(s, "0") || mcd_streq_ci(s, "false") || mcd_streq_ci(s, "off") || mcd_streq_ci(s, "no")) {
        *out = false;
        return true;
    }
    return false;
}

// broadcast last value to remaining planes (vs convention)
static bool mcd_parse_i32_list3(const char* s, int32_t out[3], uint32_t* count_out) {
    uint32_t n = 0;
    const char* p = s;
    while (*p && n < 3) {
        const char* sep = strchr(p, '|');
        size_t      len = sep ? (size_t)(sep - p) : strlen(p);
        char        tmp[64];
        p   = mcd_skip_ws(p);
        len = sep ? (size_t)(sep - p) : strlen(p);
        len = mcd_trim_len(p, len);
        if (len == 0 || len >= sizeof(tmp)) {
            return false;
        }
        memcpy(tmp, p, len);
        tmp[len] = '\0';
        if (!mcd_parse_i32(tmp, &out[n])) {
            return false;
        }
        ++n;
        if (!sep) {
            break;
        }
        p = sep + 1;
    }
    if (n == 0) {
        return false;
    }
    if (count_out) {
        *count_out = n;
    }
    for (uint32_t i = n; i < 3; ++i) {
        out[i] = out[n - 1];
    }
    return true;
}

static bool mcd_parse_f64_list3(const char* s, double out[3], uint32_t* count_out) {
    uint32_t    n = 0;
    const char* p = s;
    while (*p && n < 3) {
        const char* sep = strchr(p, '|');
        p               = mcd_skip_ws(p);
        size_t len      = sep ? (size_t)(sep - p) : strlen(p);
        len             = mcd_trim_len(p, len);
        char tmp[64];
        if (len == 0 || len >= sizeof(tmp)) {
            return false;
        }
        memcpy(tmp, p, len);
        tmp[len] = '\0';
        if (!mcd_parse_f64(tmp, &out[n])) {
            return false;
        }
        ++n;
        if (!sep) {
            break;
        }
        p = sep + 1;
    }
    if (n == 0) {
        return false;
    }
    if (count_out) {
        *count_out = n;
    }
    for (uint32_t i = n; i < 3; ++i) {
        out[i] = out[n - 1];
    }
    return true;
}

static bool mcd_parse_f32_list3(const char* s, float out[3], uint32_t* count_out) {
    uint32_t n = 0;
    const char* p = s;
    while (*p && n < 3) {
        const char* sep = strchr(p, '|');
        p               = mcd_skip_ws(p);
        size_t len      = sep ? (size_t)(sep - p) : strlen(p);
        len             = mcd_trim_len(p, len);
        char tmp[64];
        if (len == 0 || len >= sizeof(tmp)) {
            return false;
        }
        memcpy(tmp, p, len);
        tmp[len] = '\0';
        if (!mcd_parse_f32(tmp, &out[n])) {
            return false;
        }
        ++n;
        if (!sep) {
            break;
        }
        p = sep + 1;
    }
    if (n == 0) {
        return false;
    }
    if (count_out) {
        *count_out = n;
    }
    for (uint32_t i = n; i < 3; ++i) {
        out[i] = out[n - 1];
    }
    return true;
}

static bool mcd_parse_planes(const char* s, uint8_t* mask_out) {
    if (mcd_streq_ci(s, "y")) {
        *mask_out = 0x1;
        return true;
    }
    if (mcd_streq_ci(s, "u")) {
        *mask_out = 0x2;
        return true;
    }
    if (mcd_streq_ci(s, "v")) {
        *mask_out = 0x4;
        return true;
    }
    if (mcd_streq_ci(s, "uv")) {
        *mask_out = 0x6;
        return true;
    }
    if (mcd_streq_ci(s, "yuv") || mcd_streq_ci(s, "all")) {
        *mask_out = 0x7;
        return true;
    }
    int32_t  vals[3];
    uint32_t n = 0;
    if (!mcd_parse_i32_list3(s, vals, &n)) {
        return false;
    }
    uint8_t mask = 0;
    for (uint32_t i = 0; i < n; ++i) {
        if (vals[i] < 0 || vals[i] > 2) {
            return false;
        }
        mask |= (uint8_t)(1u << vals[i]);
    }
    *mask_out = mask;
    return mask != 0;
}

static bool mcd_parse_mvtools_plane(const char* s, uint8_t* mask_out) {
    int32_t p = 0;
    if (!mcd_parse_i32(s, &p)) {
        return mcd_parse_planes(s, mask_out);
    }
    switch (p) {
    case 0: *mask_out = 0x1; return true;
    case 1: *mask_out = 0x2; return true;
    case 2: *mask_out = 0x4; return true;
    case 3: *mask_out = 0x6; return true;
    case 4: *mask_out = 0x7; return true;
    default: return false;
    }
}

static bool mcd_parse_slocation(const char* s, McdDftCfg* dft) {
    dft->sloc_count = 0;
    const char* p   = s;
    while (*p) {
        p = mcd_skip_ws(p);
        if (!*p) {
            break;
        }
        if (dft->sloc_count >= MCD_MAX_SLOC) {
            return false;
        }
        const char* sep = strchr(p, '|');
        size_t      len = sep ? (size_t)(sep - p) : strlen(p);
        len             = mcd_trim_len(p, len);
        char pair[64];
        if (len == 0 || len >= sizeof(pair)) {
            return false;
        }
        memcpy(pair, p, len);
        pair[len] = '\0';
        char* colon = strchr(pair, ':');
        if (!colon) {
            return false;
        }
        *colon = '\0';
        float freq = 0.0f, val = 0.0f;
        if (!mcd_parse_f32(mcd_skip_ws(pair), &freq) || !mcd_parse_f32(mcd_skip_ws(colon + 1), &val)) {
            return false;
        }
        if (freq < 0.0f || freq > 1.0f || val < 0.0f) {
            return false;
        }
        if (dft->sloc_count > 0 && freq < dft->sloc_freq[dft->sloc_count - 1]) {
            return false;
        }
        dft->sloc_freq[dft->sloc_count] = freq;
        dft->sloc_val[dft->sloc_count]  = val;
        ++dft->sloc_count;
        if (!sep) {
            break;
        }
        p = sep + 1;
    }
    return dft->sloc_count >= 2;
}

static void mcd_cas_defaults(McdCasCfg* c) {
    c->sharpness  = 0.5f;
    c->plane_mask = 0x1; // vs-cas default: luma only
}

static void mcd_tbil_defaults(McdTbilCfg* t) {
    for (int i = 0; i < 3; ++i) {
        t->diameter[i] = 5;
        t->sdev[i]     = 1.4;
        t->idev[i]     = 7.0;
        t->cs[i]       = 1.0;
    }
    t->d2         = false;
    t->kern_s     = 2;
    t->kern_i     = 2;
    t->restype    = 0;
    t->plane_mask = 0x7;
}

static void mcd_fullrange_defaults(McdFullRangeCfg* fr) {
    fr->slope  = 2.0;
    fr->smooth = 0.0625;
}

static void mcd_dft_defaults(McdDftCfg* d) {
    memset(d, 0, sizeof(*d));
    d->ftype      = 0;
    d->sigma      = 8.0f;
    d->sigma2     = 8.0f;
    d->pmin       = 0.0f;
    d->pmax       = 500.0f;
    d->sbsize     = 16;
    d->sosize     = 12;
    d->swin       = 0;
    d->sbeta      = 2.5f;
    d->zmean      = true;
    d->f0beta     = 1.0f;
    d->plane_mask = 0x7;
    d->mask       = false;
}

static void mcd_super_defaults(McdSuperCfg* s) {
    s->pel      = 2;
    s->hpad     = 16;
    s->vpad     = 16;
    s->onelevel = false;
    s->sharp    = 2;
    s->rfilter  = 1;
    s->chroma   = true;
}

static void mcd_analyse_defaults(McdAnalyseCfg* a) {
    memset(a, 0, sizeof(*a));
    a->blksize     = 16;
    a->blksizev    = 16;
    a->overlap     = 8;
    a->overlapv    = 8;
    a->levels      = 0;
    a->search      = MCD_SEARCH_HEX2;
    a->searchparam = 2;
    a->pelsearch   = 0;
    a->mvlambda    = 1000;
    a->chroma      = true;
    a->lsad        = 400;
    a->plevel      = 1;
    a->globalmv    = true;
    a->pnew        = 25;
    a->pzero       = 25;
    a->pglobal     = 0;
    a->badsad      = 10000;
    a->badrange    = 24;
    a->meander     = true;
    a->trymany     = 0;
    a->satd        = false;
}

static void mcd_recalc_defaults(McdRecalcCfg* r) {
    memset(r, 0, sizeof(*r));
    r->thsad       = 200;
    r->smooth      = true;
    r->blksize     = 8;
    r->blksizev    = 8;
    r->overlap     = 4;
    r->overlapv    = 4;
    r->search      = MCD_SEARCH_HEX2;
    r->searchparam = 2;
    r->mvlambda    = 1000;
    r->chroma      = true;
    r->pnew        = 25;
    r->meander     = true;
    r->satd        = false;
}

static void mcd_degrain_defaults(McdDegrainCfg* d) {
    memset(d, 0, sizeof(*d));
    d->tr         = 1;
    d->thsad[0]   = 400;
    d->thsad[1]   = 400;
    d->thsad[2]   = 400;
    d->thsad2[0]  = 400;
    d->thsad2[1]  = 400;
    d->thsad2[2]  = 400;
    d->plane_mask = 0x7;
    d->thscd1     = 400;
    d->thscd2     = 51.0f;
}

void svt_mcd_pipeline_set_defaults(McdPipelineConfig* out) {
    memset(out, 0, sizeof(*out));
    mcd_super_defaults(&out->super_search);
    mcd_super_defaults(&out->super_comp);
    mcd_analyse_defaults(&out->analyse);
    mcd_degrain_defaults(&out->degrain);
}

typedef EbErrorType (*McdKvCallback)(void* ctx, const char* key, const char* val, uint32_t index, char* errbuf,
                                     size_t errbuf_sz);

static EbErrorType mcd_parse_kv_list(const char* args, McdKvCallback cb, void* ctx, char* errbuf, size_t errbuf_sz) {
    const char* p   = mcd_skip_ws(args);
    uint32_t    idx = 0;
    while (*p) {
        const char* comma = strchr(p, ',');
        size_t      len   = comma ? (size_t)(comma - p) : strlen(p);
        len               = mcd_trim_len(p, len);
        if (len == 0) {
            mcd_set_err(errbuf, errbuf_sz, "empty argument in stage parameter list");
            return EB_ErrorBadParameter;
        }
        char item[256];
        if (len >= sizeof(item)) {
            mcd_set_err(errbuf, errbuf_sz, "argument too long in stage parameter list");
            return EB_ErrorBadParameter;
        }
        memcpy(item, p, len);
        item[len] = '\0';

        char* eq = strchr(item, '=');
        const char* key = NULL;
        const char* val = NULL;
        if (eq) {
            *eq = '\0';
            size_t klen = mcd_trim_len(item, (size_t)(eq - item));
            item[klen]  = '\0';
            key         = mcd_skip_ws(item);
            val         = mcd_skip_ws(eq + 1);
        } else {
            key = "";
            val = mcd_skip_ws(item);
        }

        EbErrorType rc = cb(ctx, key, val, idx++, errbuf, errbuf_sz);
        if (rc != EB_ErrorNone) {
            return rc;
        }
        if (!comma) {
            break;
        }
        p = mcd_skip_ws(comma + 1);
    }
    return EB_ErrorNone;
}

static EbErrorType mcd_kv_cas(void* ctx, const char* key, const char* val, uint32_t idx, char* errbuf,
                              size_t errbuf_sz) {
    McdCasCfg* c = (McdCasCfg*)ctx;
    if ((key[0] == '\0' && idx == 0) || mcd_streq_ci(key, "sharpness") || mcd_streq_ci(key, "s")) {
        if (!mcd_parse_f32(val, &c->sharpness) || c->sharpness < 0.0f || c->sharpness > 1.0f) {
            mcd_set_err(errbuf, errbuf_sz, "cas: sharpness '%s' must be in [0.0, 1.0]", val);
            return EB_ErrorBadParameter;
        }
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "planes")) {
        if (!mcd_parse_planes(val, &c->plane_mask)) {
            mcd_set_err(errbuf, errbuf_sz, "cas: invalid planes '%s'", val);
            return EB_ErrorBadParameter;
        }
        return EB_ErrorNone;
    }
    mcd_set_err(errbuf, errbuf_sz, "cas: unknown parameter '%s'", key);
    return EB_ErrorBadParameter;
}

static EbErrorType mcd_kv_tbil(void* ctx, const char* key, const char* val, uint32_t idx, char* errbuf,
                               size_t errbuf_sz) {
    (void)idx;
    McdTbilCfg* t = (McdTbilCfg*)ctx;
    if (mcd_streq_ci(key, "diameter") || mcd_streq_ci(key, "d")) {
        if (!mcd_parse_i32_list3(val, t->diameter, NULL)) {
            mcd_set_err(errbuf, errbuf_sz, "tbilateral: invalid diameter '%s'", val);
            return EB_ErrorBadParameter;
        }
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "diameterL")) {
        if (!mcd_parse_i32(val, &t->diameter[0])) {
            mcd_set_err(errbuf, errbuf_sz, "tbilateral: invalid diameterL '%s'", val);
            return EB_ErrorBadParameter;
        }
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "diameterC")) {
        int32_t v = 0;
        if (!mcd_parse_i32(val, &v)) {
            mcd_set_err(errbuf, errbuf_sz, "tbilateral: invalid diameterC '%s'", val);
            return EB_ErrorBadParameter;
        }
        t->diameter[1] = t->diameter[2] = v;
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "sdev")) {
        if (!mcd_parse_f64_list3(val, t->sdev, NULL)) {
            mcd_set_err(errbuf, errbuf_sz, "tbilateral: invalid sdev '%s'", val);
            return EB_ErrorBadParameter;
        }
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "sdevL")) {
        if (!mcd_parse_f64(val, &t->sdev[0])) {
            mcd_set_err(errbuf, errbuf_sz, "tbilateral: invalid sdevL '%s'", val);
            return EB_ErrorBadParameter;
        }
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "sdevC")) {
        double v = 0.0;
        if (!mcd_parse_f64(val, &v)) {
            mcd_set_err(errbuf, errbuf_sz, "tbilateral: invalid sdevC '%s'", val);
            return EB_ErrorBadParameter;
        }
        t->sdev[1] = t->sdev[2] = v;
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "idev")) {
        if (!mcd_parse_f64_list3(val, t->idev, NULL)) {
            mcd_set_err(errbuf, errbuf_sz, "tbilateral: invalid idev '%s'", val);
            return EB_ErrorBadParameter;
        }
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "idevL")) {
        if (!mcd_parse_f64(val, &t->idev[0])) {
            mcd_set_err(errbuf, errbuf_sz, "tbilateral: invalid idevL '%s'", val);
            return EB_ErrorBadParameter;
        }
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "idevC")) {
        double v = 0.0;
        if (!mcd_parse_f64(val, &v)) {
            mcd_set_err(errbuf, errbuf_sz, "tbilateral: invalid idevC '%s'", val);
            return EB_ErrorBadParameter;
        }
        t->idev[1] = t->idev[2] = v;
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "cs")) {
        if (!mcd_parse_f64_list3(val, t->cs, NULL)) {
            mcd_set_err(errbuf, errbuf_sz, "tbilateral: invalid cs '%s'", val);
            return EB_ErrorBadParameter;
        }
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "csL")) {
        if (!mcd_parse_f64(val, &t->cs[0])) {
            mcd_set_err(errbuf, errbuf_sz, "tbilateral: invalid csL '%s'", val);
            return EB_ErrorBadParameter;
        }
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "csC")) {
        double v = 0.0;
        if (!mcd_parse_f64(val, &v)) {
            mcd_set_err(errbuf, errbuf_sz, "tbilateral: invalid csC '%s'", val);
            return EB_ErrorBadParameter;
        }
        t->cs[1] = t->cs[2] = v;
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "d2")) {
        if (!mcd_parse_bool(val, &t->d2)) {
            mcd_set_err(errbuf, errbuf_sz, "tbilateral: invalid d2 '%s'", val);
            return EB_ErrorBadParameter;
        }
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "kernS")) {
        if (!mcd_parse_i32(val, &t->kern_s) || t->kern_s < 0 || t->kern_s > 9) {
            mcd_set_err(errbuf, errbuf_sz, "tbilateral: kernS '%s' must be in [0, 9]", val);
            return EB_ErrorBadParameter;
        }
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "kernI")) {
        if (!mcd_parse_i32(val, &t->kern_i) || t->kern_i < 0 || t->kern_i > 9) {
            mcd_set_err(errbuf, errbuf_sz, "tbilateral: kernI '%s' must be in [0, 9]", val);
            return EB_ErrorBadParameter;
        }
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "restype")) {
        if (!mcd_parse_i32(val, &t->restype) || t->restype < 0 || t->restype > 3) {
            mcd_set_err(errbuf, errbuf_sz, "tbilateral: restype '%s' must be in [0, 3]", val);
            return EB_ErrorBadParameter;
        }
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "planes")) {
        if (!mcd_parse_planes(val, &t->plane_mask)) {
            mcd_set_err(errbuf, errbuf_sz, "tbilateral: invalid planes '%s'", val);
            return EB_ErrorBadParameter;
        }
        return EB_ErrorNone;
    }
    mcd_set_err(errbuf, errbuf_sz, "tbilateral: unknown parameter '%s'", key);
    return EB_ErrorBadParameter;
}

static EbErrorType mcd_kv_fullrange(void* ctx, const char* key, const char* val, uint32_t idx, char* errbuf,
                                    size_t errbuf_sz) {
    McdFullRangeCfg* fr = (McdFullRangeCfg*)ctx;
    if ((key[0] == '\0' && idx == 0) || mcd_streq_ci(key, "slope")) {
        if (!mcd_parse_f64(val, &fr->slope)) {
            mcd_set_err(errbuf, errbuf_sz, "fullrange: invalid slope '%s'", val);
            return EB_ErrorBadParameter;
        }
        return EB_ErrorNone;
    }
    if ((key[0] == '\0' && idx == 1) || mcd_streq_ci(key, "smooth")) {
        if (!mcd_parse_f64(val, &fr->smooth)) {
            mcd_set_err(errbuf, errbuf_sz, "fullrange: invalid smooth '%s'", val);
            return EB_ErrorBadParameter;
        }
        return EB_ErrorNone;
    }
    mcd_set_err(errbuf, errbuf_sz, "fullrange: unknown parameter '%s'", key);
    return EB_ErrorBadParameter;
}

static EbErrorType mcd_kv_dft(void* ctx, const char* key, const char* val, uint32_t idx, char* errbuf,
                              size_t errbuf_sz) {
    (void)idx;
    McdDftCfg* d = (McdDftCfg*)ctx;
    if (mcd_streq_ci(key, "ftype")) {
        if (!mcd_parse_i32(val, &d->ftype) || d->ftype < 0 || d->ftype > 4) {
            mcd_set_err(errbuf, errbuf_sz, "dfttest: ftype '%s' must be in [0, 4]", val);
            return EB_ErrorBadParameter;
        }
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "sigma")) {
        if (!mcd_parse_f32(val, &d->sigma) || d->sigma < 0.0f) {
            mcd_set_err(errbuf, errbuf_sz, "dfttest: invalid sigma '%s'", val);
            return EB_ErrorBadParameter;
        }
        d->legacy_sigma_pct = 0;
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "sigma2")) {
        if (!mcd_parse_f32(val, &d->sigma2) || d->sigma2 < 0.0f) {
            mcd_set_err(errbuf, errbuf_sz, "dfttest: invalid sigma2 '%s'", val);
            return EB_ErrorBadParameter;
        }
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "pmin")) {
        if (!mcd_parse_f32(val, &d->pmin) || d->pmin < 0.0f) {
            mcd_set_err(errbuf, errbuf_sz, "dfttest: invalid pmin '%s'", val);
            return EB_ErrorBadParameter;
        }
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "pmax")) {
        if (!mcd_parse_f32(val, &d->pmax) || d->pmax < 0.0f) {
            mcd_set_err(errbuf, errbuf_sz, "dfttest: invalid pmax '%s'", val);
            return EB_ErrorBadParameter;
        }
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "sbsize")) {
        if (!mcd_parse_i32(val, &d->sbsize) || d->sbsize < 2 || d->sbsize > 64) {
            mcd_set_err(errbuf, errbuf_sz, "dfttest: sbsize '%s' must be in [2, 64]", val);
            return EB_ErrorBadParameter;
        }
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "sosize")) {
        if (!mcd_parse_i32(val, &d->sosize) || d->sosize < 0 || d->sosize >= 64) {
            mcd_set_err(errbuf, errbuf_sz, "dfttest: invalid sosize '%s'", val);
            return EB_ErrorBadParameter;
        }
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "swin")) {
        if (!mcd_parse_i32(val, &d->swin) || d->swin < 0 || d->swin > 11) {
            mcd_set_err(errbuf, errbuf_sz, "dfttest: swin '%s' must be in [0, 11]", val);
            return EB_ErrorBadParameter;
        }
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "sbeta")) {
        if (!mcd_parse_f32(val, &d->sbeta) || d->sbeta <= 0.0f) {
            mcd_set_err(errbuf, errbuf_sz, "dfttest: invalid sbeta '%s'", val);
            return EB_ErrorBadParameter;
        }
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "zmean")) {
        if (!mcd_parse_bool(val, &d->zmean)) {
            mcd_set_err(errbuf, errbuf_sz, "dfttest: invalid zmean '%s'", val);
            return EB_ErrorBadParameter;
        }
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "f0beta")) {
        if (!mcd_parse_f32(val, &d->f0beta) || d->f0beta <= 0.0f) {
            mcd_set_err(errbuf, errbuf_sz, "dfttest: invalid f0beta '%s'", val);
            return EB_ErrorBadParameter;
        }
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "slocation") || mcd_streq_ci(key, "sstring")) {
        if (!mcd_parse_slocation(val, d)) {
            mcd_set_err(errbuf, errbuf_sz, "dfttest: invalid slocation '%s' (expected f0:v0|f1:v1...)", val);
            return EB_ErrorBadParameter;
        }
        d->legacy_sigma_pct = 0;
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "planes")) {
        if (!mcd_parse_planes(val, &d->plane_mask)) {
            mcd_set_err(errbuf, errbuf_sz, "dfttest: invalid planes '%s'", val);
            return EB_ErrorBadParameter;
        }
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "mask")) {
        if (!mcd_parse_bool(val, &d->mask)) {
            mcd_set_err(errbuf, errbuf_sz, "dfttest: invalid mask '%s'", val);
            return EB_ErrorBadParameter;
        }
        return EB_ErrorNone;
    }
    mcd_set_err(errbuf, errbuf_sz, "dfttest: unknown parameter '%s'", key);
    return EB_ErrorBadParameter;
}

static EbErrorType mcd_kv_super(void* ctx, const char* key, const char* val, uint32_t idx, char* errbuf,
                                size_t errbuf_sz) {
    (void)idx;
    McdSuperCfg* s = (McdSuperCfg*)ctx;
    if (mcd_streq_ci(key, "pel")) {
        if (!mcd_parse_i32(val, &s->pel) || (s->pel != 1 && s->pel != 2 && s->pel != 4)) {
            mcd_set_err(errbuf, errbuf_sz, "super: pel '%s' must be 1, 2, or 4", val);
            return EB_ErrorBadParameter;
        }
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "pad")) {
        int32_t  v[3];
        uint32_t n = 0;
        if (!mcd_parse_i32_list3(val, v, &n) || v[0] <= 0 || v[1] <= 0) {
            mcd_set_err(errbuf, errbuf_sz, "super: pad '%s' must be positive", val);
            return EB_ErrorBadParameter;
        }
        s->hpad = v[0];
        s->vpad = (n >= 2) ? v[1] : v[0];
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "hpad")) {
        if (!mcd_parse_i32(val, &s->hpad) || s->hpad <= 0) {
            mcd_set_err(errbuf, errbuf_sz, "super: hpad '%s' must be positive", val);
            return EB_ErrorBadParameter;
        }
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "vpad")) {
        if (!mcd_parse_i32(val, &s->vpad) || s->vpad <= 0) {
            mcd_set_err(errbuf, errbuf_sz, "super: vpad '%s' must be positive", val);
            return EB_ErrorBadParameter;
        }
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "onelevel")) {
        if (!mcd_parse_bool(val, &s->onelevel)) {
            mcd_set_err(errbuf, errbuf_sz, "super: invalid onelevel '%s'", val);
            return EB_ErrorBadParameter;
        }
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "levels")) {
        int32_t lv = 0;
        if (!mcd_parse_i32(val, &lv) || lv < 0) {
            mcd_set_err(errbuf, errbuf_sz, "super: invalid levels '%s'", val);
            return EB_ErrorBadParameter;
        }
        s->onelevel = (lv == 1);
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "sharp")) {
        if (!mcd_parse_i32(val, &s->sharp) || s->sharp < 0 || s->sharp > 2) {
            mcd_set_err(errbuf, errbuf_sz, "super: sharp '%s' must be 0, 1, or 2", val);
            return EB_ErrorBadParameter;
        }
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "rfilter")) {
        if (!mcd_parse_i32(val, &s->rfilter) || s->rfilter < 0 || s->rfilter > 2) {
            mcd_set_err(errbuf, errbuf_sz, "super: rfilter '%s' must be in [0, 2]", val);
            return EB_ErrorBadParameter;
        }
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "chroma")) {
        if (!mcd_parse_bool(val, &s->chroma)) {
            mcd_set_err(errbuf, errbuf_sz, "super: invalid chroma '%s'", val);
            return EB_ErrorBadParameter;
        }
        return EB_ErrorNone;
    }
    mcd_set_err(errbuf, errbuf_sz, "super: unknown parameter '%s'", key);
    return EB_ErrorBadParameter;
}

static EbErrorType mcd_kv_analyse(void* ctx, const char* key, const char* val, uint32_t idx, char* errbuf,
                                  size_t errbuf_sz) {
    (void)idx;
    McdAnalyseCfg* a = (McdAnalyseCfg*)ctx;
    if (mcd_streq_ci(key, "blksize") || mcd_streq_ci(key, "blk")) {
        int32_t  v[3];
        uint32_t n = 0;
        if (!mcd_parse_i32_list3(val, v, &n)) {
            mcd_set_err(errbuf, errbuf_sz, "analyse: invalid blksize '%s'", val);
            return EB_ErrorBadParameter;
        }
        a->blksize  = v[0];
        a->blksizev = (n >= 2) ? v[1] : v[0];
        if (!a->overlap_explicit) {
            a->overlap  = a->blksize / 2;
            a->overlapv = a->blksizev / 2;
        }
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "blksizev")) {
        if (!mcd_parse_i32(val, &a->blksizev)) {
            mcd_set_err(errbuf, errbuf_sz, "analyse: invalid blksizev '%s'", val);
            return EB_ErrorBadParameter;
        }
        if (!a->overlap_explicit) {
            a->overlapv = a->blksizev / 2;
        }
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "overlap") || mcd_streq_ci(key, "ov")) {
        int32_t  v[3];
        uint32_t n = 0;
        if (!mcd_parse_i32_list3(val, v, &n) || v[0] < 0 || v[1] < 0) {
            mcd_set_err(errbuf, errbuf_sz, "analyse: invalid overlap '%s'", val);
            return EB_ErrorBadParameter;
        }
        a->overlap          = v[0];
        a->overlapv         = (n >= 2) ? v[1] : v[0];
        a->overlap_explicit = true;
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "overlapv")) {
        if (!mcd_parse_i32(val, &a->overlapv) || a->overlapv < 0) {
            mcd_set_err(errbuf, errbuf_sz, "analyse: invalid overlapv '%s'", val);
            return EB_ErrorBadParameter;
        }
        a->overlap_explicit = true;
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "levels")) {
        if (!mcd_parse_i32(val, &a->levels)) {
            mcd_set_err(errbuf, errbuf_sz, "analyse: invalid levels '%s'", val);
            return EB_ErrorBadParameter;
        }
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "search")) {
        if (!mcd_parse_i32(val, &a->search) || a->search < 0 || a->search > 5) {
            mcd_set_err(errbuf, errbuf_sz, "analyse: search '%s' must be in [0, 5]", val);
            return EB_ErrorBadParameter;
        }
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "searchparam") || mcd_streq_ci(key, "sp")) {
        if (!mcd_parse_i32(val, &a->searchparam) || a->searchparam < 1) {
            mcd_set_err(errbuf, errbuf_sz, "analyse: searchparam '%s' must be >= 1", val);
            return EB_ErrorBadParameter;
        }
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "pelsearch")) {
        if (!mcd_parse_i32(val, &a->pelsearch) || a->pelsearch < 0) {
            mcd_set_err(errbuf, errbuf_sz, "analyse: invalid pelsearch '%s'", val);
            return EB_ErrorBadParameter;
        }
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "mvlambda") || mcd_streq_ci(key, "lambda")) {
        if (!mcd_parse_i32(val, &a->mvlambda) || a->mvlambda < 0) {
            mcd_set_err(errbuf, errbuf_sz, "analyse: invalid mvlambda '%s'", val);
            return EB_ErrorBadParameter;
        }
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "chroma")) {
        if (!mcd_parse_bool(val, &a->chroma)) {
            mcd_set_err(errbuf, errbuf_sz, "analyse: invalid chroma '%s'", val);
            return EB_ErrorBadParameter;
        }
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "lsad")) {
        if (!mcd_parse_i32(val, &a->lsad) || a->lsad < 0) {
            mcd_set_err(errbuf, errbuf_sz, "analyse: invalid lsad '%s'", val);
            return EB_ErrorBadParameter;
        }
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "plevel")) {
        if (!mcd_parse_i32(val, &a->plevel) || a->plevel < 0 || a->plevel > 2) {
            mcd_set_err(errbuf, errbuf_sz, "analyse: plevel '%s' must be in [0, 2]", val);
            return EB_ErrorBadParameter;
        }
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "globalmv") || mcd_streq_ci(key, "global")) {
        if (!mcd_parse_bool(val, &a->globalmv)) {
            mcd_set_err(errbuf, errbuf_sz, "analyse: invalid globalmv '%s'", val);
            return EB_ErrorBadParameter;
        }
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "pnew")) {
        if (!mcd_parse_i32(val, &a->pnew) || a->pnew < 0 || a->pnew > 256) {
            mcd_set_err(errbuf, errbuf_sz, "analyse: pnew '%s' must be in [0, 256]", val);
            return EB_ErrorBadParameter;
        }
        if (!a->pzero_explicit) {
            a->pzero = a->pnew;
        }
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "pzero")) {
        if (!mcd_parse_i32(val, &a->pzero) || a->pzero < 0 || a->pzero > 256) {
            mcd_set_err(errbuf, errbuf_sz, "analyse: pzero '%s' must be in [0, 256]", val);
            return EB_ErrorBadParameter;
        }
        a->pzero_explicit = true;
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "pglobal")) {
        if (!mcd_parse_i32(val, &a->pglobal) || a->pglobal < 0 || a->pglobal > 256) {
            mcd_set_err(errbuf, errbuf_sz, "analyse: pglobal '%s' must be in [0, 256]", val);
            return EB_ErrorBadParameter;
        }
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "badsad")) {
        if (!mcd_parse_i32(val, &a->badsad) || a->badsad < 0) {
            mcd_set_err(errbuf, errbuf_sz, "analyse: invalid badsad '%s'", val);
            return EB_ErrorBadParameter;
        }
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "badrange")) {
        if (!mcd_parse_i32(val, &a->badrange)) {
            mcd_set_err(errbuf, errbuf_sz, "analyse: invalid badrange '%s'", val);
            return EB_ErrorBadParameter;
        }
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "meander")) {
        if (!mcd_parse_bool(val, &a->meander)) {
            mcd_set_err(errbuf, errbuf_sz, "analyse: invalid meander '%s'", val);
            return EB_ErrorBadParameter;
        }
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "trymany")) {
        if (!mcd_parse_i32(val, &a->trymany) || a->trymany < 0 || a->trymany > 2) {
            mcd_set_err(errbuf, errbuf_sz, "analyse: trymany '%s' must be in [0, 2]", val);
            return EB_ErrorBadParameter;
        }
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "satd")) {
        if (!mcd_parse_bool(val, &a->satd)) {
            mcd_set_err(errbuf, errbuf_sz, "analyse: invalid satd '%s'", val);
            return EB_ErrorBadParameter;
        }
        return EB_ErrorNone;
    }
    // mvtools compat aliases
    if (mcd_streq_ci(key, "dct")) {
        int32_t dct = 0;
        if (!mcd_parse_i32(val, &dct) || dct < 0 || dct > 10) {
            mcd_set_err(errbuf, errbuf_sz, "analyse: dct '%s' must be in [0, 10]", val);
            return EB_ErrorBadParameter;
        }
        a->satd = (dct != 0);
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "truemotion") || mcd_streq_ci(key, "tm")) {
        bool tm = true;
        if (!mcd_parse_bool(val, &tm)) {
            mcd_set_err(errbuf, errbuf_sz, "analyse: invalid truemotion '%s'", val);
            return EB_ErrorBadParameter;
        }
        if (tm) {
            a->mvlambda = 1000;
            a->lsad     = 1200;
            a->plevel   = 1;
            a->pnew     = 50;
            if (!a->pzero_explicit) {
                a->pzero = 50;
            }
            a->globalmv = true;
        } else {
            a->mvlambda = 0;
            a->lsad     = 400;
            a->plevel   = 0;
            a->pnew     = 0;
            if (!a->pzero_explicit) {
                a->pzero = 0;
            }
            a->globalmv = false;
        }
        return EB_ErrorNone;
    }
    mcd_set_err(errbuf, errbuf_sz, "analyse: unknown parameter '%s'", key);
    return EB_ErrorBadParameter;
}

static EbErrorType mcd_kv_recalc(void* ctx, const char* key, const char* val, uint32_t idx, char* errbuf,
                                 size_t errbuf_sz) {
    (void)idx;
    McdRecalcCfg* r = (McdRecalcCfg*)ctx;
    if (mcd_streq_ci(key, "blksize") || mcd_streq_ci(key, "blk")) {
        int32_t  v[3];
        uint32_t n = 0;
        if (!mcd_parse_i32_list3(val, v, &n)) {
            mcd_set_err(errbuf, errbuf_sz, "recalc: invalid blksize '%s'", val);
            return EB_ErrorBadParameter;
        }
        r->blksize  = v[0];
        r->blksizev = (n >= 2) ? v[1] : v[0];
        if (!r->overlap_explicit) {
            r->overlap  = r->blksize / 2;
            r->overlapv = r->blksizev / 2;
        }
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "blksizev")) {
        if (!mcd_parse_i32(val, &r->blksizev)) {
            mcd_set_err(errbuf, errbuf_sz, "recalc: invalid blksizev '%s'", val);
            return EB_ErrorBadParameter;
        }
        if (!r->overlap_explicit) {
            r->overlapv = r->blksizev / 2;
        }
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "overlap") || mcd_streq_ci(key, "ov")) {
        int32_t  v[3];
        uint32_t n = 0;
        if (!mcd_parse_i32_list3(val, v, &n) || v[0] < 0 || v[1] < 0) {
            mcd_set_err(errbuf, errbuf_sz, "recalc: invalid overlap '%s'", val);
            return EB_ErrorBadParameter;
        }
        r->overlap          = v[0];
        r->overlapv         = (n >= 2) ? v[1] : v[0];
        r->overlap_explicit = true;
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "overlapv")) {
        if (!mcd_parse_i32(val, &r->overlapv) || r->overlapv < 0) {
            mcd_set_err(errbuf, errbuf_sz, "recalc: invalid overlapv '%s'", val);
            return EB_ErrorBadParameter;
        }
        r->overlap_explicit = true;
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "thsad")) {
        if (!mcd_parse_i32(val, &r->thsad) || r->thsad < 0) {
            mcd_set_err(errbuf, errbuf_sz, "recalc: invalid thsad '%s'", val);
            return EB_ErrorBadParameter;
        }
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "smooth")) {
        if (!mcd_parse_bool(val, &r->smooth)) {
            mcd_set_err(errbuf, errbuf_sz, "recalc: invalid smooth '%s'", val);
            return EB_ErrorBadParameter;
        }
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "search")) {
        if (!mcd_parse_i32(val, &r->search) || r->search < 0 || r->search > 5) {
            mcd_set_err(errbuf, errbuf_sz, "recalc: search '%s' must be in [0, 5]", val);
            return EB_ErrorBadParameter;
        }
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "searchparam") || mcd_streq_ci(key, "sp")) {
        if (!mcd_parse_i32(val, &r->searchparam) || r->searchparam < 1) {
            mcd_set_err(errbuf, errbuf_sz, "recalc: searchparam '%s' must be >= 1", val);
            return EB_ErrorBadParameter;
        }
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "mvlambda") || mcd_streq_ci(key, "lambda")) {
        if (!mcd_parse_i32(val, &r->mvlambda) || r->mvlambda < 0) {
            mcd_set_err(errbuf, errbuf_sz, "recalc: invalid mvlambda '%s'", val);
            return EB_ErrorBadParameter;
        }
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "chroma")) {
        if (!mcd_parse_bool(val, &r->chroma)) {
            mcd_set_err(errbuf, errbuf_sz, "recalc: invalid chroma '%s'", val);
            return EB_ErrorBadParameter;
        }
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "pnew")) {
        if (!mcd_parse_i32(val, &r->pnew) || r->pnew < 0 || r->pnew > 256) {
            mcd_set_err(errbuf, errbuf_sz, "recalc: pnew '%s' must be in [0, 256]", val);
            return EB_ErrorBadParameter;
        }
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "meander")) {
        if (!mcd_parse_bool(val, &r->meander)) {
            mcd_set_err(errbuf, errbuf_sz, "recalc: invalid meander '%s'", val);
            return EB_ErrorBadParameter;
        }
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "satd")) {
        if (!mcd_parse_bool(val, &r->satd)) {
            mcd_set_err(errbuf, errbuf_sz, "recalc: invalid satd '%s'", val);
            return EB_ErrorBadParameter;
        }
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "dct")) {
        int32_t dct = 0;
        if (!mcd_parse_i32(val, &dct) || dct < 0 || dct > 10) {
            mcd_set_err(errbuf, errbuf_sz, "recalc: dct '%s' must be in [0, 10]", val);
            return EB_ErrorBadParameter;
        }
        r->satd = (dct != 0);
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "truemotion") || mcd_streq_ci(key, "tm")) {
        bool tm = true;
        if (!mcd_parse_bool(val, &tm)) {
            mcd_set_err(errbuf, errbuf_sz, "recalc: invalid truemotion '%s'", val);
            return EB_ErrorBadParameter;
        }
        r->mvlambda = tm ? 1000 : 0;
        r->pnew     = tm ? 50 : 0;
        return EB_ErrorNone;
    }
    mcd_set_err(errbuf, errbuf_sz, "recalc: unknown parameter '%s'", key);
    return EB_ErrorBadParameter;
}

static EbErrorType mcd_kv_degrain(void* ctx, const char* key, const char* val, uint32_t idx, char* errbuf,
                                  size_t errbuf_sz) {
    (void)idx;
    McdDegrainCfg* d = (McdDegrainCfg*)ctx;
    if (mcd_streq_ci(key, "tr") || mcd_streq_ci(key, "radius")) {
        int32_t v = 0;
        if (!mcd_parse_i32(val, &v) || v < 1 || v > MCD_MAX_TR) {
            mcd_set_err(errbuf, errbuf_sz, "degrain: tr '%s' must be in [1, %d]", val, MCD_MAX_TR);
            return EB_ErrorBadParameter;
        }
        d->tr = (uint8_t)v;
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "thsad")) {
        if (!mcd_parse_i32_list3(val, d->thsad, NULL) || d->thsad[0] < 0 || d->thsad[1] < 0 || d->thsad[2] < 0) {
            mcd_set_err(errbuf, errbuf_sz, "degrain: invalid thsad '%s'", val);
            return EB_ErrorBadParameter;
        }
        if (!d->has_thsad2) {
            d->thsad2[0] = d->thsad[0];
            d->thsad2[1] = d->thsad[1];
            d->thsad2[2] = d->thsad[2];
        }
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "thsadc")) {
        int32_t v = 0;
        if (!mcd_parse_i32(val, &v) || v < 0) {
            mcd_set_err(errbuf, errbuf_sz, "degrain: invalid thsadc '%s'", val);
            return EB_ErrorBadParameter;
        }
        d->thsad[1] = d->thsad[2] = v;
        if (!d->has_thsad2) {
            d->thsad2[1] = d->thsad2[2] = v;
        }
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "thsad2")) {
        if (!mcd_parse_i32_list3(val, d->thsad2, NULL) || d->thsad2[0] < 0 || d->thsad2[1] < 0 || d->thsad2[2] < 0) {
            mcd_set_err(errbuf, errbuf_sz, "degrain: invalid thsad2 '%s'", val);
            return EB_ErrorBadParameter;
        }
        d->has_thsad2 = true;
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "planes")) {
        if (!mcd_parse_planes(val, &d->plane_mask)) {
            mcd_set_err(errbuf, errbuf_sz, "degrain: invalid planes '%s'", val);
            return EB_ErrorBadParameter;
        }
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "plane")) {
        if (!mcd_parse_mvtools_plane(val, &d->plane_mask)) {
            mcd_set_err(errbuf, errbuf_sz, "degrain: invalid plane '%s'", val);
            return EB_ErrorBadParameter;
        }
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "limit")) {
        float    v[3];
        uint32_t n = 0;
        if (!mcd_parse_f32_list3(val, v, &n) || v[0] <= 0.0f || v[1] <= 0.0f || v[2] <= 0.0f) {
            mcd_set_err(errbuf, errbuf_sz, "degrain: limit '%s' must be > 0", val);
            return EB_ErrorBadParameter;
        }
        for (int i = 0; i < 3; ++i) {
            d->limit[i]     = v[i];
            d->has_limit[i] = (v[i] > 0.0f && v[i] <= 255.0f);
        }
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "limitc")) {
        float v = 0.0f;
        if (!mcd_parse_f32(val, &v) || v <= 0.0f) {
            mcd_set_err(errbuf, errbuf_sz, "degrain: limitc '%s' must be > 0", val);
            return EB_ErrorBadParameter;
        }
        d->limit[1] = d->limit[2] = v;
        d->has_limit[1] = d->has_limit[2] = (v > 0.0f && v <= 255.0f);
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "thscd1")) {
        if (!mcd_parse_i32(val, &d->thscd1) || d->thscd1 < 0 || d->thscd1 > 16320) {
            mcd_set_err(errbuf, errbuf_sz, "degrain: thscd1 '%s' must be in [0, 16320]", val);
            return EB_ErrorBadParameter;
        }
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(key, "thscd2")) {
        if (!mcd_parse_f32(val, &d->thscd2) || d->thscd2 < 0.0f || d->thscd2 > 100.0f) {
            mcd_set_err(errbuf, errbuf_sz, "degrain: thscd2 '%s' must be in [0.0, 100.0]", val);
            return EB_ErrorBadParameter;
        }
        return EB_ErrorNone;
    }
    mcd_set_err(errbuf, errbuf_sz, "degrain: unknown parameter '%s'", key);
    return EB_ErrorBadParameter;
}

static EbErrorType mcd_parse_spatial_filter(const char* expr, McdSpatialFilterSpec* out, char* errbuf,
                                            size_t errbuf_sz) {
    memset(out, 0, sizeof(*out));
    const char* lparen = strchr(expr, '(');
    const char* rparen = lparen ? strrchr(expr, ')') : NULL;
    char        name[64];
    char        args[512];
    args[0] = '\0';

    if (lparen) {
        if (!rparen || *mcd_skip_ws(rparen + 1) != '\0') {
            mcd_set_err(errbuf, errbuf_sz, "malformed filter call '%s'", expr);
            return EB_ErrorBadParameter;
        }
        size_t nlen = mcd_trim_len(expr, (size_t)(lparen - expr));
        if (nlen == 0 || nlen >= sizeof(name)) {
            mcd_set_err(errbuf, errbuf_sz, "invalid filter name in '%s'", expr);
            return EB_ErrorBadParameter;
        }
        memcpy(name, expr, nlen);
        name[nlen] = '\0';
        size_t alen = (size_t)(rparen - (lparen + 1));
        if (alen >= sizeof(args)) {
            mcd_set_err(errbuf, errbuf_sz, "filter arguments too long in '%s'", expr);
            return EB_ErrorBadParameter;
        }
        memcpy(args, lparen + 1, alen);
        args[alen] = '\0';
    } else {
        size_t nlen = mcd_trim_len(expr, strlen(expr));
        if (nlen == 0 || nlen >= sizeof(name)) {
            mcd_set_err(errbuf, errbuf_sz, "invalid filter name '%s'", expr);
            return EB_ErrorBadParameter;
        }
        memcpy(name, expr, nlen);
        name[nlen] = '\0';
    }

    if (mcd_streq_ci(name, "none") || mcd_streq_ci(name, "off")) {
        out->kind = MCD_FILT_NONE;
        return EB_ErrorNone;
    }
    if (mcd_streq_ci(name, "cas")) {
        out->kind = MCD_FILT_CAS;
        mcd_cas_defaults(&out->u.cas);
        return mcd_parse_kv_list(args, mcd_kv_cas, &out->u.cas, errbuf, errbuf_sz);
    }
    if (mcd_streq_ci(name, "tbilateral") || mcd_streq_ci(name, "tbil")) {
        out->kind = MCD_FILT_TBILATERAL;
        mcd_tbil_defaults(&out->u.tbil);
        return mcd_parse_kv_list(args, mcd_kv_tbil, &out->u.tbil, errbuf, errbuf_sz);
    }
    if (mcd_streq_ci(name, "dfttest") || mcd_streq_ci(name, "dfttest2") || mcd_streq_ci(name, "dft")) {
        out->kind = MCD_FILT_DFTTEST;
        mcd_dft_defaults(&out->u.dft);
        return mcd_parse_kv_list(args, mcd_kv_dft, &out->u.dft, errbuf, errbuf_sz);
    }
    if (mcd_streq_ci(name, "fullrange") || mcd_streq_ci(name, "prefilter_to_full_range")) {
        out->kind = MCD_FILT_FULLRANGE;
        mcd_fullrange_defaults(&out->u.fullrange);
        return mcd_parse_kv_list(args, mcd_kv_fullrange, &out->u.fullrange, errbuf, errbuf_sz);
    }

    mcd_set_err(errbuf, errbuf_sz, "unknown spatial filter '%s' (supported: dfttest, tbilateral, cas, fullrange, none)",
                name);
    return EB_ErrorBadParameter;
}

static EbErrorType mcd_parse_branch(const char* rhs, McdFilterBranch* branch, char* errbuf, size_t errbuf_sz) {
    branch->count = 0;
    const char* p = mcd_skip_ws(rhs);
    if (!*p) {
        return EB_ErrorNone;
    }
    while (*p) {
        int         depth = 0;
        const char* sep   = NULL;
        for (const char* q = p; *q; ++q) {
            if (*q == '(') {
                ++depth;
            } else if (*q == ')') {
                --depth;
            } else if (*q == '+' && depth == 0) {
                sep = q;
                break;
            }
        }
        size_t len = sep ? (size_t)(sep - p) : strlen(p);
        len        = mcd_trim_len(p, len);
        if (len == 0) {
            mcd_set_err(errbuf, errbuf_sz, "empty filter in branch '%s'", rhs);
            return EB_ErrorBadParameter;
        }
        char expr[576];
        if (len >= sizeof(expr)) {
            mcd_set_err(errbuf, errbuf_sz, "filter expression too long");
            return EB_ErrorBadParameter;
        }
        memcpy(expr, p, len);
        expr[len] = '\0';

        McdSpatialFilterSpec spec;
        EbErrorType          rc = mcd_parse_spatial_filter(expr, &spec, errbuf, errbuf_sz);
        if (rc != EB_ErrorNone) {
            return rc;
        }
        if (spec.kind != MCD_FILT_NONE) {
            if (branch->count >= MCD_MAX_BRANCH_FILTERS) {
                mcd_set_err(errbuf, errbuf_sz, "too many filters on branch (max %d)", MCD_MAX_BRANCH_FILTERS);
                return EB_ErrorBadParameter;
            }
            branch->filters[branch->count++] = spec;
        }
        if (!sep) {
            break;
        }
        p = mcd_skip_ws(sep + 1);
    }
    return EB_ErrorNone;
}

static bool mcd_valid_blkpair(int32_t bw, int32_t bh) {
    return (bw == 4 && bh == 4) || (bw == 8 && bh == 4) || (bw == 8 && bh == 8) || (bw == 16 && bh == 2) ||
        (bw == 16 && bh == 8) || (bw == 16 && bh == 16) || (bw == 32 && bh == 16) || (bw == 32 && bh == 32) ||
        (bw == 64 && bh == 32) || (bw == 64 && bh == 64) || (bw == 128 && bh == 64) || (bw == 128 && bh == 128);
}

static EbErrorType mcd_validate_super(const McdSuperCfg* s, const char* sname, char* errbuf, size_t errbuf_sz) {
    if (s->pel != 1 && s->pel != 2 && s->pel != 4) {
        mcd_set_err(errbuf, errbuf_sz, "%s: pel (%d) must be 1, 2, or 4", sname, s->pel);
        return EB_ErrorBadParameter;
    }
    if (s->hpad <= 0 || s->vpad <= 0) {
        mcd_set_err(errbuf, errbuf_sz, "%s: pad (%d x %d) must be positive", sname, s->hpad, s->vpad);
        return EB_ErrorBadParameter;
    }
    if (s->sharp < 0 || s->sharp > 2) {
        mcd_set_err(errbuf, errbuf_sz, "%s: sharp (%d) must be in [0, 2]", sname, s->sharp);
        return EB_ErrorBadParameter;
    }
    if (s->rfilter < 0 || s->rfilter > 2) {
        mcd_set_err(errbuf, errbuf_sz, "%s: rfilter (%d) must be in [0, 2]", sname, s->rfilter);
        return EB_ErrorBadParameter;
    }
    return EB_ErrorNone;
}

static EbErrorType mcd_validate_branch(const McdFilterBranch* b, const char* bname, char* errbuf, size_t errbuf_sz) {
    for (uint32_t i = 0; i < b->count; ++i) {
        const McdSpatialFilterSpec* f = &b->filters[i];
        if (f->kind == MCD_FILT_TBILATERAL) {
            const McdTbilCfg* t = &f->u.tbil;
            for (int p = 0; p < 3; ++p) {
                if (t->diameter[p] < 3 || (t->diameter[p] & 1) == 0 || t->diameter[p] > 31) {
                    mcd_set_err(errbuf, errbuf_sz, "%s/tbilateral: diameter %d must be odd in [3, 31]", bname,
                                t->diameter[p]);
                    return EB_ErrorBadParameter;
                }
                if (!isfinite(t->sdev[p]) || t->sdev[p] <= 0.0 || !isfinite(t->idev[p]) || t->idev[p] <= 0.0 ||
                    !isfinite(t->cs[p]) || t->cs[p] < 0.0) {
                    mcd_set_err(errbuf, errbuf_sz, "%s/tbilateral: sdev/idev must be > 0 and cs >= 0", bname);
                    return EB_ErrorBadParameter;
                }
            }
        } else if (f->kind == MCD_FILT_FULLRANGE) {
            const McdFullRangeCfg* fr = &f->u.fullrange;
            if (!isfinite(fr->smooth) || fr->smooth <= 0.0 || !isfinite(fr->slope) || fr->slope < 0.0 ||
                fr->slope > (1.0 + 2.0 * fr->smooth) / fr->smooth) {
                mcd_set_err(errbuf, errbuf_sz, "%s/fullrange: slope/smooth out of range", bname);
                return EB_ErrorBadParameter;
            }
        } else if (f->kind == MCD_FILT_DFTTEST) {
            const McdDftCfg* d = &f->u.dft;
            if (d->sosize < 0 || d->sosize >= d->sbsize) {
                mcd_set_err(errbuf, errbuf_sz, "%s/dfttest: sosize (%d) must be in [0, sbsize=%d)", bname, d->sosize,
                            d->sbsize);
                return EB_ErrorBadParameter;
            }
            if (d->sosize > d->sbsize / 2 && (d->sbsize % (d->sbsize - d->sosize)) != 0) {
                mcd_set_err(errbuf, errbuf_sz,
                            "%s/dfttest: when sosize (%d) > sbsize/2 (%d), sbsize %% (sbsize - sosize) must be 0", bname,
                            d->sosize, d->sbsize / 2);
                return EB_ErrorBadParameter;
            }
        }
    }
    return EB_ErrorNone;
}

static EbErrorType mcd_validate_pipeline(const McdPipelineConfig* pipe, char* errbuf, size_t errbuf_sz) {
    EbErrorType rc;
    if ((rc = mcd_validate_branch(&pipe->pre, "pre", errbuf, errbuf_sz)) != EB_ErrorNone) {
        return rc;
    }
    if ((rc = mcd_validate_branch(&pipe->search, "search", errbuf, errbuf_sz)) != EB_ErrorNone) {
        return rc;
    }
    if ((rc = mcd_validate_branch(&pipe->comp, "comp", errbuf, errbuf_sz)) != EB_ErrorNone) {
        return rc;
    }
    if ((rc = mcd_validate_super(&pipe->super_search, "super", errbuf, errbuf_sz)) != EB_ErrorNone) {
        return rc;
    }
    if ((rc = mcd_validate_super(&pipe->super_comp, "super_comp", errbuf, errbuf_sz)) != EB_ErrorNone) {
        return rc;
    }
    if (!mcd_valid_blkpair(pipe->analyse.blksize, pipe->analyse.blksizev)) {
        mcd_set_err(errbuf, errbuf_sz,
                    "analyse: blksize (%d x %d) must be 4x4, 8x4, 8x8, 16x2, 16x8, 16x16, 32x16, 32x32, 64x32, "
                    "64x64, 128x64, or 128x128",
                    pipe->analyse.blksize, pipe->analyse.blksizev);
        return EB_ErrorBadParameter;
    }
    if (pipe->analyse.blksize == 16 && pipe->analyse.blksizev == 2 && pipe->analyse.satd) {
        mcd_set_err(errbuf, errbuf_sz, "analyse: satd/dct cannot work with 16x2 blocks");
        return EB_ErrorBadParameter;
    }
    if (!pipe->super_search.chroma && pipe->analyse.chroma) {
        mcd_set_err(errbuf, errbuf_sz, "analyse: chroma=1 requires super chroma=1");
        return EB_ErrorBadParameter;
    }
    if (pipe->analyse.overlap < 0 || pipe->analyse.overlapv < 0 || pipe->analyse.overlap > pipe->analyse.blksize / 2 ||
        pipe->analyse.overlapv > pipe->analyse.blksizev / 2) {
        mcd_set_err(errbuf, errbuf_sz, "analyse: overlap (%d x %d) must be in [0, blksize/2]", pipe->analyse.overlap,
                    pipe->analyse.overlapv);
        return EB_ErrorBadParameter;
    }
    int32_t prev_bx = pipe->analyse.blksize;
    int32_t prev_by = pipe->analyse.blksizev;
    for (uint32_t i = 0; i < pipe->num_recalc; ++i) {
        const McdRecalcCfg* r = &pipe->recalc[i];
        if (!mcd_valid_blkpair(r->blksize, r->blksizev)) {
            mcd_set_err(errbuf, errbuf_sz,
                        "recalc[%u]: blksize (%d x %d) must be 4x4, 8x4, 8x8, 16x2, 16x8, 16x16, 32x16, 32x32, "
                        "64x32, 64x64, 128x64, or 128x128",
                        i, r->blksize, r->blksizev);
            return EB_ErrorBadParameter;
        }
        if (r->blksize == 16 && r->blksizev == 2 && r->satd) {
            mcd_set_err(errbuf, errbuf_sz, "recalc[%u]: satd/dct cannot work with 16x2 blocks", i);
            return EB_ErrorBadParameter;
        }
        if (!pipe->super_search.chroma && r->chroma) {
            mcd_set_err(errbuf, errbuf_sz, "recalc[%u]: chroma=1 requires super chroma=1", i);
            return EB_ErrorBadParameter;
        }
        if (r->blksize > prev_bx || r->blksizev > prev_by) {
            mcd_set_err(errbuf, errbuf_sz, "recalc[%u]: blksize (%d x %d) cannot exceed previous stage (%d x %d)", i,
                        r->blksize, r->blksizev, prev_bx, prev_by);
            return EB_ErrorBadParameter;
        }
        if (r->overlap < 0 || r->overlapv < 0 || r->overlap > r->blksize / 2 || r->overlapv > r->blksizev / 2) {
            mcd_set_err(errbuf, errbuf_sz, "recalc[%u]: overlap (%d x %d) must be in [0, blksize/2]", i, r->overlap,
                        r->overlapv);
            return EB_ErrorBadParameter;
        }
        prev_bx = r->blksize;
        prev_by = r->blksizev;
    }
    if (pipe->degrain.tr < 1 || pipe->degrain.tr > MCD_MAX_TR) {
        mcd_set_err(errbuf, errbuf_sz, "degrain: tr (%u) must be in [1, %d]", pipe->degrain.tr, MCD_MAX_TR);
        return EB_ErrorBadParameter;
    }
    return EB_ErrorNone;
}

EbErrorType svt_mcd_pipeline_validate_format(const McdPipelineConfig* pipe, uint32_t x_ss, uint32_t y_ss, char* errbuf,
                                             size_t errbuf_sz) {
    if (!pipe) {
        return EB_ErrorBadParameter;
    }
    if (x_ss == 0 && y_ss == 0) {
        return EB_ErrorNone;
    }
    const int32_t x_mask = (1 << x_ss) - 1;
    const int32_t y_mask = (1 << y_ss) - 1;
    if ((pipe->super_search.hpad & x_mask) != 0 || (pipe->super_search.vpad & y_mask) != 0) {
        mcd_set_err(errbuf, errbuf_sz, "super: pad (%d x %d) is incompatible with chroma subsampling (%ux%u)",
                    pipe->super_search.hpad, pipe->super_search.vpad, 1u << x_ss, 1u << y_ss);
        return EB_ErrorBadParameter;
    }
    if ((pipe->super_comp.hpad & x_mask) != 0 || (pipe->super_comp.vpad & y_mask) != 0) {
        mcd_set_err(errbuf, errbuf_sz, "super_comp: pad (%d x %d) is incompatible with chroma subsampling (%ux%u)",
                    pipe->super_comp.hpad, pipe->super_comp.vpad, 1u << x_ss, 1u << y_ss);
        return EB_ErrorBadParameter;
    }
    if ((pipe->analyse.overlap & x_mask) != 0 || (pipe->analyse.overlapv & y_mask) != 0) {
        mcd_set_err(errbuf, errbuf_sz, "analyse: overlap (%d x %d) is incompatible with chroma subsampling (%ux%u)",
                    pipe->analyse.overlap, pipe->analyse.overlapv, 1u << x_ss, 1u << y_ss);
        return EB_ErrorBadParameter;
    }
    for (uint32_t i = 0; i < pipe->num_recalc; ++i) {
        const McdRecalcCfg* r = &pipe->recalc[i];
        if ((r->overlap & x_mask) != 0 || (r->overlapv & y_mask) != 0) {
            mcd_set_err(errbuf, errbuf_sz,
                        "recalc[%u]: overlap (%d x %d) is incompatible with chroma subsampling (%ux%u)", i,
                        r->overlap, r->overlapv, 1u << x_ss, 1u << y_ss);
            return EB_ErrorBadParameter;
        }
    }
    return EB_ErrorNone;
}

EbErrorType svt_mcd_chain_parse(const char* chain, McdPipelineConfig* pipe, char* errbuf, size_t errbuf_sz) {
    if (!chain || !pipe) {
        return EB_ErrorBadParameter;
    }
    bool        recalc_reset = false;
    const char* p            = mcd_skip_ws(chain);

    while (*p) {
        const char* semi = strchr(p, ';');
        size_t      len  = semi ? (size_t)(semi - p) : strlen(p);
        len              = mcd_trim_len(p, len);
        if (len == 0) {
            if (!semi) {
                break;
            }
            p = mcd_skip_ws(semi + 1);
            continue;
        }

        char stage[768];
        if (len >= sizeof(stage)) {
            mcd_set_err(errbuf, errbuf_sz, "stage specification too long");
            return EB_ErrorBadParameter;
        }
        memcpy(stage, p, len);
        stage[len] = '\0';

        const char* lparen = strchr(stage, '(');
        const char* eq     = strchr(stage, '=');
        if (eq && (!lparen || eq < lparen)) {
            size_t klen = mcd_trim_len(stage, (size_t)(eq - stage));
            char   bname[32];
            if (klen == 0 || klen >= sizeof(bname)) {
                mcd_set_err(errbuf, errbuf_sz, "invalid branch name in '%s'", stage);
                return EB_ErrorBadParameter;
            }
            memcpy(bname, stage, klen);
            bname[klen]     = '\0';
            const char* rhs = mcd_skip_ws(eq + 1);
            EbErrorType rc  = EB_ErrorNone;
            if (mcd_streq_ci(bname, "pre")) {
                rc = mcd_parse_branch(rhs, &pipe->pre, errbuf, errbuf_sz);
            } else if (mcd_streq_ci(bname, "search")) {
                rc = mcd_parse_branch(rhs, &pipe->search, errbuf, errbuf_sz);
            } else if (mcd_streq_ci(bname, "comp")) {
                rc = mcd_parse_branch(rhs, &pipe->comp, errbuf, errbuf_sz);
            } else {
                mcd_set_err(errbuf, errbuf_sz, "unknown branch '%s' (expected pre, search, or comp)", bname);
                return EB_ErrorBadParameter;
            }
            if (rc != EB_ErrorNone) {
                return rc;
            }
        } else {
            char name[32];
            char args[704];
            args[0] = '\0';
            if (lparen) {
                const char* rparen = strrchr(stage, ')');
                if (!rparen || *mcd_skip_ws(rparen + 1) != '\0') {
                    mcd_set_err(errbuf, errbuf_sz, "malformed stage '%s'", stage);
                    return EB_ErrorBadParameter;
                }
                size_t nlen = mcd_trim_len(stage, (size_t)(lparen - stage));
                if (nlen == 0 || nlen >= sizeof(name)) {
                    mcd_set_err(errbuf, errbuf_sz, "invalid stage name in '%s'", stage);
                    return EB_ErrorBadParameter;
                }
                memcpy(name, stage, nlen);
                name[nlen] = '\0';
                size_t alen = (size_t)(rparen - (lparen + 1));
                if (alen >= sizeof(args)) {
                    mcd_set_err(errbuf, errbuf_sz, "stage arguments too long in '%s'", stage);
                    return EB_ErrorBadParameter;
                }
                memcpy(args, lparen + 1, alen);
                args[alen] = '\0';
            } else {
                size_t nlen = mcd_trim_len(stage, strlen(stage));
                if (nlen == 0 || nlen >= sizeof(name)) {
                    mcd_set_err(errbuf, errbuf_sz, "invalid stage '%s'", stage);
                    return EB_ErrorBadParameter;
                }
                memcpy(name, stage, nlen);
                name[nlen] = '\0';
            }

            EbErrorType rc = EB_ErrorNone;
            if (mcd_streq_ci(name, "super")) {
                rc = mcd_parse_kv_list(args, mcd_kv_super, &pipe->super_search, errbuf, errbuf_sz);
                if (rc == EB_ErrorNone && !pipe->super_comp_explicit) {
                    pipe->super_comp = pipe->super_search;
                }
            } else if (mcd_streq_ci(name, "super_comp") || mcd_streq_ci(name, "supersharp")) {
                pipe->super_comp_explicit = true;
                rc = mcd_parse_kv_list(args, mcd_kv_super, &pipe->super_comp, errbuf, errbuf_sz);
            } else if (mcd_streq_ci(name, "analyse") || mcd_streq_ci(name, "analyze")) {
                rc = mcd_parse_kv_list(args, mcd_kv_analyse, &pipe->analyse, errbuf, errbuf_sz);
            } else if (mcd_streq_ci(name, "recalc") || mcd_streq_ci(name, "recalculate")) {
                if (!recalc_reset) {
                    pipe->num_recalc = 0;
                    recalc_reset     = true;
                }
                if (mcd_streq_ci(mcd_skip_ws(args), "none") || mcd_streq_ci(mcd_skip_ws(args), "off")) {
                    pipe->num_recalc = 0;
                } else {
                    if (pipe->num_recalc >= MCD_MAX_RECALC) {
                        mcd_set_err(errbuf, errbuf_sz, "too many recalc stages (max %d)", MCD_MAX_RECALC);
                        return EB_ErrorBadParameter;
                    }
                    McdRecalcCfg* r = &pipe->recalc[pipe->num_recalc];
                    mcd_recalc_defaults(r);
                    int32_t prev_bx = (pipe->num_recalc == 0) ? pipe->analyse.blksize
                                                              : pipe->recalc[pipe->num_recalc - 1].blksize;
                    int32_t prev_by = (pipe->num_recalc == 0) ? pipe->analyse.blksizev
                                                              : pipe->recalc[pipe->num_recalc - 1].blksizev;
                    r->blksize      = (prev_bx >= 8) ? (prev_bx / 2) : prev_bx;
                    r->blksizev     = (prev_by >= 8) ? (prev_by / 2) : prev_by;
                    r->overlap      = r->blksize / 2;
                    r->overlapv     = r->blksizev / 2;
                    rc              = mcd_parse_kv_list(args, mcd_kv_recalc, r, errbuf, errbuf_sz);
                    if (rc == EB_ErrorNone) {
                        ++pipe->num_recalc;
                    }
                }
            } else if (mcd_streq_ci(name, "degrain")) {
                rc = mcd_parse_kv_list(args, mcd_kv_degrain, &pipe->degrain, errbuf, errbuf_sz);
            } else {
                mcd_set_err(errbuf, errbuf_sz,
                            "unknown stage '%s' (expected pre=, search=, comp=, super, super_comp, analyse, recalc, "
                            "degrain)",
                            name);
                return EB_ErrorBadParameter;
            }
            if (rc != EB_ErrorNone) {
                return rc;
            }
        }

        if (!semi) {
            break;
        }
        p = mcd_skip_ws(semi + 1);
    }

    return mcd_validate_pipeline(pipe, errbuf, errbuf_sz);
}

EbErrorType svt_mcd_pipeline_resolve(const EbSvtAv1EncConfiguration* cfg, McdPipelineConfig* out, char* errbuf,
                                     size_t errbuf_sz) {
    if (!cfg || !out) {
        return EB_ErrorBadParameter;
    }
    svt_mcd_pipeline_set_defaults(out);
    out->degrain.full_range = (cfg->color_range == EB_CR_FULL_RANGE);

    const bool has_chain = cfg->mc_denoise_chain && cfg->mc_denoise_chain[0] != '\0';

    if (!has_chain) {
        // flat-flag default mirrors vs-jetpack mc_degrain(prefilter=dfttest) + MVToolsPreset.HQ_SAD
        if (cfg->mc_denoise_prefilter != 0) {
            McdSpatialFilterSpec* f = &out->search.filters[0];
            f->kind                 = MCD_FILT_DFTTEST;
            mcd_dft_defaults(&f->u.dft);
            f->u.dft.sosize           = 8; // step=8 preserves 50% Hann Partition of Unity with 4x fewer 2D FFTs
            f->u.dft.plane_mask       = 0x1u; // luma-only search prefilter
            f->u.dft.mask             = true;
            f->u.dft.legacy_sigma_pct = 0u;
            // vs-jetpack dfttest slocation profile
            f->u.dft.sloc_count   = 3;
            f->u.dft.sloc_freq[0] = 0.0f;
            f->u.dft.sloc_val[0]  = 4.0f;
            f->u.dft.sloc_freq[1] = 0.2f;
            f->u.dft.sloc_val[1]  = 9.0f;
            f->u.dft.sloc_freq[2] = 1.0f;
            f->u.dft.sloc_val[2]  = 15.0f;
            out->search.count = 1;
        } else {
            // vs-jetpack MVToolsPreset.HQ_SAD default search_clip=prefilter_to_full_range when prefilter=None
            McdSpatialFilterSpec* f = &out->search.filters[0];
            f->kind                 = MCD_FILT_FULLRANGE;
            mcd_fullrange_defaults(&f->u.fullrange);
            out->search.count = 1;
        }
        out->analyse.blksize     = (int32_t)(cfg->mc_denoise_blksize ? cfg->mc_denoise_blksize : 16);
        out->analyse.blksizev    = out->analyse.blksize;
        out->analyse.overlap     = out->analyse.blksize / 2;
        out->analyse.overlapv    = out->analyse.overlap;
        out->analyse.satd        = true;
        out->analyse.mvlambda    = 100;
        out->super_search.hpad   = out->analyse.blksize;
        out->super_search.vpad   = out->analyse.blksizev;
        out->super_comp          = out->super_search;

        // one recalc pass (mc_degrain refine=1, HQ_SAD); blksize=4 skips recalc because
        // vs-jetpack refine_blksize(4) -> (2, 2) is invalid in mvu.Recalculate (only refine=0 works)
        if (out->analyse.blksize >= 8) {
            out->num_recalc = 1;
            mcd_recalc_defaults(&out->recalc[0]);
            out->recalc[0].blksize  = out->analyse.blksize / 2;
            out->recalc[0].blksizev = out->recalc[0].blksize;
            out->recalc[0].overlap  = out->recalc[0].blksize / 2;
            out->recalc[0].overlapv = out->recalc[0].overlap;
            out->recalc[0].thsad    = (int32_t)((cfg->mc_denoise_thsad / 2u) +
                                                ((cfg->mc_denoise_thsad % 4u) == 3u ? 1u : 0u));
            out->recalc[0].satd     = true;
            out->recalc[0].mvlambda = 100;
        } else {
            out->num_recalc = 0;
        }

        out->degrain.tr        = (uint8_t)(cfg->mc_denoise_tr ? cfg->mc_denoise_tr : 1);
        out->degrain.thsad[0]  = (int32_t)cfg->mc_denoise_thsad;
        out->degrain.thsad[1]  = (int32_t)cfg->mc_denoise_thsad;
        out->degrain.thsad[2]  = (int32_t)cfg->mc_denoise_thsad;
        out->degrain.thsad2[0] = out->degrain.thsad[0];
        out->degrain.thsad2[1] = out->degrain.thsad[1];
        out->degrain.thsad2[2] = out->degrain.thsad[2];
        out->degrain.has_thsad2 = false;
        out->degrain.plane_mask = 0x7u;
        out->degrain.thscd1     = 400;
        out->degrain.thscd2     = 51.0f;
        for (int i = 0; i < 3; ++i) {
            out->degrain.limit[i]     = cfg->mc_denoise_limit;
            out->degrain.has_limit[i] = (cfg->mc_denoise_limit > 0.0f && cfg->mc_denoise_limit < 255.0f);
        }
    }

    if (has_chain) {
        EbErrorType rc = svt_mcd_chain_parse(cfg->mc_denoise_chain, out, errbuf, errbuf_sz);
        if (rc != EB_ErrorNone) {
            return rc;
        }
    }

    if (cfg->mc_denoise_comp_sharp < 0.0f || cfg->mc_denoise_comp_sharp > 1.0f ||
        !isfinite(cfg->mc_denoise_comp_sharp)) {
        mcd_set_err(errbuf, errbuf_sz, "mc-denoise-comp-sharp %.3f must be in [0.0, 1.0]", cfg->mc_denoise_comp_sharp);
        return EB_ErrorBadParameter;
    }
    if (cfg->mc_denoise_comp_sharp > 0.0f && out->comp.count == 0) {
        McdSpatialFilterSpec* f = &out->comp.filters[0];
        f->kind                 = MCD_FILT_CAS;
        mcd_cas_defaults(&f->u.cas);
        f->u.cas.sharpness = cfg->mc_denoise_comp_sharp;
        out->comp.count    = 1;
    }

    return mcd_validate_pipeline(out, errbuf, errbuf_sz);
}
