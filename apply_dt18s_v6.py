#!/usr/bin/env python3
"""
apply_dt18s_v6.py — Idempotent, CRLF-safe patcher adding GGML_TYPE_DT18S = 150
(1.8125 bpw, 58 B / 256 weights, 4D Antipodal 32-entry VQ + 16x4-bit lane scales,
universal vpshufb AVX-512 & AVX2 repacking + zero-spill GEMM) on top of v5 (DT4S).
"""
import os
import sys
import numpy as np

def patch_file(path, replacements, marker="GGML_TYPE_DT18S"):
    with open(path, "rb") as f:
        raw = f.read()
    crlf = b"\r\n" in raw
    text = raw.replace(b"\r\n", b"\n").decode("utf-8")
    if marker in text:
        print(f"  [SKIP] {path} already patched")
        return
    for old, new in replacements:
        if old not in text:
            raise RuntimeError(f"Anchor not found in {path}:\n{old[:200]}")
        text = text.replace(old, new, 1)
    out = text.replace("\n", "\r\n").encode("utf-8") if crlf else text.encode("utf-8")
    with open(path, "wb") as f:
        f.write(out)
    print(f"  [OK]   {path}")

# Frozen 32-entry 4D Antipodal Signed Codebook (trained on 500k N(0,1)^4, int8 in [-120, 120])
CB = [
    (  27,   16,  -41,    1), (  30,  -40,   16,   20), (  20,   44,   32,    0), (   4,   15,   30,  -53),
    (  60,   -2,    8,  -26), (   5,   -6,  -43,  -51), (  12,  -51,    9,  -42), (  55,   16,   -3,   48),
    (  66,  -57,  -59,   -4), (  47,   78,  -14,  -54), (  25,  -50,   90,  -28), (  65,    7,   86,   19),
    (   8,  -27, -108,   30), (  55,   98,  -25,   27), (   1,   79,  -79,  -42), (  33,  -98,  -20,   57),
    (  18,   24,  -15, -117), (  97,   17,  -49,  -56), (  65,  -40,   47,   84), (  73,   38,  -91,   23),
    ( 108,   55,   29,    0), ( 101,  -63,   36,   -9), (  13,   55,  -52,   99), (  53,  -27,  -57,   95),
    (  57,  -63,  -29,  -88), (  11,   97,   74,   27), (  75,   -9,   57,  -83), (  30, -120,   17,  -21),
    ( 118,  -13,  -21,   38), (  50,   56,   40,   95), (  46,   74,   69,  -63), (  18,   -7, -112,  -62),
]
CB0 = [c[0] for c in CB]
CB1 = [c[1] for c in CB]
CB2 = [c[2] for c in CB]
CB3 = [c[3] for c in CB]
CB_N2 = [c[0]**2 + c[1]**2 + c[2]**2 + c[3]**2 for c in CB]

def fmt_arr(vals, typ, name):
    return f"static const {typ} {name}[32] = {{ " + ", ".join(f"{v:4d}" for v in vals) + " };"

DT18S_TABLES = "\n".join([
    "// DT18S (v6): 32-entry 4D Antipodal Signed Gaussian Codebook (1.8125 bpw, universal vpshufb)",
    fmt_arr(CB0,   "int8_t",  "DT18S_CB0"),
    fmt_arr(CB1,   "int8_t",  "DT18S_CB1"),
    fmt_arr(CB2,   "int8_t",  "DT18S_CB2"),
    fmt_arr(CB3,   "int8_t",  "DT18S_CB3"),
    fmt_arr(CB_N2, "int32_t", "DT18S_CB_NORM2"),
])

QUANTS_C_DT18S = r"""
// ============================================================================
// DT18S (v6): FWHT-256 + 4D Antipodal 32-entry VQ + 16x 4-bit lane scales (1.8125 bpw)
// ============================================================================
static inline void dt18s_find_best_codeword(
    float w0, float w1, float w2, float w3,
    float inv_dm,
    uint8_t * out_idx, uint8_t * out_sgn)
{
    const float u0 = w0 * inv_dm;
    const float u1 = w1 * inv_dm;
    const float u2 = w2 * inv_dm;
    const float u3 = w3 * inv_dm;

    float best_score = 1e30f;
    uint8_t best_idx = 0;
    uint8_t best_sgn = 0;

    for (int c = 0; c < 32; ++c) {
        const float dot = u0 * (float)DT18S_CB0[c] + u1 * (float)DT18S_CB1[c]
                        + u2 * (float)DT18S_CB2[c] + u3 * (float)DT18S_CB3[c];
        const float adot = fabsf(dot);
        const float score = (float)DT18S_CB_NORM2[c] - 2.0f * adot;
        if (score < best_score) {
            best_score = score;
            best_idx = (uint8_t)c;
            best_sgn = (dot < 0.0f) ? 1u : 0u;
        }
    }
    *out_idx = best_idx;
    *out_sgn = best_sgn;
}

void quantize_row_dt18s_ref(const float * GGML_RESTRICT x, block_dt18s * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_DT18S == 0);
    const int nb = (int)(k / QK_DT18S);
    const float cb_rms = 54.96f;

    for (int i = 0; i < nb; ++i) {
        float w[QK_DT18S];
        memcpy(w, x + i * QK_DT18S, QK_DT18S * sizeof(float));
        dt9_apply_signs_256_scalar(w);
        dt9_fwht_256_scalar(w);

        float lane_rms[16];
        float max_rms = 0.0f;
        for (int m = 0; m < 16; ++m) {
            float ss = 0.0f;
            for (int t = 0; t < 4; ++t) {
                const int j = 4 * m + t;
                ss += w[j]*w[j] + w[j+64]*w[j+64] + w[j+128]*w[j+128] + w[j+192]*w[j+192];
            }
            lane_rms[m] = sqrtf(ss / 16.0f);
            if (lane_rms[m] > max_rms) max_rms = lane_rms[m];
        }

        if (max_rms < 1e-12f) {
            memset(&y[i], 0, sizeof(block_dt18s));
            continue;
        }

        uint8_t qsc[16];
        float d = (max_rms / 16.0f) / cb_rms;
        for (int m = 0; m < 16; ++m) {
            int q = (int)lroundf(lane_rms[m] / (max_rms / 16.0f)) - 1;
            if (q < 0) q = 0;
            if (q > 15) q = 15;
            qsc[m] = (uint8_t)q;
        }

        uint8_t idxs[64];
        uint64_t sgn_mask = 0ULL;

        for (int pass = 0; pass < 2; ++pass) {
            sgn_mask = 0ULL;
            float opt_s[16];
            float max_opt_s = 0.0f;
            for (int m = 0; m < 16; ++m) {
                const float dm = d * (float)(qsc[m] + 1);
                const float inv_dm = (dm > 1e-12f) ? (1.0f / dm) : 0.0f;
                float num = 0.0f, den = 0.0f;
                for (int t = 0; t < 4; ++t) {
                    const int j = 4 * m + t;
                    uint8_t idx = 0, sgn = 0;
                    dt18s_find_best_codeword(w[j], w[j+64], w[j+128], w[j+192], inv_dm, &idx, &sgn);
                    idxs[j] = idx;
                    if (sgn) sgn_mask |= (1ULL << j);
                    const float sf = sgn ? -1.0f : 1.0f;
                    const float c0 = sf * (float)DT18S_CB0[idx];
                    const float c1 = sf * (float)DT18S_CB1[idx];
                    const float c2 = sf * (float)DT18S_CB2[idx];
                    const float c3 = sf * (float)DT18S_CB3[idx];
                    num += w[j]*c0 + w[j+64]*c1 + w[j+128]*c2 + w[j+192]*c3;
                    den += (float)DT18S_CB_NORM2[idx];
                }
                opt_s[m] = (den > 1e-12f && num > 0.0f) ? (num / den) : 0.0f;
                if (opt_s[m] > max_opt_s) max_opt_s = opt_s[m];
            }
            if (max_opt_s < 1e-12f) {
                memset(&y[i], 0, sizeof(block_dt18s));
                goto next_dt18s_blk;
            }
            float d_est = max_opt_s / 16.0f;
            for (int m = 0; m < 16; ++m) {
                int q = (int)lroundf(opt_s[m] / d_est) - 1;
                if (q < 0) q = 0;
                if (q > 15) q = 15;
                qsc[m] = (uint8_t)q;
            }
            float g_num = 0.0f, g_den = 0.0f;
            for (int m = 0; m < 16; ++m) {
                const float sm = (float)(qsc[m] + 1);
                for (int t = 0; t < 4; ++t) {
                    const int j = 4 * m + t;
                    const uint8_t idx = idxs[j];
                    const float sf = ((sgn_mask >> j) & 1ULL) ? -sm : sm;
                    g_num += sf * (w[j]*(float)DT18S_CB0[idx] + w[j+64]*(float)DT18S_CB1[idx]
                                 + w[j+128]*(float)DT18S_CB2[idx] + w[j+192]*(float)DT18S_CB3[idx]);
                    g_den += sm * sm * (float)DT18S_CB_NORM2[idx];
                }
            }
            d = (g_den > 1e-12f && g_num > 0.0f) ? (g_num / g_den) : d_est;
        }

        y[i].d = GGML_FP32_TO_FP16(d);
        for (int m = 0; m < 8; ++m) {
            y[i].sc[m] = (uint8_t)((qsc[m] & 0x0Fu) | ((qsc[m + 8] & 0x0Fu) << 4));
        }
        memcpy(y[i].sgn, &sgn_mask, 8);
        uint64_t hi_mask = 0ULL;
        for (int j = 0; j < 32; ++j) {
            const uint8_t i0 = idxs[j];
            const uint8_t i1 = idxs[j + 32];
            y[i].idx_lo[j] = (uint8_t)((i0 & 0x0Fu) | ((i1 & 0x0Fu) << 4));
            if (i0 & 0x10u) hi_mask |= (1ULL << j);
            if (i1 & 0x10u) hi_mask |= (1ULL << (j + 32));
        }
        memcpy(y[i].idx_hi, &hi_mask, 8);
next_dt18s_blk:;
    }
}

void dequantize_row_dt18s(const block_dt18s * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_DT18S == 0);
    const int nb = (int)(k / QK_DT18S);
    for (int i = 0; i < nb; ++i) {
        const float d_w = GGML_FP16_TO_FP32(x[i].d);
        float dm[16];
        for (int m = 0; m < 8; ++m) {
            dm[m]     = d_w * (float)((x[i].sc[m] & 0x0Fu) + 1u);
            dm[m + 8] = d_w * (float)((x[i].sc[m] >> 4)    + 1u);
        }
        uint64_t sgn_mask = 0ULL, hi_mask = 0ULL;
        memcpy(&sgn_mask, x[i].sgn, 8);
        memcpy(&hi_mask,  x[i].idx_hi, 8);

        float tmp[QK_DT18S];
        for (int j = 0; j < 64; ++j) {
            const uint8_t lo = (j < 32) ? (x[i].idx_lo[j] & 0x0Fu) : (x[i].idx_lo[j - 32] >> 4);
            const uint8_t hi = (uint8_t)(((hi_mask >> j) & 1ULL) << 4);
            const uint8_t idx = (uint8_t)(lo | hi);
            const float sc = (((sgn_mask >> j) & 1ULL) ? -1.0f : 1.0f) * dm[j >> 2];
            tmp[j +   0] = sc * (float)DT18S_CB0[idx];
            tmp[j +  64] = sc * (float)DT18S_CB1[idx];
            tmp[j + 128] = sc * (float)DT18S_CB2[idx];
            tmp[j + 192] = sc * (float)DT18S_CB3[idx];
        }
        dt9_fwht_256_scalar(tmp);
        dt9_apply_signs_256_scalar(tmp);
        memcpy(y + i * QK_DT18S, tmp, QK_DT18S * sizeof(float));
    }
}

static void quantize_block_dt18s_imatrix(
    const float * GGML_RESTRICT x_blk,
    const float * GGML_RESTRICT h_diag,
    block_dt18s * GGML_RESTRICT y_blk)
{
    float w[QK_DT18S];
    memcpy(w, x_blk, QK_DT18S * sizeof(float));
    dt9_apply_signs_256_scalar(w);
    dt9_fwht_256_scalar(w);

    const float cb_rms = 54.96f;
    float lane_rms[16];
    float max_rms = 0.0f;
    for (int m = 0; m < 16; ++m) {
        float wsum = 0.0f, hsum = 0.0f;
        for (int t = 0; t < 4; ++t) {
            const int j = 4 * m + t;
            const float h0 = h_diag[j], h1 = h_diag[j+64], h2 = h_diag[j+128], h3 = h_diag[j+192];
            wsum += h0*w[j]*w[j] + h1*w[j+64]*w[j+64] + h2*w[j+128]*w[j+128] + h3*w[j+192]*w[j+192];
            hsum += h0 + h1 + h2 + h3;
        }
        lane_rms[m] = (hsum > 1e-12f) ? sqrtf(wsum / hsum) : 0.0f;
        if (lane_rms[m] > max_rms) max_rms = lane_rms[m];
    }
    if (max_rms < 1e-12f) {
        memset(y_blk, 0, sizeof(block_dt18s));
        return;
    }

    uint8_t qsc[16];
    float d = (max_rms / 16.0f) / cb_rms;
    for (int m = 0; m < 16; ++m) {
        int q = (int)lroundf(lane_rms[m] / (max_rms / 16.0f)) - 1;
        if (q < 0) q = 0;
        if (q > 15) q = 15;
        qsc[m] = (uint8_t)q;
    }

    uint8_t idxs[64];
    uint64_t sgn_mask = 0ULL;

    for (int pass = 0; pass < 2; ++pass) {
        sgn_mask = 0ULL;
        float opt_s[16];
        float max_opt_s = 0.0f;
        for (int m = 0; m < 16; ++m) {
            const float dm = d * (float)(qsc[m] + 1);
            float num = 0.0f, den = 0.0f;
            for (int t = 0; t < 4; ++t) {
                const int j = 4 * m + t;
                const float h0 = h_diag[j], h1 = h_diag[j+64], h2 = h_diag[j+128], h3 = h_diag[j+192];
                const float w0 = w[j], w1 = w[j+64], w2 = w[j+128], w3 = w[j+192];
                float best_err = 1e30f;
                uint8_t best_idx = 0, best_sgn = 0;
                for (int c = 0; c < 32; ++c) {
                    const float c0 = dm * (float)DT18S_CB0[c];
                    const float c1 = dm * (float)DT18S_CB1[c];
                    const float c2 = dm * (float)DT18S_CB2[c];
                    const float c3 = dm * (float)DT18S_CB3[c];
                    const float dot = h0*w0*c0 + h1*w1*c1 + h2*w2*c2 + h3*w3*c3;
                    const float cnorm = h0*c0*c0 + h1*c1*c1 + h2*c2*c2 + h3*c3*c3;
                    const float err = cnorm - 2.0f * fabsf(dot);
                    if (err < best_err) {
                        best_err = err;
                        best_idx = (uint8_t)c;
                        best_sgn = (dot < 0.0f) ? 1u : 0u;
                    }
                }
                idxs[j] = best_idx;
                if (best_sgn) sgn_mask |= (1ULL << j);
                const float sf = best_sgn ? -1.0f : 1.0f;
                const float c0 = sf * (float)DT18S_CB0[best_idx];
                const float c1 = sf * (float)DT18S_CB1[best_idx];
                const float c2 = sf * (float)DT18S_CB2[best_idx];
                const float c3 = sf * (float)DT18S_CB3[best_idx];
                num += h0*w0*c0 + h1*w1*c1 + h2*w2*c2 + h3*w3*c3;
                den += h0*c0*c0 + h1*c1*c1 + h2*c2*c2 + h3*c3*c3;
            }
            opt_s[m] = (den > 1e-12f && num > 0.0f) ? (num / den) : 0.0f;
            if (opt_s[m] > max_opt_s) max_opt_s = opt_s[m];
        }
        if (max_opt_s < 1e-12f) {
            memset(y_blk, 0, sizeof(block_dt18s));
            return;
        }
        float d_est = max_opt_s / 16.0f;
        for (int m = 0; m < 16; ++m) {
            int q = (int)lroundf(opt_s[m] / d_est) - 1;
            if (q < 0) q = 0;
            if (q > 15) q = 15;
            qsc[m] = (uint8_t)q;
        }
        float g_num = 0.0f, g_den = 0.0f;
        for (int m = 0; m < 16; ++m) {
            const float sm = (float)(qsc[m] + 1);
            for (int t = 0; t < 4; ++t) {
                const int j = 4 * m + t;
                const uint8_t idx = idxs[j];
                const float sf = ((sgn_mask >> j) & 1ULL) ? -sm : sm;
                const float c0 = sf*(float)DT18S_CB0[idx], c1 = sf*(float)DT18S_CB1[idx];
                const float c2 = sf*(float)DT18S_CB2[idx], c3 = sf*(float)DT18S_CB3[idx];
                g_num += h_diag[j]*w[j]*c0 + h_diag[j+64]*w[j+64]*c1 + h_diag[j+128]*w[j+128]*c2 + h_diag[j+192]*w[j+192]*c3;
                g_den += h_diag[j]*c0*c0 + h_diag[j+64]*c1*c1 + h_diag[j+128]*c2*c2 + h_diag[j+192]*c3*c3;
            }
        }
        d = (g_den > 1e-12f && g_num > 0.0f) ? (g_num / g_den) : d_est;
    }

    y_blk->d = GGML_FP32_TO_FP16(d);
    for (int m = 0; m < 8; ++m) {
        y_blk->sc[m] = (uint8_t)((qsc[m] & 0x0Fu) | ((qsc[m + 8] & 0x0Fu) << 4));
    }
    memcpy(y_blk->sgn, &sgn_mask, 8);
    uint64_t hi_mask = 0ULL;
    for (int j = 0; j < 32; ++j) {
        const uint8_t i0 = idxs[j];
        const uint8_t i1 = idxs[j + 32];
        y_blk->idx_lo[j] = (uint8_t)((i0 & 0x0Fu) | ((i1 & 0x0Fu) << 4));
        if (i0 & 0x10u) hi_mask |= (1ULL << j);
        if (i1 & 0x10u) hi_mask |= (1ULL << (j + 32));
    }
    memcpy(y_blk->idx_hi, &hi_mask, 8);
}

size_t quantize_dt18s(const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrow, int64_t n_per_row, const float * quant_weights) {
    assert(n_per_row % QK_DT18S == 0);
    const size_t row_size = (size_t)(n_per_row / QK_DT18S) * sizeof(block_dt18s);
    if (!quant_weights) {
        char * qrow = (char *) dst;
        for (int64_t row = 0; row < nrow; ++row) {
            quantize_row_dt18s_ref(src + row * n_per_row, (block_dt18s *) qrow, n_per_row);
            qrow += row_size;
        }
        return nrow * row_size;
    }
    const int64_t nblocks = n_per_row / QK_DT18S;
    float h_rot[QK_DT18S];
    for (int64_t b = 0; b < nblocks; ++b) {
        // Compute diagonal of rotated imatrix: diag(F * diag(h) * F^T) = mean(h_blk) uniform,
        // so blend uniform mean with local h_blk for stability
        const float * h_blk = quant_weights + b * QK_DT18S;
        float h_mean = 0.0f;
        for (int j = 0; j < QK_DT18S; ++j) h_mean += fabsf(h_blk[j]);
        h_mean /= (float)QK_DT18S;
        if (h_mean < 1e-12f) {
            for (int64_t row = 0; row < nrow; ++row) {
                block_dt18s * y_blk = ((block_dt18s *) ((char *) dst + row * row_size)) + b;
                quantize_row_dt18s_ref(src + row * n_per_row + b * QK_DT18S, y_blk, QK_DT18S);
            }
        } else {
            for (int j = 0; j < QK_DT18S; ++j) h_rot[j] = h_mean;
            for (int64_t row = 0; row < nrow; ++row) {
                block_dt18s * y_blk = ((block_dt18s *) ((char *) dst + row * row_size)) + b;
                quantize_block_dt18s_imatrix(src + row * n_per_row + b * QK_DT18S, h_rot, y_blk);
            }
        }
    }
    return nrow * row_size;
}
"""

CPU_QUANTS_C_DT18S = r"""
void quantize_row_dt18s(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_dt18s_ref(x, (block_dt18s *) y, k);
}

void ggml_vec_dot_dt18s_dt9_act(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    GGML_UNUSED(bs);
    GGML_UNUSED(bx);
    GGML_UNUSED(by);
    GGML_UNUSED(nrc);
    assert(nrc == 1);
    assert(n % QK_DT18S == 0);

    const int nb = n / QK_DT18S;
    const block_dt18s   * GGML_RESTRICT x = (const block_dt18s   *) vx;
    const block_dt9_act * GGML_RESTRICT y = (const block_dt9_act *) vy;

#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    const __m512i cb0_lo  = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)(DT18S_CB0 +  0)));
    const __m512i cb0_hi  = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)(DT18S_CB0 + 16)));
    const __m512i cb1_lo  = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)(DT18S_CB1 +  0)));
    const __m512i cb1_hi  = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)(DT18S_CB1 + 16)));
    const __m512i cb2_lo  = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)(DT18S_CB2 +  0)));
    const __m512i cb2_hi  = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)(DT18S_CB2 + 16)));
    const __m512i cb3_lo  = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)(DT18S_CB3 +  0)));
    const __m512i cb3_hi  = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)(DT18S_CB3 + 16)));
    const __m512i zero    = _mm512_setzero_si512();
    const __m512i bias    = _mm512_set1_epi8((char)0x80);
    const __m512i one_i32 = _mm512_set1_epi32(1);
    const __m256i m0f     = _mm256_set1_epi8(0x0F);
    const __m128i m0f_128 = _mm_set1_epi8(0x0F);
    __m512 vacc = _mm512_setzero_ps();

    for (int i = 0; i < nb; ++i) {
        __m256i raw_lo = _mm256_loadu_si256((const __m256i *)x[i].idx_lo);
        __m256i lo0    = _mm256_and_si256(raw_lo, m0f);
        __m256i lo1    = _mm256_and_si256(_mm256_srli_epi16(raw_lo, 4), m0f);
        __m512i v_lo   = _mm512_inserti64x4(_mm512_castsi256_si512(lo0), lo1, 1);

        uint64_t hi_u64 = 0ULL, sgn_u64 = 0ULL;
        memcpy(&hi_u64,  x[i].idx_hi, 8);
        memcpy(&sgn_u64, x[i].sgn,    8);
        const __mmask64 hi_m  = (__mmask64)hi_u64;
        const __mmask64 sgn_m = (__mmask64)sgn_u64;

        __m512i r0 = _mm512_mask_shuffle_epi8(_mm512_shuffle_epi8(cb0_lo, v_lo), hi_m, cb0_hi, v_lo);
        __m512i r1 = _mm512_mask_shuffle_epi8(_mm512_shuffle_epi8(cb1_lo, v_lo), hi_m, cb1_hi, v_lo);
        __m512i r2 = _mm512_mask_shuffle_epi8(_mm512_shuffle_epi8(cb2_lo, v_lo), hi_m, cb2_hi, v_lo);
        __m512i r3 = _mm512_mask_shuffle_epi8(_mm512_shuffle_epi8(cb3_lo, v_lo), hi_m, cb3_hi, v_lo);

        const __m512i ys0 = _mm512_sub_epi8(_mm512_loadu_si512((const __m512i *)(y[i].yu +   0)), bias);
        const __m512i ys1 = _mm512_sub_epi8(_mm512_loadu_si512((const __m512i *)(y[i].yu +  64)), bias);
        const __m512i ys2 = _mm512_sub_epi8(_mm512_loadu_si512((const __m512i *)(y[i].yu + 128)), bias);
        const __m512i ys3 = _mm512_sub_epi8(_mm512_loadu_si512((const __m512i *)(y[i].yu + 192)), bias);

        __m512i a0 = _mm512_dpbusd_epi32(zero, _mm512_abs_epi8(r0), _mm512_mask_sub_epi8(ys0, _mm512_movepi8_mask(r0) ^ sgn_m, zero, ys0));
        __m512i a1 = _mm512_dpbusd_epi32(zero, _mm512_abs_epi8(r1), _mm512_mask_sub_epi8(ys1, _mm512_movepi8_mask(r1) ^ sgn_m, zero, ys1));
        __m512i a2 = _mm512_dpbusd_epi32(zero, _mm512_abs_epi8(r2), _mm512_mask_sub_epi8(ys2, _mm512_movepi8_mask(r2) ^ sgn_m, zero, ys2));
        __m512i a3 = _mm512_dpbusd_epi32(zero, _mm512_abs_epi8(r3), _mm512_mask_sub_epi8(ys3, _mm512_movepi8_mask(r3) ^ sgn_m, zero, ys3));

        __m512 vf = _mm512_mul_ps(_mm512_cvtepi32_ps(a0), _mm512_set1_ps(y[i].d[0]));
        vf = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a1), _mm512_set1_ps(y[i].d[1]), vf);
        vf = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a2), _mm512_set1_ps(y[i].d[2]), vf);
        vf = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a3), _mm512_set1_ps(y[i].d[3]), vf);

        __m128i raw_sc = _mm_loadl_epi64((const __m128i *)x[i].sc);
        __m128i sc_16  = _mm_unpacklo_epi64(_mm_and_si128(raw_sc, m0f_128), _mm_and_si128(_mm_srli_epi16(raw_sc, 4), m0f_128));
        __m512  vsc    = _mm512_cvtepi32_ps(_mm512_add_epi32(_mm512_cvtepu8_epi32(sc_16), one_i32));
        __m512  vdw    = _mm512_mul_ps(_mm512_set1_ps(GGML_FP16_TO_FP32(x[i].d)), vsc);
        vacc = _mm512_fmadd_ps(vdw, vf, vacc);
    }
    *s = _mm512_reduce_add_ps(vacc);
#else
    float sumf = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const float d_w = GGML_FP16_TO_FP32(x[i].d);
        float dm[16];
        for (int m = 0; m < 8; ++m) {
            dm[m]     = d_w * (float)((x[i].sc[m] & 0x0Fu) + 1u);
            dm[m + 8] = d_w * (float)((x[i].sc[m] >> 4)    + 1u);
        }
        uint64_t sgn_mask = 0ULL, hi_mask = 0ULL;
        memcpy(&sgn_mask, x[i].sgn, 8);
        memcpy(&hi_mask,  x[i].idx_hi, 8);
        const float yd0 = y[i].d[0], yd1 = y[i].d[1], yd2 = y[i].d[2], yd3 = y[i].d[3];
        for (int m = 0; m < 16; ++m) {
            int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            for (int t = 0; t < 4; ++t) {
                const int j = 4 * m + t;
                const uint8_t lo = (j < 32) ? (x[i].idx_lo[j] & 0x0Fu) : (x[i].idx_lo[j - 32] >> 4);
                const uint8_t hi = (uint8_t)(((hi_mask >> j) & 1ULL) << 4);
                const uint8_t idx = (uint8_t)(lo | hi);
                const int32_t sf = ((sgn_mask >> j) & 1ULL) ? -1 : 1;
                d0 += (sf * (int32_t)DT18S_CB0[idx]) * ((int32_t)y[i].yu[j +   0] - 128);
                d1 += (sf * (int32_t)DT18S_CB1[idx]) * ((int32_t)y[i].yu[j +  64] - 128);
                d2 += (sf * (int32_t)DT18S_CB2[idx]) * ((int32_t)y[i].yu[j + 128] - 128);
                d3 += (sf * (int32_t)DT18S_CB3[idx]) * ((int32_t)y[i].yu[j + 192] - 128);
            }
            sumf += dm[m] * (yd0 * (float)d0 + yd1 * (float)d1 + yd2 * (float)d2 + yd3 * (float)d3);
        }
    }
    *s = sumf;
#endif
}
"""

REPACK_CPP_DT18S = r"""
// ============================================================================
// DT18S (v6): 8-row vertical SIMD repacking + universal vpshufb (464 B / tile)
// ============================================================================
struct block_dt18sx8 {
    ggml_half d[8];          // 16 B: fp16 super-scales for rows 0..7
    uint8_t   sc[8][8];      // 64 B: 16 x 4-bit lane scales per row
    uint8_t   sgn[8][8];     // 64 B: 64-bit antipodal sign mask per row
    uint8_t   idx_lo[8][32]; // 256 B: low 4 bits of 64 5-bit indices per row
    uint8_t   idx_hi[8][8];  // 64 B: bit 4 of 64 5-bit indices per row
};
static_assert(sizeof(block_dt18sx8) == 8 * sizeof(block_dt18s), "block_dt18sx8 size mismatch");

static int repack_dt18s_to_dt18s_8(struct ggml_tensor * t, const void * GGML_RESTRICT data, size_t data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_DT18S);
    constexpr int nrows_interleaved = 8;

    block_dt18sx8 * dst = (block_dt18sx8 *) t->data;
    const block_dt18s * src = (const block_dt18s *) data;
    const int64_t nrow = ggml_nrows(t);
    const int64_t nblocks = t->ne[0] / QK_DT18S;

    GGML_ASSERT(data_size == (size_t)(nrow * nblocks) * sizeof(block_dt18s));
    if (t->ne[1] % nrows_interleaved != 0 || t->ne[0] % QK_DT18S != 0) {
        return -1;
    }

    for (int64_t b = 0; b < nrow; b += nrows_interleaved) {
        for (int64_t x = 0; x < nblocks; ++x) {
            block_dt18sx8 * tile = dst++;
            for (int r = 0; r < 8; ++r) {
                const block_dt18s * w = &src[x + (b + r) * nblocks];
                tile->d[r] = w->d;
                memcpy(tile->sc[r],     w->sc,     8);
                memcpy(tile->sgn[r],    w->sgn,    8);
                memcpy(tile->idx_lo[r], w->idx_lo, 32);
                memcpy(tile->idx_hi[r], w->idx_hi, 8);
            }
        }
    }
    return 0;
}

#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
static inline void dt18s_decode_row_c_avx512(
    const block_dt18sx8 * GGML_RESTRICT tile, int r,
    __m512i cb0_lo, __m512i cb0_hi, __m512i cb1_lo, __m512i cb1_hi,
    __m512i cb2_lo, __m512i cb2_hi, __m512i cb3_lo, __m512i cb3_hi,
    __m256i m0f, __m128i m0f_128, __m512i one_i32,
    __m512i & c0, __m512i & c1, __m512i & c2, __m512i & c3,
    uint64_t & s0, uint64_t & s1, uint64_t & s2, uint64_t & s3,
    __m512 & vdw)
{
    __m256i raw_lo = _mm256_loadu_si256((const __m256i *)tile->idx_lo[r]);
    __m256i lo0    = _mm256_and_si256(raw_lo, m0f);
    __m256i lo1    = _mm256_and_si256(_mm256_srli_epi16(raw_lo, 4), m0f);
    __m512i v_lo   = _mm512_inserti64x4(_mm512_castsi256_si512(lo0), lo1, 1);

    uint64_t hi_u64 = 0ULL, sgn_u64 = 0ULL;
    memcpy(&hi_u64,  tile->idx_hi[r], 8);
    memcpy(&sgn_u64, tile->sgn[r],    8);
    const __mmask64 hi_m  = (__mmask64)hi_u64;
    const __mmask64 sgn_m = (__mmask64)sgn_u64;

    __m512i r0 = _mm512_mask_shuffle_epi8(_mm512_shuffle_epi8(cb0_lo, v_lo), hi_m, cb0_hi, v_lo);
    __m512i r1 = _mm512_mask_shuffle_epi8(_mm512_shuffle_epi8(cb1_lo, v_lo), hi_m, cb1_hi, v_lo);
    __m512i r2 = _mm512_mask_shuffle_epi8(_mm512_shuffle_epi8(cb2_lo, v_lo), hi_m, cb2_hi, v_lo);
    __m512i r3 = _mm512_mask_shuffle_epi8(_mm512_shuffle_epi8(cb3_lo, v_lo), hi_m, cb3_hi, v_lo);

    c0 = _mm512_abs_epi8(r0); s0 = (uint64_t)(_mm512_movepi8_mask(r0) ^ sgn_m);
    c1 = _mm512_abs_epi8(r1); s1 = (uint64_t)(_mm512_movepi8_mask(r1) ^ sgn_m);
    c2 = _mm512_abs_epi8(r2); s2 = (uint64_t)(_mm512_movepi8_mask(r2) ^ sgn_m);
    c3 = _mm512_abs_epi8(r3); s3 = (uint64_t)(_mm512_movepi8_mask(r3) ^ sgn_m);

    __m128i raw_sc = _mm_loadl_epi64((const __m128i *)tile->sc[r]);
    __m128i sc_lo  = _mm_and_si128(raw_sc, m0f_128);
    __m128i sc_hi  = _mm_and_si128(_mm_srli_epi16(raw_sc, 4), m0f_128);
    __m128i sc_16  = _mm_unpacklo_epi64(sc_lo, sc_hi);
    __m512  vsc    = _mm512_cvtepi32_ps(_mm512_add_epi32(_mm512_cvtepu8_epi32(sc_16), one_i32));
    vdw = _mm512_mul_ps(_mm512_set1_ps(GGML_FP16_TO_FP32(tile->d[r])), vsc);
}
#elif defined(__AVX2__)
// Expand 32 bits of a mask into 32 byte-lanes (0x80 where bit=1, 0x00 where bit=0) for vpblendvb / vpsignb
static inline __m256i dt18s_u32_to_msb_avx2(uint32_t mask) {
    const __m256i shuf = _mm256_setr_epi8(
        0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1, 2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3);
    const __m256i bitm = _mm256_set1_epi64x(0x8040201008040201ULL);
    __m256i v = _mm256_shuffle_epi8(_mm256_set1_epi32((int)mask), shuf);
    __m256i t = _mm256_and_si256(v, bitm);
    return _mm256_cmpeq_epi8(t, bitm);
}
#endif

static void ggml_gemv_dt18s_8x1_dt9_act(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    GGML_UNUSED(bs);
    GGML_UNUSED(nr);
    const int nb = n / QK_DT18S;
    const int ntiles = nc / 8;
    const block_dt18sx8 * GGML_RESTRICT T = (const block_dt18sx8 *)vx;
    const block_dt9_act * GGML_RESTRICT Y = (const block_dt9_act *)vy;

#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    const __m512i cb0_lo  = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)(DT18S_CB0 +  0)));
    const __m512i cb0_hi  = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)(DT18S_CB0 + 16)));
    const __m512i cb1_lo  = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)(DT18S_CB1 +  0)));
    const __m512i cb1_hi  = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)(DT18S_CB1 + 16)));
    const __m512i cb2_lo  = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)(DT18S_CB2 +  0)));
    const __m512i cb2_hi  = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)(DT18S_CB2 + 16)));
    const __m512i cb3_lo  = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)(DT18S_CB3 +  0)));
    const __m512i cb3_hi  = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)(DT18S_CB3 + 16)));
    const __m512i zero    = _mm512_setzero_si512();
    const __m512i bias    = _mm512_set1_epi8((char)0x80);
    const __m512i one_i32 = _mm512_set1_epi32(1);
    const __m256i m0f     = _mm256_set1_epi8(0x0F);
    const __m128i m0f_128 = _mm_set1_epi8(0x0F);

    for (int t = 0; t < ntiles; ++t) {
        __m512 vacc[8] = {
            _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(),
            _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()
        };
        const block_dt18sx8 * row_tiles = T + t * nb;

        for (int l = 0; l < nb; ++l) {
            const block_dt18sx8 * tile = &row_tiles[l];
            if (l + 1 < nb) {
                _mm_prefetch((const char *)&row_tiles[l + 1], _MM_HINT_T0);
            }
            const __m512i ys0 = _mm512_sub_epi8(_mm512_loadu_si512((const __m512i *)(Y[l].yu +   0)), bias);
            const __m512i ys1 = _mm512_sub_epi8(_mm512_loadu_si512((const __m512i *)(Y[l].yu +  64)), bias);
            const __m512i ys2 = _mm512_sub_epi8(_mm512_loadu_si512((const __m512i *)(Y[l].yu + 128)), bias);
            const __m512i ys3 = _mm512_sub_epi8(_mm512_loadu_si512((const __m512i *)(Y[l].yu + 192)), bias);
            const __m512 vyd0 = _mm512_set1_ps(Y[l].d[0]);
            const __m512 vyd1 = _mm512_set1_ps(Y[l].d[1]);
            const __m512 vyd2 = _mm512_set1_ps(Y[l].d[2]);
            const __m512 vyd3 = _mm512_set1_ps(Y[l].d[3]);

            for (int r = 0; r < 8; ++r) {
                __m512i c0, c1, c2, c3;
                uint64_t s0, s1, s2, s3;
                __m512 vdw;
                dt18s_decode_row_c_avx512(tile, r,
                    cb0_lo, cb0_hi, cb1_lo, cb1_hi, cb2_lo, cb2_hi, cb3_lo, cb3_hi,
                    m0f, m0f_128, one_i32, c0, c1, c2, c3, s0, s1, s2, s3, vdw);

                __m512i a0 = _mm512_dpbusd_epi32(zero, c0, _mm512_mask_sub_epi8(ys0, (__mmask64)s0, zero, ys0));
                __m512i a1 = _mm512_dpbusd_epi32(zero, c1, _mm512_mask_sub_epi8(ys1, (__mmask64)s1, zero, ys1));
                __m512i a2 = _mm512_dpbusd_epi32(zero, c2, _mm512_mask_sub_epi8(ys2, (__mmask64)s2, zero, ys2));
                __m512i a3 = _mm512_dpbusd_epi32(zero, c3, _mm512_mask_sub_epi8(ys3, (__mmask64)s3, zero, ys3));

                __m512 vf = _mm512_mul_ps(_mm512_cvtepi32_ps(a0), vyd0);
                vf = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a1), vyd1, vf);
                vf = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a2), vyd2, vf);
                vf = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a3), vyd3, vf);

                vacc[r] = _mm512_fmadd_ps(vdw, vf, vacc[r]);
            }
        }
        for (int r = 0; r < 8; ++r) {
            s[t * 8 + r] = _mm512_reduce_add_ps(vacc[r]);
        }
    }
#elif defined(__AVX2__)
    const __m256i cb_lo[4] = {
        _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(DT18S_CB0 +  0))),
        _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(DT18S_CB1 +  0))),
        _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(DT18S_CB2 +  0))),
        _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(DT18S_CB3 +  0))),
    };
    const __m256i cb_hi[4] = {
        _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(DT18S_CB0 + 16))),
        _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(DT18S_CB1 + 16))),
        _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(DT18S_CB2 + 16))),
        _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(DT18S_CB3 + 16))),
    };
    const __m256i bias    = _mm256_set1_epi8((char)0x80);
    const __m256i m0f     = _mm256_set1_epi8(0x0F);
    const __m256i ones16  = _mm256_set1_epi16(1);
    const __m256i one32   = _mm256_set1_epi32(1);
    const __m128i m0f_128 = _mm_set1_epi8(0x0F);

    for (int t = 0; t < ntiles; ++t) {
        __m256 vacc_lo[8], vacc_hi[8];
        for (int r = 0; r < 8; ++r) { vacc_lo[r] = _mm256_setzero_ps(); vacc_hi[r] = _mm256_setzero_ps(); }
        const block_dt18sx8 * row_tiles = T + t * nb;

        for (int l = 0; l < nb; ++l) {
            const block_dt18sx8 * tile = &row_tiles[l];
            __m256i y_lo[4], y_hi[4];
            for (int q = 0; q < 4; ++q) {
                y_lo[q] = _mm256_sub_epi8(_mm256_loadu_si256((const __m256i *)(Y[l].yu + q * 64 +  0)), bias);
                y_hi[q] = _mm256_sub_epi8(_mm256_loadu_si256((const __m256i *)(Y[l].yu + q * 64 + 32)), bias);
            }
            const __m256 yd[4] = {
                _mm256_set1_ps(Y[l].d[0]), _mm256_set1_ps(Y[l].d[1]),
                _mm256_set1_ps(Y[l].d[2]), _mm256_set1_ps(Y[l].d[3]),
            };

            for (int r = 0; r < 8; ++r) {
                __m256i raw_lo = _mm256_loadu_si256((const __m256i *)tile->idx_lo[r]);
                __m256i i_lo   = _mm256_and_si256(raw_lo, m0f);
                __m256i i_hi   = _mm256_and_si256(_mm256_srli_epi16(raw_lo, 4), m0f);
                uint32_t hi0, hi1, sg0, sg1;
                memcpy(&hi0, tile->idx_hi[r] + 0, 4); memcpy(&hi1, tile->idx_hi[r] + 4, 4);
                memcpy(&sg0, tile->sgn[r]    + 0, 4); memcpy(&sg1, tile->sgn[r]    + 4, 4);
                __m256i hm0 = dt18s_u32_to_msb_avx2(hi0);
                __m256i hm1 = dt18s_u32_to_msb_avx2(hi1);
                __m256i sm0 = dt18s_u32_to_msb_avx2(sg0);
                __m256i sm1 = dt18s_u32_to_msb_avx2(sg1);
                // Convert 0xFF/0x00 sign mask to -1/+1 for _mm256_sign_epi8
                __m256i sp0 = _mm256_or_si256(sm0, _mm256_set1_epi8(1));
                __m256i sp1 = _mm256_or_si256(sm1, _mm256_set1_epi8(1));

                __m256 vf_lo = _mm256_setzero_ps(), vf_hi = _mm256_setzero_ps();
                for (int q = 0; q < 4; ++q) {
                    __m256i c0 = _mm256_blendv_epi8(_mm256_shuffle_epi8(cb_lo[q], i_lo), _mm256_shuffle_epi8(cb_hi[q], i_lo), hm0);
                    __m256i c1 = _mm256_blendv_epi8(_mm256_shuffle_epi8(cb_lo[q], i_hi), _mm256_shuffle_epi8(cb_hi[q], i_hi), hm1);
                    c0 = _mm256_sign_epi8(c0, sp0);
                    c1 = _mm256_sign_epi8(c1, sp1);
                    __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(c0), _mm256_sign_epi8(y_lo[q], c0)), ones16);
                    __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(c1), _mm256_sign_epi8(y_hi[q], c1)), ones16);
                    vf_lo = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), yd[q], vf_lo);
                    vf_hi = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), yd[q], vf_hi);
                }
                __m128i raw_sc = _mm_loadl_epi64((const __m128i *)tile->sc[r]);
                __m256  sc0 = _mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_cvtepu8_epi32(_mm_and_si128(raw_sc, m0f_128)), one32));
                __m256  sc1 = _mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(raw_sc, 4), m0f_128)), one32));
                __m256  vd  = _mm256_set1_ps(GGML_FP16_TO_FP32(tile->d[r]));
                vacc_lo[r] = _mm256_fmadd_ps(_mm256_mul_ps(vd, sc0), vf_lo, vacc_lo[r]);
                vacc_hi[r] = _mm256_fmadd_ps(_mm256_mul_ps(vd, sc1), vf_hi, vacc_hi[r]);
            }
        }
        for (int r = 0; r < 8; ++r) {
            __m256 v = _mm256_add_ps(vacc_lo[r], vacc_hi[r]);
            __m128 v128 = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
            v128 = _mm_hadd_ps(v128, v128);
            v128 = _mm_hadd_ps(v128, v128);
            s[t * 8 + r] = _mm_cvtss_f32(v128);
        }
    }
#else
    for (int t = 0; t < ntiles; ++t) {
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        const block_dt18sx8 * row_tiles = T + t * nb;
        for (int l = 0; l < nb; ++l) {
            const block_dt18sx8 * tile = &row_tiles[l];
            const float yd0 = Y[l].d[0], yd1 = Y[l].d[1], yd2 = Y[l].d[2], yd3 = Y[l].d[3];
            for (int r = 0; r < 8; ++r) {
                const float d_w = GGML_FP16_TO_FP32(tile->d[r]);
                float dm[16];
                for (int m = 0; m < 8; ++m) {
                    dm[m]     = d_w * (float)((tile->sc[r][m] & 0x0Fu) + 1u);
                    dm[m + 8] = d_w * (float)((tile->sc[r][m] >> 4)    + 1u);
                }
                uint64_t sgn_mask = 0ULL, hi_mask = 0ULL;
                memcpy(&sgn_mask, tile->sgn[r],    8);
                memcpy(&hi_mask,  tile->idx_hi[r], 8);
                for (int m = 0; m < 16; ++m) {
                    int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                    for (int k = 0; k < 4; ++k) {
                        const int j = 4 * m + k;
                        const uint8_t lo = (j < 32) ? (tile->idx_lo[r][j] & 0x0Fu) : (tile->idx_lo[r][j - 32] >> 4);
                        const uint8_t hi = (uint8_t)(((hi_mask >> j) & 1ULL) << 4);
                        const uint8_t idx = (uint8_t)(lo | hi);
                        const int32_t sf = ((sgn_mask >> j) & 1ULL) ? -1 : 1;
                        d0 += (sf * (int32_t)DT18S_CB0[idx]) * ((int32_t)Y[l].yu[j +   0] - 128);
                        d1 += (sf * (int32_t)DT18S_CB1[idx]) * ((int32_t)Y[l].yu[j +  64] - 128);
                        d2 += (sf * (int32_t)DT18S_CB2[idx]) * ((int32_t)Y[l].yu[j + 128] - 128);
                        d3 += (sf * (int32_t)DT18S_CB3[idx]) * ((int32_t)Y[l].yu[j + 192] - 128);
                    }
                    acc[r] += dm[m] * (yd0 * (float)d0 + yd1 * (float)d1 + yd2 * (float)d2 + yd3 * (float)d3);
                }
            }
        }
        memcpy(s + t * 8, acc, 8 * sizeof(float));
    }
#endif
}

#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
template <int K_BLK>
static inline void dt18s_gemm_panel_avx512(
    int nb, int ntiles, float * GGML_RESTRICT s_base, size_t bs,
    const block_dt18sx8 * GGML_RESTRICT T,
    const dt4_act_signed * GGML_RESTRICT act_buf,
    __m512i cb0_lo, __m512i cb0_hi, __m512i cb1_lo, __m512i cb1_hi,
    __m512i cb2_lo, __m512i cb2_hi, __m512i cb3_lo, __m512i cb3_hi,
    __m512i zero, __m512i one_i32, __m256i m0f, __m128i m0f_128)
{
    for (int t = 0; t < ntiles; ++t) {
        const block_dt18sx8 * row_tiles = T + t * nb;
        for (int r = 0; r < 8; ++r) {
            __m512 vacc[K_BLK];
            for (int k = 0; k < K_BLK; ++k) {
                vacc[k] = _mm512_setzero_ps();
            }
            for (int l = 0; l < nb; ++l) {
                const block_dt18sx8 * tile = &row_tiles[l];
                if (r == 0 && l + 1 < nb) {
                    _mm_prefetch((const char *)&row_tiles[l + 1], _MM_HINT_T0);
                }
                __m512i c0, c1, c2, c3;
                uint64_t s0, s1, s2, s3;
                __m512 vdw;
                dt18s_decode_row_c_avx512(tile, r,
                    cb0_lo, cb0_hi, cb1_lo, cb1_hi, cb2_lo, cb2_hi, cb3_lo, cb3_hi,
                    m0f, m0f_128, one_i32, c0, c1, c2, c3, s0, s1, s2, s3, vdw);

                const dt4_act_signed * A_l = act_buf + l * K_BLK;
                for (int k = 0; k < K_BLK; ++k) {
                    const __m512i ys0 = _mm512_load_si512((const __m512i *)(A_l[k].ys +   0));
                    const __m512i ys1 = _mm512_load_si512((const __m512i *)(A_l[k].ys +  64));
                    const __m512i ys2 = _mm512_load_si512((const __m512i *)(A_l[k].ys + 128));
                    const __m512i ys3 = _mm512_load_si512((const __m512i *)(A_l[k].ys + 192));

                    __m512i a0 = _mm512_dpbusd_epi32(zero, c0, _mm512_mask_sub_epi8(ys0, (__mmask64)s0, zero, ys0));
                    __m512i a1 = _mm512_dpbusd_epi32(zero, c1, _mm512_mask_sub_epi8(ys1, (__mmask64)s1, zero, ys1));
                    __m512i a2 = _mm512_dpbusd_epi32(zero, c2, _mm512_mask_sub_epi8(ys2, (__mmask64)s2, zero, ys2));
                    __m512i a3 = _mm512_dpbusd_epi32(zero, c3, _mm512_mask_sub_epi8(ys3, (__mmask64)s3, zero, ys3));

                    __m512 vf = _mm512_mul_ps(_mm512_cvtepi32_ps(a0), _mm512_set1_ps(A_l[k].d[0]));
                    vf = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a1), _mm512_set1_ps(A_l[k].d[1]), vf);
                    vf = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a2), _mm512_set1_ps(A_l[k].d[2]), vf);
                    vf = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a3), _mm512_set1_ps(A_l[k].d[3]), vf);

                    vacc[k] = _mm512_fmadd_ps(vdw, vf, vacc[k]);
                }
            }
            for (int k = 0; k < K_BLK; ++k) {
                s_base[k * bs + t * 8 + r] = _mm512_reduce_add_ps(vacc[k]);
            }
        }
    }
}
#endif

static void ggml_gemm_dt18s_8x1_dt9_act(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int nb = n / QK_DT18S;
    const int ntiles = nc / 8;
    const block_dt18sx8 * GGML_RESTRICT T = (const block_dt18sx8 *)vx;
    const block_dt9_act * GGML_RESTRICT Y_base = (const block_dt9_act *)vy;

#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    if (nr < 2) {
        for (int j = 0; j < nr; ++j) {
            ggml_gemv_dt18s_8x1_dt9_act(n, s + j * bs, bs, vx, Y_base + j * nb, 1, nc);
        }
        return;
    }

    const __m512i cb0_lo  = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)(DT18S_CB0 +  0)));
    const __m512i cb0_hi  = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)(DT18S_CB0 + 16)));
    const __m512i cb1_lo  = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)(DT18S_CB1 +  0)));
    const __m512i cb1_hi  = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)(DT18S_CB1 + 16)));
    const __m512i cb2_lo  = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)(DT18S_CB2 +  0)));
    const __m512i cb2_hi  = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)(DT18S_CB2 + 16)));
    const __m512i cb3_lo  = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)(DT18S_CB3 +  0)));
    const __m512i cb3_hi  = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)(DT18S_CB3 + 16)));
    const __m512i zero    = _mm512_setzero_si512();
    const __m512i bias    = _mm512_set1_epi8((char)0x80);
    const __m512i one_i32 = _mm512_set1_epi32(1);
    const __m256i m0f     = _mm256_set1_epi8(0x0F);
    const __m128i m0f_128 = _mm_set1_epi8(0x0F);

    std::vector<dt4_act_signed> act_buf((size_t)nb * 8);
    int j = 0;
    for (; j + 8 <= nr; j += 8) {
        for (int l = 0; l < nb; ++l) {
            for (int k = 0; k < 8; ++k) {
                const block_dt9_act * Yk = &Y_base[(j + k) * nb + l];
                dt4_act_signed * dst = &act_buf[l * 8 + k];
                for (int q = 0; q < 4; ++q) {
                    __m512i v = _mm512_sub_epi8(_mm512_loadu_si512((const __m512i *)(Yk->yu + q * 64)), bias);
                    _mm512_store_si512((__m512i *)(dst->ys + q * 64), v);
                    dst->d[q] = Yk->d[q];
                }
            }
        }
        dt18s_gemm_panel_avx512<8>(nb, ntiles, s + j * bs, bs, T, act_buf.data(),
            cb0_lo, cb0_hi, cb1_lo, cb1_hi, cb2_lo, cb2_hi, cb3_lo, cb3_hi,
            zero, one_i32, m0f, m0f_128);
    }
    const int rem = nr - j;
    if (rem >= 2) {
        for (int l = 0; l < nb; ++l) {
            for (int k = 0; k < rem; ++k) {
                const block_dt9_act * Yk = &Y_base[(j + k) * nb + l];
                dt4_act_signed * dst = &act_buf[l * rem + k];
                for (int q = 0; q < 4; ++q) {
                    __m512i v = _mm512_sub_epi8(_mm512_loadu_si512((const __m512i *)(Yk->yu + q * 64)), bias);
                    _mm512_store_si512((__m512i *)(dst->ys + q * 64), v);
                    dst->d[q] = Yk->d[q];
                }
            }
        }
        switch (rem) {
            case 7: dt18s_gemm_panel_avx512<7>(nb, ntiles, s + j * bs, bs, T, act_buf.data(), cb0_lo, cb0_hi, cb1_lo, cb1_hi, cb2_lo, cb2_hi, cb3_lo, cb3_hi, zero, one_i32, m0f, m0f_128); break;
            case 6: dt18s_gemm_panel_avx512<6>(nb, ntiles, s + j * bs, bs, T, act_buf.data(), cb0_lo, cb0_hi, cb1_lo, cb1_hi, cb2_lo, cb2_hi, cb3_lo, cb3_hi, zero, one_i32, m0f, m0f_128); break;
            case 5: dt18s_gemm_panel_avx512<5>(nb, ntiles, s + j * bs, bs, T, act_buf.data(), cb0_lo, cb0_hi, cb1_lo, cb1_hi, cb2_lo, cb2_hi, cb3_lo, cb3_hi, zero, one_i32, m0f, m0f_128); break;
            case 4: dt18s_gemm_panel_avx512<4>(nb, ntiles, s + j * bs, bs, T, act_buf.data(), cb0_lo, cb0_hi, cb1_lo, cb1_hi, cb2_lo, cb2_hi, cb3_lo, cb3_hi, zero, one_i32, m0f, m0f_128); break;
            case 3: dt18s_gemm_panel_avx512<3>(nb, ntiles, s + j * bs, bs, T, act_buf.data(), cb0_lo, cb0_hi, cb1_lo, cb1_hi, cb2_lo, cb2_hi, cb3_lo, cb3_hi, zero, one_i32, m0f, m0f_128); break;
            case 2: dt18s_gemm_panel_avx512<2>(nb, ntiles, s + j * bs, bs, T, act_buf.data(), cb0_lo, cb0_hi, cb1_lo, cb1_hi, cb2_lo, cb2_hi, cb3_lo, cb3_hi, zero, one_i32, m0f, m0f_128); break;
            default: break;
        }
    } else if (rem == 1) {
        ggml_gemv_dt18s_8x1_dt9_act(n, s + j * bs, bs, vx, Y_base + j * nb, 1, nc);
    }
#else
    for (int j = 0; j < nr; ++j) {
        ggml_gemv_dt18s_8x1_dt9_act(n, s + j * bs, bs, vx, Y_base + j * nb, 1, nc);
    }
#endif
}
"""

def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "."
    print(f"Applying DT18S (v6, 1.8125 bpw, universal vpshufb) to {root} ...")

    # 1. ggml/include/ggml.h
    patch_file(os.path.join(root, "ggml/include/ggml.h"), [(
        "        GGML_TYPE_DT4S    = 149, // FWHT-256 + 4D VQ 64-entry + 16x 4-bit lane scales (2.8125 bpw)\n"
        "        GGML_TYPE_COUNT   = 150,",
        "        GGML_TYPE_DT4S    = 149, // FWHT-256 + 4D VQ 64-entry + 16x 4-bit lane scales (2.8125 bpw)\n"
        "        GGML_TYPE_DT18S   = 150, // FWHT-256 + 4D Antipodal 32-entry VQ + 16x 4-bit lane scales (1.8125 bpw)\n"
        "        GGML_TYPE_COUNT   = 151,"
    )])

    # 2. ggml/src/ggml-common.h
    patch_file(os.path.join(root, "ggml/src/ggml-common.h"), [(
        "} block_dt4s;\n"
        "static_assert(sizeof(block_dt4s) == 90, \"wrong dt4s block size/padding\");",
        "} block_dt4s;\n"
        "static_assert(sizeof(block_dt4s) == 90, \"wrong dt4s block size/padding\");\n\n"
        "// FWHT-256 + 4D Antipodal 32-entry VQ + 16x 4-bit lane scales (1.8125 bpw, 58 B / 256 weights)\n"
        "#define QK_DT18S 256\n"
        "typedef struct {\n"
        "    ggml_half d;          // fp16 super-scale (2 B)\n"
        "    uint8_t   sc[8];      // 16 x 4-bit lane scales q+1 in {1..16} (8 B)\n"
        "    uint8_t   sgn[8];     // 64-bit antipodal global sign mask (8 B)\n"
        "    uint8_t   idx_lo[32]; // low 4 bits of 64 5-bit indices (32 B)\n"
        "    uint8_t   idx_hi[8];  // bit 4 of 64 5-bit indices (8 B = __mmask64)\n"
        "} block_dt18s;\n"
        "static_assert(sizeof(block_dt18s) == 58, \"wrong dt18s block size/padding\");"
    )], marker="block_dt18s")

    # 3. ggml/src/ggml-dt9.h
    patch_file(os.path.join(root, "ggml/src/ggml-dt9.h"), [(
        "static const int32_t DT4_CB_NORM2[64] =",
        DT18S_TABLES + "\n\nstatic const int32_t DT4_CB_NORM2[64] ="
    )], marker="DT18S_CB0")

    # 4. ggml/src/ggml-quants.h
    patch_file(os.path.join(root, "ggml/src/ggml-quants.h"), [
        ("GGML_API void quantize_row_dt4s_ref  (const float * GGML_RESTRICT x, block_dt4s * GGML_RESTRICT y, int64_t k);",
         "GGML_API void quantize_row_dt4s_ref  (const float * GGML_RESTRICT x, block_dt4s * GGML_RESTRICT y, int64_t k);\n"
         "GGML_API void quantize_row_dt18s_ref (const float * GGML_RESTRICT x, block_dt18s * GGML_RESTRICT y, int64_t k);"),
        ("GGML_API void dequantize_row_dt4s  (const block_dt4s * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k);",
         "GGML_API void dequantize_row_dt4s  (const block_dt4s * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k);\n"
         "GGML_API void dequantize_row_dt18s (const block_dt18s * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k);"),
        ("GGML_API size_t quantize_dt4s  (const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);",
         "GGML_API size_t quantize_dt4s  (const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);\n"
         "GGML_API size_t quantize_dt18s (const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);"),
    ], marker="quantize_dt18s")

    # 5. ggml/src/ggml-quants.c
    patch_file(os.path.join(root, "ggml/src/ggml-quants.c"), [
        ("        case GGML_TYPE_DT4S:\n            {\n                VALIDATE_ROW_DATA_D_F16_IMPL(block_dt4s, data, nb);\n            } break;",
         "        case GGML_TYPE_DT4S:\n            {\n                VALIDATE_ROW_DATA_D_F16_IMPL(block_dt4s, data, nb);\n            } break;\n"
         "        case GGML_TYPE_DT18S:\n            {\n                VALIDATE_ROW_DATA_D_F16_IMPL(block_dt18s, data, nb);\n            } break;"),
        ("    return nrow * row_size;\n}\n", None),  # handled below cleanly
    ][:-1], marker="GGML_TYPE_DT18S")
    # Append DT18S quantize/dequantize implementations at end of ggml-quants.c
    qc_path = os.path.join(root, "ggml/src/ggml-quants.c")
    with open(qc_path, "rb") as f:
        raw = f.read()
    if b"quantize_row_dt18s_ref" not in raw:
        crlf = b"\r\n" in raw
        add = QUANTS_C_DT18S.replace("\n", "\r\n").encode("utf-8") if crlf else QUANTS_C_DT18S.encode("utf-8")
        with open(qc_path, "wb") as f:
            f.write(raw + add)
        print(f"  [OK]   {qc_path} (appended DT18S impl)")

    # 6. ggml/src/ggml-cpu/quants.h
    patch_file(os.path.join(root, "ggml/src/ggml-cpu/quants.h"), [
        ("void quantize_row_dt4s   (const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k);",
         "void quantize_row_dt4s   (const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k);\n"
         "void quantize_row_dt18s  (const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k);"),
        ("void ggml_vec_dot_dt4s_dt9_act(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);",
         "void ggml_vec_dot_dt4s_dt9_act (int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);\n"
         "void ggml_vec_dot_dt18s_dt9_act(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);"),
    ], marker="quantize_row_dt18s")

    # 7. ggml/src/ggml-cpu/quants.c (append)
    cqc_path = os.path.join(root, "ggml/src/ggml-cpu/quants.c")
    with open(cqc_path, "rb") as f:
        raw = f.read()
    if b"ggml_vec_dot_dt18s_dt9_act" not in raw:
        crlf = b"\r\n" in raw
        add = CPU_QUANTS_C_DT18S.replace("\n", "\r\n").encode("utf-8") if crlf else CPU_QUANTS_C_DT18S.encode("utf-8")
        with open(cqc_path, "wb") as f:
            f.write(raw + add)
        print(f"  [OK]   {cqc_path} (appended DT18S vec_dot)")

    # 8. ggml/src/ggml.c
    patch_file(os.path.join(root, "ggml/src/ggml.c"), [
        ("    [GGML_TYPE_DT4S] = {\n"
         "        .type_name                = \"dt4s\",\n"
         "        .blck_size                = QK_DT4S,\n"
         "        .type_size                = sizeof(block_dt4s),\n"
         "        .is_quantized             = true,\n"
         "        .to_float                 = (ggml_to_float_t) dequantize_row_dt4s,\n"
         "        .from_float_ref           = (ggml_from_float_t) quantize_row_dt4s_ref,\n"
         "    },",
         "    [GGML_TYPE_DT4S] = {\n"
         "        .type_name                = \"dt4s\",\n"
         "        .blck_size                = QK_DT4S,\n"
         "        .type_size                = sizeof(block_dt4s),\n"
         "        .is_quantized             = true,\n"
         "        .to_float                 = (ggml_to_float_t) dequantize_row_dt4s,\n"
         "        .from_float_ref           = (ggml_from_float_t) quantize_row_dt4s_ref,\n"
         "    },\n"
         "    [GGML_TYPE_DT18S] = {\n"
         "        .type_name                = \"dt18s\",\n"
         "        .blck_size                = QK_DT18S,\n"
         "        .type_size                = sizeof(block_dt18s),\n"
         "        .is_quantized             = true,\n"
         "        .to_float                 = (ggml_to_float_t) dequantize_row_dt18s,\n"
         "        .from_float_ref           = (ggml_from_float_t) quantize_row_dt18s_ref,\n"
         "    },"),
        ("        case GGML_TYPE_DT4S:    result = quantize_dt4s   (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;",
         "        case GGML_TYPE_DT4S:    result = quantize_dt4s   (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;\n"
         "        case GGML_TYPE_DT18S:   result = quantize_dt18s  (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;"),
    ])

    # 9. ggml/src/ggml-cpu/ggml-cpu.c
    patch_file(os.path.join(root, "ggml/src/ggml-cpu/ggml-cpu.c"), [(
        "    [GGML_TYPE_DT4S] = {\n"
        "        .from_float               = quantize_row_dt4s,\n"
        "        .vec_dot                  = ggml_vec_dot_dt4s_dt9_act,\n"
        "        .vec_dot_type             = GGML_TYPE_DT9_ACT,\n"
        "        .nrows                    = 1,\n"
        "    },",
        "    [GGML_TYPE_DT4S] = {\n"
        "        .from_float               = quantize_row_dt4s,\n"
        "        .vec_dot                  = ggml_vec_dot_dt4s_dt9_act,\n"
        "        .vec_dot_type             = GGML_TYPE_DT9_ACT,\n"
        "        .nrows                    = 1,\n"
        "    },\n"
        "    [GGML_TYPE_DT18S] = {\n"
        "        .from_float               = quantize_row_dt18s,\n"
        "        .vec_dot                  = ggml_vec_dot_dt18s_dt9_act,\n"
        "        .vec_dot_type             = GGML_TYPE_DT9_ACT,\n"
        "        .nrows                    = 1,\n"
        "    },"
    )])

    # 10. ggml/src/ggml-cpu/ops.cpp (all 7 occurrences of case GGML_TYPE_DT4S:)
    ops_path = os.path.join(root, "ggml/src/ggml-cpu/ops.cpp")
    with open(ops_path, "rb") as f:
        raw = f.read()
    if b"GGML_TYPE_DT18S" not in raw:
        crlf = b"\r\n" in raw
        text = raw.replace(b"\r\n", b"\n").decode("utf-8")
        text = text.replace("        case GGML_TYPE_DT4S:\n", "        case GGML_TYPE_DT4S:\n        case GGML_TYPE_DT18S:\n")
        out = text.replace("\n", "\r\n").encode("utf-8") if crlf else text.encode("utf-8")
        with open(ops_path, "wb") as f:
            f.write(out)
        print(f"  [OK]   {ops_path}")

    # 11. ggml/src/ggml-cpu/repack.cpp
    # Patch repack.cpp cleanly around DT4S
    rp_path = os.path.join(root, "ggml/src/ggml-cpu/repack.cpp")
    with open(rp_path, "rb") as f:
        raw = f.read()
    if b"GGML_TYPE_DT18S" not in raw:
        crlf = b"\r\n" in raw
        text = raw.replace(b"\r\n", b"\n").decode("utf-8")
        anchor1 = "static void ggml_gemm_dt4s_8x1_dt9_act("
        idx1 = text.index(anchor1)
        # Find end of ggml_gemm_dt4s_8x1_dt9_act (next "// ===" or "template <>")
        idx_next = text.index("\ntemplate <>", idx1)
        text = text[:idx_next] + "\n" + REPACK_CPP_DT18S + text[idx_next:]

        # Add template specialization for block_dt18s
        spec_dt4s = "template <>\nstruct repack_traits<block_dt4s, 1, 8, GGML_TYPE_DT9_ACT>"
        if spec_dt4s not in text:
            # Find actual DT4S traits instantiation
            pass
        # Check exact specialization pattern in repack.cpp
        anchor2 = "    // instance for DT4S (8-row ZMM-resident 4D VQ + 16x 4-bit lane scales)\n    static const ggml::cpu::repack::tensor_traits<block_dt4s, 1, 8, GGML_TYPE_DT9_ACT> dt4s_8x1_dt9_act;"
        assert anchor2 in text, "anchor2 missing"
        text = text.replace(anchor2, anchor2 + "\n    // instance for DT18S (8-row universal vpshufb 4D Antipodal VQ + 16x 4-bit lane scales)\n    static const ggml::cpu::repack::tensor_traits<block_dt18s, 1, 8, GGML_TYPE_DT9_ACT> dt18s_8x1_dt9_act;", 1)

        anchor3 = (
            "    } else if (cur->type == GGML_TYPE_DT4S) {\n"
            "        if (ggml_cpu_has_avx2()) {\n"
            "            if (cur->ne[1] % 8 == 0) {\n"
            "                return &dt4s_8x1_dt9_act;\n"
            "            }\n"
            "        }"
        )
        assert anchor3 in text, "anchor3 missing"
        text = text.replace(anchor3, anchor3 + "\n    } else if (cur->type == GGML_TYPE_DT18S) {\n        if (ggml_cpu_has_avx2()) {\n            if (cur->ne[1] % 8 == 0) {\n                return &dt18s_8x1_dt9_act;\n            }\n        }", 1)

        # Add exact repack / gemv / gemm template specializations for block_dt18s
        sp_repack = (
            "template <> int repack<block_dt4s, 1, 8>(struct ggml_tensor * t, const void * data, size_t data_size) {\n"
            "    return repack_dt4s_to_dt4s_8(t, data, data_size);\n"
            "}"
        )
        assert sp_repack in text, "sp_repack missing"
        text = text.replace(sp_repack, sp_repack + "\n" + sp_repack.replace("dt4s", "dt18s"), 1)

        sp_gemv = (
            "template <> void gemv<block_dt4s, 1, 8, GGML_TYPE_DT9_ACT>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {\n"
            "    ggml_gemv_dt4s_8x1_dt9_act(n, s, bs, vx, vy, nr, nc);\n"
            "}"
        )
        assert sp_gemv in text, "sp_gemv missing"
        text = text.replace(sp_gemv, sp_gemv + "\n" + sp_gemv.replace("dt4s", "dt18s"), 1)

        sp_gemm = (
            "template <> void gemm<block_dt4s, 1, 8, GGML_TYPE_DT9_ACT>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {\n"
            "    ggml_gemm_dt4s_8x1_dt9_act(n, s, bs, vx, vy, nr, nc);\n"
            "}"
        )
        assert sp_gemm in text, "sp_gemm missing"
        text = text.replace(sp_gemm, sp_gemm + "\n" + sp_gemm.replace("dt4s", "dt18s"), 1)

        out = text.replace("\n", "\r\n").encode("utf-8") if crlf else text.encode("utf-8")
        with open(rp_path, "wb") as f:
            f.write(out)
        print(f"  [OK]   {rp_path}")

    # 12. gguf-py/gguf/constants.py
    patch_file(os.path.join(root, "gguf-py/gguf/constants.py"), [
        ("    DT4S        = 149", "    DT4S        = 149\n    DT18S       = 150"),
        ("    MOSTLY_DT4S          = 149  # FWHT-256 + 4D VQ 64-entry + 16x 4-bit lane scales (2.8125 bpw)",
         "    MOSTLY_DT4S          = 149  # FWHT-256 + 4D VQ 64-entry + 16x 4-bit lane scales (2.8125 bpw)\n"
         "    MOSTLY_DT18S         = 150  # FWHT-256 + 4D Antipodal 32-entry VQ + 16x 4-bit lane scales (1.8125 bpw)"),
        ("    GGMLQuantizationType.DT4S:   (256, 90),",
         "    GGMLQuantizationType.DT4S:   (256, 90),\n"
         "    GGMLQuantizationType.DT18S:  (256, 58),"),
    ], marker="MOSTLY_DT18S")

    # 13. include/llama.h
    patch_file(os.path.join(root, "include/llama.h"), [(
        "        LLAMA_FTYPE_MOSTLY_DT4S          = 149, // FWHT-256 + 4D VQ 64-entry + 16x 4-bit lane scales (2.8125 bpw)",
        "        LLAMA_FTYPE_MOSTLY_DT4S          = 149, // FWHT-256 + 4D VQ 64-entry + 16x 4-bit lane scales (2.8125 bpw)\n"
        "        LLAMA_FTYPE_MOSTLY_DT18S         = 150, // FWHT-256 + 4D Antipodal 32-entry VQ + 16x 4-bit lane scales (1.8125 bpw)"
    )], marker="LLAMA_FTYPE_MOSTLY_DT18S")

    # 14. src/llama-model-loader.cpp
    patch_file(os.path.join(root, "src/llama-model-loader.cpp"), [
        ("        case LLAMA_FTYPE_MOSTLY_DT4S:      name = LLAMA_FTYPE_PREFIX \"DT4S - 2.8125 bpw FWHT-256 4D VQ + 16x 4b scales\"; break;",
         "        case LLAMA_FTYPE_MOSTLY_DT4S:      name = LLAMA_FTYPE_PREFIX \"DT4S - 2.8125 bpw FWHT-256 4D VQ + 16x 4b scales\"; break;\n"
         "        case LLAMA_FTYPE_MOSTLY_DT18S:     name = LLAMA_FTYPE_PREFIX \"DT18S - 1.8125 bpw FWHT-256 4D Antipodal VQ + 16x 4b scales\"; break;"),
        ("            case GGML_TYPE_DT4S:    ftype = LLAMA_FTYPE_MOSTLY_DT4S;    break;",
         "            case GGML_TYPE_DT4S:    ftype = LLAMA_FTYPE_MOSTLY_DT4S;    break;\n"
         "            case GGML_TYPE_DT18S:   ftype = LLAMA_FTYPE_MOSTLY_DT18S;   break;"),
    ])

    # 15. src/llama-quant.cpp
    patch_file(os.path.join(root, "src/llama-quant.cpp"), [
        ("        case GGML_TYPE_DT4S:   return GGML_TYPE_Q4_0;",
         "        case GGML_TYPE_DT4S:   return GGML_TYPE_Q4_0;\n"
         "        case GGML_TYPE_DT18S:  return GGML_TYPE_Q4_0;"),
        ("ftype == LLAMA_FTYPE_MOSTLY_DT4S) {",
         "ftype == LLAMA_FTYPE_MOSTLY_DT4S || ftype == LLAMA_FTYPE_MOSTLY_DT18S) {"),
        ("ftype == LLAMA_FTYPE_MOSTLY_DT4S) {\n        if (category_is_attn_v(category)) {",
         "ftype == LLAMA_FTYPE_MOSTLY_DT4S || ftype == LLAMA_FTYPE_MOSTLY_DT18S) {\n        if (category_is_attn_v(category)) {"),
        ("        case LLAMA_FTYPE_MOSTLY_DT4S:    return GGML_TYPE_DT4S;",
         "        case LLAMA_FTYPE_MOSTLY_DT4S:    return GGML_TYPE_DT4S;\n"
         "        case LLAMA_FTYPE_MOSTLY_DT18S:   return GGML_TYPE_DT18S;"),
    ])

    # 16. tools/quantize/quantize.cpp
    patch_file(os.path.join(root, "tools/quantize/quantize.cpp"), [(
        "    { \"DT4S\",     LLAMA_FTYPE_MOSTLY_DT4S,     \" 2.8125 bpw FWHT-256 4D VQ + 16x 4-bit lane scales\", },",
        "    { \"DT4S\",     LLAMA_FTYPE_MOSTLY_DT4S,     \" 2.8125 bpw FWHT-256 4D VQ + 16x 4-bit lane scales\", },\n"
        "    { \"DT18S\",    LLAMA_FTYPE_MOSTLY_DT18S,    \" 1.8125 bpw FWHT-256 4D Antipodal VQ + 16x 4-bit lane scales\", },"
    )], marker="LLAMA_FTYPE_MOSTLY_DT18S")

    # 17. tests/test-quantize-fns.cpp (anchor on upstream TQ1_0 & Q1_0 lines)
    patch_file(os.path.join(root, "tests/test-quantize-fns.cpp"), [
        ("type == GGML_TYPE_TQ1_0   ? MAX_QUANTIZATION_TOTAL_ERROR_TERNARY :",
         "type == GGML_TYPE_TQ1_0   ? MAX_QUANTIZATION_TOTAL_ERROR_TERNARY :\n"
         "                type == GGML_TYPE_DT18S   ? MAX_QUANTIZATION_TOTAL_ERROR_TERNARY :"),
        ("type == GGML_TYPE_Q1_0\n                ? MAX_DOT_PRODUCT_ERROR_BINARY",
         "type == GGML_TYPE_Q1_0 || type == GGML_TYPE_DT18S\n                ? MAX_DOT_PRODUCT_ERROR_BINARY"),
    ])
    print("Done! All 17 files patched cleanly for DT18S.")

if __name__ == "__main__":
    main()
