#!/usr/bin/env python3
"""
apply_d4ps32_v8.py — Idempotent patcher adding GGML_TYPE_D4PS32 = 152 (v8)
to llama.cpp (with DT9/DT8/DT4/DT4S/DT18S/E8PS already patched).

Format: GGML_TYPE_D4PS32 = 152 (2.5625 bpw, 82 B / 256w)
  - FWHT-256 orthogonal rotation (reuses block_dt9_act)
  - 4D D4+1/4 shifted lattice VQ: 32 exact permutation-symmetric shapes (n2 <= 9.0)
  - 64 4D strided groups (j, j+64, j+128, j+192), 5-bit idx + 3-bit signs + 1-bit global flip
    (4th sign reconstructed via D4+1/2 parity bit packed in bit 7 of D4PS32_CB3_PAR)
  - 16 x 4-bit sub-scales (1..16), 1 per 4 groups (16 weights)
  - Zero L1 LUT: 100% register-resident AVX-512 VBMI+VNNI kernel (4 vpermb + 4 vpdpbusd / 256w)
"""

import itertools
import os
import sys


def gen_d4ps32_tables_c() -> str:
    vals = [0.5, 1.5, 2.5, 3.5]
    cands = sorted([(sum(x * x for x in v), v) for v in itertools.product(vals, repeat=4)])
    top32 = [c[1] for c in cands[:32]]

    cb0 = [int(round(4 * v[0])) - 1 for v in top32]
    cb1 = [int(round(4 * v[1])) - 1 for v in top32]
    cb2 = [int(round(4 * v[2])) - 1 for v in top32]
    par = [int(round(sum(v))) & 1 for v in top32]
    cb3_par = [(int(round(4 * v[3])) - 1) | (0x80 if p else 0x00) for v, p in zip(top32, par)]
    norm2_x16 = [int(round(16 * sum(x * x for x in v))) for v in top32]

    def fmt_u8_64(arr):
        full = arr + arr  # 64 bytes so _mm512_loadu_si512 is always in-bounds
        lines = []
        for i in range(0, 64, 16):
            lines.append("    " + ", ".join(f"{x:3d}" for x in full[i:i + 16]) + ",")
        return "\n".join(lines)

    def fmt_u16_32(arr):
        lines = []
        for i in range(0, 32, 16):
            lines.append("    " + ", ".join(f"{x:3d}" for x in arr[i:i + 16]) + ",")
        return "\n".join(lines)

    return f"""
// ============================================================================
// D4PS32 (v8): 4D D4+1/4 Shifted Lattice 32-entry VQ (2.5625 bpw, 82 B / 256w)
// All 32 complete permutation shells with ||a||^2 <= 9.0 in {{0.5, 1.5, 2.5, 3.5}}^4.
// Stored as (4*a_i - 1) in {{1, 5, 9, 13}} (duplicated to 64 B for safe ZMM loads).
// Bit 7 (0x80) of D4PS32_CB3_PAR encodes sum-parity (round(sum(a)) & 1).
// ============================================================================
static const uint8_t D4PS32_CB0[64] = {{
{fmt_u8_64(cb0)}
}};

static const uint8_t D4PS32_CB1[64] = {{
{fmt_u8_64(cb1)}
}};

static const uint8_t D4PS32_CB2[64] = {{
{fmt_u8_64(cb2)}
}};

static const uint8_t D4PS32_CB3_PAR[64] = {{
{fmt_u8_64(cb3_par)}
}};

static const uint16_t D4PS32_CB_NORM2_X16[32] = {{
{fmt_u16_32(norm2_x16)}
}};
"""


D4PS32_QUANTS_C = r"""
// ============================================================================
// D4PS32 (v8): FWHT-256 + 4D D4+1/4 Shifted Lattice 32-entry VQ + 16x4b scales
// 82 bytes / 256 weights = 2.5625 bpw
// ============================================================================

static inline void d4ps32_quant_group4(
    const float w0, const float w1, const float w2, const float w3,
    const float inv_scale,
    uint8_t * out_idx, uint8_t * out_s0, uint8_t * out_s1, uint8_t * out_s2, uint8_t * out_gm,
    float * out_q0, float * out_q1, float * out_q2, float * out_q3)
{
    const float x[4] = { w0 * inv_scale, w1 * inv_scale, w2 * inv_scale, w3 * inv_scale };

    float best_err = 1e30f;
    uint8_t best_k = 0;
    uint8_t best_s[4] = { 0, 0, 0, 0 };
    uint8_t best_g = 0;

    for (int g_bit = 0; g_bit < 2; ++g_bit) {
        const float g = g_bit ? -1.0f : 1.0f;
        float z[4], az[4];
        uint8_t sr[4];
        int neg_par = 0;
        float z_norm2 = 0.0f;

        for (int i = 0; i < 4; ++i) {
            z[i] = g * x[i] + 0.25f;
            sr[i] = (z[i] < 0.0f) ? 1u : 0u;
            neg_par ^= (int)sr[i];
            az[i] = fabsf(z[i]);
            z_norm2 += z[i] * z[i];
        }

        for (int k = 0; k < 32; ++k) {
            const float a0 = 0.25f * (float)(D4PS32_CB0[k] + 1u);
            const float a1 = 0.25f * (float)(D4PS32_CB1[k] + 1u);
            const float a2 = 0.25f * (float)(D4PS32_CB2[k] + 1u);
            const uint8_t cb3p = D4PS32_CB3_PAR[k];
            const float a3 = 0.25f * (float)((cb3p & 0x0Fu) + 1u);
            const int par = (int)((cb3p >> 7) & 1u);

            const float p0 = az[0] * a0;
            const float p1 = az[1] * a1;
            const float p2 = az[2] * a2;
            const float p3 = az[3] * a3;
            float dot = p0 + p1 + p2 + p3;

            int flip_i = -1;
            if ((neg_par ^ par) != 0) {
                float min_p = p0; flip_i = 0;
                if (p1 < min_p) { min_p = p1; flip_i = 1; }
                if (p2 < min_p) { min_p = p2; flip_i = 2; }
                if (p3 < min_p) { min_p = p3; flip_i = 3; }
                dot -= 2.0f * min_p;
            }

            const float err = z_norm2 + (1.0f / 16.0f) * (float)D4PS32_CB_NORM2_X16[k] - 2.0f * dot;
            if (err < best_err) {
                best_err = err;
                best_k = (uint8_t)k;
                best_g = (uint8_t)g_bit;
                best_s[0] = sr[0]; best_s[1] = sr[1]; best_s[2] = sr[2]; best_s[3] = sr[3];
                if (flip_i >= 0) best_s[flip_i] ^= 1u;
            }
        }
    }

    *out_idx = best_k;
    *out_s0  = best_s[0];
    *out_s1  = best_s[1];
    *out_s2  = best_s[2];
    *out_gm  = best_g;

    if (out_q0) {
        const float m0 = 0.25f * (float)(D4PS32_CB0[best_k] + (best_s[0] ? 2u : 0u));
        const float m1 = 0.25f * (float)(D4PS32_CB1[best_k] + (best_s[1] ? 2u : 0u));
        const float m2 = 0.25f * (float)(D4PS32_CB2[best_k] + (best_s[2] ? 2u : 0u));
        const float m3 = 0.25f * (float)((D4PS32_CB3_PAR[best_k] & 0x0Fu) + (best_s[3] ? 2u : 0u));
        *out_q0 = (best_s[0] ^ best_g) ? -m0 : m0;
        *out_q1 = (best_s[1] ^ best_g) ? -m1 : m1;
        *out_q2 = (best_s[2] ^ best_g) ? -m2 : m2;
        *out_q3 = (best_s[3] ^ best_g) ? -m3 : m3;
    }
}

void quantize_row_d4ps32_ref(const float * GGML_RESTRICT x, block_d4ps32 * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_D4PS32 == 0);
    const int64_t nb = k / QK_D4PS32;
    float buf[QK_D4PS32];

    for (int64_t i = 0; i < nb; ++i) {
        memcpy(buf, x + i * QK_D4PS32, sizeof(buf));
        dt9_apply_signs_256_scalar(buf);
        dt9_fwht_256_scalar(buf);

        // Pass 1: estimate optimal per-subblock scale sc_f[0..15] (16 weights per subblock)
        float sc_f[16];
        float max_sc = 0.0f;
        for (int m = 0; m < 16; ++m) {
            double ss = 0.0;
            for (int t = 0; t < 4; ++t) {
                const int j = 4 * m + t;
                const float v0 = buf[j +   0], v1 = buf[j +  64];
                const float v2 = buf[j + 128], v3 = buf[j + 192];
                ss += (double)v0*(double)v0 + (double)v1*(double)v1 + (double)v2*(double)v2 + (double)v3*(double)v3;
            }
            float s_cur = sqrtf((float)(ss / 16.0)) * 0.90f;
            if (s_cur < 1e-10f) {
                sc_f[m] = 0.0f;
                continue;
            }
            // 2 coordinate-descent refinement iterations
            for (int it = 0; it < 2; ++it) {
                const float inv_s = 1.0f / s_cur;
                double num = 0.0, den = 0.0;
                for (int t = 0; t < 4; ++t) {
                    const int j = 4 * m + t;
                    uint8_t idx, b0, b1, b2, gb;
                    float q0, q1, q2, q3;
                    d4ps32_quant_group4(buf[j + 0], buf[j + 64], buf[j + 128], buf[j + 192],
                                        inv_s, &idx, &b0, &b1, &b2, &gb, &q0, &q1, &q2, &q3);
                    num += (double)buf[j +   0]*(double)q0 + (double)buf[j +  64]*(double)q1
                         + (double)buf[j + 128]*(double)q2 + (double)buf[j + 192]*(double)q3;
                    den += (double)q0*(double)q0 + (double)q1*(double)q1 + (double)q2*(double)q2 + (double)q3*(double)q3;
                }
                if (den > 1e-12 && num > 0.0) {
                    s_cur = (float)(num / den);
                }
            }
            sc_f[m] = s_cur;
            if (s_cur > max_sc) max_sc = s_cur;
        }

        // Quantize sub-scales to 4-bit integers (1..16)
        const float d_raw = (max_sc > 1e-10f) ? (max_sc / 16.0f) : 0.0f;
        uint8_t q_sc[16];
        for (int m = 0; m < 16; ++m) {
            int qv = (d_raw > 0.0f) ? (int)lrintf(sc_f[m] / d_raw) : 1;
            if (qv < 1)  qv = 1;
            if (qv > 16) qv = 16;
            q_sc[m] = (uint8_t)(qv - 1);
        }

        // Store d = d_raw * 0.25f because decoded integer magnitudes are 4 * |q|
        const ggml_half d_h = GGML_FP32_TO_FP16(d_raw * 0.25f);
        const float d_eff = GGML_FP16_TO_FP32(d_h) * 4.0f;
        y[i].d = d_h;
        for (int m = 0; m < 8; ++m) {
            y[i].sc[m] = (uint8_t)((q_sc[m] & 0x0Fu) | ((q_sc[m + 8] & 0x0Fu) << 4));
        }

        // Pass 2: final exact nearest-neighbor encoding with quantized scales
        uint64_t s0 = 0, s1 = 0, s2 = 0, gm = 0, hi_bits = 0;
        memset(y[i].idx_lo, 0, 32);

        for (int m = 0; m < 16; ++m) {
            const float dm = d_eff * (float)(q_sc[m] + 1u);
            const float inv_dm = (dm > 1e-12f) ? (1.0f / dm) : 0.0f;
            for (int t = 0; t < 4; ++t) {
                const int j = 4 * m + t;
                uint8_t idx = 0, b0 = 0, b1 = 0, b2 = 0, gb = 0;
                if (inv_dm > 0.0f) {
                    d4ps32_quant_group4(buf[j + 0], buf[j + 64], buf[j + 128], buf[j + 192],
                                        inv_dm, &idx, &b0, &b1, &b2, &gb, NULL, NULL, NULL, NULL);
                }
                if (b0) s0 |= (1ULL << j);
                if (b1) s1 |= (1ULL << j);
                if (b2) s2 |= (1ULL << j);
                if (gb) gm |= (1ULL << j);
                if (idx & 0x10u) hi_bits |= (1ULL << j);
                if (j < 32) {
                    y[i].idx_lo[j]      |= (uint8_t)(idx & 0x0Fu);
                } else {
                    y[i].idx_lo[j - 32] |= (uint8_t)((idx & 0x0Fu) << 4);
                }
            }
        }

        memcpy(y[i].sgn +  0, &s0, 8);
        memcpy(y[i].sgn +  8, &s1, 8);
        memcpy(y[i].sgn + 16, &s2, 8);
        memcpy(y[i].sgn + 24, &gm, 8);
        memcpy(y[i].idx_hi,   &hi_bits, 8);
    }
}

void dequantize_row_d4ps32(const block_d4ps32 * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_D4PS32 == 0);
    const int64_t nb = k / QK_D4PS32;
    float buf[QK_D4PS32];

    for (int64_t i = 0; i < nb; ++i) {
        const float d_w = GGML_FP16_TO_FP32(x[i].d);
        float dm[16];
        for (int m = 0; m < 8; ++m) {
            dm[m]     = d_w * (float)((x[i].sc[m] & 0x0Fu) + 1u);
            dm[m + 8] = d_w * (float)((x[i].sc[m] >> 4)    + 1u);
        }
        uint64_t s0, s1, s2, gm, hi_bits;
        memcpy(&s0,      x[i].sgn +  0, 8);
        memcpy(&s1,      x[i].sgn +  8, 8);
        memcpy(&s2,      x[i].sgn + 16, 8);
        memcpy(&gm,      x[i].sgn + 24, 8);
        memcpy(&hi_bits, x[i].idx_hi,   8);

        for (int j = 0; j < 64; ++j) {
            const uint8_t lo  = (j < 32) ? (x[i].idx_lo[j] & 0x0Fu) : (x[i].idx_lo[j - 32] >> 4);
            const uint8_t hi  = (uint8_t)((hi_bits >> j) & 1ULL);
            const uint8_t idx = (uint8_t)(lo | (hi << 4));
            const uint8_t cb3p = D4PS32_CB3_PAR[idx];
            const uint8_t par = (cb3p >> 7) & 1u;

            const uint8_t b0 = (uint8_t)((s0 >> j) & 1ULL);
            const uint8_t b1 = (uint8_t)((s1 >> j) & 1ULL);
            const uint8_t b2 = (uint8_t)((s2 >> j) & 1ULL);
            const uint8_t gb = (uint8_t)((gm >> j) & 1ULL);
            const uint8_t b3 = (uint8_t)(b0 ^ b1 ^ b2 ^ par);

            const float m0 = (float)(D4PS32_CB0[idx] + (b0 ? 2u : 0u));
            const float m1 = (float)(D4PS32_CB1[idx] + (b1 ? 2u : 0u));
            const float m2 = (float)(D4PS32_CB2[idx] + (b2 ? 2u : 0u));
            const float m3 = (float)((cb3p & 0x0Fu)  + (b3 ? 2u : 0u));

            const float sc = dm[j >> 2];
            buf[j +   0] = ((b0 ^ gb) ? -m0 : m0) * sc;
            buf[j +  64] = ((b1 ^ gb) ? -m1 : m1) * sc;
            buf[j + 128] = ((b2 ^ gb) ? -m2 : m2) * sc;
            buf[j + 192] = ((b3 ^ gb) ? -m3 : m3) * sc;
        }

        dt9_fwht_256_scalar(buf);
        dt9_apply_signs_256_scalar(buf);
        memcpy(y + i * QK_D4PS32, buf, sizeof(buf));
    }
}

static void quantize_block_d4ps32_gptq(
    const float * GGML_RESTRICT x_blk,
    const float * GGML_RESTRICT qw_blk,
    block_d4ps32 * GGML_RESTRICT y_blk,
    const float * GGML_RESTRICT U,
    const float inv_U_all[64][4][4])
{
    float buf[QK_D4PS32];
    memcpy(buf, x_blk, QK_D4PS32 * sizeof(float));
    dt9_apply_signs_256_scalar(buf);
    dt9_fwht_256_scalar(buf);

    double sum_sq = 0.0;
    for (int m = 0; m < QK_D4PS32; ++m) {
        sum_sq += (double)buf[m] * (double)buf[m];
    }
    if (sum_sq < 1e-24) {
        memset(y_blk, 0, sizeof(block_d4ps32));
        return;
    }

    float u_p[QK_D4PS32];
    for (int t = 0; t < 64; ++t) {
        u_p[4 * t + 0] = buf[t +   0];
        u_p[4 * t + 1] = buf[t +  64];
        u_p[4 * t + 2] = buf[t + 128];
        u_p[4 * t + 3] = buf[t + 192];
    }

    float d_max = 0.0f;
    for (int m = 0; m < 16; ++m) {
        double g_sq = 0.0;
        for (int k = 0; k < 16; ++k) {
            const float w = u_p[16 * m + k];
            g_sq += (double)w * (double)w;
        }
        const float sc = sqrtf((float)(g_sq / 16.0)) * 0.90f;
        if (sc > d_max) d_max = sc;
    }
    if (d_max < 1e-12f) {
        memset(y_blk, 0, sizeof(block_d4ps32));
        return;
    }
    const float d_raw = (d_max * 1.08f) / 16.0f;

    uint8_t q_sc[16];
    uint64_t s0 = 0, s1 = 0, s2 = 0, gm = 0, hi_bits = 0;
    memset(y_blk->idx_lo, 0, 32);
    float v[QK_D4PS32];

    for (int m = 0; m < 16; ++m) {
        double g_sq = 0.0;
        for (int k = 0; k < 16; ++k) {
            const float w = u_p[16 * m + k];
            g_sq += (double)w * (double)w;
        }
        const float sc_est = sqrtf((float)(g_sq / 16.0)) * 0.90f;
        int qi = (int)lrintf(sc_est / d_raw);
        if (qi < 1)  qi = 1;
        if (qi > 16) qi = 16;
        q_sc[m] = (uint8_t)(qi - 1);

        const float scale_m = d_raw * (float)qi;
        const float inv_s = 1.0f / scale_m;
        const float qf4 = 4.0f * (float)qi;

        for (int lt = 0; lt < 4; ++lt) {
            const int t = 4 * m + lt;
            const int s0_i = 4 * t;
            const float w0 = u_p[s0_i + 0];
            const float w1 = u_p[s0_i + 1];
            const float w2 = u_p[s0_i + 2];
            const float w3 = u_p[s0_i + 3];

            uint8_t idx = 0, b0 = 0, b1 = 0, b2 = 0, gb = 0;
            float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
            d4ps32_quant_group4(w0, w1, w2, w3, inv_s,
                                &idx, &b0, &b1, &b2, &gb, &q0, &q1, &q2, &q3);

            const uint64_t bit = 1ULL << t;
            if (b0) s0 |= bit;
            if (b1) s1 |= bit;
            if (b2) s2 |= bit;
            if (gb) gm |= bit;
            if (idx & 0x10u) hi_bits |= bit;
            if (t < 32) {
                y_blk->idx_lo[t]      |= (uint8_t)(idx & 0x0Fu);
            } else {
                y_blk->idx_lo[t - 32] |= (uint8_t)((idx & 0x0Fu) << 4);
            }

            v[t +   0] = q0 * qf4;
            v[t +  64] = q1 * qf4;
            v[t + 128] = q2 * qf4;
            v[t + 192] = q3 * qf4;

            if (t < 63) {
                const float d0 = w0 - q0 * scale_m;
                const float d1 = w1 - q1 * scale_m;
                const float d2 = w2 - q2 * scale_m;
                const float d3 = w3 - q3 * scale_m;

                const float e0 = d0 * inv_U_all[t][0][0];
                const float e1 = d0 * inv_U_all[t][0][1] + d1 * inv_U_all[t][1][1];
                const float e2 = d0 * inv_U_all[t][0][2] + d1 * inv_U_all[t][1][2] + d2 * inv_U_all[t][2][2];
                const float e3 = d0 * inv_U_all[t][0][3] + d1 * inv_U_all[t][1][3] + d2 * inv_U_all[t][2][3] + d3 * inv_U_all[t][3][3];

                const float * U0 = U + (s0_i + 0) * 256;
                const float * U1 = U + (s0_i + 1) * 256;
                const float * U2 = U + (s0_i + 2) * 256;
                const float * U3 = U + (s0_i + 3) * 256;
                for (int jj = s0_i + 4; jj < QK_D4PS32; ++jj) {
                    u_p[jj] -= e0 * U0[jj] + e1 * U1[jj] + e2 * U2[jj] + e3 * U3[jj];
                }
            }
        }
    }

    // Exact spatial-domain imatrix-weighted least-squares refit of d_super
    dt9_fwht_256_scalar(v);
    dt9_apply_signs_256_scalar(v);

    double num = 0.0, den = 0.0;
    for (int j = 0; j < QK_D4PS32; ++j) {
        const double iw = (isfinite(qw_blk[j]) && qw_blk[j] > 0.0f) ? (double)qw_blk[j] : 0.0;
        const double vj = (double)v[j];
        num += iw * (double)x_blk[j] * vj;
        den += iw * vj * vj;
    }
    float d_super = d_raw * 0.25f;
    if (den > 1e-18 && num > 0.0) {
        d_super = (float)(num / den);
    }

    y_blk->d = GGML_FP32_TO_FP16(d_super);
    for (int m = 0; m < 8; ++m) {
        y_blk->sc[m] = (uint8_t)((q_sc[m] & 0x0Fu) | ((q_sc[m + 8] & 0x0Fu) << 4));
    }
    memcpy(y_blk->sgn +  0, &s0, 8);
    memcpy(y_blk->sgn +  8, &s1, 8);
    memcpy(y_blk->sgn + 16, &s2, 8);
    memcpy(y_blk->sgn + 24, &gm, 8);
    memcpy(y_blk->idx_hi,   &hi_bits, 8);
}

size_t quantize_d4ps32(const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix) {
    assert(n_per_row % QK_D4PS32 == 0);
    const size_t row_size = ggml_row_size(GGML_TYPE_D4PS32, n_per_row);
    const int64_t nb = n_per_row / QK_D4PS32;

    if (!imatrix) {
        char * out = (char *)dst;
        for (int64_t row = 0; row < nrows; ++row) {
            quantize_row_d4ps32_ref(src + row * n_per_row, (block_d4ps32 *)(out + row * row_size), n_per_row);
        }
        return (size_t)nrows * row_size;
    }

    float * U = (float *) malloc(256 * 256 * sizeof(float));
    if (!U) {
        char * out = (char *)dst;
        for (int64_t row = 0; row < nrows; ++row) {
            quantize_row_d4ps32_ref(src + row * n_per_row, (block_d4ps32 *)(out + row * row_size), n_per_row);
        }
        return (size_t)nrows * row_size;
    }

    int perm[256];
    for (int t = 0; t < 64; ++t) {
        perm[4 * t + 0] = t +   0;
        perm[4 * t + 1] = t +  64;
        perm[4 * t + 2] = t + 128;
        perm[4 * t + 3] = t + 192;
    }

    float inv_U_all[64][4][4];
    float A_dummy[4][4];

    for (int64_t b = 0; b < nb; ++b) {
        const float * qw_blk = imatrix + b * QK_D4PS32;
        const bool use_gptq = dt_build_imatrix_cholesky_256(qw_blk, perm, U);
        if (use_gptq) {
            for (int t = 0; t < 64; ++t) {
                float U_tt[4][4];
                for (int r = 0; r < 4; ++r) {
                    for (int c = 0; c < 4; ++c) {
                        U_tt[r][c] = (c >= r) ? U[(4 * t + r) * 256 + (4 * t + c)] : 0.0f;
                    }
                }
                dt4_invert_upper_4x4(U_tt, inv_U_all[t], A_dummy);
            }
            for (int64_t row = 0; row < nrows; ++row) {
                const float * x_blk = src + row * n_per_row + b * QK_D4PS32;
                block_d4ps32 * y_blk = ((block_d4ps32 *)((char *)dst + row * row_size)) + b;
                quantize_block_d4ps32_gptq(x_blk, qw_blk, y_blk, U, inv_U_all);
            }
        } else {
            for (int64_t row = 0; row < nrows; ++row) {
                const float * x_blk = src + row * n_per_row + b * QK_D4PS32;
                block_d4ps32 * y_blk = ((block_d4ps32 *)((char *)dst + row * row_size)) + b;
                quantize_row_d4ps32_ref(x_blk, y_blk, QK_D4PS32);
            }
        }
    }

    free(U);
    return (size_t)nrows * row_size;
}
"""


D4PS32_CPU_QUANTS_C = r"""
void quantize_row_d4ps32(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_d4ps32_ref(x, (block_d4ps32 *)y, k);
}

void ggml_vec_dot_d4ps32_dt9_act(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    GGML_UNUSED(bs);
    GGML_UNUSED(bx);
    GGML_UNUSED(by);
    GGML_UNUSED(nrc);
    assert(n % QK_D4PS32 == 0);
    const int nb = n / QK_D4PS32;
    const block_d4ps32  * GGML_RESTRICT x = (const block_d4ps32 *)vx;
    const block_dt9_act * GGML_RESTRICT y = (const block_dt9_act *)vy;

#if defined(__AVX512VBMI__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
    const __m512i cb0     = _mm512_loadu_si512((const __m512i *)D4PS32_CB0);
    const __m512i cb1     = _mm512_loadu_si512((const __m512i *)D4PS32_CB1);
    const __m512i cb2     = _mm512_loadu_si512((const __m512i *)D4PS32_CB2);
    const __m512i cb3_par = _mm512_loadu_si512((const __m512i *)D4PS32_CB3_PAR);
    const __m512i zero    = _mm512_setzero_si512();
    const __m512i bias    = _mm512_set1_epi8((char)0x80);
    const __m512i one_i32 = _mm512_set1_epi32(1);
    const __m512i two_i8  = _mm512_set1_epi8(2);
    const __m512i bit4    = _mm512_set1_epi8(16);
    const __m512i m0f_512 = _mm512_set1_epi8(0x0F);
    const __m256i m0f     = _mm256_set1_epi8(0x0F);
    const __m128i m0f_128 = _mm_set1_epi8(0x0F);

    __m512 vacc = _mm512_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const __m256i raw_lo = _mm256_loadu_si256((const __m256i *)x[i].idx_lo);
        const __m256i lo0    = _mm256_and_si256(raw_lo, m0f);
        const __m256i lo1    = _mm256_and_si256(_mm256_srli_epi16(raw_lo, 4), m0f);
        const __m512i v_lo   = _mm512_inserti64x4(_mm512_castsi256_si512(lo0), lo1, 1);

        uint64_t hi_bits, s0, s1, s2, gm;
        memcpy(&hi_bits, x[i].idx_hi,   8);
        memcpy(&s0,      x[i].sgn +  0, 8);
        memcpy(&s1,      x[i].sgn +  8, 8);
        memcpy(&s2,      x[i].sgn + 16, 8);
        memcpy(&gm,      x[i].sgn + 24, 8);

        const __m512i v_idx  = _mm512_mask_add_epi8(v_lo, (__mmask64)hi_bits, v_lo, bit4);
        const __m512i c0     = _mm512_permutexvar_epi8(v_idx, cb0);
        const __m512i c1     = _mm512_permutexvar_epi8(v_idx, cb1);
        const __m512i c2     = _mm512_permutexvar_epi8(v_idx, cb2);
        const __m512i c3_raw = _mm512_permutexvar_epi8(v_idx, cb3_par);
        const uint64_t par_m = (uint64_t)_mm512_movepi8_mask(c3_raw);
        const __m512i c3     = _mm512_and_si512(c3_raw, m0f_512);
        const uint64_t s3    = s0 ^ s1 ^ s2 ^ par_m;

        const __m512i m0 = _mm512_mask_add_epi8(c0, (__mmask64)s0, c0, two_i8);
        const __m512i m1 = _mm512_mask_add_epi8(c1, (__mmask64)s1, c1, two_i8);
        const __m512i m2 = _mm512_mask_add_epi8(c2, (__mmask64)s2, c2, two_i8);
        const __m512i m3 = _mm512_mask_add_epi8(c3, (__mmask64)s3, c3, two_i8);

        const __m512i ys0 = _mm512_sub_epi8(_mm512_loadu_si512((const __m512i *)(y[i].yu +   0)), bias);
        const __m512i ys1 = _mm512_sub_epi8(_mm512_loadu_si512((const __m512i *)(y[i].yu +  64)), bias);
        const __m512i ys2 = _mm512_sub_epi8(_mm512_loadu_si512((const __m512i *)(y[i].yu + 128)), bias);
        const __m512i ys3 = _mm512_sub_epi8(_mm512_loadu_si512((const __m512i *)(y[i].yu + 192)), bias);

        const __m512i a0 = _mm512_dpbusd_epi32(zero, m0, _mm512_mask_sub_epi8(ys0, (__mmask64)(s0 ^ gm), zero, ys0));
        const __m512i a1 = _mm512_dpbusd_epi32(zero, m1, _mm512_mask_sub_epi8(ys1, (__mmask64)(s1 ^ gm), zero, ys1));
        const __m512i a2 = _mm512_dpbusd_epi32(zero, m2, _mm512_mask_sub_epi8(ys2, (__mmask64)(s2 ^ gm), zero, ys2));
        const __m512i a3 = _mm512_dpbusd_epi32(zero, m3, _mm512_mask_sub_epi8(ys3, (__mmask64)(s3 ^ gm), zero, ys3));

        __m512 vf = _mm512_mul_ps(_mm512_cvtepi32_ps(a0), _mm512_set1_ps(y[i].d[0]));
        vf = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a1), _mm512_set1_ps(y[i].d[1]), vf);
        vf = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a2), _mm512_set1_ps(y[i].d[2]), vf);
        vf = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a3), _mm512_set1_ps(y[i].d[3]), vf);

        const __m128i raw_sc = _mm_loadl_epi64((const __m128i *)x[i].sc);
        const __m128i sc_lo  = _mm_and_si128(raw_sc, m0f_128);
        const __m128i sc_hi  = _mm_and_si128(_mm_srli_epi16(raw_sc, 4), m0f_128);
        const __m128i sc_16  = _mm_unpacklo_epi64(sc_lo, sc_hi);
        const __m512  vsc    = _mm512_cvtepi32_ps(_mm512_add_epi32(_mm512_cvtepu8_epi32(sc_16), one_i32));
        const __m512  vdw    = _mm512_mul_ps(_mm512_set1_ps(GGML_FP16_TO_FP32(x[i].d)), vsc);

        vacc = _mm512_fmadd_ps(vdw, vf, vacc);
    }
    *s = _mm512_reduce_add_ps(vacc);
#else
    float sumf = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const float d_w = GGML_FP16_TO_FP32(x[i].d);
        const float yd0 = y[i].d[0], yd1 = y[i].d[1], yd2 = y[i].d[2], yd3 = y[i].d[3];
        float dm[16];
        for (int m = 0; m < 8; ++m) {
            dm[m]     = d_w * (float)((x[i].sc[m] & 0x0Fu) + 1u);
            dm[m + 8] = d_w * (float)((x[i].sc[m] >> 4)    + 1u);
        }
        uint64_t s0, s1, s2, gm, hi_bits;
        memcpy(&s0,      x[i].sgn +  0, 8);
        memcpy(&s1,      x[i].sgn +  8, 8);
        memcpy(&s2,      x[i].sgn + 16, 8);
        memcpy(&gm,      x[i].sgn + 24, 8);
        memcpy(&hi_bits, x[i].idx_hi,   8);

        for (int m = 0; m < 16; ++m) {
            int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            for (int t = 0; t < 4; ++t) {
                const int j = 4 * m + t;
                const uint8_t lo  = (j < 32) ? (x[i].idx_lo[j] & 0x0Fu) : (x[i].idx_lo[j - 32] >> 4);
                const uint8_t hi  = (uint8_t)((hi_bits >> j) & 1ULL);
                const uint8_t idx = (uint8_t)(lo | (hi << 4));
                const uint8_t cb3p = D4PS32_CB3_PAR[idx];
                const uint8_t par = (cb3p >> 7) & 1u;

                const uint8_t b0 = (uint8_t)((s0 >> j) & 1ULL);
                const uint8_t b1 = (uint8_t)((s1 >> j) & 1ULL);
                const uint8_t b2 = (uint8_t)((s2 >> j) & 1ULL);
                const uint8_t gb = (uint8_t)((gm >> j) & 1ULL);
                const uint8_t b3 = (uint8_t)(b0 ^ b1 ^ b2 ^ par);

                int32_t w0 = (int32_t)(D4PS32_CB0[idx] + (b0 ? 2u : 0u)); if (b0 ^ gb) w0 = -w0;
                int32_t w1 = (int32_t)(D4PS32_CB1[idx] + (b1 ? 2u : 0u)); if (b1 ^ gb) w1 = -w1;
                int32_t w2 = (int32_t)(D4PS32_CB2[idx] + (b2 ? 2u : 0u)); if (b2 ^ gb) w2 = -w2;
                int32_t w3 = (int32_t)((cb3p & 0x0Fu)  + (b3 ? 2u : 0u)); if (b3 ^ gb) w3 = -w3;

                d0 += w0 * ((int32_t)y[i].yu[j +   0] - 128);
                d1 += w1 * ((int32_t)y[i].yu[j +  64] - 128);
                d2 += w2 * ((int32_t)y[i].yu[j + 128] - 128);
                d3 += w3 * ((int32_t)y[i].yu[j + 192] - 128);
            }
            sumf += dm[m] * (yd0 * (float)d0 + yd1 * (float)d1 + yd2 * (float)d2 + yd3 * (float)d3);
        }
    }
    *s = sumf;
#endif
}
"""


D4PS32_REPACK_CPP = r"""
// ============================================================================
// D4PS32 (v8): 8-row repacked tile + register-resident AVX-512 VBMI+VNNI GEMV/GEMM
// ============================================================================
struct block_d4ps32x8 {
    ggml_half d[8];           //  16 B: fp16 super-scales for rows 0..7
    uint8_t   sc[8][8];       //  64 B: 16 x 4-bit lane scales per row
    uint8_t   sgn[8][32];     // 256 B: 4 x uint64_t (s0, s1, s2, gm) per row
    uint8_t   idx_lo[8][32];  // 256 B: low 4 bits of 64 5-bit indices per row
    uint8_t   idx_hi[8][8];   //  64 B: bit 4 of 64 5-bit indices (uint64_t) per row
};
static_assert(sizeof(block_d4ps32x8) == 8 * sizeof(block_d4ps32), "block_d4ps32x8 size mismatch");

static int repack_d4ps32_to_d4ps32_8(struct ggml_tensor * t, const void * GGML_RESTRICT data, size_t data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_D4PS32);
    constexpr int nrows_interleaved = 8;

    block_d4ps32x8 * dst = (block_d4ps32x8 *) t->data;
    const block_d4ps32 * src = (const block_d4ps32 *) data;
    const int64_t nrow = ggml_nrows(t);
    const int64_t nblocks = t->ne[0] / QK_D4PS32;

    GGML_ASSERT(data_size == (size_t)(nrow * nblocks) * sizeof(block_d4ps32));
    if (t->ne[1] % nrows_interleaved != 0 || t->ne[0] % QK_D4PS32 != 0) {
        return -1;
    }

    for (int64_t b = 0; b < nrow; b += nrows_interleaved) {
        for (int64_t x = 0; x < nblocks; ++x) {
            block_d4ps32x8 * tile = dst++;
            for (int r = 0; r < 8; ++r) {
                const block_d4ps32 * w = &src[x + (b + r) * nblocks];
                tile->d[r] = w->d;
                memcpy(tile->sc[r],     w->sc,     8);
                memcpy(tile->sgn[r],    w->sgn,    32);
                memcpy(tile->idx_lo[r], w->idx_lo, 32);
                memcpy(tile->idx_hi[r], w->idx_hi, 8);
            }
        }
    }
    return 0;
}

#if defined(__AVX512VBMI__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
static inline void d4ps32_decode_row_c_avx512(
    const block_d4ps32x8 * GGML_RESTRICT tile, int r,
    __m512i cb0, __m512i cb1, __m512i cb2, __m512i cb3_par,
    __m256i m0f, __m128i m0f_128, __m512i m0f_512, __m512i bit4, __m512i two_i8, __m512i one_i32,
    __m512i & m0, __m512i & m1, __m512i & m2, __m512i & m3,
    __mmask64 & kt0, __mmask64 & kt1, __mmask64 & kt2, __mmask64 & kt3,
    __m512 & vdw)
{
    const __m256i raw_lo = _mm256_loadu_si256((const __m256i *)tile->idx_lo[r]);
    const __m256i lo0    = _mm256_and_si256(raw_lo, m0f);
    const __m256i lo1    = _mm256_and_si256(_mm256_srli_epi16(raw_lo, 4), m0f);
    const __m512i v_lo   = _mm512_inserti64x4(_mm512_castsi256_si512(lo0), lo1, 1);

    uint64_t u_hi, u_s0, u_s1, u_s2, u_gm;
    memcpy(&u_hi, tile->idx_hi[r],   8);
    memcpy(&u_s0, tile->sgn[r] +  0, 8);
    memcpy(&u_s1, tile->sgn[r] +  8, 8);
    memcpy(&u_s2, tile->sgn[r] + 16, 8);
    memcpy(&u_gm, tile->sgn[r] + 24, 8);
    const __mmask64 khi = _cvtu64_mask64(u_hi);
    const __mmask64 ks0 = _cvtu64_mask64(u_s0);
    const __mmask64 ks1 = _cvtu64_mask64(u_s1);
    const __mmask64 ks2 = _cvtu64_mask64(u_s2);
    const __mmask64 kgm = _cvtu64_mask64(u_gm);

    const __m512i v_idx  = _mm512_mask_add_epi8(v_lo, khi, v_lo, bit4);
    const __m512i c0     = _mm512_permutexvar_epi8(v_idx, cb0);
    const __m512i c1     = _mm512_permutexvar_epi8(v_idx, cb1);
    const __m512i c2     = _mm512_permutexvar_epi8(v_idx, cb2);
    const __m512i c3_raw = _mm512_permutexvar_epi8(v_idx, cb3_par);
    const __mmask64 kpar = _mm512_movepi8_mask(c3_raw);
    const __m512i c3     = _mm512_and_si512(c3_raw, m0f_512);
    const __mmask64 ks3  = _kxor_mask64(_kxor_mask64(ks0, ks1), _kxor_mask64(ks2, kpar));

    m0 = _mm512_mask_add_epi8(c0, ks0, c0, two_i8);
    m1 = _mm512_mask_add_epi8(c1, ks1, c1, two_i8);
    m2 = _mm512_mask_add_epi8(c2, ks2, c2, two_i8);
    m3 = _mm512_mask_add_epi8(c3, ks3, c3, two_i8);

    kt0 = _kxor_mask64(ks0, kgm);
    kt1 = _kxor_mask64(ks1, kgm);
    kt2 = _kxor_mask64(ks2, kgm);
    kt3 = _kxor_mask64(ks3, kgm);

    const __m128i raw_sc = _mm_loadl_epi64((const __m128i *)tile->sc[r]);
    const __m128i sc_lo  = _mm_and_si128(raw_sc, m0f_128);
    const __m128i sc_hi  = _mm_and_si128(_mm_srli_epi16(raw_sc, 4), m0f_128);
    const __m128i sc_16  = _mm_unpacklo_epi64(sc_lo, sc_hi);
    const __m512  vsc    = _mm512_cvtepi32_ps(_mm512_add_epi32(_mm512_cvtepu8_epi32(sc_16), one_i32));
    vdw = _mm512_mul_ps(_mm512_set1_ps(GGML_FP16_TO_FP32(tile->d[r])), vsc);
}
#endif

static void ggml_gemv_d4ps32_8x1_dt9_act(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    GGML_UNUSED(bs);
    GGML_UNUSED(nr);
    const int nb = n / QK_D4PS32;
    const int ntiles = nc / 8;
    const block_d4ps32x8 * GGML_RESTRICT T = (const block_d4ps32x8 *)vx;
    const block_dt9_act  * GGML_RESTRICT Y = (const block_dt9_act  *)vy;

#if defined(__AVX512VBMI__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
    const __m512i cb0     = _mm512_loadu_si512((const __m512i *)D4PS32_CB0);
    const __m512i cb1     = _mm512_loadu_si512((const __m512i *)D4PS32_CB1);
    const __m512i cb2     = _mm512_loadu_si512((const __m512i *)D4PS32_CB2);
    const __m512i cb3_par = _mm512_loadu_si512((const __m512i *)D4PS32_CB3_PAR);
    const __m512i zero    = _mm512_setzero_si512();
    const __m512i bias    = _mm512_set1_epi8((char)0x80);
    const __m512i one_i32 = _mm512_set1_epi32(1);
    const __m512i two_i8  = _mm512_set1_epi8(2);
    const __m512i bit4    = _mm512_set1_epi8(16);
    const __m512i m0f_512 = _mm512_set1_epi8(0x0F);
    const __m256i m0f     = _mm256_set1_epi8(0x0F);
    const __m128i m0f_128 = _mm_set1_epi8(0x0F);

    for (int t = 0; t < ntiles; ++t) {
        __m512 vacc[8] = {
            _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(),
            _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()
        };
        const block_d4ps32x8 * row_tiles = T + t * nb;

        for (int l = 0; l < nb; ++l) {
            const block_d4ps32x8 * tile = &row_tiles[l];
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
                __m512i m0, m1, m2, m3;
                __mmask64 kt0, kt1, kt2, kt3;
                __m512 vdw;
                d4ps32_decode_row_c_avx512(tile, r, cb0, cb1, cb2, cb3_par,
                                           m0f, m0f_128, m0f_512, bit4, two_i8, one_i32,
                                           m0, m1, m2, m3, kt0, kt1, kt2, kt3, vdw);

                const __m512i a0 = _mm512_dpbusd_epi32(zero, m0, _mm512_mask_sub_epi8(ys0, kt0, zero, ys0));
                const __m512i a1 = _mm512_dpbusd_epi32(zero, m1, _mm512_mask_sub_epi8(ys1, kt1, zero, ys1));
                const __m512i a2 = _mm512_dpbusd_epi32(zero, m2, _mm512_mask_sub_epi8(ys2, kt2, zero, ys2));
                const __m512i a3 = _mm512_dpbusd_epi32(zero, m3, _mm512_mask_sub_epi8(ys3, kt3, zero, ys3));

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
#else
    for (int t = 0; t < ntiles; ++t) {
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        const block_d4ps32x8 * row_tiles = T + t * nb;
        for (int l = 0; l < nb; ++l) {
            const block_d4ps32x8 * tile = &row_tiles[l];
            const float yd0 = Y[l].d[0], yd1 = Y[l].d[1], yd2 = Y[l].d[2], yd3 = Y[l].d[3];
            for (int r = 0; r < 8; ++r) {
                const float d_w = GGML_FP16_TO_FP32(tile->d[r]);
                float dm[16];
                for (int m = 0; m < 8; ++m) {
                    dm[m]     = d_w * (float)((tile->sc[r][m] & 0x0Fu) + 1u);
                    dm[m + 8] = d_w * (float)((tile->sc[r][m] >> 4)    + 1u);
                }
                uint64_t s0, s1, s2, gm, hi_bits;
                memcpy(&s0,      tile->sgn[r] +  0, 8);
                memcpy(&s1,      tile->sgn[r] +  8, 8);
                memcpy(&s2,      tile->sgn[r] + 16, 8);
                memcpy(&gm,      tile->sgn[r] + 24, 8);
                memcpy(&hi_bits, tile->idx_hi[r],   8);

                for (int m = 0; m < 16; ++m) {
                    int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                    for (int k = 0; k < 4; ++k) {
                        const int j = 4 * m + k;
                        const uint8_t lo  = (j < 32) ? (tile->idx_lo[r][j] & 0x0Fu) : (tile->idx_lo[r][j - 32] >> 4);
                        const uint8_t hi  = (uint8_t)((hi_bits >> j) & 1ULL);
                        const uint8_t idx = (uint8_t)(lo | (hi << 4));
                        const uint8_t cb3p = D4PS32_CB3_PAR[idx];
                        const uint8_t par = (cb3p >> 7) & 1u;

                        const uint8_t b0 = (uint8_t)((s0 >> j) & 1ULL);
                        const uint8_t b1 = (uint8_t)((s1 >> j) & 1ULL);
                        const uint8_t b2 = (uint8_t)((s2 >> j) & 1ULL);
                        const uint8_t gb = (uint8_t)((gm >> j) & 1ULL);
                        const uint8_t b3 = (uint8_t)(b0 ^ b1 ^ b2 ^ par);

                        int32_t w0 = (int32_t)(D4PS32_CB0[idx] + (b0 ? 2u : 0u)); if (b0 ^ gb) w0 = -w0;
                        int32_t w1 = (int32_t)(D4PS32_CB1[idx] + (b1 ? 2u : 0u)); if (b1 ^ gb) w1 = -w1;
                        int32_t w2 = (int32_t)(D4PS32_CB2[idx] + (b2 ? 2u : 0u)); if (b2 ^ gb) w2 = -w2;
                        int32_t w3 = (int32_t)((cb3p & 0x0Fu)  + (b3 ? 2u : 0u)); if (b3 ^ gb) w3 = -w3;

                        d0 += w0 * ((int32_t)Y[l].yu[j +   0] - 128);
                        d1 += w1 * ((int32_t)Y[l].yu[j +  64] - 128);
                        d2 += w2 * ((int32_t)Y[l].yu[j + 128] - 128);
                        d3 += w3 * ((int32_t)Y[l].yu[j + 192] - 128);
                    }
                    acc[r] += dm[m] * (yd0 * (float)d0 + yd1 * (float)d1 + yd2 * (float)d2 + yd3 * (float)d3);
                }
            }
        }
        memcpy(s + t * 8, acc, 8 * sizeof(float));
    }
#endif
}

#if defined(__AVX512VBMI__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
template <int K_BLK>
static inline void d4ps32_gemm_panel_avx512(
    int nb, int ntiles, float * GGML_RESTRICT s_base, size_t bs,
    const block_d4ps32x8 * GGML_RESTRICT T,
    const dt4_act_signed * GGML_RESTRICT act_buf,
    __m512i cb0, __m512i cb1, __m512i cb2, __m512i cb3_par,
    __m512i zero, __m512i one_i32, __m512i two_i8, __m512i bit4, __m512i m0f_512,
    __m256i m0f, __m128i m0f_128)
{
    for (int t = 0; t < ntiles; ++t) {
        const block_d4ps32x8 * row_tiles = T + t * nb;
        for (int r = 0; r < 8; ++r) {
            __m512 vacc[K_BLK];
            for (int k = 0; k < K_BLK; ++k) {
                vacc[k] = _mm512_setzero_ps();
            }
            for (int l = 0; l < nb; ++l) {
                const block_d4ps32x8 * tile = &row_tiles[l];
                if (l + 1 < nb) {
                    _mm_prefetch((const char *)&row_tiles[l + 1], _MM_HINT_T0);
                }
                __m512i m0, m1, m2, m3;
                __mmask64 kt0, kt1, kt2, kt3;
                __m512 vdw;
                d4ps32_decode_row_c_avx512(tile, r, cb0, cb1, cb2, cb3_par,
                                           m0f, m0f_128, m0f_512, bit4, two_i8, one_i32,
                                           m0, m1, m2, m3, kt0, kt1, kt2, kt3, vdw);

                const dt4_act_signed * ak = act_buf + l * K_BLK;
                for (int k = 0; k < K_BLK; ++k) {
                    const __m512i ys0 = _mm512_loadu_si512((const __m512i *)(ak[k].ys +   0));
                    const __m512i ys1 = _mm512_loadu_si512((const __m512i *)(ak[k].ys +  64));
                    const __m512i ys2 = _mm512_loadu_si512((const __m512i *)(ak[k].ys + 128));
                    const __m512i ys3 = _mm512_loadu_si512((const __m512i *)(ak[k].ys + 192));

                    const __m512i a0 = _mm512_dpbusd_epi32(zero, m0, _mm512_mask_sub_epi8(ys0, kt0, zero, ys0));
                    const __m512i a1 = _mm512_dpbusd_epi32(zero, m1, _mm512_mask_sub_epi8(ys1, kt1, zero, ys1));
                    const __m512i a2 = _mm512_dpbusd_epi32(zero, m2, _mm512_mask_sub_epi8(ys2, kt2, zero, ys2));
                    const __m512i a3 = _mm512_dpbusd_epi32(zero, m3, _mm512_mask_sub_epi8(ys3, kt3, zero, ys3));

                    __m512 vf = _mm512_mul_ps(_mm512_cvtepi32_ps(a0), _mm512_set1_ps(ak[k].d[0]));
                    vf = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a1), _mm512_set1_ps(ak[k].d[1]), vf);
                    vf = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a2), _mm512_set1_ps(ak[k].d[2]), vf);
                    vf = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a3), _mm512_set1_ps(ak[k].d[3]), vf);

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

static void ggml_gemm_d4ps32_8x1_dt9_act(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int nb = n / QK_D4PS32;
    const block_dt9_act  * GGML_RESTRICT Y = (const block_dt9_act  *)vy;
    const block_d4ps32x8 * GGML_RESTRICT T = (const block_d4ps32x8 *)vx;

#if defined(__AVX512VBMI__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
    const int ntiles = nc / 8;
    const __m512i cb0     = _mm512_loadu_si512((const __m512i *)D4PS32_CB0);
    const __m512i cb1     = _mm512_loadu_si512((const __m512i *)D4PS32_CB1);
    const __m512i cb2     = _mm512_loadu_si512((const __m512i *)D4PS32_CB2);
    const __m512i cb3_par = _mm512_loadu_si512((const __m512i *)D4PS32_CB3_PAR);
    const __m512i zero    = _mm512_setzero_si512();
    const __m512i bias    = _mm512_set1_epi8((char)0x80);
    const __m512i one_i32 = _mm512_set1_epi32(1);
    const __m512i two_i8  = _mm512_set1_epi8(2);
    const __m512i bit4    = _mm512_set1_epi8(16);
    const __m512i m0f_512 = _mm512_set1_epi8(0x0F);
    const __m256i m0f     = _mm256_set1_epi8(0x0F);
    const __m128i m0f_128 = _mm_set1_epi8(0x0F);

    std::vector<dt4_act_signed> act_buf((size_t)nb * 8);
    int j = 0;
    for (; j + 8 <= nr; j += 8) {
        for (int l = 0; l < nb; ++l) {
            for (int k = 0; k < 8; ++k) {
                const block_dt9_act & src = Y[(j + k) * nb + l];
                dt4_act_signed & dst = act_buf[l * 8 + k];
                dst.d[0] = src.d[0]; dst.d[1] = src.d[1]; dst.d[2] = src.d[2]; dst.d[3] = src.d[3];
                for (int p = 0; p < 256; p += 64) {
                    _mm512_storeu_si512((__m512i *)(dst.ys + p),
                        _mm512_sub_epi8(_mm512_loadu_si512((const __m512i *)(src.yu + p)), bias));
                }
            }
        }
        d4ps32_gemm_panel_avx512<8>(nb, ntiles, s + j * bs, bs, T, act_buf.data(),
                                    cb0, cb1, cb2, cb3_par, zero, one_i32, two_i8, bit4, m0f_512, m0f, m0f_128);
    }
    const int rem = nr - j;
    if (rem >= 2) {
        for (int l = 0; l < nb; ++l) {
            for (int k = 0; k < rem; ++k) {
                const block_dt9_act & src = Y[(j + k) * nb + l];
                dt4_act_signed & dst = act_buf[l * rem + k];
                dst.d[0] = src.d[0]; dst.d[1] = src.d[1]; dst.d[2] = src.d[2]; dst.d[3] = src.d[3];
                for (int p = 0; p < 256; p += 64) {
                    _mm512_storeu_si512((__m512i *)(dst.ys + p),
                        _mm512_sub_epi8(_mm512_loadu_si512((const __m512i *)(src.yu + p)), bias));
                }
            }
        }
        switch (rem) {
            case 7: d4ps32_gemm_panel_avx512<7>(nb, ntiles, s + j * bs, bs, T, act_buf.data(), cb0, cb1, cb2, cb3_par, zero, one_i32, two_i8, bit4, m0f_512, m0f, m0f_128); break;
            case 6: d4ps32_gemm_panel_avx512<6>(nb, ntiles, s + j * bs, bs, T, act_buf.data(), cb0, cb1, cb2, cb3_par, zero, one_i32, two_i8, bit4, m0f_512, m0f, m0f_128); break;
            case 5: d4ps32_gemm_panel_avx512<5>(nb, ntiles, s + j * bs, bs, T, act_buf.data(), cb0, cb1, cb2, cb3_par, zero, one_i32, two_i8, bit4, m0f_512, m0f, m0f_128); break;
            case 4: d4ps32_gemm_panel_avx512<4>(nb, ntiles, s + j * bs, bs, T, act_buf.data(), cb0, cb1, cb2, cb3_par, zero, one_i32, two_i8, bit4, m0f_512, m0f, m0f_128); break;
            case 3: d4ps32_gemm_panel_avx512<3>(nb, ntiles, s + j * bs, bs, T, act_buf.data(), cb0, cb1, cb2, cb3_par, zero, one_i32, two_i8, bit4, m0f_512, m0f, m0f_128); break;
            case 2: d4ps32_gemm_panel_avx512<2>(nb, ntiles, s + j * bs, bs, T, act_buf.data(), cb0, cb1, cb2, cb3_par, zero, one_i32, two_i8, bit4, m0f_512, m0f, m0f_128); break;
        }
    } else if (rem == 1) {
        ggml_gemv_d4ps32_8x1_dt9_act(n, s + j * bs, bs, vx, Y + j * nb, 1, nc);
    }
#else
    for (int j = 0; j < nr; ++j) {
        ggml_gemv_d4ps32_8x1_dt9_act(n, s + j * bs, bs, vx, Y + j * nb, 1, nc);
    }
#endif
}

template <> int repack<block_d4ps32, 1, 8>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_d4ps32_to_d4ps32_8(t, data, data_size);
}
"""


def patch_file(path: str, replacements: list, marker: str = "GGML_TYPE_D4PS32") -> None:
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    if marker in text:
        print(f"  [OK] already patched: {path}")
        return
    for item in replacements:
        if isinstance(item, tuple):
            candidates = [item]
        else:
            candidates = item
        matched = False
        for old, new in candidates:
            if old in text:
                text = text.replace(old, new, 1)
                matched = True
                break
        if not matched:
            raise RuntimeError(f"Anchor not found in {path}:\n{candidates[0][0][:240]}")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"  [PATCHED] {path}")


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "."
    print(f"[apply_d4ps32_v8] Patching {root} with GGML_TYPE_D4PS32 = 152 (2.5625 bpw, 82 B / 256w)...")

    # 1. ggml/include/ggml.h
    ggml_h = os.path.join(root, "ggml/include/ggml.h")
    with open(ggml_h, "r", encoding="utf-8") as f:
        txt = f.read()
    if "GGML_TYPE_D4PS32" in txt:
        print(f"  [OK] already patched: {ggml_h}")
    else:
        import re
        m = re.search(r"([ \t]*GGML_TYPE_E8PS\s*=\s*151[^\n]*\n)([ \t]*GGML_TYPE_COUNT\s*=\s*152,)", txt)
        if not m:
            raise RuntimeError(f"Anchor not found in {ggml_h} (expected GGML_TYPE_E8PS = 151 followed by GGML_TYPE_COUNT = 152)")
        indent = re.match(r"([ \t]*)", m.group(1)).group(1)
        new_block = (
            m.group(1)
            + f"{indent}GGML_TYPE_D4PS32  = 152, // FWHT-256 + 4D D4+1/4 Lattice 32-entry VQ + 16x4b scales (2.5625 bpw)\n"
            + m.group(2).replace("152", "153")
        )
        txt = txt[:m.start()] + new_block + txt[m.end():]
        with open(ggml_h, "w", encoding="utf-8") as f:
            f.write(txt)
        print(f"  [PATCHED] {ggml_h}")

    # 2. ggml/src/ggml-common.h
    patch_file(os.path.join(root, "ggml/src/ggml-common.h"), [[
        (
            'static_assert(sizeof(block_e8ps) == 74, "wrong e8ps block size/padding");',
            'static_assert(sizeof(block_e8ps) == 74, "wrong e8ps block size/padding");\n\n'
            '// D4PS32 (v8): FWHT-256 + 4D D4+1/4 Shifted Lattice 32-entry VQ + 16x4b sub-scales (2.5625 bpw, 82 B / 256w)\n'
            '#define QK_D4PS32 256\n'
            'typedef struct {\n'
            '    ggml_half d;\n'
            '    uint8_t   sc[8];\n'
            '    uint8_t   sgn[32];\n'
            '    uint8_t   idx_lo[32];\n'
            '    uint8_t   idx_hi[8];\n'
            '} block_d4ps32;\n'
            'static_assert(sizeof(block_d4ps32) == 82, "wrong d4ps32 block size/padding");'
        ),
    ]], marker="block_d4ps32")

    # 3. ggml/src/ggml-dt9.h
    dt9_h = os.path.join(root, "ggml/src/ggml-dt9.h")
    with open(dt9_h, "r", encoding="utf-8") as f:
        txt = f.read()
    if "D4PS32_CB0" in txt:
        print(f"  [OK] already patched: {dt9_h}")
    else:
        tables = gen_d4ps32_tables_c()
        txt = txt.rstrip() + "\n" + tables + "\n"
        with open(dt9_h, "w", encoding="utf-8") as f:
            f.write(txt)
        print(f"  [PATCHED] {dt9_h}")

    # 4. ggml/src/ggml-quants.h
    patch_file(os.path.join(root, "ggml/src/ggml-quants.h"), [
        (
            "GGML_API void quantize_row_e8ps_ref  (const float * GGML_RESTRICT x, block_e8ps  * GGML_RESTRICT y, int64_t k);",
            "GGML_API void quantize_row_e8ps_ref  (const float * GGML_RESTRICT x, block_e8ps  * GGML_RESTRICT y, int64_t k);\n"
            "GGML_API void quantize_row_d4ps32_ref(const float * GGML_RESTRICT x, block_d4ps32 * GGML_RESTRICT y, int64_t k);"
        ),
        (
            "GGML_API void dequantize_row_e8ps  (const block_e8ps  * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k);",
            "GGML_API void dequantize_row_e8ps  (const block_e8ps  * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k);\n"
            "GGML_API void dequantize_row_d4ps32(const block_d4ps32 * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k);"
        ),
        (
            "GGML_API size_t quantize_e8ps  (const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);",
            "GGML_API size_t quantize_e8ps  (const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);\n"
            "GGML_API size_t quantize_d4ps32(const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);"
        ),
    ], marker="quantize_row_d4ps32_ref")

    # 5. ggml/src/ggml-quants.c
    quants_c_path = os.path.join(root, "ggml/src/ggml-quants.c")
    with open(quants_c_path, "r", encoding="utf-8") as f:
        qc_txt = f.read()
    old_d4ps32_q = """size_t quantize_d4ps32(const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix) {
    GGML_UNUSED(imatrix);
    assert(n_per_row % QK_D4PS32 == 0);
    const size_t row_size = ggml_row_size(GGML_TYPE_D4PS32, n_per_row);
    char * out = (char *)dst;
    for (int64_t row = 0; row < nrows; ++row) {
        quantize_row_d4ps32_ref(src + row * n_per_row, (block_d4ps32 *)(out + row * row_size), n_per_row);
    }
    return (size_t)nrows * row_size;
}"""
    chol_fn = "dt4s_build_imatrix_cholesky_256" if "dt4s_build_imatrix_cholesky_256(" in qc_txt else "dt_build_imatrix_cholesky_256"
    inv4_fn = "dt4s_invert_upper_4x4" if "dt4s_invert_upper_4x4(" in qc_txt else "dt4_invert_upper_4x4"
    d4ps32_quants_c_resolved = D4PS32_QUANTS_C.replace("dt_build_imatrix_cholesky_256", chol_fn).replace("dt4_invert_upper_4x4", inv4_fn)
    if old_d4ps32_q in qc_txt and "quantize_block_d4ps32_gptq" not in qc_txt:
        new_d4ps32_q = d4ps32_quants_c_resolved[d4ps32_quants_c_resolved.index("static void quantize_block_d4ps32_gptq("):].strip()
        qc_txt = qc_txt.replace(old_d4ps32_q, new_d4ps32_q, 1)
        with open(quants_c_path, "w", encoding="utf-8", newline="\n") as f:
            f.write(qc_txt)
        print(f"  [UPGRADED] {quants_c_path} (native CPU --imatrix Block-4D Cholesky GPTQ for D4PS32 using {chol_fn})")
    elif "quantize_block_d4ps32_gptq" in qc_txt and chol_fn == "dt4s_build_imatrix_cholesky_256" and "dt_build_imatrix_cholesky_256(" in qc_txt:
        qc_txt = qc_txt.replace("dt_build_imatrix_cholesky_256(", "dt4s_build_imatrix_cholesky_256(").replace("dt4_invert_upper_4x4(", "dt4s_invert_upper_4x4(")
        with open(quants_c_path, "w", encoding="utf-8", newline="\n") as f:
            f.write(qc_txt)
        print(f"  [FIXED] {quants_c_path} (matched Windows helper names {chol_fn} / {inv4_fn})")
    quants_c = os.path.join(root, "ggml/src/ggml-quants.c")
    with open(quants_c, "r", encoding="utf-8") as f:
        txt = f.read()
    changed_q = False
    val_anchor = "        case GGML_TYPE_E8PS:\n            {\n                VALIDATE_ROW_DATA_D_F16_IMPL(block_e8ps, data, nb);\n            } break;"
    if "case GGML_TYPE_D4PS32:" not in txt and val_anchor in txt:
        txt = txt.replace(val_anchor, val_anchor + "\n        case GGML_TYPE_D4PS32:\n            {\n                VALIDATE_ROW_DATA_D_F16_IMPL(block_d4ps32, data, nb);\n            } break;", 1)
        changed_q = True
    if "quantize_row_d4ps32_ref" not in txt:
        txt = txt + "\n" + D4PS32_QUANTS_C
        changed_q = True
    if changed_q:
        with open(quants_c, "w", encoding="utf-8") as f:
            f.write(txt)
        print(f"  [PATCHED] {quants_c}")
    else:
        print(f"  [OK] already patched: {quants_c}")
        print(f"  [PATCHED] {quants_c}")

    # 6. ggml/src/ggml-cpu/quants.h
    patch_file(os.path.join(root, "ggml/src/ggml-cpu/quants.h"), [
        (
            "void quantize_row_e8ps   (const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k);",
            "void quantize_row_e8ps   (const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k);\n"
            "void quantize_row_d4ps32 (const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k);"
        ),
        (
            "void ggml_vec_dot_e8ps_dt9_act (int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);",
            "void ggml_vec_dot_e8ps_dt9_act (int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);\n"
            "void ggml_vec_dot_d4ps32_dt9_act(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);"
        ),
    ], marker="ggml_vec_dot_d4ps32_dt9_act")

    # 7. ggml/src/ggml-cpu/quants.c
    cpu_quants_c = os.path.join(root, "ggml/src/ggml-cpu/quants.c")
    with open(cpu_quants_c, "r", encoding="utf-8") as f:
        txt = f.read()
    if "ggml_vec_dot_d4ps32_dt9_act" in txt:
        print(f"  [OK] already patched: {cpu_quants_c}")
    else:
        txt = txt + "\n" + D4PS32_CPU_QUANTS_C
        with open(cpu_quants_c, "w", encoding="utf-8") as f:
            f.write(txt)
        print(f"  [PATCHED] {cpu_quants_c}")

    # 8. ggml/src/ggml.c
    patch_file(os.path.join(root, "ggml/src/ggml.c"), [
        (
            "    [GGML_TYPE_E8PS] = {\n"
            "        .type_name                = \"e8ps\",\n"
            "        .blck_size                = QK_E8PS,\n"
            "        .type_size                = sizeof(block_e8ps),\n"
            "        .is_quantized             = true,\n"
            "        .to_float                 = (ggml_to_float_t) dequantize_row_e8ps,\n"
            "        .from_float_ref           = (ggml_from_float_t) quantize_row_e8ps_ref,\n"
            "    },",
            "    [GGML_TYPE_E8PS] = {\n"
            "        .type_name                = \"e8ps\",\n"
            "        .blck_size                = QK_E8PS,\n"
            "        .type_size                = sizeof(block_e8ps),\n"
            "        .is_quantized             = true,\n"
            "        .to_float                 = (ggml_to_float_t) dequantize_row_e8ps,\n"
            "        .from_float_ref           = (ggml_from_float_t) quantize_row_e8ps_ref,\n"
            "    },\n"
            "    [GGML_TYPE_D4PS32] = {\n"
            "        .type_name                = \"d4ps32\",\n"
            "        .blck_size                = QK_D4PS32,\n"
            "        .type_size                = sizeof(block_d4ps32),\n"
            "        .is_quantized             = true,\n"
            "        .to_float                 = (ggml_to_float_t) dequantize_row_d4ps32,\n"
            "        .from_float_ref           = (ggml_from_float_t) quantize_row_d4ps32_ref,\n"
            "    },"
        ),
        (
            "        case GGML_TYPE_E8PS:    result = quantize_e8ps   (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;",
            "        case GGML_TYPE_E8PS:    result = quantize_e8ps   (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;\n"
            "        case GGML_TYPE_D4PS32:  result = quantize_d4ps32 (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;"
        ),
    ])

    # 9. ggml/src/ggml-cpu/ggml-cpu.c
    patch_file(os.path.join(root, "ggml/src/ggml-cpu/ggml-cpu.c"), [
        (
            "    [GGML_TYPE_E8PS] = {\n"
            "        .from_float               = quantize_row_e8ps,\n"
            "        .vec_dot                  = ggml_vec_dot_e8ps_dt9_act,\n"
            "        .vec_dot_type             = GGML_TYPE_DT9_ACT,\n"
            "        .nrows                    = 1,\n"
            "    },",
            "    [GGML_TYPE_E8PS] = {\n"
            "        .from_float               = quantize_row_e8ps,\n"
            "        .vec_dot                  = ggml_vec_dot_e8ps_dt9_act,\n"
            "        .vec_dot_type             = GGML_TYPE_DT9_ACT,\n"
            "        .nrows                    = 1,\n"
            "    },\n"
            "    [GGML_TYPE_D4PS32] = {\n"
            "        .from_float               = quantize_row_d4ps32,\n"
            "        .vec_dot                  = ggml_vec_dot_d4ps32_dt9_act,\n"
            "        .vec_dot_type             = GGML_TYPE_DT9_ACT,\n"
            "        .nrows                    = 1,\n"
            "    },"
        ),
    ])

    # 10. ggml/src/ggml-cpu/ops.cpp
    ops_cpp = os.path.join(root, "ggml/src/ggml-cpu/ops.cpp")
    with open(ops_cpp, "r", encoding="utf-8") as f:
        txt = f.read()
    if "GGML_TYPE_D4PS32" in txt:
        print(f"  [OK] already patched: {ops_cpp}")
    else:
        count = txt.count("case GGML_TYPE_E8PS:")
        if count == 0:
            raise RuntimeError(f"Anchor 'case GGML_TYPE_E8PS:' not found in {ops_cpp}")
        txt = txt.replace(
            "case GGML_TYPE_E8PS:",
            "case GGML_TYPE_E8PS:\n        case GGML_TYPE_D4PS32:"
        )
        with open(ops_cpp, "w", encoding="utf-8") as f:
            f.write(txt)
        print(f"  [PATCHED] {ops_cpp} ({count} switch cases)")

    # 11a. Auto-upgrade existing D4PS32 repack.cpp to _kxor_mask64 (zero GPR round-trip)
    repack_path = os.path.join(root, "ggml/src/ggml-cpu/repack.cpp")
    if os.path.exists(repack_path):
        rp_txt = open(repack_path, "r", encoding="utf-8").read()
        if "d4ps32_decode_row_c_avx512" in rp_txt and "_kxor_mask64" not in rp_txt:
            s_idx = rp_txt.index("// D4PS32 (v8):")
            e_idx = rp_txt.index("template <> int repack<block_d4ps32", s_idx)
            new_body = D4PS32_REPACK_CPP.split("// D4PS32 (v8):")[1].split("template <> int repack<block_d4ps32")[0]
            rp_txt = rp_txt[:s_idx] + "// D4PS32 (v8):" + new_body + rp_txt[e_idx:]
            open(repack_path, "w", encoding="utf-8", newline="\n").write(rp_txt)
            print(f"  [UPGRADED] {repack_path} (_kxor_mask64 zero-GPR-stall AVX-512 decode)")

    # 11. ggml/src/ggml-cpu/repack.cpp
    patch_file(os.path.join(root, "ggml/src/ggml-cpu/repack.cpp"), [
        (
            "template <> int repack<block_e8ps, 1, 8>(struct ggml_tensor * t, const void * data, size_t data_size) {\n"
            "    return repack_e8ps_to_e8ps_8(t, data, data_size);\n"
            "}",
            "template <> int repack<block_e8ps, 1, 8>(struct ggml_tensor * t, const void * data, size_t data_size) {\n"
            "    return repack_e8ps_to_e8ps_8(t, data, data_size);\n"
            "}\n" + D4PS32_REPACK_CPP
        ),
        (
            "template <> void gemv<block_e8ps, 1, 8, GGML_TYPE_DT9_ACT>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {\n"
            "    ggml_gemv_e8ps_8x1_dt9_act(n, s, bs, vx, vy, nr, nc);\n"
            "}",
            "template <> void gemv<block_e8ps, 1, 8, GGML_TYPE_DT9_ACT>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {\n"
            "    ggml_gemv_e8ps_8x1_dt9_act(n, s, bs, vx, vy, nr, nc);\n"
            "}\n"
            "template <> void gemv<block_d4ps32, 1, 8, GGML_TYPE_DT9_ACT>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {\n"
            "    ggml_gemv_d4ps32_8x1_dt9_act(n, s, bs, vx, vy, nr, nc);\n"
            "}"
        ),
        (
            "template <> void gemm<block_e8ps, 1, 8, GGML_TYPE_DT9_ACT>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {\n"
            "    ggml_gemm_e8ps_8x1_dt9_act(n, s, bs, vx, vy, nr, nc);\n"
            "}",
            "template <> void gemm<block_e8ps, 1, 8, GGML_TYPE_DT9_ACT>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {\n"
            "    ggml_gemm_e8ps_8x1_dt9_act(n, s, bs, vx, vy, nr, nc);\n"
            "}\n"
            "template <> void gemm<block_d4ps32, 1, 8, GGML_TYPE_DT9_ACT>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {\n"
            "    ggml_gemm_d4ps32_8x1_dt9_act(n, s, bs, vx, vy, nr, nc);\n"
            "}"
        ),
        (
            "    static const ggml::cpu::repack::tensor_traits<block_e8ps, 1, 8, GGML_TYPE_DT9_ACT> e8ps_8x1_dt9_act;",
            "    static const ggml::cpu::repack::tensor_traits<block_e8ps, 1, 8, GGML_TYPE_DT9_ACT> e8ps_8x1_dt9_act;\n"
            "    // instance for D4PS32 (8-row register-resident 4D D4+1/4 32-entry VQ + 16x4b scales)\n"
            "    static const ggml::cpu::repack::tensor_traits<block_d4ps32, 1, 8, GGML_TYPE_DT9_ACT> d4ps32_8x1_dt9_act;"
        ),
        (
            "    } else if (cur->type == GGML_TYPE_E8PS) {\n"
            "        if (ggml_cpu_has_avx2()) {\n"
            "            if (cur->ne[1] % 8 == 0) {\n"
            "                return &e8ps_8x1_dt9_act;\n"
            "            }\n"
            "        }",
            "    } else if (cur->type == GGML_TYPE_E8PS) {\n"
            "        if (ggml_cpu_has_avx2()) {\n"
            "            if (cur->ne[1] % 8 == 0) {\n"
            "                return &e8ps_8x1_dt9_act;\n"
            "            }\n"
            "        }\n"
            "    } else if (cur->type == GGML_TYPE_D4PS32) {\n"
            "        if (ggml_cpu_has_avx2()) {\n"
            "            if (cur->ne[1] % 8 == 0) {\n"
            "                return &d4ps32_8x1_dt9_act;\n"
            "            }\n"
            "        }"
        ),
    ])

    # 12. include/llama.h
    patch_file(os.path.join(root, "include/llama.h"), [
        (
            "        LLAMA_FTYPE_MOSTLY_E8PS          = 151, // FWHT-256 + 8D E8+1/4 Lattice 256-entry VQ + 16x 4-bit sub-scales (2.3125 bpw)",
            "        LLAMA_FTYPE_MOSTLY_E8PS          = 151, // FWHT-256 + 8D E8+1/4 Lattice 256-entry VQ + 16x 4-bit sub-scales (2.3125 bpw)\n"
            "        LLAMA_FTYPE_MOSTLY_D4PS32        = 152, // FWHT-256 + 4D D4+1/4 Lattice 32-entry VQ + 16x 4-bit sub-scales (2.5625 bpw)"
        ),
    ], marker="LLAMA_FTYPE_MOSTLY_D4PS32")

    # 13. src/llama-model-loader.cpp
    patch_file(os.path.join(root, "src/llama-model-loader.cpp"), [
        (
            '        case LLAMA_FTYPE_MOSTLY_E8PS:      name = LLAMA_FTYPE_PREFIX "E8PS - 2.3125 bpw FWHT-256 8D E8+1/4 Lattice VQ + 16x 4b scales"; break;',
            '        case LLAMA_FTYPE_MOSTLY_E8PS:      name = LLAMA_FTYPE_PREFIX "E8PS - 2.3125 bpw FWHT-256 8D E8+1/4 Lattice VQ + 16x 4b scales"; break;\n'
            '        case LLAMA_FTYPE_MOSTLY_D4PS32:    name = LLAMA_FTYPE_PREFIX "D4PS32 - 2.5625 bpw FWHT-256 4D D4+1/4 Lattice 32e VQ + 16x 4b scales"; break;'
        ),
        (
            "            case GGML_TYPE_E8PS:    ftype = LLAMA_FTYPE_MOSTLY_E8PS;    break;",
            "            case GGML_TYPE_E8PS:    ftype = LLAMA_FTYPE_MOSTLY_E8PS;    break;\n"
            "            case GGML_TYPE_D4PS32:  ftype = LLAMA_FTYPE_MOSTLY_D4PS32;  break;"
        ),
    ])

    # 14. src/llama-quant.cpp
    patch_file(os.path.join(root, "src/llama-quant.cpp"), [
        (
            "        case GGML_TYPE_E8PS:   return GGML_TYPE_Q4_0;",
            "        case GGML_TYPE_E8PS:   return GGML_TYPE_Q4_0;\n"
            "        case GGML_TYPE_D4PS32: return GGML_TYPE_Q4_0;"
        ),
        (
            "|| ftype == LLAMA_FTYPE_MOSTLY_E8PS) {\n                new_type = GGML_TYPE_Q4_K;",
            "|| ftype == LLAMA_FTYPE_MOSTLY_E8PS || ftype == LLAMA_FTYPE_MOSTLY_D4PS32) {\n                new_type = GGML_TYPE_Q4_K;"
        ),
        (
            "|| ftype == LLAMA_FTYPE_MOSTLY_E8PS) {\n        if (category_is_attn_v(category)) {",
            "|| ftype == LLAMA_FTYPE_MOSTLY_E8PS || ftype == LLAMA_FTYPE_MOSTLY_D4PS32) {\n        if (category_is_attn_v(category)) {"
        ),
        (
            "        case LLAMA_FTYPE_MOSTLY_E8PS:    return GGML_TYPE_E8PS;",
            "        case LLAMA_FTYPE_MOSTLY_E8PS:    return GGML_TYPE_E8PS;\n"
            "        case LLAMA_FTYPE_MOSTLY_D4PS32:  return GGML_TYPE_D4PS32;"
        ),
    ])

    # 15. tools/quantize/quantize.cpp
    patch_file(os.path.join(root, "tools/quantize/quantize.cpp"), [
        (
            '    { "E8PS",     LLAMA_FTYPE_MOSTLY_E8PS,     " 2.3125 bpw FWHT-256 8D E8+1/4 Lattice VQ + 16x 4-bit sub-scales", },',
            '    { "E8PS",     LLAMA_FTYPE_MOSTLY_E8PS,     " 2.3125 bpw FWHT-256 8D E8+1/4 Lattice VQ + 16x 4-bit sub-scales", },\n'
            '    { "D4PS32",   LLAMA_FTYPE_MOSTLY_D4PS32,   " 2.5625 bpw FWHT-256 4D D4+1/4 Lattice 32e VQ + 16x 4-bit sub-scales", },'
        ),
    ], marker="LLAMA_FTYPE_MOSTLY_D4PS32")

    # 16. tests/test-quantize-fns.cpp
    patch_file(os.path.join(root, "tests/test-quantize-fns.cpp"), [
        [
            (
                "|| type == GGML_TYPE_E8PS ? MAX_QUANTIZATION_TOTAL_ERROR_TERNARY :",
                "|| type == GGML_TYPE_E8PS || type == GGML_TYPE_D4PS32 ? MAX_QUANTIZATION_TOTAL_ERROR_TERNARY :"
            ),
            (
                "type == GGML_TYPE_E8PS    ? MAX_QUANTIZATION_TOTAL_ERROR_2BITS :",
                "type == GGML_TYPE_E8PS || type == GGML_TYPE_D4PS32 ? MAX_QUANTIZATION_TOTAL_ERROR_2BITS :"
            ),
        ],
        [
            (
                "|| type == GGML_TYPE_E8PS\n                ? MAX_DOT_PRODUCT_ERROR_BINARY",
                "|| type == GGML_TYPE_E8PS || type == GGML_TYPE_D4PS32\n                ? MAX_DOT_PRODUCT_ERROR_BINARY"
            ),
            (
                ": type == GGML_TYPE_E8PS ? MAX_DOT_PRODUCT_ERROR_TERNARY",
                ": type == GGML_TYPE_E8PS || type == GGML_TYPE_D4PS32 ? MAX_DOT_PRODUCT_ERROR_TERNARY"
            ),
        ],
    ])

    print("[apply_d4ps32_v8] DONE!")


if __name__ == "__main__":
    main()
