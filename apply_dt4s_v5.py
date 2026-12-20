#!/usr/bin/env python3
"""Add GGML_TYPE_DT4S (149, 2.8125 bpw, 90 B / 256 weights, 16x 4-bit lane scales) to llama_dt9."""
import pathlib, sys

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
print(f"Patching llama.cpp tree at: {ROOT}")

def patch_file(rel: str, old: str, new: str, count: int = 1, optional: bool = False):
    p = ROOT / rel
    if not p.exists():
        if optional:
            print(f"Skipped missing optional file {rel}")
            return
        raise FileNotFoundError(str(p))
    txt = p.read_text(encoding="utf-8").replace("\r\n", "\n")
    if new in txt:
        print(f"Already patched {rel} (skipping)")
        return
    n = txt.count(old)
    if n != count:
        if optional:
            print(f"Skipped optional hunk in {rel} (anchor not found)")
            return
        raise AssertionError(f"{rel}: expected {count} occurrences of anchor, found {n}:\n{old[:160]}")
    p.write_text(txt.replace(old, new, count), encoding="utf-8", newline="\n")
    print(f"Patched {rel} ({count}x)")

# 1. ggml/include/ggml.h
patch_file(
    "ggml/include/ggml.h",
    """        GGML_TYPE_DT4     = 148, // FWHT-256 + 4D Vector Quantization 64-entry ZMM-Resident (2.5625 bpw)
        GGML_TYPE_COUNT   = 149,""",
    """        GGML_TYPE_DT4     = 148, // FWHT-256 + 4D Vector Quantization 64-entry ZMM-Resident (2.5625 bpw)
        GGML_TYPE_DT4S    = 149, // FWHT-256 + 4D VQ 64-entry + 16x 4-bit lane scales (2.8125 bpw)
        GGML_TYPE_COUNT   = 150,""",
)

# 2. ggml/src/ggml-common.h
patch_file(
    "ggml/src/ggml-common.h",
    """static_assert(sizeof(block_dt4) == 82, "wrong dt4 block size/padding");""",
    """static_assert(sizeof(block_dt4) == 82, "wrong dt4 block size/padding");

// FWHT-256 + 4D VQ 64-entry + 16x 4-bit lane-aligned sub-block scales (2.8125 bpw, 90 B / 256 weights)
#define QK_DT4S 256
typedef struct {
    ggml_half d;          // fp16 super-scale for 256 rotated weights (2 B)
    uint8_t   sc[8];      // 16 x 4-bit scales (q in 0..15 -> (q+1)*d): low=lanes 0..7, high=lanes 8..15 (8 B)
    uint8_t   sgn[32];    // 4 x 64-bit sign masks for g=0..3 (32 B)
    uint8_t   idx_lo[32]; // low 4 bits of 64 6-bit indices (32 B)
    uint8_t   idx_hi[16]; // high 2 bits of 64 6-bit indices (16 B)
} block_dt4s;
static_assert(sizeof(block_dt4s) == 90, "wrong dt4s block size/padding");""",
)

# 3. ggml/src/ggml-quants.h
patch_file(
    "ggml/src/ggml-quants.h",
    "GGML_API void quantize_row_dt4_ref   (const float * GGML_RESTRICT x, block_dt4  * GGML_RESTRICT y, int64_t k);",
    """GGML_API void quantize_row_dt4_ref   (const float * GGML_RESTRICT x, block_dt4  * GGML_RESTRICT y, int64_t k);
GGML_API void quantize_row_dt4s_ref  (const float * GGML_RESTRICT x, block_dt4s * GGML_RESTRICT y, int64_t k);""",
)
patch_file(
    "ggml/src/ggml-quants.h",
    "GGML_API void dequantize_row_dt4   (const block_dt4  * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k);",
    """GGML_API void dequantize_row_dt4   (const block_dt4  * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k);
GGML_API void dequantize_row_dt4s  (const block_dt4s * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k);""",
)
patch_file(
    "ggml/src/ggml-quants.h",
    "GGML_API size_t quantize_dt4   (const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);",
    """GGML_API size_t quantize_dt4   (const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);
GGML_API size_t quantize_dt4s  (const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);""",
)

# 4. ggml/src/ggml-cpu/quants.h
patch_file(
    "ggml/src/ggml-cpu/quants.h",
    "void quantize_row_dt4    (const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k);",
    """void quantize_row_dt4    (const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k);
void quantize_row_dt4s   (const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k);""",
)
patch_file(
    "ggml/src/ggml-cpu/quants.h",
    "void ggml_vec_dot_dt4_dt9_act (int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);",
    """void ggml_vec_dot_dt4_dt9_act (int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);
void ggml_vec_dot_dt4s_dt9_act(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);""",
)

# 5. ggml/src/ggml.c
patch_file(
    "ggml/src/ggml.c",
    """    [GGML_TYPE_DT4] = {
        .type_name                = "dt4",
        .blck_size                = QK_DT4,
        .type_size                = sizeof(block_dt4),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_dt4,
        .from_float_ref           = (ggml_from_float_t) quantize_row_dt4_ref,
    },""",
    """    [GGML_TYPE_DT4] = {
        .type_name                = "dt4",
        .blck_size                = QK_DT4,
        .type_size                = sizeof(block_dt4),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_dt4,
        .from_float_ref           = (ggml_from_float_t) quantize_row_dt4_ref,
    },
    [GGML_TYPE_DT4S] = {
        .type_name                = "dt4s",
        .blck_size                = QK_DT4S,
        .type_size                = sizeof(block_dt4s),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_dt4s,
        .from_float_ref           = (ggml_from_float_t) quantize_row_dt4s_ref,
    },""",
)
patch_file(
    "ggml/src/ggml.c",
    "        case GGML_TYPE_DT4:     result = quantize_dt4    (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;",
    """        case GGML_TYPE_DT4:     result = quantize_dt4    (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_DT4S:    result = quantize_dt4s   (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;""",
)

# 6. ggml/src/ggml-cpu/ggml-cpu.c
patch_file(
    "ggml/src/ggml-cpu/ggml-cpu.c",
    """    [GGML_TYPE_DT4] = {
        .from_float               = quantize_row_dt4,
        .vec_dot                  = ggml_vec_dot_dt4_dt9_act,
        .vec_dot_type             = GGML_TYPE_DT9_ACT,
        .nrows                    = 1,
    },""",
    """    [GGML_TYPE_DT4] = {
        .from_float               = quantize_row_dt4,
        .vec_dot                  = ggml_vec_dot_dt4_dt9_act,
        .vec_dot_type             = GGML_TYPE_DT9_ACT,
        .nrows                    = 1,
    },
    [GGML_TYPE_DT4S] = {
        .from_float               = quantize_row_dt4s,
        .vec_dot                  = ggml_vec_dot_dt4s_dt9_act,
        .vec_dot_type             = GGML_TYPE_DT9_ACT,
        .nrows                    = 1,
    },""",
)

# 7. ggml/src/ggml-cpu/ops.cpp (all 7 switch cases)
patch_file(
    "ggml/src/ggml-cpu/ops.cpp",
    "        case GGML_TYPE_DT4:\n",
    "        case GGML_TYPE_DT4:\n        case GGML_TYPE_DT4S:\n",
    count=7,
)

# 8. ggml/src/ggml-quants.c (validate + quantize_row_dt4s_ref + dequantize_row_dt4s + quantize_block_dt4s_gptq + quantize_dt4s)
patch_file(
    "ggml/src/ggml-quants.c",
    """        case GGML_TYPE_DT4:
            {
                VALIDATE_ROW_DATA_D_F16_IMPL(block_dt4, data, nb);
            } break;""",
    """        case GGML_TYPE_DT4:
            {
                VALIDATE_ROW_DATA_D_F16_IMPL(block_dt4, data, nb);
            } break;
        case GGML_TYPE_DT4S:
            {
                VALIDATE_ROW_DATA_D_F16_IMPL(block_dt4s, data, nb);
            } break;""",
)

DT4S_QUANTS_IMPL = r"""
// ============================================================================
// DT4S (v5): FWHT-256 + 4D VQ 64-entry + 16x 4-bit lane scales (2.8125 bpw, 90 B / 256 w)
// ============================================================================

static bool dt4s_build_imatrix_cholesky_256(const float * GGML_RESTRICT qw, const int * perm, float * GGML_RESTRICT U_out) {
    double sum = 0.0;
    double wmin = 1e300;
    double wmax = 0.0;
    for (int j = 0; j < 256; ++j) {
        double v = (isfinite(qw[j]) && qw[j] > 0.0f) ? (double)qw[j] : 0.0;
        sum += v;
        if (v < wmin) wmin = v;
        if (v > wmax) wmax = v;
    }
    if (sum <= 0.0 || wmax <= 1.01 * wmin) {
        return false;
    }
    const double mean = sum * (1.0 / 256.0);
    const double damp = 0.01 * mean;
    float inv_w[256];
    for (int j = 0; j < 256; ++j) {
        double v = (isfinite(qw[j]) && qw[j] > 0.0f) ? (double)qw[j] : 0.0;
        inv_w[j] = (float)(mean / (v + damp));
    }
    dt9_fwht_256_scalar(inv_w);
    for (int j = 0; j < 256; ++j) {
        inv_w[j] *= 0.0625f;
    }
    double * M = (double *) malloc(256 * 256 * sizeof(double));
    if (!M) {
        return false;
    }
    for (int r = 0; r < 256; ++r) {
        const int pr = perm ? perm[r] : r;
        double * Mr = M + r * 256;
        for (int c = r; c < 256; ++c) {
            const int pc = perm ? perm[c] : c;
            Mr[c] = (double)inv_w[pr ^ pc];
        }
    }
    bool ok = true;
    for (int i = 0; i < 256; ++i) {
        double * Mi = M + i * 256;
        double diag = Mi[i];
        if (!(diag > 1e-12)) {
            ok = false;
            break;
        }
        double r = sqrt(diag);
        double inv_r = 1.0 / r;
        Mi[i] = r;
        for (int j = i + 1; j < 256; ++j) {
            Mi[j] *= inv_r;
        }
        for (int j = i + 1; j < 256; ++j) {
            double mij = Mi[j];
            double * Mj = M + j * 256;
            for (int k = j; k < 256; ++k) {
                Mj[k] -= mij * Mi[k];
            }
        }
    }
    if (ok) {
        for (int r = 0; r < 256; ++r) {
            const double * Mr = M + r * 256;
            float * Ur = U_out + r * 256;
            for (int c = 0; c < r; ++c) {
                Ur[c] = 0.0f;
            }
            for (int c = r; c < 256; ++c) {
                Ur[c] = (float)Mr[c];
            }
        }
    }
    free(M);
    return ok;
}

static void dt4s_invert_upper_4x4(const float U[4][4], float inv_U[4][4], float A_out[4][4]) {
    memset(inv_U, 0, 16 * sizeof(float));
    const float d0 = 1.0f / U[0][0];
    const float d1 = 1.0f / U[1][1];
    const float d2 = 1.0f / U[2][2];
    const float d3 = 1.0f / U[3][3];
    inv_U[0][0] = d0;
    inv_U[1][1] = d1;
    inv_U[2][2] = d2;
    inv_U[3][3] = d3;
    inv_U[0][1] = -U[0][1] * d0 * d1;
    inv_U[1][2] = -U[1][2] * d1 * d2;
    inv_U[2][3] = -U[2][3] * d2 * d3;
    inv_U[0][2] = -(U[0][1] * inv_U[1][2] + U[0][2] * d2) * d0;
    inv_U[1][3] = -(U[1][2] * inv_U[2][3] + U[1][3] * d3) * d1;
    inv_U[0][3] = -(U[0][1] * inv_U[1][3] + U[0][2] * inv_U[2][3] + U[0][3] * d3) * d0;
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            float acc = 0.0f;
            const int k0 = (r > c) ? r : c;
            for (int k = k0; k < 4; ++k) {
                acc += inv_U[r][k] * inv_U[c][k];
            }
            A_out[r][c] = acc;
        }
    }
}

void quantize_row_dt4s_ref(const float * GGML_RESTRICT x, block_dt4s * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_DT4S == 0);
    const int nb = (int)(k / QK_DT4S);

    static float cb_rms = 0.0f;
    if (cb_rms == 0.0f) {
        double s2 = 0.0;
        for (int c = 0; c < 64; ++c) {
            s2 += (double)DT4_CB_NORM2[c];
        }
        cb_rms = (float)sqrt(s2 / (64.0 * 4.0));
    }

    for (int i = 0; i < nb; ++i) {
        float buf[QK_DT4S];
        memcpy(buf, x + i * QK_DT4S, QK_DT4S * sizeof(float));
        dt9_apply_signs_256_scalar(buf);
        dt9_fwht_256_scalar(buf);

        double sum_sq = 0.0;
        for (int m = 0; m < QK_DT4S; ++m) {
            sum_sq += (double)buf[m] * (double)buf[m];
        }
        if (sum_sq < 1e-24) {
            memset(&y[i], 0, sizeof(block_dt4s));
            continue;
        }

        uint8_t  best_idx[64];
        uint64_t s_mask[4] = {0, 0, 0, 0};
        for (int j = 0; j < 64; ++j) {
            const uint64_t bit = 1ULL << j;
            if (buf[j +   0] < 0.0f) s_mask[0] |= bit;
            if (buf[j +  64] < 0.0f) s_mask[1] |= bit;
            if (buf[j + 128] < 0.0f) s_mask[2] |= bit;
            if (buf[j + 192] < 0.0f) s_mask[3] |= bit;
        }

        // Step 1: per-lane (16 groups of 4 tuples = 16 weights) float scale fit
        float dg[16];
        for (int m = 0; m < 16; ++m) {
            double g_sq = 0.0;
            for (int t = 0; t < 4; ++t) {
                const int j = 4 * m + t;
                const float w0 = buf[j + 0], w1 = buf[j + 64], w2 = buf[j + 128], w3 = buf[j + 192];
                g_sq += (double)w0*(double)w0 + (double)w1*(double)w1 + (double)w2*(double)w2 + (double)w3*(double)w3;
            }
            float sc = (float)sqrt(g_sq / 16.0) / (cb_rms * 0.85f);
            if (sc < 1e-12f) sc = 1e-12f;

            for (int iter = 0; iter < 2; ++iter) {
                const float inv_s = 1.0f / sc;
                double num = 0.0, den = 0.0;
                for (int t = 0; t < 4; ++t) {
                    const int j = 4 * m + t;
                    const float a0 = fabsf(buf[j +   0]) * inv_s;
                    const float a1 = fabsf(buf[j +  64]) * inv_s;
                    const float a2 = fabsf(buf[j + 128]) * inv_s;
                    const float a3 = fabsf(buf[j + 192]) * inv_s;
                    float best_err = 1e30f;
                    int best_c = 0;
                    for (int c = 0; c < 64; ++c) {
                        const float dot = a0 * (float)DT4_CB0[c] + a1 * (float)DT4_CB1[c]
                                        + a2 * (float)DT4_CB2[c] + a3 * (float)DT4_CB3[c];
                        const float err = (float)DT4_CB_NORM2[c] - 2.0f * dot;
                        if (err < best_err) {
                            best_err = err;
                            best_c = c;
                        }
                    }
                    best_idx[j] = (uint8_t)best_c;
                    num += (double)(fabsf(buf[j +   0]) * (float)DT4_CB0[best_c]
                                  + fabsf(buf[j +  64]) * (float)DT4_CB1[best_c]
                                  + fabsf(buf[j + 128]) * (float)DT4_CB2[best_c]
                                  + fabsf(buf[j + 192]) * (float)DT4_CB3[best_c]);
                    den += (double)DT4_CB_NORM2[best_c];
                }
                if (den > 0.0 && num > 0.0) {
                    sc = (float)(num / den);
                }
            }
            dg[m] = sc;
        }

        // Step 2: quantize dg[0..15] to 4-bit integers qs[m] in 1..16 (stored as q_sc = qs - 1 in 0..15)
        float d_max = 0.0f;
        for (int m = 0; m < 16; ++m) {
            if (dg[m] > d_max) d_max = dg[m];
        }
        if (d_max < 1e-12f) {
            memset(&y[i], 0, sizeof(block_dt4s));
            continue;
        }
        float d_super = d_max / 16.0f;
        uint8_t q_sc[16];
        for (int m = 0; m < 16; ++m) {
            int qi = (int)lrintf(dg[m] / d_super);
            if (qi < 1) qi = 1;
            if (qi > 16) qi = 16;
            q_sc[m] = (uint8_t)(qi - 1);
        }

        // Step 3: 2 refinement passes re-picking codewords under quantized scales + closed-form d_super
        for (int iter = 0; iter < 2; ++iter) {
            double num = 0.0, den = 0.0;
            for (int m = 0; m < 16; ++m) {
                const float qf = (float)(q_sc[m] + 1);
                const float inv_s = 1.0f / (d_super * qf);
                for (int t = 0; t < 4; ++t) {
                    const int j = 4 * m + t;
                    const float a0 = fabsf(buf[j +   0]) * inv_s;
                    const float a1 = fabsf(buf[j +  64]) * inv_s;
                    const float a2 = fabsf(buf[j + 128]) * inv_s;
                    const float a3 = fabsf(buf[j + 192]) * inv_s;
                    float best_err = 1e30f;
                    int best_c = 0;
                    for (int c = 0; c < 64; ++c) {
                        const float dot = a0 * (float)DT4_CB0[c] + a1 * (float)DT4_CB1[c]
                                        + a2 * (float)DT4_CB2[c] + a3 * (float)DT4_CB3[c];
                        const float err = (float)DT4_CB_NORM2[c] - 2.0f * dot;
                        if (err < best_err) {
                            best_err = err;
                            best_c = c;
                        }
                    }
                    best_idx[j] = (uint8_t)best_c;
                    num += (double)qf * (double)(fabsf(buf[j +   0]) * (float)DT4_CB0[best_c]
                                               + fabsf(buf[j +  64]) * (float)DT4_CB1[best_c]
                                               + fabsf(buf[j + 128]) * (float)DT4_CB2[best_c]
                                               + fabsf(buf[j + 192]) * (float)DT4_CB3[best_c]);
                    den += (double)(qf * qf) * (double)DT4_CB_NORM2[best_c];
                }
            }
            if (den > 0.0 && num > 0.0) {
                d_super = (float)(num / den);
            }
        }

        y[i].d = GGML_FP32_TO_FP16(d_super);
        for (int m = 0; m < 8; ++m) {
            y[i].sc[m] = (uint8_t)((q_sc[m] & 0x0Fu) | ((q_sc[m + 8] & 0x0Fu) << 4));
        }
        memcpy(y[i].sgn +  0, &s_mask[0], 8);
        memcpy(y[i].sgn +  8, &s_mask[1], 8);
        memcpy(y[i].sgn + 16, &s_mask[2], 8);
        memcpy(y[i].sgn + 24, &s_mask[3], 8);

        for (int j = 0; j < 32; ++j) {
            y[i].idx_lo[j] = (uint8_t)((best_idx[j] & 0x0Fu) | ((best_idx[j + 32] & 0x0Fu) << 4));
        }
        for (int j = 0; j < 16; ++j) {
            y[i].idx_hi[j] = (uint8_t)(
                ((best_idx[j +  0] >> 4) & 0x03u) |
                (((best_idx[j + 16] >> 4) & 0x03u) << 2) |
                (((best_idx[j + 32] >> 4) & 0x03u) << 4) |
                (((best_idx[j + 48] >> 4) & 0x03u) << 6)
            );
        }
    }
}

void dequantize_row_dt4s(const block_dt4s * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_DT4S == 0);
    const int nb = (int)(k / QK_DT4S);

    for (int i = 0; i < nb; ++i) {
        const float d_super = GGML_FP16_TO_FP32(x[i].d);
        uint64_t s_mask[4];
        memcpy(&s_mask[0], x[i].sgn +  0, 8);
        memcpy(&s_mask[1], x[i].sgn +  8, 8);
        memcpy(&s_mask[2], x[i].sgn + 16, 8);
        memcpy(&s_mask[3], x[i].sgn + 24, 8);

        float dm[16];
        for (int m = 0; m < 8; ++m) {
            dm[m]     = d_super * (float)((x[i].sc[m] & 0x0Fu) + 1u);
            dm[m + 8] = d_super * (float)((x[i].sc[m] >> 4)    + 1u);
        }

        float buf[QK_DT4S];
        for (int j = 0; j < 64; ++j) {
            const uint8_t lo = (j < 32) ? (x[i].idx_lo[j] & 0x0Fu) : (x[i].idx_lo[j - 32] >> 4);
            const uint8_t hi = (x[i].idx_hi[j & 15] >> (2 * (j >> 4))) & 0x03u;
            const int c = (int)(lo | (hi << 4));
            const float d = dm[j >> 2];

            buf[j +   0] = (float)DT4_CB0[c] * (((s_mask[0] >> j) & 1ULL) ? -d : d);
            buf[j +  64] = (float)DT4_CB1[c] * (((s_mask[1] >> j) & 1ULL) ? -d : d);
            buf[j + 128] = (float)DT4_CB2[c] * (((s_mask[2] >> j) & 1ULL) ? -d : d);
            buf[j + 192] = (float)DT4_CB3[c] * (((s_mask[3] >> j) & 1ULL) ? -d : d);
        }
        dt9_fwht_256_scalar(buf);
        dt9_apply_signs_256_scalar(buf);
        memcpy(y + i * QK_DT4S, buf, QK_DT4S * sizeof(float));
    }
}

static void quantize_block_dt4s_gptq(
    const float * GGML_RESTRICT x_blk,
    const float * GGML_RESTRICT qw_blk,
    block_dt4s * GGML_RESTRICT y_blk,
    const float * GGML_RESTRICT U,
    const float inv_U_all[64][4][4],
    const float A_all[64][4][4],
    float cb_rms,
    const float cb_sq0[64], const float cb_sq1[64], const float cb_sq2[64], const float cb_sq3[64],
    const float cb_01[64],  const float cb_02[64],  const float cb_03[64],
    const float cb_12[64],  const float cb_13[64],  const float cb_23[64])
{
    float buf[QK_DT4S];
    memcpy(buf, x_blk, QK_DT4S * sizeof(float));
    dt9_apply_signs_256_scalar(buf);
    dt9_fwht_256_scalar(buf);

    double sum_sq = 0.0;
    for (int m = 0; m < QK_DT4S; ++m) {
        sum_sq += (double)buf[m] * (double)buf[m];
    }
    if (sum_sq < 1e-24) {
        memset(y_blk, 0, sizeof(block_dt4s));
        return;
    }

    // Permute rotated weights into 64 tuple-major 4D groups
    float u_p[QK_DT4S];
    for (int t = 0; t < 64; ++t) {
        u_p[4 * t + 0] = buf[t +   0];
        u_p[4 * t + 1] = buf[t +  64];
        u_p[4 * t + 2] = buf[t + 128];
        u_p[4 * t + 3] = buf[t + 192];
    }

    // Initialize d_super from max sub-block scale (with 10% headroom for GPTQ error propagation)
    float d_max = 0.0f;
    for (int m = 0; m < 16; ++m) {
        double g_sq = 0.0;
        for (int k = 0; k < 16; ++k) {
            const float w = u_p[16 * m + k];
            g_sq += (double)w * (double)w;
        }
        const float sc = (float)sqrt(g_sq / 16.0) / (cb_rms * 0.85f);
        if (sc > d_max) d_max = sc;
    }
    if (d_max < 1e-12f) {
        memset(y_blk, 0, sizeof(block_dt4s));
        return;
    }
    float d_super = (d_max * 1.08f) / 16.0f;

    uint8_t  best_idx[64];
    uint8_t  q_sc[16];
    uint64_t s_mask[4] = {0, 0, 0, 0};

    // Process 16 sub-blocks of 4 tuples each, dynamically adapting q_sc[m] after receiving propagated error!
    for (int m = 0; m < 16; ++m) {
        double g_sq = 0.0;
        for (int k = 0; k < 16; ++k) {
            const float w = u_p[16 * m + k];
            g_sq += (double)w * (double)w;
        }
        const float sc_est = (float)sqrt(g_sq / 16.0) / (cb_rms * 0.85f);
        int qi = (int)lrintf(sc_est / d_super);
        if (qi < 1) qi = 1;
        if (qi > 16) qi = 16;
        q_sc[m] = (uint8_t)(qi - 1);

        const float scale_m = d_super * (float)qi;
        const float inv_s = 1.0f / scale_m;

        for (int lt = 0; lt < 4; ++lt) {
            const int t = 4 * m + lt;
            const int s0_i = 4 * t;
            const float w0 = u_p[s0_i + 0];
            const float w1 = u_p[s0_i + 1];
            const float w2 = u_p[s0_i + 2];
            const float w3 = u_p[s0_i + 3];

            const uint64_t bit = 1ULL << t;
            const float sg0 = (w0 < 0.0f) ? -1.0f : 1.0f;
            const float sg1 = (w1 < 0.0f) ? -1.0f : 1.0f;
            const float sg2 = (w2 < 0.0f) ? -1.0f : 1.0f;
            const float sg3 = (w3 < 0.0f) ? -1.0f : 1.0f;
            if (w0 < 0.0f) s_mask[0] |= bit;
            if (w1 < 0.0f) s_mask[1] |= bit;
            if (w2 < 0.0f) s_mask[2] |= bit;
            if (w3 < 0.0f) s_mask[3] |= bit;

            const float r0 = w0 * inv_s;
            const float r1 = w1 * inv_s;
            const float r2 = w2 * inv_s;
            const float r3 = w3 * inv_s;

            const float a00 = A_all[t][0][0], a01 = A_all[t][0][1], a02 = A_all[t][0][2], a03 = A_all[t][0][3];
            const float a11 = A_all[t][1][1], a12 = A_all[t][1][2], a13 = A_all[t][1][3];
            const float a22 = A_all[t][2][2], a23 = A_all[t][2][3];
            const float a33 = A_all[t][3][3];

            const float sa01 = sg0 * sg1 * a01;
            const float sa02 = sg0 * sg2 * a02;
            const float sa03 = sg0 * sg3 * a03;
            const float sa12 = sg1 * sg2 * a12;
            const float sa13 = sg1 * sg3 * a13;
            const float sa23 = sg2 * sg3 * a23;

            const float bs0 = 2.0f * sg0 * (a00 * r0 + a01 * r1 + a02 * r2 + a03 * r3);
            const float bs1 = 2.0f * sg1 * (a01 * r0 + a11 * r1 + a12 * r2 + a13 * r3);
            const float bs2 = 2.0f * sg2 * (a02 * r0 + a12 * r1 + a22 * r2 + a23 * r3);
            const float bs3 = 2.0f * sg3 * (a03 * r0 + a13 * r1 + a23 * r2 + a33 * r3);

            float best_err = 1e30f;
            int best_c = 0;
            for (int c = 0; c < 64; ++c) {
                const float err =
                      a00 * cb_sq0[c] + a11 * cb_sq1[c] + a22 * cb_sq2[c] + a33 * cb_sq3[c]
                    + sa01 * cb_01[c] + sa02 * cb_02[c] + sa03 * cb_03[c]
                    + sa12 * cb_12[c] + sa13 * cb_13[c] + sa23 * cb_23[c]
                    - (bs0 * (float)DT4_CB0[c] + bs1 * (float)DT4_CB1[c]
                     + bs2 * (float)DT4_CB2[c] + bs3 * (float)DT4_CB3[c]);
                if (err < best_err) {
                    best_err = err;
                    best_c = c;
                }
            }
            best_idx[t] = (uint8_t)best_c;

            if (t < 63) {
                const float d0 = w0 - sg0 * (float)DT4_CB0[best_c] * scale_m;
                const float d1 = w1 - sg1 * (float)DT4_CB1[best_c] * scale_m;
                const float d2 = w2 - sg2 * (float)DT4_CB2[best_c] * scale_m;
                const float d3 = w3 - sg3 * (float)DT4_CB3[best_c] * scale_m;

                const float e0 = d0 * inv_U_all[t][0][0];
                const float e1 = d0 * inv_U_all[t][0][1] + d1 * inv_U_all[t][1][1];
                const float e2 = d0 * inv_U_all[t][0][2] + d1 * inv_U_all[t][1][2] + d2 * inv_U_all[t][2][2];
                const float e3 = d0 * inv_U_all[t][0][3] + d1 * inv_U_all[t][1][3] + d2 * inv_U_all[t][2][3] + d3 * inv_U_all[t][3][3];

                const float * U0 = U + (s0_i + 0) * 256;
                const float * U1 = U + (s0_i + 1) * 256;
                const float * U2 = U + (s0_i + 2) * 256;
                const float * U3 = U + (s0_i + 3) * 256;
                for (int jj = s0_i + 4; jj < QK_DT4S; ++jj) {
                    u_p[jj] -= e0 * U0[jj] + e1 * U1[jj] + e2 * U2[jj] + e3 * U3[jj];
                }
            }
        }
    }

    // Exact spatial-domain weighted least-squares refit of d_super
    float v[QK_DT4S];
    for (int t = 0; t < 64; ++t) {
        const int c = best_idx[t];
        const float qf = (float)(q_sc[t >> 2] + 1);
        v[t +   0] = (((s_mask[0] >> t) & 1ULL) ? -(float)DT4_CB0[c] : (float)DT4_CB0[c]) * qf;
        v[t +  64] = (((s_mask[1] >> t) & 1ULL) ? -(float)DT4_CB1[c] : (float)DT4_CB1[c]) * qf;
        v[t + 128] = (((s_mask[2] >> t) & 1ULL) ? -(float)DT4_CB2[c] : (float)DT4_CB2[c]) * qf;
        v[t + 192] = (((s_mask[3] >> t) & 1ULL) ? -(float)DT4_CB3[c] : (float)DT4_CB3[c]) * qf;
    }
    dt9_fwht_256_scalar(v);
    dt9_apply_signs_256_scalar(v);

    double num = 0.0, den = 0.0;
    for (int j = 0; j < QK_DT4S; ++j) {
        const double iw = (isfinite(qw_blk[j]) && qw_blk[j] > 0.0f) ? (double)qw_blk[j] : 0.0;
        const double vj = (double)v[j];
        num += iw * (double)x_blk[j] * vj;
        den += iw * vj * vj;
    }
    if (den > 1e-18 && num > 0.0) {
        d_super = (float)(num / den);
    }

    y_blk->d = GGML_FP32_TO_FP16(d_super);
    for (int m = 0; m < 8; ++m) {
        y_blk->sc[m] = (uint8_t)((q_sc[m] & 0x0Fu) | ((q_sc[m + 8] & 0x0Fu) << 4));
    }
    memcpy(y_blk->sgn +  0, &s_mask[0], 8);
    memcpy(y_blk->sgn +  8, &s_mask[1], 8);
    memcpy(y_blk->sgn + 16, &s_mask[2], 8);
    memcpy(y_blk->sgn + 24, &s_mask[3], 8);

    for (int j = 0; j < 32; ++j) {
        y_blk->idx_lo[j] = (uint8_t)((best_idx[j] & 0x0Fu) | ((best_idx[j + 32] & 0x0Fu) << 4));
    }
    for (int j = 0; j < 16; ++j) {
        y_blk->idx_hi[j] = (uint8_t)(
            ((best_idx[j +  0] >> 4) & 0x03u) |
            (((best_idx[j + 16] >> 4) & 0x03u) << 2) |
            (((best_idx[j + 32] >> 4) & 0x03u) << 4) |
            (((best_idx[j + 48] >> 4) & 0x03u) << 6)
        );
    }
}

size_t quantize_dt4s(const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrow, int64_t n_per_row, const float * quant_weights) {
    assert(n_per_row % QK_DT4S == 0);
    const size_t row_size = ggml_row_size(GGML_TYPE_DT4S, n_per_row);
    const int64_t nb = n_per_row / QK_DT4S;

    if (!quant_weights) {
        char * qrow = (char *) dst;
        for (int64_t row = 0; row < nrow; ++row) {
            quantize_row_dt4s_ref(src, (block_dt4s *) qrow, n_per_row);
            src  += n_per_row;
            qrow += row_size;
        }
        return nrow * row_size;
    }

    float * U = (float *) malloc(256 * 256 * sizeof(float));
    if (!U) {
        char * qrow = (char *) dst;
        for (int64_t row = 0; row < nrow; ++row) {
            quantize_row_dt4s_ref(src, (block_dt4s *) qrow, n_per_row);
            src  += n_per_row;
            qrow += row_size;
        }
        return nrow * row_size;
    }

    double s2 = 0.0;
    float cb_sq0[64], cb_sq1[64], cb_sq2[64], cb_sq3[64];
    float cb_01[64],  cb_02[64],  cb_03[64],  cb_12[64], cb_13[64], cb_23[64];
    for (int c = 0; c < 64; ++c) {
        s2 += (double)DT4_CB_NORM2[c];
        const float c0 = (float)DT4_CB0[c], c1 = (float)DT4_CB1[c];
        const float c2 = (float)DT4_CB2[c], c3 = (float)DT4_CB3[c];
        cb_sq0[c] = c0 * c0; cb_sq1[c] = c1 * c1; cb_sq2[c] = c2 * c2; cb_sq3[c] = c3 * c3;
        cb_01[c] = 2.0f * c0 * c1; cb_02[c] = 2.0f * c0 * c2; cb_03[c] = 2.0f * c0 * c3;
        cb_12[c] = 2.0f * c1 * c2; cb_13[c] = 2.0f * c1 * c3; cb_23[c] = 2.0f * c2 * c3;
    }
    const float cb_rms = (float)sqrt(s2 / (64.0 * 4.0));

    int perm[256];
    for (int t = 0; t < 64; ++t) {
        perm[4 * t + 0] = t +   0;
        perm[4 * t + 1] = t +  64;
        perm[4 * t + 2] = t + 128;
        perm[4 * t + 3] = t + 192;
    }

    float inv_U_all[64][4][4];
    float A_all[64][4][4];

    for (int64_t b = 0; b < nb; ++b) {
        const float * qw_blk = quant_weights + b * QK_DT4S;
        const bool use_gptq = dt4s_build_imatrix_cholesky_256(qw_blk, perm, U);
        if (use_gptq) {
            for (int t = 0; t < 64; ++t) {
                float U_tt[4][4];
                for (int r = 0; r < 4; ++r) {
                    for (int c = 0; c < 4; ++c) {
                        U_tt[r][c] = (c >= r) ? U[(4 * t + r) * 256 + (4 * t + c)] : 0.0f;
                    }
                }
                dt4s_invert_upper_4x4(U_tt, inv_U_all[t], A_all[t]);
            }
            for (int64_t row = 0; row < nrow; ++row) {
                const float * x_blk = src + row * n_per_row + b * QK_DT4S;
                block_dt4s * y_blk = ((block_dt4s *) ((char *) dst + row * row_size)) + b;
                quantize_block_dt4s_gptq(
                    x_blk, qw_blk, y_blk, U, inv_U_all, A_all, cb_rms,
                    cb_sq0, cb_sq1, cb_sq2, cb_sq3,
                    cb_01, cb_02, cb_03, cb_12, cb_13, cb_23);
            }
        } else {
            for (int64_t row = 0; row < nrow; ++row) {
                const float * x_blk = src + row * n_per_row + b * QK_DT4S;
                block_dt4s * y_blk = ((block_dt4s *) ((char *) dst + row * row_size)) + b;
                quantize_row_dt4s_ref(x_blk, y_blk, QK_DT4S);
            }
        }
    }

    free(U);
    return nrow * row_size;
}
"""

p_quants = ROOT / "ggml/src/ggml-quants.c"
qtxt = p_quants.read_text(encoding="utf-8").replace("\r\n", "\n")
dt4s_banner = "\n// ============================================================================\n// DT4S (v5):"
if dt4s_banner in qtxt:
    qtxt = qtxt[:qtxt.index(dt4s_banner)]
p_quants.write_text(qtxt + DT4S_QUANTS_IMPL, encoding="utf-8", newline="\n")
print("Updated DT4S implementation in ggml/src/ggml-quants.c")

# 9. ggml/src/ggml-cpu/quants.c
DT4S_VEC_DOT = r"""
void quantize_row_dt4s(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    quantize_row_dt4s_ref(x, (block_dt4s *) vy, k);
}

void ggml_vec_dot_dt4s_dt9_act(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    GGML_UNUSED(bs);
    GGML_UNUSED(bx);
    GGML_UNUSED(by);
    GGML_UNUSED(nrc);
    assert(nrc == 1);
    assert(n % QK_DT4S == 0);

    const int nb = n / QK_DT4S;
    const block_dt4s    * GGML_RESTRICT x = (const block_dt4s *)    vx;
    const block_dt9_act * GGML_RESTRICT y = (const block_dt9_act *) vy;

    float sumf = 0.0f;

#if defined(__AVX512VBMI__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
    const __m512i cb0     = _mm512_loadu_si512((const __m512i *)DT4_CB0);
    const __m512i cb1     = _mm512_loadu_si512((const __m512i *)DT4_CB1);
    const __m512i cb2     = _mm512_loadu_si512((const __m512i *)DT4_CB2);
    const __m512i cb3     = _mm512_loadu_si512((const __m512i *)DT4_CB3);
    const __m512i zero    = _mm512_setzero_si512();
    const __m512i bias    = _mm512_set1_epi8((char)0x80);
    const __m512i one_i32 = _mm512_set1_epi32(1);
    const __m256i m0f     = _mm256_set1_epi8(0x0F);
    const __m128i m0f_128 = _mm_set1_epi8(0x0F);
    const __m128i m30     = _mm_set1_epi8(0x30);
    __m512 vacc = _mm512_setzero_ps();

    for (int i = 0; i < nb; ++i) {
        __m256i raw_lo = _mm256_loadu_si256((const __m256i *)x[i].idx_lo);
        __m256i lo0    = _mm256_and_si256(raw_lo, m0f);
        __m256i lo1    = _mm256_and_si256(_mm256_srli_epi16(raw_lo, 4), m0f);
        __m512i v_lo   = _mm512_inserti64x4(_mm512_castsi256_si512(lo0), lo1, 1);

        __m128i raw_hi = _mm_loadu_si128((const __m128i *)x[i].idx_hi);
        __m128i h0     = _mm_and_si128(_mm_slli_epi16(raw_hi, 4), m30);
        __m128i h1     = _mm_and_si128(_mm_slli_epi16(raw_hi, 2), m30);
        __m128i h2     = _mm_and_si128(raw_hi,                    m30);
        __m128i h3     = _mm_and_si128(_mm_srli_epi16(raw_hi, 2), m30);
        __m256i h01    = _mm256_inserti128_si256(_mm256_castsi128_si256(h0), h1, 1);
        __m256i h23    = _mm256_inserti128_si256(_mm256_castsi128_si256(h2), h3, 1);
        __m512i v_idx  = _mm512_or_si512(v_lo, _mm512_inserti64x4(_mm512_castsi256_si512(h01), h23, 1));

        uint64_t s0, s1, s2, s3;
        memcpy(&s0, x[i].sgn +  0, 8);
        memcpy(&s1, x[i].sgn +  8, 8);
        memcpy(&s2, x[i].sgn + 16, 8);
        memcpy(&s3, x[i].sgn + 24, 8);

        __m512i c0 = _mm512_permutexvar_epi8(v_idx, cb0);
        __m512i c1 = _mm512_permutexvar_epi8(v_idx, cb1);
        __m512i c2 = _mm512_permutexvar_epi8(v_idx, cb2);
        __m512i c3 = _mm512_permutexvar_epi8(v_idx, cb3);

        __m512i ys0 = _mm512_sub_epi8(_mm512_loadu_si512((const __m512i *)(y[i].yu +   0)), bias);
        __m512i ys1 = _mm512_sub_epi8(_mm512_loadu_si512((const __m512i *)(y[i].yu +  64)), bias);
        __m512i ys2 = _mm512_sub_epi8(_mm512_loadu_si512((const __m512i *)(y[i].yu + 128)), bias);
        __m512i ys3 = _mm512_sub_epi8(_mm512_loadu_si512((const __m512i *)(y[i].yu + 192)), bias);

        __m512i a0 = _mm512_dpbusd_epi32(zero, c0, _mm512_mask_sub_epi8(ys0, (__mmask64)s0, zero, ys0));
        __m512i a1 = _mm512_dpbusd_epi32(zero, c1, _mm512_mask_sub_epi8(ys1, (__mmask64)s1, zero, ys1));
        __m512i a2 = _mm512_dpbusd_epi32(zero, c2, _mm512_mask_sub_epi8(ys2, (__mmask64)s2, zero, ys2));
        __m512i a3 = _mm512_dpbusd_epi32(zero, c3, _mm512_mask_sub_epi8(ys3, (__mmask64)s3, zero, ys3));

        __m512 vf = _mm512_mul_ps(_mm512_cvtepi32_ps(a0), _mm512_set1_ps(y[i].d[0]));
        vf = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a1), _mm512_set1_ps(y[i].d[1]), vf);
        vf = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a2), _mm512_set1_ps(y[i].d[2]), vf);
        vf = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a3), _mm512_set1_ps(y[i].d[3]), vf);

        __m128i raw_sc = _mm_loadl_epi64((const __m128i *)x[i].sc);
        __m128i sc_lo  = _mm_and_si128(raw_sc, m0f_128);
        __m128i sc_hi  = _mm_and_si128(_mm_srli_epi16(raw_sc, 4), m0f_128);
        __m128i sc_16  = _mm_unpacklo_epi64(sc_lo, sc_hi);
        __m512  vsc    = _mm512_cvtepi32_ps(_mm512_add_epi32(_mm512_cvtepu8_epi32(sc_16), one_i32));
        __m512  vdw    = _mm512_mul_ps(_mm512_set1_ps(GGML_FP16_TO_FP32(x[i].d)), vsc);

        vacc = _mm512_fmadd_ps(vdw, vf, vacc);
    }
    sumf = _mm512_reduce_add_ps(vacc);
#else
    for (int i = 0; i < nb; ++i) {
        const float d_w = GGML_FP16_TO_FP32(x[i].d);
        uint64_t s0, s1, s2, s3;
        memcpy(&s0, x[i].sgn +  0, 8);
        memcpy(&s1, x[i].sgn +  8, 8);
        memcpy(&s2, x[i].sgn + 16, 8);
        memcpy(&s3, x[i].sgn + 24, 8);

        float dm[16];
        for (int m = 0; m < 8; ++m) {
            dm[m]     = d_w * (float)((x[i].sc[m] & 0x0Fu) + 1u);
            dm[m + 8] = d_w * (float)((x[i].sc[m] >> 4)    + 1u);
        }

        const float yd0 = y[i].d[0], yd1 = y[i].d[1], yd2 = y[i].d[2], yd3 = y[i].d[3];
        for (int m = 0; m < 16; ++m) {
            int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            for (int t = 0; t < 4; ++t) {
                const int j = 4 * m + t;
                const uint8_t lo = (j < 32) ? (x[i].idx_lo[j] & 0x0Fu) : (x[i].idx_lo[j - 32] >> 4);
                const uint8_t hi = (x[i].idx_hi[j & 15] >> ((j >> 4) * 2)) & 0x03u;
                const uint8_t idx = (uint8_t)(lo | (hi << 4));

                int32_t c0 = (int32_t)DT4_CB0[idx]; if ((s0 >> j) & 1ULL) c0 = -c0;
                int32_t c1 = (int32_t)DT4_CB1[idx]; if ((s1 >> j) & 1ULL) c1 = -c1;
                int32_t c2 = (int32_t)DT4_CB2[idx]; if ((s2 >> j) & 1ULL) c2 = -c2;
                int32_t c3 = (int32_t)DT4_CB3[idx]; if ((s3 >> j) & 1ULL) c3 = -c3;

                d0 += c0 * ((int32_t)y[i].yu[j +   0] - 128);
                d1 += c1 * ((int32_t)y[i].yu[j +  64] - 128);
                d2 += c2 * ((int32_t)y[i].yu[j + 128] - 128);
                d3 += c3 * ((int32_t)y[i].yu[j + 192] - 128);
            }
            sumf += dm[m] * (yd0 * (float)d0 + yd1 * (float)d1 + yd2 * (float)d2 + yd3 * (float)d3);
        }
    }
#endif

    *s = sumf;
}
"""
p_cpu_q = ROOT / "ggml/src/ggml-cpu/quants.c"
ctxt = p_cpu_q.read_text(encoding="utf-8").replace("\r\n", "\n")
if "void ggml_vec_dot_dt4s_dt9_act(" not in ctxt:
    p_cpu_q.write_text(ctxt + DT4S_VEC_DOT, encoding="utf-8", newline="\n")
    print("Appended DT4S vec_dot to ggml/src/ggml-cpu/quants.c")
else:
    print("Already appended DT4S vec_dot to ggml/src/ggml-cpu/quants.c (skipping)")

# 10. ggml/src/ggml-cpu/repack.cpp
DT4S_REPACK_IMPL = r"""
// ============================================================================
// DT4S (v5): 8-row vertical SIMD repacking + 16x 4-bit lane scales (720 B / tile)
// ============================================================================
struct block_dt4sx8 {
    ggml_half d[8];          // 16 B: fp16 super-scales for rows 0..7
    uint8_t   sc[8][8];      // 64 B: 16 x 4-bit lane scales per row
    uint8_t   sgn[8][32];    // 256 B: 4 x 64-bit sign masks per row
    uint8_t   idx_lo[8][32]; // 256 B: low 4 bits of 64 6-bit indices per row
    uint8_t   idx_hi[8][16]; // 128 B: high 2 bits of 64 6-bit indices per row
};
static_assert(sizeof(block_dt4sx8) == 8 * sizeof(block_dt4s), "block_dt4sx8 size mismatch");

static int repack_dt4s_to_dt4s_8(struct ggml_tensor * t, const void * GGML_RESTRICT data, size_t data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_DT4S);
    constexpr int nrows_interleaved = 8;

    block_dt4sx8 * dst = (block_dt4sx8 *) t->data;
    const block_dt4s * src = (const block_dt4s *) data;
    const int64_t nrow = ggml_nrows(t);
    const int64_t nblocks = t->ne[0] / QK_DT4S;

    GGML_ASSERT(data_size == (size_t)(nrow * nblocks) * sizeof(block_dt4s));
    if (t->ne[1] % nrows_interleaved != 0 || t->ne[0] % QK_DT4S != 0) {
        return -1;
    }

    for (int64_t b = 0; b < nrow; b += nrows_interleaved) {
        for (int64_t x = 0; x < nblocks; ++x) {
            block_dt4sx8 * tile = dst++;
            for (int r = 0; r < 8; ++r) {
                const block_dt4s * w = &src[x + (b + r) * nblocks];
                tile->d[r] = w->d;
                memcpy(tile->sc[r],     w->sc,     8);
                memcpy(tile->sgn[r],    w->sgn,    32);
                memcpy(tile->idx_lo[r], w->idx_lo, 32);
                memcpy(tile->idx_hi[r], w->idx_hi, 16);
            }
        }
    }
    return 0;
}

#if defined(__AVX512VBMI__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
static inline void dt4s_decode_row_c_avx512(
    const block_dt4sx8 * GGML_RESTRICT tile, int r,
    __m512i cb0, __m512i cb1, __m512i cb2, __m512i cb3,
    __m256i m0f, __m128i m0f_128, __m128i m30, __m512i one_i32,
    __m512i & c0, __m512i & c1, __m512i & c2, __m512i & c3,
    uint64_t & s0, uint64_t & s1, uint64_t & s2, uint64_t & s3,
    __m512 & vdw)
{
    __m256i raw_lo = _mm256_loadu_si256((const __m256i *)tile->idx_lo[r]);
    __m256i lo0    = _mm256_and_si256(raw_lo, m0f);
    __m256i lo1    = _mm256_and_si256(_mm256_srli_epi16(raw_lo, 4), m0f);
    __m512i v_lo   = _mm512_inserti64x4(_mm512_castsi256_si512(lo0), lo1, 1);

    __m128i raw_hi = _mm_loadu_si128((const __m128i *)tile->idx_hi[r]);
    __m128i h0     = _mm_and_si128(_mm_slli_epi16(raw_hi, 4), m30);
    __m128i h1     = _mm_and_si128(_mm_slli_epi16(raw_hi, 2), m30);
    __m128i h2     = _mm_and_si128(raw_hi,                    m30);
    __m128i h3     = _mm_and_si128(_mm_srli_epi16(raw_hi, 2), m30);
    __m256i h01    = _mm256_inserti128_si256(_mm256_castsi128_si256(h0), h1, 1);
    __m256i h23    = _mm256_inserti128_si256(_mm256_castsi128_si256(h2), h3, 1);
    __m512i v_idx  = _mm512_or_si512(v_lo, _mm512_inserti64x4(_mm512_castsi256_si512(h01), h23, 1));

    memcpy(&s0, tile->sgn[r] +  0, 8);
    memcpy(&s1, tile->sgn[r] +  8, 8);
    memcpy(&s2, tile->sgn[r] + 16, 8);
    memcpy(&s3, tile->sgn[r] + 24, 8);

    c0 = _mm512_permutexvar_epi8(v_idx, cb0);
    c1 = _mm512_permutexvar_epi8(v_idx, cb1);
    c2 = _mm512_permutexvar_epi8(v_idx, cb2);
    c3 = _mm512_permutexvar_epi8(v_idx, cb3);

    __m128i raw_sc = _mm_loadl_epi64((const __m128i *)tile->sc[r]);
    __m128i sc_lo  = _mm_and_si128(raw_sc, m0f_128);
    __m128i sc_hi  = _mm_and_si128(_mm_srli_epi16(raw_sc, 4), m0f_128);
    __m128i sc_16  = _mm_unpacklo_epi64(sc_lo, sc_hi);
    __m512  vsc    = _mm512_cvtepi32_ps(_mm512_add_epi32(_mm512_cvtepu8_epi32(sc_16), one_i32));
    vdw = _mm512_mul_ps(_mm512_set1_ps(GGML_FP16_TO_FP32(tile->d[r])), vsc);
}
#endif

static void ggml_gemv_dt4s_8x1_dt9_act(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    GGML_UNUSED(bs);
    GGML_UNUSED(nr);
    const int nb = n / QK_DT4S;
    const int ntiles = nc / 8;
    const block_dt4sx8  * GGML_RESTRICT T = (const block_dt4sx8 *)vx;
    const block_dt9_act * GGML_RESTRICT Y = (const block_dt9_act *)vy;

#if defined(__AVX512VBMI__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
    const __m512i cb0     = _mm512_loadu_si512((const __m512i *)DT4_CB0);
    const __m512i cb1     = _mm512_loadu_si512((const __m512i *)DT4_CB1);
    const __m512i cb2     = _mm512_loadu_si512((const __m512i *)DT4_CB2);
    const __m512i cb3     = _mm512_loadu_si512((const __m512i *)DT4_CB3);
    const __m512i zero    = _mm512_setzero_si512();
    const __m512i bias    = _mm512_set1_epi8((char)0x80);
    const __m512i one_i32 = _mm512_set1_epi32(1);
    const __m256i m0f     = _mm256_set1_epi8(0x0F);
    const __m128i m0f_128 = _mm_set1_epi8(0x0F);
    const __m128i m30     = _mm_set1_epi8(0x30);

    for (int t = 0; t < ntiles; ++t) {
        __m512 vacc[8] = {
            _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(),
            _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()
        };
        const block_dt4sx8 * row_tiles = T + t * nb;

        for (int l = 0; l < nb; ++l) {
            const block_dt4sx8 * tile = &row_tiles[l];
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
                dt4s_decode_row_c_avx512(tile, r, cb0, cb1, cb2, cb3, m0f, m0f_128, m30, one_i32, c0, c1, c2, c3, s0, s1, s2, s3, vdw);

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
#else
    for (int t = 0; t < ntiles; ++t) {
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        const block_dt4sx8 * row_tiles = T + t * nb;
        for (int l = 0; l < nb; ++l) {
            const block_dt4sx8 * tile = &row_tiles[l];
            const float yd0 = Y[l].d[0], yd1 = Y[l].d[1], yd2 = Y[l].d[2], yd3 = Y[l].d[3];
            for (int r = 0; r < 8; ++r) {
                const float d_w = GGML_FP16_TO_FP32(tile->d[r]);
                float dm[16];
                for (int m = 0; m < 8; ++m) {
                    dm[m]     = d_w * (float)((tile->sc[r][m] & 0x0Fu) + 1u);
                    dm[m + 8] = d_w * (float)((tile->sc[r][m] >> 4)    + 1u);
                }
                uint64_t s0, s1, s2, s3;
                memcpy(&s0, tile->sgn[r] +  0, 8);
                memcpy(&s1, tile->sgn[r] +  8, 8);
                memcpy(&s2, tile->sgn[r] + 16, 8);
                memcpy(&s3, tile->sgn[r] + 24, 8);
                for (int m = 0; m < 16; ++m) {
                    int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                    for (int k = 0; k < 4; ++k) {
                        const int j = 4 * m + k;
                        const uint8_t lo = (j < 32) ? (tile->idx_lo[r][j] & 0x0Fu) : (tile->idx_lo[r][j - 32] >> 4);
                        const uint8_t hi = (tile->idx_hi[r][j & 15] >> ((j >> 4) * 2)) & 0x03u;
                        const uint8_t idx = (uint8_t)(lo | (hi << 4));
                        int32_t c0 = (int32_t)DT4_CB0[idx]; if ((s0 >> j) & 1ULL) c0 = -c0;
                        int32_t c1 = (int32_t)DT4_CB1[idx]; if ((s1 >> j) & 1ULL) c1 = -c1;
                        int32_t c2 = (int32_t)DT4_CB2[idx]; if ((s2 >> j) & 1ULL) c2 = -c2;
                        int32_t c3 = (int32_t)DT4_CB3[idx]; if ((s3 >> j) & 1ULL) c3 = -c3;
                        d0 += c0 * ((int32_t)Y[l].yu[j +   0] - 128);
                        d1 += c1 * ((int32_t)Y[l].yu[j +  64] - 128);
                        d2 += c2 * ((int32_t)Y[l].yu[j + 128] - 128);
                        d3 += c3 * ((int32_t)Y[l].yu[j + 192] - 128);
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
static inline void dt4s_gemm_panel_avx512(
    int nb, int ntiles, float * GGML_RESTRICT s, size_t bs,
    const block_dt4sx8 * GGML_RESTRICT T,
    const dt4_act_signed * GGML_RESTRICT act_buf,
    __m512i cb0, __m512i cb1, __m512i cb2, __m512i cb3,
    __m512i zero, __m512i one_i32, __m256i m0f, __m128i m0f_128, __m128i m30) {
    for (int t = 0; t < ntiles; ++t) {
        const block_dt4sx8 * row_tiles = T + t * nb;
        if (t + 1 < ntiles) {
            _mm_prefetch((const char *)(T + (t + 1) * nb), _MM_HINT_T0);
        }
        for (int r = 0; r < 8; ++r) {
            __m512 vacc[K_BLK];
            for (int k = 0; k < K_BLK; ++k) {
                vacc[k] = _mm512_setzero_ps();
            }
            for (int l = 0; l < nb; ++l) {
                const block_dt4sx8 * tile = &row_tiles[l];
                if (r == 0 && l + 1 < nb) {
                    _mm_prefetch((const char *)&row_tiles[l + 1], _MM_HINT_T0);
                }
                __m512i c0, c1, c2, c3;
                uint64_t s0, s1, s2, s3;
                __m512 vdw;
                dt4s_decode_row_c_avx512(tile, r, cb0, cb1, cb2, cb3, m0f, m0f_128, m30, one_i32, c0, c1, c2, c3, s0, s1, s2, s3, vdw);
                const __mmask64 ms0 = (__mmask64)s0;
                const __mmask64 ms1 = (__mmask64)s1;
                const __mmask64 ms2 = (__mmask64)s2;
                const __mmask64 ms3 = (__mmask64)s3;

                for (int k = 0; k < K_BLK; ++k) {
                    const dt4_act_signed * ap = &act_buf[k * nb + l];
                    const __m512i ys0 = _mm512_load_si512((const __m512i *)(ap->ys +   0));
                    const __m512i ys1 = _mm512_load_si512((const __m512i *)(ap->ys +  64));
                    const __m512i ys2 = _mm512_load_si512((const __m512i *)(ap->ys + 128));
                    const __m512i ys3 = _mm512_load_si512((const __m512i *)(ap->ys + 192));

                    __m512i d0 = _mm512_dpbusd_epi32(zero, c0, _mm512_mask_sub_epi8(ys0, ms0, zero, ys0));
                    __m512i d1 = _mm512_dpbusd_epi32(zero, c1, _mm512_mask_sub_epi8(ys1, ms1, zero, ys1));
                    __m512i d2 = _mm512_dpbusd_epi32(zero, c2, _mm512_mask_sub_epi8(ys2, ms2, zero, ys2));
                    __m512i d3 = _mm512_dpbusd_epi32(zero, c3, _mm512_mask_sub_epi8(ys3, ms3, zero, ys3));

                    __m512 vf = _mm512_mul_ps(_mm512_cvtepi32_ps(d0), _mm512_set1_ps(ap->d[0]));
                    vf = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d1), _mm512_set1_ps(ap->d[1]), vf);
                    vf = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d2), _mm512_set1_ps(ap->d[2]), vf);
                    vf = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d3), _mm512_set1_ps(ap->d[3]), vf);

                    vacc[k] = _mm512_fmadd_ps(vdw, vf, vacc[k]);
                }
            }
            for (int k = 0; k < K_BLK; ++k) {
                s[k * bs + t * 8 + r] = _mm512_reduce_add_ps(vacc[k]);
            }
        }
    }
}
#endif

static void ggml_gemm_dt4s_8x1_dt9_act(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int nb = n / QK_DT4S;
    const int ntiles = nc / 8;
    const block_dt4sx8  * GGML_RESTRICT T = (const block_dt4sx8 *)vx;
    const block_dt9_act * GGML_RESTRICT Y = (const block_dt9_act *)vy;

#if defined(__AVX512VBMI__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
    const __m512i cb0     = _mm512_loadu_si512((const __m512i *)DT4_CB0);
    const __m512i cb1     = _mm512_loadu_si512((const __m512i *)DT4_CB1);
    const __m512i cb2     = _mm512_loadu_si512((const __m512i *)DT4_CB2);
    const __m512i cb3     = _mm512_loadu_si512((const __m512i *)DT4_CB3);
    const __m512i zero    = _mm512_setzero_si512();
    const __m512i bias    = _mm512_set1_epi8((char)0x80);
    const __m512i one_i32 = _mm512_set1_epi32(1);
    const __m256i m0f     = _mm256_set1_epi8(0x0F);
    const __m128i m0f_128 = _mm_set1_epi8(0x0F);
    const __m128i m30     = _mm_set1_epi8(0x30);

    static thread_local std::vector<dt4_act_signed> act_buf;
    if ((int)act_buf.size() < 8 * nb) {
        act_buf.resize(8 * nb);
    }

    auto prep_acts = [&](int j0, int cnt) {
        for (int k = 0; k < cnt; ++k) {
            const block_dt9_act * yk = Y + (j0 + k) * nb;
            dt4_act_signed * dst = act_buf.data() + k * nb;
            for (int l = 0; l < nb; ++l) {
                dst[l].d[0] = yk[l].d[0];
                dst[l].d[1] = yk[l].d[1];
                dst[l].d[2] = yk[l].d[2];
                dst[l].d[3] = yk[l].d[3];
                _mm512_store_si512((__m512i *)(dst[l].ys +   0), _mm512_sub_epi8(_mm512_loadu_si512((const __m512i *)(yk[l].yu +   0)), bias));
                _mm512_store_si512((__m512i *)(dst[l].ys +  64), _mm512_sub_epi8(_mm512_loadu_si512((const __m512i *)(yk[l].yu +  64)), bias));
                _mm512_store_si512((__m512i *)(dst[l].ys + 128), _mm512_sub_epi8(_mm512_loadu_si512((const __m512i *)(yk[l].yu + 128)), bias));
                _mm512_store_si512((__m512i *)(dst[l].ys + 192), _mm512_sub_epi8(_mm512_loadu_si512((const __m512i *)(yk[l].yu + 192)), bias));
            }
        }
    };

    int j = 0;
    for (; j + 7 < nr; j += 8) {
        prep_acts(j, 8);
        dt4s_gemm_panel_avx512<8>(nb, ntiles, s + j * bs, bs, T, act_buf.data(), cb0, cb1, cb2, cb3, zero, one_i32, m0f, m0f_128, m30);
    }
    const int rem = nr - j;
    if (rem >= 2) {
        prep_acts(j, rem);
        switch (rem) {
            case 7: dt4s_gemm_panel_avx512<7>(nb, ntiles, s + j * bs, bs, T, act_buf.data(), cb0, cb1, cb2, cb3, zero, one_i32, m0f, m0f_128, m30); break;
            case 6: dt4s_gemm_panel_avx512<6>(nb, ntiles, s + j * bs, bs, T, act_buf.data(), cb0, cb1, cb2, cb3, zero, one_i32, m0f, m0f_128, m30); break;
            case 5: dt4s_gemm_panel_avx512<5>(nb, ntiles, s + j * bs, bs, T, act_buf.data(), cb0, cb1, cb2, cb3, zero, one_i32, m0f, m0f_128, m30); break;
            case 4: dt4s_gemm_panel_avx512<4>(nb, ntiles, s + j * bs, bs, T, act_buf.data(), cb0, cb1, cb2, cb3, zero, one_i32, m0f, m0f_128, m30); break;
            case 3: dt4s_gemm_panel_avx512<3>(nb, ntiles, s + j * bs, bs, T, act_buf.data(), cb0, cb1, cb2, cb3, zero, one_i32, m0f, m0f_128, m30); break;
            case 2: dt4s_gemm_panel_avx512<2>(nb, ntiles, s + j * bs, bs, T, act_buf.data(), cb0, cb1, cb2, cb3, zero, one_i32, m0f, m0f_128, m30); break;
            default: break;
        }
    } else if (rem == 1) {
        ggml_gemv_dt4s_8x1_dt9_act(n, s + j * bs, bs, vx, Y + j * nb, 1, nc);
    }
#else
    GGML_UNUSED(ntiles);
    GGML_UNUSED(T);
    for (int j = 0; j < nr; ++j) {
        ggml_gemv_dt4s_8x1_dt9_act(n, s + j * bs, bs, vx, Y + j * nb, 1, nc);
    }
#endif
}
"""

patch_file(
    "ggml/src/ggml-cpu/repack.cpp",
    "template <> int repack<block_dt9, 1, 16>(struct ggml_tensor * t, const void * data, size_t data_size) {",
    DT4S_REPACK_IMPL + "\ntemplate <> int repack<block_dt9, 1, 16>(struct ggml_tensor * t, const void * data, size_t data_size) {",
)
patch_file(
    "ggml/src/ggml-cpu/repack.cpp",
    """template <> int repack<block_dt4, 1, 8>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_dt4_to_dt4_8(t, data, data_size);
}""",
    """template <> int repack<block_dt4, 1, 8>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_dt4_to_dt4_8(t, data, data_size);
}
template <> int repack<block_dt4s, 1, 8>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_dt4s_to_dt4s_8(t, data, data_size);
}""",
)
patch_file(
    "ggml/src/ggml-cpu/repack.cpp",
    """template <> void gemv<block_dt4, 1, 8, GGML_TYPE_DT9_ACT>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_dt4_8x1_dt9_act(n, s, bs, vx, vy, nr, nc);
}""",
    """template <> void gemv<block_dt4, 1, 8, GGML_TYPE_DT9_ACT>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_dt4_8x1_dt9_act(n, s, bs, vx, vy, nr, nc);
}
template <> void gemv<block_dt4s, 1, 8, GGML_TYPE_DT9_ACT>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_dt4s_8x1_dt9_act(n, s, bs, vx, vy, nr, nc);
}""",
)
patch_file(
    "ggml/src/ggml-cpu/repack.cpp",
    """template <> void gemm<block_dt4, 1, 8, GGML_TYPE_DT9_ACT>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_dt4_8x1_dt9_act(n, s, bs, vx, vy, nr, nc);
}""",
    """template <> void gemm<block_dt4, 1, 8, GGML_TYPE_DT9_ACT>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_dt4_8x1_dt9_act(n, s, bs, vx, vy, nr, nc);
}
template <> void gemm<block_dt4s, 1, 8, GGML_TYPE_DT9_ACT>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_dt4s_8x1_dt9_act(n, s, bs, vx, vy, nr, nc);
}""",
)
patch_file(
    "ggml/src/ggml-cpu/repack.cpp",
    "    static const ggml::cpu::repack::tensor_traits<block_dt4, 1, 8, GGML_TYPE_DT9_ACT> dt4_8x1_dt9_act;",
    """    static const ggml::cpu::repack::tensor_traits<block_dt4, 1, 8, GGML_TYPE_DT9_ACT> dt4_8x1_dt9_act;
    // instance for DT4S (8-row ZMM-resident 4D VQ + 16x 4-bit lane scales)
    static const ggml::cpu::repack::tensor_traits<block_dt4s, 1, 8, GGML_TYPE_DT9_ACT> dt4s_8x1_dt9_act;""",
)
patch_file(
    "ggml/src/ggml-cpu/repack.cpp",
    """    } else if (cur->type == GGML_TYPE_DT4) {
        if (ggml_cpu_has_avx2()) {
            if (cur->ne[1] % 8 == 0) {
                return &dt4_8x1_dt9_act;
            }
        }""",
    """    } else if (cur->type == GGML_TYPE_DT4) {
        if (ggml_cpu_has_avx2()) {
            if (cur->ne[1] % 8 == 0) {
                return &dt4_8x1_dt9_act;
            }
        }
    } else if (cur->type == GGML_TYPE_DT4S) {
        if (ggml_cpu_has_avx2()) {
            if (cur->ne[1] % 8 == 0) {
                return &dt4s_8x1_dt9_act;
            }
        }""",
)

# 11. include/llama.h
patch_file(
    "include/llama.h",
    "        LLAMA_FTYPE_MOSTLY_DT4           = 148, // FWHT-256 + 4D Vector Quantization 64-entry (2.5625 bpw)",
    """        LLAMA_FTYPE_MOSTLY_DT4           = 148, // FWHT-256 + 4D Vector Quantization 64-entry (2.5625 bpw)
        LLAMA_FTYPE_MOSTLY_DT4S          = 149, // FWHT-256 + 4D VQ 64-entry + 16x 4-bit lane scales (2.8125 bpw)""",
)

# 12. src/llama-quant.cpp
patch_file(
    "src/llama-quant.cpp",
    "        case GGML_TYPE_DT4:    return GGML_TYPE_Q4_0;",
    """        case GGML_TYPE_DT4:    return GGML_TYPE_Q4_0;
        case GGML_TYPE_DT4S:   return GGML_TYPE_Q4_0;""",
)
patch_file(
    "src/llama-quant.cpp",
    "ftype == LLAMA_FTYPE_MOSTLY_PTQ1_0 || ftype == LLAMA_FTYPE_MOSTLY_DT9 || ftype == LLAMA_FTYPE_MOSTLY_DT9P || ftype == LLAMA_FTYPE_MOSTLY_DT8 || ftype == LLAMA_FTYPE_MOSTLY_DT4)",
    "ftype == LLAMA_FTYPE_MOSTLY_PTQ1_0 || ftype == LLAMA_FTYPE_MOSTLY_DT9 || ftype == LLAMA_FTYPE_MOSTLY_DT9P || ftype == LLAMA_FTYPE_MOSTLY_DT8 || ftype == LLAMA_FTYPE_MOSTLY_DT4 || ftype == LLAMA_FTYPE_MOSTLY_DT4S)",
)
patch_file(
    "src/llama-quant.cpp",
    "} else if (ftype == LLAMA_FTYPE_MOSTLY_DT9 || ftype == LLAMA_FTYPE_MOSTLY_DT9P || ftype == LLAMA_FTYPE_MOSTLY_DT8 || ftype == LLAMA_FTYPE_MOSTLY_DT4) {",
    "} else if (ftype == LLAMA_FTYPE_MOSTLY_DT9 || ftype == LLAMA_FTYPE_MOSTLY_DT9P || ftype == LLAMA_FTYPE_MOSTLY_DT8 || ftype == LLAMA_FTYPE_MOSTLY_DT4 || ftype == LLAMA_FTYPE_MOSTLY_DT4S) {",
)
patch_file(
    "src/llama-quant.cpp",
    "        case LLAMA_FTYPE_MOSTLY_DT4:     return GGML_TYPE_DT4;",
    """        case LLAMA_FTYPE_MOSTLY_DT4:     return GGML_TYPE_DT4;
        case LLAMA_FTYPE_MOSTLY_DT4S:    return GGML_TYPE_DT4S;""",
)

# 13. src/llama-model-loader.cpp
patch_file(
    "src/llama-model-loader.cpp",
    '        case LLAMA_FTYPE_MOSTLY_DT4:       name = LLAMA_FTYPE_PREFIX "DT4 - 2.5625 bpw FWHT-256 4D VQ (ZMM-resident)"; break;',
    '''        case LLAMA_FTYPE_MOSTLY_DT4:       name = LLAMA_FTYPE_PREFIX "DT4 - 2.5625 bpw FWHT-256 4D VQ (ZMM-resident)"; break;
        case LLAMA_FTYPE_MOSTLY_DT4S:      name = LLAMA_FTYPE_PREFIX "DT4S - 2.8125 bpw FWHT-256 4D VQ + 16x 4b scales"; break;''',
)
patch_file(
    "src/llama-model-loader.cpp",
    "            case GGML_TYPE_DT4:     ftype = LLAMA_FTYPE_MOSTLY_DT4;     break;",
    """            case GGML_TYPE_DT4:     ftype = LLAMA_FTYPE_MOSTLY_DT4;     break;
            case GGML_TYPE_DT4S:    ftype = LLAMA_FTYPE_MOSTLY_DT4S;    break;""",
)

# 14. tools/quantize/quantize.cpp
patch_file(
    "tools/quantize/quantize.cpp",
    '    { "DT4",      LLAMA_FTYPE_MOSTLY_DT4,      " 2.5625 bpw FWHT-256 4D vector quantization (ZMM-resident)", },',
    '''    { "DT4",      LLAMA_FTYPE_MOSTLY_DT4,      " 2.5625 bpw FWHT-256 4D vector quantization (ZMM-resident)", },
    { "DT4S",     LLAMA_FTYPE_MOSTLY_DT4S,     " 2.8125 bpw FWHT-256 4D VQ + 16x 4-bit lane scales", },''',
)

# 15. tests/test-quantize-fns.cpp
patch_file(
    "tests/test-quantize-fns.cpp",
    "                type == GGML_TYPE_DT4     ? MAX_QUANTIZATION_TOTAL_ERROR_TERNARY :",
    "                type == GGML_TYPE_DT4 || type == GGML_TYPE_DT4S ? MAX_QUANTIZATION_TOTAL_ERROR_TERNARY :",
    optional=True,
)
patch_file(
    "tests/test-quantize-fns.cpp",
    "                : type == GGML_TYPE_DT4",
    "                : type == GGML_TYPE_DT4 || type == GGML_TYPE_DT4S",
    optional=True,
)

# 16. gguf-py/gguf/constants.py
patch_file(
    "gguf-py/gguf/constants.py",
    "    DT4         = 148",
    """    DT4         = 148
    DT4S        = 149""",
)
patch_file(
    "gguf-py/gguf/constants.py",
    "    MOSTLY_DT4           = 148  # FWHT-256 + 4D Vector Quantization 64-entry (2.5625 bpw)",
    """    MOSTLY_DT4           = 148  # FWHT-256 + 4D Vector Quantization 64-entry (2.5625 bpw)
    MOSTLY_DT4S          = 149  # FWHT-256 + 4D VQ 64-entry + 16x 4-bit lane scales (2.8125 bpw)""",
)
patch_file(
    "gguf-py/gguf/constants.py",
    "    GGMLQuantizationType.DT4:    (256, 82),",
    """    GGMLQuantizationType.DT4:    (256, 82),
    GGMLQuantizationType.DT4S:   (256, 90),""",
)

print("ALL 16 FILES PATCHED SUCCESSFULLY FOR DT4S (v5)!")