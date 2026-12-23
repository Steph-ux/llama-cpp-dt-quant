#!/usr/bin/env python3
"""
apply_t25s_v9.py — Native llama.cpp (ggml) patcher for GGML_TYPE_T25S = 153 (v7.0)
- Format: T25S (90 B / 256w = 2.8125 bpw)
  FWHT-256 + 2D Circular Bitshift Trellis (8 rings x 16 pairs, 4-state tail-biting,
  128-entry exact-symmetric int8 LUT, 16x 4-bit lane-aligned sub-scales).
- Inference: AVX-512 VBMI + VNNI (vprorq + vpaddb{k} + vpermi2b + vpdpbusd) with
  zero-overhead hoisted unsigned-LUT bias subtraction and 8-row vertical repack (block_t25sx8).
- Quantizer: Native CPU --imatrix Block-32 Cholesky LDLQ + diag(U_cc)^(-2)-weighted
  exact tail-biting 4-state Viterbi + spatial imatrix-weighted LS scale refit.
- Idempotent & cross-platform (auto-detects dt_build_imatrix_cholesky_256 vs dt4s_build_imatrix_cholesky_256).
"""

import os
import sys

# ============================================================================
# 1. Exact-symmetric 128-entry 2D LUT for T25S (SQNR = 13.3821 dB, zero DC bias)
# ============================================================================
T25S_LUT0_I8 = [
    63, 31, 34, -40, -2, 120, 4, 79, -28, -23, -4, 14, -57, 32, -34, 14,
    26, -54, 31, -78, 36, 64, 38, 19, -39, -5, 18, 43, -1, -8, -73, -24,
    -102, 57, -8, 51, -37, 32, 20, -75, -21, -17, 68, -42, 88, -7, 51, 71,
    -13, 38, 13, 45, -39, 64, 62, -17, -18, 12, 92, 6, 59, 0, 107, 32,
    -63, -31, -34, 40, 2, -120, -4, -79, 28, 23, 4, -14, 57, -32, 34, -14,
    -26, 54, -31, 78, -36, -64, -38, -19, 39, 5, -18, -43, 1, 8, 73, 24,
    102, -57, 8, -51, 37, -32, -20, 75, 21, 17, -68, 42, -88, 7, -51, -71,
    13, -38, -13, -45, 39, -64, -62, 17, 18, -12, -92, -6, -59, 0, -107, -32,
]

T25S_LUT1_I8 = [
    41, -63, -113, 15, -45, 5, -19, -12, -116, 32, -75, -4, -6, 41, -13, 25,
    84, -25, 41, -24, -2, -8, -31, -38, -53, 58, -7, -63, 13, -32, 47, -13,
    -54, -60, -35, -33, -29, 8, -50, 85, 20, -62, 50, -65, -20, -9, -10, 95,
    66, -10, 6, 25, 40, -31, 10, -55, -21, -15, 17, -34, 72, -96, -48, -85,
    -41, 63, 113, -15, 45, -5, 19, 12, 116, -32, 75, 4, 6, -41, 13, -25,
    -84, 25, -41, 24, 2, 8, 31, 38, 53, -58, 7, 63, -13, 32, -47, 13,
    54, 60, 35, 33, 29, -8, 50, -85, -20, 62, -50, 65, 20, 9, 10, -95,
    -66, 10, -6, -25, -40, 31, -10, 55, 21, 15, -17, 34, -72, 96, 48, 85,
]


def fmt_c_array(vals, per_line=16):
    lines = []
    for i in range(0, len(vals), per_line):
        chunk = ", ".join(f"{v:4d}" for v in vals[i : i + per_line])
        lines.append(f"    {chunk},")
    return "\n".join(lines)


def patch_file(root, rel_path, fn):
    path = os.path.join(root, rel_path)
    with open(path, "r", encoding="utf-8") as f:
        orig = f.read()
    new = fn(orig)
    if new == orig:
        print(f"  [OK] already patched: {path}")
        return
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(new)
    print(f"  [PATCHED] {path}")


def replace_once(txt, old, new, label=""):
    if new in txt:
        return txt
    if old not in txt:
        raise RuntimeError(f"Anchor not found ({label}): {old[:120]!r}")
    return txt.replace(old, new, 1)


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "."
    print(f"[apply_t25s_v9] Patching {root} with GGML_TYPE_T25S = 153 (2.8125 bpw, 90 B / 256w)...")

    # 1. ggml/include/ggml.h
    def p_ggml_h(t):
        if "GGML_TYPE_T25S" in t:
            return t
        t = replace_once(
            t,
            "        GGML_TYPE_D4PS32  = 152, // FWHT-256 + 4D D4+1/4 Lattice 32-entry VQ + 16x4b scales (2.5625 bpw)\n"
            "        GGML_TYPE_COUNT   = 153,",
            "        GGML_TYPE_D4PS32  = 152, // FWHT-256 + 4D D4+1/4 Lattice 32-entry VQ + 16x4b scales (2.5625 bpw)\n"
            "        GGML_TYPE_T25S    = 153, // FWHT-256 + 2D Circular Bitshift Trellis + 16x4b scales (2.8125 bpw)\n"
            "        GGML_TYPE_COUNT   = 154,",
            "ggml.h enum",
        )
        return t

    patch_file(root, "ggml/include/ggml.h", p_ggml_h)

    # 2. ggml/src/ggml-common.h
    def p_ggml_common_h(t):
        if "block_t25s" in t:
            return t
        block_def = (
            'static_assert(sizeof(block_d4ps32) == 82, "wrong d4ps32 block size/padding");\n'
            "\n"
            "// T25S (v9): FWHT-256 + 2D Circular Bitshift Trellis (8 rings x 16 pairs, 4-state) + 16x4b sub-scales (2.8125 bpw, 90 B / 256w)\n"
            "#define QK_T25S 256\n"
            "typedef struct {\n"
            "    ggml_half d;            //  2 B: fp16 super-scale (max half-ring RMS; avoids fp16 subnormal underflow)\n"
            "    uint8_t   sc[8];        //  8 B: 16 x 4-bit lane scales (m=0..7 low nibble, m=8..15 high nibble; value = nib + 1 in 1..16)\n"
            "    uint8_t   hi_even[8];   //  8 B: uint64_t bitmask for bit 6 of the 64 even pairs\n"
            "    uint8_t   hi_odd[8];    //  8 B: uint64_t bitmask for bit 6 of the 64 odd pairs\n"
            "    uint8_t   rings[64];    // 64 B: 8 x uint64_t circular bitshift rings (pre-rotated left by 2 bits for vprorq)\n"
            "} block_t25s;\n"
            'static_assert(sizeof(block_t25s) == 90, "wrong t25s block size/padding");'
        )
        return replace_once(
            t,
            'static_assert(sizeof(block_d4ps32) == 82, "wrong d4ps32 block size/padding");',
            block_def,
            "ggml-common.h block_t25s",
        )

    patch_file(root, "ggml/src/ggml-common.h", p_ggml_common_h)

    # 3. ggml/src/ggml-dt9.h
    def p_ggml_dt9_h(t):
        if "T25S_LUT0_I8" in t:
            return t
        u8_0 = [v + 128 for v in T25S_LUT0_I8]
        u8_1 = [v + 128 for v in T25S_LUT1_I8]
        lut_block = f"""
// ============================================================================
// T25S (v9): 2D Circular Bitshift Trellis 128-entry Exact-Symmetric LUT
// SQNR = 13.3821 dB (zero DC bias: lut[e+64] == -lut[e])
// Dequantized value: d_fp16 * (sc[m] + 1) * T25S_SCALE_CONST * T25S_LUT*_I8[e]
// ============================================================================
#define T25S_LUT_SCALE   (2.845248f / 120.0f)
#define T25S_SCALE_CONST (2.845248f / (120.0f * 16.0f))

static const int8_t T25S_LUT0_I8[128] = {{
{fmt_c_array(T25S_LUT0_I8)}
}};

static const int8_t T25S_LUT1_I8[128] = {{
{fmt_c_array(T25S_LUT1_I8)}
}};

// Pre-offset unsigned LUT (lut_i8 + 128 in [8..248]) for zero-sign-mask AVX-512 vpdpbusd
static const uint8_t T25S_LUT0_U8[128] = {{
{fmt_c_array(u8_0)}
}};

static const uint8_t T25S_LUT1_U8[128] = {{
{fmt_c_array(u8_1)}
}};
"""
        return t + lut_block

    patch_file(root, "ggml/src/ggml-dt9.h", p_ggml_dt9_h)

    # 4. ggml/src/ggml-quants.h
    def p_ggml_quants_h(t):
        if "quantize_row_t25s_ref" in t:
            return t
        t = replace_once(
            t,
            "GGML_API void quantize_row_d4ps32_ref(const float * GGML_RESTRICT x, block_d4ps32 * GGML_RESTRICT y, int64_t k);",
            "GGML_API void quantize_row_d4ps32_ref(const float * GGML_RESTRICT x, block_d4ps32 * GGML_RESTRICT y, int64_t k);\n"
            "GGML_API void quantize_row_t25s_ref  (const float * GGML_RESTRICT x, block_t25s   * GGML_RESTRICT y, int64_t k);",
            "ggml-quants.h quantize_row_t25s_ref",
        )
        t = replace_once(
            t,
            "GGML_API void dequantize_row_d4ps32(const block_d4ps32 * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k);",
            "GGML_API void dequantize_row_d4ps32(const block_d4ps32 * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k);\n"
            "GGML_API void dequantize_row_t25s  (const block_t25s   * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k);",
            "ggml-quants.h dequantize_row_t25s",
        )
        t = replace_once(
            t,
            "GGML_API size_t quantize_d4ps32(const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);",
            "GGML_API size_t quantize_d4ps32(const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);\n"
            "GGML_API size_t quantize_t25s  (const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);",
            "ggml-quants.h quantize_t25s",
        )
        return t

    patch_file(root, "ggml/src/ggml-quants.h", p_ggml_quants_h)

    # 5. ggml/src/ggml-quants.c
    def p_ggml_quants_c(t):
        if "quantize_row_t25s_ref" in t:
            return t
        # Auto-detect cholesky helper name (Linux: dt_build_imatrix_cholesky_256, Windows: dt4s_build_imatrix_cholesky_256)
        chol_fn = "dt4s_build_imatrix_cholesky_256" if "static bool dt4s_build_imatrix_cholesky_256(" in t else "dt_build_imatrix_cholesky_256"

        t = replace_once(
            t,
            "        case GGML_TYPE_D4PS32:\n"
            "            {\n"
            "                VALIDATE_ROW_DATA_D_F16_IMPL(block_d4ps32, data, nb);\n"
            "            } break;",
            "        case GGML_TYPE_D4PS32:\n"
            "            {\n"
            "                VALIDATE_ROW_DATA_D_F16_IMPL(block_d4ps32, data, nb);\n"
            "            } break;\n"
            "        case GGML_TYPE_T25S:\n"
            "            {\n"
            "                VALIDATE_ROW_DATA_D_F16_IMPL(block_t25s, data, nb);\n"
            "            } break;",
            "ggml-quants.c validate_row_data",
        )

        t25s_impl = f"""
// ============================================================================
// T25S (v9): FWHT-256 + 2D Circular Bitshift Trellis + 16x4b lane scales (2.8125 bpw, 90 B / 256w)
// Exact tail-biting 4-state Viterbi + Block-32 Cholesky LDLQ (--imatrix)
// ============================================================================

static void t25s_viterbi_ring16(
    const float * GGML_RESTRICT x32,
    const float * GGML_RESTRICT w32,
    const float lut0[128],
    const float lut1[128],
    uint64_t * out_ring,
    uint16_t * out_hi,
    float * GGML_RESTRICT recon32
) {{
    const float INF = 1e30f;
    float best_cost = INF;
    uint64_t best_rb = 0;
    uint16_t best_hb = 0;

    float dp[4], ndp[4];
    uint8_t prev_s[16][4];
    uint8_t prev_b[16][4];

    for (int st = 0; st < 4; ++st) {{
        for (int s = 0; s < 4; ++s) {{
            dp[s] = (s == st) ? 0.0f : INF;
        }}
        for (int i = 0; i < 16; ++i) {{
            for (int ns = 0; ns < 4; ++ns) {{
                ndp[ns] = INF;
            }}
            const float x0 = x32[2 * i + 0];
            const float x1 = x32[2 * i + 1];
            const float w0 = w32 ? w32[2 * i + 0] : 1.0f;
            const float w1 = w32 ? w32[2 * i + 1] : 1.0f;

            for (int s = 0; s < 4; ++s) {{
                const float base = dp[s];
                if (base >= INF * 0.5f) continue;
                for (int b_lo = 0; b_lo < 16; ++b_lo) {{
                    const int ns = b_lo >> 2;
                    const int e0 = s | (b_lo << 2);
                    const int e1 = e0 | 64;
                    const float d00 = x0 - lut0[e0];
                    const float d01 = x1 - lut1[e0];
                    const float c0 = base + w0 * d00 * d00 + w1 * d01 * d01;
                    const float d10 = x0 - lut0[e1];
                    const float d11 = x1 - lut1[e1];
                    const float c1 = base + w0 * d10 * d10 + w1 * d11 * d11;
                    const float c = (c0 <= c1) ? c0 : c1;
                    const uint8_t b5 = (uint8_t)((c0 <= c1) ? b_lo : (b_lo | 16));
                    if (c < ndp[ns]) {{
                        ndp[ns] = c;
                        prev_s[i][ns] = (uint8_t)s;
                        prev_b[i][ns] = b5;
                    }}
                }}
            }}
            for (int s = 0; s < 4; ++s) {{
                dp[s] = ndp[s];
            }}
        }}
        if (dp[st] < best_cost) {{
            best_cost = dp[st];
            int cur = st;
            uint64_t rb = 0;
            uint16_t hb = 0;
            for (int i = 15; i >= 0; --i) {{
                const uint8_t b5 = prev_b[i][cur];
                rb |= ((uint64_t)(b5 & 15u) << (4 * i));
                hb |= ((uint16_t)(b5 >> 4) << i);
                cur = prev_s[i][cur];
            }}
            best_rb = rb;
            best_hb = hb;
        }}
    }}

    // Pre-rotate left by 2 bits so pair i's 6-bit index is ((ring ror (4*i)) & 0x3F)
    const uint64_t r_rot = (best_rb << 2) | (best_rb >> 62);
    *out_ring = r_rot;
    *out_hi   = best_hb;

    if (recon32) {{
        for (int i = 0; i < 16; ++i) {{
            const uint64_t rr = (i == 0) ? r_rot : ((r_rot >> (4 * i)) | (r_rot << (64 - 4 * i)));
            const int e = (int)(rr & 0x3Fu) | (((best_hb >> i) & 1u) << 6);
            recon32[2 * i + 0] = lut0[e];
            recon32[2 * i + 1] = lut1[e];
        }}
    }}
}}

static inline void t25s_build_lut_f32(float lut0[128], float lut1[128]) {{
    for (int e = 0; e < 128; ++e) {{
        lut0[e] = (float)T25S_LUT0_I8[e] * T25S_LUT_SCALE;
        lut1[e] = (float)T25S_LUT1_I8[e] * T25S_LUT_SCALE;
    }}
}}

void quantize_row_t25s_ref(const float * GGML_RESTRICT x, block_t25s * GGML_RESTRICT y, int64_t k) {{
    assert(k % QK_T25S == 0);
    const int64_t nb = k / QK_T25S;
    float lut0[128], lut1[128];
    t25s_build_lut_f32(lut0, lut1);

    float buf[QK_T25S];
    for (int64_t blk = 0; blk < nb; ++blk) {{
        memcpy(buf, x + blk * QK_T25S, sizeof(buf));
        dt9_apply_signs_256_scalar(buf);
        dt9_fwht_256_scalar(buf);

        float sub_rms[16];
        float max_rms = 0.0f;
        for (int m = 0; m < 16; ++m) {{
            float ss = 0.0f;
            for (int kk = 0; kk < 4; ++kk) {{
                const int j = 4 * m + kk;
                const float v0 = buf[j +   0];
                const float v1 = buf[j +  64];
                const float v2 = buf[j + 128];
                const float v3 = buf[j + 192];
                ss += v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
            }}
            sub_rms[m] = sqrtf(ss * (1.0f / 16.0f));
            if (sub_rms[m] > max_rms) max_rms = sub_rms[m];
        }}

        if (max_rms < 1e-12f) {{
            memset(&y[blk], 0, sizeof(block_t25s));
            continue;
        }}

        const ggml_half d_h = GGML_FP32_TO_FP16(max_rms);
        const float d_blk = GGML_FP16_TO_FP32(d_h);
        uint8_t q_sc[16];
        float eff_scale[16];
        for (int m = 0; m < 16; ++m) {{
            int q = (int)lrintf((sub_rms[m] / max_rms) * 16.0f);
            if (q < 1) q = 1;
            if (q > 16) q = 16;
            q_sc[m] = (uint8_t)(q - 1);
            eff_scale[m] = d_blk * ((float)q * (1.0f / 16.0f));
        }}

        uint64_t rings[8];
        uint64_t hi_even = 0, hi_odd = 0;
        double num = 0.0, den = 0.0;

        for (int c = 0; c < 8; ++c) {{
            float x32[32];
            float recon32[32];
            for (int b = 0; b < 8; ++b) {{
                const int j = 8 * c + b;
                const int m = j >> 2;
                const float inv_s = 1.0f / (eff_scale[m] + 1e-12f);
                const int i_even = 2 * b;
                const int i_odd  = 2 * b + 1;
                x32[2 * i_even + 0] = buf[j +   0] * inv_s;
                x32[2 * i_even + 1] = buf[j +  64] * inv_s;
                x32[2 * i_odd  + 0] = buf[j + 128] * inv_s;
                x32[2 * i_odd  + 1] = buf[j + 192] * inv_s;
            }}
            uint64_t r_bits = 0;
            uint16_t h_bits = 0;
            t25s_viterbi_ring16(x32, NULL, lut0, lut1, &r_bits, &h_bits, recon32);
            rings[c] = r_bits;

            for (int b = 0; b < 8; ++b) {{
                const int j = 8 * c + b;
                const int m = j >> 2;
                const float sc_f = (float)(q_sc[m] + 1) * (1.0f / 16.0f);
                const int i_even = 2 * b;
                const int i_odd  = 2 * b + 1;
                if ((h_bits >> i_even) & 1u) hi_even |= (1ULL << j);
                if ((h_bits >> i_odd ) & 1u) hi_odd  |= (1ULL << j);

                const float q0 = recon32[2 * i_even + 0] * sc_f;
                const float q1 = recon32[2 * i_even + 1] * sc_f;
                const float q2 = recon32[2 * i_odd  + 0] * sc_f;
                const float q3 = recon32[2 * i_odd  + 1] * sc_f;
                num += (double)buf[j +   0] * q0 + (double)buf[j +  64] * q1
                     + (double)buf[j + 128] * q2 + (double)buf[j + 192] * q3;
                den += (double)q0 * q0 + (double)q1 * q1 + (double)q2 * q2 + (double)q3 * q3;
            }}
        }}

        float d_opt = d_blk;
        if (den > 1e-18 && num > 0.0) {{
            const float cand = (float)(num / den);
            if (cand > 0.5f * d_blk && cand < 1.5f * d_blk) {{
                d_opt = cand;
            }}
        }}

        y[blk].d = GGML_FP32_TO_FP16(d_opt);
        for (int m = 0; m < 8; ++m) {{
            y[blk].sc[m] = (uint8_t)((q_sc[m] & 0x0Fu) | ((q_sc[m + 8] & 0x0Fu) << 4));
        }}
        memcpy(y[blk].hi_even, &hi_even, 8);
        memcpy(y[blk].hi_odd,  &hi_odd,  8);
        memcpy(y[blk].rings,   rings,    64);
    }}
}}

void dequantize_row_t25s(const block_t25s * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) {{
    assert(k % QK_T25S == 0);
    const int64_t nb = k / QK_T25S;
    float buf[QK_T25S];

    for (int64_t blk = 0; blk < nb; ++blk) {{
        const float d_base = GGML_FP16_TO_FP32(x[blk].d) * T25S_SCALE_CONST;
        float dm[16];
        for (int m = 0; m < 8; ++m) {{
            dm[m]     = d_base * (float)((x[blk].sc[m] & 0x0Fu) + 1u);
            dm[m + 8] = d_base * (float)((x[blk].sc[m] >> 4)    + 1u);
        }}

        uint64_t hi_even, hi_odd, rings[8];
        memcpy(&hi_even, x[blk].hi_even, 8);
        memcpy(&hi_odd,  x[blk].hi_odd,  8);
        memcpy(rings,    x[blk].rings,   64);

        for (int c = 0; c < 8; ++c) {{
            const uint64_t r_even = rings[c];
            const uint64_t r_odd  = (r_even >> 4) | (r_even << 60);
            for (int b = 0; b < 8; ++b) {{
                const int j = 8 * c + b;
                const float sc = dm[j >> 2];
                const int ee = (int)((r_even >> (8 * b)) & 0x3Fu) | ((int)((hi_even >> j) & 1ULL) << 6);
                const int eo = (int)((r_odd  >> (8 * b)) & 0x3Fu) | ((int)((hi_odd  >> j) & 1ULL) << 6);

                buf[j +   0] = sc * (float)T25S_LUT0_I8[ee];
                buf[j +  64] = sc * (float)T25S_LUT1_I8[ee];
                buf[j + 128] = sc * (float)T25S_LUT0_I8[eo];
                buf[j + 192] = sc * (float)T25S_LUT1_I8[eo];
            }}
        }}

        dt9_fwht_256_scalar(buf);
        dt9_apply_signs_256_scalar(buf);
        memcpy(y + blk * QK_T25S, buf, sizeof(buf));
    }}
}}

static void quantize_block_t25s_gptq(
    const float * GGML_RESTRICT x_blk,
    const float * GGML_RESTRICT qw_blk,
    block_t25s  * GGML_RESTRICT y_blk,
    const float * GGML_RESTRICT U,
    const int   * GGML_RESTRICT perm,
    const float lut0[128],
    const float lut1[128]
) {{
    float buf[QK_T25S];
    memcpy(buf, x_blk, QK_T25S * sizeof(float));
    dt9_apply_signs_256_scalar(buf);
    dt9_fwht_256_scalar(buf);

    float sub_rms[16];
    float max_rms = 0.0f;
    for (int m = 0; m < 16; ++m) {{
        float ss = 0.0f;
        for (int kk = 0; kk < 4; ++kk) {{
            const int j = 4 * m + kk;
            const float v0 = buf[j +   0];
            const float v1 = buf[j +  64];
            const float v2 = buf[j + 128];
            const float v3 = buf[j + 192];
            ss += v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
        }}
        sub_rms[m] = sqrtf(ss * (1.0f / 16.0f));
        if (sub_rms[m] > max_rms) max_rms = sub_rms[m];
    }}

    if (max_rms < 1e-12f) {{
        memset(y_blk, 0, sizeof(block_t25s));
        return;
    }}

    const ggml_half d_h = GGML_FP32_TO_FP16(max_rms);
    const float d_blk = GGML_FP16_TO_FP32(d_h);
    uint8_t q_sc[16];
    float eff_scale[16];
    for (int m = 0; m < 16; ++m) {{
        int q = (int)lrintf((sub_rms[m] / max_rms) * 16.0f);
        if (q < 1) q = 1;
        if (q > 16) q = 16;
        q_sc[m] = (uint8_t)(q - 1);
        eff_scale[m] = d_blk * ((float)q * (1.0f / 16.0f));
    }}

    // Permute rotated weights into ring order (8 rings x 32 weights)
    float u_p[QK_T25S];
    for (int p = 0; p < QK_T25S; ++p) {{
        u_p[p] = buf[perm[p]];
    }}

    float v_rot[QK_T25S];
    uint64_t rings[8];
    uint64_t hi_even = 0, hi_odd = 0;

    for (int c = 0; c < 8; ++c) {{
        const int s0 = c * 32;
        float x32[32], w32[32], d32[32], recon32[32];

        for (int b = 0; b < 8; ++b) {{
            const int j = 8 * c + b;
            const int m = j >> 2;
            const float sc_m = eff_scale[m];
            const float inv_s = 1.0f / (sc_m + 1e-12f);
            const int i_even = 2 * b;
            const int i_odd  = 2 * b + 1;
            const int p0 = 2 * i_even + 0;
            const int p1 = 2 * i_even + 1;
            const int p2 = 2 * i_odd  + 0;
            const int p3 = 2 * i_odd  + 1;

            d32[p0] = sc_m; d32[p1] = sc_m; d32[p2] = sc_m; d32[p3] = sc_m;
            x32[p0] = u_p[s0 + p0] * inv_s;
            x32[p1] = u_p[s0 + p1] * inv_s;
            x32[p2] = u_p[s0 + p2] * inv_s;
            x32[p3] = u_p[s0 + p3] * inv_s;

            // Exact local Hessian importance: (sc_m / U[ii, ii])^2
            const float u0 = U[(s0 + p0) * 256 + (s0 + p0)];
            const float u1 = U[(s0 + p1) * 256 + (s0 + p1)];
            const float u2 = U[(s0 + p2) * 256 + (s0 + p2)];
            const float u3 = U[(s0 + p3) * 256 + (s0 + p3)];
            w32[p0] = (sc_m * sc_m) / (u0 * u0 + 1e-12f);
            w32[p1] = (sc_m * sc_m) / (u1 * u1 + 1e-12f);
            w32[p2] = (sc_m * sc_m) / (u2 * u2 + 1e-12f);
            w32[p3] = (sc_m * sc_m) / (u3 * u3 + 1e-12f);
        }}

        uint64_t r_bits = 0;
        uint16_t h_bits = 0;
        t25s_viterbi_ring16(x32, w32, lut0, lut1, &r_bits, &h_bits, recon32);
        rings[c] = r_bits;

        for (int b = 0; b < 8; ++b) {{
            const int j = 8 * c + b;
            if ((h_bits >> (2 * b))     & 1u) hi_even |= (1ULL << j);
            if ((h_bits >> (2 * b + 1)) & 1u) hi_odd  |= (1ULL << j);
        }}

        // Store unscaled (unit-d) reconstruction for spatial imatrix LS refit
        for (int r = 0; r < 32; ++r) {{
            const float sc_unit = d32[r] / (d_blk + 1e-12f);
            v_rot[perm[s0 + r]] = recon32[r] * sc_unit;
        }}

        // Block-32 Cholesky GPTQ error propagation: solve U_cc^T * e = (u_p_c - q_c), update u_p[s0+32..255]
        if (c < 7) {{
            float e[32];
            for (int r = 0; r < 32; ++r) {{
                float diff = u_p[s0 + r] - recon32[r] * d32[r];
                for (int k = 0; k < r; ++k) {{
                    diff -= U[(s0 + k) * 256 + (s0 + r)] * e[k];
                }}
                e[r] = diff / (U[(s0 + r) * 256 + (s0 + r)] + 1e-12f);
            }}
            for (int r = 0; r < 32; ++r) {{
                const float er = e[r];
                const float * Ur = U + (s0 + r) * 256;
                for (int jj = s0 + 32; jj < QK_T25S; ++jj) {{
                    u_p[jj] -= er * Ur[jj];
                }}
            }}
        }}
    }}

    // Spatial-domain imatrix-weighted LS refit of fp16 d
    dt9_fwht_256_scalar(v_rot);
    dt9_apply_signs_256_scalar(v_rot);

    double num = 0.0, den = 0.0;
    for (int j = 0; j < QK_T25S; ++j) {{
        const double iw = (isfinite(qw_blk[j]) && qw_blk[j] > 0.0f) ? (double)qw_blk[j] : 0.0;
        const double vj = (double)v_rot[j];
        num += iw * (double)x_blk[j] * vj;
        den += iw * vj * vj;
    }}
    float d_opt = d_blk;
    if (den > 1e-18 && num > 0.0) {{
        const float cand = (float)(num / den);
        if (cand > 0.5f * d_blk && cand < 1.5f * d_blk) {{
            d_opt = cand;
        }}
    }}

    y_blk->d = GGML_FP32_TO_FP16(d_opt);
    for (int m = 0; m < 8; ++m) {{
        y_blk->sc[m] = (uint8_t)((q_sc[m] & 0x0Fu) | ((q_sc[m + 8] & 0x0Fu) << 4));
    }}
    memcpy(y_blk->hi_even, &hi_even, 8);
    memcpy(y_blk->hi_odd,  &hi_odd,  8);
    memcpy(y_blk->rings,   rings,    64);
}}

size_t quantize_t25s(const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix) {{
    assert(n_per_row % QK_T25S == 0);
    const size_t row_size = ggml_row_size(GGML_TYPE_T25S, n_per_row);
    const int64_t nb = n_per_row / QK_T25S;

    if (!imatrix) {{
        char * out = (char *)dst;
        for (int64_t row = 0; row < nrows; ++row) {{
            quantize_row_t25s_ref(src + row * n_per_row, (block_t25s *)(out + row * row_size), n_per_row);
        }}
        return (size_t)nrows * row_size;
    }}

    float * U = (float *) malloc(256 * 256 * sizeof(float));
    if (!U) {{
        char * out = (char *)dst;
        for (int64_t row = 0; row < nrows; ++row) {{
            quantize_row_t25s_ref(src + row * n_per_row, (block_t25s *)(out + row * row_size), n_per_row);
        }}
        return (size_t)nrows * row_size;
    }}

    float lut0[128], lut1[128];
    t25s_build_lut_f32(lut0, lut1);

    // Ring permutation: ring c (0..7), pair 2*b (even -> j+0, j+64), pair 2*b+1 (odd -> j+128, j+192)
    int perm[256];
    for (int c = 0; c < 8; ++c) {{
        for (int b = 0; b < 8; ++b) {{
            const int j = 8 * c + b;
            perm[c * 32 + 4 * b + 0] = j +   0;
            perm[c * 32 + 4 * b + 1] = j +  64;
            perm[c * 32 + 4 * b + 2] = j + 128;
            perm[c * 32 + 4 * b + 3] = j + 192;
        }}
    }}

    for (int64_t b = 0; b < nb; ++b) {{
        const float * qw_blk = imatrix + b * QK_T25S;
        const bool use_gptq = {chol_fn}(qw_blk, perm, U);
        if (use_gptq) {{
            for (int64_t row = 0; row < nrows; ++row) {{
                const float * x_blk = src + row * n_per_row + b * QK_T25S;
                block_t25s * y_blk = ((block_t25s *)((char *)dst + row * row_size)) + b;
                quantize_block_t25s_gptq(x_blk, qw_blk, y_blk, U, perm, lut0, lut1);
            }}
        }} else {{
            for (int64_t row = 0; row < nrows; ++row) {{
                const float * x_blk = src + row * n_per_row + b * QK_T25S;
                block_t25s * y_blk = ((block_t25s *)((char *)dst + row * row_size)) + b;
                quantize_row_t25s_ref(x_blk, y_blk, QK_T25S);
            }}
        }}
    }}

    free(U);
    return (size_t)nrows * row_size;
}}
"""
        return t + t25s_impl

    patch_file(root, "ggml/src/ggml-quants.c", p_ggml_quants_c)

    # 6. ggml/src/ggml-cpu/quants.h
    def p_cpu_quants_h(t):
        if "quantize_row_t25s" in t:
            return t
        t = replace_once(
            t,
            "void quantize_row_d4ps32 (const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k);",
            "void quantize_row_d4ps32 (const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k);\n"
            "void quantize_row_t25s   (const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k);",
            "ggml-cpu/quants.h quantize_row_t25s",
        )
        t = replace_once(
            t,
            "void ggml_vec_dot_d4ps32_dt9_act(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);",
            "void ggml_vec_dot_d4ps32_dt9_act(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);\n"
            "void ggml_vec_dot_t25s_dt9_act  (int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);",
            "ggml-cpu/quants.h ggml_vec_dot_t25s_dt9_act",
        )
        return t

    patch_file(root, "ggml/src/ggml-cpu/quants.h", p_cpu_quants_h)

    # 7. ggml/src/ggml-cpu/quants.c
    def p_cpu_quants_c(t):
        if "ggml_vec_dot_t25s_dt9_act" in t:
            return t
        vec_dot_impl = """
void quantize_row_t25s(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_t25s_ref(x, (block_t25s *)y, k);
}

#if defined(__AVX2__) && !(defined(__AVX512VBMI__) && defined(__AVX512VNNI__) && defined(__AVX512BW__))
static inline __m256i t25s_avx2_dot_i8(__m256i w_i8, __m256i ys_i8, __m256i ones16) {
    // |w_i8| <= 120, |ys_i8| <= 127 => max |pair sum| = 30480 <= 32767 (zero int16 overflow)
    __m256i aw = _mm256_abs_epi8(w_i8);
    __m256i sy = _mm256_sign_epi8(ys_i8, w_i8);
    return _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sy), ones16);
}

static inline __m256i t25s_avx2_mask32_to_b64(uint32_t m) {
    const __m256i shuf = _mm256_setr_epi8(
        0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,
        2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3
    );
    const __m256i bitm = _mm256_set1_epi64x(0x8040201008040201ULL);
    __m256i v = _mm256_set1_epi32((int)m);
    v = _mm256_shuffle_epi8(v, shuf);
    __m256i eq = _mm256_cmpeq_epi8(_mm256_and_si256(v, bitm), bitm);
    return _mm256_and_si256(eq, _mm256_set1_epi8(0x40));
}

static inline void t25s_avx2_lut128_pair(const __m256i t0[8], const __m256i t1[8], __m256i idx, __m256i * w0, __m256i * w1) {
    const __m256i hi = _mm256_and_si256(idx, _mm256_set1_epi8(0x70));
    const __m256i lo = _mm256_and_si256(idx, _mm256_set1_epi8(0x0F));
    __m256i a0 = _mm256_setzero_si256();
    __m256i a1 = _mm256_setzero_si256();
    #define T25S_A2_STEP(K) do { \
        __m256i m = _mm256_cmpeq_epi8(hi, _mm256_set1_epi8((char)((K) * 16))); \
        a0 = _mm256_or_si256(a0, _mm256_and_si256(_mm256_shuffle_epi8(t0[K], lo), m)); \
        a1 = _mm256_or_si256(a1, _mm256_and_si256(_mm256_shuffle_epi8(t1[K], lo), m)); \
    } while (0)
    T25S_A2_STEP(0); T25S_A2_STEP(1); T25S_A2_STEP(2); T25S_A2_STEP(3);
    T25S_A2_STEP(4); T25S_A2_STEP(5); T25S_A2_STEP(6); T25S_A2_STEP(7);
    #undef T25S_A2_STEP
    *w0 = a0;
    *w1 = a1;
}
#endif

#if defined(__ARM_NEON) && defined(__aarch64__)
static inline int8x16_t t25s_neon_lut128(int8x16x4_t lut_lo, int8x16x4_t lut_hi, uint8x16_t idx) {
    int8x16_t lo = vqtbl4q_s8(lut_lo, idx);
    int8x16_t hi = vqtbl4q_s8(lut_hi, vsubq_u8(idx, vdupq_n_u8(64)));
    return vorrq_s8(lo, hi);
}

static inline int32x4_t t25s_neon_dot_s8(int8x16_t w, int8x16_t ys) {
#if defined(__ARM_FEATURE_DOTPROD)
    return vdotq_s32(vdupq_n_s32(0), w, ys);
#else
    int16x8_t p_lo = vmull_s8(vget_low_s8(w), vget_low_s8(ys));
    int16x8_t p_hi = vmull_s8(vget_high_s8(w), vget_high_s8(ys));
    int32x4_t s_lo = vpaddlq_s16(p_lo);
    int32x4_t s_hi = vpaddlq_s16(p_hi);
    return vpaddq_s32(s_lo, s_hi);
#endif
}

static inline uint8x16_t t25s_neon_mask16_to_b64(uint16_t m) {
    const uint8_t b0 = (uint8_t)(m & 0xFFu);
    const uint8_t b1 = (uint8_t)(m >> 8);
    const uint8x16_t bytes = vcombine_u8(vdup_n_u8(b0), vdup_n_u8(b1));
    static const uint8_t bit_arr[16] = {1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128};
    const uint8x16_t bitm = vld1q_u8(bit_arr);
    const uint8x16_t tst = vtstq_u8(bytes, bitm);
    return vandq_u8(tst, vdupq_n_u8(0x40));
}
#endif

void ggml_vec_dot_t25s_dt9_act(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    GGML_UNUSED(nrc);
    GGML_UNUSED(bx);
    GGML_UNUSED(by);
    GGML_UNUSED(bs);

    const int nb = n / QK_T25S;
    const block_t25s    * GGML_RESTRICT x = (const block_t25s    *)vx;
    const block_dt9_act * GGML_RESTRICT y = (const block_dt9_act *)vy;

#if defined(__AVX512VBMI__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
    const __m512i l0_lo   = _mm512_loadu_si512((const __m512i *)(T25S_LUT0_U8 +  0));
    const __m512i l0_hi   = _mm512_loadu_si512((const __m512i *)(T25S_LUT0_U8 + 64));
    const __m512i l1_lo   = _mm512_loadu_si512((const __m512i *)(T25S_LUT1_U8 +  0));
    const __m512i l1_hi   = _mm512_loadu_si512((const __m512i *)(T25S_LUT1_U8 + 64));
    const __m512i zero    = _mm512_setzero_si512();
    const __m512i bias    = _mm512_set1_epi8((char)0x80);
    const __m512i c128    = _mm512_set1_epi8((char)0x80);
    const __m512i m3f     = _mm512_set1_epi8(0x3F);
    const __m512i b64     = _mm512_set1_epi8(0x40);
    const __m512i one_i32 = _mm512_set1_epi32(1);
    const __m128i m0f_128 = _mm_set1_epi8(0x0F);

    __m512 vacc = _mm512_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const __m512i ys0 = _mm512_sub_epi8(_mm512_loadu_si512((const __m512i *)(y[i].yu +   0)), bias);
        const __m512i ys1 = _mm512_sub_epi8(_mm512_loadu_si512((const __m512i *)(y[i].yu +  64)), bias);
        const __m512i ys2 = _mm512_sub_epi8(_mm512_loadu_si512((const __m512i *)(y[i].yu + 128)), bias);
        const __m512i ys3 = _mm512_sub_epi8(_mm512_loadu_si512((const __m512i *)(y[i].yu + 192)), bias);

        const __m512 vyd0 = _mm512_set1_ps(y[i].d[0] * T25S_SCALE_CONST);
        const __m512 vyd1 = _mm512_set1_ps(y[i].d[1] * T25S_SCALE_CONST);
        const __m512 vyd2 = _mm512_set1_ps(y[i].d[2] * T25S_SCALE_CONST);
        const __m512 vyd3 = _mm512_set1_ps(y[i].d[3] * T25S_SCALE_CONST);

        __m512 vy_bias = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, c128, ys0)), vyd0);
        vy_bias = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, c128, ys1)), vyd1, vy_bias);
        vy_bias = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, c128, ys2)), vyd2, vy_bias);
        vy_bias = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, c128, ys3)), vyd3, vy_bias);

        const __m512i z  = _mm512_loadu_si512((const __m512i *)x[i].rings);
        const __m512i ze = _mm512_and_si512(z, m3f);
        const __m512i zo = _mm512_and_si512(_mm512_ror_epi64(z, 4), m3f);

        uint64_t u_he, u_ho;
        memcpy(&u_he, x[i].hi_even, 8);
        memcpy(&u_ho, x[i].hi_odd,  8);
        const __m512i ie = _mm512_mask_add_epi8(ze, _cvtu64_mask64(u_he), ze, b64);
        const __m512i io = _mm512_mask_add_epi8(zo, _cvtu64_mask64(u_ho), zo, b64);

        const __m512i w0e = _mm512_permutex2var_epi8(l0_lo, ie, l0_hi);
        const __m512i w1e = _mm512_permutex2var_epi8(l1_lo, ie, l1_hi);
        const __m512i w0o = _mm512_permutex2var_epi8(l0_lo, io, l0_hi);
        const __m512i w1o = _mm512_permutex2var_epi8(l1_lo, io, l1_hi);

        const __m512i a0 = _mm512_dpbusd_epi32(zero, w0e, ys0);
        const __m512i a1 = _mm512_dpbusd_epi32(zero, w1e, ys1);
        const __m512i a2 = _mm512_dpbusd_epi32(zero, w0o, ys2);
        const __m512i a3 = _mm512_dpbusd_epi32(zero, w1o, ys3);

        const __m128i raw_sc = _mm_loadl_epi64((const __m128i *)x[i].sc);
        const __m128i sc_lo  = _mm_and_si128(raw_sc, m0f_128);
        const __m128i sc_hi  = _mm_and_si128(_mm_srli_epi16(raw_sc, 4), m0f_128);
        const __m128i sc_16  = _mm_unpacklo_epi64(sc_lo, sc_hi);
        const __m512  vsc    = _mm512_cvtepi32_ps(_mm512_add_epi32(_mm512_cvtepu8_epi32(sc_16), one_i32));
        const __m512  vdw    = _mm512_mul_ps(_mm512_set1_ps(GGML_FP16_TO_FP32(x[i].d)), vsc);

        __m512 vf = _mm512_fmsub_ps(_mm512_cvtepi32_ps(a0), vyd0, vy_bias);
        vf = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a1), vyd1, vf);
        vf = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a2), vyd2, vf);
        vf = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a3), vyd3, vf);

        vacc = _mm512_fmadd_ps(vdw, vf, vacc);
    }
    *s = _mm512_reduce_add_ps(vacc);
#elif defined(__AVX2__)
    __m256i lut0[8], lut1[8];
    for (int k = 0; k < 8; ++k) {
        lut0[k] = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(T25S_LUT0_I8 + 16 * k)));
        lut1[k] = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(T25S_LUT1_I8 + 16 * k)));
    }
    const __m256i bias   = _mm256_set1_epi8((char)0x80);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i one32  = _mm256_set1_epi32(1);
    const __m256i m3f    = _mm256_set1_epi8(0x3F);
    const __m128i m0f    = _mm_set1_epi8(0x0F);

    __m256 vacc_lo = _mm256_setzero_ps();
    __m256 vacc_hi = _mm256_setzero_ps();

    for (int i = 0; i < nb; ++i) {
        uint64_t he64, ho64;
        memcpy(&he64, x[i].hi_even, 8);
        memcpy(&ho64, x[i].hi_odd,  8);

        const __m256 yd0 = _mm256_set1_ps(y[i].d[0] * T25S_SCALE_CONST);
        const __m256 yd1 = _mm256_set1_ps(y[i].d[1] * T25S_SCALE_CONST);
        const __m256 yd2 = _mm256_set1_ps(y[i].d[2] * T25S_SCALE_CONST);
        const __m256 yd3 = _mm256_set1_ps(y[i].d[3] * T25S_SCALE_CONST);

        const __m128i raw_sc = _mm_loadl_epi64((const __m128i *)x[i].sc);
        const __m128i sc_lo8 = _mm_and_si128(raw_sc, m0f);
        const __m128i sc_hi8 = _mm_and_si128(_mm_srli_epi16(raw_sc, 4), m0f);
        const __m256  vd     = _mm256_set1_ps(GGML_FP16_TO_FP32(x[i].d));
        const __m256  vdw_lo = _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_cvtepu8_epi32(sc_lo8), one32)));
        const __m256  vdw_hi = _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_cvtepu8_epi32(sc_hi8), one32)));

        // Half 0 (rings 0..3 -> j = 0..31, m = 0..7)
        {
            const __m256i z  = _mm256_loadu_si256((const __m256i *)(x[i].rings + 0));
            const __m256i zr = _mm256_or_si256(_mm256_srli_epi64(z, 4), _mm256_slli_epi64(z, 60));
            const __m256i ie = _mm256_or_si256(_mm256_and_si256(z,  m3f), t25s_avx2_mask32_to_b64((uint32_t)he64));
            const __m256i io = _mm256_or_si256(_mm256_and_si256(zr, m3f), t25s_avx2_mask32_to_b64((uint32_t)ho64));

            __m256i w0e, w1e, w0o, w1o;
            t25s_avx2_lut128_pair(lut0, lut1, ie, &w0e, &w1e);
            t25s_avx2_lut128_pair(lut0, lut1, io, &w0o, &w1o);

            const __m256i ys0 = _mm256_sub_epi8(_mm256_loadu_si256((const __m256i *)(y[i].yu +   0)), bias);
            const __m256i ys1 = _mm256_sub_epi8(_mm256_loadu_si256((const __m256i *)(y[i].yu +  64)), bias);
            const __m256i ys2 = _mm256_sub_epi8(_mm256_loadu_si256((const __m256i *)(y[i].yu + 128)), bias);
            const __m256i ys3 = _mm256_sub_epi8(_mm256_loadu_si256((const __m256i *)(y[i].yu + 192)), bias);

            __m256 vf = _mm256_mul_ps(_mm256_cvtepi32_ps(t25s_avx2_dot_i8(w0e, ys0, ones16)), yd0);
            vf = _mm256_fmadd_ps(_mm256_cvtepi32_ps(t25s_avx2_dot_i8(w1e, ys1, ones16)), yd1, vf);
            vf = _mm256_fmadd_ps(_mm256_cvtepi32_ps(t25s_avx2_dot_i8(w0o, ys2, ones16)), yd2, vf);
            vf = _mm256_fmadd_ps(_mm256_cvtepi32_ps(t25s_avx2_dot_i8(w1o, ys3, ones16)), yd3, vf);
            vacc_lo = _mm256_fmadd_ps(vdw_lo, vf, vacc_lo);
        }
        // Half 1 (rings 4..7 -> j = 32..63, m = 8..15)
        {
            const __m256i z  = _mm256_loadu_si256((const __m256i *)(x[i].rings + 32));
            const __m256i zr = _mm256_or_si256(_mm256_srli_epi64(z, 4), _mm256_slli_epi64(z, 60));
            const __m256i ie = _mm256_or_si256(_mm256_and_si256(z,  m3f), t25s_avx2_mask32_to_b64((uint32_t)(he64 >> 32)));
            const __m256i io = _mm256_or_si256(_mm256_and_si256(zr, m3f), t25s_avx2_mask32_to_b64((uint32_t)(ho64 >> 32)));

            __m256i w0e, w1e, w0o, w1o;
            t25s_avx2_lut128_pair(lut0, lut1, ie, &w0e, &w1e);
            t25s_avx2_lut128_pair(lut0, lut1, io, &w0o, &w1o);

            const __m256i ys0 = _mm256_sub_epi8(_mm256_loadu_si256((const __m256i *)(y[i].yu +  32)), bias);
            const __m256i ys1 = _mm256_sub_epi8(_mm256_loadu_si256((const __m256i *)(y[i].yu +  96)), bias);
            const __m256i ys2 = _mm256_sub_epi8(_mm256_loadu_si256((const __m256i *)(y[i].yu + 160)), bias);
            const __m256i ys3 = _mm256_sub_epi8(_mm256_loadu_si256((const __m256i *)(y[i].yu + 224)), bias);

            __m256 vf = _mm256_mul_ps(_mm256_cvtepi32_ps(t25s_avx2_dot_i8(w0e, ys0, ones16)), yd0);
            vf = _mm256_fmadd_ps(_mm256_cvtepi32_ps(t25s_avx2_dot_i8(w1e, ys1, ones16)), yd1, vf);
            vf = _mm256_fmadd_ps(_mm256_cvtepi32_ps(t25s_avx2_dot_i8(w0o, ys2, ones16)), yd2, vf);
            vf = _mm256_fmadd_ps(_mm256_cvtepi32_ps(t25s_avx2_dot_i8(w1o, ys3, ones16)), yd3, vf);
            vacc_hi = _mm256_fmadd_ps(vdw_hi, vf, vacc_hi);
        }
    }

    __m256 vsum = _mm256_add_ps(vacc_lo, vacc_hi);
    __m128 v128 = _mm_add_ps(_mm256_castps256_ps128(vsum), _mm256_extractf128_ps(vsum, 1));
    v128 = _mm_hadd_ps(v128, v128);
    v128 = _mm_hadd_ps(v128, v128);
    *s = _mm_cvtss_f32(v128);
#elif defined(__ARM_NEON) && defined(__aarch64__)
    const int8x16x4_t lut0_lo = {{ vld1q_s8(T25S_LUT0_I8 +  0), vld1q_s8(T25S_LUT0_I8 + 16), vld1q_s8(T25S_LUT0_I8 + 32), vld1q_s8(T25S_LUT0_I8 + 48) }};
    const int8x16x4_t lut0_hi = {{ vld1q_s8(T25S_LUT0_I8 + 64), vld1q_s8(T25S_LUT0_I8 + 80), vld1q_s8(T25S_LUT0_I8 + 96), vld1q_s8(T25S_LUT0_I8 +112) }};
    const int8x16x4_t lut1_lo = {{ vld1q_s8(T25S_LUT1_I8 +  0), vld1q_s8(T25S_LUT1_I8 + 16), vld1q_s8(T25S_LUT1_I8 + 32), vld1q_s8(T25S_LUT1_I8 + 48) }};
    const int8x16x4_t lut1_hi = {{ vld1q_s8(T25S_LUT1_I8 + 64), vld1q_s8(T25S_LUT1_I8 + 80), vld1q_s8(T25S_LUT1_I8 + 96), vld1q_s8(T25S_LUT1_I8 +112) }};
    const uint8x16_t  m3f     = vdupq_n_u8(0x3F);
    const uint8x16_t  bias_u8 = vdupq_n_u8(0x80);

    float32x4_t vacc = vdupq_n_f32(0.0f);
    for (int i = 0; i < nb; ++i) {
        const float d_w = GGML_FP16_TO_FP32(x[i].d);
        float dm[16];
        for (int m = 0; m < 8; ++m) {
            dm[m]     = d_w * (float)((x[i].sc[m] & 0x0Fu) + 1u);
            dm[m + 8] = d_w * (float)((x[i].sc[m] >> 4)    + 1u);
        }
        const float32x4_t yd0 = vdupq_n_f32(y[i].d[0] * T25S_SCALE_CONST);
        const float32x4_t yd1 = vdupq_n_f32(y[i].d[1] * T25S_SCALE_CONST);
        const float32x4_t yd2 = vdupq_n_f32(y[i].d[2] * T25S_SCALE_CONST);
        const float32x4_t yd3 = vdupq_n_f32(y[i].d[3] * T25S_SCALE_CONST);

        uint64_t he64, ho64;
        memcpy(&he64, x[i].hi_even, 8);
        memcpy(&ho64, x[i].hi_odd,  8);

        for (int q = 0; q < 4; ++q) {
            const int off = 16 * q;
            const uint64x2_t z64  = vld1q_u64((const uint64_t *)(x[i].rings + off));
            const uint64x2_t zr64 = vorrq_u64(vshrq_n_u64(z64, 4), vshlq_n_u64(z64, 60));
            const uint8x16_t ie   = vorrq_u8(vandq_u8(vreinterpretq_u8_u64(z64),  m3f), t25s_neon_mask16_to_b64((uint16_t)(he64 >> off)));
            const uint8x16_t io   = vorrq_u8(vandq_u8(vreinterpretq_u8_u64(zr64), m3f), t25s_neon_mask16_to_b64((uint16_t)(ho64 >> off)));

            const int8x16_t w0e = t25s_neon_lut128(lut0_lo, lut0_hi, ie);
            const int8x16_t w1e = t25s_neon_lut128(lut1_lo, lut1_hi, ie);
            const int8x16_t w0o = t25s_neon_lut128(lut0_lo, lut0_hi, io);
            const int8x16_t w1o = t25s_neon_lut128(lut1_lo, lut1_hi, io);

            const int8x16_t ys0 = vreinterpretq_s8_u8(vsubq_u8(vld1q_u8(y[i].yu + off +   0), bias_u8));
            const int8x16_t ys1 = vreinterpretq_s8_u8(vsubq_u8(vld1q_u8(y[i].yu + off +  64), bias_u8));
            const int8x16_t ys2 = vreinterpretq_s8_u8(vsubq_u8(vld1q_u8(y[i].yu + off + 128), bias_u8));
            const int8x16_t ys3 = vreinterpretq_s8_u8(vsubq_u8(vld1q_u8(y[i].yu + off + 192), bias_u8));

            float32x4_t vf = vmulq_f32(vcvtq_f32_s32(t25s_neon_dot_s8(w0e, ys0)), yd0);
            vf = vfmaq_f32(vf, vcvtq_f32_s32(t25s_neon_dot_s8(w1e, ys1)), yd1);
            vf = vfmaq_f32(vf, vcvtq_f32_s32(t25s_neon_dot_s8(w0o, ys2)), yd2);
            vf = vfmaq_f32(vf, vcvtq_f32_s32(t25s_neon_dot_s8(w1o, ys3)), yd3);

            vacc = vfmaq_f32(vacc, vld1q_f32(dm + 4 * q), vf);
        }
    }
    *s = vaddvq_f32(vacc);
#else
    float sumf = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const float d_w = GGML_FP16_TO_FP32(x[i].d);
        float dm[16];
        for (int m = 0; m < 8; ++m) {
            dm[m]     = d_w * (float)((x[i].sc[m] & 0x0Fu) + 1u);
            dm[m + 8] = d_w * (float)((x[i].sc[m] >> 4)    + 1u);
        }
        const float yd0 = y[i].d[0] * T25S_SCALE_CONST;
        const float yd1 = y[i].d[1] * T25S_SCALE_CONST;
        const float yd2 = y[i].d[2] * T25S_SCALE_CONST;
        const float yd3 = y[i].d[3] * T25S_SCALE_CONST;

        uint64_t hi_even, hi_odd, rings[8];
        memcpy(&hi_even, x[i].hi_even, 8);
        memcpy(&hi_odd,  x[i].hi_odd,  8);
        memcpy(rings,    x[i].rings,   64);

        for (int m = 0; m < 16; ++m) {
            const int c = m >> 1;
            const uint64_t r_even = rings[c];
            const uint64_t r_odd  = (r_even >> 4) | (r_even << 60);
            int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            for (int kk = 0; kk < 4; ++kk) {
                const int j = 4 * m + kk;
                const int b = j & 7;
                const int ee = (int)((r_even >> (8 * b)) & 0x3Fu) | ((int)((hi_even >> j) & 1ULL) << 6);
                const int eo = (int)((r_odd  >> (8 * b)) & 0x3Fu) | ((int)((hi_odd  >> j) & 1ULL) << 6);

                d0 += (int32_t)T25S_LUT0_I8[ee] * ((int32_t)y[i].yu[j +   0] - 128);
                d1 += (int32_t)T25S_LUT1_I8[ee] * ((int32_t)y[i].yu[j +  64] - 128);
                d2 += (int32_t)T25S_LUT0_I8[eo] * ((int32_t)y[i].yu[j + 128] - 128);
                d3 += (int32_t)T25S_LUT1_I8[eo] * ((int32_t)y[i].yu[j + 192] - 128);
            }
            sumf += dm[m] * (yd0 * (float)d0 + yd1 * (float)d1 + yd2 * (float)d2 + yd3 * (float)d3);
        }
    }
    *s = sumf;
#endif
}
"""
        return t + vec_dot_impl

    patch_file(root, "ggml/src/ggml-cpu/quants.c", p_cpu_quants_c)

    # 8. ggml/src/ggml.c
    def p_ggml_c(t):
        if "GGML_TYPE_T25S" in t:
            return t
        t = replace_once(
            t,
            "    [GGML_TYPE_D4PS32] = {\n"
            '        .type_name                = "d4ps32",\n'
            "        .blck_size                = QK_D4PS32,\n"
            "        .type_size                = sizeof(block_d4ps32),\n"
            "        .is_quantized             = true,\n"
            "        .to_float                 = (ggml_to_float_t) dequantize_row_d4ps32,\n"
            "        .from_float_ref           = (ggml_from_float_t) quantize_row_d4ps32_ref,\n"
            "    },",
            "    [GGML_TYPE_D4PS32] = {\n"
            '        .type_name                = "d4ps32",\n'
            "        .blck_size                = QK_D4PS32,\n"
            "        .type_size                = sizeof(block_d4ps32),\n"
            "        .is_quantized             = true,\n"
            "        .to_float                 = (ggml_to_float_t) dequantize_row_d4ps32,\n"
            "        .from_float_ref           = (ggml_from_float_t) quantize_row_d4ps32_ref,\n"
            "    },\n"
            "    [GGML_TYPE_T25S] = {\n"
            '        .type_name                = "t25s",\n'
            "        .blck_size                = QK_T25S,\n"
            "        .type_size                = sizeof(block_t25s),\n"
            "        .is_quantized             = true,\n"
            "        .to_float                 = (ggml_to_float_t) dequantize_row_t25s,\n"
            "        .from_float_ref           = (ggml_from_float_t) quantize_row_t25s_ref,\n"
            "    },",
            "ggml.c type_traits",
        )
        t = replace_once(
            t,
            "        case GGML_TYPE_D4PS32:  result = quantize_d4ps32 (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;",
            "        case GGML_TYPE_D4PS32:  result = quantize_d4ps32 (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;\n"
            "        case GGML_TYPE_T25S:    result = quantize_t25s   (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;",
            "ggml.c quantize_chunk",
        )
        return t

    patch_file(root, "ggml/src/ggml.c", p_ggml_c)

    # 9. ggml/src/ggml-cpu/ggml-cpu.c
    def p_ggml_cpu_c(t):
        if "GGML_TYPE_T25S" in t:
            return t
        return replace_once(
            t,
            "    [GGML_TYPE_D4PS32] = {\n"
            "        .from_float               = quantize_row_d4ps32,\n"
            "        .vec_dot                  = ggml_vec_dot_d4ps32_dt9_act,\n"
            "        .vec_dot_type             = GGML_TYPE_DT9_ACT,\n"
            "        .nrows                    = 1,\n"
            "    },",
            "    [GGML_TYPE_D4PS32] = {\n"
            "        .from_float               = quantize_row_d4ps32,\n"
            "        .vec_dot                  = ggml_vec_dot_d4ps32_dt9_act,\n"
            "        .vec_dot_type             = GGML_TYPE_DT9_ACT,\n"
            "        .nrows                    = 1,\n"
            "    },\n"
            "    [GGML_TYPE_T25S] = {\n"
            "        .from_float               = quantize_row_t25s,\n"
            "        .vec_dot                  = ggml_vec_dot_t25s_dt9_act,\n"
            "        .vec_dot_type             = GGML_TYPE_DT9_ACT,\n"
            "        .nrows                    = 1,\n"
            "    },",
            "ggml-cpu.c traits",
        )

    patch_file(root, "ggml/src/ggml-cpu/ggml-cpu.c", p_ggml_cpu_c)

    # 10. ggml/src/ggml-cpu/ops.cpp
    def p_ops_cpp(t):
        if "GGML_TYPE_T25S" in t:
            return t
        return t.replace(
            "        case GGML_TYPE_D4PS32:\n",
            "        case GGML_TYPE_D4PS32:\n        case GGML_TYPE_T25S:\n",
        )

    patch_file(root, "ggml/src/ggml-cpu/ops.cpp", p_ops_cpp)

    # 11. ggml/src/ggml-cpu/repack.cpp
    def p_repack_cpp(t):
        if "block_t25sx8" in t:
            return t
        repack_kernels = """
template <> int repack<block_d4ps32, 1, 8>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_d4ps32_to_d4ps32_8(t, data, data_size);
}

// ============================================================================
// T25S (v9): 8-row Vertical Repack + AVX-512 VBMI+VNNI Circular Bitshift Trellis
// 720 B / 8x256 tile (= 90 B/row = 2.8125 bpw), zero-overhead hoisted bias
// ============================================================================
struct block_t25sx8 {
    ggml_half d[8];           //  16 B: fp16 super-scales for rows 0..7
    uint8_t   sc[8][8];       //  64 B: 16 x 4-bit lane scales per row
    uint8_t   hi_even[8][8];  //  64 B: uint64_t hi_even mask per row
    uint8_t   hi_odd[8][8];   //  64 B: uint64_t hi_odd  mask per row
    uint8_t   rings[8][64];   // 512 B: 8 x uint64_t rings per row
};
static_assert(sizeof(block_t25sx8) == 8 * sizeof(block_t25s), "block_t25sx8 size mismatch");

static int repack_t25s_to_t25s_8(struct ggml_tensor * t, const void * GGML_RESTRICT data, size_t data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_T25S);
    constexpr int nrows_interleaved = 8;

    block_t25sx8 * dst = (block_t25sx8 *) t->data;
    const block_t25s * src = (const block_t25s *) data;
    const int64_t nrow = ggml_nrows(t);
    const int64_t nblocks = t->ne[0] / QK_T25S;

    GGML_ASSERT(data_size == (size_t)(nrow * nblocks) * sizeof(block_t25s));
    if (t->ne[1] % nrows_interleaved != 0 || t->ne[0] % QK_T25S != 0) {
        return -1;
    }

    for (int64_t b = 0; b < nrow; b += nrows_interleaved) {
        for (int64_t x = 0; x < nblocks; ++x) {
            block_t25sx8 * tile = dst++;
            for (int r = 0; r < 8; ++r) {
                const block_t25s * w = &src[x + (b + r) * nblocks];
                tile->d[r] = w->d;
                memcpy(tile->sc[r],      w->sc,      8);
                memcpy(tile->hi_even[r], w->hi_even, 8);
                memcpy(tile->hi_odd[r],  w->hi_odd,  8);
                memcpy(tile->rings[r],   w->rings,   64);
            }
        }
    }
    return 0;
}

#if defined(__AVX512VBMI__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
static inline void t25s_decode_row_avx512(
    const block_t25sx8 * GGML_RESTRICT tile, int r,
    __m512i l0_lo, __m512i l0_hi, __m512i l1_lo, __m512i l1_hi,
    __m512i m3f, __m512i b64, __m512i one_i32, __m128i m0f_128,
    __m512i & w0e, __m512i & w1e, __m512i & w0o, __m512i & w1o,
    __m512 & vdw)
{
    const __m512i z  = _mm512_loadu_si512((const __m512i *)tile->rings[r]);
    const __m512i ze = _mm512_and_si512(z, m3f);
    const __m512i zo = _mm512_and_si512(_mm512_ror_epi64(z, 4), m3f);

    uint64_t u_he, u_ho;
    memcpy(&u_he, tile->hi_even[r], 8);
    memcpy(&u_ho, tile->hi_odd[r],  8);
    const __m512i ie = _mm512_mask_add_epi8(ze, _cvtu64_mask64(u_he), ze, b64);
    const __m512i io = _mm512_mask_add_epi8(zo, _cvtu64_mask64(u_ho), zo, b64);

    w0e = _mm512_permutex2var_epi8(l0_lo, ie, l0_hi);
    w1e = _mm512_permutex2var_epi8(l1_lo, ie, l1_hi);
    w0o = _mm512_permutex2var_epi8(l0_lo, io, l0_hi);
    w1o = _mm512_permutex2var_epi8(l1_lo, io, l1_hi);

    const __m128i raw_sc = _mm_loadl_epi64((const __m128i *)tile->sc[r]);
    const __m128i sc_lo  = _mm_and_si128(raw_sc, m0f_128);
    const __m128i sc_hi  = _mm_and_si128(_mm_srli_epi16(raw_sc, 4), m0f_128);
    const __m128i sc_16  = _mm_unpacklo_epi64(sc_lo, sc_hi);
    const __m512  vsc    = _mm512_cvtepi32_ps(_mm512_add_epi32(_mm512_cvtepu8_epi32(sc_16), one_i32));
    vdw = _mm512_mul_ps(_mm512_set1_ps(GGML_FP16_TO_FP32(tile->d[r])), vsc);
}
#elif defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
static inline __m256i t25s_repack_lut128_avx2(const __m256i idx, const __m256i lut[8]) {
    const __m256i m0f  = _mm256_set1_epi8(0x0F);
    const __m256i b16  = _mm256_set1_epi8(0x10);
    const __m256i b32  = _mm256_set1_epi8(0x20);
    const __m256i b64  = _mm256_set1_epi8(0x40);
    const __m256i low4 = _mm256_and_si256(idx, m0f);

    const __m256i m16  = _mm256_cmpeq_epi8(_mm256_and_si256(idx, b16), b16);
    const __m256i m32  = _mm256_cmpeq_epi8(_mm256_and_si256(idx, b32), b32);
    const __m256i m64  = _mm256_cmpeq_epi8(_mm256_and_si256(idx, b64), b64);

    const __m256i r01 = _mm256_blendv_epi8(_mm256_shuffle_epi8(lut[0], low4), _mm256_shuffle_epi8(lut[1], low4), m16);
    const __m256i r23 = _mm256_blendv_epi8(_mm256_shuffle_epi8(lut[2], low4), _mm256_shuffle_epi8(lut[3], low4), m16);
    const __m256i r45 = _mm256_blendv_epi8(_mm256_shuffle_epi8(lut[4], low4), _mm256_shuffle_epi8(lut[5], low4), m16);
    const __m256i r67 = _mm256_blendv_epi8(_mm256_shuffle_epi8(lut[6], low4), _mm256_shuffle_epi8(lut[7], low4), m16);

    const __m256i r03 = _mm256_blendv_epi8(r01, r23, m32);
    const __m256i r47 = _mm256_blendv_epi8(r45, r67, m32);
    return _mm256_blendv_epi8(r03, r47, m64);
}

static inline __m256i t25s_repack_expand_mask32_avx2(uint32_t m) {
    const __m256i bytes = _mm256_shuffle_epi8(
        _mm256_set1_epi32((int)m),
        _mm256_setr_epi8(
            0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,
            2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3));
    const __m256i bitmask = _mm256_set1_epi64x(0x8040201008040201ULL);
    return _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(bytes, bitmask), bitmask),
                            _mm256_set1_epi8(0x40));
}

static inline __m256i t25s_repack_dot4_avx2(const __m256i w, const __m256i ys, const __m256i ones16) {
    const __m256i aw   = _mm256_abs_epi8(w);
    const __m256i sy   = _mm256_sign_epi8(ys, w);
    const __m256i p16  = _mm256_maddubs_epi16(aw, sy);
    return _mm256_madd_epi16(p16, ones16);
}

static inline void t25s_decode_half_avx2(
    const uint8_t * GGML_RESTRICT ring32, uint32_t he32, uint32_t ho32,
    const __m256i lut0[8], const __m256i lut1[8],
    __m256i & w0e, __m256i & w1e, __m256i & w0o, __m256i & w1o)
{
    const __m256i m3f = _mm256_set1_epi8(0x3F);
    const __m256i z   = _mm256_loadu_si256((const __m256i *)ring32);
    const __m256i ze  = _mm256_and_si256(z, m3f);
    const __m256i zr  = _mm256_or_si256(_mm256_srli_epi64(z, 4), _mm256_slli_epi64(z, 60));
    const __m256i zo  = _mm256_and_si256(zr, m3f);
    const __m256i ie  = _mm256_or_si256(ze, t25s_repack_expand_mask32_avx2(he32));
    const __m256i io  = _mm256_or_si256(zo, t25s_repack_expand_mask32_avx2(ho32));
    w0e = t25s_repack_lut128_avx2(ie, lut0);
    w1e = t25s_repack_lut128_avx2(ie, lut1);
    w0o = t25s_repack_lut128_avx2(io, lut0);
    w1o = t25s_repack_lut128_avx2(io, lut1);
}
#endif

static void ggml_gemv_t25s_8x1_dt9_act(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    GGML_UNUSED(bs);
    GGML_UNUSED(nr);
    const int nb = n / QK_T25S;
    const int ntiles = nc / 8;
    const block_t25sx8  * GGML_RESTRICT T = (const block_t25sx8  *)vx;
    const block_dt9_act * GGML_RESTRICT Y = (const block_dt9_act *)vy;

#if defined(__AVX512VBMI__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
    const __m512i l0_lo   = _mm512_loadu_si512((const __m512i *)(T25S_LUT0_U8 +  0));
    const __m512i l0_hi   = _mm512_loadu_si512((const __m512i *)(T25S_LUT0_U8 + 64));
    const __m512i l1_lo   = _mm512_loadu_si512((const __m512i *)(T25S_LUT1_U8 +  0));
    const __m512i l1_hi   = _mm512_loadu_si512((const __m512i *)(T25S_LUT1_U8 + 64));
    const __m512i zero    = _mm512_setzero_si512();
    const __m512i bias    = _mm512_set1_epi8((char)0x80);
    const __m512i c128    = _mm512_set1_epi8((char)0x80);
    const __m512i m3f     = _mm512_set1_epi8(0x3F);
    const __m512i b64     = _mm512_set1_epi8(0x40);
    const __m512i one_i32 = _mm512_set1_epi32(1);
    const __m128i m0f_128 = _mm_set1_epi8(0x0F);

    for (int t = 0; t < ntiles; ++t) {
        __m512 vacc[8] = {
            _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(),
            _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()
        };
        const block_t25sx8 * row_tiles = T + t * nb;

        for (int l = 0; l < nb; ++l) {
            const block_t25sx8 * tile = &row_tiles[l];
            if (l + 1 < nb) {
                _mm_prefetch((const char *)&row_tiles[l + 1], _MM_HINT_T0);
            }
            const __m512i ys0 = _mm512_sub_epi8(_mm512_loadu_si512((const __m512i *)(Y[l].yu +   0)), bias);
            const __m512i ys1 = _mm512_sub_epi8(_mm512_loadu_si512((const __m512i *)(Y[l].yu +  64)), bias);
            const __m512i ys2 = _mm512_sub_epi8(_mm512_loadu_si512((const __m512i *)(Y[l].yu + 128)), bias);
            const __m512i ys3 = _mm512_sub_epi8(_mm512_loadu_si512((const __m512i *)(Y[l].yu + 192)), bias);

            const __m512 vyd0 = _mm512_set1_ps(Y[l].d[0] * T25S_SCALE_CONST);
            const __m512 vyd1 = _mm512_set1_ps(Y[l].d[1] * T25S_SCALE_CONST);
            const __m512 vyd2 = _mm512_set1_ps(Y[l].d[2] * T25S_SCALE_CONST);
            const __m512 vyd3 = _mm512_set1_ps(Y[l].d[3] * T25S_SCALE_CONST);

            __m512 vy_bias = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, c128, ys0)), vyd0);
            vy_bias = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, c128, ys1)), vyd1, vy_bias);
            vy_bias = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, c128, ys2)), vyd2, vy_bias);
            vy_bias = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, c128, ys3)), vyd3, vy_bias);

            for (int r = 0; r < 8; ++r) {
                __m512i w0e, w1e, w0o, w1o;
                __m512 vdw;
                t25s_decode_row_avx512(tile, r, l0_lo, l0_hi, l1_lo, l1_hi, m3f, b64, one_i32, m0f_128,
                                       w0e, w1e, w0o, w1o, vdw);

                const __m512i a0 = _mm512_dpbusd_epi32(zero, w0e, ys0);
                const __m512i a1 = _mm512_dpbusd_epi32(zero, w1e, ys1);
                const __m512i a2 = _mm512_dpbusd_epi32(zero, w0o, ys2);
                const __m512i a3 = _mm512_dpbusd_epi32(zero, w1o, ys3);

                __m512 vf = _mm512_fmsub_ps(_mm512_cvtepi32_ps(a0), vyd0, vy_bias);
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
#elif defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
    __m256i lut0[8], lut1[8];
    for (int k = 0; k < 8; ++k) {
        lut0[k] = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(T25S_LUT0_I8 + 16 * k)));
        lut1[k] = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(T25S_LUT1_I8 + 16 * k)));
    }
    const __m256i bias    = _mm256_set1_epi8((char)0x80);
    const __m256i ones16  = _mm256_set1_epi16(1);
    const __m256i one_i32 = _mm256_set1_epi32(1);
    const __m128i m0f_128 = _mm_set1_epi8(0x0F);

    for (int t = 0; t < ntiles; ++t) {
        __m256 vacc[8] = {
            _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(),
            _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()
        };
        const block_t25sx8 * row_tiles = T + t * nb;

        for (int l = 0; l < nb; ++l) {
            const block_t25sx8 * tile = &row_tiles[l];
            if (l + 1 < nb) {
                _mm_prefetch((const char *)&row_tiles[l + 1], _MM_HINT_T0);
            }
            const __m256i ys0_lo = _mm256_sub_epi8(_mm256_loadu_si256((const __m256i *)(Y[l].yu +   0)), bias);
            const __m256i ys0_hi = _mm256_sub_epi8(_mm256_loadu_si256((const __m256i *)(Y[l].yu +  32)), bias);
            const __m256i ys1_lo = _mm256_sub_epi8(_mm256_loadu_si256((const __m256i *)(Y[l].yu +  64)), bias);
            const __m256i ys1_hi = _mm256_sub_epi8(_mm256_loadu_si256((const __m256i *)(Y[l].yu +  96)), bias);
            const __m256i ys2_lo = _mm256_sub_epi8(_mm256_loadu_si256((const __m256i *)(Y[l].yu + 128)), bias);
            const __m256i ys2_hi = _mm256_sub_epi8(_mm256_loadu_si256((const __m256i *)(Y[l].yu + 160)), bias);
            const __m256i ys3_lo = _mm256_sub_epi8(_mm256_loadu_si256((const __m256i *)(Y[l].yu + 192)), bias);
            const __m256i ys3_hi = _mm256_sub_epi8(_mm256_loadu_si256((const __m256i *)(Y[l].yu + 224)), bias);

            const __m256 vyd0 = _mm256_set1_ps(Y[l].d[0] * T25S_SCALE_CONST);
            const __m256 vyd1 = _mm256_set1_ps(Y[l].d[1] * T25S_SCALE_CONST);
            const __m256 vyd2 = _mm256_set1_ps(Y[l].d[2] * T25S_SCALE_CONST);
            const __m256 vyd3 = _mm256_set1_ps(Y[l].d[3] * T25S_SCALE_CONST);

            for (int r = 0; r < 8; ++r) {
                uint64_t u_he, u_ho;
                memcpy(&u_he, tile->hi_even[r], 8);
                memcpy(&u_ho, tile->hi_odd[r],  8);

                const __m128i raw_sc = _mm_loadl_epi64((const __m128i *)tile->sc[r]);
                const __m128i sc_lo8 = _mm_and_si128(raw_sc, m0f_128);
                const __m128i sc_hi8 = _mm_and_si128(_mm_srli_epi16(raw_sc, 4), m0f_128);
                const __m256  vd     = _mm256_set1_ps(GGML_FP16_TO_FP32(tile->d[r]));
                const __m256  vdw_lo = _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_cvtepu8_epi32(sc_lo8), one_i32)));
                const __m256  vdw_hi = _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_cvtepu8_epi32(sc_hi8), one_i32)));

                __m256i w0e, w1e, w0o, w1o;
                t25s_decode_half_avx2(tile->rings[r] + 0, (uint32_t)u_he, (uint32_t)u_ho, lut0, lut1, w0e, w1e, w0o, w1o);
                __m256 vf_lo = _mm256_mul_ps(_mm256_cvtepi32_ps(t25s_repack_dot4_avx2(w0e, ys0_lo, ones16)), vyd0);
                vf_lo = _mm256_fmadd_ps(_mm256_cvtepi32_ps(t25s_repack_dot4_avx2(w1e, ys1_lo, ones16)), vyd1, vf_lo);
                vf_lo = _mm256_fmadd_ps(_mm256_cvtepi32_ps(t25s_repack_dot4_avx2(w0o, ys2_lo, ones16)), vyd2, vf_lo);
                vf_lo = _mm256_fmadd_ps(_mm256_cvtepi32_ps(t25s_repack_dot4_avx2(w1o, ys3_lo, ones16)), vyd3, vf_lo);
                vacc[r] = _mm256_fmadd_ps(vdw_lo, vf_lo, vacc[r]);

                t25s_decode_half_avx2(tile->rings[r] + 32, (uint32_t)(u_he >> 32), (uint32_t)(u_ho >> 32), lut0, lut1, w0e, w1e, w0o, w1o);
                __m256 vf_hi = _mm256_mul_ps(_mm256_cvtepi32_ps(t25s_repack_dot4_avx2(w0e, ys0_hi, ones16)), vyd0);
                vf_hi = _mm256_fmadd_ps(_mm256_cvtepi32_ps(t25s_repack_dot4_avx2(w1e, ys1_hi, ones16)), vyd1, vf_hi);
                vf_hi = _mm256_fmadd_ps(_mm256_cvtepi32_ps(t25s_repack_dot4_avx2(w0o, ys2_hi, ones16)), vyd2, vf_hi);
                vf_hi = _mm256_fmadd_ps(_mm256_cvtepi32_ps(t25s_repack_dot4_avx2(w1o, ys3_hi, ones16)), vyd3, vf_hi);
                vacc[r] = _mm256_fmadd_ps(vdw_hi, vf_hi, vacc[r]);
            }
        }
        for (int r = 0; r < 8; ++r) {
            const __m128 hi = _mm256_extractf128_ps(vacc[r], 1);
            const __m128 lo = _mm256_castps256_ps128(vacc[r]);
            __m128 sum = _mm_add_ps(lo, hi);
            sum = _mm_hadd_ps(sum, sum);
            sum = _mm_hadd_ps(sum, sum);
            s[t * 8 + r] = _mm_cvtss_f32(sum);
        }
    }
#else
    for (int t = 0; t < ntiles; ++t) {
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        const block_t25sx8 * row_tiles = T + t * nb;
        for (int l = 0; l < nb; ++l) {
            const block_t25sx8 * tile = &row_tiles[l];
            const float yd0 = Y[l].d[0] * T25S_SCALE_CONST;
            const float yd1 = Y[l].d[1] * T25S_SCALE_CONST;
            const float yd2 = Y[l].d[2] * T25S_SCALE_CONST;
            const float yd3 = Y[l].d[3] * T25S_SCALE_CONST;
            for (int r = 0; r < 8; ++r) {
                const float d_w = GGML_FP16_TO_FP32(tile->d[r]);
                float dm[16];
                for (int m = 0; m < 8; ++m) {
                    dm[m]     = d_w * (float)((tile->sc[r][m] & 0x0Fu) + 1u);
                    dm[m + 8] = d_w * (float)((tile->sc[r][m] >> 4)    + 1u);
                }
                uint64_t hi_even, hi_odd, rings[8];
                memcpy(&hi_even, tile->hi_even[r], 8);
                memcpy(&hi_odd,  tile->hi_odd[r],  8);
                memcpy(rings,    tile->rings[r],   64);

                for (int m = 0; m < 16; ++m) {
                    const int c = m >> 1;
                    const uint64_t r_even = rings[c];
                    const uint64_t r_odd  = (r_even >> 4) | (r_even << 60);
                    int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                    for (int kk = 0; kk < 4; ++kk) {
                        const int j = 4 * m + kk;
                        const int b = j & 7;
                        const int ee = (int)((r_even >> (8 * b)) & 0x3Fu) | ((int)((hi_even >> j) & 1ULL) << 6);
                        const int eo = (int)((r_odd  >> (8 * b)) & 0x3Fu) | ((int)((hi_odd  >> j) & 1ULL) << 6);

                        d0 += (int32_t)T25S_LUT0_I8[ee] * ((int32_t)Y[l].yu[j +   0] - 128);
                        d1 += (int32_t)T25S_LUT1_I8[ee] * ((int32_t)Y[l].yu[j +  64] - 128);
                        d2 += (int32_t)T25S_LUT0_I8[eo] * ((int32_t)Y[l].yu[j + 128] - 128);
                        d3 += (int32_t)T25S_LUT1_I8[eo] * ((int32_t)Y[l].yu[j + 192] - 128);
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
struct alignas(64) t25s_act_packed {
    int8_t ys[256];
    float  d[4];
    float  bias[16];
};

// 2-row x K_BLK-col register-blocked AVX-512 GEMM panel:
// Halves L1 activation reads & doubles FMA/VNNI ILP across pairs of rows (r, r+1).
template <int K_BLK>
static inline void t25s_gemm_panel_2r_avx512(
    int nb, int ntiles, float * GGML_RESTRICT s_base, size_t bs,
    const block_t25sx8 * GGML_RESTRICT T,
    const t25s_act_packed * GGML_RESTRICT act_buf,
    __m512i l0_lo, __m512i l0_hi, __m512i l1_lo, __m512i l1_hi,
    __m512i zero, __m512i m3f, __m512i b64, __m512i one_i32, __m128i m0f_128)
{
    for (int t = 0; t < ntiles; ++t) {
        const block_t25sx8 * row_tiles = T + t * nb;
        for (int r = 0; r < 8; r += 2) {
            __m512 vacc0[K_BLK], vacc1[K_BLK];
            for (int k = 0; k < K_BLK; ++k) {
                vacc0[k] = _mm512_setzero_ps();
                vacc1[k] = _mm512_setzero_ps();
            }
            for (int l = 0; l < nb; ++l) {
                const block_t25sx8 * tile = &row_tiles[l];
                if (l + 1 < nb) {
                    _mm_prefetch((const char *)&row_tiles[l + 1], _MM_HINT_T0);
                }
                __m512i w0e_0, w1e_0, w0o_0, w1o_0;
                __m512i w0e_1, w1e_1, w0o_1, w1o_1;
                __m512  vdw_0, vdw_1;
                t25s_decode_row_avx512(tile, r + 0, l0_lo, l0_hi, l1_lo, l1_hi, m3f, b64, one_i32, m0f_128,
                                       w0e_0, w1e_0, w0o_0, w1o_0, vdw_0);
                t25s_decode_row_avx512(tile, r + 1, l0_lo, l0_hi, l1_lo, l1_hi, m3f, b64, one_i32, m0f_128,
                                       w0e_1, w1e_1, w0o_1, w1o_1, vdw_1);

                const t25s_act_packed * ak = act_buf + l * K_BLK;
                for (int k = 0; k < K_BLK; ++k) {
                    const __m512i ys0 = _mm512_load_si512((const __m512i *)(ak[k].ys +   0));
                    const __m512i ys1 = _mm512_load_si512((const __m512i *)(ak[k].ys +  64));
                    const __m512i ys2 = _mm512_load_si512((const __m512i *)(ak[k].ys + 128));
                    const __m512i ys3 = _mm512_load_si512((const __m512i *)(ak[k].ys + 192));

                    const __m512 d0 = _mm512_set1_ps(ak[k].d[0]);
                    const __m512 d1 = _mm512_set1_ps(ak[k].d[1]);
                    const __m512 d2 = _mm512_set1_ps(ak[k].d[2]);
                    const __m512 d3 = _mm512_set1_ps(ak[k].d[3]);
                    const __m512 vb = _mm512_loadu_ps(ak[k].bias);

                    const __m512i a0_0 = _mm512_dpbusd_epi32(zero, w0e_0, ys0);
                    const __m512i a0_1 = _mm512_dpbusd_epi32(zero, w0e_1, ys0);
                    const __m512i a1_0 = _mm512_dpbusd_epi32(zero, w1e_0, ys1);
                    const __m512i a1_1 = _mm512_dpbusd_epi32(zero, w1e_1, ys1);
                    const __m512i a2_0 = _mm512_dpbusd_epi32(zero, w0o_0, ys2);
                    const __m512i a2_1 = _mm512_dpbusd_epi32(zero, w0o_1, ys2);
                    const __m512i a3_0 = _mm512_dpbusd_epi32(zero, w1o_0, ys3);
                    const __m512i a3_1 = _mm512_dpbusd_epi32(zero, w1o_1, ys3);

                    __m512 vf0 = _mm512_fmsub_ps(_mm512_cvtepi32_ps(a0_0), d0, vb);
                    __m512 vf1 = _mm512_fmsub_ps(_mm512_cvtepi32_ps(a0_1), d0, vb);
                    vf0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a1_0), d1, vf0);
                    vf1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a1_1), d1, vf1);
                    vf0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a2_0), d2, vf0);
                    vf1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a2_1), d2, vf1);
                    vf0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a3_0), d3, vf0);
                    vf1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a3_1), d3, vf1);

                    vacc0[k] = _mm512_fmadd_ps(vdw_0, vf0, vacc0[k]);
                    vacc1[k] = _mm512_fmadd_ps(vdw_1, vf1, vacc1[k]);
                }
            }
            for (int k = 0; k < K_BLK; ++k) {
                s_base[k * bs + t * 8 + r + 0] = _mm512_reduce_add_ps(vacc0[k]);
                s_base[k * bs + t * 8 + r + 1] = _mm512_reduce_add_ps(vacc1[k]);
            }
        }
    }
}

#elif defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
struct alignas(32) t25s_act_packed_avx2 {
    int8_t ys[256];
    float  d[4];
};

template <int K_BLK>
static inline void t25s_gemm_panel_avx2(
    int nb, int ntiles, float * GGML_RESTRICT s_base, size_t bs,
    const block_t25sx8 * GGML_RESTRICT T,
    const t25s_act_packed_avx2 * GGML_RESTRICT act_buf,
    const __m256i lut0[8], const __m256i lut1[8])
{
    const __m256i ones16  = _mm256_set1_epi16(1);
    const __m256i one_i32 = _mm256_set1_epi32(1);
    const __m128i m0f_128 = _mm_set1_epi8(0x0F);

    for (int t = 0; t < ntiles; ++t) {
        const block_t25sx8 * row_tiles = T + t * nb;
        for (int r = 0; r < 8; ++r) {
            __m256 vacc[K_BLK];
            for (int k = 0; k < K_BLK; ++k) {
                vacc[k] = _mm256_setzero_ps();
            }
            for (int l = 0; l < nb; ++l) {
                const block_t25sx8 * tile = &row_tiles[l];
                if (l + 1 < nb) {
                    _mm_prefetch((const char *)&row_tiles[l + 1], _MM_HINT_T0);
                }
                uint64_t u_he, u_ho;
                memcpy(&u_he, tile->hi_even[r], 8);
                memcpy(&u_ho, tile->hi_odd[r],  8);

                const __m128i raw_sc = _mm_loadl_epi64((const __m128i *)tile->sc[r]);
                const __m128i sc_lo8 = _mm_and_si128(raw_sc, m0f_128);
                const __m128i sc_hi8 = _mm_and_si128(_mm_srli_epi16(raw_sc, 4), m0f_128);
                const __m256  vd     = _mm256_set1_ps(GGML_FP16_TO_FP32(tile->d[r]));
                const __m256  vdw_lo = _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_cvtepu8_epi32(sc_lo8), one_i32)));
                const __m256  vdw_hi = _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_cvtepu8_epi32(sc_hi8), one_i32)));

                const t25s_act_packed_avx2 * ak = act_buf + l * K_BLK;

                // Lower half (sub-blocks 0..7): decode once, reuse across K_BLK activations
                {
                    __m256i w0e, w1e, w0o, w1o;
                    t25s_decode_half_avx2(tile->rings[r] + 0, (uint32_t)u_he, (uint32_t)u_ho, lut0, lut1, w0e, w1e, w0o, w1o);
                    const __m256i aw0e = _mm256_abs_epi8(w0e);
                    const __m256i aw1e = _mm256_abs_epi8(w1e);
                    const __m256i aw0o = _mm256_abs_epi8(w0o);
                    const __m256i aw1o = _mm256_abs_epi8(w1o);
                    for (int k = 0; k < K_BLK; ++k) {
                        const __m256i ys0 = _mm256_load_si256((const __m256i *)(ak[k].ys +   0));
                        const __m256i ys1 = _mm256_load_si256((const __m256i *)(ak[k].ys +  64));
                        const __m256i ys2 = _mm256_load_si256((const __m256i *)(ak[k].ys + 128));
                        const __m256i ys3 = _mm256_load_si256((const __m256i *)(ak[k].ys + 192));

                        const __m256i d0 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw0e, _mm256_sign_epi8(ys0, w0e)), ones16);
                        const __m256i d1 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw1e, _mm256_sign_epi8(ys1, w1e)), ones16);
                        const __m256i d2 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw0o, _mm256_sign_epi8(ys2, w0o)), ones16);
                        const __m256i d3 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw1o, _mm256_sign_epi8(ys3, w1o)), ones16);

                        __m256 vf = _mm256_mul_ps(_mm256_cvtepi32_ps(d0), _mm256_set1_ps(ak[k].d[0]));
                        vf = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d1), _mm256_set1_ps(ak[k].d[1]), vf);
                        vf = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d2), _mm256_set1_ps(ak[k].d[2]), vf);
                        vf = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d3), _mm256_set1_ps(ak[k].d[3]), vf);
                        vacc[k] = _mm256_fmadd_ps(vdw_lo, vf, vacc[k]);
                    }
                }
                // Upper half (sub-blocks 8..15)
                {
                    __m256i w0e, w1e, w0o, w1o;
                    t25s_decode_half_avx2(tile->rings[r] + 32, (uint32_t)(u_he >> 32), (uint32_t)(u_ho >> 32), lut0, lut1, w0e, w1e, w0o, w1o);
                    const __m256i aw0e = _mm256_abs_epi8(w0e);
                    const __m256i aw1e = _mm256_abs_epi8(w1e);
                    const __m256i aw0o = _mm256_abs_epi8(w0o);
                    const __m256i aw1o = _mm256_abs_epi8(w1o);
                    for (int k = 0; k < K_BLK; ++k) {
                        const __m256i ys0 = _mm256_load_si256((const __m256i *)(ak[k].ys +  32));
                        const __m256i ys1 = _mm256_load_si256((const __m256i *)(ak[k].ys +  96));
                        const __m256i ys2 = _mm256_load_si256((const __m256i *)(ak[k].ys + 160));
                        const __m256i ys3 = _mm256_load_si256((const __m256i *)(ak[k].ys + 224));

                        const __m256i d0 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw0e, _mm256_sign_epi8(ys0, w0e)), ones16);
                        const __m256i d1 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw1e, _mm256_sign_epi8(ys1, w1e)), ones16);
                        const __m256i d2 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw0o, _mm256_sign_epi8(ys2, w0o)), ones16);
                        const __m256i d3 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw1o, _mm256_sign_epi8(ys3, w1o)), ones16);

                        __m256 vf = _mm256_mul_ps(_mm256_cvtepi32_ps(d0), _mm256_set1_ps(ak[k].d[0]));
                        vf = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d1), _mm256_set1_ps(ak[k].d[1]), vf);
                        vf = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d2), _mm256_set1_ps(ak[k].d[2]), vf);
                        vf = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d3), _mm256_set1_ps(ak[k].d[3]), vf);
                        vacc[k] = _mm256_fmadd_ps(vdw_hi, vf, vacc[k]);
                    }
                }
            }
            for (int k = 0; k < K_BLK; ++k) {
                const __m128 hi = _mm256_extractf128_ps(vacc[k], 1);
                const __m128 lo = _mm256_castps256_ps128(vacc[k]);
                __m128 sum = _mm_add_ps(lo, hi);
                sum = _mm_hadd_ps(sum, sum);
                sum = _mm_hadd_ps(sum, sum);
                s_base[k * bs + t * 8 + r] = _mm_cvtss_f32(sum);
            }
        }
    }
}
#endif

static void ggml_gemm_t25s_8x1_dt9_act(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int nb = n / QK_T25S;
    const block_dt9_act * GGML_RESTRICT Y = (const block_dt9_act *)vy;
    const block_t25sx8  * GGML_RESTRICT T = (const block_t25sx8  *)vx;

#if defined(__AVX512VBMI__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
    const int ntiles = nc / 8;
    const __m512i l0_lo   = _mm512_loadu_si512((const __m512i *)(T25S_LUT0_U8 +  0));
    const __m512i l0_hi   = _mm512_loadu_si512((const __m512i *)(T25S_LUT0_U8 + 64));
    const __m512i l1_lo   = _mm512_loadu_si512((const __m512i *)(T25S_LUT1_U8 +  0));
    const __m512i l1_hi   = _mm512_loadu_si512((const __m512i *)(T25S_LUT1_U8 + 64));
    const __m512i zero    = _mm512_setzero_si512();
    const __m512i bias    = _mm512_set1_epi8((char)0x80);
    const __m512i c128    = _mm512_set1_epi8((char)0x80);
    const __m512i m3f     = _mm512_set1_epi8(0x3F);
    const __m512i b64     = _mm512_set1_epi8(0x40);
    const __m512i one_i32 = _mm512_set1_epi32(1);
    const __m128i m0f_128 = _mm_set1_epi8(0x0F);

    static thread_local std::vector<t25s_act_packed> act_buf;
    const size_t need = (size_t)nb * 8;
    if (act_buf.size() < need) {
        act_buf.resize(need);
    }

    auto pack_panel = [&](int j_start, int k_cnt) {
        for (int l = 0; l < nb; ++l) {
            for (int k = 0; k < k_cnt; ++k) {
                const block_dt9_act & src = Y[(j_start + k) * nb + l];
                t25s_act_packed & dst = act_buf[l * k_cnt + k];
                const float d0 = src.d[0] * T25S_SCALE_CONST;
                const float d1 = src.d[1] * T25S_SCALE_CONST;
                const float d2 = src.d[2] * T25S_SCALE_CONST;
                const float d3 = src.d[3] * T25S_SCALE_CONST;
                dst.d[0] = d0; dst.d[1] = d1; dst.d[2] = d2; dst.d[3] = d3;

                const __m512i ys0 = _mm512_sub_epi8(_mm512_loadu_si512((const __m512i *)(src.yu +   0)), bias);
                const __m512i ys1 = _mm512_sub_epi8(_mm512_loadu_si512((const __m512i *)(src.yu +  64)), bias);
                const __m512i ys2 = _mm512_sub_epi8(_mm512_loadu_si512((const __m512i *)(src.yu + 128)), bias);
                const __m512i ys3 = _mm512_sub_epi8(_mm512_loadu_si512((const __m512i *)(src.yu + 192)), bias);
                _mm512_store_si512((__m512i *)(dst.ys +   0), ys0);
                _mm512_store_si512((__m512i *)(dst.ys +  64), ys1);
                _mm512_store_si512((__m512i *)(dst.ys + 128), ys2);
                _mm512_store_si512((__m512i *)(dst.ys + 192), ys3);

                __m512 vb = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, c128, ys0)), _mm512_set1_ps(d0));
                vb = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, c128, ys1)), _mm512_set1_ps(d1), vb);
                vb = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, c128, ys2)), _mm512_set1_ps(d2), vb);
                vb = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, c128, ys3)), _mm512_set1_ps(d3), vb);
                _mm512_storeu_ps(dst.bias, vb);
            }
        }
    };

    int j = 0;
    for (; j + 8 <= nr; j += 8) {
        pack_panel(j, 8);
        t25s_gemm_panel_2r_avx512<8>(nb, ntiles, s + j * bs, bs, T, act_buf.data(),
                                     l0_lo, l0_hi, l1_lo, l1_hi, zero, m3f, b64, one_i32, m0f_128);
    }
    const int rem = nr - j;
    if (rem >= 2) {
        pack_panel(j, rem);
        switch (rem) {
            case 7: t25s_gemm_panel_2r_avx512<7>(nb, ntiles, s + j * bs, bs, T, act_buf.data(), l0_lo, l0_hi, l1_lo, l1_hi, zero, m3f, b64, one_i32, m0f_128); break;
            case 6: t25s_gemm_panel_2r_avx512<6>(nb, ntiles, s + j * bs, bs, T, act_buf.data(), l0_lo, l0_hi, l1_lo, l1_hi, zero, m3f, b64, one_i32, m0f_128); break;
            case 5: t25s_gemm_panel_2r_avx512<5>(nb, ntiles, s + j * bs, bs, T, act_buf.data(), l0_lo, l0_hi, l1_lo, l1_hi, zero, m3f, b64, one_i32, m0f_128); break;
            case 4: t25s_gemm_panel_2r_avx512<4>(nb, ntiles, s + j * bs, bs, T, act_buf.data(), l0_lo, l0_hi, l1_lo, l1_hi, zero, m3f, b64, one_i32, m0f_128); break;
            case 3: t25s_gemm_panel_2r_avx512<3>(nb, ntiles, s + j * bs, bs, T, act_buf.data(), l0_lo, l0_hi, l1_lo, l1_hi, zero, m3f, b64, one_i32, m0f_128); break;
            case 2: t25s_gemm_panel_2r_avx512<2>(nb, ntiles, s + j * bs, bs, T, act_buf.data(), l0_lo, l0_hi, l1_lo, l1_hi, zero, m3f, b64, one_i32, m0f_128); break;
        }
    } else if (rem == 1) {
        ggml_gemv_t25s_8x1_dt9_act(n, s + j * bs, bs, vx, Y + j * nb, 1, nc);
    }
#elif defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
    const int ntiles = nc / 8;
    __m256i lut0[8], lut1[8];
    for (int k = 0; k < 8; ++k) {
        lut0[k] = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(T25S_LUT0_I8 + 16 * k)));
        lut1[k] = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(T25S_LUT1_I8 + 16 * k)));
    }
    const __m256i bias = _mm256_set1_epi8((char)0x80);

    static thread_local std::vector<t25s_act_packed_avx2> act_buf;
    const size_t need = (size_t)nb * 8;
    if (act_buf.size() < need) {
        act_buf.resize(need);
    }

    auto pack_panel = [&](int j_start, int k_cnt) {
        for (int l = 0; l < nb; ++l) {
            for (int k = 0; k < k_cnt; ++k) {
                const block_dt9_act & src = Y[(j_start + k) * nb + l];
                t25s_act_packed_avx2 & dst = act_buf[l * k_cnt + k];
                dst.d[0] = src.d[0] * T25S_SCALE_CONST;
                dst.d[1] = src.d[1] * T25S_SCALE_CONST;
                dst.d[2] = src.d[2] * T25S_SCALE_CONST;
                dst.d[3] = src.d[3] * T25S_SCALE_CONST;
                for (int off = 0; off < 256; off += 32) {
                    const __m256i ys = _mm256_sub_epi8(_mm256_loadu_si256((const __m256i *)(src.yu + off)), bias);
                    _mm256_store_si256((__m256i *)(dst.ys + off), ys);
                }
            }
        }
    };

    int j = 0;
    for (; j + 8 <= nr; j += 8) {
        pack_panel(j, 8);
        t25s_gemm_panel_avx2<8>(nb, ntiles, s + j * bs, bs, T, act_buf.data(), lut0, lut1);
    }
    const int rem = nr - j;
    if (rem >= 2) {
        pack_panel(j, rem);
        switch (rem) {
            case 7: t25s_gemm_panel_avx2<7>(nb, ntiles, s + j * bs, bs, T, act_buf.data(), lut0, lut1); break;
            case 6: t25s_gemm_panel_avx2<6>(nb, ntiles, s + j * bs, bs, T, act_buf.data(), lut0, lut1); break;
            case 5: t25s_gemm_panel_avx2<5>(nb, ntiles, s + j * bs, bs, T, act_buf.data(), lut0, lut1); break;
            case 4: t25s_gemm_panel_avx2<4>(nb, ntiles, s + j * bs, bs, T, act_buf.data(), lut0, lut1); break;
            case 3: t25s_gemm_panel_avx2<3>(nb, ntiles, s + j * bs, bs, T, act_buf.data(), lut0, lut1); break;
            case 2: t25s_gemm_panel_avx2<2>(nb, ntiles, s + j * bs, bs, T, act_buf.data(), lut0, lut1); break;
        }
    } else if (rem == 1) {
        ggml_gemv_t25s_8x1_dt9_act(n, s + j * bs, bs, vx, Y + j * nb, 1, nc);
    }
#else
    for (int j = 0; j < nr; ++j) {
        ggml_gemv_t25s_8x1_dt9_act(n, s + j * bs, bs, vx, Y + j * nb, 1, nc);
    }
#endif
}

template <> int repack<block_t25s, 1, 8>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_t25s_to_t25s_8(t, data, data_size);
}
"""
        t = replace_once(
            t,
            "template <> int repack<block_d4ps32, 1, 8>(struct ggml_tensor * t, const void * data, size_t data_size) {\n"
            "    return repack_d4ps32_to_d4ps32_8(t, data, data_size);\n"
            "}",
            repack_kernels,
            "repack.cpp block_t25sx8 kernels",
        )
        t = replace_once(
            t,
            "template <> void gemv<block_d4ps32, 1, 8, GGML_TYPE_DT9_ACT>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {\n"
            "    ggml_gemv_d4ps32_8x1_dt9_act(n, s, bs, vx, vy, nr, nc);\n"
            "}",
            "template <> void gemv<block_d4ps32, 1, 8, GGML_TYPE_DT9_ACT>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {\n"
            "    ggml_gemv_d4ps32_8x1_dt9_act(n, s, bs, vx, vy, nr, nc);\n"
            "}\n"
            "template <> void gemv<block_t25s, 1, 8, GGML_TYPE_DT9_ACT>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {\n"
            "    ggml_gemv_t25s_8x1_dt9_act(n, s, bs, vx, vy, nr, nc);\n"
            "}",
            "repack.cpp gemv specialization",
        )
        t = replace_once(
            t,
            "template <> void gemm<block_d4ps32, 1, 8, GGML_TYPE_DT9_ACT>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {\n"
            "    ggml_gemm_d4ps32_8x1_dt9_act(n, s, bs, vx, vy, nr, nc);\n"
            "}",
            "template <> void gemm<block_d4ps32, 1, 8, GGML_TYPE_DT9_ACT>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {\n"
            "    ggml_gemm_d4ps32_8x1_dt9_act(n, s, bs, vx, vy, nr, nc);\n"
            "}\n"
            "template <> void gemm<block_t25s, 1, 8, GGML_TYPE_DT9_ACT>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {\n"
            "    ggml_gemm_t25s_8x1_dt9_act(n, s, bs, vx, vy, nr, nc);\n"
            "}",
            "repack.cpp gemm specialization",
        )
        t = replace_once(
            t,
            "    static const ggml::cpu::repack::tensor_traits<block_d4ps32, 1, 8, GGML_TYPE_DT9_ACT> d4ps32_8x1_dt9_act;",
            "    static const ggml::cpu::repack::tensor_traits<block_d4ps32, 1, 8, GGML_TYPE_DT9_ACT> d4ps32_8x1_dt9_act;\n"
            "    // instance for T25S (8-row 2D Circular Bitshift Trellis + 16x4b scales)\n"
            "    static const ggml::cpu::repack::tensor_traits<block_t25s, 1, 8, GGML_TYPE_DT9_ACT> t25s_8x1_dt9_act;",
            "repack.cpp tensor_traits instance",
        )
        t = replace_once(
            t,
            "    } else if (cur->type == GGML_TYPE_D4PS32) {\n"
            "        if (ggml_cpu_has_avx2()) {\n"
            "            if (cur->ne[1] % 8 == 0) {\n"
            "                return &d4ps32_8x1_dt9_act;\n"
            "            }\n"
            "        }",
            "    } else if (cur->type == GGML_TYPE_D4PS32) {\n"
            "        if (ggml_cpu_has_avx2()) {\n"
            "            if (cur->ne[1] % 8 == 0) {\n"
            "                return &d4ps32_8x1_dt9_act;\n"
            "            }\n"
            "        }\n"
            "    } else if (cur->type == GGML_TYPE_T25S) {\n"
            "        if (ggml_cpu_has_avx2()) {\n"
            "            if (cur->ne[1] % 8 == 0) {\n"
            "                return &t25s_8x1_dt9_act;\n"
            "            }\n"
            "        }",
            "repack.cpp dispatch",
        )
        return t

    patch_file(root, "ggml/src/ggml-cpu/repack.cpp", p_repack_cpp)

    # 12. include/llama.h
    def p_llama_h(t):
        if "LLAMA_FTYPE_MOSTLY_T25S" in t:
            return t
        return replace_once(
            t,
            "        LLAMA_FTYPE_MOSTLY_D4PS32        = 152, // FWHT-256 + 4D D4+1/4 Lattice 32-entry VQ + 16x 4-bit sub-scales (2.5625 bpw)",
            "        LLAMA_FTYPE_MOSTLY_D4PS32        = 152, // FWHT-256 + 4D D4+1/4 Lattice 32-entry VQ + 16x 4-bit sub-scales (2.5625 bpw)\n"
            "        LLAMA_FTYPE_MOSTLY_T25S          = 153, // FWHT-256 + 2D Circular Bitshift Trellis + 16x 4-bit sub-scales (2.8125 bpw)",
            "include/llama.h ftype",
        )

    patch_file(root, "include/llama.h", p_llama_h)

    # 13. src/llama-model-loader.cpp
    def p_model_loader(t):
        if "LLAMA_FTYPE_MOSTLY_T25S" in t:
            return t
        t = replace_once(
            t,
            '        case LLAMA_FTYPE_MOSTLY_D4PS32:    name = LLAMA_FTYPE_PREFIX "D4PS32 - 2.5625 bpw FWHT-256 4D D4+1/4 Lattice 32e VQ + 16x 4b scales"; break;',
            '        case LLAMA_FTYPE_MOSTLY_D4PS32:    name = LLAMA_FTYPE_PREFIX "D4PS32 - 2.5625 bpw FWHT-256 4D D4+1/4 Lattice 32e VQ + 16x 4b scales"; break;\n'
            '        case LLAMA_FTYPE_MOSTLY_T25S:      name = LLAMA_FTYPE_PREFIX "T25S - 2.8125 bpw FWHT-256 2D Circular Bitshift Trellis + 16x 4b scales"; break;',
            "llama-model-loader.cpp name",
        )
        t = replace_once(
            t,
            "            case GGML_TYPE_D4PS32:  ftype = LLAMA_FTYPE_MOSTLY_D4PS32;  break;",
            "            case GGML_TYPE_D4PS32:  ftype = LLAMA_FTYPE_MOSTLY_D4PS32;  break;\n"
            "            case GGML_TYPE_T25S:    ftype = LLAMA_FTYPE_MOSTLY_T25S;    break;",
            "llama-model-loader.cpp switch",
        )
        return t

    patch_file(root, "src/llama-model-loader.cpp", p_model_loader)

    # 14. src/llama-quant.cpp
    def p_llama_quant(t):
        if "LLAMA_FTYPE_MOSTLY_T25S" in t:
            return t
        t = replace_once(
            t,
            "        case GGML_TYPE_D4PS32: return GGML_TYPE_Q4_0;",
            "        case GGML_TYPE_D4PS32: return GGML_TYPE_Q4_0;\n"
            "        case GGML_TYPE_T25S:   return GGML_TYPE_Q4_0;",
            "llama-quant.cpp fallback",
        )
        t = t.replace(
            "ftype == LLAMA_FTYPE_MOSTLY_D4PS32)",
            "ftype == LLAMA_FTYPE_MOSTLY_D4PS32 || ftype == LLAMA_FTYPE_MOSTLY_T25S)",
        )
        t = replace_once(
            t,
            "        case LLAMA_FTYPE_MOSTLY_D4PS32:  return GGML_TYPE_D4PS32;",
            "        case LLAMA_FTYPE_MOSTLY_D4PS32:  return GGML_TYPE_D4PS32;\n"
            "        case LLAMA_FTYPE_MOSTLY_T25S:    return GGML_TYPE_T25S;",
            "llama-quant.cpp ftype_to_type",
        )
        return t

    patch_file(root, "src/llama-quant.cpp", p_llama_quant)

    # 15. tools/quantize/quantize.cpp
    def p_quantize_cpp(t):
        if "LLAMA_FTYPE_MOSTLY_T25S" in t:
            return t
        return replace_once(
            t,
            '    { "D4PS32",   LLAMA_FTYPE_MOSTLY_D4PS32,   " 2.5625 bpw FWHT-256 4D D4+1/4 Lattice 32e VQ + 16x 4-bit sub-scales", },',
            '    { "D4PS32",   LLAMA_FTYPE_MOSTLY_D4PS32,   " 2.5625 bpw FWHT-256 4D D4+1/4 Lattice 32e VQ + 16x 4-bit sub-scales", },\n'
            '    { "T25S",     LLAMA_FTYPE_MOSTLY_T25S,     " 2.8125 bpw FWHT-256 2D Circular Bitshift Trellis + 16x 4-bit sub-scales", },',
            "tools/quantize/quantize.cpp",
        )

    patch_file(root, "tools/quantize/quantize.cpp", p_quantize_cpp)

    # 16. tests/test-quantize-fns.cpp
    def p_test_quantize(t):
        if "GGML_TYPE_T25S" in t:
            return t
        import re
        t_new, n1 = re.subn(
            r"(type == GGML_TYPE_(?:D4PS32|E8PS|DT18S|DT4S))(\s*\?\s*MAX_QUANTIZATION_TOTAL_ERROR_TERNARY)",
            r"\1 || type == GGML_TYPE_T25S\2",
            t,
            count=1,
        )
        if n1 == 0:
            t_new, n1 = re.subn(
                r"(\s*\?\s*MAX_QUANTIZATION_TOTAL_ERROR_TERNARY)",
                r" || type == GGML_TYPE_T25S\1",
                t,
                count=1,
            )
        if n1 == 0:
            print("  [WARN] Could not patch quant-error threshold in tests/test-quantize-fns.cpp (non-fatal)")
        else:
            t = t_new

        if ": type == GGML_TYPE_DT4 || type == GGML_TYPE_DT4S" in t:
            t = replace_once(
                t,
                ": type == GGML_TYPE_DT4 || type == GGML_TYPE_DT4S",
                ": type == GGML_TYPE_DT4 || type == GGML_TYPE_DT4S || type == GGML_TYPE_T25S",
                "test-quantize-fns.cpp dot error",
            )
        else:
            t_new, n2 = re.subn(
                r"(type == GGML_TYPE_(?:D4PS32|DT4S))(\s*\?\s*MAX_DOT_PRODUCT_ERROR_)",
                r"\1 || type == GGML_TYPE_T25S\2",
                t,
                count=1,
            )
            if n2 > 0:
                t = t_new
        return t

    patch_file(root, "tests/test-quantize-fns.cpp", p_test_quantize)

    # 17. gguf-py/gguf/constants.py (optional if present)
    gguf_const = os.path.join(root, "gguf-py/gguf/constants.py")
    if os.path.exists(gguf_const):
        def p_gguf_py(t):
            if "T25S" in t:
                return t
            import re
            if "D4PS32" in t:
                t = replace_once(t, "    D4PS32      = 152", "    D4PS32      = 152\n    T25S        = 153", "gguf constants quant type")
                t = re.sub(
                    r"(    MOSTLY_D4PS32\s*=\s*152[^\n]*)",
                    r"\1\n    MOSTLY_T25S          = 153  # FWHT-256 + 2D Circular Bitshift Trellis + 16x 4-bit sub-scales (2.8125 bpw)",
                    t,
                    count=1,
                )
                t = replace_once(
                    t,
                    "    GGMLQuantizationType.D4PS32: (256, 82),",
                    "    GGMLQuantizationType.D4PS32: (256, 82),\n    GGMLQuantizationType.T25S:   (256, 90),",
                    "gguf constants quant shape",
                )
            elif "DT18S" in t:
                t = replace_once(
                    t,
                    "    DT18S       = 150",
                    "    DT18S       = 150\n    E8PS        = 151\n    D4PS32      = 152\n    T25S        = 153",
                    "gguf constants quant type",
                )
                t = replace_once(
                    t,
                    "    MOSTLY_DT18S         = 150  # FWHT-256 + 4D Antipodal 32-entry VQ + 16x 4-bit lane scales (1.8125 bpw)",
                    "    MOSTLY_DT18S         = 150  # FWHT-256 + 4D Antipodal 32-entry VQ + 16x 4-bit lane scales (1.8125 bpw)\n"
                    "    MOSTLY_E8PS          = 151  # FWHT-256 + 8D E8+1/4 Lattice VQ + 16x 4-bit sub-scales (2.3125 bpw)\n"
                    "    MOSTLY_D4PS32        = 152  # FWHT-256 + 4D D4+1/4 Lattice 32-entry VQ + 16x 4-bit sub-scales (2.5625 bpw)\n"
                    "    MOSTLY_T25S          = 153  # FWHT-256 + 2D Circular Bitshift Trellis + 16x 4-bit sub-scales (2.8125 bpw)",
                    "gguf constants ftype",
                )
                t = replace_once(
                    t,
                    "    GGMLQuantizationType.DT18S:  (256, 58),",
                    "    GGMLQuantizationType.DT18S:  (256, 58),\n"
                    "    GGMLQuantizationType.E8PS:   (256, 74),\n"
                    "    GGMLQuantizationType.D4PS32: (256, 82),\n"
                    "    GGMLQuantizationType.T25S:   (256, 90),",
                    "gguf constants quant shape",
                )
            return t

        patch_file(root, "gguf-py/gguf/constants.py", p_gguf_py)

    print("[apply_t25s_v9] Done! Rebuild with: cmake --build build --target llama-quantize llama-bench llama-cli llama-perplexity -j")


if __name__ == "__main__":
    main()