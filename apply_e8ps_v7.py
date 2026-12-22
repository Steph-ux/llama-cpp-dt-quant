#!/usr/bin/env python3
"""
apply_e8ps_v7.py — Adds native GGML_TYPE_E8PS = 151 (2.3125 bpw, 74 B / 256w) to llama.cpp:
  - RHT-256 + 8D E8+1/4 Lattice VQ (256-entry 2 KB L1 LUT) + 16x 4-bit integer sub-scales
  - Full AVX-512BW/VNNI + AVX2 + scalar vec_dot and 8-row repacked GEMV/GEMM kernels
  - Full llama-quantize / GGUF / imatrix / test-quantize-fns support

Idempotent: safe to run on a llama.cpp tree on v5.0.1 (DT4S) or v6 (DT18S), Linux & Windows CRLF.
Usage: python3 apply_e8ps_v7.py /path/to/llama.cpp
"""

import itertools
import os
import re
import sys


def generate_e8ps_tables_c() -> str:
    """Generate exact C tables matching bench_e8p_8d.py (E8+1/4 256-entry 8D abs codebook x4)."""
    vals = [0.5, 1.5, 2.5, 3.5]
    cands = []
    for v in itertools.product(vals, repeat=8):
        n2 = sum(x * x for x in v)
        if n2 <= 16.0:
            cands.append((n2, v))
    cands.sort(key=lambda x: (x[0], x[1]))
    cb = [[int(round(x * 4)) for x in c[1]] for c in cands[:256]]  # values in {2, 6, 10, 14}

    u64_vals = []
    par_vals = []
    norm2_vals = []
    for row in cb:
        u = 0
        for j, b in enumerate(row):
            u |= (b & 0xFF) << (8 * j)
        u64_vals.append(f"0x{u:016x}ULL")
        par_vals.append(str((sum(row) // 4) & 1))
        norm2_vals.append(str(sum(b * b for b in row)))

    par7 = [str(bin(m).count("1") & 1) for m in range(128)]

    def fmt_arr(items, per_line):
        lines = []
        for i in range(0, len(items), per_line):
            lines.append("    " + ", ".join(items[i : i + per_line]) + ",")
        return "\n".join(lines)

    return (
        "// E8PS (v7): 8D E8+1/4 Lattice 256-entry abs codebook x4 (values in {2,6,10,14}, 2 KB L1 LUT)\n"
        "static const uint64_t E8PS_CB256_U64[256] = {\n"
        + fmt_arr(u64_vals, 4)
        + "\n};\n"
        "static const uint8_t E8PS_CB_PAR[256] = {\n"
        + fmt_arr(par_vals, 32)
        + "\n};\n"
        "static const int32_t E8PS_CB_NORM2[256] = {\n"
        + fmt_arr(norm2_vals, 16)
        + "\n};\n"
        "static const uint8_t E8PS_PAR7[128] = {\n"
        + fmt_arr(par7, 32)
        + "\n};\n"
    )


def patch_file(path: str, replacements: list, marker: str = "GGML_TYPE_E8PS") -> None:
    if not os.path.isfile(path):
        print(f"  [SKIP] missing {path}")
        return
    with open(path, "r", encoding="utf-8", newline=None) as f:
        src = f.read()
    if marker and marker in src:
        print(f"  [OK] already patched: {path}")
        return
    for step in replacements:
        candidates = step if isinstance(step, list) else [step]
        matched = False
        for old, new in candidates:
            if old in src:
                src = src.replace(old, new, 1)
                matched = True
                break
        if not matched:
            raise RuntimeError(f"Anchor not found in {path}:\n{candidates[0][0][:200]}")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(src)
    print(f"  [PATCHED] {path}")


QUANTS_C_E8PS = r"""
// ======================= E8PS (v7, 2.3125 bpw, 8D E8+1/4 Lattice + 16x4b sub-scales) =======================
static inline void e8ps_quantize_vec8(
    const float x8[8],
    uint8_t * out_idx,
    uint8_t * out_sgn,
    int8_t  * out_w8
) {
    float best_err = 1e30f;
    uint8_t best_k = 0;
    uint8_t best_sb = 0;
    int8_t  best_w[8] = {0};

    for (int g_bit = 0; g_bit < 2; ++g_bit) {
        const float g = g_bit ? -1.0f : 1.0f;
        float z[8], az[8];
        uint8_t s_raw = 0;
        int n_neg = 0;
        float z_n2 = 0.0f;
        for (int j = 0; j < 8; ++j) {
            // x8 is in unit-scale E8P coords -> multiply by 4 so lattice abs coords are {2,6,10,14} and shift is +1
            const float zv = g * (4.0f * x8[j]) + 1.0f;
            z[j] = zv;
            z_n2 += zv * zv;
            if (zv < 0.0f) {
                s_raw |= (uint8_t)(1u << j);
                az[j] = -zv;
                n_neg++;
            } else {
                az[j] = zv;
            }
        }
        const int n_neg_par = n_neg & 1;

        for (int k = 0; k < 256; ++k) {
            const int8_t * a = (const int8_t *)&E8PS_CB256_U64[k];
            float dot = 0.0f;
            float min_p = 1e30f;
            int min_j = 0;
            for (int j = 0; j < 8; ++j) {
                const float p = az[j] * (float)a[j];
                dot += p;
                if (p < min_p) {
                    min_p = p;
                    min_j = j;
                }
            }
            const int bad = n_neg_par ^ (int)E8PS_CB_PAR[k];
            const float adj_dot = bad ? (dot - 2.0f * min_p) : dot;
            const float err = z_n2 + (float)E8PS_CB_NORM2[k] - 2.0f * adj_dot;
            if (err < best_err) {
                best_err = err;
                best_k = (uint8_t)k;
                uint8_t sm = bad ? (uint8_t)(s_raw ^ (1u << min_j)) : s_raw;
                best_sb = (uint8_t)((sm & 0x7Fu) | ((uint8_t)g_bit << 7));
                for (int j = 0; j < 8; ++j) {
                    int8_t w = (sm & (1u << j)) ? (int8_t)(-a[j]) : a[j];
                    w = (int8_t)(w - 1);
                    if (g_bit) w = (int8_t)(-w);
                    best_w[j] = w;
                }
            }
        }
    }
    *out_idx = best_k;
    *out_sgn = best_sb;
    if (out_w8) {
        for (int j = 0; j < 8; ++j) out_w8[j] = best_w[j];
    }
}

static void quantize_block_e8ps_impl(const float * GGML_RESTRICT x_in, block_e8ps * GGML_RESTRICT y, const float * GGML_RESTRICT imp_block) {
    float xb[QK_E8PS];
    memcpy(xb, x_in, QK_E8PS * sizeof(float));
    dt9_apply_signs_256_scalar(xb);
    dt9_fwht_256_scalar(xb);

    // Optional imatrix weighting per sub-block
    float sub_rms[16];
    float max_rms = 1e-8f;
    for (int s = 0; s < 16; ++s) {
        float acc = 0.0f;
        for (int j = 0; j < 16; ++j) {
            const float v = xb[16 * s + j];
            acc += v * v;
        }
        sub_rms[s] = sqrtf(acc * (1.0f / 16.0f));
        if (sub_rms[s] > max_rms) max_rms = sub_rms[s];
    }

    // Super-scale d_sup so max sub-block scale maps to 16 * d_sup (nibble 0..15 -> multiplier 1..16)
    float d_sup = (max_rms * 0.95f) / 16.0f;
    if (d_sup < 1e-7f) d_sup = 1e-7f;

    uint8_t qsc[16];
    int8_t  w_all[QK_E8PS];
    // Pass 1: initial quantization + LS refit of sub-scales
    float opt_sub_d[16];
    float max_opt_d = 1e-8f;
    for (int s = 0; s < 16; ++s) {
        int qs = (int)lrintf((sub_rms[s] * 0.95f) / d_sup);
        if (qs < 1) qs = 1;
        if (qs > 16) qs = 16;
        const float eff_d = d_sup * (float)qs;
        const float inv_d = 1.0f / eff_d;

        float num = 0.0f, den = 0.0f;
        for (int g = 0; g < 2; ++g) {
            float x8[8];
            for (int j = 0; j < 8; ++j) x8[j] = xb[16 * s + 8 * g + j] * inv_d;
            uint8_t ki, si;
            int8_t w8[8];
            e8ps_quantize_vec8(x8, &ki, &si, w8);
            for (int j = 0; j < 8; ++j) {
                const float im = imp_block ? imp_block[16 * s + 8 * g + j] : 1.0f;
                const float wf = 0.25f * (float)w8[j];
                num += im * xb[16 * s + 8 * g + j] * wf;
                den += im * wf * wf;
            }
        }
        opt_sub_d[s] = (den > 1e-12f) ? fabsf(num / den) : (sub_rms[s] * 0.95f);
        if (opt_sub_d[s] > max_opt_d) max_opt_d = opt_sub_d[s];
    }

    d_sup = max_opt_d / 16.0f;
    if (d_sup < 1e-7f) d_sup = 1e-7f;

    // Pass 2: final quantization with exact integer sub-scales qsc[s] in [1..16]
    float g_num = 0.0f, g_den = 0.0f;
    for (int s = 0; s < 16; ++s) {
        int qs = (int)lrintf(opt_sub_d[s] / d_sup);
        if (qs < 1) qs = 1;
        if (qs > 16) qs = 16;
        qsc[s] = (uint8_t)(qs - 1);
        const float eff_d = d_sup * (float)qs;
        const float inv_d = 1.0f / eff_d;

        for (int g = 0; g < 2; ++g) {
            const int g_idx = 2 * s + g;
            float x8[8];
            for (int j = 0; j < 8; ++j) x8[j] = xb[16 * s + 8 * g + j] * inv_d;
            e8ps_quantize_vec8(x8, &y->idx[g_idx], &y->sgn[g_idx], &w_all[16 * s + 8 * g]);
            for (int j = 0; j < 8; ++j) {
                const float im = imp_block ? imp_block[16 * s + 8 * g + j] : 1.0f;
                const float ws = (float)qs * (float)w_all[16 * s + 8 * g + j];
                g_num += im * xb[16 * s + 8 * g + j] * ws;
                g_den += im * ws * ws;
            }
        }
    }

    // Store d = 0.25 * d_sup directly so dequant(j) = d * (qsc + 1) * w_int8
    const float d_final = (g_den > 1e-12f) ? (g_num / g_den) : (0.25f * d_sup);
    y->d = GGML_FP32_TO_FP16(d_final);
    for (int m = 0; m < 8; ++m) {
        y->sc[m] = (uint8_t)((qsc[2 * m] & 0x0Fu) | ((qsc[2 * m + 1] & 0x0Fu) << 4));
    }
}

void quantize_row_e8ps_ref(const float * GGML_RESTRICT x, block_e8ps * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_E8PS == 0);
    const int64_t nb = k / QK_E8PS;
    for (int64_t i = 0; i < nb; ++i) {
        quantize_block_e8ps_impl(x + i * QK_E8PS, &y[i], NULL);
    }
}

size_t quantize_e8ps(const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix) {
    assert(n_per_row % QK_E8PS == 0);
    const int64_t nb = n_per_row / QK_E8PS;
    block_e8ps * y = (block_e8ps *) dst;
    for (int64_t r = 0; r < nrows; ++r) {
        const float * row = src + r * n_per_row;
        for (int64_t b = 0; b < nb; ++b) {
            quantize_block_e8ps_impl(row + b * QK_E8PS, &y[r * nb + b], imatrix ? (imatrix + b * QK_E8PS) : NULL);
        }
    }
    return (size_t)(nrows * nb) * sizeof(block_e8ps);
}

void dequantize_row_e8ps(const block_e8ps * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_E8PS == 0);
    const int64_t nb = k / QK_E8PS;
    for (int64_t i = 0; i < nb; ++i) {
        const float d_w = GGML_FP16_TO_FP32(x[i].d);
        float tmp[QK_E8PS];
        for (int s = 0; s < 16; ++s) {
            const uint8_t qsc = (s & 1) ? ((x[i].sc[s >> 1] >> 4) & 0x0Fu) : (x[i].sc[s >> 1] & 0x0Fu);
            const float scale = d_w * (float)(qsc + 1u);
            for (int g = 0; g < 2; ++g) {
                const int g_idx = 2 * s + g;
                const uint8_t ki = x[i].idx[g_idx];
                const uint8_t sb = x[i].sgn[g_idx];
                const uint8_t p7 = E8PS_PAR7[sb & 0x7Fu] ^ E8PS_CB_PAR[ki];
                const uint8_t sm = (uint8_t)((sb & 0x7Fu) | (p7 << 7));
                const int8_t * a = (const int8_t *)&E8PS_CB256_U64[ki];
                for (int j = 0; j < 8; ++j) {
                    int8_t w = (sm & (1u << j)) ? (int8_t)(-a[j]) : a[j];
                    w = (int8_t)(w - 1);
                    if (sb & 0x80u) w = (int8_t)(-w);
                    tmp[16 * s + 8 * g + j] = scale * (float)w;
                }
            }
        }
        dt9_fwht_256_scalar(tmp);
        dt9_apply_signs_256_scalar(tmp);
        memcpy(y + i * QK_E8PS, tmp, QK_E8PS * sizeof(float));
    }
}
"""


CPU_QUANTS_C_E8PS = r"""
void quantize_row_e8ps(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_e8ps_ref(x, (block_e8ps *) y, k);
}

void ggml_vec_dot_e8ps_dt9_act(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    GGML_UNUSED(bs);
    GGML_UNUSED(bx);
    GGML_UNUSED(by);
    GGML_UNUSED(nrc);
    assert(nrc == 1);
    assert(n % QK_E8PS == 0);

    const int nb = n / QK_E8PS;
    const block_e8ps    * GGML_RESTRICT x = (const block_e8ps    *) vx;
    const block_dt9_act * GGML_RESTRICT y = (const block_dt9_act *) vy;

#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    const __m512i zero = _mm512_setzero_si512();
    const __m512i ones = _mm512_set1_epi8(1);
    const __m512i bias = _mm512_set1_epi8((char)0x80);
    float sumf = 0.0f;

    for (int i = 0; i < nb; ++i) {
        const float d_w = GGML_FP16_TO_FP32(x[i].d);
        float blk_f = 0.0f;
        for (int q = 0; q < 4; ++q) {
            const uint8_t * idx_q = x[i].idx + 8 * q;
            const uint8_t * sgn_q = x[i].sgn + 8 * q;

            uint64_t a0 = E8PS_CB256_U64[idx_q[0]], a1 = E8PS_CB256_U64[idx_q[1]];
            uint64_t a2 = E8PS_CB256_U64[idx_q[2]], a3 = E8PS_CB256_U64[idx_q[3]];
            uint64_t a4 = E8PS_CB256_U64[idx_q[4]], a5 = E8PS_CB256_U64[idx_q[5]];
            uint64_t a6 = E8PS_CB256_U64[idx_q[6]], a7 = E8PS_CB256_U64[idx_q[7]];
            __m512i va = _mm512_set_epi64(a7, a6, a5, a4, a3, a2, a1, a0);

            uint64_t sm64 = 0ULL, gm64 = 0ULL;
            for (int t = 0; t < 8; ++t) {
                const uint8_t sb = sgn_q[t];
                const uint8_t p7 = E8PS_PAR7[sb & 0x7Fu] ^ E8PS_CB_PAR[idx_q[t]];
                const uint64_t sm = (uint64_t)((sb & 0x7Fu) | (p7 << 7));
                sm64 |= (sm << (8 * t));
                if (sb & 0x80u) gm64 |= (0xFFULL << (8 * t));
            }

            __m512i vw = _mm512_mask_sub_epi8(va, (__mmask64)sm64, zero, va);
            vw = _mm512_sub_epi8(vw, ones);
            vw = _mm512_mask_sub_epi8(vw, (__mmask64)gm64, zero, vw);

            const __m512i ys = _mm512_sub_epi8(_mm512_loadu_si512((const __m512i *)(y[i].yu + 64 * q)), bias);
            const __m512i dot16 = _mm512_dpbusd_epi32(
                zero,
                _mm512_abs_epi8(vw),
                _mm512_mask_sub_epi8(ys, _mm512_movepi8_mask(vw), zero, ys)
            );

            const int32_t sc0 = (int32_t)((x[i].sc[2 * q + 0] & 0x0Fu) + 1u);
            const int32_t sc1 = (int32_t)((x[i].sc[2 * q + 0] >> 4)    + 1u);
            const int32_t sc2 = (int32_t)((x[i].sc[2 * q + 1] & 0x0Fu) + 1u);
            const int32_t sc3 = (int32_t)((x[i].sc[2 * q + 1] >> 4)    + 1u);
            const __m512i vsc = _mm512_set_epi32(
                sc3, sc3, sc3, sc3, sc2, sc2, sc2, sc2,
                sc1, sc1, sc1, sc1, sc0, sc0, sc0, sc0
            );
            const int32_t sum_q = _mm512_reduce_add_epi32(_mm512_mullo_epi32(dot16, vsc));
            blk_f += (float)sum_q * y[i].d[q];
        }
        sumf += d_w * blk_f;
    }
    *s = sumf;
#else
    float sumf = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const float d_w = GGML_FP16_TO_FP32(x[i].d);
        float blk_f = 0.0f;
        for (int q = 0; q < 4; ++q) {
            int32_t sum_q = 0;
            for (int ls = 0; ls < 4; ++ls) {
                const int s_idx = 4 * q + ls;
                const int32_t sc = (s_idx & 1) ? ((x[i].sc[s_idx >> 1] >> 4) + 1) : ((x[i].sc[s_idx >> 1] & 0x0F) + 1);
                int32_t sub_dot = 0;
                for (int g = 0; g < 2; ++g) {
                    const int g_idx = 2 * s_idx + g;
                    const uint8_t ki = x[i].idx[g_idx];
                    const uint8_t sb = x[i].sgn[g_idx];
                    const uint8_t p7 = E8PS_PAR7[sb & 0x7Fu] ^ E8PS_CB_PAR[ki];
                    const uint8_t sm = (uint8_t)((sb & 0x7Fu) | (p7 << 7));
                    const int8_t * a = (const int8_t *)&E8PS_CB256_U64[ki];
                    const uint8_t * yu = y[i].yu + 16 * s_idx + 8 * g;
                    for (int j = 0; j < 8; ++j) {
                        int8_t w = (sm & (1u << j)) ? (int8_t)(-a[j]) : a[j];
                        w = (int8_t)(w - 1);
                        if (sb & 0x80u) w = (int8_t)(-w);
                        sub_dot += (int32_t)w * ((int32_t)yu[j] - 128);
                    }
                }
                sum_q += sub_dot * sc;
            }
            blk_f += (float)sum_q * y[i].d[q];
        }
        sumf += d_w * blk_f;
    }
    *s = sumf;
#endif
}
"""


REPACK_CPP_E8PS = r"""
// ======================= E8PS 8-row Repack (v7, 592 B / 8x256w, 16-byte aligned) =======================
struct block_e8psx8 {
    ggml_half d[8];          // 16 B
    uint8_t   sc[8][8];      // 64 B (16 x 4b sub-scales per row)
    uint8_t   idx[8][32];    // 256 B
    uint8_t   sgn[8][32];    // 256 B
};
static_assert(sizeof(block_e8psx8) == 8 * sizeof(block_e8ps), "block_e8psx8 size mismatch");

static int repack_e8ps_to_e8ps_8(struct ggml_tensor * t, const void * GGML_RESTRICT data, size_t data_size) {
    const int64_t nrow = ggml_nrows(t);
    const int64_t nblocks = t->ne[0] / QK_E8PS;
    GGML_ASSERT(nrow % 8 == 0);
    GGML_ASSERT(data_size == (size_t)(nrow * nblocks) * sizeof(block_e8ps));

    block_e8psx8 * dst = (block_e8psx8 *) t->data;
    const block_e8ps * src = (const block_e8ps *) data;

    for (int64_t b = 0; b < nrow; b += 8) {
        for (int64_t x = 0; x < nblocks; ++x) {
            block_e8psx8 * tile = dst++;
            for (int r = 0; r < 8; ++r) {
                const block_e8ps * w = &src[x + (b + r) * nblocks];
                tile->d[r] = w->d;
                memcpy(tile->sc[r],  w->sc,  8);
                memcpy(tile->idx[r], w->idx, 32);
                memcpy(tile->sgn[r], w->sgn, 32);
            }
        }
    }
    return 0;
}

#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
// Precomputed 2 KB L1-hot LUT: (E8PS_CB256_U64[k] - 1 per byte) with cb_par[k] in bit 63
struct E8psCb256M1Par {
    alignas(64) uint64_t lut[256];
    E8psCb256M1Par() {
        for (int k = 0; k < 256; ++k) {
            lut[k] = (E8PS_CB256_U64[k] - 0x0101010101010101ULL) | ((uint64_t)E8PS_CB_PAR[k] << 63);
        }
    }
};
static const E8psCb256M1Par E8PS_CB256_M1_PAR;

static inline void e8ps_decode_q64_avx512(
    const uint64_t * GGML_RESTRICT cb_lut,
    const uint8_t  * GGML_RESTRICT idx_q,
    const uint8_t  * GGML_RESTRICT sgn_q,
    __m512i mask7f, __m512i twos,
    __m512i & abs_w, __mmask64 & neg_m
) {
    // 8 parallel L1-hot scalar loads of (a[j]-1) with cb_par in bit 63
    const __m512i va_raw = _mm512_set_epi64(
        (long long)cb_lut[idx_q[7]], (long long)cb_lut[idx_q[6]],
        (long long)cb_lut[idx_q[5]], (long long)cb_lut[idx_q[4]],
        (long long)cb_lut[idx_q[3]], (long long)cb_lut[idx_q[2]],
        (long long)cb_lut[idx_q[1]], (long long)cb_lut[idx_q[0]]);

    const uint64_t cb_par64 = (uint64_t)_mm512_movepi8_mask(va_raw);
    const __m512i  va_m1    = _mm512_and_si512(va_raw, mask7f);

    uint64_t s64;
    memcpy(&s64, sgn_q, 8);
    const uint64_t gm64 = ((s64 & 0x8080808080808080ULL) >> 7) * 0xFFULL;
    const uint64_t s7   = s64 & 0x7F7F7F7F7F7F7F7FULL;
    uint64_t p = s7 ^ (s7 >> 4);
    p ^= (p >> 2);
    p ^= (p >> 1);
    const uint64_t sm64 = s7 | (((p & 0x0101010101010101ULL) << 7) ^ cb_par64);

    abs_w = _mm512_mask_add_epi8(va_m1, (__mmask64)sm64, va_m1, twos);
    neg_m = (__mmask64)(sm64 ^ gm64);
}

static inline __m512 e8ps_unpack_sc16_avx512(const uint8_t * GGML_RESTRICT sc8, float d_w) {
    const __m128i raw8 = _mm_loadl_epi64((const __m128i *)sc8);
    const __m128i m0f  = _mm_set1_epi8(0x0F);
    const __m128i lo   = _mm_and_si128(raw8, m0f);
    const __m128i hi   = _mm_and_si128(_mm_srli_epi16(raw8, 4), m0f);
    const __m128i sc16 = _mm_unpacklo_epi8(lo, hi);
    const __m512i sc_i = _mm512_add_epi32(_mm512_cvtepu8_epi32(sc16), _mm512_set1_epi32(1));
    return _mm512_mul_ps(_mm512_cvtepi32_ps(sc_i), _mm512_set1_ps(d_w));
}
#endif

static void ggml_gemv_e8ps_8x1_dt9_act(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    GGML_UNUSED(bs);
    GGML_UNUSED(nr);
    const int nb = n / QK_E8PS;
    const int n_tiles = nc / 8;
    const block_e8psx8  * GGML_RESTRICT T = (const block_e8psx8  *) vx;
    const block_dt9_act * GGML_RESTRICT Y = (const block_dt9_act *) vy;

#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    const uint64_t * GGML_RESTRICT cb_lut = E8PS_CB256_M1_PAR.lut;
    const __m512i zero   = _mm512_setzero_si512();
    const __m512i mask7f = _mm512_set1_epi8(0x7F);
    const __m512i twos   = _mm512_set1_epi8(2);
    const __m512i bias   = _mm512_set1_epi8((char)0x80);
    const __m512i perm0  = _mm512_set_epi32( 3, 3, 3, 3,  2, 2, 2, 2,  1, 1, 1, 1,  0, 0, 0, 0);
    const __m512i perm1  = _mm512_set_epi32( 7, 7, 7, 7,  6, 6, 6, 6,  5, 5, 5, 5,  4, 4, 4, 4);
    const __m512i perm2  = _mm512_set_epi32(11,11,11,11, 10,10,10,10,  9, 9, 9, 9,  8, 8, 8, 8);
    const __m512i perm3  = _mm512_set_epi32(15,15,15,15, 14,14,14,14, 13,13,13,13, 12,12,12,12);

    for (int t = 0; t < n_tiles; ++t) {
        __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
        __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();
        __m512 acc4 = _mm512_setzero_ps(), acc5 = _mm512_setzero_ps();
        __m512 acc6 = _mm512_setzero_ps(), acc7 = _mm512_setzero_ps();
        const block_e8psx8 * row_tiles = T + t * nb;

        for (int l = 0; l < nb; ++l) {
            const block_e8psx8 * tile = &row_tiles[l];
            if (l + 1 < nb) {
                _mm_prefetch((const char *)&row_tiles[l + 1], _MM_HINT_T0);
                _mm_prefetch((const char *)&row_tiles[l + 1] + 256, _MM_HINT_T0);
            }
            const __m512i ys0 = _mm512_sub_epi8(_mm512_loadu_si512((const __m512i *)(Y[l].yu +   0)), bias);
            const __m512i ys1 = _mm512_sub_epi8(_mm512_loadu_si512((const __m512i *)(Y[l].yu +  64)), bias);
            const __m512i ys2 = _mm512_sub_epi8(_mm512_loadu_si512((const __m512i *)(Y[l].yu + 128)), bias);
            const __m512i ys3 = _mm512_sub_epi8(_mm512_loadu_si512((const __m512i *)(Y[l].yu + 192)), bias);
            const __m512 yd_pack = _mm512_permutexvar_ps(perm0, _mm512_castps128_ps512(_mm_loadu_ps(Y[l].d)));

            auto do_row = [&](int r, __m512 & acc) {
                const __m512 sc_yd = _mm512_mul_ps(e8ps_unpack_sc16_avx512(tile->sc[r], GGML_FP16_TO_FP32(tile->d[r])), yd_pack);
                __m512i abs_w;
                __mmask64 neg_m;

                e8ps_decode_q64_avx512(cb_lut, tile->idx[r] +  0, tile->sgn[r] +  0, mask7f, twos, abs_w, neg_m);
                const __m512i d0 = _mm512_dpbusd_epi32(zero, abs_w, _mm512_mask_sub_epi8(ys0, neg_m, zero, ys0));
                acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d0), _mm512_permutexvar_ps(perm0, sc_yd), acc);

                e8ps_decode_q64_avx512(cb_lut, tile->idx[r] +  8, tile->sgn[r] +  8, mask7f, twos, abs_w, neg_m);
                const __m512i d1 = _mm512_dpbusd_epi32(zero, abs_w, _mm512_mask_sub_epi8(ys1, neg_m, zero, ys1));
                acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d1), _mm512_permutexvar_ps(perm1, sc_yd), acc);

                e8ps_decode_q64_avx512(cb_lut, tile->idx[r] + 16, tile->sgn[r] + 16, mask7f, twos, abs_w, neg_m);
                const __m512i d2 = _mm512_dpbusd_epi32(zero, abs_w, _mm512_mask_sub_epi8(ys2, neg_m, zero, ys2));
                acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d2), _mm512_permutexvar_ps(perm2, sc_yd), acc);

                e8ps_decode_q64_avx512(cb_lut, tile->idx[r] + 24, tile->sgn[r] + 24, mask7f, twos, abs_w, neg_m);
                const __m512i d3 = _mm512_dpbusd_epi32(zero, abs_w, _mm512_mask_sub_epi8(ys3, neg_m, zero, ys3));
                acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d3), _mm512_permutexvar_ps(perm3, sc_yd), acc);
            };
            do_row(0, acc0); do_row(1, acc1); do_row(2, acc2); do_row(3, acc3);
            do_row(4, acc4); do_row(5, acc5); do_row(6, acc6); do_row(7, acc7);
        }
        s[t * 8 + 0] = _mm512_reduce_add_ps(acc0); s[t * 8 + 1] = _mm512_reduce_add_ps(acc1);
        s[t * 8 + 2] = _mm512_reduce_add_ps(acc2); s[t * 8 + 3] = _mm512_reduce_add_ps(acc3);
        s[t * 8 + 4] = _mm512_reduce_add_ps(acc4); s[t * 8 + 5] = _mm512_reduce_add_ps(acc5);
        s[t * 8 + 6] = _mm512_reduce_add_ps(acc6); s[t * 8 + 7] = _mm512_reduce_add_ps(acc7);
    }
#else
    for (int t = 0; t < n_tiles; ++t) {
        float acc[8] = {0.0f};
        const block_e8psx8 * row_tiles = T + t * nb;
        for (int l = 0; l < nb; ++l) {
            const block_e8psx8 * tile = &row_tiles[l];
            for (int r = 0; r < 8; ++r) {
                float blk_f = 0.0f;
                for (int q = 0; q < 4; ++q) {
                    int32_t sum_q = 0;
                    for (int ls = 0; ls < 4; ++ls) {
                        const int s_idx = 4 * q + ls;
                        const int32_t sc = (s_idx & 1) ? ((tile->sc[r][s_idx >> 1] >> 4) + 1) : ((tile->sc[r][s_idx >> 1] & 0x0F) + 1);
                        int32_t sub_dot = 0;
                        for (int g = 0; g < 2; ++g) {
                            const int g_idx = 2 * s_idx + g;
                            const uint8_t ki = tile->idx[r][g_idx];
                            const uint8_t sb = tile->sgn[r][g_idx];
                            const uint8_t p7 = E8PS_PAR7[sb & 0x7Fu] ^ E8PS_CB_PAR[ki];
                            const uint8_t sm = (uint8_t)((sb & 0x7Fu) | (p7 << 7));
                            const int8_t * a = (const int8_t *)&E8PS_CB256_U64[ki];
                            const uint8_t * yu = Y[l].yu + 16 * s_idx + 8 * g;
                            for (int j = 0; j < 8; ++j) {
                                int8_t w = (sm & (1u << j)) ? (int8_t)(-a[j]) : a[j];
                                w = (int8_t)(w - 1);
                                if (sb & 0x80u) w = (int8_t)(-w);
                                sub_dot += (int32_t)w * ((int32_t)yu[j] - 128);
                            }
                        }
                        sum_q += sub_dot * sc;
                    }
                    blk_f += (float)sum_q * Y[l].d[q];
                }
                acc[r] += GGML_FP16_TO_FP32(tile->d[r]) * blk_f;
            }
        }
        for (int r = 0; r < 8; ++r) s[t * 8 + r] = acc[r];
    }
#endif
}

#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
template <int C>
static inline void e8ps_gemm_panel_avx512(
    int nb, int n_tiles, size_t bs,
    const block_e8psx8 * GGML_RESTRICT T,
    const block_dt9_act * GGML_RESTRICT Y_panel,
    float * GGML_RESTRICT s_panel
) {
    const uint64_t * GGML_RESTRICT cb_lut = E8PS_CB256_M1_PAR.lut;
    const __m512i zero   = _mm512_setzero_si512();
    const __m512i mask7f = _mm512_set1_epi8(0x7F);
    const __m512i twos   = _mm512_set1_epi8(2);
    const __m512i bias   = _mm512_set1_epi8((char)0x80);
    const __m512i perms[4] = {
        _mm512_set_epi32( 3, 3, 3, 3,  2, 2, 2, 2,  1, 1, 1, 1,  0, 0, 0, 0),
        _mm512_set_epi32( 7, 7, 7, 7,  6, 6, 6, 6,  5, 5, 5, 5,  4, 4, 4, 4),
        _mm512_set_epi32(11,11,11,11, 10,10,10,10,  9, 9, 9, 9,  8, 8, 8, 8),
        _mm512_set_epi32(15,15,15,15, 14,14,14,14, 13,13,13,13, 12,12,12,12)
    };

    // Pre-bias activations for this C-column panel once across all n_tiles!
    struct alignas(64) e8ps_act_q64 {
        int8_t y[4][64];
        float  d[4];
    };
    std::vector<e8ps_act_q64> Ys((size_t)nb * C);
    for (int l = 0; l < nb; ++l) {
        for (int c = 0; c < C; ++c) {
            const block_dt9_act * yb = &Y_panel[c * nb + l];
            e8ps_act_q64 * dst = &Ys[l * C + c];
            for (int q = 0; q < 4; ++q) {
                const __m512i ys = _mm512_sub_epi8(_mm512_loadu_si512((const __m512i *)(yb->yu + 64 * q)), bias);
                _mm512_store_si512((__m512i *)dst->y[q], ys);
                dst->d[q] = yb->d[q];
            }
        }
    }

    for (int t = 0; t < n_tiles; ++t) {
        const block_e8psx8 * row_tiles = T + t * nb;
        for (int r = 0; r < 8; ++r) {
            __m512 acc_v[C];
            for (int c = 0; c < C; ++c) acc_v[c] = _mm512_setzero_ps();
            for (int l = 0; l < nb; ++l) {
                const block_e8psx8 * tile = &row_tiles[l];
                const __m512 sc16 = e8ps_unpack_sc16_avx512(tile->sc[r], GGML_FP16_TO_FP32(tile->d[r]));
                const e8ps_act_q64 * yl = &Ys[l * C];
                for (int q = 0; q < 4; ++q) {
                    __m512i abs_w;
                    __mmask64 neg_m;
                    e8ps_decode_q64_avx512(cb_lut, tile->idx[r] + 8 * q, tile->sgn[r] + 8 * q, mask7f, twos, abs_w, neg_m);
                    const __m512 vsc_q = _mm512_permutexvar_ps(perms[q], sc16);
                    for (int c = 0; c < C; ++c) {
                        const __m512i yc  = _mm512_load_si512((const __m512i *)yl[c].y[q]);
                        const __m512i d16 = _mm512_dpbusd_epi32(zero, abs_w, _mm512_mask_sub_epi8(yc, neg_m, zero, yc));
                        acc_v[c] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d16), _mm512_mul_ps(vsc_q, _mm512_set1_ps(yl[c].d[q])), acc_v[c]);
                    }
                }
            }
            for (int c = 0; c < C; ++c) {
                s_panel[c * bs + t * 8 + r] = _mm512_reduce_add_ps(acc_v[c]);
            }
        }
    }
}
#endif

static void ggml_gemm_e8ps_8x1_dt9_act(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int nb = n / QK_E8PS;
    const block_dt9_act * Y_base = (const block_dt9_act *) vy;
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    const int n_tiles = nc / 8;
    const block_e8psx8 * T = (const block_e8psx8 *) vx;
    int j = 0;
    for (; j + 8 <= nr; j += 8) {
        e8ps_gemm_panel_avx512<8>(nb, n_tiles, bs, T, Y_base + j * nb, s + j * bs);
    }
    for (; j + 4 <= nr; j += 4) {
        e8ps_gemm_panel_avx512<4>(nb, n_tiles, bs, T, Y_base + j * nb, s + j * bs);
    }
    for (; j < nr; ++j) {
        ggml_gemv_e8ps_8x1_dt9_act(n, s + j * bs, bs, vx, Y_base + j * nb, 1, nc);
    }
#else
    for (int j = 0; j < nr; ++j) {
        ggml_gemv_e8ps_8x1_dt9_act(n, s + j * bs, bs, vx, Y_base + j * nb, 1, nc);
    }
#endif
}

"""


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "."
    print(f"[apply_e8ps_v7] Patching {root} with GGML_TYPE_E8PS = 151 (2.3125 bpw, 74 B / 256w)...")

    # 1. ggml/include/ggml.h (works on both v5.0.1 DT4S=149 and v6 DT18S=150)
    ggml_h = os.path.join(root, "ggml/include/ggml.h")
    with open(ggml_h, "r", encoding="utf-8", newline=None) as f:
        gh = f.read()
    if "GGML_TYPE_E8PS" in gh:
        print(f"  [OK] already patched: {ggml_h}")
    else:
        m = re.search(r"([ \t]*GGML_TYPE_COUNT[ \t]*=[ \t]*)(\d+)(,)", gh)
        if not m:
            raise RuntimeError(f"GGML_TYPE_COUNT anchor not found in {ggml_h}")
        gh = (
            gh[:m.start()]
            + "        GGML_TYPE_E8PS    = 151, // FWHT-256 + 8D E8+1/4 Lattice 256-entry VQ + 16x 4-bit sub-scales (2.3125 bpw)\n"
            + m.group(1) + "152" + m.group(3)
            + gh[m.end():]
        )
        with open(ggml_h, "w", encoding="utf-8", newline="\n") as f:
            f.write(gh)
        print(f"  [PATCHED] {ggml_h}")

    # 2. ggml/src/ggml-common.h
    e8ps_struct = (
        "\n\n// E8PS (v7): FWHT-256 + 8D E8+1/4 Lattice VQ + 16x 4-bit sub-scales (2.3125 bpw, 74 B / 256w)\n"
        "#define QK_E8PS 256\n"
        "typedef struct {\n"
        "    ggml_half d;\n"
        "    uint8_t   sc[8];\n"
        "    uint8_t   idx[32];\n"
        "    uint8_t   sgn[32];\n"
        "} block_e8ps;\n"
        "static_assert(sizeof(block_e8ps) == 74, \"wrong e8ps block size/padding\");"
    )
    patch_file(os.path.join(root, "ggml/src/ggml-common.h"), [[
        (
            'static_assert(sizeof(block_dt18s) == 58, "wrong dt18s block size/padding");',
            'static_assert(sizeof(block_dt18s) == 58, "wrong dt18s block size/padding");' + e8ps_struct,
        ),
        (
            'static_assert(sizeof(block_dt4s) == 90, "wrong dt4s block size/padding");',
            'static_assert(sizeof(block_dt4s) == 90, "wrong dt4s block size/padding");' + e8ps_struct,
        ),
    ]], marker="block_e8ps")

    # 3. ggml/src/ggml-dt9.h
    e8ps_tables = generate_e8ps_tables_c()
    dt9_h = os.path.join(root, "ggml/src/ggml-dt9.h")
    with open(dt9_h, "r", encoding="utf-8", newline=None) as f:
        dt9_src = f.read()
    if "E8PS_CB256_U64" in dt9_src:
        print(f"  [OK] already patched: {dt9_h}")
    else:
        if "// DT18S (v6):" in dt9_src:
            dt9_src = dt9_src.replace("// DT18S (v6):", e8ps_tables + "\n// DT18S (v6):", 1)
        else:
            dt9_src = dt9_src.rstrip() + "\n\n" + e8ps_tables + "\n"
        with open(dt9_h, "w", encoding="utf-8", newline="\n") as f:
            f.write(dt9_src)
        print(f"  [PATCHED] {dt9_h}")

    # 4. ggml/src/ggml-quants.h
    patch_file(os.path.join(root, "ggml/src/ggml-quants.h"), [
        [
            (
                "GGML_API void quantize_row_dt18s_ref (const float * GGML_RESTRICT x, block_dt18s * GGML_RESTRICT y, int64_t k);",
                "GGML_API void quantize_row_dt18s_ref (const float * GGML_RESTRICT x, block_dt18s * GGML_RESTRICT y, int64_t k);\n"
                "GGML_API void quantize_row_e8ps_ref  (const float * GGML_RESTRICT x, block_e8ps  * GGML_RESTRICT y, int64_t k);",
            ),
            (
                "GGML_API void quantize_row_dt4s_ref  (const float * GGML_RESTRICT x, block_dt4s * GGML_RESTRICT y, int64_t k);",
                "GGML_API void quantize_row_dt4s_ref  (const float * GGML_RESTRICT x, block_dt4s * GGML_RESTRICT y, int64_t k);\n"
                "GGML_API void quantize_row_e8ps_ref  (const float * GGML_RESTRICT x, block_e8ps  * GGML_RESTRICT y, int64_t k);",
            ),
        ],
        [
            (
                "GGML_API void dequantize_row_dt18s (const block_dt18s * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k);",
                "GGML_API void dequantize_row_dt18s (const block_dt18s * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k);\n"
                "GGML_API void dequantize_row_e8ps  (const block_e8ps  * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k);",
            ),
            (
                "GGML_API void dequantize_row_dt4s  (const block_dt4s * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k);",
                "GGML_API void dequantize_row_dt4s  (const block_dt4s * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k);\n"
                "GGML_API void dequantize_row_e8ps  (const block_e8ps  * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k);",
            ),
        ],
        [
            (
                "GGML_API size_t quantize_dt18s (const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);",
                "GGML_API size_t quantize_dt18s (const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);\n"
                "GGML_API size_t quantize_e8ps  (const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);",
            ),
            (
                "GGML_API size_t quantize_dt4s  (const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);",
                "GGML_API size_t quantize_dt4s  (const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);\n"
                "GGML_API size_t quantize_e8ps  (const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);",
            ),
        ],
    ], marker="quantize_row_e8ps_ref")

    # 5. ggml/src/ggml-quants.c
    e8ps_val_case = (
        "\n        case GGML_TYPE_E8PS:\n"
        "            {\n"
        "                VALIDATE_ROW_DATA_D_F16_IMPL(block_e8ps, data, nb);\n"
        "            } break;"
    )
    patch_file(os.path.join(root, "ggml/src/ggml-quants.c"), [[
        (
            "        case GGML_TYPE_DT18S:\n"
            "            {\n"
            "                VALIDATE_ROW_DATA_D_F16_IMPL(block_dt18s, data, nb);\n"
            "            } break;",
            "        case GGML_TYPE_DT18S:\n"
            "            {\n"
            "                VALIDATE_ROW_DATA_D_F16_IMPL(block_dt18s, data, nb);\n"
            "            } break;" + e8ps_val_case,
        ),
        (
            "        case GGML_TYPE_DT4S:\n"
            "            {\n"
            "                VALIDATE_ROW_DATA_D_F16_IMPL(block_dt4s, data, nb);\n"
            "            } break;",
            "        case GGML_TYPE_DT4S:\n"
            "            {\n"
            "                VALIDATE_ROW_DATA_D_F16_IMPL(block_dt4s, data, nb);\n"
            "            } break;" + e8ps_val_case,
        ),
    ]], marker="GGML_TYPE_E8PS")
    with open(os.path.join(root, "ggml/src/ggml-quants.c"), "r", encoding="utf-8", newline=None) as f:
        qc = f.read()
    if "quantize_row_e8ps_ref" not in qc:
        with open(os.path.join(root, "ggml/src/ggml-quants.c"), "a", encoding="utf-8", newline="\n") as f:
            f.write("\n" + QUANTS_C_E8PS + "\n")
        print(f"  [PATCHED] {os.path.join(root, 'ggml/src/ggml-quants.c')} (impl)")

    # 6. ggml/src/ggml-cpu/quants.h
    patch_file(os.path.join(root, "ggml/src/ggml-cpu/quants.h"), [
        [
            (
                "void quantize_row_dt18s  (const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k);",
                "void quantize_row_dt18s  (const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k);\n"
                "void quantize_row_e8ps   (const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k);",
            ),
            (
                "void quantize_row_dt4s   (const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k);",
                "void quantize_row_dt4s   (const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k);\n"
                "void quantize_row_e8ps   (const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k);",
            ),
        ],
        [
            (
                "void ggml_vec_dot_dt18s_dt9_act(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);",
                "void ggml_vec_dot_dt18s_dt9_act(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);\n"
                "void ggml_vec_dot_e8ps_dt9_act (int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);",
            ),
            (
                "void ggml_vec_dot_dt4s_dt9_act (int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);",
                "void ggml_vec_dot_dt4s_dt9_act (int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);\n"
                "void ggml_vec_dot_e8ps_dt9_act (int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);",
            ),
        ],
    ], marker="ggml_vec_dot_e8ps_dt9_act")

    # 7. ggml/src/ggml-cpu/quants.c
    with open(os.path.join(root, "ggml/src/ggml-cpu/quants.c"), "r", encoding="utf-8", newline=None) as f:
        cqc = f.read()
    if "ggml_vec_dot_e8ps_dt9_act" not in cqc:
        with open(os.path.join(root, "ggml/src/ggml-cpu/quants.c"), "a", encoding="utf-8", newline="\n") as f:
            f.write("\n" + CPU_QUANTS_C_E8PS + "\n")
        print(f"  [PATCHED] {os.path.join(root, 'ggml/src/ggml-cpu/quants.c')}")
    else:
        print(f"  [OK] already patched: ggml/src/ggml-cpu/quants.c")

    # 8. ggml/src/ggml.c
    e8ps_trait = (
        "\n    [GGML_TYPE_E8PS] = {\n"
        "        .type_name                = \"e8ps\",\n"
        "        .blck_size                = QK_E8PS,\n"
        "        .type_size                = sizeof(block_e8ps),\n"
        "        .is_quantized             = true,\n"
        "        .to_float                 = (ggml_to_float_t) dequantize_row_e8ps,\n"
        "        .from_float_ref           = (ggml_from_float_t) quantize_row_e8ps_ref,\n"
        "    },"
    )
    patch_file(os.path.join(root, "ggml/src/ggml.c"), [
        [
            (
                "    [GGML_TYPE_DT18S] = {\n"
                "        .type_name                = \"dt18s\",\n"
                "        .blck_size                = QK_DT18S,\n"
                "        .type_size                = sizeof(block_dt18s),\n"
                "        .is_quantized             = true,\n"
                "        .to_float                 = (ggml_to_float_t) dequantize_row_dt18s,\n"
                "        .from_float_ref           = (ggml_from_float_t) quantize_row_dt18s_ref,\n"
                "    },",
                "    [GGML_TYPE_DT18S] = {\n"
                "        .type_name                = \"dt18s\",\n"
                "        .blck_size                = QK_DT18S,\n"
                "        .type_size                = sizeof(block_dt18s),\n"
                "        .is_quantized             = true,\n"
                "        .to_float                 = (ggml_to_float_t) dequantize_row_dt18s,\n"
                "        .from_float_ref           = (ggml_from_float_t) quantize_row_dt18s_ref,\n"
                "    }," + e8ps_trait,
            ),
            (
                "    [GGML_TYPE_DT4S] = {\n"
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
                "    }," + e8ps_trait,
            ),
        ],
        [
            (
                "        case GGML_TYPE_DT18S:   result = quantize_dt18s  (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;",
                "        case GGML_TYPE_DT18S:   result = quantize_dt18s  (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;\n"
                "        case GGML_TYPE_E8PS:    result = quantize_e8ps   (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;",
            ),
            (
                "        case GGML_TYPE_DT4S:    result = quantize_dt4s   (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;",
                "        case GGML_TYPE_DT4S:    result = quantize_dt4s   (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;\n"
                "        case GGML_TYPE_E8PS:    result = quantize_e8ps   (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;",
            ),
        ],
    ], marker="GGML_TYPE_E8PS")

    # 9. ggml/src/ggml-cpu/ggml-cpu.c
    e8ps_cpu_trait = (
        "\n    [GGML_TYPE_E8PS] = {\n"
        "        .from_float               = quantize_row_e8ps,\n"
        "        .vec_dot                  = ggml_vec_dot_e8ps_dt9_act,\n"
        "        .vec_dot_type             = GGML_TYPE_DT9_ACT,\n"
        "        .nrows                    = 1,\n"
        "    },"
    )
    patch_file(os.path.join(root, "ggml/src/ggml-cpu/ggml-cpu.c"), [[
        (
            "    [GGML_TYPE_DT18S] = {\n"
            "        .from_float               = quantize_row_dt18s,\n"
            "        .vec_dot                  = ggml_vec_dot_dt18s_dt9_act,\n"
            "        .vec_dot_type             = GGML_TYPE_DT9_ACT,\n"
            "        .nrows                    = 1,\n"
            "    },",
            "    [GGML_TYPE_DT18S] = {\n"
            "        .from_float               = quantize_row_dt18s,\n"
            "        .vec_dot                  = ggml_vec_dot_dt18s_dt9_act,\n"
            "        .vec_dot_type             = GGML_TYPE_DT9_ACT,\n"
            "        .nrows                    = 1,\n"
            "    }," + e8ps_cpu_trait,
        ),
        (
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
            "    }," + e8ps_cpu_trait,
        ),
    ]], marker="GGML_TYPE_E8PS")

    # 10. ggml/src/ggml-cpu/ops.cpp
    ops_path = os.path.join(root, "ggml/src/ggml-cpu/ops.cpp")
    with open(ops_path, "r", encoding="utf-8", newline=None) as f:
        ops_src = f.read()
    if "GGML_TYPE_E8PS" in ops_src:
        print(f"  [OK] already patched: {ops_path}")
    else:
        base_type = "GGML_TYPE_DT18S" if "GGML_TYPE_DT18S" in ops_src else "GGML_TYPE_DT4S"
        ops_src = ops_src.replace(f"case {base_type}:", f"case {base_type}:\n        case GGML_TYPE_E8PS:")
        ops_src = ops_src.replace(f"== {base_type}", f"== {base_type} || src0->type == GGML_TYPE_E8PS")
        with open(ops_path, "w", encoding="utf-8", newline="\n") as f:
            f.write(ops_src)
        print(f"  [PATCHED] {ops_path}")

    # 11. ggml/src/ggml-cpu/repack.cpp (supports in-place kernel upgrade if already patched with older v7 kernel)
    rp_file = os.path.join(root, "ggml/src/ggml-cpu/repack.cpp")
    with open(rp_file, "r", encoding="utf-8", newline=None) as f:
        rp_cur = f.read()
    _rp_start = "// ======================= E8PS 8-row Repack (v7, 592 B / 8x256w, 16-byte aligned) ======================="
    _rp_end   = "template <> int repack<block_e8ps, 1, 8>"
    if _rp_start in rp_cur and "E8PS_CB256_M1_PAR" not in rp_cur:
        i0 = rp_cur.index(_rp_start)
        # Find the template <> int repack<block_dt18s or block_e8ps right after ggml_gemm_e8ps_8x1_dt9_act
        i_gemm = rp_cur.index("static void ggml_gemm_e8ps_8x1_dt9_act", i0)
        i_after = rp_cur.index("template <> int repack<", i_gemm)
        rp_cur = rp_cur[:i0] + REPACK_CPP_E8PS.lstrip("\n") + "\n" + rp_cur[i_after:]
        with open(rp_file, "w", encoding="utf-8", newline="\n") as f:
            f.write(rp_cur)
        print(f"  [UPGRADED] {rp_file} (M1_PAR LUT + unrolled acc0..acc7 + prefetch)")
    patch_file(rp_file, [
        [
            (
                "template <> int repack<block_dt18s, 1, 8>(struct ggml_tensor * t, const void * data, size_t data_size) {\n"
                "    return repack_dt18s_to_dt18s_8(t, data, data_size);\n"
                "}",
                REPACK_CPP_E8PS + "\n"
                "template <> int repack<block_dt18s, 1, 8>(struct ggml_tensor * t, const void * data, size_t data_size) {\n"
                "    return repack_dt18s_to_dt18s_8(t, data, data_size);\n"
                "}\n"
                "template <> int repack<block_e8ps, 1, 8>(struct ggml_tensor * t, const void * data, size_t data_size) {\n"
                "    return repack_e8ps_to_e8ps_8(t, data, data_size);\n"
                "}",
            ),
            (
                "template <> int repack<block_dt4s, 1, 8>(struct ggml_tensor * t, const void * data, size_t data_size) {\n"
                "    return repack_dt4s_to_dt4s_8(t, data, data_size);\n"
                "}",
                "template <> int repack<block_dt4s, 1, 8>(struct ggml_tensor * t, const void * data, size_t data_size) {\n"
                "    return repack_dt4s_to_dt4s_8(t, data, data_size);\n"
                "}\n"
                + REPACK_CPP_E8PS + "\n"
                "template <> int repack<block_e8ps, 1, 8>(struct ggml_tensor * t, const void * data, size_t data_size) {\n"
                "    return repack_e8ps_to_e8ps_8(t, data, data_size);\n"
                "}",
            ),
        ],
        [
            (
                "template <> void gemv<block_dt18s, 1, 8, GGML_TYPE_DT9_ACT>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {\n"
                "    ggml_gemv_dt18s_8x1_dt9_act(n, s, bs, vx, vy, nr, nc);\n"
                "}",
                "template <> void gemv<block_dt18s, 1, 8, GGML_TYPE_DT9_ACT>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {\n"
                "    ggml_gemv_dt18s_8x1_dt9_act(n, s, bs, vx, vy, nr, nc);\n"
                "}\n"
                "template <> void gemv<block_e8ps, 1, 8, GGML_TYPE_DT9_ACT>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {\n"
                "    ggml_gemv_e8ps_8x1_dt9_act(n, s, bs, vx, vy, nr, nc);\n"
                "}",
            ),
            (
                "template <> void gemv<block_dt4s, 1, 8, GGML_TYPE_DT9_ACT>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {\n"
                "    ggml_gemv_dt4s_8x1_dt9_act(n, s, bs, vx, vy, nr, nc);\n"
                "}",
                "template <> void gemv<block_dt4s, 1, 8, GGML_TYPE_DT9_ACT>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {\n"
                "    ggml_gemv_dt4s_8x1_dt9_act(n, s, bs, vx, vy, nr, nc);\n"
                "}\n"
                "template <> void gemv<block_e8ps, 1, 8, GGML_TYPE_DT9_ACT>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {\n"
                "    ggml_gemv_e8ps_8x1_dt9_act(n, s, bs, vx, vy, nr, nc);\n"
                "}",
            ),
        ],
        [
            (
                "template <> void gemm<block_dt18s, 1, 8, GGML_TYPE_DT9_ACT>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {\n"
                "    ggml_gemm_dt18s_8x1_dt9_act(n, s, bs, vx, vy, nr, nc);\n"
                "}",
                "template <> void gemm<block_dt18s, 1, 8, GGML_TYPE_DT9_ACT>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {\n"
                "    ggml_gemm_dt18s_8x1_dt9_act(n, s, bs, vx, vy, nr, nc);\n"
                "}\n"
                "template <> void gemm<block_e8ps, 1, 8, GGML_TYPE_DT9_ACT>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {\n"
                "    ggml_gemm_e8ps_8x1_dt9_act(n, s, bs, vx, vy, nr, nc);\n"
                "}",
            ),
            (
                "template <> void gemm<block_dt4s, 1, 8, GGML_TYPE_DT9_ACT>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {\n"
                "    ggml_gemm_dt4s_8x1_dt9_act(n, s, bs, vx, vy, nr, nc);\n"
                "}",
                "template <> void gemm<block_dt4s, 1, 8, GGML_TYPE_DT9_ACT>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {\n"
                "    ggml_gemm_dt4s_8x1_dt9_act(n, s, bs, vx, vy, nr, nc);\n"
                "}\n"
                "template <> void gemm<block_e8ps, 1, 8, GGML_TYPE_DT9_ACT>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {\n"
                "    ggml_gemm_e8ps_8x1_dt9_act(n, s, bs, vx, vy, nr, nc);\n"
                "}",
            ),
        ],
        [
            (
                "    static const ggml::cpu::repack::tensor_traits<block_dt18s, 1, 8, GGML_TYPE_DT9_ACT> dt18s_8x1_dt9_act;",
                "    static const ggml::cpu::repack::tensor_traits<block_dt18s, 1, 8, GGML_TYPE_DT9_ACT> dt18s_8x1_dt9_act;\n"
                "    // instance for E8PS (8-row 8D E8+1/4 Lattice VQ + 16x 4-bit sub-scales)\n"
                "    static const ggml::cpu::repack::tensor_traits<block_e8ps, 1, 8, GGML_TYPE_DT9_ACT> e8ps_8x1_dt9_act;",
            ),
            (
                "    static const ggml::cpu::repack::tensor_traits<block_dt4s, 1, 8, GGML_TYPE_DT9_ACT> dt4s_8x1_dt9_act;",
                "    static const ggml::cpu::repack::tensor_traits<block_dt4s, 1, 8, GGML_TYPE_DT9_ACT> dt4s_8x1_dt9_act;\n"
                "    // instance for E8PS (8-row 8D E8+1/4 Lattice VQ + 16x 4-bit sub-scales)\n"
                "    static const ggml::cpu::repack::tensor_traits<block_e8ps, 1, 8, GGML_TYPE_DT9_ACT> e8ps_8x1_dt9_act;",
            ),
        ],
        [
            (
                "    } else if (cur->type == GGML_TYPE_DT18S) {\n"
                "        if (ggml_cpu_has_avx2()) {\n"
                "            if (cur->ne[1] % 8 == 0) {\n"
                "                return &dt18s_8x1_dt9_act;\n"
                "            }\n"
                "        }",
                "    } else if (cur->type == GGML_TYPE_DT18S) {\n"
                "        if (ggml_cpu_has_avx2()) {\n"
                "            if (cur->ne[1] % 8 == 0) {\n"
                "                return &dt18s_8x1_dt9_act;\n"
                "            }\n"
                "        }\n"
                "    } else if (cur->type == GGML_TYPE_E8PS) {\n"
                "        if (ggml_cpu_has_avx2()) {\n"
                "            if (cur->ne[1] % 8 == 0) {\n"
                "                return &e8ps_8x1_dt9_act;\n"
                "            }\n"
                "        }",
            ),
            (
                "    } else if (cur->type == GGML_TYPE_DT4S) {\n"
                "        if (ggml_cpu_has_avx2()) {\n"
                "            if (cur->ne[1] % 8 == 0) {\n"
                "                return &dt4s_8x1_dt9_act;\n"
                "            }\n"
                "        }",
                "    } else if (cur->type == GGML_TYPE_DT4S) {\n"
                "        if (ggml_cpu_has_avx2()) {\n"
                "            if (cur->ne[1] % 8 == 0) {\n"
                "                return &dt4s_8x1_dt9_act;\n"
                "            }\n"
                "        }\n"
                "    } else if (cur->type == GGML_TYPE_E8PS) {\n"
                "        if (ggml_cpu_has_avx2()) {\n"
                "            if (cur->ne[1] % 8 == 0) {\n"
                "                return &e8ps_8x1_dt9_act;\n"
                "            }\n"
                "        }",
            ),
        ],
    ], marker="GGML_TYPE_E8PS")

    # 12. include/llama.h
    patch_file(os.path.join(root, "include/llama.h"), [[
        (
            "        LLAMA_FTYPE_MOSTLY_DT18S         = 150, // FWHT-256 + 4D Antipodal 32-entry VQ + 16x 4-bit lane scales (1.8125 bpw)",
            "        LLAMA_FTYPE_MOSTLY_DT18S         = 150, // FWHT-256 + 4D Antipodal 32-entry VQ + 16x 4-bit lane scales (1.8125 bpw)\n"
            "        LLAMA_FTYPE_MOSTLY_E8PS          = 151, // FWHT-256 + 8D E8+1/4 Lattice 256-entry VQ + 16x 4-bit sub-scales (2.3125 bpw)",
        ),
        (
            "        LLAMA_FTYPE_MOSTLY_DT4S          = 149, // FWHT-256 + 4D VQ 64-entry + 16x 4-bit lane scales (2.8125 bpw)",
            "        LLAMA_FTYPE_MOSTLY_DT4S          = 149, // FWHT-256 + 4D VQ 64-entry + 16x 4-bit lane scales (2.8125 bpw)\n"
            "        LLAMA_FTYPE_MOSTLY_E8PS          = 151, // FWHT-256 + 8D E8+1/4 Lattice 256-entry VQ + 16x 4-bit sub-scales (2.3125 bpw)",
        ),
    ]], marker="LLAMA_FTYPE_MOSTLY_E8PS")

    # 13. src/llama-model-loader.cpp
    patch_file(os.path.join(root, "src/llama-model-loader.cpp"), [
        [
            (
                '        case LLAMA_FTYPE_MOSTLY_DT18S:     name = LLAMA_FTYPE_PREFIX "DT18S - 1.8125 bpw FWHT-256 4D Antipodal VQ + 16x 4b scales"; break;',
                '        case LLAMA_FTYPE_MOSTLY_DT18S:     name = LLAMA_FTYPE_PREFIX "DT18S - 1.8125 bpw FWHT-256 4D Antipodal VQ + 16x 4b scales"; break;\n'
                '        case LLAMA_FTYPE_MOSTLY_E8PS:      name = LLAMA_FTYPE_PREFIX "E8PS - 2.3125 bpw FWHT-256 8D E8+1/4 Lattice VQ + 16x 4b scales"; break;',
            ),
            (
                '        case LLAMA_FTYPE_MOSTLY_DT4S:      name = LLAMA_FTYPE_PREFIX "DT4S - 2.8125 bpw FWHT-256 4D VQ + 16x 4b scales"; break;',
                '        case LLAMA_FTYPE_MOSTLY_DT4S:      name = LLAMA_FTYPE_PREFIX "DT4S - 2.8125 bpw FWHT-256 4D VQ + 16x 4b scales"; break;\n'
                '        case LLAMA_FTYPE_MOSTLY_E8PS:      name = LLAMA_FTYPE_PREFIX "E8PS - 2.3125 bpw FWHT-256 8D E8+1/4 Lattice VQ + 16x 4b scales"; break;',
            ),
        ],
        [
            (
                "            case GGML_TYPE_DT18S:   ftype = LLAMA_FTYPE_MOSTLY_DT18S;   break;",
                "            case GGML_TYPE_DT18S:   ftype = LLAMA_FTYPE_MOSTLY_DT18S;   break;\n"
                "            case GGML_TYPE_E8PS:    ftype = LLAMA_FTYPE_MOSTLY_E8PS;    break;",
            ),
            (
                "            case GGML_TYPE_DT4S:    ftype = LLAMA_FTYPE_MOSTLY_DT4S;    break;",
                "            case GGML_TYPE_DT4S:    ftype = LLAMA_FTYPE_MOSTLY_DT4S;    break;\n"
                "            case GGML_TYPE_E8PS:    ftype = LLAMA_FTYPE_MOSTLY_E8PS;    break;",
            ),
        ],
    ], marker="LLAMA_FTYPE_MOSTLY_E8PS")

    # 14. src/llama-quant.cpp
    patch_file(os.path.join(root, "src/llama-quant.cpp"), [
        [
            (
                "        case GGML_TYPE_DT18S:  return GGML_TYPE_Q4_0;",
                "        case GGML_TYPE_DT18S:  return GGML_TYPE_Q4_0;\n"
                "        case GGML_TYPE_E8PS:   return GGML_TYPE_Q4_0;",
            ),
            (
                "        case GGML_TYPE_DT4S:   return GGML_TYPE_Q4_0;",
                "        case GGML_TYPE_DT4S:   return GGML_TYPE_Q4_0;\n"
                "        case GGML_TYPE_E8PS:   return GGML_TYPE_Q4_0;",
            ),
        ],
        [
            (
                "|| ftype == LLAMA_FTYPE_MOSTLY_DT18S) {",
                "|| ftype == LLAMA_FTYPE_MOSTLY_DT18S || ftype == LLAMA_FTYPE_MOSTLY_E8PS) {",
            ),
            (
                "|| ftype == LLAMA_FTYPE_MOSTLY_DT4S) {",
                "|| ftype == LLAMA_FTYPE_MOSTLY_DT4S || ftype == LLAMA_FTYPE_MOSTLY_E8PS) {",
            ),
        ],
        [
            (
                "|| ftype == LLAMA_FTYPE_MOSTLY_DT18S) {",
                "|| ftype == LLAMA_FTYPE_MOSTLY_DT18S || ftype == LLAMA_FTYPE_MOSTLY_E8PS) {",
            ),
            (
                "|| ftype == LLAMA_FTYPE_MOSTLY_DT4S) {",
                "|| ftype == LLAMA_FTYPE_MOSTLY_DT4S || ftype == LLAMA_FTYPE_MOSTLY_E8PS) {",
            ),
        ],
        [
            (
                "        case LLAMA_FTYPE_MOSTLY_DT18S:   return GGML_TYPE_DT18S;",
                "        case LLAMA_FTYPE_MOSTLY_DT18S:   return GGML_TYPE_DT18S;\n"
                "        case LLAMA_FTYPE_MOSTLY_E8PS:    return GGML_TYPE_E8PS;",
            ),
            (
                "        case LLAMA_FTYPE_MOSTLY_DT4S:    return GGML_TYPE_DT4S;",
                "        case LLAMA_FTYPE_MOSTLY_DT4S:    return GGML_TYPE_DT4S;\n"
                "        case LLAMA_FTYPE_MOSTLY_E8PS:    return GGML_TYPE_E8PS;",
            ),
        ],
    ], marker="LLAMA_FTYPE_MOSTLY_E8PS")

    # 15. tools/quantize/quantize.cpp
    patch_file(os.path.join(root, "tools/quantize/quantize.cpp"), [[
        (
            '    { "DT18S",    LLAMA_FTYPE_MOSTLY_DT18S,    " 1.8125 bpw FWHT-256 4D Antipodal VQ + 16x 4-bit lane scales", },',
            '    { "DT18S",    LLAMA_FTYPE_MOSTLY_DT18S,    " 1.8125 bpw FWHT-256 4D Antipodal VQ + 16x 4-bit lane scales", },\n'
            '    { "E8PS",     LLAMA_FTYPE_MOSTLY_E8PS,     " 2.3125 bpw FWHT-256 8D E8+1/4 Lattice VQ + 16x 4-bit sub-scales", },',
        ),
        (
            '    { "DT4S",     LLAMA_FTYPE_MOSTLY_DT4S,     " 2.8125 bpw FWHT-256 4D VQ + 16x 4-bit lane scales", },',
            '    { "DT4S",     LLAMA_FTYPE_MOSTLY_DT4S,     " 2.8125 bpw FWHT-256 4D VQ + 16x 4-bit lane scales", },\n'
            '    { "E8PS",     LLAMA_FTYPE_MOSTLY_E8PS,     " 2.3125 bpw FWHT-256 8D E8+1/4 Lattice VQ + 16x 4-bit sub-scales", },',
        ),
    ]], marker="LLAMA_FTYPE_MOSTLY_E8PS")

    # 16. tests/test-quantize-fns.cpp
    patch_file(os.path.join(root, "tests/test-quantize-fns.cpp"), [
        [
            (
                "type == GGML_TYPE_DT4 || type == GGML_TYPE_DT4S || type == GGML_TYPE_DT18S ? MAX_QUANTIZATION_TOTAL_ERROR_TERNARY :",
                "type == GGML_TYPE_DT4 || type == GGML_TYPE_DT4S || type == GGML_TYPE_DT18S || type == GGML_TYPE_E8PS ? MAX_QUANTIZATION_TOTAL_ERROR_TERNARY :",
            ),
            (
                "type == GGML_TYPE_DT4 || type == GGML_TYPE_DT4S ? MAX_QUANTIZATION_TOTAL_ERROR_TERNARY :",
                "type == GGML_TYPE_DT4 || type == GGML_TYPE_DT4S || type == GGML_TYPE_E8PS ? MAX_QUANTIZATION_TOTAL_ERROR_TERNARY :",
            ),
            (
                "type == GGML_TYPE_TQ1_0   ? MAX_QUANTIZATION_TOTAL_ERROR_TERNARY :",
                "type == GGML_TYPE_TQ1_0   ? MAX_QUANTIZATION_TOTAL_ERROR_TERNARY :\n"
                "                type == GGML_TYPE_E8PS    ? MAX_QUANTIZATION_TOTAL_ERROR_2BITS :",
            ),
        ],
        [
            (
                ": type == GGML_TYPE_Q1_0 || type == GGML_TYPE_DT18S",
                ": type == GGML_TYPE_Q1_0 || type == GGML_TYPE_DT18S || type == GGML_TYPE_E8PS",
            ),
            (
                ": type == GGML_TYPE_DT4 || type == GGML_TYPE_DT4S",
                ": type == GGML_TYPE_DT4 || type == GGML_TYPE_DT4S || type == GGML_TYPE_E8PS",
            ),
            (
                ": type == GGML_TYPE_TQ1_0",
                ": type == GGML_TYPE_E8PS ? MAX_DOT_PRODUCT_ERROR_TERNARY\n"
                "                : type == GGML_TYPE_TQ1_0",
            ),
        ],
    ], marker="GGML_TYPE_E8PS")

    print("[apply_e8ps_v7] DONE!")


if __name__ == "__main__":
    main()