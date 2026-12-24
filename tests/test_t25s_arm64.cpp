#include <arm_neon.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "ggml.h"
#include "ggml-impl.h"
#include "ggml-common.h"
#include "ggml-dt9.h"
#include "ggml-quants.h"
#include "ggml-cpu/quants.h"

// Include exact scalar reference for T25S & FWHT
static void scalar_t25s_gemm_ref(int n, int nr, int nc, const block_t25s * X, const block_dt9_act * Y, float * out) {
    const int nb = n / QK_T25S;
    for (int j = 0; j < nr; ++j) {
        for (int row = 0; row < nc; ++row) {
            float sum = 0.0f;
            for (int l = 0; l < nb; ++l) {
                const block_t25s & x = X[row * nb + l];
                const block_dt9_act & y = Y[j * nb + l];
                const float d_w = GGML_FP16_TO_FP32(x.d);
                float dm[16];
                for (int m = 0; m < 8; ++m) {
                    dm[m]     = d_w * (float)((x.sc[m] & 0x0Fu) + 1u);
                    dm[m + 8] = d_w * (float)((x.sc[m] >> 4)    + 1u);
                }
                const float yd0 = y.d[0] * T25S_SCALE_CONST;
                const float yd1 = y.d[1] * T25S_SCALE_CONST;
                const float yd2 = y.d[2] * T25S_SCALE_CONST;
                const float yd3 = y.d[3] * T25S_SCALE_CONST;
                uint64_t hi_even, hi_odd, rings[8];
                memcpy(&hi_even, x.hi_even, 8);
                memcpy(&hi_odd,  x.hi_odd,  8);
                memcpy(rings,    x.rings,   64);
                for (int m = 0; m < 16; ++m) {
                    const uint64_t r_even = rings[m >> 1];
                    const uint64_t r_odd  = (r_even >> 4) | (r_even << 60);
                    int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                    for (int kk = 0; kk < 4; ++kk) {
                        const int jj = 4 * m + kk;
                        const int b  = jj & 7;
                        const int ee = (int)((r_even >> (8 * b)) & 0x3Fu) | ((int)((hi_even >> jj) & 1ULL) << 6);
                        const int eo = (int)((r_odd  >> (8 * b)) & 0x3Fu) | ((int)((hi_odd  >> jj) & 1ULL) << 6);
                        d0 += (int32_t)T25S_LUT0_I8[ee] * ((int32_t)y.yu[jj +   0] - 128);
                        d1 += (int32_t)T25S_LUT1_I8[ee] * ((int32_t)y.yu[jj +  64] - 128);
                        d2 += (int32_t)T25S_LUT0_I8[eo] * ((int32_t)y.yu[jj + 128] - 128);
                        d3 += (int32_t)T25S_LUT1_I8[eo] * ((int32_t)y.yu[jj + 192] - 128);
                    }
                    sum += dm[m] * (yd0 * (float)d0 + yd1 * (float)d1 + yd2 * (float)d2 + yd3 * (float)d3);
                }
            }
            out[j * nc + row] = sum;
        }
    }
}

// Mirror exact repack.cpp NEON kernels directly to test under qemu-aarch64
struct block_t25sx8_test {
    ggml_half d[8];
    uint8_t   sc[8][8];
    uint8_t   hi_even[8][8];
    uint8_t   hi_odd[8][8];
    uint8_t   rings[8][64];
};

static inline int8x16_t t25s_lut128_neon(const int8x16x4_t lut_lo, const int8x16x4_t lut_hi, const uint8x16_t idx) {
    const uint8x16_t v64 = vdupq_n_u8(64);
    return vorrq_s8(vqtbl4q_s8(lut_lo, idx), vqtbl4q_s8(lut_hi, vsubq_u8(idx, v64)));
}

static inline int32x4_t t25s_dot4_neon(const int8x16_t w, const int8x16_t ys) {
#if defined(__ARM_FEATURE_DOTPROD)
    return vdotq_s32(vdupq_n_s32(0), w, ys);
#else
    const int16x8_t p_lo = vmull_s8(vget_low_s8(w), vget_low_s8(ys));
    const int16x8_t p_hi = vmull_s8(vget_high_s8(w), vget_high_s8(ys));
    return vpaddq_s32(vpaddlq_s16(p_lo), vpaddlq_s16(p_hi));
#endif
}

static inline uint8x16_t t25s_mask16_neon(uint16_t m) {
    const uint8x16_t bytes = vcombine_u8(vdup_n_u8((uint8_t)(m & 0xFFu)), vdup_n_u8((uint8_t)(m >> 8)));
    static const uint8_t bit_arr[16] = {1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128};
    return vandq_u8(vtstq_u8(bytes, vld1q_u8(bit_arr)), vdupq_n_u8(0x40));
}

static inline void t25s_scales_neon(const block_t25sx8_test * tile, int r, float32x4_t vdw[4]) {
    const float32x4_t vd = vdupq_n_f32(GGML_FP16_TO_FP32(tile->d[r]));
    const uint8x8_t raw  = vld1_u8(tile->sc[r]);
    const uint8x8_t lo8  = vadd_u8(vand_u8(raw, vdup_n_u8(0x0F)), vdup_n_u8(1));
    const uint8x8_t hi8  = vadd_u8(vshr_n_u8(raw, 4), vdup_n_u8(1));
    const uint16x8_t lo16 = vmovl_u8(lo8);
    const uint16x8_t hi16 = vmovl_u8(hi8);
    vdw[0] = vmulq_f32(vd, vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16))));
    vdw[1] = vmulq_f32(vd, vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo16))));
    vdw[2] = vmulq_f32(vd, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16))));
    vdw[3] = vmulq_f32(vd, vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi16))));
}

int main() {
    const int n = 1024;
    const int nc = 32;
    const int nr = 17; // tests 8 + 8 + 1 tail + 7/6/5/4/3/2 separately
    const int nb = n / QK_T25S;
    const int ntiles = nc / 8;

    srand(42);
    std::vector<float> W_f32(nc * n), X_f32(nr * n);
    for (auto & v : W_f32) v = ((float)rand() / RAND_MAX - 0.5f) * 2.0f;
    for (auto & v : X_f32) v = ((float)rand() / RAND_MAX - 0.5f) * 2.0f;

    std::vector<block_t25s> W_q(nc * nb);
    for (int r = 0; r < nc; ++r) {
        quantize_row_t25s_ref(W_f32.data() + r * n, W_q.data() + r * nb, n);
    }

    // 1. Test quantize_row_dt9_act (NEON FWHT-256) vs scalar ref
    std::vector<block_dt9_act> Y_neon(nr * nb), Y_ref(nr * nb);
    for (int j = 0; j < nr; ++j) {
        quantize_row_dt9_act(X_f32.data() + j * n, Y_neon.data() + j * nb, n);
        quantize_row_dt9_act_ref(X_f32.data() + j * n, Y_ref.data() + j * nb, n);
    }
    float max_d_err = 0.0f;
    int max_yu_err = 0;
    for (int i = 0; i < nr * nb; ++i) {
        for (int g = 0; g < 4; ++g) {
            float e = fabsf(Y_neon[i].d[g] - Y_ref[i].d[g]);
            if (e > max_d_err) max_d_err = e;
        }
        for (int k = 0; k < 256; ++k) {
            int e = abs((int)Y_neon[i].yu[k] - (int)Y_ref[i].yu[k]);
            if (e > max_yu_err) max_yu_err = e;
        }
    }
    printf("[ARM64 NEON] quantize_row_dt9_act (FWHT-256): max_d_err=%.3e | max_yu_err=%d\n", max_d_err, max_yu_err);
    if (max_d_err > 1e-5f || max_yu_err > 1) return 1;

    // 2. Test ggml_vec_dot_t25s_dt9_act (NEON) vs scalar
    std::vector<float> ref_out(nr * nc, 0.0f);
    scalar_t25s_gemm_ref(n, nr, nc, W_q.data(), Y_neon.data(), ref_out.data());
    float max_dot_err = 0.0f;
    for (int j = 0; j < nr; ++j) {
        for (int r = 0; r < nc; ++r) {
            float got = 0.0f;
            ggml_vec_dot_t25s_dt9_act(n, &got, 0, W_q.data() + r * nb, 0, Y_neon.data() + j * nb, 0, 1);
            float e = fabsf(got - ref_out[j * nc + r]);
            if (e > max_dot_err) max_dot_err = e;
        }
    }
    printf("[ARM64 NEON] ggml_vec_dot_t25s_dt9_act: max_abs=%.3e\n", max_dot_err);
    if (max_dot_err > 1e-4f) return 2;

    // 3. Repack & test NEON 8-row tile GEMV
    std::vector<block_t25sx8_test> T(ntiles * nb);
    for (int t = 0; t < ntiles; ++t) {
        for (int l = 0; l < nb; ++l) {
            block_t25sx8_test & tile = T[t * nb + l];
            for (int r = 0; r < 8; ++r) {
                const block_t25s & w = W_q[(t * 8 + r) * nb + l];
                tile.d[r] = w.d;
                memcpy(tile.sc[r], w.sc, 8);
                memcpy(tile.hi_even[r], w.hi_even, 8);
                memcpy(tile.hi_odd[r], w.hi_odd, 8);
                memcpy(tile.rings[r], w.rings, 64);
            }
        }
    }

    const int8x16x4_t lut0_lo = {{ vld1q_s8(T25S_LUT0_I8 +  0), vld1q_s8(T25S_LUT0_I8 + 16), vld1q_s8(T25S_LUT0_I8 + 32), vld1q_s8(T25S_LUT0_I8 + 48) }};
    const int8x16x4_t lut0_hi = {{ vld1q_s8(T25S_LUT0_I8 + 64), vld1q_s8(T25S_LUT0_I8 + 80), vld1q_s8(T25S_LUT0_I8 + 96), vld1q_s8(T25S_LUT0_I8 +112) }};
    const int8x16x4_t lut1_lo = {{ vld1q_s8(T25S_LUT1_I8 +  0), vld1q_s8(T25S_LUT1_I8 + 16), vld1q_s8(T25S_LUT1_I8 + 32), vld1q_s8(T25S_LUT1_I8 + 48) }};
    const int8x16x4_t lut1_hi = {{ vld1q_s8(T25S_LUT1_I8 + 64), vld1q_s8(T25S_LUT1_I8 + 80), vld1q_s8(T25S_LUT1_I8 + 96), vld1q_s8(T25S_LUT1_I8 +112) }};
    const uint8x16_t m3f = vdupq_n_u8(0x3F);
    const uint8x16_t bias_u8 = vdupq_n_u8(0x80);

    float max_repack_err = 0.0f;
    for (int j = 0; j < nr; ++j) {
        const block_dt9_act * Y = Y_neon.data() + j * nb;
        for (int t = 0; t < ntiles; ++t) {
            float32x4_t vacc[8];
            for (int r = 0; r < 8; ++r) vacc[r] = vdupq_n_f32(0.0f);
            for (int l = 0; l < nb; ++l) {
                const block_t25sx8_test * tile = &T[t * nb + l];
                const float32x4_t yd0 = vdupq_n_f32(Y[l].d[0] * T25S_SCALE_CONST);
                const float32x4_t yd1 = vdupq_n_f32(Y[l].d[1] * T25S_SCALE_CONST);
                const float32x4_t yd2 = vdupq_n_f32(Y[l].d[2] * T25S_SCALE_CONST);
                const float32x4_t yd3 = vdupq_n_f32(Y[l].d[3] * T25S_SCALE_CONST);
                int8x16_t ys0[4], ys1[4], ys2[4], ys3[4];
                for (int q = 0; q < 4; ++q) {
                    const int off = 16 * q;
                    ys0[q] = vreinterpretq_s8_u8(vsubq_u8(vld1q_u8(Y[l].yu + off +   0), bias_u8));
                    ys1[q] = vreinterpretq_s8_u8(vsubq_u8(vld1q_u8(Y[l].yu + off +  64), bias_u8));
                    ys2[q] = vreinterpretq_s8_u8(vsubq_u8(vld1q_u8(Y[l].yu + off + 128), bias_u8));
                    ys3[q] = vreinterpretq_s8_u8(vsubq_u8(vld1q_u8(Y[l].yu + off + 192), bias_u8));
                }
                for (int r = 0; r < 8; ++r) {
                    float32x4_t vdw[4];
                    t25s_scales_neon(tile, r, vdw);
                    uint64_t he64, ho64;
                    memcpy(&he64, tile->hi_even[r], 8);
                    memcpy(&ho64, tile->hi_odd[r],  8);
                    for (int q = 0; q < 4; ++q) {
                        const int off = 16 * q;
                        const uint64x2_t z64  = vld1q_u64((const uint64_t *)(tile->rings[r] + off));
                        const uint64x2_t zr64 = vorrq_u64(vshrq_n_u64(z64, 4), vshlq_n_u64(z64, 60));
                        const uint8x16_t ie   = vorrq_u8(vandq_u8(vreinterpretq_u8_u64(z64),  m3f), t25s_mask16_neon((uint16_t)(he64 >> off)));
                        const uint8x16_t io   = vorrq_u8(vandq_u8(vreinterpretq_u8_u64(zr64), m3f), t25s_mask16_neon((uint16_t)(ho64 >> off)));
                        const int8x16_t w0e = t25s_lut128_neon(lut0_lo, lut0_hi, ie);
                        const int8x16_t w1e = t25s_lut128_neon(lut1_lo, lut1_hi, ie);
                        const int8x16_t w0o = t25s_lut128_neon(lut0_lo, lut0_hi, io);
                        const int8x16_t w1o = t25s_lut128_neon(lut1_lo, lut1_hi, io);
                        float32x4_t vf = vmulq_f32(vcvtq_f32_s32(t25s_dot4_neon(w0e, ys0[q])), yd0);
                        vf = vfmaq_f32(vf, vcvtq_f32_s32(t25s_dot4_neon(w1e, ys1[q])), yd1);
                        vf = vfmaq_f32(vf, vcvtq_f32_s32(t25s_dot4_neon(w0o, ys2[q])), yd2);
                        vf = vfmaq_f32(vf, vcvtq_f32_s32(t25s_dot4_neon(w1o, ys3[q])), yd3);
                        vacc[r] = vfmaq_f32(vacc[r], vdw[q], vf);
                    }
                }
            }
            for (int r = 0; r < 8; ++r) {
                float e = fabsf(vaddvq_f32(vacc[r]) - ref_out[j * nc + t * 8 + r]);
                if (e > max_repack_err) max_repack_err = e;
            }
        }
    }
    printf("[ARM64 NEON] repack 8-row T25S kernel: max_abs=%.3e (DOTPROD=%d)\n",
           max_repack_err,
#if defined(__ARM_FEATURE_DOTPROD)
           1
#else
           0
#endif
    );
    return (max_repack_err <= 1e-4f) ? 0 : 3;
}
