// Standalone parity & head-to-head benchmark for GGML_TYPE_H2S (v9.0)
// Tests:
//   1. quantize_row_h2s_ref / quantize_h2s (no imatrix & with imatrix) + dequantize_row_h2s SQNR
//   2. ggml_vec_dot_h2s_dt9_act vs exact float reference (dequant(H2S) . dequant(DT9_ACT))
//   3. Repacked H2S (block_h2sx8 GEMV & GEMM) via ggml_mul_mat vs ggml_vec_dot_h2s_dt9_act
//      for nr = 1, 2, 7, 8, 13
//   4. Optional --bench: head-to-head repacked H2S vs repacked H3S vs repacked Q4_K (GEMV nr=1, GEMM nr=32)

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-quants.h"
#include "ggml-cpu/quants.h"
#include "ggml-cpu/repack.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static float compute_sqnr_db(const std::vector<float> & ref, const std::vector<float> & approx) {
    double sig = 0.0, err = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double r = ref[i];
        double d = r - approx[i];
        sig += r * r;
        err += d * d;
    }
    return (float)(10.0 * std::log10(sig / std::max(err, 1e-30)));
}

static bool run_mul_mat_repacked(
    enum ggml_type wtype,
    const std::vector<uint8_t> & w_bytes,
    const std::vector<float> & x_f32,
    int64_t K, int64_t M, int64_t N,
    int n_threads,
    std::vector<float> & out,
    double * elapsed_ms_out = nullptr,
    int n_iters = 1)
{
    ggml_backend_t backend = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(backend, n_threads);

    struct ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead() * 16 + ggml_graph_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    struct ggml_context * ctx = ggml_init(params);

    struct ggml_tensor * W = ggml_new_tensor_2d(ctx, wtype, K, M);
    struct ggml_tensor * X = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
    struct ggml_tensor * Y = ggml_mul_mat(ctx, W, X);

    ggml_backend_buffer_type_t buft_repack = ggml_backend_cpu_repack_buffer_type();
    ggml_backend_buffer_t buf_w = ggml_backend_buft_alloc_buffer(buft_repack, ggml_nbytes(W));
    ggml_backend_buffer_t buf_x = ggml_backend_alloc_buffer(backend, ggml_nbytes(X));
    ggml_backend_buffer_t buf_y = ggml_backend_alloc_buffer(backend, ggml_nbytes(Y));

    if (!buf_w || !buf_x || !buf_y) {
        fprintf(stderr, "Failed to allocate buffers for type %s\n", ggml_type_name(wtype));
        return false;
    }

    W->buffer = buf_w; W->data = ggml_backend_buffer_get_base(buf_w);
    ggml_backend_buffer_init_tensor(buf_w, W);
    X->buffer = buf_x; X->data = ggml_backend_buffer_get_base(buf_x);
    ggml_backend_buffer_init_tensor(buf_x, X);
    Y->buffer = buf_y; Y->data = ggml_backend_buffer_get_base(buf_y);
    ggml_backend_buffer_init_tensor(buf_y, Y);

    ggml_backend_tensor_set(W, w_bytes.data(), 0, w_bytes.size());
    ggml_backend_tensor_set(X, x_f32.data(), 0, x_f32.size() * sizeof(float));

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, Y);

    // Warmup
    ggml_backend_graph_compute(backend, gf);

    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < n_iters; ++it) {
        ggml_backend_graph_compute(backend, gf);
    }
    auto t1 = std::chrono::steady_clock::now();

    if (elapsed_ms_out) {
        *elapsed_ms_out = std::chrono::duration<double, std::milli>(t1 - t0).count() / n_iters;
    }

    out.resize((size_t)M * N);
    ggml_backend_tensor_get(Y, out.data(), 0, out.size() * sizeof(float));

    ggml_backend_buffer_free(buf_w);
    ggml_backend_buffer_free(buf_x);
    ggml_backend_buffer_free(buf_y);
    ggml_free(ctx);
    ggml_backend_free(backend);
    return true;
}

int main(int argc, char ** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--bench") == 0) do_bench = true;
    }

    printf("=== H2S (GGML_TYPE_H2S = %d) Parity & Verification Suite ===\n", (int)GGML_TYPE_H2S);
    printf("sizeof(block_h2s) = %zu bytes (expected 70, %.4f bpw)\n",
           sizeof(block_h2s), (double)sizeof(block_h2s) * 8.0 / 256.0);
    if (sizeof(block_h2s) != 70) {
        fprintf(stderr, "FAIL: sizeof(block_h2s) != 70\n");
        return 1;
    }

    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    // -------------------------------------------------------------------------
    // Test 1: Quantize / Dequantize SQNR (with and without imatrix)
    // -------------------------------------------------------------------------
    const int64_t K = 1024;
    const int64_t M = 64;
    std::vector<float> W_f32(M * K);
    std::vector<float> imat(K);
    for (int64_t i = 0; i < M * K; ++i) {
        float v = dist(rng);
        if (i % 97 == 0) v *= 4.5f;
        W_f32[i] = v;
    }
    for (int64_t j = 0; j < K; ++j) {
        imat[j] = 0.25f + 2.0f * (float)(j % 16) / 15.0f;
    }

    const size_t row_bytes = ggml_row_size(GGML_TYPE_H2S, K);
    std::vector<uint8_t> W_h2s_no_im(M * row_bytes);
    std::vector<uint8_t> W_h2s_im(M * row_bytes);

    quantize_h2s(W_f32.data(), W_h2s_no_im.data(), M, K, nullptr);
    quantize_h2s(W_f32.data(), W_h2s_im.data(), M, K, imat.data());

    std::vector<float> W_dq_no_im(M * K), W_dq_im(M * K);
    for (int64_t r = 0; r < M; ++r) {
        dequantize_row_h2s((const block_h2s *)(W_h2s_no_im.data() + r * row_bytes), W_dq_no_im.data() + r * K, K);
        dequantize_row_h2s((const block_h2s *)(W_h2s_im.data()    + r * row_bytes), W_dq_im.data()    + r * K, K);
    }

    float sqnr_no_im = compute_sqnr_db(W_f32, W_dq_no_im);
    float sqnr_im    = compute_sqnr_db(W_f32, W_dq_im);

    double wsig = 0.0, werr_no = 0.0, werr_im = 0.0;
    for (int64_t r = 0; r < M; ++r) {
        for (int64_t j = 0; j < K; ++j) {
            double w = imat[j];
            double orig = W_f32[r * K + j];
            double d0 = orig - W_dq_no_im[r * K + j];
            double d1 = orig - W_dq_im[r * K + j];
            wsig    += w * orig * orig;
            werr_no += w * d0 * d0;
            werr_im += w * d1 * d1;
        }
    }
    float wsqnr_no = (float)(10.0 * std::log10(wsig / std::max(werr_no, 1e-30)));
    float wsqnr_im = (float)(10.0 * std::log10(wsig / std::max(werr_im, 1e-30)));

    printf("[Test 1] SQNR (no imatrix): %.2f dB | weighted: %.2f dB\n", sqnr_no_im, wsqnr_no);
    printf("[Test 1] SQNR (GPTQ imat):  %.2f dB | weighted: %.2f dB\n", sqnr_im, wsqnr_im);
    if (sqnr_no_im < 8.5f || wsqnr_im < wsqnr_no) {
        fprintf(stderr, "FAIL: unexpected SQNR (no_im=%.2f, w_no=%.2f, w_im=%.2f)\n",
                sqnr_no_im, wsqnr_no, wsqnr_im);
        return 1;
    }

    // -------------------------------------------------------------------------
    // Test 2: ggml_vec_dot_h2s_dt9_act vs exact float reference
    // -------------------------------------------------------------------------
    const int64_t N_test = 13;
    std::vector<float> X_f32(N_test * K);
    for (auto & v : X_f32) v = dist(rng);

    const size_t act_row_bytes = ggml_row_size(GGML_TYPE_DT9_ACT, K);
    std::vector<uint8_t> X_act(N_test * act_row_bytes);
    for (int64_t n = 0; n < N_test; ++n) {
        quantize_row_dt9_act(X_f32.data() + n * K, X_act.data() + n * act_row_bytes, K);
    }

    double max_abs_err_vdot = 0.0;
    double max_rel_err_vdot = 0.0;
    for (int64_t n = 0; n < N_test; ++n) {
        for (int64_t r = 0; r < M; ++r) {
            float got = 0.0f;
            ggml_vec_dot_h2s_dt9_act(
                (int)K, &got, 0,
                W_h2s_im.data() + r * row_bytes, 0,
                X_act.data() + n * act_row_bytes, 0, 1);

            const block_h2s * wb = (const block_h2s *)(W_h2s_im.data() + r * row_bytes);
            const block_dt9_act * yb = (const block_dt9_act *)(X_act.data() + n * act_row_bytes);
            double ref = 0.0;
            for (int64_t b = 0; b < K / 256; ++b) {
                const float d_base = ggml_fp16_to_fp32(wb[b].d);
                for (int c = 0; c < 8; ++c) {
                    const uint8_t sc4 = (c < 4) ? (wb[b].sc[c] & 0x0F) : (wb[b].sc[c - 4] >> 4);
                    const float dw = d_base * (float)(sc4 + 1);
                    const float dy = yb[b].d[c >> 1];
                    const uint8_t * lo_src = (c < 4) ? wb[b].lo2 : (wb[b].lo2 + 32);
                    const int shift = (c & 3) * 2;
                    const uint8_t * yu = yb[b].yu + c * 32;
                    int32_t dot_q = 0, sum_y = 0;
                    for (int j = 0; j < 32; ++j) {
                        int q = (lo_src[j] >> shift) & 3;
                        int ys = (int)yu[j] - 128;
                        dot_q += q * ys;
                        sum_y += ys;
                    }
                    ref += (double)(dw * dy) * (double)(2 * dot_q - 3 * sum_y);
                }
            }
            double abs_e = std::fabs((double)got - ref);
            double rel_e = abs_e / std::max(std::fabs(ref), 1e-4);
            if (abs_e > max_abs_err_vdot) max_abs_err_vdot = abs_e;
            if (rel_e > max_rel_err_vdot) max_rel_err_vdot = rel_e;
        }
    }
    printf("[Test 2] vec_dot_h2s_dt9_act vs exact ref: max_abs=%.3e, max_rel=%.3e\n",
           max_abs_err_vdot, max_rel_err_vdot);
    if (max_rel_err_vdot > 1e-4) {
        fprintf(stderr, "FAIL: vec_dot_h2s_dt9_act mismatch!\n");
        return 1;
    }

    // -------------------------------------------------------------------------
    // Test 3: Repacked GEMV / GEMM parity via ggml_mul_mat for nr = 1, 2, 7, 8, 13
    // -------------------------------------------------------------------------
    const int nr_cases[] = { 1, 2, 7, 8, 13 };
    for (int nr : nr_cases) {
        std::vector<float> X_sub(X_f32.begin(), X_f32.begin() + nr * K);
        std::vector<float> Y_repack;
        if (!run_mul_mat_repacked(GGML_TYPE_H2S, W_h2s_im, X_sub, K, M, nr, 2, Y_repack)) {
            return 1;
        }

        double max_abs = 0.0, max_rel = 0.0;
        for (int n = 0; n < nr; ++n) {
            for (int r = 0; r < M; ++r) {
                float ref = 0.0f;
                ggml_vec_dot_h2s_dt9_act(
                    (int)K, &ref, 0,
                    W_h2s_im.data() + r * row_bytes, 0,
                    X_act.data() + n * act_row_bytes, 0, 1);
                float got = Y_repack[n * M + r];
                double ae = std::fabs((double)got - (double)ref);
                double re = ae / std::max(std::fabs((double)ref), 1e-4);
                if (ae > max_abs) max_abs = ae;
                if (re > max_rel) max_rel = re;
            }
        }
        printf("[Test 3] Repacked H2S nr=%2d vs vec_dot: max_abs=%.3e, max_rel=%.3e\n",
               nr, max_abs, max_rel);
        if (max_rel > 1e-3) {
            fprintf(stderr, "FAIL: Repacked H2S parity failed for nr=%d!\n", nr);
            return 1;
        }
    }

    printf("ALL H2S PARITY TESTS PASSED!\n");

    if (!do_bench) return 0;

    // -------------------------------------------------------------------------
    // Test 4: Head-to-head benchmark: H2S (2.19 bpw) vs H3S (3.19 bpw) vs Q4_K (4.50 bpw)
    // -------------------------------------------------------------------------
    printf("\n=== Head-to-Head Repacked Benchmark: H2S vs H3S vs Q4_K ===\n");
    struct BenchCfg { int64_t M; int64_t K; int64_t N; int threads; int iters; const char * label; };
    const BenchCfg cfgs[] = {
        { 4096,  4096,  1, 1, 20, "4096x4096  nr= 1 1T" },
        { 4096,  4096,  1, 2, 20, "4096x4096  nr= 1 2T" },
        { 4096,  4096, 32, 1,  8, "4096x4096  nr=32 1T" },
        { 4096,  4096, 32, 2,  8, "4096x4096  nr=32 2T" },
        { 12288, 4096,  1, 2, 12, "12288x4096 nr= 1 2T" },
        { 4096, 12288,  1, 2, 12, "4096x12288 nr= 1 2T" },
    };

    for (const auto & c : cfgs) {
        std::vector<float> Wb(c.M * c.K);
        std::vector<float> Xb(c.N * c.K);
        for (size_t i = 0; i < Wb.size(); ++i) Wb[i] = 0.02f * (float)((int)(i * 2654435761u >> 24) - 128);
        for (size_t i = 0; i < Xb.size(); ++i) Xb[i] = 0.02f * (float)((int)((i + 7) * 2654435761u >> 24) - 128);

        std::vector<uint8_t> W_q4k(c.M * ggml_row_size(GGML_TYPE_Q4_K, c.K));
        std::vector<uint8_t> W_h3s(c.M * ggml_row_size(GGML_TYPE_H3S,  c.K));
        std::vector<uint8_t> W_h2s(c.M * ggml_row_size(GGML_TYPE_H2S,  c.K));

        quantize_q4_K(Wb.data(), W_q4k.data(), c.M, c.K, nullptr);
        quantize_h3s (Wb.data(), W_h3s.data(), c.M, c.K, nullptr);
        quantize_h2s (Wb.data(), W_h2s.data(), c.M, c.K, nullptr);

        std::vector<float> Y_tmp;
        double ms_q4k = 0, ms_h3s = 0, ms_h2s = 0;
        run_mul_mat_repacked(GGML_TYPE_Q4_K, W_q4k, Xb, c.K, c.M, c.N, c.threads, Y_tmp, &ms_q4k, c.iters);
        run_mul_mat_repacked(GGML_TYPE_H3S,  W_h3s, Xb, c.K, c.M, c.N, c.threads, Y_tmp, &ms_h3s, c.iters);
        run_mul_mat_repacked(GGML_TYPE_H2S,  W_h2s, Xb, c.K, c.M, c.N, c.threads, Y_tmp, &ms_h2s, c.iters);

        printf("  %s | Q4_K: %6.3f ms | H3S: %6.3f ms (%.2fx) | H2S: %6.3f ms (%.2fx vs Q4_K, %.2fx vs H3S)\n",
               c.label, ms_q4k, ms_h3s, ms_q4k / ms_h3s, ms_h2s, ms_q4k / ms_h2s, ms_h3s / ms_h2s);
    }

    return 0;
}
