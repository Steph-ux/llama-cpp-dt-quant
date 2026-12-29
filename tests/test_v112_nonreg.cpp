#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-cpu.h"
#include "repack.h"
#include "llama.h"

static void fail(const char * msg) {
    fprintf(stderr, "[FAIL] %s\n", msg);
    std::exit(1);
}

static std::vector<float> make_random_weights(int64_t n, uint32_t seed, bool with_edge_cases, int64_t row_k = 256) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 0.25f);
    std::vector<float> v((size_t)n);
    for (int64_t i = 0; i < n; ++i) v[(size_t)i] = dist(rng);
    if (with_edge_cases && n >= 3 * row_k) {
        // Row 0: all zeros across full row_k
        for (int64_t i = 0; i < row_k; ++i) v[(size_t)i] = 0.0f;
        // Row 1: extreme outliers + tiny values (stresses d_opt [0.5*d_blk, 1.5*d_blk] guardrail)
        for (int64_t i = row_k; i < 2 * row_k; ++i) v[(size_t)i] = 1e-6f * ((i & 1) ? 1.0f : -1.0f);
        v[(size_t)(row_k + 0)]  =  1e4f;
        v[(size_t)(row_k + 44)] = -1e4f;
        // Row 2: subnormal/tiny noise
        for (int64_t i = 2 * row_k; i < 3 * row_k; ++i) v[(size_t)i] = 1e-9f;
    }
    return v;
}

static std::vector<float> run_mul_mat_2d(
    ggml_type wtype, int64_t K, int64_t N, int64_t M,
    const std::vector<uint8_t> & qbytes,
    const std::vector<float> & x,
    bool use_repack, int nth)
{
    ggml_init_params params = { 64 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(params);
    ggml_tensor * W = ggml_new_tensor_2d(ctx, wtype, K, N);
    ggml_tensor * X = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
    ggml_tensor * Y = ggml_mul_mat(ctx, W, X);

    ggml_backend_buffer_type_t w_buft = use_repack ? ggml_backend_cpu_repack_buffer_type() : ggml_backend_cpu_buffer_type();
    ggml_backend_buffer_t w_buf = ggml_backend_buft_alloc_buffer(w_buft, ggml_nbytes(W) + 65536);
    ggml_backend_buffer_t x_buf = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), ggml_nbytes(X) + ggml_nbytes(Y) + 65536);

    W->buffer = w_buf;
    W->data   = ggml_backend_buffer_get_base(w_buf);
    if (w_buf->iface.init_tensor) w_buf->iface.init_tensor(w_buf, W);
    ggml_backend_tensor_set(W, qbytes.data(), 0, qbytes.size());

    // Verify get_tensor round-trip on repacked H2S/H3S/H3S_64 (and partial offset != 0 safety!)
    if (use_repack) {
        std::vector<uint8_t> back(qbytes.size());
        ggml_backend_tensor_get(W, back.data(), 0, back.size());
        if (wtype == GGML_TYPE_H2S || wtype == GGML_TYPE_H3S || wtype == GGML_TYPE_H3S_64) {
            if (std::memcmp(back.data(), qbytes.data(), qbytes.size()) != 0) {
                fail("repack get_tensor round-trip mismatch on H2S/H3S/H3S_64");
            }
        }
        // Partial read with offset != 0 must NOT abort!
        uint8_t partial[16] = {0};
        if (qbytes.size() >= 32) {
            ggml_backend_tensor_get(W, partial, 16, 16);
        }
    }

    char * xbase = (char *)ggml_backend_buffer_get_base(x_buf);
    X->buffer = x_buf; X->data = xbase;
    Y->buffer = x_buf; Y->data = xbase + ((ggml_nbytes(X) + 63) & ~size_t(63));
    std::memcpy(X->data, x.data(), ggml_nbytes(X));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, Y);
    ggml_graph_compute_with_ctx(ctx, gf, nth);

    std::vector<float> out((size_t)(N * M));
    std::memcpy(out.data(), Y->data, ggml_nbytes(Y));

    ggml_backend_buffer_free(w_buf);
    ggml_backend_buffer_free(x_buf);
    ggml_free(ctx);
    return out;
}

static std::vector<float> run_mul_mat_id_3d(
    ggml_type wtype, int64_t K, int64_t N, int64_t E, int64_t Kused, int64_t M,
    const std::vector<uint8_t> & qbytes,
    const std::vector<float> & x,
    const std::vector<int32_t> & ids,
    bool use_repack, int nth)
{
    ggml_init_params params = { 64 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(params);
    ggml_tensor * W   = ggml_new_tensor_3d(ctx, wtype, K, N, E);
    ggml_tensor * X   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, M);
    ggml_tensor * IDS = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, Kused, M);
    ggml_tensor * Y   = ggml_mul_mat_id(ctx, W, X, IDS);

    ggml_backend_buffer_type_t w_buft = use_repack ? ggml_backend_cpu_repack_buffer_type() : ggml_backend_cpu_buffer_type();
    ggml_backend_buffer_t w_buf = ggml_backend_buft_alloc_buffer(w_buft, ggml_nbytes(W) + 65536);
    ggml_backend_buffer_t x_buf = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), ggml_nbytes(X) + ggml_nbytes(IDS) + ggml_nbytes(Y) + 65536);

    W->buffer = w_buf;
    W->data   = ggml_backend_buffer_get_base(w_buf);
    if (w_buf->iface.init_tensor) w_buf->iface.init_tensor(w_buf, W);
    ggml_backend_tensor_set(W, qbytes.data(), 0, qbytes.size());

    char * base = (char *)ggml_backend_buffer_get_base(x_buf);
    size_t off = 0;
    X->buffer = x_buf; X->data = base + off; off += (ggml_nbytes(X) + 63) & ~size_t(63);
    IDS->buffer = x_buf; IDS->data = base + off; off += (ggml_nbytes(IDS) + 63) & ~size_t(63);
    Y->buffer = x_buf; Y->data = base + off;
    std::memcpy(X->data, x.data(), ggml_nbytes(X));
    std::memcpy(IDS->data, ids.data(), ggml_nbytes(IDS));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, Y);
    ggml_graph_compute_with_ctx(ctx, gf, nth);

    std::vector<float> out((size_t)(N * Kused * M));
    std::memcpy(out.data(), Y->data, ggml_nbytes(Y));

    ggml_backend_buffer_free(w_buf);
    ggml_backend_buffer_free(x_buf);
    ggml_free(ctx);
    return out;
}

static float max_diff(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size()) fail("size mismatch");
    float md = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) fail("non-finite output detected!");
        float d = std::fabs(a[i] - b[i]);
        if (d > md) md = d;
    }
    return md;
}

int main(int argc, char ** argv) {
    ggml_backend_load_all();

    // 1. Test Q4_K repacked get_tensor does NOT abort (Guardrail #1a)
    {
        int64_t K = 256, N = 32, M = 3;
        auto wf = make_random_weights(K * N, 101, false);
        auto xf = make_random_weights(K * M, 102, false);
        std::vector<uint8_t> q(ggml_row_size(GGML_TYPE_Q4_K, K) * N);
        ggml_quantize_chunk(GGML_TYPE_Q4_K, wf.data(), q.data(), 0, N, K, nullptr);
        auto y_ref = run_mul_mat_2d(GGML_TYPE_Q4_K, K, N, M, q, xf, false, 4);
        auto y_rep = run_mul_mat_2d(GGML_TYPE_Q4_K, K, N, M, q, xf, true, 4);
        float d = max_diff(y_ref, y_rep);
        if (d > 1e-2f) fail("Q4_K repack mismatch");
        printf("[PASS] Q4_K repack get_tensor (no abort + offset!=0) max_diff=%.6g\n", d);
    }

    // 2. Test H2S, H3S (K=512), and H3S_64 (K=704, K%256!=0!) across M%8!=0 (M=1,3,5,7,13), zeros/outliers, threads 1/4/6
    struct Case { ggml_type t; const char * name; int64_t K; int64_t N; };
    Case cases[] = {
        { GGML_TYPE_H2S,    "H2S",    512, 32 },
        { GGML_TYPE_H3S,    "H3S",    512, 32 },
        { GGML_TYPE_H3S_64, "H3S_64", 704, 32 }, // K % 256 != 0!
    };
    const int64_t Ms[] = { 1, 3, 5, 7, 13 };
    const int ths[] = { 1, 4, 6 };

    for (const auto & c : cases) {
        auto wf = make_random_weights(c.K * c.N, 200 + (uint32_t)c.t, true, c.K);
        std::vector<uint8_t> q(ggml_row_size(c.t, c.K) * c.N);
        ggml_quantize_chunk(c.t, wf.data(), q.data(), 0, c.N, c.K, nullptr);

        for (int64_t M : Ms) {
            auto xf = make_random_weights(c.K * M, 300 + (uint32_t)M, false);
            auto y_norep = run_mul_mat_2d(c.t, c.K, c.N, M, q, xf, false, 1);
            // Row 0 is all zeros -> output for row 0 across all M must be exact 0.0f
            for (int64_t m = 0; m < M; ++m) {
                if (std::fabs(y_norep[(size_t)(m * c.N + 0)]) > 1e-6f) fail("zero row non-zero output");
            }
            for (int nth : ths) {
                auto y_rep = run_mul_mat_2d(c.t, c.K, c.N, M, q, xf, true, nth);
                float d = max_diff(y_norep, y_rep);
                if (d > 5e-3f) {
                    fprintf(stderr, "FAIL %s K=%lld M=%lld nth=%d diff=%g\n", c.name, (long long)c.K, (long long)M, nth, d);
                    fail("2D MUL_MAT repack parity failed");
                }
            }
        }
        printf("[PASS] 2D MUL_MAT %s (K=%lld, M={1,3,5,7,13}, zeros/outliers, threads={1,4,6}, get_tensor round-trip)\n", c.name, (long long)c.K);
    }

    // 3. Test 3D MUL_MAT_ID (H2S, H3S, H3S_64 K=704) with M=1,3,7 (M%8!=0) and threads 1/4/6
    for (const auto & c : cases) {
        int64_t E = 6, Kused = 2;
        auto wf = make_random_weights(c.K * c.N * E, 500 + (uint32_t)c.t, false);
        std::vector<uint8_t> q(ggml_row_size(c.t, c.K) * c.N * E);
        ggml_quantize_chunk(c.t, wf.data(), q.data(), 0, c.N * E, c.K, nullptr);

        for (int64_t M : { (int64_t)1, (int64_t)3, (int64_t)7 }) {
            auto xf = make_random_weights(c.K * M, 600 + (uint32_t)M, false);
            std::vector<int32_t> ids((size_t)(Kused * M));
            for (int64_t m = 0; m < M; ++m) {
                ids[(size_t)(m * Kused + 0)] = (int32_t)(m % E);
                ids[(size_t)(m * Kused + 1)] = (int32_t)((m + 1) % E);
            }
            auto y_norep = run_mul_mat_id_3d(c.t, c.K, c.N, E, Kused, M, q, xf, ids, false, 1);
            for (int nth : ths) {
                auto y_rep = run_mul_mat_id_3d(c.t, c.K, c.N, E, Kused, M, q, xf, ids, true, nth);
                float d = max_diff(y_norep, y_rep);
                if (d > 5e-3f) {
                    fprintf(stderr, "FAIL 3D %s K=%lld M=%lld nth=%d diff=%g\n", c.name, (long long)c.K, (long long)M, nth, d);
                    fail("3D MUL_MAT_ID repack parity failed");
                }
            }
        }
        printf("[PASS] 3D MUL_MAT_ID %s (K=%lld, E=6, Kused=2, M={1,3,7}, threads={1,4,6})\n", c.name, (long long)c.K);
    }

    // 4. Test Model Reload (2x sequential load/free when model path is supplied via argv[1] or LLAMA_TEST_MODEL)
    const char * model_path = (argc > 1) ? argv[1] : std::getenv("LLAMA_TEST_MODEL");
    if (model_path && model_path[0] != '\0') {
        llama_backend_init();
        for (int iter = 0; iter < 2; ++iter) {
            llama_model_params mp = llama_model_default_params();
            llama_model * model = llama_model_load_from_file(model_path, mp);
            if (!model) fail("model reload failed to load GGUF");
            llama_context_params cp = llama_context_default_params();
            cp.n_ctx = 256;
            cp.n_threads = 4;
            cp.n_threads_batch = 4;
            llama_context * lctx = llama_init_from_model(model, cp);
            if (!lctx) fail("model reload failed to create context");
            llama_token bos = llama_vocab_bos(llama_model_get_vocab(model));
            llama_batch batch = llama_batch_get_one(&bos, 1);
            if (llama_decode(lctx, batch) != 0) fail("model reload llama_decode failed");
            const float * logits = llama_get_logits(lctx);
            if (!logits || !std::isfinite(logits[0])) fail("model reload produced non-finite logits");
            llama_free(lctx);
            llama_model_free(model);
        }
        llama_backend_free();
        printf("[PASS] Model reload 2x sequential (%s) OK\n", model_path);
    } else {
        printf("[SKIP] Model reload test (pass GGUF path via argv[1] or LLAMA_TEST_MODEL)\n");
    }
    printf("ALL_V112_NONREG_TESTS=PASS\n");
    return 0;
}
