#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "repack.h"
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <random>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <sys/stat.h>
#include <unistd.h>
#endif

// Internal custom ops exported from src/llama-graph.cpp for v11.3 unit testing
void dt_lmhead_screen_op(struct ggml_tensor * dst, int ith, int nth, void * userdata);
void dt_moe_reglu_up_op(struct ggml_tensor * dst, int ith, int nth, void * userdata);

static void fail(const char * msg) {
    fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
}

static std::vector<float> make_random_weights(int64_t n, uint32_t seed, bool with_edge_cases, int64_t row_k = 256) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 0.5f);
    std::vector<float> w((size_t)n);
    for (int64_t i = 0; i < n; ++i) w[(size_t)i] = dist(rng);
    if (with_edge_cases && n >= row_k * 2) {
        // Row 0: all zeros
        for (int64_t i = 0; i < row_k; ++i) w[(size_t)i] = 0.0f;
        // Row 1: strong outliers mixed with tiny values
        for (int64_t i = 0; i < row_k; ++i) w[(size_t)(row_k + i)] = (i % 37 == 0) ? 18.5f : ((i % 19 == 0) ? -14.25f : 1e-4f);
    }
    return w;
}

static std::vector<float> run_mul_mat_2d(
        ggml_type wtype, int64_t K, int64_t N, int64_t M,
        const std::vector<uint8_t> & qbytes, const std::vector<float> & x,
        bool use_repack, int nth) {
    size_t mem = 64 * 1024 * 1024;
    ggml_init_params ip = { mem, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) fail("ggml_init");

    ggml_tensor * W = ggml_new_tensor_2d(ctx, wtype, K, N);
    ggml_tensor * X = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
    ggml_tensor * Y = ggml_mul_mat(ctx, W, X);

    ggml_backend_buffer_type_t w_buft = use_repack ? ggml_backend_cpu_repack_buffer_type() : ggml_backend_cpu_buffer_type();
    ggml_backend_buffer_t w_buf = ggml_backend_buft_alloc_buffer(w_buft, ggml_nbytes(W) + 4096);
    ggml_backend_buffer_t x_buf = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), ggml_nbytes(X) + ggml_nbytes(Y) + 4096);

    W->buffer = w_buf;
    W->data   = ggml_backend_buffer_get_base(w_buf);
    if (w_buf->iface.init_tensor) w_buf->iface.init_tensor(w_buf, W);
    ggml_backend_tensor_set(W, qbytes.data(), 0, qbytes.size());

    // Also test get_tensor on repacked buffer (offset=0 and offset!=0)
    if (use_repack) {
        std::vector<uint8_t> roundtrip(qbytes.size(), 0);
        ggml_backend_tensor_get(W, roundtrip.data(), 0, roundtrip.size());
        if (wtype == GGML_TYPE_H2S || wtype == GGML_TYPE_H3S || wtype == GGML_TYPE_H3S_64) {
            if (std::memcmp(roundtrip.data(), qbytes.data(), qbytes.size()) != 0) {
                fail("repack get_tensor round-trip mismatch on H2S/H3S/H3S_64");
            }
        }
        uint8_t partial[16] = {};
        if (qbytes.size() > 32) {
            ggml_backend_tensor_get(W, partial, 16, sizeof(partial));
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
        const std::vector<uint8_t> & qbytes, const std::vector<float> & x,
        const std::vector<int32_t> & ids, bool use_repack, int nth,
        const char * tensor_name = nullptr) {
    size_t mem = 64 * 1024 * 1024;
    ggml_init_params ip = { mem, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) fail("ggml_init 3d");

    ggml_tensor * W   = ggml_new_tensor_3d(ctx, wtype, K, N, E);
    if (tensor_name) ggml_set_name(W, tensor_name);
    ggml_tensor * X   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, M);
    ggml_tensor * IDS = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, Kused, M);
    ggml_tensor * Y   = ggml_mul_mat_id(ctx, W, X, IDS);

    ggml_backend_buffer_type_t w_buft = use_repack ? ggml_backend_cpu_repack_buffer_type() : ggml_backend_cpu_buffer_type();
    ggml_backend_buffer_t w_buf = ggml_backend_buft_alloc_buffer(w_buft, ggml_nbytes(W) + 4096);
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

static double cosine_sim(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size()) fail("cosine size mismatch");
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += (double)a[i] * (double)b[i];
        na  += (double)a[i] * (double)a[i];
        nb  += (double)b[i] * (double)b[i];
    }
    return (na > 0.0 && nb > 0.0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 0.0;
}

// ============================================================================
// v11.3 Test A: dt_moe_reglu_up_op (sparse ReGLU zero-skip, decode + prefill)
// ============================================================================
static void test_dt_moe_reglu_up_op() {
    const int64_t n_embd = 512;
    const int64_t n_ff   = 256;
    const int64_t n_exp  = 6;
    const int64_t n_eu   = 2;

    for (ggml_type wtype : { GGML_TYPE_H3S, GGML_TYPE_H2S }) {
        auto wf = make_random_weights(n_embd * n_ff * n_exp, 900 + (uint32_t)wtype, false);
        std::vector<uint8_t> q(ggml_row_size(wtype, n_embd) * n_ff * n_exp);
        ggml_quantize_chunk(wtype, wf.data(), q.data(), 0, n_ff * n_exp, n_embd, nullptr);

        for (int64_t n_tok : { (int64_t)1, (int64_t)3, (int64_t)12 }) {
            auto xf = make_random_weights(n_embd * n_tok, 950 + (uint32_t)n_tok, false);
            std::vector<int32_t> ids((size_t)(n_eu * n_tok));
            for (int64_t m = 0; m < n_tok; ++m) {
                ids[(size_t)(m * n_eu + 0)] = (int32_t)(m % n_exp);
                // Exercise invalid expert ID (-1) on slot (m=0, s=1)
                ids[(size_t)(m * n_eu + 1)] = (m == 0) ? -1 : (int32_t)((m + 2) % n_exp);
            }

            // Sparse gate (~25% positive, ~75% negative/zero)
            std::mt19937 rng(1000 + (uint32_t)n_tok);
            std::uniform_real_distribution<float> u(-3.0f, 1.0f);
            std::vector<float> gate((size_t)(n_ff * n_eu * n_tok));
            for (auto & g : gate) g = u(rng);

            // Reference: dense MUL_MAT_ID (replacing -1 with 0 temporarily, then zeroing invalid slots)
            std::vector<int32_t> ids_valid = ids;
            for (auto & id : ids_valid) if (id < 0) id = 0;
            auto up_dense = run_mul_mat_id_3d(wtype, n_embd, n_ff, n_exp, n_eu, n_tok, q, xf, ids_valid, false, 1);
            std::vector<float> ref((size_t)(n_ff * n_eu * n_tok), 0.0f);
            for (int64_t m = 0; m < n_tok; ++m) {
                for (int64_t s = 0; s < n_eu; ++s) {
                    int32_t e = ids[(size_t)(m * n_eu + s)];
                    for (int64_t j = 0; j < n_ff; ++j) {
                        size_t idx = (size_t)((m * n_eu + s) * n_ff + j);
                        if (e >= 0 && e < n_exp && gate[idx] > 0.0f) {
                            ref[idx] = gate[idx] * up_dense[idx];
                        } else {
                            ref[idx] = 0.0f;
                        }
                    }
                }
            }

            for (int nth : { 1, 4, 6 }) {
                size_t mem = 64 * 1024 * 1024;
                ggml_init_params ip = { mem, nullptr, true };
                ggml_context * ctx = ggml_init(ip);
                ggml_tensor * G   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_ff, n_eu, n_tok);
                ggml_tensor * X   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, 1, n_tok);
                ggml_tensor * UP  = ggml_new_tensor_3d(ctx, wtype, n_embd, n_ff, n_exp);
                ggml_tensor * IDS = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_eu, n_tok);
                ggml_tensor * args[4] = { G, X, UP, IDS };
                ggml_tensor * DST = ggml_custom_4d(ctx, GGML_TYPE_F32, n_ff, n_eu, n_tok, 1, args, 4, dt_moe_reglu_up_op, GGML_N_TASKS_MAX, nullptr);

                size_t tot = ggml_nbytes(G) + ggml_nbytes(X) + ggml_nbytes(UP) + ggml_nbytes(IDS) + ggml_nbytes(DST) + 4096;
                ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), tot);
                char * base = (char *)ggml_backend_buffer_get_base(buf);
                size_t off = 0;
                auto bind = [&](ggml_tensor * t) {
                    t->buffer = buf;
                    t->data = base + off;
                    off += (ggml_nbytes(t) + 63) & ~size_t(63);
                };
                bind(G); bind(X); bind(UP); bind(IDS); bind(DST);
                std::memcpy(G->data, gate.data(), ggml_nbytes(G));
                std::memcpy(X->data, xf.data(), ggml_nbytes(X));
                std::memcpy(UP->data, q.data(), ggml_nbytes(UP));
                std::memcpy(IDS->data, ids.data(), ggml_nbytes(IDS));

                ggml_cgraph * gf = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, DST);
                ggml_graph_compute_with_ctx(ctx, gf, nth);

                std::vector<float> got((size_t)(n_ff * n_eu * n_tok));
                std::memcpy(got.data(), DST->data, ggml_nbytes(DST));

                float d = max_diff(ref, got);
                if (d > 1e-4f) {
                    fprintf(stderr, "FAIL dt_moe_reglu_up_op type=%d n_tok=%lld nth=%d diff=%g\n",
                            (int)wtype, (long long)n_tok, nth, d);
                    fail("dt_moe_reglu_up_op mismatch");
                }
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
            }
        }
    }
    printf("[PASS] dt_moe_reglu_up_op (H3S & H2S, decode n_tok={1,3} + prefill n_tok=12, invalid id=-1, threads={1,4,6})\n");
}

// ============================================================================
// v11.3 Test B: Hardened CM3D disk cache (round-trip, 0700, corrupt header, symlink)
// ============================================================================
static void test_cm3d_disk_cache() {
    namespace fs = std::filesystem;
    std::string cache_dir = "/tmp/test_v113_cm3d_cache_" + std::to_string((unsigned long long)getpid());
    fs::remove_all(cache_dir);
    setenv("LLAMA_DT_COLMAJOR_CACHE", cache_dir.c_str(), 1);

    const int64_t n_ff = 256, n_embd = 256, n_exp = 4, n_eu = 2;
    auto wf = make_random_weights(n_ff * n_embd * n_exp, 1234, false);
    std::vector<uint8_t> q(ggml_row_size(GGML_TYPE_H3S, n_ff) * n_embd * n_exp);
    ggml_quantize_chunk(GGML_TYPE_H3S, wf.data(), q.data(), 0, n_embd * n_exp, n_ff, nullptr);

    // Sparse ReGLU input (~25% non-zero) for decode (n_tok=2) and prefill (n_tok=12)
    auto make_sparse_x = [&](int64_t n_tok, uint32_t seed) {
        auto v = make_random_weights(n_ff * n_tok, seed, false);
        for (size_t i = 0; i < v.size(); ++i) if (i % 4 != 0) v[i] = 0.0f;
        return v;
    };
    auto make_ids = [&](int64_t n_tok) {
        std::vector<int32_t> ids((size_t)(n_eu * n_tok));
        for (int64_t m = 0; m < n_tok; ++m) {
            ids[(size_t)(m * n_eu + 0)] = (int32_t)(m % n_exp);
            ids[(size_t)(m * n_eu + 1)] = (int32_t)((m + 1) % n_exp);
        }
        return ids;
    };

    auto x_dec = make_sparse_x(2, 2001);
    auto ids_dec = make_ids(2);
    auto y_ref_dec = run_mul_mat_id_3d(GGML_TYPE_H3S, n_ff, n_embd, n_exp, n_eu, 2, q, x_dec, ids_dec, false, 4);

    // 1. Cold load -> builds cache with CM3D v1 header in 0700 dir
    auto y_cold_dec = run_mul_mat_id_3d(GGML_TYPE_H3S, n_ff, n_embd, n_exp, n_eu, 2, q, x_dec, ids_dec, true, 4, "blk.0.ffn_down_exps.weight");
    double cos_dec = cosine_sim(y_ref_dec, y_cold_dec);
    if (cos_dec < 0.95) {
        fprintf(stderr, "FAIL CM3D decode cosine_sim=%.6f\n", cos_dec);
        fail("CM3D decode accuracy too low");
    }

#if !defined(_WIN32)
    struct stat dst_st;
    if (lstat(cache_dir.c_str(), &dst_st) != 0 || !S_ISDIR(dst_st.st_mode) || ((dst_st.st_mode & 0777) != 0700)) {
        fail("CM3D cache dir missing or mode != 0700");
    }
#endif

    // Locate the single created .bin cache file and inspect its 24-byte header
    std::string cache_file;
    for (const auto & ent : fs::directory_iterator(cache_dir)) {
        if (ent.path().extension() == ".bin") cache_file = ent.path().string();
    }
    if (cache_file.empty()) fail("CM3D cache file was not created");

    struct cm3d_hdr {
        char magic[4];
        uint32_t version;
        uint64_t hash64;
        uint64_t payload_bytes;
    };
    static_assert(sizeof(cm3d_hdr) == 24, "hdr size");
    {
        uint64_t fsz = (uint64_t)fs::file_size(cache_file);
        if (fsz != sizeof(cm3d_hdr) + (uint64_t)q.size()) fail("CM3D cache file size mismatch");
        FILE * fp = std::fopen(cache_file.c_str(), "rb");
        if (!fp) fail("cannot open CM3D cache file");
        cm3d_hdr h;
        if (std::fread(&h, 1, sizeof(h), fp) != sizeof(h)) fail("short read CM3D hdr");
        std::fclose(fp);
        if (std::memcmp(h.magic, "CM3D", 4) != 0 || h.version != 1u || h.payload_bytes != (uint64_t)q.size()) {
            fail("CM3D cache header invalid");
        }
    }

    // 2. Warm load (bit-exact with cold load) + prefill (n_tok=12)
    auto y_warm_dec = run_mul_mat_id_3d(GGML_TYPE_H3S, n_ff, n_embd, n_exp, n_eu, 2, q, x_dec, ids_dec, true, 4, "blk.0.ffn_down_exps.weight");
    if (max_diff(y_cold_dec, y_warm_dec) != 0.0f) fail("CM3D warm load mismatch vs cold load");

    auto x_pre = make_sparse_x(12, 2002);
    auto ids_pre = make_ids(12);
    auto y_ref_pre = run_mul_mat_id_3d(GGML_TYPE_H3S, n_ff, n_embd, n_exp, n_eu, 12, q, x_pre, ids_pre, false, 4);
    auto y_cm3d_pre = run_mul_mat_id_3d(GGML_TYPE_H3S, n_ff, n_embd, n_exp, n_eu, 12, q, x_pre, ids_pre, true, 4, "blk.0.ffn_down_exps.weight");
    double cos_pre = cosine_sim(y_ref_pre, y_cm3d_pre);
    if (cos_pre < 0.95) {
        fprintf(stderr, "FAIL CM3D prefill cosine_sim=%.6f\n", cos_pre);
        fail("CM3D prefill accuracy too low");
    }

    // 3. Corrupt header tests: bad magic, bad version, bad hash, truncated payload -> must ignore & recompute cleanly!
    auto corrupt_and_verify = [&](const char * label, auto mutator) {
        std::vector<uint8_t> raw((size_t)fs::file_size(cache_file));
        FILE * fp = std::fopen(cache_file.c_str(), "rb");
        if (!fp || std::fread(raw.data(), 1, raw.size(), fp) != raw.size()) fail("read cache for corrupt test");
        std::fclose(fp);
        // Also poison payload bytes so if corrupt cache WERE accepted, output would be garbage!
        for (size_t i = sizeof(cm3d_hdr); i < raw.size(); ++i) raw[i] ^= 0xFFu;
        mutator(raw);
        fp = std::fopen(cache_file.c_str(), "wb");
        if (!fp || std::fwrite(raw.data(), 1, raw.size(), fp) != raw.size()) fail("write corrupt cache");
        std::fclose(fp);

        auto y_rec = run_mul_mat_id_3d(GGML_TYPE_H3S, n_ff, n_embd, n_exp, n_eu, 2, q, x_dec, ids_dec, true, 4, "blk.0.ffn_down_exps.weight");
        if (max_diff(y_cold_dec, y_rec) != 0.0f) {
            fprintf(stderr, "FAIL corrupt cache test [%s]: corrupt payload was not rejected!\n", label);
            fail("corrupt CM3D cache not ignored");
        }
        // Verify repaired header
        FILE * fp2 = std::fopen(cache_file.c_str(), "rb");
        cm3d_hdr h2;
        if (!fp2 || std::fread(&h2, 1, sizeof(h2), fp2) != sizeof(h2)) fail("re-read repaired hdr");
        std::fclose(fp2);
        if (std::memcmp(h2.magic, "CM3D", 4) != 0 || h2.version != 1u) fail("repaired CM3D header invalid");
    };

    corrupt_and_verify("bad_magic", [](std::vector<uint8_t> & raw) { raw[0] = 'X'; raw[1] = 'X'; });
    corrupt_and_verify("bad_version", [](std::vector<uint8_t> & raw) { raw[4] = 99; });
    corrupt_and_verify("bad_hash", [](std::vector<uint8_t> & raw) { raw[8] ^= 0x01; });
    corrupt_and_verify("truncated", [](std::vector<uint8_t> & raw) { raw.resize(raw.size() - 16); });

#if !defined(_WIN32)
    // 4. Symlink test (O_NOFOLLOW): replace cache file with symlink to a poisoned file -> must refuse & replace atomically!
    std::string decoy = cache_dir + "/decoy.bin";
    {
        std::vector<uint8_t> bad(sizeof(cm3d_hdr) + q.size(), 0xAA);
        FILE * fp = std::fopen(decoy.c_str(), "wb");
        std::fwrite(bad.data(), 1, bad.size(), fp);
        std::fclose(fp);
        fs::remove(cache_file);
        if (symlink(decoy.c_str(), cache_file.c_str()) != 0) fail("symlink creation failed");
    }
    auto y_sym = run_mul_mat_id_3d(GGML_TYPE_H3S, n_ff, n_embd, n_exp, n_eu, 2, q, x_dec, ids_dec, true, 4, "blk.0.ffn_down_exps.weight");
    if (max_diff(y_cold_dec, y_sym) != 0.0f) fail("CM3D symlink was not ignored");
#endif

    fs::remove_all(cache_dir);
    unsetenv("LLAMA_DT_COLMAJOR_CACHE");
    printf("[PASS] CM3D disk cache (0700 dir, CM3D v1 header, decode cos=%.4f / prefill cos=%.4f, warm bit-exact, bad magic/ver/hash/trunc/symlink ignored)\n",
           cos_dec, cos_pre);
}

// ============================================================================
// v11.3 Test C: dt_lmhead_screen_op (top-1 recall, NaN safety, same-addr reload)
// ============================================================================
static void test_dt_lmhead_screen_op() {
    const int64_t D = 512;
    const int64_t V = 4096;
    const int64_t M = 4;

    auto run_screen = [&](ggml_type wtype, const void * w_data_ptr, const std::vector<float> & x_f32, int64_t m_rows, int nth) {
        size_t mem = 64 * 1024 * 1024;
        ggml_init_params ip = { mem, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * W = ggml_new_tensor_2d(ctx, wtype, D, V);
        ggml_set_name(W, "output.weight");
        ggml_tensor * X = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, m_rows);
        ggml_tensor * args[2] = { W, X };
        ggml_tensor * DST = ggml_custom_4d(ctx, GGML_TYPE_F32, V, m_rows, 1, 1, args, 2, dt_lmhead_screen_op, GGML_N_TASKS_MAX, nullptr);

        ggml_backend_buffer_t xbuf = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), ggml_nbytes(X) + ggml_nbytes(DST) + 4096);
        char * base = (char *)ggml_backend_buffer_get_base(xbuf);
        W->data = const_cast<void *>(w_data_ptr);
        X->buffer = xbuf; X->data = base;
        DST->buffer = xbuf; DST->data = base + ((ggml_nbytes(X) + 63) & ~size_t(63));
        std::memcpy(X->data, x_f32.data(), ggml_nbytes(X));

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, DST);
        ggml_graph_compute_with_ctx(ctx, gf, nth);

        std::vector<float> out((size_t)(V * m_rows));
        std::memcpy(out.data(), DST->data, ggml_nbytes(DST));
        ggml_backend_buffer_free(xbuf);
        ggml_free(ctx);
        return out;
    };

    // 1. Top-1 recall & exact logit parity on F32 and H3S weights (M=4)
    auto wf = make_random_weights(D * V, 3001, false);
    auto xf = make_random_weights(D * M, 3002, false);
    // Inject clear winners for each m so top-1 is unambiguous and realistic
    const int64_t expected_winners[4] = { 137, 1024, 2913, 3999 };
    for (int64_t m = 0; m < M; ++m) {
        int64_t wrow = expected_winners[m];
        for (int64_t j = 0; j < D; ++j) {
            wf[(size_t)(wrow * D + j)] = 2.0f * xf[(size_t)(m * D + j)];
        }
    }

    // F32 check
    {
        auto y_scr = run_screen(GGML_TYPE_F32, wf.data(), xf, M, 4);
        for (int64_t m = 0; m < M; ++m) {
            // Exact dense dot product for all rows
            int64_t best_r = -1;
            float best_v = -1e30f;
            for (int64_t r = 0; r < V; ++r) {
                float dot = 0.0f;
                for (int64_t j = 0; j < D; ++j) dot += wf[(size_t)(r * D + j)] * xf[(size_t)(m * D + j)];
                if (dot > best_v) { best_v = dot; best_r = r; }
            }
            int64_t scr_r = -1;
            float scr_v = -1e30f;
            for (int64_t r = 0; r < V; ++r) {
                float v = y_scr[(size_t)(m * V + r)];
                if (v > scr_v) { scr_v = v; scr_r = r; }
            }
            if (scr_r != best_r || scr_r != expected_winners[m] || std::fabs(scr_v - best_v) > 1e-3f) {
                fprintf(stderr, "FAIL lm_head F32 m=%lld best=(%lld, %.4f) scr=(%lld, %.4f)\n",
                        (long long)m, (long long)best_r, best_v, (long long)scr_r, scr_v);
                fail("lm_head_screen F32 top-1 recall/value mismatch");
            }
        }
    }

    // H3S check
    {
        std::vector<uint8_t> q(ggml_row_size(GGML_TYPE_H3S, D) * V);
        ggml_quantize_chunk(GGML_TYPE_H3S, wf.data(), q.data(), 0, V, D, nullptr);
        auto y_ref = run_mul_mat_2d(GGML_TYPE_H3S, D, V, M, q, xf, false, 4);
        auto y_scr = run_screen(GGML_TYPE_H3S, q.data(), xf, M, 4);
        for (int64_t m = 0; m < M; ++m) {
            int64_t best_r = -1, scr_r = -1;
            float best_v = -1e30f, scr_v = -1e30f;
            for (int64_t r = 0; r < V; ++r) {
                float vr = y_ref[(size_t)(m * V + r)];
                float vs = y_scr[(size_t)(m * V + r)];
                if (vr > best_v) { best_v = vr; best_r = r; }
                if (vs > scr_v)  { scr_v  = vs; scr_r  = r; }
            }
            if (scr_r != best_r || std::fabs(scr_v - best_v) > 1e-3f) {
                fprintf(stderr, "FAIL lm_head H3S m=%lld best=(%lld, %.4f) scr=(%lld, %.4f)\n",
                        (long long)m, (long long)best_r, best_v, (long long)scr_r, scr_v);
                fail("lm_head_screen H3S top-1 recall/value mismatch");
            }
        }
    }

    // 2. NaN safety test (NaN rows in W + NaN/Inf in X row 1 -> strict weak ordering in nth_element, zero crash!)
    {
        std::vector<float> w_nan = wf;
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        for (int64_t r : { (int64_t)0, (int64_t)17, (int64_t)512, (int64_t)1500, (int64_t)3000 }) {
            w_nan[(size_t)(r * D + 3)] = qnan;
        }
        std::vector<float> x_nan(xf.begin(), xf.begin() + 2 * D);
        x_nan[(size_t)(D + 5)]  = qnan;
        x_nan[(size_t)(D + 12)] = std::numeric_limits<float>::infinity();

        auto y_nan = run_screen(GGML_TYPE_F32, w_nan.data(), x_nan, 2, 4);
        // Row m=0 is finite and must still recover winner expected_winners[0] cleanly!
        int64_t best_r = -1;
        float best_v = -1e30f;
        for (int64_t r = 0; r < V; ++r) {
            float v = y_nan[(size_t)r];
            if (std::isfinite(v) && v > best_v) { best_v = v; best_r = r; }
        }
        if (best_r != expected_winners[0]) {
            fprintf(stderr, "FAIL lm_head NaN test: expected winner %lld, got %lld\n",
                    (long long)expected_winners[0], (long long)best_r);
            fail("lm_head_screen NaN safety failed");
        }
    }

    // 3. Same-address weight overwrite / reload invalidation test (proves pointer-only cache bug is fixed!)
    {
        std::vector<float> w_reuse = make_random_weights(D * V, 4001, false);
        std::vector<float> x1(xf.begin(), xf.begin() + D);
        // Pass 1 at address w_reuse.data(): winner = row 222
        for (int64_t j = 0; j < D; ++j) w_reuse[(size_t)(222 * D + j)] = 3.0f * x1[(size_t)j];
        auto y1 = run_screen(GGML_TYPE_F32, w_reuse.data(), x1, 1, 4);
        int64_t r1 = (int64_t)(std::max_element(y1.begin(), y1.end()) - y1.begin());
        if (r1 != 222) fail("same-address pass 1 wrong winner");

        // Pass 2 at the EXACT SAME ADDRESS w_reuse.data(): invert row 222, make row 3333 winner
        // Also change row 0 to ensure both head/strided hash detect change even if model swapped
        for (int64_t i = 0; i < D * V; ++i) w_reuse[(size_t)i] = -w_reuse[(size_t)i];
        for (int64_t j = 0; j < D; ++j) {
            w_reuse[(size_t)(222 * D + j)]  = -3.0f * x1[(size_t)j];
            w_reuse[(size_t)(3333 * D + j)] =  3.0f * x1[(size_t)j];
        }
        auto y2 = run_screen(GGML_TYPE_F32, w_reuse.data(), x1, 1, 4);
        int64_t r2 = (int64_t)(std::max_element(y2.begin(), y2.end()) - y2.begin());
        if (r2 != 3333) {
            fprintf(stderr, "FAIL same-address reload: expected 3333, got %lld (stale cache!)\n", (long long)r2);
            fail("lm_head_screen stale pointer cache detected");
        }
    }

    printf("[PASS] dt_lmhead_screen_op (F32 & H3S top-1 recall M=4, NaN strict-weak-ordering safety, same-address reload invalidation)\n");
}

int main(int argc, char ** argv) {
    // Enable ReGLU skip mode BEFORE backend init so test_cm3d_disk_cache routes blk.0.ffn_down_exps.weight
    setenv("LLAMA_DT_MOE_REGLU_SKIP", "1", 1);
    setenv("LLAMA_DT_LMHEAD_SCREEN", "1", 1);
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
        { GGML_TYPE_H3S_64, "H3S_64", 704, 32 },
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

    // 4. v11.3: dt_moe_reglu_up_op
    test_dt_moe_reglu_up_op();

    // 5. v11.3: Hardened CM3D disk cache (round-trip + invalid headers + symlink)
    test_cm3d_disk_cache();

    // 6. v11.3: dt_lmhead_screen_op (top-1 recall, NaN safety, same-address reload)
    test_dt_lmhead_screen_op();

    // 7. End-to-end Model Reload 2x sequential with LLAMA_DT_LMHEAD_SCREEN=1
    const char * model_path = (argc > 1) ? argv[1] : std::getenv("LLAMA_TEST_MODEL");
    if (model_path && model_path[0] != '\0') {
        llama_backend_init();
        int32_t first_top1 = -1;
        float first_top1_val = 0.0f;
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
            const llama_vocab * vocab = llama_model_get_vocab(model);
            llama_token bos = llama_vocab_bos(vocab);
            llama_batch batch = llama_batch_get_one(&bos, 1);
            if (llama_decode(lctx, batch) != 0) fail("model reload llama_decode failed");
            const float * logits = llama_get_logits(lctx);
            const int32_t n_vocab = llama_vocab_n_tokens(vocab);
            if (!logits || n_vocab <= 0) fail("model reload missing logits");
            int32_t best_id = -1;
            float best_val = -1e30f;
            for (int32_t i = 0; i < n_vocab; ++i) {
                if (!std::isfinite(logits[i])) fail("model reload produced non-finite logit");
                if (logits[i] > best_val) { best_val = logits[i]; best_id = i; }
            }
            if (iter == 0) {
                first_top1 = best_id;
                first_top1_val = best_val;
            } else if (best_id != first_top1 || std::fabs(best_val - first_top1_val) > 1e-5f) {
                fail("model reload iter 1 != iter 0 with LLAMA_DT_LMHEAD_SCREEN=1");
            }
            llama_free(lctx);
            llama_model_free(model);
        }
        llama_backend_free();
        printf("[PASS] Model reload 2x sequential with LLAMA_DT_LMHEAD_SCREEN=1 (%s, top1=%d, logit=%.4f) OK\n",
               model_path, first_top1, first_top1_val);
    } else {
        printf("[SKIP] Model reload test (pass GGUF path via argv[1] or LLAMA_TEST_MODEL)\n");
    }

    printf("ALL_V113_NONREG_TESTS=PASS\n");
    return 0;
}
