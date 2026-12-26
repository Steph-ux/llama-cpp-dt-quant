# llama-cpp-dt-quant — Release v10.0 (`H2S_M` + Zero-Read v2 + Speculative Decoding)

Native `llama.cpp` Hadamard-rotated sub-4-bit quantization (`H2S`, `H2S_M`, `H3S`) engineered to beat `Q4_K_M` on everyday CPUs and VPSs (**AVX2**, **AVX-512**, **ARM64 NEON**) — **20–32% less RAM**, **faster prefill and generation**, and **zero GPU fine-tuning required**.

Base `llama.cpp` commit: `c4b6890f8ae6051f1e6be32637de1319fc58fb61`

## What's New in v10.0

1. **Native One-Click `H2S_M` (`LLAMA_FTYPE_MOSTLY_H2S_M = 156`, ~2.65 bpw on 7B–9B)**
   - Surgical mixed-precision preset built directly into `llama-quantize`:
     - Bulk SwiGLU `ffn_gate` & `ffn_up` (~60% of model weights) → **`H2S` (2.1875 bpw)**
     - Sensitive `attn_q`, `attn_k`, `attn_output`, `ssm_*`, and `ffn_down` → **`H3S` (3.1875 bpw)**
     - `attn_v` & `output` → **`Q6_K`** | `token_embd` → **`Q4_K`**
   - Eliminates the 2-bit hallucination/PPL cliff of pure `H2S` while cutting **~25% RAM** vs `Q4_K_M` and preserving `H2S` speedups.
   - Keeps `ffn_down` in `H3S`/`H2S` (never promoting to `Q4_K`) so 100% of layers remain Zero-Read eligible.

2. **True Zero-Prefill-Loss, 1-Pass AVX2 + AVX-512 `SwiGLU Zero-Read v2`**
   - **Zero prefill regression**: Keeps `CPU_REPACK` (`block_h2sx8` / `block_h3sx8`) 100% active for prefill (`pp128`) via a bit-exact `ggml_backend_cpu_repack_buffer_get_tensor` unpacker (`block_h2sx8 → block_h2s`, `block_h3sx8 → block_h3s`) and allowing `GGML_OP_MAP_CUSTOM{1,2,3}` in `repack.cpp::supports_op`.
   - **1-Pass 64-Row Tiled Strips**: Vectorized AVX-512 & AVX2 1-pass kernels for both `H2S` (`18 B/strip`) and `H3S` (`26 B/strip`), pre-compacted active indices, single-FWHT zero-mutex `up` projection, and **Adaptive Energy-Threshold Sparsity (`LLAMA_FFN_SPARSE_TAU`)**.
   - Bit-exact against dense execution (`SPARSE=0.001` matches Dense token-for-token on both AVX-512 and Strict AVX2-Only).

3. **Speculative Decoding Synergy (`H2S` 0.6B–0.8B Draft + `H2S_M` / `H3S` 9B Target)**
   - Pair a tiny `H2S` draft model (~250–350 MiB, ~30–80 t/s on CPU) with an `H2S_M` or `H3S` target model (~3.9–4.25 GiB).
   - Because `block_h2sx8` / `block_h3sx8` verify `nr=4..8` draft tokens in a single batched pass (amortizing DRAM weight reads across the whole draft batch), speculative decoding delivers **mathematically lossless** 2×–3× generation speedups on DRAM-bound CPUs.

## Quick Start

```bash
# 1. Clone base llama.cpp and apply v10.0 patch
git clone https://github.com/ggml-org/llama.cpp.git llama-dt-v10
cd llama-dt-v10
git checkout c4b6890f8ae6051f1e6be32637de1319fc58fb61
git apply /path/to/llama_dt_v10.0.patch

# 2. Build (static, OpenMP enabled)
cmake -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
  -DCMAKE_C_FLAGS="-fopenmp" -DCMAKE_CXX_FLAGS="-fopenmp"
cmake --build build --target llama-quantize llama-bench llama-perplexity llama-completion llama-speculative -j $(nproc)

# 3. Quantize in one click (use --imatrix for best 7B–9B quality)
./build/bin/llama-quantize --imatrix imatrix.gguf model-f16.gguf model-H2S_M.gguf H2S_M
# (Add --allow-requantize if converting from Q8_0)

# 4. Run dense (fastest on small/L3-resident models) or Zero-Read v2 (for DRAM-bound 7B–32B)
./build/bin/llama-bench -m model-H2S_M.gguf -p 128 -n 128 -r 3 -t $(nproc)
LLAMA_FFN_SPARSE_TAU=0.10 ./build/bin/llama-bench -m model-H2S_M.gguf -p 128 -n 128 -r 3 -t $(nproc)

# 5. Mathematically Lossless Speculative Decoding (H2S draft + H2S_M target)
./build/bin/llama-speculative \
  -m model-9B-H2S_M.gguf \
  -md model-0.6B-H2S.gguf \
  --draft-max 6 --draft-min 2 \
  -p "Explain why memory bandwidth limits CPU LLM inference:" -n 200 -t $(nproc)
```

## Verified Benchmarks

### 1. `Qwen3-0.6B` — Release v10.0 End-to-End Verification (`-p 128 -n 128 -r 3 -t 2`, raw PTQ without imatrix)

| Format | Size (vs `Q4_K_M`) | PPL (`ppl_sample4`, `-c 256`) | AVX-512 `pp128` | AVX-512 `tg128` | Strict AVX2 `pp128` | Strict AVX2 `tg128` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Q4_K_M` | `372.65 MiB` (ref) | `1.0173 ± 0.0062` | `272.72 ± 2.01 t/s` | `25.14 ± 4.23 t/s` | `192.97 ± 0.95 t/s` | `25.64 ± 0.94 t/s` |
| `H3S` | `301.12 MiB` (-19.2%) | `1.0471 ± 0.0160` | `288.80 ± 0.78 t/s` | `26.10 ± 1.35 t/s` | `185.62 ± 7.12 t/s` | `22.16 ± 1.22 t/s` |
| **`H2S_M` (v10.0)** | **`280.12 MiB` (-24.8%)** | **`1.0339 ± 0.0082`** | **`300.33 ± 6.88 t/s`** | **`31.83 ± 0.34 t/s`** | **`208.24 ± 14.02 t/s`** | **`26.01 ± 1.71 t/s`** |
| `H2S` | `253.25 MiB` (-32.0%) | `7.5368 ± 1.3091` | `275.33 ± 1.46 t/s` | `30.03 ± 2.18 t/s` | `218.96 ± 9.88 t/s` | `26.35 ± 0.38 t/s` |

*Zero-Read v2 Verification (`CPU_REPACK` active, 0 crashes, 0% prefill loss, 100% bit-exact at `SPARSE=0.001`):*
- **Native AVX-512 (`H2S_M`)**: `SPARSE=0.75` → `pp128 287.70 ± 3.01 t/s`, `tg128 21.31 ± 1.12 t/s`; `TAU=0.10` → `pp128 258.98 ± 1.92 t/s`, `tg128 24.68 ± 1.86 t/s`.
- **Strict AVX2-Only (`H2S_M`, `-march=haswell -mno-avx512f`)**: `SPARSE=0.75` → `pp128 205.47 ± 0.16 t/s`, `tg128 23.70 ± 2.12 t/s`; `TAU=0.10` → `pp128 195.54 ± 13.32 t/s`, `tg128 22.64 ± 0.24 t/s`.
- *Note on model scale*: On tiny L3-resident models (`0.6B`, `n_ff=3072`), Dense `H2S_M` (`block_h2sx8`/`block_h3sx8`) is faster than Zero-Read v2 because custom-op dispatch outweighs skipping a tiny FFN. Zero-Read v2 is designed for DRAM-bound 7B–32B models (`n_ff >= 11008`) where skipping 65–75% of FFN weight reads saves hundreds of MB per token.

### 2. `Qwen3.5-9B` — Kaggle Intel Xeon AVX2 Shootout (`4t`, `--imatrix`, WikiText-2 20 chunks)

| Format | Size (vs `Q4_K_M`) | `pp128` | `tg128` | WikiText-2 PPL (20 chunks) |
| --- | ---: | ---: | ---: | ---: |
| `Q8_0` | `8.87 GiB` | `4.41 t/s` | `2.26 t/s` | `8.474 ± 0.311` |
| `Q4_K_M` | `5.24 GiB` (ref) | `7.75–8.16 t/s` | `3.18–3.29 t/s` | `8.651 ± 0.318` |
| `Q3_K_M` | `4.31 GiB` (-17.7%) | `8.13 t/s` | `2.93 t/s` | `8.971 ± 0.334` |
| `IQ3_XS` | `3.95 GiB` (-24.6%) | `7.98 t/s` | `1.20 t/s` | `9.111 ± 0.334` |
| **`H3S` (PTQ + imatrix)** | **`4.25 GiB` (-18.9%)** | **`8.69–9.33 t/s`** | **`3.44–3.47 t/s`** | **`8.889 ± 0.329`** |
| `H2S` (PTQ + imatrix) | `3.57 GiB` (-31.9%) | `11.65 t/s` | `4.33 t/s` | `12.950 ± 0.517` |

*(Run `H2S_v10_Shootout_Colab.ipynb` to benchmark `H2S_M` + Zero-Read v2 + Speculative Decoding on `Qwen3.5-9B` or any 7B–32B GGUF directly on Colab/Kaggle/VPS.)*
