# llama-cpp-dt-quant — Release v9.0

Universal native CPU quantization and inference engine built on `llama.cpp` (`c4b6890`), engineered to break the CPU memory-bandwidth wall across **AVX2-only VPS servers (AMD EPYC / Intel Skylake)**, **AVX-512 (Intel Xeon / AMD Zen 4–5)**, and **ARM64 NEON / Apple Silicon**, with automatic low-RAM loading (`LLAMA_LOAD_MODE_AUTO`).

## What's New in Release v9.0

1. **`GGML_TYPE_H2S = 155` (`2.1875 bpw`, `70 B / 256 weights`, `-51.4%` vs `Q4_K`, `-31.4%` vs `H3S`)**
   - Universal Zero-LUT 2-bit symmetric Hadamard-256 quantization (`q ∈ {0..3}` → `2q - 3 ∈ {-3, -1, +1, +3}`) + `8×4-bit` sub-scales (`d` FP16 + 4 B sub-scales + 64 B packed 2-bit codes).
   - Native Block-32 Cholesky GPTQ (`--imatrix`) using exact `chol(H^{-1})` error feedback.
   - True `8×8`-interleaved repacked kernels (`block_h2sx8 = 560 B`) across AVX-512 VNNI/non-VNNI, Strict AVX2 (`-march=haswell`), ARM64 NEON (`vdotq_s32` + ARMv8.0 fallback), and Scalar.
2. **`GGML_TYPE_H3S = 154` (`3.1875 bpw`, `102 B / 256 weights`, `-29.2%` vs `Q4_K`)**
   - Universal Zero-LUT 3-bit symmetric Hadamard-256 (`2q - 7 ∈ {-7..+7}`) + `8×4-bit` sub-scales + Block-32 Cholesky GPTQ + `8×8`-interleaved repacked kernels (`block_h3sx8 = 816 B`).
3. **Native `SwiGLU Zero-Read Skipping` (`LLAMA_FFN_SPARSE`)**
   - Wired directly into `src/llama-graph.cpp` (`build_ffn`) for single-token SwiGLU decode on `H3S` and `H2S` weights.
   - Zero overhead and zero extra RAM when disabled (`LLAMA_FFN_SPARSE=0`, default).
   - When enabled (e.g., `LLAMA_FFN_SPARSE=0.75`), skips reading inactive columns of `W_up` and `W_down` from RAM via a lazy thread-safe column-packed cache (`block_h3s_col98` / `block_h2s_col66`) scheduled on `llama.cpp`'s native thread pool.
4. **`deepqad_sparse_trainer.py`**
   - PyTorch Quantization-Aware Distillation (QAD) trainer matching `H2S`/`H3S` hardware FWHT-256 + STE fake-quantization, combined with SwiGLU Gate L1/Top-K Sparsity Loss (targeting 75% zero-read) and FP16/BF16 teacher KL distillation.

## Verified Benchmarks

### 1. `H2S` vs `H3S` vs `Q4_K_8x8` — Strict AVX2-Only (`-march=haswell -mno-avx512f`)
*Numerical parity: `ALL H2S PARITY TESTS PASSED!` (`vec_dot max_abs=1.170e-05`, repacked `nr=1..13 max_abs <= 2.289e-05`).*

| Matrix (M×K) | Batch (`nr`) | Threads | `Q4_K_8x8` (4.50 bpw) | `H3S` (3.19 bpw) | `H2S` (2.19 bpw) | `H2S` Speedup vs `Q4_K` |
|---|---:|---:|---:|---:|---:|---:|
| `4096×4096` | 1 | 1T | 0.610 ms | 0.502 ms (1.22×) | **0.349 ms** | **1.75×** |
| `4096×4096` | 1 | 2T | 0.378 ms | 0.334 ms (1.13×) | **0.239 ms** | **1.58×** |
| `4096×4096` | 32 | 1T | 11.658 ms | 9.152 ms (1.27×) | **7.272 ms** | **1.60×** |
| `4096×4096` | 32 | 2T | 5.910 ms | 4.602 ms (1.28×) | **3.681 ms** | **1.61×** |
| `12288×4096` | 1 | 2T | 1.489 ms | 1.394 ms (1.07×) | **0.937 ms** | **1.59×** |
| `4096×12288` | 1 | 2T | 1.174 ms | 0.935 ms (1.26×) | **0.667 ms** | **1.76×** |

### 2. `H2S` vs `H3S` vs `Q4_K_8x8` — Native AVX-512 VNNI
*Numerical parity: `ALL H2S PARITY TESTS PASSED!`*

| Matrix (M×K) | Batch (`nr`) | Threads | `Q4_K_8x8` (4.50 bpw) | `H3S` (3.19 bpw) | `H2S` (2.19 bpw) | `H2S` Speedup vs `Q4_K` |
|---|---:|---:|---:|---:|---:|---:|
| `4096×4096` | 1 | 1T | 0.781 ms | 0.608 ms (1.29×) | **0.387 ms** | **2.02×** |
| `4096×4096` | 1 | 2T | 0.469 ms | 0.360 ms (1.30×) | **0.243 ms** | **1.93×** |
| `4096×4096` | 32 | 1T | 7.344 ms | 6.945 ms (1.06×) | **6.265 ms** | **1.17×** |
| `4096×4096` | 32 | 2T | 3.883 ms | 3.396 ms (1.14×) | **3.112 ms** | **1.25×** |
| `12288×4096` | 1 | 2T | 1.506 ms | 1.355 ms (1.11×) | **0.906 ms** | **1.66×** |
| `4096×12288` | 1 | 2T | 1.050 ms | 0.800 ms (1.31×) | **0.608 ms** | **1.73×** |

### 3. ARM64 NEON Parity (`qemu-aarch64`)
- **ARMv8.2-A DOTPROD (`vdotq_s32`)**: `ALL H2S PARITY TESTS PASSED!` (`vec_dot max_abs=9.821e-06`, repacked `nr=1..13 max_abs <= 2.289e-05`).
- **ARMv8.0 Baseline (no dotprod)**: `ALL H2S PARITY TESTS PASSED!` (`vec_dot max_abs=9.821e-06`, repacked `nr=1..13 max_abs <= 2.289e-05`).

### 4. Full SwiGLU Zero-Read FFN (`4096 → 12288 → 4096`, `nr=1`, 2T)

| FFN Variant | Strict AVX2-Only | AVX2 Speedup | Native AVX-512 VNNI | AVX-512 Speedup |
|---|---:|---:|---:|---:|
| `Q4_K_8x8` Dense (baseline) | 4.122 ms | 1.00× | 4.005 ms | 1.00× |
| `H3S` Dense | 2.936 ms | 1.40× | 3.134 ms | 1.28× |
| `H3S` Zero-Read (65% sparse) | 2.771 ms | 1.49× | 2.574 ms | 1.56× |
| `H3S` Zero-Read (80% sparse) | 2.194 ms | 1.88× | **2.056 ms** | **1.95×** |
| **`H3S` + `H2S_down` Zero-Read (75% sparse)** | **1.865 ms** | **2.21×** | 2.073 ms | 1.93× |

## Quick Start

```bash
# 1. Clone base llama.cpp and apply Release v9.0 patch
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
git checkout c4b6890f8ae6051f1e6be32637de1319fc58fb61
git apply /path/to/llama_dt_v9.0.patch

# 2. Build (AVX-512 / AVX2 / ARM64 auto-detected)
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-quantize llama-bench llama-perplexity llama-cli -j$(nproc)

# 3. Quantize to H2S (2.19 bpw) or H3S (3.19 bpw) with imatrix GPTQ
./build/bin/llama-quantize --allow-requantize --imatrix imatrix.gguf model-Q8_0.gguf model-H2S.gguf H2S
./build/bin/llama-quantize --allow-requantize --imatrix imatrix.gguf model-Q8_0.gguf model-H3S.gguf H3S

# 4. Run inference (dense or with SwiGLU Zero-Read Skipping)
./build/bin/llama-bench -m model-H2S.gguf -p 128 -n 128 -t $(nproc)
LLAMA_FFN_SPARSE=0.75 ./build/bin/llama-bench -m model-H2S.gguf -p 128 -n 128 -t $(nproc)
```
