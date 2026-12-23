# llama-cpp-dt-quant (`T25S` — v7.1)

Native sub-3-bit CPU quantization (**`T25S`**, `GGML_TYPE_T25S = 153`, **2.8125 bpw**) for `llama.cpp` (`ggml`), designed to run 4B–10B dense models and small-active MoEs fast on consumer CPUs (AVX-512 & AVX2 laptops, 8 GB RAM machines, and CPU-only servers).

## What's New in v7.1

- **Full AVX2 SIMD Repacked Kernels (`repack.cpp`)**: Eliminates the silent scalar fallback on AVX2-only CPUs with dedicated `ggml_gemv_t25s_8x1_dt9_act` and 8-column batched `t25s_gemm_panel_avx2<K_BLK>` kernels (**up to 5.53× faster** than un-repacked AVX2).
- **AVX-512 Zero-Alloc GEMM**: Upgraded to `static thread_local` buffers and 2-row × `K_BLK`-col `t25s_gemm_panel_2r_avx512<K_BLK>`.
- **Native MoE Expert Repacking**: 3D MoE expert tensors (`ffn_*_exps` via `GGML_OP_MUL_MAT_ID`) are natively repacked with `t25s_8x1`.
- **Built-in Hadamard-Domain `--imatrix`**: `quantize_t25s` natively supports importance-matrix weighted trellis quantization.
- **Verified Numerical Accuracy**: Bit-exact (`max_abs = 0.0`) on AVX-512 and `max_abs <= 3.81e-6` (`rel_l2 <= 8.79e-8`) on strict AVX2-only (`-DGGML_AVX512=OFF`).

## Format Overview

`T25S` combines a **256-element Fast Walsh-Hadamard Transform (FWHT-256)** with a **2D Circular Bitshift Trellis** and **16× 4-bit sub-block scales** per 256-weight block, yielding **2.8125 bits per weight** (nominal) with hardware-friendly SIMD dequantization and weight repacking.

## Benchmarks

### 1. End-to-End CPU Inference — Intel Core i7-1165G7 (4C/8T Tiger Lake, AVX-512, 32 GB DDR4, Windows 11, Clang 23.1.7)

| Model | Quant | Size | `pp128` (t/s) | `tg128` (t/s) | Perplexity |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **LFM2-8B-A1B** (8.34B / 1.5B active MoE) | **T25S** (RTN) | **2.80 GiB** | **93.10 ± 2.48** (`-t 4`) | **39.41 ± 0.48** (`-t 6`) | 16.44 ± 0.72 (WikiText-2, 20 chunks) |
| **LFM2-8B-A1B** (8.34B / 1.5B active MoE) | Q8_0 | 8.26 GiB | 49.32 ± 1.21 (`-t 4`) | 19.98 ± 0.01 (`-t 6`) | — |
| **Qwen3-4B** (Dense) | **T25S-GPTQ** | **1.70 GiB** | 40.03 ± 0.55 (`-t 4`) | **11.87 ± 0.18** (`-t 4`) | 24.68 ± 1.15 (C4) |
| **Qwen3-4B** (Dense) | Q4_K_M | 2.32 GiB | 50.05 (`-t 4`) | 11.57 (`tg64`, `-t 4`) | 24.08 (C4) |

- **LFM2-8B-A1B-T25S vs Q8_0**: **2.95× smaller**, **1.89× faster prompt**, **1.97× faster generation** (`llama-cli -t 4`: **89.4 t/s** prompt / **42.1 t/s** generation). Recommended flags on 4C/8T laptops: **`-t 6 -tb 4`**.
- **Qwen3-4B-T25S-GPTQ**: **27% smaller** than `Q4_K_M` while matching generation throughput (`llama-cli`: **53.3 t/s** prompt / **14.9 t/s** generation).

### 2. Repacked Kernel Microbenchmarks (`W = [9728 × 2560]`, 2 threads, Xeon 6985P-C)

#### AVX-512 Repacked (`T25S` v7.1 vs `Q4_K`)

| Batch (`M`) | `T25S` v7.1 (ms) | `Q4_K` (ms) | Ratio (`T25S / Q4_K`) |
| ---: | ---: | ---: | ---: |
| 1 | **0.386** | 0.454 | **0.85×** (faster) |
| 8 | **1.444** | — | **0.79×** (faster) |
| 9 | **1.864** | — | **0.86×** (faster) |
| 16 | 2.792 | — | 1.10× |
| 128 | **21.581** | — | **0.98×** |

#### Strict AVX2-Only (`-mno-avx512f`, Repacked v7.1 vs Un-repacked AVX2)

| Batch (`M`) | Un-repacked AVX2 (ms) | Repacked `T25S` v7.1 (ms) | Speedup |
| ---: | ---: | ---: | ---: |
| 1 | 2.567 | **1.781** | **1.44×** |
| 8 | 18.817 | **3.715** | **5.07×** |
| 16 | 39.919 | **7.214** | **5.53×** |
| 128 | 304.795 | **63.078** | **4.83×** |

## Quick Start

### 1. Apply Patch & Build (`llama.cpp`)

```bash
# Apply v7.1 patch via Python patcher
python apply_t25s_v9.py --llama-dir /path/to/llama.cpp

# Configure & build (Clang + Ninja recommended)
cd /path/to/llama.cpp
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-quantize llama-bench llama-cli llama-server llama-perplexity -j 8
```

### 2. Quantize a Model to `T25S`

```bash
# Direct RTN quantization (or add --imatrix imatrix.dat for imatrix-weighted T25S)
./build/bin/llama-quantize --allow-requantize model-Q8_0.gguf model-T25S.gguf T25S 4
```

For dense models (e.g. `Qwen3-4B`, `Qwen3-8B`), use the included GPU Hessian GPTQ exporter (`dt8_gptq_exporter.py --format t25s`) or the turnkey `T25S_v71_Colab_Factory.ipynb` notebook. Always pair non-AWQ Hugging Face weights with a clean non-AWQ base GGUF.

### 3. Run Local Server (Recommended for MoE on 4C/8T Laptops)

```bash
./build/bin/llama-server -m LFM2-8B-A1B-T25S.gguf -t 6 -tb 4 -c 8192 --port 8080
```

## Release Package Contents (`dt_quant_release_v7.1.zip`)

- `llama_dt_v7.1.patch` — Unified git patch against `llama.cpp`
- `apply_t25s_v9.py` — Automated patcher script (synced to v7.1)
- `dt8_gptq_exporter.py` — GPU Hessian GPTQ exporter (`--format t25s`, includes `check_base_gguf_not_awq` guardrail)
- `T25S_v71_Colab_Factory.ipynb` — Turnkey Google Colab GPU pipeline for GPTQ export and validation
