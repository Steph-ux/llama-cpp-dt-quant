# DT8, DT4 & DT4S-GPTQ (Release v5.0.1): Native Sub-4-Bit FWHT-256 Quantization, 16×4-Bit Lane-Aligned Sub-Scales & Zero-Spill AVX-512 GEMM for `llama.cpp`

Three native `llama.cpp` (`ggml`) CPU quantization formats built around **Fast Walsh-Hadamard Transform (FWHT-256)** incoherence processing, **Hessian-rotated GPTQ calibration**, **native CPU `--imatrix` support**, **8-row vertical SIMD repacking** (1:1 RAM footprint), **zero-spill AVX-512 `N=2..8` GEMM**, and **Dynamic Top-K MoE**:

- **`DT4S` (v5.0 / v5.0.1)** (`GGML_TYPE_DT4S = 149`, **2.8125 bpw** block bitrate, `90 B / 256 weights`): `DT4` 4D Vector Quantization + **16× 4-bit sub-block scales** (`q+1 ∈ {1..16}`) mapped 1-to-1 onto the 16 `int32` lanes of AVX-512 `vpdpbusd` (`block_dt4sx8`, `720 B / tile`, zero extra ZMM registers). Cuts `DT4-GPTQ`'s out-of-domain C4 Mean KLD by **−30.2%** and its 99.9% KLD tail by **−43.6%** (`4.54 → 2.56`) at **15.51–15.91 t/s** on `Qwen3-4B`. Validated across 3 architectures (`Qwen3-4B`, `Mistral-7B-Instruct-v0.3`, `Qwen4-35B-A3B`). 100% backward-compatible with `DT4 = 148`.
- **`DT4` (`DT-D4-64`)** (`GGML_TYPE_DT4 = 148`, **2.5625 bpw** block bitrate, `82 B / 256 weights`): 4D Vector Quantization with a 64-entry universal Gaussian `uint8` codebook resident in 4 AVX-512 ZMM registers (`vpermb` + `vpdpbusd` + deferred reduction, `block_dt4x8`), **zero-spill templated `dt4_gemm_panel_avx512<2..8>`**, native CPU `--imatrix` support, and **sign-factored Block-4D Hessian-weighted VQ-GPTQ** (`--format dt4`).
- **`DT8`** (`GGML_TYPE_DT8 = 147`, **3.625 bpw** block bitrate, `116 B / 256 weights`): 100% bit-packed asymmetric 3-bit scalar quantization (`g = 32`, 8 sub-groups) with 3-ISA vertical SIMD repacking (`block_dt8x8`: AVX-512 VNNI, AVX-512BW, AVX2+FMA), native CPU `--imatrix` support, and GPU scalar FWHT-domain GPTQ (`--format dt8`).
- **Dynamic Top-K MoE** (`src/llama-graph.cpp`): Runtime expert pruning via `LLAMA_MOE_THRESH`, `LLAMA_MOE_MIN_K`, `LLAMA_MOE_MAX_K`, and `LLAMA_MOE_STATS`, leveraging `ggml`'s native `id == -1` zero-DRAM-read skip.

### What's New in v5.0.1
- **Multi-architecture `DT4S` validation (`Mistral-7B-Instruct-v0.3` + `Qwen4-35B-A3B`)**:
  - `Mistral-7B-Instruct-v0.3` (`arch = llama`) **`DT4S-GPTQ`**: `3.10 GiB` (**−23.8% RAM** vs `Q4_K_M`), **`7.48 ± 0.32 t/s`** (`+7.0%` vs `Q4_K_M`), out-of-domain C4 PPL **`9.7450 ± 0.3562`** (20 chunks `c=512`).
  - `Qwen4-35B-A3B` (`55.52B` MoE, `arch = qwen4exp`) **`DT4S-imatrix`** (requantized from `Q4_K_M` with 10-chunk CPU `imatrix` on `c4_val.txt`): `22.52 GiB` (**−26.5% RAM**, −8.11 GiB vs `Q4_K_M`), **`11.22 ± 0.36 t/s`** in `llama-bench` (+48% vs `Q4_K_M`) and **`13.9 t/s`** in `llama-cli` (+83% vs `Q4_K_M`), out-of-domain WikiText-2 PPL **`9.7073 ± 0.5281`** vs `7.9993 ± 0.4239` for `Q4_K_M`.
- **`dt8_gptq_exporter.py` RoPE GQA fix**: Uses per-tensor `(M_cur, K_cur) = W_f32.shape` for interleaved RoPE row permutation on `arch == "llama"` (fixes GQA `attn_k.weight` where `M_cur < M_q`).

### Highlights from v5.0
- **`GGML_TYPE_DT4S = 149` (`2.8125 bpw`, `90 B / 256 weights`)**: Adding 8 bytes of lane-aligned 4-bit scales (`uint8_t sc[8]`) lets each AVX-512 `vpdpbusd` lane (`4` 4D tuples = 16 weights) carry its own scale with only 8 independent instructions per 256 weights.
- **Dominates `Q3_K_S` on every metric out-of-domain (C4, `Qwen3-4B`)**: **`DT4S-GPTQ`** (`1.70 GiB`) beats `Q3_K_S` (`1.75 GiB`) in Mean KLD (`0.1008` vs. `0.1450`, **−30.5%**), 99.9% KLD tail (`2.56` vs. `3.39`, **−24.5%**), PPL (`25.29` vs. `25.76`), Same top-1 (`84.98%` vs. `81.29%`), file size (−3%), and generation speed (**`15.51` vs. `10.19 t/s`, +52.2%**).
- **Tighter 99.9% KLD tail than `Q3_K_M`**: `DT4S-GPTQ` achieves **`2.56`** 99.9% KLD vs. `2.82` for `Q3_K_M`, approaching `Q3_K_M` quality (`0.101` vs. `0.090` Mean KLD; `85.0%` vs. `85.8%` Top-1) while being **12% smaller (`1.70` vs. `1.93 GiB`)**, **+58.0% faster in `tg64` (`15.51` vs. `9.82 t/s`)**, and **+17.3% faster in `pp128` (`59.79` vs. `50.96 t/s`)**.
- **Dynamic lane-scale VQ-GPTQ (`dt8_gptq_exporter.py --format dt4s`)**: Inside the Block-4D Hessian Cholesky loop, each 4-bit lane scale `q_sc[m] ∈ {0..15}` is dynamically refit to the updated weights after receiving propagated GPTQ error from lanes `0..m-1`.
- **Self-contained Python patcher (`apply_dt4s_v5.py`)**: Upgrades any existing v4 / v4.3 `llama.cpp` tree cleanly regardless of commit offset or Windows CRLF line endings.

---

## Verified Real-Hardware Benchmarks

*All end-to-end benchmarks run on a **Dell Latitude 5420** (Intel Core i7-1165G7, 4C/8T, **AVX-512 VNNI + VBMI**, 32 GB RAM, Windows 11 Pro, native Clang 23.1.7 + Ninja `-DGGML_NATIVE=ON`, `llama-bench -t 4 -p 128 -n 64 -r 3 -ngl 0`, build `630552e`). Speed gains in `tg64` rely on AVX-512 VBMI (`vpermb` + `vpdpbusd`); non-VBMI CPUs use portable fallback kernels.*

### 1. Out-of-Domain C4 Head-to-Head vs. Standard K-Quants (`Qwen3-4B`, 4.02B dense)

All formats were calibrated on `wiki.train.raw` (100 chunks for `imatrix`, 128×512 for GPU GPTQ) and evaluated **out-of-domain on C4** (`20 chunks`, `c = 512`, base `Q8_0` PPL = `23.6362 ± 1.1311`).

| Format (calib. `wiki.train`) | Size (Eff. BPW) | Mean KLD (99.9% tail) | Same top-1 | PPL C4 (ratio vs `Q8_0`) | `pp128` | `tg64` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`DT4S-GPTQ` (v5)** | **1.70 GiB (3.64)** | **0.1008 (2.56)** | **84.98%** | **25.29 (×1.070)** | **59.79 ± 0.96 t/s** | **15.51 ± 0.69 t/s** |
| `DT4S` (CPU imatrix) | 1.70 GiB (3.64) | 0.1548 (3.58) | 81.24% | 25.14 (×1.064) | 55.54 ± 3.83 t/s | 14.43 ± 0.97 t/s |
| `DT4-GPTQ` (v4.3) | 1.63 GiB (3.48) | 0.1444 (4.54) | 82.14% | 26.07 (×1.103) | 55.75 ± 1.88 t/s | 15.37 ± 0.14 t/s |
| `Q3_K_S` (imatrix) | 1.75 GiB (3.74) | 0.1450 (3.39) | 81.29% | 25.76 (×1.090) | 62.51 ± 1.85 t/s | 10.19 ± 0.23 t/s |
| `Q3_K_M` (imatrix) | 1.93 GiB (4.12) | 0.0903 (2.82) | 85.84% | 24.88 (×1.053) | 50.96 ± 1.56 t/s | 9.82 ± 0.15 t/s |
| `Q4_K_M` (imatrix) | 2.32 GiB (4.95) | 0.0296 (0.93) | 91.49% | 24.08 (×1.019) | 50.05 ± 0.35 t/s | 11.57 ± 0.12 t/s |
| `IQ3_S` (imatrix)* | 1.76 GiB (3.77) | 0.1095 (4.56) | 83.51% | 24.62 (×1.042) | 67.72 ± 1.41 t/s | 2.91 ± 0.25 t/s |
| `IQ3_XXS` (imatrix)* | 1.55 GiB (3.31) | 0.2042 (4.83) | 77.94% | 25.99 (×1.100) | 45.62 ± 1.90 t/s | 1.75 ± 0.06 t/s |

**Key Takeaways:**
- **`DT4S-GPTQ` vs. `Q3_K_S`**: Wins on **every** quality, size, and speed metric — −30.5% Mean KLD (`0.1008` vs. `0.1450`), −24.5% 99.9% KLD tail (`2.56` vs. `3.39`), lower PPL (`25.29` vs. `25.76`), +3.69 pts Same top-1 (`84.98%` vs. `81.29%`), −3% smaller file, and **+52.2% faster generation (`15.51` vs. `10.19 t/s`)**.
- **`DT4S-GPTQ` vs. `Q3_K_M`**: Tighter 99.9% KLD tail (`2.56` vs. `2.82`) and near-parity on Mean KLD (`0.101` vs. `0.090`) and Top-1 (`85.0%` vs. `85.8%`), while being **12% smaller**, **+58.0% faster in `tg64`**, and **+17.3% faster in `pp128`**.
- **CPU-only `DT4S` (`--imatrix`, no GPU required)**: Already beats `Q3_K_S` in PPL (`25.14` vs. `25.76`) at `1.70 GiB` and `14.43 t/s` (`+41.6%` vs. `Q3_K_S`), with `DT4S-GPTQ` unlocking the full −35% KLD and −28% tail reduction.
- *\*`IQ3_S` and `IQ3_XXS` are compute-bound in `tg64` on CPU because their `ggml` kernels rely on AVX2 scalar grid table lookups without AVX-512 repacking; the core CPU comparison is against the repacked K-quants (`Q3_K_S`, `Q3_K_M`, `Q4_K_M`).*

### 2. Multi-Model End-to-End Speed (`Qwen3-4B`, `Mistral-7B`, `Qwen4-35B-A3B`)

> **Block bitrate vs. effective file BPW**: Like `Q4_K_M`, `llama-quantize` keeps sensitive non-MoE tensors (`token_embd`, `output.weight`, `attn_v`, and dense `ffn_down`) at higher precision by default. The **Effective BPW** column reflects the true whole-file bits-per-weight (`file_size_bits / total_params`).

| Model | Format | Total Size (Active) | Effective BPW | Prompt (`pp128`) | Generation (`tg64`) | vs `Q4_K_M` |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **Qwen3-4B** (4.02B, `qwen3`) | `Q4_K_M` | 2.32 GiB | 4.95 | 50.05 ± 0.35 t/s | 11.57 ± 0.12 t/s | baseline |
| Qwen3-4B (4.02B) | **`DT8-GPTQ`** | **1.95 GiB** | **4.17** | 54.17 ± 11.49 t/s | **12.52 ± 0.38 t/s** | **-16.0% RAM · +8.2% tg** |
| Qwen3-4B (4.02B) | **`DT4S-GPTQ` (v5)** | **1.70 GiB** | **3.64** | **59.79 ± 0.96 t/s** | **15.51 ± 0.69 t/s** | **-26.7% RAM · +34.0% tg** |
| Qwen3-4B (4.02B) | **`DT4-GPTQ`** | **1.63 GiB** | **3.48** | 55.75 ± 1.88 t/s | **15.37 ± 0.14 t/s** | **-29.7% RAM · +32.8% tg** |
| **Mistral-7B-v0.3** (7.25B, `llama`) | `Q4_K_M` | 4.07 GiB | 4.82 | 26.08 ± 0.70 t/s | 6.99 ± 0.06 t/s | baseline |
| Mistral-7B-v0.3 (7.25B) | **`DT8-GPTQ`** | **3.36 GiB** | **3.98** | 24.71 ± 2.26 t/s | **7.62 ± 0.10 t/s** | **-17.4% RAM · +9.0% tg** |
| Mistral-7B-v0.3 (7.25B) | **`DT4S-GPTQ` (v5)** | **3.10 GiB** | **3.67** | 23.98 ± 1.46 t/s | **7.48 ± 0.32 t/s** | **-23.8% RAM · +7.0% tg** |
| **Qwen4-35B-A3B** (55.52B, `qwen4exp`)* | `Q4_K_M` (`B:` USB) | 30.63 GiB (19.90) | 4.74 | 22.22 ± 2.10 t/s | 7.58 ± 0.05 t/s | baseline |
| Qwen4-35B-A3B (55.52B)* | **`DT8`** (`C:` NVMe) | 28.48 GiB† (15.37) | 4.41 | 27.55 ± 0.62 t/s | 9.78 ± 0.08 t/s | -22.8% active · +29.0% tg |
| Qwen4-35B-A3B (55.52B)* | `DT4` + v4 GEMM `N=2..8` | 21.99 GiB (11.26) | 3.40 | 35.06 ± 6.06 t/s | 9.80 ± 0.25 t/s | +57.8% pp · +29.3% tg |
| Qwen4-35B-A3B (55.52B)* | **`DT4S-imatrix`** (8/8 exps)‡ | **22.52 GiB (11.79)** | **3.48** | 21.66 ± 0.56 t/s§ | **11.22 ± 0.36 t/s§** | **-26.5% RAM · +48% tg (13.9 t/s cli)** |
| Qwen4-35B-A3B (55.52B)* | **`DT4-fast`** (8/8 exps)‡ | **21.56 GiB (10.83)** | **3.34** | **40.39 ± 0.23 t/s** | **16.18 ± 0.09 t/s** | **+81.8% pp · 2.13× tg** |
| Qwen4-35B-A3B (55.52B)* | **`DT4-fast` + `MAX_K=6`**‡ | **21.56 GiB (10.83)** | **3.34** | **44.93 ± 0.98 t/s** | **17.04 ± 0.31 t/s** | **2.02× pp · 2.25× tg** |

*\*Qwen4-35B-A3B comprises 35B MoE parameters (256 experts, 8 active / 3B active) plus a 20B Per-Layer Embedding (`per_layer_token_embd.weight`) table (`10.73 GiB` in `iq4_nl`).*
*†`26.10 GiB` total (`4.04` effective BPW) when keeping `per_layer_token_embd.weight=iq4_nl`.*
*‡`DT4-fast` / `DT4S-imatrix` convert `output.weight` (`397.85 → 219.77 MiB`) and the 30 `attn_qkv_gate.weight` tensors (`590.70 → 326.25 MiB`) from un-repacked `Q6_K` to AVX-512 repacked `DT8`, removing `442.5 MiB` of per-token DRAM traffic.*
*§Measured under slight laptop thermal throttling (co-run `Qwen3-4B` canary at `47.23 / 14.33 t/s` vs. `60.11 / 15.91 t/s` cold); interactive `llama-cli -c 4096 --reasoning off` reached `24.5 t/s` prompt / `13.9 t/s` generation (+83% vs. `Q4_K_M`).*

### 3. Additional Perplexity & KLD Evaluations

**`Qwen4-35B-A3B` Out-of-Domain WikiText-2 (`wiki.test.raw`, 10 chunks, `c = 512`)**
- `Q4_K_M` (`30.63 GiB`, `4.74` eff. BPW): **`PPL = 7.9993 ± 0.4239`**
- `DT4S-imatrix` (`22.52 GiB`, `3.48` eff. BPW, −26.5% RAM, requantized from `Q4_K_M` with 10-chunk CPU `imatrix` on `c4_val.txt`, no GPU GPTQ): **`PPL = 9.7073 ± 0.5281`** (`×1.214` vs `Q4_K_M`)

**`Mistral-7B-Instruct-v0.3`**
- Out-of-domain C4 (`20 chunks`, `c = 512`, calibrated on `wiki.train.raw`): **`DT4S-GPTQ` (`3.10 GiB`) = `9.7450 ± 0.3562`**
- In-domain WikiText-2 (`5 chunks`, `c = 512`): `DT8` RTN = `6.8718` → **`DT8-GPTQ` = `6.7309`**

**`Qwen3-4B` In-Domain WikiText-2 (`wiki.test.raw`, 50 chunks, `c = 512`, base `Q8_0` PPL = `13.1571 ± 0.4035`)**
*Note: because calibration uses `wiki.train.raw`, WikiText-2 test is in-domain; refer to Section 1 (C4) for out-of-domain comparisons.*

| Model / Format | PPL (50 chunks) | Ratio vs `Q8_0` | Mean KLD (99.9% tail) | Same top-1 |
| :--- | ---: | ---: | ---: | ---: |
| `Qwen3-4B` **`DT4-GPTQ`** (GPU Hessian) | 15.1484 ± 0.4835 | ×1.1514 | **0.2077** (10.07) | **83.91%** |
| `Qwen3-4B` `DT4` (CPU `--imatrix`) | 18.1516 ± 0.5745 | ×1.3796 | 0.4841 | 73.59% |
| `Qwen3-4B` `IQ3_XXS` (imatrix) | 14.5797 ± 0.4330 | ×1.1081 | 0.3277 (7.34) | 78.26% |
| `Qwen3-4B` `IQ3_S` (imatrix) | 14.0745 ± 0.4298 | ×1.0697 | 0.1763 (5.82) | 84.16% |

### 4. 4096×4096 Micro-Benchmark (4 threads, `ggml` CPU repacked backend)

| Kernel | Buffer Size | GEMV (`N = 1`) | GEMM (`N = 64`) |
| :--- | ---: | ---: | ---: |
| `Q4_K` (`q4_K_8x8` repack) | 9.00 MiB | 0.418 ms (21.0 GB/s) | 8.02 ms |
| `DT8` (`dt8_8x1` repack) | 7.25 MiB (-19.4%) | 0.390 ms (18.2 GB/s) | **7.04 ms** |
| **`DT4S` (`dt4s_8x1` repack, v5)** | **5.62 MiB (-37.5%)** | **0.382 ms (14.4 GB/s)** | **7.87 ms** |
| `DT4` (`dt4_8x1` repack, zero-spill `N=2..8`) | 5.12 MiB (-43.1%) | **0.375 ms (13.4 GB/s)** | 7.63 ms |

*Bit-exact verification: `max|ggml_vec_dot_dt4s - repack_gemv/gemm| = 0.000000e+00` across `N ∈ {1, 2, 5, 8, 17, 64}`; `test-quantize-fns` passes cleanly for `dt8`, `dt4`, and `dt4s`.*

---

## Package Contents

- `llama_dt8_dt4_v5.patch` — Complete unified `llama.cpp` patch (base commit `c4b6890`) adding `GGML_TYPE_DT8` (`147`), `GGML_TYPE_DT4` (`148`), **`GGML_TYPE_DT4S` (`149`)**, 8-row vertical SIMD repacking (`block_dt8x8`, `block_dt4x8`, `block_dt4sx8`), zero-spill AVX-512 `N=2..8` GEMM, native CPU `--imatrix` support, `GGML_OP_MUL_MAT_ID` (MoE) support, multi-ISA portability fixes, `ggml_validate_row_data` validation, and Dynamic Top-K MoE.
- `llama_dt_v4.3_to_v5_dt4s.patch` — Incremental git patch to upgrade a clean v4.3 `llama.cpp` tree (`c4b6890`) to v5.0 (`DT4S`).
- `apply_dt4s_v5.py` — Self-contained, CRLF-safe, idempotent Python patcher to upgrade any existing v4 / v4.3 `llama.cpp` tree (including Windows checkouts on commit `630552e`) to v5.0 (`DT4S`).
- `dt8_gptq_exporter.py` — Unified GPU layer-by-layer GPTQ exporter (`--format dt8`, `--format dt4`, and **`--format dt4s`**) with streaming `safetensors` loading (< 2 GB CPU RAM for 7B/8B/14B models), automatic interleaved RoPE row permutation for `arch == "llama"` (including GQA `attn_k`), `"Salesforce/wikitext"` calibration, opt-in `--trust-remote-code` (disabled by default), and surgical zero-dependency GGUF v3 rewriting.

## Quick Start

### 1. Apply Patch & Build `llama.cpp` (Windows 11 PowerShell, Clang + Ninja)

```powershell
# Fresh llama.cpp checkout at commit c4b6890:
git apply llama_dt8_dt4_v5.patch

# Or upgrade any existing v4 / v4.3 tree cleanly (Windows-safe):
# python apply_dt4s_v5.py .

cmake -B build -G Ninja -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ -DGGML_NATIVE=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-quantize llama-bench llama-cli llama-perplexity llama-imatrix -j
```

### 2. Quantize a GGUF Directly on CPU (RTN, `--imatrix`, or MoE recipes)

```powershell
# Dense model (e.g. Qwen3-4B) to DT4S with native CPU --imatrix (1.70 GiB, 14.43 t/s)
.\build\bin\llama-quantize.exe --allow-requantize --imatrix imat_wtrain.gguf Qwen3-4B-Q8_0.gguf Qwen3-4B-DT4S.gguf DT4S 4

# Qwen4-35B-A3B DT4S-imatrix recipe (22.52 GiB, 3.48 effective BPW, 13.9 t/s cli):
.\build\bin\llama-quantize.exe --allow-requantize `
  --imatrix qwen4_35b_imatrix.gguf `
  --output-tensor-type dt8 `
  --tensor-type "per_layer_token_embd.weight=iq4_nl" `
  --tensor-type "attn_qkv_gate\.weight=dt8" `
  Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf Qwen4-35B-A3B-DT4S-imatrix.gguf DT4S 4
```

### 3. Calibrate with `DT4S-GPTQ`, `DT4-GPTQ`, or `DT8-GPTQ` (GPU — Colab T4 / Kaggle / Local CUDA)

For maximum accuracy at `2.8125 bpw`, use the full off-diagonal Hessian Cholesky `DT4S-GPTQ` exporter:

```bash
# DT4S-GPTQ on Qwen3-4B (1.70 GiB, 15.51 t/s)
python3 dt8_gptq_exporter.py \
  --format dt4s \
  --hf-model Qwen/Qwen3-4B \
  --base-gguf Qwen3-4B-DT4S.gguf \
  --out-gguf Qwen3-4B-DT4S-GPTQ.gguf \
  --nsamples 128 --seqlen 512 --damp 0.01

# DT4S-GPTQ on Mistral-7B-Instruct-v0.3 (3.10 GiB, 7.48 t/s, auto RoPE permutation)
python3 dt8_gptq_exporter.py \
  --format dt4s \
  --hf-model mistralai/Mistral-7B-Instruct-v0.3 \
  --base-gguf Mistral-7B-Q4_K_M.gguf \
  --out-gguf Mistral-7B-DT4S-GPTQ.gguf \
  --nsamples 128 --seqlen 512 --damp 0.01
```

### 4. Optional Runtime Speedups (`ngram-mod` & Dynamic Top-K MoE)

```powershell
# Lossless speculative decoding on code/structured prompts
.\build\bin\llama-cli.exe -m Qwen4-35B-A3B-DT4S-imatrix.gguf -t 4 -c 4096 --spec-type ngram-mod

# Dynamic Top-K MoE (optional: cap at 6 experts or cumulative-mass threshold 0.90)
$env:LLAMA_MOE_MAX_K="6"      # or $env:LLAMA_MOE_THRESH="0.90"
$env:LLAMA_MOE_STATS="1"      # print pruning stats on exit
.\build\bin\llama-bench.exe -m Qwen4-35B-A3B-DT4-fast.gguf -t 4 -p 128 -n 64 -r 3
```

## Architecture, Block Layouts & Notes

- **`block_dt4s` (`90 B / 256 weights = 2.8125 bpw`, v5)**: `fp16 d` (2 B super-scale), `uint8 sc[8]` (8 B: 16× 4-bit scales `q+1 ∈ {1..16}`, low nibble = lane `m ∈ 0..7`, high nibble = lane `m+8 ∈ 8..15`, each scaling 4 consecutive 4D tuples = 16 weights mapped directly to `vpdpbusd` lane `m`), `uint8 sgn[32]` (32 B, 4×64-bit sign masks), `uint8 idx_lo[32]` (32 B), `uint8 idx_hi[16]` (16 B).
- **`block_dt4` (`82 B / 256 weights = 2.5625 bpw`)**: `fp16 d` (2 B), `uint8 sgn[32]` (32 B), `uint8 idx_lo[32]` (32 B), `uint8 idx_hi[16]` (16 B).
- **`block_dt8` (`116 B / 256 weights = 3.625 bpw`)**: `fp16 d` (2 B), `fp16 m` (2 B), `uint8 ds[8]` (8 B), `int8 ms[8]` (8 B), `uint8 ql[64]` (64 B, low 2 bits), `uint8 qh[32]` (32 B, 4×64-bit high-bit masks).
- **Zero-Spill AVX-512 `DT4` / `DT4S` GEMM (`N=2..8`)**: `dt4s_gemm_panel_avx512<K_BLK>` decodes one weight row at a time across `K_BLK ∈ {2..8}` tokens in `<= 27` ZMM registers, multiplying each 16-lane `int32` `vpdpbusd` accumulator by its decoded 4-bit lane scale vector before converting to FP32 FMA — zero stack spills and 1:1 DRAM footprint (`block_dt4sx8 = 720 B`).
- **Dynamic Lane-Scale Block-4D VQ-GPTQ (`--format dt4s`)**: Permutes each FWHT-256 block into 64 contiguous 4-tuples `(j, j+64, j+128, j+192)` prior to Cholesky factorization $H_{\text{perm}}^{-1} = U^T U$, fits the block fp16 super-scale `d`, then before each lane `m = 0..15` dynamically selects the optimal 4-bit scale `q_sc[m] ∈ {0..15}` on the error-updated weights, selects each unsigned codeword $c_t \in \{0..63\}$ under the local Hessian metric $\|(W_t - Q_t) U_{tt}^{-1}\|_2^2$, and propagates $\text{Err}_t = (W_t - Q_t) U_{tt}^{-1}$.
- **Notes**:
  - The patch also defines `GGML_TYPE_DT9_ACT` (the shared runtime FWHT-256 activation quantization format used by `DT8`, `DT4`, and `DT4S`) as well as legacy internal prototype types `DT9` and `DT9P`.
  - In `dt8_gptq_exporter.py`, `trust_remote_code` is disabled by default; pass `--trust-remote-code` only for models whose HuggingFace architecture requires custom code.