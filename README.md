# DT8, DT4S & D4PS32-GPTQ (Release v6.0.1): Native Sub-3-Bit Lattice & FWHT-256 Quantization with AVX-512 VBMI+VNNI Kernels for `llama.cpp`

Native `llama.cpp` (`ggml`) CPU quantization formats built around **Fast Walsh-Hadamard Transform (FWHT-256)** incoherence processing, **shifted 4D $D_4 + \frac{1}{4}$ lattice vector quantization**, **Hessian-rotated GPTQ calibration**, **native CPU `--imatrix` support**, **8-row vertical SIMD repacking** (1:1 RAM footprint), **zero-spill AVX-512 `N=2..8` GEMM**, and **Dynamic Top-K MoE**:

- **`D4PS32` (v6.0 — NEW)** (`GGML_TYPE_D4PS32 = 152`, **2.5625 bpw** block bitrate, `82 B / 256 weights`): Shifted 4D **$D_4 + \frac{1}{4}$ lattice** with **32 exact permutation-symmetric shapes** ($\|a\|^2 \le 9.0$) + **16× 4-bit lane-aligned sub-scales** (`q+1 ∈ {1..16}`). 100% register-resident AVX-512 VBMI+VNNI kernel (`4 vpermb + 4 vpdpbusd` per 256 weights) using zero-GPR-stall `_cvtu64_mask64` / `_kxor_mask64` sign decoding. On `Qwen3-4B` (`1.63 GiB`), `D4PS32-GPTQ` cuts WikiText-2 PPL to **`22.7173`** (vs `20.9514` BF16, beating `E8PS` `24.1882` and `D4PS16` `25.1685`), **beats `DT4S-GPTQ` in prompt processing (`39.51` vs `38.41 t/s` `pp128`)**, and runs at **`11.75 t/s` `tg128`** (`12.3 t/s` in `llama-cli`) — **2.31× faster** than 8D `E8PS`.
- **`DT4S` (v5.0 / v5.0.1)** (`GGML_TYPE_DT4S = 149`, **2.8125 bpw** block bitrate, `90 B / 256 weights`): `DT4` 4D Vector Quantization + 16× 4-bit lane-aligned sub-scales (`block_dt4sx8`, `720 B / tile`). Cuts `DT4-GPTQ`'s out-of-domain C4 Mean KLD by **−30.2%** and its 99.9% KLD tail by **−43.6%** (`4.54 → 2.56`) at **15.51–15.91 t/s** on `Qwen3-4B`. Validated across `Qwen3-4B`, `Mistral-7B-Instruct-v0.3`, and `Qwen4-35B-A3B`.
- **`DT4` (`DT-D4-64`)** (`GGML_TYPE_DT4 = 148`, **2.5625 bpw**, `82 B / 256 weights`): 4D Gaussian VQ (64-entry codebook in 4 ZMM registers) with zero-spill templated `dt4_gemm_panel_avx512<2..8>`.
- **`DT8`** (`GGML_TYPE_DT8 = 147`, **3.625 bpw**, `116 B / 256 weights`): Bit-packed asymmetric 3-bit scalar quantization (`g = 32`, 8 sub-groups) with 3-ISA vertical SIMD repacking (AVX-512 VNNI, AVX-512BW, AVX2+FMA).
- **Research Sub-2.5-Bit Formats** (included in patch for ablation & comparison): `DT18S` (`150`, `1.8125 bpw`) and `E8PS` (`151`, `2.3125 bpw`, 8D $E_8$ lattice).
- **Dynamic Top-K MoE** (`src/llama-graph.cpp`): Runtime expert pruning via `LLAMA_MOE_THRESH`, `LLAMA_MOE_MIN_K`, `LLAMA_MOE_MAX_K`, and `LLAMA_MOE_STATS`, leveraging `ggml`'s native `id == -1` zero-DRAM-read skip.

### What's New in v6.0 / v6.0.1
- **`GGML_TYPE_D4PS32 = 152` (`2.5625 bpw`, `82 B / 256 weights`)**: Combines a 32-shape shifted 4D $D_4 + \frac{1}{4}$ lattice (5-bit shape index + 4-bit sign = 9 bits per 4D tuple, zero 6-bit unpacking overhead) with 16× 4-bit lane-aligned sub-scales in the exact same `82 B` footprint as `DT4`.
- **Zero-GPR-stall `_kxor_mask64` AVX-512 kernel (`repack.cpp`)**: Eliminates the `ZMM → k → GPR → k` Port-5 bottleneck (`6 kmovq` removed per row), pushing `D4PS32` to **#1 fastest GEMV (`0.361 ms` on Xeon 4T `4096×4096`)** and **`39.51 ± 0.28 t/s` `pp128` / `11.75 ± 0.10 t/s` `tg128`** on Tiger Lake (`45.8 t/s` prompt / `12.3 t/s` gen in `llama-cli`).
- **Bit-exact `dt8_gptq_exporter.py --format d4ps32`**: Full Hessian-rotated Block-4D GPTQ exporter with strided `(j, j+64, j+128, j+192)` packing verified at `max_abs_diff = 0.000e+00` against C `dequantize_row_d4ps32`.
- **v6.0.1 — Native CPU `--imatrix` Block-4D Cholesky GPTQ for `D4PS32` (`ggml-quants.c`)**: Replaces the `v6.0` RTN-only `quantize_d4ps32` path with full per-block Cholesky `U` + 4D GPTQ error propagation + spatial `imatrix`-weighted least-squares scale refit. Cuts weighted quantization MSE by **−21.6%** in C++ unit tests and drops **`Qwen4-35B-A3B` WikiText-2 PPL (10 chunks, `c=512`) from `11.8323` (RTN) → `10.4316 ± 0.5711`** (`21.63 GiB` surgical hybrid, `3.35` eff. BPW, `−1.40` PPL; `27.69` `pp128` / `9.99` `tg64` warm, vs `28.90` / `14.55 t/s` on the `21.56 GiB` all-D4PS32 layout).
- **Unified single-file patch (`llama_dt_v6.0.1.patch`) + Windows-safe auto-upgrader (`apply_d4ps32_v8.py`)**: Clean `git apply` on fresh `llama.cpp` (`c4b6890`), or idempotent in-place upgrade on existing Windows/Linux trees with auto-detection of `dt4s_`/`dt_` helper names, `ggml_validate_row_data`, and multi-version `test-quantize-fns.cpp` support.

---

## Verified Real-Hardware Benchmarks

*All end-to-end benchmarks run on a **Dell Latitude 5420** (Intel Core i7-1165G7, 4C/8T, **AVX-512 VNNI + VBMI**, 32 GB RAM, Windows 11 Pro, native Clang 23.1.7 + Ninja `-DGGML_NATIVE=ON`, `-t 4 -ngl 0`, build `630552e`). Speed gains rely on AVX-512 VBMI (`vpermb` + `vpdpbusd`); non-VBMI CPUs use portable fallback kernels.*

### 1. v6.0 `D4PS32-GPTQ` vs `DT4S-GPTQ` & Sub-3-Bit Lattice Shootout (`Qwen3-4B`, 4.02B dense)

**Equal-Thermal Side-by-Side `llama-bench` (`-t 4 -p 128 -n 128`, post-`_kxor_mask64`):**

| Format | Block BPW | File Size | `pp128` (t/s) | `tg128` (t/s) | `llama-cli` (`--reasoning-budget 0`) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`D4PS32-GPTQ` (v6.0)** | **2.5625** | **1.63 GiB** | **39.51 ± 0.28** | **11.75 ± 0.10** | **45.8 t/s prompt · 12.3 t/s gen** |
| `DT4S-GPTQ` (v5.0) | 2.8125 | 1.70 GiB | 38.41 ± 0.67 | 12.76 ± 0.15 | — |
| `E8PS` (8D lattice, ref.) | 2.3125 | 1.55 GiB | 34.64 ± 2.16 | 5.09 ± 0.62 | — |

**Sub-3-Bit Architecture Shootout on `Qwen3-4B` (Colab T4, GPTQ 64×512, 0 distillation, 20 WikiText-2 chunks):**

| Format | Lattice / Codebook | Block BPW | Bytes / 256w | WT2 PPL (20 chunks) | vs BF16 (`20.9514`) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `BF16` (baseline) | Full precision | 16.0000 | 512 B | 20.9514 | ×1.000 |
| **`D4PS32` (v6.0)** | **4D $D_4+\frac{1}{4}$, 32 shapes + 16×4b scales** | **2.5625** | **82 B** | **22.7173** | **×1.084** |
| `E8PS` (16e) | 8D $E_8$, 16 shapes + 16×4b scales | 2.3125 | 74 B | 24.1882 | ×1.154 |
| `D4PS16` | 4D $D_4+\frac{1}{4}$, 16 shapes + 16×4b scales | 2.3125 | 74 B | 25.1685 | ×1.201 |
| `E8P` (8D) | 8D $E_8$, no lane scales | 2.0625 | 66 B | 25.4966 | ×1.217 |
| `DT18S-GPTQ` | 4D ultra-low-bit + 16×4b scales | 1.8125 | 58 B | 29.5590 | ×1.411 |

### 2. Out-of-Domain C4 Head-to-Head vs. Standard K-Quants (`Qwen3-4B`, 4.02B dense)

All formats calibrated on `wiki.train.raw` (100 chunks for `imatrix`, 128×512 for GPU GPTQ) and evaluated **out-of-domain on C4** (`20 chunks`, `c = 512`, base `Q8_0` PPL = `23.6362 ± 1.1311`, `llama-bench -t 4 -p 128 -n 64 -r 3`).

| Format (calib. `wiki.train`) | Size (Eff. BPW) | Mean KLD (99.9% tail) | Same top-1 | PPL C4 (ratio vs `Q8_0`) | `pp128` | `tg64` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`DT4S-GPTQ` (v5)** | **1.70 GiB (3.64)** | **0.1008 (2.56)** | **84.98%** | **25.29 (×1.070)** | **59.79 ± 0.96 t/s** | **15.51 ± 0.69 t/s** |
| `DT4S` (CPU imatrix) | 1.70 GiB (3.64) | 0.1548 (3.58) | 81.24% | 25.14 (×1.064) | 55.54 ± 3.83 t/s | 14.43 ± 0.97 t/s |
| **`D4PS32-GPTQ` (v6.0)**† | **1.63 GiB (3.48)** | — | — | **25.96 (×1.098)** | **39.51 ± 0.28 t/s**† | **11.75 ± 0.10 t/s**† |
| `DT4-GPTQ` (v4.3) | 1.63 GiB (3.48) | 0.1444 (4.54) | 82.14% | 26.07 (×1.103) | 55.75 ± 1.88 t/s | 15.37 ± 0.14 t/s |
| `Q3_K_S` (imatrix) | 1.75 GiB (3.74) | 0.1450 (3.39) | 81.29% | 25.76 (×1.090) | 62.51 ± 1.85 t/s | 10.19 ± 0.23 t/s |
| `Q3_K_M` (imatrix) | 1.93 GiB (4.12) | 0.0903 (2.82) | 85.84% | 24.88 (×1.053) | 50.96 ± 1.56 t/s | 9.82 ± 0.15 t/s |
| `Q4_K_M` (imatrix) | 2.32 GiB (4.95) | 0.0296 (0.93) | 91.49% | 24.08 (×1.019) | 50.05 ± 0.35 t/s | 11.57 ± 0.12 t/s |
| `IQ3_S` (imatrix)* | 1.76 GiB (3.77) | 0.1095 (4.56) | 83.51% | 24.62 (×1.042) | 67.72 ± 1.41 t/s | 2.91 ± 0.25 t/s |
| `IQ3_XXS` (imatrix)* | 1.55 GiB (3.31) | 0.2042 (4.83) | 77.94% | 25.99 (×1.100) | 45.62 ± 1.90 t/s | 1.75 ± 0.06 t/s |

*†`D4PS32-GPTQ` was calibrated with 64×512 samples and benchmarked at `tg128` under warm equal-thermal conditions (co-run `DT4S-GPTQ` = `38.41` `pp128` / `12.76` `tg128`).*
*\*`IQ3_S` and `IQ3_XXS` rely on scalar grid table lookups without AVX-512 repacking on CPU; the core CPU comparison is against repacked K-quants (`Q3_K_S`, `Q3_K_M`, `Q4_K_M`).*

### 3. Multi-Model End-to-End Speed (`Qwen3-4B`, `Mistral-7B`, `Qwen4-35B-A3B`)

> **Block bitrate vs. effective file BPW**: Like `Q4_K_M`, `llama-quantize` keeps sensitive non-MoE tensors (`token_embd`, `output.weight`, `attn_v`, and dense `ffn_down`) at higher precision by default. The **Effective BPW** column reflects true whole-file bits-per-weight (`file_size_bits / total_params`).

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
| Qwen4-35B-A3B (55.52B)* | **`D4PS32` (v6.0, RTN)**‡ | **21.56 GiB (10.83)** | **3.34** | **28.90 ± 2.40 t/s** | **14.55 ± 1.43 t/s** | **-29.6% RAM · 1.92× tg (WT2 PPL 11.83)** |
| Qwen4-35B-A3B (55.52B)* | **`D4PS32-imatrix` (v6.0.1, surgical)**‡ | **21.63 GiB (10.90)** | **3.35** | **27.69 ± 0.93 t/s** | **9.99 ± 1.08 t/s**§ | **-29.4% RAM · +31.8% tg · WT2 PPL 10.43** |
| Qwen4-35B-A3B (55.52B)* | **`DT4-fast`** (8/8 exps)‡ | **21.56 GiB (10.83)** | **3.34** | **40.39 ± 0.23 t/s** | **16.18 ± 0.09 t/s** | **+81.8% pp · 2.13× tg** |
| Qwen4-35B-A3B (55.52B)* | **`DT4-fast` + `MAX_K=6`**‡ | **21.56 GiB (10.83)** | **3.34** | **44.93 ± 0.98 t/s** | **17.04 ± 0.31 t/s** | **2.02× pp · 2.25× tg** |

*\*Qwen4-35B-A3B comprises 35B MoE parameters (256 experts, 8 active) plus a 20B Per-Layer Embedding table (`10.73 GiB` in `iq4_nl`).*
*†`26.10 GiB` total when keeping `per_layer_token_embd.weight=iq4_nl`.*
*‡`DT4-fast` / `DT4S-imatrix` convert `output.weight` and `attn_qkv_gate.weight` from un-repacked `Q6_K` to AVX-512 repacked `DT8`.*
*§Measured under slight laptop thermal throttling; interactive `llama-cli -c 4096 --reasoning off` reached `24.5 t/s` prompt / `13.9 t/s` generation (+83% vs. `Q4_K_M`).*

### 4. 4096×4096 Repacked Micro-Benchmark (4 threads, Xeon 6985P-C, post-`_kxor_mask64`)

| Kernel | Buffer Size | GEMV (`N = 1`) | GEMM (`N = 64`) |
| :--- | ---: | ---: | ---: |
| **`D4PS32` (`d4ps32_8x1`, v6.0)** | **5.12 MiB (-43.1%)** | **0.361 ms (13.9 GB/s — #1)** | **8.284 ms** |
| `DT18S` (`dt18s_8x1`) | 3.62 MiB (-59.8%) | 0.377 ms (9.4 GB/s) | 8.052 ms |
| `DT4S` (`dt4s_8x1`, v5.0) | 5.62 MiB (-37.5%) | 0.379 ms (14.5 GB/s) | 10.620 ms |
| `Q4_K` (`q4_K_8x8` repack) | 9.00 MiB | 0.381 ms (23.1 GB/s) | 7.252 ms |
| `E8PS` (`e8ps_8x1`) | 4.62 MiB (-48.7%) | 0.653 ms (6.9 GB/s) | 12.827 ms |

*Bit-exact verification: `max|ggml_vec_dot_d4ps32 - repack_gemv/gemm| = 0.000000e+00` across `N ∈ {1, 2, 5, 8, 17, 64}`; `test-quantize-fns -v` passes cleanly (`abs = 0.005545 ok`, `ref = 0.000000 ok`, `dot = 0.053949 ok`).*

---

## Package Contents

- `llama_dt_v6.0.1.patch` — Complete unified `llama.cpp` patch (base commit `c4b6890`) adding `GGML_TYPE_DT8` (`147`), `GGML_TYPE_DT4` (`148`), `GGML_TYPE_DT4S` (`149`), `GGML_TYPE_DT18S` (`150`), `GGML_TYPE_E8PS` (`151`), and **`GGML_TYPE_D4PS32` (`152`)** with `_kxor_mask64` AVX-512 VBMI+VNNI repacked kernels, zero-spill GEMM, native `--imatrix`, `GGML_OP_MUL_MAT_ID` (MoE), `ggml_validate_row_data`, and Dynamic Top-K MoE.
- `apply_dt4s_v5.py`, `apply_dt18s_v6.py`, `apply_e8ps_v7.py`, **`apply_d4ps32_v8.py`** — Self-contained, CRLF-safe, idempotent Python patchers to incrementally upgrade any existing Windows/Linux `llama.cpp` tree (including commit `630552e`).
- `dt8_gptq_exporter.py` — Unified GPU layer-by-layer GPTQ exporter (`--format d4ps32`, `--format dt4s`, `--format dt4`, `--format dt8`, `--format dt18s`, `--format e8ps`) with streaming `safetensors` loading (< 2 GB CPU RAM for 7B/8B/14B models), automatic interleaved RoPE row permutation for `arch == "llama"` (including GQA `attn_k`), `"Salesforce/wikitext"` calibration, opt-in `--trust-remote-code` (disabled by default), and surgical zero-dependency GGUF v3 rewriting.

## Quick Start

### 1. Apply Patch & Build `llama.cpp` (Windows 11 PowerShell, Clang + Ninja)

```powershell
# Fresh llama.cpp checkout at commit c4b6890:
git apply llama_dt_v6.0.1.patch

# Or upgrade an existing v5.0 / v5.0.1 tree cleanly (Windows-safe):
# python apply_dt18s_v6.py .
# python apply_e8ps_v7.py .
# python apply_d4ps32_v8.py .

cmake -B build -G Ninja -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ -DGGML_NATIVE=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-quantize llama-bench llama-cli llama-perplexity llama-imatrix -j
```

### 2. Quantize on CPU (RTN or `--imatrix`)

```powershell
# Quantize directly to D4PS32 (2.5625 bpw, 1.63 GiB on Qwen3-4B)
.\build\bin\llama-quantize.exe --allow-requantize Qwen3-4B-Q8_0.gguf Qwen3-4B-D4PS32.gguf D4PS32 4

# Or DT4S with native CPU --imatrix (2.8125 bpw, 1.70 GiB)
.\build\bin\llama-quantize.exe --allow-requantize --imatrix imat_wtrain.gguf Qwen3-4B-Q8_0.gguf Qwen3-4B-DT4S.gguf DT4S 4
```

### 3. Calibrate with `D4PS32-GPTQ` or `DT4S-GPTQ` (GPU — Colab T4 / Kaggle / Local CUDA)

```bash
# D4PS32-GPTQ on Qwen3-4B (2.5625 bpw, 1.63 GiB, 39.51 pp128 / 11.75 tg128)
python3 dt8_gptq_exporter.py \
  --format d4ps32 \
  --hf-model Qwen/Qwen3-4B \
  --base-gguf Qwen3-4B-D4PS32.gguf \
  --out-gguf Qwen3-4B-D4PS32-GPTQ.gguf \
  --nsamples 64 --seqlen 512 --damp 0.01

# DT4S-GPTQ on Qwen3-4B (2.8125 bpw, 1.70 GiB, 15.51 t/s)
python3 dt8_gptq_exporter.py \
  --format dt4s \
  --hf-model Qwen/Qwen3-4B \
  --base-gguf Qwen3-4B-DT4S.gguf \
  --out-gguf Qwen3-4B-DT4S-GPTQ.gguf \
  --nsamples 128 --seqlen 512 --damp 0.01
```

### 4. Run & Benchmark

```powershell
.\build\bin\llama-bench.exe -m Qwen3-4B-D4PS32-GPTQ.gguf -t 4 -p 128 -n 128
.\build\bin\llama-cli.exe -m Qwen3-4B-D4PS32-GPTQ.gguf -t 4 -n 512 --temp 0 --reasoning-budget 0 -p "Explique en 3 phrases pourquoi le ciel est bleu."
```

## Architecture & Block Layouts

- **`block_d4ps32` (`82 B / 256 weights = 2.5625 bpw`, v6.0)**: `fp16 d` (2 B super-scale), `uint8 sc[8]` (8 B: 16× 4-bit scales `q+1 ∈ {1..16}` mapped 1-to-1 to the 16 `int32` lanes of `vpdpbusd`), `uint8 sgn[32]` (32 B: 4×64-bit sign masks for strided `(j, j+64, j+128, j+192)` 4-tuples), `uint8 idx[40]` (40 B: 64× 5-bit shape indices into the 32-shape shifted $D_4 + \frac{1}{4}$ lattice).
- **`block_dt4s` (`90 B / 256 weights = 2.8125 bpw`, v5.0)**: `fp16 d` (2 B), `uint8 sc[8]` (8 B), `uint8 sgn[32]` (32 B), `uint8 idx_lo[32]` (32 B), `uint8 idx_hi[16]` (16 B).
- **`block_dt4` (`82 B / 256 weights = 2.5625 bpw`)**: `fp16 d` (2 B), `uint8 sgn[32]` (32 B), `uint8 idx_lo[32]` (32 B), `uint8 idx_hi[16]` (16 B).
- **`block_dt8` (`116 B / 256 weights = 3.625 bpw`)**: `fp16 d` (2 B), `fp16 m` (2 B), `uint8 ds[8]` (8 B), `int8 ms[8]` (8 B), `uint8 ql[64]` (64 B), `uint8 qh[32]` (32 B).
- **Zero-GPR-Stall `_kxor_mask64` AVX-512 Decode**: `d4ps32` loads 64-bit sign masks directly into AVX-512 `k`-registers via `memcpy` + `_cvtu64_mask64` and flips signs with `_kxor_mask64` — zero `k → GPR → k` round-trips, 4 `vpermb` + 4 `vpdpbusd` per 256 weights, 1:1 RAM footprint (`block_d4ps32x8 = 656 B`).
- **Notes**:
  - The patch also defines `GGML_TYPE_DT9_ACT` (shared runtime FWHT-256 activation quantization format) as well as legacy internal prototype types `DT9` and `DT9P`.
  - In `dt8_gptq_exporter.py`, `trust_remote_code` is disabled by default; pass `--trust-remote-code` only for models whose HuggingFace architecture requires custom code.