# DT8 & DT4-GPTQ (Release v4.3): Native Sub-4-Bit FWHT-256 Quantization, Zero-Spill AVX-512 GEMM & Native Imatrix-GPTQ for `llama.cpp`

Two native `llama.cpp` (`ggml`) CPU quantization formats built around **Fast Walsh-Hadamard Transform (FWHT-256)** incoherence processing, **Hessian-rotated GPTQ calibration**, **native CPU `--imatrix` support**, **8-row vertical SIMD repacking** (1:1 RAM footprint), **zero-spill AVX-512 `N=2..8` GEMM**, and **Dynamic Top-K MoE**:

- **`DT8`** (`GGML_TYPE_DT8 = 147`, **3.625 bpw** block bitrate, `116 B / 256 weights`): 100% bit-packed asymmetric 3-bit scalar quantization (`g = 32`, 8 sub-groups) with 3-ISA vertical SIMD repacking (`block_dt8x8`: AVX-512 VNNI, AVX-512BW, AVX2+FMA), native CPU `--imatrix` support, and GPU scalar FWHT-domain GPTQ (`--format dt8`).
- **`DT4` (`DT-D4-64`)** (`GGML_TYPE_DT4 = 148`, **2.5625 bpw** block bitrate, `82 B / 256 weights`): 4D Vector Quantization with a 64-entry universal Gaussian `uint8` codebook resident in 4 AVX-512 ZMM registers (`vpermb` + `vpdpbusd` + deferred reduction, `block_dt4x8`), **zero-spill templated `dt4_gemm_panel_avx512<2..8>`** (single DRAM pass for `N=2..8` prefill & speculative decoding), native CPU `--imatrix` Block-256 diagonal-Hessian quantization, and **sign-factored Block-4D Hessian-weighted VQ-GPTQ** (`--format dt4`).
- **Dynamic Top-K MoE** (`src/llama-graph.cpp`): Runtime expert pruning via `LLAMA_MOE_THRESH`, `LLAMA_MOE_MIN_K`, `LLAMA_MOE_MAX_K`, and `LLAMA_MOE_STATS`, leveraging `ggml`'s native `id == -1` zero-DRAM-read skip.

### What's New in v4.3
- **Out-of-Domain C4 Validation vs. Standard K-Quants**: On `Qwen3-4B` (C4, 20 chunks, calibrated on `wiki.train`, Intel Core i7-1165G7 AVX-512 VBMI), **`DT4-GPTQ` matches `Q3_K_S` in Mean KLD (`0.1444` vs. `0.1450`) and beats it in Same top-1 (`82.14%` vs. `81.29%`) with a smaller file (`1.63` vs. `1.75 GiB`) and `+50.8%` faster token generation (`15.37` vs. `10.19 t/s`).**
- **Native `--imatrix` Support in `llama-quantize`**: `quantize_dt8` and `quantize_dt4` now consume `quant_weights` via Block-256 diagonal-Hessian weighting directly on CPU.
- **Multi-ISA Portability & Safety Fixes**: Clean compilation on AVX2, ARM, non-FMA/F16C, and AVX-512BW-without-AVX-512VL targets (`sgemm.cpp`), plus `GGML_TYPE_DT9_ACT` `vec_dot_type` crash fix.

---

## Verified Real-Hardware Benchmarks

*All end-to-end benchmarks run on a **Dell Latitude 5420** (Intel Core i7-1165G7, 4C/8T, **AVX-512 VNNI + VBMI**, 32 GB RAM, Windows 11 Pro, native Clang 23.1.7 + Ninja `-DGGML_NATIVE=ON`, `llama-bench -t 4 -p 128 -n 64 -r 3 -ngl 0`, build `630552e`). Speed gains in `tg64` rely on AVX-512 VBMI (`vpermb` + `vpdpbusd`); non-VBMI CPUs use portable fallback kernels.*

### 1. Out-of-Domain C4 Head-to-Head vs. Standard K-Quants (`Qwen3-4B`, 4.02B dense)

All formats were calibrated on `wiki.train.raw` (100 chunks for `imatrix`, 128×512 for GPU GPTQ) and evaluated **out-of-domain on C4** (`20 chunks`, `c = 512`, base `Q8_0` PPL = `23.6362 ± 1.1311`).

| Format (calib. `wiki.train`) | Size (Eff. BPW) | Mean KLD (99.9% tail) | Same top-1 | PPL C4 (ratio vs `Q8_0`) | `pp128` | `tg64` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`DT4-GPTQ`** | **1.63 GiB (3.48)** | **0.1444** (4.54) | **82.14%** | 26.07 (×1.103) | 55.75 ± 1.88 t/s | **15.37 ± 0.14 t/s** |
| **`Q3_K_S`** (imatrix) | 1.75 GiB (3.74) | 0.1450 (3.39) | 81.29% | 25.76 (×1.090) | 62.51 ± 1.85 t/s | 10.19 ± 0.23 t/s |
| **`Q3_K_M`** (imatrix) | 1.93 GiB (4.12) | 0.0903 (2.82) | 85.84% | 24.88 (×1.053) | 50.96 ± 1.56 t/s | 9.82 ± 0.15 t/s |
| **`Q4_K_M`** (imatrix) | 2.32 GiB (4.95) | 0.0296 (0.93) | 91.49% | 24.08 (×1.019) | 50.05 ± 0.35 t/s | 11.57 ± 0.12 t/s |
| `IQ3_S` (imatrix)* | 1.76 GiB (3.77) | 0.1095 (4.56) | 83.51% | 24.62 (×1.042) | 67.72 ± 1.41 t/s | 2.91 ± 0.25 t/s |
| `IQ3_XXS` (imatrix)* | 1.55 GiB (3.31) | 0.2042 (4.83) | 77.94% | 25.99 (×1.100) | 45.62 ± 1.90 t/s | 1.75 ± 0.06 t/s |

**Honest Trade-Off Summary (`DT4-GPTQ` vs. `Q3_K_S`):**
- **Where `DT4-GPTQ` wins**: Equal Mean KLD (`0.1444` vs. `0.1450`), higher Same top-1 (`82.14%` vs. `81.29%`), smaller mean probability shift (`-1.145%` vs. `-1.440%`), `-6.9%` smaller file (`1.63` vs. `1.75 GiB`), and **`+50.8%` faster generation (`15.37` vs. `10.19 t/s`)** (`+56.5%` vs. `Q3_K_M`, `+32.8%` vs. `Q4_K_M`).
- **Where `Q3_K_S` keeps an edge**: Slightly lower PPL ratio (`×1.090` vs. `×1.103`), tighter 99.9% KLD tail (`3.39` vs. `4.54`, due to `DT4`'s single shared block scale per 256 weights), and faster `pp128` prefill (`62.51` vs. `55.75 t/s`).
- *\*`IQ3_S` and `IQ3_XXS` are compute-bound in `tg64` on CPU because their `ggml` kernels rely on AVX2 scalar grid table lookups without AVX-512 repacking; the core CPU comparison is against the repacked K-quants (`Q3_K_S`, `Q3_K_M`, `Q4_K_M`).*

### 2. Multi-Model End-to-End Speed (`Qwen3-4B`, `Mistral-7B`, `Qwen4-35B-A3B`)

> **Block bitrate vs. effective file BPW**: Like `Q4_K_M`, `llama-quantize` keeps sensitive non-MoE tensors (`token_embd`, `output.weight`, `attn_v`, and dense `ffn_down`) at higher precision by default. The **Effective BPW** column reflects the true whole-file bits-per-weight (`file_size_bits / total_params`).

| Model | Format | Total Size (Active) | Effective BPW | Prompt (`pp128`) | Generation (`tg64`) | vs `Q4_K_M` |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **Qwen3-4B** (4.02B, `qwen3`) | `Q4_K_M` | 2.32 GiB | 4.95 | 50.05 ± 0.35 t/s | 11.57 ± 0.12 t/s | baseline |
| Qwen3-4B (4.02B) | **`DT8-GPTQ`** | **1.95 GiB** | **4.17** | **54.17 ± 11.49 t/s** | **12.52 ± 0.38 t/s** | **-16.0% RAM · +8.2% tg** |
| Qwen3-4B (4.02B) | **`DT4-GPTQ`** | **1.63 GiB** | **3.48** | **55.75 ± 1.88 t/s** | **15.37 ± 0.14 t/s** | **-29.7% RAM · +32.8% tg** |
| **Mistral-7B-v0.3** (7.25B, `llama`) | `Q4_K_M` | 4.07 GiB | 4.82 | 26.08 ± 0.70 t/s | 6.99 ± 0.06 t/s | baseline |
| Mistral-7B-v0.3 (7.25B) | **`DT8-GPTQ`** | **3.36 GiB** | **3.98** | 24.71 ± 2.26 t/s | **7.62 ± 0.10 t/s** | **-17.4% RAM · +9.0% tg** |
| **Qwen4-35B-A3B** (55.52B, `qwen4exp`)* | `Q4_K_M` (`B:` USB) | 30.63 GiB (19.90) | 4.74 | 22.22 ± 2.10 t/s | 7.58 ± 0.05 t/s | baseline |
| Qwen4-35B-A3B (55.52B)* | **`DT8`** (`C:` NVMe) | 28.48 GiB† (15.37) | 4.41 | 27.55 ± 0.62 t/s | 9.78 ± 0.08 t/s | -22.8% active · +29.0% tg |
| Qwen4-35B-A3B (55.52B)* | `DT4` + v4 GEMM `N=2..8` | 21.99 GiB (11.26) | 3.40 | 35.06 ± 6.06 t/s | 9.80 ± 0.25 t/s | +57.8% pp · +29.3% tg |
| Qwen4-35B-A3B (55.52B)* | **`DT4-fast`** (8/8 exps)‡ | **21.56 GiB (10.83)** | **3.34** | **40.39 ± 0.23 t/s** | **16.18 ± 0.09 t/s** | **+81.8% pp · 2.13× tg** |
| Qwen4-35B-A3B (55.52B)* | **`DT4-fast` + `MAX_K=6`**‡ | **21.56 GiB (10.83)** | **3.34** | **44.93 ± 0.98 t/s** | **17.04 ± 0.31 t/s** | **2.02× pp · 2.25× tg** |

*\*Qwen4-35B-A3B comprises 35B MoE parameters (256 experts, 8 active / 3B active) plus a 20B Per-Layer Embedding (`per_layer_token_embd.weight`) table (`10.73 GiB` in `iq4_nl`).*
*†`26.10 GiB` total (`4.04` effective BPW) when keeping `per_layer_token_embd.weight=iq4_nl`.*
*‡`DT4-fast` converts `output.weight` (`397.85 → 219.77 MiB`) and the 30 `attn_qkv_gate.weight` tensors (`590.70 → 326.25 MiB`) from un-repacked `Q6_K` to AVX-512 repacked `DT8`, removing `442.5 MiB` of per-token DRAM traffic.*

### 3. In-Domain WikiText-2 KLD & Perplexity (`wiki.test.raw`, 50 chunks, `c = 512`)

*Base `Qwen3-4B Q8_0` PPL = `13.1571 ± 0.4035`. Note: because calibration uses `wiki.train.raw`, WikiText-2 test is in-domain; refer to Section 1 (C4) for out-of-domain comparisons.*

| Model / Format | PPL (50 chunks) | Ratio vs `Q8_0` | Mean KLD (99.9% tail) | Same top-1 |
| :--- | ---: | ---: | ---: | ---: |
| `Qwen3-4B` **`DT4-GPTQ`** (GPU Hessian) | 15.1484 ± 0.4835 | ×1.1514 | **0.2077** (10.07) | **83.91%** |
| `Qwen3-4B` `DT4` (CPU `--imatrix`) | 18.1516 ± 0.5745 | ×1.3796 | 0.4841 | 73.59% |
| `Qwen3-4B` `IQ3_XXS` (imatrix) | 14.5797 ± 0.4330 | ×1.1081 | 0.3277 (7.34) | 78.26% |
| `Qwen3-4B` `IQ3_S` (imatrix) | 14.0745 ± 0.4298 | ×1.0697 | 0.1763 (5.82) | 84.16% |

*On `Mistral-7B-Instruct-v0.3` (5 chunks `wiki.test.raw`, `c = 512`): `DT8` RTN = `6.8718` → **`DT8-GPTQ` = `6.7309`**.*

### 4. 4096×4096 Micro-Benchmark (Intel Xeon, 4 threads, `ggml` CPU backend)

| Kernel | Buffer Size | GEMV (`N = 1`) | GEMM (`N = 64`) |
| :--- | ---: | ---: | ---: |
| `Q4_K` (`q4_K_8x8` repack) | 9.00 MB | 0.352 ms (26.84 GB/s) | 7.570 ms (283.69 GF/s) |
| `DT8` (`dt8_8x1` repack) | 7.25 MB (-19.4%) | 0.341 ms (22.27 GB/s) | **7.014 ms (306.18 GF/s)** |
| **`DT4` (`dt4_8x1` repack, zero-spill `N=2..8`)** | **5.12 MB (-43.1%)** | **0.340 ms (15.78 GB/s)** | **7.671 ms (279.93 GF/s)** |

---

## Package Contents

- `llama_dt8_dt4_v4.3.patch` — Complete unified `llama.cpp` patch (base commit `c4b6890`) adding `GGML_TYPE_DT8` (`147`), `GGML_TYPE_DT4` (`148`), 8-row vertical SIMD repacking (`block_dt8x8`, `block_dt4x8`), zero-spill AVX-512 `dt4_gemm_panel_avx512<2..8>` GEMM, native CPU `--imatrix` support, `GGML_OP_MUL_MAT_ID` (MoE) support, multi-ISA portability fixes, `ggml_validate_row_data` validation, and Dynamic Top-K MoE.
- `llama_dt_v4_to_v4.3_imatrix.patch` — Incremental patch to upgrade an existing v4 patched `llama.cpp` tree directly to v4.3.
- `dt8_gptq_exporter.py` — Unified GPU layer-by-layer GPTQ exporter (`--format dt8` and `--format dt4`) with streaming `safetensors` loading (< 2 GB CPU RAM for 7B/8B/14B models), automatic interleaved RoPE row permutation for `arch == "llama"`, `"Salesforce/wikitext"` calibration, opt-in `--trust-remote-code` (disabled by default), and surgical zero-dependency GGUF v3 rewriting.

## Quick Start

### 1. Apply Patch & Build `llama.cpp` (Windows 11 PowerShell, Clang + Ninja)

```powershell
# Fresh llama.cpp checkout at commit c4b6890:
git apply llama_dt8_dt4_v4.3.patch

# Or upgrade an existing v4 tree:
# git apply llama_dt_v4_to_v4.3_imatrix.patch

cmake -B build -G Ninja -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ -DGGML_NATIVE=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-quantize llama-bench llama-cli llama-perplexity llama-imatrix -j
```

### 2. Quantize a GGUF Directly on CPU (RTN, `--imatrix`, or `DT4-fast`)

```powershell
# Dense model (e.g. Qwen3-4B) to DT4 with native CPU --imatrix
.\build\bin\llama-quantize.exe --allow-requantize --imatrix imat_wtrain.gguf Qwen3-4B-Q8_0.gguf Qwen3-4B-DT4.gguf DT4

# Qwen4-35B-A3B DT4-fast recipe (21.56 GiB, 3.34 effective BPW, 16.18 t/s tg64, 40.39 t/s pp128):
.\build\bin\llama-quantize.exe --allow-requantize `
  --output-tensor-type dt8 `
  --tensor-type "per_layer_token_embd.weight=iq4_nl" `
  --tensor-type "attn_qkv_gate\.weight=dt8" `
  Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf Qwen4-35B-A3B-DT4-fast.gguf DT4
```

### 3. Calibrate with `DT4-GPTQ` or `DT8-GPTQ` (GPU — Colab T4 / Kaggle / Local CUDA)

For maximum accuracy at `2.5625 bpw`, use the full off-diagonal Hessian Cholesky `DT4-GPTQ` exporter:

```bash
# DT4-GPTQ (sign-factored Block-4D Hessian-weighted VQ-GPTQ)
python3 dt8_gptq_exporter.py \
  --format dt4 \
  --hf-model Qwen/Qwen3-4B \
  --base-gguf Qwen3-4B-DT4.gguf \
  --out-gguf Qwen3-4B-DT4-GPTQ.gguf \
  --nsamples 128 --seqlen 512 --damp 0.01

# DT8-GPTQ
python3 dt8_gptq_exporter.py \
  --format dt8 \
  --hf-model mistralai/Mistral-7B-Instruct-v0.3 \
  --base-gguf Mistral-7B-Q4_K_M.gguf \
  --out-gguf Mistral-7B-DT8-GPTQ.gguf \
  --nsamples 128 --seqlen 512 --damp 0.01
```

### 4. Optional Runtime Speedups (`ngram-mod` & Dynamic Top-K MoE)

```powershell
# Lossless speculative decoding on code/structured prompts
.\build\bin\llama-cli.exe -m Qwen4-35B-A3B-DT4-fast.gguf -t 4 -tb 4 -c 4096 -ngl 0 --spec-type ngram-mod

# Dynamic Top-K MoE (optional: cap at 6 experts or cumulative-mass threshold 0.90)
$env:LLAMA_MOE_MAX_K="6"      # or $env:LLAMA_MOE_THRESH="0.90"
$env:LLAMA_MOE_STATS="1"      # print pruning stats on exit
.\build\bin\llama-bench.exe -m Qwen4-35B-A3B-DT4-fast.gguf -t 4 -p 128 -n 64 -r 3 -ngl 0
```

## Architecture, Block Layouts & Notes

- **`block_dt8` (`116 B / 256 weights = 3.625 bpw`)**: `fp16 d` (2 B), `fp16 m` (2 B), `uint8 ds[8]` (8 B), `int8 ms[8]` (8 B), `uint8 ql[64]` (64 B, low 2 bits), `uint8 qh[32]` (32 B, 4×64-bit high-bit masks).
- **`block_dt4` (`82 B / 256 weights = 2.5625 bpw`)**: `fp16 d` (2 B), `uint8 sgn[32]` (32 B, 4×64-bit sign masks), `uint8 idx_lo[32]` (32 B, low 4 bits of 64 indices), `uint8 idx_hi[16]` (16 B, high 2 bits of 64 indices).
- **Zero-Spill AVX-512 `DT4` GEMM (`N=2..8`)**: `dt4_gemm_panel_avx512<K_BLK>` decodes one weight row at a time across `K_BLK ∈ {2..8}` tokens in `<= 27` ZMM registers, eliminating stack spills and halving weight DRAM reads on MoE prefill (`pp128`) and speculative verification.
- **Sign-Factored Block-4D Hessian-Weighted VQ-GPTQ (`--format dt4`)**: Permutes each FWHT-256 block into 64 contiguous 4-tuples `(j, j+64, j+128, j+192)` prior to Cholesky factorization $H_{\text{perm}}^{-1} = U^T U$, fixes signs from `sign(W_t)`, selects each unsigned codeword $c_t \in \{0..63\}$ under the local Hessian metric $\|(W_t - Q_t) U_{tt}^{-1}\|_2^2$, and propagates the 4D error via $\text{Err}_t = (W_t - Q_t) U_{tt}^{-1}$ (verified `max_abs_diff = 0.000e+00` against `dequantize_row_dt4`).
- **Notes**:
  - CPU `--imatrix` in `llama-quantize` uses diagonal-Hessian weighting (`quant_weights`) in the FWHT-256 domain. Because `DT4` uses a single shared scale per 256 weights without off-diagonal error propagation, GPU `DT4-GPTQ` (`dt8_gptq_exporter.py`) delivers substantially better quality (`KLD 0.208` vs. `0.484` on WikiText-2) and is recommended for 2.56 bpw dense models.
  - The patch also defines `GGML_TYPE_DT9_ACT` (the shared runtime FWHT-256 activation quantization format used by `DT8` and `DT4`) as well as legacy internal prototype types `DT9` and `DT9P`.
  - In `dt8_gptq_exporter.py`, `trust_remote_code` is disabled by default; pass `--trust-remote-code` only for models whose HuggingFace architecture requires custom code.