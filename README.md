# DT8 & DT4-GPTQ (Release v4.1): Native Sub-4-Bit FWHT-256 Quantization, Zero-Spill AVX-512 GEMM & Dynamic MoE for `llama.cpp`

Two native `llama.cpp` (`ggml`) CPU quantization formats built around **Fast Walsh-Hadamard Transform (FWHT-256)** incoherence processing, **Hessian-rotated GPTQ calibration**, **8-row vertical SIMD repacking** (1:1 RAM footprint), **zero-spill AVX-512 `N=2..8` GEMM**, and **Dynamic Top-K MoE**:

- **`DT8`** (`GGML_TYPE_DT8 = 147`, **3.625 bpw** block bitrate, `116 B / 256 weights`): 100% bit-packed asymmetric 3-bit scalar quantization (`g = 32`, 8 sub-groups) with 3-ISA vertical SIMD repacking (`block_dt8x8`: AVX-512 VNNI, AVX-512BW, AVX2+FMA) and scalar FWHT-domain GPTQ (`--format dt8`).
- **`DT4` (`DT-D4-64`)** (`GGML_TYPE_DT4 = 148`, **2.5625 bpw** block bitrate, `82 B / 256 weights`): 4D Vector Quantization with a 64-entry universal Gaussian `uint8` codebook resident in 4 AVX-512 ZMM registers (`vpermb` + `vpdpbusd` + deferred reduction, `block_dt4x8`), **zero-spill templated `dt4_gemm_panel_avx512<2..8>`** (single DRAM pass for `N=2..8` prefill & speculative decoding), and **sign-factored Block-4D Hessian-weighted VQ-GPTQ** (`--format dt4`).
- **Dynamic Top-K MoE** (`src/llama-graph.cpp`): Runtime expert pruning via `LLAMA_MOE_THRESH`, `LLAMA_MOE_MIN_K`, `LLAMA_MOE_MAX_K`, and `LLAMA_MOE_STATS`, leveraging `ggml`'s native `id == -1` zero-DRAM-read skip.

On a standard 4-core laptop CPU (**Intel Core i7-1165G7**, 32 GB RAM, Windows 11 Pro, AVX-512 VNNI+VBMI, no GPU), **`DT4-fast` runs Qwen4-35B-A3B (55.52B total params) in `21.56 GiB` (`3.34` effective BPW) at `16.18 t/s` (`2.13×` faster than `Q4_K_M`) and `40.39 t/s` prompt (`+81.8%`) with all 8/8 experts active — reaching `17.04 t/s` (`2.25×`) and `44.93 t/s` (`2.02×`) with `LLAMA_MOE_MAX_K=6`.**

## Verified Real-Hardware Benchmarks

### 1. Dell Latitude 5420 (Intel Core i7-1165G7, 4C/8T, AVX-512 VNNI + VBMI, 32 GB RAM)

*Windows 11 Pro, native Clang 23.1.7 + Ninja (`-DGGML_NATIVE=ON`), `llama-bench -t 4 -p 128 -n 64 -r 3 -ngl 0`, build `630552e`.*

> **Block bitrate vs. effective file BPW**: Like `Q4_K_M`, `llama-quantize` keeps sensitive non-MoE tensors (`token_embd`, `output.weight`, `attn_v`, and dense `ffn_down`) at higher precision by default. The **Effective BPW** column below reflects the true whole-file bits-per-weight (`file_size_bits / total_params`).

| Model | Format | Total Size (Active) | Effective BPW | Prompt (`pp128`) | Generation (`tg64`) | vs `Q4_K_M` |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **Qwen3-4B** (4.02B, `qwen3`) | `Q4_K_M` | 2.32 GiB | 4.96 | 50.05 ± 0.35 t/s | 11.57 ± 0.12 t/s | baseline |
| Qwen3-4B (4.02B) | **`DT8-GPTQ`** | **1.95 GiB** | **4.17** | **54.17 ± 11.49 t/s** | **12.52 ± 0.38 t/s** | **-16.0% RAM · +8.2% tg** |
| Qwen3-4B (4.02B) | **`DT4-GPTQ`** (v4) | **1.63 GiB** | **3.48** | 46.42 ± 11.93 t/s | **12.97 ± 0.13 t/s** | **-29.7% RAM · +12.1% tg** |
| **Mistral-7B-v0.3** (7.25B, `llama`) | `Q4_K_M` | 4.07 GiB | 4.82 | 26.08 ± 0.70 t/s | 6.99 ± 0.06 t/s | baseline |
| Mistral-7B-v0.3 (7.25B) | **`DT8-GPTQ`** | **3.36 GiB** | **3.98** | 24.71 ± 2.26 t/s | **7.62 ± 0.10 t/s** | **-17.4% RAM · +9.0% tg** |
| **Qwen4-35B-A3B** (55.52B, `qwen4exp`)* | `Q4_K_M` (`B:` USB) | 30.63 GiB (19.90) | 4.74 | 22.22 ± 2.10 t/s | 7.58 ± 0.05 t/s | baseline |
| Qwen4-35B-A3B (55.52B)* | **`DT8`** (`C:` NVMe) | 28.48 GiB† (15.37) | 4.41 | 27.55 ± 0.62 t/s | 9.78 ± 0.08 t/s | -22.8% active · +29.0% tg |
| Qwen4-35B-A3B (55.52B)* | `DT4` initial | 21.99 GiB (11.26) | 3.40 | 24.63 ± 0.21 t/s | 9.66 ± 0.10 t/s | -43.4% active · +27.4% tg |
| Qwen4-35B-A3B (55.52B)* | `DT4` + v4 GEMM `N=2..8` | 21.99 GiB (11.26) | 3.40 | 35.06 ± 6.06 t/s | 9.80 ± 0.25 t/s | +57.8% pp · +29.3% tg |
| Qwen4-35B-A3B (55.52B)* | **`DT4-fast`** (8/8 exps)‡ | **21.56 GiB (10.83)** | **3.34** | **40.39 ± 0.23 t/s** | **16.18 ± 0.09 t/s** | **+81.8% pp · 2.13× tg** |
| Qwen4-35B-A3B (55.52B)* | **`DT4-fast` + `MAX_K=6`**‡ | **21.56 GiB (10.83)** | **3.34** | **44.93 ± 0.98 t/s** | **17.04 ± 0.31 t/s** | **2.02× pp · 2.25× tg** |

*\*Qwen4-35B-A3B comprises 35B MoE parameters (256 experts, 8 active / 3B active) plus a 20B Per-Layer Embedding (`per_layer_token_embd.weight`) table (`10.73 GiB` in `iq4_nl`).*
*†`26.10 GiB` total (`4.04` effective BPW) when keeping `per_layer_token_embd.weight=iq4_nl`.*
*‡`DT4-fast` converts `output.weight` (`397.85 → 219.77 MiB`) and the 30 `attn_qkv_gate.weight` tensors (`590.70 → 326.25 MiB`) from un-repacked `Q6_K` to AVX-512 repacked `DT8`, removing `442.5 MiB` of per-token DRAM traffic.*

### 2. WikiText-2 Perplexity (`wiki.test.raw`, `c = 512`, 5 chunks apples-to-apples)

| Model | `Q8_0` (ref) | `DT8` RTN | **`DT8-GPTQ`** | `DT4` RTN | **`DT4-GPTQ`** |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Qwen3-4B** | `12.8610` | `15.6573` | **`14.8895`** (-0.77 vs RTN) | `20.5191 ± 2.265` | **`16.2052 ± 1.709`** (**-4.31 vs RTN**, -56.3% quant error) |
| **Mistral-7B-Instruct-v0.3** | — | `6.8718` | **`6.7309`** (-0.14 vs RTN) | — | — |

> **Calibration note**: GPTQ calibration uses `WikiText-2` train (128×512), so WikiText-2 test PPL is an in-domain metric that favors GPTQ over RTN; cross-corpus evaluation (e.g., C4) is recommended for out-of-domain comparisons.

### 3. 4096×4096 Micro-Benchmark (Intel Xeon, 4 threads, `ggml` CPU backend)

| Kernel | Buffer Size | GEMV (`N = 1`) | GEMM (`N = 64`) |
| :--- | ---: | ---: | ---: |
| `Q4_K` (`q4_K_8x8` repack) | 9.00 MB | 0.352 ms (26.84 GB/s) | 7.570 ms (283.69 GF/s) |
| `DT8` (`dt8_8x1` repack) | 7.25 MB (-19.4%) | 0.341 ms (22.27 GB/s) | **7.014 ms (306.18 GF/s)** |
| **`DT4` (`dt4_8x1` repack, v4 zero-spill `N=2..8`)** | **5.12 MB (-43.1%)** | **0.340 ms (15.78 GB/s)** | **7.671 ms (279.93 GF/s)** |

## Package Contents

- `llama_dt8_dt4_v4.patch` — Complete unified `llama.cpp` patch (base commit `c4b6890`) adding `GGML_TYPE_DT8` (`147`), `GGML_TYPE_DT4` (`148`), 8-row vertical SIMD repacking (`block_dt8x8`, `block_dt4x8`), zero-spill AVX-512 `dt4_gemm_panel_avx512<2..8>` GEMM, `GGML_OP_MUL_MAT_ID` (MoE) support, `ggml_validate_row_data` validation, and Dynamic Top-K MoE (`LLAMA_MOE_THRESH` / `LLAMA_MOE_MAX_K` / `LLAMA_MOE_MIN_K` / `LLAMA_MOE_STATS`).
- `dt8_gptq_exporter.py` — Unified GPU layer-by-layer GPTQ exporter (`--format dt8` and `--format dt4`) with streaming `safetensors` loading (< 2 GB CPU RAM for 7B/8B/14B models), automatic interleaved RoPE row permutation for `arch == "llama"`, `"Salesforce/wikitext"` calibration, opt-in `--trust-remote-code` (disabled by default), and surgical zero-dependency GGUF v3 rewriting.

## Quick Start

### 1. Apply Patch & Build `llama.cpp` (Windows 11 PowerShell, Clang + Ninja)

```powershell
git apply llama_dt8_dt4_v4.patch
cmake -B build -G Ninja -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ -DGGML_NATIVE=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-quantize llama-bench llama-cli llama-perplexity -j
```

### 2. Quantize a GGUF Directly (RTN / `DT4-fast`)

```powershell
# Dense model (e.g. Qwen3-4B) to DT4 or DT8
.\build\bin\llama-quantize.exe --allow-requantize Qwen3-4B-Q8_0.gguf Qwen3-4B-DT4.gguf DT4

# Qwen4-35B-A3B DT4-fast recipe (21.56 GiB, 3.34 effective BPW, 16.18 t/s tg64, 40.39 t/s pp128):
.\build\bin\llama-quantize.exe --allow-requantize `
  --output-tensor-type dt8 `
  --tensor-type "per_layer_token_embd.weight=iq4_nl" `
  --tensor-type "attn_qkv_gate\.weight=dt8" `
  Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf Qwen4-35B-A3B-DT4-fast.gguf DT4
```

### 3. Optional Runtime Speedups (`ngram-mod` & Dynamic Top-K MoE)

```powershell
# Lossless speculative decoding on code/structured prompts
.\build\bin\llama-cli.exe -m Qwen4-35B-A3B-DT4-fast.gguf -t 4 -tb 4 -c 4096 -ngl 0 --spec-type ngram-mod

# Dynamic Top-K MoE (optional: cap at 6 experts or cumulative-mass threshold 0.90)
$env:LLAMA_MOE_MAX_K="6"      # or $env:LLAMA_MOE_THRESH="0.90"
$env:LLAMA_MOE_STATS="1"      # print pruning stats on exit
.\build\bin\llama-bench.exe -m Qwen4-35B-A3B-DT4-fast.gguf -t 4 -p 128 -n 64 -r 3 -ngl 0
```

### 4. Calibrate with `DT8-GPTQ` or `DT4-GPTQ` (GPU — Colab T4 / Kaggle / Local CUDA)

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

## Architecture, Block Layouts & Notes

- **`block_dt8` (`116 B / 256 weights = 3.625 bpw`)**: `fp16 d` (2 B), `fp16 m` (2 B), `uint8 ds[8]` (8 B), `int8 ms[8]` (8 B), `uint8 ql[64]` (64 B, low 2 bits), `uint8 qh[32]` (32 B, 4×64-bit high-bit masks).
- **`block_dt4` (`82 B / 256 weights = 2.5625 bpw`)**: `fp16 d` (2 B), `uint8 sgn[32]` (32 B, 4×64-bit sign masks), `uint8 idx_lo[32]` (32 B, low 4 bits of 64 indices), `uint8 idx_hi[16]` (16 B, high 2 bits of 64 indices).
- **Zero-Spill AVX-512 `DT4` GEMM (`N=2..8`)**: `dt4_gemm_panel_avx512<K_BLK>` decodes one weight row at a time across `K_BLK ∈ {2..8}` tokens in `<= 27` ZMM registers, eliminating stack spills and halving weight DRAM reads on MoE prefill (`pp128`) and speculative verification.
- **Sign-Factored Block-4D Hessian-Weighted VQ-GPTQ (`--format dt4`)**: Permutes each FWHT-256 block into 64 contiguous 4-tuples `(j, j+64, j+128, j+192)` prior to Cholesky factorization $H_{\text{perm}}^{-1} = U^T U$, fixes signs from `sign(W_t)`, selects each unsigned codeword $c_t \in \{0..63\}$ under the local Hessian metric $\|(W_t - Q_t) U_{tt}^{-1}\|_2^2$, and propagates the 4D error via $\text{Err}_t = (W_t - Q_t) U_{tt}^{-1}$ (verified `max_abs_diff = 0.000e+00` against `dequantize_row_dt4`).
- **Notes & Limitations**:
  - `--imatrix` in `llama-quantize` is currently ignored by all `DT*` formats (`quant_weights` is unused); use `dt8_gptq_exporter.py` for Hessian-calibrated quantization.
  - The patch also defines `GGML_TYPE_DT9_ACT` (the shared runtime FWHT-256 activation quantization format used by `DT8` and `DT4`) as well as legacy internal prototype types `DT9` and `DT9P`.
  - In `dt8_gptq_exporter.py`, `trust_remote_code` is disabled by default; pass `--trust-remote-code` only for models whose HuggingFace architecture requires custom code.