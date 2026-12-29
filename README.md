# llama-cpp-dt-quant (`v11.2`)

**Orthonormal Hadamard (`FWHT-256` / `FWHT-64`), Zero-LUT Symmetric Quantization (`H3S`, `H3S_64`, `H2S_M`, `H2S`), Bit-Exact 1-Bit `lm_head` Screening, and In-Place ReGLU Zero-Skip for CPU LLM Inference.**

Built as a clean, self-contained patch against upstream [`llama.cpp`](https://github.com/ggml-org/llama.cpp) commit `c4b6890f8ae6051f1e6be32637de1319fc58fb61`.

## What's New in `v11.2`

- **Hardened & 64% smaller patch**: trimmed from `874.8 KiB` (`17,639` lines in `v11.1`) down to **`313.5 KiB` (`6,345` lines)** (`git apply --check` PASS on `c4b6890f8`).
- **Legacy debt removed**: dropped 9 obsolete experimental types (`DT9..T25S`) and legacy SwiGLU Zero-Read v2 (removing raw-pointer global caches, `static` state data races, per-thread mutex contention, and negative expert-ID masking).
- **ReGLU Zero-Skip (`0` extra RAM)**: in-place col-major `H3S` (`tensor_traits_h3s_colmajor_3d`) exploiting exact FWHT-256 linearity, skipping `77.19%` exact zeros on `SmallThinker-21B-A3B` with disk warm cache (`/var/tmp/llama_dt_cm3d`).
- **C++ & Python guardrails fixed**:
  - `repack.cpp`: no `GGML_ABORT` on non-DT tensors or non-zero offsets (`Q4_K` parity `max_diff = 7.15e-7`), tightened `supports_op`.
  - `ggml-quants.c`: added `[0.5 * d_blk, 1.5 * d_blk]` guardrail on `d_opt` in `H2S` (matching `H3S`).
  - `quants.c`: fixed `#if` guard on `h3s_avx2_hsum8_epi32` (compiles cleanly under `-mavx2 -mno-fma`).
  - `gguf-py/gguf/constants.py`: added `MOSTLY_H2S_M = 156` and `H3S_64` consistency.
- **`deepqad_sparse_trainer.py` fixed (bit-exact C++/Python alignment)**:
  - Replaced legacy hash sign generator with exact `DT9_SIGN_MASK[4]` decoding (**`256/256` signs exact**, `fwht_max_abs_diff = 0.0`).
  - Fixed `loss_kl` per-token normalization (`T=1` vs `T=512` diff `5.96e-8`, eliminating the `~512×` scale bug).
  - Aligned fake-quantization with C++ (`{1..16}` sub-block scales, FP16 `d_blk` rounding, `[0.5, 1.5] * d_blk` LS refit clamp, `--bf16`/`--no-bf16`, `gradient_checkpointing(use_reentrant=False)` with `0` leaked tensors).

## Active Formats

| Format | Type / FType ID | Bits / Weight | Block Size | Mechanism |
| --- | --- | --- | --- | --- |
| `H3S` | `154` | `~3.19–3.23` | `256` | Orthonormal FWHT-256 + 3-bit symmetric zero-LUT + CPU repack `x8` + Cholesky-GPTQ |
| `H3S_64` | `156` (type) | `3.50` | `64` | Orthonormal FWHT-64 + 3-bit zero-LUT (auto-fallback when `ne0 % 256 != 0`, e.g. `704`) |
| `H2S_M` | `156` (ftype) | `~2.65–3.21` | `256` | Mixed `H2S` + `H3S` on sensitive layers |
| `H2S` | `155` | `~2.19` | `256` | Orthonormal FWHT-256 + 2-bit symmetric zero-LUT + CPU repack `x8` (best paired with QAT/DeepQAD) |
| `DT9_ACT` / `H64_ACT` | `145` / `157` | — | `256` / `64` | Runtime Hadamard-transformed activation quantization |

## Verified CPU Benchmarks

All numbers below are measured end-to-end (no projected or theoretical extrapolations).

### 1. Dense 9B Quality & Speed (`Qwen3.5-9B`, Xeon 4 threads AVX2)

| Quantization | Model Size | Decode Speed | WikiText-2 PPL | vs `Q4_K_M` |
| --- | --- | --- | --- | --- |
| `Q4_K_M` (upstream) | `5.24 GiB` | `3.22 t/s` | `8.65` | baseline |
| **`H3S`** | **`4.22 GiB`** | **`3.41 t/s`** | **`8.82`** | **`+5.9%` speed, `-19.5%` size** |
| **`H2S_M`** | **`3.85 GiB`** | **`3.91 t/s`** | `10.37` | **`+21.4%` speed, `-26.5%` size** |
| **`H2S`** | **`3.54 GiB`** | **`4.38 t/s`** | `12.99` | **`+36.0%` speed, `-32.4%` size** |

### 2. Full Range `0.6B → 26B` on Constrained VPS (AMD EPYC 6 vCPU AVX2, `11.68 GiB` RAM, `13.25 GB/s` measured 6t RAM READ)

| Model | Baseline | `dt-quant` Config | Size (Disk / Peak RSS) | Measured Speed (`pp` / `tg`) | Verification & Notes |
| --- | --- | --- | --- | --- | --- |
| **`LFM2-700M`** (`742M`) | `Q8_0`: `791.6 MB`, `25.14 t/s` | **`H3S`** (`SCREEN=0`) | **`343.0 MB`** (`-56.7%`) / `379.5 MiB` | `pp128`: **`211.2 t/s`** (`×1.93`) / `tg64`: **`36.84 t/s`** (`+46.5%`) | 100% bit-exact (`s0` vs `s1`). **Saturates `95.4%` (`12.64 / 13.25 GB/s`) of VPS RAM bandwidth.** |
| **`Qwen3-0.6B`** (`596M`, pure BF16) | `Q4_K_M`: `396.7 MB`, `19.86 t/s` | **`H2S_M`** / **`H3S`** (`SCREEN=0`) | **`299.7 MB`** (`-24.5%`) / `382.6 MiB` (`-43.6%` RSS) | `H3S pp128`: **`174.2 t/s`** (`+81%`) / `H2S_M tg64`: **`22.87 t/s`** (`+15.2%`) | 100% bit-exact (`s0` vs `s1` on `k512`/`k2048`). |
| **`DarkMoon-9B`** (cyber fine-tuned) | `Q4_K_M`: `1.82 t/s` (server) | `QAD-H2S` + `SCREEN=1` | `3.54–4.22 GiB` (`+122 MiB` sketch) | `tg64`: `1.475 → 1.63 t/s` (`+10.5%`), `pp128`: `+14.1%` | 100% bit-exact (`158 B`). `4.5/6` on real AppSec audits. |
| **`SmallThinker-21B-A3B`** (MoE, ReGLU) | `DarkMoon-9B`: `1.82 t/s` | **`H3S`** / **`H2S_M`** (`v11` ReGLU Zero-Skip) | **`8.10 GiB`** (`H3S`) / **`6.57 GiB`** (`H2S_M`) | **`4.90 t/s` avg** (`H3S`, peak `6.61`) / **`7.64 t/s`** (`H2S_M`, **`×4.20`** vs 9B) | `77.19%` exact zeros skipped (`0` extra RAM), **0 syntax errors** across 12 code/security outputs. |
| **`Gemma-4-26B-A4B`** (MoE, `ne0=704`) | `SCREEN=0`: `2.94 t/s` | **`GPTQ-H2S + H3S_64`** (`SCREEN=1`) | **`8.22 GiB`** / `8.52 GiB` RSS | `tg64`: **`5.19 t/s`** (**`+76.5%`** vs `SCREEN=0`, `×3.2` vs 9B) | 100% bit-exact (`311 B`). 2-bit PTQ on `ffn_gate_up_exps` has syntax glitches; use 3-bit (`H3S_64`) or QAT. |

## Quick Start

### 1. Apply Patch & Build

```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
git checkout c4b6890f8ae6051f1e6be32637de1319fc58fb61
git apply /path/to/llama_dt_v11.2_clean.patch

cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc) --target llama-quantize llama-bench llama-cli llama-server
```

### 2. Quantize & Run

```bash
# Quantize a BF16/F16 GGUF to H3S (3-bit) or H2S_M (mixed 2/3-bit)
./build/bin/llama-quantize model-bf16.gguf model-H3S.gguf H3S

# Benchmark (6 threads)
./build/bin/llama-bench -m model-H3S.gguf -t 6 -p 128 -n 64 -r 3

# Enable bit-exact 1-bit lm_head screening on large-vocab / large-hidden models (e.g. 9B, 26B)
# Note: keep SCREEN=0 on tiny models with small hidden_size (e.g. 0.6B/700M) where lm_head is already small.
LLAMA_DT_LMHEAD_SCREEN=1 ./build/bin/llama-server -m model-H3S.gguf -t 6 --port 8080
```

### 3. Verify Parity & Non-Regression Tests

```bash
# Unit tests included in v11.2
./build/bin/test-quantize-fns
./build/bin/test_h2s_parity       # PASS (SQNR ~9.73 dB, max_abs 2.29e-5)
./build/bin/test_h3s_parity       # PASS (SQNR ~15.07 dB, max_abs 1.53e-5)
./build/bin/test_v112_nonreg      # Q4_K repack, K=704, M%8!=0, zeros/outliers, 1/4/6 threads, 2x reload
```

## Known Limitations

- **GGUF format compatibility**: Models quantized to `H2S`/`H3S`/`H3S_64` require this patched build (custom `GGML_TYPE` IDs `145`, `154–157`).
- **2-bit PTQ quality ceiling**: Pure post-training 2-bit (`H2S`) on `ffn_gate_up_exps` can produce syntax artifacts on strict coding tasks. Use `H3S` / `H3S_64` for drop-in PTQ, or run `deepqad_sparse_trainer.py` (QAT/DeepQAD) before exporting `H2S`.
- **Hardware roofline**: Single-stream decode throughput is bounded by host RAM bandwidth (`bytes_per_token / bandwidth`). On a `13.25 GB/s` virtualized VPS, `LFM2-700M H3S` already hits `95.4%` of physical RAM bandwidth (`36.84 t/s`); scaling to `80–150+ t/s` on `9B–21B` models requires multi-channel DDR5 server memory (`400–600 GB/s`) or GPU acceleration.