# llama-cpp-dt-quant (Release v8.0 — Universal `H3S`)

Native CPU quantization formats for `llama.cpp` engineered to beat `Q4_K_M` in **both speed and memory footprint** across **all CPUs**: AVX2-only VPS servers (AMD EPYC / Intel Skylake), AVX-512 laptops & servers (Tiger Lake / Cascade Lake / Zen 4–5 / Xeon 6), and ARM64 NEON / Apple Silicon (M1–M4 / Graviton / Raspberry Pi).

## What's New in Release v8.0 (`GGML_TYPE_H3S = 154`)

- **Zero-LUT Universal 3-bit Format (`3.1875 bpw`, `-29.2%` vs `Q4_K`)**: `block_h3s` stores 256 Hadamard-rotated weights in `102 bytes` (`fp16 d`, 8×4-bit sub-scales `4 B`, 2-bit low planes `64 B`, 1-bit high plane `32 B`) using pure symmetric 3-bit integers `q ∈ {-4, -3, -2, -1, 0, +1, +2, +3}` — **zero LUT lookups, zero `vpshufb`/`vpgatherdd` bottlenecks**.
- **True 8×8-Interleaved Repacked Kernels (`block_h3sx8`, `816 B`, zero extra RAM)**:
  - **Zero horizontal reductions (`vphaddd` eliminated)** across all ISAs.
  - **Strict AVX2**: accumulates all 8 `k4` groups in `int16` (`max |acc| = 14336 < 32767`) before a single `vpmaddwd`, eliminating inner-loop widening overhead on EPYC / Haswell / Skylake VPS CPUs.
  - **AVX-512 VNNI & AVX-512**: 64-byte aligned `vpdpbusd` / `vpmaddwd` unrolled 8-row micro-kernels.
  - **ARM64 NEON**: native `vdotq_s32` (ARMv8.2+DOTPROD / Apple Silicon / Graviton 3–4) + ARMv8.0 fallback (Raspberry Pi 4), both verified bit-exact under `qemu-aarch64`.
- **Native Block-32 Cholesky GPTQ (`--imatrix`)**: built directly into `llama-quantize` with automatic `ffn_down` ratio fix (`qs.i_ffn_down < qs.n_ffn_down / 8` kept in `Q4_K` instead of 100% of `ffn_down`).
- **Automatic Low RAM (`LLAMA_LOAD_MODE_AUTO`)**: automatically disables `mmap` when loading repacked DT/T25S/H3S models so OS virtual memory never doubles RSS.

## Verified Kernel Benchmarks (`repacked H3S` vs `repacked Q4_K_8x8`)

Measured via `tests/test_h3s_parity.cpp --bench` (same machine, same `ggml_mul_mat` dispatcher):

### Strict AVX2-Only (`-march=haswell -mno-avx512f -mfma -mf16c`, simulating EPYC/Skylake VPS)

| Shape (`N×K`) | Batch (`nr`) | Threads | `Q4_K_8x8` | `H3S` (`3.1875 bpw`) | Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `4096×4096` | 1 | 1T | 0.750 ms | **0.725 ms** | **1.03x (+3.4%)** |
| `4096×4096` | 1 | 2T | 0.444 ms | **0.408 ms** | **1.09x (+8.9%)** |
| `4096×4096` | 32 | 1T | 10.474 ms | **9.760 ms** | **1.07x (+7.3%)** |
| `4096×4096` | 32 | 2T | 5.504 ms | **4.510 ms** | **1.22x (+22.0%)** |
| `12288×4096` | 1 | 1T | 2.379 ms | **1.820 ms** | **1.31x (+30.7%)** |
| `12288×4096` | 1 | 2T | 1.336 ms | **1.236 ms** | **1.08x (+8.1%)** |
| `12288×4096` | 32 | 1T | 32.416 ms | **26.118 ms** | **1.24x (+24.1%)** |
| `12288×4096` | 32 | 2T | 16.049 ms | **13.837 ms** | **1.16x (+16.0%)** |

### Native AVX-512 VNNI (Intel Xeon 6985P-C)

| Shape (`N×K`) | Batch (`nr`) | Threads | `Q4_K_8x8` | `H3S` (`3.1875 bpw`) | Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `4096×4096` | 1 | 1T | 0.578 ms | **0.494 ms** | **1.17x (+16.9%)** |
| `4096×4096` | 1 | 2T | 0.309 ms | **0.249 ms** | **1.24x (+24.3%)** |
| `4096×4096` | 32 | 1T | 6.832 ms | **6.381 ms** | **1.07x (+7.1%)** |
| `4096×4096` | 32 | 2T | 3.521 ms | **3.155 ms** | **1.12x (+11.6%)** |
| `12288×4096` | 1 | 1T | 2.315 ms | **2.005 ms** | **1.15x (+15.5%)** |
| `12288×4096` | 1 | 2T | 1.298 ms | **1.096 ms** | **1.18x (+18.5%)** |
| `12288×4096` | 32 | 1T | 22.730 ms | **20.281 ms** | **1.12x (+12.1%)** |
| `12288×4096` | 32 | 2T | 11.187 ms | **10.154 ms** | **1.10x (+10.2%)** |

### Parity Verification Across All ISAs

- **x86 AVX-512 VNNI**: `vec_dot` max_rel `8.146e-06`, repacked (`nr = 1, 2, 7, 8, 13`) max_rel `2.511e-05–2.579e-05` — **PASSED**
- **x86 Strict AVX2**: repacked (`nr = 1, 2, 7, 8, 13`) max_rel `2.511e-05–2.579e-05` — **PASSED**
- **ARM64 NEON DOTPROD (`-march=armv8.2-a+dotprod+fp16`)** under `qemu-aarch64`: max_rel `0.000e+00–2.896e-05` — **PASSED**
- **ARM64 NEON Baseline (`-march=armv8-a`)** under `qemu-aarch64`: max_rel `0.000e+00–2.896e-05` — **PASSED**

## Quick Start

```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
git checkout c4b6890f8ae6051f1e6be32637de1319fc58fb61
git apply /path/to/llama_dt_v8.0.patch

cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc) --target llama-quantize llama-bench llama-perplexity llama-server
```

### Quantize a Model to `H3S` (with imatrix)

```bash
./build/bin/llama-quantize --imatrix imatrix.gguf model-Q8_0.gguf model-H3S.gguf H3S
```

### Benchmark & Perplexity

```bash
./build/bin/llama-bench -m model-H3S.gguf -t $(nproc) -p 128 -n 128
./build/bin/llama-perplexity -m model-H3S.gguf -f wikitext-2-raw/wiki.test.raw -c 512 --chunks 20 -t $(nproc)
```
