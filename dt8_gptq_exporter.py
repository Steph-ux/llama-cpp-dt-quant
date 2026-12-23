#!/usr/bin/env python3
"""
DT8 / DT4 GPTQ Exporter for llama.cpp:
  - `--format dt8`: GGML_TYPE_F32 = 0
GGML_TYPE_DT8 = 147 (3.625 bpw, FWHT-256 3-bit asymmetric, 116 B / 256 weights)
  - `--format dt4`: GGML_TYPE_DT4 = 148 (2.5625 bpw, FWHT-256 4D VQ 64-entry, 82 B / 256 weights)
  - `--format dt4s`: GGML_TYPE_DT4S = 149 (2.8125 bpw, FWHT-256 4D VQ + 16x4-bit sub-block scales, 90 B / 256 weights)
  - `--format dt18s`: GGML_TYPE_DT18S = 150 (1.8125 bpw, FWHT-256 4D Antipodal 32-entry VQ + 16x4-bit lane scales, 58 B / 256 weights)
  - `--format d4ps32`: GGML_TYPE_D4PS32 = 152 (2.5625 bpw, FWHT-256 4D D4+1/4 Shifted Lattice 32-entry VQ + 16x4-bit lane scales, 82 B / 256 weights)
  - `--format t25s`: GGML_TYPE_T25S = 153 (2.8125 bpw, FWHT-256 2D Circular Bitshift Trellis + 16x4-bit sub-scales, 90 B / 256 weights)

Calibrates a HuggingFace causal LM (e.g. Qwen/Qwen3-4B, mistralai/Mistral-7B-Instruct-v0.3)
layer-by-layer with true Hessian-rotated GPTQ in the FWHT-256 domain (scalar GPTQ for DT8,
exact Block-4D Hessian-weighted VQ-GPTQ for DT4), packs weights into bit-exact GGUF blocks,
and surgically writes them into a base GGUF v3 file (keeping `token_embd`, `attn_v`,
`ffn_down`, and norms untouched from the base GGUF).

Usage (GPU T4/L4/A100 on Kaggle/Colab or local CUDA):
    python3 dt8_gptq_exporter.py \
        --format dt4 \
        --hf-model Qwen/Qwen3-4B \
        --base-gguf /path/to/Qwen3-4B-DT4.gguf \
        --out-gguf /path/to/Qwen3-4B-DT4-GPTQ.gguf \
        --nsamples 128 --seqlen 512 --damp 0.01
"""

import argparse
import gc
import math
import os
import pickle
import struct
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Exact DT8 / DT4 / DT9 constants (must match ggml/src/ggml-dt9.h & ggml-common.h)
# ---------------------------------------------------------------------------
GGML_TYPE_F32 = 0
GGML_TYPE_DT8 = 147
LLAMA_FTYPE_MOSTLY_DT8 = 147
QK_DT8 = 256
BLOCK_DT8_BYTES = 116

GGML_TYPE_DT4 = 148
LLAMA_FTYPE_MOSTLY_DT4 = 148
QK_DT4 = 256
BLOCK_DT4_BYTES = 82

GGML_TYPE_DT4S = 149
LLAMA_FTYPE_MOSTLY_DT4S = 149
QK_DT4S = 256
BLOCK_DT4S_BYTES = 90

GGML_TYPE_DT18S = 150
LLAMA_FTYPE_MOSTLY_DT18S = 150
QK_DT18S = 256
BLOCK_DT18S_BYTES = 58

GGML_TYPE_D4PS32 = 152
LLAMA_FTYPE_MOSTLY_D4PS32 = 152
QK_D4PS32 = 256
BLOCK_D4PS32_BYTES = 82

# Exact 32-entry 4D D4+1/4 Shifted Lattice Codebook matching D4PS32_CB0..3_PAR in ggml-dt9.h
# Stored in C as CB[k] = 4*a[k] - 1 in {1, 5, 9}; here a[k] = (CB[k] + 1) / 4 in {0.5, 1.5, 2.5}.
D4PS32_CB0_RAW = np.array([
    1, 1, 1, 1, 5, 1, 1, 1, 5, 5, 5, 1, 1, 1, 1, 5,
    5, 5, 9, 1, 1, 1, 1, 1, 1, 5, 5, 5, 5, 9, 9, 9,
], dtype=np.uint8)
D4PS32_CB1_RAW = np.array([
    1, 1, 1, 5, 1, 1, 5, 5, 1, 1, 5, 1, 1, 5, 9, 1,
    5, 5, 1, 1, 1, 5, 5, 9, 9, 1, 1, 5, 9, 1, 1, 5,
], dtype=np.uint8)
D4PS32_CB2_RAW = np.array([
    1, 1, 5, 1, 1, 5, 1, 5, 1, 5, 1, 1, 9, 5, 1, 5,
    1, 5, 1, 5, 9, 1, 9, 1, 5, 1, 9, 5, 1, 1, 5, 1,
], dtype=np.uint8)
D4PS32_CB3_PAR_RAW = np.array([
    1, 133, 129, 129, 129, 5, 5, 1, 5, 1, 1, 9, 1, 133, 1, 133,
    133, 129, 1, 137, 133, 137, 129, 133, 129, 137, 129, 5, 129, 133, 129, 129,
], dtype=np.uint8)
D4PS32_CB_ABS_NP = (
    np.stack([D4PS32_CB0_RAW, D4PS32_CB1_RAW, D4PS32_CB2_RAW, D4PS32_CB3_PAR_RAW & 0x0F], axis=1).astype(np.float32) + 1.0
) * 0.25  # (32, 4) in {0.5, 1.5, 2.5}
D4PS32_CB_PAR_NP = ((D4PS32_CB3_PAR_RAW >> 7) & 1).astype(np.int32)  # (32,) parity bit
D4PS32_CB_NORM2_NP = np.sum(D4PS32_CB_ABS_NP * D4PS32_CB_ABS_NP, axis=1).astype(np.float32)

GGML_TYPE_T25S = 153
LLAMA_FTYPE_MOSTLY_T25S = 153
QK_T25S = 256
BLOCK_T25S_BYTES = 90
T25S_LUT_SCALE = 2.845248 / 120.0

# Exact 128-entry 2D int8 LUT matching T25S_LUT0_I8 / T25S_LUT1_I8 in ggml-dt9.h
T25S_LUT0_I8 = np.array([
      63,   31,   34,  -40,   -2,  120,    4,   79,  -28,  -23,   -4,   14,  -57,   32,  -34,   14,
      26,  -54,   31,  -78,   36,   64,   38,   19,  -39,   -5,   18,   43,   -1,   -8,  -73,  -24,
    -102,   57,   -8,   51,  -37,   32,   20,  -75,  -21,  -17,   68,  -42,   88,   -7,   51,   71,
     -13,   38,   13,   45,  -39,   64,   62,  -17,  -18,   12,   92,    6,   59,    0,  107,   32,
     -63,  -31,  -34,   40,    2, -120,   -4,  -79,   28,   23,    4,  -14,   57,  -32,   34,  -14,
     -26,   54,  -31,   78,  -36,  -64,  -38,  -19,   39,    5,  -18,  -43,    1,    8,   73,   24,
     102,  -57,    8,  -51,   37,  -32,  -20,   75,   21,   17,  -68,   42,  -88,    7,  -51,  -71,
      13,  -38,  -13,  -45,   39,  -64,  -62,   17,   18,  -12,  -92,   -6,  -59,    0, -107,  -32,
], dtype=np.int8)

T25S_LUT1_I8 = np.array([
      41,  -63, -113,   15,  -45,    5,  -19,  -12, -116,   32,  -75,   -4,   -6,   41,  -13,   25,
      84,  -25,   41,  -24,   -2,   -8,  -31,  -38,  -53,   58,   -7,  -63,   13,  -32,   47,  -13,
     -54,  -60,  -35,  -33,  -29,    8,  -50,   85,   20,  -62,   50,  -65,  -20,   -9,  -10,   95,
      66,  -10,    6,   25,   40,  -31,   10,  -55,  -21,  -15,   17,  -34,   72,  -96,  -48,  -85,
     -41,   63,  113,  -15,   45,   -5,   19,   12,  116,  -32,   75,    4,    6,  -41,   13,  -25,
     -84,   25,  -41,   24,    2,    8,   31,   38,   53,  -58,    7,   63,  -13,   32,  -47,   13,
      54,   60,   35,   33,   29,   -8,   50,  -85,  -20,   62,  -50,   65,   20,    9,   10,  -95,
     -66,   10,   -6,  -25,  -40,   31,  -10,   55,   21,   15,  -17,   34,  -72,   96,   48,   85,
], dtype=np.int8)


# Exact 32-entry 4D Antipodal Signed Codebook matching DT18S_CB0..3 in ggml-dt9.h
DT18S_CB_NP = np.array([
    [ 27,  16, -41,   1], [ 30, -40,  16,  20], [ 20,  44,  32,   0], [  4,  15,  30, -53],
    [ 60,  -2,   8, -26], [  5,  -6, -43, -51], [ 12, -51,   9, -42], [ 55,  16,  -3,  48],
    [ 66, -57, -59,  -4], [ 47,  78, -14, -54], [ 25, -50,  90, -28], [ 65,   7,  86,  19],
    [  8, -27,-108,  30], [ 55,  98, -25,  27], [  1,  79, -79, -42], [ 33, -98, -20,  57],
    [ 18,  24, -15,-117], [ 97,  17, -49, -56], [ 65, -40,  47,  84], [ 73,  38, -91,  23],
    [108,  55,  29,   0], [101, -63,  36,  -9], [ 13,  55, -52,  99], [ 53, -27, -57,  95],
    [ 57, -63, -29, -88], [ 11,  97,  74,  27], [ 75,  -9,  57, -83], [ 30,-120,  17, -21],
    [118, -13, -21,  38], [ 50,  56,  40,  95], [ 46,  74,  69, -63], [ 18,  -7,-112, -62],
], dtype=np.float32)
DT18S_CB_NORM2_NP = np.sum(DT18S_CB_NP * DT18S_CB_NP, axis=1).astype(np.float32)
DT18S_CB_RMS = 54.96

DT9_SIGN_MASK = [
    0x9E3779B97F4A7C15,
    0xBF58476D1CE4E5B9,
    0x94D049BB133111EB,
    0xD6E8FEB86659FD93,
]

# Universal Gaussian 4D uint8 Codebook (must match DT4_CB0..3 in ggml-dt9.h verbatim)
DT4_CB0 = np.array([
    10, 31, 11, 11, 10, 32, 36, 34, 14, 15, 56, 12, 14, 13, 40, 40,
    16, 13, 47, 15, 61, 15, 64, 45, 69, 37, 46, 14, 43, 16, 20, 17,
    87, 19, 19, 17, 49, 65, 56, 24, 49, 14, 61, 86, 93, 21, 19, 21,
    59, 100, 25, 94, 70, 60, 21, 124, 24, 28, 27, 87, 28, 75, 28, 74,
], dtype=np.float32)

DT4_CB1 = np.array([
    11, 13, 34, 12, 11, 14, 15, 40, 38, 33, 13, 14, 38, 60, 12, 14,
    12, 15, 41, 61, 40, 14, 14, 38, 16, 37, 71, 67, 63, 40, 44, 48,
    16, 70, 14, 91, 15, 44, 25, 15, 68, 49, 15, 56, 18, 19, 94, 22,
    69, 22, 103, 60, 98, 53, 71, 26, 36, 67, 23, 72, 127, 26, 92, 25,
], dtype=np.float32)

DT4_CB2 = np.array([
    11, 12, 12, 35, 15, 14, 39, 15, 42, 11, 13, 49, 34, 16, 15, 44,
    68, 39, 12, 13, 20, 13, 44, 57, 17, 36, 13, 54, 40, 79, 66, 15,
    17, 42, 76, 18, 80, 43, 16, 46, 18, 54, 59, 14, 63, 112, 19, 20,
    79, 25, 59, 53, 26, 67, 102, 24, 108, 28, 80, 24, 22, 105, 71, 35,
], dtype=np.float32)

DT4_CB3 = np.array([
    13, 9, 15, 13, 40, 31, 11, 13, 11, 47, 15, 33, 35, 12, 55, 37,
    13, 58, 40, 40, 12, 75, 15, 14, 44, 56, 17, 14, 16, 14, 41, 74,
    16, 44, 52, 18, 18, 40, 79, 86, 58, 74, 61, 22, 22, 20, 66, 115,
    23, 61, 19, 20, 24, 71, 22, 22, 61, 106, 100, 69, 30, 36, 67, 108,
], dtype=np.float32)

# (64, 4) float32 codebook matrix and precomputed squared L2 norms + RMS
DT4_CB_NP = np.stack([DT4_CB0, DT4_CB1, DT4_CB2, DT4_CB3], axis=1)  # (64, 4)
DT4_CB_NORM2_NP = np.sum(DT4_CB_NP * DT4_CB_NP, axis=1)              # (64,)
DT4_CB_RMS = float(np.sqrt(np.sum(DT4_CB_NORM2_NP, dtype=np.float64) / (64.0 * 4.0)))


def build_dt9_signs_np() -> np.ndarray:
    """Return length-256 float32 sign vector (+1.0 / -1.0) matching ggml-dt9.h."""
    signs = np.ones(256, dtype=np.float32)
    for g in range(4):
        m = DT9_SIGN_MASK[g]
        for i in range(64):
            if (m >> i) & 1:
                signs[g * 64 + i] = -1.0
    return signs


def build_fwht_256_np() -> np.ndarray:
    """Return 256x256 orthonormal Sylvester Hadamard matrix (H @ H.T == I)."""
    h = np.array([[1.0]], dtype=np.float32)
    for _ in range(8):
        h = np.block([[h, h], [h, -h]])
    h *= (1.0 / 16.0)
    return h


def build_dt8_transform_np() -> np.ndarray:
    """
    Return Q = diag(signs) @ H_256 (256x256 orthogonal, float32).
    Forward (matching quantize_row_dt8_ref / dt4_ref):  w_rot = w @ Q   (apply signs, then FWHT)
    Inverse (matching dequantize_row_dt8 / dt4):        w     = w_rot @ Q.T  (FWHT, then apply signs)
    """
    signs = build_dt9_signs_np()
    h256 = build_fwht_256_np()
    return (signs[:, None] * h256).astype(np.float32)


def pack_dt8_blocks_np(
    d_sup_fp16: np.ndarray,
    m_sup_fp16: np.ndarray,
    ds_u8: np.ndarray,
    ms_i8: np.ndarray,
    q_u8: np.ndarray,
) -> bytes:
    """
    Pack quantized DT8 block arrays into raw bytes matching `struct block_dt8` (116 B):
        ggml_half d;       // 2 B  (offset 0)
        ggml_half m;       // 2 B  (offset 2)
        uint8_t   ds[8];   // 8 B  (offset 4)
        int8_t    ms[8];   // 8 B  (offset 12)
        uint8_t   ql[64];  // 64 B (offset 20)
        uint8_t   qh[32];  // 32 B (offset 84)
    """
    n_blocks = d_sup_fp16.size
    d_f16 = np.ascontiguousarray(d_sup_fp16.reshape(n_blocks), dtype="<f2")
    m_f16 = np.ascontiguousarray(m_sup_fp16.reshape(n_blocks), dtype="<f2")
    ds = np.ascontiguousarray(ds_u8.reshape(n_blocks, 8), dtype=np.uint8)
    ms = np.ascontiguousarray(ms_i8.reshape(n_blocks, 8), dtype=np.int8)
    q = np.ascontiguousarray(q_u8.reshape(n_blocks, 4, 64), dtype=np.uint8)

    # ql[64]: 4 chunks of 64, 2 low bits per weight packed at shift 2*c
    lo = q & np.uint8(3)
    ql = (
        lo[:, 0, :]
        | (lo[:, 1, :] << np.uint8(2))
        | (lo[:, 2, :] << np.uint8(4))
        | (lo[:, 3, :] << np.uint8(6))
    ).astype(np.uint8)

    # qh[32]: 4 x uint64 little-endian masks (high bit = (q >> 2) & 1)
    hi = ((q >> np.uint8(2)) & np.uint8(1)).astype(np.uint8)
    qh = np.packbits(hi, axis=2, bitorder="little").reshape(n_blocks, 32)

    out = np.empty((n_blocks, BLOCK_DT8_BYTES), dtype=np.uint8)
    out[:, 0:2] = d_f16.view(np.uint8).reshape(n_blocks, 2)
    out[:, 2:4] = m_f16.view(np.uint8).reshape(n_blocks, 2)
    out[:, 4:12] = ds
    out[:, 12:20] = ms.view(np.uint8)
    out[:, 20:84] = ql
    out[:, 84:116] = qh
    return out.tobytes()


def pack_dt4_blocks_np(
    d_fp16: np.ndarray,
    sgn_bits: np.ndarray,
    idx_u8: np.ndarray,
) -> bytes:
    """
    Pack quantized DT4 block arrays into raw bytes matching `struct block_dt4` (82 B):
        ggml_half d;          // 2 B  (offset 0)
        uint8_t   sgn[32];    // 32 B (offset 2): 4 x 64-bit little-endian sign masks (1 = negative)
        uint8_t   idx_lo[32]; // 32 B (offset 34): low 4 bits of 64 indices
        uint8_t   idx_hi[16]; // 16 B (offset 66): high 2 bits of 64 indices
    Inputs have leading shape (M, nb) or (N_blocks,):
        d_fp16:   float16 (...,)
        sgn_bits: uint8   (..., 4, 64) with values 0 or 1 (1 = negative)
        idx_u8:   uint8   (..., 64)    with values 0..63
    """
    n_blocks = d_fp16.size
    d_f16 = np.ascontiguousarray(d_fp16.reshape(n_blocks), dtype="<f2")
    sgn = np.ascontiguousarray(sgn_bits.reshape(n_blocks, 4, 64), dtype=np.uint8)
    idx = np.ascontiguousarray(idx_u8.reshape(n_blocks, 64), dtype=np.uint8)

    # sgn[32]: 4 x uint64 little-endian masks
    sgn_packed = np.packbits(sgn, axis=2, bitorder="little").reshape(n_blocks, 32)

    # idx_lo[32]: (idx[j] & 0x0F) | ((idx[j + 32] & 0x0F) << 4)
    idx_lo = ((idx[:, 0:32] & np.uint8(0x0F)) | ((idx[:, 32:64] & np.uint8(0x0F)) << np.uint8(4))).astype(np.uint8)

    # idx_hi[16]: high 2 bits of idx[j + 0, 16, 32, 48] at shifts 0, 2, 4, 6
    hi = ((idx >> np.uint8(4)) & np.uint8(0x03)).astype(np.uint8)
    idx_hi = (
        hi[:, 0:16]
        | (hi[:, 16:32] << np.uint8(2))
        | (hi[:, 32:48] << np.uint8(4))
        | (hi[:, 48:64] << np.uint8(6))
    ).astype(np.uint8)

    out = np.empty((n_blocks, BLOCK_DT4_BYTES), dtype=np.uint8)
    out[:, 0:2] = d_f16.view(np.uint8).reshape(n_blocks, 2)
    out[:, 2:34] = sgn_packed
    out[:, 34:66] = idx_lo
    out[:, 66:82] = idx_hi
    return out.tobytes()


def pack_dt4s_blocks_np(
    d_fp16: np.ndarray,
    sc_u8: np.ndarray,
    sgn_bits: np.ndarray,
    idx_u8: np.ndarray,
) -> bytes:
    """
    Pack quantized DT4S block arrays into raw bytes matching `struct block_dt4s` (90 B):
        ggml_half d;          // 2 B  (offset 0): fp16 super-scale
        uint8_t   sc[8];      // 8 B  (offset 2): 16x 4-bit sub-block scales (q+1 in 1..16)
        uint8_t   sgn[32];    // 32 B (offset 10): 4 x 64-bit little-endian sign masks
        uint8_t   idx_lo[32]; // 32 B (offset 42): low 4 bits of 64 indices
        uint8_t   idx_hi[16]; // 16 B (offset 74): high 2 bits of 64 indices
    Inputs have leading shape (M, nb) or (N_blocks,):
        d_fp16:   float16 (...,)
        sc_u8:    uint8   (..., 16)    with values 0..15 (effective scale = d * (q + 1))
        sgn_bits: uint8   (..., 4, 64) with values 0 or 1 (1 = negative)
        idx_u8:   uint8   (..., 64)    with values 0..63
    """
    n_blocks = d_fp16.size
    d_f16 = np.ascontiguousarray(d_fp16.reshape(n_blocks), dtype="<f2")
    sc = np.ascontiguousarray(sc_u8.reshape(n_blocks, 16), dtype=np.uint8)
    sgn = np.ascontiguousarray(sgn_bits.reshape(n_blocks, 4, 64), dtype=np.uint8)
    idx = np.ascontiguousarray(idx_u8.reshape(n_blocks, 64), dtype=np.uint8)

    # sc[8]: low nibble = lane m (0..7), high nibble = lane m+8 (8..15)
    sc_packed = ((sc[:, 0:8] & np.uint8(0x0F)) | ((sc[:, 8:16] & np.uint8(0x0F)) << np.uint8(4))).astype(np.uint8)

    # sgn[32]: 4 x uint64 little-endian masks
    sgn_packed = np.packbits(sgn, axis=2, bitorder="little").reshape(n_blocks, 32)

    # idx_lo[32]: (idx[j] & 0x0F) | ((idx[j + 32] & 0x0F) << 4)
    idx_lo = ((idx[:, 0:32] & np.uint8(0x0F)) | ((idx[:, 32:64] & np.uint8(0x0F)) << np.uint8(4))).astype(np.uint8)

    # idx_hi[16]: high 2 bits of idx[j + 0, 16, 32, 48] at shifts 0, 2, 4, 6
    hi = ((idx >> np.uint8(4)) & np.uint8(0x03)).astype(np.uint8)
    idx_hi = (
        hi[:, 0:16]
        | (hi[:, 16:32] << np.uint8(2))
        | (hi[:, 32:48] << np.uint8(4))
        | (hi[:, 48:64] << np.uint8(6))
    ).astype(np.uint8)

    out = np.empty((n_blocks, BLOCK_DT4S_BYTES), dtype=np.uint8)
    out[:, 0:2] = d_f16.view(np.uint8).reshape(n_blocks, 2)
    out[:, 2:10] = sc_packed
    out[:, 10:42] = sgn_packed
    out[:, 42:74] = idx_lo
    out[:, 74:90] = idx_hi
    return out.tobytes()


def pack_dt18s_blocks_np(
    d_fp16: np.ndarray,
    sc_u8: np.ndarray,
    sgn_bits: np.ndarray,
    idx_u8: np.ndarray,
) -> bytes:
    """
    Pack quantized DT18S block arrays into raw bytes matching `struct block_dt18s` (58 B):
        ggml_half d;          // 2 B  (offset 0): fp16 super-scale
        uint8_t   sc[8];      // 8 B  (offset 2): 16x 4-bit lane scales (q+1 in 1..16)
        uint8_t   sgn[8];     // 8 B  (offset 10): 64-bit antipodal sign mask (little-endian)
        uint8_t   idx_lo[32]; // 32 B (offset 18): low 4 bits of 64 5-bit indices
        uint8_t   idx_hi[8];  // 8 B  (offset 50): bit 4 of 64 5-bit indices (64-bit mask)

    Shapes:
      d_fp16:   (...,) float16
      sc_u8:    (..., 16) uint8 in [0..15]
      sgn_bits: (..., 64) uint8 in {0, 1}
      idx_u8:   (..., 64) uint8 in [0..31]
    """
    d_f16 = np.ascontiguousarray(d_fp16, dtype=np.float16).reshape(-1)
    n_blocks = d_f16.shape[0]
    sc = np.ascontiguousarray(sc_u8, dtype=np.uint8).reshape(n_blocks, 16)
    sgn = np.ascontiguousarray(sgn_bits, dtype=np.uint8).reshape(n_blocks, 64)
    idx = np.ascontiguousarray(idx_u8, dtype=np.uint8).reshape(n_blocks, 64)

    sc_packed = ((sc[:, 0:8] & np.uint8(0x0F)) | ((sc[:, 8:16] & np.uint8(0x0F)) << np.uint8(4))).astype(np.uint8)
    sgn_packed = np.packbits(sgn, axis=1, bitorder="little")  # (n_blocks, 8)
    idx_lo = ((idx[:, 0:32] & np.uint8(0x0F)) | ((idx[:, 32:64] & np.uint8(0x0F)) << np.uint8(4))).astype(np.uint8)
    idx_hi = np.packbits((idx >> np.uint8(4)) & np.uint8(1), axis=1, bitorder="little")  # (n_blocks, 8)

    out = np.empty((n_blocks, BLOCK_DT18S_BYTES), dtype=np.uint8)
    out[:, 0:2] = d_f16.view(np.uint8).reshape(n_blocks, 2)
    out[:, 2:10] = sc_packed
    out[:, 10:18] = sgn_packed
    out[:, 18:50] = idx_lo
    out[:, 50:58] = idx_hi
    return out.tobytes()


def pack_d4ps32_blocks_np(
    d_fp16: np.ndarray,
    sc_u8: np.ndarray,
    sgn_bits: np.ndarray,
    idx_u8: np.ndarray,
) -> bytes:
    """
    Pack quantized D4PS32 block arrays into raw bytes matching `struct block_d4ps32` (82 B):
        ggml_half d;          // 2 B  (offset 0): fp16 super-scale (already scaled by 0.25)
        uint8_t   sc[8];      // 8 B  (offset 2): 16x 4-bit sub-block scales (q+1 in 1..16)
        uint8_t   sgn[32];    // 32 B (offset 10): 4 x 64-bit LE masks [s0, s1, s2, gm]
        uint8_t   idx_lo[32]; // 32 B (offset 42): low 4 bits of 64 5-bit indices
        uint8_t   idx_hi[8];  // 8 B  (offset 74): 64-bit LE mask of bit 4 of 64 indices
    Inputs have leading shape (M, nb) or (N_blocks,):
        d_fp16:   float16 (...,)
        sc_u8:    uint8   (..., 16)    with values 0..15 (decoded as sc + 1 in 1..16)
        sgn_bits: uint8   (..., 4, 64) with values 0 or 1 for [b0, b1, b2, gb]
        idx_u8:   uint8   (..., 64)    with values 0..31
    """
    n_blocks = d_fp16.size
    d_f16 = np.ascontiguousarray(d_fp16.reshape(n_blocks), dtype="<f2")
    sc = np.ascontiguousarray(sc_u8.reshape(n_blocks, 16), dtype=np.uint8)
    sgn = np.ascontiguousarray(sgn_bits.reshape(n_blocks, 4, 64), dtype=np.uint8)
    idx = np.ascontiguousarray(idx_u8.reshape(n_blocks, 64), dtype=np.uint8)

    sc_packed = ((sc[:, 0:8] & np.uint8(0x0F)) | ((sc[:, 8:16] & np.uint8(0x0F)) << np.uint8(4))).astype(np.uint8)
    sgn_packed = np.packbits(sgn, axis=2, bitorder="little").reshape(n_blocks, 32)
    idx_lo = ((idx[:, 0:32] & np.uint8(0x0F)) | ((idx[:, 32:64] & np.uint8(0x0F)) << np.uint8(4))).astype(np.uint8)
    hi = ((idx >> np.uint8(4)) & np.uint8(1)).astype(np.uint8)
    idx_hi = np.packbits(hi, axis=1, bitorder="little").reshape(n_blocks, 8)

    out = np.empty((n_blocks, BLOCK_D4PS32_BYTES), dtype=np.uint8)
    out[:, 0:2] = d_f16.view(np.uint8).reshape(n_blocks, 2)
    out[:, 2:10] = sc_packed
    out[:, 10:42] = sgn_packed
    out[:, 42:74] = idx_lo
    out[:, 74:82] = idx_hi
    return out.tobytes()


def pack_t25s_blocks_np(
    d_fp16: np.ndarray,
    sc_u8: np.ndarray,
    b_lo_u8: np.ndarray,
    hi_u8: np.ndarray,
) -> bytes:
    """
    Pack quantized T25S block arrays into raw bytes matching `struct block_t25s` (90 B):
        ggml_half d;          // 2 B  (offset 0): fp16 super-scale (max_rms)
        uint8_t   sc[8];      // 8 B  (offset 2): 16x 4-bit sub-block scales (q+1 in 1..16)
        uint8_t   hi_even[8]; // 8 B  (offset 10): 64-bit LE mask of bit 6 for even pairs (i=2*b)
        uint8_t   hi_odd[8];  // 8 B  (offset 18): 64-bit LE mask of bit 6 for odd pairs (i=2*b+1)
        uint8_t   rings[64];  // 64 B (offset 26): 8 x uint64_t LE circular rings pre-rotated left by 2 bits
    Inputs have leading shape (M, nb) or (N_blocks,):
        d_fp16:  float16 (...,)
        sc_u8:   uint8   (..., 16)    values 0..15 (decoded as sc + 1 in 1..16)
        b_lo_u8: uint8   (..., 8, 16) values 0..15 per ring c=0..7, step i=0..15
        hi_u8:   uint8   (..., 8, 16) values 0..1  per ring c=0..7, step i=0..15
    """
    n_blocks = d_fp16.size
    d_f16 = np.ascontiguousarray(d_fp16.reshape(n_blocks), dtype="<f2")
    sc = np.ascontiguousarray(sc_u8.reshape(n_blocks, 16), dtype=np.uint8)
    b_lo = np.ascontiguousarray(b_lo_u8.reshape(n_blocks, 8, 16), dtype=np.uint64)
    hi = np.ascontiguousarray(hi_u8.reshape(n_blocks, 8, 16), dtype=np.uint8)

    # 16x 4-bit scales: low nibbles m=0..7, high nibbles m=8..15
    sc_packed = ((sc[:, 0:8] & np.uint8(0x0F)) | ((sc[:, 8:16] & np.uint8(0x0F)) << np.uint8(4))).astype(np.uint8)

    # hi_even: j = 8*c + b, i = 2*b; hi_odd: j = 8*c + b, i = 2*b + 1
    hi_even_bits = hi[:, :, 0::2].reshape(n_blocks, 64)
    hi_odd_bits = hi[:, :, 1::2].reshape(n_blocks, 64)
    hi_even_packed = np.packbits(hi_even_bits, axis=1, bitorder="little").reshape(n_blocks, 8)
    hi_odd_packed = np.packbits(hi_odd_bits, axis=1, bitorder="little").reshape(n_blocks, 8)

    # Pack 16 nibbles per ring into uint64_t and pre-rotate LEFT by 2 bits
    shifts = (np.arange(16, dtype=np.uint64) * np.uint64(4)).reshape(1, 1, 16)
    r_raw = np.bitwise_or.reduce((b_lo & np.uint64(0x0F)) << shifts, axis=2)  # (n_blocks, 8) uint64
    r_rot = ((r_raw << np.uint64(2)) | (r_raw >> np.uint64(62))).astype("<u8")

    out = np.empty((n_blocks, BLOCK_T25S_BYTES), dtype=np.uint8)
    out[:, 0:2] = d_f16.view(np.uint8).reshape(n_blocks, 2)
    out[:, 2:10] = sc_packed
    out[:, 10:18] = hi_even_packed
    out[:, 18:26] = hi_odd_packed
    out[:, 26:90] = r_rot.view(np.uint8).reshape(n_blocks, 64)
    return out.tobytes()




# ---------------------------------------------------------------------------
# Pure-Python GGUF v3 surgical reader / writer (zero external gguf dependency)
# ---------------------------------------------------------------------------
GGUF_MAGIC = b"GGUF"
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

_SCALAR_FMT = {
    GGUF_TYPE_UINT8: "<B",
    GGUF_TYPE_INT8: "<b",
    GGUF_TYPE_UINT16: "<H",
    GGUF_TYPE_INT16: "<h",
    GGUF_TYPE_UINT32: "<I",
    GGUF_TYPE_INT32: "<i",
    GGUF_TYPE_FLOAT32: "<f",
    GGUF_TYPE_BOOL: "<B",
    GGUF_TYPE_UINT64: "<Q",
    GGUF_TYPE_INT64: "<q",
    GGUF_TYPE_FLOAT64: "<d",
}


def _read_u64(f) -> int:
    return struct.unpack("<Q", f.read(8))[0]


def _read_u32(f) -> int:
    return struct.unpack("<I", f.read(4))[0]


def _read_str(f) -> str:
    n = _read_u64(f)
    return f.read(n).decode("utf-8")


def _write_str(buf: bytearray, s: str) -> None:
    b = s.encode("utf-8")
    buf += struct.pack("<Q", len(b))
    buf += b


def _read_val_raw(f, vtype: int) -> Tuple[bytes, Optional[object]]:
    """Read raw bytes of a GGUF value and optionally decode simple scalars."""
    if vtype in _SCALAR_FMT:
        fmt = _SCALAR_FMT[vtype]
        sz = struct.calcsize(fmt)
        raw = f.read(sz)
        val = struct.unpack(fmt, raw)[0]
        return raw, val
    if vtype == GGUF_TYPE_STRING:
        n_raw = f.read(8)
        n = struct.unpack("<Q", n_raw)[0]
        s_raw = f.read(n)
        return n_raw + s_raw, s_raw.decode("utf-8", errors="replace")
    if vtype == GGUF_TYPE_ARRAY:
        hdr = f.read(12)
        elem_type, count = struct.unpack("<IQ", hdr)
        chunks = [hdr]
        if elem_type in _SCALAR_FMT:
            sz = struct.calcsize(_SCALAR_FMT[elem_type])
            chunks.append(f.read(sz * count))
        else:
            for _ in range(count):
                r, _ = _read_val_raw(f, elem_type)
                chunks.append(r)
        return b"".join(chunks), None
    raise ValueError(f"Unsupported GGUF value type: {vtype}")


def parse_gguf_header(path: str):
    """Parse GGUF v3 header, KV entries (preserving raw bytes), and tensor metadata."""
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"Not a GGUF file: {path}")
        version = _read_u32(f)
        if version < 2:
            raise ValueError(f"Unsupported GGUF version: {version}")
        n_tensors = _read_u64(f)
        n_kv = _read_u64(f)

        kvs = []
        alignment = 32
        arch = ""
        for _ in range(n_kv):
            key = _read_str(f)
            vtype = _read_u32(f)
            raw_val, decoded = _read_val_raw(f, vtype)
            if key == "general.alignment" and isinstance(decoded, int):
                alignment = decoded
            if key == "general.architecture" and isinstance(decoded, str):
                arch = decoded
            kvs.append((key, vtype, raw_val))

        tensors = []
        for _ in range(n_tensors):
            name = _read_str(f)
            n_dims = _read_u32(f)
            dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(n_dims)]
            ggml_type = _read_u32(f)
            offset = _read_u64(f)
            tensors.append(
                {
                    "name": name,
                    "dims": dims,
                    "type": ggml_type,
                    "offset": offset,
                }
            )

        pos = f.tell()
        data_start = ((pos + alignment - 1) // alignment) * alignment
        file_size = os.path.getsize(path)

        # Compute exact byte size of each tensor from sorted offsets
        order = sorted(range(n_tensors), key=lambda i: tensors[i]["offset"])
        for idx_pos, ti in enumerate(order):
            start_off = tensors[ti]["offset"]
            if idx_pos + 1 < n_tensors:
                end_off = tensors[order[idx_pos + 1]]["offset"]
            else:
                end_off = file_size - data_start
            tensors[ti]["nbytes_padded"] = end_off - start_off

    return {
        "version": version,
        "alignment": alignment,
        "arch": arch,
        "kvs": kvs,
        "tensors": tensors,
        "data_start": data_start,
    }



def check_base_gguf_not_awq(base_path: str, hf_model: str, allow_awq: bool = False) -> None:
    """Reject AWQ-scaled base GGUFs when exporting unscaled HF weights (prevents norm/scale mismatch)."""
    if allow_awq or "awq" in (hf_model or "").lower():
        return
    meta = parse_gguf_header(base_path)
    flagged = {}
    for k, vtype, raw_val in meta["kvs"]:
        if vtype == 8 and k in ("general.name", "general.finetune", "general.basename"):
            val = raw_val[8:].decode("utf-8", errors="replace")
            if "awq" in val.lower():
                flagged[k] = val
    if flagged:
        raise ValueError(
            f"Base GGUF '{base_path}' appears to be AWQ-scaled ({flagged}), while --hf-model "
            f"'{hf_model}' is non-AWQ. Mixing AWQ-scaled LayerNorms/projections with unscaled GPTQ "
            f"weights destroys activations (PPL > 200,000). Use a standard non-AWQ base GGUF, or "
            f"pass --allow-awq-base to override."
        )


def write_patched_gguf(
    base_path: str,
    out_path: str,
    replacements: Dict[str, Tuple[int, bytes]],
    new_file_type: int = LLAMA_FTYPE_MOSTLY_DT8,
) -> None:
    """
    Surgically rewrite `base_path` -> `out_path`, replacing tensors listed in
    `replacements = {gguf_tensor_name: (ggml_type_id, raw_bytes)}`.
    All other tensors are copied byte-for-byte with proper alignment.
    """
    meta = parse_gguf_header(base_path)
    alignment = meta["alignment"]

    # Update general.file_type KV
    new_kvs = []
    found_ft = False
    for k, vtype, raw_val in meta["kvs"]:
        if k == "general.file_type":
            new_kvs.append((k, GGUF_TYPE_UINT32, struct.pack("<I", new_file_type)))
            found_ft = True
        else:
            new_kvs.append((k, vtype, raw_val))
    if not found_ft:
        new_kvs.append(("general.file_type", GGUF_TYPE_UINT32, struct.pack("<I", new_file_type)))

    # Compute new tensor offsets
    new_tensors = []
    cur_off = 0
    for t in meta["tensors"]:
        name = t["name"]
        if name in replacements:
            new_type, data_bytes = replacements[name]
            nbytes = len(data_bytes)
        else:
            new_type = t["type"]
            nbytes = t["nbytes_padded"]
        new_tensors.append(
            {
                "name": name,
                "dims": t["dims"],
                "type": new_type,
                "offset": cur_off,
                "src_offset": t["offset"],
                "nbytes": nbytes,
            }
        )
        cur_off = ((cur_off + nbytes + alignment - 1) // alignment) * alignment

    # Serialize header
    hdr = bytearray()
    hdr += GGUF_MAGIC
    hdr += struct.pack("<I", meta["version"])
    hdr += struct.pack("<Q", len(new_tensors))
    hdr += struct.pack("<Q", len(new_kvs))
    for k, vtype, raw_val in new_kvs:
        _write_str(hdr, k)
        hdr += struct.pack("<I", vtype)
        hdr += raw_val
    for t in new_tensors:
        _write_str(hdr, t["name"])
        hdr += struct.pack("<I", len(t["dims"]))
        for d in t["dims"]:
            hdr += struct.pack("<Q", d)
        hdr += struct.pack("<I", t["type"])
        hdr += struct.pack("<Q", t["offset"])

    pad_hdr = ((len(hdr) + alignment - 1) // alignment) * alignment - len(hdr)
    hdr += b"\x00" * pad_hdr

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(base_path, "rb") as fin, open(out_path, "wb") as fout:
        fout.write(hdr)
        data_start_out = len(hdr)
        for t in new_tensors:
            expected_pos = data_start_out + t["offset"]
            cur_pos = fout.tell()
            if cur_pos < expected_pos:
                fout.write(b"\x00" * (expected_pos - cur_pos))
            name = t["name"]
            if name in replacements:
                fout.write(replacements[name][1])
            else:
                fin.seek(meta["data_start"] + t["src_offset"])
                remaining = t["nbytes"]
                while remaining > 0:
                    chunk = fin.read(min(remaining, 16 * 1024 * 1024))
                    if not chunk:
                        break
                    fout.write(chunk)
                    remaining -= len(chunk)


# ---------------------------------------------------------------------------
# Shared Cholesky Helper
# ---------------------------------------------------------------------------
def _compute_cholesky_hinv(H_mat, damp_percent: float = 0.01):
    """Compute upper-triangular Cholesky factor U of H^{-1} (so H^{-1} = U^T U)."""
    import torch

    K = H_mat.shape[0]
    device = H_mat.device
    mean_diag = torch.mean(torch.diag(H_mat)).item()
    if mean_diag <= 0.0:
        mean_diag = 1.0
    idx = torch.arange(K, device=device)
    for mult in (1.0, 2.0, 5.0, 10.0, 50.0):
        H_damped = H_mat.clone()
        H_damped[idx, idx] += damp_percent * mult * mean_diag
        try:
            L = torch.linalg.cholesky(H_damped)
            L_inv = torch.cholesky_inverse(L)
            H_inv = torch.linalg.cholesky(L_inv, upper=True)
            return H_inv
        except RuntimeError:
            continue
    raise RuntimeError("Cholesky failed even with 50x damping")


# ---------------------------------------------------------------------------
# GPU-accelerated DT8-GPTQ Core (PyTorch)
# ---------------------------------------------------------------------------
def _fit_dt8_block_scales_torch(w_blk):
    """
    Vectorized 4-iteration LSQ scale/offset fitting matching `quantize_row_dt8_ref`
    in ggml-quants.c.
    w_blk: torch.Tensor of shape (M, 256), float32 on GPU/CPU.
    """
    import torch

    M = w_blk.shape[0]
    wg = w_blk.view(M, 8, 32)
    wmin = wg.amin(dim=2)
    wmax = wg.amax(dim=2)
    d = (wmax - wmin) / 7.0
    m = wmin.clone()

    active = d > 1e-12
    for _ in range(4):
        inv_d = torch.where(active, 1.0 / d.clamp_min(1e-12), torch.zeros_like(d))
        q = torch.clamp(torch.round((wg - m.unsqueeze(2)) * inv_d.unsqueeze(2)), 0.0, 7.0)
        sq = q.sum(dim=2)
        sq2 = (q * q).sum(dim=2)
        sw = wg.sum(dim=2)
        sqw = (q * wg).sum(dim=2)
        det = 32.0 * sq2 - sq * sq
        valid = active & (det > 1e-9)
        d_new = torch.where(valid, (32.0 * sqw - sq * sw) / det.clamp_min(1e-9), d)
        m_new = torch.where(valid, (sq2 * sw - sq * sqw) / det.clamp_min(1e-9), m)
        upd = valid & (d_new > 1e-12)
        d = torch.where(upd, d_new, d)
        m = torch.where(upd, m_new, m)

    d = torch.where(active, d, torch.zeros_like(d))
    m = torch.where(active, m, wmin)

    d_max = d.amax(dim=1)
    m_max = m.abs().amax(dim=1)

    d_sup_h = (d_max / 255.0).to(torch.float16)
    m_sup_h = (m_max / 127.0).to(torch.float16)
    d_sup = d_sup_h.to(torch.float32)
    m_sup = m_sup_h.to(torch.float32)

    inv_dsup = torch.where(d_sup > 0.0, 1.0 / d_sup.clamp_min(1e-30), torch.zeros_like(d_sup))
    inv_msup = torch.where(m_sup > 0.0, 1.0 / m_sup.clamp_min(1e-30), torch.zeros_like(m_sup))

    ds = torch.clamp(torch.round(d * inv_dsup.unsqueeze(1)), 0.0, 255.0).to(torch.uint8)
    ms = torch.clamp(torch.round(m * inv_msup.unsqueeze(1)), -127.0, 127.0).to(torch.int8)

    d_rec = d_sup.unsqueeze(1) * ds.to(torch.float32)
    m_rec = m_sup.unsqueeze(1) * ms.to(torch.float32)
    return d_sup_h, m_sup_h, ds, ms, d_rec, m_rec


def gptq_quantize_dt8_layer(
    W_orig,
    H_orig,
    Q_mat,
    damp_percent: float = 0.01,
) -> Tuple["torch.Tensor", bytes]:
    """
    Run exact blockwise GPTQ in the FWHT-256 rotated domain for DT8 (3.625 bpw).
    Returns:
      W_deq: (M, K) float32 dequantized weight in original basis
      packed_bytes: exact `M * (K // 256) * 116` bytes for GGUF
    """
    import torch

    M, K = W_orig.shape
    assert K % QK_DT8 == 0, f"K={K} must be divisible by 256"
    nb = K // QK_DT8
    device = W_orig.device

    # 1. Rotate W and H into FWHT-256 domain
    W_rot = torch.matmul(W_orig.view(M, nb, 256), Q_mat).reshape(M, K).clone()

    H_blk = H_orig.view(nb, 256, nb, 256).permute(0, 2, 1, 3)  # (nb, nb, 256, 256)
    H_rot = torch.matmul(Q_mat.T, torch.matmul(H_blk, Q_mat))
    H_rot = H_rot.permute(0, 2, 1, 3).reshape(K, K).contiguous()
    del H_blk

    H_rot = 0.5 * (H_rot + H_rot.T)
    diag = torch.diag(H_rot)
    dead = diag <= 0.0
    if dead.any():
        H_rot[dead, dead] = 1.0
        W_rot[:, dead] = 0.0

    H_inv = _compute_cholesky_hinv(H_rot, damp_percent=damp_percent)
    del H_rot

    d_sup_all = torch.empty((M, nb), dtype=torch.float16, device=device)
    m_sup_all = torch.empty((M, nb), dtype=torch.float16, device=device)
    ds_all = torch.empty((M, nb, 8), dtype=torch.uint8, device=device)
    ms_all = torch.empty((M, nb, 8), dtype=torch.int8, device=device)
    q_all = torch.empty((M, nb, 256), dtype=torch.uint8, device=device)
    W_q_rot = torch.empty((M, K), dtype=torch.float32, device=device)

    for b_idx in range(nb):
        i1 = b_idx * 256
        i2 = i1 + 256

        W1 = W_rot[:, i1:i2].clone()
        Hinv1 = H_inv[i1:i2, i1:i2]
        Err1 = torch.zeros_like(W1)

        d_sup_h, m_sup_h, ds_u8, ms_i8, d_rec, m_rec = _fit_dt8_block_scales_torch(W1)
        d_sup_all[:, b_idx] = d_sup_h
        m_sup_all[:, b_idx] = m_sup_h
        ds_all[:, b_idx, :] = ds_u8
        ms_all[:, b_idx, :] = ms_i8

        Q1_int = torch.empty((M, 256), dtype=torch.uint8, device=device)
        W1_q = torch.empty_like(W1)

        for j in range(256):
            sg = j >> 5
            w = W1[:, j]
            d_j = d_rec[:, sg]
            m_j = m_rec[:, sg]
            inv_d = torch.where(d_j > 1e-12, 1.0 / d_j.clamp_min(1e-12), torch.zeros_like(d_j))
            q_j = torch.where(
                d_j > 1e-12,
                torch.clamp(torch.round((w - m_j) * inv_d), 0.0, 7.0),
                torch.zeros_like(w),
            )
            w_q = d_j * q_j + m_j

            Q1_int[:, j] = q_j.to(torch.uint8)
            W1_q[:, j] = w_q

            h_jj = Hinv1[j, j]
            err = (w - w_q) / h_jj
            Err1[:, j] = err
            if j + 1 < 256:
                W1[:, j + 1 :] -= err.unsqueeze(1) * Hinv1[j, j + 1 :].unsqueeze(0)

        q_all[:, b_idx, :] = Q1_int
        W_q_rot[:, i1:i2] = W1_q

        if i2 < K:
            W_rot[:, i2:] -= torch.matmul(Err1, H_inv[i1:i2, i2:])

    W_deq = torch.matmul(W_q_rot.view(M, nb, 256), Q_mat.T).reshape(M, K).contiguous()
    packed = pack_dt8_blocks_np(
        d_sup_all.cpu().numpy(),
        m_sup_all.cpu().numpy(),
        ds_all.cpu().numpy(),
        ms_all.cpu().numpy(),
        q_all.cpu().numpy(),
    )
    return W_deq, packed


# ---------------------------------------------------------------------------
# GPU-accelerated DT4-GPTQ Core (Exact Block-4D Hessian-Weighted VQ-GPTQ)
# ---------------------------------------------------------------------------
def _fit_dt4_block_scale_torch(w_blk_tuples, cb, cb_norm2):
    """
    Vectorized 3-iteration alternating (nearest 4D codeword, closed-form optimal scale)
    matching `quantize_row_dt4_ref` in ggml-quants.c.
    w_blk_tuples: (M, 64, 4) float32 on device
    cb:           (64, 4) float32 on device
    cb_norm2:     (64,) float32 on device
    Returns:
      d_fp16: (M,) float16
      d_f32:  (M,) float32 (exact fp16-rounded value used by dequantize_row_dt4)
    """
    import torch

    M = w_blk_tuples.shape[0]
    w_abs = w_blk_tuples.abs()  # (M, 64, 4)
    rms = torch.sqrt(torch.mean(w_abs * w_abs, dim=(1, 2)))  # (M,)
    active = rms >= 1e-12
    scale = torch.where(active, rms / (DT4_CB_RMS * 0.85), torch.zeros_like(rms))

    # Precompute w_abs @ cb.T -> (M, 64, 64): dot product of each tuple with all 64 codewords
    dots_raw = torch.matmul(w_abs, cb.T)  # (M, 64, 64)

    for _ in range(3):
        inv_s = torch.where(scale > 1e-12, 1.0 / scale.clamp_min(1e-12), torch.zeros_like(scale))
        # err(m, t, c) = norm2[c] - 2 * inv_s[m] * dots_raw[m, t, c]
        err = cb_norm2.view(1, 1, 64) - (2.0 * inv_s.view(M, 1, 1)) * dots_raw
        best_c = torch.argmin(err, dim=2)  # (M, 64)

        best_dot = torch.gather(dots_raw, 2, best_c.unsqueeze(2)).squeeze(2)  # (M, 64)
        best_n2 = cb_norm2[best_c]  # (M, 64)

        num = best_dot.sum(dim=1)
        den = best_n2.sum(dim=1)
        scale = torch.where(active & (den > 0.0), num / den.clamp_min(1e-12), torch.zeros_like(scale))

    d_fp16 = scale.to(torch.float16)
    d_f32 = d_fp16.to(torch.float32)
    return d_fp16, d_f32


def gptq_quantize_dt4_layer(
    W_orig,
    H_orig,
    Q_mat,
    damp_percent: float = 0.01,
) -> Tuple["torch.Tensor", bytes]:
    """
    Run exact Block-4D Hessian-weighted Vector-Quantized GPTQ in the FWHT-256 domain
    for DT4 (2.5625 bpw, 82 B / 256 weights).

    Inside each 256-column super-block, columns are permuted into 64 contiguous 4-tuples
    I_j = (j, j+64, j+128, j+192). With upper-triangular U = chol(H_perm^{-1}):
      - For each 4-tuple t = 0..63, we pick signs s_t = sign(W_t) and the codeword
        c_t in 0..63 minimizing the EXACT local Hessian-weighted distortion:
            ||(W_t - d * s_t * CB[c]) @ inv(U_{tt})||_2^2
      - We propagate the 4D quantization error via the exact block-OBQ/GPTQ update:
            Err_t = (W_t - Q_t) @ inv(U_{tt})
            W_rem -= Err_t @ U_{t, rem}

    Returns:
      W_deq: (M, K) float32 dequantized weight in original basis
      packed_bytes: exact `M * (K // 256) * 82` bytes for GGUF
    """
    import torch

    M, K = W_orig.shape
    assert K % QK_DT4 == 0, f"K={K} must be divisible by 256"
    nb = K // QK_DT4
    device = W_orig.device

    cb = torch.from_numpy(DT4_CB_NP).to(device=device, dtype=torch.float32)        # (64, 4)
    cb_norm2 = torch.from_numpy(DT4_CB_NORM2_NP).to(device=device, dtype=torch.float32)  # (64,)

    # 1. Rotate W and H into FWHT-256 domain, then permute each 256-block into 64 contiguous 4-tuples:
    #    [0, 64, 128, 192,  1, 65, 129, 193, ...,  63, 127, 191, 255]
    #    Equivalently: Q_perm = Q_mat[:, perm_256] so W_perm = W @ Q_perm, H_perm = Q_perm^T H Q_perm!
    perm_256 = torch.arange(256, device=device).view(4, 64).T.reshape(256)
    Q_perm = Q_mat[:, perm_256].contiguous()  # (256, 256) orthogonal

    W_perm = torch.matmul(W_orig.view(M, nb, 256), Q_perm).reshape(M, K).clone()

    H_blk = H_orig.view(nb, 256, nb, 256).permute(0, 2, 1, 3)  # (nb, nb, 256, 256)
    H_perm = torch.matmul(Q_perm.T, torch.matmul(H_blk, Q_perm))
    H_perm = H_perm.permute(0, 2, 1, 3).reshape(K, K).contiguous()
    del H_blk

    H_perm = 0.5 * (H_perm + H_perm.T)
    diag = torch.diag(H_perm)
    dead = diag <= 0.0
    if dead.any():
        H_perm[dead, dead] = 1.0
        W_perm[:, dead] = 0.0

    H_inv = _compute_cholesky_hinv(H_perm, damp_percent=damp_percent)
    del H_perm

    # Output buffers
    d_all = torch.empty((M, nb), dtype=torch.float16, device=device)
    sgn_all = torch.empty((M, nb, 4, 64), dtype=torch.uint8, device=device)
    idx_all = torch.empty((M, nb, 64), dtype=torch.uint8, device=device)
    W_q_perm = torch.empty((M, K), dtype=torch.float32, device=device)

    # 2. Blockwise 4D VQ-GPTQ over 256-column super-blocks
    for b_idx in range(nb):
        i1 = b_idx * 256
        i2 = i1 + 256

        W1 = W_perm[:, i1:i2].clone()  # (M, 256) in 64x4 tuple order
        Hinv1 = H_inv[i1:i2, i1:i2]
        Err1 = torch.zeros_like(W1)

        # Fit fp16 block scale `d` on current updated 256-block
        d_fp16, d_f32 = _fit_dt4_block_scale_torch(W1.view(M, 64, 4), cb, cb_norm2)
        d_all[:, b_idx] = d_fp16
        d_col = d_f32.unsqueeze(1)  # (M, 1)
        active_row = d_f32 > 0.0    # (M,)

        W1_q = torch.empty_like(W1)
        sgn_blk = torch.zeros((M, 64, 4), dtype=torch.uint8, device=device)
        idx_blk = torch.zeros((M, 64), dtype=torch.uint8, device=device)

        # Precompute 4x4 inverses of diagonal blocks U_{tt} (64, 4, 4)
        U_diag = torch.stack([Hinv1[4 * t : 4 * t + 4, 4 * t : 4 * t + 4] for t in range(64)], dim=0)
        U_diag_inv = torch.linalg.inv(U_diag)  # (64, 4, 4)

        # 64-step Block-4D VQ-GPTQ inside the 256-block
        for t in range(64):
            c0 = 4 * t
            c1 = c0 + 4
            wt = W1[:, c0:c1]          # (M, 4)
            U_inv_t = U_diag_inv[t]    # (4, 4)

            # Signs matching dequantize_row_dt4: bit=1 if w < 0 -> -d, else +d
            neg_mask = wt < 0.0                              # (M, 4) bool
            sign_f = torch.where(neg_mask, -1.0, 1.0)        # (M, 4) float32

            # Candidate quantized 4D vectors for all 64 codewords:
            # cand[m, c, k] = d[m] * sign_f[m, k] * cb[c, k]
            # Exact Hessian-weighted distortion: ||(wt - cand) @ U_inv_t||_2^2
            # = ||wt_u - cand_u||_2^2 where wt_u = wt @ U_inv_t
            wt_u = torch.matmul(wt, U_inv_t)                                  # (M, 4)
            scale_sgn = d_col * sign_f                                        # (M, 4)
            cand = scale_sgn.unsqueeze(1) * cb.unsqueeze(0)                   # (M, 64, 4)
            cand_u = torch.matmul(cand, U_inv_t)                              # (M, 64, 4)
            diff_u = cand_u - wt_u.unsqueeze(1)                               # (M, 64, 4)
            dist2 = (diff_u * diff_u).sum(dim=2)                              # (M, 64)

            best_c = torch.argmin(dist2, dim=1)                               # (M,)
            best_c = torch.where(active_row, best_c, torch.zeros_like(best_c))

            qt = scale_sgn * cb[best_c]                                       # (M, 4)
            qt = torch.where(active_row.unsqueeze(1), qt, torch.zeros_like(qt))

            idx_blk[:, t] = best_c.to(torch.uint8)
            sgn_blk[:, t, :] = torch.where(active_row.unsqueeze(1), neg_mask.to(torch.uint8), torch.zeros_like(neg_mask, dtype=torch.uint8))
            W1_q[:, c0:c1] = qt

            # Exact Block-4D GPTQ error propagation: Err_t = (wt - qt) @ inv(U_{tt})
            err_t = torch.matmul(wt - qt, U_inv_t)                            # (M, 4)
            Err1[:, c0:c1] = err_t
            if c1 < 256:
                W1[:, c1:] -= torch.matmul(err_t, Hinv1[c0:c1, c1:])

        # Store sgn in (M, 4, 64) layout matching s_mask[0..3] bit j
        sgn_all[:, b_idx, :, :] = sgn_blk.transpose(1, 2)
        idx_all[:, b_idx, :] = idx_blk
        W_q_perm[:, i1:i2] = W1_q

        # Lazy batch update to remaining super-blocks
        if i2 < K:
            W_perm[:, i2:] -= torch.matmul(Err1, H_inv[i1:i2, i2:])

    # 3. Inverse-rotate W_q_perm back to original basis (Q_perm is orthogonal, so Q_perm.T inverts both perm & FWHT!)
    W_deq = torch.matmul(W_q_perm.view(M, nb, 256), Q_perm.T).reshape(M, K).contiguous()

    # 4. Pack to exact 82-byte block_dt4 structs
    packed = pack_dt4_blocks_np(
        d_all.cpu().numpy(),
        sgn_all.cpu().numpy(),
        idx_all.cpu().numpy(),
    )
    return W_deq, packed


# ---------------------------------------------------------------------------
# GPU-accelerated DT4S-GPTQ Core (Block-4D Hessian VQ-GPTQ + 16x4b Sub-Scales)
# ---------------------------------------------------------------------------
def _fit_dt4s_super_scale_torch(w_blk_tuples, cb, cb_norm2):
    """
    Fit fp16 super-scale `d` for a 256-weight DT4S block (16 lanes x 4 tuples x 4 coords)
    matching `quantize_row_dt4s_ref` in ggml-quants.c.
    w_blk_tuples: (M, 64, 4) float32 on device
    Returns:
      d_fp16: (M,) float16
      d_f32:  (M,) float32 (exact fp16-rounded super-scale)
    """
    import torch

    M = w_blk_tuples.shape[0]
    w_abs = w_blk_tuples.abs().view(M, 16, 4, 4)  # (M, 16 lanes, 4 tuples, 4 coords)
    g_rms = torch.sqrt(torch.mean(w_abs * w_abs, dim=(2, 3)))  # (M, 16)
    g_sc = torch.where(g_rms >= 1e-12, g_rms / (DT4_CB_RMS * 0.85), torch.zeros_like(g_rms))

    dots_raw = torch.matmul(w_abs, cb.T)  # (M, 16, 4, 64)

    for _ in range(3):
        inv_g = torch.where(g_sc > 1e-12, 1.0 / g_sc.clamp_min(1e-12), torch.zeros_like(g_sc))
        err = cb_norm2.view(1, 1, 1, 64) - (2.0 * inv_g.view(M, 16, 1, 1)) * dots_raw
        best_c = torch.argmin(err, dim=3)  # (M, 16, 4)
        best_dot = torch.gather(dots_raw, 3, best_c.unsqueeze(3)).squeeze(3)  # (M, 16, 4)
        best_n2 = cb_norm2[best_c]  # (M, 16, 4)
        num = best_dot.sum(dim=2)  # (M, 16)
        den = best_n2.sum(dim=2)   # (M, 16)
        g_sc = torch.where((g_rms >= 1e-12) & (den > 0.0), num / den.clamp_min(1e-12), torch.zeros_like(g_sc))

    max_g = g_sc.max(dim=1).values  # (M,)
    active = max_g >= 1e-12
    d_init = torch.where(active, max_g / 16.0, torch.zeros_like(max_g))

    # Quantize 4-bit lane scales and do 1 closed-form super-scale refinement
    q_sc = torch.where(
        active.unsqueeze(1),
        torch.clamp(torch.round(g_sc / d_init.clamp_min(1e-12).unsqueeze(1)) - 1.0, 0.0, 15.0),
        torch.zeros_like(g_sc),
    )
    eff = d_init.unsqueeze(1) * (q_sc + 1.0)  # (M, 16)
    inv_e = torch.where(eff > 1e-12, 1.0 / eff.clamp_min(1e-12), torch.zeros_like(eff))
    err = cb_norm2.view(1, 1, 1, 64) - (2.0 * inv_e.view(M, 16, 1, 1)) * dots_raw
    best_c = torch.argmin(err, dim=3)
    best_dot = torch.gather(dots_raw, 3, best_c.unsqueeze(3)).squeeze(3)
    best_n2 = cb_norm2[best_c]
    sf = q_sc + 1.0  # (M, 16)
    num_d = (sf * best_dot.sum(dim=2)).sum(dim=1)
    den_d = (sf * sf * best_n2.sum(dim=2)).sum(dim=1)
    d_ref = torch.where(active & (den_d > 0.0), num_d / den_d.clamp_min(1e-12), d_init)

    d_fp16 = d_ref.to(torch.float16)
    d_f32 = d_fp16.to(torch.float32)
    return d_fp16, d_f32


def _fit_dt4s_lane_qsc_torch(w_lane_tuples, d_f32, cb, cb_norm2):
    """
    Dynamically pick the optimal 4-bit lane scale q_sc in {0..15} (eff_scale = d_f32 * (q+1))
    for one 16-weight lane (4 consecutive 4D tuples) after GPTQ error propagation.
    w_lane_tuples: (M, 4, 4) float32 on device
    d_f32:         (M,) float32 on device
    Returns:
      q_sc: (M,) int64 in 0..15
    """
    import torch

    M = w_lane_tuples.shape[0]
    w_abs = w_lane_tuples.abs()  # (M, 4, 4)
    dots_raw = torch.matmul(w_abs, cb.T)  # (M, 4, 64)
    w_n2 = (w_abs * w_abs).sum(dim=(1, 2))  # (M,)

    # Evaluate all 16 discrete scales s = d_f32 * (1..16) in one vectorized pass: (M, 16)
    q_grid = torch.arange(1, 17, device=w_lane_tuples.device, dtype=torch.float32)  # (16,)
    scales = d_f32.unsqueeze(1) * q_grid.unsqueeze(0)  # (M, 16)
    # For each (m, q, t): min_c [ s^2 * cb_norm2[c] - 2*s * dots_raw[m, t, c] ]
    # Factor out s > 0: s * min_c [ s * cb_norm2[c] - 2 * dots_raw[m, t, c] ]
    # Shape: (M, 16, 4, 64) -> small (M*4096 floats, e.g. 4096*4096 = 64 MB, fast on GPU)
    best_q = torch.zeros(M, dtype=torch.long, device=w_lane_tuples.device)
    best_err = torch.full((M,), float("inf"), dtype=torch.float32, device=w_lane_tuples.device)
    for q in range(16):
        s = scales[:, q]  # (M,)
        s2 = s * s
        # err_c(m, t, c) = s2[m]*cb_norm2[c] - 2*s[m]*dots_raw[m,t,c]
        err_c = s2.view(M, 1, 1) * cb_norm2.view(1, 1, 64) - (2.0 * s).view(M, 1, 1) * dots_raw
        min_t = err_c.min(dim=2).values.sum(dim=1) + w_n2  # (M,)
        better = min_t < best_err
        best_err = torch.where(better, min_t, best_err)
        best_q = torch.where(better, torch.full_like(best_q, q), best_q)

    active = d_f32 > 0.0
    return torch.where(active, best_q, torch.zeros_like(best_q))


def gptq_quantize_dt4s_layer(
    W_orig,
    H_orig,
    Q_mat,
    damp_percent: float = 0.01,
) -> Tuple["torch.Tensor", bytes]:
    """
    Run exact Block-4D Hessian-weighted Vector-Quantized GPTQ in the FWHT-256 domain
    for DT4S (2.8125 bpw, 90 B / 256 weights = DT4 + 16x 4-bit lane-aligned scales).

    Before each of the 16 lanes m = 0..15 (covering 4D tuples t = 4m..4m+3), the 4-bit
    sub-block scale q_sc[m] in {0..15} is dynamically refit to the updated weights W1
    (after receiving GPTQ error propagated from lanes 0..m-1), then exact 4D Hessian
    codeword selection and Cholesky error propagation run for t = 4m..4m+3.

    Returns:
      W_deq: (M, K) float32 dequantized weight in original basis
      packed_bytes: exact `M * (K // 256) * 90` bytes for GGUF
    """
    import torch

    M, K = W_orig.shape
    assert K % QK_DT4S == 0, f"K={K} must be divisible by 256"
    nb = K // QK_DT4S
    device = W_orig.device

    cb = torch.from_numpy(DT4_CB_NP).to(device=device, dtype=torch.float32)
    cb_norm2 = torch.from_numpy(DT4_CB_NORM2_NP).to(device=device, dtype=torch.float32)

    perm_256 = torch.arange(256, device=device).view(4, 64).T.reshape(256)
    Q_perm = Q_mat[:, perm_256].contiguous()

    W_perm = torch.matmul(W_orig.view(M, nb, 256), Q_perm).reshape(M, K).clone()

    H_blk = H_orig.view(nb, 256, nb, 256).permute(0, 2, 1, 3)
    H_perm = torch.matmul(Q_perm.T, torch.matmul(H_blk, Q_perm))
    H_perm = H_perm.permute(0, 2, 1, 3).reshape(K, K).contiguous()
    del H_blk

    H_perm = 0.5 * (H_perm + H_perm.T)
    diag = torch.diag(H_perm)
    dead = diag <= 0.0
    if dead.any():
        H_perm[dead, dead] = 1.0
        W_perm[:, dead] = 0.0

    H_inv = _compute_cholesky_hinv(H_perm, damp_percent=damp_percent)
    del H_perm

    d_all = torch.empty((M, nb), dtype=torch.float16, device=device)
    sc_all = torch.empty((M, nb, 16), dtype=torch.uint8, device=device)
    sgn_all = torch.empty((M, nb, 4, 64), dtype=torch.uint8, device=device)
    idx_all = torch.empty((M, nb, 64), dtype=torch.uint8, device=device)
    W_q_perm = torch.empty((M, K), dtype=torch.float32, device=device)

    for b_idx in range(nb):
        i1 = b_idx * 256
        i2 = i1 + 256

        W1 = W_perm[:, i1:i2].clone()
        Hinv1 = H_inv[i1:i2, i1:i2]
        Err1 = torch.zeros_like(W1)

        d_fp16, d_f32 = _fit_dt4s_super_scale_torch(W1.view(M, 64, 4), cb, cb_norm2)
        d_all[:, b_idx] = d_fp16
        active_row = d_f32 > 0.0

        W1_q = torch.empty_like(W1)
        sc_blk = torch.zeros((M, 16), dtype=torch.uint8, device=device)
        sgn_blk = torch.zeros((M, 64, 4), dtype=torch.uint8, device=device)
        idx_blk = torch.zeros((M, 64), dtype=torch.uint8, device=device)

        U_diag = torch.stack([Hinv1[4 * t : 4 * t + 4, 4 * t : 4 * t + 4] for t in range(64)], dim=0)
        U_diag_inv = torch.linalg.inv(U_diag)

        # 16 lanes x 4 tuples = 64-step Block-4D VQ-GPTQ with dynamic lane scale refitting
        for lane in range(16):
            t_start = 4 * lane
            lane_c0 = 16 * lane
            lane_c1 = lane_c0 + 16
            q_sc = _fit_dt4s_lane_qsc_torch(W1[:, lane_c0:lane_c1].view(M, 4, 4), d_f32, cb, cb_norm2)
            sc_blk[:, lane] = q_sc.to(torch.uint8)
            eff_d_col = (d_f32 * (q_sc.to(torch.float32) + 1.0)).unsqueeze(1)  # (M, 1)

            for dt in range(4):
                t = t_start + dt
                c0 = 4 * t
                c1 = c0 + 4
                wt = W1[:, c0:c1]
                U_inv_t = U_diag_inv[t]

                neg_mask = wt < 0.0
                sign_f = torch.where(neg_mask, -1.0, 1.0)

                wt_u = torch.matmul(wt, U_inv_t)
                scale_sgn = eff_d_col * sign_f
                cand = scale_sgn.unsqueeze(1) * cb.unsqueeze(0)
                cand_u = torch.matmul(cand, U_inv_t)
                diff_u = cand_u - wt_u.unsqueeze(1)
                dist2 = (diff_u * diff_u).sum(dim=2)

                best_c = torch.argmin(dist2, dim=1)
                best_c = torch.where(active_row, best_c, torch.zeros_like(best_c))

                qt = scale_sgn * cb[best_c]
                qt = torch.where(active_row.unsqueeze(1), qt, torch.zeros_like(qt))

                idx_blk[:, t] = best_c.to(torch.uint8)
                sgn_blk[:, t, :] = torch.where(
                    active_row.unsqueeze(1),
                    neg_mask.to(torch.uint8),
                    torch.zeros_like(neg_mask, dtype=torch.uint8),
                )
                W1_q[:, c0:c1] = qt

                err_t = torch.matmul(wt - qt, U_inv_t)
                Err1[:, c0:c1] = err_t
                if c1 < 256:
                    W1[:, c1:] -= torch.matmul(err_t, Hinv1[c0:c1, c1:])

        sc_all[:, b_idx, :] = sc_blk
        sgn_all[:, b_idx, :, :] = sgn_blk.transpose(1, 2)
        idx_all[:, b_idx, :] = idx_blk
        W_q_perm[:, i1:i2] = W1_q

        if i2 < K:
            W_perm[:, i2:] -= torch.matmul(Err1, H_inv[i1:i2, i2:])

    W_deq = torch.matmul(W_q_perm.view(M, nb, 256), Q_perm.T).reshape(M, K).contiguous()

    packed = pack_dt4s_blocks_np(
        d_all.cpu().numpy(),
        sc_all.cpu().numpy(),
        sgn_all.cpu().numpy(),
        idx_all.cpu().numpy(),
    )
    return W_deq, packed


# ---------------------------------------------------------------------------
# GPU-accelerated DT18S-GPTQ Core (Block-4D Antipodal VQ-GPTQ + 16x4b Scales)
# ---------------------------------------------------------------------------
def _fit_dt18s_super_scale_torch(w_blk_tuples, cb, cb_norm2):
    """
    Fit fp16 super-scale `d` for a 256-weight DT18S block (16 lanes x 4 tuples x 4 coords)
    matching `quantize_row_dt18s_ref` in ggml-quants.c.
    w_blk_tuples: (M, 64, 4) float32 on device
    """
    import torch

    M = w_blk_tuples.shape[0]
    w_lanes = w_blk_tuples.view(M, 16, 4, 4)
    lane_rms = torch.sqrt((w_lanes * w_lanes).mean(dim=(2, 3)).clamp(min=0.0))  # (M, 16)
    max_rms = lane_rms.max(dim=1).values  # (M,)
    active = max_rms >= 1e-12

    d_init = torch.where(active, (max_rms / 16.0) / float(DT18S_CB_RMS), torch.zeros_like(max_rms))
    q_sc = torch.clamp(
        torch.round(lane_rms / (max_rms.unsqueeze(1).clamp(min=1e-12) / 16.0)) - 1.0,
        0.0, 15.0,
    )  # (M, 16)

    # 1-pass antipodal VQ refit for super-scale d
    eff_d = (d_init.unsqueeze(1) * (q_sc + 1.0)).unsqueeze(2)  # (M, 16, 1)
    dots = torch.einsum("mltd,cd->mltc", w_lanes, cb)  # (M, 16, 4, 32)
    dist2 = (eff_d.unsqueeze(3) ** 2) * cb_norm2.view(1, 1, 1, 32) - 2.0 * eff_d.unsqueeze(3) * dots.abs()
    best_c = torch.argmin(dist2, dim=3)  # (M, 16, 4)
    best_dot = dots.gather(3, best_c.unsqueeze(3)).squeeze(3)  # (M, 16, 4)
    best_n2 = cb_norm2[best_c]  # (M, 16, 4)

    lane_num = best_dot.abs().sum(dim=2)  # (M, 16)
    lane_den = best_n2.sum(dim=2)  # (M, 16)
    opt_s = torch.where(lane_den > 1e-12, lane_num / lane_den.clamp(min=1e-12), torch.zeros_like(lane_num))
    max_opt_s = opt_s.max(dim=1).values
    active = active & (max_opt_s >= 1e-12)

    d_est = max_opt_s / 16.0
    q_sc = torch.clamp(torch.round(opt_s / d_est.unsqueeze(1).clamp(min=1e-12)) - 1.0, 0.0, 15.0)
    sm = q_sc + 1.0
    g_num = (sm * lane_num).sum(dim=1)
    g_den = (sm * sm * lane_den).sum(dim=1)
    d_opt = torch.where(active & (g_den > 1e-12) & (g_num > 0.0), g_num / g_den.clamp(min=1e-12), d_est)
    d_opt = torch.where(active, d_opt, torch.zeros_like(d_opt))

    d_fp16 = d_opt.to(torch.float16)
    d_f32 = d_fp16.to(torch.float32)
    return d_fp16, d_f32


def _fit_dt18s_lane_qsc_torch(w_lane_tuples, d_f32, cb, cb_norm2):
    """
    Dynamically pick the optimal 4-bit lane scale q_sc in {0..15} (eff_scale = d_f32 * (q+1))
    for one 16-weight lane (4 consecutive 4D tuples) after GPTQ error propagation.
    w_lane_tuples: (M, 4, 4) float32 on device
    """
    import torch

    active = d_f32 > 0.0
    dots = torch.einsum("mtd,cd->mtc", w_lane_tuples, cb).abs()  # (M, 4, 32)
    q_grid = torch.arange(1, 17, device=w_lane_tuples.device, dtype=torch.float32)  # (16,)
    eff_d = d_f32.unsqueeze(1) * q_grid.unsqueeze(0)  # (M, 16)

    # dist2(m, q, t, c) = eff_d(m,q)^2 * norm2(c) - 2 * eff_d(m,q) * |dot(m,t,c)|
    dist2 = (
        (eff_d * eff_d).unsqueeze(2).unsqueeze(3) * cb_norm2.view(1, 1, 1, 32)
        - 2.0 * eff_d.unsqueeze(2).unsqueeze(3) * dots.unsqueeze(1)
    )  # (M, 16, 4, 32)
    lane_err = dist2.min(dim=3).values.sum(dim=2)  # (M, 16)
    best_q = torch.argmin(lane_err, dim=1)  # (M,) in 0..15
    return torch.where(active, best_q, torch.zeros_like(best_q))


def gptq_quantize_dt18s_layer(
    W_orig,
    H_orig,
    Q_mat,
    damp_percent: float = 0.01,
    return_state: bool = False,
):
    """
    Run exact Block-4D Hessian-weighted Antipodal Vector-Quantized GPTQ in the FWHT-256 domain
    for DT18S (1.8125 bpw, 58 B / 256 weights = 32-entry signed 4D VQ + antipodal sign + 16x 4b scales).
    """
    import torch

    M, K = W_orig.shape
    assert K % QK_DT18S == 0, f"K={K} must be divisible by 256"
    nb = K // QK_DT18S
    device = W_orig.device

    cb = torch.from_numpy(DT18S_CB_NP).to(device=device, dtype=torch.float32)
    cb_norm2 = torch.from_numpy(DT18S_CB_NORM2_NP).to(device=device, dtype=torch.float32)

    perm_256 = torch.arange(256, device=device).view(4, 64).T.reshape(256)
    Q_perm = Q_mat[:, perm_256].contiguous()

    W_perm = torch.matmul(W_orig.view(M, nb, 256), Q_perm).reshape(M, K).clone()

    H_blk = H_orig.view(nb, 256, nb, 256).permute(0, 2, 1, 3)
    H_perm = torch.matmul(Q_perm.T, torch.matmul(H_blk, Q_perm))
    H_perm = H_perm.permute(0, 2, 1, 3).reshape(K, K).contiguous()
    del H_blk

    H_perm = 0.5 * (H_perm + H_perm.T)
    diag = torch.diag(H_perm)
    dead = diag <= 0.0
    if dead.any():
        H_perm[dead, dead] = 1.0
        W_perm[:, dead] = 0.0

    H_inv = _compute_cholesky_hinv(H_perm, damp_percent=damp_percent)
    del H_perm

    d_all = torch.empty((M, nb), dtype=torch.float16, device=device)
    sc_all = torch.empty((M, nb, 16), dtype=torch.uint8, device=device)
    sgn_all = torch.empty((M, nb, 64), dtype=torch.uint8, device=device)
    idx_all = torch.empty((M, nb, 64), dtype=torch.uint8, device=device)
    W_q_perm = torch.empty((M, K), dtype=torch.float32, device=device)

    for b_idx in range(nb):
        i1 = b_idx * 256
        i2 = i1 + 256

        W1 = W_perm[:, i1:i2].clone()
        Hinv1 = H_inv[i1:i2, i1:i2]
        Err1 = torch.zeros_like(W1)

        d_fp16, d_f32 = _fit_dt18s_super_scale_torch(W1.view(M, 64, 4), cb, cb_norm2)
        d_all[:, b_idx] = d_fp16
        active_row = d_f32 > 0.0

        W1_q = torch.empty_like(W1)
        sc_blk = torch.zeros((M, 16), dtype=torch.uint8, device=device)
        sgn_blk = torch.zeros((M, 64), dtype=torch.uint8, device=device)
        idx_blk = torch.zeros((M, 64), dtype=torch.uint8, device=device)

        U_diag = torch.stack([Hinv1[4 * t : 4 * t + 4, 4 * t : 4 * t + 4] for t in range(64)], dim=0)
        U_diag_inv = torch.linalg.inv(U_diag)

        # 16 lanes x 4 tuples = 64-step Block-4D Antipodal VQ-GPTQ
        for lane in range(16):
            t_start = 4 * lane
            lane_c0 = 16 * lane
            lane_c1 = lane_c0 + 16
            q_sc = _fit_dt18s_lane_qsc_torch(W1[:, lane_c0:lane_c1].view(M, 4, 4), d_f32, cb, cb_norm2)
            sc_blk[:, lane] = q_sc.to(torch.uint8)
            eff_d_col = (d_f32 * (q_sc.to(torch.float32) + 1.0)).unsqueeze(1)  # (M, 1)

            for dt in range(4):
                t = t_start + dt
                c0 = 4 * t
                c1 = c0 + 4
                wt = W1[:, c0:c1]  # (M, 4)
                U_inv_t = U_diag_inv[t]  # (4, 4)

                # Transform both wt and 32 centroids by U_inv_t (4x4 Hessian metric)
                wt_u = torch.matmul(wt, U_inv_t)  # (M, 4)
                cb_u = torch.matmul(cb, U_inv_t)  # (32, 4)
                cb_u_n2 = (cb_u * cb_u).sum(dim=1)  # (32,)

                # Antipodal distance: min over c in 0..31 and s in {+1, -1}
                dot_u = torch.matmul(wt_u, cb_u.T)  # (M, 32)
                dist2 = (eff_d_col * eff_d_col) * cb_u_n2.unsqueeze(0) - 2.0 * eff_d_col * dot_u.abs()

                best_c = torch.argmin(dist2, dim=1)  # (M,)
                best_dot = dot_u.gather(1, best_c.unsqueeze(1)).squeeze(1)
                best_neg = best_dot < 0.0

                best_c = torch.where(active_row, best_c, torch.zeros_like(best_c))
                best_neg = active_row & best_neg
                sign_f = torch.where(best_neg, -1.0, 1.0).unsqueeze(1)

                qt = eff_d_col * sign_f * cb[best_c]
                qt = torch.where(active_row.unsqueeze(1), qt, torch.zeros_like(qt))

                idx_blk[:, t] = best_c.to(torch.uint8)
                sgn_blk[:, t] = best_neg.to(torch.uint8)
                W1_q[:, c0:c1] = qt

                err_t = torch.matmul(wt - qt, U_inv_t)
                Err1[:, c0:c1] = err_t
                if c1 < 256:
                    W1[:, c1:] -= torch.matmul(err_t, Hinv1[c0:c1, c1:])

        sc_all[:, b_idx, :] = sc_blk
        sgn_all[:, b_idx, :] = sgn_blk
        idx_all[:, b_idx, :] = idx_blk
        W_q_perm[:, i1:i2] = W1_q

        if i2 < K:
            W_perm[:, i2:] -= torch.matmul(Err1, H_inv[i1:i2, i2:])

    W_deq = torch.matmul(W_q_perm.view(M, nb, 256), Q_perm.T).reshape(M, K).contiguous()

    if return_state:
        state = {
            "d_fp16": d_all.detach().clone(),
            "sc_u8": sc_all.detach().clone(),
            "sgn_u8": sgn_all.detach().clone(),
            "idx_u8": idx_all.detach().clone(),
        }
        return W_deq, state

    packed = pack_dt18s_blocks_np(
        d_all.cpu().numpy(),
        sc_all.cpu().numpy(),
        sgn_all.cpu().numpy(),
        idx_all.cpu().numpy(),
    )
    return W_deq, packed


# ---------------------------------------------------------------------------
# Calibration Data Loader (WikiText-2)
# ---------------------------------------------------------------------------
def load_calibration_tokens(tokenizer, nsamples: int, seqlen: int, wiki_path: Optional[str]):
    import torch

    text = None
    if wiki_path and os.path.isfile(wiki_path):
        with open(wiki_path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
    else:
        try:
            from datasets import load_dataset

            ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
            text = "\n\n".join(ds["text"])
        except Exception as e:
            raise RuntimeError(
                "Could not load wikitext-2 via `datasets`. Pass --wiki-file /path/to/wiki.train.raw"
            ) from e

    enc = tokenizer(text, return_tensors="pt").input_ids[0]
    if enc.numel() < nsamples * seqlen:
        nsamples = max(1, enc.numel() // seqlen)
    rng = np.random.default_rng(42)
    starts = rng.integers(0, enc.numel() - seqlen - 1, size=nsamples)
    samples = [enc[s : s + seqlen].unsqueeze(0) for s in starts]
    return samples




# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# GPU-accelerated D4PS32-GPTQ Core (Block-4D D4+1/4 Shifted Lattice + 16x4b Scales)
# ---------------------------------------------------------------------------
def _quantize_d4ps32_euclid_torch(X_4, cb_abs, cb_par, cb_norm2, return_meta: bool = False):
    """
    Exact nearest-neighbor quantization in D4 + 1/4 shifted lattice (32 shapes).
    X_4: (N, 4) float32 normalized by effective lattice scale.
    Returns q_4 (and optionally (best_k, b0, b1, b2, gb) as uint8 tensors).
    """
    import torch

    N = X_4.shape[0]
    row_idx = torch.arange(N, device=X_4.device)
    best_err = torch.full((N,), float("inf"), dtype=torch.float32, device=X_4.device)
    best_q = torch.empty_like(X_4)
    if return_meta:
        best_k_all = torch.zeros((N,), dtype=torch.long, device=X_4.device)
        best_s_all = torch.zeros((N, 4), dtype=torch.uint8, device=X_4.device)
        best_gb_all = torch.zeros((N,), dtype=torch.uint8, device=X_4.device)

    for g_bit, g in ((0, 1.0), (1, -1.0)):
        Z = g * X_4 + 0.25  # (N, 4)
        neg_raw = Z < 0.0
        s_raw = torch.where(neg_raw, -1.0, 1.0)
        absZ = Z.abs()
        n_neg_par = (neg_raw.sum(dim=1).to(torch.int32) & 1)

        dots = torch.matmul(absZ, cb_abs.T)  # (N, 32)
        bad = (n_neg_par.unsqueeze(1) ^ cb_par.unsqueeze(0)).bool()

        prod = absZ.unsqueeze(1) * cb_abs.unsqueeze(0)  # (N, 32, 4)
        min_val, min_idx = prod.min(dim=2)  # (N, 32)

        adj_dots = dots - torch.where(bad, 2.0 * min_val, 0.0)
        z_norm2 = (Z * Z).sum(dim=1, keepdim=True)
        errs = z_norm2 + cb_norm2.unsqueeze(0) - 2.0 * adj_dots

        e_best, k_best = errs.min(dim=1)

        s_win = s_raw.clone()
        need_flip = bad[row_idx, k_best]
        if need_flip.any():
            flip_rows = row_idx[need_flip]
            flip_cols = min_idx[flip_rows, k_best[need_flip]]
            s_win[flip_rows, flip_cols] = -s_win[flip_rows, flip_cols]

        q_cand = g * (s_win * cb_abs[k_best] - 0.25)
        better = e_best < best_err
        best_err = torch.where(better, e_best, best_err)
        best_q = torch.where(better.unsqueeze(1), q_cand, best_q)
        if return_meta:
            best_k_all = torch.where(better, k_best, best_k_all)
            s_bits = (s_win < 0.0).to(torch.uint8)
            best_s_all = torch.where(better.unsqueeze(1), s_bits, best_s_all)
            best_gb_all = torch.where(better, torch.full_like(best_gb_all, g_bit), best_gb_all)

    if return_meta:
        return best_q, best_k_all.to(torch.uint8), best_s_all, best_gb_all
    return best_q


def gptq_quantize_d4ps32_layer(
    W_orig,
    H_orig,
    Q_mat,
    damp_percent: float = 0.01,
) -> Tuple["torch.Tensor", bytes]:
    """
    Run Block-4D Hessian-compensated GPTQ in the FWHT-256 domain for D4PS32
    (2.5625 bpw, 82 B / 256 weights = 32-shape D4+1/4 lattice + 16x 4-bit lane scales).

    Strided 4D grouping (j, j+64, j+128, j+192) matches `block_d4ps32` and the
    AVX-512 VBMI+VNNI register-resident kernel in ggml-cpu/repack.cpp.
    """
    import torch

    M, K = W_orig.shape
    assert K % QK_D4PS32 == 0, f"K={K} must be divisible by 256"
    nb = K // QK_D4PS32
    device = W_orig.device

    cb_abs = torch.from_numpy(D4PS32_CB_ABS_NP).to(device=device, dtype=torch.float32)
    cb_par = torch.from_numpy(D4PS32_CB_PAR_NP).to(device=device, dtype=torch.int32)
    cb_norm2 = torch.from_numpy(D4PS32_CB_NORM2_NP).to(device=device, dtype=torch.float32)

    # Strided 4D permutation: column 4*t + c corresponds to FWHT index t + 64*c
    perm_256 = torch.arange(256, device=device).view(4, 64).T.reshape(256)
    Q_perm = Q_mat[:, perm_256].contiguous()

    W_perm = torch.matmul(W_orig.view(M, nb, 256), Q_perm).reshape(M, K).clone()

    H_blk = H_orig.view(nb, 256, nb, 256).permute(0, 2, 1, 3)
    H_perm = torch.matmul(Q_perm.T, torch.matmul(H_blk, Q_perm))
    H_perm = H_perm.permute(0, 2, 1, 3).reshape(K, K).contiguous()
    del H_blk

    H_perm = 0.5 * (H_perm + H_perm.T)
    diag = torch.diag(H_perm)
    dead = diag <= 0.0
    if dead.any():
        H_perm[dead, dead] = 1.0
        W_perm[:, dead] = 0.0

    H_inv = _compute_cholesky_hinv(H_perm, damp_percent=damp_percent)
    del H_perm

    d_all = torch.empty((M, nb), dtype=torch.float16, device=device)
    sc_all = torch.empty((M, nb, 16), dtype=torch.uint8, device=device)
    sgn_all = torch.empty((M, nb, 4, 64), dtype=torch.uint8, device=device)
    idx_all = torch.empty((M, nb, 64), dtype=torch.uint8, device=device)
    W_q_perm = torch.empty((M, K), dtype=torch.float32, device=device)

    for b_idx in range(nb):
        i1 = b_idx * 256
        i2 = i1 + 256

        W1 = W_perm[:, i1:i2].clone()
        Hinv1 = H_inv[i1:i2, i1:i2]
        Err1 = torch.zeros_like(W1)

        # Fit fp16 super-scale d_w (= d_lattice * 0.25, matching block_d4ps32.d)
        W_sub = W1.view(M, 16, 16)
        sub_rms = torch.sqrt(torch.mean(W_sub * W_sub, dim=2, keepdim=True))
        max_rms = sub_rms.amax(dim=1, keepdim=True)
        active_row = (max_rms.squeeze(2).squeeze(1) > 1e-12)

        d_lat_init = (max_rms.clamp(min=1e-8) * 0.95) / 16.0
        q_sc_init = torch.clamp(torch.round((sub_rms * 0.95) / d_lat_init), 1.0, 16.0)
        q_init = _quantize_d4ps32_euclid_torch(
            (W_sub / (d_lat_init * q_sc_init)).reshape(-1, 4), cb_abs, cb_par, cb_norm2
        ).reshape(M, 16, 16)
        opt_sub_d = (W_sub * q_init).sum(dim=2, keepdim=True) / (q_init * q_init).sum(dim=2, keepdim=True).clamp(min=1e-12)
        d_lat_sup = opt_sub_d.abs().amax(dim=1, keepdim=True) / 16.0  # (M, 1, 1)
        d_w_fp16 = torch.where(
            active_row,
            (d_lat_sup.squeeze(2).squeeze(1) * 0.25).to(torch.float16),
            torch.zeros((M,), dtype=torch.float16, device=device),
        )
        d_w_f32 = d_w_fp16.to(torch.float32)  # (M,)
        d_lat_f32 = (4.0 * d_w_f32).clamp(min=1e-12).unsqueeze(1)  # (M, 1)
        d_all[:, b_idx] = d_w_fp16
        active_row = d_w_f32 > 0.0
        del W_sub, sub_rms, max_rms, d_lat_init, q_sc_init, q_init, opt_sub_d, d_lat_sup

        W1_q = torch.empty_like(W1)
        sc_blk = torch.zeros((M, 16), dtype=torch.uint8, device=device)
        sgn_blk = torch.zeros((M, 4, 64), dtype=torch.uint8, device=device)
        idx_blk = torch.zeros((M, 64), dtype=torch.uint8, device=device)

        U_diag = torch.stack([Hinv1[4 * t : 4 * t + 4, 4 * t : 4 * t + 4] for t in range(64)], dim=0)
        U_diag_inv = torch.linalg.inv(U_diag)

        # 16 lanes x 4 tuples = 64-step Block-4D GPTQ with dynamic lane scale refitting
        for lane in range(16):
            t_start = 4 * lane
            lane_c0 = 16 * lane
            lane_c1 = lane_c0 + 16
            W_s = W1[:, lane_c0:lane_c1]

            s_rms = torch.sqrt(torch.mean(W_s * W_s, dim=1, keepdim=True)).clamp(min=1e-8)
            q_m = torch.clamp(torch.round((s_rms * 0.95) / d_lat_f32), 1.0, 16.0)
            q_tmp = _quantize_d4ps32_euclid_torch(
                (W_s / (d_lat_f32 * q_m)).reshape(-1, 4), cb_abs, cb_par, cb_norm2
            ).reshape(M, 16)
            opt_d = (W_s * q_tmp).sum(dim=1, keepdim=True) / (q_tmp * q_tmp).sum(dim=1, keepdim=True).clamp(min=1e-12)
            q_m = torch.clamp(torch.round(opt_d.abs() / d_lat_f32), 1.0, 16.0)
            q_sc_u8 = torch.where(active_row, (q_m.squeeze(1) - 1.0).to(torch.uint8), torch.zeros((M,), dtype=torch.uint8, device=device))
            sc_blk[:, lane] = q_sc_u8
            eff_d_col = d_lat_f32 * (q_sc_u8.to(torch.float32).unsqueeze(1) + 1.0)  # (M, 1)
            del q_tmp

            for dt in range(4):
                t = t_start + dt
                c0 = 4 * t
                c1 = c0 + 4
                wt = W1[:, c0:c1]
                U_inv_t = U_diag_inv[t]

                q_norm, k_t, s_bits, gb_t = _quantize_d4ps32_euclid_torch(
                    wt / eff_d_col, cb_abs, cb_par, cb_norm2, return_meta=True
                )
                qt = torch.where(active_row.unsqueeze(1), q_norm * eff_d_col, torch.zeros_like(wt))

                idx_blk[:, t] = torch.where(active_row, k_t, torch.zeros_like(k_t))
                sgn_blk[:, 0, t] = torch.where(active_row, s_bits[:, 0], torch.zeros_like(gb_t))
                sgn_blk[:, 1, t] = torch.where(active_row, s_bits[:, 1], torch.zeros_like(gb_t))
                sgn_blk[:, 2, t] = torch.where(active_row, s_bits[:, 2], torch.zeros_like(gb_t))
                sgn_blk[:, 3, t] = torch.where(active_row, gb_t, torch.zeros_like(gb_t))
                W1_q[:, c0:c1] = qt

                err_t = torch.matmul(wt - qt, U_inv_t)
                Err1[:, c0:c1] = err_t
                if c1 < 256:
                    W1[:, c1:] -= torch.matmul(err_t, Hinv1[c0:c1, c1:])

        sc_all[:, b_idx, :] = sc_blk
        sgn_all[:, b_idx, :, :] = sgn_blk
        idx_all[:, b_idx, :] = idx_blk
        W_q_perm[:, i1:i2] = W1_q

        if i2 < K:
            W_perm[:, i2:] -= torch.matmul(Err1, H_inv[i1:i2, i2:])

    W_deq = torch.matmul(W_q_perm.view(M, nb, 256), Q_perm.T).reshape(M, K).contiguous()

    packed = pack_d4ps32_blocks_np(
        d_all.cpu().numpy(),
        sc_all.cpu().numpy(),
        sgn_all.cpu().numpy(),
        idx_all.cpu().numpy(),
    )
    return W_deq, packed


# ---------------------------------------------------------------------------
# GPU-accelerated T25S-GPTQ Core (Block-32 Cholesky LDLQ + Weighted 4-State Viterbi)
# ---------------------------------------------------------------------------
def _build_t25s_lut_torch(device):
    import torch

    l0 = torch.from_numpy(T25S_LUT0_I8.astype(np.float32)).to(device) * T25S_LUT_SCALE
    l1 = torch.from_numpy(T25S_LUT1_I8.astype(np.float32)).to(device) * T25S_LUT_SCALE
    lut = torch.zeros((4, 4, 8, 2), dtype=torch.float32, device=device)
    for s in range(4):
        for ns in range(4):
            for low2 in range(4):
                b_lo = (ns << 2) | low2
                for hi in range(2):
                    e = s | (b_lo << 2) | (hi << 6)
                    c = (hi << 2) | low2
                    lut[s, ns, c, 0] = l0[e]
                    lut[s, ns, c, 1] = l1[e]
    return lut


def _viterbi_t25s_ring16_batch(x, lut_4x4x8x2, w_diag=None):
    """
    Exact tail-biting 4-state Viterbi on batched 32-weight rings (16 pairs).
    x:      (B, 32) float32 normalized weights
    w_diag: (B, 32) float32 per-coordinate Hessian diagonal importance weights
    Returns:
        recon:   (B, 32) float32 normalized quantized weights
        b_lo_u8: (B, 16) uint8   4-bit nibble (cur << 2) | (c_best & 3)
        hi_u8:   (B, 16) uint8   1-bit high index (c_best >> 2)
    """
    import torch

    B = x.shape[0]
    device = x.device
    pairs = x.view(B, 16, 2)
    w_pairs = w_diag.view(-1, 16, 2) if w_diag is not None else None

    INF = 1e30
    dp = torch.full((B, 4, 4), INF, dtype=torch.float32, device=device)
    eye = torch.arange(4, device=device)
    dp[:, eye, eye] = 0.0

    prev_s = torch.empty((16, B, 4, 4), dtype=torch.int64, device=device)
    best_c_all = torch.empty((16, B, 4, 4), dtype=torch.int64, device=device)

    for i in range(16):
        p = pairs[:, i, :].view(B, 1, 1, 1, 2)
        diff = p - lut_4x4x8x2.unsqueeze(0)  # (B, 4_s, 4_ns, 8_c, 2)
        sq = diff * diff
        if w_pairs is not None:
            wi = w_pairs[:, i, :].view(-1, 1, 1, 1, 2)
            dist = (sq * wi).sum(dim=-1)
        else:
            dist = sq.sum(dim=-1)
        edge_cost, edge_c = dist.min(dim=-1)  # (B, 4_s, 4_ns)
        best_c_all[i] = edge_c

        cand = dp.unsqueeze(-1) + edge_cost.unsqueeze(1)
        dp, arg_s = cand.min(dim=2)
        prev_s[i] = arg_s

    tail_costs = dp[:, eye, eye]
    best_st = tail_costs.argmin(dim=-1)

    b_idx = torch.arange(B, device=device)
    cur = best_st.clone()
    recon = torch.empty((B, 16, 2), dtype=torch.float32, device=device)
    b_lo_out = torch.empty((B, 16), dtype=torch.uint8, device=device)
    hi_out = torch.empty((B, 16), dtype=torch.uint8, device=device)

    for i in range(15, -1, -1):
        s_prev = prev_s[i, b_idx, best_st, cur]
        c_best = best_c_all[i, b_idx, s_prev, cur]
        recon[:, i, :] = lut_4x4x8x2[s_prev, cur, c_best, :]
        b_lo_out[:, i] = ((cur << 2) | (c_best & 3)).to(torch.uint8)
        hi_out[:, i] = ((c_best >> 2) & 1).to(torch.uint8)
        cur = s_prev

    return recon.view(B, 32), b_lo_out, hi_out


def gptq_quantize_t25s_layer(
    W_orig,
    H_orig,
    Q_mat,
    damp_percent: float = 0.01,
) -> Tuple["torch.Tensor", bytes]:
    """
    Run Block-32 Cholesky LDLQ + diag(U_cc)^2-weighted Exact Tail-Biting 4-State Viterbi
    in the FWHT-256 domain for T25S (2.8125 bpw, 90 B / 256 weights = 8 circular rings +
    16 B hi-masks + 16x 4-bit sub-scales + fp16 super-scale).

    Matches `dequantize_row_t25s` and AVX-512 VBMI+VNNI `block_t25sx8` repack bit-for-bit.
    """
    import torch

    M, K = W_orig.shape
    assert K % QK_T25S == 0, f"K={K} must be divisible by 256"
    nb = K // QK_T25S
    device = W_orig.device

    lut_4x4x8x2 = _build_t25s_lut_torch(device)

    # Ring-pair permutation: for c=0..7, b=0..7, j=8*c+b:
    #   even pair (i=2*b)   -> (j+0, j+64)
    #   odd  pair (i=2*b+1) -> (j+128, j+192)
    # Identical to strided 4D permutation: column 4*j + q -> j + 64*q
    perm_256 = torch.arange(256, device=device).view(4, 64).T.reshape(256)
    Q_perm = Q_mat[:, perm_256].contiguous()

    W_perm = torch.matmul(W_orig.view(M, nb, 256), Q_perm).reshape(M, K).clone()

    H_blk = H_orig.view(nb, 256, nb, 256).permute(0, 2, 1, 3)
    H_perm = torch.matmul(Q_perm.T, torch.matmul(H_blk, Q_perm))
    H_perm = H_perm.permute(0, 2, 1, 3).reshape(K, K).contiguous()
    del H_blk

    H_perm = 0.5 * (H_perm + H_perm.T)
    diag = torch.diag(H_perm)
    dead = diag <= 0.0
    if dead.any():
        H_perm[dead, dead] = 1.0
        W_perm[:, dead] = 0.0

    damp = damp_percent * torch.mean(torch.diag(H_perm)).item()
    damp_base = max(damp, 1e-6)
    H_perm.diagonal().add_(damp_base)
    L = None
    for mult in (0.0, 1.0, 10.0, 100.0):
        try:
            if mult > 0.0:
                H_perm.diagonal().add_(damp_base * mult)
            L = torch.linalg.cholesky(H_perm)
            break
        except RuntimeError:
            continue
    if L is None:
        H_perm.diagonal().add_(damp_base * 1000.0)
        L = torch.linalg.cholesky(H_perm)
    U = L.T.contiguous()  # (K, K) upper triangular, U^T @ U = H_perm
    del H_perm, L
    u_diag_sq = (torch.diag(U) ** 2).clamp(min=1e-12)  # (K,)

    # Compute fp16 super-scale d_blk (= max_rms) and 16x 4-bit sub-scales (sc_nib + 1 in 1..16)
    W_sub = W_perm.view(M, nb, 16, 16)
    sub_rms = torch.sqrt(torch.mean(W_sub * W_sub, dim=-1) + 1e-12)  # (M, nb, 16)
    max_rms = sub_rms.amax(dim=-1, keepdim=True)  # (M, nb, 1)
    active_blk = max_rms.squeeze(-1) > 1e-12  # (M, nb)
    d_fp16 = torch.where(
        active_blk,
        max_rms.squeeze(-1).to(torch.float16),
        torch.zeros((M, nb), dtype=torch.float16, device=device),
    )
    d_f32 = d_fp16.to(torch.float32).unsqueeze(-1)  # (M, nb, 1)
    active_blk = d_f32.squeeze(-1) > 0.0

    q_sub = torch.clamp(torch.round((sub_rms / max_rms.clamp(min=1e-12)) * 16.0), 1.0, 16.0)
    sc_u8 = torch.where(
        active_blk.unsqueeze(-1),
        (q_sub - 1.0).to(torch.uint8),
        torch.zeros((M, nb, 16), dtype=torch.uint8, device=device),
    )
    eff_scale = (d_f32 * ((sc_u8.to(torch.float32) + 1.0) / 16.0)).unsqueeze(-1).expand(M, nb, 16, 16).reshape(M, K)

    Q_perm_out = torch.zeros_like(W_perm)
    E_perm = torch.zeros_like(W_perm)
    n_rings = K // 32
    b_lo_all = torch.zeros((M, nb, 8, 16), dtype=torch.uint8, device=device)
    hi_all = torch.zeros((M, nb, 8, 16), dtype=torch.uint8, device=device)

    for c_glob in range(n_rings - 1, -1, -1):
        s0 = c_glob * 32
        s1 = s0 + 32
        if s1 < K:
            rhs = -(E_perm[:, s1:] @ U[s0:s1, s1:].T)
            delta = torch.linalg.solve_triangular(U[s0:s1, s0:s1], rhs.T, upper=True).T
            target = W_perm[:, s0:s1] + delta
        else:
            target = W_perm[:, s0:s1]

        d_ring = eff_scale[:, s0:s1].clamp(min=1e-12)  # (M, 32)
        w_ring = u_diag_sq[s0:s1].unsqueeze(0) * (d_ring * d_ring)
        q_norm, b_lo_r, hi_r = _viterbi_t25s_ring16_batch(target / d_ring, lut_4x4x8x2, w_diag=w_ring)

        blk_idx = c_glob // 8
        ring_idx = c_glob % 8
        act_m = active_blk[:, blk_idx]  # (M,)
        q_ring = torch.where(act_m.unsqueeze(1), q_norm * eff_scale[:, s0:s1], torch.zeros_like(target))
        Q_perm_out[:, s0:s1] = q_ring
        E_perm[:, s0:s1] = q_ring - W_perm[:, s0:s1]

        b_lo_all[:, blk_idx, ring_idx, :] = torch.where(act_m.unsqueeze(1), b_lo_r, torch.zeros_like(b_lo_r))
        hi_all[:, blk_idx, ring_idx, :] = torch.where(act_m.unsqueeze(1), hi_r, torch.zeros_like(hi_r))

    del U, E_perm

    # Spatial Hessian-diagonal LS refit of fp16 super-scale d per 256-block
    Q_spatial = torch.matmul(Q_perm_out.view(M, nb, 256), Q_perm.T).reshape(M, K)
    h_diag = torch.clamp(torch.diag(H_orig), min=1e-8).view(1, nb, 256)
    W_sp = W_orig.view(M, nb, 256)
    Q_sp = Q_spatial.view(M, nb, 256)
    num = (h_diag * W_sp * Q_sp).sum(dim=-1)  # (M, nb)
    den = (h_diag * Q_sp * Q_sp).sum(dim=-1) + 1e-12
    ratio = torch.clamp(num / den, 0.5, 1.5)

    d_new_fp16 = torch.where(
        active_blk,
        (d_f32.squeeze(-1) * ratio).to(torch.float16),
        torch.zeros((M, nb), dtype=torch.float16, device=device),
    )
    scale_fix = (d_new_fp16.to(torch.float32) / d_f32.squeeze(-1).clamp(min=1e-12)).unsqueeze(-1)
    W_deq = (Q_sp * scale_fix).reshape(M, K).contiguous()

    packed = pack_t25s_blocks_np(
        d_new_fp16.cpu().numpy(),
        sc_u8.cpu().numpy(),
        b_lo_all.cpu().numpy(),
        hi_all.cpu().numpy(),
    )
    return W_deq, packed


# Block-wise Output Distillation / PV-Tuning for DT18S (0 extra bits!)
# ---------------------------------------------------------------------------
def _set_submodule(root_mod, path: str, new_mod):
    parts = path.split(".")
    parent = root_mod
    for attr in parts[:-1]:
        parent = getattr(parent, attr)
    setattr(parent, parts[-1], new_mod)


def _get_submodule(root_mod, path: str):
    cur = root_mod
    for attr in path.split("."):
        cur = getattr(cur, attr)
    return cur


def dt18s_pv_tune_layer(
    layer,
    named_mods: Dict[str, Tuple[object, str]],
    states: Dict[str, dict],
    inps: List["torch.Tensor"],
    target_outs: List["torch.Tensor"],
    kw_dev: dict,
    Q_mat: "torch.Tensor",
    pv_steps: int = 50,
    pv_lr: float = 5e-3,
    device=None,
) -> Tuple[float, float, Dict[str, dict], Dict[str, np.ndarray]]:
    """
    Block-wise PV-Tuning for a single transformer layer quantized to DT18S (1.8125 bpw):
      - Optimizes fp16 super-scales `d`, 4-bit lane scales `sc`, and F32 RMSNorm weights
        with Straight-Through Estimator (STE) to minimize ||Layer_BF16(X) - Layer_DT18S(X)||^2.
      - Periodically performs exact monotonic discrete antipodal code flips on (idx_u8, sgn_u8).
      - Guaranteed monotonic: reverts to GPTQ init if validation MSE does not decrease.
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    cb = torch.from_numpy(DT18S_CB_NP).to(device=device, dtype=torch.float32)
    cb_norm2 = torch.from_numpy(DT18S_CB_NORM2_NP).to(device=device, dtype=torch.float32)
    perm_256 = torch.arange(256, device=device).view(4, 64).T.reshape(256)
    Q_perm_T = Q_mat[:, perm_256].T.contiguous()

    class DT18SPVLinear(nn.Module):
        def __init__(self, orig_linear, st):
            super().__init__()
            self.M, self.K = orig_linear.weight.shape
            self.nb = self.K // QK_DT18S
            self.bias = orig_linear.bias
            d_f32 = st["d_fp16"].to(device=device, dtype=torch.float32)
            self.active_blk = d_f32 > 0.0
            self.log_d = nn.Parameter(torch.log(d_f32.clamp(min=1e-7)))
            self.sc_f = nn.Parameter(st["sc_u8"].to(device=device, dtype=torch.float32))
            self.idx_u8 = st["idx_u8"].to(device=device, dtype=torch.long).clone()
            self.sgn_u8 = st["sgn_u8"].to(device=device, dtype=torch.uint8).clone()
            self.track_w_grad = False
            self._last_wq = None

        def build_wq_perm(self):
            d_raw = torch.exp(self.log_d)
            d_q = d_raw + (d_raw.to(torch.float16).to(torch.float32) - d_raw).detach()
            d_q = torch.where(self.active_blk, d_q, torch.zeros_like(d_q))
            sc_c = torch.clamp(self.sc_f, 0.0, 15.0)
            sc_q = sc_c + (torch.round(sc_c) - sc_c).detach()
            sc_per_t = (sc_q + 1.0).repeat_interleave(4, dim=2)  # (M, nb, 64)
            sign_f = torch.where(self.sgn_u8 > 0, -1.0, 1.0)    # (M, nb, 64)
            cb_vals = cb[self.idx_u8]                            # (M, nb, 64, 4)
            return (d_q.unsqueeze(2) * sc_per_t * sign_f).unsqueeze(3) * cb_vals

        def build_w_deq(self):
            wq = self.build_wq_perm()
            if self.track_w_grad:
                wq.retain_grad()
                self._last_wq = wq
            return torch.matmul(wq.reshape(self.M, self.nb, 256), Q_perm_T).reshape(self.M, self.K)

        def forward(self, x):
            w = self.build_w_deq().to(x.dtype)
            return F.linear(x, w, self.bias)

        def export_state(self):
            with torch.no_grad():
                d_f32 = torch.where(self.active_blk, torch.exp(self.log_d), torch.zeros_like(self.log_d))
                d_fp16 = d_f32.to(torch.float16)
                sc_u8 = torch.round(torch.clamp(self.sc_f, 0.0, 15.0)).to(torch.uint8)
                return {
                    "d_fp16": d_fp16.detach().clone(),
                    "sc_u8": sc_u8.detach().clone(),
                    "sgn_u8": self.sgn_u8.detach().clone(),
                    "idx_u8": self.idx_u8.detach().clone(),
                }

    # Freeze all base params in layer
    for p in layer.parameters():
        p.requires_grad_(False)

    # Swap DT18S linear modules with DT18SPVLinear wrappers
    orig_mods = {}
    pv_mods = {}
    for sub, (mod, _) in named_mods.items():
        orig_mods[sub] = mod
        pv_m = DT18SPVLinear(mod, states[sub]).to(device)
        pv_mods[sub] = pv_m
        _set_submodule(layer, sub, pv_m)

    # Also allow tiny F32 RMSNorms (attn_norm & ffn_norm) to adapt safely in fp32 (preserving input dtype)
    class F32RMSNormWrapper(nn.Module):
        def __init__(self, orig_norm):
            super().__init__()
            self.weight = nn.Parameter(orig_norm.weight.detach().to(device=device, dtype=torch.float32))
            self.eps = float(getattr(orig_norm, "variance_epsilon", getattr(orig_norm, "eps", 1e-6)))

        def forward(self, x):
            xf = x.float()
            out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
            return (out * self.weight).to(x.dtype)

    norm_mods = {}
    orig_norm_objs = {}
    for attr_name, gguf_suffix in [("input_layernorm", "attn_norm.weight"), ("post_attention_layernorm", "ffn_norm.weight")]:
        if hasattr(layer, attr_name) and hasattr(getattr(layer, attr_name), "weight"):
            orig_nm = getattr(layer, attr_name)
            orig_norm_objs[gguf_suffix] = (attr_name, orig_nm)
            wrap_nm = F32RMSNormWrapper(orig_nm).to(device)
            setattr(layer, attr_name, wrap_nm)
            norm_mods[gguf_suffix] = wrap_nm

    n_samples = len(inps)
    val_idx = np.linspace(0, n_samples - 1, min(8, n_samples), dtype=int).tolist()

    def _eval_val_mse():
        tot = 0.0
        with torch.no_grad():
            for vi in val_idx:
                y = layer(inps[vi].to(device), **kw_dev)
                if isinstance(y, tuple):
                    y = y[0]
                yt = target_outs[vi].to(device)
                tot += F.mse_loss(y.float(), yt.float()).item()
        return tot / len(val_idx)

    mse_before = _eval_val_mse()
    best_mse = mse_before
    best_states = {sub: pv_m.export_state() for sub, pv_m in pv_mods.items()}
    best_norms = {suf: nm.weight.detach().clone() for suf, nm in norm_mods.items()}

    param_groups = [
        {"params": [m.log_d for m in pv_mods.values()], "lr": pv_lr},
        {"params": [m.sc_f for m in pv_mods.values()], "lr": pv_lr * 10.0},
    ]
    if norm_mods:
        param_groups.append({"params": [nm.weight for nm in norm_mods.values()], "lr": pv_lr * 0.4})
    opt = torch.optim.Adam(param_groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, pv_steps), eta_min=pv_lr * 0.1)

    accum = 4
    rng = np.random.default_rng(42)
    flip_interval = max(12, pv_steps // 3)
    code_lr = 0.25

    for step in range(1, pv_steps + 1):
        opt.zero_grad(set_to_none=True)
        batch_ids = rng.integers(0, n_samples, size=accum).tolist()
        for bi in batch_ids:
            y = layer(inps[bi].to(device), **kw_dev)
            if isinstance(y, tuple):
                y = y[0]
            yt = target_outs[bi].to(device)
            loss = F.mse_loss(y.float(), yt.float()) / accum
            loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for g in param_groups for p in g["params"]], max_norm=1.0
        )
        opt.step()
        sched.step()

        # Periodic monotonic discrete antipodal code flip (PV-Tuning discrete step)
        if step % flip_interval == 0 and step < pv_steps:
            # Accumulate dL/dW_q_perm over 8 samples
            for pv_m in pv_mods.values():
                pv_m.track_w_grad = True
            grad_acc = {sub: None for sub in pv_mods}
            flip_ids = rng.integers(0, n_samples, size=8).tolist()
            for bi in flip_ids:
                opt.zero_grad(set_to_none=True)
                y = layer(inps[bi].to(device), **kw_dev)
                if isinstance(y, tuple):
                    y = y[0]
                yt = target_outs[bi].to(device)
                loss = F.mse_loss(y.float(), yt.float()) / len(flip_ids)
                loss.backward()
                for sub, pv_m in pv_mods.items():
                    g = pv_m._last_wq.grad.detach()
                    grad_acc[sub] = g.clone() if grad_acc[sub] is None else (grad_acc[sub] + g)
                    pv_m._last_wq = None
            for pv_m in pv_mods.values():
                pv_m.track_w_grad = False

            cur_mse = _eval_val_mse()
            saved_codes = {sub: (pv_m.idx_u8.clone(), pv_m.sgn_u8.clone()) for sub, pv_m in pv_mods.items()}

            with torch.no_grad():
                for sub, pv_m in pv_mods.items():
                    wq = pv_m.build_wq_perm()
                    g = grad_acc[sub]
                    g_rms = torch.sqrt((g * g).mean()).clamp(min=1e-12)
                    w_rms = torch.sqrt((wq * wq).mean()).clamp(min=1e-12)
                    w_target = wq - (code_lr * (w_rms / g_rms)) * g

                    d_f32 = torch.where(pv_m.active_blk, torch.exp(pv_m.log_d).to(torch.float16).to(torch.float32), torch.zeros_like(pv_m.log_d))
                    sc_q = torch.round(torch.clamp(pv_m.sc_f, 0.0, 15.0)) + 1.0
                    eff_d = (d_f32.unsqueeze(2) * sc_q.repeat_interleave(4, dim=2))  # (M, nb, 64)

                    # Exact antipodal nearest neighbor in 4D: (M, nb, 64, 32)
                    dots = torch.einsum("mbtd,cd->mbtc", w_target, cb)
                    dist2 = (eff_d * eff_d).unsqueeze(3) * cb_norm2.view(1, 1, 1, 32) - 2.0 * eff_d.unsqueeze(3) * dots.abs()
                    new_c = torch.argmin(dist2, dim=3)
                    best_dot = dots.gather(3, new_c.unsqueeze(3)).squeeze(3)
                    new_sgn = (best_dot < 0.0).to(torch.uint8)
                    pv_m.idx_u8.copy_(new_c)
                    pv_m.sgn_u8.copy_(new_sgn)

            after_flip_mse = _eval_val_mse()
            if after_flip_mse < cur_mse:
                if after_flip_mse < best_mse:
                    best_mse = after_flip_mse
                    best_states = {sub: pv_m.export_state() for sub, pv_m in pv_mods.items()}
                    best_norms = {suf: nm.weight.detach().clone() for suf, nm in norm_mods.items()}
            else:
                # Revert discrete flip and halve step size
                for sub, pv_m in pv_mods.items():
                    pv_m.idx_u8.copy_(saved_codes[sub][0])
                    pv_m.sgn_u8.copy_(saved_codes[sub][1])
                code_lr *= 0.5

    mse_end = _eval_val_mse()
    if mse_end < best_mse:
        best_mse = mse_end
        best_states = {sub: pv_m.export_state() for sub, pv_m in pv_mods.items()}
        best_norms = {suf: nm.weight.detach().clone() for suf, nm in norm_mods.items()}

    # Restore original nn.Linear modules with best dequantized weights + best norms
    with torch.no_grad():
        for sub, pv_m in pv_mods.items():
            st = best_states[sub]
            d_f32 = st["d_fp16"].to(device=device, dtype=torch.float32)
            sc_per_t = (st["sc_u8"].to(device=device, dtype=torch.float32) + 1.0).repeat_interleave(4, dim=2)
            sign_f = torch.where(st["sgn_u8"].to(device=device) > 0, -1.0, 1.0)
            cb_vals = cb[st["idx_u8"].to(device=device, dtype=torch.long)]
            wq = (d_f32.unsqueeze(2) * sc_per_t * sign_f).unsqueeze(3) * cb_vals
            w_deq = torch.matmul(wq.reshape(pv_m.M, pv_m.nb, 256), Q_perm_T).reshape(pv_m.M, pv_m.K)
            orig_mods[sub].weight.data.copy_(w_deq.to(orig_mods[sub].weight.dtype))
            _set_submodule(layer, sub, orig_mods[sub])

        updated_norms_np = {}
        for suf, (attr_name, orig_nm) in orig_norm_objs.items():
            orig_nm.weight.data.copy_(best_norms[suf].to(orig_nm.weight.dtype))
            setattr(layer, attr_name, orig_nm)
            if best_mse < mse_before:
                updated_norms_np[suf] = best_norms[suf].detach().to(torch.float32).cpu().numpy()

    return mse_before, best_mse, best_states, updated_norms_np

# ---------------------------------------------------------------------------
# Sequential Layer-by-Layer GPTQ Runner
# ---------------------------------------------------------------------------
HF_TO_GGUF_SUFFIX = {
    "self_attn.q_proj": "attn_q.weight",
    "self_attn.k_proj": "attn_k.weight",
    "self_attn.v_proj": "attn_v.weight",
    "self_attn.o_proj": "attn_output.weight",
    "mlp.gate_proj": "ffn_gate.weight",
    "mlp.up_proj": "ffn_up.weight",
    "mlp.down_proj": "ffn_down.weight",
}


def run_gptq_export(args) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    fmt = args.format.lower()
    if fmt == "dt8":
        tag = "DT8-GPTQ"
        ggml_type = GGML_TYPE_DT8
        llama_ftype = LLAMA_FTYPE_MOSTLY_DT8
        qk_block = QK_DT8
        block_bytes = BLOCK_DT8_BYTES
        quant_fn = gptq_quantize_dt8_layer
    elif fmt == "dt4":
        tag = "DT4-GPTQ"
        ggml_type = GGML_TYPE_DT4
        llama_ftype = LLAMA_FTYPE_MOSTLY_DT4
        qk_block = QK_DT4
        block_bytes = BLOCK_DT4_BYTES
        quant_fn = gptq_quantize_dt4_layer
    elif fmt == "dt4s":
        tag = "DT4S-GPTQ"
        ggml_type = GGML_TYPE_DT4S
        llama_ftype = LLAMA_FTYPE_MOSTLY_DT4S
        qk_block = QK_DT4S
        block_bytes = BLOCK_DT4S_BYTES
        quant_fn = gptq_quantize_dt4s_layer
    elif fmt == "dt18s":
        tag = "DT18S-GPTQ"
        ggml_type = GGML_TYPE_DT18S
        llama_ftype = LLAMA_FTYPE_MOSTLY_DT18S
        qk_block = QK_DT18S
        block_bytes = BLOCK_DT18S_BYTES
        quant_fn = gptq_quantize_dt18s_layer
    elif fmt == "d4ps32":
        tag = "D4PS32-GPTQ"
        ggml_type = GGML_TYPE_D4PS32
        llama_ftype = LLAMA_FTYPE_MOSTLY_D4PS32
        qk_block = QK_D4PS32
        block_bytes = BLOCK_D4PS32_BYTES
        quant_fn = gptq_quantize_d4ps32_layer
    elif fmt == "t25s":
        tag = "T25S-GPTQ"
        ggml_type = GGML_TYPE_T25S
        llama_ftype = LLAMA_FTYPE_MOSTLY_T25S
        qk_block = QK_T25S
        block_bytes = BLOCK_T25S_BYTES
        quant_fn = gptq_quantize_t25s_layer
    else:
        raise ValueError(f"Unsupported --format: {args.format} (use 'dt8', 'dt4', 'dt4s', 'dt18s', 'd4ps32', or 't25s')")

    check_base_gguf_not_awq(args.base_gguf, args.hf_model, allow_awq=getattr(args, 'allow_awq_base', False))
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[{tag}] Device: {device}")
    if device.type == "cuda":
        print(f"[{tag}] GPU: {torch.cuda.get_device_name(0)}")

    base_meta = parse_gguf_header(args.base_gguf)
    gguf_tensors = {t["name"]: t for t in base_meta["tensors"]}
    arch = base_meta["arch"]
    print(f"[{tag}] Base GGUF: {args.base_gguf} (arch={arch}, {len(gguf_tensors)} tensors)")

    # Default: q_proj, k_proj, o_proj, gate_proj, up_proj (keeping attn_v in Q6_K and ffn_down in Q4_K)
    target_submodules = [
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.o_proj",
        "mlp.gate_proj",
        "mlp.up_proj",
    ]
    if args.quantize_down:
        target_submodules.append("mlp.down_proj")
    if args.quantize_v:
        target_submodules.append("self_attn.v_proj")
    print(f"[{tag}] Target {tag} projections: {target_submodules}")

    print(f"[{tag}] Loading tokenizer & {args.nsamples}x{args.seqlen} calibration samples...")
    tokenizer = AutoTokenizer.from_pretrained(args.hf_model, trust_remote_code=args.trust_remote_code)
    cal_samples = load_calibration_tokens(tokenizer, args.nsamples, args.seqlen, args.wiki_file)

    import json
    from transformers import AutoConfig
    from huggingface_hub import snapshot_download
    from safetensors import safe_open

    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    if os.path.isdir(args.hf_model):
        model_dir = args.hf_model
    else:
        print(f"[{tag}] Downloading/locating safetensors for {args.hf_model}...")
        model_dir = snapshot_download(
            args.hf_model,
            allow_patterns=["*.safetensors", "*.json", "*.model", "*.txt"],
        )

    index_path = os.path.join(model_dir, "model.safetensors.index.json")
    single_st = os.path.join(model_dir, "model.safetensors")
    weight_map = {}
    if os.path.exists(index_path):
        with open(index_path, "r", encoding="utf-8") as f_idx:
            weight_map = json.load(f_idx)["weight_map"]
    elif os.path.exists(single_st):
        with safe_open(single_st, framework="pt", device="cpu") as f_st:
            weight_map = {k: "model.safetensors" for k in f_st.keys()}

    streaming = len(weight_map) > 0

    def _load_submodule_weights(module, prefix, dev):
        prefix_dot = prefix + "."
        by_shard = {}
        for k, shard in weight_map.items():
            if k.startswith(prefix_dot):
                by_shard.setdefault(shard, []).append(k)
        sub_sd = {}
        for shard, keys in by_shard.items():
            with safe_open(os.path.join(model_dir, shard), framework="pt", device="cpu") as f_st:
                for k in keys:
                    sub_sd[k[len(prefix_dot):]] = f_st.get_tensor(k).to(dtype=dtype)
        module.load_state_dict(sub_sd, strict=False, assign=True)
        module.to(dev)
        if hasattr(module, "self_attn") and hasattr(module.self_attn, "rotary_emb"):
            r = module.self_attn.rotary_emb
            if any(b.device.type == "meta" for b in r.buffers()):
                r_cls = type(r)
                try:
                    module.self_attn.rotary_emb = r_cls(config=model.config, device=dev)
                except TypeError:
                    module.self_attn.rotary_emb = r_cls(config=model.config).to(dev)

    if streaming:
        print(f"[{tag}] Streaming HF model {args.hf_model} layer-by-layer from safetensors ({len(weight_map)} tensors)...")
        config = AutoConfig.from_pretrained(model_dir, trust_remote_code=args.trust_remote_code)
        with torch.device("meta"):
            model = AutoModelForCausalLM.from_config(config, trust_remote_code=args.trust_remote_code)
        if hasattr(model.model, "rotary_emb"):
            rot_cls = type(model.model.rotary_emb)
            try:
                model.model.rotary_emb = rot_cls(config=config, device=device)
            except TypeError:
                model.model.rotary_emb = rot_cls(config=config).to(device)
    else:
        print(f"[{tag}] Loading HF model {args.hf_model} (bf16/fp16 on CPU, layer-by-layer on {device})...")
        model = AutoModelForCausalLM.from_pretrained(
            model_dir,
            dtype=dtype,
            low_cpu_mem_usage=True,
            trust_remote_code=args.trust_remote_code,
        )

    model.eval()
    model.config.use_cache = False

    layers = model.model.layers
    n_layers = len(layers)
    print(f"[{tag}] Model ready: {n_layers} layers (streaming={streaming})")

    inps = []
    layer_kwargs = {}

    class Catcher(torch.nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

        def forward(self, hidden_states, **kwargs):
            inps.append(hidden_states.detach().cpu())
            if not layer_kwargs:
                for k, v in kwargs.items():
                    if torch.is_tensor(v):
                        layer_kwargs[k] = v.detach().cpu()
                    elif isinstance(v, tuple):
                        layer_kwargs[k] = tuple(
                            x.detach().cpu() if torch.is_tensor(x) else x for x in v
                        )
                    else:
                        layer_kwargs[k] = v
            raise ValueError("CatcherStop")

    if streaming:
        _load_submodule_weights(model.model.embed_tokens, "model.embed_tokens", device)
    else:
        model.model.embed_tokens.to(device)
    if hasattr(model.model, "rotary_emb"):
        model.model.rotary_emb.to(device)
    layers[0] = Catcher(layers[0])
    with torch.no_grad():
        for batch in cal_samples:
            try:
                model(batch.to(device))
            except ValueError as e:
                if str(e) != "CatcherStop":
                    raise
    layers[0] = layers[0].module
    if streaming:
        model.model.embed_tokens.to("meta")
    else:
        model.model.embed_tokens.cpu()
    if hasattr(model.model, "rotary_emb"):
        model.model.rotary_emb.cpu()
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    Q_mat = torch.from_numpy(build_dt8_transform_np()).to(device=device, dtype=torch.float32)

    def _move_kwargs(kw, dev):
        out = {}
        for k, v in kw.items():
            if torch.is_tensor(v):
                out[k] = v.to(dev)
            elif isinstance(v, tuple):
                out[k] = tuple(x.to(dev) if torch.is_tensor(x) else x for x in v)
            else:
                out[k] = v
        return out

    kw_dev = _move_kwargs(layer_kwargs, device)
    replacements: Dict[str, Tuple[int, bytes]] = {}
    start_layer = 0
    ckpt_dir = args.checkpoint_dir.strip()
    if ckpt_dir:
        os.makedirs(ckpt_dir, exist_ok=True)
        meta_file = os.path.join(ckpt_dir, "meta.pt")
        legacy_file = os.path.join(ckpt_dir, "state.pt")
        if os.path.exists(meta_file):
            ck = torch.load(meta_file, map_location="cpu", weights_only=False)
            start_layer = int(ck["next_layer"])
            inps = ck["inps"]
            for prev_l in range(start_layer):
                lf = os.path.join(ckpt_dir, f"layer_{prev_l:02d}.pkl")
                if os.path.exists(lf):
                    with open(lf, "rb") as f_l:
                        replacements.update(pickle.load(f_l))
            if os.path.exists(legacy_file) and len(replacements) == 0:
                lck = torch.load(legacy_file, map_location="cpu", weights_only=False)
                replacements.update(lck["replacements"])
            print(f"[{tag}] Resuming from checkpoint {meta_file} at Layer {start_layer + 1}/{n_layers} ({len(replacements)} tensors saved)")
        elif os.path.exists(legacy_file):
            ck = torch.load(legacy_file, map_location="cpu", weights_only=False)
            start_layer = int(ck["next_layer"])
            inps = ck["inps"]
            replacements = ck["replacements"]
            # Migrate legacy replacements once so future saves stay tiny and instant
            with open(os.path.join(ckpt_dir, "legacy_repl.pkl"), "wb") as f_l:
                pickle.dump(replacements, f_l, protocol=pickle.HIGHEST_PROTOCOL)
            print(f"[{tag}] Resuming from legacy checkpoint {legacy_file} at Layer {start_layer + 1}/{n_layers} ({len(replacements)} tensors saved)")
        legacy_pkl = os.path.join(ckpt_dir, "legacy_repl.pkl")
        if os.path.exists(legacy_pkl):
            with open(legacy_pkl, "rb") as f_l:
                leg = pickle.load(f_l)
            for k_leg, v_leg in leg.items():
                replacements.setdefault(k_leg, v_leg)

    for l_idx in range(start_layer, n_layers):
        tl = time.time()
        if streaming:
            _load_submodule_weights(layers[l_idx], f"model.layers.{l_idx}", device)
            layer = layers[l_idx]
        else:
            layer = layers[l_idx].to(device)

        named_mods = {}
        for sub in target_submodules:
            mod = layer
            for attr in sub.split("."):
                mod = getattr(mod, attr)
            gguf_name = f"blk.{l_idx}.{HF_TO_GGUF_SUFFIX[sub]}"
            if gguf_name not in gguf_tensors:
                raise KeyError(f"Tensor {gguf_name} not found in base GGUF")
            M, K = mod.weight.shape
            dims = gguf_tensors[gguf_name]["dims"]
            if dims[:2] != [K, M]:
                raise ValueError(
                    f"Shape mismatch for {gguf_name}: HF=({M},{K}) vs GGUF dims={dims}"
                )
            if K % qk_block == 0:
                named_mods[sub] = (mod, gguf_name)

        hessians = {}
        counts = {}
        hooks = []

        def _make_hook(key):
            def _hook(_m, inp, _out):
                x = inp[0].detach().reshape(-1, inp[0].shape[-1]).to(torch.float32)
                n_tok = x.shape[0]
                if key not in hessians:
                    hessians[key] = torch.zeros((x.shape[1], x.shape[1]), dtype=torch.float32, device=device)
                    counts[key] = 0
                hessians[key].addmm_(x.T, x)
                counts[key] += n_tok
            return _hook

        for sub, (mod, _) in named_mods.items():
            hooks.append(mod.register_forward_hook(_make_hook(sub)))

        do_pv = (fmt == "dt18s" and args.pv_steps > 0)
        target_outs = []
        with torch.no_grad():
            for h_in in inps:
                y_ref = layer(h_in.to(device), **kw_dev)
                if do_pv:
                    if isinstance(y_ref, tuple):
                        y_ref = y_ref[0]
                    target_outs.append(y_ref.detach().cpu())

        for h in hooks:
            h.remove()

        max_rmse = 0.0
        pv_states = {}
        pv_shapes = {}
        for sub, (mod, gguf_name) in named_mods.items():
            W_f32 = mod.weight.detach().to(torch.float32)
            H_f32 = hessians[sub] * (2.0 / max(1, counts[sub]))
            if do_pv:
                W_deq, st = gptq_quantize_dt18s_layer(
                    W_f32, H_f32, Q_mat, damp_percent=args.damp, return_state=True
                )
                pv_states[sub] = st
                pv_shapes[sub] = W_f32.shape
                packed_bytes = None
            else:
                W_deq, packed_bytes = quant_fn(
                    W_f32, H_f32, Q_mat, damp_percent=args.damp
                )
            rmse = torch.sqrt(torch.mean((W_f32 - W_deq) ** 2)).item()
            if rmse > max_rmse:
                max_rmse = rmse
            mod.weight.data.copy_(W_deq.to(mod.weight.dtype))
            if not do_pv:
                if arch == "llama" and sub in ("self_attn.q_proj", "self_attn.k_proj"):
                    n_h = int(model.config.num_attention_heads) if sub == "self_attn.q_proj" else int(
                        getattr(model.config, "num_key_value_heads", model.config.num_attention_heads)
                    )
                    M_cur, K_cur = W_f32.shape
                    row_bytes = (K_cur // qk_block) * block_bytes
                    arr = np.frombuffer(packed_bytes, dtype=np.uint8).reshape(n_h, 2, M_cur // n_h // 2, row_bytes)
                    packed_bytes = np.ascontiguousarray(arr.swapaxes(1, 2)).tobytes()
                replacements[gguf_name] = (ggml_type, packed_bytes)
            del W_f32, H_f32, W_deq
        hessians.clear()

        pv_msg = ""
        if do_pv:
            mse_b, mse_a, best_st, upd_norms = dt18s_pv_tune_layer(
                layer, named_mods, pv_states, inps, target_outs, kw_dev, Q_mat,
                pv_steps=args.pv_steps, pv_lr=args.pv_lr, device=device,
            )
            drop_pct = 100.0 * (mse_b - mse_a) / max(mse_b, 1e-12)
            pv_msg = f" | PV-MSE {mse_b:.5f}->{mse_a:.5f} (-{drop_pct:.1f}%)"
            for sub, (_, gguf_name) in named_mods.items():
                st = best_st[sub]
                packed_bytes = pack_dt18s_blocks_np(
                    st["d_fp16"].cpu().numpy(),
                    st["sc_u8"].cpu().numpy(),
                    st["sgn_u8"].cpu().numpy(),
                    st["idx_u8"].cpu().numpy(),
                )
                if arch == "llama" and sub in ("self_attn.q_proj", "self_attn.k_proj"):
                    n_h = int(model.config.num_attention_heads) if sub == "self_attn.q_proj" else int(
                        getattr(model.config, "num_key_value_heads", model.config.num_attention_heads)
                    )
                    M_cur, K_cur = pv_shapes[sub]
                    row_bytes = (K_cur // qk_block) * block_bytes
                    arr = np.frombuffer(packed_bytes, dtype=np.uint8).reshape(n_h, 2, M_cur // n_h // 2, row_bytes)
                    packed_bytes = np.ascontiguousarray(arr.swapaxes(1, 2)).tobytes()
                replacements[gguf_name] = (ggml_type, packed_bytes)
            for norm_suf, norm_arr in upd_norms.items():
                norm_name = f"blk.{l_idx}.{norm_suf}"
                if norm_name in gguf_tensors and gguf_tensors[norm_name]["type"] == GGML_TYPE_F32:
                    replacements[norm_name] = (GGML_TYPE_F32, np.ascontiguousarray(norm_arr, dtype=np.float32).tobytes())
            del target_outs, pv_states, best_st

        outs = []
        with torch.no_grad():
            for h_in in inps:
                y = layer(h_in.to(device), **kw_dev)
                if isinstance(y, tuple):
                    y = y[0]
                outs.append(y.detach().cpu())
        inps = outs

        if streaming:
            layers[l_idx] = layer.to("meta")
        else:
            layers[l_idx] = layer.cpu()
        del layer
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        print(
            f"  [Layer {l_idx + 1:2d}/{n_layers}] quantized {len(named_mods)} tensors "
            f"(max weight RMSE={max_rmse:.5f}{pv_msg}) in {time.time() - tl:.1f}s"
        )
        if ckpt_dir:
            layer_prefix = f"blk.{l_idx}."
            layer_repl = {k: v for k, v in replacements.items() if k.startswith(layer_prefix)}
            lf_tmp = os.path.join(ckpt_dir, f"layer_{l_idx:02d}.pkl.tmp")
            lf_fin = os.path.join(ckpt_dir, f"layer_{l_idx:02d}.pkl")
            with open(lf_tmp, "wb") as f_l:
                pickle.dump(layer_repl, f_l, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(lf_tmp, lf_fin)
            if (l_idx + 1) % 4 == 0 or (l_idx + 1) == n_layers:
                tmp_f = os.path.join(ckpt_dir, "meta.pt.tmp")
                fin_f = os.path.join(ckpt_dir, "meta.pt")
                torch.save({"next_layer": l_idx + 1, "inps": inps}, tmp_f)
                os.replace(tmp_f, fin_f)

    print(f"[{tag}] Writing patched GGUF -> {args.out_gguf} ({len(replacements)} {fmt.upper()} tensors)...")
    write_patched_gguf(args.base_gguf, args.out_gguf, replacements, new_file_type=llama_ftype)
    out_gib = os.path.getsize(args.out_gguf) / (1024 ** 3)
    print(f"[{tag}] DONE in {(time.time() - t0) / 60:.1f} min -> {args.out_gguf} ({out_gib:.2f} GiB)")


def main():
    parser = argparse.ArgumentParser(
        description="Export DT8-GPTQ (3.625 bpw), DT4-GPTQ (2.5625 bpw), DT4S-GPTQ (2.8125 bpw), or DT18S-GPTQ (1.8125 bpw) GGUF for llama.cpp"
    )
    parser.add_argument(
        "--format",
        choices=["dt8", "dt4", "dt4s", "dt18s", "d4ps32", "t25s"],
        default="dt8",
        help="Quantization format: 'dt8' (3.625 bpw), 'dt4' (2.5625 bpw), 'dt4s' (2.8125 bpw), 'dt18s' (1.8125 bpw), 'd4ps32' (2.5625 bpw D4+1/4 lattice), or 't25s' (2.8125 bpw 2D Circular Trellis)",
    )
    parser.add_argument("--hf-model", required=True, help="HuggingFace model ID or local path (e.g. Qwen/Qwen3-4B)")
    parser.add_argument("--base-gguf", required=True, help="Base GGUF file (supplies metadata, embeddings, attn_v, ffn_down, norms)")
    parser.add_argument("--out-gguf", required=True, help="Output GPTQ GGUF path")
    parser.add_argument("--nsamples", type=int, default=128, help="Number of calibration sequences (default: 128)")
    parser.add_argument("--seqlen", type=int, default=512, help="Calibration sequence length (default: 512)")
    parser.add_argument("--damp", type=float, default=0.01, help="GPTQ Hessian damping ratio (default: 0.01)")
    parser.add_argument("--pv-steps", type=int, default=0, help="Block-wise PV-Tuning distillation steps per layer for dt18s (e.g. 50, default: 0 = off)")
    parser.add_argument("--pv-lr", type=float, default=5e-3, help="Base Adam LR for PV-Tuning (default: 5e-3)")
    parser.add_argument("--checkpoint-dir", default="", help="Optional directory to save/resume per-layer progress (prevents losing work on Colab disconnect)")
    parser.add_argument("--wiki-file", type=str, default=None, help="Optional local WikiText-2 text file")
    parser.add_argument("--quantize-down", action="store_true", help="Also quantize ffn_down (default: keep base Q4_K)")
    parser.add_argument("--quantize-v", action="store_true", help="Also quantize attn_v (default: keep base Q6_K)")
    parser.add_argument("--trust-remote-code", action="store_true", help="Allow HuggingFace custom model code execution (default: False)")
    parser.add_argument("--allow-awq-base", action="store_true", help="Allow AWQ-scaled base GGUF even when --hf-model is non-AWQ (not recommended)")
    args = parser.parse_args()
    run_gptq_export(args)


if __name__ == "__main__":
    main()