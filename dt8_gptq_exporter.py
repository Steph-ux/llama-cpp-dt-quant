#!/usr/bin/env python3
"""
DT8 / DT4 GPTQ Exporter for llama.cpp:
  - `--format dt8`: GGML_TYPE_DT8 = 147 (3.625 bpw, FWHT-256 3-bit asymmetric, 116 B / 256 weights)
  - `--format dt4`: GGML_TYPE_DT4 = 148 (2.5625 bpw, FWHT-256 4D VQ 64-entry, 82 B / 256 weights)
  - `--format dt4s`: GGML_TYPE_DT4S = 149 (2.8125 bpw, FWHT-256 4D VQ + 16x4-bit sub-block scales, 90 B / 256 weights)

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
import struct
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Exact DT8 / DT4 / DT9 constants (must match ggml/src/ggml-dt9.h & ggml-common.h)
# ---------------------------------------------------------------------------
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
    else:
        raise ValueError(f"Unsupported --format: {args.format} (use 'dt8', 'dt4', or 'dt4s')")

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

    for l_idx in range(n_layers):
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

        with torch.no_grad():
            for h_in in inps:
                _ = layer(h_in.to(device), **kw_dev)

        for h in hooks:
            h.remove()

        max_rmse = 0.0
        for sub, (mod, gguf_name) in named_mods.items():
            W_f32 = mod.weight.detach().to(torch.float32)
            H_f32 = hessians[sub] * (2.0 / max(1, counts[sub]))
            W_deq, packed_bytes = quant_fn(
                W_f32, H_f32, Q_mat, damp_percent=args.damp
            )
            rmse = torch.sqrt(torch.mean((W_f32 - W_deq) ** 2)).item()
            if rmse > max_rmse:
                max_rmse = rmse
            mod.weight.data.copy_(W_deq.to(mod.weight.dtype))
            # For Llama/Mistral GGUF (arch == "llama"), llama.cpp uses interleaved RoPE
            # on attn_q and attn_k, whereas HuggingFace stores split-half rows.
            # Both DT8 and DT4 pack each output row independently, so permuting rows
            # in packed form is bit-exact and matches conversion/llama.py::LlamaModel.permute().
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
            f"(max weight RMSE={max_rmse:.5f}) in {time.time() - tl:.1f}s"
        )

    print(f"[{tag}] Writing patched GGUF -> {args.out_gguf} ({len(replacements)} {fmt.upper()} tensors)...")
    write_patched_gguf(args.base_gguf, args.out_gguf, replacements, new_file_type=llama_ftype)
    out_gib = os.path.getsize(args.out_gguf) / (1024 ** 3)
    print(f"[{tag}] DONE in {(time.time() - t0) / 60:.1f} min -> {args.out_gguf} ({out_gib:.2f} GiB)")


def main():
    parser = argparse.ArgumentParser(
        description="Export DT8-GPTQ (3.625 bpw), DT4-GPTQ (2.5625 bpw), or DT4S-GPTQ (2.8125 bpw) GGUF for llama.cpp"
    )
    parser.add_argument(
        "--format",
        choices=["dt8", "dt4", "dt4s"],
        default="dt8",
        help="Quantization format: 'dt8' (3.625 bpw, default), 'dt4' (2.5625 bpw), or 'dt4s' (2.8125 bpw + 16x4b scales)",
    )
    parser.add_argument("--hf-model", required=True, help="HuggingFace model ID or local path (e.g. Qwen/Qwen3-4B)")
    parser.add_argument("--base-gguf", required=True, help="Base GGUF file (supplies metadata, embeddings, attn_v, ffn_down, norms)")
    parser.add_argument("--out-gguf", required=True, help="Output GPTQ GGUF path")
    parser.add_argument("--nsamples", type=int, default=128, help="Number of calibration sequences (default: 128)")
    parser.add_argument("--seqlen", type=int, default=512, help="Calibration sequence length (default: 512)")
    parser.add_argument("--damp", type=float, default=0.01, help="GPTQ Hessian damping ratio (default: 0.01)")
    parser.add_argument("--wiki-file", type=str, default=None, help="Optional local WikiText-2 text file")
    parser.add_argument("--quantize-down", action="store_true", help="Also quantize ffn_down (default: keep base Q4_K)")
    parser.add_argument("--quantize-v", action="store_true", help="Also quantize attn_v (default: keep base Q6_K)")
    parser.add_argument("--trust-remote-code", action="store_true", help="Allow HuggingFace custom model code execution (default: False)")
    args = parser.parse_args()
    run_gptq_export(args)


if __name__ == "__main__":
    main()