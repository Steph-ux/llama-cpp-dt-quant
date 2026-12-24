#!/usr/bin/env python3
"""
deepqad_sparse_trainer.py — Release v9.0 (DarkMoon / llama-cpp-dt-quant)
=======================================================================
Quantization-Aware Distillation (QAD) + SwiGLU Gate Sparsity Trainer for
native GGML_TYPE_H2S (2.1875 bpw) and GGML_TYPE_H3S (3.1875 bpw) with
LLAMA_FFN_SPARSE Zero-Read Skipping.

Combines three synergistic objectives on any HuggingFace SwiGLU causal LM
(e.g., Qwen3.5-9B, Qwen2.5, Llama-3, Mistral):
  1. Hardware-Exact Hadamard-256 + Symmetric STE Fake-Quantization:
       - Random sign flip (deterministic per-index PRNG matching dt9_sign_at)
       - Orthogonal FWHT-256 along the input dimension (K)
       - Group-256 scale + 8x32 sub-block 4-bit scales
       - Symmetric mid-riser grid:
           * H2S (2-bit): {-3, -1, +1, +3}
           * H3S (3-bit): {-7, -5, -3, -1, +1, +3, +5, +7}
       - Straight-Through Estimator (STE) gradients flow cleanly to FP32/BF16 weights.
  2. SwiGLU Gate Sparsity Loss (for LLAMA_FFN_SPARSE Zero-Read Skipping):
       - Hooks every MLP `gate_proj` + `act_fn` (SiLU) output.
       - Applies soft-threshold L1 penalty + Top-K sparsity target (default: 75% zeros)
         so that at inference time, `LLAMA_FFN_SPARSE=0.75` skips 75% of W_up and W_down
         RAM reads with near-zero perplexity loss.
  3. Reverse/Forward KL Divergence Distillation from FP16/BF16 Teacher:
       - Preserves reasoning, code, and long-tail token distributions much better
         than standard cross-entropy SFT at 2-bit / 3-bit precision.

Usage:
  python3 deepqad_sparse_trainer.py \
      --model Qwen/Qwen3.5-9B \
      --dataset wikitext \
      --dataset-config wikitext-2-raw-v1 \
      --bits 2 \
      --target-sparsity 0.75 \
      --steps 500 \
      --lr 2e-5 \
      --output ./darkmoon_h2s_sparse_9b

After training, convert to GGUF (`convert_hf_to_gguf.py`) and quantize natively:
  ./build/bin/llama-quantize --imatrix imatrix.gguf model-f16.gguf model-H2S.gguf H2S
  LLAMA_FFN_SPARSE=0.75 ./build/bin/llama-cli -m model-H2S.gguf -p "..."
"""

import argparse
import math
import os
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. Exact Hardware-Matched Hadamard-256 Sign Flip & FWHT
# ---------------------------------------------------------------------------

def dt9_sign_vector_256(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """
    Matches `dt9_sign_at(int i)` in ggml/src/ggml-dt9.h bit-for-bit:
      uint32_t x = (uint32_t)(i + 1) * 0x9E3779B1u;
      x ^= x >> 16; x *= 0x85EBCA6Bu; x ^= x >> 13;
      return (x & 1u) ? -1.0f : 1.0f;
    """
    signs = []
    for i in range(256):
        x = ((i + 1) * 0x9E3779B1) & 0xFFFFFFFF
        x ^= (x >> 16)
        x = (x * 0x85EBCA6B) & 0xFFFFFFFF
        x ^= (x >> 13)
        signs.append(-1.0 if (x & 1) else 1.0)
    return torch.tensor(signs, device=device, dtype=dtype)


def fwht_256(x: torch.Tensor) -> torch.Tensor:
    """
    Orthonormal Fast Walsh-Hadamard Transform on the last dimension (size 256).
    x: [..., 256] -> returns H_256 @ x / sqrt(256)
    """
    orig_shape = x.shape
    h = x.reshape(-1, 256)
    step = 1
    while step < 256:
        h = h.view(-1, 256 // (2 * step), 2, step)
        a = h[:, :, 0, :]
        b = h[:, :, 1, :]
        h = torch.cat([a + b, a - b], dim=2)
        step *= 2
    h = h.reshape(orig_shape) * (1.0 / 16.0)  # 1 / sqrt(256) = 1/16
    return h


# ---------------------------------------------------------------------------
# 2. H2S (2-bit) & H3S (3-bit) STE Fake Quantizer
# ---------------------------------------------------------------------------

class HadamardSymmetricFakeQuant(nn.Module):
    """
    Differentiable STE fake quantizer matching GGML_TYPE_H2S (bits=2)
    and GGML_TYPE_H3S (bits=3).
    """

    def __init__(self, bits: int = 2, enabled: bool = True):
        super().__init__()
        if bits not in (2, 3):
            raise ValueError(f"Only bits=2 (H2S) and bits=3 (H3S) are supported, got {bits}")
        self.bits = bits
        self.enabled = enabled
        self.q_levels = 4 if bits == 2 else 8      # {0..3} or {0..7}
        self.q_offset = 3.0 if bits == 2 else 7.0  # 2*q - offset -> {-3,-1,+1,+3} or {-7..+7}
        self.register_buffer("signs256", dt9_sign_vector_256(torch.device("cpu"), torch.float32))

    def forward(self, w: torch.Tensor) -> torch.Tensor:
        if not self.enabled or (w.shape[-1] % 256 != 0):
            return w

        orig_dtype = w.dtype
        out_features, in_features = w.shape
        n_blocks = in_features // 256

        # Operate in FP32 for numerical stability of FWHT + scale estimation
        wf = w.float().view(out_features, n_blocks, 256)
        signs = self.signs256.to(device=w.device, dtype=torch.float32)

        # 1. Forward randomized Hadamard-256 transform
        hw = fwht_256(wf * signs)

        # 2. Sub-block (8 x 32) scale + 4-bit quantized sub-scales matching block_h2s/block_h3s
        hw_sub = hw.view(out_features, n_blocks, 8, 32)
        sub_max = hw_sub.abs().amax(dim=-1) / self.q_offset  # [O, B, 8]
        d_super = sub_max.amax(dim=-1, keepdim=True).clamp(min=1e-8) / 15.0  # [O, B, 1]
        sc4 = torch.clamp(torch.round(sub_max / d_super), 1.0, 15.0)
        sub_scale = (d_super * sc4).unsqueeze(-1)  # [O, B, 8, 1]

        # 3. Symmetric odd-integer grid quantization: q in {0..q_levels-1} -> (2*q - q_offset)
        q_float = (hw_sub / sub_scale + self.q_offset) * 0.5
        q_int = torch.clamp(torch.round(q_float), 0.0, float(self.q_levels - 1))
        hw_q = ((2.0 * q_int - self.q_offset) * sub_scale).view(out_features, n_blocks, 256)

        # 4. Inverse Hadamard-256 + sign flip (self-inverse orthogonal transform)
        w_q = (fwht_256(hw_q) * signs).view(out_features, in_features)

        # 5. Straight-Through Estimator (STE)
        w_ste = wf.view(out_features, in_features) + (w_q - wf.view(out_features, in_features)).detach()
        return w_ste.to(orig_dtype)


class QADLinearWrapper(nn.Module):
    """Wraps an existing nn.Linear with HadamardSymmetricFakeQuant on its weight."""

    def __init__(self, linear: nn.Linear, bits: int = 2):
        super().__init__()
        self.linear = linear
        self.fake_quant = HadamardSymmetricFakeQuant(bits=bits, enabled=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_q = self.fake_quant(self.linear.weight)
        return F.linear(x, w_q, self.linear.bias)


def wrap_linear_layers_for_qad(
    model: nn.Module,
    bits: int = 2,
    skip_patterns: Tuple[str, ...] = ("lm_head", "embed_tokens"),
) -> int:
    """Replaces eligible nn.Linear layers (in_features % 256 == 0) with QADLinearWrapper."""
    wrapped = 0
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            full_name = f"{name}.{child_name}" if name else child_name
            if any(pat in full_name for pat in skip_patterns):
                continue
            if isinstance(child, nn.Linear) and (child.in_features % 256 == 0):
                setattr(module, child_name, QADLinearWrapper(child, bits=bits))
                wrapped += 1
    return wrapped


def unwrap_qad_linear_layers(model: nn.Module) -> None:
    """Restores unwrapped nn.Linear modules before saving clean HF weights."""
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, QADLinearWrapper):
                setattr(module, child_name, child.linear)


# ---------------------------------------------------------------------------
# 3. SwiGLU Gate Sparsity Hook & Loss (for LLAMA_FFN_SPARSE Zero-Read)
# ---------------------------------------------------------------------------

class SwiGLUSparsityTracker:
    """
    Attaches forward hooks to every MLP `gate_proj` to collect post-SiLU
    gate activations, compute L1/Top-K sparsity loss, and monitor real
    activation sparsity for LLAMA_FFN_SPARSE Zero-Read Skipping.
    """

    def __init__(self, target_sparsity: float = 0.75):
        self.target_sparsity = target_sparsity
        self.gate_activations: List[torch.Tensor] = []
        self.handles: List[torch.utils.hooks.RemovableHandle] = []

    def attach(self, model: nn.Module) -> int:
        count = 0
        for name, module in model.named_modules():
            if name.endswith("gate_proj"):
                handle = module.register_forward_hook(self._hook_fn)
                self.handles.append(handle)
                count += 1
        return count

    def _hook_fn(self, _module: nn.Module, _inp, out: torch.Tensor) -> None:
        # Compute SiLU(gate_proj(x)) directly to match llama.cpp SwiGLU gate
        self.gate_activations.append(F.silu(out))

    def compute_loss_and_stats(self) -> Tuple[torch.Tensor, Dict[str, float]]:
        if not self.gate_activations:
            zero = torch.tensor(0.0)
            return zero, {"sparsity_ratio": 0.0, "energy_kept": 1.0}

        total_loss = 0.0
        zero_ratios = []
        energy_kept_list = []

        for g in self.gate_activations:
            abs_g = g.abs()
            # Threshold at target_sparsity quantile per token
            flat = abs_g.reshape(-1, abs_g.shape[-1])
            k_drop = max(1, int(flat.shape[-1] * self.target_sparsity))
            # Soft L1 pressure specifically on the bottom-k_drop neurons so top-(1-s) stay intact
            vals, _ = torch.sort(flat, dim=-1)
            bottom_k = vals[:, :k_drop]
            top_k = vals[:, k_drop:]

            # Push bottom-k towards 0 while preserving top-k magnitude
            total_loss = total_loss + bottom_k.mean()

            with torch.no_grad():
                thr = vals[:, k_drop - 1 : k_drop]
                # Measure how much energy is in the kept top-(1-s) neurons
                total_e = (flat * flat).sum(dim=-1).clamp(min=1e-12)
                kept_e = (top_k * top_k).sum(dim=-1)
                energy_kept_list.append((kept_e / total_e).mean().item())
                # Effective near-zero fraction (< 1% of token max)
                near_zero = (flat < (0.01 * vals[:, -1:])).float().mean().item()
                zero_ratios.append(near_zero)

        loss = total_loss / len(self.gate_activations)
        stats = {
            "sparsity_ratio": sum(zero_ratios) / len(zero_ratios),
            "energy_kept": sum(energy_kept_list) / len(energy_kept_list),
        }
        self.gate_activations.clear()
        return loss, stats

    def clear(self) -> None:
        self.gate_activations.clear()

    def remove(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()


# ---------------------------------------------------------------------------
# 4. KL Divergence Distillation Loss
# ---------------------------------------------------------------------------

def kl_distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Forward KL(teacher || student) in FP32 over vocabulary dimension."""
    s_log_probs = F.log_softmax(student_logits.float() / temperature, dim=-1)
    t_probs = F.softmax(teacher_logits.float() / temperature, dim=-1)
    kl = F.kl_div(s_log_probs, t_probs, reduction="batchmean") * (temperature * temperature)
    return kl


# ---------------------------------------------------------------------------
# 5. Main Training Loop
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="DarkMoon v9.0 DeepQAD + SwiGLU Zero-Read Sparsity Trainer for H2S/H3S"
    )
    p.add_argument("--model", type=str, required=True, help="Student HF model name or local path")
    p.add_argument("--teacher", type=str, default=None, help="Teacher HF model (defaults to --model)")
    p.add_argument("--dataset", type=str, default="wikitext", help="HuggingFace dataset name")
    p.add_argument("--dataset-config", type=str, default="wikitext-2-raw-v1", help="HF dataset config")
    p.add_argument("--split", type=str, default="train", help="Dataset split")
    p.add_argument("--bits", type=int, default=2, choices=[2, 3], help="2 for H2S, 3 for H3S")
    p.add_argument("--target-sparsity", type=float, default=0.75, help="Target SwiGLU gate sparsity (0.0-0.9)")
    p.add_argument("--lambda-sparse", type=float, default=0.05, help="Weight for SwiGLU sparsity loss")
    p.add_argument("--lambda-ce", type=float, default=0.10, help="Weight for auxiliary next-token CE loss")
    p.add_argument("--temperature", type=float, default=1.0, help="Distillation temperature")
    p.add_argument("--seq-len", type=int, default=512, help="Training sequence length")
    p.add_argument("--batch-size", type=int, default=1, help="Micro-batch size")
    p.add_argument("--grad-accum", type=int, default=8, help="Gradient accumulation steps")
    p.add_argument("--steps", type=int, default=300, help="Total optimizer steps")
    p.add_argument("--lr", type=float, default=2e-5, help="Peak learning rate")
    p.add_argument("--warmup-steps", type=int, default=30, help="Linear warmup steps")
    p.add_argument("--log-every", type=int, default=10, help="Log interval in optimizer steps")
    p.add_argument("--output", type=str, default="./darkmoon_h2s_sparse_out", help="Output directory")
    p.add_argument("--bf16", action="store_true", default=True, help="Use bfloat16 mixed precision")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (args.bf16 and torch.cuda.is_available()) else torch.float32
    teacher_name = args.teacher or args.model

    print(f"[DeepQAD v9.0] Student: {args.model} | Teacher: {teacher_name}")
    print(f"[DeepQAD v9.0] Format: {'H2S (2-bit)' if args.bits == 2 else 'H3S (3-bit)'} | "
          f"Target SwiGLU Sparsity: {args.target_sparsity*100:.1f}% | Device: {device} ({dtype})")

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    student = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=dtype, device_map="auto" if torch.cuda.is_available() else None
    )
    student.config.use_cache = False
    if hasattr(student, "gradient_checkpointing_enable"):
        student.gradient_checkpointing_enable()

    n_wrapped = wrap_linear_layers_for_qad(student, bits=args.bits)
    print(f"[DeepQAD v9.0] Wrapped {n_wrapped} linear layers with Hadamard-256 {args.bits}-bit STE fake-quant.")

    sparsity_tracker = SwiGLUSparsityTracker(target_sparsity=args.target_sparsity)
    n_gates = sparsity_tracker.attach(student)
    print(f"[DeepQAD v9.0] Attached SwiGLU Zero-Read sparsity hooks to {n_gates} gate_proj layers.")

    teacher = AutoModelForCausalLM.from_pretrained(
        teacher_name, torch_dtype=dtype, device_map="auto" if torch.cuda.is_available() else None
    )
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    # Load and pack token stream
    ds = load_dataset(args.dataset, args.dataset_config, split=args.split)
    text_col = "text" if "text" in ds.column_names else ds.column_names[0]
    token_buf: List[int] = []
    for row in ds:
        txt = row[text_col]
        if txt and txt.strip():
            token_buf.extend(tokenizer.encode(txt, add_special_tokens=False))
            token_buf.append(tokenizer.eos_token_id)
        if len(token_buf) >= args.steps * args.grad_accum * args.batch_size * args.seq_len + args.seq_len:
            break

    total_chunks = (len(token_buf) - 1) // args.seq_len
    if total_chunks < 1:
        raise RuntimeError("Dataset too small for requested --seq-len.")
    print(f"[DeepQAD v9.0] Prepared {total_chunks} packed sequences of length {args.seq_len}.")

    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(optimizer, args.warmup_steps, args.steps)

    student.train()
    chunk_idx = 0
    t0 = time.time()

    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        acc_kl = 0.0
        acc_ce = 0.0
        acc_sp = 0.0
        last_stats = {"sparsity_ratio": 0.0, "energy_kept": 1.0}

        for _ in range(args.grad_accum):
            batch_ids = []
            for _ in range(args.batch_size):
                start = (chunk_idx % total_chunks) * args.seq_len
                chunk_idx += 1
                batch_ids.append(token_buf[start : start + args.seq_len])

            input_ids = torch.tensor(batch_ids, dtype=torch.long, device=device)

            with torch.no_grad():
                t_out = teacher(input_ids=input_ids)
                t_logits = t_out.logits

            sparsity_tracker.clear()
            s_out = student(input_ids=input_ids, labels=input_ids)
            s_logits = s_out.logits

            loss_kl = kl_distillation_loss(s_logits, t_logits, temperature=args.temperature)
            loss_ce = s_out.loss
            loss_sp, last_stats = sparsity_tracker.compute_loss_and_stats()
            loss_sp = loss_sp.to(device=loss_kl.device, dtype=loss_kl.dtype)

            loss = (loss_kl + args.lambda_ce * loss_ce + args.lambda_sparse * loss_sp) / args.grad_accum
            loss.backward()

            acc_kl += loss_kl.item() / args.grad_accum
            acc_ce += loss_ce.item() / args.grad_accum
            acc_sp += loss_sp.item() / args.grad_accum

        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if step % args.log_every == 0 or step == 1 or step == args.steps:
            elapsed = time.time() - t0
            print(
                f"step {step:4d}/{args.steps} | kl={acc_kl:.4f} | ce={acc_ce:.4f} | "
                f"sp_loss={acc_sp:.4f} | near_zero={last_stats['sparsity_ratio']*100:.1f}% | "
                f"top_energy={last_stats['energy_kept']*100:.1f}% | "
                f"lr={scheduler.get_last_lr()[0]:.2e} | {elapsed:.1f}s"
            )

    sparsity_tracker.remove()
    unwrap_qad_linear_layers(student)
    os.makedirs(args.output, exist_ok=True)
    student.save_pretrained(args.output, safe_serialization=True)
    tokenizer.save_pretrained(args.output)
    print(f"[DeepQAD v9.0] Saved QAD+Sparse checkpoint to {args.output}")
    print(
        f"[DeepQAD v9.0] Next: convert_hf_to_gguf.py -> llama-quantize --imatrix ... "
        f"{'H2S' if args.bits == 2 else 'H3S'} -> run with LLAMA_FFN_SPARSE={args.target_sparsity}"
    )


if __name__ == "__main__":
    main()
