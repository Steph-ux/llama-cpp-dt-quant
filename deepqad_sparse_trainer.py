#!/usr/bin/env python3
"""
DarkMoon v11.2 — DeepQAD + SwiGLU Sparsity Trainer (PyTorch)

Jointly trains a student LLM with:
  1. Hadamard-256 Quantization-Aware Distillation (QAD) for H2S (2-bit) / H3S (3-bit):
       - Exact bit-for-bit match to `DT9_SIGN_MASK[4]` and `dt9_fwht_256_scalar` in
         `ggml/src/ggml-dt9.h` and `quantize_row_h2s_ref` / `quantize_row_h3s_ref`
         in `ggml/src/ggml-quants.c`:
           * Randomized Hadamard-256 sign flip via DT9_SIGN_MASK[4] (i >> 6, i & 63)
           * Orthonormal FWHT-256 (scale 1/16)
           * 8x32 sub-block scales in {1..16}, FP16-rounded d_blk, LS d_opt refit
             clamped to [0.5 * d_blk, 1.5 * d_blk]
           * H2S (2-bit): {-3, -1, +1, +3}
           * H3S (3-bit): {-7, -5, -3, -1, +1, +3, +5, +7}
       - Straight-Through Estimator (STE) gradients flow cleanly to FP32/BF16 weights.
  2. SwiGLU Gate Sparsity Loss (compatible with gradient_checkpointing use_reentrant=False).
  3. Per-token Forward KL Divergence Distillation from FP16/BF16 Teacher.
"""

import argparse
import os
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. Exact Hardware-Matched Hadamard-256 Sign Flip & FWHT (ggml-dt9.h)
# ---------------------------------------------------------------------------

# Exact SplitMix64-derived 256-bit sign mask from ggml/src/ggml-dt9.h:
DT9_SIGN_MASK: Tuple[int, int, int, int] = (
    0x9E3779B97F4A7C15,
    0xBF58476D1CE4E5B9,
    0x94D049BB133111EB,
    0xD6E8FEB86659FD93,
)


def dt9_sign_vector_256(device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """
    Bit-exact match to `dt9_apply_signs_256_scalar` in ggml/src/ggml-dt9.h:
      for i in 0..255:
        bit = (DT9_SIGN_MASK[i >> 6] >> (i & 63)) & 1
        sign[i] = -1.0 if bit else +1.0
    """
    signs = [
        -1.0 if ((DT9_SIGN_MASK[i >> 6] >> (i & 63)) & 1) else 1.0
        for i in range(256)
    ]
    return torch.tensor(signs, device=device, dtype=dtype)


def fwht_256(x: torch.Tensor) -> torch.Tensor:
    """
    Orthonormal Fast Walsh-Hadamard Transform on the last dimension (size 256).
    x: [..., 256] -> returns H_256 @ x / 16.0 (exact match to dt9_fwht_256_scalar).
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
    h = h.reshape(orig_shape) * 0.0625  # 1 / sqrt(256) = 1/16
    return h


# ---------------------------------------------------------------------------
# 2. H2S (2-bit) & H3S (3-bit) STE Fake Quantizer (aligned with ggml-quants.c)
# ---------------------------------------------------------------------------

class HadamardSymmetricFakeQuant(nn.Module):
    """
    Differentiable STE fake quantizer aligned with GGML_TYPE_H2S (bits=2)
    and GGML_TYPE_H3S (bits=3) in ggml/src/ggml-quants.c:
      - DT9_SIGN_MASK[4] + orthonormal FWHT-256
      - 8x32 sub-block scales in {1..16} (stored as 4-bit q_sc in {0..15}, mult = q_sc + 1)
      - FP16 rounding on d_blk = fp16(max_sc / 16.0)
      - LS refit d_opt with guardrail [0.5 * d_blk, 1.5 * d_blk] + FP16 packing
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

    @staticmethod
    def _round_fp16(x: torch.Tensor) -> torch.Tensor:
        return x.to(torch.float16).to(torch.float32)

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

        # 2. Sub-block (8 x 32) scale + 4-bit quantized sub-scales in {1..16}
        hw_sub = hw.view(out_features, n_blocks, 8, 32)
        sub_sc = hw_sub.abs().amax(dim=-1) / self.q_offset  # [O, B, 8]
        max_sc = sub_sc.amax(dim=-1, keepdim=True)          # [O, B, 1]
        active_blk = max_sc > 1e-12

        # C++: d_init = max_sc / 16.0f; d_blk = GGML_FP16_TO_FP32(GGML_FP32_TO_FP16(d_init));
        d_init = max_sc / 16.0
        d_blk = self._round_fp16(d_init)
        active_blk = active_blk & (d_blk > 1e-12)
        d_blk_safe = torch.where(active_blk, d_blk, torch.ones_like(d_blk))

        # C++: qi = clamp(round(sc_f[c] / d_blk) - 1, 0, 15); mult = qi + 1 in {1..16}
        mult = torch.clamp(torch.round(sub_sc / d_blk_safe), 1.0, 16.0)  # [O, B, 8]
        sub_scale = (d_blk_safe * mult).unsqueeze(-1)                    # [O, B, 8, 1]

        # 3. Symmetric odd-integer grid quantization: q in {0..q_levels-1} -> (2*q - q_offset)
        q_float = (hw_sub / sub_scale + self.q_offset) * 0.5
        q_int = torch.clamp(torch.round(q_float), 0.0, float(self.q_levels - 1))
        u = mult.unsqueeze(-1) * (2.0 * q_int - self.q_offset)           # [O, B, 8, 32]

        # 4. Global block LS refit with C++ guardrail [0.5 * d_blk, 1.5 * d_blk]
        num = (hw_sub * u).sum(dim=(-2, -1), keepdim=True).squeeze(-1)   # [O, B, 1]
        den = (u * u).sum(dim=(-2, -1), keepdim=True).squeeze(-1)        # [O, B, 1]
        cand = num / den.clamp(min=1e-18)
        use_cand = (
            active_blk
            & (den > 1e-18)
            & (num > 0.0)
            & (cand >= 0.5 * d_blk_safe)
            & (cand <= 1.5 * d_blk_safe)
        )
        d_opt = torch.where(use_cand, cand, d_blk_safe)
        d_opt = torch.where(active_blk, self._round_fp16(d_opt), torch.zeros_like(d_opt))

        hw_q = (d_opt.unsqueeze(-1) * u).view(out_features, n_blocks, 256)

        # 5. Inverse Hadamard-256 + sign flip (self-inverse orthogonal transform)
        w_q = (fwht_256(hw_q) * signs).view(out_features, in_features)

        # 6. Straight-Through Estimator (STE)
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
# 3. SwiGLU Gate Sparsity Hook & Loss (gradient_checkpointing safe)
# ---------------------------------------------------------------------------

class SwiGLUSparsityTracker:
    """
    Attaches forward hooks to every MLP `gate_proj` to collect post-SiLU
    gate activations, compute L1/Top-K sparsity loss, and monitor real
    activation sparsity.

    Safe with `gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})`:
    all autograd-tracked ops run identically during forward and backward recomputation
    so PyTorch's saved-tensor count check always matches, while `self.recording` prevents
    recomputation from appending duplicate losses/stats.
    """

    def __init__(self, target_sparsity: float = 0.75):
        self.target_sparsity = target_sparsity
        self.layer_losses: List[torch.Tensor] = []
        self.zero_ratios: List[float] = []
        self.energy_kept_list: List[float] = []
        self.handles: List[torch.utils.hooks.RemovableHandle] = []
        self.recording: bool = False

    def attach(self, model: nn.Module) -> int:
        count = 0
        for name, module in model.named_modules():
            if name.endswith("gate_proj"):
                handle = module.register_forward_hook(self._hook_fn)
                self.handles.append(handle)
                count += 1
        return count

    def start_recording(self) -> None:
        self.layer_losses.clear()
        self.zero_ratios.clear()
        self.energy_kept_list.clear()
        self.recording = True

    def stop_recording(self) -> None:
        self.recording = False

    def _hook_fn(self, _module: nn.Module, _inp, out: torch.Tensor) -> None:
        # Run autograd-tracked ops unconditionally so checkpoint recomputation
        # (use_reentrant=False) saves the exact same number of tensors as forward.
        g = F.silu(out)
        abs_g = g.float().abs()
        flat = abs_g.reshape(-1, abs_g.shape[-1])
        k_drop = max(1, int(flat.shape[-1] * self.target_sparsity))
        vals, _ = torch.sort(flat, dim=-1)
        layer_loss = vals[:, :k_drop].mean()

        if not self.recording:
            return

        self.layer_losses.append(layer_loss)
        with torch.no_grad():
            top_k = vals[:, k_drop:]
            total_e = (flat * flat).sum(dim=-1).clamp(min=1e-12)
            kept_e = (top_k * top_k).sum(dim=-1)
            self.energy_kept_list.append((kept_e / total_e).mean().item())
            near_zero = (flat < (0.01 * vals[:, -1:])).float().mean().item()
            self.zero_ratios.append(near_zero)

    def compute_loss_and_stats(self) -> Tuple[torch.Tensor, Dict[str, float]]:
        self.recording = False
        if not self.layer_losses:
            zero = torch.tensor(0.0)
            return zero, {"sparsity_ratio": 0.0, "energy_kept": 1.0}

        dev = self.layer_losses[0].device
        loss = torch.stack([l.to(dev) for l in self.layer_losses]).mean()
        stats = {
            "sparsity_ratio": sum(self.zero_ratios) / max(1, len(self.zero_ratios)),
            "energy_kept": sum(self.energy_kept_list) / max(1, len(self.energy_kept_list)),
        }
        self.layer_losses.clear()
        self.zero_ratios.clear()
        self.energy_kept_list.clear()
        return loss, stats

    def clear(self) -> None:
        self.layer_losses.clear()
        self.zero_ratios.clear()
        self.energy_kept_list.clear()

    def remove(self) -> None:
        self.recording = False
        for h in self.handles:
            h.remove()
        self.handles.clear()


# ---------------------------------------------------------------------------
# 4. KL Divergence Distillation Loss (per-token mean, no T-scaling bug)
# ---------------------------------------------------------------------------

def kl_distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float = 1.0,
    mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Forward KL(teacher || student) in FP32 averaged PER TOKEN over vocabulary dimension.
    Flattens [B, T, V] -> [N_active, V] before F.kl_div(..., reduction="batchmean") so
    the scale does not inflate by sequence length T (e.g. ~512x).
    """
    vocab_size = student_logits.shape[-1]
    s_flat = student_logits.reshape(-1, vocab_size)
    t_flat = teacher_logits.reshape(-1, vocab_size)
    if mask is not None:
        m = mask.reshape(-1).bool()
        if m.any():
            s_flat = s_flat[m]
            t_flat = t_flat[m]
        else:
            return torch.zeros((), device=student_logits.device, dtype=torch.float32)

    s_log_probs = F.log_softmax(s_flat.float() / temperature, dim=-1)
    t_probs = F.softmax(t_flat.float() / temperature, dim=-1)
    kl = F.kl_div(s_log_probs, t_probs, reduction="batchmean") * (temperature * temperature)
    return kl


# ---------------------------------------------------------------------------
# 5. Main Training Loop
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="DarkMoon v11.2 DeepQAD + SwiGLU Sparsity Trainer for H2S/H3S"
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
    p.add_argument(
        "--bf16",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use bfloat16 mixed precision (pass --no-bf16 to disable)",
    )
    return p.parse_args(argv)


def main() -> None:
    args = parse_args()
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (args.bf16 and torch.cuda.is_available()) else torch.float32
    teacher_name = args.teacher or args.model
    fmt_label = "H2S (2-bit)" if args.bits == 2 else "H3S (3-bit)"

    print(f"[DeepQAD v11.2] Student: {args.model} | Teacher: {teacher_name}")
    print(f"[DeepQAD v11.2] Format: {fmt_label} | "
          f"Target SwiGLU Sparsity: {args.target_sparsity*100:.1f}% | Device: {device} ({dtype})")

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    student = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=dtype, device_map="auto" if torch.cuda.is_available() else None
    )
    student.config.use_cache = False
    if hasattr(student, "gradient_checkpointing_enable"):
        student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    n_wrapped = wrap_linear_layers_for_qad(student, bits=args.bits)
    print(f"[DeepQAD v11.2] Wrapped {n_wrapped} linear layers with Hadamard-256 {args.bits}-bit STE fake-quant.")

    sparsity_tracker = SwiGLUSparsityTracker(target_sparsity=args.target_sparsity)
    n_gates = sparsity_tracker.attach(student)
    print(f"[DeepQAD v11.2] Attached SwiGLU sparsity hooks to {n_gates} gate_proj layers.")

    teacher = AutoModelForCausalLM.from_pretrained(
        teacher_name, torch_dtype=dtype, device_map="auto" if torch.cuda.is_available() else None
    )
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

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
    print(f"[DeepQAD v11.2] Prepared {total_chunks} packed sequences of length {args.seq_len}.")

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

            sparsity_tracker.start_recording()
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
    print(f"[DeepQAD v11.2] Saved QAD+Sparse checkpoint to {args.output}")


if __name__ == "__main__":
    main()
