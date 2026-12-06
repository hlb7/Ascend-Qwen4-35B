#!/usr/bin/env python3
"""Phase-2 host-dispatch optimization #1: RMSNorm constant folding.

Every decode token, Qwen3_5RMSNorm.forward (161 instances -> 161 calls/token)
recomputes:

    output = self._norm(x.float())                 # fp32 norm chain (5 kernels)
    output = output * (1.0 + self.weight.float())  # <- 161 Cast + 161 Add /token
    return output.type_as(x)

`(1.0 + self.weight.float())` depends only on the frozen (inference-time
constant) `weight` Parameter. It is recomputed on every layer, every token,
launching an fp16->fp32 Cast kernel + an fp32 scalar Add kernel per RMSNorm.
Precomputing it once into `self._w_plus` (an fp32 buffer on the weight's
device) removes ~322 python calls + ~322 kernel launches per token.

Bitwise safety: `_w_plus = (1.0 + weight.float())` uses identical fp32 operands
as the original per-call expression, so `output * _w_plus` is bitwise-identical
to `output * (1.0 + weight.float())`. Zero numeric drift. No dtype / math /
placement / cache / state change. The forward is rewritten in full (it is 3
lines) for clarity and exactness, falling back to the original when the buffer
is unavailable (e.g. a module whose weight was never folded).

Kill switch: QWEN_DISABLE_CONST_FOLD=1 -> keep the original transform.
"""
import os
import types

import torch


def precompute_rmsnorm_buffers(model) -> int:
    """Materialize _w_plus = (1.0 + weight.float()) for every Qwen3_5RMSNorm.

    Must run AFTER the model is placed on device (device_map), so the buffer is
    created on the weight's device. Returns the number folded.
    """
    from transformers.models.qwen3_5 import modeling_qwen3_5 as q35m
    RMSNorm = q35m.Qwen3_5RMSNorm

    n = 0
    for mod in model.modules():
        if isinstance(mod, RMSNorm) and getattr(mod, "_w_plus", None) is None:
            # weight is a frozen fp16 Parameter; (1.0 + weight.float()) is fp32
            mod._w_plus = (1.0 + mod.weight.float()).detach().clone()
            n += 1
    return n


def install_rmsnorm_fold(model) -> dict:
    """Swap every Qwen3_5RMSNorm.forward to use the precomputed _w_plus.

    IMPORTANT: every RMSNorm instance carries a per-instance `forward` attribute
    (set by accelerate's remove_hook_from_module / manual-boundary machinery,
    which record `_old_forward` and rebind). A class-level method patch is
    therefore SHADOWED by the instance attribute. We must bind the folded forward
    PER INSTANCE (types.MethodType) to actually take effect. Each instance's own
    _w_plus (set by precompute_rmsnorm_buffers) is used; absent it we fall back
    to the instance's original forward."""

    from transformers.models.qwen3_5 import modeling_qwen3_5 as q35m
    RMSNorm = q35m.Qwen3_5RMSNorm

    def make_folded(self, x):
        w_plus = getattr(self, "_w_plus", None)
        if w_plus is None:
            return self._orig_rmsnorm_forward(x)
        output = self._orig_rmsnorm_norm(x.float())   # identical to original _norm
        output = output * w_plus                      # * (1.0 + weight.float()), folded
        return output.type_as(x)

    applied = 0
    for mod in model.modules():
        if not isinstance(mod, RMSNorm):
            continue
        # save once the instance's original forward / _norm (idempotent)
        if not hasattr(mod, "_orig_rmsnorm_forward"):
            mod._orig_rmsnorm_forward = mod.forward
        if not hasattr(mod, "_orig_rmsnorm_norm"):
            mod._orig_rmsnorm_norm = mod._norm
        mod.forward = types.MethodType(make_folded, mod)
        applied += 1
    return {"installed": applied}


def restore_rmsnorm_fold(model):
    """Restore the original per-instance forward on every folded RMSNorm."""
    from transformers.models.qwen3_5 import modeling_qwen3_5 as q35m
    RMSNorm = q35m.Qwen3_5RMSNorm
    n = 0
    for mod in model.modules():
        if isinstance(mod, RMSNorm) and hasattr(mod, "_orig_rmsnorm_forward"):
            mod.forward = mod._orig_rmsnorm_forward
            n += 1
    return n


def apply_phase2(model):
    if os.environ.get("QWEN_DISABLE_CONST_FOLD", "") == "1":
        print("[phase2] const-fold DISABLED (QWEN_DISABLE_CONST_FOLD=1)")
        return None
    n = precompute_rmsnorm_buffers(model)
    install_rmsnorm_fold(model)
    print(f"[phase2] RMSNorm const-fold: {n} x (1.0+weight.float()) precomputed "
          f"(per-instance forward patched)", flush=True)
    return {"rmsnorm_folded": n}


# ── GatedDeltaNet `-A_log.float().exp()` constant fold (48 layers) ──────────
# Qwen3_5GatedDeltaNet.forward (line 518) recomputes on every layer/token:
#     g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
# `-self.A_log.float().exp()` depends only on the frozen (inference-time
# constant) `A_log` Parameter. Precompute it once into `self._neg_exp_A` (fp32)
# and reuse. Bitwise identical: same fp32 operand, same op, same order.
# Removes 48 fp16->fp32 Cast + 48 Exp (and the inlined negate) per token.
# The forward below is a faithful copy of the original with ONLY line 518
# swapped to `g = self._neg_exp_A * F.softplus(...)`; fall back to the original
# if `_neg_exp_A` is unavailable (non-folded instance / prefill path).


def precompute_gated_alog(model) -> int:
    from transformers.models.qwen3_5 import modeling_qwen3_5 as q35m
    GDN = q35m.Qwen3_5GatedDeltaNet
    n = 0
    for mod in model.modules():
        if isinstance(mod, GDN) and getattr(mod, "_neg_exp_A", None) is None:
            mod._neg_exp_A = (-mod.A_log.float().exp()).detach().clone()
            n += 1
    return n


def install_gated_alog_fold(model) -> dict:
    from transformers.models.qwen3_5 import modeling_qwen3_5 as q35m
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        F as _F, apply_mask_to_padding_states,
    )

    orig_forward = q35m.Qwen3_5GatedDeltaNet.forward

    def make_folded_forward(self, hidden_states, cache_params=None, attention_mask=None, **kwargs):
        neg_exp_A = getattr(self, "_neg_exp_A", None)
        if neg_exp_A is None:
            return orig_forward(self, hidden_states, cache_params=cache_params,
                                 attention_mask=attention_mask, **kwargs)
        # ---- faithful copy of Qwen3_5GatedDeltaNet.forward (line 437-559),
        #      only `g = -self.A_log.float().exp() * ...` -> `neg_exp_A * ...`
        hidden_states = apply_mask_to_padding_states(hidden_states, attention_mask)
        batch_size, seq_len, _ = hidden_states.shape
        use_precomputed_states = cache_params is not None and cache_params.has_previous_state(self.layer_idx)
        if use_precomputed_states:
            conv_state = cache_params.layers[self.layer_idx].conv_states
            recurrent_state = cache_params.layers[self.layer_idx].recurrent_states
        if hasattr(self, 'in_proj_all'):
            mixed_qkv,z,b,a=self.in_proj_all(hidden_states).split(self.m1_widths, dim=-1)
            mixed_qkv=mixed_qkv.transpose(1,2)
            z=z.reshape(batch_size,seq_len,-1,self.head_v_dim)
        else:
            mixed_qkv = self.in_proj_qkv(hidden_states)
            mixed_qkv = mixed_qkv.transpose(1, 2)
            z = self.in_proj_z(hidden_states)
            z = z.reshape(batch_size, seq_len, -1, self.head_v_dim)
            b = self.in_proj_b(hidden_states)
            a = self.in_proj_a(hidden_states)
        if use_precomputed_states and seq_len == 1:
            mixed_qkv = self.causal_conv1d_update(
                mixed_qkv, conv_state,
                self.conv1d.weight.squeeze(1), self.conv1d.bias, self.activation,
            )
        else:
            if use_precomputed_states:
                mixed_qkv = torch.cat([conv_state, mixed_qkv], dim=-1)
            if cache_params is not None:
                new_conv_state = _F.pad(mixed_qkv, (self.conv_kernel_size - mixed_qkv.shape[-1], 0))
                cache_params.update_conv_state(new_conv_state, self.layer_idx)
            if self.causal_conv1d_fn is not None:
                mixed_qkv = self.causal_conv1d_fn(
                    x=mixed_qkv, weight=self.conv1d.weight.squeeze(1),
                    bias=self.conv1d.bias, activation=self.activation,
                    seq_idx=kwargs.get("seq_idx"),
                )
            else:
                mixed_qkv = _F.silu(self.conv1d(mixed_qkv)[:, :, : mixed_qkv.shape[-1]])
            if use_precomputed_states:
                mixed_qkv = mixed_qkv[:, :, -seq_len:]
        mixed_qkv = mixed_qkv.transpose(1, 2)
        query, key, value = torch.split(
            mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1,
        )
        query = query.reshape(batch_size, seq_len, -1, self.head_k_dim)
        key = key.reshape(batch_size, seq_len, -1, self.head_k_dim)
        value = value.reshape(batch_size, seq_len, -1, self.head_v_dim)
        beta = b.sigmoid()
        # -> folded: g = self._neg_exp_A * F.softplus(a.float() + self.dt_bias)
        g = neg_exp_A * _F.softplus(a.float() + self.dt_bias)
        if self.num_v_heads // self.num_k_heads > 1:
            query = query.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
            key = key.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
        if use_precomputed_states and seq_len == 1:
            core_attn_out, last_recurrent_state = self.recurrent_gated_delta_rule(
                query, key, value, g=g, beta=beta,
                initial_state=recurrent_state,
                output_final_state=cache_params is not None,
                use_qk_l2norm_in_kernel=True,
            )
        else:
            core_attn_out, last_recurrent_state = self.chunk_gated_delta_rule(
                query, key, value, g=g, beta=beta,
                initial_state=recurrent_state if use_precomputed_states else None,
                output_final_state=cache_params is not None,
                use_qk_l2norm_in_kernel=True,
                cu_seqlens=kwargs.get("cu_seq_lens_q"),
            )
        if cache_params is not None:
            cache_params.update_recurrent_state(last_recurrent_state, self.layer_idx)
        core_attn_out = core_attn_out.reshape(-1, self.head_v_dim)
        z = z.reshape(-1, self.head_v_dim)
        core_attn_out = self.norm(core_attn_out, z)
        core_attn_out = core_attn_out.reshape(batch_size, seq_len, -1)
        output = self.out_proj(core_attn_out)
        return output

    applied = 0
    for mod in model.modules():
        if not isinstance(mod, q35m.Qwen3_5GatedDeltaNet):
            continue
        if not hasattr(mod, "_orig_gated_forward"):
            mod._orig_gated_forward = mod.forward
        mod.forward = types.MethodType(make_folded_forward, mod)
        applied += 1
    return {"installed": applied}


def restore_gated_alog_fold(model):
    from transformers.models.qwen3_5 import modeling_qwen3_5 as q35m
    n = 0
    for mod in model.modules():
        if isinstance(mod, q35m.Qwen3_5GatedDeltaNet) and hasattr(mod, "_orig_gated_forward"):
            mod.forward = mod._orig_gated_forward
            n += 1
    return n
