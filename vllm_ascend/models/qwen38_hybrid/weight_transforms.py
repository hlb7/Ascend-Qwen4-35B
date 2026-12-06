"""Linxy Qwen3.8 inference weight formats and recurrent update."""
from typing import Tuple

import torch


def _cast_linear_weights_to_nz(m: torch.nn.Module) -> Tuple[int, int]:
    ok = fail = 0
    for name, mod in m.named_modules():
        weight = getattr(mod, "weight", None)
        if not (isinstance(weight, torch.Tensor) and weight.dim() == 2):
            continue
        if not isinstance(mod, torch.nn.Linear):
            continue
        try:
            if torch.ops.npu.get_npu_format(weight) == 2:  # ACL_FORMAT_ND
                # nn.Parameter is a grad-requiring leaf; disable grad for the
                # in-place format cast (inference-only anyway).
                weight.requires_grad_(False)
                torch.ops.npu.npu_format_cast_(weight, 29)  # ACL_FORMAT_FRACTAL_NZ
                if torch.ops.npu.get_npu_format(weight) != 29:
                    raise RuntimeError("format not changed")
            ok += 1
        except Exception:
            fail += 1
    return ok, fail


def _install_fused_recurrent_gated_delta_rule(model) -> bool:
    try:
        from transformers.models.qwen3_5 import modeling_qwen3_5 as q35m

        orig_impl = q35m.torch_recurrent_gated_delta_rule

        def _l2norm(x):
            # 与 l2norm() 一致：fp16 输入上算 1/sqrt(sum(x^2)+eps)，避免额外 upcast
            return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + 1e-6)

        def fused_recurrent_gated_delta_rule(
            query, key, value, g, beta, initial_state, output_final_state,
            use_qk_l2norm_in_kernel=False, **kwargs,
        ):
            # 仅 decode 单 token 走融合路径；prefill / 多 token 回落原版
            if query.shape[1] != 1:
                return orig_impl(
                    query, key, value, g, beta, initial_state,
                    output_final_state, use_qk_l2norm_in_kernel, **kwargs,
                )
            orig_dtype = query.dtype
            if use_qk_l2norm_in_kernel:
                q = _l2norm(query[:, 0]).float() * (1.0 / (query.shape[-1] ** 0.5))
                k = _l2norm(key[:, 0]).float()
            else:
                q = query[:, 0].float() * (1.0 / (query.shape[-1] ** 0.5))
                k = key[:, 0].float()
            v = value[:, 0].float()
            # 状态衰减与 beta 门控（fp32，与原版一致）
            g_t = g[:, 0].float().exp().unsqueeze(-1).unsqueeze(-1)   # (B,H,1,1)
            beta_t = beta[:, 0].float().unsqueeze(-1)                  # (B,H,1)
            last = (initial_state.to(v) if initial_state is not None
                    else torch.zeros(q.shape[0], q.shape[1], k.shape[-1], v.shape[-1],
                                     dtype=v.dtype, device=v.device))
            last = last * g_t
            kv_mem = (last * k.unsqueeze(-1)).sum(dim=-2)              # (B,H,V)
            delta = (v - kv_mem) * beta_t
            last = last + k.unsqueeze(-1) * delta.unsqueeze(-2)
            core = (last * q.unsqueeze(-1)).sum(dim=-2)                # (B,H,V)
            core_attn_out = core.unsqueeze(1).contiguous().to(orig_dtype)
            return core_attn_out, (last if output_final_state else None)

        # 模块级 + 逐实例重绑（__init__ 已把符号绑定为实例属性）
        n_patched = 0
        for name, mod in model.named_modules():
            if hasattr(mod, "recurrent_gated_delta_rule") and callable(getattr(mod, "recurrent_gated_delta_rule")):
                mod.recurrent_gated_delta_rule = fused_recurrent_gated_delta_rule
                n_patched += 1
        print(f"[boot] fused recurrent_gated_delta_rule installed ({n_patched} GatedDeltaNet layers)")
        return True
    except Exception as e:
        print(f"[boot] fused recurrent_gated_delta_rule install failed, fallback to original: {e}")
        return False
