"""Fixed-order FP16 linear projection on the Ascend grouped matmul kernel."""
from __future__ import annotations

import math
from types import MethodType

import torch
import torch.nn.functional as F
from torch import nn


class FixedLinear:
    def __init__(self, weight):
        from ascend910a_extras.ops import grouped_matmul

        self.grouped_matmul = grouped_matmul
        self.out_features, self.in_features = weight.shape
        self.tile = max(64, math.ceil(self.out_features / (32 * 64)) * 64)
        self.groups = math.ceil(self.out_features / self.tile)
        rows = self.groups * self.tile
        weight = weight.detach()
        if rows != self.out_features:
            weight = F.pad(weight, (0, 0, 0, rows - self.out_features))
        self.weight = weight.reshape(self.groups, self.tile, self.in_features).transpose(1, 2)
        self.group_ids = torch.arange(1, self.groups + 1, dtype=torch.int64, device=weight.device)
        self.independent_nd = None

    @torch.no_grad()
    def prepare_independent_nd(self):
        import torch_npu

        original = self.weight.transpose(1, 2)
        allocated = torch.empty(original.shape, dtype=original.dtype, device=original.device)
        nd = torch_npu.npu_format_cast(allocated, 2)
        nd.copy_(original)
        if not nd.is_contiguous() or torch_npu.get_npu_format(nd) != 2 or nd.data_ptr() == original.data_ptr():
            raise RuntimeError("FixedLinear requires separately allocated FORMAT_ND storage")
        self.independent_nd = nd

    def __call__(self, x, bias):
        flat = x.reshape(-1, self.in_features)
        tokens = flat.shape[0]
        tiled = flat.repeat(self.groups, 1)
        if torch.compiler.is_compiling():
            weight = self.independent_nd if tokens == 2 and self.independent_nd is not None else self.weight.transpose(1, 2)
            result = torch.ops.qwen4.grouped_matmul(tiled, weight, self.group_ids * tokens)
        else:
            result = self.grouped_matmul(tiled, self.weight, self.group_ids * tokens)
        result = result.view(self.groups, tokens, self.tile).transpose(0, 1)
        result = result.reshape(*x.shape[:-1], -1)[..., :self.out_features].contiguous()
        return result if bias is None else result + bias


def _forward(linear, x):
    return linear.fixed_linear(x, linear.bias)


def _supported(weight):
    return weight.dtype == torch.float16 and weight.device.type == "npu" and weight.shape[1] % 64 == 0


@torch.no_grad()
def install_fixed_linears(lm, router_type):
    modules = list(lm.modules())
    fused_parts = {
        id(getattr(module, name))
        for module in modules if hasattr(module, "fused_weight")
        for name in module.input_projections
    }
    count = 0
    for module in modules:
        if hasattr(module, "fused_weight") and _supported(module.fused_weight):
            module.fixed_linear = FixedLinear(module.fused_weight)
        elif isinstance(module, router_type) and _supported(module.weight):
            module.fixed_linear = FixedLinear(module.weight)
        elif isinstance(module, nn.Linear) and id(module) not in fused_parts and _supported(module.weight):
            module.fixed_linear = FixedLinear(module.weight)
            module.forward = MethodType(_forward, module)
        else:
            continue
        count += 1
    return count
