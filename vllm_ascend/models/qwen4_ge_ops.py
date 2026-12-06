"""TorchAir bridge for the locally built Ascend grouped matmul."""
import torch
import torchair
from torchair import ge

from ascend910a_extras.ops import grouped_matmul as eager_grouped_matmul


@torch.library.custom_op("qwen4::grouped_matmul", mutates_args=())
def grouped_matmul(inputs: torch.Tensor, weights: torch.Tensor,
                   group_ends: torch.Tensor) -> torch.Tensor:
    return eager_grouped_matmul(inputs, weights.transpose(1, 2), group_ends)


@grouped_matmul.register_fake
def _grouped_matmul_fake(inputs, weights, group_ends):
    return inputs.new_empty((inputs.shape[0], weights.shape[1]))


@torchair.register_fx_node_ge_converter(torch.ops.qwen4.grouped_matmul.default)
def _grouped_matmul_ge(inputs, weights, group_ends, meta_outputs=None):
    return ge.custom_op("GroupedMatMulEx", inputs={"x": inputs, "w": weights,
                                                 "group_list": group_ends}, outputs=["y"])
