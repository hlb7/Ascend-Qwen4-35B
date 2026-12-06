"""Hybrid GE adapter using Linxy's four graph segments per PP rank."""

import torch

from . import m1_linear
from .agent_hybrid import Resident
from .m1_host_opt_phase2 import (
    apply_phase2,
    install_gated_alog_fold,
    precompute_gated_alog,
)
from .weight_transforms import (
    _cast_linear_weights_to_nz,
    _install_fused_recurrent_gated_delta_rule,
)


@torch.inference_mode()
def prepare_model(model, record):
    """Prepare loaded weights and warm the singleton decode graph."""
    model.requires_grad_(False).eval()
    m1_linear.install(model)
    apply_phase2(model)
    precompute_gated_alog(model)
    install_gated_alog_fold(model)
    converted, failed = _cast_linear_weights_to_nz(model)
    if failed or not _install_fused_recurrent_gated_delta_rule(model):
        raise RuntimeError(
            f"Qwen3.8 Hybrid GE stage setup failed: NZ weights {converted}/{failed}"
        )
    lm = model.model.language_model
    device = next(lm.parameters()).device
    return Resident(lm, model.rotary, model.config, device, record, warm_buckets=(1,))
