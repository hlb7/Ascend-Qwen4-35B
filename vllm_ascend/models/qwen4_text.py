# Copyright 2026 The Qwen Team and The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Eager text primitives adapted from Hugging Face Transformers commit 08641c5b43aff7e606734299c606e3a62171bc5f.
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn
from transformers.activations import ACT2FN
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS


@torch.no_grad()
def fuse_qwen4_projections(module, names):
    """Share one contiguous weight across projections loaded from the checkpoint."""
    projections = [getattr(module, name) for name in names]
    weight = torch.cat([proj.weight for proj in projections], dim=0)
    sizes = [proj.out_features for proj in projections]
    bias = None
    if projections[0].bias is not None:
        bias = torch.cat([proj.bias for proj in projections])
        for proj, view in zip(projections, bias.split(sizes)):
            proj.bias = nn.Parameter(view, requires_grad=False)
    for proj, view in zip(projections, weight.split(sizes)):
        proj.weight = nn.Parameter(view, requires_grad=False)
    module.register_buffer("fused_weight", weight, persistent=False)
    module.register_buffer("fused_bias", bias, persistent=False)
    module.fused_sizes = sizes


def run_qwen4_projections(module, inputs, names):
    if hasattr(module, "fixed_linear"):
        return module.fixed_linear(inputs, module.fused_bias).split(module.fused_sizes, dim=-1)
    if hasattr(module, "fused_weight"):
        return F.linear(inputs, module.fused_weight, module.fused_bias).split(module.fused_sizes, dim=-1)
    return tuple(getattr(module, name)(inputs) for name in names)


FIXED_RMS_REDUCTION = False


def rms_mean_square(x):
    squared = x.pow(2)
    if FIXED_RMS_REDUCTION and x.shape[-1] % 16 == 0:
        squared = squared.contiguous().unflatten(-1, (-1, 16))
        return squared.sum(-1).sum(-1, keepdim=True) / x.shape[-1]
    return squared.mean(-1, keepdim=True)


class Qwen4MoeTextRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, group_size: int | None = None, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(hidden_size))
        self.group_size = group_size
        if group_size is not None and hidden_size % group_size != 0:
            raise ValueError(f"hidden_size ({hidden_size}) must be divisible by group_size ({group_size}).")

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        if self.group_size is not None:
            x = x.reshape(*x.shape[:-1], -1, self.group_size)
        out = x * torch.rsqrt(rms_mean_square(x) + self.eps)
        return out.flatten(-2) if self.group_size is not None else out

    def forward(self, x):
        output = self._norm(x.float())
        # Llama does x.to(float16) * w whilst Qwen4MoeText is (x * w).to(float16)
        # See https://github.com/huggingface/transformers/pull/29402
        output = output * (1.0 + self.weight.float())
        return output.type_as(x)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.eps}"

class Qwen4MoeTextRMSNormGated(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6, activation: str = "silu") -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps
        self.activation = activation

    def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = rms_mean_square(hidden_states)
        # Norm before gate
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        hidden_states = self.weight * hidden_states.to(input_dtype)
        hidden_states = hidden_states * ACT2FN[self.activation](gate.to(torch.float32))

        return hidden_states.to(input_dtype)

def apply_mask_to_padding_states(hidden_states, attention_mask):
    """
    Tunes out the hidden states for padding tokens, see https://github.com/state-spaces/mamba/issues/66
    """
    # NOTE: attention mask is a 2D boolean tensor
    if attention_mask is not None:
        dtype = hidden_states.dtype
        hidden_states = (hidden_states * attention_mask[:, :, None]).to(dtype)

    return hidden_states

def causal_conv1d_update(
    hidden_states: torch.Tensor,
    conv_state: torch.Tensor,
    weight: nn.Parameter,
    bias: nn.Parameter | None = None,
    activation: str | None = None,
):
    _, hidden_size, seq_len = hidden_states.shape
    state_len = conv_state.shape[-1]

    hidden_states_new = torch.cat([conv_state, hidden_states], dim=-1).to(weight.dtype)
    conv_state.copy_(hidden_states_new[:, :, -state_len:])
    out = F.conv1d(hidden_states_new, weight.unsqueeze(1), bias, padding=0, groups=hidden_size)
    out = out[:, :, -seq_len:]
    if activation is not None:
        out = ACT2FN[activation](out)
    return out.to(hidden_states.dtype)

def causal_conv1d_fn(
    hidden_states: torch.Tensor,
    weight: nn.Parameter,
    bias: nn.Parameter | None = None,
    activation: str | None = None,
    dilation: int = 1,
    **kwargs,
):
    _, hidden_size, seq_len = hidden_states.shape
    padding = (weight.shape[-1] - 1) * dilation

    out = F.conv1d(
        hidden_states.to(weight.dtype),
        weight=weight.unsqueeze(1),
        bias=bias,
        padding=padding,
        groups=hidden_size,
        dilation=dilation,
    )[:, :, :seq_len]
    if activation is not None:
        out = ACT2FN[activation](out)
    return out.to(hidden_states.dtype)

def causal_conv1d_four_tap(history, weight):
    # The rolling cache has four values and verification appends two more.
    # The desired outputs are the last two of the causal convolution.
    source = history.to(weight.dtype).float()
    taps = weight.float()
    out = source[..., 1:3] * taps[:, 0:1]
    out = torch.addcmul(out, source[..., 2:4], taps[:, 1:2])
    out = torch.addcmul(out, source[..., 3:5], taps[:, 2:3])
    return torch.addcmul(out, source[..., 4:6], taps[:, 3:4]).to(weight.dtype)


def causal_conv1d_forward(
    conv1d: nn.Conv1d,
    hidden_states: torch.Tensor,
    cache: Cache | None,
    layer_idx: int,
    activation: str | None = None,
    state_idx: int = 0,
    **kwargs,
) -> torch.Tensor:
    """
    Causal depthwise convolution of a linear attention layer, reading and updating its conv state in `cache`.
    Layers list it in `use_kernelized_func`, so that `kernelize` can replace it, e.g. with a runtime that manages
    the conv state itself.

    Args:
        conv1d (`nn.Conv1d`):
            The depthwise convolution, whose weights and kernel size are used.
        hidden_states (`torch.Tensor` of shape `(batch_size, channels, seq_len)`):
            The input to the convolution.
        cache (`Cache`, *optional*):
            The cache holding the conv state, updated in place.
        layer_idx (`int`):
            The index of the layer in `cache`.
        activation (`str`, *optional*):
            The activation applied to the output of the convolution.
        state_idx (`int`, *optional*, defaults to 0):
            Which of the layer's conv states to use.
        kwargs:
            Passed to the convolution kernel.

    Returns:
        `torch.Tensor` of shape `(batch_size, channels, seq_len)`: The output of the convolution.
    """
    seq_len = hidden_states.shape[-1]
    conv_state = cache.get_conv_state(layer_idx, state_idx=state_idx) if cache is not None else None
    weight = conv1d.weight.squeeze(1)

    # Single-token cached decode: the fused per-step kernel updates the conv state in-place.
    if conv_state is not None and seq_len == 1 and not cache.is_recording_past(layer_idx):
        cache.increase_count(layer_idx, state_idx)
        return causal_conv1d_update(hidden_states, conv_state, weight, conv1d.bias, activation=activation)

    if cache is not None:
        hidden_states = cache.update_conv_state(
            hidden_states, layer_idx, state_idx=state_idx, conv_kernel_size=conv1d.kernel_size[0]
        )
    if (getattr(conv1d, "four_tap_ge", False) and torch.compiler.is_compiling()
            and getattr(cache, "stack_outputs", False)
            and seq_len == 2 and hidden_states.shape == (1, 8192, 6)
            and weight.shape == (8192, 4) and conv1d.bias is None
            and kwargs.get("dilation", 1) == 1):
        output = causal_conv1d_four_tap(hidden_states, weight)
        if activation is not None:
            output = ACT2FN[activation](output)
        return output.to(hidden_states.dtype)

    hidden_states = causal_conv1d_fn(hidden_states, weight, conv1d.bias, activation=activation, **kwargs)
    # Drop the previous states prepended by the cache
    if cache is not None:
        hidden_states = hidden_states[:, :, -seq_len:]
    return hidden_states

FIXED_GDN_REDUCTION = False


def gdn_sum(x, dim, keepdim=False):
    if not FIXED_GDN_REDUCTION:
        return x.sum(dim=dim, keepdim=keepdim)
    width = x.shape[dim]
    blocks = x.movedim(dim, -1).contiguous().unflatten(-1, (width // 16, 16))
    total = blocks.sum(-1).sum(-1)
    return total.unsqueeze(dim) if keepdim else total


def l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6):
    """This function is intended to align with the l2norm implementation in the FLA library."""
    inv_norm = torch.rsqrt(gdn_sum(x * x, dim, keepdim=True) + eps)
    return x * inv_norm

def torch_chunk_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Computes the gated delta rule, by chunking along the sequence dimension.
    Args:
        query: Query tensor of shape [batch_size, sequence_length, num_k_heads, k_head_dim]
        key: Key tensor of shape [batch_size, sequence_length, num_k_heads, k_head_dim]
        value: Value tensor of shape [batch_size, sequence_length, num_v_heads, v_head_dim]. num_v_heads can be equal
            to num_k_heads, same for v_head_dim and k_head_dim.
        g: Decay (in log space) tensor of shape [batch_size, sequence_length, num_v_heads]: the recurrent state is
            multiplied by exp(g) at each step, so entries must be <= 0.
        beta: Beta tensor of shape [batch_size, sequence_length, num_v_heads]
        chunk_size: Size of the chunks along the sequence dimension.
        initial_state: The recurrent state, an optional tensor of shape [batch_size, num_v_heads, k_head_dim, v_head_dim]
        output_final_state: Whether to output the new recurrent state along with the output.
        use_qk_l2norm_in_kernel: If this flag is set to True, query and key vectors are L2-normalized.
    Returns:
        - The output tensor of shape [batch_size, sequence_length, num_v_heads, v_head_dim]
        - Either None or the new recurrent state tensor of shape [batch_size, num_v_heads, k_head_dim, v_head_dim]
    """
    initial_dtype = query.dtype
    batch_size, sequence_length, num_k_heads, k_head_dim = key.shape
    num_v_heads, v_head_dim = value.shape[-2:]
    recurrent_state_shape = (batch_size, num_v_heads, k_head_dim, v_head_dim)
    padded_output_shape = (batch_size, num_v_heads, -1, v_head_dim)  # -1 is the padded sequence length
    decay = g  # rename for clarity: argument name must stay "g" to match flash_linear_attention's API

    # Grouped value attention: each query/key head serves num_v_heads // num_k_heads consecutive value heads
    if num_k_heads != num_v_heads:
        query = query.repeat_interleave(num_v_heads // num_k_heads, dim=2)
        key = key.repeat_interleave(num_v_heads // num_k_heads, dim=2)

    # Make sure all tensors are fp32 and reshape them to [batch_size, num_*_heads, seqlen, ...]
    query, key, value, beta, decay = [
        x.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
        for x in (query, key, value, beta, decay)
    ]
    # If enabled, normalize query and key vectors (in fp32 to match the FLA library)
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)
    # And always normalize queries by the head dimension
    scaling = query.shape[-1] ** -0.5
    query = query * scaling

    # Pad sequence length to be a multiple of chunk_size. Padding is described as (left_pad, right_pad) for each dim.
    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    query, key, value = (F.pad(x, (0, 0, 0, pad_size)) for x in (query, key, value))
    beta, decay = (F.pad(x, (0, pad_size)) for x in (beta, decay))

    total_sequence_length = sequence_length + pad_size
    num_chunks = total_sequence_length // chunk_size

    # Apply beta to K and V, which is the "learning rate" of the recurrent state for a given token, ie. how much the new
    # state influence the old state. Beta is often normalized to (0, 1) where 0 = no update; 1 = overwrite old state.
    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)

    # Reshape all tensors to chunk the sequence dimension (adds a new dimension of size chunk_size)
    query, key, k_beta, v_beta = [
        x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1]) for x in (query, key, k_beta, v_beta)
    ]
    decay = decay.reshape(decay.shape[0], decay.shape[1], -1, chunk_size)

    # Create a chunk-sized strictly upper triangular mask, ie. the mask of what a causal chunk may not attend to
    strictly_upper_mask = torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device).triu(1)

    # Cumulative decay within each chunk (dim 3 is the position inside the chunk). Since decay is in log space,
    # cum_decay[..., t] is the log of a product of decays between the start of the chunk and position t
    cum_decay = decay.cumsum(dim=3)

    # First phase: compute intra-chunk quantities.
    # The pairwise decays: pairwise_decay[..., i, j] = exp(cum_decay_i - cum_decay_j) is the decay accumulated between
    # positions j and i of a chunk. Positive values are masked to -inf before exp to avoid overflow
    pairwise_decay = cum_decay.unsqueeze(4) - cum_decay.unsqueeze(3)
    pairwise_decay = pairwise_decay.masked_fill(strictly_upper_mask, float("-inf"))
    pairwise_decay = pairwise_decay.exp()  # with the exp, we exit log space, so we can apply this decay to the states

    # Compute auxiliary tensors: the Upper Triangular (ut) transform system and the intra-chunk attn (QK dot product)
    ut_system = (k_beta @ key.transpose(-1, -2)) * pairwise_decay
    intra_chunk_attn = (query @ key.transpose(-1, -2)) * pairwise_decay
    decayed_k_beta = k_beta * cum_decay.exp().unsqueeze(-1)

    # Gated delta attention uses a UT transform to condense several delta rule updates into a few matmuls. After the UT
    # system is solved, we can then compute the new_values (called "u" in the DeltaNet paper) and the decayed keys
    # reading the old state (k_cumdecay). In the update, the part of new_values that the old state already predicts is
    # subtracted out, so that only the correction is written to the recurrent state: this is the delta rule.

    # Not all export targets support the fast triangular solver, so we build the inverse by forward substitution then
    if query.device.type == "cpu":
        new_values = torch.linalg.solve_triangular(ut_system, v_beta, upper=False, unitriangular=True)
        k_cumdecay = torch.linalg.solve_triangular(ut_system, decayed_k_beta, upper=False, unitriangular=True)
    else:
        ut_system = -ut_system.tril(-1)  # ut_system is masked to only keep the strictly lower triangle
        for i in range(1, chunk_size):
            row = ut_system[..., i, :i].clone()
            sub = ut_system[..., :i, :i].clone()
            ut_system[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
        ut_system = ut_system + torch.eye(chunk_size, dtype=ut_system.dtype, device=ut_system.device)
        new_values, k_cumdecay = ut_system @ v_beta, ut_system @ decayed_k_beta

    if initial_state is None:
        last_recurrent_state = torch.zeros(recurrent_state_shape, dtype=new_values.dtype, device=new_values.device)
    else:
        last_recurrent_state = initial_state.to(new_values)
    core_attn_out = torch.zeros_like(new_values)

    # Apply decay once rather than in each chunk
    query = query * cum_decay.exp().unsqueeze(-1)
    key = key * (cum_decay[..., -1:] - cum_decay).exp().unsqueeze(-1)
    chunk_decay = cum_decay[..., -1].exp()[..., None, None]

    # Second phase: the sequential scan over chunks
    for i in range(num_chunks):
        # Compute attention output for the current chunk: add the read of the previous recurrent state
        # (inter_chunk_attn) with the within-chunk attention (intra_chunk_attn)
        v_new = new_values[:, :, i] - k_cumdecay[:, :, i] @ last_recurrent_state
        inter_chunk_attn = query[:, :, i] @ last_recurrent_state
        core_attn_out[:, :, i] = inter_chunk_attn + intra_chunk_attn[:, :, i] @ v_new
        # Update the recurrent state: new recurrent state (S_t+1) = decayed old state (S_t * (I-βkk^T)) + update (βvk^T)
        last_recurrent_state = last_recurrent_state * chunk_decay[:, :, i] + key[:, :, i].transpose(-1, -2) @ v_new

    # Discard the final state if not requested
    last_recurrent_state = None if not output_final_state else last_recurrent_state
    # Reshape the output to the orignal shape: flatten the chunk dimension, then drop padding
    core_attn_out = core_attn_out.reshape(padded_output_shape)
    core_attn_out = core_attn_out[:, :, :sequence_length]
    # Convert back to the original shape [batch_size, sequence_length, num_v_heads, v_head_dim] and dtype
    core_attn_out = core_attn_out.transpose(1, 2).to(initial_dtype, memory_format=torch.contiguous_format)
    return core_attn_out, last_recurrent_state

def torch_recurrent_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    record_intermediate: bool = False,
    stack_outputs: bool = False,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Computes linear attention using the gated delta rule, by iterating over each token in the sequence dimension.
    Same args and return value as torch_chunk_gated_delta_rule, except for `chunk_size` because the sequence dim is not
    chunked."""
    initial_dtype = query.dtype
    batch_size, sequence_length, num_k_heads, k_head_dim = key.shape
    num_v_heads, v_head_dim = value.shape[-2:]
    decay = g  # rename for clarity: argument name must stay "g" to match flash_linear_attention's API

    # Grouped value attention: each query/key head serves num_v_heads // num_k_heads consecutive value heads
    if num_k_heads != num_v_heads:
        query = query.repeat_interleave(num_v_heads // num_k_heads, dim=2)
        key = key.repeat_interleave(num_v_heads // num_k_heads, dim=2)

    # Make sure all tensors are fp32 and reshape them to [batch_size, num_*_heads, seqlen, ...]
    query, key, value, beta, decay = [
        x.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
        for x in (query, key, value, beta, decay)
    ]
    # If enabled, normalize query and key vectors (done once in fp32 for better accuracy)
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)

    # And always normalize queries by the head dimension
    query = query / (query.shape[-1] ** 0.5)

    # Create the storage for the last recurrent state, which will be updated in place. If a previous state is provided,
    # it is the starting point, otherwise start with a zeroed buffer.
    if initial_state is None:
        recurrent_state_shape = (batch_size, num_v_heads, k_head_dim, v_head_dim)
        last_recurrent_state = torch.zeros(recurrent_state_shape, dtype=value.dtype, device=value.device)
    else:
        last_recurrent_state = initial_state.to(value)
    core_attn_out = None if stack_outputs else torch.zeros_like(value)
    outputs = []
    checkpoints = []

    # Loop over each token and update the recurrent state
    for i in range(sequence_length):
        q_t, k_t, v_t = query[:, :, i], key[:, :, i], value[:, :, i]
        # Decay the recurrent state
        decay_t = decay[:, :, i].exp()[..., None, None]
        last_recurrent_state = last_recurrent_state * decay_t
        # Update the recurrent state with the current token
        beta_t = beta[:, :, i].unsqueeze(-1)
        kv_mem = gdn_sum(last_recurrent_state * k_t.unsqueeze(-1), -2)
        delta = (v_t - kv_mem) * beta_t
        last_recurrent_state = last_recurrent_state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        if record_intermediate:
            checkpoints.append(last_recurrent_state)
        # And use it to compute the attention output for the current token
        output = gdn_sum(last_recurrent_state * q_t.unsqueeze(-1), -2)
        if stack_outputs:
            outputs.append(output)
        else:
            core_attn_out[:, :, i] = output

    # Discard the final state if not requested
    last_recurrent_state = None if not output_final_state else last_recurrent_state
    # Convert back to the original shape [batch_size, sequence_length, num_v_heads, v_head_dim] and dtype
    if stack_outputs:
        core_attn_out = torch.stack(outputs, dim=1)
    else:
        core_attn_out = core_attn_out.transpose(1, 2).contiguous()
    return core_attn_out.to(initial_dtype), checkpoints if record_intermediate else last_recurrent_state

def qwen4_decode_recurrence(query, key, value, g, beta, state):
    return torch_recurrent_gated_delta_rule(
        query, key, value, g, beta, state,
        output_final_state=True, use_qk_l2norm_in_kernel=True,
    )


class Qwen4MoeTextGatedDeltaNet(nn.Module):
    input_projections = ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a")

    def __init__(self, config: Qwen4MoeTextConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_v_heads = config.linear_num_value_heads
        self.num_k_heads = config.linear_num_key_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = self.head_k_dim * self.num_k_heads
        self.value_dim = self.head_v_dim * self.num_v_heads

        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.layer_idx = layer_idx
        self.activation = config.hidden_act
        self.layer_norm_epsilon = config.rms_norm_eps
        self.decode_recurrence = None

        # QKV
        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            bias=False,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            padding=self.conv_kernel_size - 1,
        )

        # time step projection (discretization)
        # instantiate once and copy inv_dt in init_weights of PretrainedModel
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads))

        # Lower bound kept away from 0 so log(A) never becomes -inf
        A = torch.empty(self.num_v_heads).uniform_(0.01, 16)
        self.A_log = nn.Parameter(torch.log(A))
        self.norm = Qwen4MoeTextRMSNormGated(
            self.head_v_dim, eps=self.layer_norm_epsilon, activation=config.output_gate_type or config.hidden_act
        )
        self.out_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)

        self.layer_type = config.layer_types[layer_idx]

        self.in_proj_qkv = nn.Linear(self.hidden_size, self.key_dim * 2 + self.value_dim, bias=False)
        self.in_proj_z = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_a = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cache: Cache | None = None,
        attention_mask: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ):
        hidden_states = apply_mask_to_padding_states(hidden_states, attention_mask)

        # Set up dimensions for reshapes later
        batch_size, seq_len, _ = hidden_states.shape
        # Retrieve the recurrent state if there is a cache. It may be None if the layer is not initialized.
        if cache is not None:
            recurrent_state = cache.get_recurrent_state(self.layer_idx, state_idx=0)
        else:
            recurrent_state = None

        mixed_qkv, z, b, a = run_qwen4_projections(self, hidden_states, self.input_projections)
        mixed_qkv = mixed_qkv.transpose(1, 2)
        z = z.reshape(batch_size, seq_len, -1, self.head_v_dim)

        mixed_qkv = causal_conv1d_forward(
            self.conv1d,
            mixed_qkv,
            cache,
            self.layer_idx,
            activation=self.activation,
            **kwargs,
        )

        mixed_qkv = mixed_qkv.transpose(1, 2)
        query, key, value = torch.split(
            mixed_qkv,
            [
                self.key_dim,
                self.key_dim,
                self.value_dim,
            ],
            dim=-1,
        )

        query = query.reshape(batch_size, seq_len, -1, self.head_k_dim)
        key = key.reshape(batch_size, seq_len, -1, self.head_k_dim)
        value = value.reshape(batch_size, seq_len, -1, self.head_v_dim)

        beta = b.sigmoid()
        # If the model is loaded in fp16, without the .float() here, A might be -inf
        decay_input = a.float() + self.dt_bias
        if torch.compiler.is_compiling():
            softplus = decay_input.clamp_min(0) + torch.log1p(torch.exp(-decay_input.abs()))
        else:
            softplus = F.softplus(decay_input)
        g = -self.A_log.float().exp() * softplus

        if (self.decode_recurrence is not None and query.device.type == "npu"
                and batch_size == 1 and seq_len == 1 and recurrent_state is not None):
            core_attn_out, last_recurrent_state = self.decode_recurrence(
                query, key, value, g, beta, recurrent_state,
            )
        elif hidden_states.device.type == "npu" or (recurrent_state is not None and seq_len == 1):
            core_attn_out, last_recurrent_state = torch_recurrent_gated_delta_rule(
                query,
                key,
                value,
                g=g,
                beta=beta,
                initial_state=recurrent_state,
                output_final_state=cache is not None,
                use_qk_l2norm_in_kernel=True,
                record_intermediate=cache is not None and cache.is_recording_past(self.layer_idx),
                stack_outputs=getattr(cache, "stack_outputs", False),
                cu_seqlens=kwargs.pop("cu_seq_lens_q", None),
                **kwargs,
            )
        else:
            num_intermediate_recurrent_states = (
                cache.get_recurrent_states_to_keep(self.layer_idx) if cache is not None else 0
            )
            # Cannot be more than the number of tokens
            num_intermediate_recurrent_states = min(num_intermediate_recurrent_states, seq_len)
            # Since we want the last num_intermediate_recurrent_states, we need to artifically remove them from the chunks, and split the inputs
            effective_sequence_length = seq_len - num_intermediate_recurrent_states
            chunked_query, sequential_query = torch.tensor_split(query, [effective_sequence_length], dim=1)
            chunked_key, sequential_key = torch.tensor_split(key, [effective_sequence_length], dim=1)
            chunked_value, sequential_value = torch.tensor_split(value, [effective_sequence_length], dim=1)
            chunked_beta, sequential_beta = torch.tensor_split(beta, [effective_sequence_length], dim=1)
            chunked_g, sequential_g = torch.tensor_split(g, [effective_sequence_length], dim=1)

            all_outputs = []
            # First, perform the fast chunked computation
            chunked_attn_out, chunked_last_recurrent_state = torch_chunk_gated_delta_rule(
                chunked_query,
                chunked_key,
                chunked_value,
                g=chunked_g,
                beta=chunked_beta,
                initial_state=recurrent_state,
                output_final_state=cache is not None,
                use_qk_l2norm_in_kernel=True,
                cu_seqlens=kwargs.pop("cu_seq_lens_q", None),
                **kwargs,
            )
            all_outputs.append(chunked_attn_out)
            # If we need to return intermediate recurrent state, we now do it sequentially after the chunked part
            intermediate_recurrent_states = []
            # Keep the state at the chunked/recurrent boundary to allow rolling back all sequential tokens
            if effective_sequence_length > 0 and num_intermediate_recurrent_states > 0:
                intermediate_recurrent_states.append(chunked_last_recurrent_state)
            last_recurrent_state = chunked_last_recurrent_state
            for i in range(num_intermediate_recurrent_states):
                local_attn_out, last_recurrent_state = torch_recurrent_gated_delta_rule(
                    sequential_query[:, i : i + 1, ...],
                    sequential_key[:, i : i + 1, ...],
                    sequential_value[:, i : i + 1, ...],
                    g=sequential_g[:, i : i + 1, ...],
                    beta=sequential_beta[:, i : i + 1, ...],
                    initial_state=last_recurrent_state,
                    output_final_state=True,
                    use_qk_l2norm_in_kernel=True,
                    **kwargs,
                )
                # Combine them
                all_outputs.append(local_attn_out)
                intermediate_recurrent_states.append(last_recurrent_state)

            # Cat all outputs
            core_attn_out = torch.cat(all_outputs, dim=1)

            # In case we needed intermediate states, we return them, otherwise the last one is the chunked one
            last_recurrent_state = (
                intermediate_recurrent_states
                if len(intermediate_recurrent_states) > 0
                else chunked_last_recurrent_state
            )

        # Update cache
        if cache is not None:
            cache.update_recurrent_state(last_recurrent_state, self.layer_idx)

        # reshape input data into 2D tensor
        core_attn_out = core_attn_out.reshape(-1, self.head_v_dim)
        z = z.reshape(-1, self.head_v_dim)
        core_attn_out = self.norm(core_attn_out, z)
        core_attn_out = core_attn_out.reshape(batch_size, seq_len, -1)

        output = self.out_proj(core_attn_out)
        return output

class Qwen4MoeTextMLP(nn.Module):
    input_projections = ("gate_proj", "up_proj")

    def __init__(self, config, intermediate_size=None):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size if intermediate_size is None else intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        gate, up = run_qwen4_projections(self, x, self.input_projections)
        down_proj = self.down_proj(self.act_fn(gate) * up)
        return down_proj

class Qwen4MoeTextExperts(nn.Module):
    """Collection of expert weights stored as 3D tensors."""

    def __init__(self, config):
        super().__init__()
        self.num_experts = config.num_experts
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.moe_intermediate_size
        self.gate_up_proj = nn.Parameter(torch.empty(self.num_experts, 2 * self.intermediate_dim, self.hidden_dim))
        self.down_proj = nn.Parameter(torch.empty(self.num_experts, self.hidden_dim, self.intermediate_dim))
        self.act_fn = ACT2FN[config.hidden_act]
        self.grouped_matmul = None
        self.register_buffer("expert_boundaries", None, persistent=False)

    def enable_grouped(self):
        from ascend910a_extras.ops import grouped_matmul

        self.grouped_matmul = grouped_matmul
        self.expert_boundaries = torch.arange(
            1, self.num_experts + 1, dtype=torch.float32, device=self.gate_up_proj.device,
        )

    def _forward_grouped(self, hidden_states, top_k_index, top_k_weights):
        tokens, choices = top_k_index.shape
        # The Ascend integer sort uses AiCPU. These small IDs and slot
        # numbers are exactly representable and can be sorted on AiCore.
        experts, slots = top_k_index.flatten().float().sort()
        grouped_inputs = hidden_states.index_select(0, slots // choices)
        if torch.compiler.is_compiling():
            group_ends = (experts[None, :] < self.expert_boundaries[:, None]).to(torch.int32).sum(1).long()
            gate_up = torch.ops.qwen4.grouped_matmul(grouped_inputs, self.gate_up_proj, group_ends)
            gate, up = gate_up.chunk(2, dim=-1)
            grouped_outputs = torch.ops.qwen4.grouped_matmul(
                self.act_fn(gate) * up, self.down_proj, group_ends,
            )
        else:
            group_ends = torch.searchsorted(
                experts, self.expert_boundaries, out_int32=True,
            ).long()
            gate_up = self.grouped_matmul(
                grouped_inputs, self.gate_up_proj.transpose(1, 2), group_ends,
            )
            gate, up = gate_up.chunk(2, dim=-1)
            grouped_outputs = self.grouped_matmul(
                self.act_fn(gate) * up, self.down_proj.transpose(1, 2), group_ends,
            )
        ordered = grouped_outputs.index_select(0, slots.float().argsort())
        contributions = ordered.reshape(tokens, choices, self.hidden_dim).float()
        return (contributions * top_k_weights.float().unsqueeze(-1)).sum(1).to(hidden_states.dtype)

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        if (self.grouped_matmul is not None and hidden_states.device.type == "npu"
                and hidden_states.dtype == torch.float16):
            return self._forward_grouped(hidden_states, top_k_index, top_k_weights)
        tokens, choices = top_k_index.shape
        assignments = top_k_index.reshape(-1).cpu()
        contributions = torch.zeros(
            (tokens * choices, self.hidden_dim), dtype=torch.float32, device=hidden_states.device,
        )
        for expert in assignments.unique().tolist():
            slots = (assignments == expert).nonzero().flatten().to(hidden_states.device)
            token_indices = slots // choices
            inputs = hidden_states.index_select(0, token_indices)
            gate, up = F.linear(inputs, self.gate_up_proj[expert]).chunk(2, dim=-1)
            output = F.linear(self.act_fn(gate) * up, self.down_proj[expert])
            weights = top_k_weights.flatten().index_select(0, slots)
            # Each selected expert has its own slot. Fixed top-k reduction
            # removes the atomic accumulation order from routed outputs.
            contributions.index_copy_(0, slots, output.float() * weights.float().unsqueeze(1))
        return contributions.reshape(tokens, choices, self.hidden_dim).sum(1).to(hidden_states.dtype)


class Qwen4MoeTextTopKRouter(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.num_experts = config.num_experts
        self.norm_topk_prob = config.norm_topk_prob
        self.hidden_dim = config.hidden_size
        self.weight = nn.Parameter(torch.zeros(self.num_experts, self.hidden_dim))

    def forward(self, hidden_states):
        hidden_states = hidden_states.reshape(-1, self.hidden_dim)
        if hasattr(self, "fixed_linear"):
            router_logits = self.fixed_linear(hidden_states, None)
        else:
            router_logits = F.linear(hidden_states, self.weight)
        router_probs = torch.nn.functional.softmax(router_logits, dtype=torch.float, dim=-1)
        router_top_value, router_indices = torch.topk(router_probs, self.top_k, dim=-1)  # (seq_len, top_k)
        if self.norm_topk_prob:
            router_top_value /= router_top_value.sum(dim=-1, keepdim=True)
        router_top_value = router_top_value.to(router_logits.dtype)
        router_scores = router_top_value
        return router_logits, router_scores, router_indices

class Qwen4MoeTextSparseMoeBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate = Qwen4MoeTextTopKRouter(config)
        self.experts = Qwen4MoeTextExperts(config)
        self.shared_expert = Qwen4MoeTextMLP(config, intermediate_size=config.shared_expert_intermediate_size)
        self.shared_expert_gate = torch.nn.Linear(config.hidden_size, 1, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch_size, sequence_length, hidden_dim = hidden_states.shape
        hidden_states_reshaped = hidden_states.view(-1, hidden_dim)
        shared_expert_output = self.shared_expert(hidden_states_reshaped)
        _, routing_weights, selected_experts = self.gate(hidden_states_reshaped)
        expert_output = self.experts(hidden_states_reshaped, selected_experts, routing_weights)

        shared_expert_output = F.sigmoid(self.shared_expert_gate(hidden_states_reshaped)) * shared_expert_output

        expert_output = expert_output + shared_expert_output
        expert_output = expert_output.reshape(batch_size, sequence_length, hidden_dim)
        return expert_output

_MASK64 = (1 << 64) - 1

_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15

_SPLITMIX_M1 = 0xBF58476D1CE4E5B9

_SPLITMIX_M2 = 0x94D049BB133111EB

_PRIME_1 = 10007

def _splitmix64(value: int) -> int:
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
    value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64

def _build_layer_multipliers(unigram_vocab_size, ngram_size, ple_layer_index, seed: int) -> torch.Tensor:
    max_long = (1 << 63) - 1
    multiplier_max = max_long // max(unigram_vocab_size, 1)
    half_bound = max(1, multiplier_max // 2)
    base_seed = seed + _PRIME_1 * ple_layer_index
    multipliers = []
    for index in range(ngram_size):
        value = (base_seed + _SPLITMIX_GAMMA * (index + 1)) & _MASK64
        multipliers.append(2 * (_splitmix64(value) % half_bound) + 1)
    return torch.tensor(multipliers, dtype=torch.long)

def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    for divisor in range(3, math.isqrt(value) + 1, 2):
        if value % divisor == 0:
            return False
    return True

def _find_nth_prime_after(start: int, count: int) -> int:
    prime = start
    for _ in range(count):
        prime += 1
        while not _is_prime(prime):
            prime += 1
    return prime

class Qwen4MoeTextNGramEmbedding(nn.Module):
    def __init__(self, config: Qwen4MoeTextConfig, embedding_dim: int, layer_idx: int, ple_layer_index: int = 0):
        super().__init__()
        self.layer_idx = layer_idx
        self.ngram_size = config.ngram_size
        self.context_len = self.ngram_size - 1
        self.heads_per_ngram = config.heads_per_ngram
        self.ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
        self.ple_layer_index = ple_layer_index
        self.unigram_vocab_size = config.vocab_size
        self.ngram_vocab_size_base = config.ngram_vocab_size_base
        head_dim_per_ngram = embedding_dim // self.ngram_heads
        self.seed = config.seed
        self.eos_token_id = config.eos_token_id[0] if isinstance(config.eos_token_id, list) else config.eos_token_id

        self.head_vocab_sizes = []
        self.head_offsets = []
        self.total_vocab_size = 0
        for head_idx in range(self.ngram_heads):
            global_head_idx = self.ple_layer_index * self.ngram_heads + head_idx
            size = _find_nth_prime_after(self.ngram_vocab_size_base - 1, global_head_idx + 1)
            self.head_vocab_sizes.append(size)
            self.head_offsets.append(self.total_vocab_size)
            self.total_vocab_size += size

        self.layer_multipliers = nn.Buffer(
            _build_layer_multipliers(self.unigram_vocab_size, self.ngram_size, self.ple_layer_index, self.seed)
        )
        self.ngram_heads_vocab_sizes = nn.Buffer(torch.tensor(self.head_vocab_sizes, dtype=torch.long))
        self.ngram_heads_offsets = nn.Buffer(torch.tensor(self.head_offsets, dtype=torch.long))
        ngram_vocab_divisor = config.make_ngram_vocab_size_divisible_by
        padded_vocab_size = math.ceil(self.total_vocab_size / ngram_vocab_divisor) * ngram_vocab_divisor
        self.ngram_embedding = CPUNGramTable(padded_vocab_size, head_dim_per_ngram, config.split_ngram_parts)

    def _shift_right_ignore_eos(
        self, token_ids: torch.Tensor, shift: int, **kwargs: Unpack[TransformersKwargs]
    ) -> torch.Tensor:
        if shift == 0:
            return token_ids
        batch_size, seq_len = token_ids.shape
        positions = torch.arange(seq_len, device=token_ids.device, dtype=torch.long)
        eos_positions = torch.where(token_ids == self.eos_token_id, positions, -1)
        previous_eos_inclusive = torch.cummax(eos_positions, dim=1).values
        previous_eos = torch.cat([eos_positions.new_full((batch_size, 1), -1), previous_eos_inclusive[:, :-1]], dim=1)
        segment_start = previous_eos + 1
        if kwargs.get("seq_idx") is not None:
            # Packed sequences also start a new segment (`token_ids` is prefixed with the n-gram context)
            seq_idx = kwargs["seq_idx"]
            is_start = F.pad(seq_idx[:, 1:] != seq_idx[:, :-1], (seq_len - seq_idx.shape[1] + 1, 0))
            packed_start = torch.cummax(torch.where(is_start, positions, 0), dim=1).values
            segment_start = torch.maximum(segment_start, packed_start)
        position_in_segment = positions.unsqueeze(0) - segment_start
        source_positions = positions - shift
        gather_positions = source_positions.clamp_min(0).unsqueeze(0).expand(batch_size, -1)
        shifted = token_ids.gather(dim=1, index=gather_positions)
        valid = (position_in_segment >= shift) & (source_positions.unsqueeze(0) >= 0)
        return torch.where(valid, shifted, token_ids.new_full((), self.eos_token_id))

    def forward(
        self, input_ids: torch.Tensor, cache: Cache | None, **kwargs: Unpack[TransformersKwargs]
    ) -> torch.Tensor:
        input_ids = input_ids.long()
        multipliers = self.layer_multipliers.cpu()
        vocab_sizes = self.ngram_heads_vocab_sizes.cpu()
        offsets = self.ngram_heads_offsets.cpu()
        # This is a trick to store the previous N=self.context_len `input_ids` - indeed the manipulations are identical to storing
        # a past conv_state, so we can use an additional conv_states inside the Cache for it
        cached_ctx = cache.get_conv_state(self.layer_idx, state_idx=2) if cache is not None else None

        if cached_ctx is not None:
            previous_context = cached_ctx.clone()
        else:
            previous_context = input_ids.new_full((input_ids.shape[0], self.context_len), self.eos_token_id)

        # Store the current input_ids for the next forward
        if cache is not None:
            input_ids_to_cache = input_ids
            # In the case where `input_ids` would be smaller than `self.context_len`, the `update_conv_state` will pad with zeros, whereas
            # here we want to pad with eos, so we do it explicitly
            if cached_ctx is None and input_ids.shape[1] < self.context_len:
                input_ids_to_cache = torch.nn.functional.pad(
                    input_ids_to_cache, (self.context_len - input_ids.shape[1], 0), value=self.eos_token_id
                )
            _ = cache.update_conv_state(
                input_ids_to_cache, self.layer_idx, state_idx=2, conv_kernel_size=self.context_len
            )

        # Get full token history
        token_history = torch.cat([previous_context, input_ids], dim=-1)
        shifted_tokens = [
            self._shift_right_ignore_eos(token_history, shift, **kwargs) for shift in range(self.ngram_size)
        ]

        blocks = []
        for ngram in range(2, self.ngram_size + 1):
            start_idx = (ngram - 2) * self.heads_per_ngram
            end_idx = start_idx + self.heads_per_ngram
            mixed_ids = shifted_tokens[0] * multipliers[0]
            for position in range(1, ngram):
                mixed_ids = torch.bitwise_xor(
                    mixed_ids,
                    shifted_tokens[position] * multipliers[position],
                )
            head_vocab_sizes = vocab_sizes[start_idx:end_idx]
            head_offsets = offsets[start_idx:end_idx]
            ngram_ids = torch.remainder(mixed_ids.unsqueeze(-1), head_vocab_sizes.view(1, 1, -1))
            blocks.append(ngram_ids + head_offsets.view(1, 1, -1))

        ngram_ids = torch.cat(blocks, dim=-1)[:, -input_ids.shape[1] :]
        return self.ngram_embedding(ngram_ids).flatten(-2)


class Qwen4MoeTextPLELayer(nn.Module):
    """Inject hashed n-gram features into every hyper-connection stream.

    PLE projects each token's concatenated n-gram embedding to a shared value and one key per residual stream. The
    normalized stream activations gate those values, then a dilated depthwise convolution adds local lexical context.
    The returned tensor has shape `(batch_size, sequence_length, hc_count * hidden_size)`.
    """

    def __init__(self, config: Qwen4MoeTextConfig, layer_idx: int, ple_layer_index: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.hc_count = config.hc_count
        ple_embed_dim = config.ple_embed_dim
        hc_hidden_size = self.hidden_size * self.hc_count
        self.ple_embedding = Qwen4MoeTextNGramEmbedding(config, ple_embed_dim, layer_idx, ple_layer_index)
        conv_kernel_size = config.ple_conv_kernel_size
        conv_dilation = config.ngram_size
        self.short_conv_state_len = (conv_kernel_size - 1) * conv_dilation
        self.key_proj = nn.Linear(ple_embed_dim, hc_hidden_size, bias=False)
        self.value_proj = nn.Linear(ple_embed_dim, self.hidden_size, bias=False)
        self.norm_key = Qwen4MoeTextRMSNorm(hc_hidden_size, group_size=self.hidden_size, eps=config.rms_norm_eps)
        self.norm_query = Qwen4MoeTextRMSNorm(hc_hidden_size, group_size=self.hidden_size, eps=config.rms_norm_eps)
        self.norm_conv = Qwen4MoeTextRMSNorm(hc_hidden_size, group_size=self.hidden_size, eps=config.rms_norm_eps)
        self.conv1d = nn.Conv1d(
            hc_hidden_size,
            hc_hidden_size,
            kernel_size=conv_kernel_size,
            groups=hc_hidden_size,
            dilation=conv_dilation,
            bias=False,
        )

    def _short_conv(
        self, hidden_states: torch.Tensor, cache: Cache | None, **kwargs: Unpack[TransformersKwargs]
    ) -> torch.Tensor:
        # TODO: Add integration into the decode path (`update_conv1d`) so we can remove this private wrapper
        seq_len = hidden_states.shape[1]
        hidden_states = hidden_states.transpose(1, 2)
        weight = self.conv1d.weight.squeeze(1)
        dilation = self.conv1d.dilation[0]

        if cache is not None:
            hidden_states = cache.update_conv_state(
                hidden_states, self.layer_idx, state_idx=1, conv_kernel_size=self.short_conv_state_len
            )

        hidden_states = causal_conv1d_fn(
            hidden_states, weight, self.conv1d.bias, activation="silu", dilation=dilation, **kwargs
        )
        # Drop the previous states prepended by the cache
        if cache is not None:
            hidden_states = hidden_states[:, :, -seq_len:]

        return hidden_states.transpose(1, 2)

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        cache: Cache | None,
        conv_mask: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        embeddings = self.ple_embedding(input_ids.cpu(), cache, **kwargs).to(hidden_states)
        key_normed = self.norm_key(self.key_proj(embeddings)).unflatten(-1, (self.hc_count, self.hidden_size))
        value = self.value_proj(embeddings)
        query_normed = self.norm_query(hidden_states).unflatten(-1, (self.hc_count, self.hidden_size))
        gate = (key_normed * query_normed).sum(dim=-1, keepdim=True) / math.sqrt(self.hidden_size)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated_value = torch.sigmoid(gate) * value.unsqueeze(-2)
        gated_value_normed = self.norm_conv(gated_value.flatten(-2))
        gated_value = gated_value.flatten(-2)
        if conv_mask is not None:
            gated_value = apply_mask_to_padding_states(gated_value, conv_mask)
            gated_value_normed = apply_mask_to_padding_states(gated_value_normed, conv_mask)
        output = gated_value + self._short_conv(gated_value_normed, cache, **kwargs)
        return output

class Qwen4MoeTextRotaryEmbedding(nn.Module):
    def __init__(self, config: Qwen4MoeTextConfig):
        super().__init__()
        self.max_seq_len_cached = config.max_position_embeddings
        self.original_max_seq_len = config.max_position_embeddings

        self.config = config

        self.rope_type = self.config.rope_parameters["rope_type"]
        rope_init_fn: Callable = self.compute_default_rope_parameters
        if self.rope_type != "default":
            rope_init_fn = ROPE_INIT_FUNCTIONS[self.rope_type]
        inv_freq, self.attention_scaling = rope_init_fn(self.config)

        self.inv_freq = nn.Buffer(inv_freq, persistent=False)
        self.original_inv_freq = nn.Buffer(inv_freq.clone(), persistent=False)
        self.mrope_section = config.rope_parameters.get("mrope_section", [11, 11, 10])

    @staticmethod
    def compute_default_rope_parameters(config: Qwen4MoeTextConfig, **kwargs) -> tuple[torch.Tensor, float]:
        """
        Computes the inverse frequencies according to the original RoPE implementation
        Args:
            config ([`~transformers.PreTrainedConfig`]):
                The model configuration.
        Returns:
            Tuple of (`torch.Tensor`, `float`), containing the inverse frequencies for the RoPE embeddings and the
            post-processing scaling factor applied to the computed cos/sin (unused in this type of RoPE).
        """
        base = config.rope_parameters["rope_theta"]
        partial_rotary_factor = config.rope_parameters.get("partial_rotary_factor", 1.0)
        head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        dim = int(head_dim * partial_rotary_factor)

        attention_factor = 1.0  # Unused in this type of RoPE
        # Compute the inverse frequencies
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
        return inv_freq, attention_factor

    def forward(self, x, position_ids):
        # In contrast to other models, Qwen4MoeText has different position ids for the grids
        # So position_ids is broadcast to (3, bs, positions) and freqs has shape (3, bs, positions, dim // 2)
        position_ids = position_ids.expand(3, -1, -1)
        freqs = position_ids[..., None].float() * self.inv_freq.to(device=x.device, dtype=torch.float)
        cos = freqs.cos() * self.attention_scaling
        sin = freqs.sin() * self.attention_scaling

        sin = self.recomposition_frequencies(sin)
        cos = self.recomposition_frequencies(cos)
        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)

    def recomposition_frequencies(self, freq):
        """
        Recompose the frequencies into the final spatial layout used per each grid.
        """
        freqs_thw = freq[0]  # just overwrite the first dimension T
        for dim, offset in enumerate((1, 2), start=1):  # H, W
            length = self.mrope_section[dim] * 3
            idx = slice(offset, length, 3)
            freqs_thw[..., idx] = freq[dim, ..., idx]
        return torch.cat((freqs_thw, freqs_thw), dim=-1)

def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)

def apply_rotary_pos_emb(q, k=None, cos=None, sin=None, unsqueeze_dim=1):
    """Applies Rotary Position Embedding to the query and key tensors, or only the queries if the keys are not provided.

    Args:
        q (`torch.Tensor`): The query tensor.
        k (`torch.Tensor`): The key tensor if provided.
        cos (`torch.Tensor`): The cosine part of the rotary embedding.
        sin (`torch.Tensor`): The sine part of the rotary embedding.
        unsqueeze_dim (`int`, *optional*, defaults to 1):
            The 'unsqueeze_dim' argument specifies the dimension along which to unsqueeze cos[position_ids] and
            sin[position_ids] so that they can be properly broadcasted to the dimensions of q and k. For example, note
            that cos[position_ids] and sin[position_ids] have the shape [batch_size, seq_len, head_dim]. Then, if q and
            k have the shape [batch_size, heads, seq_len, head_dim], then setting unsqueeze_dim=1 makes
            cos[position_ids] and sin[position_ids] broadcastable to the shapes of q and k. Similarly, if q and k have
            the shape [batch_size, seq_len, heads, head_dim], then set unsqueeze_dim=2.
    Returns:
        `tuple(torch.Tensor)` comprising of the query and key tensors rotated using the Rotary Position Embedding.
    """
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    rotary_dim = cos.shape[-1]

    # Keep half or full tensor for later concatenation
    q_rope, q_nope = q[..., :rotary_dim], q[..., rotary_dim:]
    # Apply rotary embeddings on the first half or full tensor
    q_rope = (q_rope * cos) + (rotate_half(q_rope) * sin)
    # Concatenate back to full shape
    q_rotated = torch.cat([q_rope, q_nope], dim=-1)

    if k is not None:
        k_rope, k_nope = k[..., :rotary_dim], k[..., rotary_dim:]
        k_rope = (k_rope * cos) + (rotate_half(k_rope) * sin)
        k_rotated = torch.cat([k_rope, k_nope], dim=-1)
        return q_rotated, k_rotated
    else:
        return q_rotated

def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    This is the equivalent of torch.repeat_interleave(x, dim=1, repeats=n_rep). The hidden states go from (batch,
    num_key_value_heads, seqlen, head_dim) to (batch, num_attention_heads, seqlen, head_dim)
    """
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)

def attention_weighted_values(scores, values, dtype, dropout, training):
    weights = nn.functional.softmax(scores, dim=-1, dtype=torch.float32).to(dtype)
    weights = nn.functional.dropout(weights, p=dropout, training=training)
    return torch.matmul(weights, values), weights


def eager_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    attention_trace=None,
    split_core=False,
    **kwargs: Unpack[TransformersKwargs],
):
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)

    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_trace is not None:
        attention_trace("scores", attn_weights, 2)
    if split_core:
        contexts = []
        for pos in range(2):
            length = key_states.shape[-2] - 1 + pos
            scores = attn_weights[:, :, pos:pos + 1, :length].contiguous()
            values = value_states[..., :length, :].contiguous()
            context, weights = attention_weighted_values(
                scores, values, query.dtype, dropout, module.training,
            )
            if attention_trace is not None:
                attention_trace("softmax", weights, 2)
            contexts.append(context)
        return torch.cat(contexts, dim=2).transpose(1, 2).contiguous(), None

    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask
    attn_output, attn_weights = attention_weighted_values(
        attn_weights, value_states, query.dtype, dropout, module.training,
    )
    if attention_trace is not None:
        attention_trace("softmax", attn_weights, 2)
    return attn_output.transpose(1, 2).contiguous(), attn_weights

class Qwen4MoeTextAttention(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    input_projections = ("q_proj", "k_proj", "v_proj")

    def __init__(self, config: Qwen4MoeTextConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = True
        self.q_proj = nn.Linear(
            config.hidden_size, config.num_attention_heads * self.head_dim * 2, bias=config.attention_bias
        )
        self.k_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.v_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.o_proj = nn.Linear(
            config.num_attention_heads * self.head_dim, config.hidden_size, bias=config.attention_bias
        )
        self.q_norm = Qwen4MoeTextRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen4MoeTextRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.token_budget = config.indexer_budget

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
        cache: Cache | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query, key, value = run_qwen4_projections(self, hidden_states, self.input_projections)
        attention_trace = kwargs.pop("attention_trace", None)
        split_core = kwargs.pop("split_core", False)
        if attention_trace is not None:
            for name, tensor in (("query_proj", query), ("key_proj", key), ("value_proj", value)):
                attention_trace(name, tensor)
        query_states, gate = query.view(*input_shape, -1, self.head_dim * 2).chunk(2, dim=-1)
        gate = gate.reshape(*input_shape, -1)

        query_states = self.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(key.view(hidden_shape)).transpose(1, 2)
        value_states = value.view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
        if attention_trace is not None:
            attention_trace("query_rope", query_states, 2)
            attention_trace("key_rope", key_states, 2)

        if cache is not None:
            key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)

        # Every causal group and the incomplete tail fit in the indexer budget.
        # The resulting visibility mask equals ordinary causal attention.
        if key_states.shape[-2] > self.token_budget:
            raise ValueError("Qwen4 short-context attention exceeded the QSA token budget")
        attn_output, attn_weights = eager_attention_forward(
            self, query_states, key_states, value_states, attention_mask,
            dropout=0.0, scaling=self.scaling, attention_trace=attention_trace,
            split_core=split_core)

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = attn_output * torch.sigmoid(gate)
        if attention_trace is not None:
            attention_trace("before_o_proj", attn_output)
        attn_output = self.o_proj(attn_output)
        if attention_trace is not None:
            attention_trace("after_o_proj", attn_output)
        return attn_output, attn_weights

class Qwen4MoeTextGatedResidual(nn.Module):
    def __init__(self, config: Qwen4MoeTextConfig, use_combine: bool = True):
        super().__init__()
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        hc_hidden_size = self.hc_count * self.hidden_size
        self.hc_norm = Qwen4MoeTextRMSNorm(hc_hidden_size, group_size=self.hidden_size, eps=config.rms_norm_eps)
        self.input_mix_weight_down = nn.Linear(hc_hidden_size, config.hc_lowrank, bias=False)
        self.input_mix_weight_up = nn.Linear(config.hc_lowrank, hc_hidden_size, bias=False)
        self.block_inject_weight = nn.Linear(hc_hidden_size, self.hc_count, bias=False) if use_combine else None

    def forward(
        self, hyper_input: torch.Tensor
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        if hyper_input.shape[-1] != self.hc_count * self.hidden_size:
            raise ValueError(
                f"Expected {self.hc_count * self.hidden_size} hyper-connection features, got {hyper_input.shape[-1]}."
            )
        hyper_input_normed = self.hc_norm(hyper_input)
        input_mix_weight = F.silu(self.input_mix_weight_down(hyper_input_normed) / self.hc_count)
        input_mix_weight = torch.sigmoid(self.input_mix_weight_up(input_mix_weight))
        input_mix_weight = input_mix_weight.unflatten(-1, (self.hc_count, self.hidden_size))
        mixed_input = (input_mix_weight * hyper_input_normed.unflatten(-1, (self.hc_count, self.hidden_size))).mean(
            dim=-2
        )
        if self.block_inject_weight is None:
            return mixed_input
        injection_weights = 2 * torch.sigmoid(self.block_inject_weight(hyper_input_normed) / self.hc_count)
        return mixed_input, hyper_input, injection_weights

class Qwen4MoeTextDecoderLayer(nn.Module):
    def __init__(self, config: Qwen4MoeTextConfig, layer_idx: int):
        super().__init__()
        self.layer_type = config.layer_types[layer_idx]
        if self.layer_type == "linear_attention":
            self.linear_attn = Qwen4MoeTextGatedDeltaNet(config, layer_idx)
        else:
            self.self_attn = Qwen4MoeTextAttention(config, layer_idx)
        self.mlp = Qwen4MoeTextSparseMoeBlock(config)
        ple_layer_index = config.ple_layer_ids.index(layer_idx + 1) if layer_idx + 1 in config.ple_layer_ids else None
        self.ple = Qwen4MoeTextPLELayer(config, layer_idx, ple_layer_index) if ple_layer_index is not None else None
        self.attn_hyper_connection = Qwen4MoeTextGatedResidual(config)
        self.mlp_hyper_connection = Qwen4MoeTextGatedResidual(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
        conv_mask: torch.Tensor | None = None,
        cache: Cache | None = None,
        ple_input_ids: torch.LongTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        if self.ple is not None:
            hidden_states = hidden_states + self.ple(
                hidden_states, ple_input_ids, cache, conv_mask=conv_mask, **kwargs
            )

        return self.forward_body(hidden_states, position_embeddings, attention_mask, conv_mask, cache, **kwargs)

    def forward_body(self, hidden_states, position_embeddings, attention_mask=None, conv_mask=None, cache=None,
                     **kwargs):
        hidden_states, hyper_input, injection_weights = self.attn_hyper_connection(hidden_states)
        if self.layer_type == "linear_attention":
            hidden_states = self.linear_attn(hidden_states, cache=cache, attention_mask=conv_mask, **kwargs)
        else:
            hidden_states, _ = self.self_attn(
                hidden_states,
                position_embeddings,
                attention_mask=attention_mask,
                cache=cache,
                **kwargs,
            )

        injection = hidden_states.unsqueeze(-2) * injection_weights.unsqueeze(-1)
        hidden_states = hyper_input + injection.flatten(-2)

        hidden_states, hyper_input, injection_weights = self.mlp_hyper_connection(hidden_states)
        hidden_states = self.mlp(hidden_states)
        attention_trace = kwargs.get("attention_trace")
        if attention_trace is not None:
            attention_trace("moe_output", hidden_states)

        injection = hidden_states.unsqueeze(-2) * injection_weights.unsqueeze(-1)
        hidden_states = hyper_input + injection.flatten(-2)
        return hidden_states


class CPUNGramTable(nn.Module):
    """Look up only the requested rows of the memory-mapped PLE shards."""

    def __init__(self, rows, columns, parts):
        super().__init__()
        self.rows_per_part = (rows + parts - 1) // parts
        self.columns = columns
        self.parts = parts
        self.shards = {}

    def add_shard(self, part, weight):
        if not 0 <= part < self.parts or part in self.shards:
            raise ValueError(f"Unexpected or duplicate Qwen4 PLE shard {part}")
        if weight.device.type != "cpu" or weight.shape != (self.rows_per_part, self.columns):
            raise ValueError(f"Unexpected Qwen4 PLE shard {part} shape or device")
        self.shards[part] = weight

    def forward(self, indices):
        flat_indices = indices.flatten()
        parts = flat_indices // self.rows_per_part
        local_rows = flat_indices % self.rows_per_part
        result = torch.empty((flat_indices.numel(), self.columns),
                             dtype=self.shards[0].dtype, device="cpu")
        for part in parts.unique().tolist():
            positions = (parts == part).nonzero().flatten()
            result[positions] = self.shards[part].index_select(0, local_rows[positions])
        return result.reshape(*indices.shape, self.columns)
