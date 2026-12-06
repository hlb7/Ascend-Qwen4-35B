"""Static-shape, pure-PyTorch T=1 decode body for one PP stage."""
from __future__ import annotations

import torch
import torch.nn.functional as F
import torch_npu


def _rms(x, norm):
    y = x.float()
    y = y * torch.rsqrt(y.square().mean(dim=-1, keepdim=True) + norm.eps)
    w = norm._w_plus if hasattr(norm, "_w_plus") else 1.0 + norm.weight.float()
    return (y * w).to(x.dtype)


def _rotate_half(x):
    x1 = x[..., :x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def _rotary(x, cos, sin, rotary_dim):
    xr, xp = x[..., :rotary_dim], x[..., rotary_dim:]
    c, s = cos.unsqueeze(1), sin.unsqueeze(1)
    return torch.cat((xr * c + _rotate_half(xr) * s, xp), dim=-1)


class Multi(torch.nn.Module):
    """One fixed 16-layer PP stage.

    Cache tensors are stacked by layer and passed explicitly. The Python loop
    visits a fixed ModuleList and the layer kind is fixed by model config; there
    are no tensor-dependent branches or host reads in forward.
    """

    def __init__(self, layers, rotary_dim, final_norm=None):
        super().__init__()
        self.layers = torch.nn.ModuleList(list(layers))
        self.rotary_dim = int(rotary_dim)
        self.final_norm = final_norm
        self.snap = True
        self.kinds = tuple(layer.layer_type for layer in self.layers)
        self.linear_slots = tuple(i for i, k in enumerate(self.kinds) if k == "linear_attention")
        self.full_slots = tuple(i for i, k in enumerate(self.kinds) if k == "full_attention")
        self.linear_slot = {layer_idx: slot for slot, layer_idx in enumerate(self.linear_slots)}
        self.full_slot = {layer_idx: slot for slot, layer_idx in enumerate(self.full_slots)}

    def forward(self, hidden, cos, sin, attn_mask, write_pos,
                conv_states, rec_states, k_caches, v_caches):
        batch,T,_ = hidden.shape
        snaps_c=[]; snaps_r=[]
        for i in range(len(self.layers)):
            layer = self.layers[i]
            residual = hidden
            x = layer.input_layernorm(hidden)
            if self.kinds[i] == "linear_attention":
                mod = layer.linear_attn
                slot = self.linear_slot[i]
                outputs=[]
                proj, z, beta_all, a_all = mod.in_proj_all(x).split(mod.m1_widths, dim=-1)
                beta_all = beta_all.sigmoid()
                decay = a_all.float() + mod.dt_bias
                g_all = mod._neg_exp_A * (decay.clamp_min(0) + torch.log1p(torch.exp(-torch.abs(decay))))
                for j in range(T):
                    qkv = proj[:, j:j+1].contiguous()
                    qkv = qkv.transpose(1, 2)
                    y = mod.causal_conv1d_update(
                        qkv, conv_states[slot], mod.conv1d.weight.squeeze(1),
                        mod.conv1d.bias, mod.activation,
                    ).transpose(1, 2)
                    q, k, value = y.split((mod.key_dim, mod.key_dim, mod.value_dim), dim=-1)
                    q = q.reshape(batch, 1, mod.num_k_heads, mod.head_k_dim)
                    k = k.reshape(batch, 1, mod.num_k_heads, mod.head_k_dim)
                    value = value.reshape(batch, 1, mod.num_v_heads, mod.head_v_dim)
                    beta = beta_all[:,j:j+1].contiguous()
                    g = g_all[:,j:j+1].contiguous()
                    repeats = mod.num_v_heads // mod.num_k_heads
                    q = q.repeat_interleave(repeats, dim=2)
                    k = k.repeat_interleave(repeats, dim=2)
                    state = rec_states[slot]
                    core, new_state = mod.recurrent_gated_delta_rule(
                        q, k, value, g=g, beta=beta, initial_state=state,
                        output_final_state=True, use_qk_l2norm_in_kernel=True,
                    )
                    state.copy_(new_state)
                    outputs.append(core)
                    if self.snap and j < T-1:
                        snaps_c.append(conv_states[slot].clone())
                        snaps_r.append(state.clone())
                core = torch.cat(outputs,dim=1)
                out = mod.norm(core.reshape(-1,mod.head_v_dim), z.reshape(-1,mod.head_v_dim)).reshape(batch,T,mod.value_dim)
                hidden = residual + mod.out_proj(out)
            else:
                mod = layer.self_attn
                slot = self.full_slot[i]
                qkv = mod.qkv_proj(x).split(mod.m1_widths, dim=-1)
                qg, key, value = qkv
                qg = qg.reshape(batch, T, -1, mod.head_dim * 2)
                q, gate = qg.chunk(2, dim=-1)
                q = mod.q_norm(q).transpose(1, 2)
                key = mod.k_norm(key.reshape(batch, T, -1, mod.head_dim)).transpose(1, 2)
                value = value.reshape(batch, T, -1, mod.head_dim).transpose(1, 2)
                q, key = _rotary(q, cos, sin, self.rotary_dim), _rotary(key, cos, sin, self.rotary_dim)
                key, value = key.contiguous(), value.contiguous()
                positions = write_pos.to(torch.int32)
                torch_npu.scatter_update_(k_caches[slot], positions, key, 2)
                torch_npu.scatter_update_(v_caches[slot], positions, value, 2)
                key = k_caches[slot].repeat_interleave(mod.num_key_value_groups, dim=1)
                val = v_caches[slot].repeat_interleave(mod.num_key_value_groups, dim=1)
                scores = torch.matmul(q, key.transpose(-1, -2)) * mod.scaling
                scores = scores + attn_mask
                probs = torch.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
                out = torch.matmul(probs, val).transpose(1, 2).reshape(batch, T, -1)
                out = out * torch.sigmoid(gate.reshape(batch, T, -1))
                hidden = residual + mod.o_proj(out)
            residual = hidden
            x = layer.post_attention_layernorm(hidden)
            mlp = layer.mlp
            gate_up = mlp.gate_up_proj(x)
            gate, up = gate_up.chunk(2, dim=-1)
            hidden = residual + mlp.down_proj(mlp.act_fn(gate) * up)
        if self.final_norm is not None:
            hidden = self.final_norm(hidden)
        return hidden, tuple(snaps_c),tuple(snaps_r)
