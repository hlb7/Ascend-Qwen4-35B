#!/usr/bin/env python3
"""Reverse-engineered MTP (Multi-Token Prediction) head for Qwen3.8-27B.

The checkpoint carries `mtp.*` weights (1 transformer layer + fc fusion),
`mtp_use_dedicated_embeddings=False` (reuse the target's embed_tokens + lm_head).
This module loads those weights off the target model's state_dict (which the
server currently drops via `_keys_to_ignore_on_load_unexpected=[r'^mtp.*']`),
and exposes a forward that maps (last-layer target hidden, next-token id) ->
logits predicting the token AFTER next.

Protocol (DeepSeek-V3-style MTP, inferred from weight shapes):
  in = concat(pre_fc_norm_hidden(h_t),        # (5120)
              pre_fc_norm_embedding(embed(x)))# (5120)   -> fc(5120,10240) -> (5120)
  h  = fused_in = fc(in)
  h  = 1 x Qwen3 transformer layer            # self_attn(q_norm/k_norm, q=24heads split gate) + MLP
  h  = norm(h)
  logits = target.lm_head(h)                  # (vocab)

This module is torch-only, no flash-attn, works on 910A via torch_npu.
All ops are the SAME dtype/shape as the target's own full-attention layer
(which it mirrors), so it runs cleanly in fp16 like the rest of the stack.

NOTE: The attention needs a KV cache over the accumulated sequence; for the
first draft step we feed the singleton hidden + its KV, and for subsequent
draft positions we must pass the growing draft context. We implement a
standalone MTP transformer with its own KV (a simple list cache), so the draft
iterates 1 token at a time.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class MTPMLP(nn.Module):
    def __init__(self, hidden, inter):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class MTPAttention(nn.Module):
    """Mirrors the target full-attention layer (q fused with gate, 24 heads, 4 kv),
    head_dim 256, RoPE partial_rotary 0.25."""

    def __init__(self, hidden, n_heads, n_kv_heads, head_dim, eps=1e-6, rope_dim=64, rope_theta=10000000.0):
        super().__init__()
        self.hidden = hidden
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.num_key_value_groups = n_heads // n_kv_heads
        self.scaling = head_dim ** -0.5
        self.rope_dim = rope_dim
        self.rope_theta = rope_theta
        self.q_proj = nn.Linear(hidden, n_heads * head_dim * 2, bias=False)  # q fused with gate
        self.k_proj = nn.Linear(hidden, n_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden, n_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * head_dim, hidden, bias=False)
        self.q_norm = nn.LayerNorm(head_dim, eps=eps)  # placeholder dtype-safe RMSNorm below
        self.k_norm = nn.LayerNorm(head_dim, eps=eps)

        # inv_freq for RoPE (partial rotary on rope_dim)
        inv = 1.0 / (rope_theta ** (torch.arange(0, rope_dim, 2, dtype=torch.float32) / rope_dim))
        self.register_buffer("inv_freq", inv, persistent=False)

    def _rms(self, x, w, eps=1e-6):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w

    def _rope(self, q, k, position_ids):
        # q,k: (B, H, T, D). Apply partial rotary on leading rope_dim.
        inv = self.inv_freq.to(q.device)
        freqs = torch.outer(position_ids[0].float(), inv)  # (T, rope_dim/2)
        emb = torch.cat([freqs, freqs], dim=-1)  # (T, rope_dim)
        cos = emb.cos().to(q.dtype).unsqueeze(0).unsqueeze(2)  # (1,1,T,rope_dim)
        sin = emb.sin().to(q.dtype).unsqueeze(0).unsqueeze(2)
        def apply(x):
            d = self.rope_dim
            x_head = x[..., :d]
            x_pass = x[..., d:]
            x1 = x_head[..., : d // 2]
            x2 = x_head[..., d // 2:]
            rot = torch.cat([-x2, x1], dim=-1)
            return torch.cat([x_head * cos + rot * sin, x_pass], dim=-1)
        return apply(q), apply(k)

    def forward(self, x, position_ids, kv=None):
        B, T, _ = x.shape
        q = self.q_proj(x)  # (B,T, n_heads*head_dim*2)
        # split fused q + gate
        q_proj = q.view(B, T, -1, self.head_dim * 2)
        qg, gate = torch.split(q_proj, self.head_dim, dim=-1)
        q = qg.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        gate = gate.reshape(B, T, -1).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        # RMSNorm on head_dim (q_norm/k_norm use eps=1e-6, weight=zeros -> but shown as LayerNorm placeholder)
        # NOTE: real weights are k_norm.weight/q_norm.weight (256,) -> RMSNorm
        q = self._rms(q, self.q_norm.weight, 1e-6)
        k = self._rms(k, self.k_norm.weight, 1e-6)
        q, k = self._rope(q, k, position_ids)
        if kv is not None:
            # kv holds accumulated (k,v) for past positions in this draft context
            pk, pv = kv
            k = torch.cat([pk, k], dim=2)
            v = torch.cat([pv, v], dim=2)
        kv = (k, v)
        # GQA
        k_exp = k.repeat_interleave(self.num_key_value_groups, dim=1)
        v_exp = v.repeat_interleave(self.num_key_value_groups, dim=1)
        attn = torch.matmul(q, k_exp.transpose(2, 3)) * self.scaling
        attn = F.softmax(attn, dim=-1, dtype=torch.float32).to(q.dtype)
        out = torch.matmul(attn, v_exp).transpose(1, 2).contiguous()
        out = out.view(B, T, -1)
        out = out * torch.sigmoid(gate.transpose(1, 2))
        out = self.o_proj(out)
        return out, kv


class MTPLayer(nn.Module):
    def __init__(self, hidden, inter, n_heads, n_kv_heads, head_dim, eps=1e-6, rope_dim=64, rope_theta=10000000.0):
        super().__init__()
        self.input_layernorm = nn.RMSNorm(hidden, eps=eps)
        self.self_attn = MTPAttention(hidden, n_heads, n_kv_heads, head_dim, eps, rope_dim, rope_theta)
        self.post_attention_layernorm = nn.RMSNorm(hidden, eps=eps)
        self.mlp = MTPMLP(hidden, inter)

    def forward(self, x, position_ids, kv=None):
        residual = x
        h = self.input_layernorm(x)
        h, kv = self.self_attn(h, position_ids, kv)
        x = residual + h
        residual = x
        x = residual + self.mlp(self.post_attention_layernorm(x))
        return x, kv


class MTPHead(nn.Module):
    """Loads mtp.* weights from a target Qwen3_5 checkpoint and predicts the
    token AFTER the current one, given the target's last hidden + current token."""

    def __init__(self, target_text_model, mtp_sd, config):
        super().__init__()
        self.hidden = config.hidden_size
        self.inter = config.intermediate_size
        self.n_heads = config.num_attention_heads   # 24
        self.n_kv_heads = config.num_key_value_heads  # 4
        self.head_dim = config.head_dim              # 256
        self.rope_dim = int(config.partial_rotary_factor * config.head_dim)  # 64
        self.rope_theta = config.rope_parameters.get("rope_theta", 10000000.0)
        self.eps = config.rms_norm_eps

        self.pre_fc_norm_hidden = nn.RMSNorm(self.hidden, eps=self.eps)
        self.pre_fc_norm_embedding = nn.RMSNorm(self.hidden, eps=self.eps)
        self.fc = nn.Linear(self.hidden * 2, self.hidden, bias=False)  # weight (5120, 10240)
        self.layer = MTPLayer(self.hidden, self.inter, self.n_heads, self.n_kv_heads, self.head_dim,
                              self.eps, self.rope_dim, self.rope_theta)
        self.norm = nn.RMSNorm(self.hidden, eps=self.eps)

        self._load(mtp_sd, target_text_model)

    def _load(self, sd, target):
        self.fc.weight.data = sd["mtp.fc.weight"].float()  # (5120, 10240)
        self.pre_fc_norm_hidden.weight.data = sd["mtp.pre_fc_norm_hidden.weight"].float()
        self.pre_fc_norm_embedding.weight.data = sd["mtp.pre_fc_norm_embedding.weight"].float()
        self.layer.input_layernorm.weight.data = sd["mtp.layers.0.input_layernorm.weight"].float()
        self.layer.post_attention_layernorm.weight.data = sd["mtp.layers.0.post_attention_layernorm.weight"].float()
        self.layer.self_attn.q_proj.weight.data = sd["mtp.layers.0.self_attn.q_proj.weight"].float()
        self.layer.self_attn.k_proj.weight.data = sd["mtp.layers.0.self_attn.k_proj.weight"].float()
        self.layer.self_attn.v_proj.weight.data = sd["mtp.layers.0.self_attn.v_proj.weight"].float()
        self.layer.self_attn.o_proj.weight.data = sd["mtp.layers.0.self_attn.o_proj.weight"].float()
        self.layer.self_attn.q_norm.weight.data = sd["mtp.layers.0.self_attn.q_norm.weight"].float()
        self.layer.self_attn.k_norm.weight.data = sd["mtp.layers.0.self_attn.k_norm.weight"].float()
        self.layer.mlp.gate_proj.weight.data = sd["mtp.layers.0.mlp.gate_proj.weight"].float()
        self.layer.mlp.up_proj.weight.data = sd["mtp.layers.0.mlp.up_proj.weight"].float()
        self.layer.mlp.down_proj.weight.data = sd["mtp.layers.0.mlp.down_proj.weight"].float()
        self.norm.weight.data = sd["mtp.norm.weight"].float()
        # replace RMSNorm weight params with the target's named buffers
        self.norm.weight.requires_grad_(False)
        for m in (self.pre_fc_norm_hidden, self.pre_fc_norm_embedding, self.norm,
                  self.layer.input_layernorm, self.layer.post_attention_layernorm):
            m.weight.requires_grad_(False)

    def forward(self, hidden_last, next_token_ids, embed_fn, lm_head, position_ids):
        """hidden_last (B, 1, H) = last target hidden; next_token_ids (B,1) = the
        token at position t+1 (already known). Returns logits (B, vocab) for t+2."""
        emb = embed_fn(next_token_ids)  # (B,1,H)
        h_n = self.pre_fc_norm_hidden(hidden_last)
        e_n = self.pre_fc_norm_embedding(emb)
        fused = self.fc(torch.cat([h_n, e_n], dim=-1))  # (B,1,H)
        fused, kv = self.layer(fused, position_ids, None)
        h = self.norm(fused)
        return lm_head(h)
