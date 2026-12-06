"""Static MTP projections around eager attention over the live draft prefix."""

import torch
import torchair

from .head_long import attend, norm, rotate


class DraftInput(torch.nn.Module):
    def __init__(self, draft):
        super().__init__()
        self.head = draft.head
        self.embedding = draft.emb

    def forward(self, token, hidden, cos, sin):
        head = self.head
        embed = norm(self.embedding(token), head.pre_fc_norm_embedding)
        hidden = norm(hidden, head.pre_fc_norm_hidden)
        residual = head.fc(torch.cat((embed, hidden), -1))
        layer = head.layer
        attn = layer.self_attn
        x = norm(residual, layer.input_layernorm)
        dim = attn.head_dim
        q, gate = attn.q_proj(x).reshape(1, 1, -1, 2 * dim).chunk(2, -1)
        q = norm(q, attn.q_norm).transpose(1, 2)
        key = norm(attn.k_proj(x).reshape(1, 1, -1, dim), attn.k_norm).transpose(1, 2)
        value = attn.v_proj(x).reshape(1, 1, -1, dim).transpose(1, 2)
        return (residual, gate, rotate(q, cos, sin, attn.rope_dim),
                rotate(key, cos, sin, attn.rope_dim), value)


class DraftOutput(torch.nn.Module):
    def __init__(self, head):
        super().__init__()
        self.head = head

    def forward(self, residual, attended, gate):
        layer = self.head.layer
        inner = residual + layer.self_attn.o_proj(attended * gate.reshape(1, 1, -1).sigmoid())
        hidden = inner + layer.mlp(norm(inner, layer.post_attention_layernorm))
        return norm(hidden, self.head.norm)


class DraftGraph:
    def __init__(self, draft, hidden_size, capacity=128):
        self.capacity = capacity
        self.draft = draft
        dev = draft.dev
        attn = draft.head.layer.self_attn
        self.scaling = attn.scaling
        self.token = torch.zeros((1, 1), dtype=torch.long, device=dev)
        hidden = torch.zeros((1, 1, hidden_size), dtype=torch.float16, device=dev)
        freq = torch.arange(capacity, device=dev).float().unsqueeze(-1) * attn.inv_freq.float()
        freq = torch.cat((freq, freq), dim=-1)[None, None]
        self.cos = freq.cos().half()
        self.sin = freq.sin().half()
        compiler = torchair.CompilerConfig()
        compiler.mode = "max-autotune"
        compiler.experimental_config.frozen_parameter = True
        backend = torchair.get_npu_backend(compiler_config=compiler)
        self.input = torch.compile(DraftInput(draft).eval(), backend=backend,
                                   fullgraph=True, dynamic=False)
        self.output = torch.compile(DraftOutput(draft.head).eval(), backend=backend,
                                    fullgraph=True, dynamic=False)
        self.run(hidden, 0, 1, None)
        torch.npu.synchronize()

    def run(self, hidden, token, position, kv):
        self.token.fill_(token)
        residual, gate, query, key, value = self.input(
            self.token, hidden, self.cos[:, :, position:position + 1],
            self.sin[:, :, position:position + 1])
        if kv is not None:
            key = torch.cat((kv[0], key), dim=2)
            value = torch.cat((kv[1], value), dim=2)
        attended = attend(query, key, value, position - 1, self.scaling)
        out = self.output(residual, attended, gate)
        return int(self.draft.score(out).argmax().item()), (key, value)
