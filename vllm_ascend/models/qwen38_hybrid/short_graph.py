"""Fixed-capacity singleton graphs for short Qwen3.8 decode."""

import torch
import torchair

from .ge_decode_stage import StaticStageDecodeModule
from .agent_hybrid import Slot


class ShortDecodeGraph:
    """Keep the live cache on one graph slot and flush it on handover."""

    def __init__(self, lm, rotary, config, device, record, capacity=128):
        layers = list(lm.layers.values())
        indices = [int(index) for index in lm.layers]
        linear = [i for i in indices if config.layer_types[i] == "linear_attention"]
        self.full = [i for i in indices if config.layer_types[i] == "full_attention"]
        opts = dict(device=device, dtype=torch.float16)
        self.capacity = capacity
        self.slot = Slot(1, linear, layers[0].linear_attn, opts)
        attention = layers[3].self_attn
        shape = (1, config.num_key_value_heads, capacity, attention.head_dim)
        self.keys = [torch.zeros(shape, **opts) for _ in self.full]
        self.values = [torch.zeros_like(keys) for keys in self.keys]
        self.hidden = torch.zeros((1, 1, config.hidden_size), **opts)
        positions = torch.arange(capacity, device=device)[None]
        self.cos, self.sin = rotary(self.hidden, positions)
        self.mask = torch.full((1, 1, 1, capacity), torch.finfo(self.hidden.dtype).min, **opts)
        self.write_pos = torch.zeros(1, dtype=torch.int64, device=device)
        self.owner = self.cache = None
        self.length = 0

        module = StaticStageDecodeModule(layers, rotary.inv_freq.numel() * 2).eval()
        compiler = torchair.CompilerConfig()
        compiler.mode = "max-autotune"
        compiler.experimental_config.frozen_parameter = True
        compiler.experimental_config.keep_inference_input_mutations = True
        compiler.experimental_config.enable_ref_data = True
        backend = torchair.get_npu_backend(compiler_config=compiler)

        def compile_graph(gm, inputs):
            record({"event": "short_decode_compile", "capacity": capacity})
            return backend(gm, inputs)

        self.graph = torch.compile(module, backend=compile_graph, fullgraph=True, dynamic=False)
        self._compute(0)
        torch.npu.synchronize()

    def flush(self, keys=None, discard=False):
        if self.owner is None or (keys is not None and self.owner not in keys):
            return
        if not discard:
            self.slot.store(0, self.cache)
            for index, key, value in zip(self.full, self.keys, self.values):
                layer = self.cache.layers[index]
                layer.keys = key[:, :, :self.length].clone(memory_format=torch.contiguous_format)
                layer.values = value[:, :, :self.length].clone(memory_format=torch.contiguous_format)
        self.owner = self.cache = None

    def _compute(self, past):
        self.write_pos.fill_(past)
        self.mask[..., past:past + 1].zero_()
        cos = self.cos[:, past:past + 1]
        sin = self.sin[:, past:past + 1]
        return self.graph(self.hidden, cos, sin, self.mask, self.write_pos,
                          self.slot.cv, self.slot.rv, self.keys, self.values)[0]

    def run(self, key, row, hidden, past):
        if self.owner != key or self.cache is not row:
            self.flush()
            self.owner, self.cache, self.length = key, row, past
            self.slot.load(0, row)
            for index, keys, values in zip(self.full, self.keys, self.values):
                layer = row.layers[index]
                keys.zero_()
                values.zero_()
                keys[:, :, :past].copy_(layer.keys)
                values[:, :, :past].copy_(layer.values)
            self.mask.fill_(torch.finfo(self.hidden.dtype).min)
            self.mask[..., :past].zero_()
        if self.length != past:
            raise RuntimeError("Short GE cache length differs from scheduler")
        self.hidden.copy_(hidden)
        output = self._compute(past)
        self.length += 1
        return output
