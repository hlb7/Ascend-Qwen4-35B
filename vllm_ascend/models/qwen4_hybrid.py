"""Fixed-shape multi-layer GE sections with eager dynamic attention and PLE."""
from contextlib import nullcontext
import os

import torch
import torchair
from torch import nn
from torch._dynamo import config as dynamo_config

from vllm.logger import logger


class GraphCache:
    def __init__(self, conv, recurrent):
        self.conv = conv
        self.recurrent = recurrent

    def get_conv_state(self, layer, state_idx):
        return self.conv

    def get_recurrent_state(self, layer, state_idx):
        return self.recurrent

    def update_recurrent_state(self, state, layer):
        self.recurrent = state

    def is_recording_past(self, layer):
        return False

    def increase_count(self, layer, state_idx):
        pass


class VerificationGraphCache(GraphCache):
    def __init__(self, conv, recurrent, stack_outputs):
        super().__init__(conv, recurrent)
        self.stack_outputs = stack_outputs

    def is_recording_past(self, layer):
        return True

    def update_conv_state(self, states, layer, state_idx, conv_kernel_size):
        history = torch.cat((self.conv, states), dim=-1)
        self.conv = tuple(
            history[..., offset:offset + conv_kernel_size].contiguous()
            for offset in range(1, states.shape[-1] + 1)
        )
        return history


class StaticSegment(nn.Module):
    def __init__(self, layers, width=1, stack_outputs=False):
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.width = width
        self.stack_outputs = stack_outputs

    def forward(self, hidden, states):
        updated = []
        for layer, (conv, recurrent) in zip(self.layers, states):
            if self.width == 1:
                cache = GraphCache(conv.clone(), recurrent)
            else:
                cache = VerificationGraphCache(conv, recurrent, self.stack_outputs)
            hidden = layer.forward_body(hidden, None, cache=cache)
            updated.append((cache.conv, cache.recurrent))
        return hidden, tuple(updated)


class HybridStage:
    def __init__(self, model):
        rank = model.group.rank_in_group
        self.parts = []
        self.verify_parts = {}
        self.stack_verify_parts = {}
        self.rank = rank
        self.width = 1
        dynamo_config.cache_size_limit = max(dynamo_config.cache_size_limit, 96)
        pending = []
        for index, layer in model.model.language_model.layers.items():
            if layer.layer_type == "full_attention" or layer.ple is not None:
                self._add_segment(pending, rank)
                pending = []
                if layer.layer_type == "full_attention":
                    self.parts.append((layer, None, (int(index),)))
                    continue
            pending.append((int(index), layer))
        self._add_segment(pending, rank)

    def _add_segment(self, pending, rank):
        if not pending:
            return
        indices, layers = zip(*pending)
        segment = StaticSegment(layers).eval()
        self.parts.append((segment, self._compile(segment, rank, indices), indices))

    @staticmethod
    def _compile(segment, rank, indices):
        cfg = torchair.CompilerConfig()
        cfg.mode = "max-autotune"
        cfg.experimental_config.frozen_parameter = True
        backend = torchair.get_npu_backend(compiler_config=cfg)

        def compile_segment(graph, inputs):
            logger.info("Qwen4 Hybrid GE rank %s compiling layers %s T=%s", rank, indices, segment.width)
            root = os.getenv("QWEN4_DEVICE_PROFILE_DIR")
            if root is not None and segment.width == 2:
                from .qwen4_device_profile import dump_fx
                dump_fx(root, rank, indices, graph, mode="stack" if segment.stack_outputs else "split")
            return backend(graph, inputs)

        return torch.compile(segment, backend=compile_segment, fullgraph=True, dynamic=False)

    @torch.inference_mode()
    def warmup(self, width=1, stack_outputs=False):
        for module, compiled, indices in self.parts:
            if compiled is None:
                continue
            first = module.layers[0]
            weight = first.linear_attn.in_proj_qkv.weight
            hidden_size = first.attn_hyper_connection.hc_count * first.linear_attn.hidden_size
            hidden = weight.new_zeros((1, 1, hidden_size))
            states = []
            for layer in module.layers:
                attn = layer.linear_attn
                conv = weight.new_zeros((1, attn.conv_dim, attn.conv_kernel_size))
                recurrent = weight.new_zeros((1, attn.num_v_heads, attn.head_k_dim, attn.head_v_dim),
                                             dtype=torch.float32)
                states.append((conv, recurrent))
            if width > 1:
                graphs = self.stack_verify_parts if stack_outputs else self.verify_parts
                if indices not in graphs:
                    graph = StaticSegment(module.layers, width=width, stack_outputs=stack_outputs).eval()
                    graphs[indices] = self._compile(graph, self.rank, indices)
                compiled = graphs[indices]
            compiled(hidden.repeat(1, width, 1).contiguous(), tuple(states))
            torch.npu.synchronize()

    def run(self, hidden, rope, cache, input_ids):
        for module, compiled, indices in self.parts:
            if compiled is None:
                hidden = module(hidden, position_embeddings=rope, cache=cache, ple_input_ids=input_ids)
                continue
            first = module.layers[0]
            if first.ple is not None:
                hidden = hidden + first.ple(hidden, input_ids, cache)
            states = tuple((cache.conv[(i, 0)], cache.recurrent[i]) for i in indices)
            hidden, updated = compiled(hidden, states)
            for i, (conv, recurrent) in zip(indices, updated):
                cache.conv[(i, 0)] = conv
                cache.recurrent[i] = recurrent
        return hidden


    def prepare_verification(self, width, stack_outputs=False):
        if width != self.width:
            self.verify_parts.clear()
            self.stack_verify_parts.clear()
            self.warmup(width)
            self.width = width
            logger.info("Qwen4 verification GE ready rank=%s width=%s", self.rank, width)
        if stack_outputs and width == 2 and not self.stack_verify_parts:
            self.warmup(width, stack_outputs=True)
            logger.info("Qwen4 stack verification GE ready rank=%s", self.rank)

    def verify(self, hidden, rope, cache, input_ids, batch_attention=False, profile=None, trace=None,
               split_attention=False, device_profile=False, stack_outputs=False):
        width = hidden.shape[1]
        checkpoints = [type(cache)() for _ in range(width - 1)]
        use_pair = (batch_attention or split_attention) and width == 2
        mask = None
        if use_pair and not split_attention:
            length = next(iter(cache.attention.values()))[0].shape[-2]
            mask = hidden.new_zeros((1, 1, 2, length + 2))
            # The first query sees the prefix and its own key; the second
            # sees both new positions.
            mask[..., 0, -1] = torch.finfo(hidden.dtype).min

        if trace is not None:
            trace.record("stage_input", hidden)
        for module, compiled, indices in self.parts:
            if compiled is None:
                index = indices[0]
                mark = profile.start() if profile else None
                if use_pair:
                    scope = torch.profiler.record_function(f"qwen4/full_attention/{index}") if device_profile else nullcontext()
                    with scope:
                        if trace is None:
                            hidden = module(hidden, position_embeddings=rope, attention_mask=mask,
                                            cache=cache, split_core=split_attention)
                        else:
                            hidden = trace.attention(index, module, hidden, rope, cache, mask, split_attention)
                    checkpoints[0].attention[index] = tuple(
                        states[..., :-1, :] for states in cache.attention[index]
                    )
                else:
                    rows = []
                    for pos, snapshot in enumerate((*checkpoints, cache)):
                        token_rope = tuple(r[:, pos:pos + 1] for r in rope)
                        row = hidden[:, pos:pos + 1]
                        if trace is None:
                            row = module(row, position_embeddings=token_rope, cache=cache)
                        else:
                            row = trace.attention(index, module, row, token_rope, cache)
                        rows.append(row)
                        snapshot.attention[index] = cache.attention[index]
                    hidden = torch.cat(rows, dim=1)
                if profile:
                    profile.end(f"attention_{index}", mark)
                continue
            first_layer = module.layers[0]
            if first_layer.ple is not None:
                mark = profile.start() if profile else None
                rows = []
                for pos, snapshot in enumerate((*checkpoints, cache)):
                    row = hidden[:, pos:pos + 1]
                    rows.append(row + first_layer.ple(row, input_ids[:, pos:pos + 1], cache))
                    if snapshot is not cache:
                        for name in ((indices[0], 1), (indices[0], 2)):
                            snapshot.conv[name] = cache.conv[name].clone()
                hidden = torch.cat(rows, dim=1)
                if profile:
                    profile.end("ple", mark)
            states = tuple((cache.conv[(i, 0)], cache.recurrent[i]) for i in indices)
            mark = profile.start() if profile else None
            scope = torch.profiler.record_function(
                f"qwen4/ge/{indices[0]}-{indices[-1]}"
            ) if device_profile else nullcontext()
            with scope:
                graphs = self.stack_verify_parts if stack_outputs else self.verify_parts
                hidden, updated = graphs[indices](hidden.contiguous(), states)
            if trace is not None:
                trace.record(f"ge_{indices[0]}_{indices[-1]}.output", hidden)
            if profile:
                profile.end(f"ge_{indices[0]}_{indices[-1]}", mark)
            for i, (conv, recurrent) in zip(indices, updated):
                for pos, snapshot in enumerate((*checkpoints, cache)):
                    snapshot.conv[(i, 0)] = conv[pos]
                    snapshot.recurrent[i] = recurrent[pos]
        return hidden, (*checkpoints, cache)
