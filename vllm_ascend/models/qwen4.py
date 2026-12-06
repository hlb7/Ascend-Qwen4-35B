"""Qwen4 text-only, short-context eager serving on the V0 Ascend pipeline."""

import os
from pathlib import Path

import torch
from torch import nn

from vllm.distributed import get_pp_group
from vllm.distributed.utils import get_pp_indices
from vllm.forward_context import get_forward_context
from vllm.logger import logger
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.sampler import Sampler
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.models.interfaces import HasInnerState, IsHybrid, SupportsPP
from vllm.model_executor.models.utils import AutoWeightsLoader
from vllm.sequence import IntermediateTensors

from . import qwen4_text
from .qwen4_text import (
    Qwen4MoeTextDecoderLayer,
    Qwen4MoeTextGatedResidual,
    Qwen4MoeTextRotaryEmbedding,
    Qwen4MoeTextTopKRouter,
    fuse_qwen4_projections,
    qwen4_decode_recurrence,
)


class TextCache:
    def __init__(self):
        self.conv = {}
        self.recurrent = {}
        self.attention = {}

    def get_conv_state(self, layer, state_idx):
        return self.conv.get((layer, state_idx))

    def update_conv_state(self, states, layer, state_idx, conv_kernel_size):
        key = (layer, state_idx)
        previous = self.conv.get(key)
        history = states if previous is None else torch.cat((previous, states), dim=-1)
        if history.shape[-1] < conv_kernel_size:
            storage = torch.nn.functional.pad(history, (conv_kernel_size - history.shape[-1], 0))
        else:
            storage = history[..., -conv_kernel_size:].contiguous()
        self.conv[key] = storage
        return history

    def increase_count(self, layer, state_idx):
        pass

    def is_recording_past(self, layer):
        return False

    def get_recurrent_states_to_keep(self, layer):
        return 0

    def get_recurrent_state(self, layer, state_idx):
        return self.recurrent.get(layer)

    def update_recurrent_state(self, states, layer):
        self.recurrent[layer] = states

    def update(self, keys, values, layer, **kwargs):
        previous = self.attention.get(layer)
        if previous is not None:
            keys = torch.cat((previous[0], keys), dim=-2)
            values = torch.cat((previous[1], values), dim=-2)
        self.attention[layer] = (keys, values)
        return keys, values


class AscendQwen4(nn.Module, HasInnerState, IsHybrid, SupportsPP):
    def __init__(self, *, vllm_config, prefix=""):
        super().__init__()
        torch.npu.set_compile_mode(jit_compile=False)
        qwen4_text.FIXED_RMS_REDUCTION = os.getenv("QWEN4_FIXED_RMS") == "1"
        qwen4_text.FIXED_GDN_REDUCTION = os.getenv("QWEN4_FIXED_GDN") == "1"
        self.config = config = vllm_config.model_config.hf_config.get_text_config()
        self.group = get_pp_group()
        parallel = vllm_config.parallel_config
        if parallel.tensor_parallel_size != 1 or self.group.world_size != 4:
            raise ValueError("This Qwen4 adapter requires PP=4 and TP=1")
        if vllm_config.model_config.max_model_len > config.indexer_budget:
            raise ValueError("Qwen4 short-context eager serving requires max_model_len <= indexer_budget")
        self.hidden_size = config.hidden_size * config.hc_count
        lo, hi = get_pp_indices(config.num_hidden_layers, self.group.rank_in_group,
                                self.group.world_size)
        self.model = nn.Module()
        self.model.language_model = lm = nn.Module()
        lm.layers = nn.ModuleDict({str(i): Qwen4MoeTextDecoderLayer(config, i)
                                   for i in range(lo, hi)})
        if self.group.is_first_rank:
            lm.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        if self.group.is_last_rank:
            lm.hyper_connection_mixer = Qwen4MoeTextGatedResidual(config, use_combine=False)
            self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size)
            self.logits_processor = LogitsProcessor(config.vocab_size)
            self.sampler = Sampler()
        self.rotary = Qwen4MoeTextRotaryEmbedding(config)
        self.caches = {}
        self.hybrid_stage = None
        self.trace_prefills = int(os.getenv("QWEN4_TRACE_PREFILL", "0"))
        self.trace_this_forward = False
        self.previous_trace = {}
        self.trace_requests = {}
        self.trace_position = 0
        replay_path = os.getenv("QWEN4_REPLAY_DIR")
        self.replay_dir = Path(replay_path) if replay_path else None
        self.replay_step = None

    def initialize_hybrid(self):
        if os.getenv("QWEN4_HYBRID_GE") == "1":
            from . import qwen4_ge_ops  # Register the custom operator before compilation.
            from .qwen4_hybrid import HybridStage

            self.hybrid_stage = HybridStage(self)
            self.hybrid_stage.warmup()
            return
        if os.getenv("QWEN4_GDN_DECODE_GE") != "1":
            return

        import torchair

        compiler = torchair.CompilerConfig()
        compiler.mode = "max-autotune"
        backend = torchair.get_npu_backend(compiler_config=compiler)

        def compile_recurrence(graph, inputs):
            logger.info("Qwen4 PP rank %s compiling singleton GDN recurrence with GE",
                        self.group.rank_in_group)
            return backend(graph, inputs)

        recurrence = torch.compile(qwen4_decode_recurrence, backend=compile_recurrence,
                                   fullgraph=True, dynamic=False)
        linears = [layer.linear_attn for layer in self.model.language_model.layers.values()
                   if layer.layer_type == "linear_attention"]
        for linear in linears:
            linear.decode_recurrence = recurrence
        if linears:
            with torch.inference_mode():
                linear = linears[0]
                cache = TextCache()
                weight = linear.in_proj_qkv.weight
                linear(weight.new_zeros((1, 2, self.config.hidden_size)), cache=cache)
                linear(weight.new_zeros((1, 1, self.config.hidden_size)), cache=cache)
                torch.npu.synchronize()
            logger.info("Qwen4 PP rank %s warmed up singleton GDN GE", self.group.rank_in_group)

    def make_empty_intermediate_tensors(self, batch_size, dtype, device):
        return IntermediateTensors({"hidden_states": torch.empty(
            batch_size, self.hidden_size, dtype=dtype, device=device)})

    def load_weights(self, weights):
        lm = self.model.language_model
        tables = {f"model.language_model.layers.{i}.ple.ple_embedding.ngram_embedding.":
                  layer.ple.ple_embedding.ngram_embedding
                  for i, layer in lm.layers.items() if layer.ple is not None}

        metadata = {}
        for i, layer in lm.layers.items():
            if layer.ple is None:
                continue
            embedding = layer.ple.ple_embedding
            prefix = f"model.language_model.layers.{i}.ple.ple_embedding."
            for field in ("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes"):
                metadata[prefix + field] = (embedding, field)

        def main_weights():
            for name, tensor in weights:
                if name in metadata:
                    embedding, field = metadata[name]
                    setattr(embedding, field, tensor.cpu())
                    continue
                for prefix, table in tables.items():
                    if name.startswith(prefix):
                        part = name.removeprefix(prefix).removeprefix("shard_").removesuffix(".weight")
                        table.add_shard(int(part), tensor)
                        break
                else:
                    yield name, tensor

        loaded = AutoWeightsLoader(
            self,
            skip_prefixes=[
                "model.visual.", "mtp.",
                *([] if self.group.is_first_rank else ["model.language_model.embed_tokens."]),
                *([] if self.group.is_last_rank else ["model.language_model.hyper_connection_mixer.", "lm_head."]),
                *(f"model.language_model.layers.{i}."
                  for i in range(self.config.num_hidden_layers) if str(i) not in lm.layers),
            ],
            skip_substrs=[".self_attn.indexer."],
        ).load_weights(main_weights())
        for table in tables.values():
            if len(table.shards) != table.parts:
                raise ValueError(f"Loaded {len(table.shards)} of {table.parts} Qwen4 PLE shards")
        if os.getenv("QWEN4_GROUPED_EXPERTS") == "1":
            for layer in lm.layers.values():
                layer.mlp.experts.enable_grouped()
            logger.info("Qwen4 rank %s enabled grouped MoE experts", self.group.rank_in_group)
        if os.getenv("QWEN4_FUSE_PROJECTIONS") == "1":
            for layer in lm.layers.values():
                attn = layer.linear_attn if layer.layer_type == "linear_attention" else layer.self_attn
                for module in (attn, layer.mlp.shared_expert):
                    fuse_qwen4_projections(module, module.input_projections)
            logger.info("Qwen4 rank %s fused attention and shared-expert projections",
                        self.group.rank_in_group)
        if os.getenv("QWEN4_FIXED_LINEAR") == "1":
            from .qwen4_fixed_linear import install_fixed_linears

            count = install_fixed_linears(lm, Qwen4MoeTextTopKRouter)
            nd_scope = os.getenv("QWEN4_GDN_PROJECTION_ND")
            if nd_scope:
                enabled = []
                for index, layer in lm.layers.items():
                    if layer.layer_type != "linear_attention" or (nd_scope == "layer0" and int(index) != 0):
                        continue
                    projection = layer.linear_attn.fixed_linear
                    if tuple(projection.weight.shape) != (28, 2048, 448):
                        raise RuntimeError(f"Unexpected fused GDN projection shape at layer {index}")
                    projection.prepare_independent_nd()
                    if nd_scope == "extended":
                        for linear, expected in (
                            (layer.linear_attn.out_proj, (32, 4096, 64)),
                            (layer.attn_hyper_connection.input_mix_weight_down, (4, 8192, 64)),
                            (layer.mlp_hyper_connection.input_mix_weight_down, (4, 8192, 64)),
                        ):
                            fixed = linear.fixed_linear
                            if tuple(fixed.weight.shape) != expected:
                                raise RuntimeError(f"Unexpected FixedLinear shape at layer {index}")
                            fixed.prepare_independent_nd()
                    enabled.append(index)
                logger.info("Qwen4 PP rank %s independent ND GDN projection layers %s",
                            self.group.rank_in_group, enabled)
            logger.info("Qwen4 PP rank %s installed %s fixed-order linears",
                        self.group.rank_in_group, count)
        elif os.getenv("QWEN4_LINEAR_NZ") == "1":
            self._pack_linear_weights(lm)

        if os.getenv("QWEN4_GE_FOUR_TAP") == "1":
            for layer in lm.layers.values():
                if layer.layer_type == "linear_attention":
                    layer.linear_attn.conv1d.four_tap_ge = True
        logger.info("Qwen4 rank %s loaded layers %s through %s",
                    self.group.rank_in_group, next(iter(lm.layers)), list(lm.layers)[-1])
        return loaded

    @torch.no_grad()
    def _pack_linear_weights(self, lm):
        # The ND fp16 matmul for wide inputs can sum partial products in
        # different orders on this Ascend runtime. Use its NZ weight path.
        fused_parts = {
            id(getattr(module, name))
            for module in lm.modules() if hasattr(module, "fused_weight")
            for name in module.input_projections
        }
        count = 0
        for module in lm.modules():
            if hasattr(module, "fused_weight"):
                weight = module.fused_weight
                if weight.dtype == torch.float16:
                    module.fused_weight = torch.ops.npu.npu_format_cast(weight, 29)
                    count += 1
            if (isinstance(module, nn.Linear) and id(module) not in fused_parts
                    and module.weight.dtype == torch.float16
                    and module.in_features >= 2048 and module.out_features >= 16):
                torch.ops.npu.npu_format_cast_(module.weight.requires_grad_(False), 29)
                count += 1
        if self.group.is_last_rank and self.lm_head.weight.dtype == torch.float16:
            torch.ops.npu.npu_format_cast_(self.lm_head.weight.requires_grad_(False), 29)
            count += 1
        logger.info("Qwen4 PP rank %s packed %s linear weights as Fractal NZ",
                    self.group.rank_in_group, count)

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None,
                finished_requests_ids=None, request_ids_to_seq_ids=None, **kwargs):
        finished = set(finished_requests_ids or ())
        for key in list(self.caches):
            if key[0] in finished:
                del self.caches[key]
                self.trace_requests.pop(key, None)
        metadata = get_forward_context().attn_metadata
        keys = [(request_id, seq_id) for request_id, ids in request_ids_to_seq_ids.items()
                for seq_id in ids]
        if self.replay_dir is not None:
            marker = (self.replay_dir / "active").read_text().split()
            if len(keys) == 1 and len(marker) == 2:
                self.replay_step = (marker[1], metadata.seq_lens[0])
            else:
                self.replay_step = None
        if len(keys) != len(metadata.query_lens) or len(keys) != len(metadata.seq_lens):
            raise RuntimeError("Qwen4 sequence metadata length mismatch")
        if inputs_embeds is not None:
            raise ValueError("Qwen4 text serving requires token IDs")
        lm = self.model.language_model
        if self.group.is_first_rank:
            hidden = lm.embed_tokens(input_ids).repeat(1, self.config.hc_count)
        else:
            hidden = intermediate_tensors["hidden_states"].to(positions.device)
        if positions.ndim == 2:
            positions = positions[0]
        outputs = []
        self.trace_this_forward = False
        offset = 0
        for key, width, length in zip(keys, metadata.query_lens, metadata.seq_lens):
            past = length - width
            cache, cached_length = self.caches[key] if past else (TextCache(), 0)
            if past != cached_length:
                raise RuntimeError("Qwen4 cache length differs from scheduler")
            end = offset + width
            hidden_row = hidden[offset:end].unsqueeze(0)
            rope = self.rotary(hidden_row, positions[offset:end].view(1, 1, -1))
            ids = input_ids[offset:end].unsqueeze(0) if self.group.is_first_rank else None
            indices = torch.arange(length, device=hidden.device)
            forbidden = indices[None, :] > indices[past:, None]
            mask = hidden.new_zeros((1, 1, width, length)).masked_fill_(
                forbidden, torch.finfo(hidden.dtype).min)
            if self.trace_prefills > 0 and not past and key[0] not in finished:
                self.trace_requests[key] = length
                self.trace_prefills -= 1
            base_length = self.trace_requests.get(key)
            trace = base_length is not None and length - base_length <= 2
            if trace:
                self.trace_position = length - base_length
            if trace:
                self._trace_tensor("input", hidden_row)
            if self.hybrid_stage is not None and width == 1 and past and not trace:
                hidden_row = self.hybrid_stage.run(hidden_row.contiguous(), rope, cache, ids)
            else:
                for index, layer in lm.layers.items():
                    hooks = []
                    if trace:
                        def record(name):
                            def hook(module, inputs, output):
                                if name.endswith(("q_norm", "k_norm", "linear_attn.norm")):
                                    self._trace_tensor(f"{name}.input", inputs[0])
                                values = output if isinstance(output, tuple) else (output,)
                                for item, value in enumerate(values):
                                    if isinstance(value, torch.Tensor):
                                        self._trace_tensor(f"{name}.{item}", value)
                            return hook

                        for name, child in layer.named_modules():
                            if name and ".ngram_embedding" not in name:
                                hooks.append(child.register_forward_hook(record(f"layer {index} {name}")))
                    try:
                        hidden_row = layer(hidden_row, position_embeddings=rope, attention_mask=mask,
                                           cache=cache, ple_input_ids=ids)
                    finally:
                        for hook in hooks:
                            hook.remove()
                    if trace:
                        self._trace_tensor(f"layer {index}", hidden_row)
                        number = int(index)
                        if layer.layer_type == "linear_attention":
                            self._trace_tensor(f"layer {index} conv cache", cache.get_conv_state(number, 0))
                            self._trace_tensor(f"layer {index} recurrent cache", cache.get_recurrent_state(number, 0))
                        else:
                            keys_now, values_now = cache.attention[number]
                            self._trace_tensor(f"layer {index} key cache", keys_now)
                            self._trace_tensor(f"layer {index} value cache", values_now)

            if trace:
                self.trace_this_forward = True
            if key[0] not in finished:
                self.caches[key] = (cache, length)
            outputs.append(hidden_row.squeeze(0))
            offset = end
        hidden = torch.cat(outputs, dim=0)
        if self.group.is_last_rank:
            return lm.hyper_connection_mixer(hidden)
        return IntermediateTensors({"hidden_states": hidden.cpu()})

    def _trace_tensor(self, name, tensor):
        name = f"step {self.trace_position} {name}"
        cpu = tensor.detach().float().cpu()
        finite = torch.isfinite(cpu)
        previous = self.previous_trace.get(name)
        difference = (cpu - previous).abs().max().item() if previous is not None and cpu.shape == previous.shape else None
        self.previous_trace[name] = cpu
        logger.info("Qwen4 trace rank %d %s finite=%d/%d absmax=%g repeat_diff=%s",
                    self.group.rank_in_group, name, finite.sum().item(), cpu.numel(),
                    cpu.abs().max().item(), difference)

    def compute_logits(self, hidden_states, sampling_metadata):
        logits = self.logits_processor(self.lm_head, hidden_states, sampling_metadata)
        if self.trace_this_forward and logits is not None:
            self._trace_tensor("logits", logits)
            values, tokens = logits.detach().float().cpu()[-1].topk(5)
            logger.info("Qwen4 trace raw top5 ids=%s scores=%s", tokens.tolist(), values.tolist())
        if self.replay_step is not None and logits is not None:
            label, step = self.replay_step
            torch.save(logits.detach().cpu(), self.replay_dir / f"{label}-{step}.pt")
        return logits

    def sample(self, logits, sampling_metadata):
        return self.sampler(logits, sampling_metadata)
