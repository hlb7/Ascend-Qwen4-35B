"""Text generation for Qwen3.8 on the Ascend v0 pipeline."""
import os

import torch
from torch import nn
from transformers.cache_utils import DynamicCache
from transformers.models.qwen3_5 import modeling_qwen3_5 as q

from vllm.distributed import get_pp_group
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.sampler import Sampler
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.models.interfaces import HasInnerState, IsHybrid, SupportsPP
from vllm.model_executor.models.utils import AutoWeightsLoader
from vllm.sequence import IntermediateTensors
from vllm.distributed.utils import get_pp_indices


logger = init_logger(__name__)


class AscendQwen38(nn.Module, HasInnerState, IsHybrid, SupportsPP):
    def __init__(self, *, vllm_config, prefix=""):
        super().__init__()
        torch.npu.set_compile_mode(jit_compile=False)
        self.config = vllm_config.model_config.hf_config.get_text_config()
        self.config._attn_implementation = "eager"
        self.group = get_pp_group()
        self.hidden_size = self.config.hidden_size
        lo, hi = get_pp_indices(self.config.num_hidden_layers,
                                self.group.rank_in_group, self.group.world_size)
        self.model = nn.Module()
        self.model.language_model = lm = nn.Module()
        lm.layers = nn.ModuleDict({
            str(index): q.Qwen3_5DecoderLayer(self.config, index)
            for index in range(lo, hi)
        })
        if self.group.is_first_rank:
            lm.embed_tokens = nn.Embedding(self.config.vocab_size, self.hidden_size,
                                           self.config.pad_token_id)
        if self.group.is_last_rank:
            lm.norm = q.Qwen3_5RMSNorm(self.hidden_size, self.config.rms_norm_eps)
            self.lm_head = ParallelLMHead(self.config.vocab_size, self.hidden_size)
            self.logits_processor = LogitsProcessor(self.config.vocab_size)
            self.sampler = Sampler()
        self.rotary = q.Qwen3_5TextRotaryEmbedding(self.config)
        self.caches = {}
        self.hybrid = None
        self.short_graph = None
        self.hybrid_enabled = os.environ.get("QWEN38_HYBRID_GE") == "1"
        self.hybrid_started = False
        if self.hybrid_enabled and vllm_config.parallel_config.tensor_parallel_size != 1:
            raise ValueError("Qwen3.8 Hybrid GE requires TP=1")

    def initialize_hybrid(self):
        if not self.hybrid_enabled:
            return

        from .qwen38_hybrid import prepare_model

        def record(event):
            logger.info("Qwen3.8 PP rank %s Hybrid GE %s",
                        self.group.rank_in_group, event)

        self.hybrid = prepare_model(self, record)
        if os.environ.get("QWEN38_SHORT_GE") == "1":
            from .qwen38_hybrid.short_graph import ShortDecodeGraph

            with torch.inference_mode():
                lm = self.model.language_model
                self.short_graph = ShortDecodeGraph(
                    lm, self.rotary, self.config, next(lm.parameters()).device, record)

    def make_empty_intermediate_tensors(self, batch_size, dtype, device):
        return IntermediateTensors({
            "hidden_states": torch.empty(batch_size, self.hidden_size,
                                         dtype=dtype, device=device),
        })

    def load_weights(self, weights):
        return AutoWeightsLoader(self, skip_prefixes=[
            "model.visual.", "mtp.",
            *([] if self.group.is_first_rank else ["model.language_model.embed_tokens."]),
            *([] if self.group.is_last_rank else ["model.language_model.norm.", "lm_head."]),
        ] + [
            f"model.language_model.layers.{i}."
            for i in range(self.config.num_hidden_layers)
            if str(i) not in self.model.language_model.layers
        ]).load_weights(weights)

    def release_finished(self, finished_requests_ids):
        finished = set(finished_requests_ids or ())
        finished_keys = [key for key in self.caches if key[0] in finished]
        if self.short_graph is not None and finished_keys:
            self.short_graph.flush(finished_keys, discard=True)
        if self.hybrid is not None and finished_keys:
            self.hybrid.flush(finished_keys)
        for key in finished_keys:
            del self.caches[key]

    def forward(self, input_ids, positions, intermediate_tensors=None,
                inputs_embeds=None, finished_requests_ids=None,
                request_ids_to_seq_ids=None, **kwargs):
        finished = set(finished_requests_ids or ())
        self.release_finished(finished)
        metadata = get_forward_context().attn_metadata
        query_lens = metadata.query_lens
        seq_lens = metadata.seq_lens
        keys = [(request_id, seq_id)
                for request_id, ids in request_ids_to_seq_ids.items()
                for seq_id in ids]
        if len(keys) != len(query_lens) or len(keys) != len(seq_lens):
            raise RuntimeError("Qwen3.8 sequence metadata length mismatch")

        lm = self.model.language_model
        if self.group.is_first_rank:
            hidden = lm.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        else:
            hidden = intermediate_tensors["hidden_states"].to(positions.device)
        # Text-only mRoPE has the same positions along all three axes.
        positions = positions[0] if positions.ndim == 2 else positions
        if (self.hybrid is not None and keys
                and all(query == 1 and total > 1 for query, total in zip(query_lens, seq_lens))
                and not any(key[0] in finished for key in keys)
                and self.hybrid.pool.bucket(len(keys)) is not None):
            rows = []
            for key, seq_len in zip(keys, seq_lens):
                cache, cached_length = self.caches[key]
                if cached_length != seq_len - 1:
                    raise RuntimeError("Qwen3.8 cache length differs from scheduler")
                rows.append(cache)
            hidden = hidden.unsqueeze(1)
            if (self.short_graph is not None and len(keys) == 1
                    and seq_lens[0] <= self.short_graph.capacity):
                self.hybrid.flush(keys)
                hidden = self.short_graph.run(keys[0], rows[0], hidden, seq_lens[0] - 1)
                bucket = 1
            else:
                if self.short_graph is not None:
                    self.short_graph.flush(keys)
                cos, sin = self.rotary(hidden, positions.unsqueeze(1))
                hidden, bucket, _ = self.hybrid.run(keys, rows, hidden, cos, sin)
            for key, cache, seq_len in zip(keys, rows, seq_lens):
                self.caches[key] = (cache, seq_len)
            if not self.hybrid_started:
                logger.info("Qwen3.8 PP rank %s served Hybrid GE decode in batch bucket %s",
                            self.group.rank_in_group, bucket)
                self.hybrid_started = True
            hidden = hidden.squeeze(1)
        else:
            if self.short_graph is not None:
                self.short_graph.flush(keys)
            if self.hybrid is not None:
                self.hybrid.flush(keys)
            outputs = []
            offset = 0
            for key, length, seq_len in zip(keys, query_lens, seq_lens):
                end = offset + length
                x = hidden[offset:end].unsqueeze(0)
                pos = positions[offset:end].unsqueeze(0)
                past = seq_len - length
                if past == 0:
                    cache = DynamicCache(config=self.config)
                else:
                    cache, cached_length = self.caches[key]
                    if cached_length != past:
                        raise RuntimeError("Qwen3.8 cache length differs from scheduler")
                x = self.forward_segment(x, pos, cache, past, seq_len)
                if key[0] not in finished:
                    self.caches[key] = (cache, seq_len)
                outputs.append(x.squeeze(0))
                offset = end
            hidden = torch.cat(outputs, dim=0)
        if self.group.is_last_rank:
            return lm.norm(hidden)
        return IntermediateTensors({"hidden_states": hidden.cpu()})

    def forward_segment(self, x, pos, cache, past, seq_len):
        lm = self.model.language_model
        segment = torch.arange(seq_len, device=x.device)
        forbidden = segment[None, :] > segment[past:, None]
        mask = torch.zeros_like(forbidden, dtype=x.dtype)
        mask.masked_fill_(forbidden, torch.finfo(x.dtype).min)
        rotary = self.rotary(x, pos)
        for index, layer in lm.layers.items():
            layer_mask = mask[None, None] if self.config.layer_types[int(index)] == "full_attention" else None
            x = layer(x, position_embeddings=rotary, attention_mask=layer_mask,
                      position_ids=pos, past_key_values=cache, use_cache=True)
        return x

    @staticmethod
    def fork_cache(cache):
        # Dynamic KV layers append by replacing tensors. Linear attention
        # updates convolution and recurrent tensors in place.
        from copy import copy

        candidate = copy(cache)
        candidate.layers = [copy(layer) for layer in cache.layers]
        for layer in candidate.layers:
            for name in ("conv_states", "recurrent_states"):
                state = getattr(layer, name, None)
                if state is not None:
                    setattr(layer, name, state.clone())
        return candidate

    def verify_segment(self, key, hidden, positions):
        # Save every verified prefix so a rejection can commit exactly the
        # consumed positions. The executor must coordinate commit on all ranks.
        if self.short_graph is not None:
            self.short_graph.flush([key])
        if self.hybrid is not None:
            self.hybrid.flush([key])
        cache, past = self.caches[key]
        prefixes = []
        outputs = []
        for offset in range(hidden.shape[1]):
            cache = self.fork_cache(cache)
            start = past + offset
            outputs.append(self.forward_segment(hidden[:, offset:offset + 1],
                                                positions[:, offset:offset + 1],
                                                cache, start, start + 1))
            prefixes.append((cache, start + 1))
        return torch.cat(outputs, dim=1), prefixes

    def commit_verified_prefix(self, key, prefixes, consumed):
        if not 0 <= consumed <= len(prefixes):
            raise ValueError("Invalid verified prefix length")
        if consumed:
            self.caches[key] = prefixes[consumed - 1]

    def compute_logits(self, hidden_states, sampling_metadata):
        return self.logits_processor(self.lm_head, hidden_states, sampling_metadata)

    def sample(self, logits, sampling_metadata):
        return self.sampler(logits, sampling_metadata)

