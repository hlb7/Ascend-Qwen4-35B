"""Multi-token speculation for the vLLM PP4 worker's greedy text path."""


from dataclasses import dataclass
import os

import torch
from torch import distributed as dist
from transformers.cache_utils import DynamicCache
from vllm.logger import logger
from vllm.model_executor.layers.sampler import SamplerOutput
from vllm.sampling_params import SamplingType
from vllm.sequence import CompletionSequenceGroupOutput, Logprob, SequenceGroupMetadata, SequenceOutput

from .mtp_stage import Draft, Verify


@dataclass
class VerifiedPrefix:
    tokens: list[int]
    checkpoints: list
    keys: list
    values: list
    emitted: int = 1


class PPMTP:
    @torch.inference_mode()
    def __init__(self, model, model_path, max_model_len):
        self.model = model
        self.lm = model.model.language_model
        self.group = model.group
        self.device = next(self.lm.parameters()).device
        self.trace_remaining = 4
        self.max_model_len = max_model_len
        self.draft_count = int(os.environ.get("QWEN38_MTP_K", "1"))
        if self.draft_count not in (1, 2, 3, 4):
            raise ValueError("QWEN38_MTP_K must be between 1 and 4")
        self.width = self.draft_count + 1
        if self.group.world_size != 4 or model.hybrid is None:
            raise ValueError("Qwen3.8 PP MTP requires Hybrid GE with PP4 and TP1")

        self.optimized_draft = os.environ.get("QWEN38_MTP_DRAFT_GE") == "1"
        rank = self.group.rank_in_group
        self.verify = Verify(
            self.lm, model.rotary, self.device,
            lambda event: logger.info("Qwen3.8 PP rank %s %s", rank, event),
            compile_tail=self.optimized_draft, width=self.width,
        )
        self.draft = (Draft(model_path, self.lm, self.project, self.device)
                      if self.group.is_last_rank else None)
        if self.draft is not None:
            torch.ops.npu.npu_format_cast_(model.lm_head.weight, 29)
            from .weight_transforms import _cast_linear_weights_to_nz
            _, failures = _cast_linear_weights_to_nz(self.draft.head)
            if failures:
                raise RuntimeError("Could not convert Qwen3.8 MTP draft weights to FRACTAL_NZ")
        self.draft_graph = None
        self.pair_rope = None
        if self.optimized_draft:
            positions = torch.arange(max_model_len, device=self.device).unsqueeze(0)
            sample = torch.zeros((1, 1, model.hidden_size), device=self.device, dtype=torch.float16)
            self.pair_rope = model.rotary(sample, positions)
            if self.draft is not None and self.draft_count == 1:
                from .draft_graph import DraftGraph

                self.draft_graph = DraftGraph(self.draft, model.hidden_size)
        self.resident = False
        self.owner = self.expected = self.proposals = self.pending = None
        self.accepted = self.attempted = 0

    def project(self, hidden):
        return self.model.compute_logits(hidden, None)

    def _report(self):
        if self.draft is not None and self.attempted:
            logger.info("Qwen3.8 MTP K=%s accepted %s/%s draft tokens across %s rounds",
                        self.draft_count, self.accepted, self.attempted * self.draft_count,
                        self.attempted)
            self.accepted = self.attempted = 0

    def reset(self):
        if self.resident and self.owner in self.model.caches:
            cache, _ = self.model.caches[self.owner]
            if self.pending is not None:
                self._restore_recurrence(*self.pending.checkpoints[self.pending.emitted - 1])
            self.verify.slot.store(0, cache)
        self.resident = False
        if self.draft is not None and self.owner is not None:
            self.draft.release([self.owner])
        self._report()
        self.owner = self.expected = self.proposals = self.pending = None
        self.accepted = self.attempted = 0

    @staticmethod
    def eligible(request):
        if (len(request.seq_group_metadata_list) != 1
                or request.num_steps != 1 or request.num_lookahead_slots
                or request.blocks_to_copy or request.blocks_to_swap_in or request.blocks_to_swap_out):
            return False
        group = request.seq_group_metadata_list[0]
        if (not isinstance(group, SequenceGroupMetadata) or not group.do_sample
                or len(group.seq_data) != 1 or group.lora_request or group.prompt_adapter_request
                or group.multi_modal_data or group.encoder_seq_data or group.computed_block_nums):
            return False
        params = group.sampling_params
        return (params is not None and params.sampling_type == SamplingType.GREEDY
                and params.n == 1 and params.logprobs is None and params.prompt_logprobs is None
                and not (params.logits_processors or params.allowed_token_ids or params.bad_words
                         or params.min_tokens or params.presence_penalty or params.frequency_penalty)
                and params.repetition_penalty == 1)

    def _trace(self, message):
        if self.trace_remaining > 0:
            logger.info("Qwen3.8 MTP rank %s %s", self.group.rank_in_group, message)

    def _hidden(self, ids):
        if self.group.is_first_rank:
            return self.lm.embed_tokens(ids)
        return self.group.recv_tensor_dict()["hidden"].to(self.device)

    def _forward(self, hidden):
        self.group.send_tensor_dict({"hidden": hidden.cpu().contiguous()})

    def _feedback(self, values, width):
        rank = self.group.rank_in_group
        if self.group.is_last_rank:
            packet = torch.tensor(values, dtype=torch.int64, device="cpu")
        else:
            packet = torch.empty(width, dtype=torch.int64, device="cpu")
            dist.recv(packet, src=self.group.ranks[rank + 1], group=self.group.cpu_group)
        if not self.group.is_first_rank:
            dist.send(packet, dst=self.group.ranks[rank - 1], group=self.group.cpu_group)
        return packet.tolist()

    def _propose(self, token):
        if self.draft_count > 1:
            return self.draft.propose_many(self.owner, token, self.draft_count)
        if self.draft_graph is not None:
            kv, hidden, position = self.draft.db[self.owner]
            if position < self.draft_graph.capacity:
                proposal, state = self.draft_graph.run(hidden, token, position, kv)
                self.draft.work[self.owner] = state
                return [proposal]
        return [self.draft.propose(self.owner, token)]

    def _greedy(self, hidden):
        return self.project(self.lm.norm(hidden)).argmax(dim=-1).flatten().tolist()

    def _result(self, request, seq_id, token):
        if not self.group.is_last_rank:
            return [None]
        if request.async_callback is not None:
            request.async_callback()
        return [SamplerOutput(outputs=[CompletionSequenceGroupOutput(
            samples=[SequenceOutput(seq_id, token, {token: Logprob(float("inf"))})],
            prompt_logprobs=None,
        )])]

    @torch.inference_mode()
    def execute(self, request):
        if request is None:
            return None
        self.model.release_finished(request.finished_requests_ids)
        if not self.eligible(request):
            self.reset()
            return None

        metadata = request.seq_group_metadata_list[0]
        seq_id, data = next(iter(metadata.seq_data.items()))
        key = (metadata.request_id, seq_id)
        tokens = data.get_token_ids()
        length = len(tokens)
        past = length - 1
        new_token = tokens[-1]
        if metadata.is_prompt:
            self.reset()
            if (data.get_num_computed_tokens() == 0 and metadata.token_chunk_size == length
                    and 1 < length <= 128 and length + 1 < self.max_model_len):
                self.owner = key
                self._trace(f'prefill start, {length} tokens')
                return self._prefill(request, seq_id, tokens)
            return None

        if key != self.owner or self.expected != (past, new_token):
            self.reset()
            return None
        remaining = self.max_model_len - length
        if metadata.sampling_params.max_tokens is not None:
            remaining = min(remaining, metadata.sampling_params.max_tokens - data.get_output_len())
        if self.pending is not None:
            pending = self.pending
            self._commit_kv(key, past, pending.keys, pending.values)
            token = pending.tokens[pending.emitted]
            pending.emitted += 1
            if pending.emitted == len(pending.tokens):
                self.pending = None
            self.expected = (past + 1, token)
            return self._result(request, seq_id, token)

        if self.proposals is None or remaining < self.width or past + self.width > self.max_model_len:
            self.reset()
            return None
        self._trace(f"verification start at {past}, width {self.width}")
        return self._verify(request, seq_id, new_token, past, remaining)

    def _prefill(self, request, seq_id, tokens):
        length = len(tokens)
        ids = torch.tensor([tokens], device=self.device)
        positions = torch.arange(length, device=self.device).unsqueeze(0)
        cache = DynamicCache(config=self.model.config)
        hidden = self.model.forward_segment(self._hidden(ids), positions, cache, 0, length)
        self.model.caches[self.owner] = (cache, length)

        first = -1
        proposals = [-1] * self.draft_count
        if self.draft is None:
            self._forward(hidden)
        else:
            first, = self._greedy(hidden[:, -1:])
            max_tokens = request.seq_group_metadata_list[0].sampling_params.max_tokens
            if (max_tokens is None or max_tokens > self.width) and length + self.width <= self.max_model_len:
                self.draft.prefix(self.owner, 0, ids, hidden)
                proposals = self._propose(first)
        self._trace("prefill stage finished, waiting for draft feedback")
        first, *proposals = self._feedback([first, *proposals], self.width)
        self._trace("prefill draft feedback received")
        self.trace_remaining -= 1
        self.expected = (length, first)
        self.proposals = proposals if proposals[0] >= 0 else None
        return self._result(request, seq_id, first)

    def _restore_recurrence(self, conv, recurrent):
        slot = self.verify.slot
        for state, snapshot in zip(slot.cv + slot.rv, conv + recurrent):
            state.copy_(snapshot)

    def _commit_kv(self, key, past, keys, values):
        cache, cached_length = self.model.caches[key]
        if cached_length != past:
            raise RuntimeError("Qwen3.8 MTP cache position differs from scheduler")
        length = past + 1
        for index, key_states, value_states in zip(self.verify.full, keys, values):
            layer = cache.layers[index]
            layer.keys = key_states[:, :, :length]
            layer.values = value_states[:, :, :length]

        self.model.caches[key] = (cache, length)

    def _accepted_count(self, target):
        accepted = 0
        for proposal, verified in zip(self.proposals, target):
            if proposal != verified:
                break
            accepted += 1
        return accepted

    def _verify(self, request, seq_id, current, past, remaining):
        cache, cached_length = self.model.caches[self.owner]
        if cached_length != past:
            raise RuntimeError("Qwen3.8 MTP verifier position differs from scheduler")
        width = self.width
        ids = (torch.tensor([[current, *self.proposals]], device=self.device)
               if self.group.is_first_rank else None)
        hidden = self._hidden(ids)
        if self.pair_rope is None:
            positions = torch.arange(past, past + width, device=self.device).unsqueeze(0)
            cos, sin = self.model.rotary(hidden, positions)
        else:
            cos, sin = (rope[:, past:past + width] for rope in self.pair_rope)
        if not self.resident:
            self.verify.slot.load(0, cache)
            self.resident = True
        hidden, checkpoints, keys, values = self.verify.compute(
            hidden, cos, sin, [cache.layers[i].keys for i in self.verify.full],
            [cache.layers[i].values for i in self.verify.full],
        )

        target = [-1] * width
        proposals = [-1] * self.draft_count
        if self.draft is None:
            self._forward(hidden)
        else:
            target = self._greedy(hidden)
            accepted = self._accepted_count(target)
            self.draft.after(self.owner, hidden, target[:accepted])
            if remaining - accepted - 1 >= width and past + accepted + 1 + width <= self.max_model_len:
                proposals = self._propose(target[accepted])

        self._trace("verification stage finished, waiting for feedback")
        feedback = self._feedback([*target, *proposals], width + self.draft_count)
        self._trace("verification feedback received")
        self.trace_remaining -= 1
        target, proposals = feedback[:width], feedback[width:]
        accepted = self._accepted_count(target)
        self.attempted += 1
        self.accepted += accepted
        if accepted < self.draft_count:
            self._restore_recurrence(*checkpoints[accepted])
        if accepted:
            # Emit one token per vLLM step. A concurrent request or cancellation
            # can interrupt the prefix before all its verified positions are used.
            self.pending = VerifiedPrefix(target[:accepted + 1], checkpoints, keys, values)
        self._commit_kv(self.owner, past, keys, values)
        self.proposals = proposals if proposals[0] >= 0 else None
        if self.proposals is None:
            self._report()
        self.expected = (past + 1, target[0])
        return self._result(request, seq_id, target[0])
