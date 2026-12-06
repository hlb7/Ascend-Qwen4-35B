"""Greedy MTP for Qwen4 on the vLLM V0 pipeline."""
from collections import defaultdict
from copy import deepcopy
import json
import os
from pathlib import Path
import time

import torch
from torch import nn
from safetensors import safe_open

from vllm.logger import logger
from .qwen38_hybrid.pp_mtp import PPMTP
from .qwen4 import TextCache
from .qwen4_diff import VerificationTrace, clone_cache, compare_kv, compare_logits, compare_trace
from .qwen4_fixed_linear import install_fixed_linears
from .qwen4_text import (
    Qwen4MoeTextDecoderLayer, Qwen4MoeTextGatedResidual, Qwen4MoeTextRMSNorm,
    Qwen4MoeTextRotaryEmbedding, Qwen4MoeTextTopKRouter, fuse_qwen4_projections,
)


def attention_mask(sample, past, width):
    positions = torch.arange(past + width, device=sample.device)
    future = positions[None] > positions[past:, None]
    return sample.new_zeros((1, 1, width, past + width)).masked_fill_(
        future, torch.finfo(sample.dtype).min,
    )



class VerificationProfile:
    def __init__(self):
        self.ms = {}

    def start(self, device=True):
        if device:
            torch.npu.synchronize()
        return time.perf_counter_ns()

    def end(self, name, started, device=True):
        if device:
            torch.npu.synchronize()
        elapsed = (time.perf_counter_ns() - started) / 1e6
        self.ms[name] = self.ms.get(name, 0.0) + elapsed


class DraftHead(nn.Module):
    def __init__(self, config, model_path, device):
        super().__init__()
        draft = deepcopy(config)
        draft.layer_types = ["full_attention"]
        draft.ple_layer_ids = []
        draft.rope_parameters = dict(config.rope_parameters, rope_theta=config.mtp["rope_theta"])
        self.hidden_size = config.hidden_size
        self.hc_count = config.hc_count
        self.layers = nn.ModuleList([Qwen4MoeTextDecoderLayer(draft, 0)])
        self.fc_embedding = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.fc_hidden = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.pre_fc_norm_embedding = Qwen4MoeTextRMSNorm(self.hidden_size, eps=draft.rms_norm_eps)
        self.pre_fc_norm_hidden = Qwen4MoeTextRMSNorm(self.hidden_size * self.hc_count, eps=draft.rms_norm_eps)
        self.hyper_connection_mixer = Qwen4MoeTextGatedResidual(draft, use_combine=False)
        self.embeddings = nn.Embedding(config.vocab_size, self.hidden_size)
        self.rotary = Qwen4MoeTextRotaryEmbedding(draft)
        self.to(device=device, dtype=torch.float16).eval()
        self._load(Path(model_path))
        layer = self.layers[0]
        layer.mlp.experts.enable_grouped()
        for module in (layer.self_attn, layer.mlp.shared_expert):
            fuse_qwen4_projections(module, module.input_projections)
        install_fixed_linears(self, Qwen4MoeTextTopKRouter)

    def _load(self, root):
        index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
        by_shard = defaultdict(list)
        for name, parameter in self.named_parameters():
            key = "model.language_model.embed_tokens.weight" if name == "embeddings.weight" else f"mtp.{name}"
            by_shard[index[key]].append((key, parameter))
        for shard, items in by_shard.items():
            with safe_open(root / shard, framework="pt", device="cpu") as src:
                for key, parameter in items:
                    parameter.copy_(src.get_tensor(key))

    def forward(self, hidden, tokens, position, cache, predict=False):
        width = tokens.shape[1]
        history = cache.attention.get(0)
        past = history[0].shape[-2] if history is not None else 0
        if position != past + 1:
            raise RuntimeError("Qwen4 MTP draft position differs from its KV cache")
        embedding = self.fc_embedding(self.pre_fc_norm_embedding(self.embeddings(tokens)))
        hidden = self.pre_fc_norm_hidden(hidden).view(1, width, self.hc_count, self.hidden_size)
        x = (self.fc_hidden(hidden) + embedding.unsqueeze(-2)).flatten(-2)
        positions = torch.arange(position, position + width, device=x.device).view(1, 1, -1)
        rope = self.rotary(x, positions)
        x = self.layers[0](x, position_embeddings=rope,
                           attention_mask=attention_mask(x, past, width), cache=cache)
        return (x, self.hyper_connection_mixer(x)) if predict else x


class Qwen4PPMTP(PPMTP):
    """Reuse the PP transport and eligibility contract of the Qwen3.8 runner."""

    @torch.inference_mode()
    def __init__(self, model, model_path, max_model_len):
        self.model = model
        self.lm = model.model.language_model
        self.group = model.group
        self.device = next(self.lm.parameters()).device
        self.max_model_len = max_model_len
        self.head = DraftHead(model.config, model_path, self.device) if self.group.is_last_rank else None
        self.owner = self.expected = self.draft_cache = None
        self.proposals = []
        self.pending = []
        self.accepted = self.attempted = self.rounds = 0
        self.draft_count = int(os.getenv("QWEN4_MTP_K", "1"))
        control = os.getenv("QWEN4_MTP_SWEEP_CONTROL")
        self.control = Path(control) if control else None
        self.trace_requests = int(os.getenv("QWEN4_MTP_TRACE_REQUESTS", "0"))
        self.trace_owner = False
        self.batch_attention = os.getenv("QWEN4_MTP_BATCH_ATTENTION") == "1"
        self.profile_remaining = 0
        self.split_attention = False
        self.stack_outputs = False
        replay = os.getenv("QWEN4_MTP_REPLAY_DIR")
        self.replay_dir = Path(replay) if replay else None
        self.replay_label = None
        self.replay_logits = []
        self.diff_position = None
        self.prompt_length = None
        self.device_profile_dir = os.getenv("QWEN4_DEVICE_PROFILE_DIR")
        self.device_profile_next = False

    def _report(self):
        if self.head is not None and self.attempted:
            logger.info("Qwen4 MTP K=%s accepted %s/%s draft tokens across %s rounds",
                        self.draft_count, self.accepted, self.attempted, self.rounds)
        if self.replay_label is not None and self.replay_logits:
            path = self.replay_dir / f"{self.replay_label}.pt"
            temporary = path.with_suffix(".tmp")
            torch.save(torch.cat(self.replay_logits), temporary)
            temporary.replace(path)
        self.replay_label = None
        self.replay_logits.clear()
        self.accepted = self.attempted = self.rounds = 0

    def reset(self):
        self._report()
        self.owner = self.expected = self.draft_cache = None
        self.proposals.clear()
        self.pending.clear()

    def _select_draft_count(self):
        if self.control is not None:
            options = self.control.read_text().split()
            selection, trace = options[:2]
            self.draft_count = int(selection)
            self.trace_owner = bool(int(trace))
            if len(options) >= 3:
                self.batch_attention = options[2] == "batch"
                self.split_attention = options[2] in ("split", "stack")
                self.stack_outputs = options[2] == "stack"
            self.profile_remaining = int(options[3]) if len(options) >= 4 else 0
            if self.replay_dir is not None and self.head is not None and len(options) >= 5:
                label = int(options[4])
                if label >= 0:
                    self.replay_label = str(label)
            self.diff_position = int(options[5]) if len(options) >= 6 and int(options[5]) >= 0 else None
            self.device_profile_next = self.device_profile_dir is not None and len(options) >= 7 and options[6] == "profile"
        else:
            self.trace_owner = self.trace_requests > 0
            self.trace_requests = max(self.trace_requests - 1, 0)
        if not 1 <= self.draft_count <= 7:
            raise ValueError("Qwen4 MTP requires a draft count between 1 and 7")

    def _result(self, request, seq_id, token):
        if self.head is not None and self.trace_owner:
            logger.info("Qwen4 MTP emitted %s token %s",
                        request.seq_group_metadata_list[0].request_id, token)
        return super()._result(request, seq_id, token)

    def _ids(self, tokens):
        return torch.tensor([tokens], dtype=torch.long, device=self.device)

    def _embed(self, tokens):
        if self.group.is_first_rank:
            return self.lm.embed_tokens(self._ids(tokens)).repeat(1, 1, self.model.config.hc_count)
        return self.group.recv_tensor_dict()["hidden"].to(self.device)

    def _stage(self, hidden, cache, past, tokens):
        width = hidden.shape[1]
        positions = torch.arange(past, past + width, device=self.device).view(1, 1, -1)
        rope = self.model.rotary(hidden, positions)
        ids = self._ids(tokens) if self.group.is_first_rank else None
        if width == 1 and past and self.model.hybrid_stage is not None:
            return self.model.hybrid_stage.run(hidden.contiguous(), rope, cache, ids)
        mask = attention_mask(hidden, past, width)
        for layer in self.lm.layers.values():
            hidden = layer(hidden, position_embeddings=rope, attention_mask=mask,
                           cache=cache, ple_input_ids=ids)
        return hidden

    def _target_logits(self, hidden):
        return self.model.logits_processor(
            self.model.lm_head, self.lm.hyper_connection_mixer(hidden).squeeze(0),
        )

    def _target_token(self, hidden):
        logits = self._target_logits(hidden)
        if self.replay_label is not None:
            self.replay_logits.append(logits.detach().cpu())
        return int(logits.argmax(dim=-1).item())

    def _propose(self, hidden, token, position):
        speculative = TextCache()
        speculative.attention = self.draft_cache.attention.copy()
        proposals = []
        for offset in range(self.draft_count):
            hidden, mixed = self.head(hidden, self._ids([token]), position + offset,
                                      speculative, predict=True)
            token = int(self.model.logits_processor(self.model.lm_head, mixed.squeeze(0)).argmax().item())
            proposals.append(token)
            if offset == 0:
                # The first draft step consumed the current, already verified token.
                self.draft_cache.attention = speculative.attention.copy()
        return proposals

    def _remaining(self, data, params):
        remaining = self.max_model_len - len(data.get_token_ids())
        if params.max_tokens is not None:
            remaining = min(remaining, params.max_tokens - data.get_output_len())
        return remaining

    @torch.inference_mode()
    def execute(self, request):
        if request is None:
            return None
        finished = set(request.finished_requests_ids or ())
        for key in list(self.model.caches):
            if key[0] in finished:
                del self.model.caches[key]
        if self.owner is not None and self.owner[0] in finished:
            self.reset()
        if not self.eligible(request):
            self.reset()
            return None
        metadata = request.seq_group_metadata_list[0]
        seq_id, data = next(iter(metadata.seq_data.items()))
        key = (metadata.request_id, seq_id)
        tokens = data.get_token_ids()
        length = len(tokens)
        params = metadata.sampling_params
        if metadata.is_prompt:
            self.reset()
            if (data.get_num_computed_tokens() == 0 and metadata.token_chunk_size == length
                    and 1 < length <= 128 and length + 1 < self.max_model_len):
                self._select_draft_count()
                if self._remaining(data, params) >= self.draft_count + 2:
                    self.model.hybrid_stage.prepare_verification(
                        self.draft_count + 1, stack_outputs=self.stack_outputs,
                    )
                    self.owner = key
                    return self._prefill(request, seq_id, tokens)
            return None
        if key != self.owner or self.expected != (length - 1, tokens[-1]):
            self.reset()
            return None
        remaining = self._remaining(data, params)
        if self.pending:
            token, cache = self.pending.pop(0)
            self.model.caches[key] = (cache, length)
            self.expected = (length, token)
            if remaining == 1:
                self._report()
            return self._result(request, seq_id, token)
        if self.proposals and remaining >= self.draft_count + 1:
            return self._verify(request, seq_id, tokens[-1], length - 1, remaining)
        return self._finish_token(request, seq_id, tokens[-1], length - 1, remaining)

    def _finish_token(self, request, seq_id, current, past, remaining):
        cache, cached_length = self.model.caches[self.owner]
        if cached_length != past:
            raise RuntimeError("Qwen4 MTP final token cache position differs from scheduler")
        hidden = self._stage(self._embed([current]), cache, past, [current])
        token = -1
        if self.head is None:
            self._forward(hidden)
        else:
            token = self._target_token(hidden)
        token, = self._feedback([token], 1)
        self.model.caches[self.owner] = (cache, past + 1)
        self.expected = (past + 1, token)
        if remaining == 1:
            self._report()
        return self._result(request, seq_id, token)

    def _prefill(self, request, seq_id, tokens):
        cache = TextCache()
        length = len(tokens)
        self.prompt_length = length
        hidden = self._stage(self._embed(tokens), cache, 0, tokens)
        self.model.caches[self.owner] = (cache, length)
        feedback = [-1] * (1 + self.draft_count)
        if self.head is None:
            self._forward(hidden)
        else:
            first = self._target_token(hidden[:, -1:])
            self.draft_cache = TextCache()
            self.head(hidden[:, :-1], self._ids(tokens[1:]), 1, self.draft_cache)
            feedback = [first, *self._propose(hidden[:, -1:], first, length)]
        first, *self.proposals = self._feedback(feedback, len(feedback))
        self.expected = (length, first)
        return self._result(request, seq_id, first)

    def _verify(self, request, seq_id, current, past, remaining):
        cache, cached_length = self.model.caches[self.owner]
        if cached_length != past:
            raise RuntimeError("Qwen4 MTP verification cache position differs from scheduler")
        profile = VerificationProfile() if self.profile_remaining > 0 else None
        if profile:
            self.profile_remaining -= 1
            total_started = profile.start(device=False)
        tokens = [current, *self.proposals]
        width = len(tokens)
        first_output = past - self.prompt_length + 2
        compare = self.diff_position is not None and (
            self.diff_position == 0 or abs(first_output - self.diff_position) <= 2
        )
        shadow = None
        if compare and not self.group.is_first_rank:
            packet = self.group.recv_tensor_dict()
            hidden = packet["hidden"].to(self.device)
            shadow = packet["shadow"].to(self.device)
        elif profile and not self.group.is_first_rank:
            mark = profile.start(device=False)
            packet = self.group.recv_tensor_dict()["hidden"]
            profile.end("hidden_recv_wait_inclusive", mark, device=False)
            mark = profile.start()
            hidden = packet.to(self.device)
            profile.end("hidden_h2d", mark)
        else:
            hidden = self._embed(tokens)
        positions = torch.arange(past, past + width, device=self.device).view(1, 1, -1)
        rope = self.model.rotary(hidden, positions)
        ids = self._ids(tokens) if self.group.is_first_rank else None
        stage = self.model.hybrid_stage
        if compare:
            before = clone_cache(cache)
            if shadow is None:
                shadow = hidden.clone()
            serial_trace, batch_trace = VerificationTrace(), VerificationTrace()
            hidden, checkpoints = stage.verify(
                hidden, rope, cache, ids, trace=serial_trace, split_attention=self.split_attention,
            )
            shadow, alternate = stage.verify(
                shadow, rope, before, ids, trace=batch_trace, split_attention=self.split_attention,
                stack_outputs=self.stack_outputs,
            )
            states_exact = all(
                left.keys() == right.keys() and all(torch.equal(value, right[key]) for key, value in left.items())
                for a, b in zip(checkpoints, alternate)
                for left, right in ((a.conv, b.conv), (a.recurrent, b.recurrent))
            )
            detail = dict(output=first_output, past=past, inputs=tokens,
                          layers=compare_trace(serial_trace, batch_trace),
                          kv=compare_kv(checkpoints, alternate, past), states_exact=states_exact)
            if self.group.is_last_rank:
                detail["logits"] = [
                    compare_logits(self._target_logits(hidden[:, offset:offset + 1]),
                                   self._target_logits(shadow[:, offset:offset + 1]))
                    for offset in range(width)
                ]
            path = self.replay_dir / f"diff-{first_output}-{self.group.rank_in_group}.json"
            path.write_text(json.dumps(detail, indent=2) + "\n")
        elif self.device_profile_next:
            from .qwen4_device_profile import verify_profile

            self.device_profile_next = False
            torch.npu.synchronize()
            with verify_profile(self.device_profile_dir, self.group.rank_in_group, past):
                with torch.profiler.record_function(f"qwen4/verification/{past}"):
                    hidden, checkpoints = stage.verify(
                        hidden, rope, cache, ids, split_attention=self.split_attention,
                        device_profile=True, stack_outputs=self.stack_outputs,
                    )
                torch.npu.synchronize()
        else:
            hidden, checkpoints = stage.verify(
                hidden, rope, cache, ids, batch_attention=self.batch_attention, profile=profile,
                split_attention=self.split_attention, stack_outputs=self.stack_outputs,
            )

        feedback = [-1] * (width + self.draft_count)
        if self.head is None:
            if compare:
                self.group.send_tensor_dict({"hidden": hidden.cpu().contiguous(),
                                             "shadow": shadow.cpu().contiguous()})
            elif profile:
                mark = profile.start()
                payload = hidden.cpu().contiguous()
                profile.end("hidden_d2h", mark)
                mark = profile.start(device=False)
                self.group.send_tensor_dict({"hidden": payload})
                profile.end("hidden_send", mark, device=False)
            else:
                self._forward(hidden)
        else:
            target = []
            for pos in range(width):
                mark = profile.start() if profile else None
                token = self._target_token(hidden[:, pos:pos + 1])
                if profile:
                    profile.end(f"target_position_{pos}", mark)
                target.append(token)
                if pos == self.draft_count or token != self.proposals[pos]:
                    break
            accepted = len(target) - 1
            if accepted:
                mark = profile.start() if profile else None
                self.head(hidden[:, :accepted], self._ids(target[:accepted]), past + 1,
                          self.draft_cache)
                if profile:
                    profile.end("draft_accepted", mark)
            next_proposals = []
            if remaining - len(target) >= width:
                mark = profile.start() if profile else None
                next_proposals = self._propose(hidden[:, accepted:accepted + 1], target[-1],
                                               past + len(target))
                if profile:
                    profile.end("draft_propose", mark)
            feedback[:len(target)] = target
            feedback[width:width + len(next_proposals)] = next_proposals
        mark = profile.start(device=False) if profile else None
        feedback = self._feedback(feedback, len(feedback))
        if profile:
            profile.end("feedback_wait_inclusive", mark, device=False)
            profile.end("round_wall_including_wait", total_started, device=False)
            logger.info("Qwen4 profile rank=%d batch=%s pos=%d %s", self.group.rank_in_group,
                        self.batch_attention, past, json.dumps(profile.ms, separators=(",", ":")))
        target = [token for token in feedback[:width] if token >= 0]
        self.accepted += len(target) - 1
        self.attempted += self.draft_count
        self.rounds += 1
        self.model.caches[self.owner] = (checkpoints[0], past + 1)
        self.pending = list(zip(target[1:], checkpoints[1:len(target)]))
        self.expected = (past + 1, target[0])
        self.proposals = [token for token in feedback[width:] if token >= 0]
        return self._result(request, seq_id, target[0])
