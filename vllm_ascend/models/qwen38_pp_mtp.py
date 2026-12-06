"""Greedy one-token MTP on the community Ascend v0 executor."""
import time
from uuid import uuid4

import torch
from transformers.cache_utils import DynamicCache
from vllm.distributed import get_pp_group


@torch.inference_mode()
def stage_step(worker, key, past, ids, verify):
    model = worker.model_runner.model
    group = get_pp_group()
    lm = model.model.language_model
    rank = group.rank_in_group
    device = worker.device
    positions = torch.arange(past, past + len(ids), device=device)[None]
    if group.is_first_rank:
        hidden = lm.embed_tokens(torch.tensor([ids], device=device))
    else:
        hidden = group.recv_tensor_dict(src=rank - 1)["hidden"].to(device)
    if verify:
        hidden, prefixes = model.verify_segment(key, hidden, positions)
        model.mtp_pending = prefixes
    else:
        cache = model.caches[key][0] if past else DynamicCache(config=model.config)
        hidden = model.forward_segment(hidden, positions, cache, past, past + len(ids))
        model.caches[key] = (cache, past + len(ids))
    if not group.is_last_rank:
        group.send_tensor_dict({"hidden": hidden.cpu()}, dst=rank + 1)
        return None
    logits = torch.nn.functional.linear(lm.norm(hidden), model.lm_head.weight)
    return logits[..., :model.config.vocab_size].argmax(-1)[0].tolist(), hidden.cpu().numpy()


def settle(worker, key, length):
    model = worker.model_runner.model
    model.commit_verified_prefix(key, model.mtp_pending, length)
    del model.mtp_pending


def release(worker, key):
    worker.model_runner.model.caches.pop(key, None)


def generate(executor, prompt, output_length, draft=None):
    """Run on a dedicated, idle TP1 v0 executor with all PP ranks active."""
    key = (uuid4().hex, 0)
    started = time.perf_counter()
    call = executor.collective_rpc
    accepted = proposed = 0

    def step(past, ids, verify=False):
        return call(stage_step, args=(key, past, ids, verify))[-1]

    try:
        predictions, hidden = step(0, prompt)
        first = time.perf_counter()
        output = [predictions[-1]]
        past = len(prompt)
        if draft:
            draft.kv = None
            if past > 1:
                draft.advance(hidden[:, :-1], prompt[1:], 0, predict=False)
        hidden = hidden[:, -1:]
        while len(output) < output_length:
            pending = output[-1]
            if not draft or output_length - len(output) == 1:
                predictions, hidden = step(past, [pending])
                output.append(predictions[-1])
                past += 1
                continue
            candidate = draft.advance(hidden, [pending], past - 1)
            predictions, hidden = step(past, [pending, candidate], True)
            match = candidate == predictions[0]
            consumed = 2 if match else 1
            call(settle, args=(key, consumed))
            proposed += 1
            accepted += int(match)
            output.extend(predictions[:consumed])
            if match and len(output) < output_length:
                draft.advance(hidden[:, :1], [candidate], past, predict=False)
            hidden = hidden[:, consumed - 1:consumed]
            past += consumed
        end = time.perf_counter()
        return dict(tokens=output, accepted=accepted, proposed=proposed,
                    ttft_ms=1000 * (first - started),
                    tpot_ms=1000 * (end - first) / (output_length - 1))
    finally:
        call(release, args=(key,))

