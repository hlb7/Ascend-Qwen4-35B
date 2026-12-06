"""Diagnostic-only comparison of both K=1 verification paths."""
import torch


def clone_cache(cache):
    other = type(cache)()
    other.conv = {key: value.clone() for key, value in cache.conv.items()}
    other.recurrent = {key: value.clone() for key, value in cache.recurrent.items()}
    other.attention = {key: tuple(value.clone() for value in pair)
                       for key, pair in cache.attention.items()}
    return other


class VerificationTrace:
    def __init__(self):
        self.rows = {}

    def record(self, name, tensor, axis=1):
        self.rows.setdefault(name, []).extend(
            value.detach().cpu() for value in tensor.unbind(axis)
        )

    def attention(self, index, module, hidden, rope, cache, mask=None, split_core=False):
        def capture(name, tensor, axis=1):
            self.record(f"layer_{index}.{name}", tensor, axis)

        def router(_module, _inputs, output):
            for name, value in zip(("router_logits", "router_weights", "router_ids"), output):
                capture(name, value, 0)

        hook = module.mlp.gate.register_forward_hook(router)
        try:
            capture("input", hidden)
            hidden = module(hidden, position_embeddings=rope, attention_mask=mask,
                            cache=cache, attention_trace=capture, split_core=split_core)
            capture("output", hidden)
            return hidden
        finally:
            hook.remove()


def compare_trace(serial, batch):
    if serial.rows.keys() != batch.rows.keys():
        raise ValueError("Verification traces do not have the same checkpoints")
    result = {}
    for key, old in serial.rows.items():
        new = batch.rows[key]
        if len(old) != len(new):
            raise ValueError(f"{key} has different token counts")
        changes = []
        for a, b in zip(old, new):
            masked_tail = None
            if a.shape != b.shape and key.endswith((".scores", ".softmax")):
                if a.shape[:-1] != b.shape[:-1] or b.shape[-1] != a.shape[-1] + 1:
                    raise ValueError(f"Unexpected score shapes at {key}")
                if key.endswith(".softmax"):
                    masked_tail = b[..., -1].abs().max().item()
                b = b[..., :a.shape[-1]]
            if a.shape != b.shape:
                raise ValueError(f"{key} has mismatched shapes {a.shape}, {b.shape}")
            stats = dict(maxdiff=(a.float() - b.float()).abs().max().item(),
                         different=int((a != b).sum().item()), values=a.numel())
            if masked_tail is not None:
                stats["future_weight"] = masked_tail
            changes.append(stats)
        result[key] = changes
    return result


def compare_kv(serial, batch, prefix):
    return [
        {str(index): {
            "lengths": [old[0].shape[-2], b.attention[index][0].shape[-2]],
            "old_prefix_equal": [
                torch.equal(x[..., :prefix, :], y[..., :prefix, :])
                for x, y in zip(old, b.attention[index])
            ],
            "new_maxdiff": [
                (x[..., prefix:, :].float() - y[..., prefix:, :].float()).abs().max().item()
                for x, y in zip(old, b.attention[index])
            ],
        } for index, old in a.attention.items()}
        for a, b in zip(serial, batch)
    ]


def compare_logits(serial, batch):
    vectors = [tensor.float().flatten().cpu() for tensor in (serial, batch)]
    result = []
    for logits in vectors:
        scores, ids = logits.topk(2)
        result.append(dict(ids=ids.tolist(), scores=scores.tolist(),
                           margin=(scores[0] - scores[1]).item(),
                           fork_scores={str(token): logits[token].item() for token in (97149, 103910)}))
    return dict(serial=result[0], batch=result[1], maxdiff=(vectors[0] - vectors[1]).abs().max().item())
