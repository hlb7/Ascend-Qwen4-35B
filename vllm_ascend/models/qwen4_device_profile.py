"""Opt-in device profiling for a warmed Qwen4 verification step."""
from pathlib import Path
import json

import torch
import torch_npu.profiler as npu_profiler


def verify_profile(root, rank, position):
    output = Path(root) / f"rank-{rank}"
    output.mkdir(parents=True, exist_ok=True)
    config = npu_profiler._ExperimentalConfig(
        profiler_level=npu_profiler.ProfilerLevel.Level1,
        aic_metrics=npu_profiler.AiCMetrics.PipeUtilization,
        msprof_tx=True,
        export_type=npu_profiler.ExportType.Text,
    )
    return npu_profiler.profile(
        activities=[npu_profiler.ProfilerActivity.CPU, npu_profiler.ProfilerActivity.NPU],
        on_trace_ready=npu_profiler.tensorboard_trace_handler(str(output), worker_name=f"r{rank}-p{position}"),
        record_shapes=True,
        experimental_config=config,
    )


def dump_fx(root, rank, indices, graph, mode):
    output = Path(root) / f"rank-{rank}"
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for node in graph.graph.nodes:
        value = node.meta.get("example_value")
        stack = node.meta.get("stack_trace") or ""
        shape = [str(n) for n in value.shape] if isinstance(value, torch.Tensor) else None
        rows.append(dict(name=node.name, op=node.op, target=str(node.target), shape=shape,
                         modules=[str(v[0]) for v in node.meta.get("nn_module_stack", {}).values()],
                         source=[line.strip() for line in stack.splitlines() if "qwen4_" in line]))
    key = "-".join(map(str, indices))
    (output / f"fx-{mode}-{key}.json").write_text(json.dumps(rows, indent=2) + "\n")
