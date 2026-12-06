#!/usr/bin/env bash
set -eo pipefail
repo=$(cd -- "$(dirname -- "$0")" && pwd)
: "${MODEL_DIR:?Set the local model directory}"
: "${CANN_SET_ENV:?Set the toolkit set_env.sh path}"
: "${ATB_SET_ENV:?Set the ATB set_env.sh path}"
: "${ASCEND_RT_VISIBLE_DEVICES:?Select four physical cards}"
source "$CANN_SET_ENV"
source "$ATB_SET_ENV"
export ASCEND_RT_VISIBLE_DEVICES VLLM_USE_V1=0 HF_HUB_OFFLINE=1 PP4_ACTIVE_WAIT=1 OMP_NUM_THREADS=1
export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$repo:$repo/core${PYTHONPATH:+:$PYTHONPATH}"
cd "$repo"
tokenizer_dir=${TOKENIZER_DIR:-"$MODEL_DIR/tokenizer-compat"}
test -d "$tokenizer_dir" || { echo "Set TOKENIZER_DIR to a compatible tokenizer directory." >&2; exit 1; }
export QWEN4_GROUPED_EXPERTS=1 QWEN4_FUSE_PROJECTIONS=1
export QWEN4_FIXED_LINEAR=1 QWEN4_FIXED_RMS=1 QWEN4_FIXED_GDN=1
export QWEN4_GDN_DECODE_GE=0 QWEN4_HYBRID_GE=1 QWEN4_PP_MTP=1 QWEN4_MTP_K=1
export QWEN4_GE_FOUR_TAP=1 QWEN4_GDN_PROJECTION_ND=extended VLLM_ENGINE_ITERATION_TIMEOUT_S=900
run_dir=$(mktemp -d)
export QWEN4_MTP_SWEEP_CONTROL="$run_dir/k1-selection"
printf '1 0 stack 0\n' > "$QWEN4_MTP_SWEEP_CONTROL"
"${PYTHON_BIN:-python3}" -c 'from ascend910a_extras.ops import grouped_matmul'
exec "${PYTHON_BIN:-python3}" -m vllm.entrypoints.cli.main serve "$MODEL_DIR" \
  --tokenizer "$tokenizer_dir" --served-model-name Qwen4-35B-A3B \
  --pipeline-parallel-size 4 --tensor-parallel-size 1 --dtype float16 --enforce-eager \
  --max-model-len 256 --max-num-batched-tokens 256 --max-num-seqs 1 --no-enable-prefix-caching \
  --gpu-memory-utilization 0.75 --host 127.0.0.1 --port "${PORT:-18440}"
