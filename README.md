# Ascend Qwen4-35B-A3B

Community vLLM-Ascend PP4 snapshot for Qwen4-35B-A3B with FP16 and MTP K=1. The source includes the vLLM core and Ascend plugin used in the test.

| TTFT | TPOT | Decode | Drafts accepted |
| --- | --- | --- | --- |
| 826.28 ms | 102.84 ms/token | 9.72 token/s | 263/297 |

Measured with one warmup, nine serial HTTP streaming requests and 64 output tokens per request. See [benchmark summary](benchmark-summary.json).

The Four-Tap experiment matched full logits on three 64-token requests and output text on all nine performance requests. The acceptance count changed from 264/297 to 263/297, and the deployment was rolled back to the validated version.

## Run on Ascend

Use an aarch64 Linux environment with a compatible Ascend driver, CANN and ATB. The test runtime used Python 3.11, Torch 2.5.1, torch-npu 2.5.1, Transformers 5.11.0 and NumPy 1.26.4. Set up the Python runtime and Ascend dependencies using matching versions. Use the vLLM core in core/ and the Ascend plugin in this checkout. See the [community build notes](https://github.com/shirwy/vllm-ascend-910a).

Install the aarch64 ascend910a_extras Python extension with its GroupedMatMulEx OPP. The tested environment used [shirwy/ascend-ops at eff5806](https://github.com/shirwy/ascend-ops/tree/eff5806ac4300267a7aef4215e85573cac6525e8) with local build adjustments. Set TOKENIZER_DIR if the compatible tokenizer is outside MODEL_DIR/tokenizer-compat.

    export CANN_SET_ENV=/path/to/ascend-toolkit/set_env.sh
    export ATB_SET_ENV=/path/to/atb/set_env.sh
    export MODEL_DIR=/path/to/model
    export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
    bash serve.sh

The launcher binds to localhost. Run the server on four available cards. The portable launcher has been checked for shell syntax. Its hardware execution is pending.

## Upstream

This snapshot includes [vLLM](https://github.com/vllm-project/vllm) and the [community Ascend fork](https://github.com/shirwy/vllm-ascend-910a). See [LICENSE](LICENSE) and [the vLLM core license](core/LICENSE).
