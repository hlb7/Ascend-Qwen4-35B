"""Qwen4 configuration adapter for the community Ascend runtime."""

from transformers import PretrainedConfig


class Qwen4TextConfig(PretrainedConfig):
    model_type = "qwen4_moe_text"

    def __init__(self, seed=1234, norm_topk_prob=True, **kwargs):
        super().__init__(**kwargs)
        self.seed = seed
        self.norm_topk_prob = norm_topk_prob


class Qwen4AscendConfig(PretrainedConfig):
    model_type = "qwen4_moe"
    sub_configs = {"text_config": Qwen4TextConfig}

    def __init__(self, text_config=None, **kwargs):
        super().__init__(**kwargs)
        if isinstance(text_config, Qwen4TextConfig):
            self.text_config = text_config
        else:
            self.text_config = Qwen4TextConfig(**(text_config or {}))
        layer_types = getattr(self.text_config, "layer_types", None)
        if layer_types is not None:
            block_types = {"full_attention": "attention", "linear_attention": "mamba"}
            self.layers_block_type = [block_types[layer_type] for layer_type in layer_types]
