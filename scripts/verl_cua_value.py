"""Qwen3-VL critic for verl's native Hugging Face token-classification loader."""
from torch import nn
from transformers import AutoModelForTokenClassification, Qwen3VLConfig, Qwen3VLModel
from transformers.modeling_outputs import TokenClassifierOutput
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLPreTrainedModel


class Qwen3VLForTokenValue(Qwen3VLPreTrainedModel):
    config_class = Qwen3VLConfig

    def __init__(self, config):
        super().__init__(config)
        self.model = Qwen3VLModel(config)
        self.score = nn.Linear(config.text_config.hidden_size, 1, bias=False)
        self.post_init()
        self.model.visual.requires_grad_(False)

    def forward(self, input_ids=None, **kwargs):
        hidden = self.model(input_ids=input_ids, **kwargs)[0]
        return TokenClassifierOutput(logits=self.score(hidden))


AutoModelForTokenClassification.register(Qwen3VLConfig, Qwen3VLForTokenValue, exist_ok=True)
