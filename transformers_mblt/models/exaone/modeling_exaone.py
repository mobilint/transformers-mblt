from typing import Optional, Tuple, Union, cast

import torch
import torch.nn as nn
from torch.nn import CrossEntropyLoss
from transformers.modeling_outputs import (
    CausalLMOutputWithPast,
)
from transformers.models.auto.modeling_auto import AutoModel, AutoModelForCausalLM
from transformers.utils.generic import logging

from ...utils.cache_utils import MobilintCache
from ...utils.generation_utils import MobilintGenerationMixin
from ...utils.modeling_utils import MobilintModelMixin
from .configuration_exaone import MobilintExaoneConfig

logger = logging.get_logger(__name__)

class MobilintExaoneForCausalLM(MobilintModelMixin, MobilintGenerationMixin):
    _non_batch_copies = True  # batched forward runs through the shared dispatcher
    config: MobilintExaoneConfig
    base_model_prefix = "transformer"

    def __init__(self, config: MobilintExaoneConfig, *args, **kwargs):
        super().__init__(config, *args, **kwargs)
        
        self.wte = nn.Embedding(config.vocab_size, config.hidden_size, self.config.pad_token_id)
    
    def get_input_embeddings(self) -> nn.Module:
        return self.wte

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        past_key_values: Optional[MobilintCache] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        logits_to_keep: Union[int, torch.Tensor] = 0,
        npu_prefill_chunk_size: Union[int, None] = None,
        count_npu_time: bool = False,
    ) -> Union[Tuple[Union[torch.Tensor, MobilintCache], ...], CausalLMOutputWithPast]:
        """Run the Exaone causal LM with HF-style ``logits_to_keep``.

        Performance: the default ``logits_to_keep=0`` (keep-all) matches HF but on
        last-only MXQ triggers a size-1 infer per input token. ``.generate()`` is
        safe (HF passes ``logits_to_keep=1``); manual ``.forward()`` callers doing
        perplexity eval / logit collection inherit this cost on last-only builds.
        """
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        use_cache = use_cache if use_cache is not None else self.config.use_cache
        return_dict = return_dict if return_dict is not None else self.config.return_dict
        
        if output_attentions:
            logger.warning("output_attentions is not supported.")

        if output_hidden_states:
            logger.warning("output_hidden_states is not supported.")

        lm_logits, past_key_values = self._forward_text(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
            cache_position=cache_position,
            logits_to_keep=logits_to_keep,
            npu_prefill_chunk_size=npu_prefill_chunk_size,
            count_npu_time=count_npu_time,
        )

        loss = None
        if labels is not None:
            lm_logits = lm_logits.to(torch.float32)

            # Shift so that tokens < n predict n
            shift_logits = lm_logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            # Flatten the tokens
            loss_fct = CrossEntropyLoss()
            loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))

            lm_logits = lm_logits.to(self.wte.weight.dtype)
            loss = loss.to(self.wte.weight.dtype)

        if not return_dict:
            model_output: tuple[MobilintCache] = tuple(v for v in [None, past_key_values, None, None] if v is not None)
            output = (lm_logits,) + model_output
            return ((loss,) + output) if loss is not None else output

        return CausalLMOutputWithPast(
            loss=loss,
            logits=cast(torch.FloatTensor, lm_logits),
            past_key_values=past_key_values,
            hidden_states=None,
            attentions=None,
        )

        
AutoModel.register(MobilintExaoneConfig, MobilintExaoneForCausalLM)
AutoModelForCausalLM.register(MobilintExaoneConfig, MobilintExaoneForCausalLM)
