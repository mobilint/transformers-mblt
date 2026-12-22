from typing import Union, cast

import torch
import torch.nn as nn
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.models.auto.modeling_auto import AutoModel, AutoModelForCausalLM
from transformers.processing_utils import Unpack
from transformers.utils.generic import TransformersKwargs, logging

from ...utils.cache_utils import MobilintCache
from ...utils.embedding_utils import make_token_embedding
from ...utils.generation_utils import MobilintGenerationMixin
from ...utils.modeling_utils import MobilintModelMixin
from .configuration_cohere2 import MobilintCohere2Config

logger = logging.get_logger(__name__)

class MobilintCohere2ForCausalLM(MobilintModelMixin, MobilintGenerationMixin):
    _non_batch_copies = True  # batched forward runs through the shared dispatcher
    config: MobilintCohere2Config
    base_model_prefix = "model"

    def __init__(self, config: MobilintCohere2Config, *args, **kwargs):
        super().__init__(config, *args, **kwargs)
        
        self.embed_tokens = make_token_embedding(config)
        self.logit_scale = config.logit_scale
    
    def get_input_embeddings(self) -> nn.Module:
        return self.embed_tokens

    def forward(
        self,
        input_ids: Union[torch.LongTensor, None] = None,
        attention_mask: Union[torch.Tensor, None] = None,
        position_ids: Union[torch.LongTensor, None] = None,
        past_key_values: Union[MobilintCache, None] = None,
        inputs_embeds: Union[torch.FloatTensor, None] = None,
        labels: Union[torch.LongTensor, None] = None,
        use_cache: Union[bool, None] = None,
        output_attentions: Union[bool, None] = None,
        output_hidden_states: Union[bool, None] = None,
        cache_position: Union[torch.LongTensor, None] = None,
        logits_to_keep: Union[int, torch.Tensor] = 0,
        npu_prefill_chunk_size: Union[int, None] = None,
        count_npu_time: bool = False,
        **kwargs: Unpack[TransformersKwargs], # type: ignore
    ) -> CausalLMOutputWithPast:
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        
        if output_attentions:
            logger.warning("output_attentions is not supported.")

        if output_hidden_states:
            logger.warning("output_hidden_states is not supported.")

        logits, past_key_values = self._forward_text(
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
        logits = logits * self.logit_scale  # main diff from Llama

        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size, **kwargs)

        return CausalLMOutputWithPast(
            loss=loss,
            logits=cast(torch.FloatTensor, logits),
            past_key_values=past_key_values,
            hidden_states=None,
            attentions=None,
        )
        
AutoModel.register(MobilintCohere2Config, MobilintCohere2ForCausalLM)
AutoModelForCausalLM.register(MobilintCohere2Config, MobilintCohere2ForCausalLM)

