"""Mobilint Gemma 4 language model: host-side embeddings around one language MXQ.

The MXQ (qbcompiler ``--part language``) runs the text decoder and the LM head. It takes two inputs per token:

- the token embeddings, shape ``(1, S, hidden_size)``;
- the per-layer embeddings (PLE), layer-major ``(num_hidden_layers, S, hidden_size_per_layer_input)``.

Releases store both tables already multiplied by upstream's ``sqrt(hidden_size)`` and
``sqrt(hidden_size_per_layer_input)``, the way rotations are folded into the tables of other releases, so the host
only looks rows up. The projection of the token embeddings into the per-layer stream, its sum with the PLE, RoPE and
the sliding-window masks are inside the MXQ. The MXQ returns raw LM-head logits; ``final_logit_softcapping`` is
applied here.
"""

from typing import Any, Optional, Union, cast

import numpy as np
import torch
import torch.nn as nn
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.models.auto.modeling_auto import AutoModel, AutoModelForCausalLM
from transformers.utils.generic import logging

from ...utils.cache_utils import MobilintCache
from ...utils.generation_utils import MobilintGenerationMixin, with_mobilint_generation_signature
from ...utils.modeling_utils import MobilintModelMixin
from .configuration_gemma4 import MobilintGemma4TextConfig

logger = logging.get_logger(__name__)


class MobilintGemma4ForCausalLM(MobilintModelMixin, MobilintGenerationMixin):
    """Gemma 4 text generation on one language MXQ.

    ``embed_tokens`` and ``embed_tokens_per_layer`` hold the scaled tables under the upstream names. The per-layer
    table is ``vocab_size_per_layer_input x (num_hidden_layers * hidden_size_per_layer_input)`` (4.7 GB in bfloat16
    for E2B), so releases keep ``"dtype": "bfloat16"``.
    """

    config: MobilintGemma4TextConfig
    config_class = MobilintGemma4TextConfig
    base_model_prefix = "model"
    _non_batch_copies = True  # batched forward runs through the shared dispatcher

    def __init__(self, config: MobilintGemma4TextConfig, *args, **kwargs):
        if not config.hidden_size_per_layer_input:
            raise ValueError(
                "MobilintGemma4ForCausalLM needs per-layer embeddings (hidden_size_per_layer_input > 0); the language "
                "MXQ of a Gemma 4 model without them takes one input and is not supported by this class."
            )
        super().__init__(config, *args, **kwargs)

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        # The table is always loaded from the checkpoint. Building it from an uninitialized tensor skips
        # nn.Embedding's random initialization, which would touch every one of its billions of values.
        self.embed_tokens_per_layer = nn.Embedding(
            config.vocab_size_per_layer_input,
            self.num_ple_layers * self.ple_size,
            _weight=torch.empty(config.vocab_size_per_layer_input, self.num_ple_layers * self.ple_size),
        )

    # `launch` runs inside `__init__` before the embedding tables exist, so these read the config.
    @property
    def num_ple_layers(self) -> int:
        return int(self.config.num_hidden_layers)

    @property
    def ple_size(self) -> int:
        return int(self.config.hidden_size_per_layer_input)

    def launch(self) -> None:
        super().launch()
        if getattr(self.npu_backend, "mxq_models", None):
            self._check_mxq_inputs()

    def _check_mxq_inputs(self) -> None:
        """Refuse an MXQ whose inputs are not ``(1, S, hidden_size)`` and ``(layers, S, ple)``."""
        shapes = [tuple(int(d) for d in shape) for shape in self.npu_backend.mxq_models[0].get_model_input_shape()]
        hidden_size = int(self.config.hidden_size)
        if (
            len(shapes) != 2
            or len(shapes[0]) != 3
            or (shapes[0][0], shapes[0][-1]) != (1, hidden_size)
            or len(shapes[1]) != 3
            or (shapes[1][0], shapes[1][-1]) != (self.num_ple_layers, self.ple_size)
        ):
            raise ValueError(
                f"{getattr(self.config, 'mxq_path', None)}: a Gemma 4 language MXQ takes the token embeddings "
                f"(1, S, {hidden_size}) and the layer-major per-layer embeddings ({self.num_ple_layers}, S, "
                f"{self.ple_size}); got inputs {shapes}. Compile the language model with qbcompiler `--part language` "
                "and the default per-layer layout."
            )

    def get_input_embeddings(self) -> nn.Module:
        return self.embed_tokens

    def embed_input_ids(self, input_ids: torch.LongTensor) -> torch.Tensor:
        """Token embeddings ``(batch, seq, hidden_size)`` in float32, as the MXQ's first input expects."""
        return self.embed_tokens(input_ids).to(torch.float32)

    def get_per_layer_inputs(self, input_ids: torch.LongTensor) -> torch.Tensor:
        """Per-layer embeddings ``(batch, seq, num_hidden_layers, hidden_size_per_layer_input)`` in float32.

        Same values as upstream ``Gemma4TextModel.get_per_layer_inputs``. For a multimodal prompt, replace the image
        and audio placeholder ids with ``pad_token_id`` first, as upstream ``Gemma4Model`` does.
        """
        rows = self.embed_tokens_per_layer(input_ids).to(torch.float32)
        return rows.reshape(*input_ids.shape, self.num_ple_layers, self.ple_size)

    @with_mobilint_generation_signature(MobilintGenerationMixin.prepare_inputs_for_generation)
    def prepare_inputs_for_generation(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        """Drop ``per_layer_inputs`` once ``generate`` feeds token ids: they belong to the prompt's embeddings."""
        model_inputs = super().prepare_inputs_for_generation(*args, **kwargs)
        if model_inputs.get("input_ids") is not None:
            model_inputs.pop("per_layer_inputs", None)
        return model_inputs

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[MobilintCache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        logits_to_keep: Union[int, torch.Tensor] = 0,
        per_layer_inputs: Optional[torch.Tensor] = None,
        npu_prefill_chunk_size: Optional[int] = None,
        count_npu_time: bool = False,
        **kwargs: Any,
    ) -> CausalLMOutputWithPast:
        """Run the language MXQ.

        Args:
            inputs_embeds: Token embeddings (see :meth:`embed_input_ids`). Needs ``per_layer_inputs``: unlike
                upstream, the token ids are not recovered from the embeddings.
            per_layer_inputs: Per-layer embeddings (see :meth:`get_per_layer_inputs`), shape
                ``(batch, seq, num_hidden_layers, hidden_size_per_layer_input)`` or flattened over the last two axes.
                Only with ``inputs_embeds``.
            position_ids: Unused. Positions come from the KV slot, because RoPE is inside the MXQ.
        """
        del position_ids
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if input_ids is not None:
            if per_layer_inputs is not None:
                raise ValueError("You cannot specify per_layer_inputs if input_ids is provided")
            inputs_embeds = self.embed_input_ids(input_ids)
            per_layer_inputs = self.get_per_layer_inputs(input_ids)
        elif per_layer_inputs is None:
            raise ValueError(
                "inputs_embeds needs per_layer_inputs: compute them with get_per_layer_inputs(input_ids), using "
                "pad_token_id at the positions whose embeddings were replaced."
            )
        assert inputs_embeds is not None and per_layer_inputs is not None
        # Inference only: the MXQ takes NumPy arrays, so nothing here is differentiable.
        inputs_embeds, per_layer_inputs = inputs_embeds.detach(), per_layer_inputs.detach()
        per_layer_inputs = per_layer_inputs.reshape(*inputs_embeds.shape[:2], self.num_ple_layers, self.ple_size)

        effective_attention_mask = self.resolve_batched_attention_mask(inputs_embeds, attention_mask)
        if effective_attention_mask is None:
            # The single-row path runs one sequence and feeds every token of it to the MXQ.
            if inputs_embeds.shape[0] != 1:
                raise ValueError(
                    f"Got a batch of {inputs_embeds.shape[0]} sequences on a model loaded with max_batch_size=1. "
                    "Load the model with max_batch_size >= the batch size."
                )
            if attention_mask is not None and not bool(attention_mask[:, -inputs_embeds.shape[1] :].bool().all()):
                # A padded token would take a KV slot and a position.
                raise ValueError("A padded attention_mask needs max_batch_size > 1; pass the prompt without padding.")
        if use_cache and past_key_values is None:
            past_key_values = self._get_cache("", max(1, int(self.config.max_batch_size)), 0)
        if cache_position is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position = cast(
                torch.LongTensor,
                torch.arange(past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1], device=inputs_embeds.device),
            )

        # Each row's per-layer embeddings, without the padding the batched path drops from ``inputs_embeds``.
        rows = range(inputs_embeds.shape[0])
        if effective_attention_mask is not None and effective_attention_mask.shape == inputs_embeds.shape[:-1]:
            keep = effective_attention_mask.bool()
            per_layer_by_row = [per_layer_inputs[i, keep[i]] for i in rows]
        else:
            per_layer_by_row = [per_layer_inputs[i] for i in rows]

        def _pack_per_layer_inputs(
            *, chunk_start: int, sequence_lengths_chunks: list[int], cache_ids: list[int]
        ) -> list[np.ndarray]:
            chunks = [
                per_layer_by_row[row][chunk_start : chunk_start + length].transpose(0, 1)  # (layers, length, ple)
                for row, length in zip(cache_ids, sequence_lengths_chunks)
            ]
            return [np.ascontiguousarray(torch.cat(chunks, dim=1).to(torch.float32).cpu().numpy())]

        logits = self.llm_forward(
            inputs_embeds,
            past_key_values,
            cache_position,
            npu_prefill_chunk_size,
            count_npu_time=count_npu_time,
            attention_mask=effective_attention_mask,
            logits_to_keep=logits_to_keep,
            pack_extra_inputs=_pack_per_layer_inputs,
        )
        # The single-row path returns the MXQ's own rank; give every caller (batch, positions, vocab).
        logits = logits.reshape(inputs_embeds.shape[0], -1, logits.shape[-1])
        softcap = self.config.final_logit_softcapping
        if softcap is not None:
            # Padded rows of a batch are -inf and must stay so: tanh would turn them into -softcap.
            logits = torch.where(torch.isfinite(logits), torch.tanh(logits / softcap) * softcap, logits)

        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size, **kwargs)
        return CausalLMOutputWithPast(
            loss=loss, logits=cast(torch.FloatTensor, logits), past_key_values=past_key_values
        )


AutoModel.register(MobilintGemma4TextConfig, MobilintGemma4ForCausalLM)
AutoModelForCausalLM.register(MobilintGemma4TextConfig, MobilintGemma4ForCausalLM)
