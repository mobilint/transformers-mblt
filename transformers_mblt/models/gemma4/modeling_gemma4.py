"""Mobilint Gemma 4 language model: host-side embeddings around one language MXQ.

The MXQ (qbcompiler ``--part language``) runs the text decoder and the LM head. It takes two inputs per token:

- the token embeddings times ``sqrt(hidden_size)``, shape ``(1, S, hidden_size)``;
- the per-layer embeddings (PLE) times ``sqrt(hidden_size_per_layer_input)``, either layer-major
  ``(num_hidden_layers, S, hidden_size_per_layer_input)`` (the default "header" layout) or flat
  ``(1, S, num_hidden_layers * hidden_size_per_layer_input)`` (qbcompiler ``--ple-layout stock``).

The projection of the token embeddings into the per-layer stream, its sum with the PLE, RoPE and the sliding-window
masks are inside the MXQ. The MXQ returns raw LM-head logits; ``final_logit_softcapping`` is applied here.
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

    ``embed_tokens`` and ``embed_tokens_per_layer`` hold the checkpoint's unscaled tables under the upstream names.
    The per-layer table is ``vocab_size_per_layer_input x (num_hidden_layers * hidden_size_per_layer_input)``
    (4.7 GB in bfloat16 for E2B), so releases keep ``"dtype": "bfloat16"``; rows are scaled in float32 after the
    lookup, which is exact for a bfloat16 table.
    """

    config: MobilintGemma4TextConfig
    config_class = MobilintGemma4TextConfig
    base_model_prefix = "model"
    _non_batch_copies = True  # batched forward runs through the shared dispatcher
    # PLE input layout of the launched MXQ; read lazily, see `_uses_header_ple_layout`.
    _ple_header_layout: Optional[bool] = None

    def __init__(self, config: MobilintGemma4TextConfig, *args, **kwargs):
        if not config.hidden_size_per_layer_input:
            raise ValueError(
                "MobilintGemma4ForCausalLM needs per-layer embeddings (hidden_size_per_layer_input > 0); the language "
                "MXQ of a Gemma 4 model without them takes one input and is not supported by this class."
            )
        super().__init__(config, *args, **kwargs)

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.embed_scale = float(config.hidden_size) ** 0.5

        # The table is always loaded from the checkpoint. Building it from an uninitialized tensor skips
        # nn.Embedding's random initialization, which would touch every one of its billions of values.
        self.embed_tokens_per_layer = nn.Embedding(
            config.vocab_size_per_layer_input,
            self.num_ple_layers * self.ple_size,
            _weight=torch.empty(config.vocab_size_per_layer_input, self.num_ple_layers * self.ple_size),
        )
        self.ple_scale = float(self.ple_size) ** 0.5

    # `launch` runs inside `__init__` before the embedding tables exist, so these read the config.
    @property
    def num_ple_layers(self) -> int:
        return int(self.config.num_hidden_layers)

    @property
    def ple_size(self) -> int:
        return int(self.config.hidden_size_per_layer_input)

    def launch(self) -> None:
        super().launch()
        self._ple_header_layout = None
        if getattr(self.npu_backend, "mxq_models", None):
            self._uses_header_ple_layout()

    def _uses_header_ple_layout(self) -> bool:
        """Read the PLE input layout off the launched MXQ: layer-major "header" (``True``) or flat (``False``)."""
        if self._ple_header_layout is not None:
            return self._ple_header_layout

        mxq_model = self.npu_backend.mxq_models[0]
        shapes = [tuple(int(d) for d in shape) for shape in mxq_model.get_model_input_shape()]
        hidden_size = int(self.config.hidden_size)
        mxq_path = getattr(self.config, "mxq_path", None)
        if len(shapes) != 2 or shapes[0][-1] != hidden_size:
            raise ValueError(
                f"{mxq_path}: a Gemma 4 language MXQ takes the token embeddings (width {hidden_size}) and then the "
                f"per-layer embeddings; got inputs {shapes}. Compile the language model with qbcompiler "
                "`--part language`."
            )
        ple_shape = shapes[1]
        if ple_shape[-1] == self.ple_size and self.num_ple_layers in ple_shape[:-2]:
            self._ple_header_layout = True
        elif ple_shape[-1] == self.num_ple_layers * self.ple_size:
            self._ple_header_layout = False
        else:
            raise ValueError(
                f"{mxq_path}: per-layer input {ple_shape} is neither ({self.num_ple_layers}, S, {self.ple_size}) nor "
                f"(1, S, {self.num_ple_layers * self.ple_size}). The MXQ does not match this config's "
                "num_hidden_layers / hidden_size_per_layer_input."
            )
        return self._ple_header_layout

    def get_input_embeddings(self) -> nn.Module:
        return self.embed_tokens

    def embed_input_ids(self, input_ids: torch.LongTensor) -> torch.Tensor:
        """Scaled token embeddings ``(batch, seq, hidden_size)`` in float32, as the MXQ's first input expects."""
        return self.embed_tokens(input_ids).to(torch.float32) * self.embed_scale

    def get_per_layer_inputs(self, input_ids: torch.LongTensor) -> torch.Tensor:
        """Scaled per-layer embeddings ``(batch, seq, num_hidden_layers, hidden_size_per_layer_input)`` in float32.

        Same values as upstream ``Gemma4TextModel.get_per_layer_inputs``. For a multimodal prompt, replace the image
        and audio placeholder ids with ``pad_token_id`` first, as upstream ``Gemma4Model`` does.
        """
        rows = self.embed_tokens_per_layer(input_ids).to(torch.float32) * self.ple_scale
        return rows.reshape(*input_ids.shape, self.num_ple_layers, self.ple_size)

    @with_mobilint_generation_signature(MobilintGenerationMixin.prepare_inputs_for_generation)
    def prepare_inputs_for_generation(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        """Drop ``per_layer_inputs`` once ``generate`` feeds token ids: they belong to the prompt's embeddings."""
        model_inputs = super().prepare_inputs_for_generation(*args, **kwargs)
        if model_inputs.get("input_ids") is not None:
            model_inputs.pop("per_layer_inputs", None)
        return model_inputs

    def _pack_per_layer_rows(self, rows: torch.Tensor) -> np.ndarray:
        """One sequence's ``(seq, layers, ple)`` rows in the MXQ's layout, with the sequence on axis 1."""
        rows = rows.to(torch.float32)
        if self._uses_header_ple_layout():
            packed = rows.transpose(0, 1)  # (layers, seq, ple)
        else:
            packed = rows.reshape(1, rows.shape[0], self.num_ple_layers * self.ple_size)
        return np.ascontiguousarray(packed.cpu().numpy())

    def _decode_logits(
        self,
        inputs_embeds: torch.Tensor,
        per_layer_inputs: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        past_key_values: Optional[MobilintCache],
        cache_position: torch.Tensor,
        npu_prefill_chunk_size: Optional[int],
        count_npu_time: bool,
        logits_to_keep: Union[int, torch.Tensor],
    ) -> torch.Tensor:
        """Run both inputs through the language MXQ and return raw logits ``(batch, kept positions, vocab)``."""
        if attention_mask is None:
            if inputs_embeds.shape[0] != 1:
                raise ValueError(
                    f"Got a batch of {inputs_embeds.shape[0]} sequences on a model configured for one. "
                    "Load the model with max_batch_size >= the batch size."
                )
            logits = self.llm_forward(
                inputs_embeds,
                past_key_values,
                cache_position,
                npu_prefill_chunk_size,
                count_npu_time=count_npu_time,
                logits_to_keep=logits_to_keep,
                extra_inputs=self._pack_per_layer_rows(per_layer_inputs[0]),
            )
            # The single-row path returns the MXQ's own rank; give every caller (batch, positions, vocab).
            return logits.reshape(1, -1, logits.shape[-1])

        # Batched path: drop each row's padding the same way `_llm_forward_batch` does for `inputs_embeds`.
        batch_size = attention_mask.shape[0]
        if attention_mask.shape == inputs_embeds.shape[:-1]:
            keep = attention_mask.type(torch.bool)
            per_layer_by_row = [per_layer_inputs[i, keep[i]] for i in range(batch_size)]
        else:
            per_layer_by_row = [per_layer_inputs[i] for i in range(batch_size)]
        seq_axis = 1

        def _pack_per_layer_extras(
            *, chunk_start: int, sequence_lengths_chunks: list[int], cache_ids: list[int]
        ) -> list[np.ndarray]:
            chunks = [
                self._pack_per_layer_rows(per_layer_by_row[row][chunk_start : chunk_start + length])
                for row, length in zip(cache_ids, sequence_lengths_chunks)
            ]
            return [np.concatenate(chunks, axis=seq_axis)]

        self.npu_time = 0.0 if count_npu_time else None
        self._validate_batch_cache(past_key_values, batch_size)
        return self._llm_forward_batch(
            inputs_embeds,
            attention_mask,
            past_key_values,
            self.resolve_npu_prefill_chunk_size(npu_prefill_chunk_size),
            count_npu_time=count_npu_time,
            logits_to_keep=logits_to_keep,
            pack_extra_inputs=_pack_per_layer_extras,
        )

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
            inputs_embeds: Scaled embeddings (see :meth:`embed_input_ids`). Needs ``per_layer_inputs``: unlike
                upstream, the token ids are not recovered from the embeddings.
            per_layer_inputs: Scaled per-layer embeddings (see :meth:`get_per_layer_inputs`), shape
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
        kept_columns = None
        if effective_attention_mask is None and attention_mask is not None:
            # A padded token would take a KV slot. The batched path drops padding itself; the single-row path runs
            # only the real tokens of this call (the mask's last columns).
            mask = attention_mask[:, -inputs_embeds.shape[1] :].bool()
            if not bool(mask.all()):
                if inputs_embeds.shape[0] != 1:
                    raise ValueError("A padded attention mask needs max_batch_size > 1 for more than one row.")
                if not bool(mask.any()):
                    raise ValueError("The attention mask pads every token of this call.")
                if isinstance(logits_to_keep, torch.Tensor):
                    raise NotImplementedError(
                        "A tensor logits_to_keep with a padded single-row prompt is not supported."
                    )
                kept_columns = mask[0]
                inputs_embeds, per_layer_inputs = inputs_embeds[:, kept_columns], per_layer_inputs[:, kept_columns]
                cache_position = None

        if use_cache and past_key_values is None:
            past_key_values = self._get_cache("", max(1, int(self.config.max_batch_size)), 0)
        if cache_position is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position = cast(
                torch.LongTensor,
                torch.arange(past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1], device=inputs_embeds.device),
            )

        logits = self._decode_logits(
            inputs_embeds,
            per_layer_inputs,
            effective_attention_mask,
            past_key_values,
            cache_position,
            npu_prefill_chunk_size,
            count_npu_time,
            logits_to_keep,
        )
        if kept_columns is not None and logits_to_keep == 0:
            # Every position was asked for: put the real rows back in place and give the padded ones -inf, as the
            # batched path does.
            full = logits.new_full((1, kept_columns.shape[0], logits.shape[-1]), float("-inf"))
            full[:, kept_columns] = logits
            logits = full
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
