"""Mobilint Qwen3.5: a prefill/decode pair MXQ for the language model and a vision MXQ for the image tower.

Language model (:class:`MobilintQwen3_5ForCausalLM`, and :class:`MobilintQwen3_5TextModel` inside the
vision-language model):

- qbcompiler ``--part pair`` builds one MXQ holding the ``decode``, ``prefill_128`` and ``prefill`` instruction
  variants over one KV cache. qbruntime picks the variant from each call's token count, so the host makes the same
  ``infer([inputs_embeds], cache_size=...)`` call for a prefill chunk and a decode step.
- The 18 Gated DeltaNet layers carry a recurrent state and a causal-convolution history from call to call. Both live
  on the device: the compiler places them in ``FixedTailCache`` buffers next to the KV cache, and neither is an MXQ
  input or output. The host therefore zeroes them with ``reset_fixed_tail_cache_memory(cache_id)`` whenever a row
  starts a new sequence (cache length 0), and moves them together with the KV cache: qbruntime's cache dump/load
  covers every cache buffer, so the cache residency table (:mod:`~transformers_mblt.utils.cache_residency`) saves
  and restores the state with the KV of the same sequence.
- A recurrent state cannot be rolled back: a cache row must only grow from the length it was last written at, so
  cropping a cache (speculative decoding, beam search) is not supported.
- Embedding lookups run on the host; the LM head runs inside the MXQ.

Static vision-language releases (:class:`MobilintQwen3_5ForConditionalGeneration`, ``is_dynamic=False``):

- The vision MXQ takes the processor's patches folded to ``(1, N, C*T*P*P)`` for one image of the compiled size and
  returns the merged image embeddings ``(N / spatial_merge_size**2, out_hidden_size)``; there is no DeepStack.
- The language MXQ bakes the M-RoPE table of one prompt layout (one image of ``static_image_size`` whose
  placeholders sit at KV slots ``[static_image_token_offset, offset + static_image_token_length)``). The table is
  gathered by KV slot on the device, so the host passes no positions, and the model rejects prompts with any other
  layout (including text-only prompts) because they would silently run with wrong positions.

Dynamic releases (external RoPE input on both MXQs) are detected from the MXQ signatures and rejected until
supported; the hooks they need are the ``_uses_rope_input`` / ``_uses_dynamic_vision`` flags and the ``position_ids``
the language model already receives.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Union, cast

import numpy as np
import torch
import torch.nn as nn
from transformers.modeling_outputs import (
    BaseModelOutputWithPast,
    BaseModelOutputWithPooling,
    CausalLMOutputWithPast,
)
from transformers.models.auto.modeling_auto import AutoModel, AutoModelForCausalLM, AutoModelForImageTextToText
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5CausalLMOutputWithPast,
    Qwen3_5ForConditionalGeneration,
    Qwen3_5Model,
    Qwen3_5PreTrainedModel,
)
from transformers.utils.generic import can_return_tuple, logging
from transformers.utils.hub import cached_file

from ...utils.base_utils import PretrainedOnlyMixin
from ...utils.cache_residency import bind_cacheless
from ...utils.cache_utils import (
    MobilintCache,
    MobilintLayer,
    build_mobilint_cache_from_model,
    cache_matches_backend_topology,
    default_row_slot,
)
from ...utils.generation_utils import (
    MobilintGenerationMixin,
    build_loss_kwargs_dynamic,
    mirror_output_fields,
    pop_loss_only_kwargs,
    upstream_positional_params,
    with_mobilint_generation_signature,
)
from ...utils.modeling_utils import MobilintModelMixin
from ...utils.multi_slot_dispatch import _is_bindable_cache
from ...utils.static_image_layout import check_static_image_slots
from .configuration_qwen3_5 import MobilintQwen3_5Config, MobilintQwen3_5TextConfig, MobilintQwen3_5VisionConfig

logger = logging.get_logger(__name__)


class _KeyPatterns(list):
    """Checkpoint key patterns that Transformers 5.2 extends with ``+ list`` and later releases with ``| set``.

    Upstream ``post_init`` normalizes the class attribute to the release's type; these wrappers skip ``post_init``.
    """

    def __or__(self, other):
        return set(self) | set(other)


class MobilintQwen3_5PreTrainedModel(Qwen3_5PreTrainedModel):
    config: MobilintQwen3_5Config
    base_model_prefix = "model"
    supports_gradient_checkpointing = False
    _no_split_modules = []
    _supports_flash_attn = False
    _supports_sdpa = False
    _can_compile_fullgraph = False
    _supports_attention_backend = False
    _can_record_outputs = {}
    # Only the embedding table lives on the host; the upstream checkpoint's other weights are compiled into the MXQs.
    _keys_to_ignore_on_load_unexpected = _KeyPatterns(
        [r"^mtp\.", r"^lm_head\.", r"^model\.visual\.", r"^model\.language_model\.(layers|norm)\."]
    )

    def _init_weights(self, module: nn.Module) -> None:
        """The host keeps only checkpoint tables (embeddings); nothing is initialized randomly."""


# ----------------------------------------------------------------------
# Language model
# ----------------------------------------------------------------------


class MobilintRecurrentStateLayer(MobilintLayer):
    """A KV row whose slot also holds a recurrent state, which only moves forward.

    ``state_length`` counts the tokens the on-device state has consumed for this sequence. It follows every write and
    every restore of the slot (``reset``, ``load_cache_memory`` of a snapshot, ``load_cache_memory_from``,
    ``fake_prefill``), but not ``set_seq_length``, which only moves the host cursor: a cursor below ``state_length``
    is a rewind the state cannot follow.
    """

    def __init__(self, mxq_model: Any, cache_id: int = 0):
        super().__init__(mxq_model, cache_id)
        self.state_length = 0

    def update_cache_position(self, cache_position: torch.Tensor):
        super().update_cache_position(cache_position)
        self.state_length = self._seen_tokens

    def update_seen_tokens(self, num_new_seen_tokens: int):
        super().update_seen_tokens(num_new_seen_tokens)
        self.state_length = self._seen_tokens

    def reset(self) -> None:
        super().reset()
        self.state_length = 0

    def fake_prefill(self, seq_length: int) -> None:
        super().fake_prefill(seq_length)
        self.state_length = seq_length

    def load_cache_memory(self):
        super().load_cache_memory()
        self.state_length = self._seen_tokens

    def load_cache_memory_from(self, cache_dir: str):
        super().load_cache_memory_from(cache_dir)
        self.state_length = self._seen_tokens

    def copy(self) -> "MobilintRecurrentStateLayer":
        copied = super().copy()
        layer = MobilintRecurrentStateLayer.__new__(MobilintRecurrentStateLayer)
        layer.__dict__.update(copied.__dict__)
        layer.state_length = self.state_length
        return layer


class MobilintRecurrentStateCache(MobilintCache):
    """:class:`MobilintCache` whose rows are :class:`MobilintRecurrentStateLayer`, so rewinds can be refused."""

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self._use_recurrent_state_layers()

    def _use_recurrent_state_layers(self) -> None:
        self.layers = [
            layer
            if isinstance(layer, MobilintRecurrentStateLayer)
            else MobilintRecurrentStateLayer(layer.mxq_model, layer.cache_id)
            for layer in self.layers
        ]
        self.layer_classes = MobilintRecurrentStateLayer

    def ensure_batch_size(self, batch_size: int) -> None:
        super().ensure_batch_size(batch_size)
        self._use_recurrent_state_layers()

    def _empty_like(self, slots):
        return MobilintRecurrentStateCache(list(self.mxq_models), per_model_batch=self.k_per_model, slots=slots)


def refuse_recurrent_state_rewind(past_key_values: Optional[MobilintCache], batch_size: int) -> None:
    """Raise if a row would continue from a cursor below the length its recurrent state already consumed."""
    if past_key_values is None:
        return
    for row in range(batch_size):
        layer = past_key_values.layers[row]
        state_length = getattr(layer, "state_length", None)
        cursor = layer.get_seq_length()
        if state_length is not None and 0 < cursor < state_length:
            raise ValueError(
                f"Cache row {row} was moved back to {cursor} tokens, but its Gated DeltaNet recurrent state has "
                f"consumed {state_length}; the state cannot be rewound. Restore a snapshot with "
                "dump_cache_memory() / load_cache_memory(), or reset() the cache and run the prompt again."
            )


class _UnrotatedFloat32Embedding(nn.Embedding):
    """Preserve the raw FP32 host basis before upstream scatters FP32 vision features into it."""

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return super().forward(input).float()


class MobilintQwen3_5PairDecoderMixin(MobilintModelMixin):
    """Host side of the Qwen3.5 prefill/decode pair MXQ, shared by the text-only and vision-language releases.

    Subclasses provide ``embed_tokens``. ``launch`` reads the compiled signature: ``_uses_rope_input`` is ``True``
    for a language MXQ that takes RoPE as a second input (dynamic vision-language builds, not supported yet).
    """

    _uses_rope_input: bool = False

    def launch(self) -> None:
        super().launch()
        self._bind_pair_mxq()

    def _bind_pair_mxq(self) -> None:
        """Check that the launched MXQ is a Qwen3.5 language MXQ whose recurrent state stays on the device."""
        import qbruntime

        mxq_model = self.get_mxq_model()
        input_shapes = [
            tuple(int(d) for d in shape) for shape in mxq_model.get_model_variant_handle(0).get_model_input_shape()
        ]
        hidden_size = int(self.config.hidden_size)
        if len(input_shapes) == 2:
            self._uses_rope_input = True
        elif len(input_shapes) != 1:
            raise ValueError(
                f"{self.config.mxq_path}: a Qwen3.5 language MXQ takes inputs_embeds (and, for dynamic RoPE builds, "
                f"one RoPE input); got {len(input_shapes)} inputs {input_shapes}. An MXQ that exposes the Gated "
                "DeltaNet recurrent states as inputs was not compiled as a prefill/decode pair with on-device state."
            )
        if input_shapes[0][-1] != hidden_size:
            raise ValueError(
                f"{self.config.mxq_path}: first input width {input_shapes[0][-1]} is not hidden_size {hidden_size}."
            )
        fixed_tail = [
            info.name for info in mxq_model.get_cache_infos() if info.cache_type == qbruntime.CacheType.FixedTailCache
        ]
        if not fixed_tail:
            raise ValueError(
                f"{self.config.mxq_path}: the MXQ has no FixedTailCache buffers, so the Gated DeltaNet recurrent "
                "state and convolution history would not persist between calls. Compile the language model with "
                "qbcompiler `--part pair` (qbruntime >= 1.6.0)."
            )

    def get_input_embeddings(self) -> nn.Module:
        return self.embed_tokens

    def _rotate_decoder_inputs(self, inputs_embeds: torch.Tensor) -> torch.Tensor:
        """Apply the explicitly selected SpinR1 once, after text and vision share the raw FP32 basis."""
        path = getattr(self.config, "spin_r1_path", None)
        basis = getattr(self.config, "spin_r1_input_basis", None)
        selection = (path, basis)
        if getattr(self, "_spin_r1_selection", selection) != selection:
            raise ValueError("Reload the Qwen3.5 model before changing its SpinR1 input selection.")
        if path is None:
            self._spin_r1_selection = selection
            return inputs_embeds
        if not isinstance(path, str) or not path or basis != "unrotated_float32":
            raise ValueError("SpinR1 needs an explicit spin_r1_path and spin_r1_input_basis='unrotated_float32'.")
        if inputs_embeds.dtype != torch.float32:
            raise ValueError(
                "SpinR1 inputs must be float32 before vision insertion; do not upcast rounded vision features."
            )
        matrix = getattr(self, "_spin_r1_matrix", None)
        if matrix is None:
            matrix_path = Path(path)
            if not matrix_path.is_absolute():
                if ".." in matrix_path.parts or "://" in path:
                    raise ValueError("spin_r1_path must name an exact local file or a file in the Model snapshot.")
                matrix_path = Path(
                    cached_file(
                        self.config.name_or_path,
                        path,
                        revision=getattr(self.npu_backend, "revision", None),
                        _commit_hash=getattr(self.npu_backend, "_commit_hash", None),
                    )
                )
            hidden_size = int(self.config.hidden_size)
            if matrix_path.suffix != ".npy" or matrix_path.stat().st_size > hidden_size * hidden_size * 8 + 4096:
                raise ValueError("SpinR1 requires a data-only .npy float64 matrix, not a TorchScript/pickle archive.")
            with matrix_path.open("rb") as matrix_file:
                if matrix_file.read(6) != b"\x93NUMPY":
                    raise ValueError("SpinR1 requires a data-only NumPy matrix; pickle/JIT fallback is not supported.")
            loaded = np.load(matrix_path, allow_pickle=False, mmap_mode="r", max_header_size=4096)
            if loaded.shape != (hidden_size, hidden_size) or loaded.dtype != np.float64:
                raise ValueError(
                    f"SpinR1 must be a float64 ({hidden_size}, {hidden_size}) matrix; "
                    f"got {loaded.shape}/{loaded.dtype}."
                )
            matrix_array = np.array(loaded, copy=True, order="C")
            if not bool(np.isfinite(matrix_array).all()):
                raise ValueError("SpinR1 must contain only finite values.")
            matrix = torch.from_numpy(matrix_array)
            self._spin_r1_matrix = matrix
        self._spin_r1_selection = selection
        return (inputs_embeds.to(device="cpu", dtype=torch.float64) @ matrix).to(torch.float32)

    @classmethod
    def get_mobilint_cache_cls(cls) -> type[MobilintCache]:
        return MobilintRecurrentStateCache

    def _get_cache(self, cache_implementation: str, batch_size: int, max_cache_len: int, *args) -> MobilintCache:
        """The generation cache, built as :class:`MobilintRecurrentStateCache` so rewinds are refused."""
        del cache_implementation, batch_size, max_cache_len, args
        configured_batch_size = max(1, int(getattr(self.config, "max_batch_size", 1)))
        cache = getattr(self, "_cache", None)
        if (
            not isinstance(cache, MobilintRecurrentStateCache)
            or cache.batch_size < configured_batch_size
            or not cache_matches_backend_topology(cache, self)
        ):
            self._cache = build_mobilint_cache_from_model(
                self, configured_batch_size, cache_cls=MobilintRecurrentStateCache
            )
        else:
            self._cache.reset()
        return self._cache

    def _reset_recurrent_state_of_new_rows(self, past_key_values: Optional[MobilintCache], batch_size: int) -> None:
        """Zero the on-device recurrent state and convolution history of every row that starts a new sequence.

        A row starts a new sequence when its cache holds no tokens, or when the forward runs without a cache. The row's
        slot is bound first, so the sequence that held the slot is saved (with its state) before it is zeroed.
        """
        backend = self.npu_backend
        mxq_models = list(getattr(backend, "mxq_models", None) or [])
        if not mxq_models:
            return
        if past_key_values is None:
            k_per_model = max(1, int(getattr(backend, "k_per_model", 1) or 1))
            slots = [
                (mxq_models[model_idx], cache_id)
                for model_idx, cache_id in (
                    default_row_slot(row, len(mxq_models), k_per_model) for row in range(batch_size)
                )
            ]
            bind_cacheless(slots)
        else:
            rows = [row for row in range(batch_size) if past_key_values.get_seq_length(row) == 0]
            if not rows:
                return
            if _is_bindable_cache(past_key_values):
                past_key_values.bind_rows(backend, rows)
            slots = [(past_key_values.model_of(row), past_key_values.slot_of(row)[1]) for row in rows]
        for mxq_model, cache_id in slots:
            mxq_model.reset_fixed_tail_cache_memory(cache_id)

    def decode_logits(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        past_key_values: Optional[MobilintCache],
        cache_position: Optional[torch.Tensor],
        npu_prefill_chunk_size: Optional[int],
        count_npu_time: bool,
        logits_to_keep: Union[int, torch.Tensor],
    ) -> torch.Tensor:
        """Run ``inputs_embeds`` through the pair MXQ and return logits ``(batch, kept positions, vocab)``."""
        if self._uses_rope_input:
            raise NotImplementedError(
                "This Qwen3.5 language MXQ takes RoPE as an input (dynamic vision-language build); only static "
                "builds with a baked RoPE table are supported so far."
            )
        inputs_embeds = inputs_embeds.detach()  # the MXQ is not differentiable; its input goes through numpy
        effective_attention_mask = self.resolve_batched_attention_mask(inputs_embeds, attention_mask)
        kept_columns = None
        if effective_attention_mask is None and attention_mask is not None:
            # A padded token would take a KV slot and advance the recurrent state. The batched path drops padding
            # itself; the single-row path runs only the real tokens of this call (the mask's last columns).
            kept_columns, inputs_embeds = self._drop_padding(inputs_embeds, attention_mask, logits_to_keep)
            cache_position = None
        inputs_embeds = self._rotate_decoder_inputs(inputs_embeds)
        if cache_position is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position = torch.arange(
                past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1], device=inputs_embeds.device
            )
        refuse_recurrent_state_rewind(past_key_values, int(inputs_embeds.shape[0]))
        self._reset_recurrent_state_of_new_rows(past_key_values, int(inputs_embeds.shape[0]))
        logits = self.llm_forward(
            inputs_embeds,
            past_key_values,
            cache_position,
            npu_prefill_chunk_size,
            count_npu_time=count_npu_time,
            attention_mask=effective_attention_mask,
            logits_to_keep=logits_to_keep,
        )
        # The single-row path returns the MXQ's own rank; give every caller (batch, positions, vocab).
        logits = logits.reshape(inputs_embeds.shape[0], -1, logits.shape[-1])
        if kept_columns is not None and logits_to_keep == 0:
            # Every position was asked for: put the real rows back in place and give the padded ones -inf, as the
            # batched path does.
            full = logits.new_full((1, kept_columns.shape[0], logits.shape[-1]), float("-inf"))
            full[:, kept_columns] = logits
            logits = full
        return logits

    @staticmethod
    def _drop_padding(
        inputs_embeds: torch.Tensor, attention_mask: torch.Tensor, logits_to_keep: Union[int, torch.Tensor]
    ) -> tuple[Optional[torch.Tensor], torch.Tensor]:
        """Remove the padded tokens of a single-row call; return the kept columns (``None`` without padding)."""
        if inputs_embeds.shape[0] != 1:
            raise ValueError("A padded attention mask needs max_batch_size > 1 for more than one row.")
        mask = attention_mask[:, -inputs_embeds.shape[1] :].bool()[0]
        if bool(mask.all()):
            return None, inputs_embeds
        if not bool(mask.any()):
            raise ValueError("The attention mask pads every token of this call.")
        if isinstance(logits_to_keep, torch.Tensor):
            raise NotImplementedError("A tensor logits_to_keep with a padded single-row prompt is not supported.")
        return mask, inputs_embeds[:, mask]


class MobilintQwen3_5ForCausalLM(MobilintQwen3_5PairDecoderMixin, MobilintGenerationMixin):
    """Text-only Qwen3.5 release: the pair MXQ compiled without ``--vl``."""

    config: MobilintQwen3_5TextConfig
    config_class = MobilintQwen3_5TextConfig
    base_model_prefix = "model"

    def __init__(self, config: MobilintQwen3_5TextConfig, *args, **kwargs):
        super().__init__(config, *args, **kwargs)
        embedding_cls = _UnrotatedFloat32Embedding if config.spin_r1_path is not None else nn.Embedding
        self.embed_tokens = embedding_cls(config.vocab_size, config.hidden_size, config.pad_token_id)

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
        npu_prefill_chunk_size: Optional[int] = None,
        count_npu_time: bool = False,
        **kwargs: Any,
    ) -> CausalLMOutputWithPast:
        """Positions come from the KV slot (the RoPE table is baked into the MXQ), so ``position_ids`` is unused."""
        del position_ids
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        if use_cache and past_key_values is None:
            past_key_values = self._get_cache("", max(1, int(self.config.max_batch_size)), 0)

        logits = self.decode_logits(
            inputs_embeds,
            attention_mask,
            past_key_values,
            cache_position,
            npu_prefill_chunk_size,
            count_npu_time,
            logits_to_keep,
        )
        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size, **kwargs)
        return CausalLMOutputWithPast(
            loss=loss, logits=cast(torch.FloatTensor, logits), past_key_values=past_key_values
        )


class MobilintQwen3_5TextModel(
    MobilintQwen3_5PairDecoderMixin, MobilintGenerationMixin, MobilintQwen3_5PreTrainedModel
):
    """Language model of a vision-language release; returns the logits as ``last_hidden_state`` (LM head in the MXQ)."""

    config: MobilintQwen3_5TextConfig
    config_class = MobilintQwen3_5TextConfig
    input_modalities = ("text",)

    @classmethod
    def _from_config(cls, config: MobilintQwen3_5TextConfig, **kwargs: Any) -> "MobilintQwen3_5TextModel":
        kwargs["_internal_call"] = True
        return super()._from_config(config, **kwargs)

    def __init__(self, config: MobilintQwen3_5TextConfig, *args, **kwargs):
        super().__init__(config, *args, **kwargs)
        embedding_cls = _UnrotatedFloat32Embedding if config.spin_r1_path is not None else nn.Embedding
        self.embed_tokens = embedding_cls(config.vocab_size, config.hidden_size, config.pad_token_id)

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[MobilintCache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        logits_to_keep: Union[int, torch.Tensor] = 0,
        npu_prefill_chunk_size: Optional[int] = None,
        count_npu_time: bool = False,
        **kwargs: Any,
    ) -> BaseModelOutputWithPast:
        # ``position_ids`` (the upstream M-RoPE positions) is what a dynamic RoPE build will consume; a static build
        # reads its baked table by KV slot.
        del position_ids, kwargs
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        use_cache = use_cache if use_cache is not None else self.config.use_cache
        if use_cache and past_key_values is None:
            past_key_values = self._get_cache("", 0, 0)
        logits = self.decode_logits(
            inputs_embeds,
            attention_mask,
            past_key_values,
            cache_position,
            npu_prefill_chunk_size,
            count_npu_time,
            logits_to_keep,
        )
        return BaseModelOutputWithPast(
            last_hidden_state=cast(torch.FloatTensor, logits), past_key_values=past_key_values
        )


# ----------------------------------------------------------------------
# Vision tower
# ----------------------------------------------------------------------


class MobilintQwen3_5VisionModel(MobilintModelMixin, MobilintQwen3_5PreTrainedModel):
    """Vision MXQ: folded patches of one image in, merged image embeddings out.

    ``launch`` reads the compiled signature: one input is a static build (fixed patch count ``static_patch_count``),
    three inputs (``images``, ``pos_embeds``, folded RoPE) a dynamic build, which is not supported yet.
    """

    config: MobilintQwen3_5VisionConfig
    config_class = MobilintQwen3_5VisionConfig
    input_modalities = ("image",)

    _uses_dynamic_vision: bool = False
    static_patch_count: Optional[int] = None

    @classmethod
    def _from_config(cls, config: MobilintQwen3_5VisionConfig, **kwargs: Any) -> "MobilintQwen3_5VisionModel":
        kwargs["_internal_call"] = True
        return super()._from_config(config, **kwargs)

    @property
    def fold_width(self) -> int:
        """Width of one folded patch: ``in_channels * temporal_patch_size * patch_size**2``."""
        config = self.config
        return int(config.in_channels) * int(config.temporal_patch_size) * int(config.patch_size) ** 2

    @property
    def dtype(self) -> torch.dtype:
        """Upstream ``get_image_features`` casts the pixel values to this before calling the tower."""
        return torch.float32

    @property
    def spatial_merge_size(self) -> int:
        return int(self.config.spatial_merge_size)

    def launch(self) -> None:
        super().launch()
        self._bind_vision_mxq()

    def _bind_vision_mxq(self) -> None:
        handle = self.get_mxq_model().get_model_variant_handle(0)
        input_shapes = [tuple(int(d) for d in shape) for shape in handle.get_model_input_shape()]
        if len(input_shapes) == 3:
            self._uses_dynamic_vision = True
            return
        if len(input_shapes) != 1:
            raise ValueError(
                f"{self.config.mxq_path}: a Qwen3.5 vision MXQ takes 1 (static) or 3 (dynamic) inputs; "
                f"got {input_shapes}."
            )
        shape = input_shapes[0]
        if shape[-1] != self.fold_width:
            raise ValueError(
                f"{self.config.mxq_path}: input {shape} is not the folded patch layout (1, N, {self.fold_width})."
            )
        self.static_patch_count = shape[-2] if shape[-2] > 0 else None

    def _encode_one_image(self, patches: torch.Tensor) -> torch.Tensor:
        count = int(patches.shape[0])
        if self.static_patch_count is not None and count != self.static_patch_count:
            raise ValueError(
                f"The static vision MXQ was compiled for {self.static_patch_count} patches; the image has {count}. "
                "Load the processor of the same release, which resizes every image to the compiled size."
            )
        folded = patches.detach().to(torch.float32).cpu().numpy().reshape(1, count, self.fold_width)
        outputs = self.get_mxq_model().infer([np.ascontiguousarray(folded)])
        if outputs is None:
            raise RuntimeError("Vision MXQ inference returned None.")
        out_hidden_size = int(self.config.out_hidden_size)
        embeds = np.asarray(outputs[0]).reshape(-1, out_hidden_size)
        expected = count // self.spatial_merge_size**2
        if embeds.shape[0] != expected:
            raise ValueError(f"Vision MXQ returned {embeds.shape[0]} image embeddings; expected {expected}.")
        return torch.from_numpy(embeds.copy())

    def forward(self, hidden_states: torch.Tensor, grid_thw: torch.Tensor, **kwargs: Any):
        """Encode every image of ``hidden_states`` ``(sum N_i, fold_width)``; one MXQ call per image.

        Returns the upstream vision contract: merged embeddings in ``pooler_output`` (no ``last_hidden_state``,
        which stays on the device).
        """
        return_dict = kwargs.pop("return_dict", None)
        if self._uses_dynamic_vision:
            raise NotImplementedError("Dynamic Qwen3.5 vision MXQs are not supported yet.")
        if hidden_states.ndim != 2 or int(hidden_states.shape[-1]) != self.fold_width:
            raise ValueError(f"Expected pixel values (patches, {self.fold_width}); got {tuple(hidden_states.shape)}.")
        grid_thw = grid_thw.reshape(-1, 3)
        if any(int(t) != 1 for t in grid_thw[:, 0]):
            raise NotImplementedError("Video input needs a dynamic Qwen3.5 release; this vision MXQ takes images only.")
        sizes = [int(t * h * w) for t, h, w in grid_thw.tolist()]
        if sum(sizes) != int(hidden_states.shape[0]):
            raise ValueError(f"grid_thw {grid_thw.tolist()} covers {sum(sizes)} patches; got {hidden_states.shape[0]}.")
        merged = torch.cat([self._encode_one_image(chunk) for chunk in torch.split(hidden_states, sizes)], dim=0)
        merged = merged.to(hidden_states.device)
        outputs = BaseModelOutputWithPooling(last_hidden_state=None, pooler_output=merged)
        return outputs.to_tuple() if return_dict is False else outputs


# ----------------------------------------------------------------------
# Vision-language model
# ----------------------------------------------------------------------


class MobilintQwen3_5Model(PretrainedOnlyMixin, MobilintQwen3_5PreTrainedModel, Qwen3_5Model):
    """Upstream ``Qwen3_5Model`` with the vision tower and the language model on the NPU.

    Upstream's forward embeds the tokens, scatters the vision MXQ's embeddings into the image placeholders and
    calls the language model with M-RoPE ``position_ids``, which a static language MXQ ignores.
    """

    _no_split_modules = []

    def __init__(self, config: MobilintQwen3_5Config, *args, **kwargs):
        MobilintQwen3_5PreTrainedModel.__init__(self, config, *args, **kwargs)
        self.visual = MobilintQwen3_5VisionModel._from_config(config.vision_config, _internal_call=True)
        self.language_model = MobilintQwen3_5TextModel._from_config(config.text_config, _internal_call=True)
        self.rope_deltas = None
        self.check_release_layout()

    def get_input_embeddings(self) -> nn.Module:
        return self.language_model.get_input_embeddings()

    def check_release_layout(self) -> None:
        """Check that the vision MXQ, the language MXQ and ``config`` describe one supported release."""
        config = self.config
        vision_dynamic = bool(getattr(self.visual, "_uses_dynamic_vision", False))
        text_dynamic = bool(getattr(self.language_model, "_uses_rope_input", False))
        if vision_dynamic or text_dynamic or config.is_dynamic:
            raise NotImplementedError(
                "Dynamic Qwen3.5 vision-language releases (external RoPE inputs) are not supported yet: "
                f"config.is_dynamic={config.is_dynamic}, vision MXQ dynamic={vision_dynamic}, "
                f"language MXQ takes RoPE={text_dynamic}."
            )
        missing = [
            name
            for name in ("static_image_size", "static_image_token_offset", "static_image_token_length")
            if getattr(config, name, None) is None
        ]
        if missing:
            raise ValueError(
                f"A static Qwen3.5 release must set {missing} in config.json: the language MXQ bakes the M-RoPE table "
                "of one image layout, which these fields describe."
            )
        _, grid_h, grid_w = config.static_image_grid_thw()
        merge = int(config.vision_config.spatial_merge_size)
        tokens = (grid_h // merge) * (grid_w // merge)
        if tokens != config.static_image_token_length:
            raise ValueError(
                f"static_image_size {config.static_image_size} gives {tokens} image tokens, but "
                f"static_image_token_length is {config.static_image_token_length}."
            )
        patch_count = getattr(self.visual, "static_patch_count", None)
        if patch_count is not None and patch_count != grid_h * grid_w:
            raise ValueError(
                f"The vision MXQ was compiled for {patch_count} patches, but static_image_size "
                f"{config.static_image_size} gives {grid_h * grid_w}."
            )


class MobilintQwen3_5ForConditionalGeneration(
    PretrainedOnlyMixin,
    MobilintQwen3_5PreTrainedModel,
    MobilintGenerationMixin,
    Qwen3_5ForConditionalGeneration,
):
    """Qwen3.5 vision-language model on the NPU (static releases: one image of the compiled size per prompt)."""

    config: MobilintQwen3_5Config
    config_class = MobilintQwen3_5Config

    def __init__(self, config: MobilintQwen3_5Config, *args, **kwargs):
        self._pretrained_only_base_init(config, *args, **kwargs)
        self.model = MobilintQwen3_5Model(config, _internal_call=True)
        # The LM head runs inside the language MXQ.
        self.lm_head = nn.Identity()

    def get_cache_mxq_model(self):
        return self.model.language_model.get_mxq_model()

    def _get_cache(
        self, cache_implementation: str, batch_size: int, max_cache_len: int, *args: object
    ) -> MobilintCache:
        return self.model.language_model._get_cache(cache_implementation, batch_size, max_cache_len, *args)

    def check_static_prompt_layout(
        self,
        input_ids: Optional[torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.Tensor] = None,
        past_key_values: Optional[MobilintCache] = None,
    ) -> None:
        """Reject prompts whose layout differs from the one the language MXQ's RoPE table was baked for.

        A row that starts a new sequence must hold exactly ``static_image_token_length`` image placeholders at
        ``static_image_token_offset``; a row that continues a cached sequence must hold none. Every image must have the
        compiled grid. Without ``input_ids`` (``inputs_embeds`` only) the layout cannot be checked.

        The slot check is shared with static Qwen3-VL (:func:`check_static_image_slots`); the chat template puts any
        system or tools turn before the image, which moves it off the compiled slots.
        """
        config = self.config
        if image_grid_thw is not None:
            expected_grid = config.static_image_grid_thw()
            for grid in image_grid_thw.reshape(-1, 3).tolist():
                if [int(v) for v in grid] != expected_grid:
                    raise ValueError(
                        f"Image grid {grid} does not match the static release's grid {expected_grid} "
                        f"(static_image_size {config.static_image_size}). Use the processor of the same release."
                    )
        check_static_image_slots(
            input_ids,
            attention_mask,
            past_key_values,
            image_token_id=config.image_token_id,
            video_token_id=config.video_token_id,
            token_offset=config.static_image_token_offset,
            token_length=config.static_image_token_length,
            model_name="Qwen3.5",
            image_description=f"{config.static_image_size[0]}x{config.static_image_size[1]} image",
        )

    @with_mobilint_generation_signature(
        Qwen3_5ForConditionalGeneration.forward,
        "count_npu_time",
        "npu_prefill_chunk_size",
    )
    @can_return_tuple
    def forward(self, *args: Any, count_npu_time: bool = False, **kwargs: Any) -> Qwen3_5CausalLMOutputWithPast:
        """Upstream forward with the logits taken from the language MXQ.

        ``logits_to_keep`` is handed to the Mobilint language model, which selects the positions itself (the LM head
        is in the MXQ), instead of upstream's slice over hidden states.
        """
        positional_params = upstream_positional_params(Qwen3_5ForConditionalGeneration.forward)
        if len(args) > len(positional_params):
            raise TypeError(
                f"forward() takes at most {len(positional_params)} positional arguments but {len(args)} were given"
            )
        for name, value in zip(positional_params, args):
            if name in kwargs:
                raise TypeError(f"forward() got multiple values for argument {name!r}")
            kwargs[name] = value

        labels = kwargs.pop("labels", None)
        logits_to_keep = kwargs.pop("logits_to_keep", 0)
        loss_only_kwargs = pop_loss_only_kwargs(kwargs)
        self.check_static_prompt_layout(
            kwargs.get("input_ids"),
            kwargs.get("attention_mask"),
            kwargs.get("image_grid_thw"),
            kwargs.get("past_key_values"),
        )
        outputs = self.model(logits_to_keep=logits_to_keep, count_npu_time=count_npu_time, **kwargs)
        logits = cast(torch.FloatTensor, self.lm_head(outputs.last_hidden_state))

        loss = None
        if labels is not None:
            loss = self.loss_function(
                **build_loss_kwargs_dynamic(
                    self.loss_function,
                    logits=logits,
                    labels=labels,
                    vocab_size=self.config.text_config.vocab_size,
                    upstream_kwargs=loss_only_kwargs,
                )
            )
        return mirror_output_fields(Qwen3_5CausalLMOutputWithPast, outputs, loss=loss, logits=logits)


AutoModel.register(MobilintQwen3_5TextConfig, MobilintQwen3_5ForCausalLM)
AutoModelForCausalLM.register(MobilintQwen3_5TextConfig, MobilintQwen3_5ForCausalLM)
AutoModel.register(MobilintQwen3_5Config, MobilintQwen3_5ForConditionalGeneration)
AutoModelForImageTextToText.register(MobilintQwen3_5Config, MobilintQwen3_5ForConditionalGeneration)
