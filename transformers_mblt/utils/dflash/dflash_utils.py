"""NPU runtimes and the generation mixin for DFlash block-draft speculative decoding.

A DFlash release pairs a target MXQ and a draft MXQ:

- The target MXQ has two entry points. Entry 0 runs ``(1, n, hidden)`` input embeddings (prefill or verification)
  and returns int8 logits of the last ``npu_logit_rows`` tokens plus the outputs of the
  ``dflash_target_layer_ids`` layers for all ``n`` tokens. Entry 1 replays the recurrent (Gated DeltaNet) state to
  a shorter length; it only reads the length of its input.
- The draft MXQ takes a ``(1, n, 64)`` 0/1 matrix that places the block rows, the ``(1, block, hidden)`` embeddings
  of ``[anchor, mask, ..., mask]``, and the ``(1, n, layers * hidden)`` target features of the newly accepted tokens
  followed by ``block`` zero rows (``n = context + block``), and returns logits of the block.

Embedding lookups run on the host. The target table is ``embed_tokens @ R`` (the rotation folded into the quantized
target) and the draft table is the upstream ``embed_tokens``.
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
from transformers.generation import GenerationConfig, GenerationMixin

from ..eagle3.decoding import prepare_logits_processor
from ..modeling_utils import MobilintModelMixin
from .decoding import DFlashGeneration, DFlashSampler, QuantizedLogits, dflash_generate


class NpuDataCalls:
    """Model calls through NPUData buffers that are acquired once per input shape and reused.

    ``output_specs(inputs)`` lists every output of the call as ``(shape, output index, data type or None for the
    default float32)``. An int8 logits output skips the dequantization to float32; it has one scale for the whole
    tensor, so its argmax is the float argmax. At most ``capacity`` input shapes keep buffers; the least recently
    used is released first.
    """

    def __init__(self, model: Any, output_specs: Callable[[list[np.ndarray]], list[tuple]], capacity: int) -> None:
        self.model, self.output_specs, self.capacity = model, output_specs, capacity
        self.buffers: dict[tuple, tuple[list[Any], list[Any]]] = {}

    def infer(self, inputs: list[np.ndarray], cache_size: int) -> list[np.ndarray]:
        key = tuple(x.shape for x in inputs)
        if key in self.buffers:
            self.buffers[key] = self.buffers.pop(key)
        else:
            if len(self.buffers) >= self.capacity:
                del self.buffers[next(iter(self.buffers))]
            sources = [self.model.acquire_input_npu_data(list(x.shape), i, False) for i, x in enumerate(inputs)]
            sinks = [
                self.model.acquire_output_npu_data(shape, i, False, *([dtype] if dtype else []))
                for shape, i, dtype in self.output_specs(inputs)
            ]
            self.buffers[key] = (sources, sinks)
        sources, sinks = self.buffers[key]
        for source, x in zip(sources, inputs):
            source[...] = x.reshape(source.shape)
        self.model.infer_npu_data(sources, sinks, cache_size=cache_size)
        return [np.asarray(sink[...]) for sink in sinks]


def _logits_scale(model: Any) -> Optional[float]:
    """The logits output's quantization scale when it is one positive symmetric value, else ``None``.

    Only then does an int8 readback keep the float logits' order (greedy argmax needs no scale) and dequantize with
    one multiplication; otherwise the logits are read back as float32.
    """
    scale = model.get_output_scale()[0]
    if scale.is_uniform and not scale.is_asymmetric and float(scale.scale) > 0:
        return float(scale.scale)
    return None


def _embedding_rows(embedding: nn.Embedding, tokens: Sequence[int]) -> np.ndarray:
    """``(1, len(tokens), hidden)`` float32 rows; bfloat16 tables widen exactly."""
    with torch.no_grad():
        rows = embedding.weight[torch.as_tensor(np.asarray(tokens, dtype=np.int64))]
    return np.ascontiguousarray(rows.to(torch.float32).numpy()[None])


class MobilintDFlashTargetModel(MobilintModelMixin):
    """The target MXQ: entry 0 runs tokens (prefill or verification), entry 1 replays the recurrent state."""

    npu_backend_prefix = "base_"

    def __init__(self, config, *args, **kwargs) -> None:
        # The parent launches the MXQ (unless ``no_launch``), which binds the compiled shapes in ``launch``.
        super().__init__(config, *args, **kwargs)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.embed_tokens.weight.requires_grad = False

    @property
    def hidden_outputs(self) -> int:
        return len(self.config.dflash_target_layer_ids)

    def launch(self) -> None:
        super().launch()
        self._bind_mxq()

    def _bind_mxq(self) -> None:
        from qbruntime import DataType

        config, model = self.config, self.npu_backend.mxq_model
        if model.get_num_model_variants() != 2:
            raise ValueError(f"{config.base_mxq_path}: expected 2 entry points (main and state replay)")
        main = model.get_model_variant_handle(0)
        buffer = main.get_input_buffer_info()[0]
        self.max_sequence = min(config.npu_max_sequence, int(buffer.max_width or buffer.original_width))
        widths = [int(shape[-1]) for shape in main.get_model_output_shape()]
        expected = [config.vocab_size] + [config.hidden_size] * self.hidden_outputs
        if widths != expected:
            raise ValueError(f"{config.base_mxq_path}: output widths {widths}, expected {expected}")
        self.replay_channels = int(model.get_model_variant_handle(1).get_model_input_shape()[0][-1])
        self.logits_scale = _logits_scale(model)
        logits_dtype = DataType.Int8 if self.logits_scale is not None else None

        def output_specs(inputs: list[np.ndarray]) -> list[tuple]:
            rows = int(inputs[0].shape[1])
            logits = ([1, min(config.npu_logit_rows, rows), config.vocab_size], 0, logits_dtype)
            hidden = [([1, rows, config.hidden_size], i, None) for i in range(1, 1 + self.hidden_outputs)]
            return [logits] + hidden

        self.calls = NpuDataCalls(model, output_specs, capacity=8)

    def get_input_embeddings(self) -> nn.Module:
        return self.embed_tokens

    def reset(self) -> None:
        """Start a new prompt: clear the attention cache tail and the recurrent state."""
        self.npu_backend.mxq_model.reset_fixed_tail_cache_memory()

    def forward(
        self, tokens: Sequence[int], cache: int, features_out: Optional[np.ndarray] = None
    ) -> tuple[QuantizedLogits, np.ndarray]:
        """Run ``tokens`` at cache position ``cache``.

        Returns ``(logits, features)``: the logits after each of the last tokens that have them (the target returns
        logits for the last ``npu_logit_rows`` rows of a call, so all of a verification call's tokens and the last of
        a prefill chunk's) and the concatenated hidden outputs ``(len(tokens), hidden_outputs * hidden)`` that the
        draft takes.
        """
        config, count = self.config, len(tokens)
        if not 0 < count <= self.max_sequence or cache + count > config.npu_max_cache:
            raise ValueError(f"target call of {count} tokens at cache {cache} exceeds the compiled limits")
        padded = list(tokens)
        if count < config.npu_verify_tokens:
            if cache + config.npu_verify_tokens > config.npu_max_cache:
                raise ValueError("a call shorter than the logits rows cannot run at the end of the cache")
            padded += [config.npu_padding_token_id] * (config.npu_verify_tokens - count)
        rows = len(padded)
        values = self.calls.infer([_embedding_rows(self.embed_tokens, padded)], cache)
        logits = values[0].reshape(-1, config.vocab_size)
        # Logits rows cover the padded positions [rows - len(logits), rows); keep the ones of real tokens.
        logits = logits[: count - (rows - len(logits))]
        layers = [value.reshape(rows, config.hidden_size)[:count] for value in values[1:]]
        destination = (
            features_out.reshape(count, self.hidden_outputs, config.hidden_size) if features_out is not None else None
        )
        features = np.stack(layers, axis=1, out=destination).reshape(count, -1)
        if count < rows:
            self.replay(count, cache)
        return QuantizedLogits(logits, self.logits_scale), features

    def replay(self, kept: int, cache: int) -> None:
        """Set the recurrent state to the one after the first ``kept`` tokens of the last call at ``cache``."""
        self.npu_backend.mxq_model.infer([np.zeros((1, kept, self.replay_channels), np.float32)], cache_size=cache)


class MobilintDFlashDraftModel(MobilintModelMixin):
    """The block draft MXQ: proposes ``dflash_block_size - 1`` tokens after an anchor token.

    Its attention cache keeps the earlier context, so each call only sends what the target accepted since the last
    call (longer contexts are sent in chunks of ``max_context``).
    """

    npu_backend_prefix = "draft_"
    PLACEMENT_CHANNELS = 64

    def __init__(self, config, *args, **kwargs) -> None:
        # The parent launches the MXQ (unless ``no_launch``), which binds the compiled shapes in ``launch``.
        super().__init__(config, *args, **kwargs)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.embed_tokens.weight.requires_grad = False

    @property
    def block_size(self) -> int:
        return int(self.config.dflash_block_size)

    @property
    def feature_channels(self) -> int:
        return self.config.hidden_size * len(self.config.dflash_target_layer_ids)

    def launch(self) -> None:
        super().launch()
        self._bind_mxq()

    def _bind_mxq(self) -> None:
        config = self.config
        handle = self.npu_backend.mxq_model.get_model_variant_handle(0)
        self.channels = [int(shape[-1]) for shape in handle.get_model_input_shape()]
        expected = {self.PLACEMENT_CHANNELS, config.hidden_size, self.feature_channels}
        if set(self.channels) != expected:
            raise ValueError(f"{config.draft_mxq_path}: input widths {self.channels}, expected {sorted(expected)}")
        self.max_context = (
            min(
                int(buffer.max_width)
                for buffer, channel in zip(handle.get_input_buffer_info(), self.channels)
                if channel != config.hidden_size
            )
            - self.block_size
        )
        self.logits_scale = _logits_scale(self.npu_backend.mxq_model)
        self.round_inputs, self.prompt_inputs, self.mask_rows = {}, None, None

    def get_input_embeddings(self) -> nn.Module:
        return self.embed_tokens

    def _mask_rows(self) -> np.ndarray:
        # Built lazily: the embedding weights are loaded after the backend launches.
        if self.mask_rows is None:
            mask = [self.config.dflash_mask_token_id] * (self.block_size - 1)
            self.mask_rows = _embedding_rows(self.embed_tokens, mask)
        return self.mask_rows

    def _input_shapes(self, context_len: int) -> list[tuple[int, int, int]]:
        hidden = self.config.hidden_size
        return [
            (1, self.block_size if width == hidden else context_len + self.block_size, width) for width in self.channels
        ]

    def _set_padding_and_masks(self, arrays: dict[int, np.ndarray], context_len: int) -> None:
        block = np.arange(self.block_size)
        placement = arrays[self.PLACEMENT_CHANNELS]
        placement.fill(0)
        placement[0, context_len + block, block] = 1
        arrays[self.feature_channels][:, context_len:] = 0
        arrays[self.config.hidden_size][:, 1:] = self._mask_rows()

    def _inputs(self, context_len: int) -> tuple[dict[int, np.ndarray], Optional[tuple]]:
        """Host input views and, for round-sized contexts, the fixed-shape NPUData for one draft call."""
        shapes = self._input_shapes(context_len)
        if context_len > self.block_size:
            if self.prompt_inputs is None:
                self.prompt_inputs = [np.empty(shape, np.float32) for shape in self._input_shapes(self.max_context)]
            arrays = {
                width: data[:, : shape[1]] for width, data, shape in zip(self.channels, self.prompt_inputs, shapes)
            }
            return arrays, None

        if context_len not in self.round_inputs:
            from qbruntime import DataType

            model = self.npu_backend.mxq_model
            sources = [model.acquire_input_npu_data(list(shape), i, False) for i, shape in enumerate(shapes)]
            dtype = [DataType.Int8] if self.logits_scale is not None else []
            sink = model.acquire_output_npu_data([1, self.block_size, self.config.vocab_size], 0, False, *dtype)
            arrays = {width: source[...] for width, source in zip(self.channels, sources)}
            self._set_padding_and_masks(arrays, context_len)
            self.round_inputs[context_len] = arrays, (sources, sink)
        return self.round_inputs[context_len]

    def context_rows(self, count: int) -> np.ndarray:
        """Writable destination for a prompt that fits in a single draft call."""
        arrays, _ = self._inputs(count)
        return arrays[self.feature_channels][0, :count]

    def propose(self, features: np.ndarray, anchor: int, start: int) -> QuantizedLogits:
        """Logits of the ``dflash_block_size - 1`` proposals after ``anchor``, the token at position ``start``."""
        block, model = self.block_size, self.npu_backend.mxq_model
        cache = start - len(features)
        anchor_row = _embedding_rows(self.embed_tokens, [anchor])
        logits, scale = None, None
        for offset in range(0, len(features), self.max_context):
            chunk = features[offset : offset + self.max_context]
            context_len = len(chunk)
            arrays, buffers = self._inputs(context_len)
            # On a direct prefill these views already refer to the same rows.
            np.copyto(arrays[self.feature_channels][0, :context_len], chunk)
            arrays[self.config.hidden_size][:, :1] = anchor_row
            if buffers is None:
                self._set_padding_and_masks(arrays, context_len)
                inputs = [arrays[width] for width in self.channels]
                logits, scale = model.infer(inputs, cache_size=cache + offset)[0], None  # float32 readback
            else:
                sources, sink = buffers
                model.infer_npu_data(sources, [sink], cache_size=cache + offset)
                logits, scale = sink[...], self.logits_scale
        logits = np.asarray(logits).reshape(-1, self.config.vocab_size)
        if len(logits) not in (block - 1, block):
            raise ValueError(f"unexpected draft logits shape {logits.shape}")
        return QuantizedLogits(logits[-(block - 1) :], scale)


class MobilintDFlashGenerationMixin(GenerationMixin):
    """``generate`` for DFlash releases with batch size 1.

    Greedy decoding returns exactly the target's greedy output; ``do_sample=True`` samples with ``temperature``,
    ``top_k`` and ``top_p`` by speculative sampling, so the output follows the target's sampling distribution (see
    :mod:`~transformers_mblt.utils.dflash.decoding`). Beam search, assistant models, custom logits processors and
    stopping criteria are not supported. The child runtimes live at ``dflash_target_model`` and
    ``dflash_draft_model``.
    """

    _UNSUPPORTED_GENERATE_KWARGS = (
        "assistant_model",
        "logits_processor",
        "stopping_criteria",
        "prefix_allowed_tokens_fn",
        "negative_prompt_ids",
    )

    # GenerationConfig fields the loop honors. The sampling knobs only act with do_sample=True, as in upstream; every
    # other field that differs from its default is rejected instead of silently ignored.
    _SUPPORTED_GENERATION_FIELDS = frozenset(
        {
            "max_new_tokens",
            "max_length",
            "eos_token_id",
            "pad_token_id",
            "bos_token_id",
            "do_sample",
            "num_beams",
            "use_cache",
            "temperature",
            "top_k",
            "top_p",
            "transformers_version",
        }
    )

    @property
    def last_dflash_stats(self) -> dict[str, float | int | None]:
        """Statistics of the most recent ``generate`` call (``{}`` before the first)."""
        return dict(getattr(self, "_dflash_stats", {}))

    def _resolve_dflash_generation_config(
        self, generation_config: Optional[GenerationConfig], kwargs: dict[str, Any]
    ) -> GenerationConfig:
        base = generation_config or self.generation_config
        config = GenerationConfig.from_dict(base.to_dict())
        for key in list(kwargs):
            if hasattr(config, key):
                setattr(config, key, kwargs.pop(key))
        if config.do_sample and not (config.temperature or 0) > 1e-5:
            raise ValueError(f"do_sample=True needs a positive temperature; got {config.temperature!r}.")
        if (config.num_beams or 1) != 1:
            raise NotImplementedError("DFlash generation does not support beam search.")
        # Underscore keys are loader internals (``_from_model_config``, or ``_internal_call`` that ``from_pretrained``
        # forwards into a loaded ``generation_config.json``), not generation settings.
        unsupported = sorted(
            key
            for key in config.to_diff_dict()
            if key not in self._SUPPORTED_GENERATION_FIELDS and not key.startswith("_")
        )
        if unsupported:
            raise NotImplementedError(
                f"DFlash generation applies only temperature, top_k and top_p, not {unsupported}; "
                "remove them from the call or generation_config."
            )
        return config

    @torch.no_grad()
    def generate(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        generation_config: Optional[GenerationConfig] = None,
        streamer: Any = None,
        **kwargs: Any,
    ) -> torch.LongTensor:
        """DFlash generation for one prompt; returns the prompt followed by the generated tokens."""
        for name in self._UNSUPPORTED_GENERATE_KWARGS:
            if kwargs.get(name) is not None:
                raise NotImplementedError(f"DFlash generation does not support {name!r}.")
            kwargs.pop(name, None)
        if input_ids is None:
            input_ids = kwargs.pop("inputs", None)
        if input_ids is None:
            raise ValueError("DFlash generation needs input_ids.")
        attention_mask = kwargs.pop("attention_mask", None)
        if input_ids.dim() != 2 or input_ids.shape[0] != 1:
            raise NotImplementedError(
                f"DFlash generation supports batch size 1; got input_ids {tuple(input_ids.shape)}."
            )
        if attention_mask is not None and not bool(attention_mask.all()):
            raise NotImplementedError("DFlash generation does not support padded prompts.")
        eos_requested = "eos_token_id" in kwargs  # an explicit None turns EOS stopping off
        config = self._resolve_dflash_generation_config(generation_config, kwargs)
        if kwargs:
            raise NotImplementedError(f"DFlash generation does not support {sorted(kwargs)}.")

        prompt = input_ids[0].tolist()
        max_new_tokens = config.max_new_tokens
        if max_new_tokens is None:
            max_new_tokens = (config.max_length or self.config.npu_max_cache) - len(prompt)
        eos = config.eos_token_id
        if eos is None and not eos_requested:
            eos = getattr(self.config, "eos_token_id", None)
        eos = [] if eos is None else [eos] if isinstance(eos, int) else list(eos)

        sampler = None
        if config.do_sample:
            processors = prepare_logits_processor(config.temperature, 0.0, config.top_p or 0.0, config.top_k or 0)
            sampler = DFlashSampler(processors)

        if streamer is not None:
            streamer.put(input_ids.cpu())
        generation: DFlashGeneration = dflash_generate(
            self.dflash_target_model,
            self.dflash_draft_model,
            prompt,
            int(max_new_tokens),
            eos_token_ids=eos,
            block_size=int(self.config.dflash_block_size),
            max_cache=int(self.config.npu_max_cache),
            sampler=sampler,
            on_tokens=(lambda tokens: streamer.put(torch.tensor(tokens, dtype=torch.long))) if streamer else None,
        )
        if streamer is not None:
            streamer.end()
        self._dflash_stats = generation.stats()
        generated = torch.tensor([generation.tokens], dtype=input_ids.dtype, device=input_ids.device)
        return torch.cat([input_ids, generated], dim=-1)
