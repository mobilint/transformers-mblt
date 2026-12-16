"""Host-only stand-ins for the Qwen3.5 MXQs, computed by a tiny upstream Transformers Qwen3.5 model.

:class:`ReferencePairMxq` behaves like the qbcompiler ``--part pair`` language MXQ as the runtime exposes it:

- one ``inputs_embeds`` input; qbruntime picks the prefill or decode variant, so every call looks the same;
- the KV cache, the Gated DeltaNet recurrent states and the convolution histories persist per ``cache_id`` between
  calls; ``reset_fixed_tail_cache_memory`` zeroes the states (``FixedTailCache``), and ``cache_size`` only says where
  the new tokens go in the KV cache;
- the RoPE table is baked: the positions of the tokens at KV slots ``[p, p + S)`` are ``table[:, p:p + S]``.

It refuses what the device would silently get wrong: a new sequence (``cache_size == 0``) on a state that was not
reset, and a ``cache_size`` that rewinds a sequence whose recurrent state already moved on.

:class:`ReferenceVisionMxq` runs the upstream vision tower on the folded ``(1, N, C*T*P*P)`` patches of one image.
"""

from __future__ import annotations

import copy
import inspect
from types import SimpleNamespace
from typing import Optional

import numpy as np
import pytest
import qbruntime
import torch
from transformers.cache_utils import DynamicCache
from transformers.models.qwen3_5 import modeling_qwen3_5 as upstream_qwen3_5


@pytest.fixture
def no_npu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Load Mobilint Qwen3.5 models without an NPU: no backend, no MXQ signature checks."""
    from transformers_mblt._npu import MobilintNPUBackend
    from transformers_mblt.models.qwen3_5 import modeling_qwen3_5

    monkeypatch.setattr(MobilintNPUBackend, "create", lambda self: None)
    monkeypatch.setattr(MobilintNPUBackend, "launch", lambda self: None)
    monkeypatch.setattr(modeling_qwen3_5.MobilintQwen3_5PairDecoderMixin, "_bind_pair_mxq", lambda self: None)
    monkeypatch.setattr(modeling_qwen3_5.MobilintQwen3_5VisionModel, "_bind_vision_mxq", lambda self: None)


def greedy_tokens(model, *, max_new_tokens: int = 6, **inputs) -> list[int]:
    """The tokens ``generate`` appends greedily, exactly ``max_new_tokens`` of them."""
    output = model.generate(**inputs, max_new_tokens=max_new_tokens, min_new_tokens=max_new_tokens, do_sample=False)
    return output[0, inputs["input_ids"].shape[1] :].tolist()


def new_reference_cache(config):
    """An empty upstream cache: Transformers 5.2-5.x ship ``Qwen3_5DynamicCache``, later ones use ``DynamicCache``."""
    cache_cls = getattr(upstream_qwen3_5, "Qwen3_5DynamicCache", None)
    return DynamicCache(config=config) if cache_cls is None else cache_cls(config=config)


IMAGE_TOKEN_ID, VIDEO_TOKEN_ID, VISION_START_ID, VISION_END_ID = 300, 301, 298, 299
VOCAB_SIZE = 320


def tiny_text_config(**overrides) -> dict:
    config = dict(
        vocab_size=VOCAB_SIZE,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_conv_kernel_dim=4,
        max_position_embeddings=4096,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000000,
            "partial_rotary_factor": 0.25,
            "mrope_interleaved": True,
            "mrope_section": [2, 1, 1],
        },
        eos_token_id=5,
        pad_token_id=0,
        attn_output_gate=True,
    )
    config.update(overrides)
    return config


def tiny_vision_config() -> dict:
    return dict(
        depth=1,
        hidden_size=32,
        intermediate_size=64,
        num_heads=2,
        out_hidden_size=64,
        patch_size=16,
        spatial_merge_size=2,
        temporal_patch_size=2,
        in_channels=3,
        num_position_embeddings=64,
        deepstack_visual_indexes=[],
    )


def tiny_vl_config_kwargs() -> dict:
    return dict(
        text_config=tiny_text_config(),
        vision_config=tiny_vision_config(),
        image_token_id=IMAGE_TOKEN_ID,
        video_token_id=VIDEO_TOKEN_ID,
        vision_start_token_id=VISION_START_ID,
        vision_end_token_id=VISION_END_ID,
    )


def static_vl_prompt(text_tokens: list[int], *, image_tokens: int = 64) -> torch.Tensor:
    """``<|im_start|>user\\n<|vision_start|>`` + image placeholders + ``<|vision_end|>`` + text, as token ids."""
    prefix = [1, 2, 3, VISION_START_ID]
    return torch.tensor([prefix + [IMAGE_TOKEN_ID] * image_tokens + [VISION_END_ID] + text_tokens])


def mm_token_type_ids(input_ids: torch.Tensor) -> torch.Tensor:
    return (input_ids == IMAGE_TOKEN_ID).long()


class _VariantHandle:
    def __init__(self, input_shapes, output_shapes):
        self._input_shapes, self._output_shapes = input_shapes, output_shapes

    def get_model_input_shape(self):
        return self._input_shapes

    def get_model_output_shape(self):
        return self._output_shapes


class ReferencePairMxq:
    """The language pair MXQ, computed by an upstream ``Qwen3_5TextModel`` and LM head (see the module docstring)."""

    def __init__(
        self, text_model, lm_head, position_table: torch.Tensor, *, max_cache: int = 512, max_width: int = 128
    ):
        self.text_model, self.lm_head = text_model, lm_head
        self.position_table = position_table  # (3, max_cache) M-RoPE positions by KV slot
        self.hidden_size = int(text_model.config.hidden_size)
        self.vocab_size = int(lm_head.out_features)
        self.max_cache, self.max_width = max_cache, max_width
        self.slots: dict[int, dict] = {}
        self.calls: list[tuple[int, int, int]] = []  # (cache_id, cache_size, tokens)
        self.resets: list[int] = []

    # --- runtime metadata ---------------------------------------------------------------------------------------
    def get_model_variant_handle(self, index: int):
        return _VariantHandle([(1, -1, self.hidden_size)], [(1, -1, self.vocab_size)])

    def get_model_input_shape(self):
        return [(1, -1, self.hidden_size)]

    def get_model_output_shape(self):
        return [(1, -1, self.vocab_size)]

    def get_input_buffer_info(self):
        return [SimpleNamespace(max_width=self.max_width, max_cache_size=self.max_cache, original_width=self.max_width)]

    def get_cache_infos(self):
        return [
            SimpleNamespace(name="kv_3", size=1, num_batches=1, cache_type=qbruntime.CacheType.Default, layer_hash="a"),
            SimpleNamespace(
                name="recurrent_state_0",
                size=1,
                num_batches=1,
                cache_type=qbruntime.CacheType.FixedTailCache,
                layer_hash="b",
            ),
        ]

    # --- cache memory -------------------------------------------------------------------------------------------
    def _slot(self, cache_id: int) -> dict:
        return self.slots.setdefault(int(cache_id), {"cache": None, "length": 0, "state_zeroed": False})

    def reset_fixed_tail_cache_memory(self, cache_id: int = 0) -> None:
        self.resets.append(int(cache_id))
        slot = self._slot(cache_id)
        slot.update(cache=new_reference_cache(self.text_model.config), length=0, state_zeroed=True)

    def dump_cache_memory(self, cache_id: int = 0) -> list:
        return [copy.deepcopy(self._slot(cache_id))]

    def load_cache_memory(self, buffers: list, cache_id: int = 0) -> None:
        self.slots[int(cache_id)] = copy.deepcopy(buffers[0])

    # --- inference ----------------------------------------------------------------------------------------------
    def logits(self, embeds: torch.Tensor, cache: DynamicCache, start: int) -> torch.Tensor:
        count = embeds.shape[1]
        rows = self.position_table[:, start : start + count]
        text_rows = torch.arange(start, start + count)[None]
        position_ids = torch.cat([text_rows, rows], dim=0)[:, None, :]  # (4, 1, S): text row + T/H/W rows
        with torch.no_grad():
            hidden = self.text_model(
                inputs_embeds=embeds, position_ids=position_ids, past_key_values=cache, use_cache=True
            ).last_hidden_state
            return self.lm_head(hidden)

    def infer(self, inputs, outputs=None, cache_size: int = 0, *args):
        del outputs, args
        cache_id = 0
        embeds = torch.from_numpy(np.asarray(inputs[0], dtype=np.float32)).reshape(1, -1, self.hidden_size)
        slot = self._slot(cache_id)
        if cache_size == 0:
            if not slot["state_zeroed"]:
                raise AssertionError("a new sequence started without reset_fixed_tail_cache_memory")
        elif cache_size != slot["length"]:
            raise AssertionError(
                f"cache_size {cache_size} does not continue the slot's sequence of {slot['length']} tokens; "
                "the recurrent state cannot be rewound"
            )
        slot["state_zeroed"] = False
        self.calls.append((cache_id, int(cache_size), int(embeds.shape[1])))
        logits = self.logits(embeds, slot["cache"], int(cache_size))
        slot["length"] = int(cache_size) + int(embeds.shape[1])
        return [logits.numpy()]


class ReferenceVisionMxq:
    """The static vision MXQ: folded patches ``(1, N, fold)`` of one image -> merged embeddings."""

    def __init__(self, visual, grid_thw: list[int], fold_width: int):
        self.visual, self.grid_thw, self.fold_width = visual, grid_thw, fold_width
        self.calls = 0

    def get_model_variant_handle(self, index: int):
        patches = int(np.prod(self.grid_thw))
        return _VariantHandle([(1, patches, self.fold_width)], [(1, patches // 4, -1)])

    def infer(self, inputs, *args):
        self.calls += 1
        patches = torch.from_numpy(np.asarray(inputs[0])).reshape(-1, self.fold_width)
        with torch.no_grad():
            output = self.visual(patches, grid_thw=torch.tensor([self.grid_thw]), return_dict=True)
        return [output.pooler_output.numpy()]


def baked_position_table(
    model, input_ids: torch.Tensor, image_grid_thw: Optional[torch.Tensor], size: int
) -> torch.Tensor:
    """The table a static build bakes: the traced prompt's M-RoPE positions, then ``slot + rope_delta``."""
    if image_grid_thw is None:
        return torch.arange(size)[None].expand(3, -1).clone()
    kwargs = dict(
        mm_token_type_ids=mm_token_type_ids(input_ids),
        image_grid_thw=image_grid_thw,
        attention_mask=torch.ones_like(input_ids),
    )
    accepted = inspect.signature(model.model.get_rope_index).parameters
    positions, deltas = model.model.get_rope_index(input_ids, **{k: v for k, v in kwargs.items() if k in accepted})
    table = torch.arange(size)[None].expand(3, -1).clone() + int(deltas.reshape(-1)[0])
    table[:, : positions.shape[-1]] = positions[:, 0]
    return table
