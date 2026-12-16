"""Hardware-free tests for the Mobilint Gemma 4 language model: the host side of the language MXQ.

The MXQ is replaced by :class:`ReferenceLanguageMxq`, which computes it with a tiny upstream Gemma 4 text model: the
decoder and LM head on the scaled token embeddings and the scaled per-layer embeddings, without the final logit
soft-capping.
"""

from __future__ import annotations

import copy
import importlib.util
from types import SimpleNamespace

import pytest

if importlib.util.find_spec("transformers.models.gemma4") is None:
    pytest.skip("Installed transformers has no Gemma 4.", allow_module_level=True)

import numpy as np  # noqa: E402
import qbruntime  # noqa: E402
import torch  # noqa: E402
from safetensors.torch import save_file  # noqa: E402
from transformers import AutoModelForCausalLM  # noqa: E402
from transformers.cache_utils import DynamicCache  # noqa: E402
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig  # noqa: E402
from transformers.models.gemma4.modeling_gemma4 import Gemma4ForCausalLM  # noqa: E402

import transformers_mblt  # noqa: E402
from tests.transformers._fake_mxq import FakeBackend  # noqa: E402
from transformers_mblt._npu import MobilintNPUBackend  # noqa: E402
from transformers_mblt.models.gemma4.configuration_gemma4 import MobilintGemma4TextConfig  # noqa: E402
from transformers_mblt.utils.cache_utils import MobilintCache  # noqa: E402

VOCAB_SIZE, HIDDEN, LAYERS, PLE = 320, 64, 6, 16


def tiny_text_config(**overrides) -> dict:
    config = dict(
        vocab_size=VOCAB_SIZE,
        vocab_size_per_layer_input=VOCAB_SIZE,
        hidden_size=HIDDEN,
        hidden_size_per_layer_input=PLE,
        intermediate_size=128,
        num_hidden_layers=LAYERS,  # five sliding-window layers and one full-attention layer
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        global_head_dim=32,
        sliding_window=8,
        final_logit_softcapping=30.0,
        eos_token_id=5,
        pad_token_id=0,
    )
    config.update(overrides)
    return config


class ReferenceLanguageMxq:
    """The language MXQ as the runtime exposes it, computed by an upstream ``Gemma4ForCausalLM``.

    Inputs: ``(1, S, hidden)`` and the per-layer embeddings, layer-major ``(layers, S, ple)`` (``header=True``) or
    flat ``(1, S, layers * ple)``. The KV cache persists per ``cache_id``; ``cache_size`` is the number of tokens
    already in it. Returns raw LM-head logits for every token.
    """

    def __init__(self, reference: Gemma4ForCausalLM, *, header: bool = True, max_width: int = 128):
        self.reference, self.header, self.max_width = reference, header, max_width
        self.slots: dict[int, DynamicCache] = {}
        self.calls: list[tuple[int, int, int]] = []  # (cache_id, cache_size, tokens)

    def get_model_input_shape(self):
        ple_shape = (LAYERS, -1, PLE) if self.header else (1, -1, LAYERS * PLE)
        return [(1, -1, HIDDEN), ple_shape]

    def get_model_output_shape(self):
        return [(1, -1, VOCAB_SIZE)]

    def get_input_buffer_info(self):
        info = SimpleNamespace(max_width=self.max_width, max_cache_size=512, original_width=self.max_width)
        return [info, info]

    def get_cache_infos(self):
        return [
            SimpleNamespace(name="kv_0", size=1, num_batches=1, cache_type=qbruntime.CacheType.Default, layer_hash="a")
        ]

    def dump_cache_memory(self, cache_id: int = 0) -> list:
        return [copy.deepcopy(self.slots.get(int(cache_id)))]

    def load_cache_memory(self, buffers: list, cache_id: int = 0) -> None:
        self.slots[int(cache_id)] = copy.deepcopy(buffers[0])

    def _run(self, embeds: torch.Tensor, per_layer: torch.Tensor, cache_id: int, cache_size: int) -> torch.Tensor:
        count = embeds.shape[1]
        cache = self.slots.get(cache_id)
        if cache_size == 0 or cache is None:
            assert cache_size == 0, "tokens were appended to a KV slot that holds no sequence"
            cache = self.slots[cache_id] = DynamicCache(config=self.reference.config)
        else:
            assert cache.get_seq_length() == cache_size, "cache_size does not continue the slot's sequence"
        self.calls.append((cache_id, cache_size, count))
        with torch.no_grad():
            hidden = self.reference.model(
                inputs_embeds=embeds,
                per_layer_inputs=per_layer,
                position_ids=torch.arange(cache_size, cache_size + count)[None],
                past_key_values=cache,
                use_cache=True,
            ).last_hidden_state
            return self.reference.lm_head(hidden)[0]

    def infer(self, inputs, outputs=None, cache_size: int = 0, batch_params=None):
        del outputs
        embeds = torch.from_numpy(np.asarray(inputs[0], dtype=np.float32)).reshape(1, -1, HIDDEN)
        total = embeds.shape[1]
        per_layer = torch.from_numpy(np.asarray(inputs[1], dtype=np.float32))
        expected = (LAYERS, total, PLE) if self.header else (1, total, LAYERS * PLE)
        assert tuple(per_layer.shape) == expected, f"per-layer input {tuple(per_layer.shape)} is not {expected}"
        per_layer = per_layer.transpose(0, 1) if self.header else per_layer.reshape(total, LAYERS, PLE)
        per_layer = per_layer[None]  # (1, S, layers, ple), as upstream takes it

        if batch_params is None:
            return [self._run(embeds, per_layer, 0, int(cache_size))[None].numpy()]
        rows, start = [], 0
        for param in batch_params:
            end = start + int(param.sequence_length)
            rows.append(
                self._run(embeds[:, start:end], per_layer[:, start:end], int(param.cache_id), int(param.cache_size))
            )
            start = end
        return [torch.cat(rows).numpy()]


@pytest.fixture
def no_npu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Load the Mobilint model without an NPU: the test installs the reference MXQ afterwards."""
    monkeypatch.setattr(MobilintNPUBackend, "create", lambda self: None)
    monkeypatch.setattr(MobilintNPUBackend, "launch", lambda self: None)


def _reference(**overrides) -> Gemma4ForCausalLM:
    torch.manual_seed(0)
    config = Gemma4TextConfig(**tiny_text_config(**overrides))
    config._attn_implementation = "eager"
    return Gemma4ForCausalLM(config).eval()


def _load(path, reference, *, header: bool = True, slots: int = 1, **config_overrides):
    MobilintGemma4TextConfig(**tiny_text_config(**config_overrides)).save_pretrained(path)
    save_file(
        {
            "model.embed_tokens.weight": reference.model.embed_tokens.weight.detach().clone(),
            "model.embed_tokens_per_layer.weight": reference.model.embed_tokens_per_layer.weight.detach().clone(),
        },
        str(path / "model.safetensors"),
    )
    transformers_mblt.register()
    model = AutoModelForCausalLM.from_pretrained(str(path))  # MobilintConfigMixin configs need a str path
    mxqs = [ReferenceLanguageMxq(reference, header=header) for _ in range(slots)]
    model.npu_backend = FakeBackend(mxqs[0], n_slots=slots)
    model.npu_backend.mxq_models = mxqs
    return model, mxqs


def _greedy(model, *, max_new_tokens: int = 6, **inputs) -> list[list[int]]:
    output = model.generate(**inputs, max_new_tokens=max_new_tokens, min_new_tokens=max_new_tokens, do_sample=False)
    return output[:, inputs["input_ids"].shape[1] :].tolist()


PROMPT = torch.tensor([[2, 11, 12, 13, 40, 41, 42, 43, 44, 14, 13, 11, 16, 13]])


@pytest.mark.usefixtures("no_npu")
@pytest.mark.parametrize("header", [True, False], ids=["header", "flat"])
def test_logits_and_greedy_generation_match_upstream(tmp_path, header: bool) -> None:
    reference = _reference()
    mask = torch.ones_like(PROMPT)
    with torch.no_grad():
        expected_logits = reference(input_ids=PROMPT).logits
    expected_tokens = _greedy(reference, input_ids=PROMPT, attention_mask=mask)

    model, (mxq,) = _load(tmp_path, reference, header=header)
    assert type(model).__name__ == "MobilintGemma4ForCausalLM"
    logits = model(input_ids=PROMPT, logits_to_keep=0).logits
    assert float(logits.abs().max()) <= 30.0  # soft-capped on the host
    torch.testing.assert_close(logits, expected_logits, atol=1e-4, rtol=1e-4)

    mxq.calls.clear()
    assert _greedy(model, input_ids=PROMPT, attention_mask=mask) == expected_tokens
    # One prefill, then one token per call on the KV cache.
    assert mxq.calls == [(0, 0, PROMPT.shape[1])] + [(0, PROMPT.shape[1] + i, 1) for i in range(5)]


@pytest.mark.usefixtures("no_npu")
def test_chunked_prefill_slices_both_inputs(tmp_path) -> None:
    reference = _reference()
    input_ids = torch.randint(10, 300, (1, 21), generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        expected = reference(input_ids=input_ids).logits[:, -1]

    model, (mxq,) = _load(tmp_path, reference)
    cache = MobilintCache(model.npu_backend.mxq_models)
    logits = model(input_ids=input_ids, past_key_values=cache, npu_prefill_chunk_size=8, logits_to_keep=1).logits
    assert [call[1:] for call in mxq.calls] == [(0, 8), (8, 8), (16, 5)]
    torch.testing.assert_close(logits[:, -1], expected, atol=1e-4, rtol=1e-4)


@pytest.mark.usefixtures("no_npu")
def test_inputs_embeds_take_per_layer_inputs(tmp_path) -> None:
    reference = _reference()
    model, _ = _load(tmp_path, reference)
    expected = model(input_ids=PROMPT, logits_to_keep=1).logits

    embeds, per_layer = model.embed_input_ids(PROMPT), model.get_per_layer_inputs(PROMPT)
    assert per_layer.shape == (1, PROMPT.shape[1], LAYERS, PLE)
    torch.testing.assert_close(per_layer, reference.model.get_per_layer_inputs(PROMPT, None))
    for value in (per_layer, per_layer.flatten(2)):
        logits = model(inputs_embeds=embeds, per_layer_inputs=value, logits_to_keep=1).logits
        torch.testing.assert_close(logits, expected)

    with pytest.raises(ValueError, match="inputs_embeds needs per_layer_inputs"):
        model(inputs_embeds=embeds)
    with pytest.raises(ValueError, match="cannot specify per_layer_inputs if input_ids"):
        model(input_ids=PROMPT, per_layer_inputs=per_layer)


@pytest.mark.usefixtures("no_npu")
def test_generation_from_embeddings_matches_generation_from_ids(tmp_path) -> None:
    model, _ = _load(tmp_path, _reference())
    mask = torch.ones_like(PROMPT)
    expected = _greedy(model, input_ids=PROMPT, attention_mask=mask)
    output = model.generate(
        inputs_embeds=model.embed_input_ids(PROMPT),
        per_layer_inputs=model.get_per_layer_inputs(PROMPT),
        attention_mask=mask,
        max_new_tokens=6,
        min_new_tokens=6,
        do_sample=False,
    )
    assert output.tolist() == expected


@pytest.mark.usefixtures("no_npu")
def test_single_row_left_padding_stays_out_of_the_kv_cache(tmp_path) -> None:
    reference = _reference()
    model, (mxq,) = _load(tmp_path, reference)
    ones = torch.ones_like(PROMPT)
    expected_logits = model(input_ids=PROMPT, logits_to_keep=0).logits
    expected_tokens = _greedy(model, input_ids=PROMPT, attention_mask=ones)

    padded = torch.cat([torch.zeros((1, 3), dtype=torch.long), PROMPT], dim=1)
    mask = torch.cat([torch.zeros((1, 3), dtype=torch.long), ones], dim=1)
    mxq.calls.clear()
    logits = model(input_ids=padded, attention_mask=mask, logits_to_keep=0).logits
    assert mxq.calls == [(0, 0, PROMPT.shape[1])]
    assert bool(torch.isneginf(logits[:, :3]).all())
    torch.testing.assert_close(logits[:, 3:], expected_logits)
    assert _greedy(model, input_ids=padded, attention_mask=mask) == expected_tokens


@pytest.mark.usefixtures("no_npu")
def test_launch_reads_the_per_layer_layout(tmp_path) -> None:
    model, _ = _load(tmp_path, _reference(), header=False)
    model.npu_backend.launch = lambda: None
    model.launch()
    assert model._ple_header_layout is False


@pytest.mark.usefixtures("no_npu")
def test_batched_generation_routes_each_rows_per_layer_inputs(tmp_path) -> None:
    reference = _reference()
    short = PROMPT[:, :9]
    expected = [_greedy(reference, input_ids=ids, attention_mask=torch.ones_like(ids))[0] for ids in (PROMPT, short)]

    model, _ = _load(tmp_path, reference, slots=2, max_batch_size=2)
    pad = PROMPT.shape[1] - short.shape[1]
    input_ids = torch.cat([PROMPT, torch.cat([torch.zeros((1, pad), dtype=torch.long), short], dim=1)])
    mask = torch.ones_like(input_ids)
    mask[1, :pad] = 0
    assert _greedy(model, input_ids=input_ids, attention_mask=mask) == expected


@pytest.mark.usefixtures("no_npu")
def test_an_mxq_with_other_inputs_is_refused(tmp_path) -> None:
    model, (mxq,) = _load(tmp_path, _reference())
    mxq.get_model_input_shape = lambda: [(1, -1, HIDDEN)]
    with pytest.raises(ValueError, match="takes the token embeddings .* and then the per-layer embeddings"):
        model(input_ids=PROMPT)

    mxq.get_model_input_shape = lambda: [(1, -1, HIDDEN), (LAYERS + 1, -1, PLE)]
    with pytest.raises(ValueError, match="does not match this config"):
        model(input_ids=PROMPT)
