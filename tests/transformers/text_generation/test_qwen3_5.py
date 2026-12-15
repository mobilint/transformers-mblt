"""Hardware-free tests for the Mobilint Qwen3.5 language model: the pair MXQ's host side and its recurrent state.

The pair MXQ is replaced by :class:`tests.transformers._qwen3_5_reference.ReferencePairMxq`, which computes it with a
tiny upstream Qwen3.5 and refuses to start a sequence on a recurrent state that was not reset.
"""

from __future__ import annotations

import importlib.util
from types import SimpleNamespace

import pytest

if importlib.util.find_spec("transformers.models.qwen3_5") is None:
    pytest.skip("Installed transformers has no Qwen3.5 (requires transformers>=5.2.0).", allow_module_level=True)

import qbruntime  # noqa: E402
import torch  # noqa: E402
from safetensors.torch import save_file  # noqa: E402
from transformers import AutoModelForCausalLM  # noqa: E402
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig  # noqa: E402
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM  # noqa: E402

import transformers_mblt  # noqa: E402
from tests.transformers._fake_mxq import FakeBackend  # noqa: E402
from tests.transformers._qwen3_5_reference import (  # noqa: E402
    ReferencePairMxq,
    greedy_tokens,
    no_npu,  # noqa: E402,F401 (pytest fixture)
    tiny_text_config,
)
from transformers_mblt.models.qwen3_5 import modeling_qwen3_5  # noqa: E402
from transformers_mblt.models.qwen3_5.configuration_qwen3_5 import MobilintQwen3_5TextConfig  # noqa: E402
from transformers_mblt.models.qwen3_5.modeling_qwen3_5 import MobilintRecurrentStateCache  # noqa: E402
from transformers_mblt.utils.cache_utils import MobilintCache  # noqa: E402


def _text_reference() -> Qwen3_5ForCausalLM:
    torch.manual_seed(0)
    config = Qwen3_5TextConfig(**tiny_text_config())
    config._attn_implementation = "eager"
    return Qwen3_5ForCausalLM(config).eval()


def _load_text(path, reference, **pair_kwargs):
    MobilintQwen3_5TextConfig(**tiny_text_config()).save_pretrained(path)
    embed = reference.model.embed_tokens.weight.detach().clone()
    save_file({"model.embed_tokens.weight": embed}, str(path / "model.safetensors"))
    model = AutoModelForCausalLM.from_pretrained(str(path))  # MobilintConfigMixin configs need a str path
    table = torch.arange(512)[None].expand(3, -1).clone()
    pair = ReferencePairMxq(reference.model, reference.lm_head, table, **pair_kwargs)
    model.npu_backend = FakeBackend(pair)
    return model, pair


@pytest.mark.usefixtures("no_npu")
def test_text_greedy_generation_matches_upstream(tmp_path) -> None:
    transformers_mblt.register()
    reference = _text_reference()
    input_ids = torch.tensor([[1, 2, 3, 40, 41, 42, 43, 44, 4, 3, 1, 6, 3]])
    expected = greedy_tokens(reference, input_ids=input_ids, attention_mask=torch.ones_like(input_ids))

    model, pair = _load_text(tmp_path, reference)
    assert type(model).__name__ == "MobilintQwen3_5ForCausalLM"
    assert greedy_tokens(model, input_ids=input_ids, attention_mask=torch.ones_like(input_ids)) == expected
    assert pair.resets == [0]


@pytest.mark.usefixtures("no_npu")
def test_left_padding_does_not_advance_the_recurrent_state(tmp_path) -> None:
    reference = _text_reference()
    model, pair = _load_text(tmp_path, reference)
    input_ids = torch.tensor([[1, 2, 3, 40, 41, 42, 43, 44]])
    expected = model(input_ids=input_ids, logits_to_keep=0).logits

    padded = torch.cat([torch.zeros((1, 2), dtype=torch.long), input_ids], dim=1)
    mask = torch.cat([torch.zeros((1, 2), dtype=torch.long), torch.ones_like(input_ids)], dim=1)
    logits = model(input_ids=padded, attention_mask=mask, logits_to_keep=0).logits
    assert pair.calls[-1] == (0, 0, input_ids.shape[1])
    assert bool(torch.isneginf(logits[:, :2]).all())  # padded rows, as in the batched path
    torch.testing.assert_close(logits[:, 2:], expected)


@pytest.mark.usefixtures("no_npu")
def test_a_rewound_cache_is_refused_before_the_mxq_runs(tmp_path) -> None:
    model, pair = _load_text(tmp_path, _text_reference())
    cache = model._get_cache("", 1, 0)
    assert isinstance(cache, MobilintRecurrentStateCache)

    def run(tokens):
        return model(input_ids=torch.tensor([tokens]), past_key_values=cache, logits_to_keep=1).logits[:, -1]

    run([1, 50, 51, 52])
    cache.dump_cache_memory()  # snapshot after 4 tokens
    expected = run([60])

    calls = len(pair.calls)
    cache.set_seq_length(2)
    with pytest.raises(ValueError, match="moved back to 2 tokens.*consumed 5"):
        run([60])
    assert len(pair.calls) == calls

    # A snapshot restores the state with the KV, and a reset starts over: neither is a rewind.
    cache.load_cache_memory()
    torch.testing.assert_close(run([60]), expected)
    cache.reset()
    run([1, 50])


@pytest.mark.usefixtures("no_npu")
def test_chunked_prefill_carries_the_state_between_chunks(tmp_path) -> None:
    reference = _text_reference()
    input_ids = torch.randint(10, 290, (1, 21), generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        expected = reference(input_ids=input_ids).logits[:, -1]

    model, pair = _load_text(tmp_path, reference)
    cache = MobilintCache(model.npu_backend.mxq_models)
    logits = model(input_ids=input_ids, past_key_values=cache, npu_prefill_chunk_size=8, logits_to_keep=1).logits
    assert [call[1:] for call in pair.calls] == [(0, 8), (8, 8), (16, 5)]
    # Upstream's own chunked Gated DeltaNet differs from its one-shot pass by a few 1e-3 on Transformers 5.2.
    torch.testing.assert_close(logits[:, -1], expected, atol=1e-2, rtol=1e-2)


@pytest.mark.usefixtures("no_npu")
def test_interleaved_caches_keep_their_own_recurrent_state(tmp_path) -> None:
    reference = _text_reference()
    model, _pair = _load_text(tmp_path, reference)
    first, second = torch.tensor([[1, 50, 51, 52]]), torch.tensor([[1, 60, 61, 62, 63, 64]])

    def run(cache, tokens):
        return model(input_ids=tokens, past_key_values=cache, logits_to_keep=1).logits[:, -1]

    alone = MobilintCache(model.npu_backend.mxq_models)
    run(alone, first)
    expected = run(alone, torch.tensor([[70]]))

    a, b = MobilintCache(model.npu_backend.mxq_models), MobilintCache(model.npu_backend.mxq_models)
    run(a, first)
    run(b, second)  # takes the slot: saves a (KV and state), zeroes the state for b
    run(None, torch.tensor([[1, 2, 3]]))  # a cacheless forward also starts from a zeroed state
    torch.testing.assert_close(run(a, torch.tensor([[70]])), expected)


@pytest.mark.usefixtures("no_npu")
@pytest.mark.parametrize(
    ("problem", "message"),
    [
        ("basis", "unrotated_float32"),
        ("dtype", "float64"),
        ("shape", "float64"),
        ("nonfinite", "finite"),
        ("pickle", "data-only"),
        ("late_precision", "before vision insertion"),
    ],
)
def test_spin_r1_rejects_invalid_sidecars_before_inference(tmp_path, monkeypatch, problem, message) -> None:
    import numpy as np

    model, pair = _load_text(tmp_path, _text_reference())
    hidden_size = model.config.hidden_size
    matrix = np.eye(hidden_size, dtype=np.float64)
    basis = "already_rotated" if problem == "basis" else "unrotated_float32"
    if problem == "dtype":
        matrix = matrix.astype(np.float32)
    elif problem == "shape":
        matrix = matrix[:, :-1]
    elif problem == "nonfinite":
        matrix[0, 0] = np.nan
    path = tmp_path / ("r1.pth" if problem == "pickle" else "r1.npy")
    if problem == "pickle":
        path.write_bytes(b"not-a-data-only-matrix")
    else:
        np.save(path, matrix, allow_pickle=False)
    model.config.spin_r1_path = str(path)
    model.config.spin_r1_input_basis = basis

    def forbidden_loader(*args, **kwargs):
        raise AssertionError("SpinR1 must not fall back to a pickle/TorchScript loader")

    monkeypatch.setattr(torch, "load", forbidden_loader)
    monkeypatch.setattr(torch.jit, "load", forbidden_loader)
    with pytest.raises(ValueError, match=message):
        if problem == "late_precision":
            model(inputs_embeds=torch.ones(1, 3, hidden_size, dtype=torch.bfloat16), logits_to_keep=1)
        else:
            model(input_ids=torch.tensor([[1, 2, 3]]), logits_to_keep=1)
    assert pair.calls == []
    assert pair.resets == []


def test_pair_mxq_signature_checks() -> None:
    mixin = modeling_qwen3_5.MobilintQwen3_5PairDecoderMixin
    model = mixin.__new__(mixin)

    def bind(input_shapes, cache_types):
        mxq = SimpleNamespace(
            get_model_variant_handle=lambda index: SimpleNamespace(get_model_input_shape=lambda: input_shapes),
            get_cache_infos=lambda: [SimpleNamespace(name=f"c{i}", cache_type=t) for i, t in enumerate(cache_types)],
        )
        model.__dict__.update(
            config=SimpleNamespace(hidden_size=64, mxq_path="pair.mxq"), npu_backend=SimpleNamespace(mxq_model=mxq)
        )
        model.__dict__.pop("_uses_rope_input", None)
        mixin._bind_pair_mxq(model)

    fixed, default = qbruntime.CacheType.FixedTailCache, qbruntime.CacheType.Default
    bind([(1, -1, 64)], [default, fixed])
    assert model._uses_rope_input is False
    bind([(1, -1, 64), (1, -1, 512)], [default, fixed])
    assert model._uses_rope_input is True
    with pytest.raises(ValueError, match="no FixedTailCache"):
        bind([(1, -1, 64)], [default])
    with pytest.raises(ValueError, match="got 3 inputs"):
        bind([(1, -1, 64), (1, 1, 128), (1, 1, 128)], [default, fixed])


# ----------------------------------------------------------------------
