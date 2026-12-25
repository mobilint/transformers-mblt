"""Regression tests for npu_prefill_chunk_size propagation through the Whisper stack.

Verifies:
- ``decoder_forward`` honors ``npu_prefill_chunk_size`` by chunking long token suffixes into
  multiple ``mxq_model.infer`` calls with monotonically advancing ``prefix_length``.
- The outer forward chain (``MobilintWhisperForConditionalGeneration.forward`` →
  ``MobilintWhisperModel.forward`` → ``MobilintWhisperDecoder.forward``) threads the value
  down to ``decoder_forward`` rather than silently dropping it in ``**kwargs``.
"""

from __future__ import annotations

from types import MethodType, SimpleNamespace

import numpy as np
import pytest
import torch

from transformers_mblt.models.whisper.modeling_whisper import (
    MobilintWhisperDecoder,
    MobilintWhisperEncoder,
    MobilintWhisperForConditionalGeneration,
    MobilintWhisperModel,
)
from transformers_mblt.utils import modeling_utils
from transformers_mblt.utils.cache_utils import MobilintWhisperCache
from transformers_mblt.utils.generation_utils import MobilintGenerationMixin
from transformers_mblt.utils.multi_slot_dispatch import MultiSlotDispatcher


class _ChunkTrackingMxqModel:
    """MXQ stub that records each ``infer`` call's suffix length and ``prefix_length``."""

    def __init__(self) -> None:
        self.calls: list[dict[str, int]] = []

    def infer(self, inputs: list[object], output_buffer: object, cache_size: int) -> list[np.ndarray]:
        del output_buffer
        hidden_states, _encoder_hidden_states = inputs
        suffix_length = int(hidden_states.shape[2])
        self.calls.append({"suffix_length": suffix_length, "prefix_length": int(cache_size)})
        return [np.zeros((suffix_length, 4), dtype=np.float32)]


def _make_backend(mxq_model: _ChunkTrackingMxqModel, *, n_slots: int = 1) -> SimpleNamespace:
    """Build a minimal ``npu_backend`` with a real ``MultiSlotDispatcher``.

    Duplicating ``mxq_model`` across ``n_slots`` positions in ``mxq_models`` lets
    the dispatcher read its ``n_slots`` topology from the live backend without
    requiring a real qbruntime setup. Only the shared ``assert_single_slot``
    entry point is exercised in these tests; other dispatcher paths are unused.
    """
    backend = SimpleNamespace(
        mxq_model=mxq_model,
        mxq_models=[mxq_model] * n_slots,
    )
    backend.dispatcher = MultiSlotDispatcher(backend)
    return backend


def _make_decoder(mxq_model: _ChunkTrackingMxqModel, *, n_slots: int = 1) -> MobilintWhisperDecoder:
    decoder = object.__new__(MobilintWhisperDecoder)
    decoder.npu_backend = _make_backend(mxq_model, n_slots=n_slots)

    def embed_token_suffix(
        self: MobilintWhisperDecoder,
        token_history: list[int],
        start_index: int,
        *,
        device: torch.device,
    ) -> torch.Tensor:
        del self
        suffix_length = len(token_history) - start_index
        return torch.ones((1, 1, suffix_length, 2), dtype=torch.float32, device=device)

    decoder._embed_token_suffix = MethodType(embed_token_suffix, decoder)
    return decoder


def test_decoder_forward_chunks_long_suffix() -> None:
    """A 5-token suffix with npu_prefill_chunk_size=2 should trigger 3 infer calls."""
    mxq_model = _ChunkTrackingMxqModel()
    decoder = _make_decoder(mxq_model)
    cache = MobilintWhisperCache(mxq_model, batch_size=1)

    hidden_states = torch.ones((1, 1, 1, 2), dtype=torch.float32)
    encoder_hidden_states = torch.ones((1, 1, 1, 2), dtype=torch.float32)
    input_ids = torch.tensor([[10, 20, 30, 40, 50]], dtype=torch.long)

    decoder.decoder_forward(
        hidden_states,
        encoder_hidden_states,
        cache,
        torch.tensor([0], dtype=torch.long),
        input_ids=input_ids,
        npu_prefill_chunk_size=2,
    )

    assert [call["suffix_length"] for call in mxq_model.calls] == [2, 2, 1]
    assert [call["prefix_length"] for call in mxq_model.calls] == [0, 2, 4]


def test_decoder_forward_without_chunk_size_uses_single_infer() -> None:
    """Without npu_prefill_chunk_size (and no config), a 5-token suffix uses a single infer."""
    mxq_model = _ChunkTrackingMxqModel()
    decoder = _make_decoder(mxq_model)
    cache = MobilintWhisperCache(mxq_model, batch_size=1)

    hidden_states = torch.ones((1, 1, 1, 2), dtype=torch.float32)
    encoder_hidden_states = torch.ones((1, 1, 1, 2), dtype=torch.float32)
    input_ids = torch.tensor([[10, 20, 30, 40, 50]], dtype=torch.long)

    decoder.decoder_forward(
        hidden_states,
        encoder_hidden_states,
        cache,
        torch.tensor([0], dtype=torch.long),
        input_ids=input_ids,
    )

    assert len(mxq_model.calls) == 1
    assert mxq_model.calls[0]["suffix_length"] == 5


def test_decoder_forward_no_cache_honors_chunk_size() -> None:
    """With past_key_values=None, chunk_size should still split the pre-embedded sequence."""
    mxq_model = _ChunkTrackingMxqModel()
    decoder = _make_decoder(mxq_model)

    # Whisper wraps the decoder input as (batch=1, extra_dim=1, seq, dim).
    seq_length = 5
    hidden_states = torch.ones((1, 1, seq_length, 2), dtype=torch.float32)
    encoder_hidden_states = torch.ones((1, 1, 1, 2), dtype=torch.float32)

    decoder.decoder_forward(
        hidden_states,
        encoder_hidden_states,
        past_key_values=None,
        cache_position=torch.arange(seq_length, dtype=torch.long),
        input_ids=torch.tensor([[10, 20, 30, 40, 50]], dtype=torch.long),
        npu_prefill_chunk_size=2,
    )

    assert [call["suffix_length"] for call in mxq_model.calls] == [2, 2, 1]
    assert [call["prefix_length"] for call in mxq_model.calls] == [0, 2, 4]


def test_decoder_forward_no_cache_short_input_uses_single_infer() -> None:
    """No-cache path with seq <= chunk_size stays on the single-shot super().decoder_forward call."""
    mxq_model = _ChunkTrackingMxqModel()
    decoder = _make_decoder(mxq_model)

    hidden_states = torch.ones((1, 1, 3, 2), dtype=torch.float32)
    encoder_hidden_states = torch.ones((1, 1, 1, 2), dtype=torch.float32)

    decoder.decoder_forward(
        hidden_states,
        encoder_hidden_states,
        past_key_values=None,
        cache_position=torch.arange(3, dtype=torch.long),
        input_ids=torch.tensor([[10, 20, 30]], dtype=torch.long),
        npu_prefill_chunk_size=4,
    )

    assert len(mxq_model.calls) == 1
    assert mxq_model.calls[0]["suffix_length"] == 3
    assert mxq_model.calls[0]["prefix_length"] == 0


def test_decoder_forward_no_cache_short_input_rejects_multi_slot() -> None:
    """N>1 backend must reject the short-input fall-through-to-super branch."""
    mxq_model = _ChunkTrackingMxqModel()
    decoder = _make_decoder(mxq_model, n_slots=2)

    hidden_states = torch.ones((1, 1, 3, 2), dtype=torch.float32)
    encoder_hidden_states = torch.ones((1, 1, 1, 2), dtype=torch.float32)

    with pytest.raises(NotImplementedError, match=r"N=2"):
        decoder.decoder_forward(
            hidden_states,
            encoder_hidden_states,
            past_key_values=None,
            cache_position=torch.arange(3, dtype=torch.long),
            input_ids=torch.tensor([[10, 20, 30]], dtype=torch.long),
            npu_prefill_chunk_size=4,
        )
    assert mxq_model.calls == []


def test_decoder_forward_no_cache_long_input_rejects_multi_slot() -> None:
    """N>1 backend must reject the chunked cacheless branch before dispatching slot 0."""
    mxq_model = _ChunkTrackingMxqModel()
    decoder = _make_decoder(mxq_model, n_slots=2)

    seq_length = 5
    hidden_states = torch.ones((1, 1, seq_length, 2), dtype=torch.float32)
    encoder_hidden_states = torch.ones((1, 1, 1, 2), dtype=torch.float32)

    with pytest.raises(NotImplementedError, match=r"N=2"):
        decoder.decoder_forward(
            hidden_states,
            encoder_hidden_states,
            past_key_values=None,
            cache_position=torch.arange(seq_length, dtype=torch.long),
            input_ids=torch.tensor([[10, 20, 30, 40, 50]], dtype=torch.long),
            npu_prefill_chunk_size=2,
        )
    assert mxq_model.calls == []


def test_decoder_forward_signature_declares_npu_prefill_chunk_size() -> None:
    """MobilintWhisperDecoder.forward must accept the kwarg so callers below can pass it down."""
    import inspect

    for cls in (
        MobilintWhisperDecoder,
        MobilintWhisperModel,
        MobilintWhisperForConditionalGeneration,
    ):
        params = inspect.signature(cls.forward).parameters
        assert "npu_prefill_chunk_size" in params, f"{cls.__name__}.forward must accept npu_prefill_chunk_size"


def test_decoder_wrapper_forward_threads_npu_prefill_chunk_size(monkeypatch: pytest.MonkeyPatch) -> None:
    """MobilintWhisperDecoder.forward should forward npu_prefill_chunk_size to decoder_forward."""
    captured: dict[str, object] = {}

    def fake_decoder_forward(
        self,
        hidden_states,
        encoder_hidden_states,
        past_key_values,
        cache_position,
        *,
        input_ids=None,
        npu_prefill_chunk_size=None,
    ):
        captured["npu_prefill_chunk_size"] = npu_prefill_chunk_size
        return torch.zeros((hidden_states.shape[0], 1, hidden_states.shape[2], 4), dtype=torch.float32)

    monkeypatch.setattr(MobilintWhisperDecoder, "decoder_forward", fake_decoder_forward)

    decoder = object.__new__(MobilintWhisperDecoder)
    torch.nn.Module.__init__(decoder)
    decoder.config = SimpleNamespace(
        output_attentions=False,
        output_hidden_states=False,
        use_cache=False,
        return_dict=True,
    )
    decoder.embed_tokens = torch.nn.Embedding(4, 3)

    def fake_embed_positions(inputs, past_key_values_length, position_ids):
        del past_key_values_length, position_ids
        if inputs.dtype == torch.long:
            batch, seq = inputs.shape
            return torch.zeros((batch, seq, 3), dtype=torch.float32)
        return torch.zeros_like(inputs)

    decoder.embed_positions = fake_embed_positions

    decoder.forward(
        input_ids=torch.tensor([[0, 1]], dtype=torch.long),
        encoder_hidden_states=torch.ones((1, 1, 2, 3), dtype=torch.float32),
        npu_prefill_chunk_size=64,
    )

    assert captured["npu_prefill_chunk_size"] == 64


def test_model_forward_threads_npu_prefill_chunk_size(monkeypatch: pytest.MonkeyPatch) -> None:
    """MobilintWhisperModel.forward should forward npu_prefill_chunk_size to the decoder."""
    captured: dict[str, object] = {}

    def fake_decoder_call(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(
            last_hidden_state=torch.zeros((1, 1, 2, 4), dtype=torch.float32),
            past_key_values=None,
            hidden_states=None,
            attentions=None,
            cross_attentions=None,
        )

    model = object.__new__(MobilintWhisperModel)
    model.config = SimpleNamespace(
        output_attentions=False,
        output_hidden_states=False,
        use_cache=False,
        return_dict=True,
    )
    model.decoder = fake_decoder_call

    from transformers.modeling_outputs import BaseModelOutput

    encoder_outputs = BaseModelOutput(
        last_hidden_state=torch.ones((1, 1, 2, 3), dtype=torch.float32),
        hidden_states=None,
        attentions=None,
    )

    model.forward(
        decoder_input_ids=torch.tensor([[0, 1]], dtype=torch.long),
        encoder_outputs=encoder_outputs,
        npu_prefill_chunk_size=128,
    )

    assert captured["npu_prefill_chunk_size"] == 128


def test_conditional_generation_forward_threads_npu_prefill_chunk_size(monkeypatch: pytest.MonkeyPatch) -> None:
    """MobilintWhisperForConditionalGeneration.forward should pass npu_prefill_chunk_size to self.model."""
    from transformers.modeling_outputs import Seq2SeqModelOutput

    captured: dict[str, object] = {}

    def fake_model_call(*args, **kwargs):
        del args
        captured.update(kwargs)
        return Seq2SeqModelOutput(
            last_hidden_state=torch.zeros((1, 1, 2, 4), dtype=torch.float32),
            past_key_values=None,
            decoder_hidden_states=None,
            decoder_attentions=None,
            cross_attentions=None,
            encoder_last_hidden_state=None,
            encoder_hidden_states=None,
            encoder_attentions=None,
        )

    gen = object.__new__(MobilintWhisperForConditionalGeneration)
    gen.config = SimpleNamespace(return_dict=True, vocab_size=4)
    gen.max_target_positions = 8
    gen.model = fake_model_call

    gen.forward(
        decoder_input_ids=torch.tensor([[0, 1]], dtype=torch.long),
        npu_prefill_chunk_size=256,
    )

    assert captured["npu_prefill_chunk_size"] == 256


@pytest.mark.parametrize(
    ("use_cache", "chunk_size", "num_beams", "expected_calls"),
    [(True, 2, 3, 3), (False, 2, 1, 3), (False, 8, 1, 1)],
)
def test_whisper_component_npu_timing(
    monkeypatch: pytest.MonkeyPatch, use_cache: bool, chunk_size: int, num_beams: int, expected_calls: int
) -> None:
    decoder_mxq = _ChunkTrackingMxqModel()
    decoder = _make_decoder(decoder_mxq)
    encoder = object.__new__(MobilintWhisperEncoder)
    encoder.config = SimpleNamespace(
        max_source_positions=2, output_attentions=False, output_hidden_states=False, return_dict=True
    )
    encoder.conv1 = SimpleNamespace(stride=[1])
    encoder.conv2 = SimpleNamespace(stride=[2])
    encoder_infer_calls = []

    def encode(inputs: list[np.ndarray]) -> list[np.ndarray]:
        encoder_infer_calls.append(inputs[0].shape)
        return [np.ones((1, 2, 2), dtype=np.float32)]

    encoder.npu_backend = SimpleNamespace(mxq_model=SimpleNamespace(infer=encode))
    model = object.__new__(MobilintWhisperForConditionalGeneration)
    monkeypatch.setattr(MobilintWhisperForConditionalGeneration, "get_encoder", lambda self: encoder)
    monkeypatch.setattr(MobilintWhisperForConditionalGeneration, "get_decoder", lambda self: decoder)
    monkeypatch.setattr(MobilintGenerationMixin, "prepare_inputs_for_generation", lambda self, **kwargs: {})
    clock_calls = []

    def perf_counter() -> float:
        clock_calls.append(None)
        return len(clock_calls) * 0.125

    monkeypatch.setattr(modeling_utils, "time", SimpleNamespace(perf_counter=perf_counter))

    def transcribe() -> torch.Tensor:
        encoder_output = encoder.forward(torch.zeros((1, 3, 4)))
        model.prepare_inputs_for_generation()
        return decoder.decoder_forward(
            torch.ones((num_beams, 1, 5, 2)),
            encoder_output.last_hidden_state,
            MobilintWhisperCache(decoder_mxq, batch_size=num_beams) if use_cache else None,
            torch.arange(5),
            input_ids=torch.arange(5).repeat(num_beams, 1),
            npu_prefill_chunk_size=chunk_size,
        )

    baseline = transcribe()
    assert not clock_calls
    with model.benchmark_npu_timing():
        measured = transcribe()
    assert torch.equal(baseline, measured)
    assert encoder_infer_calls == [(1, 4, 3)] * 2
    assert len(decoder_mxq.calls) == expected_calls * 2
    assert len(clock_calls) == 2 * (1 + expected_calls)
    assert model.get_benchmark_npu_timing() == {
        "encoder_npu_time_s": 0.125,
        "encoder_npu_calls": 1,
        "decoder_npu_time_s": 0.125 * expected_calls,
        "decoder_npu_calls": expected_calls,
        "decoder_steps": 1,
    }
    transcribe()
    assert len(clock_calls) == 2 * (1 + expected_calls)

    with pytest.raises(RuntimeError), model.benchmark_npu_timing():
        raise RuntimeError("sample failed")
    transcribe()
    assert len(clock_calls) == 2 * (1 + expected_calls)
