"""Check ordered KV writes and bounded lookahead without an NPU or timing thresholds."""

from threading import Event, get_ident
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tests.transformers._fake_mxq import StaticLastOnlyMxq, make_model


class BufferedMxq(StaticLastOnlyMxq):
    def __init__(self):
        super().__init__()
        self.pending = set()
        self.caller = get_ident()
        self.infer_started = Event()
        self.second_ready = Event()
        self.unpacked = 0

    def get_num_model_variants(self):
        return 1

    def get_model_input_shape(self):
        return [(1, -1, 2), (1, -1, 1)]

    def get_input_buffer_info(self):
        return [SimpleNamespace(original_shape=lambda c=c: (1, 1, c), max_width=4) for c in (2, 1)]

    def get_output_buffer_info(self):
        return [SimpleNamespace(original_shape=lambda: (1, 1, 5))]

    def acquire_input_buffer(self, lengths):
        slot = [np.empty((1, size, c), np.float32) for (_, size, _), c in zip(lengths, (2, 1))]
        self.pending.add(id(slot))
        return slot

    def acquire_output_buffer(self):
        slot = [np.empty((1, 1, 5), np.float32)]
        self.pending.add(id(slot))
        return slot

    def release_buffer(self, slot):
        self.pending.remove(id(slot))

    def reposition_inputs(self, inputs, slot, lengths):
        start = int(inputs[1].flat[0])
        if start == 4:
            assert get_ident() != self.caller
            assert self.infer_started.wait(5)
        for x, buf in zip(inputs, slot):
            np.copyto(buf, x.reshape(buf.shape))
        if start == 4:
            self.second_ready.set()

    def infer(self, inputs, extra, cache_size):
        # qbruntime preserves the optional leading batch axis in the ordinary infer result.
        (logits,) = super().infer(inputs, extra, cache_size)
        logits.fill(inputs[1].flat[-1])
        return [logits[None] if inputs[0].ndim == 4 else logits]

    def infer_buffer(self, slot, output, shapes, cache_size):
        assert get_ident() == self.caller
        if not self.calls:
            self.infer_started.set()
            assert self.second_ready.wait(5)
        np.testing.assert_array_equal(slot[0][0, :, 0], slot[1].flatten())
        self.calls.append((cache_size, shapes[0][1], id(slot)))
        output[0].fill(slot[1].flat[-1])

    def reposition_outputs(self, slot, outputs):
        self.unpacked += 1
        np.copyto(outputs[0], slot[0])


def run(mxq, cache, *, fail=False, model=None, expand_dims=True):
    if model is None:
        model = make_model(mxq)
    ids = torch.arange(13).unsqueeze(0)
    embedding = torch.nn.Embedding.from_pretrained(ids.T.expand(-1, 2).float())
    model.get_input_embeddings = lambda: embedding
    lengths = []
    embedding.register_forward_hook(lambda _, args, output: lengths.append(args[0].shape[1]))

    def pack(*, chunk_start, sequence_lengths_chunks, cache_ids):
        if fail and chunk_start == 8:
            raise RuntimeError("pack failed")
        end = chunk_start + sequence_lengths_chunks[0]
        return [ids[:, chunk_start:end, None].float().numpy()]

    logits = model.llm_forward(
        None, cache, ids[0], 4, True, input_ids=ids, pack_extra_inputs=pack, expand_dims=expand_dims
    )
    return logits, lengths, model.npu_timing


@pytest.mark.parametrize("expand_dims, shape", [(True, (1, 1, 5)), (False, (1, 5))])
def test_serial_and_pipeline_logits_match(monkeypatch, expand_dims, shape):
    monkeypatch.setenv("MBLT_PIPELINE_PREFILL", "0")
    serial, _, _ = run(BufferedMxq(), None, expand_dims=expand_dims)
    monkeypatch.setenv("MBLT_PIPELINE_PREFILL", "1")
    pipelined, _, _ = run(BufferedMxq(), None, expand_dims=expand_dims)
    assert serial.shape == pipelined.shape == shape
    torch.testing.assert_close(pipelined, serial)


@pytest.mark.parametrize("cached", [False, True])
def test_prepare_overlaps_infer_but_cache_commits_in_order(cached, monkeypatch):
    monkeypatch.setenv("MBLT_PIPELINE_PREFILL", "1")
    mxq = BufferedMxq()
    seen = []
    cache = SimpleNamespace(get_seq_length=lambda: 7 + len(seen), update_cache_position=seen.extend) if cached else None
    logits, lengths, timing = run(mxq, cache)
    assert lengths == [4, 4, 4, 1]
    assert [(size, count) for size, count, _ in mxq.calls] == [
        (i + (7 if cached else 0), n) for i, n in zip((0, 4, 8, 12), lengths)
    ]
    assert mxq.calls[0][2] == mxq.calls[2][2] != mxq.calls[1][2]
    assert len(seen) == (13 if cached else 0)
    assert timing["decode_calls" if cached else "prefill_calls"] == 4
    assert mxq.unpacked == 1 and not mxq.pending
    torch.testing.assert_close(logits, torch.full((1, 1, 5), 12.0))


def test_worker_failure_does_not_advance_failed_chunk_or_leak_buffers(monkeypatch):
    monkeypatch.setenv("MBLT_PIPELINE_PREFILL", "1")
    mxq = BufferedMxq()
    seen = []
    cache = SimpleNamespace(get_seq_length=lambda: len(seen), update_cache_position=seen.extend)
    with pytest.raises(RuntimeError, match="pack failed"):
        run(mxq, cache, fail=True)
    assert len(seen) == 8 and not mxq.pending and not mxq.unpacked


def test_worker_reused_until_dispose(monkeypatch):
    monkeypatch.setenv("MBLT_PIPELINE_PREFILL", "1")
    mxq = BufferedMxq()
    model = make_model(mxq)
    monkeypatch.setattr(model.npu_backend, "dispose", lambda: None, raising=False)
    assert model._prefill_worker is None
    run(mxq, None, model=model)
    worker = model._prefill_worker
    assert worker is not None
    run(mxq, None, model=model)
    assert model._prefill_worker is worker and not mxq.pending
    model.dispose()
    assert model._prefill_worker is None
    with pytest.raises(RuntimeError, match="shutdown"):
        worker.submit(get_ident)
    run(mxq, None, model=model)
    assert model._prefill_worker is not worker
    model.dispose()


def test_infer_failure_drains_pending_stage_before_release(monkeypatch):
    from concurrent.futures import wait

    from transformers_mblt.utils import prefill_utils

    monkeypatch.setenv("MBLT_PIPELINE_PREFILL", "1")
    mxq = BufferedMxq()
    model = make_model(mxq)
    started, draining, finished = Event(), Event(), Event()
    reposition = mxq.reposition_inputs
    release = mxq.release_buffer

    def stage(inputs, slot, lengths):
        if get_ident() == mxq.caller:
            return reposition(inputs, slot, lengths)
        started.set()
        assert draining.wait(5)
        finished.set()
        raise RuntimeError("lookahead also failed")

    def fail_infer(*args):
        assert started.wait(5)
        raise RuntimeError("infer failed")

    def drain(futures):
        draining.set()
        return wait(futures)

    def release_after_stage(slot):
        assert finished.is_set()
        release(slot)

    with monkeypatch.context() as patch:
        patch.setattr(prefill_utils, "wait", drain)
        patch.setattr(mxq, "reposition_inputs", stage)
        patch.setattr(mxq, "infer_buffer", fail_infer)
        patch.setattr(mxq, "release_buffer", release_after_stage)
        with pytest.raises(RuntimeError, match="infer failed"):
            run(mxq, None, model=model)
    assert not mxq.pending and not mxq.calls
    run(mxq, None, model=model)
    assert mxq.unpacked == 1 and not mxq.pending


def test_disabled_pipeline_uses_ordinary_infer(monkeypatch):
    monkeypatch.setenv("MBLT_PIPELINE_PREFILL", "0")
    mxq = BufferedMxq()
    model = make_model(mxq)
    _, lengths, _ = run(mxq, None, model=model)
    assert model._prefill_worker is None
    assert lengths == [13]
    assert [call["cache_size"] for call in mxq.calls] == [0, 4, 8, 12]
