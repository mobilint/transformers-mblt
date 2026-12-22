"""Conversion, real HF checkpoint loading and shared INT8 forward, without an NPU."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file

from scripts import quantize_embeddings as qe
from tests.transformers._fake_mxq import StaticLastOnlyMxq
from transformers_mblt.models.qwen3.modeling_qwen3 import MobilintQwen3ForCausalLM
from transformers_mblt.utils.embedding_utils import embedding_spec, make_token_embedding


class Decoder(StaticLastOnlyMxq):
    def __init__(self):
        super().__init__()
        self.scale = SimpleNamespace(is_uniform=False, scale_list=[2.0, 4.0], is_asymmetric=True, zero_points=[1, -1])
        self.k = 1
        self.disposed = 0

    def get_num_model_variants(self):
        return 1

    def get_model_input_shape(self):
        return [(1, -1, 2)]

    def get_cache_infos(self):
        return [SimpleNamespace(num_batches=self.k)]

    def get_input_scale(self):
        return [self.scale]

    def acquire_input_npu_data(self, shape, dtype):
        assert shape == [1, 1, 2] and dtype == qe.qbruntime.DataType.Int8

    def acquire_output_npu_data(self, shape, dtype):
        pytest.fail("Serial INT8 inference does not probe intermediate output types")

    def infer_buffer(self, *args):
        pytest.fail("Signed INT8 must not use float reposition")

    def infer(self, inputs, extra, cache_size):
        self.calls.append(("raw", inputs[0], cache_size))
        return [np.zeros((1, 1, 1, 5), dtype=np.int8)]

    def infer_to_float(self, inputs, cache_size):
        self.calls.append(("float", inputs[0], cache_size))
        return [np.full((1, 1, 1, 5), cache_size + 0.5, dtype=np.float32)]

    def dispose(self):
        self.disposed += 1


@pytest.fixture
def decoder(monkeypatch):
    mxq = Decoder()
    monkeypatch.setattr(qe.qbruntime, "Model", lambda *args, **kwargs: mxq)
    backend = SimpleNamespace(
        create=lambda: None,
        launch=lambda: None,
        dispose=mxq.dispose,
        mxq_model=mxq,
        mxq_models=[mxq],
        max_batch_size=1,
        k_per_model=1,
    )
    monkeypatch.setattr(MobilintQwen3ForCausalLM, "_resolve_npu_backend", lambda self: backend)
    return mxq


@pytest.fixture
def source(tmp_path):
    folder = tmp_path / "source"
    folder.mkdir()
    config = dict(
        model_type="mobilint-qwen3",
        vocab_size=5,
        hidden_size=2,
        num_attention_heads=1,
        num_key_value_heads=1,
        num_hidden_layers=1,
        mxq_path="text.mxq",
        core_mode="global8",
    )
    (folder / "config.json").write_text(json.dumps(config))
    (folder / "text.mxq").write_bytes(b"decoder")
    (folder / "tokenizer.json").write_text("{}")
    table = torch.tensor([[-100, 100], [-0.75, -0.125], [0.25, 0.125], [0, 0], [1, -1]])
    save_file({"model.embed_tokens.weight": table}, folder / "model.safetensors", metadata={"format": "pt"})
    return folder


EXPECTED = torch.tensor([[-128, 127], [0, -1], [2, 0], [1, -1], [3, -5]], dtype=torch.int8)


@pytest.mark.parametrize("pipeline", [True, False])
def test_real_hf_load_and_prefill(source, tmp_path, decoder, monkeypatch, pipeline):
    out = tmp_path / "int8"
    qe.convert(source, out)
    assert decoder.disposed == 1
    assert (out / "decoder.mxq").read_bytes() == b"decoder"
    assert (out / "tokenizer.json").read_text() == "{}"
    assert load_file(source / "model.safetensors")["model.embed_tokens.weight"].dtype == torch.float32
    assert torch.equal(load_file(out / "model.safetensors")["model.embed_tokens.weight"], EXPECTED)
    monkeypatch.setenv("MBLT_PIPELINE_PREFILL", str(int(pipeline)))
    model = MobilintQwen3ForCausalLM.from_pretrained(str(out), local_files_only=True)
    assert model.dtype == torch.float32 and model.embed_tokens.weight.dtype == torch.int8
    assert not model.embed_tokens.weight.requires_grad
    ids = torch.tensor([[0, 1, 2, 3, 4]])
    logits = model(input_ids=ids, npu_prefill_chunk_size=2, logits_to_keep=1, use_cache=False).logits
    assert logits.dtype == torch.float32 and logits.shape == (1, 1, 5)
    assert torch.all(logits == 4.5)
    assert model._prefill_worker is None
    assert [c[0] for c in decoder.calls] == ["float"] * 3
    assert [c[2] for c in decoder.calls] == [0, 2, 4]
    rows = np.concatenate([c[1] for c in decoder.calls], axis=2)
    assert rows.dtype == np.int8
    np.testing.assert_array_equal(rows[0, 0], EXPECTED.numpy())
    assert model(input_ids=ids[:, :1], logits_to_keep=1).logits.dtype == torch.float32
    assert decoder.calls[-1][0] == "float"
    with pytest.raises(ValueError, match="single sequence"):
        model(input_ids=ids.repeat(2, 1))
    model.dispose()


@pytest.mark.parametrize("explicit_mask", [False, True])
def test_int8_generate_single_sequence(source, tmp_path, decoder, monkeypatch, explicit_mask):
    monkeypatch.setenv("MBLT_PIPELINE_PREFILL", "1")
    out = tmp_path / "int8"
    qe.convert(source, out)
    model = MobilintQwen3ForCausalLM.from_pretrained(str(out), local_files_only=True)
    ids = torch.tensor([[1, 2, 3, 1, 2]])
    kwargs = {"attention_mask": torch.ones_like(ids)} if explicit_mask else {}
    generated = model.generate(
        input_ids=ids, do_sample=False, max_new_tokens=2, pad_token_id=4, npu_prefill_chunk_size=2, **kwargs
    )
    assert generated.shape == (1, 7)
    assert [call[2] for call in decoder.calls] == [0, 2, 4, 5]
    assert model._prefill_worker is None
    with pytest.raises(ValueError, match="unpadded"):
        model(input_ids=ids, attention_mask=torch.tensor([[0, 1, 1, 1, 1]]))
    with pytest.raises(ValueError, match="unpadded"):
        model(input_ids=ids, attention_mask=torch.ones(2, 5))
    assert len(decoder.calls) == 4
    model.dispose()


def test_mismatched_mxq_disposes_backend(source, tmp_path, decoder):
    out = tmp_path / "int8"
    qe.convert(source, out)
    decoder.scale.scale_list[0] = 3.0
    with pytest.raises(ValueError, match="differs from the loaded MXQ"):
        MobilintQwen3ForCausalLM.from_pretrained(str(out), local_files_only=True)
    assert decoder.disposed >= 2


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_uniform_and_legacy(dtype, decoder):
    decoder.scale = SimpleNamespace(is_uniform=True, scale=2.0, is_asymmetric=False)
    spec = embedding_spec(decoder, 2)
    values = torch.tensor([[-0.25, 0.25]], dtype=dtype)
    assert qe.quantize(values, spec).tolist() == [[0, 1]]
    config = SimpleNamespace(vocab_size=5, hidden_size=2, pad_token_id=None)
    assert make_token_embedding(config).weight.is_floating_point()


@pytest.mark.parametrize("invalid", [[], [1.0], [1, 0], [float("nan"), 1], [2, float("inf")]])
def test_invalid_scale(invalid, decoder):
    decoder.scale.scale_list = invalid
    with pytest.raises(ValueError, match="scales"):
        embedding_spec(decoder, 2)


def test_round_after_multiply_add():
    # FP32(-1/6) * 3 rounds to -0.5 before adding 0.5 unless the multiply-add is fused.
    values = torch.tensor([[-1 / 6, 1 / 6]], dtype=torch.float32)
    assert qe.quantize(values, {"scale": [3.0], "zero_point": [0]}).tolist() == [[-1, 1]]


def test_invalid_release_never_overwrites(source, tmp_path, decoder):
    with pytest.raises(ValueError, match="destination"):
        qe.convert(source, source)
    with pytest.raises(ValueError, match="destination"):
        qe.convert(source, source / "out")
    decoder.k = 16
    with pytest.raises(ValueError, match="non-batch"):
        qe.convert(source, tmp_path / "out")
    assert not (tmp_path / "out").exists()
