"""Hardware-free tests for the Mobilint Qwen3.5 static vision-language release.

The MXQs are replaced by :mod:`tests.transformers._qwen3_5_reference`, which computes them with a tiny upstream
Qwen3.5, so greedy generation through the Mobilint classes must reproduce upstream ``generate`` exactly.
"""

from __future__ import annotations

import importlib.util
import inspect
import json
from types import SimpleNamespace

import pytest

if importlib.util.find_spec("transformers.models.qwen3_5") is None:
    pytest.skip("Installed transformers has no Qwen3.5 (requires transformers>=5.2.0).", allow_module_level=True)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from safetensors.torch import save_file  # noqa: E402
from transformers import AutoConfig, AutoModelForImageTextToText  # noqa: E402
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config  # noqa: E402
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration  # noqa: E402
from transformers.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor  # noqa: E402

import transformers_mblt  # noqa: E402
from tests.transformers._fake_mxq import FakeBackend  # noqa: E402
from tests.transformers._qwen3_5_reference import (  # noqa: E402
    IMAGE_TOKEN_ID,
    VIDEO_TOKEN_ID,
    ReferencePairMxq,
    ReferenceVisionMxq,
    baked_position_table,
    greedy_tokens,
    mm_token_type_ids,
    no_npu,  # noqa: E402,F401 (pytest fixture)
    static_vl_prompt,
    tiny_vl_config_kwargs,
)
from transformers_mblt.models.qwen3_5 import modeling_qwen3_5  # noqa: E402
from transformers_mblt.models.qwen3_5.configuration_qwen3_5 import MobilintQwen3_5Config  # noqa: E402
from transformers_mblt.models.qwen3_5.processing_qwen3_5 import MobilintQwen3_5Processor  # noqa: E402
from transformers_mblt.utils.cache_utils import MobilintCache  # noqa: E402

STATIC_FIELDS = dict(static_image_size=[256, 256], static_image_token_offset=4, static_image_token_length=64)
GRID = [1, 16, 16]
_UPSTREAM_FORWARD_PARAMETERS = inspect.signature(Qwen3_5ForConditionalGeneration.forward).parameters
_UPSTREAM_TAKES_MM_TOKEN_TYPE_IDS = "mm_token_type_ids" in _UPSTREAM_FORWARD_PARAMETERS


# ----------------------------------------------------------------------
# Static vision-language release
# ----------------------------------------------------------------------


def _vl_reference() -> Qwen3_5ForConditionalGeneration:
    torch.manual_seed(0)
    config = Qwen3_5Config(**tiny_vl_config_kwargs())
    config._attn_implementation = "eager"
    return Qwen3_5ForConditionalGeneration(config).eval()


def _vl_inputs(text_tokens: list[int]) -> dict:
    torch.manual_seed(1)
    input_ids = static_vl_prompt(text_tokens)
    return dict(
        input_ids=input_ids,
        attention_mask=torch.ones_like(input_ids),
        pixel_values=torch.randn(int(np.prod(GRID)), 1536),
        image_grid_thw=torch.tensor([GRID]),
        # Transformers 5.2 computes M-RoPE without it and rejects it as an unused generate kwarg.
        **({"mm_token_type_ids": mm_token_type_ids(input_ids)} if _UPSTREAM_TAKES_MM_TOKEN_TYPE_IDS else {}),
    )


def _save_vl_release(path, reference) -> None:
    config = MobilintQwen3_5Config(**tiny_vl_config_kwargs(), **STATIC_FIELDS)
    config.save_pretrained(path)
    embed = reference.model.language_model.embed_tokens.weight.detach().clone()
    save_file({"model.language_model.embed_tokens.weight": embed}, str(path / "model.safetensors"))


def _load_vl(path, reference, inputs) -> tuple:
    model = AutoModelForImageTextToText.from_pretrained(str(path))
    table = baked_position_table(reference, inputs["input_ids"], inputs["image_grid_thw"], 512)
    pair = ReferencePairMxq(reference.model.language_model, reference.lm_head, table)
    vision = ReferenceVisionMxq(reference.model.visual, GRID, 1536)
    model.model.language_model.npu_backend = FakeBackend(pair)
    model.model.visual.npu_backend = FakeBackend(vision)
    return model, pair, vision


@pytest.mark.usefixtures("no_npu")
def test_static_vl_greedy_generation_matches_upstream(tmp_path) -> None:
    transformers_mblt.register()
    reference = _vl_reference()
    inputs = _vl_inputs([10, 11, 12, 4, 3, 1, 6, 3])
    expected = greedy_tokens(reference, **inputs)

    _save_vl_release(tmp_path, reference)
    model, pair, vision = _load_vl(tmp_path, reference, inputs)
    assert type(model).__name__ == "MobilintQwen3_5ForConditionalGeneration"
    assert greedy_tokens(model, **inputs) == expected
    assert vision.calls == 1
    # One prefill call, then one decode call per further token, all on the cache_id-0 slot.
    prompt = inputs["input_ids"].shape[1]
    assert pair.calls[0] == (0, 0, prompt)
    assert [call[1] for call in pair.calls[1:]] == list(range(prompt, prompt + len(expected) - 1))

    # A second conversation reuses the cache and must start from a zeroed recurrent state.
    assert greedy_tokens(model, **inputs) == expected
    assert pair.resets == [0, 0]


@pytest.mark.usefixtures("no_npu")
def test_spin_r1_rotates_fp32_vision_and_each_decode_once(tmp_path) -> None:
    reference = _vl_reference()
    inputs = _vl_inputs([10, 11, 12, 4, 3])
    hidden_size = int(reference.config.text_config.hidden_size)
    rotation, _ = torch.linalg.qr(
        torch.randn(hidden_size, hidden_size, dtype=torch.float64, generator=torch.Generator().manual_seed(7))
    )
    np.save(tmp_path / "r1.npy", rotation.numpy(), allow_pickle=False)
    config = MobilintQwen3_5Config(
        **tiny_vl_config_kwargs(),
        **STATIC_FIELDS,
        text_spin_r1_path="r1.npy",
        text_spin_r1_input_basis="unrotated_float32",
    )
    config.save_pretrained(tmp_path)
    original_table = reference.model.language_model.embed_tokens.weight.detach().to(torch.bfloat16)
    save_file({"model.language_model.embed_tokens.weight": original_table}, str(tmp_path / "model.safetensors"))
    model = AutoModelForImageTextToText.from_pretrained(str(tmp_path), torch_dtype=torch.bfloat16)

    class RotatedPair(ReferencePairMxq):
        def infer(self, values, *args, **kwargs):
            received = torch.from_numpy(np.asarray(values[0]).copy()).reshape(1, -1, hidden_size)
            self.received.append(received)
            restored = (received.double() @ rotation.T).float().numpy()
            return super().infer([restored], *args, **kwargs)

    class RecordedVision(ReferenceVisionMxq):
        def infer(self, values, *args):
            outputs = super().infer(values, *args)
            self.received_output = torch.from_numpy(outputs[0].copy())
            return outputs

    pair = RotatedPair(
        reference.model.language_model,
        reference.lm_head,
        baked_position_table(reference, inputs["input_ids"], inputs["image_grid_thw"], 512),
    )
    pair.received = []
    vision = RecordedVision(reference.model.visual, GRID, 1536)
    model.model.language_model.npu_backend = FakeBackend(pair)
    model.model.visual.npu_backend = FakeBackend(vision)
    first = model(**inputs, use_cache=True, logits_to_keep=1)
    raw = torch.nn.functional.embedding(inputs["input_ids"], original_table).float()
    raw[inputs["input_ids"] == IMAGE_TOKEN_ID] = vision.received_output.reshape(-1, hidden_size)
    assert bool((vision.received_output != vision.received_output.bfloat16().float()).any())
    torch.testing.assert_close(pair.received[0], (raw.double() @ rotation).float(), rtol=0, atol=0)

    token = torch.tensor([[14]])
    model(input_ids=token, past_key_values=first.past_key_values, use_cache=True, logits_to_keep=1)
    raw_decode = torch.nn.functional.embedding(token, original_table).float()
    torch.testing.assert_close(pair.received[-1], (raw_decode.double() @ rotation).float(), rtol=0, atol=0)
    assert len(pair.received) == 2
    assert model.get_input_embeddings().weight.dtype == torch.bfloat16
    torch.testing.assert_close(model.get_input_embeddings().weight, original_table, rtol=0, atol=0)


def _left_padded(inputs: dict, count: int) -> dict:
    padded = dict(inputs)
    for key, fill in (("input_ids", 0), ("attention_mask", 0), ("mm_token_type_ids", 0)):
        if key in inputs:
            pad = torch.full((1, count), fill, dtype=inputs[key].dtype)
            padded[key] = torch.cat([pad, inputs[key]], dim=1)
    return padded


@pytest.mark.usefixtures("no_npu")
def test_static_vl_left_padding_never_reaches_the_mxq(tmp_path) -> None:
    reference = _vl_reference()
    inputs = _vl_inputs([10, 11, 12, 4, 3, 1, 6, 3])
    _save_vl_release(tmp_path, reference)
    model, pair, _vision = _load_vl(tmp_path, reference, inputs)
    expected = greedy_tokens(model, **inputs)

    pair.calls.clear()
    assert greedy_tokens(model, **_left_padded(inputs, 3)) == expected
    assert pair.calls[0] == (0, 0, inputs["input_ids"].shape[1])  # the image stays at its compiled slots


@pytest.mark.usefixtures("no_npu")
def test_static_vl_rejects_prompts_that_do_not_match_the_baked_layout(tmp_path) -> None:
    reference = _vl_reference()
    inputs = _vl_inputs([10, 11])
    _save_vl_release(tmp_path, reference)
    model, _pair, _vision = _load_vl(tmp_path, reference, inputs)

    text_only = torch.tensor([[1, 2, 3, 10, 11, 12]])
    with pytest.raises(ValueError, match="got no image"):
        model(input_ids=text_only)

    shifted = torch.cat([torch.tensor([[7]]), inputs["input_ids"]], dim=1)
    with pytest.raises(ValueError, match=r"slots 5\.\.68"):
        model.check_static_prompt_layout(shifted)

    with pytest.raises(ValueError, match="does not match the static release's grid"):
        model.check_static_prompt_layout(inputs["input_ids"], image_grid_thw=torch.tensor([[1, 32, 8]]))

    with pytest.raises(NotImplementedError, match="Video"):
        model.check_static_prompt_layout(torch.tensor([[1, VIDEO_TOKEN_ID]]))

    cache = MobilintCache(model.model.language_model.npu_backend.mxq_models)
    cache.set_seq_length(80)
    with pytest.raises(ValueError, match="continues a cached sequence"):
        model.check_static_prompt_layout(torch.tensor([[IMAGE_TOKEN_ID]]), past_key_values=cache)
    model.check_static_prompt_layout(torch.tensor([[10]]), past_key_values=cache)


@pytest.mark.usefixtures("no_npu")
def test_static_vl_config_must_describe_the_layout() -> None:
    with pytest.raises(ValueError, match="static_image_token_offset"):
        modeling_qwen3_5.MobilintQwen3_5ForConditionalGeneration(
            MobilintQwen3_5Config(**tiny_vl_config_kwargs(), static_image_size=[256, 256]), _internal_call=True
        )
    with pytest.raises(ValueError, match="gives 64 image tokens"):
        modeling_qwen3_5.MobilintQwen3_5ForConditionalGeneration(
            MobilintQwen3_5Config(**{**tiny_vl_config_kwargs(), **STATIC_FIELDS, "static_image_token_length": 32}),
            _internal_call=True,
        )
    with pytest.raises(NotImplementedError, match="Dynamic"):
        modeling_qwen3_5.MobilintQwen3_5ForConditionalGeneration(
            MobilintQwen3_5Config(**tiny_vl_config_kwargs(), is_dynamic=True), _internal_call=True
        )


def test_vl_config_roundtrip_keeps_release_and_backend_fields(tmp_path) -> None:
    config = MobilintQwen3_5Config(
        **tiny_vl_config_kwargs(),
        **STATIC_FIELDS,
        text_mxq_path="pair.mxq",
        vision_mxq_path="vision.mxq",
        text_spin_r1_path="r1.npy",
        text_spin_r1_input_basis="unrotated_float32",
    )
    config.save_pretrained(tmp_path)
    saved = json.loads((tmp_path / "config.json").read_text())
    assert saved["model_type"] == "mobilint-qwen3_5"
    assert saved["text_config"]["model_type"] == "mobilint-qwen3_5_text"
    assert {key: saved[key] for key in STATIC_FIELDS} == STATIC_FIELDS

    loaded = AutoConfig.from_pretrained(tmp_path, text_dev_no=1)
    assert isinstance(loaded, MobilintQwen3_5Config)
    assert (loaded.text_mxq_path, loaded.vision_mxq_path, loaded.text_dev_no) == ("pair.mxq", "vision.mxq", 1)
    assert loaded.static_image_grid_thw() == GRID
    assert loaded.is_dynamic is False
    assert loaded.text_spin_r1_path == "r1.npy"
    assert loaded.text_spin_r1_input_basis == "unrotated_float32"
    assert saved["text_config"]["spin_r1_path"] == "r1.npy"


# ----------------------------------------------------------------------
# Processor
# ----------------------------------------------------------------------


def _static_processor(monkeypatch: pytest.MonkeyPatch) -> tuple[MobilintQwen3_5Processor, list]:
    processor = object.__new__(MobilintQwen3_5Processor)
    processor.image_token = "<|image_pad|>"
    processor.image_processor = SimpleNamespace(patch_size=16, temporal_patch_size=2, merge_size=2)
    processor.configure_release(SimpleNamespace(is_dynamic=False, static_image_size=[256, 192]))
    seen: list = []

    def upstream_call(self, images=None, text=None, videos=None, **kwargs):
        seen.append(images)
        return {}

    monkeypatch.setattr(Qwen3VLProcessor, "__call__", upstream_call)
    return processor, seen


def test_static_processor_resizes_every_image_to_the_compiled_size(monkeypatch) -> None:
    from PIL import Image

    processor, seen = _static_processor(monkeypatch)
    images = [Image.new("RGB", (640, 480)), np.zeros((3, 100, 50), dtype=np.float32)]
    processor(images=images, text=["<|image_pad|> a", "<|image_pad|> b"])
    assert [image.size for image in seen[0]] == [(256, 192), (256, 192)]


# The guards below mirror the static Qwen3-VL processor tests (test_qwen3_vl_multi_image_hard_fail,
# test_qwen3_vl_video_hard_fail, test_qwen3_vl_static_resize_override_hard_fail,
# test_qwen3_vl_structural_override_reject).


def _chat(images: int) -> list[dict]:
    return [{"role": "user", "content": [{"type": "image"}] * images + [{"type": "text", "text": "q"}]}]


@pytest.mark.parametrize(
    ("text", "index"),
    [
        ("<|image_pad|><|image_pad|>", 0),
        (["<|image_pad|> a", "<|image_pad|><|image_pad|> b"], 1),
        ([["<|image_pad|>", "x"], ["<|image_pad|>", "<|image_pad|>"]], 1),
        ([_chat(1), _chat(2)], 1),
    ],
)
def test_static_processor_rejects_several_images_in_one_prompt(monkeypatch, text, index) -> None:
    from PIL import Image

    processor, seen = _static_processor(monkeypatch)
    with pytest.raises(NotImplementedError, match=f"Prompt {index} holds 2 images"):
        processor(images=[Image.new("RGB", (8, 8))] * 3, text=text)
    assert seen == []  # rejected before the upstream processor runs


@pytest.mark.parametrize("text", [["<|image_pad|> a", "<|image_pad|> b"], [_chat(1), _chat(1)], _chat(1)])
def test_static_processor_accepts_one_image_per_prompt(monkeypatch, text) -> None:
    from PIL import Image

    processor, seen = _static_processor(monkeypatch)
    processor(images=[[Image.new("RGB", (8, 8))], [Image.new("RGB", (8, 8))]], text=text)
    assert len(seen) == 1


@pytest.mark.parametrize("scope", ["top", "images_kwargs"])
@pytest.mark.parametrize(("field", "value"), [("size", {"shortest_edge": 1}), ("min_pixels", 1), ("max_pixels", 1)])
def test_static_processor_rejects_resize_overrides(monkeypatch, scope, field, value) -> None:
    from PIL import Image

    processor, seen = _static_processor(monkeypatch)
    kwargs = {field: value} if scope == "top" else {"images_kwargs": {field: value}}
    with pytest.raises(ValueError, match=field):
        processor(images=Image.new("RGB", (8, 8)), text="<|image_pad|>", **kwargs)
    with pytest.raises(ValueError, match="do_resize"):
        processor(images=Image.new("RGB", (8, 8)), text="<|image_pad|>", do_resize=False)
    processor(images=Image.new("RGB", (8, 8)), text="<|image_pad|>", do_resize=True, size=None)
    assert len(seen) == 1


@pytest.mark.parametrize("field", ["patch_size", "temporal_patch_size", "merge_size"])
def test_static_processor_rejects_structural_overrides_unless_equal(monkeypatch, field) -> None:
    from PIL import Image

    processor, seen = _static_processor(monkeypatch)
    shipped = getattr(processor.image_processor, field)
    with pytest.raises(ValueError, match=field):
        processor(images=Image.new("RGB", (8, 8)), text="<|image_pad|>", images_kwargs={field: shipped * 2})
    kwargs = {field: shipped, "images_kwargs": {field: None}}
    processor(images=Image.new("RGB", (8, 8)), text="<|image_pad|>", **kwargs)
    assert len(seen) == 1 and field not in kwargs["images_kwargs"]


def test_static_processor_rejects_what_the_release_cannot_serve(monkeypatch) -> None:
    from PIL import Image

    processor, _seen = _static_processor(monkeypatch)
    image = Image.new("RGB", (64, 64))
    with pytest.raises(NotImplementedError, match="one image per prompt"):
        processor(images=[image, image], text="<|image_pad|><|image_pad|>")
    with pytest.raises(NotImplementedError, match="Video"):
        processor(text="x", videos=[np.zeros((2, 3, 32, 32))])
    with pytest.raises(ValueError, match="max_pixels"):
        processor(images=image, text="<|image_pad|>", images_kwargs={"max_pixels": 1 << 20})
    processor(images=image, text="<|image_pad|>", do_resize=True)
