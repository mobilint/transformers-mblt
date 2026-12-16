"""Static Qwen3-VL releases reject prompts whose image is not at the compiled KV slots (as Qwen3.5 does)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tests.transformers.image_text_to_text.qwen3_vl_compat import skip_if_transformers_lacks_qwen3_vl_support

skip_if_transformers_lacks_qwen3_vl_support()

from transformers_mblt.models.qwen3_vl.modeling_qwen3_vl import (  # noqa: E402
    MobilintQwen3VLForConditionalGeneration,
)

IMAGE, VIDEO, VISION_START = 151655, 151656, 151652
# mobilint/Qwen3-VL-2B-Instruct-static-256x256-Batch16-aries-rb: 64 image tokens at slots [4, 68), right after
# "<|im_start|>user\n<|vision_start|>" (its processor renders exactly this for one image first in the user turn).
PUBLISHED_LAYOUT = dict(static_image_token_offset=4, static_image_token_length=64)


class _UnreachableModel(torch.nn.Module):
    def forward(self, *args, **kwargs):
        raise AssertionError("the prompt reached the MXQs")


def _model(**config) -> MobilintQwen3VLForConditionalGeneration:
    model = object.__new__(MobilintQwen3VLForConditionalGeneration)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(
        is_dynamic=False, image_token_id=IMAGE, video_token_id=VIDEO, return_dict=True, use_return_dict=True, **config
    )
    model.model = _UnreachableModel()
    return model


def _prompt(prefix: list[int], images: int = 64) -> torch.Tensor:
    return torch.tensor([prefix + [VISION_START] + [IMAGE] * images + [151653, 10, 11]])


def test_the_published_static_layout_passes() -> None:
    _model(**PUBLISHED_LAYOUT).check_static_prompt_layout(_prompt([1, 2, 3]))


@pytest.mark.parametrize(
    ("input_ids", "found"),
    [
        (torch.tensor([[1, 2, 3, 10, 11]]), "got no image"),
        (_prompt([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]), r"64 image tokens at slots 12\.\.75"),  # a system turn first
        (_prompt([1, 2, 3], images=32), "32 image tokens"),
    ],
)
def test_forward_rejects_other_layouts_before_the_mxqs_run(input_ids, found) -> None:
    expected = rf"Row 0 does not match the static Qwen3-VL prompt layout.*\[4, 68\).*{found}"
    with pytest.raises(ValueError, match=expected):
        _model(**PUBLISHED_LAYOUT)(input_ids=input_ids)


def test_left_padded_rows_are_checked_on_their_real_tokens() -> None:
    prompt = _prompt([1, 2, 3])
    padded = torch.cat([torch.zeros((1, 2), dtype=torch.long), prompt], dim=1)
    mask = torch.cat([torch.zeros((1, 2), dtype=torch.long), torch.ones_like(prompt)], dim=1)
    _model(**PUBLISHED_LAYOUT).check_static_prompt_layout(padded, mask)


def test_dynamic_releases_are_not_checked() -> None:
    model = _model(**PUBLISHED_LAYOUT)
    model.config.is_dynamic = True
    model.check_static_prompt_layout(torch.tensor([[1, 2, 3]]))


def test_releases_without_a_recorded_layout_warn_instead_of_guessing(monkeypatch) -> None:
    from transformers_mblt.models.qwen3_vl import modeling_qwen3_vl

    warnings: list[str] = []
    monkeypatch.setattr(modeling_qwen3_vl.logger, "warning_once", lambda message, *args: warnings.append(message))
    _model().check_static_prompt_layout(torch.tensor([[1, 2, 3]]))
    assert len(warnings) == 1 and "static_image_token_offset" in warnings[0]
