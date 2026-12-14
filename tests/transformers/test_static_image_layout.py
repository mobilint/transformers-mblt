"""The shared prompt-layout check of static vision-language releases (Qwen3-VL, Qwen3.5)."""

from __future__ import annotations

import pytest
import torch

from transformers_mblt.utils.static_image_layout import check_static_image_slots

IMAGE, VIDEO = 9, 8
LAYOUT = dict(
    image_token_id=IMAGE,
    video_token_id=VIDEO,
    token_offset=2,
    token_length=3,
    model_name="Test",
    image_description="4x4 image",
)


class _Cache:
    def __init__(self, *lengths: int) -> None:
        self.lengths = lengths

    def get_seq_length(self, row: int = 0) -> int:
        return self.lengths[row]


def _check(input_ids, attention_mask=None, cache=None) -> None:
    check_static_image_slots(torch.tensor(input_ids), attention_mask, cache, **LAYOUT)


def test_accepts_the_compiled_layout_and_left_padding() -> None:
    _check([[1, 2, IMAGE, IMAGE, IMAGE, 5]])
    padded = torch.tensor([[0, 0, 1, 2, IMAGE, IMAGE, IMAGE], [1, 2, IMAGE, IMAGE, IMAGE, 5, 6]])
    mask = torch.tensor([[0, 0, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 1]])
    check_static_image_slots(padded, mask, None, **LAYOUT)


@pytest.mark.parametrize(
    ("row", "found"),
    [
        ([1, 2, 3, 4], "got no image"),
        ([1, 2, 3, IMAGE, IMAGE, IMAGE], r"3 image tokens at slots 3\.\.5"),  # a system turn or text before it
        ([1, 2, IMAGE, IMAGE, 5, IMAGE], r"3 image tokens at slots 2\.\.5"),
        ([1, 2, IMAGE, IMAGE, IMAGE, IMAGE], r"4 image tokens"),
    ],
)
def test_rejects_a_new_sequence_with_another_layout(row, found) -> None:
    with pytest.raises(ValueError, match=rf"Row 0 does not match the static Test prompt layout.*\[2, 5\).*{found}"):
        _check([row])


def test_names_the_offending_row_of_a_batch() -> None:
    with pytest.raises(ValueError, match="Row 1"):
        _check([[1, 2, IMAGE, IMAGE, IMAGE], [IMAGE, IMAGE, IMAGE, 1, 2]])


def test_continued_rows_must_not_hold_images() -> None:
    _check([[5]], cache=_Cache(7))
    with pytest.raises(ValueError, match="continues a cached sequence of 7 tokens"):
        _check([[IMAGE]], cache=_Cache(7))
    _check([[1, 2, IMAGE, IMAGE, IMAGE]], cache=_Cache(0))


def test_rejects_video_and_skips_inputs_embeds() -> None:
    with pytest.raises(NotImplementedError, match="dynamic Test release"):
        _check([[1, VIDEO]])
    check_static_image_slots(None, None, None, **LAYOUT)
