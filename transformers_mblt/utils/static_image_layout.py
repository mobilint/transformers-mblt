"""Prompt-layout check for static vision-language releases.

A static release's language MXQ bakes the M-RoPE table of one prompt layout: one image whose placeholder tokens sit
at KV slots ``[token_offset, token_offset + token_length)``. The device reads the table by KV slot, so a prompt with
any other layout (a system turn, text before the image, a second image, no image) runs with wrong positions and no
error. :func:`check_static_image_slots` rejects such prompts before they reach the NPU.
"""

from __future__ import annotations

from typing import Any, Optional

import torch


def _row_tokens(input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor], row: int) -> torch.Tensor:
    """The tokens of ``row`` that reach the NPU: padding is dropped, so a token's index is its KV slot offset."""
    tokens = input_ids[row]
    if attention_mask is not None and attention_mask.shape == input_ids.shape:
        tokens = tokens[attention_mask[row].bool()]
    return tokens


def _cached_length(past_key_values: Any, row: int) -> int:
    if past_key_values is None:
        return 0
    try:
        return int(past_key_values.get_seq_length(row))
    except TypeError:  # caches without per-row lengths
        return int(past_key_values.get_seq_length())


def check_static_image_slots(
    input_ids: Optional[torch.Tensor],
    attention_mask: Optional[torch.Tensor],
    past_key_values: Any,
    *,
    image_token_id: int,
    video_token_id: Optional[int],
    token_offset: int,
    token_length: int,
    model_name: str,
    image_description: str,
) -> None:
    """Reject rows whose image placeholders are not exactly where the static language MXQ expects them.

    A row that starts a sequence (empty cache) must hold exactly ``token_length`` image placeholders at KV slots
    ``[token_offset, token_offset + token_length)``; a row that continues a cached sequence must hold none. Video
    placeholders are rejected. Without ``input_ids`` (``inputs_embeds`` only) the layout cannot be checked.

    Args:
        model_name: Named in the error, e.g. ``"Qwen3.5"``.
        image_description: The compiled image, e.g. ``"256x256 image"``.
    """
    if input_ids is None:
        return
    expected = torch.arange(token_offset, token_offset + token_length)
    for row in range(int(input_ids.shape[0])):
        tokens = _row_tokens(input_ids, attention_mask, row)
        if video_token_id is not None and bool((tokens == video_token_id).any()):
            raise NotImplementedError(f"Video input needs a dynamic {model_name} release.")
        image_slots = (tokens == image_token_id).nonzero().reshape(-1).cpu()
        start = _cached_length(past_key_values, row)
        if start > 0:
            if image_slots.numel():
                raise ValueError(
                    f"A static {model_name} release takes its image only at the start of a new conversation; this "
                    f"row continues a cached sequence of {start} tokens and holds {image_slots.numel()} image tokens."
                )
            continue
        if image_slots.numel() != token_length or not torch.equal(image_slots, expected):
            found = (
                "no image"
                if image_slots.numel() == 0
                else f"{image_slots.numel()} image tokens at slots {int(image_slots[0])}..{int(image_slots[-1])}"
            )
            raise ValueError(
                f"Row {row} does not match the static {model_name} prompt layout: the language MXQ's RoPE table was "
                f"baked for {token_length} image tokens at KV slots [{token_offset}, {token_offset + token_length}) "
                f"(one {image_description} first in the user turn, no system prompt); got {found}. Text-only prompts "
                "and other layouts would run with wrong positions."
            )
