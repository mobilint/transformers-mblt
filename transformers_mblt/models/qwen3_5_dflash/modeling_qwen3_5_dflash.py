"""Mobilint Qwen3.5 DFlash model implementation."""

from __future__ import annotations

import torch
import torch.nn as nn
from transformers import AutoModel, AutoModelForCausalLM
from transformers.modeling_utils import PreTrainedModel

from ...utils.base_utils import PretrainedOnlyMixin
from ...utils.dflash.dflash_utils import (
    MobilintDFlashDraftModel,
    MobilintDFlashGenerationMixin,
    MobilintDFlashTargetModel,
)
from .configuration_qwen3_5_dflash import MobilintQwen3_5DFlashConfig


class MobilintQwen3_5DFlashPreTrainedModel(PreTrainedModel):
    """Base pretrained model contract for Mobilint Qwen3.5 DFlash."""

    config: MobilintQwen3_5DFlashConfig
    config_class = MobilintQwen3_5DFlashConfig
    base_model_prefix = "model"
    main_input_name = "input_ids"


class MobilintQwen3_5DFlashTargetModel(MobilintDFlashTargetModel):
    """Qwen3.5 target backend (attention + Gated DeltaNet hybrid) for DFlash."""


class MobilintQwen3_5DFlashDraftModel(MobilintDFlashDraftModel):
    """Qwen3-layer block draft backend for Qwen3.5 DFlash."""


class MobilintQwen3_5DFlashForCausalLM(
    MobilintDFlashGenerationMixin,
    PretrainedOnlyMixin,
    MobilintQwen3_5DFlashPreTrainedModel,
):
    """Top-level Mobilint Qwen3.5 DFlash causal LM.

    ``generate`` is greedy with batch size 1 and returns exactly the target's greedy output; see
    :class:`MobilintDFlashGenerationMixin`. ``last_dflash_stats`` reports the rounds and accepted tokens of the last
    call. ``forward`` is not provided: verification and drafting only run inside ``generate``.
    """

    config_class = MobilintQwen3_5DFlashConfig

    def __init__(self, config: MobilintQwen3_5DFlashConfig, *args: object, **kwargs: object) -> None:
        no_launch = bool(kwargs.pop("no_launch", False))
        super().__init__(config, *args, **kwargs)
        self.dflash_target_model = MobilintQwen3_5DFlashTargetModel(config, _internal_call=True, no_launch=no_launch)
        self.dflash_draft_model = MobilintQwen3_5DFlashDraftModel(config, _internal_call=True, no_launch=no_launch)
        self.post_init()

    def get_input_embeddings(self) -> nn.Module:
        return self.dflash_target_model.get_input_embeddings()

    def forward(self, *args: object, **kwargs: object) -> torch.Tensor:
        raise NotImplementedError("MobilintQwen3_5DFlashForCausalLM runs only through generate().")

    def dispose(self) -> None:
        """Release both MXQs."""
        self.dflash_draft_model.dispose()
        self.dflash_target_model.dispose()


AutoModel.register(MobilintQwen3_5DFlashConfig, MobilintQwen3_5DFlashForCausalLM)
AutoModelForCausalLM.register(MobilintQwen3_5DFlashConfig, MobilintQwen3_5DFlashForCausalLM)
