"""Configuration for Mobilint Qwen3.5 DFlash models."""

from __future__ import annotations

from typing import Any

from transformers.configuration_utils import PretrainedConfig
from transformers.models.auto.configuration_auto import AutoConfig
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config

from ...utils.configuration_utils import MobilintDFlashConfigMixin


class MobilintQwen3_5DFlashConfig(MobilintDFlashConfigMixin, PretrainedConfig):
    """Top-level config for Mobilint Qwen3.5 DFlash.

    The top-level fields are the Qwen3.5 text model's (upstream ``text_config``, ``model_type`` ``qwen3_5_text``).
    They are kept on a plain ``PretrainedConfig`` because the upstream Qwen3.5 classes are not in every supported
    Transformers release, and the NPU runtime only reads the shapes below. ``draft_config`` is the upstream DFlash
    draft config (``model_type`` ``qwen3`` plus its ``dflash_config``) and carries architecture metadata only.

    DFlash fields:
        dflash_block_size: Anchor + proposals per draft call.
        dflash_mask_token_id: Token whose embedding fills the proposal slots of a draft call.
        dflash_target_layer_ids: Target layers whose outputs, concatenated, feed the draft.

    Compiled-MXQ fields:
        npu_max_sequence: Tokens per target call, at most (the MXQ's input width caps it further).
        npu_max_cache: Prompt + generated tokens, at most, for both MXQs.
        npu_logit_rows: The target returns logits for the last this-many tokens of a call.
        npu_verify_tokens: A target call shorter than this is padded to it.
        npu_padding_token_id: Token that pads those calls.
    """

    model_type = "mobilint-qwen3_5-dflash"
    sub_configs = {"draft_config": Qwen3Config}

    @classmethod
    def _get_draft_config_class(cls) -> type[PretrainedConfig]:
        return Qwen3Config

    def __init__(
        self,
        vocab_size: int = 248320,
        hidden_size: int = 4096,
        dflash_block_size: int = 16,
        dflash_mask_token_id: int = 248077,
        dflash_target_layer_ids: list[int] | None = None,
        npu_max_sequence: int = 640,
        npu_max_cache: int = 4093,
        npu_logit_rows: int = 16,
        npu_verify_tokens: int = 16,
        npu_padding_token_id: int = 248077,
        draft_config: dict[str, Any] | Qwen3Config | None = None,
        **kwargs: Any,
    ) -> None:
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.dflash_block_size = dflash_block_size
        self.dflash_mask_token_id = dflash_mask_token_id
        self.dflash_target_layer_ids = list(
            dflash_target_layer_ids if dflash_target_layer_ids is not None else [1, 5, 9, 13, 17, 21, 25, 29]
        )
        self.npu_max_sequence = npu_max_sequence
        self.npu_max_cache = npu_max_cache
        self.npu_logit_rows = npu_logit_rows
        self.npu_verify_tokens = npu_verify_tokens
        self.npu_padding_token_id = npu_padding_token_id
        if draft_config is not None:
            kwargs["draft_config"] = draft_config
        super().__init__(**kwargs)
        self.tie_word_embeddings = False


AutoConfig.register("mobilint-qwen3_5-dflash", MobilintQwen3_5DFlashConfig)
