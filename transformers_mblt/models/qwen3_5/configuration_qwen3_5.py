"""Configuration for Mobilint Qwen3.5 models (text-only and vision-language releases).

A Qwen3.5 language model compiles to one *pair* MXQ that holds the ``decode``, ``prefill_128`` and ``prefill``
instruction variants over one KV cache; qbruntime picks the variant from each call's token count. The Gated DeltaNet
recurrent states and causal-convolution histories live on the device next to the KV cache, so the host only feeds
``inputs_embeds`` (and, for dynamic vision-language releases, a RoPE input).

Upstream ``transformers.models.qwen3_5`` exists from Transformers 5.2; on older releases this module fails to import
and :func:`transformers_mblt.register` skips the architecture.
"""

from functools import wraps
from typing import Optional, Sequence

from transformers.models.auto.configuration_auto import AutoConfig
from transformers.models.qwen3_5.configuration_qwen3_5 import (
    Qwen3_5Config,
    Qwen3_5TextConfig,
    Qwen3_5VisionConfig,
)

from ...utils.configuration_utils import MobilintConfigMixin, MobilintVisionTextConfigMixin


class MobilintQwen3_5TextConfig(MobilintConfigMixin, Qwen3_5TextConfig):
    """Qwen3.5 language model backed by a prefill/decode pair MXQ.

    Used as the top-level config of a text-only release and as ``text_config`` of a vision-language release.
    """

    model_type = "mobilint-qwen3_5_text"

    @wraps(Qwen3_5TextConfig.__init__)
    def __init__(
        self, *args, spin_r1_path: Optional[str] = None, spin_r1_input_basis: Optional[str] = None, **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.spin_r1_path = spin_r1_path
        self.spin_r1_input_basis = spin_r1_input_basis
        # The embedding table runs on the host and the LM head inside the MXQ, so the two are never tied here.
        self.tie_word_embeddings = False


class MobilintQwen3_5VisionConfig(MobilintConfigMixin, Qwen3_5VisionConfig):
    """Qwen3.5 vision tower backed by a vision MXQ (patch embedding through the merger)."""

    model_type = "mobilint-qwen3_5_vision"

    @wraps(Qwen3_5VisionConfig.__init__)
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)


class MobilintQwen3_5Config(MobilintVisionTextConfigMixin, Qwen3_5Config):
    """Top-level config of a Mobilint Qwen3.5 vision-language release.

    Release fields (they pair the vision MXQ, the language pair MXQ and the processor, so they live here rather than
    in a sub-config):

    Args:
        is_dynamic: ``False`` for a static release, whose language MXQ bakes the M-RoPE table of one image layout and
            whose vision MXQ is compiled for one image size. ``True`` is reserved for dynamic releases (external RoPE
            input); they are not supported yet.
        static_image_size: ``[width, height]`` the static vision MXQ was compiled for (qbcompiler ``--image-size``).
            The processor resizes every image to it.
        static_image_token_offset: KV slot of the first image placeholder token in the prompt layout the static
            language MXQ was traced with (``4`` for ``<|im_start|>user\\n<|vision_start|>`` followed by the image).
        static_image_token_length: Number of image placeholder tokens of that layout (``64`` for 256x256).

    The three static fields are artifact-specific and have no defaults: a static release must ship them, because the
    baked RoPE table is only correct for prompts with exactly this layout.
    """

    model_type = "mobilint-qwen3_5"
    sub_configs = {"vision_config": MobilintQwen3_5VisionConfig, "text_config": MobilintQwen3_5TextConfig}

    def __init__(
        self,
        is_dynamic: bool = False,
        static_image_size: Optional[Sequence[int]] = None,
        static_image_token_offset: Optional[int] = None,
        static_image_token_length: Optional[int] = None,
        text_spin_r1_path: Optional[str] = None,
        text_spin_r1_input_basis: Optional[str] = None,
        **kwargs,
    ):
        # Pop ``text_*`` / ``vision_*`` NPU keys first: the upstream init can touch the prefixed properties before
        # the sub-configs exist (see ``MobilintVisionTextConfigMixin._split_sub_backend_kwargs``).
        text_kwargs, vision_kwargs = self._split_sub_backend_kwargs(kwargs)
        Qwen3_5Config.__init__(self, **kwargs)
        self._apply_sub_backend_kwargs(text_kwargs, vision_kwargs)

        self.tie_word_embeddings = False
        self._attn_implementation = "eager"
        self.is_dynamic = bool(is_dynamic)
        self.static_image_size = None if static_image_size is None else [int(v) for v in static_image_size]
        self.static_image_token_offset = None if static_image_token_offset is None else int(static_image_token_offset)
        self.static_image_token_length = None if static_image_token_length is None else int(static_image_token_length)
        if text_spin_r1_path is not None:
            self.text_spin_r1_path = text_spin_r1_path
        if text_spin_r1_input_basis is not None:
            self.text_spin_r1_input_basis = text_spin_r1_input_basis

    @property
    def text_spin_r1_path(self) -> Optional[str]:
        return self.text_config.spin_r1_path

    @text_spin_r1_path.setter
    def text_spin_r1_path(self, value: Optional[str]) -> None:
        self.text_config.spin_r1_path = value

    @property
    def text_spin_r1_input_basis(self) -> Optional[str]:
        return self.text_config.spin_r1_input_basis

    @text_spin_r1_input_basis.setter
    def text_spin_r1_input_basis(self, value: Optional[str]) -> None:
        self.text_config.spin_r1_input_basis = value

    def static_image_grid_thw(self) -> list[int]:
        """``[t, h, w]`` patch grid the processor produces for one ``static_image_size`` image."""
        if self.static_image_size is None:
            raise ValueError("static_image_size is not set; a static Qwen3.5 release must ship it in config.json.")
        width, height = self.static_image_size
        patch = int(self.vision_config.patch_size)
        if width % patch or height % patch:
            raise ValueError(f"static_image_size {self.static_image_size} is not a multiple of the patch size {patch}.")
        return [1, height // patch, width // patch]


AutoConfig.register("mobilint-qwen3_5_text", MobilintQwen3_5TextConfig)
AutoConfig.register("mobilint-qwen3_5", MobilintQwen3_5Config)


# Import the modeling module with the config so ``AutoModel*.register`` runs before a pipeline can reach
# ``AutoModelForImageTextToText.from_pretrained`` through the config-only import path (see Qwen3-VL).
from . import modeling_qwen3_5 as _modeling_qwen3_5  # noqa: F401,E402
