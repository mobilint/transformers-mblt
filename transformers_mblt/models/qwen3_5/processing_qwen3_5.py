"""Processor for Mobilint Qwen3.5 vision-language releases.

Upstream Qwen3.5 uses ``Qwen3VLProcessor``. A static release's vision MXQ is compiled for one image size and its
language MXQ for one prompt layout, so in static mode this processor resizes every image to
``config.static_image_size`` and rejects inputs the release cannot serve (video, several images in one prompt,
resize overrides). The model checks the resulting token layout again before it runs.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np
import torch
from PIL import Image
from transformers.image_transforms import to_pil_image
from transformers.image_utils import load_image
from transformers.models.auto.configuration_auto import AutoConfig
from transformers.models.auto.processing_auto import AutoProcessor
from transformers.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor

from .configuration_qwen3_5 import MobilintQwen3_5Config

# Loading kwargs that select which artifact ``from_pretrained`` reads; the config must come from the same one.
_HF_LOADING_KWARGS = (
    "cache_dir",
    "force_download",
    "resume_download",
    "proxies",
    "token",
    "local_files_only",
    "revision",
    "subfolder",
    "trust_remote_code",
    "code_revision",
)

# Image-processor kwargs that would resize again after the static resize and break the compiled grid.
_STATIC_RESIZE_OVERRIDES = (
    "size",
    "min_pixels",
    "max_pixels",
    "do_resize",
    "patch_size",
    "temporal_patch_size",
    "merge_size",
)


def resize_to_static_image_size(image: Any, size: Sequence[int]) -> Any:
    """Resize one image (path or URL, PIL image, array or tensor) to ``size = (width, height)`` as a PIL image.

    PIL's default resampling matches the qbcompiler calibration (``Image.resize`` of the loaded image).
    """
    if isinstance(image, str):
        image = load_image(image)
    elif isinstance(image, (np.ndarray, torch.Tensor)):
        image = to_pil_image(image)
    if not isinstance(image, Image.Image):
        raise TypeError(f"Unsupported image type for a static Qwen3.5 release: {type(image).__name__}")
    width, height = (int(v) for v in size)
    return image if image.size == (width, height) else image.resize((width, height))


def _resize_nested(images: Any, size: Sequence[int]) -> Any:
    if isinstance(images, (list, tuple)):
        return [_resize_nested(item, size) for item in images]
    return resize_to_static_image_size(images, size)


class MobilintQwen3_5Processor(Qwen3VLProcessor):
    """``Qwen3VLProcessor`` bound to the layout of a Mobilint Qwen3.5 release.

    ``from_pretrained`` reads ``is_dynamic`` and ``static_image_size`` from the release's ``config.json``; call
    :meth:`configure_release` with a config to bind a processor built another way.
    """

    is_dynamic: bool = False
    static_image_size: Optional[tuple[int, int]] = None

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs):
        processor = super().from_pretrained(pretrained_model_name_or_path, *args, **kwargs)
        if isinstance(processor, cls):
            config_kwargs = {key: kwargs[key] for key in _HF_LOADING_KWARGS if key in kwargs}
            processor.configure_release(AutoConfig.from_pretrained(pretrained_model_name_or_path, **config_kwargs))
        return processor

    def configure_release(self, config: Any) -> None:
        """Take the release layout from a :class:`MobilintQwen3_5Config`."""
        self.is_dynamic = bool(getattr(config, "is_dynamic", False))
        size = getattr(config, "static_image_size", None)
        self.static_image_size = None if size is None else (int(size[0]), int(size[1]))

    def _check_static_request(self, images: Any, text: Any, videos: Any, kwargs: dict) -> None:
        if videos is not None:
            raise NotImplementedError("Video input needs a dynamic Qwen3.5 release; this release is static.")
        scopes = [kwargs] + [kwargs[key] for key in ("images_kwargs",) if isinstance(kwargs.get(key), dict)]
        for scope in scopes:
            for name in _STATIC_RESIZE_OVERRIDES:
                if name in scope and scope[name] is not None and not (name == "do_resize" and scope[name]):
                    raise ValueError(
                        f"Image {name}={scope[name]!r} cannot override the static Qwen3.5 release's image size "
                        f"{self.static_image_size}: the vision MXQ is compiled for that size only."
                    )
        if images is None:
            return
        if self.static_image_size is None:
            raise ValueError(
                "This processor has no static_image_size; load it with from_pretrained() from the release or call "
                "configure_release(config)."
            )
        texts = [text] if isinstance(text, str) else list(text or [])
        for index, prompt in enumerate(texts):
            count = prompt.count(self.image_token) if isinstance(prompt, str) else 0
            if count > 1:
                raise NotImplementedError(
                    f"Prompt {index} holds {count} images; a static Qwen3.5 release takes one image per prompt."
                )

    def __call__(self, images=None, text=None, videos=None, **kwargs):
        if not self.is_dynamic:
            self._check_static_request(images, text, videos, kwargs)
            if images is not None:
                images = _resize_nested(images, self.static_image_size)
        return super().__call__(images=images, text=text, videos=videos, **kwargs)


AutoProcessor.register(MobilintQwen3_5Config, MobilintQwen3_5Processor)
