"""Bind offline INT8 token tables to the input quantization of one text MXQ."""

from typing import Any

import numpy as np
import qbruntime
import torch
from torch import nn


TEXT_MODEL_TYPES = {"mobilint-" + name for name in ("qwen3", "qwen2", "llama", "exaone4", "exaone", "cohere2")}


def embedding_spec(model: Any, hidden_size: int) -> dict:
    """Read the same input multipliers and offsets at conversion and at model creation."""
    if model.get_num_model_variants() != 1:
        raise ValueError("INT8 token embeddings require a single-variant MXQ.")
    shapes = model.get_model_input_shape()
    if len(shapes) != 1 or tuple(shapes[0]) != (1, -1, hidden_size):
        raise ValueError(f"Expected one (1, S, {hidden_size}) decoder input, got {shapes}.")
    caches = model.get_cache_infos()
    if not caches or any(info.num_batches != 1 for info in caches):
        raise ValueError("INT8 token embeddings require a non-batch decoder MXQ.")
    # get_model_input_data_type reports the default host dtype (usually Float32), not whether
    # native INT8 is accepted. Validate with one host row; no device or inference is needed.
    model.acquire_input_npu_data([1, 1, hidden_size], dtype=qbruntime.DataType.Int8)
    (scale,) = model.get_input_scale()
    count = 1 if scale.is_uniform else hidden_size
    gains = np.asarray([scale.scale] if scale.is_uniform else scale.scale_list, dtype=np.float32)
    if gains.shape != (count,) or not np.all(np.isfinite(gains) & (gains > 0)):
        raise ValueError("Expected positive finite uniform or per-channel MXQ input scales.")
    offsets = [0]
    if scale.is_asymmetric:
        offsets = [scale.zero_point] if scale.is_uniform else list(scale.zero_points)
        if len(offsets) != count or not all(-128 <= v <= 127 for v in offsets):
            raise ValueError("Invalid INT8 input zero points.")
    return {"version": 1, "dtype": "int8", "scale": gains.tolist(), "zero_point": offsets}


def make_token_embedding(config: Any) -> nn.Embedding:
    """Preserve the checkpoint key and declare integer storage before HF loads the table."""
    if getattr(config, "mblt_embedding_quantization", None) is None:
        return nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
    weight = torch.empty(config.vocab_size, config.hidden_size, dtype=torch.int8)
    return nn.Embedding.from_pretrained(weight, freeze=True, padding_idx=config.pad_token_id)
