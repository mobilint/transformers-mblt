"""Tests for scripts/build_dflash_hf_package.py on a tiny fake package."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors import safe_open

from scripts.build_dflash_hf_package import DRAFT_EMBED_KEY, TARGET_EMBED_KEY, TOKENIZER_FILES, build

VOCAB, HIDDEN = 300, 8


@pytest.fixture
def sources(tmp_path: Path) -> tuple[Path, Path, Path]:
    assets, target, draft = tmp_path / "assets", tmp_path / "target", tmp_path / "draft"
    for folder in (assets / "tokenizer", target, draft):
        folder.mkdir(parents=True)
    package = {
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "eos_token_ids": [7, 9],
        "target": {
            "max_sequence": 640,
            "max_cache": 4093,
            "logit_rows": 16,
            "verify_tokens": 16,
            "hidden_outputs": 2,
            "hidden_output_layers": [1, 5],
            "padding_token": 5,
        },
        "draft": {"block_size": 16, "max_cache": 4093, "mask_token": 5},
        "files": {
            "target_mxq": "target.mxq",
            "draft_mxq": "draft.mxq",
            "target_embeddings": "target.npy",
            "draft_embeddings": "draft.npy",
            "tokenizer": "tokenizer",
        },
    }
    (assets / "model_config.json").write_text(json.dumps(package))
    (assets / "target.mxq").write_bytes(b"target")
    (assets / "draft.mxq").write_bytes(b"draft")
    np.save(assets / "target.npy", np.arange(VOCAB * HIDDEN, dtype=np.float32).reshape(VOCAB, HIDDEN))
    bf16 = torch.linspace(-2, 2, VOCAB * HIDDEN).to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)
    np.save(assets / "draft.npy", bf16.reshape(VOCAB, HIDDEN))
    for name in TOKENIZER_FILES:
        (target / name).write_text(f"{name} contents")
        (assets / "tokenizer" / name).write_text(f"{name} contents")
    (target / "LICENSE").write_text("Apache License")
    (target / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3_5",
                "architectures": ["Qwen3_5ForConditionalGeneration"],
                "text_config": {
                    "model_type": "qwen3_5_text",
                    "vocab_size": VOCAB,
                    "hidden_size": HIDDEN,
                    "num_hidden_layers": 8,
                    "dtype": "bfloat16",
                },
            }
        )
    )
    (draft / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3",
                "architectures": ["DFlashDraftModel"],
                "auto_map": {"AutoModel": "dflash.DFlashDraftModel"},
                "num_hidden_layers": 1,
                "dflash_config": {"block_size": 16, "mask_token_id": 5, "target_layer_ids": [1, 5]},
            }
        )
    )
    return assets, target, draft


def test_build_writes_a_loadable_release(sources, tmp_path: Path) -> None:
    assets, target, draft = sources
    out = tmp_path / "out"
    build(assets, target, draft, out, "Tiny-DFlash")

    config = json.loads((out / "config.json").read_text())
    assert config["model_type"] == "mobilint-qwen3_5-dflash"
    assert config["torch_dtype"] == "float32"
    assert config["num_hidden_layers"] == 8
    assert config["eos_token_id"] == [7, 9]
    assert config["dflash_target_layer_ids"] == [1, 5]
    assert config["base_mxq_path"] == "Tiny-DFlash-Target.mxq"
    assert config["draft_mxq_path"] == "Tiny-DFlash-Draft.mxq"
    assert "auto_map" not in config["draft_config"]
    assert json.loads((out / "generation_config.json").read_text())["do_sample"] is False
    assert (out / "Tiny-DFlash-Target.mxq").read_bytes() == b"target"
    assert (out / "proxy_qwen3_5_dflash.py").is_file()

    with safe_open(str(out / "model.safetensors"), framework="pt") as f:
        target_table = f.get_tensor(TARGET_EMBED_KEY)
        draft_table = f.get_tensor(DRAFT_EMBED_KEY)
    assert target_table.dtype == torch.float32
    assert torch.equal(target_table, torch.from_numpy(np.load(assets / "target.npy")))
    assert draft_table.dtype == torch.bfloat16
    assert torch.equal(draft_table.view(torch.int16), torch.from_numpy(np.load(assets / "draft.npy").view(np.int16)))

    from transformers_mblt.models.qwen3_5_dflash.configuration_qwen3_5_dflash import MobilintQwen3_5DFlashConfig

    loaded = MobilintQwen3_5DFlashConfig.from_pretrained(out)
    assert loaded.base_core_mode == "global8"
    assert loaded.npu_max_cache == 4093


def test_build_rejects_a_mismatched_draft_or_tokenizer(sources, tmp_path: Path) -> None:
    assets, target, draft = sources
    (assets / "tokenizer" / "vocab.json").write_text("other")
    with pytest.raises(SystemExit, match="vocab.json differs"):
        build(assets, target, draft, tmp_path / "out1", "Tiny")

    (assets / "tokenizer" / "vocab.json").write_text("vocab.json contents")
    config = json.loads((draft / "config.json").read_text())
    config["dflash_config"]["block_size"] = 8
    (draft / "config.json").write_text(json.dumps(config))
    with pytest.raises(SystemExit, match="dflash_config differs"):
        build(assets, target, draft, tmp_path / "out2", "Tiny")


def test_build_refuses_a_nonempty_output(sources, tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    (out / "stale.mxq").write_bytes(b"")
    with pytest.raises(SystemExit, match="not empty"):
        build(*sources, out, "Tiny")
