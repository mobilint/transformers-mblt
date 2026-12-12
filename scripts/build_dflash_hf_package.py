"""Assemble the Hub folder of a Qwen3.5 DFlash release from a compiled package and the upstream snapshots.

Inputs:
    --assets           compiled package folder: ``model_config.json`` and the files its ``files`` entry lists
                       (target and draft MXQs, the target table ``embed_tokens @ R`` as float32 ``.npy``, the draft
                       table as bfloat16 bit patterns in a uint16 ``.npy``, and the tokenizer folder)
    --target-snapshot  local snapshot of the upstream Qwen3.5 model (``config.json``, tokenizer files, ``LICENSE``)
    --draft-snapshot   local snapshot of the upstream DFlash draft (``config.json``)

Output (``--out``, which must be empty or missing):
    <name>-Target.mxq, <name>-Draft.mxq
    model.safetensors          both embedding tables (float32 target, bfloat16 draft), streamed from the ``.npy``
    config.json                upstream ``text_config`` + DFlash + compiled-MXQ fields, ``draft_config`` from the draft
                               snapshot, ``auto_map`` to the proxy, NPU settings (``global8`` on device 0)
    generation_config.json     greedy, the package's EOS ids
    tokenizer files            copied from the target snapshot; each must equal the package's copy
    proxy_qwen3_5_dflash.py, LICENSE, and README.md when ``--card`` is given

The model card is release specific, so it is passed in rather than generated.
"""

from __future__ import annotations

import argparse
import json
import shutil
import struct
from pathlib import Path
from typing import Any, Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
PROXY = REPO_ROOT / "transformers_mblt" / "models" / "qwen3_5_dflash" / "proxy_qwen3_5_dflash.py"
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "chat_template.jinja")
TARGET_EMBED_KEY = "dflash_target_model.embed_tokens.weight"
DRAFT_EMBED_KEY = "dflash_draft_model.embed_tokens.weight"
_CONFIG_DROP = ("_name_or_path", "architectures", "auto_map", "torch_dtype", "dtype", "transformers_version")
_COPY_CHUNK_ROWS = 4096


def write_safetensors(path: Path, tensors: dict[str, tuple[str, np.ndarray]]) -> None:
    """Write ``{name: (safetensors dtype, array)}`` without holding a second copy of any array in memory."""
    header: dict[str, Any] = {"__metadata__": {"format": "pt"}}
    offset = 0
    for name, (dtype, array) in tensors.items():
        header[name] = {"dtype": dtype, "shape": list(array.shape), "data_offsets": [offset, offset + array.nbytes]}
        offset += array.nbytes
    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    encoded += b" " * (-len(encoded) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(encoded)))
        f.write(encoded)
        for _, array in tensors.values():
            for start in range(0, len(array), _COPY_CHUNK_ROWS):
                f.write(np.ascontiguousarray(array[start : start + _COPY_CHUNK_ROWS]).tobytes())


def load_tables(assets: Path, files: dict[str, str], vocab_size: int, hidden_size: int) -> dict[str, tuple[str, Any]]:
    target = np.load(assets / files["target_embeddings"], mmap_mode="r")
    draft = np.load(assets / files["draft_embeddings"], mmap_mode="r")
    if target.dtype != np.float32 or draft.dtype != np.uint16:
        raise SystemExit(f"[error] expected float32 and uint16 tables, got {target.dtype} and {draft.dtype}")
    for name, table in (("target", target), ("draft", draft)):
        if table.shape != (vocab_size, hidden_size):
            raise SystemExit(f"[error] {name} table shape {table.shape}, expected {(vocab_size, hidden_size)}")
    # The draft table holds bfloat16 bit patterns, which is exactly safetensors' BF16 layout.
    return {TARGET_EMBED_KEY: ("F32", target), DRAFT_EMBED_KEY: ("BF16", draft)}


def build_config(
    package: dict[str, Any], target_config: dict[str, Any], draft_config: dict[str, Any], mxq_names: dict[str, str]
) -> dict[str, Any]:
    text = dict(target_config.get("text_config", target_config))
    for key in _CONFIG_DROP:
        text.pop(key, None)
    if (text["vocab_size"], text["hidden_size"]) != (package["vocab_size"], package["hidden_size"]):
        raise SystemExit("[error] the target snapshot's vocab or hidden size differs from model_config.json")

    draft = {k: v for k, v in draft_config.items() if k not in _CONFIG_DROP}
    dflash = draft.get("dflash_config", {})
    expected = {
        "block_size": package["draft"]["block_size"],
        "mask_token_id": package["draft"]["mask_token"],
        "target_layer_ids": package["target"]["hidden_output_layers"],
    }
    mismatched = {k: (dflash.get(k), v) for k, v in expected.items() if dflash.get(k) != v}
    if mismatched:
        raise SystemExit(f"[error] draft snapshot dflash_config differs from model_config.json: {mismatched}")

    target = package["target"]
    if target["max_cache"] != package["draft"]["max_cache"]:
        raise SystemExit("[error] the target and draft MXQs were compiled for different cache lengths")
    text.pop("model_type", None)
    return {
        "model_type": "mobilint-qwen3_5-dflash",
        "architectures": ["MobilintQwen3_5DFlashForCausalLM"],
        "auto_map": {
            "AutoConfig": "proxy_qwen3_5_dflash.MobilintQwen3_5DFlashConfig",
            "AutoModelForCausalLM": "proxy_qwen3_5_dflash.MobilintQwen3_5DFlashForCausalLM",
        },
        **text,
        "eos_token_id": package["eos_token_ids"],
        # The target table is embed_tokens @ R; loading must not narrow it.
        "torch_dtype": "float32",
        "tie_word_embeddings": False,
        "dflash_block_size": expected["block_size"],
        "dflash_mask_token_id": expected["mask_token_id"],
        "dflash_target_layer_ids": expected["target_layer_ids"],
        "npu_max_sequence": target["max_sequence"],
        "npu_max_cache": target["max_cache"],
        "npu_logit_rows": target["logit_rows"],
        "npu_verify_tokens": target["verify_tokens"],
        "npu_padding_token_id": target["padding_token"],
        "draft_config": draft,
        **{
            f"{prefix}{field}": value
            for prefix in ("base_", "draft_")
            for field, value in (
                ("mxq_path", mxq_names[prefix]),
                ("max_batch_size", 1),
                ("core_mode", "global8"),
                ("target_clusters", ["0:0", "0:1"]),
            )
        },
    }


def build(
    assets: Path,
    target_snapshot: Path,
    draft_snapshot: Path,
    out: Path,
    name: str,
    card: Optional[Path] = None,
    max_new_tokens: int = 512,
) -> None:
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"[error] {out} is not empty")
    package = json.loads((assets / "model_config.json").read_text(encoding="utf-8"))
    files = package["files"]
    missing = [f for f in files.values() if not (assets / f).exists()]
    if missing:
        raise SystemExit(f"[error] {assets} is missing {missing}")
    for path in (target_snapshot / "config.json", target_snapshot / "LICENSE", draft_snapshot / "config.json"):
        if not path.is_file():
            raise SystemExit(f"[error] missing {path}")

    tokenizer_dir = assets / files["tokenizer"]
    for file_name in TOKENIZER_FILES:
        upstream, packaged = target_snapshot / file_name, tokenizer_dir / file_name
        if not upstream.is_file():
            raise SystemExit(f"[error] the target snapshot has no {file_name}")
        if packaged.is_file() and packaged.read_bytes() != upstream.read_bytes():
            raise SystemExit(f"[error] {file_name} differs between the package and the target snapshot")

    mxq_names = {"base_": f"{name}-Target.mxq", "draft_": f"{name}-Draft.mxq"}
    config = build_config(
        package,
        json.loads((target_snapshot / "config.json").read_text(encoding="utf-8")),
        json.loads((draft_snapshot / "config.json").read_text(encoding="utf-8")),
        mxq_names,
    )
    tables = load_tables(assets, files, package["vocab_size"], package["hidden_size"])

    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    generation = {
        "do_sample": False,
        "max_new_tokens": max_new_tokens,
        "eos_token_id": package["eos_token_ids"],
    }
    (out / "generation_config.json").write_text(json.dumps(generation, indent=2) + "\n", encoding="utf-8")
    for file_name in TOKENIZER_FILES:
        shutil.copyfile(target_snapshot / file_name, out / file_name)
    shutil.copyfile(target_snapshot / "LICENSE", out / "LICENSE")
    shutil.copyfile(PROXY, out / PROXY.name)
    if card is not None:
        shutil.copyfile(card, out / "README.md")
    write_safetensors(out / "model.safetensors", tables)
    shutil.copyfile(assets / files["target_mxq"], out / mxq_names["base_"])
    shutil.copyfile(assets / files["draft_mxq"], out / mxq_names["draft_"])


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--assets", type=Path, required=True, help="compiled package folder with model_config.json")
    parser.add_argument("--target-snapshot", type=Path, required=True, help="local snapshot of the Qwen3.5 model")
    parser.add_argument("--draft-snapshot", type=Path, required=True, help="local snapshot of the DFlash draft")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--name", required=True, help="MXQ file name prefix, such as Qwen3.5-9B-DFlash")
    parser.add_argument("--card", type=Path, default=None, help="model card to ship as README.md")
    parser.add_argument("--max-new-tokens", type=int, default=512, help="generation_config.json max_new_tokens")
    args = parser.parse_args(argv)
    build(args.assets, args.target_snapshot, args.draft_snapshot, args.out, args.name, args.card, args.max_new_tokens)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
