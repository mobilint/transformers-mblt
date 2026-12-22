"""Build a separate local INT8 token-embedding release from a single-table text checkpoint."""

import argparse
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import qbruntime
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from transformers_mblt.utils.embedding_utils import TEXT_MODEL_TYPES, embedding_spec


def read_spec(mxq: Path, config: dict) -> dict:
    """Inspect the decoder in its release core mode without launching it."""
    mc = qbruntime.ModelConfig()
    mode = config.get("core_mode", "auto")
    if mode == "single":
        mc.set_single_core_mode(core_ids=[qbruntime.CoreId(qbruntime.Cluster.Cluster0, qbruntime.Core.Core0)])
    elif mode == "multi":
        mc.set_multi_core_mode()
    elif mode == "global4":
        mc.set_global4_core_mode([qbruntime.Cluster.Cluster0])
    elif mode == "global8":
        mc.set_global8_core_mode()
    elif mode != "auto":
        raise ValueError(f"Unsupported core mode {mode!r}.")
    model = qbruntime.Model(str(mxq), model_config=mc)
    try:
        return embedding_spec(model, config["hidden_size"])
    finally:
        model.dispose()


def quantize(rows: torch.Tensor, spec: dict) -> torch.Tensor:
    """Use the runtime's floor(x * scale + 0.5), not torch.round's ties-to-even."""
    values = rows.float().numpy()
    if not np.isfinite(values).all():
        raise ValueError("Non-finite embedding weight.")
    # Match qb Runtime's AVX2 FMA: round to FP32 only after adding the half step.
    # A separate FP32 multiply can turn a value just below a tie into an exact tie.
    product = np.multiply(values, np.asarray(spec["scale"], dtype=np.float32), dtype=np.float64)
    product += 0.5
    scaled = product.astype(np.float32)
    np.floor(scaled, out=scaled)
    scaled += np.asarray(spec["zero_point"], dtype=np.float32)
    return torch.from_numpy(np.clip(scaled, -128, 127).astype(np.int8))


def convert(source: Path, destination: Path) -> None:
    """Never modify the original release or publish a partially converted directory."""
    source, destination = source.resolve(), destination.resolve()
    if destination.exists() or source in destination.parents:
        raise ValueError("Choose a new destination outside the source directory.")
    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    if config["model_type"] not in TEXT_MODEL_TYPES or config.get("mblt_embedding_quantization") is not None:
        raise ValueError("Expected a supported floating-point text release.")
    if config.get("max_batch_size", 1) != 1:
        raise ValueError("Only single-sequence text releases are supported.")
    mxq = (source / config["mxq_path"]).resolve(strict=True)
    spec = read_spec(mxq, config)
    path = source / "model.safetensors"
    shape = (config["vocab_size"], config["hidden_size"])
    with safe_open(path, framework="pt") as checkpoint:
        keys = checkpoint.keys()
        key = "wte.weight" if config["model_type"] == "mobilint-exaone" else "embed_tokens.weight"
        prefix = "transformer" if key == "wte.weight" else "model"
        if len(keys) != 1 or keys[0] not in (key, f"{prefix}.{key}"):
            raise ValueError(f"Expected a single {key} tensor, got {keys[:5]}.")
        table = checkpoint.get_slice(keys[0])
        if table.get_dtype() not in ("F32", "F16", "BF16") or tuple(table.get_shape()) != shape:
            raise ValueError(f"Expected a floating-point embedding table of shape {shape}.")
        # Hold one output table, not a second full-size floating-point copy.
        weights = torch.empty(shape, dtype=torch.int8)
        block_rows = max(1, (4 * 1024 * 1024) // shape[1])
        for start in range(0, shape[0], block_rows):
            end = min(start + block_rows, shape[0])
            weights[start:end] = quantize(table[start:end], spec)

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        out = Path(tmp) / "release"
        out.mkdir()
        for item in source.iterdir():
            if item.is_file() and item.suffix in {".json", ".txt", ".model", ".jinja", ".py"}:
                if item.name != "config.json" and not item.name.endswith(".index.json"):
                    shutil.copyfile(item, out / item.name)
        # HF snapshots often symlink decoder.mxq to a hash-named blob. Link its resolved contents.
        try:
            os.link(mxq, out / "decoder.mxq")
        except OSError:
            shutil.copyfile(mxq, out / "decoder.mxq")
        config.update(mxq_path="decoder.mxq", torch_dtype="float32", mblt_embedding_quantization=spec)
        config.pop("dtype", None)
        (out / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        save_file({keys[0]: weights}, out / path.name, metadata={"format": "pt"})
        out.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Local model folder with decoder MXQ, config and model.safetensors")
    parser.add_argument("destination", type=Path, help="New folder for the INT8 release")
    args = parser.parse_args()
    convert(args.source, args.destination)
