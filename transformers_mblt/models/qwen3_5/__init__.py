from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .configuration_qwen3_5 import MobilintQwen3_5Config, MobilintQwen3_5TextConfig
    from .modeling_qwen3_5 import MobilintQwen3_5ForCausalLM, MobilintQwen3_5ForConditionalGeneration
    from .processing_qwen3_5 import MobilintQwen3_5Processor


def __getattr__(name: str):
    import importlib

    if name in {"MobilintQwen3_5Config", "MobilintQwen3_5TextConfig"}:
        module = importlib.import_module(".configuration_qwen3_5", __package__)
        return getattr(module, name)

    if name in {"MobilintQwen3_5ForCausalLM", "MobilintQwen3_5ForConditionalGeneration"}:
        module = importlib.import_module(".modeling_qwen3_5", __package__)
        return getattr(module, name)

    if name == "MobilintQwen3_5Processor":
        module = importlib.import_module(".processing_qwen3_5", __package__)
        return module.MobilintQwen3_5Processor

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "MobilintQwen3_5Config",
    "MobilintQwen3_5TextConfig",
    "MobilintQwen3_5ForCausalLM",
    "MobilintQwen3_5ForConditionalGeneration",
    "MobilintQwen3_5Processor",
]
