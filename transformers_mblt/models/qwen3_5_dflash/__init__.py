from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .configuration_qwen3_5_dflash import *
    from .modeling_qwen3_5_dflash import *


def __getattr__(name: str):
    import importlib

    if name in {
        "MobilintQwen3_5DFlashConfig",
    }:
        module = importlib.import_module(".configuration_qwen3_5_dflash", __package__)
        return getattr(module, name)

    if name in {
        "MobilintQwen3_5DFlashForCausalLM",
    }:
        module = importlib.import_module(".modeling_qwen3_5_dflash", __package__)
        return getattr(module, name)

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "MobilintQwen3_5DFlashConfig",
    "MobilintQwen3_5DFlashForCausalLM",
]
