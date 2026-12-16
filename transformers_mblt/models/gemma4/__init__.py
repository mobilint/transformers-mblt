from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .configuration_gemma4 import MobilintGemma4TextConfig
    from .modeling_gemma4 import MobilintGemma4ForCausalLM


def __getattr__(name: str):
    import importlib

    if name == "MobilintGemma4TextConfig":
        module = importlib.import_module(".configuration_gemma4", __package__)
        return module.MobilintGemma4TextConfig

    if name == "MobilintGemma4ForCausalLM":
        module = importlib.import_module(".modeling_gemma4", __package__)
        return module.MobilintGemma4ForCausalLM

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["MobilintGemma4TextConfig", "MobilintGemma4ForCausalLM"]
