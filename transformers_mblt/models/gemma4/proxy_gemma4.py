"""Remote-code proxy exports for the Mobilint Gemma 4 language model."""

import importlib.util

if importlib.util.find_spec("transformers.models.gemma4") is None:
    raise ImportError(
        "Mobilint Gemma 4 models require a Transformers release that ships 'transformers.models.gemma4'. "
        "Please upgrade with: pip install -U transformers-mblt transformers"
    )

try:
    from transformers_mblt.models.gemma4.configuration_gemma4 import (
        MobilintGemma4TextConfig,
    )
    from transformers_mblt.models.gemma4.modeling_gemma4 import (
        MobilintGemma4ForCausalLM,
    )
except ModuleNotFoundError as exc:
    if exc.name == "transformers_mblt.models.gemma4":
        raise ImportError(
            "The installed 'transformers-mblt' has no Gemma 4 support. "
            "Please upgrade with: pip install -U transformers-mblt"
        ) from exc
    if exc.name != "transformers_mblt":
        raise
    # Hub repositories are shared with mblt-model-zoo, which exposes the same classes under its legacy path.
    try:
        from mblt_model_zoo.hf_transformers.models.gemma4.configuration_gemma4 import (
            MobilintGemma4TextConfig,
        )
        from mblt_model_zoo.hf_transformers.models.gemma4.modeling_gemma4 import (
            MobilintGemma4ForCausalLM,
        )
    except ModuleNotFoundError as legacy_exc:
        if legacy_exc.name not in {
            "mblt_model_zoo",
            "mblt_model_zoo.hf_transformers",
            "mblt_model_zoo.hf_transformers.models.gemma4",
        }:
            raise
        raise ImportError(
            "This model requires 'transformers-mblt' to be installed. "
            "Please run: pip install transformers-mblt"
        ) from legacy_exc

__all__ = ["MobilintGemma4TextConfig", "MobilintGemma4ForCausalLM"]
