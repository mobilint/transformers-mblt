"""Tests for explicit Auto-class registration and the package facade."""

from __future__ import annotations

import importlib
import importlib.util
import warnings

import pytest

import transformers_mblt
from transformers_mblt import _registry


def test_register_is_idempotent_and_covers_every_importable_architecture() -> None:
    first = transformers_mblt.register()
    assert transformers_mblt.register() is first

    expected = set(_registry.registered_architectures())
    if importlib.util.find_spec("transformers.models.qwen3_vl") is None:
        expected.discard("qwen3_vl")
    if importlib.util.find_spec("transformers.models.qwen3_5") is None:
        expected.discard("qwen3_5")
    if importlib.util.find_spec("transformers.models.gemma4") is None:
        expected.discard("gemma4")
    assert expected <= set(first)


def test_register_exposes_mobilint_model_types_to_auto_config() -> None:
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    transformers_mblt.register()
    for model_type in (
        "mobilint-llama",
        "mobilint-qwen2",
        "mobilint-qwen2_vl",
        "mobilint-whisper",
        "mobilint-bert",
        "mobilint-sarashina2_vision",
        "mobilint-d1",
        "mobilint-exaone-eagle3",
        "mobilint-qwen3_5-dflash",
        "mobilint-bert-embedding",
        "mobilint-xlm-roberta",
    ):
        assert model_type in CONFIG_MAPPING


@pytest.mark.skipif(
    importlib.util.find_spec("transformers.models.qwen3_5") is None, reason="Qwen3.5 needs transformers>=5.2.0"
)
def test_register_exposes_qwen3_5_to_auto_classes() -> None:
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    assert "qwen3_5" in transformers_mblt.register()
    assert {"mobilint-qwen3_5", "mobilint-qwen3_5_text"} <= set(CONFIG_MAPPING)

    from transformers_mblt.models.qwen3_5 import (
        MobilintQwen3_5Config,
        MobilintQwen3_5ForCausalLM,
        MobilintQwen3_5ForConditionalGeneration,
        MobilintQwen3_5Processor,
        MobilintQwen3_5TextConfig,
    )

    assert AutoModelForCausalLM._model_mapping[MobilintQwen3_5TextConfig] is MobilintQwen3_5ForCausalLM
    assert AutoModelForImageTextToText._model_mapping[MobilintQwen3_5Config] is MobilintQwen3_5ForConditionalGeneration
    from transformers.models.auto.processing_auto import PROCESSOR_MAPPING

    assert PROCESSOR_MAPPING[MobilintQwen3_5Config] is MobilintQwen3_5Processor


@pytest.mark.skipif(
    importlib.util.find_spec("transformers.models.gemma4") is None, reason="Installed transformers has no Gemma 4"
)
def test_register_exposes_gemma4_to_auto_classes() -> None:
    from transformers import AutoModel, AutoModelForCausalLM
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    assert "gemma4" in transformers_mblt.register()
    assert "mobilint-gemma4_text" in CONFIG_MAPPING

    from transformers_mblt.models.gemma4 import MobilintGemma4ForCausalLM, MobilintGemma4TextConfig

    assert AutoModel._model_mapping[MobilintGemma4TextConfig] is MobilintGemma4ForCausalLM
    assert AutoModelForCausalLM._model_mapping[MobilintGemma4TextConfig] is MobilintGemma4ForCausalLM


def test_register_exposes_lfm2_audio_to_auto_models() -> None:
    from transformers import AutoModel, AutoModelForSpeechSeq2Seq

    registered = transformers_mblt.register()
    assert "lfm2_audio" in registered

    from transformers_mblt.models.lfm2_audio.configuration_lfm2_audio import MobilintLfm2AudioConfig
    from transformers_mblt.models.lfm2_audio.modeling_lfm2_audio import MobilintLfm2AudioForConditionalGeneration

    assert AutoModel._model_mapping[MobilintLfm2AudioConfig] is MobilintLfm2AudioForConditionalGeneration
    assert (
        AutoModelForSpeechSeq2Seq._model_mapping[MobilintLfm2AudioConfig] is MobilintLfm2AudioForConditionalGeneration
    )


def _fresh_registry(monkeypatch: pytest.MonkeyPatch, failing: set[str]) -> None:
    """Reset the registry cache and make ``failing`` architectures raise ImportError."""

    def _modules(arch: str) -> list[str]:
        if arch in failing:
            raise ImportError(f"broken {arch}")
        return []

    monkeypatch.setattr(_registry, "_registered", {})
    monkeypatch.setattr(_registry, "_warned_skips", set())
    monkeypatch.setattr(_registry, "_architecture_modules", _modules)


def test_register_strict_reraises_import_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    _fresh_registry(monkeypatch, failing={"llama"})
    with pytest.raises(ImportError, match="broken llama"):
        _registry.register(strict=True)

    _fresh_registry(monkeypatch, failing={"llama"})
    with pytest.warns(RuntimeWarning, match="Skipping Mobilint architecture 'llama'"):
        registered = _registry.register()
    assert "llama" not in registered
    assert set(registered) == set(_registry.registered_architectures()) - {"llama"}


def test_strict_register_is_not_satisfied_by_cached_partial_result(monkeypatch: pytest.MonkeyPatch) -> None:
    """A non-strict call that skipped an architecture must not make a later strict call succeed silently."""
    failing = {"qwen3_asr"}
    _fresh_registry(monkeypatch, failing=failing)

    with pytest.warns(RuntimeWarning, match="Skipping Mobilint architecture 'qwen3_asr'"):
        partial = _registry.register()
    assert "qwen3_asr" not in partial

    with pytest.raises(ImportError, match="broken qwen3_asr"):
        _registry.register(strict=True)

    # Once the dependency becomes importable, the skipped architecture is retried and registered.
    failing.clear()
    completed = _registry.register(strict=True)
    assert completed is partial
    assert set(completed) == set(_registry.registered_architectures())


def test_register_warns_once_per_skipped_architecture(monkeypatch: pytest.MonkeyPatch) -> None:
    _fresh_registry(monkeypatch, failing={"qwen3_asr"})
    with pytest.warns(RuntimeWarning):
        _registry.register()

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _registry.register()


def test_top_level_lazy_exports() -> None:
    from transformers_mblt.utils.api import list_models, list_tasks

    assert transformers_mblt.list_models is list_models
    assert transformers_mblt.list_tasks is list_tasks
    assert transformers_mblt.__version__
    with pytest.raises(AttributeError):
        transformers_mblt.not_a_real_attribute  # noqa: B018


def test_npu_module_installs_dispatcher_property() -> None:
    from mblt_npu import MobilintNPUBackend

    import transformers_mblt._npu as npu

    assert npu.MobilintNPUBackend is MobilintNPUBackend
    assert isinstance(MobilintNPUBackend.__dict__.get("dispatcher"), property)


@pytest.mark.parametrize("arch", _registry.registered_architectures())
def test_model_package_exports_resolve(arch: str) -> None:
    """Every name a model package advertises in ``__all__`` resolves through its lazy ``__getattr__``."""
    if arch == "qwen3_vl" and importlib.util.find_spec("transformers.models.qwen3_vl") is None:
        pytest.skip("qwen3_vl requires a newer Transformers release")

    package = importlib.import_module(f"transformers_mblt.models.{arch}")
    exported = getattr(package, "__all__", ())
    assert exported, f"{package.__name__} declares no __all__"
    for name in exported:
        # Only resolvability is checked: some exports alias upstream classes (MobilintQwen3ASRProcessor).
        assert isinstance(getattr(package, name), type)
