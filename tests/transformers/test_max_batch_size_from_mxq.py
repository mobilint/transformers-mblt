"""``max_batch_size`` comes from the MXQ's compiled batch size on the first model load.

:func:`create_npu_backend` replaces the ``config.json`` value of an LLM MXQ (one with KV cache layers) with the cache
``num_batches`` (``K``), and checks a value the caller passed to ``from_pretrained`` against ``K``. MXQs without KV
cache layers keep the requested value. The backend below loads ``ceil(max_batch_size / K)`` fake slots the way
``mblt_npu.MobilintNPUBackend.create`` does.
"""

from __future__ import annotations

import logging
import math
from types import SimpleNamespace

import pytest

from transformers_mblt.utils.configuration_utils import EXPLICIT_MAX_BATCH_SIZE_ATTR
from transformers_mblt.utils.modeling_utils import create_npu_backend


class _FakeMxq:
    def __init__(self, num_batches: int, kv_cache: bool) -> None:
        self._infos = [SimpleNamespace(num_batches=num_batches)] if kv_cache else []

    def get_cache_infos(self):
        return self._infos


class _FakeBackend:
    mxq_path = "decoder.mxq"

    def __init__(self, max_batch_size: int, *, k: int, kv_cache: bool = True, explicit: bool = False) -> None:
        self.max_batch_size = max_batch_size
        self.k, self.kv_cache = k, kv_cache
        self.mxq_models: list[_FakeMxq] = []
        self.k_per_model = 1
        self.loaded_slot_counts: list[int] = []
        self.disposed = 0
        if explicit:
            setattr(self, EXPLICIT_MAX_BATCH_SIZE_ATTR, True)

    def create(self) -> None:
        self.k_per_model = self.k if self.kv_cache else 1
        n = max(1, math.ceil(self.max_batch_size / self.k_per_model))
        self.mxq_models = [_FakeMxq(self.k, self.kv_cache) for _ in range(n)]
        self.loaded_slot_counts.append(n)

    def dispose(self) -> None:
        self.mxq_models = []
        self.disposed += 1


@pytest.mark.parametrize(("config_value", "k"), [(1, 16), (16, 16), (16, 1), (1, 1)])
def test_config_value_is_replaced_by_the_compiled_batch_size(config_value: int, k: int) -> None:
    backend = _FakeBackend(config_value, k=k)
    create_npu_backend(backend)
    assert backend.max_batch_size == k
    assert backend.loaded_slot_counts == [1]  # one slot read K; a config value of 16 on a K=1 MXQ loads no more


def test_a_mismatching_config_value_is_reported(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="transformers_mblt.utils.modeling_utils"):
        create_npu_backend(_FakeBackend(16, k=1))
    assert "configured max_batch_size=16 does not match the compiled batch size 1" in caplog.text

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="transformers_mblt.utils.modeling_utils"):
        create_npu_backend(_FakeBackend(16, k=16))
    assert caplog.text == ""


@pytest.mark.parametrize(("requested", "slots"), [(32, [1, 2]), (16, [1]), (4, [1])])
def test_explicit_value_up_to_or_a_multiple_of_k_is_kept(requested: int, slots: list[int]) -> None:
    backend = _FakeBackend(requested, k=16, explicit=True)
    create_npu_backend(backend)
    assert backend.max_batch_size == requested
    assert backend.loaded_slot_counts == slots
    assert len(backend.mxq_models) == slots[-1]


def test_explicit_value_that_does_not_fit_is_refused() -> None:
    backend = _FakeBackend(20, k=16, explicit=True)
    with pytest.raises(ValueError, match="at most 16 or a multiple of 16"):
        create_npu_backend(backend)
    assert backend.mxq_models == [] and backend.disposed == 1
    assert backend.loaded_slot_counts == [1]  # refused after reading K, before loading the other slots


def test_mxq_without_kv_cache_keeps_the_requested_slots() -> None:
    backend = _FakeBackend(4, k=1, kv_cache=False)
    create_npu_backend(backend)
    assert backend.max_batch_size == 4
    assert backend.loaded_slot_counts == [1, 4]


def test_requested_value_survives_a_stub_or_failed_create() -> None:
    stub = _FakeBackend(8, k=16)
    stub.create = lambda: None  # loads nothing
    create_npu_backend(stub)
    assert stub.max_batch_size == 8

    failing = _FakeBackend(8, k=16)

    def _raise() -> None:
        raise RuntimeError("BadAlloc")

    failing.create = _raise
    with pytest.raises(RuntimeError):
        create_npu_backend(failing)
    assert failing.max_batch_size == 8


def test_from_dict_marks_only_caller_values() -> None:
    from transformers_mblt.models.qwen3.configuration_qwen3 import MobilintQwen3Config

    from_file = MobilintQwen3Config.from_dict({"max_batch_size": 16, "mxq_path": "decoder.mxq"})
    assert from_file.max_batch_size == 16
    assert not getattr(from_file.npu_backend, EXPLICIT_MAX_BATCH_SIZE_ATTR, False)

    from_caller = MobilintQwen3Config.from_dict({"max_batch_size": 16, "mxq_path": "decoder.mxq"}, max_batch_size=32)
    assert from_caller.max_batch_size == 32
    assert getattr(from_caller.npu_backend, EXPLICIT_MAX_BATCH_SIZE_ATTR, False)


def test_from_dict_marks_prefixed_caller_values() -> None:
    from transformers_mblt.models.qwen3_eagle3.configuration_qwen3_eagle3 import MobilintQwen3Eagle3Config
    from transformers_mblt.models.qwen3_vl.configuration_qwen3_vl import MobilintQwen3VLConfig

    vlm = MobilintQwen3VLConfig.from_dict({}, text_max_batch_size=16)
    assert getattr(vlm.text_config.npu_backend, EXPLICIT_MAX_BATCH_SIZE_ATTR, False)
    assert not getattr(vlm.vision_config.npu_backend, EXPLICIT_MAX_BATCH_SIZE_ATTR, False)

    eagle3 = MobilintQwen3Eagle3Config.from_dict({}, base_max_batch_size=1)
    assert getattr(eagle3.base_npu_backend, EXPLICIT_MAX_BATCH_SIZE_ATTR, False)
    assert not getattr(eagle3.draft_npu_backend, EXPLICIT_MAX_BATCH_SIZE_ATTR, False)


def test_alloc_error_reports_the_requested_batch_size() -> None:
    from transformers_mblt._npu import MobilintBackendAllocError

    backend = _FakeBackend(8, k=16)

    def _bad_alloc() -> None:
        raise MobilintBackendAllocError(
            phase="create",
            slot=0,
            dev=0,
            succeeded_so_far=0,
            n_total=1,
            max_batch_size=backend.max_batch_size,
            k_per_model=1,
            original=RuntimeError("BadAlloc"),
        )

    backend.create = _bad_alloc
    with pytest.raises(MobilintBackendAllocError, match="max_batch_size=8") as excinfo:
        create_npu_backend(backend)
    assert excinfo.value.max_batch_size == 8


def test_a_failed_reload_releases_the_backend() -> None:
    backend = _FakeBackend(32, k=16, explicit=True)
    real_create = backend.create
    calls = []

    def _create() -> None:
        calls.append(None)
        if len(calls) == 2:
            raise RuntimeError("BadAlloc on slot 1")
        real_create()

    backend.create = _create
    with pytest.raises(RuntimeError, match="slot 1"):
        create_npu_backend(backend)
    assert backend.disposed == 2 and backend.mxq_models == []


def test_model_init_routes_only_npu_backends_through_create_npu_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    from transformers_mblt._npu import MobilintNPUBackend
    from transformers_mblt.models.qwen3.configuration_qwen3 import MobilintQwen3Config
    from transformers_mblt.models.qwen3.modeling_qwen3 import MobilintQwen3ForCausalLM
    from transformers_mblt.utils import modeling_utils

    routed: list[object] = []
    monkeypatch.setattr(modeling_utils, "create_npu_backend", lambda backend, **_: routed.append(backend))
    monkeypatch.setattr(MobilintNPUBackend, "launch", lambda self: None)
    config = MobilintQwen3Config(
        vocab_size=16,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=8,
        mxq_path="decoder.mxq",
    )
    config.name_or_path = "local"
    model = MobilintQwen3ForCausalLM(config, _internal_call=True)
    assert routed == [model.npu_backend]

    created: list[None] = []
    other_backend = SimpleNamespace(create=lambda: created.append(None), launch=lambda: None)
    monkeypatch.setattr(MobilintQwen3ForCausalLM, "_resolve_npu_backend", lambda self: other_backend)
    MobilintQwen3ForCausalLM(config, _internal_call=True)
    assert routed == [model.npu_backend] and created == [None]


def test_marks_follow_prefixes_and_board_rebuilds() -> None:
    from transformers_mblt.models.qwen3.configuration_qwen3 import MobilintQwen3Config
    from transformers_mblt.models.qwen3_eagle3.configuration_qwen3_eagle3 import MobilintQwen3Eagle3Config
    from transformers_mblt.models.whisper.configuration_whisper import MobilintWhisperConfig

    whisper = MobilintWhisperConfig.from_dict({}, decoder_max_batch_size=4)
    assert getattr(whisper.decoder_npu_backend, EXPLICIT_MAX_BATCH_SIZE_ATTR, False)
    assert not getattr(whisper.encoder_npu_backend, EXPLICIT_MAX_BATCH_SIZE_ATTR, False)

    eagle3_from_file = MobilintQwen3Eagle3Config.from_dict({"base_max_batch_size": 1})
    assert not getattr(eagle3_from_file.base_npu_backend, EXPLICIT_MAX_BATCH_SIZE_ATTR, False)

    config = MobilintQwen3Config.from_dict({"mxq_path": "decoder.mxq"}, max_batch_size=32)
    config.target_device = "regulus-rb-usb"  # rebuilds the backend after loading
    assert config.max_batch_size == 32
    assert getattr(config.npu_backend, EXPLICIT_MAX_BATCH_SIZE_ATTR, False)


def test_caches_that_disagree_on_num_batches_keep_the_requested_value(caplog: pytest.LogCaptureFixture) -> None:
    backend = _FakeBackend(1, k=16)
    real_create = backend.create

    def _create_mixed() -> None:
        real_create()
        for mxq in backend.mxq_models:
            mxq._infos = [SimpleNamespace(num_batches=16), SimpleNamespace(num_batches=1)]

    backend.create = _create_mixed
    with caplog.at_level(logging.WARNING, logger="transformers_mblt.utils.modeling_utils"):
        create_npu_backend(backend)
    assert backend.max_batch_size == 1
    assert "report different num_batches [1, 16]" in caplog.text


def _marked(backend) -> bool:
    return bool(getattr(backend, EXPLICIT_MAX_BATCH_SIZE_ATTR, False))


def test_composite_configs_mark_only_the_backend_the_caller_sized() -> None:
    from transformers_mblt.models.lfm2_audio.configuration_lfm2_audio import MobilintLfm2AudioConfig
    from transformers_mblt.models.qwen3_5_dflash.configuration_qwen3_5_dflash import MobilintQwen3_5DFlashConfig
    from transformers_mblt.models.qwen3_asr.configuration_qwen3_asr import MobilintQwen3ASRConfig

    asr = MobilintQwen3ASRConfig.from_dict({}, decoder_max_batch_size=4)
    assert _marked(asr.thinker_config.text_config.npu_backend)
    assert not _marked(asr.thinker_config.audio_config.npu_backend)

    lfm2 = MobilintLfm2AudioConfig.from_dict({}, depthformer_max_batch_size=4)
    assert _marked(lfm2.depthformer_config.npu_backend)
    assert not _marked(lfm2.backbone_config.npu_backend)

    dflash = MobilintQwen3_5DFlashConfig.from_dict({}, base_max_batch_size=1)
    assert _marked(dflash.base_npu_backend) and not _marked(dflash.draft_npu_backend)


def _benchmark_helpers():
    import sys
    from pathlib import Path

    benchmark_dir = str(Path(__file__).resolve().parents[2] / "benchmark" / "transformers")
    if benchmark_dir not in sys.path:
        sys.path.insert(0, benchmark_dir)  # the VLM script imports its sibling chart_utils
    from benchmark.transformers.benchmark_image_text_to_text_models import _loaded_text_batch_size
    from benchmark.transformers.benchmark_text_generation_models import _BATCH_MODE_BATCH, _loaded_batch_size

    return _loaded_batch_size, _loaded_text_batch_size, _BATCH_MODE_BATCH


def _pipelines(loaded: int) -> tuple[SimpleNamespace, SimpleNamespace]:
    text = SimpleNamespace(model=SimpleNamespace(config=SimpleNamespace(max_batch_size=loaded)))
    vlm_config = SimpleNamespace(text_config=SimpleNamespace(max_batch_size=loaded))
    return text, SimpleNamespace(model=SimpleNamespace(config=vlm_config))


@pytest.mark.parametrize(
    ("override", "batch_mode", "loaded", "expected"),
    [(None, "batch", 16, 16), (None, "batch", 4, 4), (4, "batch", 16, 8), (None, "non_batch", 16, 8)],
)
def test_benchmarks_take_the_loaded_batch_size(override, batch_mode, loaded, expected) -> None:
    loaded_batch_size, loaded_text_batch_size, batch_mode_batch = _benchmark_helpers()
    text_pipeline, vlm_pipeline = _pipelines(loaded)
    mode = batch_mode_batch if batch_mode == "batch" else "non_batch"
    assert loaded_batch_size(text_pipeline, 8, override=override, batch_mode=mode) == expected
    if override is None:
        assert loaded_text_batch_size(vlm_pipeline, 8, batch_mode=batch_mode) == expected


def test_benchmarks_skip_a_batch_target_without_a_batch_axis() -> None:
    loaded_batch_size, loaded_text_batch_size, batch_mode_batch = _benchmark_helpers()
    text_pipeline, vlm_pipeline = _pipelines(1)
    with pytest.raises(ValueError, match="not a batch target"):
        loaded_batch_size(text_pipeline, 16, override=None, batch_mode=batch_mode_batch)
    with pytest.raises(ValueError, match="not a batch target"):
        loaded_text_batch_size(vlm_pipeline, 16, batch_mode="batch")


def test_non_batch_mxq_loads_one_copy_per_sequence_for_dispatcher_decoders() -> None:
    backend = _FakeBackend(4, k=1, explicit=True)
    create_npu_backend(backend, non_batch_copies=True)
    assert backend.max_batch_size == 4
    assert backend.loaded_slot_counts == [1, 4]

    other = _FakeBackend(4, k=1, explicit=True)  # e.g. a Qwen3-VL text decoder, whose batched path needs K > 1
    with pytest.raises(ValueError, match="needs an MXQ compiled with a batch axis"):
        create_npu_backend(other)
    assert other.mxq_models == [] and other.loaded_slot_counts == [1]

    batched = _FakeBackend(32, k=16, explicit=True)  # multiples of a batched K stay allowed for every decoder
    create_npu_backend(batched)
    assert batched.loaded_slot_counts == [1, 2]


@pytest.mark.parametrize(
    ("requested", "k", "message"),
    [(2, 1, "needs an MXQ compiled with a batch axis"), (32, 16, "this model runs on one")],
)
def test_single_slot_model_refuses_several_copies(requested: int, k: int, message: str) -> None:
    backend = _FakeBackend(requested, k=k, explicit=True)
    with pytest.raises(ValueError, match=message):
        create_npu_backend(backend, single_slot=True)
    assert backend.mxq_models == [] and backend.loaded_slot_counts == [1]

    fits = _FakeBackend(k, k=k, explicit=True)
    create_npu_backend(fits, single_slot=True)
    assert fits.max_batch_size == k and fits.loaded_slot_counts == [1]


def test_single_slot_and_non_batch_copy_models_are_marked() -> None:
    from transformers_mblt.models.blip.modeling_blip_text import MobilintBlipTextModel
    from transformers_mblt.models.cohere2.modeling_cohere2 import MobilintCohere2ForCausalLM
    from transformers_mblt.models.exaone.modeling_exaone import MobilintExaoneForCausalLM
    from transformers_mblt.models.exaone4.modeling_exaone4 import MobilintExaone4ForCausalLM
    from transformers_mblt.models.gemma4.modeling_gemma4 import MobilintGemma4ForCausalLM
    from transformers_mblt.models.lfm2_audio.modeling_lfm2_audio import MobilintLfm2AudioBackbone
    from transformers_mblt.models.llama.modeling_llama import MobilintLlamaForCausalLM
    from transformers_mblt.models.qwen2.modeling_qwen2 import MobilintQwen2ForCausalLM
    from transformers_mblt.models.qwen3.modeling_qwen3 import MobilintQwen3ForCausalLM
    from transformers_mblt.models.qwen3_asr.modeling_qwen3_asr import MobilintQwen3ASRTextModel
    from transformers_mblt.models.qwen3_vl.modeling_qwen3_vl import MobilintQwen3VLTextModel
    from transformers_mblt.models.whisper.modeling_whisper import MobilintWhisperDecoder

    single = (MobilintWhisperDecoder, MobilintQwen3ASRTextModel, MobilintBlipTextModel, MobilintLfm2AudioBackbone)
    assert all(cls._single_slot for cls in single)
    copies = (
        MobilintLlamaForCausalLM,
        MobilintQwen2ForCausalLM,
        MobilintQwen3ForCausalLM,
        MobilintExaoneForCausalLM,
        MobilintExaone4ForCausalLM,
        MobilintCohere2ForCausalLM,
        MobilintGemma4ForCausalLM,
    )
    assert all(cls._non_batch_copies for cls in copies)
    assert not MobilintQwen3VLTextModel._non_batch_copies
