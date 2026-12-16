"""Per-thread model selection: ``use_mxq_model`` routes ``get_mxq_model`` on one thread only."""

import threading
from types import SimpleNamespace

import pytest

from transformers_mblt.utils.modeling_utils import MobilintModelMixin


def _fake_model(count: int) -> SimpleNamespace:
    models = [f"mxq-{index}" for index in range(count)]
    return SimpleNamespace(npu_backend=SimpleNamespace(mxq_models=models, mxq_model=models[0]))


def test_get_mxq_model_defaults_to_the_first_model() -> None:
    model = _fake_model(3)
    assert MobilintModelMixin.get_mxq_model(model) == "mxq-0"


def test_use_mxq_model_selects_and_restores() -> None:
    model = _fake_model(3)
    with MobilintModelMixin.use_mxq_model(model, 2) as selected:
        assert selected == "mxq-2"
        assert MobilintModelMixin.get_mxq_model(model) == "mxq-2"
        with MobilintModelMixin.use_mxq_model(model, 1):
            assert MobilintModelMixin.get_mxq_model(model) == "mxq-1"
        assert MobilintModelMixin.get_mxq_model(model) == "mxq-2"
    assert MobilintModelMixin.get_mxq_model(model) == "mxq-0"


def test_use_mxq_model_is_per_thread_and_per_model() -> None:
    model, other = _fake_model(3), _fake_model(3)
    seen = {}
    inside = threading.Event()
    release = threading.Event()

    def encode() -> None:
        with MobilintModelMixin.use_mxq_model(model, 1):
            seen["worker"] = MobilintModelMixin.get_mxq_model(model)
            seen["other model"] = MobilintModelMixin.get_mxq_model(other)
            inside.set()
            release.wait(5)

    thread = threading.Thread(target=encode)
    thread.start()
    assert inside.wait(5)
    seen["main"] = MobilintModelMixin.get_mxq_model(model)
    release.set()
    thread.join(5)
    assert seen == {"worker": "mxq-1", "other model": "mxq-0", "main": "mxq-0"}


def test_use_mxq_model_rejects_a_missing_index() -> None:
    model = _fake_model(2)
    with pytest.raises(IndexError):
        with MobilintModelMixin.use_mxq_model(model, 2):
            pass
