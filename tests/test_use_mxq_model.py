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


class _RecordingMxq:
    def __init__(self, name: str) -> None:
        self.name = name
        self.calls = 0

    def infer(self, inputs):
        self.calls += 1
        return [inputs[0]]


class _MixinModel:
    get_mxq_model = MobilintModelMixin.get_mxq_model
    use_mxq_model = MobilintModelMixin.use_mxq_model
    mxq_forward = MobilintModelMixin.mxq_forward

    def __init__(self, count: int) -> None:
        models = [_RecordingMxq(f"mxq-{index}") for index in range(count)]
        self.npu_backend = SimpleNamespace(mxq_models=models, mxq_model=models[0])


def test_mxq_forward_runs_on_the_selected_model() -> None:
    torch = pytest.importorskip("torch")
    model = _MixinModel(2)
    model.mxq_forward(torch.zeros(1, 2))
    with model.use_mxq_model(1):
        model.mxq_forward(torch.zeros(1, 2))
    assert [mxq.calls for mxq in model.npu_backend.mxq_models] == [1, 1]


# NPU calls that stay on the first model on purpose; every other call in model code goes through get_mxq_model(),
# so use_mxq_model() reaches it. Keyed by (file under transformers_mblt/models, enclosing function).
_FIRST_MODEL_CALLS = {
    # Sarashina's decoder keeps one sequence's KV on slot (0, 0).
    ("sarashina2_vision/modeling_sarashina2_vision.py", "infer"),
    # Sarashina's vision MXQ lives on a plain backend of the top model, not on a model with use_mxq_model().
    ("sarashina2_vision/modeling_sarashina2_vision.py", "get_image_embeds"),
}


def _first_model_infer_calls() -> set[tuple[str, str]]:
    """Every ``<...>.mxq_models[0].infer(...)`` / ``<...>.mxq_model.infer(...)`` call in model code."""
    import ast
    from pathlib import Path

    import transformers_mblt

    root = Path(transformers_mblt.__file__).parent / "models"
    found = set()

    class Finder(ast.NodeVisitor):
        """Records each matching call under its innermost enclosing function."""

        def __init__(self, path: Path) -> None:
            self.path = path
            self.functions: list[str] = []

        def visit_FunctionDef(self, node: ast.AST) -> None:
            self.functions.append(node.name)
            self.generic_visit(node)
            self.functions.pop()

        visit_AsyncFunctionDef = visit_FunctionDef

        def visit_Call(self, node: ast.Call) -> None:
            if isinstance(node.func, ast.Attribute) and node.func.attr == "infer" and self.functions:
                target = node.func.value
                first_of_list = (
                    isinstance(target, ast.Subscript)
                    and isinstance(target.value, ast.Attribute)
                    and target.value.attr == "mxq_models"
                    and isinstance(target.slice, ast.Constant)
                    and target.slice.value == 0
                )
                first_property = isinstance(target, ast.Attribute) and target.attr == "mxq_model"
                if first_of_list or first_property:
                    found.add((self.path.relative_to(root).as_posix(), self.functions[-1]))
            self.generic_visit(node)

    for path in sorted(root.rglob("*.py")):
        Finder(path).visit(ast.parse(path.read_text(encoding="utf-8")))
    return found


def test_model_code_reaches_the_npu_through_get_mxq_model() -> None:
    unexpected = _first_model_infer_calls() - _FIRST_MODEL_CALLS
    assert not unexpected, (
        "These calls always run on the first loaded model, so use_mxq_model() cannot move them to another card; "
        "call self.get_mxq_model().infer(...) instead, or list them in _FIRST_MODEL_CALLS with the reason: "
        f"{unexpected}"
    )
