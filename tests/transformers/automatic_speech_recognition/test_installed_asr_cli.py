from __future__ import annotations

import json
import sys
import wave
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from transformers_mblt.cli import asr
from transformers_mblt.cli.main import build_parser, main
from transformers_mblt.utils import asr_benchmark


def _wav(path: Path, *, frames: int, rate: int = 8000) -> Path:
    with wave.open(str(path), "wb") as file:
        file.setparams((2, 2, rate, frames, "NONE", "not compressed"))
        file.writeframes(np.tile(np.array([8192, -8192], dtype="<i2"), frames).tobytes())
    return path


@pytest.mark.parametrize("flag", ["--warmup", "--repeat"])
def test_installed_asr_rejects_negative_counts(flag: str) -> None:
    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args(["asr", "measure", "--model", "runtime", "--audio", "sample.wav", flag, "-1"])
    assert exc.value.code == 2


@pytest.mark.parametrize(("count_npu_time", "latency_s"), [(False, 1.25), (True, 1.25), (True, 0.0)])
def test_installed_asr_measures_local_wav_repeats(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    count_npu_time: bool,
    latency_s: float,
) -> None:
    audio = [_wav(tmp_path / "first.wav", frames=8000), _wav(tmp_path / "second.wav", frames=16000)]
    result_path = tmp_path / "nested" / "asr.json"

    class FakeWhisper:
        npu_active = False
        timing_scopes = 0

        @contextmanager
        def benchmark_npu_timing(self):
            self.timing_scopes += 1
            self.npu_active = True
            try:
                yield
            finally:
                self.npu_active = False

        def get_benchmark_npu_timing(self) -> dict[str, int | float]:
            return {
                "encoder_npu_time_s": 0.0625 if latency_s else 0.0,
                "encoder_npu_calls": 1,
                "decoder_npu_time_s": 0.125 if latency_s else 0.0,
                "decoder_npu_calls": 4,
                "decoder_steps": 2,
            }

    class FakePipeline:
        model = FakeWhisper()
        feature_extractor = SimpleNamespace(sampling_rate=16000)

        def __call__(self, audio_input, *, generate_kwargs):
            calls.append((len(audio_input["raw"]), self.model.npu_active))
            assert audio_input["sampling_rate"] == 16000
            assert np.all(audio_input["raw"] == 0)
            assert generate_kwargs == {"num_beams": 2}
            return {"text": "hello"}

    calls = []
    pipe = FakePipeline()

    def load_pipeline(args):
        assert args.model == str(tmp_path)
        assert args.device == "cpu"
        assert args.dev_no == 1
        assert args.encoder_core_mode == "single"
        assert args.target_clusters == ["0:0", 1]
        return pipe

    monkeypatch.setattr(asr, "_load_asr_pipeline", load_pipeline)
    clock = (index + elapsed for index in range(6) for elapsed in (0.0, latency_s))
    monkeypatch.setattr(asr_benchmark, "time", SimpleNamespace(perf_counter=lambda: next(clock)))
    argv = [
        "transformers-mblt",
        "asr",
        "measure",
        "--model",
        str(tmp_path),
        "--audio",
        *map(str, audio),
        "--device",
        "cpu",
        "--dev-no",
        "1",
        "--encoder-core-mode",
        "single",
        "--target-clusters",
        "0:0;1",
        "--warmup",
        "1",
        "--repeat",
        "2",
        "--num-beams",
        "2",
        "--json",
        str(result_path),
    ]
    if count_npu_time:
        argv.append("--count-npu-time")
    monkeypatch.setattr(sys, "argv", argv)
    assert main() == 0

    payload = json.loads(result_path.read_text(encoding="utf-8"))
    assert calls == [(16000, False), (32000, False)] + [(16000, count_npu_time), (32000, count_npu_time)] * 2
    assert pipe.model.timing_scopes == (4 if count_npu_time else 0)
    assert payload["num_transcriptions"] == 4
    assert payload["total_audio_s"] == 6.0
    assert payload["total_wall_time_s"] == 4 * latency_s
    assert payload["rtfx"] == pytest.approx(1.2 if latency_s else 0.0)
    assert payload["rtf"] == pytest.approx(1 / 1.2 if latency_s else 0.0)
    assert [item["latency_s"] for item in payload["transcriptions"]] == [latency_s] * 4
    assert [item["repeat"] for item in payload["transcriptions"]] == [1, 1, 2, 2]
    printed = capsys.readouterr().out
    assert "rtfx" in printed and "second.wav" in printed
    shares = {
        "npu_time_share": 0.15,
        "encoder_npu_time_share": 0.05,
        "decoder_npu_time_share": 0.1,
        "host_time_share": 0.85,
    }
    if count_npu_time and latency_s:
        assert "decoder_steps" in printed and "15.00%" in printed
        assert payload["npu_timing"] == {
            "encoder_npu_time_s": 0.25,
            "encoder_npu_calls": 4,
            "decoder_npu_time_s": 0.5,
            "decoder_npu_calls": 16,
            "decoder_steps": 8,
            "total_wall_time_s": 5.0,
            "host_time_s": 4.25,
            "encoder_to_decoder_npu_time_ratio": 0.5,
            "decoder_npu_time_per_step_s": 0.0625,
            **shares,
        }
        for item in [payload, *payload["transcriptions"]]:
            timing = item["npu_timing"]
            assert {key: timing[key] for key in shares} == shares
            assert sum(timing[key] for key in shares if key != "npu_time_share") == pytest.approx(1)
        assert payload["transcriptions"][0]["npu_timing"]["host_time_s"] == 1.0625
    elif count_npu_time:
        assert "NPU share" in printed and "n/a" in printed
        for item in [payload, *payload["transcriptions"]]:
            assert all(item["npu_timing"][key] is None for key in shares)
    else:
        assert "decoder_steps" not in printed and "NPU share" not in printed
        assert "npu_timing" not in payload
        assert all("npu_timing" not in item for item in payload["transcriptions"])


@pytest.mark.parametrize("language", [None, "en"])
def test_installed_asr_whisper_language_detection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, language: str | None
) -> None:
    import torch
    from transformers.models.whisper.generation_whisper import WhisperGenerationMixin

    class FakeWhisper(WhisperGenerationMixin):
        device = torch.device("cpu")
        decoder_calls = 0
        detection_calls = 0

        @contextmanager
        def benchmark_npu_timing(self):
            self.decoder_calls = 0
            yield

        def detect_language(self, **kwargs):
            self.detection_calls += 1
            self.decoder_calls += 1
            return torch.tensor([2])

        def get_benchmark_npu_timing(self):
            return {
                "encoder_npu_time_s": 0.125,
                "encoder_npu_calls": 1,
                "decoder_npu_time_s": self.decoder_calls * 0.125,
                "decoder_npu_calls": self.decoder_calls,
                "decoder_steps": 1,
            }

    class FakePipeline:
        feature_extractor = SimpleNamespace(sampling_rate=8000, n_samples=240000)
        type = "seq2seq_whisper"
        model = FakeWhisper()

        def __call__(self, audio_input, *, generate_kwargs):
            config = SimpleNamespace(
                is_multilingual=True,
                lang_to_id={"<|en|>": 2},
                task_to_id={"transcribe": 3, "translate": 4},
                decoder_start_token_id=1,
                return_timestamps=False,
            )
            assert generate_kwargs.get("num_beams") == 1
            self.model._set_language_and_task(
                generate_kwargs.get("language"), generate_kwargs.get("task"), None, config
            )
            tokens = self.model._retrieve_init_tokens(None, 1, config, SimpleNamespace(), 3000, {})
            assert tokens.tolist() == ([[1, 2, 3]] if language is not None else [[1, 2]])
            self.model.decoder_calls += 1
            return {"text": "hello"}

    pipe = FakePipeline()
    monkeypatch.setattr(asr, "_load_asr_pipeline", lambda args: pipe)
    clock = iter([0.0, 1.0])
    monkeypatch.setattr(asr_benchmark, "time", SimpleNamespace(perf_counter=lambda: next(clock)))
    result_path = tmp_path / "asr.json"
    wav = _wav(tmp_path / "speech.wav", frames=8)
    argv = [
        "transformers-mblt",
        "asr",
        "measure",
        "--model",
        "runtime",
        "--audio",
        str(wav),
        "--warmup",
        "0",
        "--num-beams",
        "1",
        "--count-npu-time",
        "--json",
        str(result_path),
    ]
    if language is not None:
        argv.extend(["--language", language, "--task", "transcribe"])
    monkeypatch.setattr(sys, "argv", argv)
    assert main() == 0
    payload = json.loads(result_path.read_text(encoding="utf-8"))
    assert payload["language"] == language
    assert payload["task"] == ("transcribe" if language is not None else None)
    assert payload["num_beams"] == 1
    assert pipe.model.detection_calls == int(language is None)
    assert payload["npu_timing"]["decoder_npu_calls"] == 1 + int(language is None)
    assert payload["transcriptions"][0]["npu_timing"]["decoder_npu_calls"] == 1 + int(language is None)


def test_installed_asr_does_not_drop_unsupported_whisper_language(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from transformers.models.whisper.generation_whisper import WhisperGenerationMixin

    class EnglishOnlyPipeline:
        feature_extractor = SimpleNamespace(sampling_rate=8000)

        def __call__(self, audio_input, *, generate_kwargs):
            WhisperGenerationMixin._set_language_and_task(
                generate_kwargs.get("language"),
                generate_kwargs.get("task"),
                None,
                SimpleNamespace(is_multilingual=False),
            )
            return {"text": "hello"}

    monkeypatch.setattr(asr, "_load_asr_pipeline", lambda args: EnglishOnlyPipeline())
    wav = _wav(tmp_path / "speech.wav", frames=8)
    args = build_parser().parse_args(
        ["asr", "measure", "--model", "whisper.en", "--audio", str(wav), "--language", "en"]
    )
    with pytest.raises(SystemExit, match="English-only model"):
        args._handler(args)


@pytest.mark.parametrize("model_type", ["mobilint-qwen3_asr", "mobilint-lfm2_audio"])
def test_installed_asr_loads_split_npu_options(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model_type: str
) -> None:
    import transformers

    import transformers_mblt

    monkeypatch.setattr(transformers_mblt, "register", lambda: None)
    monkeypatch.setattr(
        transformers.AutoConfig,
        "from_pretrained",
        lambda *args, **kwargs: SimpleNamespace(model_type=model_type),
    )
    captured = {}

    def fake_pipeline(**kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(transformers, "pipeline", fake_pipeline)
    args = build_parser().parse_args(
        [
            "asr",
            "measure",
            "--model",
            str(tmp_path),
            "--audio",
            "sample.wav",
            "--core-mode",
            "global8",
            "--decoder-core-mode",
            "single",
            "--dev-no",
            "2",
            "--revision",
            "W8",
            "--dtype",
            "float32",
        ]
    )
    asr._load_asr_pipeline(args)
    depthformer_options = (
        {"depthformer_core_mode": "global8", "depthformer_target_clusters": [0, 1], "depthformer_dev_no": 2}
        if model_type == "mobilint-lfm2_audio"
        else {}
    )
    assert captured == {
        "task": "automatic-speech-recognition",
        "model": str(tmp_path),
        "revision": "W8",
        "device": "cpu",
        "dtype": "float32",
        "trust_remote_code": True,
        "model_kwargs": {
            "encoder_core_mode": "global8",
            "encoder_target_clusters": [0, 1],
            "encoder_dev_no": 2,
            "decoder_core_mode": "single",
            "decoder_target_cores": ["0:0"],
            "decoder_dev_no": 2,
            **depthformer_options,
        },
    }
