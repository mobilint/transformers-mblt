"""Shared ASR pipeline loading and per-transcription benchmark measurements."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ASRNPUTiming:
    """Whisper component times and counters over one or more successful transcriptions."""

    encoder_npu_time_s: float
    encoder_npu_calls: int
    decoder_npu_time_s: float
    decoder_npu_calls: int
    decoder_steps: int
    total_wall_time_s: float

    @property
    def _npu_time_s(self) -> float:
        return self.encoder_npu_time_s + self.decoder_npu_time_s

    @property
    def host_time_s(self) -> float:
        return self.total_wall_time_s - self._npu_time_s

    def _wall_time_share(self, component_time_s: float) -> float | None:
        return component_time_s / self.total_wall_time_s if self.total_wall_time_s else None

    @property
    def npu_time_share(self) -> float | None:
        return self._wall_time_share(self._npu_time_s)

    @property
    def encoder_npu_time_share(self) -> float | None:
        return self._wall_time_share(self.encoder_npu_time_s)

    @property
    def decoder_npu_time_share(self) -> float | None:
        return self._wall_time_share(self.decoder_npu_time_s)

    @property
    def host_time_share(self) -> float | None:
        return self._wall_time_share(self.host_time_s)

    @property
    def encoder_to_decoder_npu_time_ratio(self) -> float | None:
        return self.encoder_npu_time_s / self.decoder_npu_time_s if self.decoder_npu_time_s else None

    @property
    def decoder_npu_time_per_step_s(self) -> float | None:
        return self.decoder_npu_time_s / self.decoder_steps if self.decoder_steps else None

    @classmethod
    def sum_samples(cls, samples: Sequence[SampleTiming]) -> ASRNPUTiming | None:
        timings = [sample.npu_timing for sample in samples if sample.npu_timing is not None]
        if not timings:
            return None
        return cls(
            encoder_npu_time_s=sum(timing.encoder_npu_time_s for timing in timings),
            encoder_npu_calls=sum(timing.encoder_npu_calls for timing in timings),
            decoder_npu_time_s=sum(timing.decoder_npu_time_s for timing in timings),
            decoder_npu_calls=sum(timing.decoder_npu_calls for timing in timings),
            decoder_steps=sum(timing.decoder_steps for timing in timings),
            total_wall_time_s=sum(timing.total_wall_time_s for timing in timings),
        )


@dataclass
class SampleTiming:
    """One ASR sample's measured timing and decoding stats."""

    sample_id: str
    audio_duration_s: float
    generate_time_s: float
    num_generated_tokens: int
    num_beams: int | None
    reference: str
    hypothesis: str
    effective_generate_kwargs: dict[str, Any] | None = None
    npu_timing: ASRNPUTiming | None = None


@dataclass(frozen=True)
class ASRSpeed:
    total_audio_s: float
    total_wall_time_s: float

    @property
    def rtf(self) -> float:
        return self.total_wall_time_s / self.total_audio_s if self.total_audio_s else 0.0

    @property
    def rtfx(self) -> float:
        return self.total_audio_s / self.total_wall_time_s if self.total_wall_time_s else 0.0


def summarize_asr_speed(samples: Sequence[SampleTiming]) -> ASRSpeed:
    """Sum audio and non-overlapping transcription intervals, excluding warmup."""
    return ASRSpeed(
        total_audio_s=sum(sample.audio_duration_s for sample in samples),
        total_wall_time_s=sum(sample.generate_time_s for sample in samples),
    )


def resample_audio(audio_array: Any, source_rate: int, target_rate: int = 16000) -> Any:
    """Resample mono audio with a polyphase filter.

    Args:
        audio_array: Mono float audio samples.
        source_rate: Original sampling rate.
        target_rate: Desired sampling rate.

    Returns:
        Resampled mono audio array.
    """

    import numpy as np
    from scipy.signal import resample_poly

    if int(source_rate) == int(target_rate):
        return np.asarray(audio_array, dtype=np.float32)

    divisor = math.gcd(int(source_rate), int(target_rate))
    up = int(target_rate) // divisor
    down = int(source_rate) // divisor
    resampled = resample_poly(np.asarray(audio_array, dtype=np.float32), up, down)
    return np.asarray(resampled, dtype=np.float32)


def asr_pipeline_inputs(sample: Mapping[str, Any]) -> list[tuple[Any, dict[str, Any]]]:
    """Build pipeline-compatible ASR inputs for one sample."""

    audio = sample["audio"]
    audio_array = audio["array"]
    sampling_rate = int(audio["sampling_rate"])
    return [({"raw": audio_array, "sampling_rate": sampling_rate}, {})]


def extract_hypothesis_text(output: Any) -> str:
    """Extract transcript text from heterogeneous ASR pipeline outputs."""

    if isinstance(output, str):
        return output
    if isinstance(output, dict):
        text = output.get("text")
        if isinstance(text, str):
            return text
        chunks = output.get("chunks")
        if isinstance(chunks, list):
            parts: list[str] = []
            for chunk in chunks:
                if isinstance(chunk, dict):
                    chunk_text = chunk.get("text")
                    if isinstance(chunk_text, str) and chunk_text.strip():
                        parts.append(chunk_text.strip())
            if parts:
                return " ".join(parts)
    return str(output)


def retryable_generate_kwargs(generate_kwargs: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return retry variants that progressively drop optional kwargs."""

    current = dict(generate_kwargs)
    attempts = [dict(current)]
    for key in ("task", "language", "return_timestamps", "early_stopping", "max_new_tokens", "num_beams"):
        if key in current:
            current = dict(current)
            current.pop(key, None)
            attempts.append(dict(current))
    return attempts


def is_retryable_generate_kwargs_error(exc: TypeError | ValueError) -> bool:
    """Return whether an exception indicates unsupported pipeline kwargs."""

    message = str(exc).lower()
    known_kwargs = (
        "task",
        "language",
        "return_timestamps",
        "early_stopping",
        "max_new_tokens",
        "num_beams",
        "generate_kwargs",
    )
    has_known_kwarg = any(keyword in message for keyword in known_kwargs)
    has_unsupported_shape = any(keyword in message for keyword in ("unexpected keyword", "unsupported", "unused"))
    return has_known_kwarg and has_unsupported_shape


def extract_generated_token_count(pipe: Any, output: Any, text: str) -> int:
    """Best-effort token count extraction for benchmark throughput reporting."""

    if isinstance(output, dict):
        for key in ("token_ids", "tokens", "generated_token_ids"):
            value = output.get(key)
            if isinstance(value, list):
                return len(value)

    def _extract_input_ids_length(encoded: Any) -> int | None:
        if isinstance(encoded, Mapping):
            input_ids = encoded.get("input_ids")
        else:
            input_ids = getattr(encoded, "input_ids", None)
        if input_ids is None:
            return None
        try:
            return len(input_ids)
        except TypeError:
            return None

    processor = getattr(pipe, "processor", None)
    candidates = [
        getattr(pipe, "tokenizer", None),
        getattr(processor, "tokenizer", None) if processor is not None else None,
        processor,
    ]
    for tokenizer in candidates:
        if not callable(tokenizer):
            continue
        try:
            encoded = tokenizer(text, add_special_tokens=False)
        except TypeError:
            try:
                encoded = tokenizer(text)
            except (AttributeError, TypeError, ValueError, RuntimeError):
                continue
        except (AttributeError, ValueError, RuntimeError):
            continue
        input_ids_length = _extract_input_ids_length(encoded)
        if input_ids_length is not None:
            return input_ids_length
    return len(text.split())


def resolve_pipeline_num_beams(pipe: Any) -> int:
    """Return the beam count that should be used for an ASR pipeline default.

    Hugging Face's ASR pipeline installs its own default generation config with
    ``num_beams=5``. For benchmarking, prefer the loaded model generation config
    so omitted ``--num-beams`` values measure the model default instead of the
    pipeline default. If no model value is available, fall back to greedy search.
    """

    model = getattr(pipe, "model", None)
    model_generation_config = getattr(model, "generation_config", None)
    model_num_beams = getattr(model_generation_config, "num_beams", None)
    if model_num_beams is not None:
        return int(model_num_beams)
    return 1


def configure_pipeline_num_beams_from_model(pipe: Any) -> Any:
    """Align an ASR pipeline generation config beam count with the model default."""

    generation_config = getattr(pipe, "generation_config", None)
    if generation_config is not None:
        generation_config.num_beams = resolve_pipeline_num_beams(pipe)
    return pipe


def _has_pipeline_generation_config(pipe: Any) -> bool:
    """Return whether a pipeline exposes generation config defaults to generate calls."""

    return getattr(pipe, "generation_config", None) is not None


def build_transformers_asr_pipeline(
    hf_pipeline: Callable[..., Any],
    *,
    model: str,
    revision: str | None,
    device: str | None,
    device_map: str | None,
    dtype: str | None,
    trust_remote_code: bool,
    model_kwargs: dict[str, Any],
) -> Any:
    """Load and configure a Hugging Face ASR pipeline across supported versions."""
    kwargs: dict[str, Any] = {
        "task": "automatic-speech-recognition",
        "model": model,
        "trust_remote_code": trust_remote_code,
    }
    if revision:
        kwargs["revision"] = revision
    if device is not None:
        kwargs["device"] = device
    if device_map:
        kwargs["device_map"] = device_map
    if model_kwargs:
        kwargs["model_kwargs"] = model_kwargs
    if dtype:
        kwargs["dtype"] = dtype
        try:
            return configure_pipeline_num_beams_from_model(hf_pipeline(**kwargs))
        except TypeError:
            kwargs["torch_dtype"] = kwargs.pop("dtype")
    return configure_pipeline_num_beams_from_model(hf_pipeline(**kwargs))


def measure_asr_sample(
    pipe: Any,
    sample: Mapping[str, Any],
    generate_kwargs: Mapping[str, Any],
    *,
    count_npu_time: bool = False,
    transcribe: Callable[..., SampleTiming] | None = None,
    native_language: str | None = None,
) -> SampleTiming:
    """Measure one transcription, opting in to Whisper NPU counters when supported."""
    if transcribe is None:
        transcribe = run_one_sample
    model = getattr(pipe, "model", None) if count_npu_time else None
    npu_timing_scope = getattr(model, "benchmark_npu_timing", None)
    if npu_timing_scope is None:
        return transcribe(pipe, sample, generate_kwargs, native_language=native_language)
    with npu_timing_scope():
        timing = transcribe(pipe, sample, generate_kwargs, native_language=native_language)
    timing.npu_timing = ASRNPUTiming(total_wall_time_s=timing.generate_time_s, **model.get_benchmark_npu_timing())
    return timing


def asr_language_task_generate_kwargs(language: str | None, task: str | None) -> dict[str, str]:
    """Forward only explicit decoding hints, preserving pipeline defaults otherwise."""
    return {key: value for key, value in (("language", language), ("task", task)) if value is not None}


def asr_pipeline_call_kwargs(generate_kwargs: Mapping[str, Any]) -> dict[str, Any]:
    return {"generate_kwargs": dict(generate_kwargs)} if generate_kwargs else {}


def run_one_sample(
    pipe: Any,
    sample: Mapping[str, Any],
    generate_kwargs: Mapping[str, Any],
    *,
    native_language: str | None = None,
    time_module: Any = None,
    supports_native_transcribe_language: Any = None,
    pipeline_inputs_builder: Any = asr_pipeline_inputs,
    pipeline_call_kwargs_builder: Any = asr_pipeline_call_kwargs,
    retryable_generate_kwargs_builder: Any = retryable_generate_kwargs,
    retryable_error_checker: Any = is_retryable_generate_kwargs_error,
    retry_optional_kwargs: bool = False,
    hypothesis_text_extractor: Any = extract_hypothesis_text,
    generated_token_count_extractor: Any = extract_generated_token_count,
) -> SampleTiming:
    """Execute one ASR sample through a pipeline/native backend."""

    time_module = time if time_module is None else time_module
    audio = sample["audio"]
    audio_array = audio["array"]
    sampling_rate = int(audio["sampling_rate"])
    audio_duration_s = float(audio.get("duration_s", len(audio_array) / sampling_rate))
    start = time_module.perf_counter()

    if hasattr(pipe, "transcribe"):
        transcribe_kwargs: dict[str, Any] = {"audio": (audio_array, sampling_rate)}
        if native_language is not None and supports_native_transcribe_language is not None and supports_native_transcribe_language(pipe):
            transcribe_kwargs["language"] = native_language
        results = pipe.transcribe(**transcribe_kwargs)
        if not results:
            raise RuntimeError("Qwen3-ASR native transcribe returned no results.")
        elapsed = time_module.perf_counter() - start
        hypothesis_raw = str(results[0].text)
        token_count = generated_token_count_extractor(pipe, results[0], hypothesis_raw)
        return SampleTiming(
            sample_id=str(sample["id"]),
            audio_duration_s=audio_duration_s,
            generate_time_s=float(elapsed),
            num_generated_tokens=int(token_count),
            num_beams=(int(generate_kwargs["num_beams"]) if generate_kwargs.get("num_beams") is not None else None),
            reference=str(sample["reference"]),
            hypothesis=hypothesis_raw,
        )

    output = None
    last_error: BaseException | None = None
    effective_generate_kwargs: dict[str, Any] | None = None
    attempts = retryable_generate_kwargs_builder(generate_kwargs) if retry_optional_kwargs else [generate_kwargs]
    for pipeline_input, extra_kwargs in pipeline_inputs_builder(sample):
        for attempt_kwargs in attempts:
            try:
                output = pipe(
                    pipeline_input,
                    **extra_kwargs,
                    **pipeline_call_kwargs_builder(attempt_kwargs),
                )
                effective_generate_kwargs = dict(attempt_kwargs)
                if _has_pipeline_generation_config(pipe):
                    effective_generate_kwargs.setdefault("num_beams", resolve_pipeline_num_beams(pipe))
                break
            except TypeError as exc:
                if retry_optional_kwargs and retryable_error_checker(exc):
                    last_error = exc
                    continue
                raise
            except ValueError as exc:
                if retry_optional_kwargs and retryable_error_checker(exc):
                    last_error = exc
                    continue
                raise
        if output is not None:
            break
    if output is None:
        if last_error is not None:
            raise last_error
        raise RuntimeError("ASR pipeline produced no output.")
    elapsed = time_module.perf_counter() - start
    hypothesis_raw = hypothesis_text_extractor(output)
    token_count = generated_token_count_extractor(pipe, output, hypothesis_raw)
    effective_num_beams = (
        int(effective_generate_kwargs["num_beams"])
        if effective_generate_kwargs is not None and effective_generate_kwargs.get("num_beams") is not None
        else None
    )
    return SampleTiming(
        sample_id=str(sample["id"]),
        audio_duration_s=audio_duration_s,
        generate_time_s=float(elapsed),
        num_generated_tokens=int(token_count),
        num_beams=effective_num_beams,
        reference=str(sample["reference"]),
        hypothesis=hypothesis_raw,
        effective_generate_kwargs=effective_generate_kwargs,
    )
