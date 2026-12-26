"""Installed CLI for ASR speed measurements on local audio."""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path
from typing import Any

from ..utils.benchmark_cli_common import (
    CORE_MODE_CHOICES,
    add_pipeline_device_args,
    apply_core_mode_model_kwargs,
    apply_subconfig_core_mode_model_kwargs,
    parse_positive_int,
    parse_target_clusters,
    parse_target_cores,
    resolve_default_device,
    write_benchmark_json,
)
from .tps_table import SECTION_ASR_MEASURE, SECTION_ASR_NPU_TIMING, render_run_json, render_units


def _nonnegative_int(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("expected a non-negative integer")
    return number


def add_asr_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = subparsers.add_parser("asr", help="Measure automatic speech recognition speed")
    commands = parser.add_subparsers(dest="asr_cmd", required=True)
    measure = commands.add_parser("measure", help="Measure transcription latency and real-time factor on local WAVs")
    measure.add_argument("--model", required=True, help="Hub model ID or local runtime model directory")
    measure.add_argument(
        "--audio", type=Path, nargs="+", required=True, metavar="WAV", help="local PCM or floating-point WAV files"
    )
    measure.add_argument("--revision", help="model revision (e.g., W8)")
    add_pipeline_device_args(measure)
    measure.add_argument("--core-mode", choices=CORE_MODE_CHOICES, help="Mobilint NPU core mode")
    measure.add_argument(
        "--target-cores", type=parse_target_cores, help='semicolon-separated NPU cores (e.g., "0:0:0")'
    )
    measure.add_argument(
        "--target-clusters", type=parse_target_clusters, help='semicolon-separated NPU clusters (e.g., "0:0")'
    )
    for component in ("encoder", "decoder"):
        measure.add_argument(
            f"--{component}-core-mode", choices=CORE_MODE_CHOICES, help=f"override core mode for the {component}"
        )
    measure.add_argument("--language", help="Whisper language code (omit to keep the model's default)")
    measure.add_argument("--task", choices=("transcribe", "translate"), help="Whisper decoding task")
    measure.add_argument("--num-beams", type=parse_positive_int, help="beam count (defaults to the model setting)")
    measure.add_argument(
        "--warmup", type=_nonnegative_int, default=1, help="unmeasured passes over all WAVs (default: 1)"
    )
    measure.add_argument(
        "--repeat", type=parse_positive_int, default=1, help="measured passes over all WAVs (default: 1)"
    )
    measure.add_argument(
        "--count-npu-time", action="store_true", help="report Mobilint Whisper NPU timing (off by default)"
    )
    measure.add_argument("--json", help="write the benchmark result as JSON")
    measure.set_defaults(_handler=_cmd_measure)


def _load_asr_pipeline(args: argparse.Namespace) -> Any:
    from transformers import AutoConfig
    from transformers import pipeline as hf_pipeline

    from .. import register
    from ..utils.asr_benchmark import build_transformers_asr_pipeline
    from ..utils.configuration_utils import MobilintEncoderDecoderConfigMixin

    register()
    config = AutoConfig.from_pretrained(args.model, revision=args.revision, trust_remote_code=args.trust_remote_code)
    model_type = getattr(config, "model_type", "")
    is_mobilint = model_type.startswith("mobilint-") or args.model.startswith("mobilint/")
    split_backends = isinstance(config, MobilintEncoderDecoderConfigMixin) or model_type == "mobilint-qwen3_asr"
    if model_type == "mobilint-lfm2_audio":
        prefixes = ("encoder", "decoder", "depthformer")
    elif split_backends:
        prefixes = ("encoder", "decoder")
    else:
        prefixes = ()
    if (args.encoder_core_mode or args.decoder_core_mode) and not prefixes:
        raise ValueError("--encoder-core-mode and --decoder-core-mode require an encoder/decoder NPU model")
    model_kwargs: dict[str, Any] = {}
    if prefixes:
        apply_subconfig_core_mode_model_kwargs(
            model_kwargs,
            prefixes,
            args.core_mode,
            subconfig_core_modes={"encoder": args.encoder_core_mode, "decoder": args.decoder_core_mode},
            base_dev_no=args.dev_no,
            base_target_cores=args.target_cores,
            base_target_clusters=args.target_clusters,
        )
        if args.dev_no is not None:
            model_kwargs.update({f"{prefix}_dev_no": args.dev_no for prefix in prefixes})
    elif is_mobilint:
        apply_core_mode_model_kwargs(
            model_kwargs,
            args.core_mode,
            dev_no=args.dev_no,
            target_cores=args.target_cores,
            target_clusters=args.target_clusters,
        )
        if args.dev_no is not None:
            model_kwargs["dev_no"] = args.dev_no
    elif any(value is not None for value in (args.core_mode, args.target_cores, args.target_clusters)):
        raise ValueError("NPU core options require a Mobilint NPU model")
    device = args.device
    if device is None and not args.device_map:
        device = (
            "cpu" if is_mobilint else resolve_default_device(device=None, device_explicit=False, model_id=args.model)
        )
    return build_transformers_asr_pipeline(
        hf_pipeline,
        model=args.model,
        revision=args.revision,
        device=device,
        device_map=args.device_map,
        dtype=args.dtype,
        trust_remote_code=args.trust_remote_code,
        model_kwargs=model_kwargs,
    )


def _load_wav(path: Path, target_rate: int) -> dict[str, Any]:
    import numpy as np
    from scipy.io import wavfile

    from ..utils.asr_benchmark import resample_audio

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", wavfile.WavFileWarning)
            rate, raw = wavfile.read(path)
        if raw.size == 0 or rate <= 0:
            raise ValueError("empty WAV or invalid sampling rate")
        samples = raw.astype(np.float32)
        if raw.dtype.kind == "u":
            midpoint = (np.iinfo(raw.dtype).max + 1) / 2
            samples = (samples - midpoint) / midpoint
        elif raw.dtype.kind == "i":
            samples /= -np.iinfo(raw.dtype).min
        if samples.ndim == 2:
            samples = samples.mean(axis=1)
        if not np.isfinite(samples).all():
            raise ValueError("non-finite WAV samples")
        return {
            "id": str(path),
            "audio": {
                "array": resample_audio(samples, rate, target_rate),
                "sampling_rate": target_rate,
                "duration_s": len(raw) / rate,
            },
            "reference": "",
        }
    except (EOFError, ValueError, OSError, wavfile.WavFileWarning) as exc:
        raise ValueError(f"Cannot read WAV {path}: {exc}") from exc


def _cmd_measure(args: argparse.Namespace) -> int:
    from ..utils.asr_benchmark import (
        ASRNPUTiming,
        asr_language_task_generate_kwargs,
        measure_asr_sample,
        resolve_pipeline_num_beams,
        summarize_asr_speed,
    )

    if args.device is not None and args.device_map is not None:
        raise SystemExit("--device and --device-map are mutually exclusive")
    try:
        pipe = _load_asr_pipeline(args)
        target_rate = pipe.feature_extractor.sampling_rate
        samples = [_load_wav(path, target_rate) for path in args.audio]
        if getattr(pipe, "type", None) == "seq2seq_whisper":
            max_audio_s = pipe.feature_extractor.n_samples / target_rate
            for sample in samples:
                if sample["audio"]["duration_s"] > max_audio_s:
                    raise ValueError(f"Split Whisper input into clips of at most {max_audio_s:g} s: {sample['id']}")
        generate_kwargs: dict[str, Any] = asr_language_task_generate_kwargs(args.language, args.task)
        if args.num_beams is not None:
            generate_kwargs["num_beams"] = args.num_beams
        for _ in range(args.warmup):
            for sample in samples:
                measure_asr_sample(pipe, sample, generate_kwargs)
        timings = []
        transcriptions = []
        for repeat in range(1, args.repeat + 1):
            for sample in samples:
                timing = measure_asr_sample(pipe, sample, generate_kwargs, count_npu_time=args.count_npu_time)
                timings.append(timing)
                row = {"audio": timing.sample_id, "repeat": repeat, "latency_s": timing.generate_time_s}
                if timing.npu_timing is not None:
                    row["npu_timing"] = render_run_json(SECTION_ASR_NPU_TIMING, timing.npu_timing)
                transcriptions.append(row)
        speed = render_run_json(SECTION_ASR_MEASURE, summarize_asr_speed(timings))
        totals = ASRNPUTiming.sum_samples(timings)
        npu_timing = None if totals is None else render_run_json(SECTION_ASR_NPU_TIMING, totals)
        effective_generate_kwargs = timings[0].effective_generate_kwargs or {}
        generation_config = getattr(pipe, "generation_config", None)
        payload = {
            "schema_version": 1,
            "model": args.model,
            "revision": args.revision,
            "warmup": args.warmup,
            "repeat": args.repeat,
            "num_transcriptions": len(timings),
            "language": effective_generate_kwargs.get("language", getattr(generation_config, "language", None)),
            "task": effective_generate_kwargs.get("task", getattr(generation_config, "task", None)),
            "num_beams": effective_generate_kwargs.get("num_beams", resolve_pipeline_num_beams(pipe)),
            **speed,
            "transcriptions": transcriptions,
        }
        if npu_timing is not None:
            payload["npu_timing"] = npu_timing
        if args.json:
            write_benchmark_json(args.json, payload)
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc

    print(f"{'Metric':<36} {'Value':>14}  Unit")
    _print_metrics(speed, SECTION_ASR_MEASURE)
    if npu_timing is not None:
        _print_metrics(npu_timing, SECTION_ASR_NPU_TIMING)
    elif args.count_npu_time:
        print("NPU timing unavailable: this pipeline is not a Mobilint Whisper model.")
    share_column = "  NPU share" if npu_timing is not None else ""
    print(f"\n  Repeat    Latency (s){share_column}  Audio")
    for row in transcriptions:
        share = row.get("npu_timing", {}).get("npu_time_share")
        displayed_share = f"{share:9.2%}" if share is not None else f"{'n/a':>9}"
        share_cell = f"  {displayed_share}" if npu_timing is not None else ""
        print(f"{row['repeat']:>8}  {row['latency_s']:>13.6f}{share_cell}  {row['audio']}")
    return 0


def _print_metrics(metrics: dict[str, Any], section: str) -> None:
    units = render_units(section)
    for key, value in metrics.items():
        display = f"{value:.6f}" if isinstance(value, float) else str(value) if value is not None else "n/a"
        print(f"{key:<36} {display:>14}  {units[key]}")
