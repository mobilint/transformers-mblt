"""Pipeline helpers for the ASR benchmark CLI.

This module isolates model-loading and per-sample execution behavior so the main
ASR benchmark entry script can stay focused on CLI orchestration.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from benchmark.transformers.asr_metrics import add_device_efficiency_metrics
from benchmark.transformers.asr_qwen_utils import QWEN_ASR_INSTALL_HINT
from transformers_mblt.cli.tps_table import SECTION_ASR_NPU_TIMING, iter_json_rows, json_key_for
from transformers_mblt.utils.asr_benchmark import build_transformers_asr_pipeline


def build_asr_pipeline(
    target: Any,
    *,
    revision: str | None,
    device: str | None,
    device_map: str | None,
    dtype: str | None,
    trust_remote_code: bool,
    core_mode: str | None,
    native_generate_kwargs: Mapping[str, Any] | None,
    is_cuda_device: Any,
    resolve_torch_dtype: Any,
    is_qwen3_asr_model: Any,
    quiet_apscheduler_info_logs: Any,
    move_native_qwen3_asr_to_device: Any,
    configure_native_qwen3_asr_generate: Any,
    ensure_qwen3_asr_backend_registered: Any,
    apply_asr_core_mode_model_kwargs: Any,
    hf_pipeline: Any,
    encoder_core_mode: str | None = None,
    decoder_core_mode: str | None = None,
) -> Any:
    """Build one ASR pipeline/native model for benchmarking."""

    if target.is_original and is_qwen3_asr_model(target.model_id):
        ensure_qwen3_asr_backend_registered()
        try:
            import qwen_asr
        except ModuleNotFoundError as exc:
            missing = exc.name or ""
            if missing == "qwen_asr" or missing.startswith("qwen_asr."):
                raise ModuleNotFoundError(QWEN_ASR_INSTALL_HINT) from exc
            raise

        quiet_apscheduler_info_logs()

        resolved_native_generate_kwargs = dict(native_generate_kwargs or {})
        native_kwargs: dict[str, Any] = {
            "trust_remote_code": trust_remote_code,
            "max_inference_batch_size": 1,
            "max_new_tokens": int(resolved_native_generate_kwargs.get("max_new_tokens", 512)),
        }
        torch_dtype = resolve_torch_dtype(dtype)
        if device_map:
            native_kwargs["device_map"] = device_map
        elif is_cuda_device(device):
            native_kwargs["device_map"] = device
        if torch_dtype is not None:
            native_kwargs["torch_dtype"] = torch_dtype
        if revision:
            native_kwargs["revision"] = revision
        pipe = qwen_asr.Qwen3ASRModel.from_pretrained(target.model_id, **native_kwargs)
        move_native_qwen3_asr_to_device(pipe, device=device, device_map=device_map)
        return configure_native_qwen3_asr_generate(pipe, resolved_native_generate_kwargs)

    model_kwargs = apply_asr_core_mode_model_kwargs(
        {}, target.model_id, core_mode, encoder_core_mode=encoder_core_mode, decoder_core_mode=decoder_core_mode
    )
    if target.mxq_path:
        model_kwargs["mxq_path"] = target.mxq_path
    return build_transformers_asr_pipeline(
        hf_pipeline,
        model=target.model_id,
        revision=revision,
        device=device,
        device_map=device_map,
        dtype=dtype,
        trust_remote_code=trust_remote_code,
        model_kwargs=model_kwargs,
    )


def write_combined_outputs(
    *,
    output_dir: Path,
    host_pc_info_filename: str,
    asr_metric_summary_cls: type,
    format_metrics_row_func: Any,
    markdown_table_func: Any,
    existing_png_paths_func: Any,
    write_summary_markdown_func: Any,
    make_rtf_chart_func: Any,
) -> None:
    """Build combined CSV/Markdown/chart outputs from per-target ASR JSON files."""

    import csv
    import dataclasses
    import json

    rows: list[dict[str, Any]] = []
    status_rows: list[list[Any]] = []
    summary_field_names = {field.name for field in dataclasses.fields(asr_metric_summary_cls)}
    npu_timing_keys = [
        json_key_for(column, SECTION_ASR_NPU_TIMING) for column in iter_json_rows(SECTION_ASR_NPU_TIMING)
    ]
    for path in sorted(output_dir.glob("*.json")):
        if path.name == host_pc_info_filename:
            continue
        try:
            with path.open("r", encoding="utf-8") as file:
                payload = json.load(file)
        except (OSError, json.JSONDecodeError):
            continue
        task = payload.get("task")
        legacy_benchmark_type = payload.get("benchmark_type")
        if task != "automatic-speech-recognition" and legacy_benchmark_type != "automatic-speech-recognition":
            continue
        if payload.get("status"):
            status_rows.append(
                [
                    str(payload.get("model", path.stem)),
                    payload.get("num_beams", ""),
                    payload.get("status", ""),
                    payload.get("reason", ""),
                ]
            )
            continue
        asr = payload.get("asr")
        if not isinstance(asr, dict):
            continue
        try:
            summary_payload = {name: asr[name] for name in summary_field_names}
            summary = asr_metric_summary_cls(**summary_payload)
        except KeyError as exc:
            print(f"Warning: skipping {path.name} because ASR summary is missing field: {exc.args[0]}")
            continue
        except TypeError as exc:
            print(f"Warning: skipping {path.name} because ASR summary is invalid: {exc}")
            continue
        device_metric = payload.get("device") if isinstance(payload.get("device"), dict) else {}
        device_metric = add_device_efficiency_metrics(asr, device_metric)
        payload_num_beams = payload.get("num_beams")
        row_num_beams = int(payload_num_beams) if isinstance(payload_num_beams, int) else None
        row = format_metrics_row_func(str(payload.get("model", path.stem)), row_num_beams, summary, device_metric)
        npu_timing = asr.get("npu_timing")
        if isinstance(npu_timing, dict):
            row.update({key: npu_timing[key] for key in npu_timing_keys if key in npu_timing})
        rows.append(row)

    combined_csv = output_dir / "combined.csv"
    combined_md = output_dir / "combined.md"
    status_md = output_dir / "combined_status.md"
    if rows:
        headers: list[str] = []
        seen_headers: set[str] = set()
        for row in rows:
            for key in row:
                if key not in seen_headers:
                    headers.append(key)
                    seen_headers.add(key)
        with combined_csv.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=headers)
            writer.writeheader()
            for row in rows:
                writer.writerow({key: ("" if value is None else value) for key, value in row.items()})

        npu_timing_keys = [key for key in npu_timing_keys if key in seen_headers]
        markdown_rows = []
        for row in rows:
            markdown_rows.append(
                [
                    row.get("model", ""),
                    row.get("num_beams", ""),
                    f"{100.0 * float(row.get('wer', 0.0)):.2f}",
                    f"{100.0 * float(row.get('cer', 0.0)):.2f}",
                    f"{float(row.get('mean_latency_s', 0.0)):.4f}",
                    f"{float(row.get('p95_latency_s', 0.0)):.4f}",
                    f"{float(row.get('throughput_samples_per_s', 0.0)):.4f}",
                    f"{float(row.get('rtf', 0.0)):.4f}",
                    f"{float(row.get('inverse_rtf', 0.0)):.4f}",
                    "" if row.get("sec_per_j") is None else f"{float(row['sec_per_j']):.4f}",
                    "" if row.get("j_per_sec") is None else f"{float(row['j_per_sec']):.6f}",
                    f"{float(row.get('decode_tokens_per_s', 0.0)):.4f}",
                    *[f"{row[key]:.6g}" if row.get(key) is not None else "" for key in npu_timing_keys],
                ]
            )
        combined_md.write_text(
            markdown_table_func(
                [
                    "model",
                    "num_beams",
                    "WER(%)",
                    "CER(%)",
                    "mean_latency_s",
                    "p95_latency_s",
                    "samples_per_s",
                    "RTF",
                    "inverse_RTF",
                    "sec/J",
                    "J/sec",
                    "decode_tokens_per_s",
                    *npu_timing_keys,
                ],
                markdown_rows,
            ),
            encoding="utf-8",
        )
    else:
        combined_md.write_text("No ASR results found.\n", encoding="utf-8")
    status_markdown = ""
    if status_rows:
        status_markdown = markdown_table_func(["model", "num_beams", "status", "reason"], status_rows)
        status_md.write_text(status_markdown, encoding="utf-8")
        with combined_md.open("a", encoding="utf-8") as file:
            file.write("\n## ASR status-only targets\n\n")
            file.write(status_markdown)
    elif status_md.exists():
        status_md.unlink()

    make_rtf_chart_func(output_dir, rows)
    write_summary_markdown_func(
        output_dir / "summary.md",
        title="Automatic Speech Recognition Benchmark Summary",
        host_info_path=output_dir / host_pc_info_filename,
        table_markdown_path=combined_md,
        plot_paths=existing_png_paths_func(
            output_dir,
            prefixes=("rtf", "wer", "cer", "sec_per_j", "j_per_sec"),
        ),
        plot_tables={},
    )


def make_rtf_chart(
    *,
    output_dir: Path,
    rows: Sequence[Mapping[str, Any]],
    plot_scalar_chart_func: Any,
) -> None:
    """Render summary ASR metric charts from combined ASR rows."""

    if not rows:
        return

    def _chart_model_label(row: Mapping[str, Any]) -> str:
        model_name = str(row.get("model", ""))
        num_beams = row.get("num_beams")
        beam_tag = "default" if num_beams is None or num_beams == "" else str(int(num_beams))
        return f"{model_name}_beams{beam_tag}"

    metrics_by_folder: list[dict[str, Any]] = []
    folder_metrics: dict[str, Any] = {}
    for row in rows:
        folder_metrics[_chart_model_label(row)] = row
    metrics_by_folder.append(folder_metrics)
    models = sorted(folder_metrics.keys())
    labels = [output_dir.name]

    def _selector(key: str, scale: float = 1.0):
        return lambda item: None if item.get(key) is None else scale * float(item[key])

    for filename, key, title, x_label, scale in (
        ("rtf.png", "rtf", "Real-Time Factor", "RTF", 1.0),
        ("sec_per_j.png", "sec_per_j", "Seconds Per Joule", "Seconds Per Joule", 1.0),
        ("j_per_sec.png", "j_per_sec", "Joules Per Audio Second", "Joules Per Audio Second", 1.0),
        ("wer.png", "wer", "Word Error Rate", "WER (%)", 100.0),
        ("cer.png", "cer", "Character Error Rate", "CER (%)", 100.0),
    ):
        try:
            plot_scalar_chart_func(
                models=models,
                folder_labels=labels,
                metrics_by_folder=metrics_by_folder,
                scalar_selector=_selector(key, scale),
                title=title,
                x_label=x_label,
                output_path=output_dir / filename,
            )
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            print(f"Warning: failed to build {filename}: {exc}")
