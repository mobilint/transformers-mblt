"""Single-sequence prefill: prepare one chunk ahead without concurrent KV writes."""

import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from typing import Callable, Optional, TypeVar

import numpy as np
import qbruntime
import torch


class _UnsupportedBufferModel(Exception):
    """infer_buffer rejected a CPU-offloaded MXQ before executing its first chunk."""


_Chunk = TypeVar("_Chunk")


def _run_chunks(
    seq_len: int, chunk_size: int, stage: Callable[[int], _Chunk],
    infer: Callable[[_Chunk, int], None], advance: Callable[[int, int, float], None],
) -> None:
    """Wait for any outstanding preparation on failure before the caller releases buffers."""
    with ThreadPoolExecutor(max_workers=1) as worker:
        current = stage(0)
        for start in range(0, seq_len, chunk_size):
            end = min(start + chunk_size, seq_len)
            pending = worker.submit(stage, end) if end < seq_len else None
            before = time.perf_counter()
            infer(current, start)
            advance(start, end, time.perf_counter() - before)
            if pending is not None:
                current = pending.result()


def pipeline_prefill(
    model: qbruntime.Model,
    seq_len: int,
    chunk_size: int,
    cache_size: int,
    prepare: Callable[[int, int], list[np.ndarray]],
    advance: Callable[[int, int, float], None],
    quantized: bool = False,
) -> Optional[np.ndarray]:
    """Stage HWC inputs in alternating runtime buffers and unpack only the last output.

    Return None before any KV write for unsupported layouts. Use host buffers, not device-resident
    NPUData: the latter can give different results from infer on global-core LLMs.
    """
    if not hasattr(model, "infer_buffer") or model.get_num_model_variants() != 1:
        return None
    outputs = model.get_model_output_shape()
    if len(outputs) != 1 or tuple(outputs[0][:2]) != (1, 1) or len(outputs[0]) != 3 or outputs[0][-1] <= 0:
        return None
    if quantized:
        # Standalone reposition_inputs accepts float32 and uint8, not signed int8. Let the runtime
        # handle the native layout, while still looking up the next chunk on the worker.
        @torch.no_grad()
        def lookup(start: int) -> list[np.ndarray]:
            return prepare(start, min(start + chunk_size, seq_len))

        # Only request native intermediate logits if the MXQ accepts that output dtype. Probe
        # before the first write rather than retrying an inference that might have changed KV.
        try:
            model.acquire_output_npu_data(list(outputs[0]), dtype=qbruntime.DataType.Int8)
            raw_output = True
        except qbruntime.QbRuntimeError as exc:
            if "Model_DtypeMismatched" not in str(exc):
                raise
            raw_output = False

        def infer_int8(rows: list[np.ndarray], start: int) -> None:
            nonlocal last
            intermediate = raw_output and start + chunk_size < seq_len
            if intermediate:
                result = model.infer(rows, None, cache_size + start)
            else:
                result = model.infer_to_float(rows, cache_size=cache_size + start)
            if result is None:
                raise RuntimeError("Text MXQ inference returned None.")
            if not intermediate:
                last = result[0].reshape(outputs[0])

        last = None
        _run_chunks(seq_len, chunk_size, lookup, infer_int8, advance)
        return last

    shapes = model.get_model_input_shape()
    infos = model.get_input_buffer_info()
    # reposition_inputs takes raw pointers and sequence multipliers, not checked tensor shapes.
    # Only use it when every input has a single dynamic width and one HWC row per token.
    if len(infos) != len(shapes) or any(
        len(shape) != 3 or shape[1] != -1 or info.original_shape() != (shape[0], 1, shape[2])
        or chunk_size > info.max_width
        for info, shape in zip(infos, shapes)
    ):
        return None
    output_infos = model.get_output_buffer_info()
    if len(output_infos) != 1 or tuple(outputs[0]) != output_infos[0].original_shape():
        return None

    with ExitStack() as stack:
        output = model.acquire_output_buffer()
        stack.callback(model.release_buffer, output)

        def allocate(size: int) -> list[qbruntime.Buffer]:
            slot = model.acquire_input_buffer([[1, size, 1] for _ in shapes])
            stack.callback(model.release_buffer, slot)
            return slot

        slots = [allocate(chunk_size) for _ in range(min(2, seq_len // chunk_size))]
        tail = allocate(seq_len % chunk_size) if seq_len % chunk_size else None

        @torch.no_grad()
        def stage(start: int) -> tuple[list[qbruntime.Buffer], list[list[int]]]:
            end = min(start + chunk_size, seq_len)
            arrays = prepare(start, end)
            actual = [[h, end - start, c] for h, _, c in shapes]
            if len(arrays) != len(actual) or any(
                x.dtype != np.float32 or list(x.shape) not in (shape, [1, *shape])
                for x, shape in zip(arrays, actual)
            ):
                raise ValueError("Prefill inputs do not match the MXQ's float32 HWC layout.")
            buffers = tail if end - start < chunk_size else slots[(start // chunk_size) % 2]
            assert buffers is not None
            model.reposition_inputs(arrays, buffers, [[1, end - start, 1] for _ in shapes])
            return buffers, actual

        def infer(chunk: tuple[list[qbruntime.Buffer], list[list[int]]], start: int) -> None:
            buffers, actual = chunk
            try:
                model.infer_buffer(buffers, output, actual, cache_size + start)
            except qbruntime.QbRuntimeError as exc:
                if start == 0 and "Model_DtypeMismatched" in str(exc):
                    raise _UnsupportedBufferModel from exc
                raise

        try:
            _run_chunks(seq_len, chunk_size, stage, infer, advance)
        except _UnsupportedBufferModel:
            return None

        # The MXQ still executes its LM head and writes the output buffer on every chunk.
        logits = np.empty(outputs[0], dtype=np.float32)
        model.reposition_outputs(output, [logits])
        return logits
