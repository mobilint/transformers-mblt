"""Single-sequence prefill: prepare one chunk ahead without concurrent KV writes."""

import time
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack
from typing import Callable, Optional

import numpy as np
import qbruntime
import torch


def pipeline_prefill(
    model: qbruntime.Model,
    seq_len: int,
    chunk_size: int,
    cache_size: int,
    prepare: Callable[[int, int], list[np.ndarray]],
    advance: Callable[[int, int, float], None],
    get_worker: Callable[[], ThreadPoolExecutor],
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

        current = stage(0)
        worker = get_worker()
        pending = None
        try:
            for start in range(0, seq_len, chunk_size):
                end = min(start + chunk_size, seq_len)
                pending = worker.submit(stage, end) if end < seq_len else None
                buffers, actual = current
                before = time.perf_counter()
                try:
                    model.infer_buffer(buffers, output, actual, cache_size + start)
                except qbruntime.QbRuntimeError as exc:
                    # CPU-offloaded MXQs reject infer_buffer before execution. Never replay a completed chunk.
                    if start == 0 and "Model_DtypeMismatched" in str(exc):
                        return None
                    raise
                advance(start, end, time.perf_counter() - before)
                if pending is not None:
                    current = pending.result()
        finally:
            # The worker outlives these slots. Drain lookahead on failure/fallback without masking the caller's error.
            if pending is not None:
                wait([pending])

        # The MXQ still executes its LM head and writes the output buffer on every chunk.
        logits = np.empty(outputs[0], dtype=np.float32)
        model.reposition_outputs(output, [logits])
        return logits
