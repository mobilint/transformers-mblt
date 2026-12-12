"""DFlash speculative decoding loop, greedy or sampled.

One round:

1. the draft proposes ``block_size - 1`` tokens at once from the target's hidden features of the tokens accepted
   since the previous round and the last committed token (the anchor);
2. the target checks the anchor and the proposals in one call and returns its logits after each;
3. a prefix of the proposals is accepted and one more token comes from the target, so every round commits at least
   one token;
4. when fewer tokens are kept than were checked, the target's recurrent state is replayed to the kept length.

Greedy decoding accepts the proposals that equal the target's argmax and appends the target's argmax, so the output
is exactly the target's greedy output. It takes the argmax of the int8 logits directly: their quantization scale is
uniform and positive, so the scale never changes the order and is never applied.

Sampling draws each proposal from the draft's distribution ``q`` and accepts it with probability ``min(1, p / q)``
under the target's distribution ``p``; the first rejected position is resampled from ``max(p - q, 0)`` and ends the
round, and a fully accepted block appends a sample from ``p`` after it (speculative sampling, Leviathan et al. 2023).
The output then follows the target's sampling distribution. A DFlash block computes every ``q`` in one call, before
any proposal is drawn, which this rule allows. With top-k, each row's top-k threshold is found on the int8 values
(the scale keeps their order) and only the tokens at or above it, ties included as in ``TopKLogitsWarper``, are
dequantized and passed through the remaining processors; a row whose top-p cutoff falls inside tied logits is
recomputed over the whole vocabulary, so every distribution equals the full-vocabulary one token for token.

The loop only needs the small ``target`` / ``draft`` interfaces below, so it runs against host fakes in tests.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Optional, Protocol, Sequence

import numpy as np
import torch
from transformers.generation import LogitsProcessorList, TopKLogitsWarper


@dataclass(frozen=True)
class QuantizedLogits:
    """Logits rows as the NPU returns them.

    ``values`` is int8 with one symmetric ``scale`` for the whole tensor (``float = int8 * scale``), or float32 with
    ``scale`` ``None``.
    """

    values: np.ndarray
    scale: Optional[float] = None

    def __len__(self) -> int:
        return len(self.values)

    def __getitem__(self, rows: slice) -> "QuantizedLogits":
        return QuantizedLogits(self.values[rows], self.scale)

    def argmax(self) -> np.ndarray:
        """Greedy tokens per row, without applying the (order-preserving) scale."""
        return self.values.argmax(axis=-1)

    def dequantize(self) -> torch.Tensor:
        logits = torch.from_numpy(np.asarray(self.values, dtype=np.float32))
        return logits * self.scale if self.scale is not None else logits


class DFlashTarget(Protocol):
    max_sequence: int

    def reset(self) -> None: ...

    def forward(
        self, tokens: Sequence[int], cache: int, features_out: Optional[np.ndarray] = None
    ) -> tuple[QuantizedLogits, np.ndarray]: ...

    def replay(self, kept: int, cache: int) -> None: ...


class DFlashDraft(Protocol):
    max_context: int

    def context_rows(self, count: int) -> np.ndarray: ...

    def propose(self, features: np.ndarray, anchor: int, start: int) -> QuantizedLogits: ...


@dataclass(frozen=True)
class TokenDistribution:
    """One row of next-token probabilities: over ``indices`` (sorted token ids), or over the whole vocabulary when
    ``indices`` is ``None``. ``probs`` may be unnormalized."""

    probs: torch.Tensor
    indices: Optional[torch.Tensor] = None

    def prob(self, token: int) -> float:
        if self.indices is None:
            return float(self.probs[token])
        position = int(torch.searchsorted(self.indices, token))
        found = position < len(self.indices) and int(self.indices[position]) == token
        return float(self.probs[position]) if found else 0.0

    def sample(self, generator: Optional[torch.Generator]) -> int:
        position = int(torch.multinomial(self.probs, 1, generator=generator))
        return position if self.indices is None else int(self.indices[position])

    def _on(self, indices: Optional[torch.Tensor], vocab: int) -> torch.Tensor:
        """These probabilities at ``indices`` (all ``vocab`` tokens when ``None``)."""
        if self.indices is None:
            return self.probs if indices is None else self.probs[indices]
        if indices is None:
            return torch.zeros(vocab, dtype=self.probs.dtype).index_copy_(0, self.indices, self.probs)
        positions = torch.searchsorted(self.indices, indices).clamp_max_(len(self.indices) - 1)
        return torch.where(self.indices[positions] == indices, self.probs[positions], 0.0)

    def residual(self, other: "TokenDistribution") -> "TokenDistribution":
        """``max(self - other, 0)``; ``self`` itself when that is zero everywhere (equal up to rounding)."""
        dense = [d for d in (self, other) if d.indices is None]
        vocab = len(dense[0].probs) if dense else 0
        indices = None if dense else torch.unique(torch.cat([self.indices, other.indices]))
        residual = (self._on(indices, vocab) - other._on(indices, vocab)).clamp_min_(0)
        return TokenDistribution(residual, indices) if float(residual.sum()) > 0 else self


class DFlashSampler:
    """Token sampling for :func:`dflash_generate` with a Hugging Face logits processor list (temperature, top-k,
    top-p), drawn from ``generator`` or torch's default generator."""

    def __init__(self, logits_processor: LogitsProcessorList, generator: Optional[torch.Generator] = None) -> None:
        self.logits_processor, self.generator = logits_processor, generator
        self.top_k = next((int(p.top_k) for p in logits_processor if isinstance(p, TopKLogitsWarper)), 0)
        self.slice_processors = [p for p in logits_processor if not isinstance(p, TopKLogitsWarper)]

    def probs(self, logits: QuantizedLogits) -> list[TokenDistribution]:
        """Next-token probabilities after the logits processors, one per logits row."""
        if self.top_k and self.top_k < logits.values.shape[-1]:
            return self._top_k_probs(logits)
        return self._full_probs(logits)

    def _full_probs(self, logits: QuantizedLogits) -> list[TokenDistribution]:
        scores = logits.dequantize()
        for processor in self.logits_processor:
            scores = processor(None, scores)
        return [TokenDistribution(row) for row in torch.softmax(scores, dim=-1)]

    def _top_k_probs(self, logits: QuantizedLogits) -> list[TokenDistribution]:
        values = torch.from_numpy(np.ascontiguousarray(logits.values))
        thresholds = torch.topk(values, self.top_k, dim=-1).values[:, -1:]
        rows = []
        for i, (row, threshold) in enumerate(zip(values, thresholds)):
            indices = torch.nonzero(row >= threshold).view(-1)
            scores = QuantizedLogits(row[indices].numpy()[None], logits.scale).dequantize()
            for processor in self.slice_processors:
                scores = processor(None, scores)
            removed = torch.isinf(scores[0])
            if removed.any() and not removed.all():
                kept_values, removed_values = row[indices][~removed], row[indices][removed]
                if kept_values.min() == removed_values.max():
                    # Top-p cut through tied logits. TopPLogitsWarper orders ties with an unstable sort, so which of
                    # them survive depends on the input it sorts; recompute this row over the whole vocabulary to
                    # keep exactly the full-vocabulary choice.
                    rows.extend(self._full_probs(logits[i : i + 1]))
                    continue
            rows.append(TokenDistribution(torch.softmax(scores[0], dim=-1), indices))
        return rows

    def sample(self, distributions: Sequence[TokenDistribution]) -> list[int]:
        """One token per distribution."""
        return [d.sample(self.generator) for d in distributions]

    def uniform(self) -> float:
        return float(torch.rand((), generator=self.generator))

    def accept(
        self, proposals: Sequence[int], q: Sequence[TokenDistribution], p: Sequence[TokenDistribution]
    ) -> tuple[int, int]:
        """(accepted proposals, the token after them) by speculative sampling; ``p`` has one more row than
        ``proposals``."""
        for i, token in enumerate(proposals):
            # Accept with probability min(1, p / q); q[i] gives token a positive probability since token came from it.
            if self.uniform() * q[i].prob(token) < p[i].prob(token):
                continue
            return i, p[i].residual(q[i]).sample(self.generator)
        return len(proposals), p[len(proposals)].sample(self.generator)


@dataclass
class DFlashGeneration:
    """Result of one :func:`dflash_generate` call."""

    tokens: list[int]  # generated token ids; tokens[0] comes from the prefill
    prefill_s: float  # prompt processing until the first token
    generation_s: float  # the rounds after the first token
    rounds: list[dict[str, float]] = field(default_factory=list)  # accepted, kept, draft_s, verify_s, replay_s

    @property
    def decode_tokens_per_second(self) -> Optional[float]:
        """Tokens after the first per second of generation (the first one counts in the prefill)."""
        return (len(self.tokens) - 1) / self.generation_s if self.rounds and self.generation_s > 0 else None

    @property
    def accept_length(self) -> Optional[float]:
        """Tokens committed per round (accepted proposals + the target's own token)."""
        return sum(r["kept"] for r in self.rounds) / len(self.rounds) if self.rounds else None

    def stats(self) -> dict[str, float | int | None]:
        return {
            "generated_tokens": len(self.tokens),
            "rounds": len(self.rounds),
            "accept_length": self.accept_length,
            "prefill_s": self.prefill_s,
            "generation_s": self.generation_s,
            "decode_tokens_per_s": self.decode_tokens_per_second,
        }


def accepted_prefix(proposals: Sequence[int], predictions: Sequence[int]) -> int:
    """How many proposals in a row equal the target's prediction after the token before them."""
    mismatch = np.flatnonzero(np.asarray(proposals) != np.asarray(predictions)[: len(proposals)])
    return int(mismatch[0]) if len(mismatch) else len(proposals)


def dflash_prefill(
    target: DFlashTarget, draft: DFlashDraft, prompt: Sequence[int]
) -> tuple[QuantizedLogits, np.ndarray]:
    """(target logits after the last prompt token, target features of the prompt); the prompt runs in chunks of
    ``max_sequence``."""
    target.reset()
    if len(prompt) <= min(target.max_sequence, draft.max_context):
        # The target writes the features straight into the draft's input buffer.
        logits, features = target.forward(prompt, 0, features_out=draft.context_rows(len(prompt)))
        return logits[-1:], features
    chunks = []
    for offset in range(0, len(prompt), target.max_sequence):
        logits, features = target.forward(prompt[offset : offset + target.max_sequence], offset)
        chunks.append(features)
    return logits[-1:], np.concatenate(chunks, axis=0)


def dflash_generate(
    target: DFlashTarget,
    draft: DFlashDraft,
    prompt: Sequence[int],
    max_new_tokens: int,
    *,
    eos_token_ids: Sequence[int],
    block_size: int,
    max_cache: int,
    sampler: Optional[DFlashSampler] = None,
    on_tokens: Optional[Callable[[list[int]], None]] = None,
) -> DFlashGeneration:
    """Generate with DFlash speculative decoding.

    Args:
        target: The target model runtime.
        draft: The block draft runtime.
        prompt: Prompt token ids.
        max_new_tokens: Upper bound on generated tokens.
        eos_token_ids: Generation stops after any of these.
        block_size: Anchor + proposals per draft call.
        max_cache: Compiled cache length shared by both models.
        sampler: Sample with speculative sampling; ``None`` decodes greedily.
        on_tokens: Called with every batch of newly committed tokens (for streaming).
    """
    if not prompt or max_new_tokens < 1:
        raise ValueError("a nonempty prompt and max_new_tokens >= 1 are required")
    if len(prompt) + max_new_tokens + block_size > max_cache:
        raise ValueError(
            f"prompt ({len(prompt)} tokens) + max_new_tokens ({max_new_tokens}) + {block_size} exceeds the compiled "
            f"cache of {max_cache} tokens"
        )
    eos = set(int(t) for t in eos_token_ids)
    begin = time.perf_counter()
    first_logits, features = dflash_prefill(target, draft, prompt)
    anchor = int(first_logits.argmax()[0]) if sampler is None else sampler.sample(sampler.probs(first_logits))[0]
    prefill_s = time.perf_counter() - begin
    if on_tokens is not None:
        on_tokens([anchor])
    output, rounds, cache = [anchor], [], len(prompt)
    begin = time.perf_counter()
    while len(output) < max_new_tokens and output[-1] not in eos:
        tick = time.perf_counter()
        draft_logits = draft.propose(features, anchor, cache)[: target.max_sequence - 1]
        if sampler is None:
            proposals = [int(t) for t in draft_logits.argmax()]
        else:
            q = sampler.probs(draft_logits)
            proposals = sampler.sample(q)
        draft_s = time.perf_counter() - tick
        proposed = [anchor] + proposals
        tick = time.perf_counter()
        target_logits, call_features = target.forward(proposed, cache)
        if sampler is None:
            predictions = target_logits.argmax()
            accepted = accepted_prefix(proposals, predictions)
            next_token = int(predictions[accepted])
        else:
            accepted, next_token = sampler.accept(proposals, q, sampler.probs(target_logits))
        verify_s = time.perf_counter() - tick
        appended = (proposals[:accepted] + [next_token])[: max_new_tokens - len(output)]
        for i, token in enumerate(appended):
            if token in eos:
                appended = appended[: i + 1]
                break
        kept = len(appended)
        tick = time.perf_counter()
        if kept < len(proposed):
            target.replay(kept, cache)
        replay_s = time.perf_counter() - tick
        rounds.append(
            {"accepted": accepted, "kept": kept, "draft_s": draft_s, "verify_s": verify_s, "replay_s": replay_s}
        )
        features = call_features[:kept].copy()
        cache += kept
        output.extend(appended)
        anchor = output[-1]
        if on_tokens is not None:
            on_tokens(appended)
    return DFlashGeneration(output, prefill_s, time.perf_counter() - begin, rounds)
