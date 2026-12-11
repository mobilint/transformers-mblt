"""Greedy DFlash speculative decoding loop.

One round:

1. the draft proposes ``block_size - 1`` tokens at once from the target's hidden features of the tokens accepted
   since the previous round and the last committed token (the anchor);
2. the target checks the anchor and the proposals in one call and returns its own greedy prediction after each;
3. the proposals that equal the target's predictions are kept, plus the target's own next token, so every round
   commits at least one token and the output is exactly the target's greedy output;
4. when fewer tokens are kept than were checked, the target's recurrent state is replayed to the kept length.

The loop only needs the small ``target`` / ``draft`` interfaces below, so it runs against host fakes in tests.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Optional, Protocol, Sequence

import numpy as np


class DFlashTarget(Protocol):
    max_sequence: int

    def reset(self) -> None: ...

    def forward(
        self, tokens: Sequence[int], cache: int, features_out: Optional[np.ndarray] = None
    ) -> tuple[np.ndarray, np.ndarray]: ...

    def replay(self, kept: int, cache: int) -> None: ...


class DFlashDraft(Protocol):
    max_context: int

    def context_rows(self, count: int) -> np.ndarray: ...

    def propose(self, features: np.ndarray, anchor: int, start: int) -> np.ndarray: ...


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


def dflash_prefill(target: DFlashTarget, draft: DFlashDraft, prompt: Sequence[int]) -> tuple[int, np.ndarray]:
    """(first generated token, target features of the prompt); the prompt runs in chunks of ``max_sequence``."""
    target.reset()
    if len(prompt) <= min(target.max_sequence, draft.max_context):
        # The target writes the features straight into the draft's input buffer.
        predictions, features = target.forward(prompt, 0, features_out=draft.context_rows(len(prompt)))
        return int(predictions[-1]), features
    chunks = []
    for offset in range(0, len(prompt), target.max_sequence):
        predictions, features = target.forward(prompt[offset : offset + target.max_sequence], offset)
        chunks.append(features)
    return int(predictions[-1]), np.concatenate(chunks, axis=0)


def dflash_generate(
    target: DFlashTarget,
    draft: DFlashDraft,
    prompt: Sequence[int],
    max_new_tokens: int,
    *,
    eos_token_ids: Sequence[int],
    block_size: int,
    max_cache: int,
    on_tokens: Optional[Callable[[list[int]], None]] = None,
) -> DFlashGeneration:
    """Generate greedily with DFlash speculative decoding.

    Args:
        target: The target model runtime.
        draft: The block draft runtime.
        prompt: Prompt token ids.
        max_new_tokens: Upper bound on generated tokens.
        eos_token_ids: Generation stops after any of these.
        block_size: Anchor + proposals per draft call.
        max_cache: Compiled cache length shared by both models.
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
    anchor, features = dflash_prefill(target, draft, prompt)
    prefill_s = time.perf_counter() - begin
    if on_tokens is not None:
        on_tokens([anchor])
    output, rounds, cache = [anchor], [], len(prompt)
    begin = time.perf_counter()
    while len(output) < max_new_tokens and output[-1] not in eos:
        tick = time.perf_counter()
        proposals = [int(t) for t in draft.propose(features, anchor, cache)]
        proposals = proposals[: target.max_sequence - 1]
        draft_s = time.perf_counter() - tick
        proposed = [anchor] + proposals
        tick = time.perf_counter()
        predictions, call_features = target.forward(proposed, cache)
        verify_s = time.perf_counter() - tick
        accepted = accepted_prefix(proposals, predictions)
        kept = min(accepted + 1, max_new_tokens - len(output))
        appended = proposed[1:kept] + [int(predictions[kept - 1])]
        for i, token in enumerate(appended):
            if token in eos:
                kept, appended = i + 1, appended[: i + 1]
                break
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
