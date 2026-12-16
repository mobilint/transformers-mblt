"""Hardware-free tests for Mobilint Qwen3.5 DFlash: config plumbing, the decoding loop, and loading."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config

from transformers_mblt._npu import MobilintNPUBackend
from transformers_mblt.models.qwen3_5_dflash.configuration_qwen3_5_dflash import MobilintQwen3_5DFlashConfig
from transformers_mblt.utils.dflash.decoding import (
    DFlashSampler,
    QuantizedLogits,
    TokenDistribution,
    accepted_prefix,
    dflash_generate,
)

VOCAB, BLOCK = 50, 4


def _next_token(token: int) -> int:
    """The toy target's greedy rule: the next token depends on the previous one only."""
    return (token * 7 + 3) % VOCAB


def _one_hot_logits(tokens: list[int]) -> QuantizedLogits:
    """int8 logits peaking at each token, with a scale as the NPU returns them."""
    values = np.full((len(tokens), VOCAB), -20, dtype=np.int8)
    values[np.arange(len(tokens)), tokens] = 100
    return QuantizedLogits(values, 0.25)


def _greedy(prompt: list[int], count: int, eos: set[int]) -> list[int]:
    out = [_next_token(prompt[-1])]
    while len(out) < count and out[-1] not in eos:
        out.append(_next_token(out[-1]))
    return out


class FakeTarget:
    max_sequence = 8

    def __init__(self) -> None:
        self.cache_tokens: list[int] = []
        self.replays: list[tuple[int, int]] = []

    def reset(self) -> None:
        self.cache_tokens = []

    def forward(self, tokens, cache, features_out=None):
        assert cache == len(self.cache_tokens), "the target must run right after its committed tokens"
        self.cache_tokens += list(tokens)
        logits = _one_hot_logits([_next_token(t) for t in tokens])
        features = np.asarray(tokens, dtype=np.float32)[:, None].repeat(2, axis=1)
        if features_out is not None:
            features_out[...] = features
            features = features_out
        return logits, features

    def replay(self, kept, cache):
        self.replays.append((kept, cache))
        del self.cache_tokens[cache + kept :]


class FakeDraft:
    """Proposes the right continuation but corrupts the proposals at ``wrong_at`` positions of each block."""

    max_context = 64

    def __init__(self, wrong_at: set[int]) -> None:
        self.wrong_at = wrong_at

    def context_rows(self, count):
        return np.empty((count, 2), np.float32)

    def propose(self, features, anchor, start):
        proposals, token = [], anchor
        for i in range(BLOCK - 1):
            token = _next_token(token)
            proposals.append((token + 1) % VOCAB if i in self.wrong_at else token)
        return _one_hot_logits(proposals)


@pytest.mark.parametrize("wrong_at", [set(), {0}, {1}, {2}])
def test_dflash_generate_returns_the_target_greedy_output(wrong_at: set[int]) -> None:
    prompt = [1, 2, 3]
    target = FakeTarget()
    generation = dflash_generate(
        target, FakeDraft(wrong_at), prompt, 20, eos_token_ids=[], block_size=BLOCK, max_cache=100
    )

    assert generation.tokens == _greedy(prompt, 20, set())
    expected_kept = min(wrong_at) + 1 if wrong_at else BLOCK
    assert all(r["kept"] == expected_kept for r in generation.rounds[:-1])
    # Every round that keeps fewer tokens than it verified replays the target's recurrent state.
    assert len(target.replays) == sum(r["kept"] < BLOCK for r in generation.rounds)
    # The target holds the prompt and every committed token but the last, which anchors the next round.
    assert target.cache_tokens == prompt + generation.tokens[:-1]


def test_dflash_generate_stops_at_eos_inside_a_round() -> None:
    full = _greedy([1], 30, set())
    generation = dflash_generate(
        FakeTarget(), FakeDraft(set()), [1], 30, eos_token_ids=[full[5]], block_size=BLOCK, max_cache=100
    )
    assert generation.tokens == full[: full.index(full[5]) + 1]


def test_dflash_generate_honors_max_new_tokens_and_streams() -> None:
    streamed: list[int] = []
    generation = dflash_generate(
        FakeTarget(),
        FakeDraft(set()),
        [4],
        6,
        eos_token_ids=[],
        block_size=BLOCK,
        max_cache=100,
        on_tokens=streamed.extend,
    )
    assert generation.tokens == _greedy([4], 6, set())
    assert streamed == generation.tokens


def test_dflash_generate_rejects_prompts_beyond_the_compiled_cache() -> None:
    with pytest.raises(ValueError, match="compiled cache"):
        dflash_generate(FakeTarget(), FakeDraft(set()), [1] * 90, 8, eos_token_ids=[], block_size=BLOCK, max_cache=100)


def test_accepted_prefix() -> None:
    assert accepted_prefix([1, 2, 3], [1, 2, 3, 9]) == 3
    assert accepted_prefix([1, 5, 3], [1, 2, 3, 9]) == 1
    assert accepted_prefix([4, 2, 3], [1, 2, 3, 9]) == 0


def _tiny_config(**kwargs) -> MobilintQwen3_5DFlashConfig:
    return MobilintQwen3_5DFlashConfig(
        vocab_size=VOCAB,
        hidden_size=8,
        dflash_block_size=BLOCK,
        dflash_target_layer_ids=[1, 3],
        base_mxq_path="target.mxq",
        draft_mxq_path="draft.mxq",
        draft_config={
            "vocab_size": VOCAB,
            "hidden_size": 8,
            "num_hidden_layers": 1,
            "dflash_config": {"block_size": BLOCK},
        },
        **kwargs,
    )


def test_config_roundtrip_preserves_dflash_draft_and_backend_fields() -> None:
    config = _tiny_config(base_core_mode="global8", draft_core_mode="global8", npu_max_cache=200)
    serialized = config.to_dict()
    restored = MobilintQwen3_5DFlashConfig(**serialized)

    assert "base_npu_backend" not in serialized
    assert restored.model_type == "mobilint-qwen3_5-dflash"
    assert restored.base_mxq_path == "target.mxq"
    assert restored.draft_mxq_path == "draft.mxq"
    assert restored.base_core_mode == "global8"
    assert restored.draft_core_mode == "global8"
    assert restored.dflash_target_layer_ids == [1, 3]
    assert restored.npu_max_cache == 200
    assert isinstance(restored.draft_config, Qwen3Config)
    assert restored.draft_config.dflash_config == {"block_size": BLOCK}


def test_unprefixed_npu_kwargs_apply_to_both_backends() -> None:
    config = _tiny_config(core_mode="single", target_cores=["0:0:1"])
    assert config.base_core_mode == "single"
    assert config.draft_core_mode == "single"
    assert config.base_target_cores == ["0:0:1"]
    assert config.draft_target_cores == ["0:0:1"]
    config.draft_max_batch_size = 0
    assert config.draft_max_batch_size == 1


def test_from_pretrained_fans_unprefixed_npu_kwargs_out_to_both_backends(tmp_path) -> None:
    _tiny_config().save_pretrained(tmp_path)

    config, unused = MobilintQwen3_5DFlashConfig.from_pretrained(tmp_path, dev_no=1, return_unused_kwargs=True)
    assert (config.base_dev_no, config.draft_dev_no) == (1, 1)
    assert unused == {}

    config = MobilintQwen3_5DFlashConfig.from_pretrained(tmp_path, dev_no=1, base_dev_no=2)
    assert (config.base_dev_no, config.draft_dev_no) == (2, 1)  # the prefixed override wins for its backend


@pytest.fixture
def no_npu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(MobilintNPUBackend, "create", lambda self: None)
    monkeypatch.setattr(MobilintNPUBackend, "launch", lambda self: None)
    from transformers_mblt.utils.dflash import dflash_utils

    monkeypatch.setattr(dflash_utils.MobilintDFlashTargetModel, "_bind_mxq", lambda self: None)
    monkeypatch.setattr(dflash_utils.MobilintDFlashDraftModel, "_bind_mxq", lambda self: None)


def test_save_and_load_keep_the_embedding_tables_exact(tmp_path, no_npu) -> None:
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM

    import transformers_mblt

    transformers_mblt.register()
    _tiny_config(torch_dtype="float32").save_pretrained(tmp_path)
    target = torch.randn(VOCAB, 8, dtype=torch.float32) * 1e-3 + 1.0
    draft = torch.randn(VOCAB, 8).to(torch.bfloat16)
    save_file(
        {"dflash_target_model.embed_tokens.weight": target, "dflash_draft_model.embed_tokens.weight": draft},
        str(tmp_path / "model.safetensors"),
        metadata={"format": "pt"},
    )

    model = AutoModelForCausalLM.from_pretrained(tmp_path)

    assert type(model).__name__ == "MobilintQwen3_5DFlashForCausalLM"
    assert model.dflash_target_model.embed_tokens.weight.dtype == torch.float32
    assert torch.equal(model.dflash_target_model.embed_tokens.weight, target)
    assert torch.equal(model.dflash_draft_model.embed_tokens.weight.to(torch.float32), draft.to(torch.float32))

    with pytest.raises(ValueError, match="positive temperature"):
        model.generate(torch.tensor([[1, 2]]), do_sample=True, temperature=0.0)
    with pytest.raises(NotImplementedError, match="batch size 1"):
        model.generate(torch.tensor([[1, 2], [3, 4]]))
    with pytest.raises(NotImplementedError, match="assistant_model"):
        model.generate(torch.tensor([[1, 2]]), assistant_model=object())
    # Settings the greedy loop does not apply are rejected, not silently ignored.
    for kwargs in ({"min_new_tokens": 5}, {"suppress_tokens": [3]}, {"repetition_penalty": 1.2}, {"unknown": 1}):
        with pytest.raises(NotImplementedError, match=next(iter(kwargs))):
            model.generate(torch.tensor([[1, 2]]), **kwargs)
    model.generation_config.no_repeat_ngram_size = 3
    with pytest.raises(NotImplementedError, match="no_repeat_ngram_size"):
        model.generate(torch.tensor([[1, 2]]))
    model.generation_config.no_repeat_ngram_size = 0


def test_generate_accepts_greedy_settings_and_inert_sampling_knobs(tmp_path, no_npu, monkeypatch) -> None:
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM

    import transformers_mblt
    from transformers_mblt.utils.dflash import dflash_utils
    from transformers_mblt.utils.dflash.decoding import DFlashGeneration

    transformers_mblt.register()
    _tiny_config(torch_dtype="float32").save_pretrained(tmp_path)
    save_file(
        {
            "dflash_target_model.embed_tokens.weight": torch.zeros(VOCAB, 8),
            "dflash_draft_model.embed_tokens.weight": torch.zeros(VOCAB, 8, dtype=torch.bfloat16),
        },
        str(tmp_path / "model.safetensors"),
        metadata={"format": "pt"},
    )
    # A shipped generation_config.json is loaded with the from_pretrained kwargs, internals included.
    (tmp_path / "generation_config.json").write_text('{"do_sample": false, "max_new_tokens": 512, "eos_token_id": [4]}')
    model = AutoModelForCausalLM.from_pretrained(tmp_path)
    calls = []

    def fake_generate(target, draft, prompt, max_new_tokens, **kwargs):
        calls.append((prompt, max_new_tokens, list(kwargs["eos_token_ids"])))
        return DFlashGeneration([9, 8], 0.1, 0.2, [{"kept": 1}])

    monkeypatch.setattr(dflash_utils, "dflash_generate", fake_generate)
    output = model.generate(
        torch.tensor([[1, 2]]),
        max_new_tokens=7,
        eos_token_id=4,
        do_sample=False,
        temperature=0.7,
        top_p=0.9,
        pad_token_id=0,
        attention_mask=torch.ones(1, 2, dtype=torch.long),
    )
    assert output.tolist() == [[1, 2, 9, 8]]
    assert calls == [([1, 2], 7, [4])]
    assert model.last_dflash_stats["rounds"] == 1

    # EOS comes from generation_config.json, an explicit eos_token_id=None turns EOS stopping off, and the model
    # config is the source only when the generation config has no EOS at all.
    model.config.eos_token_id = [6]  # releases carry EOS ids in config.json too
    model.generate(torch.tensor([[1, 2]]), max_new_tokens=3)
    model.generate(torch.tensor([[1, 2]]), max_new_tokens=3, eos_token_id=None)
    model.generation_config.eos_token_id = None
    model.generate(torch.tensor([[1, 2]]), max_new_tokens=3)
    assert [eos for _, _, eos in calls[1:]] == [[4], [], [6]]


class FakeMxq:
    """Records calls and returns deterministic outputs: logits peak at (row token + 1), hidden rows echo the input."""

    def __init__(self, vocab: int, hidden: int, layers: int) -> None:
        self.vocab, self.hidden, self.layers = vocab, hidden, layers
        self.npu_calls: list[tuple[list[np.ndarray], int]] = []
        self.infer_calls: list[tuple[list[np.ndarray], int]] = []

    def acquire_input_npu_data(self, shape, index, _):
        return np.zeros(shape, np.float32)

    def acquire_output_npu_data(self, shape, index, _, *dtype):
        return np.zeros(shape, np.int8 if dtype else np.float32)

    def infer_npu_data(self, sources, sinks, cache_size):
        self.npu_calls.append(([s.copy() for s in sources], cache_size))
        rows = sources[0][0, :, 0].astype(int)  # the fake embedding table stores the token id in column 0
        logits = sinks[0].reshape(-1, self.vocab)
        logits[...] = 0
        for i, token in enumerate(rows[len(rows) - len(logits) :]):
            logits[i, (token + 1) % self.vocab] = 1
        for sink in sinks[1:]:
            sink[...] = sources[0].reshape(sink.shape)

    def infer(self, inputs, cache_size):
        self.infer_calls.append(([np.asarray(x).copy() for x in inputs], cache_size))
        return [np.zeros((1, BLOCK, self.vocab), np.float32)]


def _embedding_with_ids(vocab: int, hidden: int) -> torch.nn.Embedding:
    embedding = torch.nn.Embedding(vocab, hidden)
    with torch.no_grad():
        embedding.weight.zero_()
        embedding.weight[:, 0] = torch.arange(vocab, dtype=torch.float32)
    return embedding


def test_target_forward_pads_short_calls_and_replays_to_the_real_length(no_npu) -> None:
    from transformers_mblt.utils.dflash.dflash_utils import MobilintDFlashTargetModel, NpuDataCalls

    config = _tiny_config(npu_verify_tokens=BLOCK, npu_logit_rows=BLOCK, npu_padding_token_id=VOCAB - 1)
    target = MobilintDFlashTargetModel(config, _internal_call=True)
    fake = FakeMxq(VOCAB, 8, 2)
    target.max_sequence, target.replay_channels = 8, 3
    target.calls = NpuDataCalls(
        fake,
        lambda inputs: [([1, BLOCK, VOCAB], 0, "int8")] + [([1, inputs[0].shape[1], 8], i, None) for i in (1, 2)],
        capacity=2,
    )
    target.npu_backend.mxq_models = [fake]
    target.embed_tokens = _embedding_with_ids(VOCAB, 8)

    target.logits_scale = 0.5
    logits, features = target.forward([3, 4], cache=10)

    sent, cache = fake.npu_calls[0]
    assert cache == 10
    assert sent[0][0, :, 0].tolist() == [3, 4, VOCAB - 1, VOCAB - 1]  # padded to npu_verify_tokens
    assert logits.scale == 0.5 and logits.values.dtype == np.int8
    assert logits.argmax().tolist() == [4, 5]  # only the real tokens' rows, read without the scale
    assert features.shape == (2, 2 * 8)
    assert features[:, 0].tolist() == [3, 4] and features[:, 8].tolist() == [3, 4]
    (replay_input,), replay_cache = fake.infer_calls[0]
    assert replay_input.shape == (1, 2, 3) and replay_cache == 10


def test_draft_round_inputs_place_the_block_after_the_context(no_npu) -> None:
    from transformers_mblt.utils.dflash.dflash_utils import MobilintDFlashDraftModel

    config = _tiny_config(dflash_mask_token_id=VOCAB - 2)
    draft = MobilintDFlashDraftModel(config, _internal_call=True)
    fake = FakeMxq(VOCAB, 8, 2)
    draft.npu_backend.mxq_models = [fake]
    draft.channels, draft.max_context = [64, 8, 16], 32
    draft.round_inputs, draft.prompt_inputs, draft.mask_rows = {}, None, None
    draft.logits_scale = 0.5
    draft.embed_tokens = _embedding_with_ids(VOCAB, 8)

    features = np.ones((2, 16), np.float32)
    logits = draft.propose(features, anchor=7, start=12)
    assert len(logits) == BLOCK - 1 and logits.scale == 0.5

    (placement, embeds, feats), cache = fake.npu_calls[0]
    assert cache == 10  # the context rows start right after what the draft cache already holds
    assert placement.shape == (1, 2 + BLOCK, 64)
    assert [tuple(x) for x in np.argwhere(placement[0])] == [(2 + i, i) for i in range(BLOCK)]
    assert embeds[0, :, 0].tolist() == [7] + [VOCAB - 2] * (BLOCK - 1)
    assert feats[0, :2].tolist() == features.tolist() and not feats[0, 2:].any()


def test_quantized_logits_argmax_matches_the_dequantized_argmax() -> None:
    rng = np.random.default_rng(0)
    values = rng.integers(-128, 128, size=(6, VOCAB), dtype=np.int8)
    logits = QuantizedLogits(values, 0.2996664047241211)
    assert logits.argmax().tolist() == logits.dequantize().argmax(-1).tolist()
    expected = torch.from_numpy(values.astype(np.float32))
    assert torch.equal(logits.dequantize(), expected * 0.2996664047241211)
    assert torch.equal(QuantizedLogits(values.astype(np.float32)).dequantize(), expected)


def test_logits_scale_falls_back_to_float_unless_uniform_and_symmetric() -> None:
    from types import SimpleNamespace

    from transformers_mblt.utils.dflash.dflash_utils import _logits_scale

    def model(**scale):
        return SimpleNamespace(get_output_scale=lambda: [SimpleNamespace(**scale)])

    assert _logits_scale(model(is_uniform=True, is_asymmetric=False, scale=0.3)) == pytest.approx(0.3)
    assert _logits_scale(model(is_uniform=False, is_asymmetric=False, scale=0.0)) is None
    assert _logits_scale(model(is_uniform=True, is_asymmetric=True, scale=0.3)) is None


SMALL = 4
# The toy target's sampling distribution: a Markov chain over SMALL tokens.
TRANSITIONS = torch.tensor([[0.5, 0.2, 0.2, 0.1], [0.1, 0.6, 0.2, 0.1], [0.25, 0.25, 0.25, 0.25], [0.7, 0.1, 0.1, 0.1]])
# The draft's guess: wrong on purpose, so rejections and resampling happen.
DRAFT_GUESS = torch.tensor([0.1, 0.1, 0.4, 0.4])


def _log_probs_as_logits(probs: torch.Tensor) -> QuantizedLogits:
    return QuantizedLogits(torch.log(probs).numpy().astype(np.float32))


class MarkovTarget(FakeTarget):
    def forward(self, tokens, cache, features_out=None):
        _, features = super().forward(tokens, cache, features_out)
        return _log_probs_as_logits(TRANSITIONS[list(tokens)]), features


class GuessDraft(FakeDraft):
    def __init__(self, guess: torch.Tensor = DRAFT_GUESS) -> None:
        super().__init__(set())
        self.guess = guess

    def propose(self, features, anchor, start):
        return _log_probs_as_logits(self.guess.repeat(BLOCK - 1, 1))


def test_speculative_sampling_follows_the_target_distribution() -> None:
    """The first three sampled tokens follow the target chain, whatever the draft proposes."""
    sampler = DFlashSampler([], torch.Generator().manual_seed(0))  # temperature 1, no filtering
    trials = 6000
    counts = torch.zeros(SMALL, SMALL, SMALL)
    accepted = rejected = 0
    for _ in range(trials):
        generation = dflash_generate(
            MarkovTarget(), GuessDraft(), [0], 3, eos_token_ids=[], block_size=BLOCK, max_cache=100, sampler=sampler
        )
        a, b, c = generation.tokens
        counts[a, b, c] += 1
        accepted += generation.rounds[0]["accepted"] > 0
        rejected += generation.rounds[0]["accepted"] < 2
    expected = TRANSITIONS[0][:, None, None] * TRANSITIONS[:, :, None] * TRANSITIONS[None, :, :]
    total_variation = 0.5 * float((counts / trials - expected).abs().sum())
    assert total_variation < 0.04
    assert accepted and rejected  # both the acceptance and the resampling paths ran


def test_sampling_accepts_every_proposal_when_the_draft_matches_the_target() -> None:
    class StationaryTarget(FakeTarget):
        def forward(self, tokens, cache, features_out=None):
            _, features = super().forward(tokens, cache, features_out)
            return _log_probs_as_logits(TRANSITIONS[2].repeat(len(tokens), 1)), features

    sampler = DFlashSampler([], torch.Generator().manual_seed(1))
    generation = dflash_generate(
        StationaryTarget(),
        GuessDraft(TRANSITIONS[2]),
        [0],
        9,
        eos_token_ids=[],
        block_size=BLOCK,
        max_cache=100,
        sampler=sampler,
    )
    assert [r["accepted"] for r in generation.rounds] == [BLOCK - 1, BLOCK - 1]


def test_generate_samples_through_the_processors_and_is_seeded(tmp_path, no_npu, monkeypatch) -> None:
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM, TopKLogitsWarper

    import transformers_mblt
    from transformers_mblt.utils.dflash import dflash_utils

    transformers_mblt.register()
    _tiny_config(torch_dtype="float32").save_pretrained(tmp_path)
    save_file(
        {
            "dflash_target_model.embed_tokens.weight": torch.zeros(VOCAB, 8),
            "dflash_draft_model.embed_tokens.weight": torch.zeros(VOCAB, 8, dtype=torch.bfloat16),
        },
        str(tmp_path / "model.safetensors"),
        metadata={"format": "pt"},
    )
    model = AutoModelForCausalLM.from_pretrained(tmp_path)
    samplers = []

    def fake_generate(target, draft, prompt, max_new_tokens, **kwargs):
        samplers.append(kwargs["sampler"])
        return dflash_generate(MarkovTarget(), GuessDraft(), [p % SMALL for p in prompt], max_new_tokens, **kwargs)

    monkeypatch.setattr(dflash_utils, "dflash_generate", fake_generate)
    torch.manual_seed(5)
    first = model.generate(torch.tensor([[1]]), do_sample=True, temperature=0.7, top_k=3, max_new_tokens=12)
    torch.manual_seed(5)
    second = model.generate(torch.tensor([[1]]), do_sample=True, temperature=0.7, top_k=3, max_new_tokens=12)
    assert torch.equal(first, second)
    assert first.shape[1] == 13
    assert any(isinstance(p, TopKLogitsWarper) and p.top_k == 3 for p in samplers[0].logits_processor)
    model.generate(torch.tensor([[1]]), max_new_tokens=4)
    assert samplers[-1] is None  # greedy runs without a sampler


def _dense(distribution: TokenDistribution, vocab: int) -> torch.Tensor:
    probs = distribution._on(None, vocab)
    return probs / probs.sum()


@pytest.mark.parametrize("temperature,top_k,top_p", [(0.7, 5, 1.0), (1.0, 3, 0.8), (0.6, 20, 0.95), (1.3, 1, 1.0)])
def test_top_k_slice_matches_the_full_vocabulary_processors(temperature, top_k, top_p) -> None:
    from transformers_mblt.utils.eagle3.decoding import prepare_logits_processor

    rng = np.random.default_rng(3)
    values = rng.integers(-40, 40, size=(6, VOCAB), dtype=np.int8)
    values[0, :8] = 39  # ties straddling the k-th value: TopKLogitsWarper keeps them all
    values[1, 10:14] = 39
    values[2, 20:23] = 39  # ties straddling the top-p cutoff: full-vocabulary order decides which survive
    values[2, 23:30] = 38
    logits = QuantizedLogits(values, 0.3)
    processors = prepare_logits_processor(temperature, 0.0, top_p if top_p < 1.0 else 0.0, top_k)
    sliced = DFlashSampler(processors).probs(logits)
    scores = logits.dequantize()
    for processor in processors:
        scores = processor(None, scores)
    full = torch.softmax(scores, dim=-1)
    for row, distribution in zip(full, sliced):
        torch.testing.assert_close(_dense(distribution, VOCAB), row, atol=1e-6, rtol=1e-5)


def test_token_distribution_lookup_and_residual() -> None:
    sparse = TokenDistribution(torch.tensor([0.5, 0.3, 0.2]), torch.tensor([2, 5, 9]))
    other = TokenDistribution(torch.tensor([0.6, 0.4]), torch.tensor([2, 7]))
    assert sparse.prob(5) == pytest.approx(0.3) and sparse.prob(4) == 0.0 and sparse.prob(10) == 0.0
    residual = sparse.residual(other)
    assert _dense(residual, 10).tolist() == pytest.approx([0, 0, 0, 0, 0, 0.6, 0, 0, 0, 0.4])
    dense = TokenDistribution(torch.tensor([0.1, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.4, 0.0, 0.0]))
    assert _dense(dense.residual(sparse), 10).tolist() == pytest.approx([0.1 / 0.5, 0, 0, 0, 0, 0, 0, 0.4 / 0.5, 0, 0])
    assert sparse.residual(sparse) is sparse  # equal distributions resample from p itself


def test_speculative_sampling_with_top_k_follows_the_truncated_target() -> None:
    """With top-k the sliced path drives acceptance and resampling; the output follows the top-k-truncated chain."""
    from transformers_mblt.utils.eagle3.decoding import prepare_logits_processor

    sampler = DFlashSampler(prepare_logits_processor(1.0, 0.0, 0.0, 2), torch.Generator().manual_seed(2))
    truncated = TRANSITIONS.clone()
    truncated[truncated < truncated.topk(2, dim=-1).values[:, -1:]] = 0
    truncated /= truncated.sum(-1, keepdim=True)
    trials = 6000
    counts = torch.zeros(SMALL, SMALL, SMALL)
    for _ in range(trials):
        generation = dflash_generate(
            MarkovTarget(), GuessDraft(), [0], 3, eos_token_ids=[], block_size=BLOCK, max_cache=100, sampler=sampler
        )
        a, b, c = generation.tokens
        counts[a, b, c] += 1
    expected = truncated[0][:, None, None] * truncated[:, :, None] * truncated[None, :, :]
    assert 0.5 * float((counts / trials - expected).abs().sum()) < 0.04
