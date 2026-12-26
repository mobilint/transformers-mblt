# Changelog

## Unreleased

### Added

- Report total NPU, encoder, decoder, and host shares of Whisper wall time in ASR benchmark output.
- Let `asr measure` set Whisper `--language` and `--task`, and record them with the beam count in JSON.

- Add `transformers-mblt asr measure` for local WAV latency, RTF and RTFx with optional JSON output and
  opt-in Whisper encoder/decoder NPU timing. The dataset ASR benchmark shares the measurement implementation.

- Add `python -m scripts.quantize_embeddings SOURCE DESTINATION` for compatible single-sequence causal LMs.
  The local release stores a frozen INT8 token table, validates its scales against the MXQ at load time and
  returns floating-point logits without scaling the embedding rows again. Signed INT8 rows use serial chunked
  inference even when the floating-point prefill pipeline is enabled.
- Overlap input preparation and reposition for the next prefill chunk with the current inference on compatible
  single-sequence text and vision-language MXQs. Each decoder reuses one lazy worker until `dispose()`.
  Set `MBLT_PIPELINE_PREFILL=0` to use serial inference.

- Gemma 4 language model (`mobilint-gemma4_text`): `MobilintGemma4ForCausalLM` runs text generation on the language
  MXQ (qbcompiler `--part language`) of models such as `google/gemma-4-E2B-it`. The token embeddings and the
  layer-major per-layer embeddings are looked up on the host from tables the release stores already scaled, and the
  final logit soft-capping is applied on the host. Image and audio inputs are not supported yet.
- `llm_forward(..., pack_extra_inputs=...)` passes a multi-input decoder's other MXQ inputs on both the single-row and
  the batched path, with the hook signature `_llm_forward_batch` already takes.
- `use_mxq_model(index)` on every Mobilint model: inside the block, `get_mxq_model()` returns
  `npu_backend.mxq_models[index]` on the calling thread only. A caller holding one model per card (a `dev_no` list)
  can run concurrent single-input calls, such as Qwen3-VL image encoding, on different cards.
- `mxq_forward()` (BERT, BLIP, SigLIP, Whisper encoder, Qwen2-VL static vision) and the Qwen2-VL dynamic vision
  encoder now run on `get_mxq_model()`, so `use_mxq_model()` moves them to another card as well. Without it they
  still run on the first model.
- Static Qwen3-VL releases whose `config.json` records `static_image_token_offset` and
  `static_image_token_length` (as `mobilint/Qwen3-VL-2B-Instruct-static-256x256-Batch16-aries-rb` does) reject
  prompts whose image placeholders are not at those KV slots, such as a system prompt or text before the image, instead
  of running them with wrong positions. Releases without the fields log a warning once.
- Qwen3.5 (Transformers 5.2+, qbruntime 1.6.0+): `MobilintQwen3_5ForCausalLM` for text-only releases and
  `MobilintQwen3_5ForConditionalGeneration` for static vision-language releases. Dynamic releases are not supported yet.
- Qwen3.5 raw-vision packages may opt into `vision_output_r1_path` to transform only vision MXQ outputs into the
  offline-rotated text table's basis. Already-folded vision releases and all text/decoder paths stay unchanged.
- DFlash speculative decoding for Qwen3.5 (`mobilint-qwen3_5-dflash`): `MobilintQwen3_5DFlashForCausalLM` pairs a
  Qwen3.5 target MXQ with a DFlash block-draft MXQ. The draft proposes 15 tokens per call from eight target layers'
  outputs, the target verifies them in one call and replays its Gated DeltaNet state to the accepted length
  (batch size 1). Greedy `generate` returns exactly the target's greedy output and reads the int8 logits without
  dequantizing them; `do_sample=True` (temperature, top-k, top-p) uses speculative sampling, so the output follows the
  target's sampling distribution. `last_dflash_stats` reports the rounds and
  tokens per round. `scripts/build_dflash_hf_package.py` assembles the Hub folder from a compiled package and the
  upstream target and draft snapshots.
- Mixture-of-Experts releases compiled as one qbruntime MXQ package (`.mxqpkg`, `config.moe_mxq_package`). Loading
  one needs mobilint-qb-runtime 1.6.0 (`qbruntime.ModelPackage`), which is not published yet; an older runtime
  raises a clear error for such a release and every other release keeps working. `MobilintMixtureOfExpertsNPUBackend`
  opens the package with `qbruntime.ModelPackage`,
  takes the shared / expert / `lm_head` entry names and the residual output of every shared MXQ from the compiler's
  `manifest.json`, and creates each model from its entry without unpacking. `scripts/configure_moe_package.py`
  writes `moe_mxq_package`, `max_batch_size`, `moe_shared_output_order`, `npu_prefill_chunk_size` and the
  round-robin target cores of a release `config.json` from the package.
- Batched Mixture-of-Experts generation on a BatchLLM package (`"batch": true`, e.g.
  `mobilint/Qwen3-30B-A3B-Batch16-aries-rb`): up to `max_batch_size` left-padded sequences per `generate`, each in
  its own KV slot of every shared MXQ. Every shared MXQ runs once per step on the sequences' tokens with one
  `BatchParam` per sequence; the routed tokens of all sequences are grouped by expert so each selected expert runs
  once per layer and step; the post-slice last layer's experts and the `lm_head` run one `BatchParam` row per
  sequence. Steps respect the package's per-sequence (128) and per-step (512) token widths. A batch package returns
  only last-token logits (`logits_to_keep=1`).
- `MobilintMixtureOfExpertsCache` follows `MobilintCache`'s slot model for serving engines: `batch_size=K` KV
  entries per shared MXQ (`k_per_model`, `n_models == 1`), `slots=[s]` for a one-row request cache on slot `s`,
  `slot_of` / `group_by_model`, `from_rows()` to join one-row caches for a step, `bind_rows(backend, rows)`, and
  per-row `get_seq_length` / `set_seq_length` / `update_seen_tokens` / `fake_prefill`. Rows of a batch cache dump to
  `row_{r}/layer_{l}`; a one-row cache keeps the `layer_{l}` layout. `model.build_mobilint_cache(batch_size,
  slots=None)` builds either.

### Changed

- `max_batch_size` of an LLM MXQ (one with KV cache layers) now comes from the MXQ: the first model load reads the
  compiled batch size `K` (cache `num_batches`) and uses it in place of the `config.json` value, logging a warning
  when they differ. A value passed to `from_pretrained` (or `text_` / `base_`-prefixed, or TPS `--batch-size`) must be
  at most `K` or a multiple of `K`. MXQs without KV cache layers (vision encoders, embedders) keep the requested value.
  Only a keyword argument counts as passed; a value set on a config object or saved by `save_pretrained` is replaced by
  `K`. Loading more than one copy now loads (and logs) the MXQ once more at startup, after a one-copy load reads `K`.
- `MobilintMixtureOfExpertsConfigMixin.max_batch_size` records the compiled batch capacity (`1` for a release of
  individual MXQs) instead of rejecting values above `1`; the runtime rejects a batch larger than the loaded
  release's capacity. `MobilintMixtureOfExpertsGenerationMixin._require_single_batch` is kept as an alias of
  `_require_batch_size`.

### Fixed

- A non-batch LLM MXQ (`K == 1`) loaded with `max_batch_size=N` now decodes correctly: each of the `N` copies runs its
  sequence as a single `infer(..., cache_size)` call. The multi-slot dispatcher used to pass `qbruntime.BatchParam`,
  whose `cache_size` such an MXQ ignores, so every decode step restarted the sequence. `create_npu_backend` therefore
  accepts `max_batch_size=N` on a `K == 1` MXQ for the plain LLMs whose batched forward runs through that dispatcher
  (Llama, Qwen2, Qwen3, EXAONE, EXAONE 4.0, Cohere2, Gemma 4). Other decoders still need a batch-compiled MXQ for
  more than `1`, and decoders that run on one MXQ (Whisper, Qwen3-ASR, BLIP text, LFM2-Audio backbone) refuse a value
  above `K` at load.

## 0.8.0

### Added

- D1 (`mobilint-d1`): `MobilintD1Model` runs LiquidAI's d1-3B decision model with its LFM2 text graph and its vision
  graph (vision tower and projector) on the NPU, and the embedding lookup, picture preprocessing and option readout on
  the host. It provides the upstream System One API (`system_one`,
  `system_one_batch`, `probabilities`, `probabilities_batch`) with the same answer shapes, plus `render`, `tokens` and
  the `calibration` hook. The prompt is the checkpoint's own `prompt.py`, loaded from the model folder or Hub snapshot
  at runtime. Several questions on one state share one state prefill, and a later call on the same state reuses it.
  A lock serializes requests. Prompts may fill the KV capacity the MXQ reports (16,382 tokens for the 16K Aries build; past about 8K tokens `single` and `global4` need `QBRUNTIME_NPU_TIMEOUT_MS` above the default 10 s); prefill calls stay at most 2,048 tokens
  (2,046 in `global4`/`global8`, which avoid call lengths of 0 or 63 modulo 64). The Aries build runs in `global8`
  (default), `global4` and `single`. `images=` takes pictures, as upstream: each is letterboxed into one 512x512 input
  and read as 256 image tokens at the head of the user turn, and the vision MXQ runs in the text MXQ's core mode. A
  model folder without a vision MXQ is text-only and raises `NotImplementedError` for pictures.
  `scripts/build_d1_hf_package.py` assembles the Hub folder (`d1-3B.mxq`, `d1-3B-vision.mxq`), model card included,
  from a compiled D1 package and its vision MXQ. D1 is listed under `image-text-to-text`, upstream's Hub task. The VLM benchmarks leave D1 out of their default
  model lists, since it does not generate.
- Encoder models for retrieval: `MobilintBertEmbeddingModel` (`mobilint-bert-embedding`, `AutoModel`,
  `feature-extraction`) for BERT sentence embedders such as multilingual E5, and
  `MobilintXLMRobertaForSequenceClassification` (`mobilint-xlm-roberta`, `AutoModelForSequenceClassification`,
  `text-classification`) for XLM-RoBERTa cross-encoders such as the BGE rerankers. The embedding lookup runs on the
  host and the encoder body (and the reranker's classification head) on the NPU; each sequence of a batch runs on its
  own without its padding, so position ids restart per sequence as upstream's do. The embedder returns
  `last_hidden_state` with zeros at padded positions for mask-weighted pooling. New Hub repositories carry their own
  proxies (`proxy_bert_embedding.py`, `proxy_xlm_roberta.py`), so the `mobilint/bert-*` repositories keep theirs.
  `scripts/build_encoder_hf_package.py` assembles either Hub folder, model card included, from the compiled MXQ and
  the upstream snapshot, for `aries-rb` or, with `--target-device regulus-rb-usb`, a REGULUS USB board (single core).
- Hub folder scripts follow the published cards: the card's `language` comes from the base model's card, and the
  encoder folders ship the base licence as `LICENSE` (the snapshot's, `--license-file`, or the bundled Apache-2.0
  text) with optional upstream attribution in the Licence section. The D1 config no longer carries the internal
  `mblt_recipe` key.
- EXAONE 3.5 EAGLE-3 speculative decoding: `MobilintExaoneEagle3Config` / `MobilintExaoneEagle3ForCausalLM`
  (`model_type` `mobilint-exaone-eagle3`, `transformers_mblt/models/exaone_eagle3/`) wire the EXAONE 3.5 base body,
  the Llama-family one-block draft, and the FC projector on the shared EAGLE-3 mixins, for the
  `mobilint/EAGLE3-EXAONE-3.5-2.4B-Instruct` release (`main` = W4V8, `W4V8`, `W8` branches). On one aries-rb with the
  shipped configs (base `global8`, draft and FC `single`; tree depth 4 / top-k 8 / 22 assistant tokens for W4V8 and
  4 / 6 / 24 for W8) the release decodes 30.7 tok/s (W4V8) and 22.2 tok/s (W8) on 16 MT-Bench + KoMT-Bench prompts,
  against 20.1 and 12.0 tok/s for the EAGLE-3-free `mobilint/EXAONE-3.5-2.4B-Instruct` bodies in `single` mode.

### Changed

- EAGLE-3 sampling computes the softmax and the next-token draw over the `TopKLogitsWarper` support instead of the
  whole vocabulary. NPU logits are coarse, so the k-th logit is tied on most steps and the `auto` softmax top-k path
  used to fall back to the full vocabulary; it now widens the slice to every entry at or above the k-th value, the
  support HF's `TopKLogitsWarper` keeps. The random stream differs, so a seeded run draws different tokens. Applies
  when the processor list is Temperature, TopK and optionally TopP, in HF order. With TopP, equal logits that
  straddle the cutoff follow the fused top-k/top-p rule (higher token ids survive) instead of the order of the
  unstable full-vocabulary sort, in both the draw and the draft acceptance probabilities, so which of those tokens
  can be drawn or accepted may differ from upstream.
- EAGLE-3 NPU calls run on a per-thread worker while the calling thread polls, so its core is not clocked down or
  parked during the call and the host work between NPU calls runs at full speed. `MBLT_EAGLE3_KEEP_CPU_AWAKE`
  selects `auto` (default: only while the 1-minute load average is below a quarter of the CPUs, never on Windows),
  `1` or `0`. The recorded NPU time covers the `infer` call only, not the thread hand-off.
  EAGLE3-Qwen3-4B on ARIES (default tree, 3 prompts x 256 tokens, idle host): sampling 22.1 to 26.6 tok/s, greedy
  26.5 to 26.7 tok/s with identical tokens.

### Fixed

- The EAGLE-3 draft RoPE table, built on first use after meta init, was sized to the current position and rebuilt on
  every decode round; it is now built once for `max_position_embeddings`.
- EAGLE-3 base logits stay float32 as the runtime returns them instead of being cast to the embedding dtype.
- `tps measure` for VLMs reports LLM prefill and decode energy, and the TPS/W and J/token derived from them, for the
  measured TTFT and decode window, as text `measure` does since 0.7.2. The prefill tracker ran around the whole prefill
  step (input embedding build plus a `generate` that also produces one decode token), and the decode tracker around a
  `generate` that re-runs the prefill before the decode window, and their raw traces were integrated. The trackers now
  start and stop at the timed phase boundaries, and each phase energy is the trace's time-weighted mean power times
  the measured TTFT or decode duration. Qwen3-VL-2B-Instruct (bf16, batch 1, 224 px image, prefill 512, decode 128)
  on a Jetson AGX Orin reported a 94 tok/s/W prefill p50 while the per-run prefill TPS over average power was 165
  to 167, and 5.45 J of prefill energy for a 113 ms TTFT at 27 W (3.07 J); it now reports 166 tok/s/W and 3.08 J,
  with the same 113 ms TTFT. The prefill tracker starts just before the timed window, so its start-up stays out of
  the TTFT. Vision energy and `tps sweep` energy are unchanged: sweep trackers still span each whole phase loop.
- `tps measure` with device metrics, text and VLM, leaves the device trackers' start and stop out of the measured
  TTFT and decode duration. The prefill tracker started after the timed window opened, and the tracker hand-off at the
  first token (prefill stop, decode start) was counted as decode time, which lowered TTFT-based and decode TPS and
  raised the duration-scaled energy. Starting a tracker reads a first sample and spawns its sampler thread: on a
  Jetson AGX Orin the VLM TTFT rose from 113 ms to 120 to 158 ms with the tracker started inside the window.

## 0.7.2

### Changed

- Require `mblt-tracker>=2.0.0`. 1.1.0 adds `JetsonDeviceTracker` and makes a repeated tracker `stop()` a no-op;
  before it the second `stop()` the TPS CLI issues in cleanup appended a late sample to the closed prefill window, so
  prefill energy covered the whole request. 2.0.0 moves the Mobilint NPU telemetry dependency from `mbltml` to
  `mobilint-ml`, which publishes aarch64 wheels, so `transformers-mblt` now installs on NVIDIA Jetson. Both packages
  install the `mbltml` module: when upgrading an environment that has `mbltml`, run `pip uninstall mbltml` first.

### Fixed

- `transformers-mblt tps` with `--device-backend gpu` uses mblt-tracker's `JetsonDeviceTracker` on NVIDIA Jetson
  modules when the installed mblt-tracker provides it (1.1.0 and later), and `GPUDeviceTracker` otherwise. Jetson
  NVML reports no power, so every power and TPS/W row read 0.000 on a Jetson AGX Orin.
- `tps measure` for text generation computes each phase energy as the trace's time-weighted mean power times the
  measured phase latency (TTFT for prefill, decode duration for decode). The tracker samples cover less than the
  measured phase, so integrating only the trace under-counted the energy and over-stated TPS/W: Llama-3.2-3B with a
  512-token prefill on a Jetson AGX Orin reported 3.6 J and 141 prefill tok/s/W for a 0.175 s TTFT whose trace spanned
  0.097 s. Sweeps, whose trackers span many `generate` calls, and VLM `measure` still integrate the raw trace.

## 0.7.1

### Added

- Qwen3-VL split-static text MXQs support batched inference without an external RoPE input. The image position in
  every prompt must match the layout baked into the compiled decoder. Bundled-static batch MXQs remain unsupported
  pending NPU validation. See #41.

## 0.7.0

### Added

- Static Sarashina2.2-Vision NPU config/model/processor and Hub proxy, with embedding-only
  loading of pre-rotated embeddings, BICUBIC 448 preprocessing, a matching compiled vision head, keyword `cache_size`
  inference, 128-token maximum chunks and a 4096-token KV cache.

### Changed

- Sampling with both `top_k` and `top_p` (the Qwen3 default) now runs on the top-k slice instead of the whole
  vocabulary. `MobilintGenerationMixin` fuses Hugging Face's `TopKLogitsWarper` → `TopPLogitsWarper` pair into
  `MobilintTopKTopPLogitsWarper`, which returns the same processed scores without sorting the vocabulary, and, when
  that warper is the last processor and `output_scores` is not requested, draws the token on the slice
  (`MobilintTopKTopPSampler`) instead of running `torch.multinomial` over the whole vocabulary. Qwen3-0.6B on ARIES
  decodes at 34.9 tok/s instead of 24.2 (greedy: 38.3). Seeded runs draw different tokens than before. When equal
  logits straddle the top-p cutoff, higher token ids survive instead of the ones `torch.sort`'s unstable order left;
  the number of survivors and their probabilities are unchanged, except that a cumulative probability within float
  rounding of `1 - top_p` can land on the other side of the cutoff (the softmax sums over the slice). Hand-built warper pairs with a finite top-k filter
  value, or a top-p `min_tokens_to_keep` above k, keep the upstream path. `MBLT_FUSED_TOPK_TOPP=0` restores the
  upstream processors and draw.

- Qwen3-ASR no longer needs the `qwen-asr` package. Its Transformers backend (configuration, processor and model
  classes from `qwen-asr` 0.0.6, Apache-2.0) is vendored under `transformers_mblt.models.qwen3_asr._upstream`, so
  Qwen3-ASR works on Transformers 5.x. `qwen-asr` pins `transformers==4.57.6`, which kept it out of environments
  such as vLLM 0.32 (Transformers ≥5.16). These changes make the vendored code import and run on 5.x:
  `check_model_inputs` is applied as a bare decorator; the composite configs set their sub-configs before
  `PretrainedConfig.__init__`, which validates through `get_text_config()` on 5.x; `pad_token_id` is optional, as
  5.x configs no longer define it by default; and generation, which no longer passes `cache_position` on 5.x, keeps
  the audio features for the prompt step only (`is_first_iteration`) and derives the decode positions from the
  cache. On the NPU, Transformers 4.57.6 reproduces the `qwen-asr` 0.0.6 transcriptions exactly. On 5.17 the HF
  pipeline loads the host-side embedding and feeds the audio features in float32 rather than bfloat16, which
  changed one of five LibriSpeech transcriptions (toward the reference text); forcing bfloat16 for both reproduces
  the 4.57.6 output exactly. The `qwen-asr` extra stays as an
  empty alias so existing install commands keep working. The original-model GPU baseline of the ASR benchmark and
  the native `Qwen3ASRModel.transcribe` test still use the `qwen-asr` distribution when it is installed.

### Fixed

- `protobuf` is now a dependency. On Transformers 4.x the Sarashina2.2-Vision tokenizer (`LlamaTokenizer` with
  `add_prefix_space` set) is rebuilt from `tokenizer.model`, which needs both `sentencepiece` and `protobuf`; without
  `protobuf`, `AutoTokenizer.from_pretrained("mobilint/sarashina2.2-vision-3b")` raised an `ImportError`.

## 0.6.1

### Added

- `discard()` on `MobilintCache` (and its subclasses), `MobilintEagle3Cache`, `MobilintMixtureOfExpertsCache` and
  `MobilintLayer` drops a cache's KV: it frees the NPU slots the cache holds without dumping them, then resets the
  cache, so it is no longer `is_resident`. `offload()` saves the KV instead, which dumps the whole slot synchronously
  (about 380 ms for a 224 MiB Qwen3-0.6B slot). A serving engine evicting a prefix-cache entry that is still on its
  slot can use it rather than `reset()`, which also avoids the dump but leaves the emptied cache recorded as the
  slot's owner. `cache_residency.discard(layer)` is the owner-table operation behind it.
- `transformers_mblt.utils.recommended_host_threads(n_engines_on_host)` returns a torch CPU thread count for one of
  several engine processes on a host: the CPUs the process may use (affinity mask, lowered to a cgroup CPU quota)
  divided among the engines, clamped to 2–8. `apply_host_thread_defaults(...)` lowers torch's pool to it with
  `torch.set_num_threads` (never above torch's default) unless `OMP_NUM_THREADS` or `MKL_NUM_THREADS` is set. With
  default threads, three engines (one per card) on a 16-core reservation reached 194–216 tok/s in total; with two
  threads each they reached 557–580 tok/s.

### Changed

- Multi-slot batched inference (a backend with more than one Model slot, e.g. `dev_no` lists) keeps one worker
  thread pool for the dispatcher's lifetime instead of creating and tearing one down on every dispatch. On a
  3-card, 48-row Qwen3-0.6B decode, the dispatch step outside the NPU calls took about 11 ms per step, and this
  per-call pool was part of it. A dispatch still waits for every slot before it returns or re-raises a slot's error.
  `MultiSlotDispatcher.close()` shuts the pool down; the next multi-slot dispatch starts a new one. (#26)
- Multi-slot batched decode with the default `logits_to_keep=1` copies each item's logits straight from its slot's
  output instead of first merging every slot's output into one array and copying the rows out of it. The merge
  copied the full logits once per step (about 29 MB for 48 rows of a 151,936-token vocabulary).
  `MultiSlotDispatcher.dispatch(..., merge=False)` returns a `GroupedRows` for this; `np.asarray()` on it still
  gives the merged array, and the default `merge=True` is unchanged.
- A default `MobilintCache` on a multi-slot backend places row `i` round-robin over the Models, at
  `(i % N, i // N)`, instead of `divmod(i, K)`. A batch of `B` rows below the backend's `N * K` capacity now runs on
  `min(B, N)` Models instead of filling Model 0 first: `generate()` on a 3-card backend with a batch-16 MXQ
  (`max_batch_size=48`) was 22% faster at batch 8 and 45% faster at batch 16, and unchanged at batch 48. The
  dispatcher's cacheless fallback uses the same layout, and `default_row_slot(row, n_models, k_per_model)` in
  `cache_utils` returns it. A single-Model backend and caches built with explicit `slots=` are unchanged.

### Fixed

- `MobilintLfm2AudioProcessor.save_pretrained()` works on transformers 4.56 and 4.57. Those releases call
  `to_dict(legacy_serialization=...)` while saving a processor, and the Mobilint processor's `to_dict()` took no
  arguments, so saving failed with `TypeError: ... got an unexpected keyword argument 'legacy_serialization'`. The
  processor and its feature extractor now pass their `to_dict()` arguments through.
- `MobilintLfm2AudioCache` zeroes only the NPU slot it holds. Building, `reset()` or `discard()` of a cache whose
  slot another cache had taken used to zero that slot too, which wiped the other cache's KV while it still counted
  as resident. A cache that does not hold its slot now zeroes it when it next binds, so every sequence still starts
  from zeroed convolution state. `MobilintLayer.blank_kv` holds the KV that an empty layer writes when it takes a
  slot.
- Qwen3-VL static vision: a single-input vision MXQ compiled by qbcompiler 1.4 (`vision` part without side
  inputs) takes the folded pixel tensor `(1, N, 1536)`, the same tensor the dynamic path feeds.
  `MobilintQwen3VLVisionModel` now reads the compiled input width at load time and sends that layout. The
  legacy `(1024, 64, 6)` repreprocessed layout of earlier static releases is still detected and fed as before.
  Before this fix the folded static MXQ failed in `qbruntime` with `ValueError: Input shape is invalid.`
- Batched `tps measure` and `tps sweep` runs (batch size above 1, text and VLM) report `prefill_npu_lat` and
  `decode_npu_lat` as the share of each phase's wall-clock time spent in NPU calls. They used the phase's NPU time as
  its duration, so both read exactly 100%, and TTFT, `decode_duration`, `prefill_tps` and `decode_tps` left out the
  host time between NPU calls. The phases are now split at the first generated token, as at batch size 1, so batched
  TTFT and phase TPS are wall clock and are lower than before for the same run.
- `SingleMeasurement` documents what `count_npu_time` measures: host time spent inside qbruntime inference calls.
  That includes the runtime's work around the device run, such as input and output transfers, so it is higher than
  the device busy time a `--trace` event trace records.

## 0.6.0

### Added

- LFM2-Audio (`mobilint-lfm2_audio`): `MobilintLfm2AudioForConditionalGeneration` runs the Conformer encoder, the
  LFM2 backbone and the depthformer as three NPU graphs with the embedding tables and heads on the host. Speech
  recognition (sequential generation, audio to text) goes through `pipeline("automatic-speech-recognition", ...)`
  and `generate()` and is the only supported path. `generate_interleaved()` returns text and audio codes, but
  speech output is not validated on NPU builds. `MobilintLfm2AudioFeatureExtractor` and
  `MobilintLfm2AudioProcessor` provide the log-mel front end and the chat prompt with audio placeholders. NPU
  settings take the `encoder_`, `decoder_` (backbone) and `depthformer_` prefixes.

## 0.5.0

### Added

- EAGLE-3 models can run one speculative round at a time, for a serving engine that interleaves requests:
  `eagle3_prefill(input_ids, cache)` feeds the prompt and returns the first token, and each
  `eagle3_decode_step(cache)` verifies the draft tree and returns an `Eagle3DecodeStep` (the round's tokens and the
  next tree's root). Each request keeps its own `MobilintEagle3Cache`, which holds its draft tree between rounds.
  `configure_eagle3_tree()` sets the tree size that `generate()` otherwise resolves per call. `generate()` now runs
  its loop on the same `decode_step`, so its outputs are unchanged. A cache left between rounds can take the next
  turn through `eagle3_prefill` or `generate()`: the tokens the rounds returned without feeding are fed first.
- An EAGLE-3 round whose next sampled token is EOS ends there and returns that token, instead of drafting a tree after
  it and running one more round to emit it. `generate()` output is unchanged; the last round no longer counts as an
  extra step in `last_eagle3_acceptance_stats`.

### Changed

- Batched forward with `logits_to_keep=1` copies each row's last-token logits once into the returned tensor, instead
  of converting the whole MXQ output, cloning every row and stacking them. A 16-row decode step of
  Llama-3.2-1B-Batch16 takes 2.8 ms less in total (40.7 ms to 37.9 ms; a bare MXQ infer takes 36.5 ms): about
  1.0 ms less outside the infer call and 1.7 ms less inside it, where the extra allocations had slowed it down.

### Fixed

- Qwen2-VL / Qwen3-VL `generate()` on transformers 5.0 and 5.1 no longer fails on its second step with an `IndexError`
  in `get_rope_index`. When the first step ran without a cache, the forward that built the cache stored no M-RoPE
  offset on it (0.4.0 resets the offset for a forward without a cache), so the next step recomputed the offset from
  its single token. The offset that step computed now goes to the cache the forward builds.
- EAGLE-3 sampling at temperature 1.0 without top-k or top-p no longer decodes greedily.
  `prepare_logits_processor` returned `None`, which means greedy, whenever no processor applied; it now returns an
  empty list, which samples from the plain softmax.

## 0.4.0

### Added

- `MobilintCache.from_rows(caches)` joins one-row request caches into a batch cache whose rows are the requests'
  own rows, shared rather than copied. A serving engine that keeps one cache per request can run a step's requests
  through the standard batched forward (`attention_mask` plus `past_key_values=MobilintCache.from_rows(...)`); each
  request continues from its own length on its own slot, and its cache advances with the forward. Subclasses such as
  `MobilintDeepStackCache` keep their type.

### Changed

- Qwen2-VL and Qwen3-VL with an external-RoPE text MXQ refuse a `from_rows` batch that holds tokens unless
  `position_ids` are passed: each row continues from its own length and M-RoPE offset, which upstream's positions
  (one start for the batch, one offset on the model) cannot express. The batch carries no `rope_deltas`. Qwen2-VL
  external-RoPE MXQs run one sequence at a time, so they refuse a joined batch of more than one row outright.

- A cache that loses its NPU slot is no longer dumped again when its host copy already matches every cached position
  (it was just `copy()`-ed or `dump_cache_memory()`-ed and no infer wrote since). Snapshotting a cache and then
  letting another cache take its slot costs one dump instead of two.

### Fixed

- Qwen2-VL / Qwen3-VL: a text prompt run with `forward()` right after an image conversation no longer takes that
  conversation's M-RoPE offset. Upstream computes no offset for a prompt without images and kept the model's last
  one, which the new cache then stored, so every later position was shifted (for example "oneoneone..." instead of
  "one, two, three..." on Qwen3-VL-2B). A forward on an empty cache, or without a cache, now starts with no offset;
  `generate()` was not affected.

## 0.3.0

### Added

- Portable caches, part 1 (dense LLMs). One process-wide table records which cache's KV every NPU slot
  `(qbruntime.Model, cache_id)` holds (`transformers_mblt.utils.cache_residency`). Before every infer, the single-row `llm_forward` and
  `MultiSlotDispatcher.dispatch` bind the cache rows they will use: if a slot holds another cache's KV, that cache is
  dumped to host memory first, and the incoming cache's KV is loaded back. A cache that keeps decoding on its own slot
  never dumps.
- A `MobilintCache` handed to another model instance with the same MXQ and slot topology moves there: it is dumped on
  the old instance and loaded on the new one. A cache from an MXQ with a different KV layout (compiled model,
  quantization, core mode, KV capacity) raises `MobilintCacheStateError`.
- `MobilintCache(..., slots=[(model_idx, cache_id), ...])` places rows on chosen NPU slots, so a serving engine can
  keep one cache per request on the slot it assigned. `MobilintCache.offload()`, `is_resident` and `host_nbytes`
  expose residency, and `copy()` is a snapshot that a resident cache saves before copying.
- Portable caches, part 2 (Mixture-of-Experts). `moe_forward` binds all shared-MXQ layers of a
  `MobilintMixtureOfExpertsCache` before it runs, so a MoE cache displaced by another cache or by a forward without a
  cache is restored and continues instead of being reset and prefilled again. A MoE cache also moves to another
  instance of the same release, and gains `offload()`, `is_resident` and `host_nbytes`. Binding all 48 layers of
  Qwen3-30B-A3B when the cache is already resident costs about 0.05 ms per forward.

- Portable caches, part 3 (EAGLE-3). The base and draft forwards bind the base and draft layers of a
  `MobilintEagle3Cache`, so an EAGLE-3 conversation continues correctly after another cache ran on the same model
  (before, it decoded on the other sequence's KV) and can move to another instance of the same release.
  `MobilintEagle3Cache` gains `offload()`, `is_resident` and `host_nbytes`. The draft layer is speculative: if its KV
  was lost, it restores what it has instead of raising, because the base model verifies every drafted token.
- When EAGLE-3 generation stops, the last accepted tokens are returned without another forward, so their KV positions
  still hold the final tree's nodes. They are no longer counted as cached: `MobilintEagle3Cache.unfed_tokens` keeps
  them, and the next `generate()` (full-sequence or delta-only input) or `forward()` feeds them first. `copy()` keeps
  them; `reset()` clears them.
- Portable caches, part 4 (ASR and encoder-decoder). The Whisper and Qwen3-ASR beam decoders take the decoder slot
  through the owner table (`MobilintBeamCache.bind_active()`). A beam cache stores token histories, not KV, so when
  another cache or a forward without a cache used the slot, or the cache moved to another instance, it forgets what
  the slot held and replays its history from the start. Before, two Whisper caches decoding in turn read each
  other's KV. A replay that fails midway keeps only the shared prefix as the slot's history. The Whisper cacheless
  chunked prefill and the shared encoder-decoder `decoder_forward` (BLIP text) also go through the owner table.
  `MobilintBeamCache` gains `offload()`, `is_resident` and `host_nbytes` (always 0).
- Portable caches, part 5 (M-RoPE offsets). Qwen2-VL, Qwen3-VL and Qwen3-ASR keep `rope_deltas` on the cache
  (`MobilintCache.rope_deltas`) instead of only on the model. Upstream reads `model.rope_deltas` when a generation
  continues from a filled cache, and that attribute holds the offset of whichever conversation ran last, so an image
  conversation resumed after another conversation got the wrong text positions. `copy()` and
  `dump_cache_memory_to()` keep the offset; `reset()` clears it. A filled cache without one (older files) recomputes
  it from the full input instead of borrowing another conversation's. This covers both places upstream adds the
  offset: `_prepare_position_ids_for_generation` (transformers 5.2 and later) and each step's
  `prepare_inputs_for_generation` (earlier releases).

### Changed

- `MobilintMixtureOfExpertsNPUBackend.kv_owner` is now read-only and derived from the owner table: the cache whose
  sequence every shared MXQ holds, else `None`. A forward that fails partway now leaves the cache on its slots
  (writes start at the cache position, so its KV prefix is intact) instead of clearing the owner, and
  `MobilintMixtureOfExpertsCache(owner=...)` is accepted but unused.

### Fixed

- Whisper speech recognition through `pipeline()` failed on transformers 5.0-5.2 with `TokenizersBackend has no
  attribute _decode_asr`: those releases load a model type they do not list with the generic tokenizer, ignoring
  the Hub's `tokenizer_class`. `mobilint-whisper` now maps to the upstream Whisper tokenizer.
- Qwen3-VL (and dynamic Qwen2-VL) `generate()` continuing from a filled cache raised `IndexError` in the external
  RoPE: upstream passes `(1, batch, seq)` text positions there, which the text model now expands to the three M-RoPE
  axes.
- EAGLE-3 generation with a delta-only follow-up (only the new tokens as `input_ids`, with a reused cache) produced
  garbage: tree decoding placed the tree at RoPE positions derived from the input length instead of the cached
  prefix, and each decode step derived the draft's input from that short history. Positions now come from the cache,
  and the draft gets its input explicitly. Full-sequence inputs are unchanged.
- An explicit `load_cache_memory()` / `load_cache_memory_from()` on a cache that had never been bound wrote the NPU
  slot without telling the owner table, which could later save the overwritten slot as the previous owner's KV. Every
  load, bind and file restore now goes through the one owner table, including restores before the first forward.
- Reusing a dense-LLM cache after another cache, or a forward without a cache, had run on the same model no longer
  reads the other sequence's KV. Before, `generate(past_key_values=cache)` continued from the stale NPU state and
  produced wrong output silently.

## 0.2.0

### Added

- Qwen3-MoE (`mobilint-qwen3_moe`, `MobilintQwen3MoEConfig` / `MobilintQwen3MoEForCausalLM`), ported from the
  `mobilint/Qwen3-30B-A3B` remote code. The shared Mixture-of-Experts layer follows the EAGLE-3 layout:
  `MobilintMixtureOfExpertsConfigMixin` (`shared_` / `expert_` / `lm_head_` role backends with fully qualified
  `"d:c:k"` targets, `moe_shared_output_order`, `moe_mxq_pack_index`), `MobilintMixtureOfExpertsModelMixin`
  (host routing and the chunked prefill / decode loop), `MobilintMixtureOfExpertsGenerationMixin`, and
  `MobilintMixtureOfExpertsCache`, which keeps one `MobilintLayer` per shared MXQ so KV dumps and loads reach every
  layer. The NPU side, `MobilintMixtureOfExpertsNPUBackend` in `transformers_mblt.utils.moe_utils`, loads every MXQ
  against the role specs from `mblt_npu` and shares one `Accelerator` per device. Device-memory `BadAlloc` disposes
  every loaded model and raises `MobilintBackendAllocError`. See
  [Mixture-of-Experts release contract](transformers_mblt/README.md#mixture-of-experts-release-contract).
- Packed MoE releases: one uncompressed `.mxqpack` per layer plus an index JSON, built with
  `scripts/pack_moe_mxq.py`. Members are materialized only between `Model()` and `launch()`, through a `memfd` on
  Linux and a short-lived temporary file elsewhere, so a release never keeps both forms on disk. Compared with the
  individual MXQ files on 3 Aries devices, loading is about 20% faster, page-cache growth during load drops from
  9-15 GiB to under 2 GiB, and the disk reads grow by 4%, because each member is copied in full.
- When `/proc/self/fd` is not usable, Linux falls back to a temporary file in `/dev/shm`. `MBLT_MOE_MXQ_MATERIALIZE`
  (`auto` / `memfd` / `tempfile`) forces the method and `MBLT_MOE_MXQ_TMPDIR` the directory.
- `scripts/pack_moe_mxq.py --config` writes `moe_mxq_pack_index` and `moe_shared_output_order` into a release
  `config.json`. The order is read from the MXQs (`qbruntime.Model` without a launch), and `--manifest`
  cross-checks it against the compiler manifest. `--skip-pack` only derives the order.
- MoE loading keeps every failure on one rollback path. A failure during the MXQ loads (including a non-qbruntime
  error such as a full temp directory), during layer setup, or during buffer allocation disposes every loaded model.
  A device-memory `BadAlloc` raises `MobilintBackendAllocError`.
- The local-cache shortcut for MoE releases checks every pack (or MXQ) and its size, so an interrupted download
  resumes instead of failing at load.
- The NPU backend records which cache owns the shared MXQs' KV state (`kv_owner`). A forward without a cache now
  invalidates the previous cache, and `load_cache_memory()` / `load_cache_memory_from()` make the restored cache
  the owner, so `generate()` continues it instead of re-prefilling.
- Only the two most recently used prefill chunk sizes keep their NPU buffers. `dispose()` waits for running expert
  inferences, and the last-only check reads the token axis (`-2`) of the shared MXQ output.
- `dispose()` releases every NPU buffer before destroying the accelerators. A loop variable used to keep the last
  layer's buffers alive, which made qbruntime warn `Accelerator destroyed with N NPU-resident NPUData still alive`.
  The same warning on exit or model unload is gone as well: an `atexit` hook and the backend finalizer release the
  buffers first when a CLI run or `transformers serve` never calls `dispose()`.
- `tps sweep` decode rows use fake prefill for MoE releases. A model can provide `build_mobilint_cache(batch_size)`
  for the benchmark helpers instead of the single-MXQ `MobilintCache`; the MoE generation mixin returns a
  `MobilintMixtureOfExpertsCache`, whose `fake_prefill()` now claims the NPU KV so `generate()` decodes on top of it.
- `count_npu_time` on MoE releases counts only qbruntime calls (`infer_npu_data` and `copy_from`), taking the
  union of overlapping expert calls across devices. Host routing, numpy conversion, the weighted expert sum, buffer
  acquisition, and thread scheduling are no longer counted as NPU time (decode NPU share: 97.9% -> 70.7%).

### Changed

- MoE prefill runs a tail shorter than `npu_prefill_chunk_size` as one chunk instead of one decode step per token
  (only a 1-token tail still takes the token path). A 300-token prompt prefills in 1.70 s instead of 6.0 s on three
  Aries devices. Prefill also groups tokens by expert and sums the weighted expert outputs with numpy instead of
  per-pair Python loops.
- MoE expert workers upload, run, and read back their own tensors instead of the caller transferring every expert
  in turn (`copy_from` releases the GIL). On three Aries devices, 128-token prefill rises from 152 to 211 tok/s
  (TTFT 840 → 606 ms) and decode from 8.64 to 8.91 tok/s.
- `datasets` moved from the runtime dependencies to the `dev` dependency group and is raised to `>=5.0.1`, which fixes
  the folder-based builder path traversal (GHSA-379c-qx7v-6h59). The package itself never imports `datasets`; only
  the ASR tests, the ASR benchmark, and `scripts/debug_whisper_beam_trace.py` load LibriSpeech with it.
- The ASR tests and `scripts/debug_whisper_beam_trace.py` read audio with `Audio(decode=False)` and decode it with
  soundfile, like the ASR benchmark already did. `datasets` 4.0 and later decode `Audio` columns through torchcodec,
  which needs a matching system FFmpeg.
- `MobilintModelMixin` resolves its backend through `_resolve_npu_backend()`, so a model can run on a backend
  assembled from several config backends. The default still returns `config.<npu_backend_prefix>npu_backend`.

### Fixed

- `tps measure|sweep` and the benchmark scripts pass `use_cache=True` to every `generate()` call (prefill, decode with
  fake prefill, batched generation, and the VLM LLM path). A package whose `config.json` sets `use_cache: false`
  (HyperCLOVAX-SEED) made HF re-feed the full sequence each decode step and overflow the NPU KV cache
  (`Model_CacheOverflow`). The model's `config` is not modified.
- The `tps` core-mode guard and pre-launch resolver tests no longer read the real release `config.json` from the
  Hub. The resolver reads the raw `config.json` before `AutoConfig`, so the stubbed config was bypassed and the
  published `mobilint/Llama-3.2-1B-Instruct-Batch16` `core_mode: "auto"` failed two tests whenever the Hub was
  reachable.
- `.pre-commit-config.yaml` and the `dev` group now pin the same Ruff (0.15.11). The hook ran 0.6.9 while `ruff` in
  the `dev` group was unpinned, and the two formatters disagreed on wrapped `assert` messages in nine files.

## 0.1.0

### Fixed

- Qwen3-ASR's outer model now exposes `get_input_embeddings()` and `get_audio_features()`,
  delegating to its thinker. `get_input_embeddings()` previously raised `NotImplementedError`.

## 0.0.0

### Added

- Initial standalone release, extracted from `mblt-model-zoo` 2.10.0 (`mblt_model_zoo.hf_transformers`,
  `origin/master` `eaf1d2d`). Models, caches, generation, EAGLE-3, and benchmark utilities are carried over
  unchanged under the `transformers_mblt` namespace (`mblt_model_zoo.hf_transformers.X` → `transformers_mblt.X`).
- `transformers-mblt` command with `list`, `tps measure|sweep`, and upstream Transformers passthrough (`chat`,
  `serve`, `run`, `download`, `env`, `version`, and others), replacing the corresponding `mblt-model-zoo`
  subcommands.
- `transformers_mblt.register()` registers every `mobilint-*` model type with the Transformers Auto classes, so
  Mobilint models load from the installed package without Hub remote code.
- Top-level lazy exports: `list_models`, `list_tasks`, `register`, `models`, and `utils`.

### Changed

- `transformers` is a required dependency (`transformers[serving]>=4.54.0,<5.18.0`), and the NPU backend comes from
  the required `mblt-npu-python>=0.1.0` dependency. The only optional extra is `qwen-asr`.
- Hub `proxy_*.py` modules import `transformers_mblt` first and fall back to `mblt_model_zoo.hf_transformers`, so one
  Hub repository serves both packages. Import failures that are not a missing package are no longer rewritten into
  a generic install hint. The updated proxies are published on every `mobilint/*` repository and branch.
- Hub repositories keep every `auto_map` entry in `config.json`. Qwen2-VL gains `AutoProcessor` and Whisper gains
  `AutoFeatureExtractor` there; tokenizer and preprocessor configs no longer carry `auto_map` or Mobilint class names.
- Install hints and CLI help now point to `transformers-mblt`.

### Known limitations

- **Qwen3-VL 8B (regular and `Batch16`) remains withdrawn**, as in mblt-model-zoo 2.5.0. Loading
  `mobilint/Qwen3-VL-8B-Instruct` or `mobilint/Qwen3-VL-8B-Instruct-Batch16` under `qbruntime` 1.4.0 / `mblt_npu`
  0.1.0 hits `NPU-only model output order mismatch` and access-violation-crashes at
  `qbruntime.Model.__init__::get_model_input_shape`. The 8B-only tests and the 8B rows in the parametrized
  non-batch tuples stay removed until the model repository ships an MXQ compatible with the current runtime.
  The 2B and 4B variants are supported.
