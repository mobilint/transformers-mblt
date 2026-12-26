# transformers-mblt API Reference

**transformers-mblt** runs Mobilint pre-quantized generative AI models through Hugging Face's [Transformers](https://github.com/huggingface/transformers).
These models run on Mobilint's [ARIES](https://www.mobilint.com/aries) and [REGULUS](https://www.mobilint.com/regulus) NPU boards. Supported target-device identifiers are `aries-rb`, `regulus-ra`, `regulus-rb`, `regulus-ra-usb`, and `regulus-rb-usb`; a board is selected by the `target_device` value in the shipped `config.json` (see the [NPU settings](#npu-settings) section), and defaults to `aries-rb` when the config omits it. Each Mobilint model release on the Hub is compiled for a specific board — pick the repository whose name ends in the target-device suffix (for example `mobilint/Llama-3.2-1B-Instruct-regulus-rb-usb`) rather than overriding `target_device` on a repository compiled for a different board.

It provides a seamless experience for using `transformers` models with the same class/function interfaces. All of the auto classes in `transformers` can import our pre-quantized models (e.g., `mobilint/Llama-3.2-3B-Instruct`) and download the required files from HuggingFace hub. It also supports a locally downloaded model directory, just like the original `transformers`.

## Installation

- Install **transformers-mblt** using pip. `transformers`, `mblt-npu-python`, and the Mobilint runtime
  (`mobilint-qb-runtime`) are installed as required dependencies:

```bash
pip install transformers-mblt
```

- If you want to install the latest version from source, clone the repository and install it:

```bash
git clone https://github.com/mobilint/transformers-mblt.git
cd transformers-mblt
pip install -e .
```

- `mblt-model-zoo` users get the same models through `mblt_model_zoo.hf_transformers`; see the
  [top-level README](../README.md#using-with-mblt-model-zoo) for the import path mapping.

### Transformers version support

- NPU execution (`MobilintCache`, `MobilintLayer`, and all Mobilint LLM/VLM backends) requires
  `transformers>=4.54.0`, which introduced `transformers.cache_utils.CacheLayerMixin` — the class
  `MobilintLayer` subclasses.
- The supported package range is currently `transformers>=4.54.0,<5.18.0`; Transformers 5.17 is
  the latest release line covered by the compatibility matrix. Newer releases require an explicit
  compatibility validation before they are added to the package range.
- GPU-only benchmark workflows (for example
  `benchmark/transformers/benchmark_text_generation_models.py sweep --original-models --device cuda:0`)
  can run against `transformers>=4.53,<4.54` via a compat shim in
  `transformers_mblt/utils/cache_utils.py` that supplies an empty
  `CacheLayerMixin` stub when the symbol is missing. The stub is import-time only:
  instantiating `MobilintCache`/`MobilintLayer` under it is not supported and will fail at
  runtime, so keep the older-transformers path constrained to non-NPU comparisons (for example,
  loading `mobilint/EXAONE-3.5-*` original modeling code that broke on transformers 4.54+).

## Quick Start Guide

**transformers-mblt** provides quantized models based on Transformers with the same interfaces. If the `transformers-mblt` package is installed, you can use auto classes from `transformers` such as `pipeline`, `AutoModel`, and `AutoTokenizer` with our models' ids. The following code snippet shows how to use the pre-trained model for inference with `pipeline`. Our models include proxy python codes to import needed config and model classes. When loading through these proxies, `trust_remote_code=True` must be passed to every `transformers` auto loader that touches the Hub (for example, `AutoTokenizer.from_pretrained(...)`, `AutoProcessor.from_pretrained(...)`, `AutoModel.from_pretrained(...)`, and `pipeline(...)`).

Alternatively, call `transformers_mblt.register()` once before loading. It registers every `mobilint-*` model type
with the Auto classes, so the models load from the installed package without executing Hub remote code:

```python
import transformers_mblt
from transformers import AutoModelForCausalLM

transformers_mblt.register()
model = AutoModelForCausalLM.from_pretrained("mobilint/Llama-3.2-1B-Instruct")
```

```python
from transformers import TextStreamer, pipeline, AutoTokenizer

model_path = "mobilint/Llama-3.2-3B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(
    model_path,
    revision="W8",
    trust_remote_code=True,
)

pipe = pipeline(
    "text-generation",
    model=model_path,
    streamer=TextStreamer(tokenizer=tokenizer, skip_prompt=False),
    trust_remote_code=True,
    revision="W8",
    model_kwargs={"embedding_weight": "/path/to/embedding.pt"},
    device="cpu",
)

pipe.generation_config.max_new_tokens = None

messages = [
    {
        "role": "system",
        "content": "You are a pirate chatbot who always responds in pirate speak!",
    },
    {"role": "user", "content": "Who are you?"},
]

outputs = pipe(
    messages,
    max_length=4096,
)
```

You can also use `AutoModel` or `AutoModelForCausalLM` for initializing models.

```python
from transformers import TextStreamer, AutoModelForCausalLM, AutoTokenizer

model_path = "mobilint/EXAONE-3.5-2.4B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(
    model_path,
    revision="W8",
    trust_remote_code=True,
)
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    trust_remote_code=True,
    revision="W8",
    embedding_weight="/path/to/embedding.pt",
).to("cpu")

messages = [
    {
        "role": "system",
        "content": "You are a pirate chatbot who always responds in pirate speak!",
    },
    {"role": "user", "content": "Who are you?"},
]

input_ids = tokenizer.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    return_tensors="pt",
    return_dict=False,
)

streamer = TextStreamer(tokenizer)
outputs = model.generate(
    input_ids.to(model.device),
    max_new_tokens=2048,
    do_sample=True,
    streamer=streamer,
)
```

We also support the vision-language models associated with `AutoProcessor` and image format inputs.

```python
from transformers import TextStreamer, pipeline, AutoProcessor

model_name = "mobilint/Qwen2-VL-2B-Instruct"

processor = AutoProcessor.from_pretrained(
    model_name,
    trust_remote_code=True,
    revision="W8",
)
pipe = pipeline(
    "image-text-to-text",
    model=model_name,
    processor=processor,
    trust_remote_code=True,
    revision="W8",
    model_kwargs={"embedding_weight": "/path/to/embedding.pt"},
    device="cpu",
)
pipe.generation_config.max_new_tokens = None

messages = [
    {
        "role": "user",
        "content": [
            {
                "type": "image",
                "image": "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen-VL/assets/demo.jpeg",
            },
            {"type": "text", "text": "Describe this image."},
        ],
    }
]

pipe(
    text=messages,
    generate_kwargs={
        "max_length": 4096,
        "streamer": TextStreamer(tokenizer=pipe.tokenizer, skip_prompt=False),
    },
)
```

Further usage examples can be found in the [tests](../tests/transformers) directory.

### Qwen3-VL release contract

> **Note:** `mobilint/Qwen3-VL-8B-Instruct` and `mobilint/Qwen3-VL-8B-Instruct-Batch16` are
> currently **unsupported**. Loading either under `qbruntime` 1.4.0 / `mblt_npu` 0.1.0 hits
> `NPU-only model output order mismatch` and access-violation-crashes at
> `qbruntime.Model.__init__::get_model_input_shape`. Use the 2B or 4B variants until the 8B
> repo ships an MXQ compatible with the current runtime; see the "Known limitations" section of
> [`CHANGELOG.md` 0.0.0](../CHANGELOG.md#000) for the full withdrawal note.

Qwen3-VL ships on Mobilint as one release per Hugging Face branch: the vision `*.mxq`, the text
`*.mxq`, `MobilintQwen3VLProcessor`, and `MobilintQwen3VLConfig` are compiled and calibrated
together. The release-level field in current artifacts is `is_dynamic`, exposed as a top-level
attribute on `MobilintQwen3VLConfig`. The compatibility alias `dynamic_vision` remains available
for older artifacts and callers:

- `is_dynamic=True` (dynamic-vision release): variable-resolution vision + per-image 2D RoPE
  in the text decoder. Supports single-image, per-prompt multi-image, and video inputs.
- `is_dynamic=False` (static-vision release): the text decoder has a baked M-RoPE layout.
  Each prompt must put its image at the position used when compiling that MXQ, including in batched
  prompts (`[[img_1], [img_2], ...]`). When `config.json` records that position
  (`static_image_token_offset`, `static_image_token_length`), the model rejects other layouts, such as a
  system prompt or text before the image; otherwise it warns once. Video and per-prompt multi-image inputs
  are rejected.

`AutoProcessor.from_pretrained` reads `config.is_dynamic` from the shipped `config.json` and
mirrors it onto `MobilintQwen3VLProcessor` and its video processor. Older configs that only carry
`dynamic_vision` are accepted, so a caller does not normally have to touch either flag directly.

Passing a video input or more than one image per prompt to a static-vision release raises
`NotImplementedError` from `MobilintQwen3VLProcessor.__call__` with a message pointing at a
dynamic-vision release:

```python
processor = AutoProcessor.from_pretrained("mobilint/Qwen3-VL-...", trust_remote_code=True)

# Two image parts in a single chat message render to two ``<|image_pad|>``
# placeholders bound to the same prompt, which the static release rejects.
messages = [
    {
        "role": "user",
        "content": [
            {"type": "image", "image": img_a},
            {"type": "image", "image": img_b},
            {"type": "text", "text": "Compare these two images."},
        ],
    }
]
processor.apply_chat_template(
    messages,
    add_generation_prompt=True,
    tokenize=True,
    return_dict=True,
    return_tensors="pt",
)  # static release -> NotImplementedError from processor.__call__
```

Video decoding uses the `torchcodec` dependency installed with `pip install transformers-mblt`;
validate video inputs only against a dynamic-vision release.

The vision MXQ and text MXQ are a bundled release: a dynamic-vision vision MXQ produces per-image
RoPE tensors that only a paired dynamic text MXQ consumes, so pairing a dynamic vision MXQ with a
legacy static text MXQ (or vice versa) silently corrupts image-boundary information. If you
override one MXQ at load time, override both to a matching pair. `from_pretrained` reconciles the
two compiled signatures and raises `ValueError` from `MobilintQwen3VLModel._reconcile_dynamic_vision`
when they disagree; the message names both flags (`visual._uses_dynamic_vision`,
`language_model._uses_rope_input`) and both MXQ paths (`vision_mxq_path=`, `text_mxq_path=`).

When the paired override's signature differs from the shipped `config.dynamic_vision`,
resynchronize the processor with the loaded model so it adopts the reconciled flag:

```python
processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
model = AutoModel.from_pretrained(
    model_name,
    trust_remote_code=True,
    vision_mxq_path="/path/to/other/vision.mxq",
    text_mxq_path="/path/to/other/text.mxq",
)
processor.sync_dynamic_vision_from_model(model)
```

This is only needed for the paired-override case; the standard `from_pretrained` flow already
keeps the processor and model in lock-step.

#### Vision output order

The Qwen3-VL vision MXQ emits four tensors of identical shape — the merger and three deepstack
features. Their index-to-role mapping is a property of the compiled artifact (a recompile can
permute them) and cannot be detected at runtime, so it ships with the release rather than being
hardcoded. The shipped Mobilint encoders use
`(merger, deepstack0, deepstack1, deepstack2) = (0, 2, 3, 1)`, which is the default applied
when `config.json` omits `vision_output_order`.

To ship a recompiled encoder with a different mapping, add `vision_output_order` to the
`vision_config` block of `config.json`:

```json
{
  "vision_config": {
    "model_type": "mobilint-qwen3_vl",
    "vision_output_order": [3, 0, 1, 2]
  }
}
```

`from_pretrained` loads it from the same repo/revision as the vision MXQ automatically — no
sidecar files, no path resolution, no revision pinning. For local recompile iteration where
`config.json` is not being re-uploaded, `MBLT_VISION_OUTPUT_ORDER=3,0,1,2` (comma-separated
env var) wins over the config field. Resolution order:

1. `MBLT_VISION_OUTPUT_ORDER=3,0,1,2` — process-wide developer override.
2. `config.vision_output_order` — the release channel.
3. The hardcoded default `(0, 2, 3, 1)` — backward compatibility for repos whose
   `config.json` predates the field.

#### Vision MXQ input layouts

`MobilintQwen3VLVisionModel` detects the vision layout from the compiled variant handle's
`get_model_input_shape()` at load time. The input count selects the path; for the single-input
static path, the last axis selects the tensor layout. Widths below are those of the Qwen3-VL 2B
vision config.

| Signature | Inputs | Notes |
| --- | --- | --- |
| Static folded | `[folded (1, N, 1536)]` | qbcompiler 1.4 `vision` part compiled without side inputs. `N` is the compiled patch count (256 for a 256x256 frame); the processor resizes every image to that frame. |
| Static legacy | `[repreprocessed (1024, 64, 6)]` | Earlier static releases. The runtime repreprocesses the `(256, 1536)` pixel rows into the `(1024, 64, 6)` grid. |
| Dynamic | `[folded (1, -1, 1536), pos (1, -1, 1024), rope (1, -1, 128)]` | Variable patch count; the slot order is recovered from the widths. |

`fold_in = in_channels * temporal_patch_size * patch_size**2` is derived from the loaded vision
config, so the detection follows the config rather than fixed numbers. A single-input MXQ whose
width matches neither static layout raises `ValueError` at load time.

#### Text MXQ DeepStack input layouts

The Qwen3-VL text MXQ is compiled with rank-3 inputs; the DeepStack feed can be **bundled** into
one `(num_layers, -1, hidden)` tensor or **split** into one `(1, -1, hidden)` tensor per DeepStack
layer. `MobilintQwen3VLTextModel` detects the layout from the compiled variant handle's
`get_model_input_shape()` at load time (batch builds fuse tensors into a single
`get_input_buffer_info()` entry, so the buffer-info count would misreport as 1 — the variant
handle is authoritative).

Supported layouts (`max_batch_size == 1` unless noted):

| Signature | Inputs | Rope | Notes |
| --- | --- | --- | --- |
| Bundled static | `[inputs_embeds, deepstack]` | baked | 2B/4B W8 non-batch. MRoPE baked into the compiled decoder. |
| Bundled dynamic | `[inputs_embeds, deepstack, rope]` | external | Non-batch dynamic; rope threaded via `MobilintQwen3VLRotaryEmbedding`. |
| Split static | `[inputs_embeds, deepstack_0, deepstack_1, deepstack_2]` | baked | Non-batch and batch static, one input per DeepStack layer. |
| Split dynamic | `[inputs_embeds, deepstack_0, deepstack_1, deepstack_2, rope]` | external | Dynamic split-per-layer + rope; supports non-batch and batch. |
| Batched bundled | `[inputs_embeds, rope, deepstack]` | external | `max_batch_size > 1` (e.g. bundled Batch16 W8). |
| Batched split dynamic | `[inputs_embeds, deepstack_0, deepstack_1, deepstack_2, rope]` | external | `max_batch_size > 1`; split-per-layer dynamic Batch16 layout. |

The non-batch and batched 3-input orders differ (`[inputs, deepstack, rope]` vs `[inputs, rope,
deepstack]`), while split dynamic batches use `[inputs, deepstack_0, deepstack_1, deepstack_2,
rope]`; each dispatch honors its compiled signature. Split-static batches use the same four-input
order without rope. Bundled-static batches remain unsupported pending NPU validation. The
split-input classifier assumes the Qwen3-VL family's three DeepStack layers. On composite construction,
`MobilintQwen3VLModel.__init__` calls `_validate_split_deepstack_layout` to cross-check the split
input count against `config.vision_config.deepstack_visual_indexes`; a MXQ/config layer-count
disagreement raises a legible `ValueError` at load rather than surfacing later as a downstream
`qbruntime` shape error. When a variant with a different DeepStack layer count ships, extend
`MobilintQwen3VLTextModel._BUNDLED_MXQ_INPUT_COUNTS`, `_SPLIT_MXQ_INPUT_COUNTS`, and
`_ROPE_MXQ_INPUT_COUNTS` in the same change.

Malformed values raise `ValueError` at the first vision inference from either source rather
than silently degrading output.

### Mixture-of-Experts release contract

Mixture-of-Experts models (Qwen3-MoE, e.g. `mobilint/Qwen3-30B-A3B-aries-rb`) are compiled into three MXQ
roles instead of one MXQ:

- `shared`: one MXQ per decoder layer (attention, router gate, and residual). Each one holds that layer's KV
  cache.
- `expert`: one MXQ per `(layer, expert)` pair.
- `lm_head`: one MXQ.

The router (softmax, top-k, and renormalization when `norm_topk_prob` is set) and the weighted sum of the
expert outputs run on the host between the shared and expert MXQs. A release of individual MXQs serves one
sequence at a time (`max_batch_size` is `1` and `attention_mask` must be all ones); a BatchLLM MXQ package
release serves several, see below.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "mobilint/Qwen3-30B-A3B-aries-rb"
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=True)
```

#### BatchLLM MXQ package releases

The compiler can emit a whole MoE release as one qbruntime MXQ package (`.mxqpkg`, e.g.
`mobilint/Qwen3-30B-A3B-Batch16-aries-rb` ships `Qwen3-30B-A3B-Batch16-W4V8.mxqpkg` at the repository root, like
the dense releases' single `.mxq`): every shared, expert and `lm_head` MXQ plus the compiler's
`manifest.json`, read by `qbruntime.ModelPackage` without unpacking. This needs mobilint-qb-runtime 1.6.0 or
later, which is not published yet; an older runtime raises a clear error when it meets such a release.
`config.json` names it through `moe_mxq_package`, and the manifest supplies the entry names and the residual
output of every shared MXQ, so `shared_mxq_path`, `expert_mxq_path`, `lm_head_mxq_path` and
`moe_mxq_pack_index` are unused. A package compiled for BatchLLM (`"batch": true` in its manifest) serves
`max_batch_size` sequences at once, each in its own KV slot of every shared MXQ; `config.json` records the
compiled capacity and the loader checks it against the package.

```python
model_id = "mobilint/Qwen3-30B-A3B-Batch16-aries-rb"
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
tokenizer.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=True)
inputs = tokenizer(prompts, return_tensors="pt", padding=True)  # up to model.config.max_batch_size prompts
outputs = model.generate(**inputs, max_new_tokens=128)
```

Each step feeds every unfinished sequence its next tokens, at most `npu_prefill_chunk_size` (capped by the
package's per-sequence input width, 128 for the Qwen3-30B-A3B release) per sequence and at most the package's
per-step width (512) over all sequences, so a full batch of long prompts prefills in smaller slices than a single
prompt. Every shared MXQ runs once per step on the concatenated tokens with one `BatchParam` per sequence (its
token count, KV length and KV slot). The routed `(token, slot)` pairs of all sequences are grouped by expert, so
each selected expert runs once per layer and step on all of its tokens, which is where the batch throughput
comes from. The last decoder layer of a batch package is post-slice: its shared MXQ emits one row per sequence
(each sequence's last token), and that layer's experts and the `lm_head` take `BatchParam` rows of one token.
A batch package therefore returns only each sequence's last-token logits (`logits_to_keep=1`, which
`generate` uses); `logits_to_keep=0` raises `NotImplementedError`.

`MobilintMixtureOfExpertsCache` follows `MobilintCache`'s slot model: `batch_size=K` KV entries per shared MXQ
(`k_per_model`), row `r` on slot `slot_of(r)[1]`, `slots=[s]` for a single-row cache on a chosen slot, and
`from_rows()` to join one-row caches for a step. `model.build_mobilint_cache(batch_size)` returns rows `0 ..
batch_size - 1`; `model.build_mobilint_cache(1, slots=[s])` a request cache on slot `s`. `generate` sizes its
own cache to the capacity, so any batch up to `max_batch_size` runs with row `j` on slot `j`. A serving engine
keeps one cache per request and passes `MobilintMixtureOfExpertsCache.from_rows(step_caches)` with the step's
left-padded batch, as it does with `MobilintCache`.

Build the release `config.json` with `scripts/configure_moe_package.py`. It reads the manifest and the shared
MXQs' shapes, scales and KV entries (no accelerator, no launch) and writes `moe_mxq_package`, `max_batch_size`,
`moe_shared_output_order` and, when missing, `npu_prefill_chunk_size`; `--num-devices N` adds the round-robin
`shared_` / `expert_` / `lm_head_` target cores for `N` boards:

```bash
python scripts/configure_moe_package.py release/Qwen3-30B-A3B-Batch16-W4V8.mxqpkg --config release/config.json \
    --base-config upstream/config.json --num-devices 4
```

The embedding shipped in `model.safetensors` is the upstream `embed_tokens` rotated by the quantizer's R1
matrix (`SpinR1`), as the compiled network expects: `(E.astype(float64) @ R1).astype(float32)`.

Each role has its own NPU settings under the `shared_`, `expert_`, and `lm_head_` prefixes. Only
`core_mode="single"` is supported, and every role must target the same board. The roles are placed
round-robin over the devices that their fully qualified `target_cores` cover:

- `shared[layer]` runs on the `layer % n`-th device of `shared_target_cores`.
- `expert[layer][expert]` runs on the `expert % n`-th device of `expert_target_cores`.
- The `lm_head` runs on the single device of `lm_head_target_cores`.

Every MXQ on a device uses that role's cores on that device. Unprefixed settings such as `dev_no` are not
applied to the roles, because the roles need different core sets: an unprefixed `dev_no` would expand every
role to every core of the device. To move the release to other devices, override each role:

```python
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    trust_remote_code=True,
    shared_target_cores=["1:0:0", "2:0:0", "3:0:0"],
    expert_target_cores=[f"{dev}:{cluster}:{core}" for dev in (1, 2, 3) for cluster in (0, 1) for core in range(4)],
    lm_head_target_cores=["3:0:0"],
)
```

Releases ship the shared and expert MXQs packed: one uncompressed `mxq/block_{layer}.mxqpack` per layer that
holds the shared MXQ and then every expert MXQ, each starting on a 4 KiB boundary, plus `mxq/index.json` with
the byte size of every member. `config.json` points at the index through `moe_mxq_pack_index`. Packing keeps
the Hub repository at a few dozen files, so the download stays within the Hub API rate limit. A packed member
never exists as a regular file next to its pack. `qbruntime` opens MXQs only by path and re-reads them during
`launch()`, so each member is materialized right before `Model()` and released right after `launch()`:

- On Linux, the member is copied in the kernel (`os.sendfile`) into an anonymous `memfd`, which `qbruntime`
  opens as `/proc/self/fd/N`. The consumed range of the pack is dropped from the page cache.
- When `/proc/self/fd` paths are not usable (a sandbox without `/proc`), on Windows, and on other systems, the
  member is written to a short-lived temporary file that is deleted right after `launch()`. Linux uses the
  RAM-backed `/dev/shm`, and other systems use the standard temporary directory (`TMPDIR` / `TEMP`).
  `MBLT_MOE_MXQ_TMPDIR` overrides the directory.
- `MBLT_MOE_MXQ_MATERIALIZE` (`auto`, `memfd`, or `tempfile`) forces one method. `memfd` fails at load when
  `/proc/self/fd` is not usable.

Build a release with `scripts/pack_moe_mxq.py`. It packs the individual MXQs, verifies every member byte for
byte, and with `--config` writes `moe_mxq_pack_index` and `moe_shared_output_order` into the release
`config.json`. The script reads the output order from the MXQs themselves (created with `qbruntime.Model`,
without a launch), and `--manifest` cross-checks it against the compiler's `manifest.json`:

```bash
python scripts/pack_moe_mxq.py compile_out/mxq release/mxq --num-layers 48 --num-experts 128 \
    --manifest compile_out/mxq/manifest.json --config release/config.json
```

Without `moe_mxq_pack_index`, the `shared_mxq_path` and `expert_mxq_path` `str.format` templates (`{layer}`,
`{expert}`) name individual MXQ files, which is convenient for a local compile output.

`moe_shared_output_order` in `config.json` lists the role of each shared MXQ output (`residual`, `expert_in`,
`gate`). Its `"default"` entry applies to every layer that has no override keyed by the layer index. When the
field is missing, the backend identifies the gate by its `num_experts` channels and `expert_in` by its
quantization scale, which is the reciprocal of the expert input scale. The loader also cross-checks a
configured order against those scales and warns on a mismatch.

Prefill runs `npu_prefill_chunk_size` tokens per shared MXQ call, and the per-call override is honored. Only
the two most recently used chunk sizes keep their NPU buffers. A trailing partial chunk and every decode step
run one token at a time. A release whose last shared MXQ emits
only the last token (a last-only build) runs any chunk that keeps more than its last position through the
token path, with the same one-time warning as last-only LLM builds.

### KV caches

A `MobilintCache` holds one sequence's KV per row, and it can move. One process-wide table records which cache's
KV every NPU slot `(qbruntime.Model, cache_id)` currently holds; a slot's entry ends when its Model is disposed. Before an infer, the model makes the slots it uses hold
the right cache. If another cache is there, that cache's KV is first dumped to host memory, and the incoming cache's
KV is loaded back from host memory if it was moved out earlier. Everything stays in memory: no files are written.
A cache that keeps decoding on its own slot never dumps.

```python
a = MobilintCache(model.npu_backend.mxq_models)
b = MobilintCache(model.npu_backend.mxq_models)
model.generate(prompt_a, past_key_values=a, max_new_tokens=32)
model.generate(prompt_b, past_key_values=b, max_new_tokens=32)  # a is saved to host memory
model.generate(continuation_a, past_key_values=a, max_new_tokens=32)  # b is saved, a is loaded back
```

- `copy()` returns a snapshot. A resident cache saves its slot first, and the copy is loaded on its first use.
- `offload()` saves the cache to host memory now and frees its slots. `is_resident` reports whether every row is
  on the NPU, and `host_nbytes` how much host memory the cache holds.
- `discard()` drops the cache's KV instead: it frees the slots the cache holds without dumping them and resets the
  cache. Use it for a cache whose KV is no longer needed, such as an evicted prefix-cache entry, so the next cache
  bound to those slots does not save it first. Slots the cache does not hold keep their owner.
- Passing a cache to another instance of the same checkpoint moves it: it is dumped there and loaded here. Both
  instances must have the same slot topology (`N` Models x `K` cache slots each). The MXQs must also have the same
  KV layout (same compiled model, quantization, core mode and KV capacity); otherwise the move raises
  `MobilintCacheStateError`, and so does a move whose MXQ layout cannot be read.
- `MobilintCache(mxq_models, per_model_batch=K, slots=[(model_idx, cache_id), ...])` places row `i` on
  `slots[i]` instead of the default layout, which puts row `i` on `(i % N, i // N)` so a batch of `B` rows
  runs on `min(B, N)` Models (every Model once `B >= N`). A serving engine can then keep one cache per request
  on the slot it assigned. Slots must be distinct and inside `N x K`. The cache has `len(slots)` rows, cannot
  grow with `ensure_batch_size()`, and a single-row forward requires row 0 on slot `(0, 0)`.
- KV that was on the NPU when the backend was disposed is lost unless `dump_cache_memory()` saved it first. Using
  such a cache raises `MobilintCacheStateError` instead of loading stale bytes.
- `dump_cache_memory()` / `load_cache_memory()` keep their meaning: an explicit snapshot that `load_cache_memory()`
  restores, kept apart from the host copy used for moves. `fake_prefill()` caches are never moved or loaded.

This applies to the dense LLM, Qwen3-VL text, Mixture-of-Experts, EAGLE-3 and encoder-decoder (BLIP text) paths. A
`MobilintMixtureOfExpertsCache` binds all of its shared-MXQ layers together, and a `MobilintEagle3Cache` binds its
base and draft layers. When EAGLE-3 generation stops, the last accepted tokens are kept in
`MobilintEagle3Cache.unfed_tokens` and fed at the start of the next call.

Whisper and Qwen3-ASR beam caches (`MobilintBeamCache`, `MobilintWhisperCache`) keep no KV in host memory: they
record which token history the decoder slot holds and replay what is missing. They take part in the same owner table.
When another cache or a forward without a cache uses the decoder slot, or the cache moves to another instance, the
beam cache forgets that history and replays it from the start on its next forward. `offload()` frees the slot,
`discard()` frees it and resets the cache, `is_resident` reports whether the slot still holds the history, and
`host_nbytes` is always 0.

### LFM2-Audio

`mobilint-lfm2_audio` runs LiquidAI LFM2-Audio as three NPU graphs: the Conformer encoder, the LFM2 backbone and the
depthformer, with the token embeddings, the tied text head and the codebook heads on the host. The model folder holds
one `.mxq` per graph, `model.safetensors` with the host weights, and the usual tokenizer and processor files.

Speech recognition uses the standard ASR pipeline or `generate()`. `MobilintLfm2AudioProcessor` builds the chat prompt
around an audio placeholder token when `text` is omitted; beam search is replaced by greedy decoding because the model
decodes one sequence at a time.

```python
import transformers_mblt
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

transformers_mblt.register()
pipe = pipeline("automatic-speech-recognition", model="mobilint/LFM2-Audio-1.5B", device="cpu")
print(pipe({"raw": waveform, "sampling_rate": 16000})["text"])

processor = AutoProcessor.from_pretrained("mobilint/LFM2-Audio-1.5B")
model = AutoModelForSpeechSeq2Seq.from_pretrained("mobilint/LFM2-Audio-1.5B")
inputs = processor(audio=waveform, sampling_rate=16000)
tokens = model.generate(**inputs, max_new_tokens=256)
print(processor.decode(tokens[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

Only sequential generation from audio to text (speech recognition) is supported. `generate_interleaved(...)` exists and
returns `{"text_ids": (1, tokens), "audio_codes": (codebooks, frames)}` (Mimi codec tokens), but speech output is
not validated on NPU builds: the decoded audio of the Aries-RB build is not intelligible and a TTS run does not reach
the end-of-audio code. When `generate()` receives only `input_features` (the pipeline path), audio longer
than the encoder window (10 s) is transcribed window by window and the tokens are joined; a prompt built by the
processor for such a clip concatenates the windows' embeddings into one sequence instead.

### D1 decision model

`mobilint-d1` runs LiquidAI's [d1-3B](https://huggingface.co/LiquidAI/d1-3B) decision model. A decision reads a state
(text, JSON, pictures, or pictures alone) and named questions and returns calibrated, typed answers in one forward pass
with no generated tokens. The LFM2 text graph runs on the NPU and maps input embeddings to the final hidden state; the
vision graph (vision tower and projector) runs on the NPU too and turns each picture into image-token features. The
token embedding lookup, the picture preprocessing and the answer readout run on the host: each option is scored with
the tied head rows of its tokens, and the answer is a softmax over the options. The model folder holds the two `.mxq`
files (`d1-3B.mxq`, `d1-3B-vision.mxq`), `model.safetensors` with the embedding table, the tokenizer, and the
checkpoint's unmodified `prompt.py` and `LICENSE`.

The prompt format, the question classes, and the option readout are the checkpoint's own `prompt.py`. The model
imports it from the model folder (or, for a Hub id, from the repository snapshot, also under `trust_remote_code=True`)
on first use; `transformers-mblt` holds only the glue that calls it, so the prompt matches upstream token for token.

`MobilintD1Model` has the upstream System One API and returns the same shapes:

- `system_one(state, questions, images=None)` takes named questions (and a list of pictures) and returns
  `{"answers": {name: answer}, "usage": {"input_tokens": n, "output_tokens": 0}}`.
- `system_one_batch([(state, questions[, images]), ...])` returns one such response per request.
- `probabilities(state, questions, images=None)` and `probabilities_batch(requests)` return each question's
  distribution over its options, in question order (`[P(yes), P(no)]` for a `noul`).
- `render(state, question)` returns the prompt text, and `tokens(state, questions)` the longest prompt in tokens.
- `model.calibration = obj` applies upstream's calibration hook (`obj.apply(question, scores)` on the options'
  log-probabilities), as upstream's `calibration=` argument does.

Not provided: upstream's `plan_batches` / `token_budget` and `compile` options, which tune its GPU batching.

A state is a string, any JSON value, or `None`. Questions follow the Decision Index schema: `noul` (yes or no),
`choice` (`criteria` maps names to descriptions), and `score` (2 to 10 levels, lowest first).

```python
import transformers_mblt
from transformers import AutoModel

transformers_mblt.register()
model = AutoModel.from_pretrained("mobilint/d1-3B")
questions = {
    "refund": {"type": "noul", "instructions": "Is the customer asking for a refund?"},
    "team": {
        "type": "choice",
        "instructions": "Which team should handle this?",
        "criteria": {"billing": "Charges, refunds, invoices", "technical": "App or site faults"},
    },
    "urgency": {"type": "score", "instructions": "How urgent is this?", "criteria": ["Can wait", "Today", "Now"]},
}
print(model.system_one("I was charged twice this month, please refund one of them.", questions))
print(model.system_one(None, {"person": {"type": "noul", "instructions": "Is there a person in the picture?"}},
                       images=["photo.jpg"]))
model.dispose()
```

Pictures are `PIL.Image` objects, file paths, or uint8 arrays. Each is letterboxed on the host into one 512x512 square
(bicubic, aspect kept, centred on black, normalized to [-1, 1]) and read as 256 image tokens, which open the user turn
as the checkpoint's chat template places them. For a 512x512 picture the pixels and tokens equal upstream's processor;
a larger picture is not split into tiles as upstream's processor does, so it is read at 512x512. The vision MXQ runs in
the text MXQ's core mode. A model folder without a vision MXQ (no `vision_mxq_path` in its config) is text-only and
raises `NotImplementedError` for pictures.

Questions take upstream's Decision Index form: a missing or unknown `type` is a `choice` question, and a request
without questions answers nothing and runs nothing on the NPU (its usage still counts the state's tokens), as upstream.

Several questions on one state share one prefill of the state; each question then continues from it. The last state
stays on the device, so a later call on the same state (and the same pictures) prefills only its questions; `reset_context()`, `launch()`,
`dispose()`, and a plain `forward()` forget it. The device holds one state at a time, so a lock serializes requests:
calls from several threads are safe and run one after another.

A prompt (state, pictures and question) may use
the KV capacity the MXQ reports (16,382 tokens for the 16K Aries build); a longer prompt raises `ValueError`.
A prefill call takes longer the deeper it starts in the KV. On Aries a 2K call starting at 12K tokens takes about
13.6 s in `single`, 11.6 s in `global4` and 5.9 s in `global8`, so in `single` and `global4` a prompt past about 8K
tokens needs a longer watchdog than qbruntime's default 10 s (`QBRUNTIME_NPU_TIMEOUT_MS=30000`). Prefill runs in
infer calls of at most `npu_prefill_chunk_size` tokens (2,048), except that in `global4` and `global8` no call has a
length of 0 or 63 modulo 64, because LFM2 hybrid graphs hang the NPU there: those modes prefill in calls of at most
2,046 tokens. The Aries build's two MXQs are compiled with inference scheme `all`: its config selects `global8`, and
`core_mode="global4"` or `core_mode="single"` (with `target_clusters` / `target_cores`) load the same MXQs.

`scripts/build_d1_hf_package.py` assembles the model folder from a compiled D1 package (`model.yaml` with
`kind: decision`, `model.mxq`, `token_table.npy`, the tokenizer, and `prompt.py`) and the vision MXQ with its layout
(`--vision-mxq`, `--vision-layout`). It reads the KV capacity from the text MXQ through qbruntime (without
launching it) and writes the whole model card;
the measured sections (quantization, calibration sources, fidelity) come from a JSON file passed as `--card-facts`.

The base model is licensed under the LFM Open License v1.0, which limits commercial use by organizations with annual
revenue of USD 10 million or more. The model repository ships that license.

### Embedders and rerankers

`MobilintBertEmbeddingModel` (`model_type` `mobilint-bert-embedding`, `AutoModel`) runs BERT sentence embedders such
as multilingual E5, and `MobilintXLMRobertaForSequenceClassification` (`mobilint-xlm-roberta`,
`AutoModelForSequenceClassification`) runs XLM-RoBERTa cross-encoders such as the BGE rerankers. Their MXQs hold the
encoder body (and the reranker's classification head) and take the embedding-layer output of one sequence with a
dynamic length and no attention mask. The embedding lookup runs on the host, and each sequence of a batch runs on its
own without its padding, so position ids restart per sequence as upstream's do and padding on either side never
reaches the attention.

```python
import torch
import transformers_mblt
from transformers import AutoModel, AutoTokenizer

transformers_mblt.register()
tokenizer = AutoTokenizer.from_pretrained("mobilint/multilingual-e5-small-ko-v2")
model = AutoModel.from_pretrained("mobilint/multilingual-e5-small-ko-v2")
batch = tokenizer(["query: ...", "passage: ..."], padding=True, return_tensors="pt")
hidden = model(**batch).last_hidden_state  # zeros at padded positions
mask = batch["attention_mask"].unsqueeze(-1).float()
embeddings = torch.nn.functional.normalize((hidden * mask).sum(1) / mask.sum(1), dim=-1)
```

The reranker returns `logits` of shape `(batch, num_labels)`; for a BGE reranker, `sigmoid(logits[:, 0])` is the
relevance of each (query, passage) pair. A sequence may hold up to `model.max_length` tokens: the position table,
capped by the MXQ's input width. `labels`, `inputs_embeds` and `position_ids` are not supported.

`scripts/build_encoder_hf_package.py --kind embedder|reranker` assembles the Hub folder from the compiled MXQ (with
its `<mxq>.config.json` compile record) and a local snapshot of the base model: the config, the embedding-layer
weights, the tokenizer files, the proxy and the model card (measured sections from `--card-facts`). The MXQ is for
`aries-rb` by default; `--target-device regulus-rb-usb` takes a single-scheme MXQ for a REGULUS USB board and writes
`core_mode: single`. The card's licence comes from the snapshot's model card, or `--license`. The output folder
must be empty, so no file of an earlier build is uploaded with it.

### Qwen3.5

Requires Transformers 5.2 or later and qbruntime 1.6.0 or later.

| Release | Auto class | MXQs |
| --- | --- | --- |
| Text only | `AutoModelForCausalLM` | language |
| Static vision-language | `AutoModelForImageTextToText` | language, vision |

The language MXQ holds prefill and decode in one file and keeps the Gated DeltaNet recurrent state on the device, so
beam search, assistant models and cropping a cache are not supported.

A static vision-language release is compiled for one image size and one prompt layout, recorded in `config.json`
(`static_image_size`, `static_image_token_offset`, `static_image_token_length`). Each prompt must start with exactly
one image; the processor resizes it to `static_image_size`. Video, several images, a system prompt, text before the
image and text-only prompts are rejected; use the text-only release for text. Dynamic releases are not supported yet.

For a raw-vision MXQ paired with an offline-rotated FP32 text table, the temporary opt-in
`vision_output_r1_path` (`vision_config.output_r1_path`) selects a data-only finite float64 `.npy` matrix of shape
`(out_hidden_size, out_hidden_size)`. Its path is absolute or relative to the same Model snapshot/revision.
Each image's MXQ output alone is transformed once on CPU as FP64 `V @ R` → FP32. Text lookup and decoder inputs
are not rotated. Leave this field unset for a vision MXQ already folded into the text table's basis, to avoid
rotating its output twice. Keep the packaged text table and its loading dtype FP32.

### Gemma 4

`MobilintGemma4ForCausalLM` (`model_type` `mobilint-gemma4_text`, `AutoModelForCausalLM`) runs the Gemma 4 language
model, such as `google/gemma-4-E2B-it`, for text generation. It needs a Transformers release that ships
`transformers.models.gemma4` (tested with 5.16.1). Image and audio inputs are not supported yet.

The language MXQ (qbcompiler `--part language`, `<model>_language.mxq`) holds the decoder and the LM head. The host
looks up two tables from `model.safetensors`, stored under the upstream names and already multiplied by upstream's
scales, the way other releases fold a rotation into their tables:

| Weight | Shape | Stored as | MXQ input |
| --- | --- | --- | --- |
| `model.embed_tokens.weight` | `vocab_size x hidden_size` | upstream rows times `sqrt(hidden_size)` | `(1, S, hidden_size)` |
| `model.embed_tokens_per_layer.weight` | `vocab_size_per_layer_input x (num_hidden_layers * hidden_size_per_layer_input)` | upstream rows times `sqrt(hidden_size_per_layer_input)` | `(num_hidden_layers, S, hidden_size_per_layer_input)` |

Only the layer-major per-layer input above (qbcompiler's default) is supported; launching an MXQ with other inputs,
such as `--ple-layout stock`'s `(1, S, num_hidden_layers * hidden_size_per_layer_input)`, raises `ValueError`. The
per-layer table of E2B is 4.7 GB in bfloat16, so keep `"dtype": "bfloat16"` in `config.json`.

The MXQ returns raw logits; `final_logit_softcapping` from `config.json` is applied on the host. `forward` takes
`input_ids`, or `inputs_embeds` together with `per_layer_inputs` (`model.embed_input_ids(ids)` and
`model.get_per_layer_inputs(ids)` return both). Unlike upstream, `inputs_embeds` alone is rejected. `position_ids` is
ignored, because RoPE is inside the MXQ. Both inputs go through the shared `llm_forward`, like other decoders: with
`max_batch_size` 1 a padded `attention_mask` raises `ValueError`, so pass unpadded prompts there.

NPU runs cover a Gemma 4 E2B language MXQ in `single`, `global4` and `global8` core modes. That MXQ has no batch axis,
so `max_batch_size=N` loads it `N` times and runs one sequence on each copy. That MXQ is MXQv8, which qbruntime
1.5.0 cannot load (`No matching MXQ version`); it needs a newer qbruntime.

### DFlash speculative decoding (Qwen3.5)

`MobilintQwen3_5DFlashForCausalLM` (`model_type` `mobilint-qwen3_5-dflash`, `AutoModelForCausalLM`) pairs a Qwen3.5
target MXQ with a [DFlash](https://github.com/z-lab/dflash) block-draft MXQ and loads like the other Hub models in the
Quick Start. Each round the draft proposes 15 tokens in one call from eight target layers' outputs, and the target
verifies them in one call and replays its Gated DeltaNet state to the accepted length.

`generate` runs batch size 1 without padding. Greedy decoding keeps only tokens that are the target's argmax, taken on
the int8 logits without dequantizing them; the NPU's logits for a position can move by one int8 step with its place
in a verification call, so near-ties may resolve differently from a token-by-token run. `do_sample=True` applies
`temperature`, `top_k` and `top_p` and accepts proposals by speculative sampling, so the output follows the target's
sampling distribution; with `top_k` it finds the top-k on the int8 values and dequantizes only those tokens. Any other setting raises `NotImplementedError`, whether passed to `generate` or set
in `generation_config`: beam search, `assistant_model`, custom `logits_processor` or `stopping_criteria`,
`min_new_tokens`, `suppress_tokens`, `repetition_penalty` and unknown keyword arguments. A `streamer` receives each
round's tokens, and `model.last_dflash_stats` reports the rounds and tokens per round of the last call.
The prompt plus `max_new_tokens` plus 16 must fit `npu_max_cache` (4,093 for the 9B build). The target and draft
backends take the EAGLE-3 `base_` and `draft_` prefixes; unprefixed NPU keyword arguments apply to both.
`scripts/build_dflash_hf_package.py` assembles a Hub folder from a compiled package and the upstream snapshots.

## Host-Side Sampling

With `do_sample=True` and both `top_k` and `top_p` set (Qwen3 ships `temperature=0.6, top_k=20, top_p=0.95`),
Hugging Face sorts the whole vocabulary for top-p and draws with `torch.multinomial` over all of it on every decode
step. The Mobilint generation classes do both on the top-k slice instead:

- the `TopKLogitsWarper` → `TopPLogitsWarper` pair becomes one `MobilintTopKTopPLogitsWarper` that returns the same
  processed scores, and
- when that warper is the last processor and `output_scores` is not requested, the token is drawn on the slice
  (`MobilintTopKTopPSampler`) and the step selects it greedily.

Entries tied with the k-th logit stay in the slice, as `TopKLogitsWarper` keeps them; NPU logits have such ties on
most steps. Two things differ from upstream Transformers:

- When equal logits straddle the top-p cutoff, top-p keeps only some of them. Upstream, which ones depends on
  `torch.sort`'s unstable order over the vocabulary; here higher token ids survive. The number of survivors and their
  probabilities are the same; which of the equal-logit tokens get them can differ, which coarse NPU logits make
  common.
- The top-p softmax sums over the slice rather than the whole vocabulary, so a cumulative probability within float
  rounding of `1 - top_p` can land on the other side of the cutoff. That changes which entries survive there, possibly
  several when equal small probabilities sit at the cutoff.
- The random stream differs, so a seeded run draws different tokens. Qwen3-0.6B on ARIES (global8, 200 tokens) decodes at 34.9 tok/s this way, against 24.2
tok/s with the upstream processors and 38.3 tok/s greedy. Set `MBLT_FUSED_TOPK_TOPP=0` to use the upstream
processors and draw.

EAGLE-3 generation has its own sampling path, unaffected by `MBLT_FUSED_TOPK_TOPP`. With Temperature, TopK and optionally TopP in HF order, it takes the
softmax and the draw over the TopK support (ties at the k-th logit included) rather than the whole vocabulary, and
the random stream differs. TopP on that support has the same two differences as the fused path above: ties at the
cutoff keep higher token ids, and float rounding near `1 - top_p` can move the cutoff. During each NPU call the calling thread polls instead of
blocking, so its core stays clocked up for the host work that follows. `MBLT_EAGLE3_KEEP_CPU_AWAKE=auto` (default)
does this only while the 1-minute load average is below a quarter of the CPUs, and never on Windows, which has no
load average; `1` always, `0` never. The recorded NPU time covers the `infer` call only, not the thread hand-off.

## Host CPU Threads

PyTorch sizes its CPU thread pool from the cores the process can see. When several processes drive NPUs from one
host, for example one serving engine per card, each starts a full-size pool and they compete for the same cores. A
process can size its pool for its share of the host instead:

```python
from transformers_mblt.utils import apply_host_thread_defaults, recommended_host_threads

recommended_host_threads(n_engines_on_host=3)  # 5 on a 16-CPU reservation
apply_host_thread_defaults(n_engines_on_host=3)  # torch.set_num_threads(5); None if the env sets it
```

`recommended_host_threads` divides the CPUs available to the process (its affinity mask, lowered to the tightest cgroup
CPU quota on the process's own cgroup or any of its ancestors) evenly among the engines and clamps the share to
2–8 threads (`min_threads`, `max_threads`).
`apply_host_thread_defaults` lowers torch's pool to that value with `torch.set_num_threads` (it never raises it above
torch's default, which counts physical cores), unless `OMP_NUM_THREADS` or
`MKL_NUM_THREADS` is set, in which case it leaves torch alone and returns `None`. Call it once per process before the
first torch CPU work.

The bounds come from a serving measurement on Qwen3-0.6B (runtime batch 16, three single-ARIES cards, one engine per
card). On a 16-core reservation shared with the load clients, three engines with default threads reached 194–216
tok/s in total and saturated the reservation; with two threads per engine they reached 557–580 tok/s. One engine at
concurrency 16 used 2.8–2.9 cores with default threads and 0.9 core with two, at the same throughput. The cost of
fewer threads is host-side sampling: 48 rows took 9.5 ms with two threads instead of 1.6 ms, against a decode step of
about 80–110 ms, so the cap keeps some threads for large batches on one engine. These numbers depend on the host and
model; set `OMP_NUM_THREADS` to override them.

## Listing Available Models

**transformers-mblt** offers a function to list all available models. You can use the following code snippet to list the models for a specific task (e.g., `text-generation`, `automatic-speech-recognition`, etc.):

```python
from pprint import pprint
from transformers_mblt import list_models

available_models = list_models()
pprint(available_models)
```

The same listing is available from the CLI: `transformers-mblt list [--task text-generation] [--json]`.

It will search online to look up available models. When the Hub is unreachable, it falls back to the models cached in the
current environment and prints the Hub error on stderr.

## Keyword Parameters

When loading models with `from_pretrained`, you can pass extra keyword parameters to customize runtime behavior.
For `pipeline(...)`, pass them via `model_kwargs={...}`.

### NPU settings

These are custom keyword parameters for Mobilint NPU execution (the compiled model is stored in an `*.mxq` file).

- `target_device` (`str`)

  Selects the Mobilint NPU board that the runtime opens. Supported values are `aries-rb`, `regulus-ra`, `regulus-rb`, `regulus-ra-usb`, and `regulus-rb-usb`; the legacy identifiers `aries` and `regulus` remain accepted and are normalized to `aries-rb` and `regulus-ra`. When omitted, the value ships with the model's `config.json`; loaders default to `aries-rb` if the config does not declare one. The board choice also constrains `core_mode` / `target_cores` / `target_clusters` (see below): every Regulus variant exposes a single cluster with a single core (`d:0:0`), so only `single` and `auto` core modes are valid and multi-core / cluster options apply to `aries-rb` only.

  Requires `mblt-npu-python>=0.1.0` (which pulls `mobilint-qb-runtime>=1.4.0`) for the USB variants and the board-aware runtime dispatch.

- `mxq_path` (`str`)

  Overrides which `*.mxq` file to load.
  You can pass either a local path or a path within the Hugging Face repository.
  Resolution order is:
  1) If `mxq_path` exists on disk (relative or absolute), it is used as-is.
  2) If `name_or_path` is a local directory, `os.path.join(name_or_path, mxq_path)` is tried.
  3) Otherwise, the loader tries to download `mxq_path` from the Hugging Face Hub (preferring the current `revision`), with fallbacks:
     - retry without `revision`
     - try to reuse a cached `*.mxq` from the local HF cache
     - finally, pick a best-effort `*.mxq` candidate from the repo if the exact path is not found

- `max_batch_size` (`int`)

  Sequences one model serves at once. For an LLM MXQ (one with KV cache layers) the first load reads the MXQ's
  compiled batch size `K` (the cache `num_batches`; `16` for a Batch16 release, `1` otherwise) and uses it in place of
  the `config.json` value. A value passed to `from_pretrained` (or as `text_max_batch_size`, `base_max_batch_size`,
  and so on) must be at most `K`, which loads one copy of the MXQ, or a multiple of `K`, which loads
  `max_batch_size / K` copies (spread over a `dev_no` list). On a non-batch MXQ (`K == 1`) the plain LLMs (Llama,
  Qwen2, Qwen3, EXAONE, EXAONE 4.0, Cohere2, Gemma 4) load one copy per sequence, and each copy runs its sequence
  alone; other decoders need a batch-compiled MXQ for more than `1`. Decoders that run on one MXQ (the Whisper and
  Qwen3-ASR decoders with their beam-search cache, the BLIP text decoder, and the LFM2-Audio backbone) accept at most
  `K`.

  Only a keyword argument counts as passed: a value set on a config object (`config.max_batch_size = 32`) or saved
  into `config.json` by `save_pretrained` is replaced by `K` like any `config.json` value. MXQs without KV cache
  layers, such as vision encoders, take the value as given and load that many copies. Loading more than one copy
  reads the MXQ once more, because the first load (one copy) finds `K`.

- `core_mode` (`str`)

  Selects how the NPU runtime schedules work across cores/clusters.
  Supported values:
  - `auto`: let qb Runtime select the core mode for each layer (for MXQs compiled with qb Compiler 1.3 or newer)
  - `single`: run on specific cores (use `target_cores`)
  - `multi`: run on one or more clusters (use `target_clusters`)
  - `global4`: global scheduling across 4 cores (use `target_clusters`)
  - `global8`: global scheduling across all cores (requires all clusters)

  Note: the effective/valid core mode depends on how the `*.mxq` was compiled. Some compiled models can reuse the same `*.mxq` file across `single`, `global4`, and `global8`, while newer MXQs can use `auto` to select among those modes per layer. `auto` requires qb Compiler 1.3 or newer and qb Runtime 1.4 or newer.
  For direct inference, a missing config value falls back to `auto`; benchmark entry points may use their documented suite-specific defaults. Regulus variants (`regulus-ra`, `regulus-rb`, `regulus-ra-usb`, `regulus-rb-usb`) expose only one cluster and one core, so only `single` and `auto` are valid on those boards; `multi`, `global4`, and `global8` apply to `aries-rb` only.

- `target_cores` (`list[str]`)

  Used only when `core_mode="single"`. Each entry must be in the form `"cluster:core"` on `aries-rb`, or `"0:0"` on every Regulus variant (single-core topology).
  - `cluster`: `0` or `1` on `aries-rb`; `0` on Regulus
  - `core`: `0`, `1`, `2`, or `3` on `aries-rb`; `0` on Regulus

  Example (Aries): `target_cores=["0:0", "0:1"]`
  Example (Regulus): `target_cores=["0:0"]`

- `target_clusters` (`list[int]`)

  Used when `core_mode` is `multi`, `global4`, or `global8`; therefore Aries-only.
  Each entry is a cluster index (`0` or `1`).
  - For `global8`, all clusters must be included (e.g. `target_clusters=[0, 1]`).

  Example: `target_clusters=[0]`

#### Choosing a model per thread

A backend loaded with several models (a `dev_no` list, or `max_batch_size` above the compiled batch) keeps them in
`npu_backend.mxq_models`. The text path spreads batch rows over them, but code that runs one infer per input, such as
the Qwen3-VL vision encoder, reaches the NPU through `get_mxq_model()` and uses the first model. Inside
`use_mxq_model(index)`, `get_mxq_model()` returns `mxq_models[index]` on the calling thread only, so several threads
can encode on different cards at once:

```python
from concurrent.futures import ThreadPoolExecutor

visual = model.model.visual  # loaded with vision_dev_no=[0, 1] and vision_max_batch_size=2


def encode(index, pixel_values, grid_thw):
    with visual.use_mxq_model(index):
        return visual(pixel_values, grid_thw)


with ThreadPoolExecutor(2) as pool:
    outputs = list(pool.map(encode, [0, 1], [pixels_a, pixels_b], [grid_a, grid_b]))
```

Other threads, and the calling thread after the block, keep the first model. An index outside `mxq_models` raises
`IndexError`.

`mxq_forward()` and the vision encoders of Qwen2-VL, Qwen3-VL, Qwen3.5, BLIP and SigLIP reach the NPU through
`get_mxq_model()`, so they follow `use_mxq_model()`. New model code must do the same: `self.get_mxq_model().infer(...)`,
not `npu_backend.mxq_models[0].infer(...)`. `tests/test_use_mxq_model.py` fails on a call that bypasses it, unless the
call is listed there with the reason it must stay on the first model (Sarashina's single-slot decoder, for example).

#### Prefixes for multi-backend models

Some architectures have multiple `mxq` files (e.g. encoder-decoder models, or vision-language models with separate text/vision backends). In that case, you can target a specific sub-module by prefixing the parameter name:

- Encoder/decoder prefixes:
  - `encoder_...` and `decoder_...` variants of the NPU settings above, e.g. `encoder_mxq_path`, `decoder_core_mode`, `encoder_target_cores`, `decoder_target_clusters`, etc.

- Text/vision prefixes:
  - `text_...` and `vision_...` variants of the NPU settings above, e.g. `text_mxq_path`, `vision_core_mode`, `text_target_cores`, `vision_target_clusters`, etc.

- Mixture-of-Experts prefixes:
  - `shared_...`, `expert_...`, and `lm_head_...` variants, e.g. `expert_target_cores`, `lm_head_target_cores`. Unprefixed NPU settings are not applied to these roles; see [Mixture-of-Experts release contract](#mixture-of-experts-release-contract).

- LFM2-Audio prefixes:
  - `encoder_...` (Conformer encoder), `decoder_...` (LFM2 backbone) and `depthformer_...` (audio head) variants of the
    NPU settings above, e.g. `depthformer_target_cores`.

For example, you can override only the encoder `mxq` file:

```python
from transformers import AutoModel

model = AutoModel.from_pretrained(
    model_id,
    trust_remote_code=True,
    encoder_mxq_path="/path/to/encoder.mxq",
)
```

For vision-language models, you can override only the vision `mxq` file:

```python
from transformers import AutoModel

model = AutoModel.from_pretrained(
    model_id,
    trust_remote_code=True,
    vision_mxq_path="/path/to/vision.mxq",
)
```

#### revision

Our quantized models are uploaded on HuggingFace Hub.
The repositories on HuggingFace Hub work like a git repository, so they can have multiple branches.
We provide multiple quantized variants of a single original model via these branches (revisions).

We use the following revision labels for quantized variants:

- `W8`: all weights are quantized to INT8.
- `W4`: all weights are quantized to INT4.
- `W4V8`: in the attention QKV matrices, the Value (V) matrix is INT8, and the rest are INT4.

Currently, we only upload `W8` and `W4V8` variants.
The default `main` branch may differ by model (some models are fine with `W4V8`, others are not).
If you prefer inference speed over quality, use `W4V8`. If you need higher accuracy, use `W8`.

#### embedding_weight

If you have your own quantized model from our `qbcompiler`, you may have used rotated embedding options.
To make it easier to test custom compiled models, we support overriding the input embedding weights.

- `embedding_weight` (`str`)

  Path to a PyTorch checkpoint file loadable via `torch.load` (commonly `*.pt` or `*.pth`).
  The file can contain:
  - a `torch.Tensor` with shape `[vocab_size, hidden_size]`, or
  - a `dict` (e.g. `state_dict`) containing a `"weight"` entry, or (as a fallback) any single tensor value.

  The tensor must match the model's input-embedding shape exactly; otherwise, loading will fail.
  The weights are copied into `model.get_input_embeddings().weight` (device/dtype are preserved).

#### Offline INT8 token embeddings

From the repository root, convert a local release into a **new** directory, then pass that directory to
`from_pretrained` as usual:

```bash
python -m scripts.quantize_embeddings ./Qwen3-0.6B ./Qwen3-0.6B-int8
```

The source must contain a single floating-point embedding tensor in `model.safetensors` (F32, F16 or BF16), a
`config.json` and the referenced MXQ. The converter uses the stored values widened to FP32. It preserves the
weight key, writes signed INT8 rows, and records the MXQ input scales and zero points in
`mblt_embedding_quantization`. It hard-links the MXQ when possible (treat both links as read-only), otherwise
copies it. Keep the original release: conversion is lossy. Verify generation against the original on your target;
rounding follows the AVX2 fused multiply-add path tested with qb Runtime 1.6.0 and can differ on other hosts.

Supported wrappers: Qwen3, Qwen2, Llama, EXAONE, EXAONE 4 and Cohere2 text decoders with one sequence, one MXQ
variant, one dynamic-width input and native signed INT8 support. Batch, multimodal releases and `embedding_weight`
overrides are not supported. The loader checks quantization against the selected MXQ before launch. Lookups return
INT8 rows; the model and final logits remain FP32. Explicit floating-point `inputs_embeds` use ordinary runtime
scaling. This saves 75% of the **table** bytes versus FP32, not 75% of total model memory.

#### npu_prefill_chunk_size

- `npu_prefill_chunk_size` (`int`)

  Overrides the prefill chunk size used by Mobilint text-generation backends.
  If omitted or set to `None`, the runtime reads `npu_prefill_chunk_size` from the model's `config.json`
  using the current `core_mode` as the lookup key. For `core_mode="auto"`, older mappings without an
  `auto` entry reuse the tuned `single` value; an explicit `auto` entry takes precedence. If the config
  is missing or invalid, it falls back to `128`.

  EAGLE-3 models use the same field and the same resolution; the base and draft backends each look it
  up with their own `core_mode`, so one per-core-mode mapping can serve a `global4` base and a `single`
  draft. The former `eagle3_npu_chunk_size` field is no longer read.

For a single sequence of floating-point embeddings split into multiple CPU-side chunks, the shared decoder can
prepare the next chunk in a second host buffer while the NPU processes the current one. Plain causal LMs look up
only the current and next chunks. Vision-language models can use already merged embeddings. The decoder
starts one worker on its first eligible prefill, reuses it across prompts and shuts it down on `dispose()`. Only
host preparation runs on that worker; buffers belong to one forward call. Inference and KV updates stay in order.
The LM head still runs and writes its buffer for each chunk; the host unpacks only the last
logits. This requires a single-variant MXQ with dynamic-width HWC inputs and one fixed last-token output. Batch,
single-chunk and multi-position logits requests use the normal path. Set `MBLT_PIPELINE_PREFILL=0` to compare with
serial execution. In pipeline mode, NPU timing counts `infer_buffer` calls, not concurrent CPU preparation; compare
wall-clock TTFT and prefill TPS across modes.

Signed INT8 rows always use serial chunked `infer_to_float`, regardless of `MBLT_PIPELINE_PREFILL`. Lookup runs
once for the prompt. Reposition stays inside inference, so a worker could only overlap lookup; this did not improve
TTFT on Qwen3-0.6B on ARIES. An omitted or all-ones single-row attention mask is supported, not padding or batches.

#### EAGLE-3 tree settings

- `num_assistant_tokens`, `eagle3_tree_depth`, `eagle3_tree_top_k` (`int`)

  Draft-tree budget (tokens verified per round, root included; must be `>= 2`), expansion depth, and
  per-level fan-out (both `>= 1`); out-of-range values raise `ValueError`.
  Each `generate` call takes the explicit keyword argument first, then the same-named
  `generation_config.json` field. `eagle3_tree_depth` / `eagle3_tree_top_k` additionally fall back to
  the legacy `config.json` fields of older releases.

### EAGLE-3 generate compatibility policy

For Mobilint EAGLE-3 models, the draft backend is intentionally lightweight and
uses a single-block draft architecture (for example, a draft distilled from the
original model or a Llama-family 1-block draft), rather than the full base-model stack.

`MobilintEagle3GenerationMixin.generate(...)` follows an explicit compatibility policy for unsupported Hugging Face
generation options.

|Category|Arguments|Behavior|
|---|---|---|
|Ignored with warning|`attention_mask`, `min_new_tokens`, `pad_token_id`, `cache_position`, unknown `**kwargs`|The call continues and emits a warning message for each argument.|
|Hard error (`NotImplementedError`)|`num_beams != 1`, `assistant_model`, `use_cache=False`, custom `logits_processor`, `negative_prompt_ids`, `negative_prompt_attention_mask`|The call fails immediately to prevent ambiguous runtime behavior.|

Examples:

```python
# Warning-only path (continues)
outputs = model.generate(
    input_ids,
    attention_mask=mask,
    min_new_tokens=1,
)

# Hard-error path (fails fast)
outputs = model.generate(
    input_ids,
    num_beams=4,
)
```

### Running EAGLE-3 one round at a time

A serving engine that interleaves requests drives the rounds itself instead of calling `generate()`. Each request keeps
its own `MobilintEagle3Cache`, which holds the request's KV and its draft tree between rounds; rounds of different
caches can interleave on the same model.

```python
from transformers_mblt.utils.cache_utils import MobilintEagle3Cache
from transformers_mblt.utils.eagle3.decoding import prepare_logits_processor

model.configure_eagle3_tree()  # tree size from generation_config.json, as generate() resolves it
cache = MobilintEagle3Cache(*model.get_cache_mxq_models())
cache.reset()
logits_processor = None  # greedy; or prepare_logits_processor(temperature=0.7, top_p=0.9, top_k=50)

eos_token_id = model.generation_config.eos_token_id  # None never stops at EOS

root = model.eagle3_prefill(input_ids, cache, logits_processor=logits_processor, max_new_tokens=max_new_tokens)
tokens = [int(root)]
while len(tokens) < max_new_tokens:
    step = model.eagle3_decode_step(
        cache,
        logits_processor=logits_processor,
        max_new_tokens=max_new_tokens - len(tokens) + 1,
        eos_token_id=eos_token_id,
    )
    tokens += step.tokens[0, 1:].tolist()  # step.tokens[0, 0] is the root returned last time
    if step.stopped:
        break
    tokens.append(int(step.next_token))
```

`eagle3_prefill` returns the root of the first draft tree: the next token, sampled from the prompt's last logits.
Each `eagle3_decode_step` returns an `Eagle3DecodeStep`: `tokens` is the round's root followed by the accepted draft
tokens, and `next_token` is the root of the next tree, sampled from the base logits after them. `max_new_tokens` caps
`tokens`, counting the root; a round that reaches it, or `eos_token_id`, returns `next_token=None` and keeps its
accepted tokens in `unfed_tokens`. A cache that stops between rounds (here, when `next_token` fills the budget) has
not fed its last accepted tokens and `next_token` yet. The next `eagle3_prefill` or `generate()` on it feeds them
before its own input, so a delta-only next turn continues the conversation. `generate()` runs the same rounds.

### Original Keyword Parameters from `transformers`

The parameters below follow the standard `transformers` semantics. For Mobilint quantized `*.mxq` models, they only affect the non-NPU parts of the model (typically CPU-side layers such as embeddings). NPU execution always runs on Mobilint NPUs.

- `device`

    Sets the device for CPU-side layers.
    We recommend the default `cpu`, because `qbruntime` expects inputs from host memory. Moving CPU-side layers to GPU can introduce extra host↔device copies, so you should trade off compute speed vs. data transfer overhead.

- `device_map`

    Like `device`, but more granular: it assigns devices per submodule for CPU-side layers.
    It does not affect `*.mxq` execution, and we generally recommend not using it unless you have a specific reason.

- `trust_remote_code`

    Required when loading through the Hub proxy: the `auto_map` proxy code in each `mobilint/*` repository is loaded as remote code from the Hugging Face Hub.
    In that mode, pass it to every relevant loader call, including `AutoTokenizer.from_pretrained(...)`, `AutoProcessor.from_pretrained(...)`, `AutoConfig.from_pretrained(...)`, `AutoModel.from_pretrained(...)`, and `pipeline(...)`.
    This lets you use the standard `transformers` auto classes while loading Mobilint-specific implementations.

    Not required after `transformers_mblt.register()`: the `mobilint-*` model types then resolve to the installed package, so you can leave `trust_remote_code` unset (or `False`) and no Hub remote code runs.

- `dtype`

    Sets the dtype (e.g. `float32`, `bfloat16`) for CPU-side layers.
    It does not affect `*.mxq` execution. We recommend leaving it as the default (inherited from the original model's `config.json`).

## Chat CLI

You can test out models with the `chat` command. `transformers-mblt chat` is delegated to the installed
Transformers CLI, while Mobilint model registration hooks are installed for local serve-based
Transformers backends when applicable. Supported chat options therefore follow the installed
`transformers` version.

```bash
transformers-mblt chat mobilint/Llama-3.2-1B-Instruct --trust-remote-code
```

## ASR Benchmark CLI

`transformers-mblt asr measure` accepts a Hugging Face model ID or a local runtime model directory
and one or more local PCM or floating-point WAV files. No dataset is loaded. For Whisper, use clips
at most as long as the feature extractor's window (usually 30 seconds).

```bash
transformers-mblt asr measure --model ./whisper-runtime --audio first.wav second.wav \
  --warmup 1 --repeat 3 --encoder-core-mode single --decoder-core-mode global8 --dev-no 0 \
  --language en --task transcribe --num-beams 1 --count-npu-time --json asr.json
```

Each pass transcribes every file once, in order. Model loading, WAV decoding/resampling, and warmup
are outside the measured intervals. The table and JSON report the summed audio duration
(`total_audio_s`), summed transcription wall time (`total_wall_time_s`), `rtf` (wall / audio),
`rtfx` (audio / wall), and the latency of each transcription (`transcriptions[].latency_s`).

On multilingual Whisper, set `--language` (for example `en`) to avoid automatic language detection,
and `--task transcribe` or `--task translate` to select decoding. Omitting them preserves the model's
behavior. The JSON records `language`, `task`, and `num_beams`; a `null` language or task means no
explicit setting was applied, not a detected language. English-only Whisper models reject these
language/task overrides.

With Mobilint Whisper and `--count-npu-time`, the JSON includes `npu_timing` for the run and for each
transcription. `encoder_npu_time_s` and `decoder_npu_time_s` time blocking MXQ calls; `host_time_s`
is the remaining elapsed time, not CPU utilization. Actual MXQ calls (`encoder_npu_calls` and
`decoder_npu_calls`) are distinct from logical generation iterations (`decoder_steps`). The JSON also
reports `encoder_to_decoder_npu_time_ratio` and `decoder_npu_time_per_step_s` when defined.
`npu_time_share` is combined NPU time divided by wall time. `encoder_npu_time_share`,
`decoder_npu_time_share`, and `host_time_share` divide the same wall time and sum to 1 (up to rounding).
For each transcription the denominator is `latency_s`; for the run it is `total_wall_time_s`.
The JSON uses fractions (0.2 means 20%) and reports `null` for these four fields if wall time is zero.
The option is off by default and does not affect regular pipeline or `generate()` calls.

Use `transformers-mblt asr measure --help` for Hub revision, pipeline device/dtype, and NPU core options.

## TPS Benchmark CLI

You can run TPS benchmarks from the CLI.
The TPS CLI supports `--core-mode auto`, `--core-mode single`, `--core-mode global4`, and `--core-mode global8`. The
`--core-mode all` sweep alias is available in the benchmark scripts, not in the TPS CLI.

### Text-generation TPS

```bash
# repeated single measurement (prints mean/p50/p95/p99/min/max)
transformers-mblt tps measure --model mobilint/Llama-3.2-1B-Instruct \
  --prefill 512 --decode 128 --repeat 10

# repeated sweep (writes aggregate curve + per-run payload)
transformers-mblt tps sweep --model mobilint/Llama-3.2-1B-Instruct \
  --prefill-range 128:512:128 --cache-lengths 1024,2048,4096,8192 \
  --decode-window 128 \
  --repeat 5 --json tps.json --csv tps.csv --plot tps.png
```

### VLM synthetic sweep

`sweep --task image-text-to-text` measures:
- Vision encode latency (`vision_encode_ms`) and FPS (`vision_fps`) per image resolution
- LLM-phase total-prefill-length sweep and cache-length decode sweep at one reference resolution (`--llm-resolution`)

```bash
transformers-mblt tps sweep --model mobilint/Qwen2-VL-2B-Instruct \
  --task image-text-to-text \
  --image-resolutions 224,384,512,768 \
  --llm-resolution 224 \
  --prefill-range 1024:4096:1024 \
  --cache-lengths 1024,2048,4096,8192 \
  --decode-window 128 --repeat 10 \
  --no-plot --json vlm_tps.json --csv vlm_tps.csv
```

Note:
- `sweep --task image-text-to-text` uses synthetic random image inputs.
- Some models/backends may enforce a fixed effective input size at runtime.

For TPS benchmark commands, you can use keyword parameters explained in [Keyword Parameters](#keyword-parameters).
CLI `tps sweep` and transformer benchmark `sweep` subcommands default to `--prefill-range 512:2048:512`, `--cache-lengths 128,512,1024,2048`,
`--decode-window 32`, and the CLI plot default is `tps_benchmark.png` when omitted.

## Tests And Benchmark Scripts

- Pytest-based functional tests: [tests/TEST.md](../tests/TEST.md)
  - The shared base `--core-mode` now defaults to `all`, so `pytest tests/transformers` sweeps `single`, `global4`, and `global8` for tests that use the base NPU backend.
  - Batch text-generation tests use the model config's `core_mode`, falling back to `auto` when it is absent. The shared default `--core-mode all` remains accepted there; fixed multi-core overrides are rejected.
  - Prefix-specific backends such as `vision_...`, `text_...`, `encoder_...`, and `decoder_...` are only swept when you explicitly pass options like `--vision-core-mode all`.
- Benchmark scripts: [benchmark/transformers/README.md](../benchmark/transformers/README.md)
  - Text-generation and VLM benchmarks default to `--core-mode global8`.
  - Passing `--core-mode all` benchmarks `single`, `global4`, and `global8`, and result filenames include the core-mode suffix.
  - When `--mxq-dir` is used, a single discovered `.mxq` target is reused across every selected core mode.
  - Text-generation and VLM benchmark scripts use `--prefill-range`, `--cache-lengths`, and `--decode-window` for sweep subcommands.

## Model List

You can find `transformers` models supported by **transformers-mblt** in our [HuggingFace Group Page](https://huggingface.co/mobilint).

## License

transformers-mblt is released under the BSD 3-Clause License. Please see the [LICENSE](../LICENSE) file for more details.

## Support & Issues

If you encounter any problems with this package, please feel free to contact [us](mailto:tech-support@mobilint.com).
