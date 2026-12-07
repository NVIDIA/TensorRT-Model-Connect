---
title: Python Build API
---

`BuildRequest` is the resolved low-level build contract used after CLI model
discovery. It contains the family and non-empty task selected from family-owned
support. The shared Python API also exposes `build()`, `BundleWriter`, and one
optional build-time graph transform.

```python
from pathlib import Path
from tensorrt_model_connect import BuildRequest, build

build(BuildRequest(
    model_dir=Path("/models/gpt2"),
    output_path=Path("gpt2.bundle"),
    family="gpt2",
    task="text_generation",
    precision="fp16",
))
```

The core loads one exact family module and calls its plain
`build(request, writer)` function. It does not retry another family. Normal
users use the CLI with a Hugging Face ID; family authors and tests may call this
resolved API directly.

`model_dir` is already local at this boundary. The selected family alone
decides whether that directory is a Hugging Face snapshot or a prepared
checkpoint; `BuildRequest` does not perform another discovery pass.

## Prefill token limit

`BuildRequest.max_prefill_tokens` bounds the prompt tokens that one engine
launch processes. It is not a prompt-length limit: `max_sequence_length` still
sets the KV-cache capacity and so the longest prompt, and a family that chunks
prompts runs a longer prompt as several launches. `None` (the default) selects
the family's own limit, and that default differs between families: some prefill
a fixed chunk (for example 64 tokens), others take the whole prompt in one launch
(the cache capacity). Each adopting family states its default in its README.

The shared builder only checks that the value is a positive 32-bit integer and
forwards it. A family adopts the option by setting
`ACCEPTS_MAX_PREFILL_TOKENS = True` in its `model.py`. It then owns the default,
the supported range, the optimization profile (including the tuning optimum),
and how the bundle records the built limit. `build()` rejects a non-`None`
value for any other family before it creates the bundle.

## Optional graph transform

`BuildRequest.graph_transform` is an in-place callback invoked on the completed
TensorRT network immediately before each engine is serialized. The second
argument is a zero-based engine index, so a multi-engine family can be targeted
without adding family names or roles to core.

```python
def replace_subgraph(network, engine_index):
    if engine_index != 0:
        return

    # Inspect network.get_layer(...), add replacement layers, then reconnect
    # the consumers with consumer.set_input(...).

build(BuildRequest(
    model_dir=Path("/models/gpt2"),
    output_path=Path("gpt2.bundle"),
    family="gpt2",
    task="text_generation",
    precision="fp16",
    graph_transform=replace_subgraph,
))
```

The callback receives the live TensorRT object and may select and replace any
subgraph TensorRT can express. It must reconnect the replacement in place and
raise on an invalid graph; a failure stops serialization and aborts bundle
publication. Normal builds do not install the hook. There is no graph IR,
registry, fingerprint, hash, fallback, or runtime Python path.

`tensor_parallel_size` and `context_parallel_size` are direct request fields,
not an options bag. Every family must either implement the requested value or
reject it. Cosmos3 accepts context parallel size 1 or 2. FLUX and Wan accept
1, 2, 4, or 8; their family-owned builders and runtimes reject simultaneous
tensor and context parallelism. Other families require the default value 1.

Local pipeline discovery reads `model_index.json`, falling back to
`modular_model_index.json` when the standard pipeline index is absent. A present
standard index takes precedence, and malformed selected metadata fails explicitly.
