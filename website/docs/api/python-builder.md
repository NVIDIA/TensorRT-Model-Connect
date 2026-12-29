---
title: Python Build API
---

`BuildRequest` is the resolved low-level build contract used after CLI model
discovery. It contains the family and non-empty task selected from family-owned
support. The shared Python API also exposes `build()`, `BundleWriter`,
`FamilySupport`, `ModelMetadata`, and one optional build-time graph transform.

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

## Out-of-tree external families

To build a private model family outside the repository without modifying
`BuildRequest`, pass the explicit `family_dir` keyword argument to `build()`:

```python
from pathlib import Path
from tensorrt_model_connect import BuildRequest, build

build(
    BuildRequest(
        model_dir=Path("/models/my_private_checkpoint"),
        output_path=Path("private.bundle"),
        family="private_forecast",
        task="series_to_point_forecast",
        precision="fp32",
    ),
    family_dir=Path("/workspace/private_forecast"),
)
```

External builds enforce these invariants:

- `request.model_dir` must be an existing local directory; the builder skips
  Hugging Face Hub resolution (selected external modules still execute
  in-process, so callers own code trust and network isolation).
- The family ID is `Path(family_dir).resolve().name`, must match
  `[a-z][a-z0-9_]*`, must contain `support.py` and `model.py`, must not overlap
  `model_dir`, and must not collide with any built-in family.
- Core owns bundle publication and provenance: relative `output_path` values are
  bound to the caller's working directory before external code runs, and the
  managed `BundleWriter` verifies that the `(family, task, backend)` header
  matches `BuildRequest`, rejects premature `writer.finish()` or
  `writer.record_build()` calls, requires `model.build()` to return `None`, and
  aborts atomically on failure without overwriting an existing destination
  bundle.

See [Bring Your Own Model (Offline BYOM)](../extend/bring-your-own-model.md) for
the full end-to-end Python builder and native C++ plugin workflow.
