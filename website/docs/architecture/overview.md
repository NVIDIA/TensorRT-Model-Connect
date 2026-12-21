---
title: Architecture Overview
description: See what applications, model families and GPU backends depend on, then follow how Model Connect loads their shared libraries.
---

import RuntimeDependencies from '@site/src/components/RuntimeDependencies';

## What depends on what?

Applications, model families and GPU backends all depend on **interfaces
defined by Model Connect**. An interface specifies what one component can
ask another to do. The implementation supplies the code that does it.

<RuntimeDependencies />

For example, an application can ask for a vector from a string. The family
knows how to turn the string into tensors. The backend knows how to run the
engine on those tensors. You can add another family that handles the same
operation without editing the application or core.

## How the shared libraries fit together

A shared library (`.so` on Linux) packages compiled code. There are two
different questions to ask about a library.

<details>
<summary>Which libraries does the code link to?</summary>

For a typical Linux build, read each line as “the item on the left needs
the item on the right”. This list shows the main dependencies within
Model Connect.

```text
C API            →  Runtime loader + Core
Runtime loader   →  Core
Model family     →  Core
TensorRT backend →  Core + TensorRT
```

The model library implements a Task and uses the backend interface.
It can compile without linking the concrete TensorRT backend. The shared
loader can compile without linking any model family. The
[C and C++ SDK](../api/cpp-api.md) lets applications call supported Tasks
without including a family's headers.

</details>

<details>
<summary>If the loader doesn't link to a family, how does it find one?</summary>

The **bundle** contains the compiled model and identifies the family,
backend and Task. The [runtime loader](runtime-lifecycle.md) reads those
names when an application opens a bundle.

1. `libtrtmc_runtime.so` uses the bundle reader provided by `libtrtmc_core.so`.
2. It opens `libtrtmc_backend_<backend>.so` and
   `libtrtmc_model_<family>.so` in the same runtime directory.
3. It calls the family's `trtmc_create_family` function, passing the reader
   and the backend interface. It checks that the returned Task matches the
   bundle.

The model library must be present **when that model is loaded**. This is
why installing a new family can leave the shared runtime unchanged. Build
these libraries against the same [interface revision](../api/cpp-api.md#migration-boundary).

</details>

<details>
<summary>Which interfaces does a family implement or call?</summary>

- **Task.** The family implements a request and result contract. For example,
  `IEmbedding::embed` accepts text and returns an embedding.
- **Bundle reader.** The family uses `BundleReader` to read its own model
  sections. Only the family knows what those sections mean.
- **Backend.** The family calls `IBackend::create_module` to create an
  engine module. The TensorRT backend implements `ITrtModule` and runs it.

See [Units and Ownership](units-and-ownership.md) for the source files
and [Runtime Lifecycle](runtime-lifecycle.md) for the load sequence.

</details>

## Shared mechanics

At build time, Model Connect reads checkpoint metadata and selects one
family. It gives the family a `BuildRequest` and a `BundleWriter`. The
family defines the TensorRT graph and writes the model-specific contents.
See the [build pipeline](build-pipeline.md) and [bundle format](bundle-format.md).

## Family vertical slices

Each `families/<family>/` directory owns its support metadata, dependencies,
builder, runtime, tests and accuracy criteria. The resolver reads the
families' `support.py` declarations and imports only the selected
`model.py`. CMake discovers each family's `runtime/CMakeLists.txt`.
Families can change independently without a central registry.

## Applications stay above the public boundary

Applications such as the CLI, benchmark tools and examples call Model
Connect through its APIs. Families and core do not depend on these
applications.

See [AI-Native Horizontal Scaling Architecture](ai-native-horizontal-scaling.md)
for the complete rules and [Source Layout](../reference/source-layout.md)
for the physical tree.
