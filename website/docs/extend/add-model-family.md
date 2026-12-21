---
title: Add a Model Family
---

To keep a model in your own environment, start with
[Deploy a Private PyTorch Model](../tutorials/advanced/private-model.md).
The lab covers the files needed for local inference. The contribution path
below also covers tests and manifests for the shared repository.

[Find a Task interface](../api/task-interfaces.md) by its ID, operation or
interface name. Check the family declaration and caller together before inferring
support from a manifest.

Create one directory:

```text
families/my_family/
├── __init__.py
├── support.py
├── model.py
├── requirements.txt       # optional; only this family's extra dependencies
├── runtime/
│   ├── CMakeLists.txt
│   └── plugin.cpp
├── reference/                # optional; the unconverted model for the AIPerf qualification
│   ├── adapter.py            # its native pipeline, Adapter(spec, host)
│   ├── prepare.py            # optional; one-time setup of its reference environment
│   └── inputs.py             # optional; inputs only this family can prepare
└── tests/
    ├── test_support.py       # dependency-free identity/default-task policy
    ├── test_e2e.py
    ├── manifests/<case>.json
    └── thresholds/<testcase>.json  # optional numeric override
```

`reference/` is needed only when the generic Hugging Face / Diffusers adapters of `apps/perf_serving` cannot run
the original checkpoint. It is validation code, held to the same architecture rules as `tests/`, and it imports
nothing from the applications: the serving backend passes its mechanics as `host`
([perf_serving README](https://github.com/NVIDIA/TensorRT-Model-Connect/blob/main/apps/perf_serving/README.md)).

Families can also own their complete CLI through `cli.json` and lazy handlers.
See [Family-Owned CLI Commands](./family-cli.md). This is independent of the
runtime's semantic Task migration; neither migration requires another family's
implementation or a central list of migrated families.

`support.py` owns checkpoint identity and task capabilities without importing
the family implementation or its dependencies:

```python
from tensorrt_model_connect.model_support import family_support

describe = family_support(
    model_types=("my_model",),
    architectures=("MyModelForGeneration",),
    tasks=("text_continuation",),
    default_task="text_continuation",
)
```

Support uses exact normalized identity only. Do not add broad prefixes,
priority, scoring, or fallback. Zero matching families means unsupported;
multiple matching families are an ownership error. `support.py` may import only
the shared support contract. When an upstream repository has no standard model
identity field, write a small `describe(metadata)` function that checks its
exact family-owned root JSON shape or declare a minimal set of exact sentinel
files; do not match the repository name.

`support.py` may also declare the precision and quantization combinations the
family builds:

```python
from tensorrt_model_connect.model_support import Variant, family_support

describe = family_support(
    model_types=("my_model",),
    tasks=("text_continuation",),
    default_task="text_continuation",
    default_precision="bf16",
    variants=(
        Variant(precision="bf16"),
        Variant(precision="bf16", quantization="fp8"),
        Variant(precision="bf16", quantization="nvfp4", status="experimental"),
    ),
)
```

A `supported` variant (the default) is expected to have a manifest testcase
with that `precision` and `quantization` and a hardware test marked with
`tools.variant_coverage.covers_variant(precision=..., quantization=...)`. An
`experimental` variant builds without that coverage. When a variant is covered
only by specific manifests, for example a profile-restricted one, list them with
`manifests=("<manifest name>",)`. `python -m tools.variant_coverage report`
lists the gaps between the declaration, the quantizations `model.py` accepts,
the manifests and the hardware tests; `python -m tools.variant_coverage
bootstrap <family>` prints a draft declaration. The report is informational and
does not gate pull requests yet. Its view of `model.py` is a heuristic: it finds
string literals compared with `request.quantization`, so a format accepted
through a lookup table is missed, and a manifest without a `quantization` field
counts as unquantized even when the family detects a quantized checkpoint. A
named manifest must still build the variant's precision and quantization, and
only a collected `test*` function with a `gpu` or `trt` mark (on the function,
its `Test*` class or the module `pytestmark`) counts as a hardware test.

`model.py` must expose exactly one plain function. Any helper it calls is
implemented in this file or elsewhere in the same family directory:

```python
def _build_my_family_engine(request):
    # Family-owned TensorRT graph, weight mapping, and serialization.
    ...


def build(request, writer):
    if request.context_parallel_size != 1:
        raise ValueError("my_family does not support context parallelism")
    if request.task != "text_continuation":
        raise ValueError("my_family supports only text_continuation")
    if request.backend != "trt":
        raise ValueError("my_family supports only the trt backend")
    writer.set_header(family="my_family", task=request.task, backend=request.backend)
    writer.add_json("runtime.json", {"tensor_parallel_size": 1})
    writer.add_bytes("engine.plan", _build_my_family_engine(request))
```

The builder must not inherit from a base class. It may import the shared
`BuildRequest` and `BundleWriter` contracts, but it must not import another
family or shared model implementation.

The snippet is a structural example, not a model builder. A real implementation
must consume or explicitly reject every build option it receives; it must not
silently discard dimensions, precision, parallelism or backend choices.

If build, official reference, or E2E code needs a package outside the pinned
base environment, put the ordinary pip requirement directly in the optional
root `requirements.txt`. Do not add a project extra, shared family lock,
profile, inheritance, hash, or include of another family's file. Families with
no extra dependency omit the file.

The runtime CMake file creates `trtmc_model_my_family`. Its factory exports
`trtmc_create_family`, reads only sections owned by this family, and returns a
concrete `trtmc::internal::IModel` implementing the selected semantic Task
interfaces from `trtmc/internal/`. For example, these are the declarations a
text family implements; model execution and configuration policy stay in its own files:

```cpp
#include <trtmc/internal/model.h>
#include <trtmc/internal/text.h>

class MyModel final : public trtmc::internal::IModel,
                      public trtmc::internal::ITextContinuation {
public:
    const char* task() const noexcept override {
        return trtmc::internal::ITextContinuation::kTask.data();
    }
    std::vector<trtmc::internal::TaskInstance> task_bindings() override {
        return {trtmc::internal::bind<trtmc::internal::ITextContinuation>(*this)};
    }
    trtmc::internal::TextResult run(
        const trtmc::internal::TextContinuationRequest&,
        trtmc::internal::ConfigView) override;
};
```

The internal interfaces never include or link a concrete family. The shared C
entry point directly invokes the implemented virtual method. Do not add a
family-specific C export, shared adapter, or user-facing family header. Multiple
inheritance is allowed for distinct runtime Tasks; builder inheritance is not.

`support.py` declares accepted **build/primary Task modes**. `IModel::task_bindings()`
declares all semantic Tasks available on this particular **loaded bundle**;
these sets need not be identical. The primary `task()` must match the bundle
header, and every advertised semantic Task must actually be implemented.

The `bind` call belongs to the family. It returns a Task key, the correctly
adjusted interface pointer, and an optional Config field table; it does not
create a model, execute inference, or modify a global registry. Always name the
shared interface, as in `bind<ITextContinuation>(*this, fields)`, not the concrete
family class. The Core Runtime snapshots the records and calls those interfaces;
the Family Runtime owns their implementation. Shared interfaces carry their own
`TaskInterface` type identity so accidental concrete-model binding is rejected
at compile time. Families must not redefine that identity.

The example has no optional parameters. For parameters, pass a stable field
table and use the existing [Config helpers](add-config-schema.md); do not return
a view into a temporary vector. Core checks names, duplicates and types, while
family code checks ranges, combinations and input-dependent defaults.

If the family graph contains distributed collectives, that same family owns
its communicator setup and NCCL loading. A replicated plan that only selects a
rank-specific section must not load NCCL.

`FamilyContext.reader` is read-only. A factory normally consumes its sections
before returning. If a pipeline needs deferred section loading, copy the
`BundleReader` value into that pipeline; do not retain a reference to the
factory context.

Adding the directory must not require editing a core registry, source list, or
strategy map. Run:

```bash
python -m pip install -r families/my_family/requirements.txt  # only if present
python tools/test_impact.py --validate
```

`test_e2e.py` directly builds the bundle and invokes the native CLI through
`TRTMC_BINARY` and `TRTMC_RUNTIME_ROOT`. It runs exactly the family-owned oracle
declared by the case: an official reference when required, otherwise explicit
runtime or task invariants. It never falls through to a generic comparator. A
threshold sidecar exists only when the case overrides a numeric default, and
contains only values the family test reads. It must not import a central runner,
comparator, or sibling-family fixture.

The expected diff boundary for a normal family contribution is
`families/my_family/**`. Examples, benchmarks, and BYOK are optional consumers
of public APIs; neither a family nor core may import their implementation.

## Reproduce the pre-merge gates before you push

`.github/workflows/community-ci.yml` runs five jobs on every pull request, and
`Community CPU / Required` fails unless all five pass. Each has a local
equivalent, so a failure does not have to cost a push and a CI round trip.

The gates shell out to `lizard`, `ruff` and `clang-format` by name, and one
check invokes bare `python`, so the environment has to be **activated** rather
than addressed through its `bin` directory:

```bash
python3 -m venv .venv-ci
.venv-ci/bin/pip install --requirement requirements/community-ci.txt
source .venv-ci/bin/activate
```

Then, from the repository root, with `<base-ref>` as the commit you branched
from (`upstream/main` or `github/main`):

| Pre-merge job | Run locally | Covers |
| --- | --- | --- |
| `Community CPU / Source quality` | `python3 -m tools.community_ci source-quality --base <base-ref>` | the `core/runtime` complexity ceiling across that whole directory; `ruff` and `clang-format` on changed files only; model architecture contracts |
| `Community CPU / Ownership and impact` | `python3 -m tools.community_ci impact --base <base-ref>` | ownership resolution and the CPU test scope your change selects |
| `Community CPU / Unit / Python` & `Community CPU / Unit / C++` | `python3 -m tools.community_ci unit` (or `unit-python` / `unit-cpp`) | compiles the C++ and runs the source-only Python and C++ unit tests in parallel hardened CI containers |
| `Community CPU / Docs` | `cd website && npm ci && npm run test:model-support && npm run build` | the generated model support inventory and the production documentation build |
| `Community CPU / AIPerf qualification` | in a separate virtual environment, `pip install -r apps/aiperf_qual/requirements.txt pytest`, `pip install --no-deps apps/aiperf_qual/plugins`, then `CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 PYTHONPATH=apps/aiperf_qual:apps/aiperf_qual/plugins:core/builder:apps/benchmark:. python -m pytest apps/aiperf_qual/tests -m "not gpu and not trt"` | the AIPerf qualification application against the catalog. A new profile the application cannot qualify yet is left out with its reason; it does not fail this job |

`unit` is the one that needs more than the virtual environment. It
builds and runs the CI container, so it needs a working Docker daemon, and two
things it does not tell you up front:

- Without `RUNNER_TEMP` (set on a GitHub runner, usually not locally) it
  creates its scratch directory under the platform temp directory but requires
  it to sit under `/tmp`. Those agree on Linux; on macOS they do not, and the
  stage refuses to start. Set it first: `export RUNNER_TEMP="$(mktemp -d)"`.
- The image is built without `--platform`, so it matches the Docker host.
  Pre-merge runs on `ubuntu-24.04`, which is `linux/amd64`; on an arm64 host
  the local container is a different architecture from the job it stands in
  for. `DOCKER_DEFAULT_PLATFORM=linux/amd64` forces a match, under emulation.

Expect a small number of failures a Linux runner does not reproduce. On macOS,
a run of an unmodified tree reported four: two asserting on the executable bit,
one on concurrent lock ownership, and one on git blob stability -- the
bind-mounted host filesystem does not carry Linux permission and locking
semantics. **Before chasing a failure, check whether it also fails on the base
branch.** A failure that reproduces there is the environment, not your change.

Two failure modes worth knowing, because both look like success:

- A **skipped** test is not a passing test. `pytest` skips whatever its
  `importorskip` guards cannot import, so a virtual environment without
  `numpy`, `torch`, or `safetensors` silently drops that coverage. Run with
  `-rs` and read which tests skipped, not only the count.
- The **complexity ceiling for `core/runtime` is 10**, and it is checked
  against that whole directory rather than only your diff.

Also record a new checkpoint in `website/data/hf-model-metadata.json`, the
documentation snapshot of pinned checkpoints. Each record takes the manifest's
`hf_id`, and stores the manifest's `hf_revision` under the key `revision`. The
file is documentation metadata only: no CI job reads it, so a missing record
does not fail a check.

## Migrate an existing family to the Task SDK

Keep the migration in that family's directory:

1. Select the existing internal contracts that match the actual required
   operands, outputs and lifecycle. Batch is not a loop over the scalar API;
   prompt images, prior masks, frames and state are not Config values.
2. Implement `IModel` and those Tasks on the family pipeline. Declare support
   for the loaded checkpoint/bundle, not every interface present in the DSO.
   Keep defaults, configuration validation and model execution family-owned.
3. Update `support.py`, the builder's bundle primary Task and the affected
   family manifests together. Retaining an old primary ID while changing only
   the DSO selects the old application path; do not rely on a failed call to
   discover the new API. Existing unused primary modes must not remain advertised.
4. Return complete typed outputs: preserve raw tensors, token/feature axes,
   clocks, masks and actual scores. Initial detector boxes are not newly tracked
   boxes; an independent point forecast is not an interpolated median. Do not
   invent unavailable values to fill a result.
5. Keep checkpoint identity/default assertions in `tests/test_support.py`;
   the existing CPU pre-merge invocation discovers these files without a central
   family list. Update the family's runtime tests, manifests, fixtures and
   oracles without weakening their passing criteria.
6. Prove one minimal build/load/run before expanding. Run existing examples and
   benchmark workloads through the unchanged shared applications, plus direct
   C/C++ calls for the newly implemented Tasks. Then qualify the actual model's
   numerical, device and performance behavior in its family tests.

Put the direct C and C++ calls in `tests/sdk_consumer.c` and
`tests/sdk_consumer.cpp`. Define them under `TRTMC_BUILD_TESTS` in the family's
`runtime/CMakeLists.txt` as `test_<family>_sdk_c` and `test_<family>_sdk_cpp`,
with `RUNTIME_OUTPUT_DIRECTORY` set to `${CMAKE_BINARY_DIR}`, and run them from
`TRTMC_NATIVE_BUILD_DIR` in the family E2E. CI builds these targets by name in
every lane. Internal premerge installs a prebuilt model library and never builds
`trtmc_model_<family>`, so do not rely on the model target to build them.
`tools/tests/test_architecture.py` checks the target names.

The shared SDK contains more Tasks than the CLI or benchmark frontends expose.
Preserve each family's existing application workloads during migration; do not
claim an unrelated new CLI command exists just because its SDK Task is defined.
A new Task contract or new frontend workload is a separate shared change, not
an excuse to add a cross-family implementation dependency.

Runtime, backend and family DSOs ship together. The public binary boundary is
the [C SDK](../api/cpp-api.md), with the convenience C++ header compiled by the
application. The old internal interfaces can be removed after their last family
has migrated; they are not a promised backward-compatible user ABI.

An E2E manifest may declare an exact `hf_id` (and, when available,
`hf_revision`) or omit `hf_id` for a prepared local checkpoint supplied through
the family-specific model-directory environment variable. Do not invent an HF
ID for a checkpoint that is not published there.
