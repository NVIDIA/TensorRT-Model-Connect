---
name: transform-model
description: >-
  Handle "support this model", "deploy my model", or a request to port a local
  PyTorch project, checkpoint or Hugging Face ID to Model Connect. Discover the
  family and Task interfaces, implement missing behavior with the TensorRT Network API,
  then build, deploy and compare locally when authorized.
---

# Support a model

A model name, local path or the one inference entry point in the workspace
is enough to start. Do the discovery, build and verification yourself.
Respect instructions limiting execution or access. Never publish private
inputs or outputs, or commit/push just because the user asked for support.

## Resolve the handoff

- Use the supplied checkout and approved local files. Never run downloaded
  Python or untrusted model code to discover an architecture. No remote code,
  model download or new service is required for local discovery.
- For a source-only request use [the source-only instructions](references/source-only.md)
  with a clean full checkout at the owner's revision. Keep the model files
  on the owner's machine except for explicitly approved inference source.
  The build and verification sections below apply to the trusted side.
- For an authorized local run that matches a runnable example, follow its instructions
  first. For the private-model tutorial, see `examples/private_model/README.md`.
  Verify the exact checkpoint and follow the example's explicit commands,
  including its negative control and copied CLI check. Show the commands
  you ran. This applies even if the raw metadata has no installed owner.
  Never generalize its graph, image sizes, preprocessing, task, precision or
  thresholds to another checkpoint.
- In a trusted checkout run the metadata probe, which never reads tensor
  contents. Use the resolved local path for builds. If only a cached model
  name is given, check exact IDs and pinned revisions in the family's
  manifests. Preserve the requested revision. Never reinterpret a missing
  local path as permission to download.

```bash
helpers=plugins/trtmc-agent-skills/skills/transform-model/helpers
python3 "$helpers/probe.py" "$model"
```

Only `matched` returns exit code 0. Read the JSON on exit code 2 too.
For a cached ID the probe uses the local main ref or the only cached commit
if there is no ref. For a specific commit use
`python3 "$helpers/probe.py" "$model" --revision "$sha"`.

`matched` identifies a candidate. Confirm the application input, output,
preprocessing, model-specific assets, precision and bounds using the
inference code, exact manifest and family. The family ID may differ from
the checkpoint type. An embedding checkpoint may need a nondefault Task.
Read the matched manifest, including any precision overrides. Prefer a
matching single-device profile when it meets the request.

If `reference_source` is present, check whether the selected test needs it.
Before building, look for the declared revision in the approved local inputs.
Set `TRTMC_REFERENCE_SOURCE_DIR` to that source if available. A directory
alone does not verify its revision or data. If missing, continue independent
checks and name the affected test and exact missing input in the report.

`unsupported` means no family claimed this metadata. `source_only` means
the input contains source. Neither implies a missing Task. For `ambiguous`,
`missing` or `invalid`, examine the diagnostic and preserve the user's
checkpoint identity.

## Find the Task declarations and examples

Use the [Task interface guide](../../../../website/docs/api/task-interfaces.md)
in the checkout. This offline lookup lists declarations and call sites.
Omit the search term to see every shared Task ID.

```bash
python3 -B website/plugins/model-support-inventory/contracts.py --tasks audio
```

Read the family interface under `core/runtime/include/trtmc/internal/` or
`core/runtime/include/trtmc/task.h`. Check the caller in `core/api/include/trtmc/`
and the examples in `core/api/tests/` and `families/*/tests/`. Trace the
request, result, shapes, preprocessing and lifetime through a real implementation.
Check `support.py` for build modes and `task_bindings()` for the loaded model.

Use your judgment about the approach and whether to ask the user. A partial
match can be useful. State which outputs the shared interface exposes and
which require additional work. Preserve the user's requested behavior.

## Implement only what is missing

Reuse an owner only when identity, weight mapping, computation, request
lifecycle and correctness criteria match. Avoid editing a working family
to accommodate a different private variant. Follow the
[family implementation guide](../../../../website/docs/extend/add-model-family.md). Construct layers
directly with TensorRT. No ONNX, conversion framework, imported plan or
Python inference fallback. Verify the serialized graph is the one you built.

Keep all model policy under `families/<id>/`. For a contribution also add
family tests, an exact manifest, thresholds and optional requirements as
described in `website/docs/extend/add-model-family.md`. No shared model
registry, imports from other families, or new core interfaces under a guess.
If a Task cannot represent the required result, explain the specific gap.

## Run locally and verify

Use `setup-trtmc-environment` if needed. Select the actual device and
the family-declared build command. For a generic build, use the checkout
Python module with the verified task, precision and shape options. The
following commands are for a local single-GPU TensorRT bundle.

```bash
export HF_HUB_OFFLINE=1 USER="${USER:-developer}"
export PYTHONPATH="$PWD/core/builder:$PWD/apps/benchmark:$PWD"
run=$(mktemp -d "$PWD/build-model.XXXXXXXX")
python3 -m tensorrt_model_connect build "$checkpoint" "${build_options[@]}" -o "$run/model.bundle"
python3 "$helpers/deploy.py" "$run/model.bundle" --out "$run"
```

The helper inspects a private copy of the bundle with the native CLI. It
requires both tensor and context parallel sizes to be recorded as 1.
For older bundles without those fields, check the original build settings
and follow the family's deployment instructions. The helper builds and
stages the matching libraries. Its receipt covers staging only. Check for
additional runtime assets and run a real inference.

- Run the actual staged command, or a matching SDK consumer, from an isolated
  working directory. Separate JSON stdout from diagnostics. Use the same
  checkpoint, inputs, preprocessing and generation settings in PyTorch.
- Keep the existing oracle. Compare meaningful outputs, including dimensions
  and finite values. For generation compare prompt IDs, chat settings and the
  first divergent token. For embeddings check pooling, normalization and
  truncation. Check a boundary input and a negative control. If only smoke
  inputs are available, clearly limit the claim. Never weaken a failing test.
- Some E2Es need SDK test executables. The deployment helper turns tests
  off. If required, reconfigure the same tree with
  `cmake -S . -B "$run/native" -DTRTMC_BUILD_TESTS=ON` and build the specific
  test targets in the family's CMake file. Use the family's supported
  prebuilt bundle variables when available. Otherwise verify the actual
  staged bundle separately from any E2E that builds a different one.
- For a family contribution verify ownership and the exact selected case.
  Set the native paths and a fresh evidence directory. Tests recording
  comparisons belong under the family and use the `case_name` parameter.
  Read failures and fix the cause before retrying. A skip or a report with
  no recorded comparison does not establish parity.

```bash
export TRTMC_BINARY="$run/deploy/trtmc" TRTMC_RUNTIME_ROOT="$run/deploy"
export TRTMC_NATIVE_BUILD_DIR="$run/native" TRTMC_E2E_ARTIFACT_DIR="$run/results"
python3 -m tools.model_ci validate
python3 -m pytest "families/$family/tests" --e2e-testcase "$case" -q
python3 -m tools.e2e_report "$run/results" -o "$run/report.html"
git diff --check
```

## Verify qualification readiness

Before claiming a ready catalog profile is complete, check its qualification
configuration under `apps/aiperf_qual/config/` and validate the native + TRTMC
serving path:

- Confirm the profile's Task is declared in `apps/aiperf_qual/config/tasks.yaml`.
  If the generic reference adapter (`trtmc_perf_serving.backends.reference`)
  does not cover the Task or the family requires isolated dependencies (or
  `build_isolation: false` for native extensions like `detectron2`/`flash-attn`/
  `mamba-ssm`), add `apps/aiperf_qual/config/models/<profile>.yaml`. If
  `torch.compile` is known to be unsuitable for the native model, pin
  `reference.mode: eager` with a brief reason.
- Verify the qualification environment, inspect the derived profile plan, and
  run a local smoke qualification when an environment file is available. Run
  these commands with the qualification orchestrator Python environment created
  by `apps/aiperf_qual/setup.sh` (not the TensorRT build interpreter):

```bash
# Activate the qualification environment created by apps/aiperf_qual/setup.sh,
# or point QUAL_PYTHON directly at its interpreter (e.g. "$QUAL_VENV/bin/python").
QUAL_PYTHON="${QUAL_PYTHON:-python3}"
PYTHONPATH=apps/aiperf_qual:apps/perf_serving:apps/aiperf_qual/plugins:core/builder:apps/benchmark:. "$QUAL_PYTHON" -m trtmc_aiperf_qual doctor --environment "$ENV"
PYTHONPATH=apps/aiperf_qual:apps/perf_serving:apps/aiperf_qual/plugins:core/builder:apps/benchmark:. "$QUAL_PYTHON" -m trtmc_aiperf_qual plan --environment "$ENV" --profile "$PROFILE"
PYTHONPATH=apps/aiperf_qual:apps/perf_serving:apps/aiperf_qual/plugins:core/builder:apps/benchmark:. "$QUAL_PYTHON" -m trtmc_aiperf_qual run --environment "$ENV" --profile "$PROFILE" --out "out/$PROFILE" --smoke
```

Return the resolved model and revision, family, Task, actual commands,
runtime directory, report and a copyable invocation. State what was
verified, what failed, and what could not run (including any qualification
exclusions or coverage limits). Keep the user's next step limited to a
genuine missing decision or resource.
