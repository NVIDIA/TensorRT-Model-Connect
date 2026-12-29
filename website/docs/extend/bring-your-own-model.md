---
title: Bring Your Own Model (Offline BYOM)
---

TensorRT Model Connect supports building and running private out-of-tree model
families completely offline against installed artifacts—without cloning or
modifying the Model Connect source tree.

## Required artifacts and prerequisites

Point `$TRTMC_PREFIX` at either of these same-commit artifacts (matching your
target architecture and CUDA/TensorRT toolchain):

- **Official Python wheel (`tensorrt_model_connect`)** — bundles the Python
  builder CLI/API, native libraries (`bin/`), the public `sdk` CMake component
  (`trtmc::c`, `<trtmc/trtmc.hpp>`), and the release-coupled `runtime` CMake
  component (`trtmc::trtmc_core`, `trtmc::trtmc_runtime`,
  `libtrtmc_backend_trt.so`, and plugin headers). Use the installed package
  directory as `$TRTMC_PREFIX`.
- **Source-built install prefix (alternative)** — run
  `cmake --install "$TRTMC_BUILD_DIR" --prefix "$TRTMC_PREFIX"` to install both
  `sdk` and `runtime` into a relocatable prefix, paired with the Python builder
  from the same commit.

| Stage | Required dependencies |
| --- | --- |
| Build bundles (`--family-dir`) | Python builder (`tensorrt_model_connect`), `tensorrt`, `numpy`, `safetensors`, and TensorRT runtime libraries matching the target GPU |
| Compile native plugin (`COMPONENTS runtime`) | C++17 toolchain, CMake `>= 3.20`, CUDA Toolkit |
| Compile SDK-only app (`COMPONENTS sdk`) | C++17 toolchain, CMake `>= 3.20` (no CUDA or TensorRT dev headers, even when `runtime` is co-installed) |
| Pure-native deployment (`deploy/`) | Staged `deploy/` directory plus target host CUDA userspace runtime, TensorRT runtime libraries, system C++ runtime, and NVIDIA driver (no Python, wheel, or `$TRTMC_PREFIX`) |

An explicit `--component sdk` install remains CUDA-free and fails before CUDA
discovery if `COMPONENTS runtime` is requested.

## Scope and boundaries

- **Family identity and `BuildRequest`**: External families reuse the existing
  `BuildRequest` fields; model-specific hyperparameters belong in checkpoint or
  family-owned config files. See
  [Out-of-tree external families](../api/python-builder.md#out-of-tree-external-families)
  for `family_dir` validation, offline resolution, and atomic publication rules.
- **Plugin version and identity check**: Native plugins are release-coupled to
  the installed `runtime` component and must be rebuilt when upgrading Model
  Connect. Add `TRTMC_DECLARE_EXTERNAL_FAMILY("<id>")` in `plugin.cpp` so
  `FamilyLoader` checks the build-time version (`TRTMC_VERSION_MISMATCH`) and
  `family_id` (`TRTMC_INVALID_ARGUMENT`) before calling `trtmc_create_family()`.
  `trtmc::Model::load()` also validates the plugin's `ITask::task()` and
  `IModel::task_bindings()` against compiled Task contracts
  (`TRTMC_UNSUPPORTED` / `TRTMC_VERSION_MISMATCH`). See
  [Family Runtime DSOs](../architecture/runtime-plugins.md).
- **Explicit runtime root**: Passing `--runtime-root` (or
  `LoadOptions::runtime_root`) replaces the default search directory with no
  fallback; it must contain both `libtrtmc_backend_<backend>.so` and
  `libtrtmc_model_<family>.so` (`TRTMC_INTERNAL_ERROR` if either is missing).
- **Trusted-code boundary**: External Python builders and native `.so` plugins
  execute in-process as caller-supplied trusted code.

## Example layout (`examples/byom/`)

| Directory | Role | Model Connect dependency |
| --- | --- | --- |
| `examples/byom/private_forecast/` | Out-of-tree Python builder | Public Python builder API (`tensorrt_model_connect`) |
| `examples/byom/private_forecast/runtime/` | Out-of-tree native plugin | Installed CMake `COMPONENTS runtime` (`trtmc::trtmc_core`) |
| `examples/byom/app/` | Pure-native inference consumer | Public CMake `COMPONENTS sdk` (`trtmc::c`, no CUDA headers) |
| `examples/byom/reference/` | Fixture generator and reference verifier | Standalone `safetensors` + `numpy` |

## End-to-end offline workflow

Run from a standalone copy of `examples/byom/`. First set `$TRTMC_PREFIX` (for
an installed wheel, or set it directly to your CMake install prefix):

```bash
export TRTMC_PREFIX="$(python3 -c 'import pathlib, tensorrt_model_connect as m; print(pathlib.Path(m.__file__).parent)')"
```

1. **Generate offline fixtures, then build and inspect a bundle**:

   ```bash
   python3 ./reference/generate_fixtures.py --output-dir ./fixtures
   mkdir -p ./out
   HF_HUB_CACHE="$(mktemp -d)" HF_HUB_OFFLINE=1 \
     python3 -m tensorrt_model_connect build ./fixtures/checkpoint \
     --family-dir ./private_forecast \
     --precision fp32 \
     -o ./out/private.bundle
   "$TRTMC_PREFIX/bin/trtmc" inspect ./out/private.bundle
   ```

2. **Compile the plugin & app out of tree and stage the runtime closure**:

   ```bash
   cmake -S . -B ./build \
     -DCMAKE_PREFIX_PATH="$TRTMC_PREFIX" \
     -DBYOM_DEPLOY_DIR="$PWD/deploy"
   cmake --build ./build --target stage_runtime
   mkdir -p ./deploy/bundles ./deploy/inputs
   cp ./out/private.bundle ./deploy/bundles/
   cp ./fixtures/input.f32 ./deploy/inputs/
   ```

3. **Run in a pure-native environment** (copy `deploy/` to a host without Python
   or `$TRTMC_PREFIX`):

   ```bash
   mkdir -p ./deploy/results
   ./deploy/bin/forecast_app \
     --bundle ./deploy/bundles/private.bundle \
     --input ./deploy/inputs/input.f32 \
     --output ./deploy/results/private_main.json \
     --runtime-root ./deploy/lib
   ```

   Both `forecast_app` (`$ORIGIN/../lib`) and the staged `.so` libraries
   (`$ORIGIN`) use relative RPATH entries with build-machine paths stripped.

4. **Verify outputs against the independent reference**:

   ```bash
   python3 ./reference/verify_output.py \
     --checkpoint ./fixtures/checkpoint \
     --input ./fixtures/input.f32 \
     --actual ./deploy/results/private_main.json \
     --atol 0.0 \
     --rtol 0.0
   ```
