# Pinned native Edge-LLM package

Edge-LLM is optional. The default `TRTMC_ENABLE_EDGELLM=OFF` neither downloads
nor builds it. Enable it once while installing Model Connect; ordinary model
builds only use the installed package and never fetch or install dependencies.
Cross compilation is rejected. Configure and build on the inference GPU host.

## Default SDK for Edge-enabled builds: 0.12.1

Enable Edge in a fresh build directory to select the
[official v0.12.1 release](https://github.com/NVIDIA/TensorRT-Edge-LLM/releases/tag/v0.12.1).
No release argument is needed. Reconfigure and rebuild in a new directory
when upgrading: an old 0.12.0 cache or engine is not compatible. In
particular, rebuild NVFP4 MoE engines for the target GPU. The explicit
0.11.0 legacy build remains separate. Selecting an SDK does not qualify a model.

The optional weightless/refit workflow requires an Edge SDK built from source
with upstream `ENABLE_EXPERIMENTAL_WEIGHTLESS=ON`. Install that SDK and select
its prefix with `CMAKE_PREFIX_PATH`. Model Connect reads the capability from
the exported CMake target and records it in its 0.12.1 SDK receipt. Neither
the ordinary source build nor a prebuilt Edge wheel enables it by default.

For 0.12, point CMake at a native installation exporting
`TensorRTEdgeLLMConfig.cmake`, or let CMake build the official pinned GitHub
source. Set the architecture to the compute capability of the GPU on the
build host (for example, 80 for SM80). Supply the same TensorRT SDK to both
projects and the compatible nlohmann JSON headers described below.

```bash
cmake -S . -B build-edge012 -DTRTMC_ENABLE_EDGELLM=ON \
  -DTRTMC_EDGELLM_CUDA_ARCHITECTURE=80 \
  -DTRTMC_EDGELLM_TRT_ROOT="$TRT_ROOT" -DTRTMC_TRT_INCLUDE_DIR="$TRT_ROOT/include" \
  -DTRTMC_TRT_LIBRARY="$TRT_ROOT/lib/libnvinfer.so"
cmake --build build-edge012
cmake --install build-edge012 --prefix "$PWD/mc-edge012"
```

Set `CMAKE_PREFIX_PATH` to the upstream SDK prefix before configuring to
reuse it. Alternatively, `TRTMC_EDGELLM_SOURCE_DIR` accepts a populated
checkout of the pinned revision and its submodules, including for offline
builds. With no provided SDK or source, CMake fetches the public revision
during this opt-in configure. It uses upstream's native build, prebuilt kernel
selection and CMake exports. An external SDK attests its package version,
not its source commit or kernel groups. Its receipt records
a null source revision; the pinned source build records the verified commit.
For the pinned 0.12.1 source SDK, the default kernel set includes sparse
attention (QSA) and the target's NVFP4 MoE backend where upstream provides
them. External SDKs must include the kernel groups used by the model;
registering a TensorRT plugin does not establish that its kernels are linked.

The SDK must include its installed license. To request all kernel groups
(`TRTMC_EDGELLM_ALL_KERNELS=ON`), provision from pinned source.
`TRTMC_EDGELLM_ONNX=ON` installs the upstream ONNX builder commands only when
requested; it does not change the native MC graph path or qualify any family.

For the optional GR00T and Pi0.5 C++ APIs, also set
`-DTRTMC_EDGELLM_POLICY_SDK=ON`. The stock 0.12 SDK does not install them.
When provisioning from pinned source, this builds the two upstream static
libraries and installs their headers under `include/tensorrt_edgellm/` in
the same prefix as the core. An explicitly selected external SDK must already
contain both components. The option is off by default and does not select a
model backend or install Python, models, or policy examples.

When installing an Edge-enabled Model Connect wheel, its `edgellm` extra
selects the matching base Edge Python package without a release argument:

```bash
python -m pip install "${MC_WHEEL}[edgellm]"
```

Set `MC_WHEEL` to the path of the Model Connect wheel built for your host.
The extra does not enable an SDK in a native-only wheel or install Edge's
builder dependencies. Keep the **0.12.1 Python builder in a separate
environment**: its Transformers pin differs from Model Connect's. For example,
when the native SDK uses TensorRT 11.5.0.63:

```bash
python3 -m venv "$HOME/.venvs/edge012"
"$HOME/.venvs/edge012/bin/python" -m pip install 'tensorrt==11.5.0.63' 'tensorrt-edgellm[builder]==0.12.1'
```

The same interpreter can instead install `.[builder]` from the official
0.12.1 checkout. For ONNX export use `[builder,onnx]`: the builder extra alone does not
install the exporter dependencies. Match TensorRT to the C++ SDK. A
ported family can use the installed interpreter regardless of pip provenance.
It discovers the native receipt via `CMAKE_PREFIX_PATH` or inside the installed
MC wheel. Neither installing the Python tools nor selecting the CMake release
by itself enables an unported family or validates a model.

## Explicit legacy build: Edge-LLM 0.11.0

```bash
cmake -S . -B build \
  -DTRTMC_ENABLE_EDGELLM=ON -DTRTMC_EDGELLM_RELEASE=0.11.0 \
  -DTRTMC_EDGELLM_CUDA_ARCHITECTURE=80 \
  -DTRTMC_EDGELLM_TRT_ROOT="$TRT_ROOT" \
  -DCUDAToolkit_ROOT="$CUDA_ROOT" \
  -DCMAKE_CUDA_COMPILER="$CUDA_ROOT/bin/nvcc" \
  -DCMAKE_INSTALL_PREFIX="$PWD/install"
cmake --build build --parallel 8
cmake --install build
export CMAKE_PREFIX_PATH="$PWD/install${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
```

The regular project dependencies remain required, including nlohmann_json
**3.12.0 with the exact pinned upstream headers** when Edge is enabled. A
development snapshot can retain that version label but change parser layouts;
mixing it with the static SDK causes undefined behavior. The package checks
header content against its vendored dependency (single or multiple headers).
If rejected, install `3rdParty/nlohmannJson` from the pinned Edge checkout into
a separate prefix and configure with that installation’s `nlohmann_json_DIR`. The Python
interpreter needs `ensurepip` or an already installed `virtualenv` bootstrapper.
The native CUDA SDK must include NVCC, NVRTC, cuRAND headers and driver link
libraries; the TensorRT SDK must contain its matching CPython wheel.

The provider first uses `find_package(EdgeLLM 0.11.0 EXACT CONFIG)`. If absent,
CMake `ExternalProject` clones the public NVIDIA TensorRT-Edge-LLM repository at
`95515c2f87fba8982db5a519f9022277667b3cc9` (v0.11.0), initializes the pinned
submodules, builds the native core/plugin and FMHA/GDN CuTe archives, and installs
an isolated direct-builder Python environment. It does not modify the caller
Python environment. Downloads happen only during this
explicit dependency build. `TRTMC_EDGELLM_WHEELHOUSE` selects a complete offline
Python wheelhouse; `TRTMC_EDGELLM_GIT_MIRROR` optionally supplies a local Git
mirror, still checked out at the immutable upstream commit.

Upstream 0.11.0 does not export a CMake SDK package, so these compact templates
supply that installation boundary. `EdgeLLM::Core` exposes the installed static
core, headers, CuTe archive and native dependencies, including 0.11.0's
chat-template and XGrammar static archives. Consumers requiring CUDA
device linking enable separable compilation and device-symbol resolution.
`EdgeLLM::Plugin` identifies the plugin DSO; adapters load it, rather than linking
it twice. The plugin is installed beside the family DSOs by both the `sdk`
component (used for Model Connect wheels) and the dependency-only `EdgeLLM`
component. Reusing an external native SDK must not omit that runtime dependency
from a clean wheel. `EdgeLLM_PYTHON_EXECUTABLE` and `EdgeLLM_BUILDER_LAUNCHER` expose the
isolated upstream `experimental.builder.cli.main` API.

`share/trtmc/edge-llm.json` records the pin, native architecture, CUDA/TensorRT
versions and prefix-relative Python/plugin paths. The manifest is written only
after successful installation. Build-tree package files live under
`build/_deps/edgellm/install`; `cmake --install` copies the package into the final
prefix. Package discovery rejects mismatched native CPU/GPU and SDK versions.
Model support and routing policies belong exclusively to the model families.

Set `TRTMC_EDGELLM_ALL_KERNELS=ON` to provision all upstream operator groups
supported by the native GPU. Set `TRTMC_EDGELLM_ONNX=ON` to additionally install
the original Python exporter (including its pinned CPU PyTorch dependencies)
and original C++ `llm_build` executable as `bin/edgellm-onnx-build`. Families invoke
the exporter using the installed Python and obtain the native builder path from
`onnx_builder` in the manifest. These options describe SDK capabilities, not
qualified model support. Reusing an installed package that lacks a requested
capability is an error; no dependency installation occurs during model builds.
The CUDA and TensorRT shared libraries must remain available to the executable.
When building models, select the same native CUDA toolkit with CUDACXX (the
NVCC executable) or CUDAToolkit_ROOT (the SDK root); CUDA_HOME, CUDA_PATH,
and then NVCC on PATH are fallbacks. Platform admission reads this compiler's
release, not the independently versioned cuda-python binding's build toolkit.

Run the existing runtime and family checks against this installation
(some tests require a local GPU):

```bash
ctest --test-dir build --output-on-failure
```

The installed private Python environment exposes its interpreter and modules,
not build-only console/activation scripts containing build-tree paths. Invoke
the exported interpreter with isolated module execution, or use the installed
prefix-relative builder launcher. CMake/Ninja entrypoints remain in the
dependency build environment for reprovisioning. Install into a clean prefix
when replacing an older SDK that included these private console scripts.
Preparation verifies the actual Git checkout against the official pin before
installing dependencies, including on CMake versions with older disconnected
update behavior.

CUDA 12 provisioning requires Python 3.10-3.12. Its pinned CuPy 12.3 kernel
compiler uses a separate build-only environment with NumPy 1.26.4; the installed
SDK and ONNX exporter use NumPy 2.2.6. Both environments must pass pip check.
CUDA 13 uses the SDK environment for kernel compilation. Bootstrap pip is pinned
to 26.2.1 and cuda-python to 12.9.7 (CUDA 12) or 13.3.1 (CUDA 13); these bindings
do not determine the native toolkit identity. Offline wheelhouses must include
these exact pins and the dependencies for both environments. The kernel-only
environment and its dependency report remain under the dependency build root.
CUDA 13 provisioning requires Python 3.10-3.13 because of the pinned NumPy wheel support.
The selected Python wheel and imported TensorRT version must match the exact native SDK header/library version; an ABI-compatible wheel from another release is rejected.

### Native media tools

With `TRTMC_EDGELLM_ONNX=ON`, provisioning also builds and installs the
upstream visual and audio component builders as `edgellm-onnx-visual-build`
and `edgellm-onnx-audio-build`. The package manifest exposes their
`onnx_visual_builder` and `onnx_audio_builder` paths, with
`visual_builder` and `audio_builder` aliases for existing family consumers.
Families decide which checkpoint towers to build; provisioning adds no model
selection or runtime dispatch. The original Edge source pin is unchanged.

Specify the numeric GPU architecture for a native build (for example,
`100` on GB200 or `103` on GB300). The 0.12 provider follows the pinned
SDK's native compiler selection: architectures 100, 101, 103, 110 and 121
use the `a` suffix for compiling the SDK and device-linking its consumers.
The numeric GPU check, installed receipt and CuTe asset tag do not change.
Compiling for plain `100`, for example, rejects the FP4 conversion used by
the upstream quantization kernel. The reduced SDK build on GB300 also
includes the CTM decode kernels required by the upstream attention plugin.
