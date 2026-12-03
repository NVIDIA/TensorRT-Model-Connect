---
title: Build with an installed TensorRT SDK
description: Compile the native Model Connect backend against a specific TensorRT release on Linux.
---

If your platform ships an older TensorRT release, build the Model Connect
wrapper (`libtrtmc_backend_trt.so`) against that SDK. The wrapper is the same
CMake target for every version. You select the headers and shared library at
configure time. You can build the wrapper and CLI before downloading a model
or installing Python bindings.

## Select your SDK

Start in the root of a [Model Connect source checkout](https://github.com/NVIDIA/TensorRT-Model-Connect)
on Linux x86_64 or aarch64. Install a C++17 compiler, CMake 3.20 or later, a build tool such as
Make, nlohmann_json 3.11 or later, and the CUDA development toolkit for your
TensorRT release. Use the **development** package or full SDK archive for
your architecture. You need the directory containing `NvInfer.h` and
`NvInferRuntime.h`, and the full `libnvinfer.so` runtime library.

**Extracted SDK.** Select the release for your platform from
[TensorRT Downloads](https://developer.nvidia.com/tensorrt/download).
Set these paths for your installation. Set `SM` to the target GPU's compute
capability without the dot. For example, on GB300,
`nvidia-smi -i 0 --query-gpu=compute_cap --format=csv,noheader` reports 10.3.

```bash
SDK_ROOT=/path/to/extracted/TensorRT
CUDA_HOME=/path/to/cuda
TRT_INCLUDE="$SDK_ROOT/include"
TRT_LIBRARY="$SDK_ROOT/lib/libnvinfer.so"
SM=103
```

**System packages.** Use the same variables with the package installation
paths. For example, DRIVE OS 7.2.5 Linux on Thor uses the arm64
`d7l-target` repository, TensorRT 11.0.1.7, CUDA 13.3 and SM110. Enable the
target repository and install the CUDA toolkit using the
[NVIDIA DRIVE SDK package instructions](https://developer.nvidia.com/docs/drive/drive-os/7.2.5/public/drive-os-linux-sdk-ea/getting-started/addtl_driveos_pkgs.html).
On a Thor development kit with that repository configured, use:

```bash
sudo apt-get install build-essential cmake nlohmann-json3-dev libnvinfer-dev=11.0.1.7-1+cuda13.3
CUDA_HOME=/usr/local/cuda
TRT_INCLUDE=/usr/include/aarch64-linux-gnu
TRT_LIBRARY=/usr/lib/aarch64-linux-gnu/libnvinfer.so.11
SM=110
```

## Build and verify the wrapper

Run these commands in the same shell for either SDK layout. The headers
report the exact version, including its build number. The build directory
includes that version and the target SM so you can keep several builds side
by side. Use a fresh directory when switching SDK distributions or CUDA
toolkits.

```bash
"$CUDA_HOME/bin/nvcc" --version
TRT_VERSION=$(printf '%s\n' 'NV_TENSORRT_MAJOR NV_TENSORRT_MINOR NV_TENSORRT_PATCH NV_TENSORRT_BUILD' | \
  c++ -E -P -x c++ -I"$TRT_INCLUDE" -include NvInferVersion.h - | tail -1 | tr ' ' '.')
echo "TensorRT headers: $TRT_VERSION"
BUILD_DIR="$PWD/build-trt-$TRT_VERSION-sm$SM"
export LD_LIBRARY_PATH="$(dirname "$TRT_LIBRARY"):$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

cmake -S . -B "$BUILD_DIR" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="$SM" \
  -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" -DCUDAToolkit_ROOT="$CUDA_HOME" \
  -DTRTMC_TRT_INCLUDE_DIR="$TRT_INCLUDE" -DTRTMC_TRT_LIBRARY="$TRT_LIBRARY" \
  -DTRTMC_BUILD_FAMILIES="" -DTRTMC_ENABLE_BYOK=OFF \
  -DTRTMC_BUILD_TESTS=OFF -DTRTMC_BUILD_EXAMPLES=OFF
cmake --build "$BUILD_DIR" --parallel 4 --target trtmc_backend_trt trtmc

"$BUILD_DIR/trtmc" version
ldd "$BUILD_DIR/libtrtmc_backend_trt.so" | grep libnvinfer
```

The CLI prints the **Model Connect** version. Check that the `libnvinfer`
line resolves to the library you selected (it may use a versioned symlink in
the same directory). If compilation fails on a missing TensorRT method, check
the selected headers and whether that SDK provides the API this checkout
uses. For example, TensorRT 10.13.3.9 headers lack
`ICudaEngine::getAliasedInputTensor` and `IExecutionContext::setCommunicator`,
which this backend calls. Engine generation also depends on the GPU
architectures supported by that TensorRT distribution. If TensorRT reports
`Target GPU SM ... is not supported` while building an engine, check the
GPU on which the builder is actually running. `CMAKE_CUDA_ARCHITECTURES`
selects the native compilation target.

## Build a family and try a model

To load a bundle, add its family to the same build. For example, LFM3 uses
the standard TensorRT backend. For another family, substitute its directory
name and follow its build requirements, including any optional backends or
BYOK dependencies it uses.

```bash
FAMILY=lfm3
cmake -S . -B "$BUILD_DIR" -DTRTMC_BUILD_FAMILIES="$FAMILY"
cmake --build "$BUILD_DIR" --parallel 4 --target "trtmc_model_$FAMILY"
```

The Python **engine builder** needs bindings from the same SDK as the native
backend. The project's default pip install selects the TensorRT version pinned
in `pyproject.toml`. To keep the installed SDK, run the builder from the
checkout with matching bindings. On DRIVE Linux, install the Python 3.12 venv
package and bindings from the configured repositories first:

```bash
sudo apt-get install python3.12-venv python3-libnvinfer=11.0.1.7-1+cuda13.3
```

Create a Python environment in the checkout:

```bash
python3.12 -m venv .venv-trtmc
source .venv-trtmc/bin/activate
```

Then select the Python binding for your SDK:

- **SDK archive:** Install the Python 3.12 wheel from the archive with
  `python -m pip install --no-deps "$SDK_ROOT"/python/tensorrt-*-cp312-*.whl`.
- **DRIVE Debian packages:** Make the installed binding visible with
  `export PYTHONPATH="/usr/lib/python3.12/dist-packages${PYTHONPATH:+:$PYTHONPATH}"`.

For the LFM3 FP16 example, run the following in that environment, on the GPU
where the engine will run. The printed Python TensorRT version should match
`TRT_VERSION`.

```bash
export PYTHONPATH="$PWD/core/builder:$PWD${PYTHONPATH:+:$PYTHONPATH}"
python -c 'import sys, tensorrt as trt; print(trt.__version__, trt.__file__); sys.exit(trt.__version__ != sys.argv[1])' "$TRT_VERSION"
python -m pip install numpy safetensors ml_dtypes huggingface_hub
python -m tensorrt_model_connect build LiquidAI/LFM3-1.7B \
  --revision ac2586a34f1a1c03329dbdcdefabd8b6478ddaa7 \
  --family lfm3 --precision fp16 --max-sequence-length 512 -o "$BUILD_DIR/lfm3.bundle"
"$BUILD_DIR/trtmc" run "$BUILD_DIR/lfm3.bundle" --runtime-root "$BUILD_DIR" \
  --prompt "What is the capital of France?" --use-chat-template true \
  --enable-thinking false --max-new-tokens 16 --temperature 0 --top-k 1
```

A generated response exercises engine loading, prefill and decode on that
device. Building the native wrapper alone verifies compilation and linking.
