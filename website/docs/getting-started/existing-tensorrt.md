---
title: Build with an installed TensorRT SDK
description: See how the Model Connect backend wraps TensorRT and get the build command for your SDK.
---

import Diagram from '@site/src/components/Diagram';
import TensorRTBuildSelector from '@site/src/components/TensorRTBuildSelector';

Model Connect uses its Engine API to load and run engines. A shared library,
`libtrtmc_backend_trt.so`, implements that interface with TensorRT's C++ API.

<Diagram
  src="/img/diagrams/getting-started/tensorrt-sdk-wrapper.svg"
  alt="Two separate builds of the same wrapper connect the Model Connect Engine API to TensorRT 11.0.1 or 11.4."
  caption="Each column is a separate deployment. Build the same wrapper source against the headers and library of the SDK you deploy."
/>

## Get your build command

Choose how TensorRT is installed, then copy the command and run it from the
root of your Model Connect checkout. It builds the wrapper and prints its
path alongside the TensorRT library it loads.

<TensorRTBuildSelector />

Working in a terminal? `bash tools/build_trt_backend.sh --help` lists the same options.

<details>
<summary>What do I need to install first?</summary>

On Linux x86_64 or aarch64, install a C++17 compiler, Make, CMake 3.20 or
later, nlohmann_json 3.11 or later, and the CUDA development toolkit for your
SDK. Use the TensorRT development package or archive that includes
`NvInfer.h` and `libnvinfer.so`. [TensorRT downloads](https://developer.nvidia.com/tensorrt/download)

On DRIVE OS 7.2.5 Linux, enable the arm64 `d7l-target` repository and
install CUDA 13.3. Then run:

```bash
sudo apt-get install build-essential cmake nlohmann-json3-dev libnvinfer-dev=11.0.1.7-1+cuda13.3
```

[NVIDIA DRIVE SDK package instructions](https://developer.nvidia.com/docs/drive/drive-os/7.2.5/public/drive-os-linux-sdk-ea/getting-started/addtl_driveos_pkgs.html)

</details>

<details>
<summary>Will my older SDK work?</summary>

The SDK must provide the TensorRT API calls used by your Model Connect
checkout. For example, the wrapper compiles with 11.0.1.7. With 10.13.3.9,
compilation stops because its headers lack `getAliasedInputTensor` and
`setCommunicator`. Keep the resulting wrapper with the Model Connect runtime
from the same checkout. Engine builds also require a GPU supported by that
TensorRT distribution.

</details>
