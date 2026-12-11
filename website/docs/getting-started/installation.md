---
title: Installation
---

Choose a build that matches the TensorRT SDK on your target.

| Path | Current boundary |
| --- | --- |
| Release wheel | Linux aarch64, Python 3.10 or 3.12, glibc 2.39 or newer, and a matching TensorRT version in the release manifest. |
| [Build with an installed TensorRT SDK](existing-tensorrt.md) | Linux x86_64 or aarch64 using your platform's CUDA toolkit and TensorRT development files, including older SDKs. |
| [Build from Source](source-build.md) | Linux x86_64 or aarch64 using the project's development environment. |

## Install a release wheel

Open `WHEEL_MANIFEST.json` in the [GitHub release assets](https://github.com/NVIDIA/TensorRT-Model-Connect/releases/latest).
Match `tensorrt_version` to your exact SDK version, then download the listed
`filename` for your Python version and architecture. If the manifest has no
match, [build with your installed SDK](existing-tensorrt.md).

```bash
python3.12 -m venv .venv-trtmc
. .venv-trtmc/bin/activate

WHEEL=/path/to/downloaded-wheel.whl
python -m pip install "$WHEEL"
```

For a `py310` wheel, create the environment with `python3.10`.
Keep this virtual environment active and continue to
[Quick Start](quick-start.md), where the CLI is checked once.

## Build and run from source

If your platform supplies TensorRT, follow [Build with an installed TensorRT
SDK](existing-tensorrt.md). To use the project's development container, follow
[Build from Source](source-build.md). Build the backend and model bundle with
the TensorRT SDK you intend to use for inference.

{/* Collaborative review anchor: batch 2. */}
