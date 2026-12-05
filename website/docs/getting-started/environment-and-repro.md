---
title: System Requirements
description: Verify the host before installing TensorRT-Model-Connect.
---

TensorRT-Model-Connect requires a compatible NVIDIA GPU software stack. Choose
one installation path:

| Path | Current boundary |
| --- | --- |
| Release wheel | Linux aarch64, Python 3.10 or 3.12, glibc 2.39 or newer, and a matching TensorRT version in the release's `WHEEL_MANIFEST.json`. |
| [Build with an installed TensorRT SDK](existing-tensorrt.md) | Linux x86_64 or aarch64, a C++ toolchain, CUDA development tools, and matching TensorRT headers and libraries. |
| Source build in Docker | Linux x86_64 or aarch64 with Docker, NVIDIA Container Toolkit, and enough disk space for the image and bundle. |

x86_64 release wheels are not published yet. x86_64 users should use the
source-build path.

## Check the host

Check the host architecture and GPU. Use your platform's GPU tools if it
does not provide `nvidia-smi`.

```bash
uname -m
nvidia-smi
```

For the container build, check the Docker installation.

```bash
docker --version
```

Wheel users following the first-time Python 3.12 path instead check:

```bash
getconf GNU_LIBC_VERSION
python3.12 --version
```

Confirm that:

- the host architecture matches the selected path;
- the NVIDIA driver sees the target GPU;
- Docker and NVIDIA Container Toolkit are available for a container build; and
- the wheel's Python and glibc requirements are met for a wheel install.

Do not mix binaries, bundles, or TensorRT libraries from different TensorRT
cohorts.

Continue with the [installed SDK](existing-tensorrt.md), [development
container](source-build.md), or [release wheel](installation.md) instructions.

## Common boundaries

| Symptom | Check first |
| --- | --- |
| `nvidia-smi` fails | Host driver or GPU access. |
| Docker cannot see the GPU | NVIDIA Container Toolkit configuration. |
| Wheel is incompatible | Architecture, Python, glibc, and TensorRT cohort. |
| Hugging Face returns 401/403/not found | Model ID, network, authentication, and gated access. |
| CMake cannot find CUDA or TensorRT | Check the compiler, include directory, and library paths in the [installed SDK guide](existing-tensorrt.md). |
| TensorRT reports an ABI mismatch | Build and run in a compatible TensorRT cohort. |

{/* Collaborative review anchor: batch 2. */}
