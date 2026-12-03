#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

usage() {
    cat <<'HELP'
Build the native Model Connect wrapper for an installed TensorRT SDK on Linux.

bash tools/build_trt_backend.sh [options]
  --sdk-root DIR       Extracted SDK containing include/ and lib/ (default: Debian/Ubuntu packages)
  --cuda-root DIR      CUDA toolkit containing bin/nvcc (default: /usr/local/cuda)
  --sm NUMBER          Target compute capability, e.g. 110 (default: detect GPU 0)
  --trt-version X      Require matching TensorRT headers, e.g. 11.0.1.7
  --include-dir DIR    Override the TensorRT header directory
  --library FILE       Override the full path to libnvinfer.so
HELP
}

die() { echo "$*" >&2; exit 1; }

sdk_root=
cuda_root=/usr/local/cuda
sm=
expected_version=
include_dir=
library=
while (($#)); do
    if [[ "$1" == "--help" || "$1" == "-h" ]]; then
        usage
        exit 0
    fi
    [[ -n "${2:-}" ]] || die "Expected an option and value. See --help."
    case "$1" in
        --sdk-root) sdk_root=$2 ;;
        --cuda-root) cuda_root=$2 ;;
        --sm) sm=$2 ;;
        --trt-version) expected_version=$2 ;;
        --include-dir) include_dir=$2 ;;
        --library) library=$2 ;;
        *) die "Unknown option $1. See --help." ;;
    esac
    shift 2
done

if [[ -n "$sdk_root" ]]; then
    include_dir=${include_dir:-"$sdk_root/include"}
    library=${library:-"$sdk_root/lib/libnvinfer.so"}
elif [[ -z "$include_dir" || -z "$library" ]]; then
    arch=$(gcc -print-multiarch)
    include_dir=${include_dir:-"/usr/include/$arch"}
    library=${library:-"/usr/lib/$arch/libnvinfer.so"}
fi
[[ -f "$include_dir/NvInfer.h" ]] || die "Missing $include_dir/NvInfer.h. Set --sdk-root or --include-dir."
[[ -f "$library" ]] || die "Missing $library. Install the TensorRT development package or set --library."
[[ -x "$cuda_root/bin/nvcc" ]] || die "Missing $cuda_root/bin/nvcc. Set --cuda-root."
if [[ -z "$sm" ]]; then
    capability=$(nvidia-smi -i 0 --query-gpu=compute_cap --format=csv,noheader) || die "Supply the target GPU with --sm."
    sm=${capability/./}
fi
[[ "$sm" =~ ^[1-9][0-9]{1,2}$ ]] || die "Expected a numeric SM such as 89 or 110; received '$sm'."
version=$(printf '%s\n' 'NV_TENSORRT_MAJOR NV_TENSORRT_MINOR NV_TENSORRT_PATCH NV_TENSORRT_BUILD' | \
    c++ -E -P -x c++ -I"$include_dir" -include NvInferVersion.h - | tail -1 | tr ' ' '.')
[[ -z "$expected_version" || "$expected_version" == "$version" ]] || \
    die "Expected TensorRT $expected_version; headers in $include_dir report $version."

source_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
build_dir=$(mktemp -d "$source_dir/build-trt-$version-sm$sm.XXXXXX")
cuda_root=$(realpath "$cuda_root")
include_dir=$(realpath "$include_dir")
library=$(realpath -s "$library")
export LD_LIBRARY_PATH="$(dirname "$library"):$cuda_root/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
echo "Building the wrapper for TensorRT $version, SM$sm in $build_dir"
cmake -S "$source_dir" -B "$build_dir" \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="$sm" \
    -DCMAKE_CUDA_COMPILER="$cuda_root/bin/nvcc" -DCUDAToolkit_ROOT="$cuda_root" \
    -DTRTMC_TRT_INCLUDE_DIR="$include_dir" -DTRTMC_TRT_LIBRARY="$library" \
    -DTRTMC_BUILD_FAMILIES="" -DTRTMC_ENABLE_BYOK=OFF \
    -DTRTMC_BUILD_TESTS=OFF -DTRTMC_BUILD_EXAMPLES=OFF
cmake --build "$build_dir" --parallel 4 --target trtmc_backend_trt

wrapper="$build_dir/libtrtmc_backend_trt.so"
resolved=$(ldd "$wrapper" | sed -n 's/^[[:space:]]*libnvinfer\.so[^ ]* => \(.*\) (0x[[:xdigit:]]*)$/\1/p')
[[ -f "$resolved" && "$resolved" -ef "$library" ]] || die "Expected $library; the wrapper resolves libnvinfer to '$resolved'."
printf 'Wrapper: %s\nTensorRT library: %s\n' "$wrapper" "$resolved"
