#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Run from the source checkout. Keep model inputs and build results out of examples/.
set -euo pipefail
cd "$(dirname "$0")/../.."
example="$PWD/examples/private_model"
lab="$PWD/build-private-resnet18"
family="$PWD/families/private_resnet18"
export USER="${USER:-developer}" HF_HUB_OFFLINE=1
export PYTHONPATH="$PWD/core/builder:$PWD"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

case "${1:-}" in
  prepare)
    python3 -c 'import onnx, tensorrt, torch, torchvision, pytest, safetensors, PIL; print("TensorRT", tensorrt.__version__, "PyTorch", torch.__version__)'
    python3 "$example/reference.py" "${2:?Supply the local ResNet-18 checkpoint directory}" "$lab"
    ;;
  install)
    # Leave an agent's implementation alone.
    if [[ -e "$family" ]]; then
      echo "Family already exists at $family. Review it and continue with build." >&2
      exit 1
    fi
    template="$example/private_resnet18"
    mkdir "$family"
    cp -R "$template/model.py" "$template/runtime" "$family/"
    sed 's/@MODEL_TYPE@/private_resnet18/g' "$template/support.py.in" > "$family/support.py"
    echo "Installed families/private_resnet18"
    ;;
  build)
    for file in "$family"/{support.py,model.py,runtime/CMakeLists.txt} "$lab/checkpoint"/{config.json,model.safetensors}; do
      [[ -f "$file" ]] || { echo "Missing $file. Complete prepare and create the family first." >&2; exit 1; }
    done
    sm=$(nvidia-smi -i 0 --query-gpu=compute_cap --format=csv,noheader | tr -d '.[:space:]')
    cmake -S . -B "$lab/native" -G Ninja \
      -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="${sm}-real" \
      -DTRTMC_BUILD_FAMILIES=private_resnet18 -DTRTMC_ENABLE_BYOK=OFF \
      -DTRTMC_BUILD_TESTS=OFF -DTRTMC_BUILD_EXAMPLES=OFF
    cmake --build "$lab/native" --parallel 8 --target trtmc trtmc_backend_trt trtmc_model_private_resnet18
    python3 -m tensorrt_model_connect build "$lab/checkpoint" \
      --precision fp32 --output "$lab/resnet18.bundle"
    "$lab/native/trtmc" inspect "$lab/resnet18.bundle"
    mkdir -p "$lab/deploy"
    cp "$lab/native"/{trtmc,libtrtmc_core.so,libtrtmc_runtime.so,libtrtmc_c.so.1} "$lab/deploy/"
    cp "$lab/native"/{libtrtmc_backend_trt.so,libtrtmc_model_private_resnet18.so} "$lab/deploy/"
    cp "$lab/resnet18.bundle" "$lab/deploy/"
    ;;
  compare|mismatch)
    [[ -x "$lab/deploy/trtmc" ]] || { echo "Run build before comparing." >&2; exit 1; }
    testfile="$family/tests/test_private_resnet18_e2e.py"
    mkdir -p "$family/tests"
    if [[ -e "$testfile" ]]; then
      cmp "$example/compare.py" "$testfile" || { echo "Refusing to replace $testfile" >&2; exit 1; }
    else
      cp "$example/compare.py" "$testfile"
    fi
    export TRTMC_E2E_ARTIFACT_DIR
    TRTMC_E2E_ARTIFACT_DIR=$(mktemp -d "$lab/results.XXXXXXXX")
    status=0
    export RESNET18_INPUTS="$lab/inputs"
    if [[ "$1" == mismatch ]]; then
      # Isolate one wrong request without changing the weights or the expected output.
      export RESNET18_INPUTS="$TRTMC_E2E_ARTIFACT_DIR"
      cp "$lab/inputs/lighthouse.png" "$RESNET18_INPUTS/car.png"
      python3 -m pytest -q "$testfile" -k car || status=$?
    else
      python3 -m pytest -q "$testfile" || status=$?
    fi
    python3 -m tools.e2e_report "$TRTMC_E2E_ARTIFACT_DIR" -o "$TRTMC_E2E_ARTIFACT_DIR/report.html"
    exit "$status"
    ;;
  *)
    echo "Usage: bash examples/private_model/run.sh {prepare CHECKPOINT_DIR|install|build|compare|mismatch}" >&2
    exit 2
    ;;
esac
