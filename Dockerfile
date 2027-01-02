# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

FROM nvidia/cuda:13.5.0-devel-ubuntu24.04@sha256:d3fa71793540a2b76ab227ee00016e754da2758b7a51b49bc8a72543af5a8bc2

ARG ARCH=aarch64
ARG TORCH_CUDA_ARCH_LIST=10.0

ENV DEBIAN_FRONTEND=noninteractive
ENV TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST}
ENV OMPI_ALLOW_RUN_AS_ROOT=1
ENV OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1

RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential \
      ca-certificates \
      cmake \
      curl \
      git \
      gnupg \
      jq \
      libgl1 \
      libglib2.0-0t64 \
      ninja-build \
      nlohmann-json3-dev \
      libicu-dev \
      libjpeg-turbo8-dev \
      libopencv-core-dev \
      libopencv-imgproc-dev \
      libsentencepiece-dev \
      libzstd-dev \
      openmpi-bin \
      patchelf \
      pkg-config \
      python3.12 \
      python3.12-dev \
      python3.12-venv \
      "libnvinfer-dev=11.5.0.63-1+cuda13.5" \
      "libnvinfer-headers-dev=11.5.0.63-1+cuda13.5" \
      "libnvinfer-headers-plugin-dev=11.5.0.63-1+cuda13.5" \
      "libnvinfer-safe-headers-dev=11.5.0.63-1+cuda13.5" \
      "libnvinfer-plugin11=11.5.0.63-1+cuda13.5" \
      "libnvinfer11=11.5.0.63-1+cuda13.5" \
      "libnvonnxparsers-dev=11.5.0.63-1+cuda13.5" \
      "libnvonnxparsers11=11.5.0.63-1+cuda13.5" \
    && rm -rf /var/lib/apt/lists/*

ENV VIRTUAL_ENV=/opt/venv
ENV PATH=/opt/venv/bin:$PATH
COPY requirements/base.txt /tmp/trtmc-base-requirements.txt
COPY tools/ci/docker_image.py /tmp/trtmc-docker-image.py
RUN python3.12 -m venv "$VIRTUAL_ENV" \
    && pip install --upgrade pip \
    && pip install \
      "torch==2.12.0+cu130" \
      "torchvision==0.27.0+cu130" \
      "torchaudio==2.11.0+cu130" \
      --index-url https://download.pytorch.org/whl/cu130 \
    && pip install --requirement /tmp/trtmc-base-requirements.txt \
    && pip install \
      "apache-tvm-ffi==0.1.12" \
      "clang-format==22.1.8" \
      "cuda-python==13.0.3" \
      "cuda-tile==1.8.1" \
      "huggingface_hub==1.21.0" \
      "jsonschema==4.26.0" \
      "lizard==1.21.2" \
      "ml_dtypes>=0.4" \
      "numpy>=1.24,<2.5" \
      "onnx>=1.16" \
      "Pillow" \
      "protobuf" \
      "pybind11==2.13.6" \
      "pybind11-stubgen==2.4.2" \
      "pytest>=7.3,<9" \
      "PyYAML>=6.0" \
      "ruff==0.16.4" \
      "safetensors>=0.4" \
      "scikit-build-core==0.8.2" \
      "sentencepiece>=0.1.99" \
      "setuptools>=80,<82" \
      "tensorrt==11.5.0.63" \
      "tokenizers" \
      "transformers==5.2.0" \
    && pip install --force-reinstall \
      "torch==2.12.0+cu130" \
      "torchvision==0.27.0+cu130" \
      "torchaudio==2.11.0+cu130" \
      --index-url https://download.pytorch.org/whl/cu130 \
    && pip install "setuptools>=80,<82" "cuda-python==13.0.3" \
    && python3.12 /tmp/trtmc-docker-image.py repair-cusparselt-wheel \
    && pip check

ENV TRT_LIB_DIR=/opt/venv/lib/python3.12/site-packages/tensorrt_libs
ENV NCCL_LIB_DIR=/opt/venv/lib/python3.12/site-packages/nvidia/nccl/lib
ENV TVM_FFI_LIB_DIR=/opt/venv/lib/python3.12/site-packages/tvm_ffi/lib
ENV TRT_INC_DIR=/usr/include/$ARCH-linux-gnu
ENV LD_LIBRARY_PATH=$TRT_LIB_DIR:$NCCL_LIB_DIR:$TVM_FFI_LIB_DIR:/usr/local/cuda/lib64

RUN python3.12 -c \
      "import importlib.metadata as m, tensorrt, torch, transformers, tvm_ffi; assert tensorrt.__version__ == '11.5.0.63'; assert torch.__version__ == '2.12.0+cu130'; assert transformers.__version__ == '5.2.0'; assert m.version('cuda-tile') == '1.8.1'; assert m.version('conan-py-build') == '0.4.3'; assert m.version('apache-tvm-ffi') == '0.1.12'; assert 80 <= int(m.version('setuptools').split('.', 1)[0]) < 82" \
    && test -f "$TRT_INC_DIR/NvInferVersion.h" \
    && test -f "$TRT_LIB_DIR/libnvinfer.so.11" \
    && test -f "$TRT_LIB_DIR/libnvonnxparser.so.11" \
    && test -f "$NCCL_LIB_DIR/libnccl.so.2" \
    && test -f "$TVM_FFI_LIB_DIR/libtvm_ffi.so" \
    && HWLOC_COMPONENTS=-gl mpirun --tag-output -np 1 true

WORKDIR /workspace/tensorrt-model-connect
CMD ["bash"]
