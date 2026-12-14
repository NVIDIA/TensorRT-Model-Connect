/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <NvInferRuntime.h>
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <cuda_runtime.h>
#include <mutex>
#include <new>

namespace trtmc::joy_echo {
namespace {
using namespace nvinfer1;
constexpr char kName[] = "JoyEchoRmsNorm";
constexpr char kVersion[] = "1";
constexpr int kWarpSize = 32;
constexpr int kThreads = 4 * kWarpSize;
constexpr int kValuesPerVector = 4;

// Preserve the FP32 accumulation order of PyTorch's fused RMSNorm for the
// aligned, contiguous rows in the fixed Echo denoiser profile.
__global__ void normalize_rows(const float* input, const float* weight, float* output, int width,
                               float epsilon) {
    const auto row = static_cast<size_t>(blockIdx.x) * width;
    const int lane = threadIdx.x;
    float partial = 0.0F;
    for (int column = lane * kValuesPerVector; column < width;
         column += kThreads * kValuesPerVector) {
#pragma unroll
        for (int i = 0; i < kValuesPerVector; ++i) {
            const float value = input[row + column + i];
            partial = fmaf(value, value, partial);
        }
    }
    for (int offset = kWarpSize / 2; offset != 0; offset /= 2)
        partial += __shfl_down_sync(0xffffffff, partial, offset);

    __shared__ float warp_sums[kThreads / kWarpSize];
    if (lane % kWarpSize == 0)
        warp_sums[lane / kWarpSize] = partial;
    __syncthreads();
    const float total = (warp_sums[0] + warp_sums[2]) + (warp_sums[1] + warp_sums[3]);
    const float inverse_rms = rsqrtf(total / static_cast<float>(width) + epsilon);
    for (int column = lane; column < width; column += kThreads)
        output[row + column] = (input[row + column] * inverse_rms) * weight[column];
}

int volume(const Dims& shape) noexcept {
    if (shape.nbDims < 1 || shape.nbDims > Dims::MAX_DIMS)
        return 0;
    int size = 1;
    for (int axis = 0; axis < shape.nbDims; ++axis) {
        if (shape.d[axis] <= 0 || shape.d[axis] > INT_MAX / size)
            return 0;
        size *= static_cast<int>(shape.d[axis]);
    }
    return size;
}

bool valid_shape(const Dims& input, const Dims& weight, const Dims& output) noexcept {
    if (volume(input) == 0 || weight.nbDims != 1 || output.nbDims != input.nbDims)
        return false;
    const auto width = input.d[input.nbDims - 1];
    return width % kValuesPerVector == 0 && weight.d[0] == width &&
           std::equal(input.d, input.d + input.nbDims, output.d);
}

class RmsNorm final : public IPluginV3,
                      public IPluginV3OneCore,
                      public IPluginV3OneBuild,
                      public IPluginV3OneRuntime {
  public:
    explicit RmsNorm(float epsilon) noexcept : epsilon_(epsilon) {}

    IPluginCapability* getCapabilityInterface(PluginCapabilityType type) noexcept override {
        switch (type) {
        case PluginCapabilityType::kCORE:
            return static_cast<IPluginV3OneCore*>(this);
        case PluginCapabilityType::kBUILD:
            return static_cast<IPluginV3OneBuild*>(this);
        case PluginCapabilityType::kRUNTIME:
            return static_cast<IPluginV3OneRuntime*>(this);
        default:
            return nullptr;
        }
    }

    RmsNorm* clone() noexcept override { return new (std::nothrow) RmsNorm(epsilon_); }
    const char* getPluginName() const noexcept override { return kName; }
    const char* getPluginVersion() const noexcept override { return kVersion; }
    const char* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return 1; }

    int32_t getOutputDataTypes(DataType* output, int32_t outputs, const DataType* input,
                               int32_t inputs) const noexcept override {
        if (inputs != 2 || outputs != 1 || input[0] != DataType::kFLOAT ||
            input[1] != DataType::kFLOAT)
            return -1;
        output[0] = DataType::kFLOAT;
        return 0;
    }

    int32_t getOutputShapes(const DimsExprs* input, int32_t inputs, const DimsExprs*,
                            int32_t shapes, DimsExprs* output, int32_t outputs,
                            IExprBuilder&) noexcept override {
        if (inputs != 2 || outputs != 1 || shapes != 0 || input[0].nbDims < 1 ||
            input[1].nbDims != 1)
            return -1;
        output[0] = input[0];
        return 0;
    }

    bool supportsFormatCombination(int32_t index, const DynamicPluginTensorDesc* tensors,
                                   int32_t inputs, int32_t outputs) noexcept override {
        return inputs == 2 && outputs == 1 && index >= 0 && index < 3 &&
               tensors[index].desc.type == DataType::kFLOAT &&
               tensors[index].desc.format == TensorFormat::kLINEAR;
    }

    int32_t configurePlugin(const DynamicPluginTensorDesc* input, int32_t inputs,
                            const DynamicPluginTensorDesc* output,
                            int32_t outputs) noexcept override {
        return inputs == 2 && outputs == 1 &&
                       valid_shape(input[0].desc.dims, input[1].desc.dims, output[0].desc.dims)
                   ? 0
                   : -1;
    }

    int32_t onShapeChange(const PluginTensorDesc* input, int32_t inputs,
                          const PluginTensorDesc* output, int32_t outputs) noexcept override {
        return inputs == 2 && outputs == 1 &&
                       valid_shape(input[0].dims, input[1].dims, output[0].dims)
                   ? 0
                   : -1;
    }

    int32_t enqueue(const PluginTensorDesc* input_desc, const PluginTensorDesc* output_desc,
                    const void* const* input, void* const* output, void*,
                    cudaStream_t stream) noexcept override {
        const auto& shape = input_desc[0].dims;
        if (!valid_shape(shape, input_desc[1].dims, output_desc[0].dims) || !input[0] ||
            !input[1] || !output[0])
            return -1;
        const int width = static_cast<int>(shape.d[shape.nbDims - 1]);
        normalize_rows<<<volume(shape) / width, kThreads, 0, stream>>>(
            static_cast<const float*>(input[0]), static_cast<const float*>(input[1]),
            static_cast<float*>(output[0]), width, epsilon_);
        return cudaGetLastError() == cudaSuccess ? 0 : -1;
    }

    RmsNorm* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    const PluginFieldCollection* getFieldsToSerialize() noexcept override { return &fields_; }

  private:
    float epsilon_;
    PluginField epsilon_field_{"epsilon", &epsilon_, PluginFieldType::kFLOAT32, 1};
    PluginFieldCollection fields_{1, &epsilon_field_};
};

class RmsNormCreator final : public IPluginCreatorV3One {
  public:
    const char* getPluginName() const noexcept override { return kName; }
    const char* getPluginVersion() const noexcept override { return kVersion; }
    const char* getPluginNamespace() const noexcept override { return ""; }
    const PluginFieldCollection* getFieldNames() noexcept override { return &fields_; }

    RmsNorm* createPlugin(const char*, const PluginFieldCollection* fields,
                          TensorRTPhase) noexcept override {
        if (!fields || fields->nbFields != 1 || !fields->fields)
            return nullptr;
        const auto& field = fields->fields[0];
        if (!field.name || std::strcmp(field.name, "epsilon") != 0 || !field.data ||
            field.type != PluginFieldType::kFLOAT32 || field.length != 1)
            return nullptr;
        float epsilon = 0.0F;
        std::memcpy(&epsilon, field.data, sizeof(epsilon));
        return std::isfinite(epsilon) && epsilon > 0.0F ? new (std::nothrow) RmsNorm(epsilon)
                                                        : nullptr;
    }

  private:
    PluginField epsilon_{"epsilon", nullptr, PluginFieldType::kFLOAT32, 1};
    PluginFieldCollection fields_{1, &epsilon_};
};
} // namespace

extern "C" bool trtmc_joy_echo_register_rms_norm() {
    static std::mutex lock;
    std::lock_guard guard(lock);
    auto* registry = getPluginRegistry();
    if (registry->getCreator(kName, kVersion, ""))
        return true;
    static RmsNormCreator creator;
    return registry->registerCreator(creator, "") || registry->getCreator(kName, kVersion, "");
}

} // namespace trtmc::joy_echo
