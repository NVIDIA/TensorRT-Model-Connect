/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <NvInferRuntime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <initializer_list>
#include <limits>
#include <mutex>
#include <new>

namespace {
__global__ void gemma_norm(const float* input, const float* weight, float* output, int width) {
    __shared__ double sums[256];
    const auto row = static_cast<std::size_t>(blockIdx.x) * width;
    double sum = 0.0;
    for (int column = threadIdx.x; column < width; column += blockDim.x) {
        const double value = input[row + column];
        sum = __dadd_rn(sum, __dmul_rn(value, value));
    }
    sums[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride; stride /= 2) {
        if (threadIdx.x < stride)
            sums[threadIdx.x] = __dadd_rn(sums[threadIdx.x], sums[threadIdx.x + stride]);
        __syncthreads();
    }
    const double variance = __ddiv_rn(sums[0], static_cast<double>(width));
    const double inverse = __ddiv_rn(1.0, __dsqrt_rn(__dadd_rn(variance, 1e-6)));
    for (int column = threadIdx.x; column < width; column += blockDim.x) {
        const double normalized = __dmul_rn(static_cast<double>(input[row + column]), inverse);
        const double scaled =
            __dmul_rn(normalized, __dadd_rn(1.0, static_cast<double>(weight[column])));
        output[row + column] = __bfloat162float(__float2bfloat16_rn(__double2float_rn(scaled)));
    }
}

__global__ void merge_experts(const float* residual, const float* shared, const float* values,
                              const float* weights, float* output, std::size_t count) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count)
        return;
    const auto row = index / 6144;
    const auto column = index % 6144;
    double sum = 0.0;
    for (int slot = 0; slot < 4; ++slot)
        sum =
            __dadd_rn(sum, __dmul_rn(static_cast<double>(values[(row * 4 + slot) * 6144 + column]),
                                     static_cast<double>(weights[row * 4 + slot])));
    const float routed = __bfloat162float(__float2bfloat16_rn(__double2float_rn(sum)));
    const float mixture = __bfloat162float(__float2bfloat16_rn(__fadd_rn(shared[index], routed)));
    output[index] = __bfloat162float(__float2bfloat16_rn(__fadd_rn(residual[index], mixture)));
}

// Reduce the router dot product in FP64, then round the logit before sigmoid.
__global__ void router_scores(const float* hidden, const float* weight, float* output) {
    __shared__ double sums[256];
    const int row = blockIdx.x;
    const int expert = blockIdx.y;
    double sum = 0.0;
    for (int column = threadIdx.x; column < 6144; column += blockDim.x)
        sum = __dadd_rn(sum, __dmul_rn(static_cast<double>(hidden[row * 6144 + column]),
                                       static_cast<double>(weight[expert * 6144 + column])));
    sums[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride; stride /= 2) {
        if (threadIdx.x < stride)
            sums[threadIdx.x] = __dadd_rn(sums[threadIdx.x], sums[threadIdx.x + stride]);
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        const double logit = __double2float_rn(sums[0]);
        output[row * 128 + expert] = __double2float_rn(__ddiv_rn(1.0, __dadd_rn(1.0, exp(-logit))));
    }
}

__global__ void router_weights(const float* selected, float* output, int rows) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows)
        return;
    double total = 0.0;
    for (int slot = 0; slot < 4; ++slot)
        total = __dadd_rn(total, static_cast<double>(selected[row * 4 + slot]));
    if (total == 0.0) {
        // The Task rejects nonfinite weights before dispatching routed experts.
        for (int slot = 0; slot < 4; ++slot)
            output[row * 4 + slot] = nanf("");
        return;
    }
    for (int slot = 0; slot < 4; ++slot)
        output[row * 4 + slot] = __double2float_rn(
            __ddiv_rn(__dmul_rn(2.0, static_cast<double>(selected[row * 4 + slot])), total));
}

// One bounded causal head per block. Preserve FP32 score/probability
// boundaries while evaluating each reduction before its rounding boundary.
__global__ void causal_attention(const float* query, const float* key, const float* value,
                                 float* output) {
    __shared__ float probabilities[128];
    __shared__ double exponentials[128];
    __shared__ float scores[128];
    const int row = blockIdx.x;
    const int head = blockIdx.y;
    const int column = threadIdx.x;
    if (column <= row) {
        double dot = 0.0;
        for (int d = 0; d < 128; ++d)
            dot = __dadd_rn(
                dot, __dmul_rn(static_cast<double>(query[(row * 64 + head) * 128 + d]),
                               static_cast<double>(key[(column * 4 + head / 16) * 128 + d])));
        scores[column] = __fmul_rn(__double2float_rn(dot), 0.08838834764831845f);
    }
    __syncthreads();
    if (column == 0) {
        float maximum = scores[0];
        for (int position = 1; position <= row; ++position)
            maximum = fmaxf(maximum, scores[position]);
        double total = 0.0;
        for (int position = 0; position <= row; ++position) {
            exponentials[position] = exp(static_cast<double>(scores[position]) - maximum);
            total = __dadd_rn(total, exponentials[position]);
        }
        for (int position = 0; position <= row; ++position)
            probabilities[position] = __double2float_rn(__ddiv_rn(exponentials[position], total));
    }
    __syncthreads();
    double sum = 0.0;
    for (int position = 0; position <= row; ++position)
        sum = __dadd_rn(
            sum, __dmul_rn(static_cast<double>(probabilities[position]),
                           static_cast<double>(value[(position * 4 + head / 16) * 128 + column])));
    output[(row * 64 + head) * 128 + column] =
        __bfloat162float(__float2bfloat16_rn(__double2float_rn(sum)));
}
// Pinned sgl-deep-gemm 0.2.7 NVFP4 pre-dispatch: per-token outer
// multiplier, FP8 per-16 scale, then FP4 codes. The outer multiplier remains
// factored until the first projection's FP32 epilogue.
__global__ void nv_input_quantize(const float* input, float* encoded, float* outer, int width) {
    __shared__ float maxima[256];
    const int row = blockIdx.x;
    float maximum = 0.0f;
    for (int column = threadIdx.x; column < width; column += blockDim.x)
        maximum = fmaxf(maximum, fabsf(input[row * width + column]));
    maxima[threadIdx.x] = maximum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride; stride /= 2) {
        if (threadIdx.x < stride)
            maxima[threadIdx.x] = fmaxf(maxima[threadIdx.x], maxima[threadIdx.x + stride]);
        __syncthreads();
    }
    const float multiplier = __fdiv_rn(fmaxf(maxima[0], 1e-4f), 2688.0f);
    const double midpoints[] = {0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0};
    const float levels[] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
    for (int column = threadIdx.x; column < width; column += blockDim.x) {
        const float value = input[row * width + column];
        float group_maximum = fabsf(value);
        for (int stride = 8; stride; stride /= 2)
            group_maximum =
                fmaxf(group_maximum, __shfl_xor_sync(0xffffffffu, group_maximum, stride, 16));
        const float raw_scale = __fdiv_rn(group_maximum, __fmul_rn(6.0f, multiplier));
        const auto sf_byte = __nv_cvt_float_to_fp8(raw_scale, __NV_SATFINITE, __NV_E4M3);
        const auto sf_half = __nv_cvt_fp8_to_halfraw(sf_byte, __NV_E4M3);
        const float scale = __half2float(__half{sf_half});
        // Compare exact dyadic boundaries in FP64, avoiding reciprocal noise
        // crossing a FP4 tie. No rounding to BF16 occurs before this quantizer.
        const double quantum =
            __dmul_rn(static_cast<double>(scale), static_cast<double>(multiplier));
        float code = 0.0f;
        for (int i = 0; i < 7; ++i) {
            const double boundary = __dmul_rn(quantum, midpoints[i]);
            if (fabs(static_cast<double>(value)) > boundary ||
                (i % 2 && fabs(static_cast<double>(value)) == boundary))
                code = levels[i + 1];
        }
        encoded[row * width + column] = copysignf(__fmul_rn(code, scale), value);
        outer[row * width + column] = multiplier;
    }
}
__global__ void rotary_position(const float* input, const float* cosine, const float* sine,
                                float* output, int heads, std::size_t count) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count)
        return;
    const int column = index % 128;
    const std::size_t row = index / (heads * 128);
    const std::size_t base = index - column;
    if (column >= 64) {
        output[index] = input[index];
        return;
    }
    const int frequency = column % 32;
    const double left = input[base + frequency];
    const double right = input[base + frequency + 32];
    const double c = cosine[row * 32 + frequency];
    const double s = sine[row * 32 + frequency];
    const double rotated = column < 32 ? __dsub_rn(__dmul_rn(left, c), __dmul_rn(right, s))
                                       : __dadd_rn(__dmul_rn(right, c), __dmul_rn(left, s));
    output[index] = __bfloat162float(__float2bfloat16_rn(__double2float_rn(rotated)));
}

constexpr char kPluginName[] = "MiniMaxM3Precision";
constexpr char kPluginVersion[] = "1";

// These values are serialized and are also used by precision.py.
enum class Operation : int32_t {
    kNorm = 0,
    kMerge = 1,
    kScores = 2,
    kAttention = 3,
    kNvInput = 4,
    kRope = 5,
    kWeights = 6,
};

bool matches(const nvinfer1::Dims& dims, std::initializer_list<int64_t> expected) noexcept {
    return dims.nbDims == static_cast<int>(expected.size()) &&
           std::equal(expected.begin(), expected.end(), dims.d);
}

bool float_linear(const nvinfer1::PluginTensorDesc& tensor) noexcept {
    return tensor.type == nvinfer1::DataType::kFLOAT &&
           tensor.format == nvinfer1::TensorFormat::kLINEAR;
}

class PrecisionPlugin final : public nvinfer1::IPluginV3,
                              public nvinfer1::IPluginV3OneCore,
                              public nvinfer1::IPluginV3OneBuild,
                              public nvinfer1::IPluginV3OneRuntime {
  public:
    explicit PrecisionPlugin(int32_t operation) noexcept : operation_(operation) {}

    const char* getPluginName() const noexcept override { return kPluginName; }
    const char* getPluginVersion() const noexcept override { return kPluginVersion; }
    const char* getPluginNamespace() const noexcept override { return ""; }

    nvinfer1::IPluginCapability*
    getCapabilityInterface(nvinfer1::PluginCapabilityType type) noexcept override {
        switch (type) {
        case nvinfer1::PluginCapabilityType::kCORE:
            return static_cast<nvinfer1::IPluginV3OneCore*>(this);
        case nvinfer1::PluginCapabilityType::kBUILD:
            return static_cast<nvinfer1::IPluginV3OneBuild*>(this);
        case nvinfer1::PluginCapabilityType::kRUNTIME:
            return static_cast<nvinfer1::IPluginV3OneRuntime*>(this);
        }
        return nullptr;
    }

    PrecisionPlugin* clone() noexcept override {
        return new (std::nothrow) PrecisionPlugin(operation_);
    }

    nvinfer1::IPluginV3* attachToContext(nvinfer1::IPluginResourceContext*) noexcept override {
        return clone();
    }

    int32_t getNbOutputs() const noexcept override {
        return operation() == Operation::kNvInput ? 2 : 1;
    }

    int32_t getOutputDataTypes(nvinfer1::DataType* outputs, int32_t output_count,
                               const nvinfer1::DataType* inputs,
                               int32_t count) const noexcept override {
        if (!inputs || !outputs || count != input_count() || output_count != getNbOutputs())
            return -1;
        if (!std::all_of(inputs, inputs + count,
                         [](auto dtype) { return dtype == nvinfer1::DataType::kFLOAT; }))
            return -1;
        std::fill_n(outputs, output_count, nvinfer1::DataType::kFLOAT);
        return 0;
    }

    int32_t getOutputShapes(const nvinfer1::DimsExprs* inputs, int32_t count,
                            const nvinfer1::DimsExprs*, int32_t shape_count,
                            nvinfer1::DimsExprs* outputs, int32_t output_count,
                            nvinfer1::IExprBuilder&) noexcept override {
        if (!inputs || !outputs || count != input_count() || shape_count != 0 ||
            output_count != getNbOutputs() || inputs[0].nbDims < 2 || inputs[0].nbDims > 3)
            return -1;
        std::fill_n(outputs, output_count, inputs[0]);
        if (operation() == Operation::kScores) {
            if (inputs[0].nbDims != 2 || inputs[1].nbDims != 2)
                return -1;
            outputs[0].d[1] = inputs[1].d[0];
        }
        return 0;
    }

    bool supportsFormatCombination(int32_t index, const nvinfer1::DynamicPluginTensorDesc* tensors,
                                   int32_t count, int32_t output_count) noexcept override {
        return tensors && count == input_count() && output_count == getNbOutputs() && index >= 0 &&
               index < count + output_count && float_linear(tensors[index].desc);
    }

    int32_t configurePlugin(const nvinfer1::DynamicPluginTensorDesc* inputs, int32_t count,
                            const nvinfer1::DynamicPluginTensorDesc* outputs,
                            int32_t output_count) noexcept override {
        if (!inputs || !outputs || count != input_count() || output_count != getNbOutputs())
            return -1;
        return 0;
    }

    int32_t onShapeChange(const nvinfer1::PluginTensorDesc* inputs, int32_t count,
                          const nvinfer1::PluginTensorDesc* outputs,
                          int32_t output_count) noexcept override {
        if (!inputs || !outputs || count != input_count() || output_count != getNbOutputs() ||
            !std::all_of(inputs, inputs + count, float_linear) ||
            !std::all_of(outputs, outputs + output_count, float_linear))
            return -1;
        return valid_shapes(inputs, outputs) ? 0 : -1;
    }

    int32_t enqueue(const nvinfer1::PluginTensorDesc* input_desc,
                    const nvinfer1::PluginTensorDesc* output_desc, const void* const* inputs,
                    void* const* outputs, void*, cudaStream_t stream) noexcept override {
        if (onShapeChange(input_desc, input_count(), output_desc, getNbOutputs()) != 0 || !inputs ||
            !outputs || !std::all_of(inputs, inputs + input_count(), nonnull) ||
            !std::all_of(outputs, outputs + getNbOutputs(), nonnull))
            return -1;

        const auto& shape = input_desc[0].dims;
        const auto rows = static_cast<int>(shape.d[0]);
        const auto input = [inputs](int index) { return static_cast<const float*>(inputs[index]); };
        auto* output = static_cast<float*>(outputs[0]);
        switch (operation()) {
        case Operation::kNorm:
            gemma_norm<<<static_cast<unsigned>(shape.nbDims == 3 ? rows * shape.d[1] : rows), 256,
                         0, stream>>>(input(0), input(1), output,
                                      static_cast<int>(shape.d[shape.nbDims - 1]));
            break;
        case Operation::kMerge: {
            const int size = rows * 6144;
            merge_experts<<<(size + 255) / 256, 256, 0, stream>>>(input(0), input(1), input(2),
                                                                  input(3), output, size);
            break;
        }
        case Operation::kScores:
            router_scores<<<dim3(rows, 128), 256, 0, stream>>>(input(0), input(1), output);
            break;
        case Operation::kAttention:
            causal_attention<<<dim3(rows, 64), 128, 0, stream>>>(input(0), input(1), input(2),
                                                                 output);
            break;
        case Operation::kNvInput:
            nv_input_quantize<<<rows, 256, 0, stream>>>(input(0), output,
                                                        static_cast<float*>(outputs[1]), 6144);
            break;
        case Operation::kRope: {
            const int heads = static_cast<int>(shape.d[1]);
            const int size = rows * heads * 128;
            rotary_position<<<(size + 255) / 256, 256, 0, stream>>>(input(0), input(1), input(2),
                                                                    output, heads, size);
            break;
        }
        case Operation::kWeights:
            router_weights<<<1, 128, 0, stream>>>(input(0), output, rows);
            break;
        }
        return cudaGetLastError() == cudaSuccess ? 0 : -1;
    }

    const nvinfer1::PluginFieldCollection* getFieldsToSerialize() noexcept override {
        return &fields_;
    }

  private:
    static bool nonnull(const void* pointer) noexcept { return pointer != nullptr; }

    Operation operation() const noexcept { return static_cast<Operation>(operation_); }

    int input_count() const noexcept {
        switch (operation()) {
        case Operation::kNorm:
        case Operation::kScores:
            return 2;
        case Operation::kMerge:
            return 4;
        case Operation::kAttention:
        case Operation::kRope:
            return 3;
        case Operation::kNvInput:
        case Operation::kWeights:
            return 1;
        }
        return 0;
    }

    bool valid_shapes(const nvinfer1::PluginTensorDesc* inputs,
                      const nvinfer1::PluginTensorDesc* outputs) const noexcept {
        const auto& shape = inputs[0].dims;
        if (shape.nbDims < 2 || shape.nbDims > 3 || shape.d[0] < 1 || shape.d[0] > 128)
            return false;
        const auto rows = shape.d[0];
        const auto& result = outputs[0].dims;
        switch (operation()) {
        case Operation::kNorm: {
            const auto width = shape.d[shape.nbDims - 1];
            if ((width != 128 && width != 6144) || !matches(inputs[1].dims, {width}))
                return false;
            if (shape.nbDims == 2)
                return matches(result, {rows, width});
            const auto heads = shape.d[1];
            return heads > 0 && heads <= std::numeric_limits<int>::max() / rows &&
                   matches(result, {rows, heads, width});
        }
        case Operation::kMerge:
            return matches(shape, {rows, 6144}) && matches(inputs[1].dims, {rows, 6144}) &&
                   matches(inputs[2].dims, {rows, 4, 6144}) && matches(inputs[3].dims, {rows, 4}) &&
                   matches(result, {rows, 6144});
        case Operation::kScores:
            return matches(shape, {rows, 6144}) && matches(inputs[1].dims, {128, 6144}) &&
                   matches(result, {rows, 128});
        case Operation::kAttention:
            return matches(shape, {rows, 64, 128}) && matches(inputs[1].dims, {rows, 4, 128}) &&
                   matches(inputs[2].dims, {rows, 4, 128}) && matches(result, {rows, 64, 128});
        case Operation::kNvInput:
            return matches(shape, {rows, 6144}) && matches(result, {rows, 6144}) &&
                   matches(outputs[1].dims, {rows, 6144});
        case Operation::kRope: {
            const auto heads = shape.d[1];
            const auto positions = inputs[1].dims.d[0];
            return (heads == 4 || heads == 64) && matches(shape, {rows, heads, 128}) &&
                   positions >= rows && positions <= 128 &&
                   matches(inputs[1].dims, {positions, 32}) &&
                   matches(inputs[2].dims, {positions, 32}) && matches(result, {rows, heads, 128});
        }
        case Operation::kWeights:
            return matches(shape, {rows, 4}) && matches(result, {rows, 4});
        }
        return false;
    }

    const int32_t operation_;
    const nvinfer1::PluginField field_{"operation", &operation_, nvinfer1::PluginFieldType::kINT32,
                                       1};
    const nvinfer1::PluginFieldCollection fields_{1, &field_};
};

class PrecisionCreator final : public nvinfer1::IPluginCreatorV3One {
  public:
    const char* getPluginName() const noexcept override { return kPluginName; }
    const char* getPluginVersion() const noexcept override { return kPluginVersion; }
    const char* getPluginNamespace() const noexcept override { return ""; }
    const nvinfer1::PluginFieldCollection* getFieldNames() noexcept override { return &fields_; }

    nvinfer1::IPluginV3* createPlugin(const char*, const nvinfer1::PluginFieldCollection* fields,
                                      nvinfer1::TensorRTPhase) noexcept override {
        if (!fields || fields->nbFields != 1 || !fields->fields)
            return nullptr;
        const auto& field = fields->fields[0];
        if (!field.name || std::strcmp(field.name, "operation") != 0 || !field.data ||
            field.type != nvinfer1::PluginFieldType::kINT32 || field.length != 1)
            return nullptr;
        int32_t operation;
        std::memcpy(&operation, field.data, sizeof(operation));
        if (operation < static_cast<int32_t>(Operation::kNorm) ||
            operation > static_cast<int32_t>(Operation::kWeights))
            return nullptr;
        return new (std::nothrow) PrecisionPlugin(operation);
    }

  private:
    const nvinfer1::PluginField field_{"operation", nullptr, nvinfer1::PluginFieldType::kINT32, 1};
    const nvinfer1::PluginFieldCollection fields_{1, &field_};
};
} // namespace

extern "C" const char* trtmc_minimax_m3_initialize_precision() noexcept {
    static PrecisionCreator creator;
    static std::mutex mutex;
    try {
        std::lock_guard<std::mutex> lock(mutex);
        auto* registry = getPluginRegistry();
        if (registry && (registry->getCreator(kPluginName, kPluginVersion, "") ||
                         registry->registerCreator(creator, "") ||
                         registry->getCreator(kPluginName, kPluginVersion, "")))
            return nullptr;
    } catch (...) {
        return "MiniMax M3 TensorRT plugin registration failed";
    }
    return "MiniMax M3 TensorRT plugin registration failed";
}
