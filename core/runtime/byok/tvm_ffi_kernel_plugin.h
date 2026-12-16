/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

// TVM-FFI kernel bridge plugin for TensorRT (IPluginV3).
// Wraps any TVM-FFI-registered function into a TRT engine graph.
// Guarded: requires both TRT and TVM-FFI at build time.

#if TRTMC_HAS_TRT && TRTMC_HAS_TVM_FFI

#include <NvInferRuntime.h>
#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace trtmc {

class TvmFfiBoundFunction;

struct TvmFfiDimensionSpec {
    int32_t value{0};
    int32_t input{-1};
    int32_t axis{-1};
};

// Parsed output specification from shape_spec JSON. A dimension can be fixed
// or inherit one input axis, independently of the other output dimensions.
struct TvmFfiOutputSpec {
    std::vector<TvmFfiDimensionSpec> dims;
    int32_t same_as_input_index{-1};
    int32_t dtype{0}; // 0 = float32, 1 = float16, 2 = bfloat16, 3 = int32
};

// Extra scalar/pointer argument passed after tensors in TVMFFIFunctionCall.
struct TvmFfiExtraArg {
    int32_t type_index{0}; // kTVMFFINone=0, kTVMFFIInt=1, kTVMFFIFloat=3, kTVMFFIOpaquePtr=4
    int64_t v_int{0};
    double v_float{0.0};
};

class TvmFfiKernelPluginV3 : public nvinfer1::IPluginV3,
                             public nvinfer1::IPluginV3OneCore,
                             public nvinfer1::IPluginV3OneBuild,
                             public nvinfer1::IPluginV3OneRuntime {
  public:
    TvmFfiKernelPluginV3(const std::string& kernel_name, const std::string& shape_spec);
    TvmFfiKernelPluginV3(const TvmFfiKernelPluginV3&) = delete;
    TvmFfiKernelPluginV3& operator=(const TvmFfiKernelPluginV3&) = delete;
    TvmFfiKernelPluginV3(TvmFfiKernelPluginV3&&) = delete;
    TvmFfiKernelPluginV3& operator=(TvmFfiKernelPluginV3&&) = delete;
    ~TvmFfiKernelPluginV3() override;

    // IPluginV3
    nvinfer1::IPluginCapability*
    getCapabilityInterface(nvinfer1::PluginCapabilityType type) noexcept override;
    TvmFfiKernelPluginV3* clone() noexcept override;

    // IPluginV3OneCore
    char const* getPluginName() const noexcept override;
    char const* getPluginVersion() const noexcept override;
    char const* getPluginNamespace() const noexcept override;

    // IPluginV3OneBuild
    int32_t getNbOutputs() const noexcept override;
    int32_t getOutputDataTypes(nvinfer1::DataType* outputTypes, int32_t nbOutputs,
                               nvinfer1::DataType const* inputTypes,
                               int32_t nbInputs) const noexcept override;
    int32_t getOutputShapes(nvinfer1::DimsExprs const* inputs, int32_t nbInputs,
                            nvinfer1::DimsExprs const* shapeInputs, int32_t nbShapeInputs,
                            nvinfer1::DimsExprs* outputs, int32_t nbOutputs,
                            nvinfer1::IExprBuilder& exprBuilder) noexcept override;
    bool supportsFormatCombination(int32_t pos, nvinfer1::DynamicPluginTensorDesc const* inOut,
                                   int32_t nbInputs, int32_t nbOutputs) noexcept override;
    int32_t configurePlugin(nvinfer1::DynamicPluginTensorDesc const* in, int32_t nbInputs,
                            nvinfer1::DynamicPluginTensorDesc const* out,
                            int32_t nbOutputs) noexcept override;
    size_t getWorkspaceSize(nvinfer1::DynamicPluginTensorDesc const* inputs, int32_t nbInputs,
                            nvinfer1::DynamicPluginTensorDesc const* outputs,
                            int32_t nbOutputs) const noexcept override;

    // IPluginV3OneRuntime
    int32_t onShapeChange(nvinfer1::PluginTensorDesc const* in, int32_t nbInputs,
                          nvinfer1::PluginTensorDesc const* out,
                          int32_t nbOutputs) noexcept override;
    int32_t enqueue(nvinfer1::PluginTensorDesc const* inputDesc,
                    nvinfer1::PluginTensorDesc const* outputDesc, void const* const* inputs,
                    void* const* outputs, void* workspace, cudaStream_t stream) noexcept override;
    nvinfer1::IPluginV3*
    attachToContext(nvinfer1::IPluginResourceContext* context) noexcept override;
    nvinfer1::PluginFieldCollection const* getFieldsToSerialize() noexcept override;

    static constexpr const char* kPLUGIN_NAME = "TvmFfiKernel";
    static constexpr const char* kPLUGIN_VERSION = "2";

  private:
    void parse_shape_spec();

    std::string kernel_name_;
    std::string shape_spec_;
    std::array<nvinfer1::PluginField, 2> serialized_fields_{};
    nvinfer1::PluginFieldCollection serialized_fields_collection_{};
    int32_t num_inputs_{0};
    int32_t num_outputs_{0};
    int64_t workspace_bytes_{0};
    std::vector<TvmFfiOutputSpec> output_specs_;
    std::vector<TvmFfiExtraArg> extra_args_;
    std::shared_ptr<const TvmFfiBoundFunction> bound_fn_;
};

} // namespace trtmc

#endif // TRTMC_HAS_TRT && TRTMC_HAS_TVM_FFI
