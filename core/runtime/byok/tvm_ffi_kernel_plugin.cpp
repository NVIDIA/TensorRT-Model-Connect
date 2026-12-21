/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// TVM-FFI kernel bridge plugin implementation (IPluginV3).

#if TRTMC_HAS_TRT && TRTMC_HAS_TVM_FFI

#include "runtime/byok/tvm_ffi_kernel_plugin.h"

#include "runtime/byok/tvm_ffi_function.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cuda_runtime_api.h>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <tvm/ffi/c_api.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <utility>
#include <vector>

namespace trtmc {

// ---------------------------------------------------------------------------
// shape_spec parsing helpers (kept small for low CCN)
// ---------------------------------------------------------------------------

namespace {} // namespace
// ---------------------------------------------------------------------------
// Construction
// ---------------------------------------------------------------------------

TvmFfiKernelPluginV3::TvmFfiKernelPluginV3(const std::string& kernel_name,
                                           const std::string& shape_spec)
    : kernel_name_(kernel_name), shape_spec_(shape_spec) {
    parse_shape_spec();
    serialized_fields_ = {{
        {"kernel_name", kernel_name_.data(), nvinfer1::PluginFieldType::kCHAR,
         static_cast<int32_t>(kernel_name_.size())},
        {"shape_spec", shape_spec_.data(), nvinfer1::PluginFieldType::kCHAR,
         static_cast<int32_t>(shape_spec_.size())},
    }};
    serialized_fields_collection_ = {static_cast<int32_t>(serialized_fields_.size()),
                                     serialized_fields_.data()};
}

TvmFfiKernelPluginV3::~TvmFfiKernelPluginV3() = default;

namespace {

/// @brief Parse and validate a same-as-input dimension reference.
static int32_t parse_input_index(const std::string& dims) {
    const char* first = dims.data() + 14;
    const char* last = dims.data() + dims.size();
    int32_t input_index = -1;
    const auto [end, error] = std::from_chars(first, last, input_index);
    if (first == last || error != std::errc{} || end != last || input_index < 0) {
        throw std::runtime_error("Invalid TvmFfiKernelPlugin output input index");
    }
    return input_index;
}

int32_t shape_integer(const nlohmann::json& value, int64_t minimum, int64_t maximum) {
    if (!value.is_number_integer())
        throw std::runtime_error("TvmFfiKernelPlugin shape index must be an integer");
    const auto number = value.get<int64_t>();
    if (number < minimum || number > maximum)
        throw std::runtime_error("TvmFfiKernelPlugin shape index is out of range");
    return static_cast<int32_t>(number);
}

TvmFfiDimensionSpec parse_dimension(const nlohmann::json& dimension) {
    if (dimension.is_number_integer())
        return {shape_integer(dimension, 1, std::numeric_limits<int32_t>::max()), -1, -1};
    if (!dimension.is_object() || dimension.size() != 2 || !dimension.contains("input") ||
        !dimension.contains("axis"))
        throw std::runtime_error(
            "TvmFfiKernelPlugin dimension must be an integer or input/axis reference");
    return {0, shape_integer(dimension.at("input"), 0, std::numeric_limits<int32_t>::max()),
            shape_integer(dimension.at("axis"), 0, 7)};
}

/// @brief Decode inherited, fixed or input-axis output dimensions from JSON.
static void parse_dims(TvmFfiOutputSpec& spec, const nlohmann::json& dims_obj) {
    if (dims_obj.is_string()) {
        std::string dims_str = dims_obj.get<std::string>();
        if (dims_str.rfind("same_as_input_", 0) != 0)
            throw std::runtime_error("TvmFfiKernelPlugin output dims string is invalid");
        spec.same_as_input_index = parse_input_index(dims_str);
    } else if (dims_obj.is_array()) {
        if (dims_obj.empty() || dims_obj.size() > 8)
            throw std::runtime_error("TvmFfiKernelPlugin output rank must be between 1 and 8");
        spec.same_as_input_index = -1;
        for (const auto& dimension : dims_obj)
            spec.dims.push_back(parse_dimension(dimension));
    } else {
        throw std::runtime_error("TvmFfiKernelPlugin output dims must be an array or input ref");
    }
}

static int32_t parse_dtype(const std::string& dt) {
    if (dt == "float32") {
        return 0;
    } else if (dt == "bfloat16" || dt == "bf16") {
        return 2;
    } else if (dt == "float16" || dt == "half") {
        return 1;
    } else if (dt == "int32") {
        return 3;
    }
    throw std::runtime_error("TvmFfiKernelPlugin output dtype is unsupported: " + dt);
}

static TvmFfiOutputSpec parse_output_spec(const nlohmann::json& obj) {
    if (!obj.is_object() || obj.size() != 2 || !obj.contains("dims") || !obj.contains("dtype") ||
        !obj.at("dtype").is_string()) {
        throw std::runtime_error("TvmFfiKernelPlugin output requires only dims and dtype");
    }
    TvmFfiOutputSpec spec;
    parse_dims(spec, obj.at("dims"));
    spec.dtype = parse_dtype(obj.at("dtype").get<std::string>());
    return spec;
}

static TvmFfiExtraArg parse_empty_extra_arg(const nlohmann::json& obj, int32_t type) {
    if (obj.size() != 1)
        throw std::runtime_error("TvmFfiKernelPlugin pointer/none arg cannot have a value");
    TvmFfiExtraArg arg;
    arg.type_index = type;
    return arg;
}

static TvmFfiExtraArg parse_int_extra_arg(const nlohmann::json& obj) {
    if (obj.size() != 2 || !obj.contains("value") || !obj.at("value").is_number_integer())
        throw std::runtime_error("TvmFfiKernelPlugin int arg requires an integer value");
    TvmFfiExtraArg arg;
    arg.type_index = kTVMFFIInt;
    arg.v_int = obj.at("value").get<int64_t>();
    return arg;
}

static TvmFfiExtraArg parse_float_extra_arg(const nlohmann::json& obj) {
    if (obj.size() != 2 || !obj.contains("value") || !obj.at("value").is_number())
        throw std::runtime_error("TvmFfiKernelPlugin float arg requires a numeric value");
    TvmFfiExtraArg arg;
    arg.type_index = kTVMFFIFloat;
    arg.v_float = obj.at("value").get<double>();
    if (!std::isfinite(arg.v_float))
        throw std::runtime_error("TvmFfiKernelPlugin float arg must be finite");
    return arg;
}

static TvmFfiExtraArg parse_extra_arg(const nlohmann::json& obj) {
    if (!obj.is_object() || !obj.contains("type") || !obj.at("type").is_string())
        throw std::runtime_error("TvmFfiKernelPlugin extra arg must declare a type");
    const std::string type = obj.at("type").get<std::string>();
    if (type == "none")
        return parse_empty_extra_arg(obj, kTVMFFINone);
    if (type == "ptr")
        return parse_empty_extra_arg(obj, kTVMFFIOpaquePtr);
    if (type == "int")
        return parse_int_extra_arg(obj);
    if (type == "float")
        return parse_float_extra_arg(obj);
    throw std::runtime_error("TvmFfiKernelPlugin extra arg type is unsupported: " + type);
}

static std::vector<TvmFfiOutputSpec> parse_output_specs_array(const nlohmann::json& j,
                                                              int32_t num_outputs) {
    if (!j.at("outputs").is_array() ||
        j.at("outputs").size() != static_cast<std::size_t>(num_outputs)) {
        throw std::runtime_error("TvmFfiKernelPlugin outputs count does not match num_outputs");
    }
    std::vector<TvmFfiOutputSpec> specs;
    for (const auto& output : j.at("outputs"))
        specs.push_back(parse_output_spec(output));
    return specs;
}

static std::vector<TvmFfiExtraArg> parse_extra_args_array(const nlohmann::json& j) {
    std::vector<TvmFfiExtraArg> args;
    if (j.contains("extra_args")) {
        if (!j.at("extra_args").is_array())
            throw std::runtime_error("TvmFfiKernelPlugin extra_args must be an array");
        for (const auto& obj : j.at("extra_args")) {
            args.push_back(parse_extra_arg(obj));
        }
    }
    return args;
}

static void validate_parsed_specs(int32_t num_inputs, int32_t num_outputs, int64_t workspace_bytes,
                                  const std::vector<TvmFfiOutputSpec>& output_specs) {
    if (num_inputs <= 0 || num_outputs <= 0 || workspace_bytes < 0 ||
        output_specs.size() != static_cast<std::size_t>(num_outputs)) {
        throw std::runtime_error("Invalid TvmFfiKernelPlugin shape specification");
    }
    for (const auto& output : output_specs) {
        if (output.same_as_input_index < -1 || output.same_as_input_index >= num_inputs) {
            throw std::runtime_error("TvmFfiKernelPlugin output input index is out of range");
        }
        for (const auto& dimension : output.dims) {
            if (dimension.input >= num_inputs)
                throw std::runtime_error(
                    "TvmFfiKernelPlugin dimension input index is out of range");
        }
    }
}

void validate_shape_document(const nlohmann::json& document) {
    if (document.is_discarded() || !document.is_object())
        throw std::runtime_error("TvmFfiKernelPlugin shape specification must be valid JSON");
    constexpr std::array<const char*, 4> required{"num_inputs", "num_outputs", "outputs",
                                                  "workspace_bytes"};
    for (const char* field : required) {
        if (!document.contains(field))
            throw std::runtime_error("TvmFfiKernelPlugin shape specification is missing a field");
    }
    for (auto field = document.begin(); field != document.end(); ++field) {
        const bool known =
            std::find(required.begin(), required.end(), field.key()) != required.end();
        if (!known && field.key() != "extra_args")
            throw std::runtime_error("TvmFfiKernelPlugin shape specification has an unknown field");
    }
}

template <typename Value>
Value require_integer(const nlohmann::json& document, const char* field) {
    if (!document.at(field).is_number_integer())
        throw std::runtime_error("TvmFfiKernelPlugin shape integer field is invalid");
    return document.at(field).get<Value>();
}

} // namespace

void TvmFfiKernelPluginV3::parse_shape_spec() {
    nlohmann::json j = nlohmann::json::parse(shape_spec_, nullptr, false);
    validate_shape_document(j);
    num_inputs_ = require_integer<int32_t>(j, "num_inputs");
    num_outputs_ = require_integer<int32_t>(j, "num_outputs");
    workspace_bytes_ = require_integer<int64_t>(j, "workspace_bytes");

    output_specs_ = parse_output_specs_array(j, num_outputs_);
    extra_args_ = parse_extra_args_array(j);

    validate_parsed_specs(num_inputs_, num_outputs_, workspace_bytes_, output_specs_);
}

namespace {

constexpr std::size_t kWorkspaceAlignment = 256U;

void* align_workspace(void* workspace) noexcept {
    const auto raw = reinterpret_cast<std::uintptr_t>(workspace);
    constexpr auto mask = static_cast<std::uintptr_t>(kWorkspaceAlignment - 1U);
    return reinterpret_cast<void*>((raw + mask) & ~mask);
}

nvinfer1::DataType spec_dtype_to_trt(int32_t dtype) noexcept {
    switch (dtype) {
    case 0:
        return nvinfer1::DataType::kFLOAT;
    case 1:
        return nvinfer1::DataType::kHALF;
    case 2:
        return nvinfer1::DataType::kBF16;
    case 3:
        return nvinfer1::DataType::kINT32;
    default:
        return nvinfer1::DataType::kFLOAT;
    }
}

bool is_supported_dtype(nvinfer1::DataType dtype) noexcept {
    return dtype == nvinfer1::DataType::kFLOAT || dtype == nvinfer1::DataType::kHALF ||
           dtype == nvinfer1::DataType::kBF16 || dtype == nvinfer1::DataType::kINT32;
}

bool resolve_output_shape(const TvmFfiOutputSpec& spec, nvinfer1::DimsExprs const* inputs,
                          int32_t nbInputs, nvinfer1::IExprBuilder& exprBuilder,
                          nvinfer1::DimsExprs& out) noexcept {
    if (spec.same_as_input_index >= 0) {
        out = inputs[spec.same_as_input_index];
        return true;
    }
    out.nbDims = static_cast<int32_t>(spec.dims.size());
    for (int32_t d = 0; d < out.nbDims; ++d) {
        const auto& dimension = spec.dims[static_cast<std::size_t>(d)];
        if (dimension.input >= 0) {
            if (dimension.input >= nbInputs || dimension.axis >= inputs[dimension.input].nbDims)
                return false;
            out.d[d] = inputs[dimension.input].d[dimension.axis];
        } else {
            out.d[d] = exprBuilder.constant(dimension.value);
        }
    }
    return true;
}

} // namespace

// ---------------------------------------------------------------------------
// IPluginV3 / IPluginV3OneCore
// ---------------------------------------------------------------------------

nvinfer1::IPluginCapability*
TvmFfiKernelPluginV3::getCapabilityInterface(nvinfer1::PluginCapabilityType type) noexcept {
    switch (type) {
    case nvinfer1::PluginCapabilityType::kCORE:
        return static_cast<nvinfer1::IPluginV3OneCore*>(this);
    case nvinfer1::PluginCapabilityType::kBUILD:
        return static_cast<nvinfer1::IPluginV3OneBuild*>(this);
    case nvinfer1::PluginCapabilityType::kRUNTIME:
        return static_cast<nvinfer1::IPluginV3OneRuntime*>(this);
    default:
        return nullptr;
    }
}

TvmFfiKernelPluginV3* TvmFfiKernelPluginV3::clone() noexcept {
    try {
        // Start clones unbound so concurrent enqueue and context attachment never race on
        // bound_fn_, and each execution context resolves lazily on first enqueue.
        return new TvmFfiKernelPluginV3(kernel_name_, shape_spec_);
    } catch (...) {
        return nullptr;
    }
}

char const* TvmFfiKernelPluginV3::getPluginName() const noexcept {
    return kPLUGIN_NAME;
}

char const* TvmFfiKernelPluginV3::getPluginVersion() const noexcept {
    return kPLUGIN_VERSION;
}

char const* TvmFfiKernelPluginV3::getPluginNamespace() const noexcept {
    return "";
}

// ---------------------------------------------------------------------------
// IPluginV3OneBuild
// ---------------------------------------------------------------------------

int32_t TvmFfiKernelPluginV3::getNbOutputs() const noexcept {
    return num_outputs_;
}

int32_t TvmFfiKernelPluginV3::getOutputDataTypes(nvinfer1::DataType* outputTypes, int32_t nbOutputs,
                                                 nvinfer1::DataType const*,
                                                 int32_t nbInputs) const noexcept {
    if (outputTypes == nullptr || nbInputs != num_inputs_ || nbOutputs != num_outputs_) {
        return -1;
    }
    for (int32_t i = 0; i < nbOutputs; ++i) {
        outputTypes[i] = spec_dtype_to_trt(output_specs_[static_cast<std::size_t>(i)].dtype);
    }
    return 0;
}

int32_t TvmFfiKernelPluginV3::getOutputShapes(nvinfer1::DimsExprs const* inputs, int32_t nbInputs,
                                              nvinfer1::DimsExprs const* /*shapeInputs*/,
                                              int32_t nbShapeInputs, nvinfer1::DimsExprs* outputs,
                                              int32_t nbOutputs,
                                              nvinfer1::IExprBuilder& exprBuilder) noexcept {
    if (inputs == nullptr || outputs == nullptr || nbInputs != num_inputs_ || nbShapeInputs != 0 ||
        nbOutputs != num_outputs_) {
        return -1;
    }
    for (int32_t i = 0; i < nbOutputs; ++i) {
        if (!resolve_output_shape(output_specs_[static_cast<std::size_t>(i)], inputs, nbInputs,
                                  exprBuilder, outputs[i])) {
            return -1;
        }
    }
    return 0;
}

bool TvmFfiKernelPluginV3::supportsFormatCombination(int32_t pos,
                                                     nvinfer1::DynamicPluginTensorDesc const* inOut,
                                                     int32_t nbInputs, int32_t nbOutputs) noexcept {
    if (inOut == nullptr || nbInputs != num_inputs_ || nbOutputs != num_outputs_ || pos < 0 ||
        pos >= nbInputs + nbOutputs) {
        return false;
    }
    const auto& desc = inOut[pos].desc;
    return desc.format == nvinfer1::TensorFormat::kLINEAR && is_supported_dtype(desc.type);
}

int32_t TvmFfiKernelPluginV3::configurePlugin(nvinfer1::DynamicPluginTensorDesc const*, int32_t,
                                              nvinfer1::DynamicPluginTensorDesc const*,
                                              int32_t) noexcept {
    return 0;
}

size_t TvmFfiKernelPluginV3::getWorkspaceSize(nvinfer1::DynamicPluginTensorDesc const*, int32_t,
                                              nvinfer1::DynamicPluginTensorDesc const*,
                                              int32_t) const noexcept {
    return workspace_bytes_ > 0 ? static_cast<size_t>(workspace_bytes_) + (kWorkspaceAlignment - 1U)
                                : 0U;
}

// ---------------------------------------------------------------------------
// IPluginV3OneRuntime
// ---------------------------------------------------------------------------

int32_t TvmFfiKernelPluginV3::onShapeChange(nvinfer1::PluginTensorDesc const*, int32_t,
                                            nvinfer1::PluginTensorDesc const*, int32_t) noexcept {
    return 0;
}

nvinfer1::IPluginV3*
TvmFfiKernelPluginV3::attachToContext(nvinfer1::IPluginResourceContext* /*context*/) noexcept {
    return clone();
}

nvinfer1::PluginFieldCollection const* TvmFfiKernelPluginV3::getFieldsToSerialize() noexcept {
    return &serialized_fields_collection_;
}

namespace {

void report_tvm_ffi_error(const std::string& kernel_name) {
    TVMFFIObjectHandle err_obj = nullptr;
    TVMFFIErrorMoveFromRaised(&err_obj);
    if (err_obj != nullptr) {
        auto* cell = reinterpret_cast<const TVMFFIErrorCell*>(
            static_cast<const char*>(static_cast<const void*>(err_obj)) + sizeof(TVMFFIObject));
        if (cell->message.data != nullptr && cell->message.size > 0) {
            std::cerr << "[TvmFfiKernelPlugin] " << kernel_name << ": "
                      << std::string(cell->message.data,
                                     static_cast<std::size_t>(cell->message.size))
                      << '\n';
        }
        TVMFFIObjectDecRef(err_obj);
    }
}

constexpr int32_t kMaxTensorRank = 8;

// Keep explicit DLPack shape and contiguous-stride storage alive for the FFI
// call. CuTe's TVM-FFI wrapper reads both arrays.
bool fill_dl_tensor(DLTensor& t, int64_t* shape, int64_t* strides, void* data,
                    const nvinfer1::PluginTensorDesc& desc, int device_id) {
    if (desc.dims.nbDims < 0 || desc.dims.nbDims > kMaxTensorRank)
        return false;
    int64_t stride = 1;
    for (int32_t dim = desc.dims.nbDims - 1; dim >= 0; --dim) {
        if (desc.dims.d[dim] < 0)
            return false;
        shape[dim] = desc.dims.d[dim];
        strides[dim] = stride;
        stride *= shape[dim];
    }
    t.data = data;
    t.device = {kDLCUDA, device_id};
    t.ndim = desc.dims.nbDims;
    t.shape = shape;
    t.strides = strides;
    t.byte_offset = 0;
    if (desc.type == nvinfer1::DataType::kFLOAT)
        t.dtype = DLDataType{kDLFloat, 32, 1};
    else if (desc.type == nvinfer1::DataType::kBF16)
        t.dtype = DLDataType{kDLBfloat, 16, 1};
    else if (desc.type == nvinfer1::DataType::kINT32)
        t.dtype = DLDataType{kDLInt, 32, 1};
    else
        t.dtype = DLDataType{kDLFloat, 16, 1};
    return true;
}

// Bind tensor descriptors to DLTensor + TVMFFIAny argument arrays.
// Returns the next argument index after all bound tensors.
int32_t bind_tensors(DLTensor* dl_tensors, int64_t* shapes, int64_t* strides, TVMFFIAny* args,
                     nvinfer1::PluginTensorDesc const* descs, void const* const* buffers,
                     int32_t count, int32_t arg_idx, int device_id) {
    for (int32_t i = 0; i < count; ++i, ++arg_idx) {
        auto tidx = static_cast<std::size_t>(arg_idx);
        if (!fill_dl_tensor(dl_tensors[tidx], shapes + tidx * kMaxTensorRank,
                            strides + tidx * kMaxTensorRank, const_cast<void*>(buffers[i]),
                            descs[i], device_id))
            return -1;
        args[arg_idx].type_index = kTVMFFIDLTensorPtr;
        args[arg_idx].v_ptr = &dl_tensors[tidx];
    }
    return arg_idx;
}

// Bind the workspace tensor if present. Returns the next argument index.
int32_t bind_workspace_tensor(DLTensor* dl_tensors, TVMFFIAny* args, void* workspace,
                              int64_t* workspace_shape, int64_t* workspace_strides, int32_t arg_idx,
                              int device_id) {
    auto tidx = static_cast<std::size_t>(arg_idx);
    DLTensor& wt = dl_tensors[tidx];
    wt.data = align_workspace(workspace);
    wt.device = {kDLCUDA, device_id};
    wt.ndim = 1;
    wt.shape = workspace_shape;
    wt.strides = workspace_strides;
    wt.byte_offset = 0;
    wt.dtype = {kDLUInt, 8, 1};
    args[arg_idx].type_index = kTVMFFIDLTensorPtr;
    args[arg_idx].v_ptr = &wt;
    return arg_idx + 1;
}

// Append extra scalar/pointer args from the parsed shape_spec.
void append_extra_args(TVMFFIAny* args, int32_t base_idx,
                       const std::vector<TvmFfiExtraArg>& extra_args) {
    for (std::size_t i = 0; i < extra_args.size(); ++i) {
        auto idx = static_cast<std::size_t>(base_idx) + i;
        const auto& ea = extra_args[i];
        args[idx].type_index = ea.type_index;
        if (ea.type_index == kTVMFFIInt)
            args[idx].v_int64 = ea.v_int;
        else if (ea.type_index == kTVMFFIFloat)
            std::memcpy(&args[idx].v_int64, &ea.v_float, sizeof(double));
        else
            args[idx].v_ptr = nullptr;
    }
}

bool resolve_tvm_ffi_function(const std::string& kernel_name, TvmFfiBoundFunctionPtr* function) {
    if (*function != nullptr)
        return true;
    *function = resolve_global_tvm_ffi_function(kernel_name);
    if (*function != nullptr)
        return true;
    std::cerr << "[TvmFfiKernelPlugin] Failed to resolve kernel: " << kernel_name << '\n';
    return false;
}

int32_t invoke_tvm_ffi_function(void* function, TVMFFIAny* args, int32_t num_args, int device_id,
                                cudaStream_t stream, const std::string& kernel_name) {
    TVMFFIStreamHandle previous_stream = nullptr;
    if (TVMFFIEnvSetStream(kDLCUDA, device_id, reinterpret_cast<TVMFFIStreamHandle>(stream),
                           &previous_stream) != 0) {
        report_tvm_ffi_error(kernel_name);
        return -1;
    }

    TVMFFIAny result{};
    result.type_index = kTVMFFINone;
    const int call_status = TVMFFIFunctionCall(function, args, num_args, &result);
    if (call_status != 0)
        report_tvm_ffi_error(kernel_name);
    const int restore_status = TVMFFIEnvSetStream(kDLCUDA, device_id, previous_stream, nullptr);
    if (restore_status != 0)
        report_tvm_ffi_error(kernel_name);
    if (result.type_index >= kTVMFFIStaticObjectBegin && result.v_obj != nullptr)
        TVMFFIObjectDecRef(result.v_obj);
    return call_status == 0 && restore_status == 0 ? 0 : -1;
}

} // namespace

int32_t TvmFfiKernelPluginV3::enqueue(nvinfer1::PluginTensorDesc const* inputDesc,
                                      nvinfer1::PluginTensorDesc const* outputDesc,
                                      void const* const* inputs, void* const* outputs,
                                      void* workspace, cudaStream_t stream) noexcept {
    if (!resolve_tvm_ffi_function(kernel_name_, &bound_fn_))
        return -1;

    // 2. Build argument array: [inputs..., workspace_tmp, outputs..., extra_args...]
    const bool has_workspace = workspace_bytes_ > 0;
    if (has_workspace && workspace == nullptr) {
        std::cerr << "[TvmFfiKernelPlugin] TensorRT did not provide configured workspace\n";
        return -1;
    }
    const int32_t total_tensors = num_inputs_ + (has_workspace ? 1 : 0) + num_outputs_;
    const int32_t total_args = total_tensors + static_cast<int32_t>(extra_args_.size());
    std::vector<DLTensor> dl_tensors(static_cast<std::size_t>(total_tensors));
    std::vector<int64_t> shapes(static_cast<std::size_t>(total_tensors) * kMaxTensorRank);
    std::vector<int64_t> strides(static_cast<std::size_t>(total_tensors) * kMaxTensorRank);
    std::vector<TVMFFIAny> args(static_cast<std::size_t>(total_args));

    int device_id = 0;
    if (cudaGetDevice(&device_id) != cudaSuccess)
        return -1;

    // Bind inputs, optional workspace, outputs, and extra args
    int32_t arg_idx = bind_tensors(dl_tensors.data(), shapes.data(), strides.data(), args.data(),
                                   inputDesc, inputs, num_inputs_, 0, device_id);
    if (arg_idx < 0)
        return -1;

    int64_t workspace_shape[1] = {workspace_bytes_};
    int64_t workspace_strides[1] = {1};
    if (has_workspace)
        arg_idx = bind_workspace_tensor(dl_tensors.data(), args.data(), workspace, workspace_shape,
                                        workspace_strides, arg_idx, device_id);

    auto* out_bufs = reinterpret_cast<void const* const*>(outputs);
    arg_idx = bind_tensors(dl_tensors.data(), shapes.data(), strides.data(), args.data(),
                           outputDesc, out_bufs, num_outputs_, arg_idx, device_id);
    if (arg_idx < 0)
        return -1;

    append_extra_args(args.data(), arg_idx, extra_args_);
    return invoke_tvm_ffi_function(bound_fn_->handle(), args.data(), total_args, device_id, stream,
                                   kernel_name_);
}

} // namespace trtmc

#endif // TRTMC_HAS_TRT && TRTMC_HAS_TVM_FFI
