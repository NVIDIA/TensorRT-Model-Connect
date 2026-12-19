/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// TVM-FFI kernel plugin creator (IPluginCreatorV3One) + static registration.

#if TRTMC_HAS_TRT && TRTMC_HAS_TVM_FFI

#include "runtime/byok/tvm_ffi_kernel_plugin.h"

#include <NvInferRuntime.h>
#include <cstring>
#include <exception>
#include <iostream>
#include <string>
#include <vector>

namespace trtmc {
namespace {

bool is_char_field(const nvinfer1::PluginField& f) noexcept {
    return f.name != nullptr && f.data != nullptr && f.type == nvinfer1::PluginFieldType::kCHAR &&
           f.length >= 0;
}

std::string read_char_field(const nvinfer1::PluginField& field) {
    std::string value(static_cast<const char*>(field.data), static_cast<std::size_t>(field.length));
    // ONNX can include the NUL in the field length. V3 serializes the string without it.
    if (!value.empty() && value.back() == '\0')
        value.pop_back();
    return value;
}

bool read_plugin_fields(nvinfer1::PluginFieldCollection const* fc, std::string& kernel_name,
                        std::string& shape_spec) {
    bool has_kernel_name = false;
    bool has_shape_spec = false;
    if (fc == nullptr || fc->fields == nullptr) {
        return false;
    }
    for (int32_t i = 0; i < fc->nbFields; ++i) {
        const auto& f = fc->fields[i];
        if (!is_char_field(f)) {
            continue;
        }
        if (std::strcmp(f.name, "kernel_name") == 0) {
            kernel_name = read_char_field(f);
            has_kernel_name = true;
        } else if (std::strcmp(f.name, "shape_spec") == 0) {
            shape_spec = read_char_field(f);
            has_shape_spec = true;
        }
    }
    return has_kernel_name && has_shape_spec;
}

} // namespace

class TvmFfiKernelCreatorV3 : public nvinfer1::IPluginCreatorV3One {
  public:
    TvmFfiKernelCreatorV3() {
        fields_.push_back({"kernel_name", nullptr, nvinfer1::PluginFieldType::kCHAR, 0});
        fields_.push_back({"shape_spec", nullptr, nvinfer1::PluginFieldType::kCHAR, 0});
        fc_.nbFields = static_cast<int32_t>(fields_.size());
        fc_.fields = fields_.data();
    }

    char const* getPluginName() const noexcept override {
        return TvmFfiKernelPluginV3::kPLUGIN_NAME;
    }

    char const* getPluginVersion() const noexcept override {
        return TvmFfiKernelPluginV3::kPLUGIN_VERSION;
    }

    char const* getPluginNamespace() const noexcept override { return ""; }

    nvinfer1::PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }

    nvinfer1::IPluginV3* createPlugin(char const* /*name*/,
                                      nvinfer1::PluginFieldCollection const* fc,
                                      nvinfer1::TensorRTPhase phase) noexcept override {
        if (phase != nvinfer1::TensorRTPhase::kBUILD &&
            phase != nvinfer1::TensorRTPhase::kRUNTIME) {
            return nullptr;
        }
        try {
            std::string kernel_name;
            std::string shape_spec;
            const bool has_required_fields = read_plugin_fields(fc, kernel_name, shape_spec);
            if (phase == nvinfer1::TensorRTPhase::kRUNTIME && !has_required_fields) {
                return nullptr;
            }
            return new TvmFfiKernelPluginV3(kernel_name, shape_spec);
        } catch (const std::exception& error) {
            std::cerr << "[TvmFfiKernelCreator] Failed to create plugin: " << error.what() << '\n';
            return nullptr;
        } catch (...) {
            std::cerr << "[TvmFfiKernelCreator] Failed to create plugin\n";
            return nullptr;
        }
    }

  private:
    std::vector<nvinfer1::PluginField> fields_;
    nvinfer1::PluginFieldCollection fc_{};
};

} // namespace trtmc

// Explicit static registration: REGISTER_TENSORRT_PLUGIN(trtmc::TvmFfiKernelCreatorV3)
// token-pastes the class name into an identifier, where :: is invalid.
static nvinfer1::PluginRegistrar<trtmc::TvmFfiKernelCreatorV3> pluginRegistrarTvmFfiKernel{};

// Force-link symbol for static library usage.
extern "C" void tvm_ffi_plugin_force_link() {}

#endif // TRTMC_HAS_TRT && TRTMC_HAS_TVM_FFI
