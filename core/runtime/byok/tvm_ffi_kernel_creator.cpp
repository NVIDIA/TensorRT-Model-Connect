/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// TVM-FFI kernel plugin creator (IPluginCreator) + REGISTER_TENSORRT_PLUGIN.
// Uses the stable V2 plugin path for maximum platform compatibility.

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

std::string read_char_field(const nvinfer1::PluginField& field) {
    if (!field.data || field.length <= 0)
        return {};
    std::string value(static_cast<const char*>(field.data), static_cast<std::size_t>(field.length));
    // The ONNX parser includes the terminator in CHAR lengths. Direct callers
    // can pass the exact string length instead.
    if (value.back() == '\0')
        value.pop_back();
    return value;
}

} // namespace

class TvmFfiKernelCreator : public nvinfer1::IPluginCreator {
  public:
    TvmFfiKernelCreator() {
        fields_.push_back({"kernel_name", nullptr, nvinfer1::PluginFieldType::kCHAR, 0});
        fields_.push_back({"shape_spec", nullptr, nvinfer1::PluginFieldType::kCHAR, 0});
        fc_.nbFields = static_cast<int32_t>(fields_.size());
        fc_.fields = fields_.data();
    }

    char const* getPluginName() const noexcept override { return TvmFfiKernelPlugin::kPLUGIN_NAME; }

    char const* getPluginVersion() const noexcept override {
        return TvmFfiKernelPlugin::kPLUGIN_VERSION;
    }

    nvinfer1::PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }

    void setPluginNamespace(char const* ns) noexcept override { ns_ = ns ? ns : ""; }

    char const* getPluginNamespace() const noexcept override { return ns_.c_str(); }

    nvinfer1::IPluginV2* createPlugin(char const* /*name*/,
                                      nvinfer1::PluginFieldCollection const* fc) noexcept override {
        try {
            std::string kernel_name;
            std::string shape_spec;
            if (fc != nullptr && fc->fields != nullptr) {
                for (int32_t i = 0; i < fc->nbFields; ++i) {
                    const auto& field = fc->fields[i];
                    if (!field.name || field.type != nvinfer1::PluginFieldType::kCHAR)
                        continue;
                    if (std::strcmp(field.name, "kernel_name") == 0)
                        kernel_name = read_char_field(field);
                    else if (std::strcmp(field.name, "shape_spec") == 0)
                        shape_spec = read_char_field(field);
                }
            }
            return new TvmFfiKernelPlugin(kernel_name, shape_spec);
        } catch (const std::exception& error) {
            std::cerr << "[TvmFfiKernelCreator] Failed to create plugin: " << error.what() << '\n';
            return nullptr;
        } catch (...) {
            std::cerr << "[TvmFfiKernelCreator] Failed to create plugin\n";
            return nullptr;
        }
    }

    nvinfer1::IPluginV2* deserializePlugin(char const* /*name*/, void const* data,
                                           size_t length) noexcept override {
        try {
            return new TvmFfiKernelPlugin(data, length);
        } catch (const std::exception& error) {
            std::cerr << "[TvmFfiKernelCreator] Failed to deserialize plugin: " << error.what()
                      << '\n';
            return nullptr;
        } catch (...) {
            std::cerr << "[TvmFfiKernelCreator] Failed to deserialize plugin\n";
            return nullptr;
        }
    }

  private:
    std::vector<nvinfer1::PluginField> fields_;
    nvinfer1::PluginFieldCollection fc_{};
    std::string ns_;
};

} // namespace trtmc

// V2 static registration — proven stable on all platforms.
// Can't use REGISTER_TENSORRT_PLUGIN(trtmc::TvmFfiKernelCreator) because the
// macro concatenates the name into an identifier and :: is invalid in identifiers.
static nvinfer1::PluginRegistrar<trtmc::TvmFfiKernelCreator> pluginRegistrarTvmFfiKernel{};

// Force-link symbol for static library usage.
extern "C" void tvm_ffi_plugin_force_link() {}

#endif // TRTMC_HAS_TRT && TRTMC_HAS_TVM_FFI
