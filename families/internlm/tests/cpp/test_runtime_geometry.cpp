/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "core/runtime/bundle/bundle_format.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace {
class Backend final : public trtmc::IBackend {
  public:
    std::unique_ptr<trtmc::ITrtModule> create_module(const void*, size_t,
                                                     const trtmc::ModuleCreateOptions&) override {
        throw std::runtime_error("unexpected engine load");
    }
    std::unique_ptr<trtmc::ITrtModule>
    create_module_prebound(const void*, size_t, const trtmc::ModuleCreateOptions&,
                           const std::vector<trtmc::ModuleExternalBinding>&) override {
        throw std::runtime_error("unexpected engine load");
    }
    trtmc::BackendDualProfileModules
    create_dual_profile_modules(const void*, size_t, const trtmc::ModuleCreateOptions&) override {
        throw std::runtime_error("unexpected engine load");
    }
    const char* name() const override { return "trt"; }
};
struct Scratch {
    std::filesystem::path path =
        std::filesystem::temp_directory_path() /
        ("internlm-geometry-" +
         std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    Scratch() {
        if (!std::filesystem::create_directory(path))
            throw std::runtime_error("cannot create geometry fixture");
    }
    ~Scratch() {
        std::error_code ignored;
        std::filesystem::remove_all(path, ignored);
    }
};
void verify(const std::filesystem::path& path, nlohmann::json changes, const char* expected) {
    nlohmann::json config = {{"hidden_size", 2},
                             {"num_hidden_layers", 1},
                             {"num_attention_heads", 1},
                             {"num_key_value_heads", 1},
                             {"head_dim", 2},
                             {"vocab_size", 8},
                             {"bos_token_id", 1},
                             {"eos_token_id", 2},
                             {"pad_token_id", 0},
                             {"max_cache_length", 8},
                             {"tensor_parallel_size", 1},
                             {"tensor_parallel_mode", "single"},
                             {"precision", "fp32"},
                             {"decoder_engine_layout", "split"}};
    config.update(changes);
    const auto data = config.dump();
    const auto header =
        nlohmann::json{{"format", 1},
                       {"family", "internlm"},
                       {"task", "text_continuation"},
                       {"backend", "trt"},
                       {"sections", {{"runtime.json", {{"offset", 0}, {"length", data.size()}}}}}}
            .dump();
    {
        std::ofstream f(path, std::ios::binary);
        f.write(reinterpret_cast<const char*>(trtmc::kBundleMagic), 8);
        const auto bytes = static_cast<std::uint64_t>(header.size());
        for (int shift = 0; shift < 64; shift += 8)
            f.put(static_cast<char>((bytes >> shift) & 255));
        f << header << data;
        if (!f)
            throw std::runtime_error("cannot write geometry fixture");
    }
    trtmc::BundleReader reader(path.string());
    Backend backend;
    try {
        std::unique_ptr<trtmc::ITask> task(trtmc_create_family({reader, backend}));
    } catch (const std::runtime_error& error) {
        if (std::string_view(error.what()).find(expected) != std::string_view::npos)
            return;
        throw;
    }
    throw std::runtime_error("unexpected success without a plan");
}
} // namespace
int main() {
    try {
        Scratch scratch;
        const auto path = scratch.path / "model.bundle";
        verify(path, {{"num_key_value_heads", 65536}, {"head_dim", 65536}}, "invalid dimensions");
        verify(path, {{"max_cache_length", INT32_MAX}}, "invalid dimensions");
        verify(path, {{"max_cache_length", std::uint64_t{1} << 32}}, "invalid 'max_cache_length'");
        verify(path, {{"max_cache_length", INT32_MAX / 2}}, "engine.plan");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
