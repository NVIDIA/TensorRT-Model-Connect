/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <unistd.h>

namespace {
using Json = nlohmann::json;
class NoBackend final : public trtmc::IBackend {
  public:
    std::unique_ptr<trtmc::ITrtModule> create_module(const void*, std::size_t,
                                                     const trtmc::ModuleCreateOptions&) override {
        throw std::logic_error("unexpected engine load");
    }
    std::unique_ptr<trtmc::ITrtModule>
    create_module_prebound(const void*, std::size_t, const trtmc::ModuleCreateOptions&,
                           const std::vector<trtmc::ModuleExternalBinding>&) override {
        throw std::logic_error("unexpected engine load");
    }
    trtmc::BackendDualProfileModules
    create_dual_profile_modules(const void*, std::size_t,
                                const trtmc::ModuleCreateOptions&) override {
        throw std::logic_error("unexpected engine load");
    }
    const char* name() const override { return "trt"; }
};
class Fixture {
  public:
    Fixture() {
        auto file = (std::filesystem::temp_directory_path() / "mistral-meta-XXXXXX").string();
        const int fd = mkstemp(file.data());
        if (fd < 0)
            throw std::runtime_error("cannot create metadata fixture");
        close(fd);
        path_ = file;
    }
    ~Fixture() {
        std::error_code ignored;
        std::filesystem::remove(path_, ignored);
    }
    void check(const Json& metadata, bool valid) const {
        const auto body = metadata.dump();
        Json header = {{"format", 1},
                       {"family", "mistral"},
                       {"task", "text_continuation"},
                       {"backend", "trt"},
                       {"sections", {{"runtime.json", {{"offset", 0}, {"length", body.size()}}}}}};
        const auto text = header.dump();
        std::ofstream out(path_, std::ios::binary | std::ios::trunc);
        const char magic[8] = {'B', 'U', 'N', 'D', 'L', 'E', 1, 0};
        out.write(magic, sizeof(magic));
        const std::uint64_t length = text.size();
        for (unsigned i = 0; i < 8; ++i)
            out.put(static_cast<char>(length >> (i * 8)));
        out.write(text.data(), text.size());
        out.write(body.data(), body.size());
        out.close();
        if (!out)
            throw std::runtime_error("cannot write metadata fixture");
        trtmc::BundleReader reader(path_.string());
        NoBackend backend;
        try {
            std::unique_ptr<trtmc::ITask> model(trtmc_create_family({reader, backend, 0}));
        } catch (const std::runtime_error& error) {
            const std::string_view message(error.what());
            const bool reached_plan = message.find("engine.plan") != std::string_view::npos;
            const bool rejected_metadata =
                message.find("int32 metadata") != std::string_view::npos ||
                message.find("invalid dimensions") != std::string_view::npos;
            if ((valid && reached_plan) || (!valid && rejected_metadata))
                return;
            throw;
        }
        throw std::runtime_error("metadata-only fixture reached inference");
    }

  private:
    std::filesystem::path path_;
};
void check_metadata() {
    const Json base = {
        {"hidden_size", 8},         {"num_hidden_layers", 1}, {"num_attention_heads", 2},
        {"num_key_value_heads", 2}, {"head_dim", 4},          {"vocab_size", 8},
        {"bos_token_id", 1},        {"eos_token_id", 2},      {"pad_token_id", 0},
        {"max_cache_length", 64},   {"precision", "fp16"},    {"decoder_engine_layout", "split"}};
    Fixture fixture;
    fixture.check(base, true);
    Json input = base;
    input["max_cache_length"] = INT32_MAX / 2;
    fixture.check(input, true);
    input["max_cache_length"] = INT32_MAX / 2 + 1;
    fixture.check(input, false);
    input["max_cache_length"] = INT32_MAX;
    fixture.check(input, false);
    input = base;
    input["hidden_size"] = 2;
    input["num_key_value_heads"] = 65536;
    input["head_dim"] = 65536;
    fixture.check(input, false);
    input = base;
    input["num_key_value_heads"] = std::uint64_t{1} << 32 | 1;
    fixture.check(input, false);
    input = base;
    input["head_dim"] = 1.5;
    fixture.check(input, false);
    input = base;
    input["num_hidden_layers"] = std::int64_t{INT32_MIN} - 1;
    fixture.check(input, false);
}
} // namespace
int main() {
    try {
        check_metadata();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
