/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/mixtral/runtime/distributed_runtime.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <unistd.h>

namespace {
int group_calls = 0;
int dummy_comm;
} // namespace
namespace trtmc::mixtral {
DistributedRuntimeGroup initialize_tensor_parallel_group(int size) {
    if (size != 2)
        throw std::logic_error("expected TP2");
    ++group_calls;
    return {2, 1, 2, &dummy_comm, std::make_shared<int>(1)};
}
} // namespace trtmc::mixtral
namespace {
using Json = nlohmann::json;
class RankSelected : public std::exception {};
class Backend final : public trtmc::IBackend {
  public:
    std::unique_ptr<trtmc::ITrtModule>
    create_module(const void* bytes, std::size_t count,
                  const trtmc::ModuleCreateOptions& options) override {
        if (std::string_view(static_cast<const char*>(bytes), count) != "one" ||
            options.distributed_communicator != &dummy_comm || !options.distributed_owner)
            throw std::logic_error("wrong rank plan or communicator");
        throw RankSelected{};
    }
    std::unique_ptr<trtmc::ITrtModule>
    create_module_prebound(const void*, std::size_t, const trtmc::ModuleCreateOptions&,
                           const std::vector<trtmc::ModuleExternalBinding>&) override {
        throw std::logic_error("unexpected prebound engine");
    }
    trtmc::BackendDualProfileModules
    create_dual_profile_modules(const void*, std::size_t,
                                const trtmc::ModuleCreateOptions&) override {
        throw std::logic_error("single-profile rank asked for two profiles");
    }
    const char* name() const override { return "trt"; }
};
class File {
  public:
    std::filesystem::path path;
    File() {
        auto name = (std::filesystem::temp_directory_path() / "mixtral-rank-XXXXXX").string();
        int fd = mkstemp(name.data());
        if (fd < 0)
            throw std::runtime_error("cannot create fixture");
        close(fd);
        path = name;
    }
    ~File() {
        std::error_code ignored;
        std::filesystem::remove(path, ignored);
    }
};
void fixture(const File& file, std::string_view layout, bool complete,
             const Json& changes = Json::object()) {
    Json runtime = {{"hidden_size", 8},
                    {"num_hidden_layers", 1},
                    {"num_attention_heads", 2},
                    {"num_key_value_heads", 2},
                    {"head_dim", 4},
                    {"vocab_size", 8},
                    {"bos_token_id", 1},
                    {"eos_token_id", 7},
                    {"pad_token_id", 0},
                    {"max_cache_length", 8},
                    {"tensor_parallel_size", 2},
                    {"tensor_parallel_mode", "tensor_parallel"},
                    {"precision", "fp32"},
                    {"decoder_engine_layout", layout}};
    runtime.update(changes);
    std::vector<std::pair<std::string, std::string>> data = {{"runtime.json", runtime.dump()},
                                                             {"engine.rank0.plan", "zero"}};
    if (complete)
        data.emplace_back("engine.rank1.plan", "one");
    Json header = {
        {"format", 1}, {"family", "mixtral"}, {"task", "text_continuation"}, {"backend", "trt"}};
    std::string payload;
    for (const auto& [name, bytes] : data) {
        header["sections"][name] = {{"offset", payload.size()}, {"length", bytes.size()}};
        payload += bytes;
    }
    auto json = header.dump();
    std::ofstream out(file.path, std::ios::binary);
    constexpr char magic[8] = {'B', 'U', 'N', 'D', 'L', 'E', 1, 0};
    const auto size = static_cast<std::uint64_t>(json.size());
    out.write(magic, 8);
    for (unsigned i = 0; i < 8; ++i)
        out.put(static_cast<char>(size >> (8 * i)));
    out.write(json.data(), json.size());
    out.write(payload.data(), payload.size());
    if (!out)
        throw std::runtime_error("cannot write fixture");
}
void load(const File& file, Backend& backend) {
    trtmc::BundleReader reader(file.path.string());
    std::unique_ptr<trtmc::ITask> model(trtmc_create_family({reader, backend, 0}));
}
} // namespace
int main() {
    try {
        File file;
        Backend backend;
        for (auto [layout, complete] : {std::pair{"split", true}, std::pair{"single", false}}) {
            fixture(file, layout, complete);
            bool rejected = false;
            try {
                load(file, backend);
            } catch (const std::runtime_error&) {
                rejected = true;
            }
            if (!rejected || group_calls)
                throw std::runtime_error("invalid layout reached communicator setup");
        }
        for (const auto& change :
             {Json{{"tensor_parallel_size", 2.5}}, Json{{"tensor_parallel_size", 4294967298ULL}},
              Json{{"max_cache_length", INT32_MAX / 2 + 1}}, Json{{"hidden_size", -4294967288LL}},
              Json{{"eos_token_id", Json::array({4294967303ULL})}}}) {
            fixture(file, "single", true, change);
            bool rejected = false;
            try {
                load(file, backend);
            } catch (const std::runtime_error&) {
                rejected = true;
            }
            if (!rejected || group_calls)
                throw std::runtime_error("invalid metadata reached communicator setup");
        }
        fixture(file, "single", true);
        try {
            load(file, backend);
        } catch (const RankSelected&) {
            return group_calls == 1 ? 0 : 1;
        }
        throw std::logic_error("rank factory did not reach the matching single profile");
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
