/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/ltx2/runtime/pipeline.h"
#include "families/ltx2/runtime/trace.h"

#include <future>
#include <set>
#include <unistd.h>

int main() {
    std::vector<float> sigmas;
    for (int i = 40; i >= 0; --i)
        sigmas.push_back(i / 40.0F);
    const nlohmann::json valid{{"width", 32},
                               {"height", 32},
                               {"num_frames", 9},
                               {"text_length", 32},
                               {"video_tokens", 2},
                               {"audio_tokens", 4},
                               {"sample_rate", 24000},
                               {"fps", 24.0},
                               {"guidance_scale", 4.0},
                               {"sigmas", sigmas},
                               {"timesteps", std::vector<float>(40, 1.0F)},
                               {"conditioning_batch_size", 2}};
    const auto parse = [](const auto& json) {
        const auto data = json.dump();
        return trtmc::ltx2::parse_runtime_config({data.begin(), data.end()});
    };
    if (parse(valid).video_tokens != 2)
        throw std::runtime_error("valid LTX-2 geometry rejected");
    for (int mode = 0; mode < 3; ++mode) {
        auto invalid = valid;
        if (mode == 0)
            invalid["fps"] = 2.3e-308;
        if (mode == 1) {
            invalid["num_frames"] = 2147483641;
            invalid["height"] = invalid["width"] = 2147483616;
            invalid["video_tokens"] = 2147483647;
        }
        if (mode == 2)
            invalid["sigmas"] = std::vector<float>(41, 0.0F);
        bool rejected = false;
        try {
            parse(invalid);
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        if (!rejected)
            throw std::runtime_error("invalid LTX-2 runtime accepted");
    }
    std::string pattern = (std::filesystem::temp_directory_path() / "ltx2-trace-XXXXXX").string();
    std::vector<char> name(pattern.begin(), pattern.end());
    name.push_back('\0');
    const auto* created = ::mkdtemp(name.data());
    if (!created)
        throw std::runtime_error("trace test parent creation failed");
    const std::filesystem::path parent(created);
    ::setenv("TRTMC_LTX2_TRACE_DIR", created, 1);
    std::vector<std::future<void>> writers;
    for (int i = 0; i < 8; ++i)
        writers.push_back(std::async(std::launch::async, [i] {
            trtmc::ltx2::Trace trace;
            trace.request({{"writer", i}});
            trace.tensor("value", std::vector<int32_t>{i}, {1});
            trace.complete();
        }));
    for (auto& writer : writers)
        writer.get();
    std::set<int> ids;
    for (const auto& run : std::filesystem::directory_iterator(parent)) {
        std::ifstream manifest(run.path() / "trace.json");
        const auto metadata = nlohmann::json::parse(manifest);
        int32_t value = -1;
        std::ifstream tensor(run.path() / "value.i32", std::ios::binary);
        tensor.read(reinterpret_cast<char*>(&value), sizeof(value));
        if (!tensor || metadata.at("status") != "complete" ||
            metadata.at("process_id") != ::getpid() ||
            metadata.at("request").at("writer") != value || !ids.insert(value).second)
            throw std::runtime_error("concurrent trace contents were mixed");
    }
    if (ids.size() != 8)
        throw std::runtime_error("concurrent trace directory was reused");
    ::unsetenv("TRTMC_LTX2_TRACE_DIR");
    std::filesystem::remove_all(parent);
}
