/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/cosmos3/runtime/runtime_config.h"

#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

constexpr const char* kRuntime =
    R"({"negative_prompt":"blurry, distorted","num_inference_steps":35,"guidance_scale":6.0,"flow_shift":10.0,"seed":42,"video_height":720,"video_width":1280,"video_num_frames":189,"frame_rate":24,"text_seq_len":4096,"context_parallel_size":2})";

bool parse_throws(const std::string& text) {
    try {
        (void)trtmc::cosmos3::parse_runtime_config(text);
        return false;
    } catch (const std::exception&) {
        return true;
    }
}

} // namespace

int main() {
    try {
        const auto runtime = trtmc::cosmos3::parse_runtime_config(kRuntime);
        if (runtime.context_parallel_size != 2 || runtime.seed != 42)
            throw std::runtime_error("Cosmos3 runtime values were not retained");

        const auto fields = trtmc::cosmos3::config_fields(runtime);
        const trtmc::Span<const trtmc::internal::ConfigField> field_span{fields.data(),
                                                                         fields.size()};
        const trtmc::internal::ConfigEntry seed_entry{"seed", std::int64_t{7}};
        const auto resolved =
            trtmc::cosmos3::resolve_request(runtime, {&seed_entry, 1}, field_span);
        if (resolved.seed != 7 || resolved.num_inference_steps != 35 ||
            resolved.negative_prompt != "blurry, distorted") {
            throw std::runtime_error("Cosmos3 request resolution changed the fixed profile");
        }

        const trtmc::internal::ConfigEntry bad_steps{"num_steps", std::int64_t{34}};
        try {
            (void)trtmc::cosmos3::resolve_request(runtime, {&bad_steps, 1}, field_span);
            throw std::runtime_error("Cosmos3 accepted a different step count");
        } catch (const trtmc::internal::ConfigError&) {
        }

        const trtmc::internal::ConfigEntry overflow_seed{
            "seed", static_cast<std::int64_t>(std::numeric_limits<std::int32_t>::max()) + 1};
        try {
            (void)trtmc::cosmos3::resolve_request(runtime, {&overflow_seed, 1}, field_span);
            throw std::runtime_error("Cosmos3 accepted out-of-range int64_t seed");
        } catch (const trtmc::internal::ConfigError&) {
        }

        if (!parse_throws(
                R"({"negative_prompt":"x","num_inference_steps":35,"guidance_scale":6.0,"flow_shift":10.0,"seed":42,"video_height":720,"video_width":1280,"video_num_frames":189,"frame_rate":24,"text_seq_len":4096,"context_parallel_size":4})")) {
            throw std::runtime_error("Cosmos3 accepted unsupported CP4");
        }
        if (!parse_throws(
                R"({"negative_prompt":"x","num_inference_steps":35,"guidance_scale":6.0,"flow_shift":10.0,"seed":42,"video_height":720,"video_width":1280,"video_num_frames":189,"frame_rate":24,"text_seq_len":4096,"context_parallel_size":1,"legacy_mode":"single"})")) {
            throw std::runtime_error("Cosmos3 accepted a legacy runtime field");
        }
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
