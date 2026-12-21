/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/cosmos3/runtime/runtime_config.h"
#include "trtmc/internal/video.h"

#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

constexpr const char* kRuntime =
    R"({"negative_prompt":"blurry, distorted","num_inference_steps":35,"guidance_scale":6.0,"flow_shift":10.0,"seed":42,"video_height":720,"video_width":1280,"video_num_frames":189,"frame_rate":24,"text_seq_len":4096,"context_parallel_size":1})";

void require(bool cond, const char* msg) {
    if (!cond)
        throw std::runtime_error(msg);
}

} // namespace

int main() {
    try {
        require(trtmc::internal::ITextToVideo::kTask == "text_to_video",
                "ITextToVideo::kTask must be text_to_video");
        const auto runtime = trtmc::cosmos3::parse_runtime_config(kRuntime);
        const auto fields = trtmc::cosmos3::config_fields(runtime);
        require(fields.size() == 7, "Cosmos3 must declare all 7 config fields");
        const trtmc::Span<const trtmc::internal::ConfigField> field_span{fields.data(),
                                                                         fields.size()};

        const auto omitted = trtmc::cosmos3::resolve_request(runtime, {}, field_span);
        const trtmc::internal::ConfigEntry explicit_defaults[] = {
            {"negative_prompt", std::string_view("blurry, distorted")},
            {"num_steps", std::int64_t{35}},
            {"guidance_scale", 6.0},
            {"flow_shift", 10.0},
            {"seed", std::int64_t{42}},
            {"height", std::int64_t{720}},
            {"width", std::int64_t{1280}},
        };
        const auto explicit_req =
            trtmc::cosmos3::resolve_request(runtime, {explicit_defaults, 7}, field_span);
        require(omitted.negative_prompt == explicit_req.negative_prompt &&
                    omitted.num_inference_steps == explicit_req.num_inference_steps &&
                    omitted.guidance_scale == explicit_req.guidance_scale &&
                    omitted.flow_shift == explicit_req.flow_shift &&
                    omitted.seed == explicit_req.seed,
                "omitted config must match explicit defaults");

        const trtmc::internal::ConfigEntry sentinels[] = {
            {"num_steps", std::int64_t{-1}}, {"guidance_scale", -1.0},
            {"seed", std::int64_t{-1}},      {"width", std::int64_t{0}},
            {"height", std::int64_t{0}},
        };
        const auto defaults = trtmc::cosmos3::resolve_request(runtime, sentinels, field_span);
        require(defaults.seed == omitted.seed &&
                    defaults.num_inference_steps == omitted.num_inference_steps &&
                    defaults.guidance_scale == omitted.guidance_scale,
                "legacy default sentinels must match omission");

        const trtmc::internal::ConfigEntry max_seed{
            "seed", static_cast<std::int64_t>(std::numeric_limits<std::int32_t>::max())};
        const auto max_res = trtmc::cosmos3::resolve_request(runtime, {&max_seed, 1}, field_span);
        require(max_res.seed == std::numeric_limits<std::int32_t>::max(),
                "INT32_MAX seed must be accepted");

        const trtmc::internal::ConfigEntry unknown{"unknown_field", std::int64_t{1}};
        bool threw = false;
        try {
            (void)trtmc::cosmos3::resolve_request(runtime, {&unknown, 1}, field_span);
        } catch (const trtmc::internal::ConfigError&) {
            threw = true;
        }
        require(threw, "unknown config field must raise ConfigError");
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
