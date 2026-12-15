/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/anyflow/runtime/flow_map_schedule.h"
#include "families/anyflow/runtime/json.h"
#include "families/anyflow/runtime/prompt_ids.h"

#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace {

void require(bool predicate) {
    if (!predicate)
        throw std::runtime_error("FlowMap schedule test failed");
}

} // namespace

int main() {
    using trtmc::anyflow::FlowMapSchedule;
    using trtmc::anyflow::parse_unique_json;
    require(parse_unique_json(R"({"height":256,"token":{"height":1}})")["height"] == 256);
    try {
        static_cast<void>(parse_unique_json(R"({"height":256,"height":480})"));
        require(false);
    } catch (const std::invalid_argument&) {
    }
    using trtmc::anyflow::prompt_ids;
    const auto encode = [](std::string_view text) {
        if (text == "hi")
            return std::vector<int32_t>{2948};
        if (text == "there")
            return std::vector<int32_t>{2002};
        return std::vector<int32_t>{42};
    };
    require(prompt_ids("hi <extra_id_42> there", encode) ==
            (std::vector<int32_t>{2948, 256257, 2002, 1}));
    require(prompt_ids("<pad></s>", encode) == (std::vector<int32_t>{0, 1, 1}));
    require(prompt_ids("<pad> </s>", encode) == (std::vector<int32_t>{0, 1, 1}));
    require(prompt_ids("<extra_id_300>", encode) == (std::vector<int32_t>{42, 1}));
    const FlowMapSchedule schedule(4, 1000, 5.0);
    const std::array<double, 5> sigmas{1.0, 15.0 / 16.0, 5.0 / 6.0, 5.0 / 8.0, 0.0};
    for (std::size_t i = 0; i < 4; ++i) {
        const auto step = schedule.step(i);
        require(std::abs(step.source_timestep - sigmas[i] * 1000) < 1e-10);
        require(std::abs(step.target_timestep - sigmas[i + 1] * 1000) < 1e-10);
        require(std::abs(step.interval - (sigmas[i] - sigmas[i + 1])) < 1e-14);
    }

    const auto second = schedule.step(1);
    const std::array<float, 2> velocity{24704.0f, -24704.0f};
    std::array<float, 2> latent{2576.0f, -2576.0f};
    second.advance(latent, velocity);
    // Rounding the velocity product to BF16 would erase the residual.
    require(std::abs(latent[0] - 8.0f / 3.0f) < 1e-6f);
    require(latent[1] == -latent[0]);

    const FlowMapSchedule last(1, 1000, 5.0);
    const float large_value = std::numeric_limits<float>::max();
    const std::array<float, 1> large_velocity{large_value};
    std::array<float, 1> large_latent{large_value};
    last.step(0).advance(large_latent, large_velocity);
    require(large_latent[0] == 0.0f);

    try {
        static_cast<void>(FlowMapSchedule(4, 1000, std::numeric_limits<double>::infinity()));
        require(false);
    } catch (const std::invalid_argument&) {
    }
}
