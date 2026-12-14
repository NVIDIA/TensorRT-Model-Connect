/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "trtmc/internal/cli.h"

#include "families/clef/runtime/media_io.h"
#include "families/clef/runtime/sdk_cli.h"
#include "trtmc/bundle.h"
#include "trtmc/task.h"

#include <cstdint>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>

extern "C" int trtmc_family_cli_v1(const char* handler, const char* values_json,
                                   const char* default_runtime_root, void* context,
                                   trtmc_cli_write_v1 output, trtmc_cli_write_v1 error) {
    try {
        if (std::string(handler) != "decide")
            throw std::invalid_argument("unknown Clef command");
        const auto values = nlohmann::json::parse(values_json);
        const auto path = values.at("bundle").get<std::string>();
        trtmc::BundleReader reader(path);
        if (reader.info().family != "clef")
            throw std::invalid_argument("Clef command requires a clef bundle");
        std::int32_t limit = -1;
        if (values.contains("max_state_tokens")) {
            const auto& value = values.at("max_state_tokens");
            constexpr auto maximum = std::numeric_limits<std::int32_t>::max();
            if (!value.is_number_integer() ||
                (value.is_number_unsigned() ? value.get<std::uint64_t>() > maximum
                                            : value < -1 || value > maximum))
                throw std::invalid_argument("max_state_tokens must be -1 or a nonnegative int32");
            limit = value.get<std::int32_t>();
        }
        trtmc::LoadOptions options;
        options.runtime_root = values.value("runtime_root", std::string(default_runtime_root));
        auto model = trtmc::Model::load(path, options);
        auto request = trtmc::clef::read_request(values.at("record").get<std::string>());
        request.max_state_tokens = limit;
        const auto result = trtmc::clef::SdkDecisionInput(request).run(model);
        const auto response = std::string(result.document()) + '\n';
        output(context, response.data(), response.size());
        return 0;
    } catch (const std::exception& exception) {
        const auto message = std::string("Error: ") + exception.what() + '\n';
        error(context, message.data(), message.size());
        return 1;
    }
}
