/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "trtmc/internal/cli.h"

#include "families/d1/runtime/media_io.h"
#include "trtmc/bundle.h"
#include "trtmc/runtime/family_loader.h"
#include "trtmc/task.h"

#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string_view>

extern "C" int trtmc_family_cli_v1(const char* handler, const char* values_json,
                                   const char* default_runtime_root, void* context,
                                   trtmc_cli_write_v1 output, trtmc_cli_write_v1 error) {
    try {
        if (std::string(handler) != "decide")
            throw std::invalid_argument("unknown d1 command");
        const auto values = nlohmann::json::parse(values_json);
        trtmc::BundleReader reader(values.at("bundle").get<std::string>());
        if (reader.info().family != "d1" || reader.info().task != "structured_decision" ||
            reader.info().backend != "trt")
            throw std::invalid_argument(
                "the d1 command requires a d1 structured_decision trt bundle");
        const auto runtime_root =
            values.contains("runtime_root") && !values["runtime_root"].is_null()
                ? values["runtime_root"].get<std::string>()
                : std::string(default_runtime_root);
        // The record's images are checked against the bundle before any is decoded.
        const auto* config_info = reader.find_section("runtime.json");
        if (config_info == nullptr || config_info->length == 0 ||
            config_info->length > (std::uint64_t{1} << 20))
            throw std::invalid_argument("d1 runtime.json has an invalid size");
        const auto config = reader.read_section("runtime.json");
        const auto request = trtmc::d1::read_request(
            values.at("record").get<std::string>(),
            trtmc::d1::request_limits(std::string_view(config.data(), config.size())));
        auto task = trtmc::load_task(reader, runtime_root);
        auto* model = dynamic_cast<trtmc::IStructuredDecision*>(task.get());
        if (!model)
            throw std::runtime_error("the d1 bundle lacks the structured_decision interface");
        const auto response = model->decide(request).document + '\n';
        output(context, response.data(), response.size());
        return 0;
    } catch (const std::exception& exception) {
        const auto message = std::string("Error: ") + exception.what() + '\n';
        error(context, message.data(), message.size());
        return 1;
    }
}
