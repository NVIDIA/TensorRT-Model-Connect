/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/deepseek_vl/runtime/runtime_config.h"

#include <stdexcept>
#include <string>

int main() {
    using trtmc::deepseek_vl::parse_runtime_config;

    const std::string prefix =
        R"({"format_version":1,"precision":"fp16","max_sequence_length":1024,"max_new_tokens":32)";
    const auto config = parse_runtime_config(prefix + "}");
    if (config.capacity != 1024 || config.default_output_tokens != 32)
        throw std::runtime_error("Valid DeepSeek-VL runtime configuration was not loaded");

    const auto reject = [&](const std::string& document, std::string_view diagnostic) {
        try {
            parse_runtime_config(document);
        } catch (const std::invalid_argument& error) {
            if (std::string_view(error.what()) != diagnostic)
                throw;
            return;
        }
        throw std::runtime_error("Runtime accepted malformed configuration");
    };
    constexpr std::string_view flat = "DeepSeek-VL runtime configuration must be a flat object";
    constexpr std::string_view duplicate = "DeepSeek-VL duplicate runtime field: max_new_tokens";
    reject(prefix + R"(,"max_new_tokens":32})", duplicate);
    reject(prefix + R"(,"max_new_tokens":64})", duplicate);
    reject(prefix + R"(,"temperature":0})", "DeepSeek-VL unknown runtime field: temperature");
    reject(R"({"precision":{}})", flat);
    reject(R"({"precision":[]})", flat);
    reject("[]", flat);
    reject("4", flat);
    reject(prefix + '\0' + '}', "DeepSeek-VL runtime configuration contains a NUL byte");
}
