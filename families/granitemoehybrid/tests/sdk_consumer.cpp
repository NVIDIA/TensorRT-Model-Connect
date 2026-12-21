/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "sdk_inputs.h"

#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <string>
#include <trtmc/trtmc.hpp>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 7)
        return 2;
    std::int32_t prefix_ids[kIdCapacity], reference_ids[kIdCapacity];
    const auto prompt_count = read_sdk_ids(argv[4], prefix_ids);
    const auto reference_count = read_sdk_ids(argv[6], reference_ids);
    if (!prompt_count || !reference_count)
        return 2;
    try {
        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        auto model = trtmc::Model::load(argv[1], options);
        auto task = model.task<trtmc::TextContinuation>();
        trtmc::Config config;
        config.add("max_new_tokens", static_cast<std::int64_t>(reference_count));
        config.add("temperature", 0.0);
        config.add("top_k", std::int64_t{-1});
        trtmc::TextContinuationRequest requests[2];
        requests[0].prefix = std::string(argv[3]);
        requests[1].prefix = std::vector<std::int32_t>(prefix_ids, prefix_ids + prompt_count);
        for (const auto& request : requests) {
            const auto result = task.run(request, config);
            const auto actual = result.token_ids();
            if (result.text() != argv[5] || !std::equal(actual.begin(), actual.end(), reference_ids,
                                                        reference_ids + reference_count))
                throw std::runtime_error(
                    "C++ SDK continuation differs from the Transformers reference");
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
