/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/focalnet/runtime/config.h"

#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

void check_rejection(std::string_view data, std::string_view diagnostic) {
    try {
        (void)trtmc::focalnet::parse_config(data);
    } catch (const std::runtime_error& error) {
        if (error.what() != diagnostic)
            throw;
        return;
    }
    throw std::runtime_error("runtime config accepted invalid metadata");
}

} // namespace

int main() {
    try {
        constexpr auto kModel = "microsoft/focalnet-tiny";
        const std::vector<std::string> labels(1000, "class");
        const nlohmann::json metadata{{"input_image_h", 224},
                                      {"input_image_w", 224},
                                      {"num_classes", 1000},
                                      {"vocabulary_id", kModel},
                                      {"labels", labels}};
        const auto data = metadata.dump();
        const auto config = trtmc::focalnet::parse_config(data);
        if (config.num_classes != 1000 || config.labels != labels || config.vocabulary_id != kModel)
            throw std::runtime_error("incorrect runtime class metadata");

        auto extra = metadata;
        extra["crop_size"] = 128;
        check_rejection(extra.dump(),
                        "focalnet runtime.json must contain exactly the supported fields");
        check_rejection("{\"input_image_h\":1," + data.substr(1),
                        "focalnet runtime.json contains a duplicate key");
        check_rejection(data + '\0', "focalnet runtime.json contains a raw NUL");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
