/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/swiftformer/runtime/runtime_config.h"

#include <fstream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using trtmc::swiftformer::parse_runtime_config;

void check_rejected(std::string_view data, std::string_view reason) {
    try {
        (void)parse_runtime_config(data);
    } catch (const std::exception& error) {
        if (std::string_view(error.what()).find(reason) != std::string_view::npos)
            return;
        throw;
    }
    throw std::runtime_error("Invalid runtime metadata accepted");
}

void check_vocabulary(std::string_view data) {
    const auto config = parse_runtime_config(data);
    if (config.vocabulary_id != "MBZUAI/swiftformer-xs" || config.num_classes != 1000 ||
        config.labels.size() != 1000)
        throw std::runtime_error("Runtime metadata did not preserve the XS vocabulary");
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 2) {
        std::ifstream input(argv[1]);
        if (!input)
            throw std::runtime_error("Cannot open generated metadata");
        check_vocabulary(std::string(std::istreambuf_iterator<char>(input), {}));
    }
    nlohmann::json metadata = {
        {"input_image_h", 224},
        {"input_image_w", 224},
        {"resample", 2},
        {"num_classes", 1000},
        {"image_mean", {0.485, 0.456, 0.406}},
        {"image_std", {0.229, 0.224, 0.225}},
        {"labels", std::vector<std::string>(1000, "class")},
        {"vocabulary_id", "MBZUAI/swiftformer-xs"},
    };
    const auto valid = metadata.dump();
    check_vocabulary(valid);
    check_rejected("{\"input_image_h\":113," + valid.substr(1), "duplicate key");
    for (const auto& height : {nlohmann::json(113), nlohmann::json(224.0), nlohmann::json(-1)}) {
        metadata["input_image_h"] = height;
        check_rejected(metadata.dump(), "input_image_h");
    }
    metadata["input_image_h"] = 224;
    metadata["image_std"][0] = 0;
    check_rejected(metadata.dump(), "image_std");
    metadata["image_std"][0] = 0.229;
    metadata.erase("input_image_w");
    check_rejected(metadata.dump(), "input_image_w");
    check_rejected(valid + '\0' + "{}", "NUL byte");
    return 0;
}
