/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/donut/runtime/bundle_config.h"

namespace {

void require_rejection(const std::string& metadata) {
    try {
        (void)trtmc::donut::parse_labels(metadata);
    } catch (const std::exception&) {
        return;
    }
    throw std::runtime_error("Invalid Donut bundle metadata was accepted");
}

} // namespace

int main() {
    using namespace trtmc::donut;
    std::vector<std::string> labels;
    for (std::size_t i = 0; i < kClassCount; ++i) {
        labels.push_back("label_" + std::to_string(i));
    }
    auto metadata = nlohmann::json{
        {"height", kImageHeight},
        {"width", kImageWidth},
        {"vocabulary_id", kVocabularyId},
        {"labels", labels},
    };
    const auto valid = metadata.dump();
    if (parse_labels(valid) != labels)
        throw std::runtime_error("The class vocabulary changed order");
    require_rejection(valid + '\0' + "ignored bytes");
    require_rejection("{\"height\":2560," + valid.substr(1));
    metadata["unexpected"] = true;
    require_rejection(metadata.dump());
    metadata.erase("unexpected");
    metadata["labels"][0] = std::string("bad\0label", 9);
    require_rejection(metadata.dump());
}
