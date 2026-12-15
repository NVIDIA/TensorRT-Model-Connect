/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/colmodernvbert/runtime/image_preprocess.h"
#include "families/colmodernvbert/runtime/pipeline.h"

#include <cmath>
#include <iostream>

namespace {
bool query_uses_published_embedding_size() {
    using namespace trtmc::colmodernvbert;
    constexpr std::string_view json = R"({
        "model": {"type": "BPE", "vocab": {"x": 0}, "merges": []},
        "added_tokens": [
            {"id": 50405, "content": "<end_of_utterance>", "special": true},
            {"id": 50408, "content": "<out-of-range>", "special": true}
        ]
    })";
    const auto tokenizer = CreateBpeTokenizer(json.data(), json.size());
    RuntimeConfig config;
    config.max_query_length = 512;
    config.query_suffix = "<end_of_utterance>";
    if (query_tokens(*tokenizer, config, "x") != std::vector<int32_t>{0, 50405})
        return false;
    try {
        query_tokens(*tokenizer, config, "<out-of-range>");
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}
} // namespace

int main() {
    if (!query_uses_published_embedding_size())
        return 1;
    std::vector<float> query(256), document(384);
    query[0] = 1;
    query[128 + 1] = 1;
    document[0] = .5F;
    document[128 + 1] = .75F;
    document[256] = -.5F;
    if (!(std::abs(trtmc::colmodernvbert::maxsim(query, document) - 1.25F) <= 1e-6F))
        return 1;
    bool rejected = false;
    try {
        trtmc::colmodernvbert::maxsim({1}, document);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    if (!rejected)
        return 1;
    std::vector<uint8_t> pixels(3, 128);
    trtmc::internal::ImageView image{
        pixels.data(), pixels.size(), 1, 1, 3, trtmc::internal::ImageFormat::UInt8};
    auto x = trtmc::colmodernvbert::prepare_document(image);
    if (x.size() != 17 * 3 * 512 * 512)
        return 1;
    for (float value : x)
        if (!(std::abs(value - 1.F / 255) <= 1e-6F))
            return 1;
    image.width = 2;
    rejected = false;
    try {
        trtmc::colmodernvbert::prepare_document(image);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    return rejected ? 0 : 1;
}
