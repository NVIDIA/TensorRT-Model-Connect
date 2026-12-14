/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "trtmc/features.hpp"

#include <fstream>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <vector>

namespace {
using nlohmann::json;

template <class T>
trtmc::Span<const T> span(const std::vector<T>& values) {
    return {values.data(), values.size()};
}
std::vector<int64_t> integer_array(const json& array, const char* name) {
    if (!array.is_array())
        throw std::invalid_argument(std::string(name) + " must be an array");
    std::vector<int64_t> result;
    result.reserve(array.size());
    for (const auto& value : array) {
        if (!value.is_number_integer() ||
            (value.is_number_unsigned() &&
             value.get<uint64_t>() > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())))
            throw std::invalid_argument(std::string(name) + " must contain int64 values");
        result.push_back(value.get<int64_t>());
    }
    return result;
}

std::vector<uint8_t> binary_mask(const json& request, const char* name) {
    const auto integers = integer_array(request.value(name, json::array()), name);
    std::vector<uint8_t> result;
    result.reserve(integers.size());
    for (const auto value : integers) {
        if (value < 0 || value > 1)
            throw std::invalid_argument(std::string(name) + " must contain only zero or one");
        result.push_back(static_cast<uint8_t>(value));
    }
    return result;
}
} // namespace

int main(int argc, char** argv) {
    const bool unsupported_config =
        argc == 6 && std::string_view(argv[5]) == "--unsupported-config";
    if (argc != 5 && !unsupported_config) {
        std::cerr << "Usage: test_visual_bert_sdk_cpp <bundle> <runtime-root> <request.json> "
                     "<prediction-logits.bin>\n";
        return 1;
    }
    try {
        std::ifstream input(argv[3]);
        if (!input)
            throw std::runtime_error("Cannot open the VisualBERT input");
        const auto request = json::parse(input);
        const auto ids = integer_array(request.at("input_ids"), "input_ids");
        const auto text_mask = binary_mask(request, "attention_mask");
        const auto text_types =
            integer_array(request.value("token_type_ids", json::array()), "token_type_ids");
        const auto region_mask = binary_mask(request, "visual_attention_mask");
        const auto region_types = integer_array(
            request.value("visual_token_type_ids", json::array()), "visual_token_type_ids");
        const auto regions = request.at("visual_embeds").get<std::vector<std::vector<float>>>();
        if (regions.empty())
            throw std::invalid_argument("VisualBERT input must have at least one region");
        const auto width = regions.front().size();
        std::vector<float> features;
        for (const auto& row : regions) {
            if (row.size() != width)
                throw std::invalid_argument("VisualBERT visual_embeds must be rectangular");
            features.insert(features.end(), row.begin(), row.end());
        }
        std::vector<int64_t> alignment;
        std::size_t alignment_width = 0;
        if (request.contains("image_text_alignment")) {
            const auto& rows = request.at("image_text_alignment");
            if (!rows.is_array() || rows.size() != regions.size())
                throw std::invalid_argument("VisualBERT needs one alignment row per region");
            alignment_width = rows.front().size();
            for (const auto& values : rows) {
                const auto row = integer_array(values, "image_text_alignment");
                if (row.size() != alignment_width)
                    throw std::invalid_argument("VisualBERT alignment must be rectangular");
                alignment.insert(alignment.end(), row.begin(), row.end());
            }
        }
        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        const auto model = trtmc::Model::load(argv[1], options);
        const auto task = model.task<trtmc::TextRegionFeaturesToPretrainingScores>();
        const trtmc::TextRegionFeaturesToPretrainingScoresRequest typed_request{
            span(ids),         span(text_mask),
            span(text_types),  {span(features), regions.size(), width},
            span(region_mask), span(region_types),
            span(alignment),   alignment_width};
        const auto config = unsupported_config
                                ? trtmc::Config{{"unsupported_visual_bert_option", true}}
                                : trtmc::Config{};
        const auto result = task.run(typed_request, config);
        const auto tokens = result.token_logits();
        std::ofstream logits_file(argv[4], std::ios::binary);
        logits_file.write(reinterpret_cast<const char*>(tokens.values.data()),
                          static_cast<std::streamsize>(tokens.values.size() * sizeof(float)));
        logits_file.close();
        if (!logits_file)
            throw std::runtime_error("Cannot write native prediction logits");
        const auto relation = result.relation_scores();
        std::cout << json{
                         {"shape", {tokens.rows, tokens.columns}},
                         {"seq_relationship_logits",
                          std::vector<float>(relation.begin(), relation.end())},
                         {"relation_labels", result.relation_labels()},
                     }.dump()
                  << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
