/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "sdk_consumer.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <trtmc/trtmc.hpp>
namespace {
struct Sample {
    std::string query;
    std::vector<int32_t> ids, source;
    std::vector<uint8_t> bytes;
    std::vector<float> rgb, expected;
    size_t rows;
};
Sample read(const nlohmann::json& row) {
    Sample sample;
    const auto& matrix = row.at("expected");
    sample.rows = matrix.at("num_vectors");
    sample.expected = matrix.at("data").get<std::vector<float>>();
    if (!sample.rows || sample.rows > 128 || matrix.at("dim") != 128 ||
        sample.expected.size() != sample.rows * 128)
        throw std::invalid_argument("expected a complete retrieval matrix");
    if (row.contains("query")) {
        sample.query = row.at("query");
        sample.ids = row.at("ids").get<std::vector<int32_t>>();
        sample.source = row.at("source").get<std::vector<int32_t>>();
        if (sample.ids.size() != sample.rows || sample.source.size() != sample.rows)
            throw std::invalid_argument("query token mapping length differs");
    } else {
        std::ifstream in(row.at("file").get<std::string>(), std::ios::binary);
        sample.rgb.resize(224 * 224 * 3);
        if (!in.read(reinterpret_cast<char*>(sample.rgb.data()),
                     sample.rgb.size() * sizeof(float)) ||
            in.peek() != EOF)
            throw std::runtime_error("invalid fixed image fixture");
        for (auto f : sample.rgb) {
            if (!(f >= 0 && f <= 1))
                throw std::invalid_argument("invalid fixture channel");
            sample.bytes.push_back(static_cast<uint8_t>(std::round(f * 255.0F)));
        }
    }
    return sample;
}
void check(trtmc::FloatMatrixView m, const Sample& sample) {
    if (m.rows != sample.rows || m.columns != 128 ||
        !std::equal(m.values.begin(), m.values.end(), sample.expected.begin(),
                    sample.expected.end()))
        throw std::runtime_error("C++ retrieval result changed values, row order or width");
}
} // namespace
int main(int argc, char** argv) {
    try {
        if (argc != 4)
            throw std::invalid_argument("usage: colqwen2_sdk BUNDLE RUNTIME EXPECTATIONS");
        std::ifstream f(argv[3]);
        const auto rows = nlohmann::json::parse(f);
        std::vector<Sample> samples;
        for (const auto& row : rows)
            samples.push_back(read(row));
        std::vector<ColQwen2Case> cases;
        {
            trtmc::LoadOptions options;
            options.runtime_root = argv[2];
            auto model = trtmc::Model::load(argv[1], options);
            auto queries = model.task<trtmc::TextToTokenFeatures>();
            auto documents = model.task<trtmc::ImageToRetrievalVectors>();
            for (const auto& sample : samples) {
                ColQwen2Case wire{};
                wire.expected = {sample.expected.data(), sample.expected.size(), sample.rows, 128};
                if (!sample.rgb.empty()) {
                    trtmc::ImageInput image{
                        trtmc::Span<const float>{sample.rgb.data(), sample.rgb.size()}, 224, 224};
                    check(documents.run({image}).vectors(), sample);
                    wire.image = {sample.bytes.data(), sample.bytes.size(), 224, 224, 3,
                                  TRTMC_IMAGE_UINT8};
                } else {
                    const auto result = queries.run({sample.query});
                    check(result.features(), sample);
                    if (result.tokens().size() != sample.rows)
                        throw std::runtime_error("C++ missing token mapping");
                    for (size_t i = 0; i < sample.rows; ++i)
                        if (result.tokens()[i].token_id != sample.ids[i] ||
                            result.tokens()[i].input_index != sample.source[i] ||
                            result.tokens()[i].token_index != i ||
                            result.tokens()[i].has_byte_offsets)
                            throw std::runtime_error("C++ query token position or framing changed");
                    wire.ids = {sample.ids.data(), sample.ids.size()};
                }
                cases.push_back(wire);
            }
        }
        if (!colqwen2_check_c(argv[1], argv[2], cases.data(), cases.size()))
            throw std::runtime_error("C11 retrieval matrix, metadata or lifetime differs");
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << '\n';
        return 1;
    }
}
