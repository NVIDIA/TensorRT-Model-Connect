/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <trtmc/language.hpp>

namespace {

struct Input {
    std::vector<int32_t> ids;
    std::vector<uint8_t> mask;

    explicit Input(const nlohmann::json& json)
        : ids(json.at("token_ids").get<std::vector<int32_t>>()),
          mask(json.at("attention_mask").get<std::vector<uint8_t>>()) {}

    trtmc::LanguageTokenSequence view() const {
        return {{ids.data(), ids.size()}, {mask.data(), mask.size()}};
    }
};

nlohmann::json encode(const trtmc_token_axis_states_view_v1& axis) {
    const auto& matrix = axis.last_hidden_state;
    return {
        {"shape", {matrix.rows, matrix.columns}},
        {"values", std::vector<float>(matrix.data, matrix.data + matrix.count)},
        {"token_ids",
         std::vector<int32_t>(axis.token_ids.data, axis.token_ids.data + axis.token_ids.size)},
        {"attention_mask",
         std::vector<uint8_t>(axis.attention_mask.data,
                              axis.attention_mask.data + axis.attention_mask.count)},
    };
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 4)
        return 2;
    try {
        std::ifstream fixture(argv[3]);
        const auto input = nlohmann::json::parse(fixture);
        const Input source(input.at("source"));
        const Input decoder(input.at("decoder"));
        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        const auto model = trtmc::Model::load(argv[1], options);
        const auto result = model.task<trtmc::TextEncoderDecoderHiddenStates>().run(
            {source.view(), decoder.view()});
        const auto value = result.view();
        std::cout << nlohmann::json{{"encoder", encode(value.encoder)},
                                    {"decoder", encode(value.decoder)}}
                         .dump()
                  << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
