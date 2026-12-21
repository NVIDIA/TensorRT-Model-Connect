/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/* Public C++ SDK consumer for RoFormer masked_text_to_token_scores. */
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <trtmc/features.hpp>
#include <utility>

namespace {

void print_json_string(std::string_view value) {
    std::cout << '"';
    for (const unsigned char byte : value) {
        if (byte == '"' || byte == '\\')
            std::cout << '\\' << static_cast<char>(byte);
        else if (byte < 32)
            std::cout << "\\u" << std::hex << std::setw(4) << std::setfill('0')
                      << static_cast<unsigned>(byte) << std::dec << std::setfill(' ');
        else
            std::cout << static_cast<char>(byte);
    }
    std::cout << '"';
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "Usage: " << argv[0] << " BUNDLE RUNTIME_ROOT MASKED_SMILES\n";
        return 2;
    }
    try {
        auto result = [&] {
            trtmc::LoadOptions options;
            options.runtime_root = argv[2];
            auto model = trtmc::Model::load(argv[1], options);
            const auto fill = model.task<trtmc::MaskedTextToTokenScores>();
            if (!fill.config_fields().empty())
                throw std::runtime_error("RoFormer must expose no runtime Config fields");
            return fill.run({trtmc::TextSource{std::string(argv[3])}});
        }();

        const auto logits = result.logits();
        const auto positions = result.positions();
        if (logits.rows == 0 || logits.rows != positions.size() ||
            logits.values.size() != logits.rows * logits.columns) {
            throw std::runtime_error("inconsistent RoFormer vocabulary_scores shape");
        }

        std::cout << std::setprecision(std::numeric_limits<float>::max_digits10) << "{\"shape\":["
                  << logits.rows << ',' << logits.columns << "],\"vocabulary_id\":";
        print_json_string(result.vocabulary_id());
        std::cout << ",\"positions\":[";
        for (std::size_t i = 0; i < positions.size(); ++i) {
            const auto& token = positions.data()[i];
            std::cout << (i ? "," : "") << "{\"token_id\":" << token.token_id
                      << ",\"token_index\":" << token.token_index
                      << ",\"input_index\":" << token.input_index << '}';
        }
        std::cout << "],\"logits\":[";
        for (std::size_t i = 0; i < logits.values.size(); ++i) {
            if (!std::isfinite(logits.values.data()[i]))
                throw std::runtime_error("RoFormer returned a non-finite logit");
            std::cout << (i ? "," : "") << logits.values.data()[i];
        }
        std::cout << "]}\n";
        std::cout.flush();
        if (!std::cout)
            throw std::runtime_error("failed to write RoFormer C++ SDK output");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
