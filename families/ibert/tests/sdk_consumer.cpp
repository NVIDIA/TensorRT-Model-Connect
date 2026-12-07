/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/* Public C++ SDK consumer for the I-BERT family end-to-end test. */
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
void json_string(std::string_view value) {
    std::cout << '"';
    for (const unsigned char byte : value) {
        if (byte == '"' || byte == '\\') {
            std::cout << '\\' << static_cast<char>(byte);
        } else if (byte < 32) {
            std::cout << "\\u" << std::hex << std::setw(4) << std::setfill('0')
                      << static_cast<unsigned>(byte) << std::dec << std::setfill(' ');
        } else {
            std::cout << static_cast<char>(byte);
        }
    }
    std::cout << '"';
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "Usage: " << argv[0] << " BUNDLE RUNTIME_ROOT MASKED_TEXT\n";
        return 2;
    }
    try {
        // Result must outlive the model handle.
        auto scores = [&] {
            trtmc::LoadOptions options;
            options.runtime_root = argv[2];
            auto model = trtmc::Model::load(argv[1], options);
            const auto task = model.task<trtmc::MaskedTextToTokenScores>();
            if (!task.config_fields().empty()) {
                throw std::runtime_error("I-BERT must expose zero runtime Config fields");
            }
            return task.run({trtmc::TextSource{std::string(argv[3])}});
        }();

        const auto logits = scores.logits();
        const auto positions = scores.positions();
        if (logits.rows == 0 || logits.rows != positions.size() ||
            logits.values.size() != logits.rows * logits.columns) {
            throw std::runtime_error("I-BERT returned inconsistent scores shape");
        }

        std::cout << std::setprecision(std::numeric_limits<float>::max_digits10) << "{\"shape\":["
                  << logits.rows << ',' << logits.columns << "],\"vocabulary_id\":";
        json_string(scores.vocabulary_id());
        std::cout << ",\"positions\":[";
        for (std::size_t i = 0; i < positions.size(); ++i) {
            const auto& token = positions.data()[i];
            std::cout << (i ? "," : "") << "{\"token_id\":" << token.token_id
                      << ",\"token_index\":" << token.token_index
                      << ",\"input_index\":" << token.input_index << '}';
        }
        std::cout << "],\"logits\":[";
        for (std::size_t i = 0; i < logits.values.size(); ++i) {
            const float value = logits.values.data()[i];
            if (!std::isfinite(value)) {
                throw std::runtime_error("I-BERT returned a non-finite logit");
            }
            std::cout << (i ? "," : "") << value;
        }
        std::cout << "]}\n";
        std::cout.flush();
        if (!std::cout) {
            throw std::runtime_error("Failed to write I-BERT SDK output");
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
