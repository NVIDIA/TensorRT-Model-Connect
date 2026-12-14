/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Public C++ SDK consumer for RoCBert end-to-end validation:
//   test_roc_bert_sdk_cpp <bundle> <runtime_root> <text>

#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <trtmc/features.hpp>
#include <trtmc/trtmc.hpp>
#include <tuple>
#include <utility>

namespace {

void write_floats(trtmc::Span<const float> values) {
    std::cout << '[';
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (!std::isfinite(values[i]))
            throw std::runtime_error("RoCBert C++ SDK returned non-finite float");
        if (i)
            std::cout << ',';
        std::cout << values[i];
    }
    std::cout << ']';
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 4)
        return 2;
    try {
        const std::string text = argv[3];
        auto [mlm_res, pool_res, tok_res] = [&] {
            trtmc::LoadOptions opts;
            opts.runtime_root = argv[2];
            auto model = trtmc::Model::load(argv[1], opts);

            const auto mlm_task = model.task<trtmc::MaskedTextToTokenScores>();
            const auto pool_task = model.task<trtmc::TextToPooledFeatures>();
            const auto tok_task = model.task<trtmc::TextToTokenFeatures>();
            if (!mlm_task.config_fields().empty() || !pool_task.config_fields().empty() ||
                !tok_task.config_fields().empty()) {
                throw std::runtime_error("RoCBert must expose no runtime configuration fields");
            }
            auto mlm = mlm_task.run({trtmc::TextSource{text}});
            auto pool = pool_task.run({trtmc::TextSource{text}});
            auto tok = tok_task.run({trtmc::TextSource{text}});
            return std::make_tuple(std::move(mlm), std::move(pool), std::move(tok));
        }();

        const auto logits = mlm_res.logits();
        const auto positions = mlm_res.positions();
        if (logits.rows == 0 || logits.rows != positions.size() ||
            mlm_res.vocabulary_id() != "roc_bert") {
            throw std::runtime_error("invalid RoCBert masked token scores result");
        }
        if (pool_res.pooling() != "cls" || pool_res.normalization() != "none" ||
            pool_res.values().empty()) {
            throw std::runtime_error("invalid RoCBert pooled features result");
        }
        if (tok_res.features().values.empty() ||
            tok_res.tokens().size() != tok_res.features().rows) {
            throw std::runtime_error("invalid RoCBert token features result");
        }

        std::cout << std::setprecision(std::numeric_limits<float>::max_digits10)
                  << "{\"masked_shape\":[" << logits.rows << ',' << logits.columns
                  << "],\"masked_positions\":[";
        for (std::size_t i = 0; i < positions.size(); ++i) {
            if (i)
                std::cout << ',';
            std::cout << positions[i].token_index;
        }
        std::cout << "],\"masked_logits\":";
        write_floats(logits.values);
        std::cout << ",\"pooled\":";
        write_floats(pool_res.values());
        std::cout << ",\"token_ids\":[";
        const auto tokens = tok_res.tokens();
        for (std::size_t i = 0; i < tokens.size(); ++i) {
            if (i)
                std::cout << ',';
            std::cout << tokens[i].token_id;
        }
        std::cout << "],\"token_shape\":[" << tok_res.features().rows << ','
                  << tok_res.features().columns << "],\"token_values\":";
        write_floats(tok_res.features().values);
        std::cout << "}\n";
        std::cout.flush();
        if (!std::cout)
            throw std::runtime_error("failed to write RoCBert C++ SDK output");
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << '\n';
        return 1;
    }
    return 0;
}
