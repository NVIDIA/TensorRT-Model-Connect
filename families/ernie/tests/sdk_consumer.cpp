/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Public C++ SDK consumer for ERNIE end-to-end validation:
//   test_ernie_sdk_cpp <bundle> <runtime_root> <text>

#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <trtmc/features.hpp>
#include <trtmc/trtmc.hpp>

namespace {

void write_floats(trtmc::Span<const float> values) {
    std::cout << '[';
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (!std::isfinite(values[i]))
            throw std::runtime_error("ERNIE C++ SDK returned non-finite float");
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
        trtmc::LoadOptions opts;
        opts.runtime_root = argv[2];
        auto model = trtmc::Model::load(argv[1], opts);

        const auto emb_task = model.task<trtmc::TextToEmbedding>();
        const auto pool_task = model.task<trtmc::TextToPooledFeatures>();
        const auto tok_task = model.task<trtmc::TextToTokenFeatures>();
        if (!emb_task.config_fields().empty() || !pool_task.config_fields().empty() ||
            !tok_task.config_fields().empty())
            throw std::runtime_error("ERNIE must expose no runtime configuration fields");

        const auto emb_res = emb_task.run({text, trtmc::EmbeddingRole::Default});
        const auto pool_res = pool_task.run({text});
        const auto tok_res = tok_task.run({text});

        if (emb_res.pooling() != "mean" || emb_res.normalization() != "none" ||
            emb_res.values().empty())
            throw std::runtime_error("invalid ERNIE embedding result");
        if (pool_res.pooling() != "cls" || pool_res.normalization() != "none" ||
            pool_res.values().empty())
            throw std::runtime_error("invalid ERNIE pooled features result");
        if (tok_res.features().values.empty() || tok_res.tokens().size() != tok_res.features().rows)
            throw std::runtime_error("invalid ERNIE token features result");

        std::cout << std::setprecision(std::numeric_limits<float>::max_digits10)
                  << "{\"embedding\":";
        write_floats(emb_res.values());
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
            throw std::runtime_error("failed to write ERNIE C++ SDK output");
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << '\n';
        return 1;
    }
    return 0;
}
