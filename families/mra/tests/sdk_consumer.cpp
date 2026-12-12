/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <trtmc/features.hpp>

int main(int argc, char** argv) {
    if (argc != 5) {
        std::cerr << "Usage: " << argv[0] << " BUNDLE RUNTIME_ROOT TEXT LOGIT_FILE\n";
        return 2;
    }
    try {
        const auto result = [&] {
            trtmc::LoadOptions options;
            options.runtime_root = argv[2];
            const auto model = trtmc::Model::load(argv[1], options);
            return model.task<trtmc::MaskedTextToTokenScores>().run({std::string(argv[3])});
        }();
        const auto logits = result.logits();
        const auto positions = result.positions();
        if (logits.rows != 1 || logits.columns != 50265 || logits.values.size() != 50265 ||
            positions.size() != 1 || positions.data()[0].token_id != 50264)
            throw std::runtime_error("MRA C++ SDK returned unexpected masked-token scores");
        std::ofstream output(argv[4], std::ios::binary);
        output.write(reinterpret_cast<const char*>(logits.values.data()), 50265 * sizeof(float));
        output.close();
        return output ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
