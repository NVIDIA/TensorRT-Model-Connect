/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/* Public C++ SDK consumer for NeoMME end-to-end validation. */
#include "trtmc/features.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::uint32_t parse_dim(const char* raw) {
    std::size_t pos = 0;
    const unsigned long long val = std::stoull(raw, &pos, 10);
    if (pos == 0 || raw[pos] != '\0' || val == 0 ||
        val > static_cast<unsigned long long>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument("invalid image dimension");
    }
    return static_cast<std::uint32_t>(val);
}

void write_stdout_f32(trtmc::Span<const float> values) {
    if (std::fwrite(values.data(), sizeof(float), values.size(), stdout) != values.size())
        throw std::runtime_error("failed to write float32 payload to stdout");
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 8) {
        std::cerr << "Usage: " << argv[0]
                  << " BUNDLE RUNTIME_ROOT RGB_F32 HEIGHT WIDTH TEXT MLM_TEXT\n";
        return 2;
    }
    try {
        const std::uint32_t height = parse_dim(argv[4]);
        const std::uint32_t width = parse_dim(argv[5]);
        if (static_cast<std::size_t>(height) >
            std::numeric_limits<std::size_t>::max() / width / 3U / sizeof(float)) {
            throw std::invalid_argument("overflowing image dimensions");
        }
        const std::size_t count = static_cast<std::size_t>(height) * width * 3U;
        std::vector<float> pixels(count);
        std::ifstream file(argv[3], std::ios::binary);
        file.read(reinterpret_cast<char*>(pixels.data()),
                  static_cast<std::streamsize>(count * sizeof(float)));
        if (!file || file.peek() != EOF)
            throw std::runtime_error("RGB float32 file size mismatch");

        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        const auto model = trtmc::Model::load(argv[1], options);

        const trtmc::ImageInput image{{pixels.data(), pixels.size()}, height, width};
        const auto img_res = model.task<trtmc::ImageToTokenFeatures>().run({image});
        const auto txt_res =
            model.task<trtmc::TextToTokenFeatures>().run({trtmc::TextSource{argv[6]}});
        const auto mlm_res =
            model.task<trtmc::MaskedTextToTokenScores>().run({trtmc::TextSource{argv[7]}});

        for (float v : img_res.features().values) {
            if (!std::isfinite(v))
                throw std::runtime_error("non-finite image token feature");
        }
        for (float v : txt_res.features().values) {
            if (!std::isfinite(v))
                throw std::runtime_error("non-finite text token feature");
        }
        const auto logits = mlm_res.logits();
        if (logits.rows == 0 || logits.columns == 0)
            throw std::runtime_error("empty MLM logits");
        for (float v : logits.values) {
            if (!std::isfinite(v))
                throw std::runtime_error("non-finite MLM logit");
        }
        const auto row0_end = logits.values.begin() + static_cast<std::ptrdiff_t>(logits.columns);
        const auto best_it = std::max_element(logits.values.begin(), row0_end);
        const auto best_id =
            static_cast<std::uint64_t>(std::distance(logits.values.begin(), best_it));

        if (mlm_res.positions().empty())
            throw std::runtime_error("empty MLM positions");
        const std::string header =
            std::string("{\"img_rows\":") + std::to_string(img_res.features().rows) +
            ",\"img_cols\":" + std::to_string(img_res.features().columns) +
            ",\"grid_rows\":" + std::to_string(img_res.grid_rows()) +
            ",\"grid_cols\":" + std::to_string(img_res.grid_columns()) +
            ",\"txt_rows\":" + std::to_string(txt_res.features().rows) +
            ",\"txt_cols\":" + std::to_string(txt_res.features().columns) +
            ",\"mlm_rows\":" + std::to_string(logits.rows) +
            ",\"mlm_cols\":" + std::to_string(logits.columns) +
            ",\"mlm_top1\":" + std::to_string(best_id) +
            ",\"mlm_pos0\":" + std::to_string(mlm_res.positions()[0].token_index) + "}\n";
        if (std::fwrite(header.data(), 1, header.size(), stdout) != header.size())
            throw std::runtime_error("failed to write JSON header to stdout");
        write_stdout_f32(img_res.features().values);
        write_stdout_f32(txt_res.features().values);
        write_stdout_f32(logits.values);
        if (std::fflush(stdout) != 0)
            throw std::runtime_error("failed to flush stdout");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
