/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "../../runtime/preprocess.h"
#include "trtmc/trtmc.hpp"

#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>

namespace {

void check_preprocessing() {
    const std::uint8_t rgb[] = {5, 10, 40, 5, 10, 40};
    const trtmc::internal::ImageView frame{rgb, sizeof(rgb), 1,
                                           2,   3,           trtmc::internal::ImageFormat::UInt8};
    constexpr size_t area = trtmc::tvp::kFrameSize * trtmc::tvp::kFrameSize;
    std::vector<float> output(area * 3);
    trtmc::tvp::preprocess(frame, {{1, 2, 4}, {2, 4, 9}}, output.data());
    if (output[0] != 4 || output[area] != 2 || output[2 * area] != 2 || output[area / 2 - 1] != 4 ||
        output[area / 2] != 0)
        throw std::runtime_error("TVP RGB, resize or bottom padding mismatch");
}

void infer(const char* root, const char* bundle, const char* raw, const char* metadata) {
    std::ifstream manifest(metadata);
    const auto input = nlohmann::json::parse(manifest);
    const auto height = input.at("height").get<uint32_t>(),
               width = input.at("width").get<uint32_t>();
    const auto frame_size = size_t(height) * width * 3;
    std::vector<uint8_t> pixels(frame_size * trtmc::tvp::kNumFrames);
    std::ifstream clip(raw, std::ios::binary);
    if (!clip.read(reinterpret_cast<char*>(pixels.data()), pixels.size()) ||
        clip.peek() != std::char_traits<char>::eof())
        throw std::runtime_error("TVP clip bytes do not match the declared dimensions");
    trtmc::TextVideoToTemporalSpanRequest request;
    request.duration_seconds = input.at("duration");
    request.video.timestamps_seconds = input.at("timestamps").get<std::vector<double>>();
    for (int frame = 0; frame < trtmc::tvp::kNumFrames; ++frame)
        request.video.frames.emplace_back(
            trtmc::Span<const uint8_t>{pixels.data() + frame_size * frame, frame_size}, height,
            width);
    trtmc::LoadOptions options;
    options.runtime_root = root;
    const auto model = trtmc::Model::load(bundle, options);
    if (model.info().bundle_task != trtmc::TextVideoToTemporalSpan::kTask)
        throw std::runtime_error("TVP bundle declares the wrong Task");
    const auto task = model.task<trtmc::TextVideoToTemporalSpan>();
    auto output = nlohmann::json::array();
    for (const auto& query : input.at("queries")) {
        request.query = query.get<std::string>();
        const auto span = task.run(request);
        output.push_back({span.start_seconds, span.end_seconds});
    }
    std::cout << output.dump() << '\n';
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 1)
            check_preprocessing();
        else if (argc == 5)
            infer(argv[1], argv[2], argv[3], argv[4]);
        else
            return 2;
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
