/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "trtmc/language.hpp"

#include <deque>
#include <fstream>
#include <iostream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

trtmc::ImageInput load_rgb_image(const nlohmann::json& spec,
                                 std::deque<std::vector<uint8_t>>& storage) {
    std::ifstream file(spec.at("path").get<std::string>(), std::ios::binary);
    if (!file)
        throw std::runtime_error("Cannot read RGB image fixture");
    storage.emplace_back(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
    const auto& bytes = storage.back();
    return trtmc::ImageInput(trtmc::Span<const uint8_t>{bytes.data(), bytes.size()},
                             spec.at("height").get<uint32_t>(), spec.at("width").get<uint32_t>());
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 5) {
        std::cerr << "usage: video_llava_inference_test BUNDLE RUNTIME_ROOT REQUEST.json "
                     "RESULT.json\n";
        return 2;
    }
    try {
        std::ifstream input(argv[3]);
        nlohmann::json request;
        input >> request;

        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        const auto model = trtmc::Model::load(argv[1], options);

        trtmc::Config config;
        config.add("max_new_tokens", request.at("max_new_tokens").get<int64_t>());
        config.add("temperature", request.value("temperature", 0.0));
        if (request.contains("top_k"))
            config.add("top_k", request.at("top_k").get<int64_t>());
        if (request.contains("top_p"))
            config.add("top_p", request.at("top_p").get<double>());
        if (request.contains("seed"))
            config.add("seed", request.at("seed").get<int64_t>());

        const std::string mode = request.at("mode").get<std::string>();
        const trtmc::TextPart text{request.at("prompt").get<std::string>()};
        std::deque<std::vector<uint8_t>> storage;

        const auto result = [&]() {
            if (mode == "image") {
                std::vector<trtmc::ImagesTextPart> parts;
                for (const auto& item : request.at("images"))
                    parts.emplace_back(load_rgb_image(item, storage));
                parts.emplace_back(text);
                return model.task<trtmc::ImagesTextToText>().run(
                    trtmc::ImagesTextToTextRequest::from_parts(std::move(parts)), config);
            }
            if (mode == "video") {
                std::vector<trtmc::ImageInput> frames;
                for (const auto& item : request.at("video_frames"))
                    frames.push_back(load_rgb_image(item, storage));
                return model.task<trtmc::VideoTextToText>().run(
                    trtmc::VideoTextToTextRequest::from_parts(
                        {trtmc::VideoInput{std::move(frames)}, text}),
                    config);
            }
            if (mode == "image_video") {
                std::vector<trtmc::ImageVideoTextPart> parts;
                for (const auto& item : request.at("images"))
                    parts.emplace_back(load_rgb_image(item, storage));
                std::vector<trtmc::ImageInput> frames;
                for (const auto& item : request.at("video_frames"))
                    frames.push_back(load_rgb_image(item, storage));
                parts.emplace_back(trtmc::VideoInput{std::move(frames)});
                parts.emplace_back(text);
                return model.task<trtmc::ImageVideoTextToText>().run(
                    trtmc::ImageVideoTextToTextRequest::from_parts(std::move(parts)), config);
            }
            throw std::invalid_argument("Unknown mode: " + mode);
        }();

        const auto ids = result.token_ids();
        const nlohmann::json output{
            {"text", std::string(result.text())},
            {"token_ids", std::vector<int32_t>(ids.begin(), ids.end())},
            {"setup_ms", result.setup_ms()},
            {"prefill_ms", result.prefill_ms()},
            {"decode_ms", result.decode_ms()},
        };
        std::ofstream file(argv[4]);
        file.exceptions(std::ios::failbit | std::ios::badbit);
        file << output.dump(2) << '\n';
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
