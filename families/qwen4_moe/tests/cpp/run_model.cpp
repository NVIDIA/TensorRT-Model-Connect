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
void run_request(const trtmc::Model& model, const char* input_path, const char* output_path) {
    std::ifstream input(input_path);
    if (!input)
        throw std::runtime_error("Cannot open request JSON");
    nlohmann::json request;
    input >> request;
    std::deque<std::vector<std::uint8_t>> buffers;
    std::vector<trtmc::ImageInput> images;
    if (request.contains("files")) {
        for (const auto& img : request.at("files")) {
            std::ifstream file(img.at("path").get<std::string>(), std::ios::binary);
            if (!file)
                throw std::runtime_error("Cannot read RGB image fixture");
            buffers.emplace_back(std::istreambuf_iterator<char>(file),
                                 std::istreambuf_iterator<char>());
            const auto& pixels = buffers.back();
            images.emplace_back(trtmc::Span<const std::uint8_t>{pixels.data(), pixels.size()},
                                img.at("height").get<std::uint32_t>(),
                                img.at("width").get<std::uint32_t>());
        }
    }

    trtmc::Config config;
    if (request.contains("max_new_tokens"))
        config.add("max_new_tokens", request.at("max_new_tokens").get<std::int64_t>());
    config.add("temperature", request.value("temperature", 0.0));
    if (request.contains("top_k"))
        config.add("top_k", request.at("top_k").get<std::int64_t>());
    if (request.contains("top_p"))
        config.add("top_p", request.at("top_p").get<double>());
    if (request.contains("seed"))
        config.add("seed", request.at("seed").get<std::int64_t>());
    if (request.contains("enable_thinking"))
        config.add("enable_thinking", request.at("enable_thinking").get<bool>());
    if (request.contains("reasoning_effort"))
        config.add("reasoning_effort", request.at("reasoning_effort").get<std::string>());
    if (request.contains("use_chat_template"))
        config.add("use_chat_template", request.at("use_chat_template").get<bool>());

    const std::string mode = request.value("mode", "images");
    const auto result = [&]() {
        if (mode == "text") {
            if (request.contains("token_ids")) {
                const auto ids = request.at("token_ids").get<std::vector<std::int32_t>>();
                return model.task<trtmc::TextContinuation>().run(
                    trtmc::TextContinuationRequest{ids}, config);
            }
            const std::string prompt = request.at("prompt").get<std::string>();
            return model.task<trtmc::TextContinuation>().run(trtmc::TextContinuationRequest{prompt},
                                                             config);
        }
        const std::string prompt = request.at("prompt").get<std::string>();
        const trtmc::TextPart text{prompt};
        if (mode == "video") {
            std::vector<double> timestamps;
            if (request.contains("timestamps"))
                timestamps = request.at("timestamps").get<std::vector<double>>();
            trtmc::VideoInput video{std::move(images), std::move(timestamps)};
            return model.task<trtmc::VideoTextToText>().run(
                trtmc::VideoTextToTextRequest::from_parts({std::move(video), text}), config);
        }
        std::vector<trtmc::ImagesTextPart> parts;
        for (const auto& image : images)
            parts.emplace_back(image);
        parts.emplace_back(text);
        return model.task<trtmc::ImagesTextToText>().run(
            trtmc::ImagesTextToTextRequest::from_parts(std::move(parts)), config);
    }();

    const auto ids = result.token_ids();
    const nlohmann::json output{
        {"text", std::string(result.text())},
        {"token_ids", std::vector<std::int32_t>(ids.begin(), ids.end())},
        {"prefill_ms", result.prefill_ms()},
        {"decode_ms", result.decode_ms()},
    };
    std::ofstream out(output_path);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out << output.dump(2) << '\n';
}
} // namespace

int main(int argc, char** argv) {
    if (argc < 5 || (argc - 3) % 2 != 0) {
        std::cerr << "usage: qwen4_moe_sdk_runner BUNDLE RUNTIME_ROOT REQUEST.json RESULT.json "
                     "[REQUEST.json RESULT.json ...]\n";
        return 2;
    }
    try {
        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        const auto model = trtmc::Model::load(argv[1], options);
        int status = 0;
        for (int i = 3; i < argc; i += 2) {
            std::cerr << "[qwen4-sdk] request=" << (i - 3) / 2 << '\n';
            try {
                run_request(model, argv[i], argv[i + 1]);
                std::cerr << "[qwen4-sdk] status=0\n";
            } catch (const std::exception& error) {
                std::cerr << error.what() << "\n[qwen4-sdk] status=1\n";
                status = 1;
            }
        }
        return status;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
