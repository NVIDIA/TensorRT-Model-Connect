/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <trtmc/trtmc.hpp>

extern "C" int verify_git_c(const char*, const char*, trtmc_image_input_v1, const char*, int64_t,
                            trtmc_i32_view, trtmc_string_view);
namespace {
struct Example {
    std::vector<float> pixels;
    std::string prefix;
    std::uint32_t height, width;
    std::int64_t limit;

    trtmc::ImagesTextToTextRequest input() const {
        trtmc::ImageInput image{{pixels.data(), pixels.size()}, height, width};
        return trtmc::ImagesTextToTextRequest::from_parts({image, trtmc::TextPart{prefix}});
    }
};
nlohmann::json encode(const trtmc::TextContinuationResult& result) {
    const auto ids = result.token_ids();
    return {{"text", std::string(result.text())},
            {"token_ids", std::vector<int32_t>(ids.begin(), ids.end())}};
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 4)
            throw std::invalid_argument("usage: test_git_sdk_cpp BUNDLE ROOT REQUESTS");
        std::ifstream file(argv[3]);
        auto requests = nlohmann::json::parse(file);
        std::vector<Example> examples;
        for (const auto& r : requests) {
            Example e{r.at("pixels").get<std::vector<float>>(), r.at("prompt").get<std::string>(),
                      r.at("height").get<uint32_t>(), r.at("width").get<uint32_t>(),
                      r.at("max_new_tokens").get<int64_t>()};
            if (!e.height || !e.width || e.height > e.pixels.max_size() / e.width / 3 ||
                e.pixels.size() != static_cast<std::size_t>(e.height) * e.width * 3)
                throw std::invalid_argument("invalid GIT fixture storage");
            examples.push_back(std::move(e));
        }
        if (examples.empty())
            throw std::invalid_argument("no GIT inputs");
        auto results = nlohmann::json::array();
        {
            trtmc::LoadOptions options;
            options.runtime_root = argv[2];
            auto task = trtmc::Model::load(argv[1], options).task<trtmc::ImagesTextToText>();
            for (const auto& e : examples)
                results.push_back(encode(task.run(e.input(), {{"max_new_tokens", e.limit}})));
            const auto& first = examples.front();
            for (int mode = 0; mode < 6; ++mode) {
                auto bad = first;
                if (mode == 0)
                    bad.pixels.front() = std::numeric_limits<float>::quiet_NaN();
                if (mode == 3)
                    bad.height = 0;
                trtmc::Config config{{"max_new_tokens", mode == 1 ? 1000000 : first.limit}};
                if (mode == 2)
                    config.add("use_chat_template", true);
                auto req = bad.input();
                if (mode == 4)
                    req.messages[0].role = trtmc::MessageRole::Assistant;
                if (mode == 5)
                    req.messages[0].parts.push_back(req.messages[0].parts[0]);
                try {
                    (void)task.run(req, config);
                    return 1;
                } catch (const trtmc::Error& ex) {
                    if (ex.code() != TRTMC_INVALID_ARGUMENT && ex.code() != TRTMC_INVALID_CONFIG)
                        throw;
                }
            }
            if (task.run(first.input()).token_ids().empty() ||
                encode(task.run(first.input(), {{"max_new_tokens", first.limit}})) !=
                    results.front())
                throw std::runtime_error("GIT default budget or recovery failed");
        }
        for (std::size_t i = 0; i < examples.size(); ++i) {
            const auto& e = examples[i];
            std::vector<uint8_t> bytes;
            bytes.reserve(e.pixels.size());
            for (const float v : e.pixels)
                bytes.push_back(static_cast<uint8_t>(std::lround(v * 255)));
            auto ids = results[i]["token_ids"].get<std::vector<int32_t>>();
            const auto text = results[i]["text"].get<std::string>();
            if (!verify_git_c(argv[1], argv[2],
                              {bytes.data(), bytes.size(), e.height, e.width, 3, TRTMC_IMAGE_UINT8},
                              e.prefix.c_str(), e.limit, {ids.data(), ids.size()},
                              {text.data(), text.size()}))
                throw std::runtime_error("GIT C11 UInt8 caption disagrees with C++17 FP32 caption");
        }
        std::cout << results.dump() << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
