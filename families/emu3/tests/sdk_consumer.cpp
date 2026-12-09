/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "cpp/chat_c.h"

#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <trtmc/trtmc.hpp>

namespace {
struct Example {
    std::vector<float> pixels;
    std::vector<uint8_t> bytes;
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
            throw std::invalid_argument("usage: test_emu3_sdk_cpp BUNDLE ROOT REQUESTS");
        std::ifstream file(argv[3]);
        auto requests = nlohmann::json::parse(file);
        std::vector<Example> examples;
        for (const auto& r : requests) {
            Example e;
            e.prefix = r.at("prompt").get<std::string>();
            e.height = r.at("height").get<uint32_t>();
            e.width = r.at("width").get<uint32_t>();
            e.limit = r.at("max_new_tokens").get<int64_t>();
            if (e.height != 512 || e.width != 512)
                throw std::invalid_argument("invalid Emu3 fixture shape");
            e.pixels.resize(512 * 512 * 3);
            std::ifstream input(r.at("file").get<std::string>(), std::ios::binary);
            if (!input.read(reinterpret_cast<char*>(e.pixels.data()),
                            e.pixels.size() * sizeof(float)))
                throw std::runtime_error("could not read Emu3 RGB fixture");
            e.bytes.reserve(e.pixels.size());
            for (float v : e.pixels) {
                if (!(v >= 0 && v <= 1))
                    throw std::invalid_argument("invalid fixture pixels");
                e.bytes.push_back(static_cast<uint8_t>(std::lround(v * 255)));
            }
            examples.push_back(std::move(e));
        }
        if (examples.empty())
            throw std::invalid_argument("no Emu3 inputs");
        auto results = nlohmann::json::array();
        {
            trtmc::LoadOptions options;
            options.runtime_root = argv[2];
            auto task = trtmc::Model::load(argv[1], options).task<trtmc::ImagesTextToText>();
            for (const auto& e : examples)
                results.push_back(encode(task.run(e.input(), {{"max_new_tokens", e.limit}})));
            const auto& first = examples.front();
            for (int mode = 0; mode < 10; ++mode) {
                auto bad = first;
                if (mode == 1)
                    bad.height = 0;
                if (mode == 2)
                    bad.pixels.front() = std::numeric_limits<float>::quiet_NaN();
                if (mode == 3)
                    bad.pixels.front() = 1.1F;
                if (mode == 4)
                    bad.prefix = std::string(10000, 'a');
                trtmc::Config config{{"max_new_tokens", mode == 5 ? 0 : first.limit}};
                if (mode == 6)
                    config.add("top_k", std::int64_t{2});
                if (mode == 7)
                    config.add("eos_token_id", std::int64_t{99});
                if (mode == 8)
                    config.add("generation_mode", "raw");
                auto req = bad.input();
                if (mode == 0)
                    std::get<trtmc::ImageInput>(req.messages[0].parts[0]).wire.data = nullptr;
                if (mode == 9)
                    req.messages[0].parts.pop_back();
                try {
                    (void)task.run(req, config);
                    return 1;
                } catch (const trtmc::Error& ex) {
                    if (ex.code() != TRTMC_INVALID_ARGUMENT && ex.code() != TRTMC_INVALID_CONFIG)
                        throw;
                }
            }
            if (encode(task.run(first.input(), {{"max_new_tokens", first.limit}})) !=
                results.front())
                throw std::runtime_error("Emu3 did not recover after rejected request");
        }
        // Check all images via C against the owned C++ results with one model loaded at a time.
        std::vector<Emu3ChatCase> cases;
        std::vector<std::vector<std::int32_t>> targets(examples.size());
        for (std::size_t i = 0; i < examples.size(); ++i) {
            const auto& e = examples[i];
            targets[i] = results[i]["token_ids"].get<std::vector<std::int32_t>>();
            const auto& txt = results[i]["text"].get_ref<const std::string&>();
            cases.push_back(
                {{e.bytes.data(), e.bytes.size(), e.height, e.width, 3, TRTMC_IMAGE_UINT8},
                 {e.prefix.data(), e.prefix.size()},
                 e.limit,
                 {targets[i].data(), targets[i].size()},
                 {txt.data(), txt.size()}});
        }
        if (!verify_emu3_c(argv[1], argv[2], cases.data(), cases.size()))
            throw std::runtime_error("Emu3 C11 and C++17 outputs disagree");
        std::cout << results.dump() << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
