/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "video_c.h"

#include <algorithm>
#include <array>
#include <fstream>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <trtmc/trtmc.hpp>

namespace {
constexpr std::size_t kRgbSize = 336 * 336 * 3;
struct Example {
    std::array<std::vector<std::uint8_t>, 2> bytes;
    std::string prompt, format;
    std::int64_t limit;
};
trtmc::VideoTextToTextRequest request(trtmc::VideoInput video, const std::string& prompt) {
    return trtmc::VideoTextToTextRequest::from_parts({std::move(video), trtmc::TextPart{prompt}});
}
nlohmann::json encode(const trtmc::TextContinuationResult& result) {
    const auto ids = result.token_ids();
    return {{"token_ids", std::vector<std::int32_t>(ids.begin(), ids.end())},
            {"text", std::string(result.text())}};
}
} // namespace
int main(int argc, char** argv) {
    try {
        if (argc != 4)
            throw std::invalid_argument("usage: llava_next_video_e2e BUNDLE ROOT INPUTS");
        std::ifstream file(argv[3]);
        const auto rows = nlohmann::json::parse(file);
        if (!rows.is_array() || rows.empty())
            throw std::invalid_argument("expected nonempty requests");
        std::vector<Example> examples;
        for (const auto& row : rows) {
            Example e;
            e.prompt = row.at("prompt");
            e.format = row.at("format");
            e.limit = row.at("max_new_tokens");
            if (row.at("files").size() != 2)
                throw std::invalid_argument("expected two frame files");
            for (std::size_t i = 0; i < e.bytes.size(); ++i) {
                auto& bytes = e.bytes[i];
                bytes.resize(kRgbSize);
                std::ifstream input(row.at("files").at(i).get<std::string>(), std::ios::binary);
                if (!input.read(reinterpret_cast<char*>(bytes.data()), kRgbSize) ||
                    input.peek() != std::char_traits<char>::eof())
                    throw std::runtime_error("invalid RGB fixture");
            }
            examples.push_back(std::move(e));
        }
        auto results = nlohmann::json::array();
        {
            trtmc::LoadOptions opts;
            opts.runtime_root = argv[2];
            auto model = trtmc::Model::load(argv[1], opts);
            auto task = model.task<trtmc::VideoTextToText>();
            for (const auto& e : examples) {
                trtmc::VideoInput video;
                std::array<std::vector<float>, 2> floats;
                for (std::size_t i = 0; i < e.bytes.size(); ++i) {
                    const auto& bytes = e.bytes[i];
                    if (e.format == "u8" || (e.format == "mixed" && i == 0))
                        video.frames.emplace_back(
                            trtmc::Span<const std::uint8_t>{bytes.data(), bytes.size()}, 336, 336);
                    else {
                        auto& f = floats[i];
                        f.resize(kRgbSize);
                        std::transform(bytes.begin(), bytes.end(), f.begin(),
                                       [](std::uint8_t b) { return b / 255.F; });
                        video.frames.emplace_back(trtmc::Span<const float>{f.data(), f.size()}, 336,
                                                  336);
                    }
                }
                results.push_back(encode(
                    task.run(request(std::move(video), e.prompt), {{"max_new_tokens", e.limit}})));
            }
            const auto& first = examples.front();
            for (int mode = 0; mode < 16; ++mode) {
                std::vector<float> pixels(kRgbSize, 0.5F);
                trtmc::VideoInput video;
                video.frames.emplace_back(trtmc::Span<const float>{pixels.data(), pixels.size()},
                                          336, 336);
                video.frames.emplace_back(
                    trtmc::Span<const std::uint8_t>{first.bytes[1].data(), kRgbSize}, 336, 336);
                auto prompt = first.prompt;
                trtmc::Config cfg{{"max_new_tokens", mode == 8 ? 0 : first.limit}};
                if (mode == 0)
                    video.frames[0].wire.data = nullptr;
                if (mode == 1)
                    video.frames[0].wire.byte_size -= sizeof(float);
                if (mode == 2)
                    video.frames[0].wire.height = 335;
                if (mode == 3)
                    video.frames.pop_back();
                if (mode == 4)
                    pixels[0] = std::numeric_limits<float>::quiet_NaN();
                if (mode == 5)
                    pixels[0] = 1.1F;
                if (mode == 6)
                    video.frames[0].wire.format = 99;
                if (mode == 7)
                    prompt.assign(10000, 'a');
                if (mode == 9)
                    cfg.add("top_k", std::int64_t{2});
                if (mode == 10)
                    cfg.add("eos_token_id", std::int64_t{99});
                if (mode == 11)
                    prompt = "<video>";
                if (mode == 12)
                    cfg.add("system_prompt", "unsupported");
                auto req = request(std::move(video), prompt);
                if (mode == 13)
                    std::swap(req.messages[0].parts[0], req.messages[0].parts[1]);
                if (mode == 14)
                    req.messages[0].parts.pop_back();
                if (mode == 15)
                    req.messages[0].role = trtmc::MessageRole::System;
                try {
                    (void)task.run(req, cfg);
                    throw std::runtime_error("accepted invalid video/generation request");
                } catch (const trtmc::Error& e) {
                    if (e.code() != TRTMC_INVALID_ARGUMENT && e.code() != TRTMC_INVALID_CONFIG)
                        throw;
                }
            }
            trtmc::VideoInput video;
            for (const auto& bytes : first.bytes)
                video.frames.emplace_back(
                    trtmc::Span<const std::uint8_t>{bytes.data(), bytes.size()}, 336, 336);
            if (encode(task.run(request(std::move(video), first.prompt),
                                {{"max_new_tokens", first.limit}})) != results.front())
                throw std::runtime_error("state leaked after rejected request");
        }
        std::vector<std::vector<std::int32_t>> ids(examples.size());
        std::vector<VideoCase> c_cases(examples.size());
        for (std::size_t i = 0; i < examples.size(); ++i) {
            const auto& e = examples[i];
            auto& c = c_cases[i];
            for (std::size_t j = 0; j < 2; ++j)
                c.frames[j] = {e.bytes[j].data(), kRgbSize, 336, 336, 3, TRTMC_IMAGE_UINT8};
            ids[i] = results[i].at("token_ids").get<std::vector<std::int32_t>>();
            const auto& text = results[i].at("text").get_ref<const std::string&>();
            c.prompt = {e.prompt.data(), e.prompt.size()};
            c.limit = e.limit;
            c.ids = {ids[i].data(), ids[i].size()};
            c.text = {text.data(), text.size()};
        }
        if (!verify_video_c(argv[1], argv[2], c_cases.data(), c_cases.size()))
            throw std::runtime_error("C11 output differs from public C++ results");
        std::cout << results.dump() << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
