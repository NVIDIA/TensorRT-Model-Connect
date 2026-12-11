/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "image_c.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <optional>
#include <trtmc/language.hpp>

namespace {
constexpr std::size_t count = 224 * 224 * 3;
using Json = nlohmann::json;
struct Sample {
    std::string prompt, system;
    std::int64_t limit;
    bool chat;
    std::vector<float> pixels;
    std::vector<std::uint8_t> bytes;
};
Sample read_sample(const Json& row) {
    if (row.at("height") != 224 || row.at("width") != 224)
        throw std::invalid_argument("expected 224x224 RGB");
    Sample sample{row.at("prompt"),          row.value("system", std::string{}),
                  row.at("max_new_tokens"),  row.at("use_chat_template"),
                  std::vector<float>(count), std::vector<std::uint8_t>(count)};
    std::ifstream file(row.at("file").get<std::string>(), std::ios::binary);
    if (!file.read(reinterpret_cast<char*>(sample.pixels.data()), count * sizeof(float)) ||
        file.peek() != std::char_traits<char>::eof())
        throw std::runtime_error("invalid RGB fixture");
    std::transform(sample.pixels.begin(), sample.pixels.end(), sample.bytes.begin(), [](float f) {
        if (!(f >= 0 && f <= 1))
            throw std::invalid_argument("invalid fixture pixel");
        return static_cast<std::uint8_t>(std::lround(f * 255.F));
    });
    return sample;
}
trtmc::ImagesTextToTextRequest request(trtmc::ImageInput image, const std::string& prompt,
                                       const std::string& system = {}) {
    auto result = trtmc::ImagesTextToTextRequest::from_parts({image, trtmc::TextPart{prompt}});
    if (!system.empty())
        result.messages.insert(result.messages.begin(),
                               {trtmc::MessageRole::System, {trtmc::TextPart{system}}});
    return result;
}
Json encode(const trtmc::TextContinuationResult& result) {
    const auto ids = result.token_ids();
    return {{"text", std::string(result.text())},
            {"token_ids", std::vector<int32_t>(ids.begin(), ids.end())}};
}
} // namespace
int main(int argc, char** argv) {
    try {
        if (argc != 4)
            throw std::invalid_argument("usage: glm4v_e2e BUNDLE RUNTIME_ROOT REQUESTS");
        std::ifstream file(argv[3]);
        const auto rows = Json::parse(file);
        if (!rows.is_array() || rows.empty())
            throw std::invalid_argument("expected nonempty requests");
        std::vector<Sample> samples;
        for (const auto& row : rows)
            samples.push_back(read_sample(row));
        Json results = Json::array();
        std::optional<trtmc::TextContinuationResult> recovered;
        {
            trtmc::LoadOptions opts;
            opts.runtime_root = argv[2];
            auto model = trtmc::Model::load(argv[1], opts);
            auto task = model.task<trtmc::ImagesTextToText>();
            for (const auto& s : samples) {
                trtmc::ImageInput image{trtmc::Span<const float>{s.pixels.data(), s.pixels.size()},
                                        224, 224};
                results.push_back(
                    encode(task.run(request(image, s.prompt, s.system),
                                    {{"max_new_tokens", s.limit}, {"use_chat_template", s.chat}})));
            }
            const auto& s = samples.front();
            for (int mode = 0; mode < 12; ++mode) {
                auto pixels = s.pixels;
                trtmc::ImageInput image{trtmc::Span<const float>{pixels.data(), pixels.size()}, 224,
                                        224};
                auto prompt = s.prompt;
                trtmc::Config config{{"max_new_tokens", mode == 5 ? 0 : s.limit},
                                     {"use_chat_template", mode == 8 ? false : s.chat}};
                if (mode == 0)
                    image.wire.data = nullptr;
                if (mode == 1)
                    image.wire.height = 0;
                if (mode == 2)
                    pixels[0] = std::numeric_limits<float>::quiet_NaN();
                if (mode == 3)
                    pixels[0] = 1.1F;
                if (mode == 4) {
                    prompt.clear();
                    for (int i = 0; i < 400; ++i)
                        prompt += "Hello ";
                }
                if (mode == 6)
                    config.add("top_k", int64_t{2});
                if (mode == 7)
                    config.add("eos_token_id", int64_t{99});
                if (mode == 8)
                    config.add("system_prompt", "requires chat");
                if (mode == 9)
                    --image.wire.byte_size;
                auto req = request(image, prompt);
                if (mode == 10)
                    std::swap(req.messages[0].parts[0], req.messages[0].parts[1]);
                if (mode == 11)
                    req.messages[0].parts.erase(req.messages[0].parts.begin());
                try {
                    (void)task.run(req, config);
                    throw std::runtime_error("accepted invalid image or generation request");
                } catch (const trtmc::Error& e) {
                    if (e.code() != TRTMC_INVALID_ARGUMENT && e.code() != TRTMC_INVALID_CONFIG)
                        throw;
                }
            }
            trtmc::ImageInput image{trtmc::Span<const uint8_t>{s.bytes.data(), s.bytes.size()}, 224,
                                    224};
            recovered.emplace(
                task.run(request(image, s.prompt, s.system),
                         {{"max_new_tokens", s.limit}, {"use_chat_template", s.chat}}));
        }
        if (encode(*recovered) != results.front())
            throw std::runtime_error("glm4v failed to recover on the same model");
        std::vector<std::vector<int32_t>> ids(samples.size());
        std::vector<ImageCase> cases(samples.size());
        for (std::size_t i = 0; i < samples.size(); ++i) {
            const auto& s = samples[i];
            auto& c = cases[i];
            const auto& text = results[i].at("text").get_ref<const std::string&>();
            ids[i] = results[i].at("token_ids").get<std::vector<int32_t>>();
            c.image = {s.bytes.data(), s.bytes.size(), 224, 224, 3, TRTMC_IMAGE_UINT8};
            c.prompt = {s.prompt.data(), s.prompt.size()};
            c.system = {s.system.data(), s.system.size()};
            c.limit = s.limit;
            c.chat = s.chat;
            c.ids = {ids[i].data(), ids[i].size()};
            c.text = {text.data(), text.size()};
        }
        if (!verify_image_c(argv[1], argv[2], cases.data(), cases.size()))
            throw std::runtime_error("C11 output differs from the C++17 reference-tested results");
        std::cout << results.dump() << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
