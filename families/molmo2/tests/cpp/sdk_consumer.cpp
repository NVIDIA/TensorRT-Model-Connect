/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "sdk_c.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <optional>
#include <trtmc/language.hpp>

namespace {
using Json = nlohmann::json;
struct ImageSample {
    std::uint32_t height, width;
    std::string prompt;
    std::int64_t budget;
    std::vector<float> pixels;
    std::vector<std::uint8_t> bytes;
    std::vector<std::int32_t> ids;
    std::string text;
};
struct TextSample {
    std::string prompt;
    bool chat;
    std::vector<std::int32_t> prefix, ids;
    std::string text;
};
ImageSample read_image(const std::filesystem::path& root, const Json& record,
                       const Json& testcase) {
    const int h = record.at("height"), w = record.at("width");
    if (h < 1 || w < 1 || h > 32768 || w > 32768)
        throw std::runtime_error("invalid source image dimensions");
    const auto count = static_cast<std::size_t>(h) * w * 3;
    ImageSample item{static_cast<std::uint32_t>(h), static_cast<std::uint32_t>(w),
                     testcase.at("prompt"),         testcase.at("max_new_tokens"),
                     std::vector<float>(count),     std::vector<std::uint8_t>(count),
                     record.at("tokens"),           record.at("text")};
    const std::string name = record.at("name");
    if (name != testcase.at("name"))
        throw std::runtime_error("reference testcase order mismatch");
    std::ifstream file(root / (name + ".f32"), std::ios::binary);
    if (!file.read(reinterpret_cast<char*>(item.pixels.data()), count * sizeof(float)) ||
        file.peek() != std::char_traits<char>::eof())
        throw std::runtime_error("invalid reference image file");
    for (std::size_t i = 0; i < count; ++i) {
        const auto v = item.pixels[i];
        if (!std::isfinite(v) || v < 0 || v > 255 || std::floor(v) != v)
            throw std::runtime_error("invalid reference RGB byte value");
        item.bytes[i] = static_cast<std::uint8_t>(v);
        item.pixels[i] = v / 255.F;
    }
    return item;
}
Json encoded(const trtmc::TextContinuationResult& result) {
    const auto ids = result.token_ids();
    return {{"text", std::string(result.text())},
            {"token_ids", std::vector<std::int32_t>(ids.begin(), ids.end())}};
}
trtmc::ImagesTextToTextRequest visual(const ImageSample& s) {
    trtmc::ImageInput img{trtmc::Span<const float>{s.pixels.data(), s.pixels.size()}, s.height,
                          s.width};
    return trtmc::ImagesTextToTextRequest::from_parts({img, trtmc::TextPart{s.prompt}});
}
} // namespace
int main(int argc, char** argv) {
    try {
        if (argc != 6)
            throw std::invalid_argument(
                "expected BUNDLE RUNTIME_ROOT REFERENCE MANIFEST TEXT_CASES");
        const std::filesystem::path root(argv[3]);
        const auto reference = Json::parse(std::ifstream(root / "reference.json"));
        const auto manifest = Json::parse(std::ifstream(argv[4]));
        const auto text_cases = Json::parse(std::ifstream(argv[5]));
        std::vector<ImageSample> images;
        std::vector<TextSample> texts;
        for (std::size_t i = 0; i < reference.size(); ++i)
            images.push_back(read_image(root, reference.at(i), manifest.at("testcases").at(i)));
        for (const auto& row : text_cases)
            texts.push_back({row.at("prompt"), row.at("chat"), row.at("prefix"), {}, {}});
        if (images.empty() || texts.empty())
            throw std::runtime_error("empty qualification cases");
        std::optional<trtmc::TextContinuationResult> retained;
        Json vision_results = Json::array(), text_results = Json::array();
        {
            trtmc::LoadOptions options;
            options.runtime_root = argv[2];
            auto model = trtmc::Model::load(argv[1], options);
            if (model.tasks().size() != 2)
                throw std::runtime_error("Molmo2 must expose image and text generation");
            auto it = model.task<trtmc::ImagesTextToText>();
            auto tt = model.task<trtmc::TextContinuation>();
            for (const auto& s : images) {
                auto observed = encoded(it.run(visual(s), {{"max_new_tokens", s.budget}}));
                if (observed.at("text") != s.text || observed.at("token_ids") != s.ids)
                    throw std::runtime_error("public C++ image result differs from upstream");
                vision_results.push_back(std::move(observed));
            }
            for (auto& s : texts) {
                auto result = tt.run({s.prompt}, {{"max_new_tokens", int64_t{4}},
                                                  {"seed", int64_t{0}},
                                                  {"generation_mode", "auto"},
                                                  {"use_chat_template", s.chat}});
                const auto output = encoded(result);
                if (encoded(tt.run({s.prefix}, {{"max_new_tokens", int64_t{4}},
                                                {"seed", int64_t{42}},
                                                {"generation_mode", "raw"},
                                                {"use_chat_template", s.chat}})) != output)
                    throw std::runtime_error(
                        "preformatted input token IDs differ from the text path");
                s.text = output.at("text");
                s.ids = output.at("token_ids").get<std::vector<std::int32_t>>();
                text_results.push_back(output);
            }
            try {
                (void)tt.run({std::vector<std::int32_t>{-1}});
                throw std::runtime_error("invalid prefix accepted");
            } catch (const trtmc::Error& e) {
                if (e.code() != TRTMC_INVALID_ARGUMENT)
                    throw;
            }
            try {
                (void)it.run(visual(images.front()), {{"max_new_tokens", int64_t{0}}});
                throw std::runtime_error("invalid budget accepted");
            } catch (const trtmc::Error& e) {
                if (e.code() != TRTMC_INVALID_CONFIG)
                    throw;
            }
            retained.emplace(
                it.run(visual(images.front()), {{"max_new_tokens", images.front().budget}}));
        }
        if (encoded(*retained) != vision_results.front())
            throw std::runtime_error("post-release text or same-model recovery differs");
        retained.reset();
        std::vector<ImageCase> ic;
        std::vector<TextCase> tc;
        for (const auto& s : images)
            ic.push_back({{s.bytes.data(), s.bytes.size(), s.height, s.width, 3, TRTMC_IMAGE_UINT8},
                          {s.prompt.data(), s.prompt.size()},
                          s.budget,
                          {s.ids.data(), s.ids.size()},
                          {s.text.data(), s.text.size()}});
        for (const auto& s : texts) {
            TextCase c{};
            c.chat = s.chat;
            c.ids = {s.ids.data(), s.ids.size()};
            c.text = {s.text.data(), s.text.size()};
            c.prefix.kind = TRTMC_TEXT_UTF8;
            c.prefix.as.text = {s.prompt.data(), s.prompt.size()};
            tc.push_back(c);
            c.prefix.kind = TRTMC_TEXT_TOKEN_IDS;
            c.prefix.as.token_ids = {s.prefix.data(), s.prefix.size()};
            tc.push_back(c);
        }
        if (!verify_molmo_c(argv[1], argv[2], ic.data(), ic.size(), tc.data(), tc.size()))
            throw std::runtime_error("C11 image or text results differ");
        std::cout << Json{{"images", vision_results},
                          {"text", text_results},
                          {"tested_tasks", {TRTMC_TASK_TEXT_CONTINUATION}}}
                         .dump()
                  << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
