/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Compares the native Mllama inputs, loaded from a built bundle, with what the
// reference processor produced: chat prompt rendering and tokenization, the
// decoding of token ids, and the tiled image preprocessing.
//
//   mllama_input_check BUNDLE CASES.json
//
// CASES.json: {"prompts": [{"messages": [{"role", "parts": [{"type": "image"} |
//                             {"type": "text", "text"}]}], "input_ids"}],
//              "decodes": [{"token_ids", "text"}],
//              "images": [{"rgb", "height", "width", "pixel_values", "aspect_ratio_id",
//                          "aspect_ratio_mask"}]}
// "rgb" holds interleaved 8-bit rows; "pixel_values" the reference float32
// [tiles, 3, size, size] array. Prints one JSON line with the case counts and
// any mismatches; exits non-zero on a mismatch.

#include "families/mllama/runtime/image_preprocess.h"
#include "families/mllama/runtime/prompt.h"
#include "families/mllama/runtime/tokenizer.h"
#include "trtmc/bundle.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <fstream>
#include <iostream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

std::vector<char> read_file(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file)
        throw std::runtime_error("cannot read " + path);
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "usage: mllama_input_check BUNDLE CASES.json\n";
        return 2;
    }
    try {
        using namespace trtmc::mllama;
        namespace internal = trtmc::internal;
        const trtmc::BundleReader bundle(argv[1]);
        const auto tokenizer_json = bundle.read_section("tokenizer.json");
        const auto tokenizer =
            CreateBpeTokenizer(tokenizer_json.data(), tokenizer_json.size(), false);
        const auto runtime_bytes = bundle.read_section("runtime.json");
        const auto runtime = nlohmann::json::parse(runtime_bytes.begin(), runtime_bytes.end());
        const auto reserved = runtime.at("reserved_text").get<std::vector<std::string>>();
        const bool clean_up = runtime.at("clean_up_tokenization_spaces").get<bool>();
        ImageProcessing processing;
        processing.tile_size = runtime.at("tile_size");
        processing.max_image_tiles = runtime.at("max_image_tiles");
        processing.rescale_factor = runtime.at("rescale_factor");
        processing.mean = runtime.at("image_mean").get<std::array<float, 3>>();
        processing.std = runtime.at("image_std").get<std::array<float, 3>>();

        std::ifstream in(argv[2]);
        const auto cases = nlohmann::json::parse(in);
        nlohmann::json mismatches = nlohmann::json::array();
        std::size_t prompts = 0, decodes = 0, images = 0;
        for (const auto& item : cases.at("prompts")) {
            // Deques keep the text and part storage the views point into in place.
            std::deque<std::string> texts;
            std::deque<std::vector<internal::ImagesTextPart>> parts;
            std::vector<internal::ImagesTextMessage> messages;
            for (const auto& message : item.at("messages")) {
                auto& owned = parts.emplace_back();
                for (const auto& part : message.at("parts"))
                    if (part.at("type") == "image")
                        owned.emplace_back(internal::ImageView{});
                    else
                        owned.emplace_back(internal::TextPartView{
                            texts.emplace_back(part.at("text").get<std::string>())});
                messages.push_back({message.at("role") == "user" ? internal::MessageRole::User
                                                                 : internal::MessageRole::Assistant,
                                    {owned.data(), owned.size()}});
            }
            const auto prompt = render_chat({messages.data(), messages.size()}, {}, reserved);
            const auto actual = tokenizer->encode(prompt.text);
            const auto expected = item.at("input_ids").get<std::vector<int32_t>>();
            if (actual != expected)
                mismatches.push_back(
                    {{"prompt", prompt.text}, {"expected", expected}, {"actual", actual}});
            ++prompts;
        }
        for (const auto& item : cases.at("decodes")) {
            const auto ids = item.at("token_ids").get<std::vector<int32_t>>();
            const auto expected = item.at("text").get<std::string>();
            auto actual = tokenizer->decode(ids);
            if (clean_up)
                actual = clean_up_tokenization(std::move(actual));
            if (actual != expected)
                mismatches.push_back(
                    {{"token_ids", ids}, {"expected", expected}, {"actual", actual}});
            ++decodes;
        }
        for (const auto& item : cases.at("images")) {
            const auto rgb = read_file(item.at("rgb").get<std::string>());
            const auto reference = read_file(item.at("pixel_values").get<std::string>());
            const auto tiled = preprocess_image(reinterpret_cast<const std::uint8_t*>(rgb.data()),
                                                item.at("height"), item.at("width"), processing);
            const auto* expected = reinterpret_cast<const float*>(reference.data());
            double largest =
                reference.size() == tiled.pixel_values.size() * sizeof(float) ? 0.0 : INFINITY;
            for (std::size_t i = 0; std::isfinite(largest) && i < tiled.pixel_values.size(); ++i)
                largest = std::max(largest, std::fabs(double(tiled.pixel_values[i]) - expected[i]));
            const auto mask = item.at("aspect_ratio_mask").get<std::vector<int32_t>>();
            if (largest != 0.0 || tiled.aspect_ratio_id != item.at("aspect_ratio_id") ||
                tiled.aspect_ratio_mask != mask)
                mismatches.push_back({{"rgb", item.at("rgb")},
                                      {"max_abs_pixel_difference", largest},
                                      {"aspect_ratio_id", tiled.aspect_ratio_id},
                                      {"aspect_ratio_mask", tiled.aspect_ratio_mask}});
            ++images;
        }
        std::cout << nlohmann::json{{"prompts", prompts},
                                    {"decodes", decodes},
                                    {"images", images},
                                    {"mismatches", mismatches}}
                         .dump()
                  << '\n';
        return mismatches.empty() ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 2;
    }
}
