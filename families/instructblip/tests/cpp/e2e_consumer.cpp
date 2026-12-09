/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/instructblip/runtime/image_preprocess.h"
#include "families/instructblip/runtime/pipeline.h"
#include "families/instructblip/runtime/tokenizer.h"
#include "trtmc/bundle.h"
#include "trtmc/runtime/family_loader.h"

#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>

std::vector<char> read(const std::string& path) {
    std::ifstream input(path, std::ios::binary);
    return std::vector<char>(std::istreambuf_iterator<char>(input), {});
}

int main(int argc, char** argv) {
    try {
        if (argc == 4) {
            const auto text_data = read(argv[1]), word_data = read(argv[2]);
            auto text = trtmc::instructblip::CreateUnigramTokenizer(text_data.data(),
                                                                    text_data.size(), true);
            auto words = trtmc::instructblip::CreateWordPieceTokenizer(word_data.data(),
                                                                       word_data.size(), true);
            std::ifstream input(argv[3]);
            nlohmann::json result = nlohmann::json::array();
            for (const auto& value : nlohmann::json::parse(input)) {
                const auto prompt = value.get<std::string>();
                const auto ids = text->encode(prompt);
                result.push_back({{"text_ids", ids},
                                  {"qformer_ids", words->encode(prompt)},
                                  {"decoded", text->decode(ids)}});
            }
            std::cout << result.dump() << '\n';
            return 0;
        }
        if (argc != 5)
            throw std::invalid_argument(
                "usage: instructblip_e2e BUNDLE RUNTIME_ROOT REQUESTS_JSON OUTPUT_PREFIX");
        auto owner = trtmc::load_task(argv[1], argv[2]);
        auto* trace = dynamic_cast<trtmc::instructblip::ImageTrace*>(owner.get());
        if (!trace || std::string(owner->task()) != "images_text_to_text")
            throw std::runtime_error(
                "instructblip must expose its vision trace and public image-to-text Task");
        trtmc::BundleReader bundle(argv[1]);
        const auto text_data = bundle.read_section("tokenizer.json"),
                   word_data = bundle.read_section("qformer_tokenizer.json");
        auto text =
            trtmc::instructblip::CreateUnigramTokenizer(text_data.data(), text_data.size(), true);
        auto words =
            trtmc::instructblip::CreateWordPieceTokenizer(word_data.data(), word_data.size(), true);
        std::ifstream input(argv[3]);
        const auto requests = nlohmann::json::parse(input);
        nlohmann::json results = nlohmann::json::array();
        for (std::size_t index = 0; index < requests.size(); ++index) {
            const auto& request = requests.at(index);
            const auto height = request.at("height").get<std::int32_t>(),
                       width = request.at("width").get<std::int32_t>();
            const auto prompt = request.at("prompt").get<std::string>();
            const auto raw = read(request.at("pixels"));
            if (raw.size() != static_cast<std::size_t>(height) * width * 3 * sizeof(float))
                throw std::runtime_error("instructblip test image has invalid dimensions");
            std::vector<float> pixels(raw.size() / sizeof(float));
            std::memcpy(pixels.data(), raw.data(), raw.size());
            trtmc::TextGenerationConfig options;
            options.max_new_tokens = request.at("max_new_tokens");
            std::vector<float> processed;
            const auto result = trace->generate_with_pixels(prompt, pixels.data(), height, width,
                                                            options, processed);
            if (result.prefill_ms <= 0 || (result.token_ids.size() > 1 && result.decode_ms <= 0))
                throw std::runtime_error("instructblip generation phase timings are missing");
            results.push_back({{"token_ids", result.token_ids},
                               {"text", result.text},
                               {"text_ids", text->encode(prompt)},
                               {"qformer_ids", words->encode(prompt)}});
            std::ofstream output(std::string(argv[4]) + std::to_string(index) + ".pixels",
                                 std::ios::binary);
            output.write(reinterpret_cast<const char*>(processed.data()),
                         processed.size() * sizeof(float));
            if (!output)
                throw std::runtime_error("instructblip failed to write preprocessing output");
            options.max_new_tokens = 1000000;
            bool rejected = false;
            try {
                (void)trace->generate_with_pixels(prompt, pixels.data(), height, width, options,
                                                  processed);
            } catch (const std::invalid_argument&) {
                rejected = true;
            }
            if (!rejected)
                throw std::runtime_error("instructblip accepted decoder overflow");
            options.max_new_tokens = request.at("max_new_tokens");
            pixels[0] = std::numeric_limits<float>::quiet_NaN();
            rejected = false;
            try {
                (void)trace->generate_with_pixels(prompt, pixels.data(), height, width, options,
                                                  processed);
            } catch (const std::invalid_argument&) {
                rejected = true;
            }
            if (!rejected)
                throw std::runtime_error("instructblip accepted nonfinite input");
        }
        if (results.at(0) != results.back())
            throw std::runtime_error(
                "instructblip retained request state after rejection or image changes");
        std::cout << results.dump() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
