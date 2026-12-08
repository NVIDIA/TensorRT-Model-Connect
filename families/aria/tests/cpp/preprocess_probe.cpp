/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Host parity probe for Aria tokenizer and image preprocessing against Hugging Face reference.
//
// Usage:
//   aria_preprocess_probe tokenize <tokenizer.json> <input.json> <output.json>
//   aria_preprocess_probe image <rgb.bin> <height> <width> <max_size> <min_size> <patch_size>
//                               <patches_per_side> <bf16:0|1> <out_prefix>

#include "families/aria/runtime/image_preprocess.h"
#include "families/aria/runtime/tokenizer.h"

#include <cstdint>
#include <fstream>
#include <iostream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Json = nlohmann::json;
using namespace trtmc::aria;

std::string read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in)
        throw std::runtime_error("failed to open " + path);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

template <class T>
void write_binary(const std::string& path, const std::vector<T>& data) {
    std::ofstream out(path, std::ios::binary);
    if (!out)
        throw std::runtime_error("failed to write " + path);
    out.write(reinterpret_cast<const char*>(data.data()),
              static_cast<std::streamsize>(data.size() * sizeof(T)));
    if (!out)
        throw std::runtime_error("write failed for " + path);
}

int run_tokenize(int argc, char** argv) {
    if (argc != 5)
        return 2;
    const std::string tok_bytes = read_file(argv[2]);
    auto tok = CreateTokenizer(tok_bytes.data(), tok_bytes.size());
    const auto req = Json::parse(read_file(argv[3]));
    Json resp = Json::array();
    for (const auto& text : req.at("texts")) {
        const std::string s = text.get<std::string>();
        const auto ids = tok->encode(s);
        resp.push_back(Json{
            {"ids", ids},
            {"decoded_skip", tok->decode(ids, true)},
            {"decoded_keep", tok->decode(ids, false)},
        });
    }
    std::ofstream out(argv[4]);
    out << resp.dump();
    return out ? 0 : 1;
}

int run_image(int argc, char** argv) {
    if (argc != 11)
        return 2;
    const std::string raw = read_file(argv[2]);
    const int32_t height = std::stoi(argv[3]);
    const int32_t width = std::stoi(argv[4]);
    if (raw.size() != static_cast<std::size_t>(height) * static_cast<std::size_t>(width) * 3U)
        throw std::runtime_error("raw RGB byte size mismatch");

    ImageProcessorConfig cfg;
    cfg.max_image_size = std::stoi(argv[5]);
    cfg.min_image_size = std::stoi(argv[6]);
    cfg.patch_size = std::stoi(argv[7]);
    cfg.patches_per_side = std::stoi(argv[8]);
    cfg.patch_grid_side = cfg.max_image_size / cfg.patch_size;
    cfg.bf16_coords = (std::stoi(argv[9]) != 0);

    const auto out =
        preprocess_image(reinterpret_cast<const uint8_t*>(raw.data()), height, width, cfg);
    const std::string prefix = argv[10];
    write_binary(prefix + ".pixels.f32", out.pixel_values);
    write_binary(prefix + ".pos.i32", out.position_ids);
    write_binary(prefix + ".mask.f32", out.patch_attention_mask);
    std::ofstream meta(prefix + ".meta.json");
    meta << Json{{"resized_height", out.resized_height}, {"resized_width", out.resized_width}}
                .dump();
    return meta ? 0 : 1;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2)
            return 2;
        const std::string mode = argv[1];
        if (mode == "tokenize")
            return run_tokenize(argc, argv);
        if (mode == "image")
            return run_image(argc, argv);
        return 2;
    } catch (const std::exception& err) {
        std::cerr << err.what() << '\n';
        return 1;
    }
}
