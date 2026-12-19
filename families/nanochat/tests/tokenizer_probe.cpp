/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/nanochat/runtime/sampler.h"
#include "families/nanochat/runtime/tokenizer.h"

#include <fstream>
#include <iostream>
#include <iterator>
#include <nlohmann/json.hpp>

namespace {

void self_test() {
    using trtmc::nanochat::kBosToken;
    auto pieces = nlohmann::json::array();
    constexpr std::string_view digits = "0123456789abcdef";
    auto hex_byte = [&](unsigned value) {
        return std::string{digits[(value >> 4) & 15], digits[value & 15]};
    };
    for (unsigned id = 0; id < 256; ++id)
        pieces.push_back(hex_byte(id));
    for (unsigned rank = 0; rank < kBosToken - 256; ++rank)
        pieces.push_back(hex_byte(rank >> 8) + hex_byte(rank & 255));
    pieces.back() = "616263646566";
    nlohmann::json document = {
        {"pattern", trtmc::nanochat::kSplitPattern},
        {"bytes_by_id", std::move(pieces)},
        {"specials_by_id",
         {"<|bos|>", "<|user_start|>", "<|user_end|>", "<|assistant_start|>", "<|assistant_end|>",
          "<|python_start|>", "<|python_end|>", "<|output_start|>", "<|output_end|>"}},
    };
    const trtmc::nanochat::Tokenizer tokenizer(document.dump());
    const std::vector<std::int32_t> expected{kBosToken, 256 + 97 * 256 + 97, 97};
    if (tokenizer.encode("aaa", 3) != expected || tokenizer.decode(expected) != "aaa")
        throw std::runtime_error("NanoChat ranked BPE with equal adjacent pairs failed");
    if (tokenizer.encode("abcdef", 2) != std::vector<std::int32_t>{kBosToken, kBosToken - 1})
        throw std::runtime_error("NanoChat missed a complete vocabulary piece");
    if (tokenizer.decode({kBosToken, 0xe4, 0xb8, 0xad}) != "\xe4\xb8\xad" ||
        tokenizer.decode({0xe4, 0xb8}) != "\xef\xbf\xbd")
        throw std::runtime_error("NanoChat decoder mishandled UTF-8 spanning tokens");
    bool rejected = false;
    try {
        (void)tokenizer.encode("aaa", 2);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    if (!rejected)
        throw std::runtime_error("NanoChat accepted an overlong token sequence");
    document["pattern"] = ".*";
    try {
        const trtmc::nanochat::Tokenizer incompatible(document.dump());
    } catch (const std::runtime_error& error) {
        if (std::string_view(error.what()).find("unsupported split pattern") !=
            std::string_view::npos)
            return;
        throw;
    }
    throw std::runtime_error("NanoChat accepted an incompatible split pattern");
}

void sampling_self_test() {
    using trtmc::nanochat::Sampler;
    using trtmc::nanochat::SamplingParams;
    SamplingParams settings;
    settings.temperature = 1.0;
    settings.top_k = 0;
    settings.top_p = 1.0;
    settings.min_p = 0.0;
    settings.seed = 0;
    Sampler all(settings);
    if (all.sample({0.0F, 0.0F, 0.0F, 0.0F}) != 3)
        throw std::runtime_error("NanoChat full-vocabulary sampling or seed zero changed");
    settings.seed = -1;
    Sampler default_seed(settings);
    settings.seed = 42;
    Sampler explicit_seed(settings);
    for (int i = 0; i < 8; ++i) {
        if (default_seed.sample({0.0F, 0.0F}) != explicit_seed.sample({0.0F, 0.0F}))
            throw std::runtime_error("NanoChat default seed does not match seed 42");
    }
    settings.top_p = 0.5;
    settings.seed = 0;
    Sampler nucleus(settings);
    if (nucleus.sample({0.0F, 1.0F, 1.0F}) != 2)
        throw std::runtime_error("NanoChat nucleus kept an out-of-cutoff token");
    settings.top_p = 1.0;
    settings.min_p = 0.75;
    Sampler relative(settings);
    if (relative.sample({1.0F, 0.0F}) != 0)
        throw std::runtime_error("NanoChat min_p kept an out-of-cutoff token");
}

} // namespace

int main(int argc, char** argv) {
    if (argc > 2)
        return 2;
    try {
        if (argc == 1) {
            self_test();
            sampling_self_test();
            return 0;
        }
        std::ifstream input(argv[1], std::ios::binary);
        if (!input)
            throw std::runtime_error("Could not read tokenizer JSON");
        const std::string metadata{std::istreambuf_iterator<char>(input), {}};
        const trtmc::nanochat::Tokenizer tokenizer(metadata);
        for (std::string line; std::getline(std::cin, line);) {
            const auto payload = nlohmann::json::parse(line);
            const auto ids = payload.is_string()
                                 ? tokenizer.encode(payload.get_ref<const std::string&>(), 1024)
                                 : payload.get<std::vector<std::int32_t>>();
            std::cout << nlohmann::json{{"ids", ids}, {"text", tokenizer.decode(ids)}}.dump()
                      << '\n';
        }
        return std::cout ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
