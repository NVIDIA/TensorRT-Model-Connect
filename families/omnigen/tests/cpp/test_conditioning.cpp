/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/omnigen/runtime/conditioning.h"

#include <cmath>
#include <fstream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <stdexcept>

using namespace trtmc::omnigen;

void require(bool condition) {
    if (!condition)
        throw std::runtime_error("OmniGen conditioning regression");
}

nlohmann::json fixture() {
    nlohmann::json vocab = nlohmann::json::object();
    constexpr std::string_view hex = "0123456789ABCDEF";
    for (int byte = 0; byte < 256; ++byte)
        vocab[std::string{'<', '0', 'x', hex[byte / 16], hex[byte % 16], '>'}] = byte;
    vocab["▁"] = 256;
    vocab["a"] = 257;
    vocab["▁a"] = 258;
    for (int id = 259; id < 32000; ++id)
        vocab["fixture" + std::to_string(id)] = id;
    auto merges = nlohmann::json::array({nlohmann::json::array({"▁", "a"})});
    auto doc = nlohmann::json::parse(R"({
        "normalizer": {"type": "Sequence", "normalizers": [
            {"type":"Prepend","prepend":"▁"}, {"type":"Replace","pattern":{"String":" "},"content":"▁"}]},
        "pre_tokenizer": null,
        "post_processor": {"type": "TemplateProcessing", "single": [
            {"SpecialToken": {"id":"<s>","type_id":0}}, {"Sequence":{"id":"A","type_id":0}}],
            "special_tokens":{"<s>":{"ids":[1]}}},
        "model":{"type":"BPE","unk_token":"<unk>","byte_fallback":true},
        "added_tokens":[]
    })");
    doc["model"]["vocab"] = std::move(vocab);
    doc["model"]["merges"] = std::move(merges);
    return doc;
}

int main(int argc, char** argv) {
    auto model = fixture();
    const Tokenizer synthetic(model.dump());
    require(synthetic.encode("a🦔") == std::vector<std::int32_t>({1, 258, 240, 159, 166, 148}));
    model["model"]["vocab"]["fixture259"] = 258;
    bool rejected = false;
    try {
        Tokenizer malformed(model.dump());
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected);
    model = fixture();
    model["normalizer"] = nullptr;
    rejected = false;
    try {
        Tokenizer malformed(model.dump());
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected);
    require(image_instruction("Paint it blue.") == "<img><|image_1|></img> Paint it blue.");
    require(image_instruction("Paint <img><|image_1|></img> blue.") ==
            "Paint <img><|image_1|></img> blue.");
    const auto cond = condition({{1, 0, 0, 3}, 1}, 2);
    constexpr int prefix = kTextTokens + 2;
    constexpr int sequence = prefix + 3;
    const int start = prefix - 3;
    const auto mask = [&](int row, int col) { return cond.mask[row * sequence + col]; };
    require(cond.slots[start - 1] == -1 && cond.slots[start] == 0 && cond.slots[start + 1] == 1);
    require(mask(start, start + 1) == 0.0F && mask(start, start + 2) == kMasked);
    require(mask(start, start - 2) == kMasked && mask(start - 1, start) == kMasked);
    require(mask(prefix, prefix + 1) == kMasked && mask(prefix + 1, prefix + 2) == 0.0F);

    RopeFactors factors;
    factors[0].fill(1.0F);
    factors[1].fill(2.0F);
    const auto [cosine, sine] = rotary(2, 4100, 4098, factors);
    const auto last = static_cast<std::size_t>(4099) * kHeadDim;
    const auto before = static_cast<std::size_t>(4098) * kHeadDim;
    // BF16 position rounding aliases positions 4096 and 4097.
    require(std::abs(cosine[last] - cosine[before]) + std::abs(sine[last] - sine[before]) > 0.25F);
    require(cosine[last] == cosine[last + kHeadDim / 2]);
    require(time_embedding(0.0F).front() == 1.0F && time_embedding(0.0F).back() == 0.0F);

    if (argc == 2) {
        std::ifstream file(argv[1]);
        const std::string json{std::istreambuf_iterator<char>(file),
                               std::istreambuf_iterator<char>()};
        const Tokenizer tokenizer(json);
        // Pinned LlamaTokenizerFast results for spaces, multilingual bytes and role boundaries.
        require(tokenizer.encode("  café  猫🦔\t") ==
                std::vector<std::int32_t>(
                    {1, 259, 274, 28059, 259, 234, 143, 174, 243, 162, 169, 151, 12}));
        require(tokenizer.encode("<|assistant|>  test") ==
                std::vector<std::int32_t>({1, 32001, 1243}));
        const auto prompt = tokenize(tokenizer, "Paint <img><|image_1|></img> blue.", 2);
        require(prompt.image_start == 17);
        require(prompt.ids ==
                std::vector<std::int32_t>({1,     32010, 29871, 13,    5631, 403,   385,
                                           1967,  5034,  304,   278,   1494, 11994, 13,
                                           28939, 29871, 32045, 0,     0,    32046, 29871,
                                           7254,  29889, 32007, 29871, 13,   32001, 32048}));
    }
}
