/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/latte/runtime/scheduler.h"
#include "families/latte/runtime/t5_tokenizer.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void check(bool condition, const char* reason) {
    if (!condition)
        throw std::runtime_error(reason);
}

void check_scheduler() {
    using trtmc::latte::DdimScheduler;
    const auto schedule = DdimScheduler::timesteps(3);
    check(schedule == std::vector<int>{666, 333, 0}, "DDIM must use leading integer stride");
    std::array<float, 2> signal{0.75F, -0.25F};
    const std::array<float, 2> noise{0.5F, -0.25F};
    DdimScheduler().step(0, 3, {signal.data(), signal.size()}, {noise.data(), noise.size()});
    const float alpha = 1.0F - 0.0001F;
    const float first = (0.75F - std::sqrt(1.0F - alpha) * 0.5F) / std::sqrt(alpha);
    check(std::abs(signal[0] - first) < 1e-7F, "DDIM final epsilon step");
    const auto features = trtmc::latte::timestep_embedding(0);
    check(std::all_of(features.begin(), features.begin() + 128, [](float v) { return v == 1.0F; }),
          "cosine timestep features go first");
    check(std::all_of(features.begin() + 128, features.end(), [](float v) { return v == 0.0F; }),
          "sine timestep features go second");
}

void check_tokenizer() {
    constexpr std::string_view json = R"({
        "version":"1.0","normalizer":null,
        "pre_tokenizer":{"type":"Sequence","pretokenizers":[
            {"type":"WhitespaceSplit"},
            {"type":"Metaspace","replacement":"▁","prepend_scheme":"always","split":true}
        ]},
        "post_processor":{"type":"TemplateProcessing",
            "single":[{"Sequence":{"id":"A","type_id":0}},
                      {"SpecialToken":{"id":"</s>","type_id":0}}],
            "special_tokens":{"</s>":{"id":"</s>","ids":[1],"tokens":["</s>"]}}
        },
        "model":{"type":"Unigram","unk_id":2,"byte_fallback":false,
                 "vocab":[["<pad>",0.0],["</s>",0.0],["<unk>",0.0],["▁a",0.0]]},
        "added_tokens":[{"id":4,"content":"<extra_id_0>","single_word":true},
                        {"id":1,"content":"</s>"},
                        {"id":5,"content":"ab"},
                        {"id":6,"content":"abc","single_word":true}]
    })";
    trtmc::latte::T5Tokenizer tokenizer(json.data(), json.size(), 7);
    check(tokenizer.encode("<extra_id_0>") == std::vector<std::int32_t>{4, 1},
          "standalone sentinel must be recognized");
    for (auto caption : {"a<extra_id_0>", "<extra_id_0>é", "汉<extra_id_0>_"}) {
        const auto tokens = tokenizer.encode(caption);
        check(std::find(tokens.begin(), tokens.end(), 4) == tokens.end(),
              "sentinel within a Unicode word must tokenize as text");
    }
    check(tokenizer.encode("abc") == std::vector<std::int32_t>{6, 1},
          "the longest standalone raw match must win");
    const auto rejected = tokenizer.encode("abcd");
    check(std::find(rejected.begin(), rejected.end(), 5) == rejected.end(),
          "a rejected longest match must not fall back to a shorter added token");
    for (const std::string needle : {"▁a", "abc"}) {
        std::string oversized(json);
        oversized.replace(oversized.find("\"" + needle + "\"") + 1, needle.size(),
                          std::string(257, 'x'));
        bool rejected_piece = false;
        try {
            (void)trtmc::latte::T5Tokenizer(oversized.data(), oversized.size(), 7);
        } catch (const std::invalid_argument& error) {
            rejected_piece =
                std::string_view(error.what()).find("256 UTF-8 bytes") != std::string_view::npos;
        }
        check(rejected_piece, "oversized vocabulary pieces and added tokens must be rejected");
    }
    std::size_t length{};
    const auto tokens = tokenizer.encode_padded("</s> a", 5, length);
    check(tokens == std::vector<std::int32_t>{1, 3, 1, 0, 0} && length == 3,
          "literal EOS must not shorten the attention mask");
}

} // namespace

int main() {
    try {
        check_scheduler();
        check_tokenizer();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
