/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/metaclip_2/runtime/image_preprocess_seam.h"
#include "families/metaclip_2/runtime/relevance.h"
#include "families/metaclip_2/runtime/tokenizer.h"

#include <array>
#include <iostream>
#ifdef __linux__
#include <fstream>
#include <sys/resource.h>
#include <unistd.h>
#endif
#include <limits>
#include <stdexcept>
#include <string_view>

using namespace trtmc::metaclip_2;

namespace {

void expect(bool condition, std::string_view message) {
    if (!condition)
        throw std::runtime_error(std::string(message));
}

void test_score() {
    // The prior float products overflow before being accumulated into double.
    for (const float amplitude : {1e30F, 1e-30F}) {
        const std::vector<float> a{amplitude, amplitude};
        const std::vector<float> b{amplitude, 0};
        expect(std::abs(relevance_logit(a, b, 2) - std::sqrt(2.0F)) < 1e-6F,
               "finite embedding lost its direction");
    }
}

void test_preprocessing() {
    // The checkpoint stretches this one-row image to a square. A shortest-edge
    // resize followed by a center crop would retain only the two middle samples.
    const ImagePreprocessConfig config{2, 2, {0, 0, 0}, {1, 1, 1}};
    const std::array<float, 12> rgb{1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0};
    const auto pixels = preprocess_image(rgb.data(), 1, 4, config);
    expect(pixels.size() == 12, "preprocessing returned the wrong shape");
    for (int i = 0; i < 4; ++i)
        expect(pixels[i] == 107.0F / 255.0F, "square bicubic resize changed");

    auto nonfinite = rgb;
    nonfinite.front() = std::numeric_limits<float>::quiet_NaN();
    try {
        preprocess_image(nonfinite.data(), 1, 4, config);
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("preprocessing accepted a nonfinite pixel");
}

void test_tall_image_workspace() {
#ifdef __linux__
    std::size_t pages = 0;
    std::ifstream("/proc/self/statm") >> pages;
    const auto page_size = sysconf(_SC_PAGESIZE);
    struct rlimit limit{};
    expect(pages > 0 && page_size > 0 && getrlimit(RLIMIT_AS, &limit) == 0,
           "could not read the address space limit");
    const auto budget = pages * page_size + 32 * 1024 * 1024;
    if (limit.rlim_cur > budget) {
        limit.rlim_cur = budget;
        expect(setrlimit(RLIMIT_AS, &limit) == 0, "could not limit the resize workspace");
    }
#endif
    const std::vector<float> rgb(300'000, 0.5F);
    const ImagePreprocessConfig config{2, 224, {0, 0, 0}, {1, 1, 1}};
    const auto pixels = preprocess_image(rgb.data(), 100'000, 1, config);
    expect(pixels.size() == 2 * 224 * 3, "tall image returned the wrong shape");
    for (const float pixel : pixels)
        expect(pixel == 128.0F / 255.0F, "tall image changed a constant pixel");
}

template <typename Function>
void expect_rejected(Function function, std::string_view message) {
    try {
        function();
    } catch (const std::exception&) {
        return;
    }
    throw std::runtime_error(std::string(message));
}

void test_normalization() {
    const std::array<float, 3> rgb{0, 0, 0};
    ImagePreprocessConfig config{1, 1, {0, 0, 0}, {1, 1, 1}};
    config.image_mean[0] = std::numeric_limits<float>::infinity();
    expect_rejected([&] { preprocess_image(rgb.data(), 1, 1, config); },
                    "nonfinite normalization mean was accepted");
    config.image_mean[0] = 0;
    for (const float stddev :
         {-1.0F, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN(),
          std::numeric_limits<float>::denorm_min()}) {
        config.image_std[0] = stddev;
        expect_rejected([&] { preprocess_image(rgb.data(), 1, 1, config); },
                        "invalid normalization standard deviation was accepted");
    }
}

void test_tokenizer() {
    const std::string config = R"({
      "normalizer": {"type":"Replace", "pattern":{"Regex":" {2,}"}, "content":" "},
      "pre_tokenizer":{"type":"Metaspace","prepend_scheme":"always","split":true},
      "post_processor":{
        "type":"TemplateProcessing",
        "single":[{"SpecialToken":{"id":"<s>","type_id":0}},{"Sequence":{"id":"A","type_id":0}},{"SpecialToken":{"id":"</s>","type_id":0}}],
        "special_tokens":{"<s>":{"id":"<s>","ids":[0],"tokens":["<s>"]},"</s>":{"id":"</s>","ids":[2],"tokens":["</s>"]}}
      },
      "model":{"type":"Unigram","unk_id":3,"vocab":[
        ["<s>",0],["<pad>",0],["</s>",0],["<unk>",0],["▁",-5],["▁a",-1],["▁b",-1]
      ]}
    })";
    const auto load = [](const std::string& json) {
        return CreateUnigramTokenizer(json.data(), json.size());
    };
    const auto tokenizer = load(config);
    auto positive_vocab = config;
    const auto first = positive_vocab.find(R"(["<s>",0])");
    const auto last = positive_vocab.find(R"(["▁b",-1])", first);
    positive_vocab.replace(
        first, last + std::string_view(R"(["▁b",-1])").size() - first,
        R"(["<s>",20],["<pad>",20],["</s>",20],["<unk>",20],["▁",20],["▁x",25])");
    expect(load(positive_vocab)->encode("x", 77) == std::vector<std::int32_t>{0, 4, 3, 2},
           "positive Unigram minimum disagrees with the reference");
    positive_vocab.insert(positive_vocab.find(R"(["▁x",25])") +
                              std::string_view(R"(["▁x",25])").size(),
                          R"(,["x",20])");
    expect(load(positive_vocab)->encode("x", 77) == std::vector<std::int32_t>{0, 4, 6, 2},
           "known one-character pieces disagree with the reference");

    auto terminated = config;
    terminated += '\0';
    terminated += "{}";
    expect_rejected([&] { load(terminated); }, "bundle JSON accepted a raw NUL terminator");
    auto escaped = config;
    escaped.insert(1, R"("extra":"\u0000",)");
    expect(load(escaped) != nullptr, "bundle JSON rejected a NUL escape");

    auto duplicate = config;
    const auto model_key = duplicate.find(R"("unk_id":3)");
    duplicate.insert(model_key, R"("unk_id":3,)");
    expect_rejected([&] { load(duplicate); }, "a duplicate nested key was accepted");
    expect(tokenizer->encode("a   b", 77) == std::vector<std::int32_t>{0, 5, 6, 2},
           "repeated spaces were not collapsed before tokenization");
    expect(tokenizer->encode("a b a", 1) == std::vector<std::int32_t>{0, 5, 2},
           "token budget did not preserve the EOS frame");

    std::string invalid_metaspace = config;
    invalid_metaspace.replace(invalid_metaspace.find("always"), 6, "never");
    expect_rejected([&] { load(invalid_metaspace); }, "unsupported Metaspace scheme was accepted");

    auto null_pretokenizer = config;
    const auto pretokenizer = null_pretokenizer.find(R"({"type":"Metaspace")");
    null_pretokenizer.replace(pretokenizer,
                              null_pretokenizer.find('}', pretokenizer) - pretokenizer + 1, "null");
    expect_rejected([&] { load(null_pretokenizer); }, "null Metaspace pre-tokenizer was accepted");

    auto invalid_normalizer = config;
    const auto replace = invalid_normalizer.find(R"({"type":"Replace")");
    const auto end = invalid_normalizer.find(",\n", replace);
    invalid_normalizer.replace(replace, end - replace, R"({"type":"Lowercase"})");
    expect_rejected([&] { load(invalid_normalizer); },
                    "unqualified Lowercase normalizer was accepted");

    auto invalid_frame = config;
    const auto sequence = invalid_frame.find(R"({"Sequence":{"id":"A","type_id":0}})");
    invalid_frame.insert(sequence, R"({"SpecialToken":{"id":"<s>","type_id":0}},)");
    expect_rejected([&] { load(invalid_frame); }, "an extra special token was accepted");

    std::string invalid_token = config;
    invalid_token.insert(1, R"("added_tokens":[{"id":7,"content":"unexpected"}],)");
    expect_rejected([&] { load(invalid_token); }, "added token exceeded vocabulary");
    auto fractional_token = config;
    fractional_token.insert(1, R"("added_tokens":[{"id":2.25,"content":"</s>"}],)");
    expect_rejected([&] { load(fractional_token); }, "fractional token ID was accepted");

    for (const auto* entry : {"[]", R"(["<unk>"])", R"(["<unk>","0"])"}) {
        auto malformed_vocab = config;
        const auto item = malformed_vocab.find(R"(["<unk>",0])");
        malformed_vocab.replace(item, std::string_view(R"(["<unk>",0])").size(), entry);
        expect_rejected([&] { load(malformed_vocab); }, "malformed vocabulary row was accepted");
    }

    auto eos_as_unknown = config;
    const auto unknown = eos_as_unknown.find(R"("unk_id":3)");
    eos_as_unknown.replace(unknown, std::string_view(R"("unk_id":3)").size(), R"("unk_id":2)");
    expect_rejected([&] { load(eos_as_unknown); }, "EOS was accepted as the unknown token ID");
    auto wrong_unknown_token = config;
    wrong_unknown_token.replace(wrong_unknown_token.find("<unk>"), 5, "<other>");
    expect_rejected([&] { load(wrong_unknown_token); }, "unknown token spelling was accepted");

    auto left_padding = config;
    left_padding.insert(1, R"("padding":{"direction":"Left"},)");
    expect_rejected([&] { load(left_padding); }, "left padding was accepted");

    expect_rejected(
        [&] {
            tokenizer->encode(std::string("\xe2"
                                          "a",
                                          2),
                              77);
        },
        "incomplete UTF-8 was accepted");
    expect_rejected([&] { tokenizer->encode("\xc0\xaf", 77); }, "overlong UTF-8 was accepted");
    expect_rejected([&] { tokenizer->encode(std::string(65'537, 'a'), 77); },
                    "an oversized query was accepted");
}

} // namespace

int main() {
    try {
        test_score();
        test_preprocessing();
        test_tokenizer();
        test_normalization();
        test_tall_image_workspace();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
