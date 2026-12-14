/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/longcat_audio_dit/runtime/sampling.h"
#include "families/longcat_audio_dit/runtime/tokenizer.h"

#include <iostream>
int main() {
    using namespace trtmc::longcat_audio_dit;
    int errors = 0;
    const float expected[]{1.364992297F, -.3965239753F, .0044985262F, -.5806130553F};
    auto actual = initial_noise(7, 4);
    for (size_t i = 0; i < 4; ++i)
        if (std::abs(actual[i] - expected[i]) > 2e-7F)
            ++errors;
    if (initial_noise(7, 4) != actual || initial_noise(8, 4) == actual)
        ++errors;
    if (normalize_prompt("  A DOG  \"BARKS\"\t ") != "a dog barks")
        ++errors;
    bool failed = false;
    try {
        normalize_prompt("中文");
    } catch (const std::invalid_argument&) {
        failed = true;
    }
    if (!failed)
        ++errors;
    // Vocabulary presence must never invent a beginning token absent from the
    // UMT5 single-sequence post-processing template.
    const std::string json = R"({"model":{"type":"Unigram","unk_id":0,
      "vocab":[["<unk>",-10],["</s>",0],["<s>",0],["▁a",-1]]},
      "post_processor":{"type":"TemplateProcessing","single":[
        {"Sequence":{"id":"A","type_id":0}},
        {"SpecialToken":{"id":"</s>","type_id":0}}]}})";
    auto tokenizer = CreateUnigramTokenizer(json.data(), json.size(), true);
    if (tokenizer->encode("a") != std::vector<int32_t>{3, 1} ||
        tokenizer->encode("") != std::vector<int32_t>{1})
        ++errors;
    if (errors)
        std::cerr << errors << " audio sampler checks failed\n";
    return errors ? 1 : 0;
}
