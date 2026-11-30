/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/olmo3/runtime/chat_template.h"
#include "families/olmo3/runtime/sampler.h"
#include "families/olmo3/runtime/tokenizer.h"

#include <stdexcept>
#include <string>
#include <vector>

int main() {
    using namespace trtmc::olmo3;
    const auto words = pre_tokenize("Ég'LL 12345\n東京💡");
    const std::vector<std::string> expected{"Ég", "'LL", " ", "123", "45", "\n", "東京", "💡"};
    if (words != expected)
        throw std::runtime_error("Olmo 3 Split must keep groups of up to three numbers");
    const auto chat = render_chat("  Hello\n", "Use short answers.");
    if (chat != "<|im_start|>system\nUse short answers.<|im_end|>\n"
                "<|im_start|>user\n  Hello\n<|im_end|>\n<|im_start|>assistant\n" ||
        chat.size() != chat_text_bytes("  Hello\n", "Use short answers."))
        throw std::runtime_error("Olmo 3 chat formatting changed the user text");

    SamplingParams params;
    params.top_k = 0;
    params.temperature = 1;
    const std::vector<float> tied{0, 0, 0, 0};
    auto sampler = create_sampler(params);
    bool varied = false;
    for (int i = 0; i < 32; ++i)
        varied |= sampler->sample(tied.data(), 4, params).token_id != 0;
    if (!varied)
        throw std::runtime_error("top_k=0 must sample the full vocabulary");

    params.seed = 0;
    auto seed_zero = create_sampler(params);
    params.seed = 1;
    auto seed_one = create_sampler(params);
    bool differs = false;
    for (int i = 0; i < 32; ++i)
        differs |= seed_zero->sample(tied.data(), 4, params).token_id !=
                   seed_one->sample(tied.data(), 4, params).token_id;
    if (!differs)
        throw std::runtime_error("seeds zero and one must not share a stream");
}
