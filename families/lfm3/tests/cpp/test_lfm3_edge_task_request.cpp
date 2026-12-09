/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/lfm3/runtime/edge_llm/request.h"

int main() {
    using namespace trtmc;
    using lfm3::edge_llm::make_request;
    TextGenerationConfig cfg;
    cfg.max_new_tokens = 4;
    cfg.seed = 7;
    const std::int32_t ids[]{1, 127999};
    auto raw = make_request(Span<const std::int32_t>{ids}, cfg, 8);
    if (!raw.requests[0].messages.empty() ||
        raw.preTokenizedInputIds != std::vector<std::vector<int32_t>>{{1, 127999}} ||
        raw.samplingSeed != 7 || raw.maxGenerateLength != 4)
        return 1;
    cfg.use_chat_template = true;
    cfg.enable_thinking = false;
    auto chat = make_request(std::string_view{"hello"}, cfg, 8);
    if (!chat.preTokenizedInputIds.empty() || chat.requests.front().messages.size() != 1 ||
        !chat.applyChatTemplate || chat.enableThinking)
        return 1;
    try {
        (void)make_request(Span<const std::int32_t>{ids}, cfg, 8);
        return 1;
    } catch (const internal::ConfigError&) {
    }
    return 0;
}
