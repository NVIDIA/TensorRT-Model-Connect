/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/mistral/runtime/edge_llm/request.h"

#include <iostream>

int main() {
    using namespace trtmc;
    using namespace trtmc::mistral;
    try {
        const internal::ConfigEntry opts[] = {{"max_new_tokens", std::int64_t{4}},
                                              {"top_k", std::int64_t{3}},
                                              {"top_p", 0.8},
                                              {"temperature", 0.75}};
        const auto cfg = task_config(opts, false);
        auto text = edge_llm::make_task_request(std::string_view{"hello"}, cfg, 128, "<s>", 8, 10);
        if (text.requests.size() != 1 ||
            text.requests.front().messages.front().contents.front().content != "<s>hello" ||
            !text.preTokenizedInputIds.empty() || text.topK != 3 || text.maxGenerateLength != 4)
            return 1;
        const int32_t ids[] = {1, 3};
        auto raw = edge_llm::make_task_request(Span<const int32_t>{ids}, cfg, 128, "<s>", 8, 10);
        if (!raw.requests.front().messages.empty() ||
            raw.preTokenizedInputIds != std::vector<std::vector<int32_t>>{{1, 3}} ||
            raw.applyChatTemplate)
            return 1;
        auto chat = cfg;
        chat.use_chat_template = true;
        chat.enable_thinking = false;
        auto rendered =
            edge_llm::make_task_request(std::string_view{"hello"}, chat, 128, "<s>", 8, 10);
        if (!rendered.applyChatTemplate || rendered.enableThinking ||
            rendered.requests.front().messages.front().contents.front().content != "hello")
            return 1;
        bool rejected = false;
        try {
            (void)edge_llm::make_task_request(Span<const int32_t>{ids}, chat, 128, "<s>", 8, 10);
        } catch (const internal::ConfigError&) {
            rejected = true;
        }
        if (!rejected)
            return 1;
        rejected = false;
        try {
            (void)edge_llm::make_task_request(Span<const int32_t>{}, cfg, 128, "<s>", 8, 10);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        if (!rejected)
            return 1;
        const int32_t bad = 10;
        rejected = false;
        try {
            (void)edge_llm::make_task_request(Span<const int32_t>{&bad, 1}, cfg, 128, "<s>", 8, 10);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        if (!rejected)
            return 1;
        const internal::ConfigEntry unavailable{"min_p", 0.2};
        rejected = false;
        try {
            (void)task_config({&unavailable, 1}, false);
        } catch (const internal::ConfigError&) {
            rejected = true;
        }
        if (!rejected)
            return 1;
        edge_llm::validate_capacity(2, 8, 6, 4);
        rejected = false;
        try {
            edge_llm::validate_capacity(2, 8, 5, 4);
        } catch (const internal::ConfigError&) {
            rejected = true;
        }
        return rejected ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
