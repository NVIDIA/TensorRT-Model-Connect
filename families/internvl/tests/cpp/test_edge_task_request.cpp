/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/internvl/runtime/edge_llm/request.h"

#include <iostream>
#include <sys/mman.h>
int main() {
    using namespace trtmc;
    using namespace trtmc::internvl;
    try {
        for (bool image : {false, true}) {
            const auto maximum = image ? trt_edgellm::limits::security::kMaxMessageContentSizeBytes
                                       : trt_edgellm::limits::tokenizer::kMaxInputTextSizeBytes;
            void* const guard =
                mmap(nullptr, maximum + 1, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (guard == MAP_FAILED)
                throw std::runtime_error("guarded storage unavailable");
            bool rejected = false;
            try {
                edge_llm::validate_borrowed_text({static_cast<const char*>(guard), maximum + 1},
                                                 image);
            } catch (const internal::ConfigError&) {
                rejected = true;
            }
            munmap(guard, maximum + 1);
            if (!rejected)
                throw std::runtime_error("oversized Edge text was accepted");
            edge_llm::validate_borrowed_text(std::string(maximum, ' '), image);
        }
        const TaskFields fields{32};
        const auto cfg = task_config({}, fields, 100, true);
        if (internal::config_get<int64_t>({}, fields.entries, "max_new_tokens") != 32)
            throw std::runtime_error("Edge token budget missing from the Task fields");
        const auto raw = edge_llm::make_request("original", cfg, false);
        const auto visual = edge_llm::make_request("question", cfg, true);
        if (raw.applyChatTemplate || raw.requests[0].messages.size() != 1 ||
            raw.requests[0].messages[0].contents.size() != 1 || raw.maxGenerateLength != 32 ||
            !visual.applyChatTemplate || visual.requests[0].messages.size() != 2 ||
            visual.requests[0].messages[0].role != "system" ||
            visual.requests[0].messages[1].contents.size() != 2)
            throw std::runtime_error(
                "raw and image Edge requests must preserve their released framing");
        int32_t ids[] = {7, 9};
        const auto prepared = edge_llm::make_token_request(ids, cfg, 64, 96, 100);
        if (prepared.applyChatTemplate ||
            prepared.preTokenizedInputIds != std::vector<std::vector<int32_t>>{{7, 9}})
            throw std::runtime_error("Edge pretokenized input changed");
        try {
            (void)edge_llm::make_token_request(ids, cfg, 64, 32, 100);
        } catch (const internal::ConfigError&) {
            return 0;
        }
        throw std::runtime_error("Edge accepted an over-capacity original request");
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
