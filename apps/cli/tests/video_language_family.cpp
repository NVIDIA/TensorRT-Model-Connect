/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "trtmc/runtime/family_factory.h"

#include <nlohmann/json.hpp>
#include <stdexcept>
namespace {
class Fixture final : public trtmc::IVideoLanguageGeneration {
  public:
    trtmc::TextResult generate_video(const std::string& prompt,
                                     trtmc::Span<const trtmc::VideoFrameView> frames,
                                     const trtmc::TextGenerationConfig& config) override {
        auto data = nlohmann::json::array();
        for (const auto& frame : frames) {
            if (!frame.pixels || frame.element_count != 3 || frame.height != 1 ||
                frame.width != 1 || frame.format != trtmc::VideoFrameFormat::kRgbFloat32)
                throw std::invalid_argument("invalid protocol frame");
            const auto* p = static_cast<const float*>(frame.pixels);
            data.push_back({p[0], p[1], p[2]});
        }
        return {nlohmann::json{{"prompt", prompt},
                               {"frames", data},
                               {"max_new_tokens", config.max_new_tokens},
                               {"temperature", config.temperature},
                               {"top_k", config.top_k},
                               {"top_p", config.top_p},
                               {"min_p", config.min_p},
                               {"seed", config.seed},
                               {"repetition_penalty", config.repetition_penalty},
                               {"use_chat_template", config.use_chat_template},
                               {"generation_mode", config.text_generation_mode},
                               {"system_prompt", config.system_prompt}}
                    .dump(),
                {17, 23}};
    }
};
} // namespace
extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext&) {
    return new Fixture;
}
