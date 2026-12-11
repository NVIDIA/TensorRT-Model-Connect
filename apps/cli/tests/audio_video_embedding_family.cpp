/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "trtmc/runtime/family_factory.h"

#include <stdexcept>
namespace {
class Fixture final : public trtmc::IAudioVideoTextEmbedding {
  public:
    trtmc::EmbeddingResult embed_text(const std::string& text) override {
        return {{static_cast<float>(text.size()), 0.5F}, 2};
    }
    trtmc::EmbeddingResult
    embed_audio_video(trtmc::Span<const float> samples, std::int32_t rate,
                      trtmc::Span<const trtmc::VideoFrameView> frames) override {
        std::vector<float> values{static_cast<float>(samples.size()), static_cast<float>(rate),
                                  samples[0]};
        for (const auto& frame : frames) {
            if (!frame.pixels || frame.element_count != 3 || frame.height != 1 ||
                frame.width != 1 || frame.format != trtmc::VideoFrameFormat::kRgbFloat32)
                throw std::invalid_argument("invalid protocol frame");
            values.push_back(static_cast<const float*>(frame.pixels)[0]);
        }
        return {values, static_cast<std::int32_t>(values.size())};
    }
};
} // namespace
extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext&) {
    return new Fixture;
}
