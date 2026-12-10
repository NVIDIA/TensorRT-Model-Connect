/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/clef/runtime/sdk_cli.h"

#include <cmath>

namespace trtmc::clef {
SdkDecisionInput::SdkDecisionInput(const StructuredDecisionRequest& request)
    : state_limit_(request.max_state_tokens) {
    visual_.document = request.document;
    auto frames = [&](const ImageResult& source) {
        if (source.num_frames <= 0 || source.height <= 0 || source.width <= 0 ||
            source.channels != 3)
            throw std::invalid_argument("Clef CLI requires nonempty RGB media");
        const auto stride = static_cast<uint64_t>(source.width) * source.height * 3;
        if (source.pixels.size() / static_cast<size_t>(source.num_frames) != stride ||
            source.pixels.size() % static_cast<size_t>(source.num_frames))
            throw std::invalid_argument("Clef decoded image storage disagrees with its shape");
        auto& bytes = pixels_.emplace_back();
        bytes.reserve(source.pixels.size());
        for (const float pixel : source.pixels) {
            if (!std::isfinite(pixel) || pixel < 0 || pixel > 255 || pixel != std::floor(pixel))
                throw std::invalid_argument("Clef CLI expects decoded 8-bit RGB values");
            bytes.push_back(static_cast<std::uint8_t>(pixel));
        }
        VideoInput video;
        for (int i = 0; i < source.num_frames; ++i)
            video.frames.emplace_back(
                Span<const uint8_t>{bytes.data() + i * stride, static_cast<size_t>(stride)},
                source.height, source.width, 3);
        return video;
    };
    for (const auto& image : request.images) {
        if (image.num_frames != 1)
            throw std::invalid_argument("Clef still images require one frame");
        visual_.images.push_back(frames(image).frames.front());
    }
    for (const auto& video : request.videos)
        visual_.videos.push_back(frames(video));
}
ScoredAnswersResult SdkDecisionInput::run(const Model& model) const {
    Config config;
    if (state_limit_ != -1)
        config.add("max_state_tokens", static_cast<int64_t>(state_limit_));
    if (has_media())
        return model.task<VisualDecisionRecordToScoredAnswers>().run(visual_, config);
    return model.task<DecisionRecordToScoredAnswers>().run({visual_.document}, config);
}
} // namespace trtmc::clef
