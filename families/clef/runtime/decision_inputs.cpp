/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/clef/runtime/decision_inputs.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace trtmc::clef {
namespace {
void append_frame(ImageResult& image, const internal::ImageView& frame) {
    if (!frame.data || frame.channels != 3 || !frame.width || !frame.height ||
        frame.width > INT32_MAX || frame.height > INT32_MAX ||
        std::max(frame.width, frame.height) > 200ULL * std::min(frame.width, frame.height))
        throw std::invalid_argument(
            "Clef requires a nonempty RGB image with aspect ratio at most 200");
    const auto count = static_cast<std::uint64_t>(frame.width) * frame.height * 3;
    if (count > INT32_MAX || image.pixels.max_size() - image.pixels.size() < count)
        throw std::invalid_argument("Clef frame geometry exceeds native indexing capacity");
    if (image.num_frames && (image.width != static_cast<int>(frame.width) ||
                             image.height != static_cast<int>(frame.height)))
        throw std::invalid_argument("Clef video frames must have matching shapes");
    const auto previous = image.pixels.size();
    if (frame.format == internal::ImageFormat::UInt8 && frame.byte_size == count) {
        const auto* data = static_cast<const std::uint8_t*>(frame.data);
        image.pixels.insert(image.pixels.end(), data, data + count);
    } else if (frame.format == internal::ImageFormat::Float32 &&
               frame.byte_size == count * sizeof(float) &&
               reinterpret_cast<std::uintptr_t>(frame.data) % alignof(float) == 0) {
        const auto* data = static_cast<const float*>(frame.data);
        image.pixels.resize(previous + count);
        std::transform(data, data + count, image.pixels.begin() + previous, [](float value) {
            if (!std::isfinite(value) || value < 0.F || value > 1.F)
                throw std::invalid_argument("Clef floating RGB values must be finite and in [0,1]");
            return std::round(value * 255.F);
        });
    } else {
        throw std::invalid_argument("Clef requires contiguous UInt8 or Float32 RGB storage");
    }
    image.height = static_cast<int>(frame.height);
    image.width = static_cast<int>(frame.width);
    ++image.num_frames;
}
} // namespace

StructuredDecisionRequest make_visual_record(const internal::VisualDecisionRecordRequest& request,
                                             std::int32_t max_state_tokens) {
    if (!request.document.data() || request.document.empty() ||
        (request.images.empty() && request.videos.empty()))
        throw std::invalid_argument("Clef visual decisions require a record and decoded media");
    if ((!request.images.empty() && !request.images.data()) ||
        (!request.videos.empty() && !request.videos.data()))
        throw std::invalid_argument("Clef media collections require valid storage");
    StructuredDecisionRequest result;
    result.document = std::string(request.document);
    result.max_state_tokens = max_state_tokens;
    for (const auto& frame : request.images) {
        auto& image = result.images.emplace_back();
        image.num_frames = 0;
        append_frame(image, frame);
    }
    for (const auto& input : request.videos) {
        if (input.frames.empty() || !input.frames.data() || input.frames.size() > INT32_MAX)
            throw std::invalid_argument(
                "Clef video requires a nonempty clip within its frame index range");
        if (!input.timestamps_seconds.empty())
            throw std::invalid_argument(
                "Clef samples ordered frames using the record's video_metadata fps");
        auto& video = result.videos.emplace_back();
        video.num_frames = 0;
        for (const auto& frame : input.frames)
            append_frame(video, frame);
    }
    return result;
}
} // namespace trtmc::clef
