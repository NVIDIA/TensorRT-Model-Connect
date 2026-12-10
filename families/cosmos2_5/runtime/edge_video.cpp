/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "edge_video.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <opencv2/imgproc.hpp>
#include <span>
#include <stdexcept>
#include <vector>

namespace trtmc::cosmos2_5 {

std::vector<float> canny_video(internal::VideoView source, const Geometry& geometry) {
    const auto frame_count = static_cast<std::size_t>(geometry.frames);
    if (geometry.frames < 5 || geometry.frames > 93 || geometry.height < 16 ||
        geometry.height > 1920 || geometry.width < 16 || geometry.width > 1920 ||
        source.frames.size() != frame_count) {
        throw std::invalid_argument("Cosmos Transfer2.5 source geometry does not match the bundle");
    }
    const auto pixels = static_cast<std::size_t>(geometry.height) * geometry.width;
    const auto elements = pixels * 3;
    for (const auto& frame : source.frames) {
        if (frame.data == nullptr || frame.height != static_cast<std::uint32_t>(geometry.height) ||
            frame.width != static_cast<std::uint32_t>(geometry.width) || frame.channels != 3) {
            throw std::invalid_argument(
                "Cosmos Transfer2.5 requires packed RGB at bundle dimensions");
        }
        if (frame.format == internal::ImageFormat::UInt8 && frame.byte_size == elements) {
            continue;
        }
        if (frame.format == internal::ImageFormat::Float32 &&
            frame.byte_size == elements * sizeof(float)) {
            continue;
        }
        throw std::invalid_argument("Cosmos Transfer2.5 received invalid RGB format or byte size");
    }

    const auto model_height = geometry.inference_height();
    const auto model_width = geometry.inference_width();
    if (model_height < 16 || model_height > 1920 || model_width < 16 || model_width > 1920) {
        throw std::invalid_argument("Invalid Cosmos model input resize dimensions");
    }
    const auto model_pixels = static_cast<std::size_t>(model_height) * model_width;
    std::vector<std::uint8_t> as_u8(elements);
    std::vector<float> normalized(frame_count * model_pixels * 3);
    for (std::size_t i = 0; i < frame_count; ++i) {
        const auto& frame = source.frames[i];
        const void* bytes = frame.data;
        if (frame.format == internal::ImageFormat::Float32) {
            const auto* input = static_cast<const std::byte*>(bytes);
            for (std::size_t n = 0; n < elements; ++n) {
                float value;
                std::memcpy(&value, input + n * sizeof(float), sizeof(value));
                if (!std::isfinite(value) || value < 0.0F || value > 1.0F) {
                    throw std::invalid_argument(
                        "Cosmos Transfer2.5 float RGB must be finite in [0,1]");
                }
                as_u8[n] = static_cast<std::uint8_t>(std::round(value * 255.0F));
            }
            bytes = as_u8.data();
        }
        const cv::Mat rgb(geometry.height, geometry.width, CV_8UC3, const_cast<void*>(bytes));
        cv::Mat bgr;
        cv::Mat edge;
        cv::cvtColor(rgb, bgr, cv::COLOR_RGB2BGR);
        if (model_height != geometry.height || model_width != geometry.width) {
            cv::resize(bgr, bgr, cv::Size(model_width, model_height), 0, 0, cv::INTER_LINEAR_EXACT);
        }
        cv::Canny(bgr, edge, 100, 200);
        for (std::int32_t y = 0; y < model_height; ++y) {
            const auto* row = edge.ptr<std::uint8_t>(y);
            for (std::int32_t x = 0; x < model_width; ++x) {
                const auto value = row[x] == 0 ? -1.0F : 1.0F;
                const auto offset =
                    i * model_pixels + static_cast<std::size_t>(y) * model_width + x;
                for (std::size_t channel = 0; channel < 3; ++channel) {
                    normalized[channel * frame_count * model_pixels + offset] = value;
                }
            }
        }
    }
    return normalized;
}

ImageResult resize_output_video(const ImageResult& video, std::int32_t height, std::int32_t width) {
    if (video.height < 1 || video.width < 1 || video.channels != 3 || video.num_frames < 1 ||
        video.height > 1920 || video.width > 1920 || video.num_frames > 93 || height < 1 ||
        height > 1920 || width < 1 || width > 1920) {
        throw std::invalid_argument("Invalid Cosmos video resize dimensions");
    }
    const auto source_size = static_cast<std::size_t>(video.height) * video.width * 3;
    const auto output_size = static_cast<std::size_t>(height) * width * 3;
    if (video.pixels.size() != source_size * video.num_frames) {
        throw std::invalid_argument("Invalid Cosmos video resize storage");
    }
    ImageResult restored{std::vector<float>(output_size * video.num_frames), height, width, 3,
                         video.num_frames};
    for (std::int32_t frame = 0; frame < video.num_frames; ++frame) {
        cv::Mat src(video.height, video.width, CV_32FC3,
                    const_cast<float*>(video.pixels.data() + frame * source_size));
        cv::Mat dst(height, width, CV_32FC3, restored.pixels.data() + frame * output_size);
        cv::resize(src, dst, dst.size(), 0, 0, cv::INTER_AREA);
    }
    std::ranges::transform(restored.pixels, restored.pixels.begin(),
                           [](float value) { return std::clamp(value, 0.0F, 1.0F); });
    return restored;
}

} // namespace trtmc::cosmos2_5
