/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "trtmc/internal/model.h"
#include "trtmc/internal/perception.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"
#include "trtmc/runtime/trt_module.h"

#include <array>
#include <cmath>
#include <cstring>
#include <mutex>
#include <stdexcept>

namespace trtmc::efficientloftr {
namespace {
constexpr int kHeight = 480;
constexpr int kWidth = 640;
constexpr std::size_t kPixels = kHeight * kWidth;
constexpr std::size_t kPoints = (kHeight / 8) * (kWidth / 8);
using Shape = std::vector<std::int64_t>;

void grayscale(const internal::ImageView& image, float* output) {
    const bool bytes = image.format == internal::ImageFormat::UInt8;
    const auto element_size = bytes ? sizeof(std::uint8_t) : sizeof(float);
    if (!image.data || image.height != kHeight || image.width != kWidth || image.channels != 3 ||
        (!bytes && image.format != internal::ImageFormat::Float32) ||
        image.byte_size != kPixels * 3 * element_size)
        throw std::invalid_argument("EfficientLoFTR requires 480 by 640 grayscale RGB input");
    const auto* source = static_cast<const unsigned char*>(image.data);
    const auto channel = [=](std::size_t index) {
        if (bytes)
            return source[index] / 255.0F;
        float sample;
        std::memcpy(&sample, source + index * sizeof(float), sizeof(sample));
        return sample;
    };
    for (std::size_t i = 0; i < kPixels; ++i) {
        const auto value = channel(i * 3);
        if (!std::isfinite(value) || value < 0.0F || value > 1.0F || value != channel(i * 3 + 1) ||
            value != channel(i * 3 + 2))
            throw std::invalid_argument("EfficientLoFTR requires normalized grayscale RGB pixels");
        output[i] = value;
    }
}

const void* tensor(const TensorMap& outputs, const char* name, Shape shape, DType dtype) {
    const auto& value = outputs.at(name);
    if (!value.data || value.shape != shape || value.dtype != dtype)
        throw std::runtime_error("Unexpected EfficientLoFTR engine output shape or dtype");
    return value.data;
}

class Pipeline final : public internal::IModel, public internal::IImagesToKeypointMatches {
  public:
    explicit Pipeline(std::unique_ptr<ITrtModule> module) : module_(std::move(module)) {
        if (!module_ || !module_->ok())
            throw std::runtime_error("Invalid EfficientLoFTR engine");
    }

    const char* task() const noexcept override {
        return internal::IImagesToKeypointMatches::kTask.data();
    }

    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<internal::IImagesToKeypointMatches>(*this)};
    }

    internal::KeypointMatchesResult run(const internal::ImagesToKeypointMatchesRequest& request,
                                        internal::ConfigView config) override {
        if (!config.empty())
            throw internal::ConfigError("EfficientLoFTR has no runtime options");
        std::vector<float> images(2 * kPixels);
        grayscale(request.first, images.data());
        grayscale(request.second, images.data() + kPixels);

        std::lock_guard guard{mutex_};
        const auto outputs = module_->forward({
            {"pixel_values", {images.data(), {1, 2, 1, kHeight, kWidth}, DType::kFloat32}},
        });
        const auto* coordinates = static_cast<const float*>(
            tensor(outputs, "keypoints", {1, 2, kPoints, 2}, DType::kFloat32));
        const auto* matches = static_cast<const std::int32_t*>(
            tensor(outputs, "matches", {1, 2, kPoints}, DType::kInt32));
        const auto* scores =
            static_cast<const float*>(tensor(outputs, "scores", {1, 2, kPoints}, DType::kFloat32));

        std::array<std::vector<std::size_t>, 2> indices;
        for (std::size_t side = 0; side < indices.size(); ++side) {
            for (std::size_t i = 0; i < kPoints; ++i) {
                const auto offset = side * kPoints + i;
                if (!std::isfinite(scores[offset]) || matches[offset] < -1 ||
                    matches[offset] >= static_cast<std::int32_t>(kPoints))
                    throw std::runtime_error("Invalid EfficientLoFTR match score or index");
                if (matches[offset] >= 0 && scores[offset] > 0.0F)
                    indices[side].push_back(i);
            }
        }
        if (indices[0].size() != indices[1].size())
            throw std::runtime_error("EfficientLoFTR match lists have different lengths");
        const auto point = [coordinates](std::size_t index) {
            const float x = coordinates[index * 2] * kWidth;
            const float y = coordinates[index * 2 + 1] * kHeight;
            if (!std::isfinite(x) || !std::isfinite(y) || x < 0 || x >= kWidth || y < 0 ||
                y >= kHeight)
                throw std::runtime_error("Invalid EfficientLoFTR matched coordinate");
            return internal::PixelPoint{std::trunc(x), std::trunc(y)};
        };
        internal::KeypointMatchesResult result;
        result.first_keypoint_count = result.second_keypoint_count = kPoints;
        // Match the checkpoint postprocessor's ordered filtering for each
        // side of the pair, including pixel-coordinate truncation.
        result.matches.reserve(indices[0].size());
        for (std::size_t i = 0; i < indices[0].size(); ++i) {
            const auto first = indices[0][i];
            const auto second = indices[1][i];
            result.matches.push_back(
                {point(first), point(kPoints + second), first, second, scores[first]});
        }
        return result;
    }

  private:
    std::unique_ptr<ITrtModule> module_;
    std::mutex mutex_;
};
} // namespace
} // namespace trtmc::efficientloftr

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("efficientloftr does not support --kv-cache-size");
    if (context.reader.info().task != trtmc::internal::IImagesToKeypointMatches::kTask)
        throw std::invalid_argument("Invalid EfficientLoFTR runtime request");
    const auto plan = context.reader.read_section("model.plan");
    if (plan.empty())
        throw std::runtime_error("EfficientLoFTR bundle has no engine plan");
    return new trtmc::efficientloftr::Pipeline(
        context.backend.create_module(plan.data(), plan.size(), trtmc::ModuleCreateOptions{}));
}
