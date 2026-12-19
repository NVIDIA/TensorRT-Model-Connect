/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "trtmc/internal/model.h"
#include "trtmc/internal/perception.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"
#include "trtmc/runtime/trt_module.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <mutex>
#include <stdexcept>

namespace trtmc::superglue {
namespace {
constexpr int kHeight = 480;
constexpr int kWidth = 640;
constexpr std::size_t kPixels = kHeight * kWidth;
constexpr std::size_t kMaxPoints = 2048;
constexpr int kRows = kHeight / 8;
constexpr int kCols = kWidth / 8;
constexpr int kDescriptor = 256;
constexpr float kScoreCutoff = 0.005F;
using Shape = std::vector<std::int64_t>;

void grayscale(const internal::ImageView& image, float* output) {
    const bool bytes = image.format == internal::ImageFormat::UInt8;
    const auto element_size = bytes ? sizeof(std::uint8_t) : sizeof(float);
    if (!image.data || image.height != kHeight || image.width != kWidth || image.channels != 3 ||
        (!bytes && image.format != internal::ImageFormat::Float32) ||
        image.byte_size != kPixels * 3 * element_size)
        throw std::invalid_argument("SuperGlue requires 480 by 640 grayscale RGB input");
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
            throw std::invalid_argument("SuperGlue requires normalized grayscale RGB pixels");
        output[i] = value;
    }
}

const void* tensor(const TensorMap& outputs, const char* name, Shape shape, DType dtype) {
    const auto& value = outputs.at(name);
    if (!value.data || value.shape != shape || value.dtype != dtype)
        throw std::runtime_error("Unexpected SuperGlue engine output shape or dtype");
    return value.data;
}

struct Candidate {
    int x;
    int y;
    float score;
};

std::vector<Candidate> collect(const float* heatmap) {
    std::vector<Candidate> points;
    for (int y = 0; y < kHeight; ++y) {
        for (int x = 0; x < kWidth; ++x) {
            const auto score = heatmap[y * kWidth + x];
            if (!std::isfinite(score) || score < 0.0F || score > 1.0F)
                throw std::runtime_error("SuperGlue detector returned an invalid score");
            // The pinned Transformers SuperPoint decoder applies its upper
            // border bounds to eight times the dense score-map dimensions.
            if (x >= 4 && y >= 4 && score > kScoreCutoff) {
                if (points.size() == kMaxPoints)
                    throw std::invalid_argument("SuperGlue candidate budget exceeded");
                points.push_back({x, y, score});
            }
        }
    }
    return points;
}

void sample(const float* grid, Candidate point, float* output) {
    const float x = (point.x - 3.5F) * (kCols - 1) / (kWidth - 4.5F);
    const float y = (point.y - 3.5F) * (kRows - 1) / (kHeight - 4.5F);
    const int left = static_cast<int>(std::floor(x));
    const int top = static_cast<int>(std::floor(y));
    float norm_squared = 0;
    for (int channel = 0; channel < kDescriptor; ++channel) {
        float value = 0;
        for (int dy = 0; dy != 2 && top + dy < kRows; ++dy) {
            for (int dx = 0; dx != 2 && left + dx < kCols; ++dx) {
                const float weight =
                    (1.0F - std::abs(left + dx - x)) * (1.0F - std::abs(top + dy - y));
                value += weight * grid[(channel * kRows + top + dy) * kCols + left + dx];
            }
        }
        output[channel] = value;
        norm_squared += value * value;
    }
    const float norm = std::max(std::sqrt(norm_squared), 1e-12F);
    if (!std::isfinite(norm))
        throw std::runtime_error("SuperGlue detector returned an invalid descriptor");
    for (int channel = 0; channel < kDescriptor; ++channel)
        output[channel] /= norm;
}

class Pipeline final : public internal::IModel, public internal::IImagesToKeypointMatches {
  public:
    Pipeline(std::unique_ptr<ITrtModule> detector, std::unique_ptr<ITrtModule> matcher)
        : detector_(std::move(detector)), matcher_(std::move(matcher)) {
        if (!detector_ || !detector_->ok() || !matcher_ || !matcher_->ok())
            throw std::runtime_error("Invalid SuperGlue engines");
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
            throw internal::ConfigError("SuperGlue has no runtime options");
        std::vector<float> pixels(2 * kPixels);
        grayscale(request.first, pixels.data());
        grayscale(request.second, pixels.data() + kPixels);

        std::lock_guard guard{mutex_};
        const auto detection = detector_->forward({
            {"images", {pixels.data(), {2, 1, kHeight, kWidth}, DType::kFloat32}},
        });
        const auto* heatmap = static_cast<const float*>(
            tensor(detection, "heatmap", {2, kHeight, kWidth}, DType::kFloat32));
        const auto* grids = static_cast<const float*>(
            tensor(detection, "grid", {2, kDescriptor, kRows, kCols}, DType::kFloat32));
        const std::array candidates{collect(heatmap), collect(heatmap + kPixels)};
        internal::KeypointMatchesResult result;
        result.first_keypoint_count = candidates[0].size();
        result.second_keypoint_count = candidates[1].size();
        if (candidates[0].empty() || candidates[1].empty())
            return result;

        const auto n =
            static_cast<std::int64_t>(std::max(candidates[0].size(), candidates[1].size()));
        std::vector<float> xy(2 * n * 2), descriptors(2 * n * kDescriptor), point_scores(2 * n);
        std::vector<std::int32_t> mask(2 * n);
        for (std::size_t side = 0; side < candidates.size(); ++side) {
            for (std::size_t i = 0; i < candidates[side].size(); ++i) {
                const auto index = side * n + i;
                const auto p = candidates[side][i];
                // The official model normalizes coordinates at detector
                // output then rescales them before the keypoint MLP.
                xy[index * 2] = (p.x / static_cast<float>(kWidth)) * kWidth;
                xy[index * 2 + 1] = (p.y / static_cast<float>(kHeight)) * kHeight;
                point_scores[index] = p.score;
                mask[index] = 1;
                sample(grids + side * kDescriptor * kRows * kCols, p,
                       descriptors.data() + index * kDescriptor);
            }
        }
        const Shape point_shape{1, 2, n};
        const auto matched = matcher_->forward({
            {"points", {xy.data(), {1, 2, n, 2}, DType::kFloat32}},
            {"descriptors", {descriptors.data(), {1, 2, n, kDescriptor}, DType::kFloat32}},
            {"scores", {point_scores.data(), point_shape, DType::kFloat32}},
            {"mask", {mask.data(), point_shape, DType::kInt32}},
        });
        const auto* matches = static_cast<const std::int32_t*>(
            tensor(matched, "matches", point_shape, DType::kInt32));
        const auto* scores =
            static_cast<const float*>(tensor(matched, "confidence", point_shape, DType::kFloat32));
        for (std::size_t i = 0; i < candidates[0].size(); ++i) {
            if (!std::isfinite(scores[i]) || matches[i] < -1 || matches[i] >= n)
                throw std::runtime_error("SuperGlue matcher returned an invalid score or index");
            if (matches[i] < 0 || scores[i] <= 0)
                continue;
            const auto j = static_cast<std::size_t>(matches[i]);
            if (j >= candidates[1].size() || matches[n + j] != static_cast<std::int32_t>(i))
                throw std::runtime_error("SuperGlue matcher returned an invalid correspondence");
            const auto a = candidates[0][i], b = candidates[1][j];
            result.matches.push_back({
                {static_cast<float>(a.x), static_cast<float>(a.y)},
                {static_cast<float>(b.x), static_cast<float>(b.y)},
                i,
                j,
                scores[i],
            });
        }
        return result;
    }

  private:
    std::unique_ptr<ITrtModule> detector_, matcher_;
    std::mutex mutex_;
};
} // namespace
} // namespace trtmc::superglue

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("superglue does not support --kv-cache-size");
    if (context.reader.info().task != trtmc::internal::IImagesToKeypointMatches::kTask)
        throw std::invalid_argument("Invalid SuperGlue runtime request");
    const auto load = [&](const char* name) {
        const auto bytes = context.reader.read_section(name);
        if (bytes.empty())
            throw std::runtime_error("SuperGlue plan is missing from the bundle");
        return context.backend.create_module(bytes.data(), bytes.size(),
                                             trtmc::ModuleCreateOptions{});
    };
    return new trtmc::superglue::Pipeline(load("detector.plan"), load("matcher.plan"));
}
