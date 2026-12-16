/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/glpn/runtime/preprocess.h"
#include "trtmc/internal/features.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"
#include "trtmc/runtime/trt_module.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace trtmc::glpn {
namespace {

constexpr std::array<int, 4> kChannels{64, 128, 320, 512};
constexpr std::array<int, 4> kStrides{4, 8, 16, 32};

std::string stage_name(std::size_t index) {
    return "stage_" + std::to_string(index + 1);
}

bool valid_axis(std::int64_t value) {
    return value >= 32 && value <= 1024 && value % 32 == 0;
}

class Pipeline final : public internal::IModel, public internal::IImageToSpatialFeatures {
  public:
    explicit Pipeline(std::unique_ptr<ITrtModule> engine) : engine_(std::move(engine)) {
        if (!engine_ || !engine_->ok())
            throw std::runtime_error("invalid GLPN engine");
        const auto inputs = engine_->input_info();
        if (inputs.size() != 1 || inputs.front().name != "pixel_values" ||
            inputs.front().dtype != DType::kFloat32)
            throw std::runtime_error("invalid GLPN input metadata");
        const auto& shape = inputs.front().shape;
        if (shape.size() != 4 || shape[0] != 1 || shape[1] != 3 || !valid_axis(shape[2]) ||
            !valid_axis(shape[3]))
            throw std::runtime_error("invalid GLPN input shape");
        height_ = static_cast<std::uint32_t>(shape[2]);
        width_ = static_cast<std::uint32_t>(shape[3]);
        const auto outputs = engine_->output_info();
        if (outputs.size() != kChannels.size())
            throw std::runtime_error("invalid GLPN output count");
        for (std::size_t stage = 0; stage < kChannels.size(); ++stage) {
            const auto name = stage_name(stage);
            const auto spec = std::find_if(outputs.begin(), outputs.end(),
                                           [&](const auto& item) { return item.name == name; });
            if (spec == outputs.end() || spec->dtype != DType::kFloat32 ||
                spec->shape != expected_shape(stage))
                throw std::runtime_error("invalid GLPN output metadata: " + name);
        }
    }

    const char* task() const noexcept override {
        return internal::IImageToSpatialFeatures::kTask.data();
    }

    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<internal::IImageToSpatialFeatures>(*this)};
    }

    internal::SpatialFeaturesResult run(const internal::ImageToSpatialFeaturesRequest& request,
                                        internal::ConfigView config) override {
        if (!config.empty())
            throw internal::ConfigError("GLPN has no runtime options");
        auto pixels = preprocess(request.image, height_, width_);

        internal::SpatialFeaturesResult result;
        result.processed_image_height = height_;
        result.processed_image_width = width_;
        result.source_to_processed.scale_y = static_cast<double>(height_) / request.image.height;
        result.source_to_processed.scale_x = static_cast<double>(width_) / request.image.width;

        const std::lock_guard lock(mutex_);
        const Tensor input{pixels.data(), {1, 3, height_, width_}, DType::kFloat32};
        const auto outputs = engine_->forward({{"pixel_values", input}});
        for (std::size_t stage = 0; stage < kChannels.size(); ++stage) {
            const auto stride = kStrides[stage];
            auto name = stage_name(stage);
            const auto& tensor = outputs.at(name);
            if (!tensor.data || tensor.dtype != DType::kFloat32 ||
                tensor.shape != expected_shape(stage))
                throw std::runtime_error("invalid GLPN output tensor: " + name);
            const auto* begin = static_cast<const float*>(tensor.data);
            const auto* end = begin + tensor.numel();
            if (!std::all_of(begin, end, [](float value) { return std::isfinite(value); }))
                throw std::runtime_error("nonfinite GLPN output tensor: " + name);
            result.maps.push_back({std::move(name),
                                   {begin, end},
                                   static_cast<std::uint64_t>(kChannels[stage]),
                                   height_ / stride,
                                   width_ / stride,
                                   static_cast<double>(stride),
                                   static_cast<double>(stride)});
        }
        return result;
    }

  private:
    std::vector<std::int64_t> expected_shape(std::size_t stage) const {
        return {1, kChannels[stage], height_ / kStrides[stage], width_ / kStrides[stage]};
    }

    std::unique_ptr<ITrtModule> engine_;
    std::uint32_t height_{};
    std::uint32_t width_{};
    std::mutex mutex_;
};

} // namespace
} // namespace trtmc::glpn

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("glpn does not support --kv-cache-size");
    if (context.reader.info().task != trtmc::internal::IImageToSpatialFeatures::kTask)
        throw std::invalid_argument("unsupported GLPN runtime request");
    const auto bytes = context.reader.read_section("model.plan");
    if (bytes.empty())
        throw std::runtime_error("GLPN plan is missing from the bundle");
    auto engine =
        context.backend.create_module(bytes.data(), bytes.size(), trtmc::ModuleCreateOptions{});
    return new trtmc::glpn::Pipeline(std::move(engine));
}
