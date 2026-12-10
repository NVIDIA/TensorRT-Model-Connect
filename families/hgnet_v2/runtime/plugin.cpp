/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/hgnet_v2/runtime/preprocess.h"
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

namespace trtmc::hgnet_v2 {
namespace {

constexpr std::array<int, 3> kChannels{512, 1024, 2048};
constexpr std::array<int, 3> kStrides{8, 16, 32};

std::string stage_name(std::size_t index) {
    return "stage" + std::to_string(index + 2);
}

class Pipeline final : public internal::IModel, public internal::IImageToSpatialFeatures {
  public:
    explicit Pipeline(std::unique_ptr<ITrtModule> engine) : engine_(std::move(engine)) {
        if (!engine_ || !engine_->ok())
            throw std::runtime_error("invalid HGNetV2 engine");
        const auto inputs = engine_->input_info();
        if (inputs.size() != 1 || inputs.front().name != "pixel_values" ||
            inputs.front().dtype != DType::kFloat32)
            throw std::runtime_error("invalid HGNetV2 input metadata");
        const auto& shape = inputs.front().shape;
        if (shape.size() != 4 || shape[0] != 1 || shape[1] != 3 || shape[2] != kImageSize ||
            shape[3] != kImageSize)
            throw std::runtime_error("invalid HGNetV2 input shape");
        const auto outputs = engine_->output_info();
        if (outputs.size() != kChannels.size())
            throw std::runtime_error("invalid HGNetV2 output count");
        for (std::size_t stage = 0; stage < kChannels.size(); ++stage) {
            const auto name = stage_name(stage);
            const auto spec = std::find_if(outputs.begin(), outputs.end(),
                                           [&](const auto& item) { return item.name == name; });
            if (spec == outputs.end() || spec->dtype != DType::kFloat32 ||
                spec->shape != expected_shape(stage))
                throw std::runtime_error("invalid HGNetV2 output metadata: " + name);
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
            throw internal::ConfigError("HGNetV2 has no runtime options");
        auto pixels = preprocess(request.image);

        internal::SpatialFeaturesResult result;
        result.processed_image_height = kImageSize;
        result.processed_image_width = kImageSize;
        result.source_to_processed.scale_y = static_cast<double>(kImageSize) / request.image.height;
        result.source_to_processed.scale_x = static_cast<double>(kImageSize) / request.image.width;

        const std::lock_guard lock(mutex_);
        const Tensor input{pixels.data(), {1, 3, kImageSize, kImageSize}, DType::kFloat32};
        const auto outputs = engine_->forward({{"pixel_values", input}});
        for (std::size_t stage = 0; stage < kChannels.size(); ++stage) {
            const auto stride = kStrides[stage];
            auto name = stage_name(stage);
            const auto& tensor = outputs.at(name);
            if (!tensor.data || tensor.dtype != DType::kFloat32 ||
                tensor.shape != expected_shape(stage))
                throw std::runtime_error("invalid HGNetV2 output tensor: " + name);
            const auto* begin = static_cast<const float*>(tensor.data);
            const auto* end = begin + tensor.numel();
            if (!std::all_of(begin, end, [](float value) { return std::isfinite(value); }))
                throw std::runtime_error("nonfinite HGNetV2 output tensor: " + name);
            result.maps.push_back({std::move(name),
                                   {begin, end},
                                   static_cast<std::uint64_t>(kChannels[stage]),
                                   kImageSize / stride,
                                   kImageSize / stride,
                                   static_cast<double>(stride),
                                   static_cast<double>(stride)});
        }
        return result;
    }

  private:
    std::vector<std::int64_t> expected_shape(std::size_t stage) const {
        return {1, kChannels[stage], kImageSize / kStrides[stage], kImageSize / kStrides[stage]};
    }

    std::unique_ptr<ITrtModule> engine_;
    std::mutex mutex_;
};

} // namespace
} // namespace trtmc::hgnet_v2

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("hgnet_v2 does not support --kv-cache-size");
    if (context.reader.info().task != trtmc::internal::IImageToSpatialFeatures::kTask)
        throw std::invalid_argument("unsupported HGNetV2 runtime request");
    const auto bytes = context.reader.read_section("model.plan");
    if (bytes.empty())
        throw std::runtime_error("HGNetV2 plan is missing from the bundle");
    auto engine =
        context.backend.create_module(bytes.data(), bytes.size(), trtmc::ModuleCreateOptions{});
    return new trtmc::hgnet_v2::Pipeline(std::move(engine));
}
