/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "trtmc/internal/features.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"
#include "trtmc/runtime/trt_module.h"

#include <cmath>
#include <memory>
#include <stdexcept>
#include <utility>

namespace trtmc::superpoint {

class Pipeline final : public internal::IModel, public internal::IImageToSpatialFeatures {
  public:
    explicit Pipeline(std::unique_ptr<ITrtModule> engine) : engine_(std::move(engine)) {
        if (!engine_ || !engine_->ok())
            throw std::runtime_error("invalid SuperPoint engine");
    }

    const char* task() const noexcept override {
        return internal::IImageToSpatialFeatures::kTask.data();
    }

    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<internal::IImageToSpatialFeatures>(*this)};
    }

    internal::SpatialFeaturesResult run(const internal::ImageToSpatialFeaturesRequest& request,
                                        internal::ConfigView config) override {
        constexpr std::int32_t height = 480;
        constexpr std::int32_t width = 640;
        constexpr std::size_t count = height * width;
        const auto& image = request.image;
        if (!config.empty())
            throw internal::ConfigError("SuperPoint has no runtime options");
        const bool is_float = image.format == internal::ImageFormat::Float32;
        const bool is_u8 = image.format == internal::ImageFormat::UInt8;
        const auto channel_bytes = is_float ? sizeof(float) : sizeof(std::uint8_t);
        if ((!is_float && !is_u8) || image.channels != 3 || image.height != height ||
            image.width != width || image.data == nullptr ||
            image.byte_size != count * 3 * channel_bytes)
            throw std::invalid_argument(
                "SuperPoint expects a contiguous 480 by 640 grayscale RGB image");

        const auto read_channel = [&](std::size_t index) {
            if (is_float)
                return static_cast<const float*>(image.data)[index];
            return static_cast<const std::uint8_t*>(image.data)[index] * (1.0F / 255.0F);
        };
        std::vector<float> grayscale(count);
        for (std::size_t i = 0; i < count; ++i) {
            const auto first = i * 3;
            const float v = read_channel(first);
            if (!std::isfinite(v) || v < 0.0F || v > 1.0F || v != read_channel(first + 1) ||
                v != read_channel(first + 2))
                throw std::invalid_argument("SuperPoint expects equal grayscale RGB channels");
            grayscale[i] = v;
        }

        Tensor inputs{grayscale.data(), {1, 1, height, width}, DType::kFloat32};
        const auto outputs = engine_->forward({{"pixel_values", inputs}});
        internal::SpatialFeaturesResult result;
        result.processed_image_height = height;
        result.processed_image_width = width;
        result.source_to_processed.scale_y = 1.0;
        result.source_to_processed.scale_x = 1.0;
        auto add = [&](const char* name, std::int32_t channels, std::int32_t stride) {
            const std::vector<std::int64_t> expected{1, channels, height / stride, width / stride};
            const auto& tensor = outputs.at(name);
            if (!tensor.data || tensor.shape != expected || tensor.dtype != DType::kFloat32)
                throw std::runtime_error("SuperPoint output shape or dtype mismatch");
            internal::SpatialFeatureMap map;
            map.name = name;
            map.channels = channels;
            map.height = height / stride;
            map.width = width / stride;
            map.stride_y = stride;
            map.stride_x = stride;
            const auto* values = static_cast<const float*>(tensor.data);
            map.values.assign(values, values + tensor.numel());
            result.maps.push_back(std::move(map));
        };
        add("score_map", 1, 1);
        add("descriptors", 256, 8);
        return result;
    }

  private:
    std::unique_ptr<ITrtModule> engine_;
};

} // namespace trtmc::superpoint

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("superpoint does not support --kv-cache-size");
    if (context.reader.info().task != trtmc::internal::IImageToSpatialFeatures::kTask)
        throw std::invalid_argument("unsupported SuperPoint runtime request");
    const auto bytes = context.reader.read_section("model.plan");
    if (bytes.empty())
        throw std::runtime_error("SuperPoint plan is missing from the bundle");
    auto engine =
        context.backend.create_module(bytes.data(), bytes.size(), trtmc::ModuleCreateOptions{});
    return new trtmc::superpoint::Pipeline(std::move(engine));
}
