/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/consistency_model/runtime/pipeline.h"

#include "families/consistency_model/runtime/sampling.h"

#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
namespace trtmc::consistency_model {
namespace {
const std::array<internal::ConfigField, 1> fields{
    {{"seed", internal::ConfigKind::I64, int64_t{0},
      "Initial Gaussian noise seed; replay provides initial noise directly"}}};
}
Pipeline::Pipeline(std::unique_ptr<ITrtModule> engine) : engine_(std::move(engine)) {
    if (!engine_ || !engine_->ok())
        throw std::invalid_argument("consistency_model requires its generation engine");
}
std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::IClassIdToImage>(*this, {fields.data(), fields.size()})};
}
internal::ImageResult Pipeline::run(const internal::ClassIdToImageRequest& request,
                                    internal::ConfigView config) {
    internal::validate_config({fields.data(), fields.size()}, config);
    int64_t seed = 0;
    for (const auto& entry : config)
        if (entry.name == "seed")
            seed = internal::config_value_as<int64_t>(entry.value);
    if (seed < 0 || seed > std::numeric_limits<uint32_t>::max())
        throw internal::ConfigError("consistency_model seed must fit uint32");
    if (request.class_id >= 1000)
        throw std::invalid_argument("consistency_model class_id must be in [0,999]");
    std::vector<float> noise;
    if (request.initial_latents.empty())
        noise = initial_noise(static_cast<uint64_t>(seed), 3 * 64 * 64);
    else {
        if (request.initial_latents.size() != 3 * 64 * 64)
            throw std::invalid_argument(
                "consistency_model initial_latents require float32 NCHW [1,3,64,64]");
        noise.assign(request.initial_latents.begin(), request.initial_latents.end());
        for (float value : noise)
            if (!std::isfinite(value))
                throw std::invalid_argument("consistency_model initial_latents must be finite");
    }
    int32_t id = static_cast<int32_t>(request.class_id);
    const auto outputs =
        engine_->forward({{"initial_latents", {noise.data(), {1, 3, 64, 64}, DType::kFloat32}},
                          {"class_id", {&id, {1}, DType::kInt32}}});
    const auto it = outputs.find("image");
    if (it == outputs.end() || !it->second.data || it->second.dtype != DType::kFloat32 ||
        it->second.numel() != 3 * 64 * 64)
        throw std::runtime_error("consistency_model returned invalid image storage");
    const auto* pixels = static_cast<const float*>(it->second.data);
    internal::ImageResult result;
    result.height = result.width = 64;
    result.channels = 3;
    result.num_frames = 1;
    result.pixels.assign(pixels, pixels + 3 * 64 * 64);
    for (float value : result.pixels)
        if (!std::isfinite(value) || value < 0 || value > 1)
            throw std::runtime_error("consistency_model returned invalid normalized pixels");
    return result;
}
} // namespace trtmc::consistency_model
