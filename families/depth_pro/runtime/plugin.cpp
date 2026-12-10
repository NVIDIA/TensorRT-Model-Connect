/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/depth_pro/runtime/geometry.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

namespace trtmc::depth_pro {
namespace {

const std::vector<std::int64_t> kPixels{1, 3, kInputSide, kInputSide};
const std::vector<std::int64_t> kDepth{1, 1, kInputSide, kInputSide};
const std::vector<std::int64_t> kFov{1, 1, 1, 1};

void check_binding(const std::vector<TensorInfo>& bindings, const char* name,
                   const std::vector<std::int64_t>& shape) {
    const auto is_binding = [&](const TensorInfo& info) {
        return info.name == name && info.shape == shape && info.dtype == DType::kFloat32;
    };
    if (std::none_of(bindings.begin(), bindings.end(), is_binding))
        throw std::runtime_error(std::string("Incompatible DepthPro engine binding: ") + name);
}

const float* output(const TensorMap& outputs, const char* name,
                    const std::vector<std::int64_t>& shape) {
    const auto it = outputs.find(name);
    if (it == outputs.end() || !it->second.data || it->second.dtype != DType::kFloat32 ||
        it->second.shape != shape)
        throw std::runtime_error(std::string("Incompatible DepthPro engine output: ") + name);
    return static_cast<const float*>(it->second.data);
}

class Model final : public internal::IModel, public internal::IImageToMetricGeometry {
  public:
    explicit Model(std::unique_ptr<ITrtModule> engine) : engine_(std::move(engine)) {
        if (!engine_ || !engine_->ok())
            throw std::runtime_error("DepthPro engine failed to load");
        const auto inputs = engine_->input_info();
        const auto outputs = engine_->output_info();
        if (inputs.size() != 1 || outputs.size() != 2)
            throw std::runtime_error("DepthPro engine must have one input and two outputs");
        check_binding(inputs, "pixel_values", kPixels);
        check_binding(outputs, "inverse_depth", kDepth);
        check_binding(outputs, "field_of_view", kFov);
    }

    const char* task() const noexcept override { return IImageToMetricGeometry::kTask.data(); }

    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<internal::IImageToMetricGeometry>(*this)};
    }

    internal::MetricGeometryResult run(const internal::ImageToMetricGeometryRequest& request,
                                       internal::ConfigView config) override {
        internal::validate_config({}, config);
        auto pixels = prepare_image(request.image, kInputSide);
        Tensor input;
        input.data = pixels.data();
        input.shape = kPixels;
        input.dtype = DType::kFloat32;
        std::vector<float> inverse_depth(static_cast<std::size_t>(kInputSide) * kInputSide);
        float fov;
        {
            const std::lock_guard<std::mutex> lock(mutex_);
            const auto outputs = engine_->forward({{"pixel_values", input}});
            // The backend reuses its output buffers on the next forward pass.
            std::copy_n(output(outputs, "inverse_depth", kDepth), inverse_depth.size(),
                        inverse_depth.data());
            fov = *output(outputs, "field_of_view", kFov);
        }
        return metric_geometry(inverse_depth.data(), kInputSide, fov, request.image.height,
                               request.image.width);
    }

  private:
    std::mutex mutex_;
    std::unique_ptr<ITrtModule> engine_;
};

} // namespace
} // namespace trtmc::depth_pro

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    using namespace trtmc;
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("depth_pro does not support --kv-cache-size");
    if (context.reader.info().task != internal::IImageToMetricGeometry::kTask)
        throw std::invalid_argument("DepthPro bundle requires image_to_metric_geometry");
    const auto* section = context.reader.find_section("engine.plan");
    if (!section || section->length == 0)
        throw std::runtime_error("DepthPro bundle lacks engine.plan");
    const auto plan = context.reader.read_section("engine.plan");
    return new depth_pro::Model(context.backend.create_module(plan.data(), plan.size(), {}));
}
