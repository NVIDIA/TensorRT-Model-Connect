/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/pp_ocrv6_medium_det/runtime/detector.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <limits>
#include <mutex>
#include <stdexcept>

namespace trtmc::pp_ocrv6_medium_det {
namespace {

class Detector final : public internal::IModel, public internal::IImageToBoxes {
  public:
    explicit Detector(const FamilyContext& context) {
        if (context.kv_cache_size_bytes != 0)
            throw std::invalid_argument("pp_ocrv6_medium_det does not support --kv-cache-size");
        if (context.reader.info().task != kTask)
            throw std::invalid_argument("PP-OCRv6 requires image_to_boxes");
        const auto plan = context.reader.read_section("detector.plan");
        if (plan.empty())
            throw std::invalid_argument("PP-OCRv6 detector.plan is empty");
        engine_ = context.backend.create_module(plan.data(), plan.size(), {});
        if (!engine_ || !engine_->ok())
            throw std::runtime_error("failed to load PP-OCRv6 detector engine");
        if (engine_->input_info().size() != 1 || engine_->output_info().size() != 1 ||
            !engine_->has_input("pixel_values") || !engine_->has_output("probability") ||
            engine_->tensor_dtype("pixel_values") != DType::kFloat32 ||
            engine_->tensor_dtype("probability") != DType::kFloat32 ||
            engine_->optimization_profile_count() != 1)
            throw std::runtime_error("invalid PP-OCRv6 engine bindings");
        using Shape = std::vector<std::int64_t>;
        const auto probability_shape = engine_->tensor_shape("probability");
        if (engine_->input_profile_shape("pixel_values", 0, ProfileShapeSelector::kMin) !=
                Shape{1, 3, 32, 32} ||
            engine_->input_profile_shape("pixel_values", 0, ProfileShapeSelector::kOpt) !=
                Shape{1, 3, 736, 736} ||
            engine_->input_profile_shape("pixel_values", 0, ProfileShapeSelector::kMax) !=
                Shape{1, 3, 4000, 4000} ||
            probability_shape.size() != 4 || probability_shape[0] != 1 || probability_shape[1] != 1)
            throw std::runtime_error("invalid PP-OCRv6 engine profile");
    }

    const char* task() const noexcept override { return kTask.data(); }

    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<internal::IImageToBoxes>(*this)};
    }

    internal::DetectedBoxesResult run(const internal::ImageToBoxesRequest& request,
                                      internal::ConfigView config) override {
        if (!config.empty())
            throw internal::ConfigError("PP-OCRv6 has no runtime configuration");
        const auto& image = request.image;
        constexpr auto max_dimension = static_cast<unsigned>(std::numeric_limits<int>::max());
        if (image.format != internal::ImageFormat::Float32 || image.channels != 3 || !image.data ||
            image.height == 0 || image.width == 0 || image.height >= max_dimension ||
            image.width >= max_dimension ||
            image.height >
                std::numeric_limits<std::size_t>::max() / image.width / 3 / sizeof(float) ||
            image.byte_size !=
                static_cast<std::size_t>(image.width) * image.height * 3 * sizeof(float))
            throw std::invalid_argument("PP-OCRv6 requires one contiguous float32 RGB image");
        const auto height = static_cast<int>(image.height);
        const auto width = static_cast<int>(image.width);
        auto prepared = prepare_image(static_cast<const float*>(image.data), height, width);
        Tensor input{
            prepared.pixels.data(), {1, 3, prepared.height, prepared.width}, DType::kFloat32};
        const std::lock_guard guard(engine_mutex_);
        const auto outputs = engine_->forward({{"pixel_values", input}});
        const auto output = outputs.find("probability");
        if (output == outputs.end() || !output->second.data ||
            output->second.dtype != DType::kFloat32 ||
            output->second.shape !=
                std::vector<std::int64_t>{1, 1, prepared.height, prepared.width})
            throw std::runtime_error("invalid PP-OCRv6 engine probability output");
        return decode_map(static_cast<const float*>(output->second.data), prepared.height,
                          prepared.width, height, width);
    }

  private:
    std::unique_ptr<ITrtModule> engine_;
    std::mutex engine_mutex_;
};

} // namespace
} // namespace trtmc::pp_ocrv6_medium_det

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    return new trtmc::pp_ocrv6_medium_det::Detector(context);
}
