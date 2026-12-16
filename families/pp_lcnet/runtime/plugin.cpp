/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/pp_lcnet/runtime/preprocess.h"
#include "trtmc/internal/features.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>

namespace trtmc::pp_lcnet {
namespace {

const std::vector<std::int64_t> kInputShape{1, 3, kCropSize, kCropSize};
const std::vector<std::int64_t> kOutputShape{1, 4};

class Pipeline final : public internal::IModel, public internal::IImageToClassScores {
  public:
    explicit Pipeline(std::unique_ptr<ITrtModule> engine) : engine_(std::move(engine)) {
        if (!engine_ || !engine_->ok())
            throw std::runtime_error("Failed to load the PP-LCNet TensorRT engine");
        const auto inputs = engine_->input_info();
        const auto outputs = engine_->output_info();
        if (inputs.size() != 1 || inputs.front().name != "pixel_values" ||
            inputs.front().dtype != DType::kFloat32 || inputs.front().shape != kInputShape ||
            outputs.size() != 1 || outputs.front().name != "logits" ||
            outputs.front().dtype != DType::kFloat32 || outputs.front().shape != kOutputShape)
            throw std::runtime_error("PP-LCNet engine I/O does not match the orientation task");
    }

    const char* task() const noexcept override {
        return internal::IImageToClassScores::kTask.data();
    }

    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<internal::IImageToClassScores>(*this)};
    }

    internal::LabelScoresResult run(const internal::ImageToClassScoresRequest& request,
                                    internal::ConfigView config) override {
        if (!config.empty())
            throw internal::ConfigError("PP-LCNet does not accept runtime options");
        const auto& image = request.image;
        const auto pixels = static_cast<std::uint64_t>(image.height) * image.width;
        if (image.format != internal::ImageFormat::Float32 || image.channels != 3 ||
            image.data == nullptr || pixels == 0 ||
            pixels > std::numeric_limits<std::size_t>::max() / (3 * sizeof(float)) ||
            image.byte_size != pixels * 3 * sizeof(float))
            throw std::invalid_argument("PP-LCNet expects a contiguous float32 RGB image");

        auto input_values =
            preprocess(static_cast<const float*>(image.data), image.height, image.width);
        Tensor input;
        input.data = input_values.data();
        input.shape = kInputShape;
        input.dtype = DType::kFloat32;
        const auto outputs = engine_->forward({{"pixel_values", input}});
        const auto found = outputs.find("logits");
        if (outputs.size() != 1 || found == outputs.end() || found->second.data == nullptr ||
            found->second.dtype != DType::kFloat32 || found->second.shape != kOutputShape)
            throw std::runtime_error("PP-LCNet inference returned invalid logits");

        internal::LabelScoresResult result;
        result.scores.resize(4);
        std::memcpy(result.scores.data(), found->second.data, result.scores.size() * sizeof(float));
        if (!std::all_of(result.scores.begin(), result.scores.end(),
                         [](float score) { return std::isfinite(score); }))
            throw std::runtime_error("PP-LCNet inference returned nonfinite logits");
        result.kind = internal::ScoreKind::Logit;
        result.labels = {"0", "90", "180", "270"};
        result.vocabulary_id = "PaddlePaddle/PP-LCNet_x1_0_doc_ori_safetensors";
        return result;
    }

  private:
    std::unique_ptr<ITrtModule> engine_;
};

} // namespace
} // namespace trtmc::pp_lcnet

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("pp_lcnet does not support --kv-cache-size");
    if (context.reader.info().task != trtmc::internal::IImageToClassScores::kTask)
        throw std::invalid_argument("PP-LCNet requires image_to_class_scores");
    const auto* section = context.reader.find_section("model.plan");
    if (section == nullptr || section->length == 0)
        throw std::runtime_error("PP-LCNet bundle is missing its TensorRT plan");
    const auto plan = context.reader.read_section("model.plan");
    return new trtmc::pp_lcnet::Pipeline(
        context.backend.create_module(plan.data(), plan.size(), {}));
}
