/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
class PrivateClassifier final : public trtmc::IImageClassification {
  public:
    explicit PrivateClassifier(std::unique_ptr<trtmc::ITrtModule> module)
        : module_(std::move(module)) {}
    trtmc::ClassificationResult classify(const float* pixels, std::int32_t height,
                                         std::int32_t width) override {
        if (!pixels || height != 224 || width != 224)
            throw std::invalid_argument("Expected 224x224 RGB image");
        // The classifier receives interleaved RGB in [0, 1] from the native CLI.
        constexpr float mean[] = {0.485f, 0.456f, 0.406f};
        constexpr float stddev[] = {0.229f, 0.224f, 0.225f};
        const auto area = height * width;
        std::vector<float> normalized(3 * area);
        for (int i = 0; i < area; ++i) {
            for (int c = 0; c < 3; ++c)
                normalized[c * area + i] = (pixels[3 * i + c] - mean[c]) / stddev[c];
        }
        trtmc::Tensor input{normalized.data(), {1, 3, 224, 224}, trtmc::DType::kFloat32};
        const auto outputs = module_->forward({{"pixels", input}});
        const auto& logits = outputs.at("logits");
        if (!logits.data || logits.dtype != trtmc::DType::kFloat32 ||
            logits.shape != std::vector<std::int64_t>{1, 1000})
            throw std::runtime_error("resnet18.plan must return FP32 logits[1,1000]");
        const auto* data = static_cast<const float*>(logits.data);
        trtmc::ClassificationResult result;
        result.logits.assign(data, data + 1000);
        if (!std::all_of(result.logits.begin(), result.logits.end(),
                         [](float x) { return std::isfinite(x); }))
            throw std::runtime_error("Non-finite classifier output");
        const auto* best = std::max_element(data, data + 1000);
        double normalizer = 0;
        for (const auto score : result.logits)
            normalizer += std::exp(static_cast<double>(score) - *best);
        result.top_class = static_cast<std::int32_t>(best - data);
        result.top_score = static_cast<float>(1.0 / normalizer);
        return result;
    }

  private:
    std::unique_ptr<trtmc::ITrtModule> module_;
};
} // namespace

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    const auto& info = context.reader.info();
    if (info.family != "private_resnet18" || info.task != trtmc::IImageClassification::kTask ||
        info.backend != "trt" || context.kv_cache_size_bytes)
        throw std::invalid_argument(
            "Expected private_resnet18 classification on trt without a KV cache");
    const auto plan = context.reader.read_section("resnet18.plan");
    auto module = context.backend.create_module(plan.data(), plan.size(), {});
    if (!module || !module->ok())
        throw std::runtime_error("Cannot load resnet18.plan");
    const auto inputs = module->input_info();
    if (inputs.size() != 1 || inputs[0].name != "pixels" ||
        inputs[0].dtype != trtmc::DType::kFloat32 ||
        inputs[0].shape != std::vector<std::int64_t>{1, 3, 224, 224})
        throw std::runtime_error("resnet18.plan must accept FP32 pixels[1,3,224,224]");
    return new PrivateClassifier(std::move(module));
}
