/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/pp_doclayout_v2/runtime/inference.h"

#include "trtmc/runtime/trt_backend.h"

#include <cmath>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <utility>

namespace trtmc::pp_doclayout_v2 {
namespace {

struct Binding {
    const char* name;
    std::vector<std::int64_t> shape;
    DType type{DType::kFloat32};
};

const Binding kPixels{"pixel_values", {1, 3, kImageSize, kImageSize}};
const Binding kLogits{"logits", {1, kQueries, kClasses}};
const Binding kBoxes{"boxes", {1, kQueries, 4}};
const Binding kTokenIds{"token_ids", {1, kTokens}, DType::kInt32};
const Binding kPositionIds{"position_ids", {1, kTokens}, DType::kInt32};
const Binding kSpatialIds{"spatial_ids", {1, kTokens, 6}, DType::kInt32};
const Binding kLabelIds{"label_ids", {1, kQueries}, DType::kInt32};
const Binding kCenters{"centers", {1, kTokens, 2}};
const Binding kExtents{"extents", {1, kTokens, 2}};
const Binding kMask{"attention_mask", {1, 1, 1, kTokens}};
const Binding kOrderLogits{"order_logits", {1, kQueries, kQueries}};

void validate_binding(const ITrtModule& module, const Binding& binding, bool is_input) {
    if (!(is_input ? module.has_input(binding.name) : module.has_output(binding.name)) ||
        module.tensor_dtype(binding.name) != binding.type ||
        module.tensor_shape(binding.name) != binding.shape)
        throw std::invalid_argument(std::string("PP-DocLayoutV2 invalid engine binding: ") +
                                    binding.name);
}

std::unique_ptr<ITrtModule> load_engine(const FamilyContext& context, const char* section,
                                        std::initializer_list<const Binding*> inputs,
                                        std::initializer_list<const Binding*> outputs) {
    const auto plan = context.reader.read_section(section);
    if (plan.empty())
        throw std::invalid_argument(std::string("PP-DocLayoutV2 empty engine: ") + section);
    auto module = context.backend.create_module(plan.data(), plan.size(), {});
    if (!module || !module->ok() || module->input_info().size() != inputs.size() ||
        module->output_info().size() != outputs.size())
        throw std::invalid_argument(std::string("PP-DocLayoutV2 invalid engine: ") + section);
    for (const Binding* binding : inputs)
        validate_binding(*module, *binding, true);
    for (const Binding* binding : outputs)
        validate_binding(*module, *binding, false);
    return module;
}

TensorMap run_engine(ITrtModule& module, const TensorMap& inputs) {
    try {
        return module.forward(inputs);
    } catch (...) {
        // Keep host input storage alive until any partial enqueue has completed.
        module.sync();
        throw;
    }
}

std::span<const float> output(const TensorMap& outputs, const Binding& binding) {
    const auto found = outputs.find(binding.name);
    if (found == outputs.end() || found->second.shape != binding.shape ||
        found->second.dtype != binding.type || !found->second.data)
        throw std::runtime_error(std::string("PP-DocLayoutV2 invalid inference output: ") +
                                 binding.name);
    std::size_t count = 1;
    for (const auto dim : binding.shape)
        count *= static_cast<std::size_t>(dim);
    return {static_cast<const float*>(found->second.data), count};
}

template <class T>
auto input(const Binding& binding, T* data) {
    return std::pair{binding.name, Tensor{data, binding.shape, binding.type}};
}

} // namespace

Inference::Inference(const FamilyContext& context) {
    const auto bytes = context.reader.read_section("runtime.json");
    const auto runtime = nlohmann::json::parse(bytes.begin(), bytes.end());
    const auto& thresholds = runtime.at("class_thresholds");
    const auto& labels = runtime.at("class_order");
    if (!thresholds.is_array() || thresholds.size() != kClasses || !labels.is_array() ||
        labels.size() != kClasses)
        throw std::invalid_argument("PP-DocLayoutV2 invalid class metadata");
    for (std::size_t i = 0; i < kClasses; ++i) {
        if (!thresholds[i].is_number() || !labels[i].is_number_unsigned())
            throw std::invalid_argument("PP-DocLayoutV2 invalid class metadata type");
        const auto value = thresholds[i].get<double>();
        const auto label = labels[i].get<std::uint64_t>();
        if (!std::isfinite(value) || value < 0 || value > 1 || label >= kOrderClasses)
            throw std::invalid_argument("PP-DocLayoutV2 class metadata outside valid range");
        thresholds_[i] = static_cast<float>(value);
        labels_[i] = static_cast<std::int32_t>(label);
    }
    detector_ = load_engine(context, "detector.plan", {&kPixels}, {&kLogits, &kBoxes});
    order_ = load_engine(
        context, "order.plan",
        {&kTokenIds, &kPositionIds, &kSpatialIds, &kLabelIds, &kCenters, &kExtents, &kMask},
        {&kOrderLogits});
}

std::pair<std::vector<Candidate>, std::vector<std::size_t>>
Inference::run(const float* image, int height, int width, bool reading_order) {
    auto pixels = prepare_image(image, height, width);
    const std::lock_guard lock(mutex_);
    const auto outputs = run_engine(*detector_, {input(kPixels, pixels.data())});
    auto regions =
        prepare_regions(output(outputs, kLogits), output(outputs, kBoxes), thresholds_, labels_);
    if (regions.candidates.empty())
        return {};
    for (auto& region : regions.candidates)
        region.box = scale_box(region.box, height, width);
    if (!reading_order)
        return {std::move(regions.candidates), {}};
    auto& order = regions.order;
    const auto logits = run_engine(
        *order_,
        {input(kTokenIds, order.token_ids.data()), input(kPositionIds, order.position_ids.data()),
         input(kSpatialIds, order.spatial_ids.data()), input(kLabelIds, order.label_ids.data()),
         input(kCenters, order.centers.data()), input(kExtents, order.extents.data()),
         input(kMask, order.attention_mask.data())});
    return {std::move(regions.candidates), reading_ranks(output(logits, kOrderLogits), kQueries)};
}

} // namespace trtmc::pp_doclayout_v2
