/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/bros/runtime/pipeline.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
namespace trtmc::bros {
namespace {
Tensor tensor(void* data, std::vector<std::int64_t> shape, DType dtype) {
    Tensor result;
    result.data = data;
    result.shape = std::move(shape);
    result.dtype = dtype;
    return result;
}
} // namespace
Pipeline::Pipeline(std::unique_ptr<ITrtModule> engine, Config config)
    : engine_(std::move(engine)), c_(config) {
    if (!engine_ || !engine_->ok() || c_.capacity != 128 || c_.hidden != 768 || c_.vocab != 30522 ||
        c_.types != 2 || c_.pad != 0)
        throw std::invalid_argument("bros unsupported engine or document profile");
}
DocumentEncodingResult Pipeline::encode(const DocumentEncodingRequest& request) {
    const std::lock_guard lock(execution_);
    const auto count = request.token_ids.size();
    if (count < 1 || count > static_cast<std::size_t>(c_.capacity) ||
        request.boxes.size() != count ||
        (!request.attention_mask.empty() && request.attention_mask.size() != count) ||
        (!request.token_type_ids.empty() && request.token_type_ids.size() != count))
        throw std::invalid_argument(
            "bros requires 1..128 tokens with matching boxes, masks and segments");
    std::vector<std::int32_t> ids(c_.capacity, c_.pad), segments(c_.capacity, 0);
    std::vector<float> boxes(c_.capacity * 4, 0),
        mask(c_.capacity, -std::numeric_limits<float>::max());
    bool attended = false;
    for (std::size_t i = 0; i < count; ++i) {
        const auto id = request.token_ids[i];
        const auto& box = request.boxes[i];
        const auto type = request.token_type_ids.empty() ? 0 : request.token_type_ids[i];
        const auto active = request.attention_mask.empty() ? 1 : request.attention_mask[i];
        if (id < 0 || id >= c_.vocab || type < 0 || type >= c_.types ||
            (active != 0 && active != 1))
            throw std::invalid_argument("bros invalid token, segment or attention mask value");
        if (!std::all_of(box.begin(), box.end(),
                         [](float x) { return std::isfinite(x) && x >= 0 && x <= 1; }) ||
            box[0] > box[2] || box[1] > box[3])
            throw std::invalid_argument(
                "bros page boxes must be finite normalized corner rectangles");
        ids[i] = id;
        segments[i] = type;
        std::copy(box.begin(), box.end(), boxes.begin() + i * 4);
        if (active) {
            mask[i] = 0;
            attended = true;
        }
    }
    if (!attended)
        throw std::invalid_argument("bros requires at least one attended token");
    const auto outputs = engine_->forward(
        {{"input_ids", tensor(ids.data(), {1, c_.capacity}, DType::kInt32)},
         {"token_type_ids", tensor(segments.data(), {1, c_.capacity}, DType::kInt32)},
         {"bbox", tensor(boxes.data(), {1, c_.capacity, 4}, DType::kFloat32)},
         {"attention_mask", tensor(mask.data(), {1, 1, 1, c_.capacity}, DType::kFloat32)}});
    auto read = [&](const char* name, std::vector<std::int64_t> shape, std::size_t size) {
        const auto found = outputs.find(name);
        if (found == outputs.end() || !found->second.data ||
            found->second.dtype != DType::kFloat32 || found->second.shape != shape)
            throw std::runtime_error(std::string("bros invalid engine output: ") + name);
        const auto* values = static_cast<const float*>(found->second.data);
        if (!std::all_of(values, values + size, [](float x) { return std::isfinite(x); }))
            throw std::runtime_error("bros returned nonfinite features");
        return std::vector<float>(values, values + size);
    };
    DocumentEncodingResult result;
    result.tokens = static_cast<std::int32_t>(count);
    result.dim = c_.hidden;
    result.token_features = read("token_features", {1, c_.capacity, c_.hidden}, count * c_.hidden);
    result.pooled_features = read("pooled_features", {1, c_.hidden}, c_.hidden);
    return result;
}
} // namespace trtmc::bros
