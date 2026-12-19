/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/timesfm2_5/runtime/pipeline.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace trtmc::timesfm2_5 {
namespace {
Tensor tensor(void* data, std::int32_t length) {
    Tensor value;
    value.data = data;
    value.shape = {length};
    value.dtype = DType::kFloat32;
    return value;
}
} // namespace

Pipeline::Pipeline(std::unique_ptr<ITrtModule> engine, Config config)
    : engine_(std::move(engine)), config_(config) {
    if (!engine_ || !engine_->ok() || config_.context_length <= 1 || config_.horizon_length <= 0)
        throw std::invalid_argument("timesfm2_5 invalid forecasting geometry");
}

ForecastResult Pipeline::forecast(const ForecastRequest& request) {
    const auto history = request.past_values;
    if (history.empty() || request.frequency != 0 ||
        !std::all_of(history.begin(), history.end(), [](float x) { return std::isfinite(x); }))
        throw std::invalid_argument("timesfm2_5 requires a finite nonempty series and frequency=0");
    if (!request.observed_mask.empty() &&
        (request.observed_mask.size() != history.size() ||
         !std::all_of(request.observed_mask.begin(), request.observed_mask.end(),
                      [](float x) { return x == 1.0F; })))
        throw std::invalid_argument("timesfm2_5 supports fully observed history");
    const auto capacity = config_.context_length;
    const auto count = std::min(history.size(), static_cast<std::size_t>(capacity));
    std::vector<float> values(capacity, 0.0F), padding(capacity, 1.0F);
    std::copy(history.end() - count, history.end(), values.end() - count);
    std::fill(padding.end() - count, padding.end(), 0.0F);
    float positive =
        std::all_of(values.end() - count, values.end(), [](float x) { return x >= 0.0F; }) ? 1.0F
                                                                                           : 0.0F;
    const auto outputs = engine_->forward({{"past_values", tensor(values.data(), capacity)},
                                           {"padding", tensor(padding.data(), capacity)},
                                           {"is_positive", tensor(&positive, 1)}});
    const auto found = outputs.find("forecast");
    if (found == outputs.end() || found->second.dtype != DType::kFloat32 || !found->second.data ||
        found->second.shape != std::vector<std::int64_t>{config_.horizon_length})
        throw std::runtime_error("timesfm2_5 invalid forecast output");
    const auto* data = static_cast<const float*>(found->second.data);
    ForecastResult result;
    result.values.assign(data, data + config_.horizon_length);
    result.shape = {config_.horizon_length};
    if (!std::all_of(result.values.begin(), result.values.end(),
                     [](float x) { return std::isfinite(x); }))
        throw std::runtime_error("timesfm2_5 nonfinite forecast output");
    return result;
}

} // namespace trtmc::timesfm2_5
