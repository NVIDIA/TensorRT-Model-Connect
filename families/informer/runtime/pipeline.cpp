/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/informer/runtime/pipeline.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
namespace trtmc::informer {
namespace {
Tensor tensor(void* data, std::vector<std::int64_t> shape, DType dtype = DType::kFloat32) {
    Tensor value;
    value.data = data;
    value.shape = std::move(shape);
    value.dtype = dtype;
    return value;
}
std::vector<float> output(const TensorMap& map, const char* name, std::vector<std::int64_t> shape) {
    const auto found = map.find(name);
    if (found == map.end() || !found->second.data || found->second.dtype != DType::kFloat32 ||
        found->second.shape != shape)
        throw std::runtime_error(std::string("informer invalid engine output: ") + name);
    const auto* first = static_cast<const float*>(found->second.data);
    std::vector<float> values(first, first + found->second.numel());
    if (!std::all_of(values.begin(), values.end(), [](auto v) { return std::isfinite(v); }))
        throw std::runtime_error("informer nonfinite engine output");
    return values;
}
void check(Span<const float> values, std::size_t count, const char* name) {
    if (values.size() != count ||
        (count &&
         (!values.data() || reinterpret_cast<std::uintptr_t>(values.data()) % alignof(float))))
        throw std::invalid_argument(std::string("informer invalid ") + name);
    for (auto value : values)
        if (!std::isfinite(value))
            throw std::invalid_argument(std::string("informer nonfinite ") + name);
}
} // namespace
Pipeline::Pipeline(std::unique_ptr<ITrtModule> encoder,
                   std::vector<std::unique_ptr<ITrtModule>> decoders)
    : encoder_(std::move(encoder)), decoders_(std::move(decoders)) {
    if (!encoder_ || !encoder_->ok() || decoders_.size() != 24 ||
        !std::all_of(decoders_.begin(), decoders_.end(),
                     [](const auto& module) { return module && module->ok(); }))
        throw std::invalid_argument("informer requires an encoder and 24 valid decoder engines");
}
std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::ISeriesAndCovariatesToPointForecast>(*this)};
}
internal::PointForecastResult
Pipeline::run(const internal::SeriesAndCovariatesToPointForecastRequest& request,
              internal::ConfigView config) {
    internal::validate_config({}, config);
    const auto& observations = request.history.past_values;
    if (!((observations.rows == 0 && observations.columns == 0) ||
          (observations.rows == 61 && observations.columns == 1)))
        throw std::invalid_argument("informer requires a univariate history with 61 rows");
    check(observations.values, 61, "history");
    const auto& past = request.past_time_features;
    const auto& future = request.future_time_features;
    if (past.rows != 61 || past.columns != 2 || future.rows != 24 || future.columns != 2)
        throw std::invalid_argument(
            "informer requires 61 past and 24 future rows of two time features");
    check(past.values, 122, "past time features");
    check(future.values, 48, "future time features");
    if (request.static_categorical_features.size() != 1 ||
        !request.static_categorical_features.data() ||
        reinterpret_cast<std::uintptr_t>(request.static_categorical_features.data()) %
            alignof(std::int32_t) ||
        request.static_categorical_features[0] < 0 ||
        request.static_categorical_features[0] >= 366 || !request.static_real_features.empty())
        throw std::invalid_argument(
            "informer requires one category in [0,365] and no static real features");
    std::vector<float> observed(61, 1.F);
    const auto mask = request.history.observed;
    if (!mask.empty()) {
        if (mask.size() != 61 || !mask.data())
            throw std::invalid_argument("informer invalid observed mask");
        for (int i = 0; i < 61; ++i) {
            const auto value = mask[i];
            if ((value != 0 && value != 1) || (value == 0 && observations.values[i] != 0))
                throw std::invalid_argument(
                    "informer missing values must be zero with a binary observed mask");
            observed[i] = value;
        }
    }
    std::vector<float> values(observations.values.begin(), observations.values.end());
    std::vector<float> past_values(past.values.begin(), past.values.end()),
        future_values(future.values.begin(), future.values.end());
    std::int32_t category = request.static_categorical_features[0];
    const std::lock_guard lock(forecast_mutex_);
    const auto encoded =
        encoder_->forward({{"past_values", tensor(values.data(), {1, 61})},
                           {"observed_mask", tensor(observed.data(), {1, 61})},
                           {"past_time_features", tensor(past_values.data(), {1, 61, 2})},
                           {"future_time_features", tensor(future_values.data(), {1, 24, 2})},
                           {"static_category", tensor(&category, {1, 1}, DType::kInt32)}});
    auto history = output(encoded, "normalized_history", {1, 61});
    auto memory = output(encoded, "encoder_hidden", {1, 3, 32});
    auto features = output(encoded, "future_features", {1, 24, 6});
    auto scale = output(encoded, "scale", {1, 1});
    internal::PointForecastResult result;
    result.values.rows = 24;
    result.values.columns = 1;
    result.values.values.reserve(24);
    result.axes.horizon_steps.reserve(24);
    for (int step = 1; step <= 24; ++step) {
        const auto decoded =
            decoders_[step - 1]->forward({{"history", tensor(history.data(), {1, 60 + step})},
                                          {"encoder_hidden", tensor(memory.data(), {1, 3, 32})},
                                          {"features", tensor(features.data(), {1, step, 6})},
                                          {"scale", tensor(scale.data(), {1, 1})}});
        result.values.values.push_back(output(decoded, "forecast", {1, 1})[0]);
        result.axes.horizon_steps.push_back(step);
        history.push_back(output(decoded, "normalized_mean", {1, 1})[0]);
    }
    return result;
}
} // namespace trtmc::informer
