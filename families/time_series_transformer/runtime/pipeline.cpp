/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/time_series_transformer/runtime/pipeline.h"

#include "families/time_series_transformer/runtime/preprocess.h"

#include <string_view>

namespace trtmc::time_series_transformer {
namespace {

using Shape = std::vector<std::int64_t>;
constexpr auto kFloat = DType::kFloat32;

Tensor tensor(void* data, const Shape& shape, DType dtype = kFloat) {
    Tensor result;
    result.data = data;
    result.shape = shape;
    result.dtype = dtype;
    return result;
}

void check_binding(const std::vector<TensorInfo>& bindings, std::string_view name,
                   const Shape& shape, DType dtype) {
    const auto it = std::find_if(bindings.begin(), bindings.end(),
                                 [&](const auto& info) { return info.name == name; });
    if (it == bindings.end() || it->shape != shape || it->dtype != dtype)
        throw std::invalid_argument("invalid time series forecast binding: " + std::string(name));
}

const float* output(const TensorMap& values, const char* name, const Shape& shape) {
    const auto it = values.find(name);
    if (it == values.end() || it->second.shape != shape || it->second.dtype != kFloat ||
        !it->second.data)
        throw std::runtime_error(std::string("invalid time series forecast output: ") + name);
    const auto* data = static_cast<const float*>(it->second.data);
    if (!std::all_of(data, data + it->second.numel(), [](float x) { return std::isfinite(x); }))
        throw std::runtime_error(std::string("nonfinite time series forecast output: ") + name);
    return data;
}

void check(Span<const float> values, std::size_t size, const char* name) {
    if (values.size() != size || !values.data() ||
        !std::all_of(values.begin(), values.end(), [](float x) { return std::isfinite(x); }))
        throw std::invalid_argument(std::string("invalid time series forecast ") + name);
}

void make_row(float* row, const float* history, int index, float real, float log_scale,
              const float* time) {
    int column = 0;
    for (int lag : kLags)
        row[column++] = history[index - lag];
    row[column++] = real;
    row[column++] = 0.F; // Mean scaling has zero location.
    row[column++] = log_scale;
    std::copy_n(time, kTimeFeatures, row + column);
}

void check_matrix(const ForecastFeatureMatrix& matrix, int rows, const char* name) {
    if (matrix.rows != rows || matrix.columns != kTimeFeatures)
        throw std::invalid_argument(std::string("invalid time series forecast shape for ") + name);
    check(matrix.values, rows * kTimeFeatures, name);
}

} // namespace

Pipeline::Pipeline(std::unique_ptr<ITrtModule> encoder, std::unique_ptr<ITrtModule> decoder)
    : encoder_(std::move(encoder)), decoder_(std::move(decoder)) {
    if (!encoder_ || !encoder_->ok() || !decoder_ || !decoder_->ok())
        throw std::invalid_argument("invalid time series forecast engine");
    const auto enc_inputs = encoder_->input_info();
    const auto enc_outputs = encoder_->output_info();
    const auto dec_inputs = decoder_->input_info();
    const auto dec_outputs = decoder_->output_info();
    if (enc_inputs.size() != 2 || enc_outputs.size() != 1 || dec_inputs.size() != 3 ||
        dec_outputs.size() != 1)
        throw std::invalid_argument("invalid time series forecast engine binding count");
    check_binding(enc_inputs, "numeric", {1, kContext, kNumericFeatures}, kFloat);
    check_binding(enc_inputs, "category", {1, 1}, DType::kInt32);
    check_binding(enc_outputs, "encoder_hidden", {1, kContext, kHidden}, kFloat);
    check_binding(dec_inputs, "numeric", {1, kHorizon, kNumericFeatures}, kFloat);
    check_binding(dec_inputs, "category", {1, 1}, DType::kInt32);
    check_binding(dec_inputs, "encoder_hidden", {1, kContext, kHidden}, kFloat);
    check_binding(dec_outputs, "normalized_mean", {1, kHorizon, 1}, kFloat);
}

ForecastResult Pipeline::forecast(const ConditionalForecastRequest& request) {
    check(request.past_values, kPast, "history");
    check(request.static_real_features, 1, "static real feature");
    check_matrix(request.past_time_features, kPast, "past time features");
    check_matrix(request.future_time_features, kHorizon, "future time features");
    const auto cats = request.static_categorical_features;
    if (cats.size() != 1 || !cats.data() || cats[0] < 0 || cats[0] >= kCategories)
        throw std::invalid_argument("time series forecast requires one category in [0, 365]");
    auto category = cats[0];
    const float real = request.static_real_features[0];

    ObservationMask observed;
    observed.fill(1.F);
    if (!request.observed_mask.empty()) {
        check(request.observed_mask, kPast, "observed mask");
        for (int i = 0; i < kPast; ++i) {
            const float flag = request.observed_mask[i];
            if ((flag != 0.F && flag != 1.F) || (flag == 0.F && request.past_values[i] != 0.F))
                throw std::invalid_argument(
                    "missing observations require a binary mask and zero fill");
            observed[i] = flag;
        }
    }
    History raw;
    std::copy_n(request.past_values.data(), kPast, raw.begin());
    const auto normalized = normalize(raw, observed);
    const float log_scale = checked_float(std::log(normalized.scale));
    std::array<float, kPast + kHorizon> history{};
    std::copy(normalized.values.begin(), normalized.values.end(), history.begin());
    std::array<float, kContext * kNumericFeatures> enc_rows{};
    for (int i = 0; i < kContext; ++i) {
        const int index = kPast - kContext + i;
        make_row(enc_rows.data() + i * kNumericFeatures, history.data(), index, real, log_scale,
                 request.past_time_features.values.data() + index * kTimeFeatures);
    }

    const Shape category_shape{1, 1};
    const Shape memory_shape{1, kContext, kHidden};
    const Shape decoder_shape{1, kHorizon, kNumericFeatures};
    const Shape mean_shape{1, kHorizon, 1};
    const std::lock_guard lock(mutex_);
    const auto encoded =
        encoder_->forward({{"numeric", tensor(enc_rows.data(), {1, kContext, kNumericFeatures})},
                           {"category", tensor(&category, category_shape, DType::kInt32)}});
    const auto* encoded_data = output(encoded, "encoder_hidden", memory_shape);
    std::array<float, kContext * kHidden> memory;
    std::copy_n(encoded_data, memory.size(), memory.begin());

    ForecastResult result;
    result.shape = {kHorizon};
    result.values.reserve(kHorizon);
    std::array<float, kHorizon * kNumericFeatures> dec_rows{};
    for (int step = 0; step < kHorizon; ++step) {
        make_row(dec_rows.data() + step * kNumericFeatures, history.data(), kPast + step, real,
                 log_scale, request.future_time_features.values.data() + step * kTimeFeatures);
        const auto decoded =
            decoder_->forward({{"numeric", tensor(dec_rows.data(), decoder_shape)},
                               {"category", tensor(&category, category_shape, DType::kInt32)},
                               {"encoder_hidden", tensor(memory.data(), memory_shape)}});
        const float mean = output(decoded, "normalized_mean", mean_shape)[step];
        history[kPast + step] = mean;
        result.values.push_back(checked_float(mean * normalized.scale));
    }
    return result;
}

} // namespace trtmc::time_series_transformer
