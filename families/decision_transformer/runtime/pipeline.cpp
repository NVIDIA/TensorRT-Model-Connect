/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/decision_transformer/runtime/pipeline.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace trtmc::decision_transformer {
Pipeline::Pipeline(std::unique_ptr<ITrtModule> engine, RuntimeConfig config)
    : engine_(std::move(engine)), config_(config) {
    if (!engine_ || !engine_->ok() || config_.context_length <= 0 || config_.state_dim <= 0 ||
        config_.action_dim <= 0 || config_.max_ep_len <= 0)
        throw std::invalid_argument(
            "decision_transformer requires an engine and positive dimensions");
    auto input = [&](const char* name, const std::vector<int64_t>& shape, DType dtype) {
        if (!engine_->has_input(name) || engine_->tensor_shape(name) != shape ||
            engine_->tensor_dtype(name) != dtype)
            throw std::invalid_argument(
                "decision_transformer engine disagrees with runtime profile");
    };
    input("states", {1, config_.context_length, config_.state_dim}, DType::kFloat32);
    input("actions", {1, config_.context_length, config_.action_dim}, DType::kFloat32);
    input("returns_to_go", {1, config_.context_length, 1}, DType::kFloat32);
    input("timesteps", {1, config_.context_length}, DType::kInt32);
    input("attention_mask", {1, config_.context_length}, DType::kInt32);
}
std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::ITrajectoryToControlPredictions>(*this)};
}
internal::TrajectoryControlPredictionsResult
Pipeline::run(const internal::TrajectoryToControlPredictionsRequest& request,
              internal::ConfigView config) {
    internal::validate_config({}, config);
    const auto rows = request.states.rows;
    if (rows == 0 || rows > static_cast<uint64_t>(config_.context_length) ||
        request.states.columns != static_cast<uint64_t>(config_.state_dim) ||
        request.actions.rows != rows ||
        request.actions.columns != static_cast<uint64_t>(config_.action_dim) ||
        request.returns_to_go.rows != rows || request.returns_to_go.columns != 1 ||
        request.timesteps.size() != rows ||
        (!request.attention_mask.empty() && request.attention_mask.size() != rows))
        throw std::invalid_argument(
            "decision_transformer trajectory dimensions do not match its profile");
    for (const auto* matrix : {&request.states, &request.actions, &request.returns_to_go}) {
        if (matrix->values.size() != matrix->rows * matrix->columns)
            throw std::invalid_argument(
                "decision_transformer matrix storage does not match its shape");
        for (const auto value : matrix->values)
            if (!std::isfinite(value))
                throw std::invalid_argument("decision_transformer inputs must be finite");
    }
    bool valid_row = request.attention_mask.empty();
    for (const auto value : request.attention_mask) {
        if (value > 1)
            throw std::invalid_argument("decision_transformer mask must be binary");
        valid_row |= value == 1;
    }
    if (!valid_row)
        throw std::invalid_argument("decision_transformer requires an unmasked trajectory row");
    for (const auto value : request.timesteps)
        if (value < 0 || value >= config_.max_ep_len)
            throw std::invalid_argument(
                "decision_transformer timestep is outside its embedding table");
    const auto context = static_cast<size_t>(config_.context_length);
    const auto offset = context - rows;
    auto pad = [&](const internal::FloatMatrixView& matrix) {
        std::vector<float> data(context * matrix.columns, 0);
        std::copy(matrix.values.begin(), matrix.values.end(),
                  data.begin() + offset * matrix.columns);
        return data;
    };
    auto states = pad(request.states), actions = pad(request.actions),
         returns = pad(request.returns_to_go);
    std::vector<int32_t> times(context, 0), mask(context, 0);
    for (size_t row = 0; row < rows; ++row) {
        times[offset + row] = static_cast<int32_t>(request.timesteps[row]);
        mask[offset + row] = request.attention_mask.empty() ? 1 : request.attention_mask[row];
    }
    const auto steps = config_.context_length;
    const auto outputs = engine_->forward(
        {{"states", {states.data(), {1, steps, config_.state_dim}, DType::kFloat32}},
         {"actions", {actions.data(), {1, steps, config_.action_dim}, DType::kFloat32}},
         {"returns_to_go", {returns.data(), {1, steps, 1}, DType::kFloat32}},
         {"timesteps", {times.data(), {1, steps}, DType::kInt32}},
         {"attention_mask", {mask.data(), {1, steps}, DType::kInt32}}});
    auto head = [&](const char* name, size_t columns) {
        const auto found = outputs.find(name);
        if (found == outputs.end() || !found->second.data ||
            found->second.dtype != DType::kFloat32 ||
            found->second.shape != std::vector<int64_t>{1, steps, static_cast<int64_t>(columns)})
            throw std::runtime_error("decision_transformer invalid prediction head: " +
                                     std::string(name));
        const auto* data = static_cast<const float*>(found->second.data);
        internal::FloatMatrix result{
            {data + offset * columns, data + context * columns}, rows, columns};
        for (const auto value : result.values)
            if (!std::isfinite(value))
                throw std::runtime_error("decision_transformer predictions must be finite");
        return result;
    };
    return {head("state_predictions", config_.state_dim),
            head("action_predictions", config_.action_dim), head("return_predictions", 1)};
}
} // namespace trtmc::decision_transformer
