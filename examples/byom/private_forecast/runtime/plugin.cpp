/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "trtmc/internal/model.h"
#include "trtmc/internal/numeric.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace byom::private_forecast {
namespace {

constexpr std::int64_t kContextLength = 4;
constexpr std::int64_t kPredictionLength = 3;

class Pipeline final : public trtmc::internal::IModel,
                       public trtmc::internal::ISeriesToPointForecast {
  public:
    explicit Pipeline(std::unique_ptr<trtmc::ITrtModule> engine) : engine_(std::move(engine)) {
        if (!engine_ || !engine_->ok())
            throw std::runtime_error("private_forecast failed to initialize TensorRT engine");
        const auto inputs = engine_->input_info();
        const auto outputs = engine_->output_info();
        if (inputs.size() != 1 || outputs.size() != 1 || inputs[0].name != "history" ||
            !inputs[0].is_input || engine_->input_is_dynamic("history") ||
            inputs[0].dtype != trtmc::DType::kFloat32 ||
            inputs[0].shape != std::vector<std::int64_t>{1, kContextLength} ||
            outputs[0].name != "forecast" || outputs[0].is_input ||
            outputs[0].dtype != trtmc::DType::kFloat32 ||
            outputs[0].shape != std::vector<std::int64_t>{1, kPredictionLength}) {
            throw std::runtime_error("private_forecast engine bindings must be "
                                     "FP32 history[1,4] -> forecast[1,3]");
        }
    }

    const char* task() const noexcept override {
        return trtmc::internal::ISeriesToPointForecast::kTask.data();
    }

    std::vector<trtmc::internal::TaskInstance> task_bindings() override {
        return {trtmc::internal::bind<trtmc::internal::ISeriesToPointForecast>(*this)};
    }

    trtmc::internal::PointForecastResult
    run(const trtmc::internal::SeriesToPointForecastRequest& request,
        trtmc::internal::ConfigView config) override {
        trtmc::internal::validate_config({}, config);

        const auto& history = request.history.past_values;
        if ((history.rows != 0 || history.columns != 0) &&
            (history.rows != kContextLength || history.columns != 1)) {
            throw std::invalid_argument("private_forecast requires history shape [4, 1]");
        }
        if (history.values.size() != kContextLength)
            throw std::invalid_argument("private_forecast requires exactly 4 float32 inputs");
        if (!request.history.observed.empty() &&
            (request.history.observed.size() != kContextLength ||
             !std::all_of(request.history.observed.begin(), request.history.observed.end(),
                          [](std::uint8_t flag) { return flag == 1U; }))) {
            throw std::invalid_argument("private_forecast requires all history entries observed");
        }

        std::array<float, kContextLength> input_buffer{};
        for (std::size_t i = 0; i < kContextLength; ++i) {
            if (!std::isfinite(history.values[i]))
                throw std::invalid_argument("private_forecast history contains non-finite values");
            input_buffer[i] = history.values[i];
        }

        const auto outputs = engine_->forward(
            {{"history", {input_buffer.data(), {1, kContextLength}, trtmc::DType::kFloat32}}});
        const auto found = outputs.find("forecast");
        if (found == outputs.end() || found->second.data == nullptr ||
            found->second.dtype != trtmc::DType::kFloat32 ||
            found->second.shape != std::vector<std::int64_t>{1, kPredictionLength}) {
            throw std::runtime_error("private_forecast engine returned an invalid forecast tensor");
        }

        const auto* raw = static_cast<const float*>(found->second.data);
        trtmc::internal::PointForecastResult result;
        result.values.rows = kPredictionLength;
        result.values.columns = 1;
        result.values.values.assign(raw, raw + kPredictionLength);
        if (!std::all_of(result.values.values.begin(), result.values.values.end(),
                         [](float value) { return std::isfinite(value); })) {
            throw std::runtime_error("private_forecast produced a non-finite forecast value");
        }
        result.axes.horizon_steps = {1, 2, 3};
        return result;
    }

  private:
    std::unique_ptr<trtmc::ITrtModule> engine_;
};

} // namespace
} // namespace byom::private_forecast

TRTMC_DECLARE_EXTERNAL_FAMILY("private_forecast")

extern "C" TRTMC_FAMILY_EXPORT trtmc::ITask*
trtmc_create_family(const trtmc::FamilyContext& context) {
    const auto& info = context.reader.info();
    if (info.family != "private_forecast")
        throw std::invalid_argument("private_forecast plugin received unexpected bundle family");
    if (info.task != trtmc::internal::ISeriesToPointForecast::kTask) {
        throw trtmc::internal::UnsupportedTask(
            "private_forecast only supports task 'series_to_point_forecast'");
    }
    if (info.backend != "trt" || context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("private_forecast requires trt backend without KV cache");
    if (context.reader.find_section("engine.plan") == nullptr)
        throw std::invalid_argument("private_forecast bundle is missing required engine.plan");
    const auto plan = context.reader.read_section("engine.plan");
    if (plan.empty())
        throw std::invalid_argument("private_forecast engine.plan section is empty");
    auto engine =
        context.backend.create_module(plan.data(), plan.size(), trtmc::ModuleCreateOptions{});
    return new byom::private_forecast::Pipeline(std::move(engine));
}
