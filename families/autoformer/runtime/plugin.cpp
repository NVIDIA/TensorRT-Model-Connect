/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/autoformer/runtime/forecast_input.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/numeric.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <memory>
#include <nlohmann/json.hpp>
#include <numeric>
#include <string>
#include <utility>

namespace trtmc::autoformer {
namespace {

using internal::ConfigField;
using internal::ConfigKind;
using internal::ConfigView;
using internal::ISeriesToPointForecast;

const ConfigField fields[] = {
    {"series_id", ConfigKind::I64, {}, "Zero-based training-series category."},
    {"last_month", ConfigKind::I64, {}, "Calendar month of the final observation, from 1 to 12."},
    {"series_age",
     ConfigKind::I64,
     {},
     "Number of months from series start through the final observation."},
};

struct Dimensions {
    int64_t history;
    int64_t context;
    int64_t horizon;
    int64_t series_count;
};

std::vector<char> read_section(const BundleReader& bundle, const char* name) {
    if (bundle.find_section(name) == nullptr)
        throw std::runtime_error(std::string("Autoformer bundle is missing ") + name);
    auto bytes = bundle.read_section(name);
    if (bytes.empty())
        throw std::runtime_error(std::string("Autoformer bundle section is empty: ") + name);
    return bytes;
}

Dimensions parse_dimensions(const BundleReader& bundle) {
    const auto bytes = read_section(bundle, "runtime.json");
    const auto config = nlohmann::json::parse(bytes.begin(), bytes.end());
    const auto dimension = [&](const char* name) {
        const auto& value = config.at(name);
        // Keep metadata bounded before narrowing or allocating host buffers.
        if (!value.is_number_integer() || value < 1 || value > 4096)
            throw std::runtime_error(std::string("Invalid Autoformer dimension: ") + name);
        return value.get<int64_t>();
    };
    const Dimensions dims{dimension("history_length"), dimension("context_length"),
                          dimension("prediction_length"), dimension("series_count")};
    if (dims.context > dims.history || dimension("tensor_parallel_size") != 1)
        throw std::runtime_error("Invalid Autoformer history or parallelism");
    return dims;
}

std::int64_t require_option(ConfigView config, std::string_view name) {
    const auto value = internal::config_get<std::int64_t>(config, fields, name);
    if (!value)
        throw internal::ConfigError("Autoformer requires the Task config field " +
                                    std::string(name));
    return *value;
}

class Pipeline final : public internal::IModel, public ISeriesToPointForecast {
  public:
    Pipeline(std::unique_ptr<ITrtModule> engine, Dimensions dims)
        : engine_(std::move(engine)), dims_(dims) {
        if (!engine_ || !engine_->ok())
            throw std::runtime_error("Autoformer could not load its engine");
        check_tensor("normalized_history", DType::kFloat32, {dims_.history});
        check_tensor("calendar", DType::kFloat32, {dims_.context + dims_.horizon, 2});
        check_tensor("log_scale", DType::kFloat32, {1, 1});
        check_tensor("series_id", DType::kInt32, {1});
        check_tensor("point_forecast", DType::kFloat32, {dims_.horizon, 1}, false);
    }

    const char* task() const noexcept override { return ISeriesToPointForecast::kTask.data(); }

    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<ISeriesToPointForecast>(*this, fields)};
    }

    internal::PointForecastResult run(const internal::SeriesToPointForecastRequest& request,
                                      ConfigView config) override {
        internal::validate_config(fields, config);
        const auto category = require_option(config, "series_id");
        const auto month = require_option(config, "last_month");
        const auto age = require_option(config, "series_age");
        if (category < 0 || category >= dims_.series_count)
            throw internal::ConfigError("Autoformer series_id is outside the training embedding");

        const auto& history = request.history.past_values;
        if ((history.rows || history.columns) &&
            (history.columns != 1 || history.rows != static_cast<uint64_t>(dims_.history)))
            throw std::invalid_argument("Autoformer requires a univariate [time,1] history");
        auto input = prepare_forecast(history.values, request.history.observed, month, age,
                                      dims_.history, dims_.context, dims_.horizon);
        float log_scale = static_cast<float>(std::log(input.scale));
        auto series_id = static_cast<std::int32_t>(category);
        const TensorMap tensors{
            {"normalized_history", {input.values.data(), {dims_.history}, DType::kFloat32}},
            {"calendar",
             {input.calendar.data(), {dims_.context + dims_.horizon, 2}, DType::kFloat32}},
            {"log_scale", {&log_scale, {1, 1}, DType::kFloat32}},
            {"series_id", {&series_id, {1}, DType::kInt32}},
        };
        const auto outputs = engine_->forward(tensors);
        const auto& output = outputs.at("point_forecast");
        if (!output.data || output.dtype != DType::kFloat32 ||
            output.shape != std::vector<int64_t>{dims_.horizon, 1})
            throw std::runtime_error("Autoformer returned an invalid forecast tensor");

        internal::PointForecastResult result;
        result.values.rows = dims_.horizon;
        result.values.columns = 1;
        result.values.values.reserve(dims_.horizon);
        const auto* values = static_cast<const float*>(output.data);
        for (int64_t step = 0; step < dims_.horizon; ++step) {
            const double value = static_cast<double>(values[step]) * input.scale;
            if (!std::isfinite(value) || std::abs(value) > std::numeric_limits<float>::max())
                throw std::runtime_error("Autoformer produced an unrepresentable forecast");
            result.values.values.push_back(static_cast<float>(value));
        }
        result.axes.horizon_steps.resize(dims_.horizon);
        std::iota(result.axes.horizon_steps.begin(), result.axes.horizon_steps.end(), int64_t{1});
        return result;
    }

  private:
    void check_tensor(const char* name, DType dtype, const std::vector<int64_t>& shape,
                      bool input = true) const {
        if (!(input ? engine_->has_input(name) : engine_->has_output(name)) ||
            engine_->tensor_dtype(name) != dtype || engine_->tensor_shape(name) != shape)
            throw std::runtime_error(std::string("Invalid Autoformer engine binding: ") + name);
    }

    std::unique_ptr<ITrtModule> engine_;
    Dimensions dims_;
};

} // namespace
} // namespace trtmc::autoformer

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    using namespace trtmc::autoformer;
    if (context.kv_cache_size_bytes)
        throw std::invalid_argument("autoformer does not support --kv-cache-size");
    const auto dims = parse_dimensions(context.reader);
    const auto plan = read_section(context.reader, "engine.plan");
    auto engine =
        context.backend.create_module(plan.data(), plan.size(), trtmc::ModuleCreateOptions{});
    return new Pipeline(std::move(engine), dims);
}
