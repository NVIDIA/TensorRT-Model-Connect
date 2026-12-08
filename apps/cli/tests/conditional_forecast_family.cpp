/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "trtmc/runtime/family_factory.h"
namespace {
class Fixture final : public trtmc::IConditionalTimeSeriesForecast {
  public:
    trtmc::ForecastResult forecast(const trtmc::ConditionalForecastRequest& request) override {
        std::vector<float> values{static_cast<float>(request.past_time_features.rows),
                                  static_cast<float>(request.past_time_features.columns),
                                  static_cast<float>(request.future_time_features.rows),
                                  static_cast<float>(request.future_time_features.columns)};
        for (const auto span :
             {request.past_values, request.observed_mask, request.past_time_features.values,
              request.future_time_features.values, request.static_real_features})
            for (const auto value : span)
                values.push_back(value);
        for (const auto value : request.static_categorical_features)
            values.push_back(static_cast<float>(value));
        const auto count = static_cast<std::int64_t>(values.size());
        return {std::move(values), {count}};
    }
};
} // namespace
extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext&) {
    return new Fixture;
}
