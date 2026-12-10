/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "sdk_fixture.h"

#include <iostream>
#include <trtmc/numeric.hpp>

int main(int argc, char** argv) {
    float history[HISTORY], expected[HORIZON];
    uint8_t observed[HISTORY];
    int64_t controls[3];
    if (argc != 9 || !fixture(argv, history, observed, expected, controls))
        return 2;
    try {
        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        auto model = trtmc::Model::load(argv[1], options);
        const auto task = model.task<trtmc::SeriesToPointForecast>();
        const auto fields = task.config_fields();
        if (fields.size() != 3 || fields[0].name != "series_id" || fields[1].name != "last_month" ||
            fields[2].name != "series_age")
            throw std::runtime_error("Autoformer forecast controls are not discoverable");
        const trtmc::SeriesToPointForecastRequest request{
            {{history, HISTORY, 1}, {observed, HISTORY}}};
        try {
            task.run(request);
            throw std::runtime_error("Autoformer accepted a request without its required controls");
        } catch (const trtmc::Error& error) {
            if (error.code() != TRTMC_INVALID_CONFIG)
                throw;
        }
        const auto result = task.run(
            request,
            {{"series_id", controls[0]}, {"last_month", controls[1]}, {"series_age", controls[2]}});
        const auto output = result.view();
        if (output.values.rows != HORIZON || output.values.columns != 1 ||
            output.values.count != HORIZON || output.axes.horizon_steps.size != HORIZON)
            throw std::runtime_error("Unexpected Autoformer result shape");
        for (size_t i = 0; i < HORIZON; ++i) {
            if (output.axes.horizon_steps.data[i] != static_cast<int64_t>(i) + 1 ||
                output.values.data[i] != expected[i])
                throw std::runtime_error("Autoformer C++ SDK forecast differs from the CLI");
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
