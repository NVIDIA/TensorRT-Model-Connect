/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "forecast_c.h"

#include <string.h>
static trtmc_string_view text(const char* s) {
    return (trtmc_string_view){s, strlen(s)};
}
int check_informer_c(const char* path, const char* root, const InformerForecastCase* cases,
                     size_t count) {
    const trtmc_core_api_v1* core = NULL;
    if (trtmc_get_api(1, 0, &core) != TRTMC_OK || !core || core->header.byte_size < sizeof(*core))
        return 0;
    int ok = 0;
    trtmc_model* model = NULL;
    trtmc_result* result = NULL;
    trtmc_error* error = NULL;
    trtmc_load_options_v1 options = {0};
    options.struct_size = sizeof(options);
    options.runtime_root = text(root);
    const trtmc_api_header* table = NULL;
    const trtmc_series_and_covariates_to_point_forecast_api_v1* task = NULL;
    if (core->model_load(text(path), &options, &model, &error) != TRTMC_OK ||
        core->model_get_task_api(model, text(TRTMC_TASK_SERIES_AND_COVARIATES_TO_POINT_FORECAST), 1,
                                 0, &table, &error) != TRTMC_OK ||
        !table || table->major != 1 || table->minor != 0 || table->byte_size < sizeof(*task))
        goto done;
    task = (const trtmc_series_and_covariates_to_point_forecast_api_v1*)table;
    for (size_t i = 0; i < count; ++i) {
        if (task->run(model, &cases[i].request, NULL, &result, &error) != TRTMC_OK)
            goto done;
        if (i + 1 == count) {
            core->model_release(model);
            model = NULL;
        }
        trtmc_point_forecast_view_v1 view = {0};
        if (task->result_view(result, &view, &error) != TRTMC_OK || view.values.rows != 24 ||
            view.values.columns != 1 || view.values.count != 24 || !view.values.data ||
            view.axes.horizon_steps.size != 24 || !view.axes.horizon_steps.data ||
            memcmp(view.values.data, cases[i].expected, 24 * sizeof(float)))
            goto done;
        for (int step = 0; step < 24; ++step)
            if (view.axes.horizon_steps.data[step] != step + 1)
                goto done;
        core->result_release(result);
        result = NULL;
    }
    ok = count > 0;
done:
    core->result_release(result);
    core->model_release(model);
    core->error_release(error);
    return ok;
}
