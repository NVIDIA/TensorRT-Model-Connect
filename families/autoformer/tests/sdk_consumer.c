/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "sdk_fixture.h"

#include <string.h>
#include <trtmc/trtmc.h>

static trtmc_string_view text(const char* value) {
    const trtmc_string_view result = {value, strlen(value)};
    return result;
}

int main(int argc, char** argv) {
    float history[HISTORY], expected[HORIZON];
    uint8_t observed[HISTORY];
    int64_t controls[3];
    if (argc != 9 || !fixture(argv, history, observed, expected, controls))
        return 2;

    const trtmc_core_api_v1* core = NULL;
    if (trtmc_get_api(1, 0, &core) != TRTMC_OK || !core)
        return 1;
    trtmc_model* model = NULL;
    trtmc_result* result = NULL;
    trtmc_error* error = NULL;
    const trtmc_api_header* header = NULL;
    trtmc_load_options_v1 options = {0};
    options.struct_size = sizeof(options);
    options.runtime_root = text(argv[2]);
    int status = 1;

    if (core->model_load(text(argv[1]), &options, &model, &error) != TRTMC_OK ||
        core->model_get_task_api(model, text(TRTMC_TASK_SERIES_TO_POINT_FORECAST), 1, 0, &header,
                                 &error) != TRTMC_OK)
        goto cleanup;
    const trtmc_series_to_point_forecast_api_v1* task =
        (const trtmc_series_to_point_forecast_api_v1*)header;
    if (!header || header->byte_size < sizeof(*task))
        goto cleanup;

    const char* keys[] = {"series_id", "last_month", "series_age"};
    trtmc_config_entry_v1 entries[3] = {0};
    for (size_t i = 0; i < 3; ++i) {
        entries[i].name = text(keys[i]);
        entries[i].value.kind = TRTMC_CONFIG_I64;
        entries[i].value.as.i64 = controls[i];
    }
    const trtmc_config_view_v1 config = {entries, 3};
    const trtmc_series_request_v1 request = {
        {history, HISTORY, HISTORY, 1},
        observed,
        HISTORY,
    };
    trtmc_point_forecast_view_v1 output = {0};
    if (task->run(model, &request, &config, &result, &error) != TRTMC_OK ||
        task->result_view(result, &output, &error) != TRTMC_OK || output.values.rows != HORIZON ||
        output.values.columns != 1 || output.values.count != HORIZON ||
        output.axes.horizon_steps.size != HORIZON)
        goto cleanup;
    for (size_t i = 0; i < HORIZON; ++i) {
        if (output.axes.horizon_steps.data[i] != (int64_t)i + 1 ||
            output.values.data[i] != expected[i])
            goto cleanup;
    }
    status = 0;

cleanup:
    if (error) {
        const trtmc_string_view message = core->error_message(error);
        fprintf(stderr, "Autoformer C SDK: %.*s\n", (int)message.size, message.data);
        core->error_release(error);
    }
    core->result_release(result);
    core->model_release(model);
    return status;
}
