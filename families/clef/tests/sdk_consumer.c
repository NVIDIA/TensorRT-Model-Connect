/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/clef/tests/sdk_consumer.h"

#include <string.h>
#include <trtmc/trtmc.h>

static trtmc_string_view str(const char* s) {
    return (trtmc_string_view){s, strlen(s)};
}

int check_clef_c(const char* path, const char* root,
                 const trtmc_visual_decision_record_request_v1* cases, size_t count, void* data,
                 clef_check_view check) {
    const trtmc_core_api_v1* api = NULL;
    trtmc_model* model = NULL;
    trtmc_error* error = NULL;
    trtmc_result* result = NULL;
    trtmc_load_options_v1 load = {0};
    load.struct_size = sizeof(load);
    load.runtime_root = str(root);
    if (!count || trtmc_get_api(1, 0, &api) != TRTMC_OK || !api ||
        api->header.byte_size < sizeof(*api))
        return 0;
    int ok = 0;
    if (api->model_load(str(path), &load, &model, &error) != TRTMC_OK)
        goto end;
    for (size_t i = 0; i < count; ++i) {
        const trtmc_api_header* table = NULL;
        const int visual = cases[i].image_count || cases[i].video_count;
        const char* id = visual ? TRTMC_TASK_VISUAL_DECISION_RECORD_TO_SCORED_ANSWERS
                                : TRTMC_TASK_DECISION_RECORD_TO_SCORED_ANSWERS;
        if (api->model_get_task_api(model, str(id), 1, 0, &table, &error) != TRTMC_OK || !table ||
            table->major != 1 || table->minor != 0)
            goto end;
        const trtmc_config_entry_v1 limit = {{"max_state_tokens", 16},
                                             {TRTMC_CONFIG_I64, {.i64 = -1}}};
        const trtmc_config_view_v1 config = {&limit, 1};
        trtmc_status(TRTMC_CALL * get_view)(const trtmc_result*, trtmc_scored_decision_view_v1*,
                                            trtmc_error**);
        if (visual) {
            const trtmc_visual_decision_record_to_scored_answers_api_v1* task = (const void*)table;
            if (table->byte_size < sizeof(*task) ||
                task->run(model, &cases[i], &config, &result, &error) != TRTMC_OK)
                goto end;
            get_view = task->result_view;
        } else {
            const trtmc_decision_record_to_scored_answers_api_v1* task = (const void*)table;
            const trtmc_decision_record_request_v1 record = {cases[i].document};
            if (table->byte_size < sizeof(*task))
                goto end;
            if (i == 0) {
                const trtmc_decision_record_request_v1 malformed = {{"{", 1}};
                if (task->run(model, &malformed, &config, &result, &error) !=
                        TRTMC_INVALID_ARGUMENT ||
                    result || !error)
                    goto end;
                api->error_release(error);
                error = NULL;
            }
            if (task->run(model, &record, &config, &result, &error) != TRTMC_OK)
                goto end;
            get_view = task->result_view;
        }
        if (i + 1 == count) {
            api->model_release(model);
            model = NULL;
        }
        trtmc_scored_decision_view_v1 view = {0};
        if (!result || get_view(result, &view, &error) != TRTMC_OK || !check(data, i, id, &view))
            goto end;
        api->result_release(result);
        result = NULL;
    }
    ok = 1;
end:
    if (result)
        api->result_release(result);
    if (error)
        api->error_release(error);
    if (model)
        api->model_release(model);
    return ok;
}
