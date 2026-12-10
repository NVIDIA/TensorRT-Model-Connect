/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "trtmc/trtmc.h"

#include <stdio.h>
#include <string.h>

static trtmc_string_view text(const char* value) {
    return (trtmc_string_view){value, strlen(value)};
}

/* Return an owning result after releasing the model. The caller releases the result. */
int laya_c_decide(const trtmc_core_api_v1* core, const char* bundle, const char* root,
                  trtmc_string_view document, trtmc_result** result,
                  trtmc_scored_decision_view_v1* view) {
    trtmc_load_options_v1 options = {.struct_size = sizeof(options), .runtime_root = text(root)};
    trtmc_model* model = NULL;
    trtmc_error* error = NULL;
    const trtmc_api_header* table = NULL;
    uint64_t count = 0;
    int success = 0;
    *result = NULL;
    if (core->model_load(text(bundle), &options, &model, &error) != TRTMC_OK ||
        core->model_task_count(model, &count, &error) != TRTMC_OK || count != 1 ||
        core->model_get_task_api(model, text(TRTMC_TASK_VISUAL_DECISION_RECORD_TO_SCORED_ANSWERS),
                                 1, 0, &table, &error) != TRTMC_UNSUPPORTED ||
        table)
        goto done;
    core->error_release(error);
    error = NULL;
    if (core->model_get_task_api(model, text(TRTMC_TASK_DECISION_RECORD_TO_SCORED_ANSWERS), 1, 0,
                                 &table, &error) != TRTMC_OK ||
        !table || table->major != 1 || table->minor != 0 ||
        table->byte_size < sizeof(trtmc_decision_record_to_scored_answers_api_v1))
        goto done;
    const trtmc_decision_record_to_scored_answers_api_v1* task =
        (const trtmc_decision_record_to_scored_answers_api_v1*)table;
    const trtmc_decision_record_request_v1 request = {document};
    const trtmc_config_entry_v1 entry = {text("max_state_tokens"),
                                         {.kind = TRTMC_CONFIG_I64, .as.i64 = 5}};
    const trtmc_config_view_v1 config = {&entry, 1};
    if (task->run(model, &request, &config, result, &error) != TRTMC_INVALID_CONFIG || *result)
        goto done;
    core->error_release(error);
    error = NULL;
    const char* invalid[] = {"{",
                             "{\"state\":\"s\",\"questions\":{\"q\":{\"type\":\"choice\","
                             "\"instructions\":\"pick\",\"criteria\":[42]}}}",
                             "{\"state\":\"s\",\"questions\":{\"q\":{\"type\":\"choice\","
                             "\"instructions\":\"pick\",\"criteria\":[null]}}}"};
    for (size_t i = 0; i < sizeof(invalid) / sizeof(invalid[0]); ++i) {
        const trtmc_decision_record_request_v1 malformed = {text(invalid[i])};
        if (task->run(model, &malformed, NULL, result, &error) != TRTMC_INVALID_ARGUMENT || *result)
            goto done;
        core->error_release(error);
        error = NULL;
    }
    if (task->run(model, &request, NULL, result, &error) != TRTMC_OK || !*result)
        goto done;
    core->model_release(model);
    model = NULL;
    success = task->result_view(*result, view, &error) == TRTMC_OK;
done:
    if (error) {
        const trtmc_string_view detail = core->error_message(error);
        fwrite(detail.data, 1, (size_t)detail.size, stderr);
        fputc('\n', stderr);
    }
    core->error_release(error);
    core->model_release(model);
    return success;
}
