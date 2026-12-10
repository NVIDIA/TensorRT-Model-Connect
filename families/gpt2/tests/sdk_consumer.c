/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "sdk_expected.h"

#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include <trtmc/trtmc.h>

static trtmc_string_view text(const char* value) {
    return (trtmc_string_view){value, strlen(value)};
}

int main(int argc, char** argv) {
    if (argc != 7)
        return 2;
    char* end = NULL;
    errno = 0;
    const long limit = strtol(argv[4], &end, 10);
    if (errno || end == argv[4] || *end || limit <= 0 || limit > INT32_MAX)
        return 2;
    const trtmc_core_api_v1* api = NULL;
    if (trtmc_get_api(1, 0, &api) != TRTMC_OK || !api || api->header.byte_size < sizeof(*api))
        return 1;
    trtmc_load_options_v1 opts = {0};
    opts.struct_size = sizeof(opts);
    opts.runtime_root = text(argv[2]);
    trtmc_model* model = NULL;
    trtmc_error* err = NULL;
    trtmc_result* result = NULL;
    int status = 1;
    if (api->model_load(text(argv[1]), &opts, &model, &err) != TRTMC_OK)
        goto done;
    const trtmc_api_header* header = NULL;
    const trtmc_text_continuation_api_v1* task = NULL;
    if (api->model_get_task_api(model, text(TRTMC_TASK_TEXT_CONTINUATION), 1, 0, &header, &err) !=
            TRTMC_OK ||
        !header || header->byte_size < sizeof(*task))
        goto done;
    task = (const trtmc_text_continuation_api_v1*)header;
    trtmc_text_continuation_request_v1 req = {0};
    req.prefix.kind = TRTMC_TEXT_UTF8;
    req.prefix.as.text = text("");
    if (task->run(model, &req, NULL, &result, &err) != TRTMC_INVALID_ARGUMENT || result)
        goto done;
    api->error_release(err);
    err = NULL;
    req.prefix.as.text = text(argv[3]);
    trtmc_config_entry_v1 option = {0};
    option.name = text("max_new_tokens");
    option.value.kind = TRTMC_CONFIG_I64;
    option.value.as.i64 = limit;
    const trtmc_config_view_v1 config = {&option, 1};
    if (task->run(model, &req, &config, &result, &err) != TRTMC_OK)
        goto done;
    api->model_release(model);
    model = NULL;
    trtmc_text_result_view_v1 view = {0};
    if (task->result_view(result, &view, &err) != TRTMC_OK || view.token_ids.size > (size_t)limit ||
        !view.token_ids.data || !view.text.data)
        goto done;
    if (gpt2_matches_file(argv[5], view.token_ids.data,
                          (size_t)view.token_ids.size * sizeof(int32_t)) &&
        gpt2_matches_file(argv[6], view.text.data, (size_t)view.text.size))
        status = 0;
done:
    if (err) {
        trtmc_string_view message = api->error_message(err);
        if (message.size)
            fwrite(message.data, 1, (size_t)message.size, stderr);
        fputc('\n', stderr);
    }
    api->error_release(err);
    api->result_release(result);
    api->model_release(model);
    return status;
}
