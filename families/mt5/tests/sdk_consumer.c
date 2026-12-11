/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <trtmc/text.h>
#include <trtmc/trtmc.h>

static trtmc_string_view text(const char* s) {
    return (trtmc_string_view){s, strlen(s)};
}

int main(int argc, char** argv) {
    if (argc != 5 && argc != 6) {
        fprintf(stderr,
                "usage: mt5_sdk_c BUNDLE RUNTIME_ROOT SOURCE MAX_NEW_TOKENS [REJECTED_SOURCE]\n");
        return 2;
    }
    char* end;
    const long limit = strtol(argv[4], &end, 10);
    if (end == argv[4] || *end || limit < 1 || limit > INT32_MAX)
        return 2;
    const trtmc_core_api_v1* core = NULL;
    if (trtmc_get_api(1, 0, &core) != TRTMC_OK || !core || core->header.major != 1 ||
        core->header.minor != 0 || core->header.byte_size < sizeof(*core))
        return 1;
    int status = 1;
    trtmc_model* model = NULL;
    trtmc_error* error = NULL;
    trtmc_result* result = NULL;
    trtmc_load_options_v1 opts = {0};
    opts.struct_size = sizeof(opts);
    opts.runtime_root = text(argv[2]);
    if (core->model_load(text(argv[1]), &opts, &model, &error) != TRTMC_OK)
        goto done;
    const trtmc_api_header* h = NULL;
    const trtmc_conditional_text_generation_api_v1* task = NULL;
    if (core->model_get_task_api(model, text(TRTMC_TASK_CONDITIONAL_TEXT_GENERATION), 1, 0, &h,
                                 &error) != TRTMC_OK ||
        !h || h->major != 1 || h->minor != 0 || h->byte_size < sizeof(*task))
        goto done;
    task = (const trtmc_conditional_text_generation_api_v1*)h;
    trtmc_conditional_text_generation_request_v1 req = {0};
    req.source.kind = TRTMC_TEXT_UTF8;
    req.source.as.text = text(argv[3]);
    trtmc_config_entry_v1 fields[2] = {0};
    fields[0].name = text("top_k");
    fields[0].value.kind = TRTMC_CONFIG_I64;
    fields[0].value.as.i64 = 2;
    trtmc_config_view_v1 config = {fields, 1};
    if (task->run(model, &req, &config, &result, &error) != TRTMC_INVALID_CONFIG || result)
        goto done;
    core->error_release(error);
    error = NULL;
    fields[0].name = text("max_new_tokens");
    fields[0].value.as.i64 = limit;
    if (argc == 6) {
        fields[1].name = text("use_chat_template");
        fields[1].value.kind = TRTMC_CONFIG_BOOL;
        fields[1].value.as.boolean = 1;
        config.count = 2;
        if (task->run(model, &req, &config, &result, &error) != TRTMC_INVALID_CONFIG || result)
            goto done;
        core->error_release(error);
        error = NULL;
        fields[1].value.as.boolean = 0;
        req.source.as.text = text(argv[5]);
        if (task->run(model, &req, &config, &result, &error) != TRTMC_INVALID_CONFIG || result)
            goto done;
        core->error_release(error);
        error = NULL;
        req.source.as.text = text(argv[3]);
    }
    if (task->run(model, &req, &config, &result, &error) != TRTMC_OK)
        goto done;
    core->model_release(model);
    model = NULL;
    trtmc_text_result_view_v1 view = {0};
    if (task->result_view(result, &view, &error) != TRTMC_OK)
        goto done;
    for (uint64_t i = 0; i < view.token_ids.size; ++i)
        printf("%s%" PRId32, i ? " " : "", view.token_ids.data[i]);
    putchar('\n');
    if (view.text.size)
        fwrite(view.text.data, 1, (size_t)view.text.size, stdout);
    status = ferror(stdout) ? 1 : 0;
done:
    if (error) {
        trtmc_string_view message = core->error_message(error);
        if (message.size)
            fwrite(message.data, 1, (size_t)message.size, stderr);
        fputc('\n', stderr);
    }
    core->error_release(error);
    core->result_release(result);
    core->model_release(model);
    return status;
}
