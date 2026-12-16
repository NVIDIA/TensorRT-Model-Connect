/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <trtmc/trtmc.h>

static trtmc_string_view text(const char* s) {
    return (trtmc_string_view){s, strlen(s)};
}

int main(int argc, char** argv) {
    if (argc != 5) {
        fprintf(stderr, "usage: test_falcon_h1_sdk_c BUNDLE RUNTIME_ROOT SOURCE MAX_NEW_TOKENS\n");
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
    const trtmc_text_continuation_api_v1* task = NULL;
    if (core->model_get_task_api(model, text(TRTMC_TASK_TEXT_CONTINUATION), 1, 0, &h, &error) !=
            TRTMC_OK ||
        !h || h->major != 1 || h->minor != 0 || h->byte_size < sizeof(*task))
        goto done;
    task = (const trtmc_text_continuation_api_v1*)h;
    trtmc_text_continuation_request_v1 req = {0};
    req.prefix.kind = TRTMC_TEXT_UTF8;
    req.prefix.as.text = text(argv[3]);
    trtmc_config_entry_v1 field = {0};
    field.name = text("top_k");
    field.value.kind = TRTMC_CONFIG_I64;
    field.value.as.i64 = 2;
    const trtmc_config_view_v1 config = {&field, 1};
    if (task->run(model, &req, &config, &result, &error) != TRTMC_INVALID_CONFIG || result)
        goto done;
    core->error_release(error);
    error = NULL;
    field.name = text("max_new_tokens");
    field.value.as.i64 = limit;
    static char oversized[256 * 1024 + 1];
    memset(oversized, 'x', sizeof(oversized));
    trtmc_text_continuation_request_v1 large = {0};
    large.prefix.kind = TRTMC_TEXT_UTF8;
    large.prefix.as.text = (trtmc_string_view){oversized, sizeof(oversized)};
    if (task->run(model, &large, &config, &result, &error) != TRTMC_INVALID_ARGUMENT || result)
        goto done;
    core->error_release(error);
    error = NULL;
    if (task->run(model, &req, &config, &result, &error) != TRTMC_OK)
        goto done;
    core->model_release(model);
    model = NULL;
    trtmc_text_result_view_v1 view = {0};
    if (task->result_view(result, &view, &error) != TRTMC_OK)
        goto done;
    if ((view.token_ids.size && !view.token_ids.data) || (view.text.size && !view.text.data))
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
