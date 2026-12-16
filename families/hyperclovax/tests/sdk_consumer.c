/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <trtmc/trtmc.h>

static trtmc_string_view text(const char* s) {
    return (trtmc_string_view){s, strlen(s)};
}

static int parse_i32(const char* value, int32_t* output) {
    char* end;
    errno = 0;
    const intmax_t number = strtoimax(value, &end, 10);
    if (errno == ERANGE || end == value || *end || number < INT32_MIN || number > INT32_MAX)
        return 0;
    *output = (int32_t)number;
    return 1;
}

int main(int argc, char** argv) {
    const int prepared = argc > 1 && strcmp(argv[1], "--ids") == 0;
    if (argc < 5 || (!prepared && argc != 5)) {
        fprintf(
            stderr,
            "usage: test_hyperclovax_sdk_c BUNDLE RUNTIME_ROOT SOURCE MAX_NEW_TOKENS\n"
            "       test_hyperclovax_sdk_c --ids BUNDLE RUNTIME_ROOT MAX_NEW_TOKENS [ID ...]\n");
        return 2;
    }
    int32_t limit;
    if (!parse_i32(argv[4], &limit))
        return 2;
    const trtmc_core_api_v1* core = NULL;
    if (trtmc_get_api(1, 0, &core) != TRTMC_OK || !core || core->header.major != 1 ||
        core->header.minor != 0 || core->header.byte_size < sizeof(*core))
        return 1;
    int status = 1;
    trtmc_model* model = NULL;
    trtmc_error* error = NULL;
    trtmc_result* result = NULL;
    int32_t* ids = NULL;
    trtmc_load_options_v1 opts = {0};
    opts.struct_size = sizeof(opts);
    opts.runtime_root = text(argv[prepared ? 3 : 2]);
    if (core->model_load(text(argv[prepared ? 2 : 1]), &opts, &model, &error) != TRTMC_OK)
        goto done;
    const trtmc_api_header* h = NULL;
    const trtmc_text_continuation_api_v1* task = NULL;
    if (core->model_get_task_api(model, text(TRTMC_TASK_TEXT_CONTINUATION), 1, 0, &h, &error) !=
            TRTMC_OK ||
        !h || h->major != 1 || h->minor != 0 || h->byte_size < sizeof(*task))
        goto done;
    task = (const trtmc_text_continuation_api_v1*)h;
    trtmc_text_continuation_request_v1 req = {0};
    if (prepared) {
        const size_t count = (size_t)(argc - 5);
        if (count) {
            ids = calloc(count, sizeof(*ids));
            if (!ids)
                goto done;
        }
        for (size_t i = 0; i < count; ++i) {
            if (!parse_i32(argv[5 + i], &ids[i])) {
                status = 2;
                goto done;
            }
        }
        req.prefix.kind = TRTMC_TEXT_TOKEN_IDS;
        req.prefix.as.token_ids = (trtmc_i32_view){ids, count};
    } else {
        req.prefix.kind = TRTMC_TEXT_UTF8;
        req.prefix.as.text = text(argv[3]);
    }
    trtmc_config_entry_v1 field = {0};
    field.name = text("top_k");
    field.value.kind = TRTMC_CONFIG_I64;
    field.value.as.i64 = 2;
    const trtmc_config_view_v1 config = {&field, 1};
    if (task->run(model, &req, &config, &result, &error) != TRTMC_INVALID_CONFIG || result ||
        !error)
        goto done;
    core->error_release(error);
    error = NULL;
    field.name = text("max_new_tokens");
    field.value.as.i64 = limit;
    if (prepared && req.prefix.as.token_ids.size >= 2) {
        const int32_t invalid_ids[] = {-1, 0};
        trtmc_text_continuation_request_v1 invalid = req;
        invalid.prefix.as.token_ids = (trtmc_i32_view){invalid_ids, 2};
        if (task->run(model, &invalid, &config, &result, &error) != TRTMC_INVALID_ARGUMENT ||
            result || !error)
            goto done;
        core->error_release(error);
        error = NULL;
    }
    if (task->run(model, &req, &config, &result, &error) != TRTMC_OK)
        goto done;
    free(ids);
    ids = NULL;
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
    free(ids);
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
