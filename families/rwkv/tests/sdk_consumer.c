/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/* Exercise both input representations using only the public C API. */
#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <trtmc/trtmc.h>

static trtmc_string_view string_view(const char* s) {
    return (trtmc_string_view){s, strlen(s)};
}

static void print_result(const trtmc_text_result_view_v1* view) {
    printf("{\"text\":\"");
    for (uint64_t i = 0; i < view->text.size; ++i) {
        const unsigned char c = (unsigned char)view->text.data[i];
        if (c < 32 || c == '"' || c == '\\')
            printf("\\u%04x", (unsigned)c);
        else
            putchar(c);
    }
    printf("\",\"token_ids\":[");
    for (uint64_t i = 0; i < view->token_ids.size; ++i)
        printf("%s%" PRId32, i ? "," : "", view->token_ids.data[i]);
    printf("],\"setup_ms\":%.17g,\"prefill_ms\":%.17g,\"decode_ms\":%.17g}\n", view->setup_ms,
           view->prefill_ms, view->decode_ms);
}

int main(int argc, char** argv) {
    if (argc < 6) {
        fprintf(stderr, "Usage: %s BUNDLE RUNTIME_ROOT PROMPT LIMIT PREFIX_ID ...\n", argv[0]);
        return 2;
    }
    const trtmc_core_api_v1* core = NULL;
    if (trtmc_get_api(1, 0, &core) != TRTMC_OK || !core || core->header.byte_size < sizeof(*core))
        return 1;
    trtmc_model* model = NULL;
    trtmc_error* error = NULL;
    trtmc_result* results[2] = {NULL, NULL};
    const trtmc_api_header* header = NULL;
    trtmc_load_options_v1 options = {0};
    options.struct_size = sizeof(options);
    options.runtime_root = string_view(argv[2]);
    trtmc_config_entry_v1 limit = {0};
    limit.name = string_view("max_new_tokens");
    limit.value.kind = TRTMC_CONFIG_I64;
    const trtmc_config_view_v1 config = {&limit, 1};
    int status = 1;
    int32_t* ids = calloc((size_t)(argc - 5), sizeof(*ids));
    if (!ids)
        return 1;
    for (int i = 4; i < argc; ++i) {
        errno = 0;
        char* end = NULL;
        const long n = strtol(argv[i], &end, 10);
        if (errno || end == argv[i] || *end || n < 0 || n > INT32_MAX)
            goto done;
        if (i == 4)
            limit.value.as.i64 = n;
        else
            ids[i - 5] = (int32_t)n;
    }
    if (core->model_load(string_view(argv[1]), &options, &model, &error) != TRTMC_OK ||
        core->model_get_task_api(model, string_view(TRTMC_TASK_TEXT_CONTINUATION), 1, 0, &header,
                                 &error) != TRTMC_OK ||
        !header || header->byte_size < sizeof(trtmc_text_continuation_api_v1))
        goto done;
    const trtmc_text_continuation_api_v1* task = (const trtmc_text_continuation_api_v1*)header;
    trtmc_text_continuation_request_v1 request = {0};
    request.prefix.kind = TRTMC_TEXT_UTF8;
    request.prefix.as.text = string_view(argv[3]);
    if (task->run(model, &request, &config, &results[0], &error) != TRTMC_OK)
        goto done;
    request.prefix.kind = TRTMC_TEXT_TOKEN_IDS;
    request.prefix.as.token_ids = (trtmc_i32_view){ids, (uint64_t)(argc - 5)};
    if (task->run(model, &request, &config, &results[1], &error) != TRTMC_OK)
        goto done;

    /* Results must survive both the next request and release of the model and input. */
    core->model_release(model);
    model = NULL;
    free(ids);
    ids = NULL;
    for (int i = 0; i < 2; ++i) {
        trtmc_text_result_view_v1 view = {0};
        if (task->result_view(results[i], &view, &error) != TRTMC_OK)
            goto done;
        print_result(&view);
    }
    status = fflush(stdout) == 0 && !ferror(stdout) ? 0 : 1;
done:
    if (error) {
        const trtmc_string_view message = core->error_message(error);
        fwrite(message.data, 1, (size_t)message.size, stderr);
        fputc('\n', stderr);
        core->error_release(error);
    }
    core->result_release(results[0]);
    core->result_release(results[1]);
    core->model_release(model);
    free(ids);
    return status;
}
