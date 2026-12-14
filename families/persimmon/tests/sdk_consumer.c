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

static trtmc_string_view string_view(const char* value) {
    return (trtmc_string_view){value, strlen(value)};
}

int main(int argc, char** argv) {
    if (argc != 5) {
        fprintf(stderr, "Usage: %s BUNDLE RUNTIME_ROOT PROMPT_FILE MAX_NEW_TOKENS\n", argv[0]);
        return 2;
    }
    char* end = NULL;
    errno = 0;
    const int64_t count = strtoll(argv[4], &end, 10);
    if (errno || end == argv[4] || *end || count < 1)
        return 2;

    char prompt[16384];
    FILE* input = fopen(argv[3], "rb");
    if (!input)
        return 2;
    const size_t size = fread(prompt, 1, sizeof(prompt), input);
    const int valid = !ferror(input) && feof(input);
    fclose(input);
    if (!valid)
        return 2;

    const trtmc_core_api_v1* core = NULL;
    if (trtmc_get_api(1, 0, &core) != TRTMC_OK || !core)
        return 1;
    trtmc_load_options_v1 load = {0};
    load.struct_size = sizeof(load);
    load.runtime_root = string_view(argv[2]);
    trtmc_model* model = NULL;
    trtmc_result* result = NULL;
    trtmc_error* error = NULL;
    const trtmc_api_header* header = NULL;
    int status = 1;
    if (core->model_load(string_view(argv[1]), &load, &model, &error) != TRTMC_OK ||
        core->model_get_task_api(model, string_view(TRTMC_TASK_TEXT_CONTINUATION), 1, 0, &header,
                                 &error) != TRTMC_OK ||
        !header || header->byte_size < sizeof(trtmc_text_continuation_api_v1))
        goto cleanup;
    const trtmc_text_continuation_api_v1* task = (const trtmc_text_continuation_api_v1*)header;
    trtmc_text_continuation_request_v1 request = {0};
    request.prefix.kind = TRTMC_TEXT_UTF8;
    request.prefix.as.text = (trtmc_string_view){prompt, size};
    const trtmc_config_entry_v1 entry = {
        {"max_new_tokens", sizeof("max_new_tokens") - 1},
        {.kind = TRTMC_CONFIG_I64, .as.i64 = count},
    };
    const trtmc_config_view_v1 config = {&entry, 1};
    trtmc_text_result_view_v1 view = {0};
    if (task->run(model, &request, &config, &result, &error) != TRTMC_OK ||
        task->result_view(result, &view, &error) != TRTMC_OK)
        goto cleanup;
    putchar('[');
    for (uint64_t i = 0; i < view.token_ids.size; ++i)
        printf("%s%" PRId32, i ? "," : "", view.token_ids.data[i]);
    puts("]");
    status = ferror(stdout) || fflush(stdout);

cleanup:
    if (error) {
        const trtmc_string_view message = core->error_message(error);
        (void)fwrite(message.data, 1, message.size, stderr);
        fputc('\n', stderr);
        core->error_release(error);
    }
    core->result_release(result);
    core->model_release(model);
    return status;
}
