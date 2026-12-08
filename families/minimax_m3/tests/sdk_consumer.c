/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <trtmc/trtmc.h>
static trtmc_string_view string(const char* s) {
    trtmc_string_view v = {s, strlen(s)};
    return v;
}
int main(int argc, char** argv) {
    const trtmc_core_api_v1* core = NULL;
    const trtmc_api_header* header = NULL;
    const trtmc_text_continuation_api_v1* task = NULL;
    trtmc_model* model = NULL;
    trtmc_result* result = NULL;
    trtmc_error* error = NULL;
    trtmc_load_options_v1 options = {0};
    trtmc_text_continuation_request_v1 request = {0};
    trtmc_config_entry_v1 entry = {0};
    trtmc_config_view_v1 config = {0};
    trtmc_text_result_view_v1 view = {0};
    uint64_t i;
    int status = 1;
    if (argc != 4 && argc != 5)
        return 2;
    if (argc == 5) {
        char* end;
        long count = strtol(argv[4], &end, 10);
        if (end == argv[4] || *end != '\0' || count < 1 || count > 128)
            return 2;
        entry.name = string("max_new_tokens");
        entry.value.kind = TRTMC_CONFIG_I64;
        entry.value.as.i64 = count;
        config.entries = &entry;
        config.count = 1;
    }
    if (trtmc_get_api(1, 0, &core) != TRTMC_OK || !core)
        return 1;
    options.struct_size = sizeof(options);
    options.runtime_root = string(argv[2]);
    if (core->model_load(string(argv[1]), &options, &model, &error) != TRTMC_OK)
        goto cleanup;
    if (core->model_get_task_api(model, string(TRTMC_TASK_TEXT_CONTINUATION), 1, 0, &header,
                                 &error) != TRTMC_OK)
        goto cleanup;
    task = (const trtmc_text_continuation_api_v1*)header;
    request.prefix.kind = TRTMC_TEXT_UTF8;
    request.prefix.as.text = string(argv[3]);
    if (task->run(model, &request, &config, &result, &error) != TRTMC_OK)
        goto cleanup;
    core->model_release(model);
    model = NULL;
    if (task->result_view(result, &view, &error) != TRTMC_OK)
        goto cleanup;
    fputs("{\"text_hex\":\"", stdout);
    for (i = 0; i < view.text.size; ++i)
        printf("%02x", (unsigned char)view.text.data[i]);
    fputs("\",\"token_ids\":[", stdout);
    for (i = 0; i < view.token_ids.size; ++i)
        printf("%s%" PRId32, i ? "," : "", view.token_ids.data[i]);
    puts("]}");
    status = 0;
cleanup:
    if (error) {
        trtmc_string_view message = core->error_message(error);
        fwrite(message.data, 1, message.size, stderr);
        fputc('\n', stderr);
        core->error_release(error);
    }
    core->result_release(result);
    core->model_release(model);
    return status;
}
