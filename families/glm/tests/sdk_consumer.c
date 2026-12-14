/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <trtmc/text.h>
#include <trtmc/trtmc.h>

static trtmc_string_view text(const char* s) {
    return (trtmc_string_view){s, strlen(s)};
}

int main(int argc, char** argv) {
    if (argc != 7)
        return 1;
    char* end = NULL;
    errno = 0;
    const long limit = strtol(argv[4], &end, 10);
    if (errno || end == argv[4] || *end || limit < 1 || limit > INT_MAX)
        return 1;
    const trtmc_core_api_v1* core = NULL;
    if (trtmc_get_api(1, 0, &core) != TRTMC_OK || !core || core->header.major != 1 ||
        core->header.byte_size < sizeof(*core))
        return 1;
    trtmc_model* model = NULL;
    trtmc_error* error = NULL;
    trtmc_result* result = NULL;
    const trtmc_api_header* table = NULL;
    trtmc_load_options_v1 options = {0};
    options.struct_size = sizeof(options);
    options.runtime_root = text(argv[2]);
    trtmc_text_result_view_v1 view = {0};
    int ok = 0;
    if (core->model_load(text(argv[1]), &options, &model, &error) != TRTMC_OK ||
        core->model_get_task_api(model, text(TRTMC_TASK_TEXT_CONTINUATION), 1, 0, &table, &error) !=
            TRTMC_OK ||
        !table || table->major != 1 || table->byte_size < sizeof(trtmc_text_continuation_api_v1))
        goto done;
    const trtmc_text_continuation_api_v1* task = (const trtmc_text_continuation_api_v1*)table;
    trtmc_text_continuation_request_v1 req = {0};
    req.prefix.kind = TRTMC_TEXT_UTF8;
    req.prefix.as.text = text(argv[3]);
    trtmc_config_entry_v1 entry = {text("max_new_tokens"),
                                   {.kind = TRTMC_CONFIG_I64, .as.i64 = limit}};
    trtmc_config_view_v1 config = {&entry, 1};
    if (task->run(model, &req, &config, &result, &error) != TRTMC_OK)
        goto done;
    core->model_release(model);
    model = NULL;
    if (task->result_view(result, &view, &error) != TRTMC_OK || !view.token_ids.size ||
        !view.token_ids.data || view.text.size != strlen(argv[6]) ||
        (view.text.size && (!view.text.data || memcmp(view.text.data, argv[6], view.text.size))))
        goto done;
    FILE* expected = fopen(argv[5], "rb");
    if (!expected)
        goto done;
    ok = 1;
    for (uint64_t i = 0; i < view.token_ids.size; ++i) {
        int32_t id;
        if (fread(&id, sizeof(id), 1, expected) != 1 || id != view.token_ids.data[i]) {
            ok = 0;
            break;
        }
    }
    if (fgetc(expected) != EOF || ferror(expected))
        ok = 0;
    fclose(expected);
done:
    if (error) {
        const trtmc_string_view msg = core->error_message(error);
        fwrite(msg.data, 1, msg.size, stderr);
        fputc('\n', stderr);
        core->error_release(error);
    }
    core->result_release(result);
    core->model_release(model);
    return ok ? 0 : 1;
}
