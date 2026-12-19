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

static int check_frame(const trtmc_core_api_v1* core, trtmc_model* model, const char* path,
                       int64_t limit, const trtmc_text_result_view_v1* expected) {
    const trtmc_api_header* header = NULL;
    trtmc_error* error = NULL;
    trtmc_result* result = NULL;
    int ok = 0;
    int32_t source[129] = {0};
    FILE* file = fopen(path, "rb");
    if (!file)
        return 0;
    const size_t count = fread(source, sizeof(int32_t), 129, file);
    const int failed = ferror(file);
    fclose(file);
    if (failed || !count || count > 128 || !expected->token_ids.size || !expected->token_ids.data)
        return 0;
    if (core->model_get_task_api(model, text(TRTMC_TASK_CONDITIONAL_TEXT_GENERATION), 1, 0, &header,
                                 &error) != TRTMC_OK ||
        !header || header->major != 1 ||
        header->byte_size < sizeof(trtmc_conditional_text_generation_api_v1))
        goto done;
    const trtmc_conditional_text_generation_api_v1* task =
        (const trtmc_conditional_text_generation_api_v1*)header;
    trtmc_conditional_text_generation_request_v1 req = {0};
    req.source.kind = TRTMC_TEXT_TOKEN_IDS;
    const trtmc_config_entry_v1 fields[] = {
        {text("max_new_tokens"), {.kind = TRTMC_CONFIG_I64, .as.i64 = limit}},
        {text("forced_bos_token_id"),
         {.kind = TRTMC_CONFIG_I64, .as.i64 = expected->token_ids.data[0]}}};
    const trtmc_config_view_v1 config = {fields, 2};
    for (size_t n = 0; n <= 129; n += 129) {
        req.source.as.token_ids = (trtmc_i32_view){source, n};
        if (task->run(model, &req, &config, &result, &error) != TRTMC_INVALID_ARGUMENT || result)
            goto done;
        core->error_release(error);
        error = NULL;
    }
    req.source.as.token_ids = (trtmc_i32_view){source, count};
    trtmc_text_result_view_v1 v = {0};
    ok = task->run(model, &req, &config, &result, &error) == TRTMC_OK &&
         task->result_view(result, &v, &error) == TRTMC_OK &&
         v.token_ids.size == expected->token_ids.size && v.token_ids.data &&
         !memcmp(v.token_ids.data, expected->token_ids.data, v.token_ids.size * sizeof(int32_t)) &&
         v.text.size == expected->text.size &&
         (!v.text.size || (v.text.data && expected->text.data &&
                           !memcmp(v.text.data, expected->text.data, v.text.size)));
done:
    core->result_release(result);
    core->error_release(error);
    return ok;
}

int main(int argc, char** argv) {
    if (argc != 10)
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
        core->model_get_task_api(model, text(TRTMC_TASK_TEXT_TRANSLATION), 1, 0, &table, &error) !=
            TRTMC_OK ||
        !table || table->major != 1 || table->byte_size < sizeof(trtmc_text_translation_api_v1))
        goto done;
    const trtmc_text_translation_api_v1* task = (const trtmc_text_translation_api_v1*)table;
    trtmc_text_translation_request_v1 req = {text(argv[3]), 1, text(argv[8]), 1, text(argv[7])};
    trtmc_config_entry_v1 entry = {text("max_new_tokens"),
                                   {.kind = TRTMC_CONFIG_I64, .as.i64 = limit}};
    trtmc_config_view_v1 config = {&entry, 1};
    if (task->run(model, &req, &config, &result, &error) != TRTMC_OK)
        goto done;
    if (task->result_view(result, &view, &error) != TRTMC_OK ||
        !check_frame(core, model, argv[9], limit, &view))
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
