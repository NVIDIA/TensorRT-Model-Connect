/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <trtmc/trtmc.h>
static trtmc_string_view sv(const char* s) {
    return (trtmc_string_view){s, strlen(s)};
}
static int check_result(const char* path, const char* root, trtmc_i32_view prefix,
                        trtmc_i32_view expected, trtmc_string_view text, int64_t budget) {
    const trtmc_core_api_v1* core = NULL;
    if (trtmc_get_api(1, 0, &core) != TRTMC_OK || !core || core->header.byte_size < sizeof(*core))
        return 0;
    trtmc_load_options_v1 load = {0};
    load.struct_size = sizeof(load);
    load.runtime_root = sv(root);
    trtmc_error* error = NULL;
    trtmc_model* model = NULL;
    trtmc_result* result = NULL;
    const trtmc_api_header* table = NULL;
    int ok = 0;
    if (core->model_load(sv(path), &load, &model, &error) != TRTMC_OK ||
        core->model_get_task_api(model, sv(TRTMC_TASK_TEXT_CONTINUATION), 1, 0, &table, &error) !=
            TRTMC_OK ||
        !table || table->major != 1 || table->minor != 0 ||
        table->byte_size < sizeof(trtmc_text_continuation_api_v1))
        goto done;
    const trtmc_text_continuation_api_v1* api = (const void*)table;
    trtmc_text_continuation_request_v1 request = {0};
    request.prefix.kind = TRTMC_TEXT_TOKEN_IDS;
    const int32_t invalid = -1;
    request.prefix.as.token_ids = (trtmc_i32_view){&invalid, 1};
    if (api->run(model, &request, NULL, &result, &error) != TRTMC_INVALID_ARGUMENT || result)
        goto done;
    core->error_release(error);
    error = NULL;
    request.prefix.as.token_ids = prefix;
    const trtmc_config_entry_v1 entry = {sv("max_new_tokens"),
                                         {.kind = TRTMC_CONFIG_I64, .as.i64 = budget}};
    const trtmc_config_view_v1 opts = {&entry, 1};
    if (api->run(model, &request, &opts, &result, &error) != TRTMC_OK)
        goto done;
    core->model_release(model);
    model = NULL;
    trtmc_text_result_view_v1 out = {0};
    if (api->result_view(result, &out, &error) != TRTMC_OK || out.token_ids.size != expected.size ||
        out.text.size != text.size ||
        (expected.size && (!out.token_ids.data || memcmp(out.token_ids.data, expected.data,
                                                         expected.size * sizeof(int32_t)))) ||
        (text.size && (!out.text.data || memcmp(out.text.data, text.data, text.size))))
        goto done;
    ok = 1;
done:
    core->result_release(result);
    core->error_release(error);
    core->model_release(model);
    return ok;
}

/* The test writes native-endian counts and arrays, followed by the exact UTF-8 suffix. */
int main(int argc, char** argv) {
    if (argc != 4)
        return 2;
    FILE* file = fopen(argv[3], "rb");
    if (!file)
        return 2;
    uint32_t header[4];
    void* data = NULL;
    int ok = 0;
    if (fread(header, sizeof(header), 1, file) != 1 || fseek(file, 0, SEEK_END))
        goto done;
    const uint64_t prefix = header[0], generated = header[1], text_bytes = header[2];
    const uint64_t bytes = (prefix + generated) * sizeof(int32_t) + text_bytes;
    const long end = ftell(file);
    if (end < 0 || bytes > SIZE_MAX || prefix == 0 || generated > header[3] ||
        (uint64_t)end != sizeof(header) + bytes || fseek(file, sizeof(header), SEEK_SET))
        goto done;
    data = malloc((size_t)bytes);
    if (!data || fread(data, 1, (size_t)bytes, file) != bytes)
        goto done;
    const int32_t* ids = data;
    ok = check_result(
        argv[1], argv[2], (trtmc_i32_view){ids, prefix}, (trtmc_i32_view){ids + prefix, generated},
        (trtmc_string_view){(const char*)(ids + prefix + generated), text_bytes}, header[3]);
done:
    free(data);
    fclose(file);
    if (!ok)
        fputs("Flint C output, recovery or result lifetime differs from reference\n", stderr);
    return ok ? 0 : 1;
}
