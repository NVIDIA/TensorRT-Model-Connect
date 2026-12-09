/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "sdk_inputs.h"

#include <string.h>
#include <trtmc/trtmc.h>

static trtmc_string_view text(const char* value) {
    return (trtmc_string_view){value, strlen(value)};
}

int main(int argc, char** argv) {
    if (argc != 7)
        return 2;
    int32_t prefix_ids[kIdCapacity], reference_ids[kIdCapacity];
    const size_t prompt_count = read_sdk_ids(argv[4], prefix_ids);
    const size_t reference_count = read_sdk_ids(argv[6], reference_ids);
    if (!prompt_count || !reference_count)
        return 2;

    const trtmc_core_api_v1* core = NULL;
    if (trtmc_get_api(1, 0, &core) != TRTMC_OK || !core)
        return 1;
    const trtmc_load_options_v1 options = {.struct_size = sizeof(options),
                                           .runtime_root = text(argv[2])};
    const trtmc_config_entry_v1 entries[] = {
        {.name = text("max_new_tokens"),
         .value = {.kind = TRTMC_CONFIG_I64, .as.i64 = (int64_t)reference_count}},
        {.name = text("temperature"), .value = {.kind = TRTMC_CONFIG_F64, .as.f64 = 0}},
        {.name = text("top_k"), .value = {.kind = TRTMC_CONFIG_I64, .as.i64 = -1}},
    };
    const trtmc_config_view_v1 config = {entries, sizeof(entries) / sizeof(entries[0])};
    const trtmc_text_continuation_request_v1 requests[] = {
        {.prefix = {.kind = TRTMC_TEXT_UTF8, .as.text = text(argv[3])}},
        {.prefix = {.kind = TRTMC_TEXT_TOKEN_IDS, .as.token_ids = {prefix_ids, prompt_count}}},
    };
    trtmc_model* model = NULL;
    trtmc_result* result = NULL;
    trtmc_error* error = NULL;
    const trtmc_api_header* header = NULL;
    int status = 1;
    if (core->model_load(text(argv[1]), &options, &model, &error) != TRTMC_OK ||
        core->model_get_task_api(model, text(TRTMC_TASK_TEXT_CONTINUATION), 1, 0, &header,
                                 &error) != TRTMC_OK)
        goto cleanup;
    if (!header || header->byte_size < sizeof(trtmc_text_continuation_api_v1))
        goto cleanup;
    const trtmc_text_continuation_api_v1* task = (const trtmc_text_continuation_api_v1*)header;
    const trtmc_string_view expected = text(argv[5]);
    for (size_t i = 0; i < sizeof(requests) / sizeof(requests[0]); ++i) {
        trtmc_text_result_view_v1 view = {0};
        if (task->run(model, &requests[i], &config, &result, &error) != TRTMC_OK ||
            task->result_view(result, &view, &error) != TRTMC_OK)
            goto cleanup;
        if (view.text.size != expected.size || view.token_ids.size != reference_count ||
            (expected.size &&
             (!view.text.data || memcmp(view.text.data, expected.data, expected.size) != 0)) ||
            !view.token_ids.data ||
            memcmp(view.token_ids.data, reference_ids, reference_count * sizeof(*reference_ids))) {
            fprintf(stderr, "C SDK prefix %zu differs from the Transformers reference\n", i);
            goto cleanup;
        }
        core->result_release(result);
        result = NULL;
    }
    status = 0;
cleanup:
    if (error) {
        const trtmc_string_view message = core->error_message(error);
        if (message.size)
            fwrite(message.data, 1, (size_t)message.size, stderr);
        fputc('\n', stderr);
        core->error_release(error);
    }
    core->result_release(result);
    core->model_release(model);
    return status;
}
