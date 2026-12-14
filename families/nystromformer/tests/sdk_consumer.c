/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <trtmc/features.h>
#include <trtmc/trtmc.h>

static trtmc_string_view text(const char* value) {
    const trtmc_string_view result = {value, (uint64_t)strlen(value)};
    return result;
}

int main(int argc, char** argv) {
    if (argc != 4)
        return 2;
    FILE* input = fopen(argv[3], "rb");
    if (!input)
        return 1;
    char prompt[4096];
    const size_t length = fread(prompt, 1, sizeof(prompt), input);
    const int input_ok = feof(input) && !ferror(input);
    fclose(input);
    if (!input_ok)
        return 1;

    const trtmc_core_api_v1* core = NULL;
    if (trtmc_get_api(1, 0, &core) != TRTMC_OK || !core)
        return 1;
    trtmc_model* model = NULL;
    trtmc_result* result = NULL;
    trtmc_error* error = NULL;
    const trtmc_api_header* header = NULL;
    trtmc_load_options_v1 options = {0};
    options.struct_size = sizeof(options);
    options.runtime_root = text(argv[2]);
    int status = 1;
    if (core->model_load(text(argv[1]), &options, &model, &error) != TRTMC_OK)
        goto cleanup;
    if (core->model_get_task_api(model, text(TRTMC_TASK_MASKED_TEXT_TO_TOKEN_SCORES), 1, 0, &header,
                                 &error) != TRTMC_OK ||
        !header || header->byte_size < sizeof(trtmc_masked_text_to_token_scores_api_v1))
        goto cleanup;
    const trtmc_masked_text_to_token_scores_api_v1* task =
        (const trtmc_masked_text_to_token_scores_api_v1*)header;
    trtmc_masked_text_to_token_scores_request_v1 request = {0};
    request.text.kind = TRTMC_TEXT_UTF8;
    request.text.as.text = (trtmc_string_view){prompt, length};
    if (task->run(model, &request, NULL, &result, &error) != TRTMC_OK)
        goto cleanup;
    trtmc_vocabulary_scores_view_v1 view = {0};
    if (task->result_view(result, &view, &error) != TRTMC_OK || !view.logits.data ||
        view.logits.columns != 30000 || view.logits.rows != view.position_count ||
        view.position_count == 0)
        goto cleanup;
    fputs("{\"best_ids\":[", stdout);
    for (uint64_t row = 0; row < view.logits.rows; ++row) {
        const float* values = view.logits.data + row * view.logits.columns;
        uint64_t best = 0;
        for (uint64_t id = 0; id < view.logits.columns; ++id) {
            if (!isfinite(values[id]))
                goto cleanup;
            if (values[id] > values[best])
                best = id;
        }
        printf("%s%" PRIu64, row ? "," : "", best);
    }
    puts("]}");
    status = fflush(stdout) == 0 && !ferror(stdout) ? 0 : 1;
cleanup:
    if (error) {
        const trtmc_string_view message = core->error_message(error);
        fwrite(message.data, 1, (size_t)message.size, stderr);
        fputc('\n', stderr);
        core->error_release(error);
    }
    if (result)
        core->result_release(result);
    if (model)
        core->model_release(model);
    return status;
}
