/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <stdio.h>
#include <string.h>
#include <trtmc/features.h>
#include <trtmc/trtmc.h>

static trtmc_string_view view(const char* value) {
    const trtmc_string_view result = {value, (uint64_t)strlen(value)};
    return result;
}

int main(int argc, char** argv) {
    const trtmc_core_api_v1* core = NULL;
    const trtmc_api_header* header = NULL;
    trtmc_model* model = NULL;
    trtmc_result* result = NULL;
    trtmc_error* error = NULL;
    int status = 1;
    if (argc != 5) {
        fprintf(stderr, "Usage: %s BUNDLE RUNTIME_ROOT TEXT LOGIT_FILE\n", argv[0]);
        return 2;
    }
    if (trtmc_get_api(1, 0, &core) != TRTMC_OK || !core)
        return 1;
    trtmc_load_options_v1 options = {0};
    options.struct_size = sizeof(options);
    options.runtime_root = view(argv[2]);
    if (core->model_load(view(argv[1]), &options, &model, &error) != TRTMC_OK)
        goto done;
    if (core->model_get_task_api(model, view(TRTMC_TASK_MASKED_TEXT_TO_TOKEN_SCORES), 1, 0, &header,
                                 &error) != TRTMC_OK ||
        !header || header->byte_size < sizeof(trtmc_masked_text_to_token_scores_api_v1))
        goto done;
    const trtmc_masked_text_to_token_scores_api_v1* api =
        (const trtmc_masked_text_to_token_scores_api_v1*)header;
    trtmc_masked_text_to_token_scores_request_v1 request = {0};
    request.text.kind = TRTMC_TEXT_UTF8;
    request.text.as.text = view(argv[3]);
    if (api->run(model, &request, NULL, &result, &error) != TRTMC_OK)
        goto done;
    core->model_release(model);
    model = NULL;
    trtmc_vocabulary_scores_view_v1 scores = {0};
    if (api->result_view(result, &scores, &error) != TRTMC_OK || scores.logits.rows != 1 ||
        scores.logits.columns != 50265 || scores.logits.count != 50265 ||
        scores.position_count != 1 || scores.positions[0].token_id != 50264)
        goto done;
    FILE* file = fopen(argv[4], "wb");
    if (file != NULL) {
        const size_t written = fwrite(scores.logits.data, sizeof(float), 50265, file);
        const int closed = fclose(file);
        status = written == 50265 && closed == 0 ? 0 : 1;
    }
done:
    if (error)
        core->error_release(error);
    if (result)
        core->result_release(result);
    if (model)
        core->model_release(model);
    return status;
}
