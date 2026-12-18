/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "sdk_consumer.h"

#include <string.h>
static trtmc_string_view string_view(const char* s) {
    return (trtmc_string_view){s, strlen(s)};
}
static int matches(trtmc_f32_matrix_view_v1 actual, trtmc_f32_matrix_view_v1 expected) {
    return actual.rows == expected.rows && actual.columns == expected.columns &&
           actual.count == expected.count && expected.count && actual.data &&
           memcmp(actual.data, expected.data, expected.count * sizeof(float)) == 0;
}
int colqwen2_check_c(const char* path, const char* runtime, const ColQwen2Case* samples,
                     size_t count) {
    const trtmc_core_api_v1* core = NULL;
    if (!count || trtmc_get_api(1, 0, &core) != TRTMC_OK || !core ||
        core->header.byte_size < sizeof(*core))
        return 0;
    trtmc_load_options_v1 options = {0};
    options.struct_size = sizeof(options);
    options.runtime_root = string_view(runtime);
    trtmc_error* error = NULL;
    trtmc_model* model = NULL;
    trtmc_result *image_result = NULL, *text_result = NULL;
    const trtmc_api_header *image_header = NULL, *text_header = NULL;
    const ColQwen2Case *last_image = NULL, *last_query = NULL;
    int ok = 0;
    if (core->model_load(string_view(path), &options, &model, &error) != TRTMC_OK ||
        core->model_get_task_api(model, string_view(TRTMC_TASK_IMAGE_TO_RETRIEVAL_VECTORS), 1, 0,
                                 &image_header, &error) != TRTMC_OK ||
        core->model_get_task_api(model, string_view(TRTMC_TASK_TEXT_TO_TOKEN_FEATURES), 1, 0,
                                 &text_header, &error) != TRTMC_OK ||
        !image_header || image_header->major != 1 ||
        image_header->byte_size < sizeof(trtmc_image_to_retrieval_vectors_api_v1) || !text_header ||
        text_header->major != 1 ||
        text_header->byte_size < sizeof(trtmc_text_to_token_features_api_v1))
        goto done;
    const trtmc_image_to_retrieval_vectors_api_v1* documents = (const void*)image_header;
    const trtmc_text_to_token_features_api_v1* queries = (const void*)text_header;
    for (size_t i = 0; i < count; ++i) {
        const ColQwen2Case* test = &samples[i];
        if (test->image.data) {
            core->result_release(image_result);
            image_result = NULL;
            const trtmc_image_to_retrieval_vectors_request_v1 input = {test->image};
            trtmc_f32_matrix_view_v1 output = {0};
            if (documents->run(model, &input, NULL, &image_result, &error) != TRTMC_OK ||
                documents->result_view(image_result, &output, &error) != TRTMC_OK ||
                !matches(output, test->expected))
                goto done;
            last_image = test;
        } else {
            core->result_release(text_result);
            text_result = NULL;
            trtmc_text_to_token_features_request_v1 input = {0};
            input.text.kind = TRTMC_TEXT_TOKEN_IDS;
            input.text.as.token_ids = test->ids;
            trtmc_token_features_view_v1 output = {0};
            if (queries->run(model, &input, NULL, &text_result, &error) != TRTMC_OK ||
                queries->result_view(text_result, &output, &error) != TRTMC_OK ||
                !matches(output.features, test->expected) || output.token_count != test->ids.size)
                goto done;
            for (size_t j = 0; j < test->ids.size; ++j)
                if (output.tokens[j].token_id != test->ids.data[j] ||
                    output.tokens[j].token_index != j || output.tokens[j].input_index != 0)
                    goto done;
            last_query = test;
        }
    }
    core->model_release(model);
    model = NULL;
    trtmc_f32_matrix_view_v1 image_view = {0};
    trtmc_token_features_view_v1 text_view = {0};
    ok = (!last_image || (documents->result_view(image_result, &image_view, &error) == TRTMC_OK &&
                          matches(image_view, last_image->expected))) &&
         (!last_query || (queries->result_view(text_result, &text_view, &error) == TRTMC_OK &&
                          matches(text_view.features, last_query->expected)));
done:
    core->result_release(image_result);
    core->result_release(text_result);
    core->error_release(error);
    core->model_release(model);
    return ok;
}
