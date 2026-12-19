/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <trtmc/features.h>
#include <trtmc/trtmc.h>

static trtmc_string_view sv(const char* text) {
    trtmc_string_view result = {text, strlen(text)};
    return result;
}

static void check(trtmc_status status, const trtmc_core_api_v1* api, trtmc_error** error) {
    if (status == TRTMC_OK)
        return;
    if (api && *error) {
        trtmc_string_view text = api->error_message(*error);
        fprintf(stderr, "%.*s\n", (int)text.size, text.data);
        api->error_release(*error);
    } else {
        fprintf(stderr, "TRTMC status %d\n", (int)status);
    }
    exit(EXIT_FAILURE);
}

int main(int argc, char** argv) {
    if (argc != 4) {
        fprintf(stderr, "Usage: sdk_consumer <bundle> <runtime-root> <text>\n");
        return EXIT_FAILURE;
    }
    const trtmc_core_api_v1* api = NULL;
    trtmc_error* error = NULL;
    check(trtmc_get_api(1, 0, &api), NULL, &error);
    trtmc_load_options_v1 options = {0};
    options.struct_size = sizeof(options);
    options.runtime_root = sv(argv[2]);
    trtmc_model* model = NULL;
    check(api->model_load(sv(argv[1]), &options, &model, &error), api, &error);
    const trtmc_api_header* header = NULL;
    check(api->model_get_task_api(model, sv(TRTMC_TASK_TEXT_TO_TOKEN_FEATURES), 1, 0, &header,
                                  &error),
          api, &error);
    const trtmc_text_to_token_features_api_v1* task =
        (const trtmc_text_to_token_features_api_v1*)header;
    trtmc_text_to_token_features_request_v1 request = {0};
    request.text.kind = TRTMC_TEXT_UTF8;
    request.text.as.text = sv(argv[3]);
    trtmc_config_view_v1 config = {0};
    trtmc_result* result = NULL;
    check(task->run(model, &request, &config, &result, &error), api, &error);
    trtmc_token_features_view_v1 view = {0};
    check(task->result_view(result, &view, &error), api, &error);
    const int valid = view.features.data && view.tokens && view.token_count >= 2 &&
                      view.features.rows == view.token_count && view.features.columns > 0 &&
                      view.features.count == view.features.rows * view.features.columns &&
                      view.tokens[0].input_index == -1 &&
                      view.tokens[view.token_count - 1].input_index == -1;
    api->result_release(result);
    api->model_release(model);
    return valid ? EXIT_SUCCESS : EXIT_FAILURE;
}
