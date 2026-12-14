/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <stdio.h>
#include <string.h>
#include <trtmc/text.h>
#include <trtmc/trtmc.h>

static trtmc_string_view text(const char* value) {
    const trtmc_string_view result = {value, (uint64_t)strlen(value)};
    return result;
}

int main(int argc, char** argv) {
    const trtmc_core_api_v1* core = NULL;
    const trtmc_api_header* header = NULL;
    trtmc_model* model = NULL;
    trtmc_result* result = NULL;
    trtmc_error* error = NULL;
    trtmc_load_options_v1 options = {0};
    trtmc_text_result_view_v1 view = {0};
    int status = 1;
    if (argc != 5)
        return 2;
    if (trtmc_get_api(1, 0, &core) != TRTMC_OK || !core)
        return 1;
    options.struct_size = sizeof(options);
    options.runtime_root = text(argv[2]);
    if (core->model_load(text(argv[1]), &options, &model, &error) != TRTMC_OK)
        goto cleanup;
    if (core->model_get_task_api(model, text(TRTMC_TASK_CONTEXT_QUESTION_ANSWERING), 1, 0, &header,
                                 &error) != TRTMC_OK ||
        !header || header->byte_size < sizeof(trtmc_context_question_answering_api_v1))
        goto cleanup;
    const trtmc_context_question_answering_api_v1* task =
        (const trtmc_context_question_answering_api_v1*)header;
    const trtmc_context_question_answering_request_v1 request = {text(argv[3]), text(argv[4])};
    if (task->run(model, &request, NULL, &result, &error) != TRTMC_OK)
        goto cleanup;
    if (task->result_view(result, &view, &error) != TRTMC_OK)
        goto cleanup;
    status = fwrite(view.text.data, 1, (size_t)view.text.size, stdout) == view.text.size &&
                     fflush(stdout) == 0
                 ? 0
                 : 1;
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
