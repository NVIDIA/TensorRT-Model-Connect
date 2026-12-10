/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/* Public C SDK consumer for RoFormer masked_text_to_token_scores. */
#include <float.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <trtmc/features.h>
#include <trtmc/trtmc.h>

static trtmc_string_view view_of(const char* value) {
    const trtmc_string_view result = {value, (uint64_t)strlen(value)};
    return result;
}

static void print_json_string(trtmc_string_view value) {
    uint64_t i;
    putchar('"');
    for (i = 0; i < value.size; ++i) {
        const unsigned char byte = (unsigned char)value.data[i];
        if (byte == '"' || byte == '\\') {
            putchar('\\');
            putchar(byte);
        } else if (byte < 32) {
            printf("\\u%04x", (unsigned)byte);
        } else {
            putchar(byte);
        }
    }
    putchar('"');
}

int main(int argc, char** argv) {
    const trtmc_core_api_v1* core = NULL;
    const trtmc_api_header* header = NULL;
    const trtmc_masked_text_to_token_scores_api_v1* api = NULL;
    trtmc_model* model = NULL;
    trtmc_result* result = NULL;
    trtmc_error* error = NULL;
    trtmc_load_options_v1 options = {0};
    trtmc_masked_text_to_token_scores_request_v1 request = {0};
    trtmc_vocabulary_scores_view_v1 view = {0};
    uint64_t field_count = 0;
    uint64_t i;
    int status = 1;

    if (argc != 4) {
        fprintf(stderr, "Usage: %s BUNDLE RUNTIME_ROOT MASKED_SMILES\n", argv[0]);
        return 2;
    }
    if (trtmc_get_api(1, 0, &core) != TRTMC_OK || !core) {
        fprintf(stderr, "unable to obtain v1 C API\n");
        goto cleanup;
    }
    options.struct_size = sizeof(options);
    options.runtime_root = view_of(argv[2]);
    if (core->model_load(view_of(argv[1]), &options, &model, &error) != TRTMC_OK)
        goto cleanup;

    if (core->model_get_task_api(model, view_of(TRTMC_TASK_MASKED_TEXT_TO_TOKEN_SCORES), 1, 0,
                                 &header, &error) != TRTMC_OK) {
        goto cleanup;
    }
    if (!header || header->byte_size < sizeof(*api)) {
        fprintf(stderr, "incomplete masked_text_to_token_scores C API table\n");
        goto cleanup;
    }
    api = (const trtmc_masked_text_to_token_scores_api_v1*)header;

    if (core->config_field_count(model, view_of(TRTMC_TASK_MASKED_TEXT_TO_TOKEN_SCORES), 1, 0,
                                 &field_count, &error) != TRTMC_OK) {
        goto cleanup;
    }
    if (field_count != 0) {
        fprintf(stderr, "RoFormer must expose no runtime Config fields\n");
        goto cleanup;
    }

    request.text.kind = TRTMC_TEXT_UTF8;
    request.text.as.text = view_of(argv[3]);
    if (api->run(model, &request, NULL, &result, &error) != TRTMC_OK)
        goto cleanup;

    /* Result outlives the model that produced it. */
    core->model_release(model);
    model = NULL;

    if (api->result_view(result, &view, &error) != TRTMC_OK)
        goto cleanup;
    if (!view.logits.rows || view.logits.rows != view.position_count ||
        view.logits.count != view.logits.rows * view.logits.columns) {
        fprintf(stderr, "inconsistent RoFormer vocabulary_scores shape\n");
        goto cleanup;
    }

    printf("{\"shape\":[%" PRIu64 ",%" PRIu64 "],\"vocabulary_id\":", view.logits.rows,
           view.logits.columns);
    print_json_string(view.vocabulary_id);
    printf(",\"positions\":[");
    for (i = 0; i < view.position_count; ++i) {
        printf("%s{\"token_id\":%" PRId64 ",\"token_index\":%" PRIu64 ",\"input_index\":%d}",
               i ? "," : "", view.positions[i].token_id, view.positions[i].token_index,
               (int)view.positions[i].input_index);
    }
    printf("],\"logits\":[");
    for (i = 0; i < view.logits.count; ++i) {
        if (!isfinite(view.logits.data[i])) {
            fprintf(stderr, "RoFormer returned a non-finite logit\n");
            goto cleanup;
        }
        if (i)
            putchar(',');
        printf("%.*g", FLT_DECIMAL_DIG, (double)view.logits.data[i]);
    }
    puts("]}");
    status = fflush(stdout) == 0 && !ferror(stdout) ? 0 : 1;

cleanup:
    if (error && core) {
        const trtmc_string_view msg = core->error_message(error);
        fprintf(stderr, "C SDK error %d: ", (int)core->error_code(error));
        fwrite(msg.data, 1, (size_t)msg.size, stderr);
        fputc('\n', stderr);
        core->error_release(error);
    }
    if (core) {
        core->result_release(result);
        core->model_release(model);
    }
    return status;
}
