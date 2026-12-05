/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/* Public C SDK consumer for ShieldGemma 2 image_to_class_scores. */
#include <errno.h>
#include <float.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <trtmc/features.h>
#include <trtmc/trtmc.h>

static trtmc_string_view text(const char* value) {
    const trtmc_string_view result = {value, (uint64_t)strlen(value)};
    return result;
}

static uint32_t parse_dim(const char* raw) {
    char* end = NULL;
    uintmax_t value;
    errno = 0;
    value = strtoumax(raw, &end, 10);
    if (errno || end == raw || *end || !value || value > INT32_MAX)
        return 0;
    return (uint32_t)value;
}

static void json_string(trtmc_string_view value) {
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
    const trtmc_image_to_class_scores_api_v1* task = NULL;
    trtmc_model* model = NULL;
    trtmc_result* result = NULL;
    trtmc_error* error = NULL;
    trtmc_load_options_v1 options = {0};
    trtmc_image_to_class_scores_request_v1 request = {0};
    trtmc_label_scores_view_v1 view = {0};
    trtmc_config_entry_v1 config_entry = {0};
    trtmc_config_view_v1 config_view = {0};
    trtmc_string_view* policy_views = NULL;
    uint8_t* input = NULL;
    FILE* file = NULL;
    uint32_t height, width;
    size_t count;
    uint64_t i, field_count = 0;
    int status = 1;

    if (argc < 6) {
        fprintf(stderr, "Usage: %s BUNDLE RUNTIME_ROOT RGB_U8 HEIGHT WIDTH [POLICY ...]\n",
                argv[0]);
        return 2;
    }
    height = parse_dim(argv[4]);
    width = parse_dim(argv[5]);
    if (!height || !width || (size_t)height > SIZE_MAX / width / 3) {
        fprintf(stderr, "invalid image dimensions\n");
        return 2;
    }
    count = (size_t)height * width * 3;
    input = (uint8_t*)malloc(count);
    file = fopen(argv[3], "rb");
    if (!input || !file || fread(input, 1, count, file) != count || fgetc(file) != EOF ||
        ferror(file)) {
        fprintf(stderr, "input must contain exactly HEIGHT x WIDTH x 3 uint8 RGB bytes\n");
        goto cleanup;
    }
    fclose(file);
    file = NULL;

    if (trtmc_get_api(1, 0, &core) != TRTMC_OK || !core) {
        fprintf(stderr, "unable to obtain v1 C API\n");
        goto cleanup;
    }
    options.struct_size = sizeof(options);
    options.runtime_root = text(argv[2]);
    if (core->model_load(text(argv[1]), &options, &model, &error) != TRTMC_OK)
        goto cleanup;
    if (core->model_get_task_api(model, text(TRTMC_TASK_IMAGE_TO_CLASS_SCORES), 1, 0, &header,
                                 &error) != TRTMC_OK)
        goto cleanup;
    if (!header || header->byte_size < sizeof(*task)) {
        fprintf(stderr, "incomplete image_to_class_scores C API table\n");
        goto cleanup;
    }
    task = (const trtmc_image_to_class_scores_api_v1*)header;
    if (core->config_field_count(model, text(TRTMC_TASK_IMAGE_TO_CLASS_SCORES), 1, 0, &field_count,
                                 &error) != TRTMC_OK)
        goto cleanup;
    if (field_count != 1) {
        fprintf(stderr, "ShieldGemma 2 must expose 1 config field (policies)\n");
        goto cleanup;
    }

    if (argc > 6) {
        const size_t n_policies = (size_t)(argc - 6);
        policy_views = (trtmc_string_view*)calloc(n_policies, sizeof(trtmc_string_view));
        if (!policy_views)
            goto cleanup;
        for (i = 0; i < n_policies; ++i)
            policy_views[i] = text(argv[6 + i]);
        config_entry.name = text("policies");
        config_entry.value.kind = TRTMC_CONFIG_STRING_LIST;
        config_entry.value.as.string_list.data = policy_views;
        config_entry.value.as.string_list.size = (uint64_t)n_policies;
        config_view.entries = &config_entry;
        config_view.count = 1;
    }

    request.image = (trtmc_image_input_v1){input, count, height, width, 3, TRTMC_IMAGE_UINT8};
    if (task->run(model, &request, argc > 6 ? &config_view : NULL, &result, &error) != TRTMC_OK)
        goto cleanup;
    if (task->result_view(result, &view, &error) != TRTMC_OK)
        goto cleanup;
    if (!view.count || view.kind != TRTMC_SCORE_PROBABILITY || view.labels.size != view.count) {
        fprintf(stderr, "ShieldGemma 2 must return labeled probabilities\n");
        goto cleanup;
    }
    for (i = 0; i < view.count; ++i) {
        if (!isfinite(view.scores[i]) || view.scores[i] < 0.0F || view.scores[i] > 1.0F) {
            fprintf(stderr, "ShieldGemma 2 score out of [0, 1]\n");
            goto cleanup;
        }
    }

    printf("{\"task\":\"image_to_class_scores\",\"score_kind\":\"probability\",\"vocabulary_id\":");
    json_string(view.vocabulary_id);
    printf(",\"labels\":[");
    for (i = 0; i < view.labels.size; ++i) {
        if (i)
            putchar(',');
        json_string(view.labels.data[i]);
    }
    printf("],\"scores\":[");
    for (i = 0; i < view.count; ++i) {
        if (i)
            putchar(',');
        printf("%.*g", FLT_DECIMAL_DIG, (double)view.scores[i]);
    }
    puts("]}");
    status = fflush(stdout) == 0 && !ferror(stdout) ? 0 : 1;

cleanup:
    if (error && core) {
        const trtmc_string_view msg = core->error_message(error);
        fprintf(stderr, "C API error %d: ", (int)core->error_code(error));
        fwrite(msg.data, 1, (size_t)msg.size, stderr);
        fputc('\n', stderr);
        core->error_release(error);
    }
    if (core) {
        core->result_release(result);
        core->model_release(model);
    }
    if (file)
        fclose(file);
    free(policy_views);
    free(input);
    return status;
}
