/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/* Standalone PVT Tiny consumer. Print one logit and label per class in checkpoint order. */
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <trtmc/trtmc.h>

static trtmc_string_view text(const char* s) {
    return (trtmc_string_view){s, strlen(s)};
}

static int rejected(const trtmc_core_api_v1* core, const trtmc_image_to_class_scores_api_v1* task,
                    trtmc_model* model, trtmc_image_to_class_scores_request_v1 request,
                    const trtmc_config_view_v1* config, trtmc_status expected) {
    trtmc_result* result = NULL;
    trtmc_error* error = NULL;
    const trtmc_status status = task->run(model, &request, config, &result, &error);
    const int ok = status == expected && !result && error && core->error_code(error) == expected;
    core->result_release(result);
    core->error_release(error);
    return ok;
}

#define CHECK(condition)                                                                           \
    do {                                                                                           \
        if (!(condition)) {                                                                        \
            fprintf(stderr, "PVT C check failed: %s\n", #condition);                               \
            goto cleanup;                                                                          \
        }                                                                                          \
    } while (0)

int main(int argc, char** argv) {
    if (argc != 6) {
        fprintf(stderr, "usage: %s BUNDLE RUNTIME_ROOT RGB_F32 HEIGHT WIDTH\n", argv[0]);
        return 2;
    }
    const trtmc_core_api_v1* core = NULL;
    if (trtmc_get_api(1, 0, &core) != TRTMC_OK || !core || core->header.byte_size < sizeof(*core))
        return 1;

    int status = 1;
    trtmc_model* model = NULL;
    trtmc_result *first = NULL, *next = NULL;
    trtmc_error* error = NULL;
    float* pixels = NULL;
    FILE* file = NULL;
    char* end;
    const long height = strtol(argv[4], &end, 10);
    CHECK(!*end && height > 0 && height <= 8192);
    const long width = strtol(argv[5], &end, 10);
    CHECK(!*end && width > 0 && width <= 8192 && height * width <= 16777216);
    const size_t count = (size_t)height * width * 3;
    pixels = malloc(count * sizeof(float));
    file = fopen(argv[3], "rb");
    CHECK(pixels && file && fread(pixels, sizeof(float), count, file) == count);
    CHECK(fgetc(file) == EOF && !ferror(file));

    trtmc_load_options_v1 options = {0};
    options.struct_size = sizeof(options);
    options.runtime_root = text(argv[2]);
    CHECK(core->model_load(text(argv[1]), &options, &model, &error) == TRTMC_OK);
    const trtmc_string_view id = text(TRTMC_TASK_IMAGE_TO_CLASS_SCORES);
    const trtmc_api_header* header = NULL;
    CHECK(core->model_get_task_api(model, id, 1, 0, &header, &error) == TRTMC_OK);
    CHECK(header && header->major == 1 && header->minor == 0 &&
          header->byte_size >= sizeof(trtmc_image_to_class_scores_api_v1));
    const trtmc_image_to_class_scores_api_v1* task =
        (const trtmc_image_to_class_scores_api_v1*)header;
    uint64_t fields = UINT64_MAX;
    CHECK(core->config_field_count(model, id, 1, 0, &fields, &error) == TRTMC_OK && fields == 0);

    trtmc_image_to_class_scores_request_v1 request = {
        {pixels, count * sizeof(float), (uint32_t)height, (uint32_t)width, 3, TRTMC_IMAGE_FLOAT32}};
    CHECK(task->run(model, &request, NULL, &first, &error) == TRTMC_OK && first);
    trtmc_label_scores_view_v1 view = {0};
    CHECK(task->result_view(first, &view, &error) == TRTMC_OK);
    CHECK(view.kind == TRTMC_SCORE_LOGIT && view.count == 1000 && view.scores);
    CHECK(view.labels.size == view.count && view.labels.data && !view.vocabulary_id.size);
    float snapshot[1000];
    memcpy(snapshot, view.scores, sizeof(snapshot));

    trtmc_image_to_class_scores_request_v1 bad = request;
    bad.image.data = NULL;
    CHECK(rejected(core, task, model, bad, NULL, TRTMC_INVALID_ARGUMENT));
    bad = request;
    --bad.image.byte_size;
    CHECK(rejected(core, task, model, bad, NULL, TRTMC_INVALID_ARGUMENT));
    bad = request;
    bad.image.channels = 1;
    bad.image.byte_size /= 3;
    CHECK(rejected(core, task, model, bad, NULL, TRTMC_INVALID_ARGUMENT));
    const float saved = pixels[0];
    pixels[0] = NAN;
    CHECK(rejected(core, task, model, request, NULL, TRTMC_INVALID_ARGUMENT));
    pixels[0] = saved;
    trtmc_config_entry_v1 field = {0};
    field.name = text("unknown");
    field.value.kind = TRTMC_CONFIG_BOOL;
    field.value.as.boolean = 1;
    const trtmc_config_view_v1 unknown = {&field, 1};
    CHECK(rejected(core, task, model, request, &unknown, TRTMC_INVALID_CONFIG));

    const trtmc_config_view_v1 empty = {0};
    trtmc_label_scores_view_v1 other = {0};
    CHECK(task->run(model, &request, &empty, &next, &error) == TRTMC_OK);
    CHECK(task->result_view(next, &other, &error) == TRTMC_OK && other.count == view.count);
    CHECK(other.scores && memcmp(snapshot, other.scores, sizeof(snapshot)) == 0);
    core->result_release(next);
    next = NULL;
    const float replacement = pixels[0] < 0.5F ? 1.0F : 0.0F;
    for (size_t i = 0; i < count; ++i)
        pixels[i] = replacement;
    CHECK(task->run(model, &request, NULL, &next, &error) == TRTMC_OK);
    CHECK(task->result_view(next, &other, &error) == TRTMC_OK && other.count == view.count);
    CHECK(other.scores && memcmp(snapshot, other.scores, sizeof(snapshot)) != 0);
    core->result_release(next);
    next = NULL;
    free(pixels);
    pixels = NULL;
    core->model_release(model);
    model = NULL;

    /* The borrowed view stays valid until first is released, even after model_release. */
    CHECK(memcmp(snapshot, view.scores, sizeof(snapshot)) == 0);
    for (size_t i = 0; i < view.count; ++i) {
        const trtmc_string_view label = view.labels.data[i];
        CHECK(isfinite(view.scores[i]) && label.data && label.size);
        printf("%.*g\t", FLT_DECIMAL_DIG, view.scores[i]);
        CHECK(fwrite(label.data, 1, label.size, stdout) == label.size);
        putchar('\n');
    }
    status = 0;
cleanup:
    if (error) {
        const trtmc_string_view message = core->error_message(error);
        fwrite(message.data, 1, message.size, stderr);
        fputc('\n', stderr);
        core->error_release(error);
    }
    core->result_release(next);
    core->result_release(first);
    core->model_release(model);
    if (file)
        fclose(file);
    free(pixels);
    return status;
}
