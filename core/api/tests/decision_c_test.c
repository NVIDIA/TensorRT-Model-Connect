/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "trtmc/trtmc.h"

#include <stddef.h>
#include <stdio.h>
#include <string.h>
_Static_assert(offsetof(trtmc_decision_record_to_scored_answers_api_v1, header) == 0,
               "C record table header");
_Static_assert(offsetof(trtmc_visual_decision_record_to_scored_answers_api_v1, header) == 0,
               "C visual table header");
static trtmc_string_view text(const char* value) {
    return (trtmc_string_view){value, strlen(value)};
}
static int equals(trtmc_string_view value, const char* expected) {
    return value.size == strlen(expected) &&
           (!value.size || (value.data && !memcmp(value.data, expected, value.size)));
}
static int bundle(const char* path) {
    static const char header[] =
        "{\"format\":1,\"family\":\"decision_fixture\",\"task\":\"visual_decision_record_to_scored_"
        "answers\",\"backend\":\"fake\",\"sections\":{}}";
    FILE* out = fopen(path, "wb");
    if (!out)
        return 0;
    int ok = fwrite("BUNDLE\1\0", 1, 8, out) == 8;
    const uint64_t length = sizeof(header) - 1;
    for (unsigned shift = 0; shift < 64; shift += 8) {
        if (fputc((int)((length >> shift) & 255), out) == EOF)
            ok = 0;
    }
    if (fwrite(header, 1, (size_t)length, out) != length)
        ok = 0;
    return fclose(out) == 0 && ok;
}
int main(int argc, char** argv) {
    if (argc != 2)
        return 2;
    char path[4096];
    const int length = snprintf(path, sizeof(path), "%s/decision-c.bundle", argv[1]);
    if (length < 0 || (size_t)length >= sizeof(path) || !bundle(path))
        return 2;
    const trtmc_core_api_v1* core = NULL;
    if (trtmc_get_api(1, 0, &core) != TRTMC_OK || !core)
        return 2;
    trtmc_load_options_v1 load = {0};
    load.struct_size = sizeof(load);
    load.runtime_root = text(argv[1]);
    trtmc_model* model = NULL;
    trtmc_result* result = NULL;
    trtmc_error* error = NULL;
    const trtmc_api_header* table = NULL;
    int ok = 0;
    if (core->model_load(text(path), &load, &model, &error) != TRTMC_OK)
        goto done;
    if (core->model_get_task_api(model, text(TRTMC_TASK_DECISION_RECORD_TO_SCORED_ANSWERS), 1, 0,
                                 &table, &error) != TRTMC_OK ||
        !table || table->major != 1 || table->minor != 0 ||
        table->byte_size < sizeof(trtmc_decision_record_to_scored_answers_api_v1))
        goto done;
    const trtmc_decision_record_to_scored_answers_api_v1* record =
        (const trtmc_decision_record_to_scored_answers_api_v1*)table;
    if (core->model_get_task_api(model, text(TRTMC_TASK_VISUAL_DECISION_RECORD_TO_SCORED_ANSWERS),
                                 1, 0, &table, &error) != TRTMC_OK ||
        !table || table->major != 1 || table->minor != 0 ||
        table->byte_size < sizeof(trtmc_visual_decision_record_to_scored_answers_api_v1))
        goto done;
    const trtmc_visual_decision_record_to_scored_answers_api_v1* visual =
        (const trtmc_visual_decision_record_to_scored_answers_api_v1*)table;
    table = NULL;
    if (core->model_get_task_api(model, text(TRTMC_TASK_DECISION_RECORD_TO_SCORED_ANSWERS), 2, 0,
                                 &table, &error) != TRTMC_VERSION_MISMATCH ||
        table)
        goto done;
    core->error_release(error);
    error = NULL;
    const trtmc_decision_record_request_v1 config_probe = {text("{}")};
    const trtmc_config_entry_v1 entry = {text("max_state_tokens"),
                                         {.kind = TRTMC_CONFIG_I64, .as.i64 = 6}};
    const trtmc_config_view_v1 good_config = {&entry, 1};
    _Alignas(trtmc_config_view_v1) unsigned char header_bytes[sizeof(good_config) + 1];
    _Alignas(trtmc_config_entry_v1) unsigned char entry_bytes[sizeof(entry) + 1];
    memcpy(header_bytes + 1, &good_config, sizeof(good_config));
    memcpy(entry_bytes + 1, &entry, sizeof(entry));
    const trtmc_config_view_v1 bad_entries = {(const trtmc_config_entry_v1*)(entry_bytes + 1), 1};
    const trtmc_config_view_v1* malformed_headers[] = {
        (const trtmc_config_view_v1*)(header_bytes + 1), &bad_entries};
    for (size_t i = 0; i < 2; ++i) {
        if (record->run(model, &config_probe, malformed_headers[i], &result, &error) !=
                TRTMC_INVALID_ARGUMENT ||
            result)
            goto done;
        core->error_release(error);
        error = NULL;
    }
    _Alignas(max_align_t) unsigned char list_bytes[sizeof(trtmc_string_view) + 1] = {0};
    trtmc_config_entry_v1 list_entry = entry;
    trtmc_config_view_v1 list_config = {&list_entry, 1};
    const uint32_t kinds[] = {TRTMC_CONFIG_I64_LIST, TRTMC_CONFIG_F64_LIST,
                              TRTMC_CONFIG_STRING_LIST};
    for (size_t i = 0; i < 3; ++i) {
        list_entry.value.kind = kinds[i];
        if (i == 0)
            list_entry.value.as.i64_list = (trtmc_i64_view){(const int64_t*)(list_bytes + 1), 1};
        else if (i == 1)
            list_entry.value.as.f64_list = (trtmc_f64_view){(const double*)(list_bytes + 1), 1};
        else
            list_entry.value.as.string_list =
                (trtmc_strings_view){(const trtmc_string_view*)(list_bytes + 1), 1};
        if (record->run(model, &config_probe, &list_config, &result, &error) !=
                TRTMC_INVALID_ARGUMENT ||
            result)
            goto done;
        core->error_release(error);
        error = NULL;
    }
    if (record->run(model, &config_probe, &good_config, &result, &error) != TRTMC_OK || !result)
        goto done;
    core->result_release(result);
    result = NULL;
    const trtmc_decision_record_request_v1 bad_document = {{NULL, 4}};
    if (record->run(model, &bad_document, NULL, &result, &error) != TRTMC_INVALID_ARGUMENT ||
        result)
        goto done;
    core->error_release(error);
    error = NULL;
    trtmc_visual_decision_record_request_v1 media = {0};
    media.document = text("{}");
    if (visual->run(model, &media, NULL, &result, &error) != TRTMC_INVALID_ARGUMENT || result)
        goto done;
    core->error_release(error);
    error = NULL;
    const uint8_t rgb[] = {42, 0, 0};
    trtmc_image_input_v1 frame = {rgb, sizeof(rgb), 1, 1, 3, TRTMC_IMAGE_UINT8};
    media.image_count = UINT64_MAX;
    media.images = &frame;
    if (visual->run(model, &media, NULL, &result, &error) != TRTMC_INVALID_ARGUMENT || result)
        goto done;
    core->error_release(error);
    error = NULL;
    _Alignas(trtmc_image_input_v1) unsigned char unaligned[sizeof(trtmc_image_input_v1) + 1];
    trtmc_video_view_v1 clip = {0};
    clip.frames = (const trtmc_image_input_v1*)(unaligned + 1);
    clip.frame_count = 1;
    media.images = NULL;
    media.image_count = 0;
    media.videos = &clip;
    media.video_count = 1;
    if (visual->run(model, &media, NULL, &result, &error) != TRTMC_INVALID_ARGUMENT || result)
        goto done;
    core->error_release(error);
    error = NULL;
    clip.frames = &frame;
    frame.byte_size--;
    if (visual->run(model, &media, NULL, &result, &error) != TRTMC_INVALID_ARGUMENT || result)
        goto done;
    core->error_release(error);
    error = NULL;
    frame.byte_size++;
    if (visual->run(model, &media, NULL, &result, &error) != TRTMC_OK || !result)
        goto done;
    trtmc_scored_decision_view_v1 view = {0};
    if (visual->result_view(result, &view, &error) != TRTMC_OK || view.score_count != 1 ||
        !view.scores || view.scores[0].logits.size != 1 || view.scores[0].logits.data[0] != 42.F)
        goto done;
    core->result_release(result);
    result = NULL;
    const char payload[] = "{\"custom\":true}";
    trtmc_decision_record_request_v1 req = {text(payload)};
    if (record->run(model, &req, NULL, &result, &error) != TRTMC_OK || !result)
        goto done;
    core->model_release(model);
    model = NULL;
    if (record->result_view(result, &view, &error) != TRTMC_OK || !equals(view.document, payload) ||
        view.input_tokens != 17 || view.score_count != 2 || !view.scores)
        goto done;
    const trtmc_question_option_scores_v1* first = view.scores;
    if (!equals(first->question_id, "q2") || first->option_ids.size != 2 ||
        !first->option_ids.data || !equals(first->option_ids.data[0], "z") ||
        !equals(first->option_ids.data[1], "a") || first->logits.size != 2 ||
        first->logits.data[1] != -1.F || first->probabilities.size != 2 ||
        first->probabilities.data[1] != .25F)
        goto done;
    if (!equals(view.scores[1].question_id, "q1") || view.scores[1].option_ids.size != 1 ||
        !equals(view.scores[1].option_ids.data[0], "only"))
        goto done;
    ok = 1;
done:
    if (error) {
        trtmc_string_view why = core->error_message(error);
        if (why.size)
            fwrite(why.data, 1, (size_t)why.size, stderr);
    }
    core->error_release(error);
    core->result_release(result);
    core->model_release(model);
    return ok ? 0 : 1;
}
