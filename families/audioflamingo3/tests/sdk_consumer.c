/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/* Public C SDK consumer for the family-owned end-to-end test.
 *
 *   BUNDLE RUNTIME_ROOT MAX_NEW_TOKENS PROMPT AUDIO.f32
 *
 * AUDIO.f32 holds 16 kHz mono float32 samples. Prints one JSON line with the
 * generated text and token ids.
 */
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <trtmc/language.h>
#include <trtmc/trtmc.h>

static trtmc_string_view text(const char* value) {
    const trtmc_string_view result = {value, (uint64_t)strlen(value)};
    return result;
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

static float* read_samples(const char* path, uint64_t* count) {
    float* samples = NULL;
    long size = 0;
    FILE* file = fopen(path, "rb");
    if (!file)
        return NULL;
    if (fseek(file, 0, SEEK_END) == 0 && (size = ftell(file)) > 0 &&
        size % (long)sizeof(float) == 0 && fseek(file, 0, SEEK_SET) == 0) {
        samples = (float*)malloc((size_t)size);
        if (samples && fread(samples, 1, (size_t)size, file) != (size_t)size) {
            free(samples);
            samples = NULL;
        }
    }
    fclose(file);
    *count = samples ? (uint64_t)size / sizeof(float) : 0;
    return samples;
}

int main(int argc, char** argv) {
    const trtmc_core_api_v1* core = NULL;
    const trtmc_api_header* header = NULL;
    const trtmc_audio_text_to_text_api_v1* task = NULL;
    trtmc_model* model = NULL;
    trtmc_result* result = NULL;
    trtmc_error* error = NULL;
    trtmc_load_options_v1 options;
    trtmc_audio_text_part_v1 parts[2];
    trtmc_audio_text_message_v1 message;
    trtmc_audio_text_to_text_request_v1 request;
    trtmc_config_entry_v1 entry;
    trtmc_config_view_v1 config;
    trtmc_text_result_view_v1 view;
    float* samples = NULL;
    uint64_t sample_count = 0, i;
    int status = 1;
    if (argc != 6) {
        fprintf(stderr, "Usage: %s BUNDLE RUNTIME_ROOT MAX_NEW_TOKENS PROMPT AUDIO.f32\n", argv[0]);
        return 2;
    }
    memset(&options, 0, sizeof(options));
    memset(parts, 0, sizeof(parts));
    memset(&message, 0, sizeof(message));
    memset(&request, 0, sizeof(request));
    memset(&entry, 0, sizeof(entry));
    memset(&config, 0, sizeof(config));
    memset(&view, 0, sizeof(view));
    samples = read_samples(argv[5], &sample_count);
    if (!samples) {
        fprintf(stderr, "%s does not hold float32 samples\n", argv[5]);
        goto cleanup;
    }
    /* The checkpoint chat template puts the audio before the text in its message. */
    parts[0].kind = TRTMC_MEDIA_TEXT;
    parts[0].content.text = text(argv[4]);
    parts[1].kind = TRTMC_MEDIA_AUDIO;
    parts[1].content.audio.samples = samples;
    parts[1].content.audio.sample_count = sample_count;
    parts[1].content.audio.has_sample_rate = 1;
    parts[1].content.audio.sample_rate = 16000;
    parts[1].content.audio.channels = 1;
    message.role = TRTMC_ROLE_USER;
    message.parts = parts;
    message.part_count = 2;
    request.messages = &message;
    request.message_count = 1;
    entry.name = text("max_new_tokens");
    entry.value.kind = TRTMC_CONFIG_I64;
    entry.value.as.i64 = strtoll(argv[3], NULL, 10);
    config.entries = &entry;
    config.count = 1;

    if (trtmc_get_api(1, 0, &core) != TRTMC_OK || !core) {
        fprintf(stderr, "unable to obtain the v1 C API\n");
        goto cleanup;
    }
    options.struct_size = sizeof(options);
    options.runtime_root = text(argv[2]);
    if (core->model_load(text(argv[1]), &options, &model, &error) != TRTMC_OK)
        goto cleanup;
    if (core->model_get_task_api(model, text(TRTMC_TASK_AUDIO_TEXT_TO_TEXT), 1, 0, &header,
                                 &error) != TRTMC_OK)
        goto cleanup;
    if (!header || header->byte_size < sizeof(*task)) {
        fprintf(stderr, "incomplete audio_text_to_text C table\n");
        goto cleanup;
    }
    task = (const trtmc_audio_text_to_text_api_v1*)header;
    if (task->run(model, &request, &config, &result, &error) != TRTMC_OK)
        goto cleanup;
    if (task->result_view(result, &view, &error) != TRTMC_OK)
        goto cleanup;
    printf("{\"task\":\"audio_text_to_text\",\"text\":");
    json_string(view.text);
    printf(",\"token_ids\":[");
    for (i = 0; i < view.token_ids.size; ++i)
        printf("%s%" PRId32, i ? "," : "", view.token_ids.data[i]);
    puts("]}");
    status = fflush(stdout) == 0 && !ferror(stdout) ? 0 : 1;
cleanup:
    if (error && core) {
        const trtmc_string_view message_text = core->error_message(error);
        fprintf(stderr, "C API error %d: ", (int)core->error_code(error));
        fwrite(message_text.data, 1, (size_t)message_text.size, stderr);
        fputc('\n', stderr);
        core->error_release(error);
    }
    if (core) {
        core->result_release(result);
        core->model_release(model);
    }
    free(samples);
    return status;
}
