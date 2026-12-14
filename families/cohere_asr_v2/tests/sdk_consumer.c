/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/* Public C11 SDK consumer for Cohere ASR v2 speech_transcription E2E.
 * Usage: consumer BUNDLE RUNTIME_ROOT PCM_F32 MAX_OUTPUT_TOKENS TRANSCRIPT_MODE [SOURCE_LANG] */

#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <trtmc/audio.h>
#include <trtmc/trtmc.h>

_Static_assert(sizeof(float) == 4, "PCM must be float32");

static const trtmc_core_api_v1* g_api = NULL;

static trtmc_string_view view(const char* text) {
    trtmc_string_view result;
    result.data = text;
    result.size = (uint64_t)strlen(text);
    return result;
}

static void fail(trtmc_status status, trtmc_error* error, const char* label) {
    if (status == TRTMC_OK)
        return;
    if (g_api != NULL && error != NULL) {
        trtmc_string_view msg = g_api->error_message(error);
        fprintf(stderr, "%s failed: %.*s\n", label, (int)msg.size, msg.data ? msg.data : "");
        g_api->error_release(error);
    } else {
        fprintf(stderr, "%s failed\n", label);
    }
    exit(1);
}

static float* read_pcm(const char* path, uint64_t* count) {
    FILE* file = fopen(path, "rb");
    long bytes = 0;
    float* samples = NULL;
    if (!file || fseek(file, 0, SEEK_END) != 0 || (bytes = ftell(file)) <= 0 ||
        bytes % (long)sizeof(float) != 0 || fseek(file, 0, SEEK_SET) != 0) {
        fprintf(stderr, "input must be non-empty float32 PCM\n");
        if (file)
            fclose(file);
        exit(1);
    }
    samples = (float*)malloc((size_t)bytes);
    if (!samples || fread(samples, 1, (size_t)bytes, file) != (size_t)bytes) {
        fprintf(stderr, "incomplete PCM input\n");
        free(samples);
        fclose(file);
        exit(1);
    }
    fclose(file);
    *count = (uint64_t)bytes / sizeof(float);
    return samples;
}

static void print_json_string(trtmc_string_view text) {
    uint64_t i;
    putchar('"');
    for (i = 0; i < text.size; ++i) {
        unsigned char c = (unsigned char)text.data[i];
        if (c == '"' || c == '\\')
            printf("\\%c", c);
        else if (c < 0x20)
            printf("\\u%04x", c);
        else
            putchar(c);
    }
    putchar('"');
}

int main(int argc, char** argv) {
    trtmc_error* error = NULL;
    trtmc_status status;
    trtmc_model* model = NULL;
    trtmc_load_options_v1 options;
    const trtmc_api_header* header = NULL;
    const trtmc_speech_transcription_api_v1* task = NULL;
    trtmc_speech_transcription_request_v1 request;
    trtmc_config_entry_v1 entries[2];
    trtmc_config_view_v1 config;
    trtmc_result* result = NULL;
    trtmc_text_result_view_v1 output;
    uint64_t count = 0, i;
    long long max_tokens = 0;
    char* end = NULL;
    float* samples = NULL;

    if (argc != 6 && argc != 7) {
        fprintf(stderr,
                "Usage: %s BUNDLE RUNTIME_ROOT PCM_F32 MAX_OUTPUT_TOKENS TRANSCRIPT_MODE "
                "[SOURCE_LANG]\n",
                argv[0]);
        return 2;
    }
    errno = 0;
    max_tokens = strtoll(argv[4], &end, 10);
    if (errno || end == argv[4] || *end || max_tokens < 1) {
        fprintf(stderr, "MAX_OUTPUT_TOKENS must be a positive integer\n");
        return 2;
    }

    samples = read_pcm(argv[3], &count);
    fail(trtmc_get_api(1, 0, &g_api), NULL, "trtmc_get_api");

    memset(&options, 0, sizeof(options));
    options.struct_size = sizeof(options);
    options.runtime_root = view(argv[2]);
    status = g_api->model_load(view(argv[1]), &options, &model, &error);
    fail(status, error, "model_load");

    status = g_api->model_get_task_api(model, view(TRTMC_TASK_SPEECH_TRANSCRIPTION), 1, 0, &header,
                                       &error);
    fail(status, error, "model_get_task_api");
    task = (const trtmc_speech_transcription_api_v1*)header;

    memset(&request, 0, sizeof(request));
    request.audio.samples = samples;
    request.audio.sample_count = count;
    request.audio.has_sample_rate = 1;
    request.audio.sample_rate = 16000;
    request.audio.channels = 1;
    if (argc == 7) {
        request.has_source_language = 1;
        request.source_language = view(argv[6]);
    }

    memset(entries, 0, sizeof(entries));
    entries[0].name = view("max_output_tokens");
    entries[0].value.kind = TRTMC_CONFIG_I64;
    entries[0].value.as.i64 = (int64_t)max_tokens;
    entries[1].name = view("transcript_mode");
    entries[1].value.kind = TRTMC_CONFIG_STRING;
    entries[1].value.as.string = view(argv[5]);
    config.entries = entries;
    config.count = 2;

    status = task->run(model, &request, &config, &result, &error);
    fail(status, error, "speech_transcription run");

    memset(&output, 0, sizeof(output));
    status = task->result_view(result, &output, &error);
    fail(status, error, "speech_transcription result_view");

    printf("{\"text\":");
    print_json_string(output.text);
    printf(",\"token_ids\":[");
    for (i = 0; i < output.token_ids.size; ++i)
        printf("%s%d", i ? "," : "", (int)output.token_ids.data[i]);
    printf("]}\n");

    g_api->result_release(result);
    g_api->model_release(model);
    free(samples);
    return 0;
}
