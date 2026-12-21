/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    char *lyrics, *description;
    size_t lyrics_size, description_size;
    float* samples;
    size_t sample_count;
    int64_t budget, seed;
    uint32_t rate, channels;
} music_fixture;

static void free_music_fixture(music_fixture* f) {
    free(f->lyrics);
    free(f->description);
    free(f->samples);
}

static void* music_file(const char* path, size_t* size) {
    FILE* in = fopen(path, "rb");
    if (!in)
        return NULL;
    long length = -1;
    if (fseek(in, 0, SEEK_END) == 0)
        length = ftell(in);
    void* data = NULL;
    if (length >= 0 && (uintmax_t)length <= SIZE_MAX && fseek(in, 0, SEEK_SET) == 0) {
        *size = (size_t)length;
        data = malloc(*size ? *size : 1);
        if (data && fread(data, 1, *size, in) != *size) {
            free(data);
            data = NULL;
        }
    }
    fclose(in);
    return data;
}

static int music_number(const char* text, int64_t* out) {
    char* end = NULL;
    errno = 0;
    intmax_t v = strtoimax(text, &end, 10);
    if (errno == ERANGE || end == text || *end || v < INT64_MIN || v > INT64_MAX)
        return 0;
    *out = (int64_t)v;
    return 1;
}

// BUNDLE ROOT LYRICS.utf8 EXPECTED.f32 MAX_NEW_TOKENS SEED SAMPLE_RATE CHANNELS [DESCRIPTION.utf8]
static int load_music_fixture(int argc, char** argv, music_fixture* f) {
    int64_t rate, channels;
    size_t bytes = 0;
    if ((argc != 9 && argc != 10) || !music_number(argv[5], &f->budget) ||
        !music_number(argv[6], &f->seed) || !music_number(argv[7], &rate) ||
        !music_number(argv[8], &channels) || rate <= 0 || rate > UINT32_MAX || channels <= 0 ||
        channels > UINT32_MAX)
        return 0;
    f->rate = (uint32_t)rate;
    f->channels = (uint32_t)channels;
    f->lyrics = (char*)music_file(argv[3], &f->lyrics_size);
    f->samples = (float*)music_file(argv[4], &bytes);
    f->sample_count = bytes / sizeof(float);
    if (argc == 10)
        f->description = (char*)music_file(argv[9], &f->description_size);
    return f->lyrics && f->samples && f->sample_count && bytes % sizeof(float) == 0 &&
           (argc != 10 || f->description);
}
