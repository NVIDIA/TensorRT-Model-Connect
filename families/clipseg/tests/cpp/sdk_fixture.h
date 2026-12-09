/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <trtmc/trtmc.h>

static uint32_t clipseg_dimension(const char* text) {
    char* end;
    if (*text < '1' || *text > '9')
        return 0;
    const uintmax_t n = strtoumax(text, &end, 10);
    return *end || n > INT32_MAX ? 0 : (uint32_t)n;
}
static unsigned char* clipseg_read_rgb(const char* path, uint32_t h, uint32_t w, size_t* bytes) {
    if (!h || !w || h > SIZE_MAX / w / 3 / sizeof(float))
        return NULL;
    *bytes = (size_t)h * w * 3;
    FILE* file = fopen(path, "rb");
    if (!file)
        return NULL;
    unsigned char* rgb = (unsigned char*)malloc(*bytes);
    if (!rgb || fread(rgb, 1, *bytes, file) != *bytes || fgetc(file) != EOF || ferror(file)) {
        free(rgb);
        rgb = NULL;
    }
    fclose(file);
    return rgb;
}
static int clipseg_write_map(const char* path, trtmc_f32_matrix_view_v1 map) {
    if (!map.data || !map.rows || !map.columns ||
        map.rows > SIZE_MAX / sizeof(float) / map.columns || map.count != map.rows * map.columns)
        return 0;
    FILE* file = fopen(path, "wb");
    if (!file)
        return 0;
    const int complete = fwrite(map.data, sizeof(float), (size_t)map.count, file) == map.count;
    if (fclose(file) != 0 || !complete)
        return 0;
    return printf("%" PRIu64 " %" PRIu64 "\n", map.rows, map.columns) >= 0;
}
