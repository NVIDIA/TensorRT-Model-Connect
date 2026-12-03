/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

enum { HISTORY = 61, HORIZON = 24 };

static inline int read_f32(const char* path, float* output, size_t count) {
    FILE* file = fopen(path, "rb");
    if (!file)
        return 0;
    const int valid =
        fread(output, sizeof(float), count, file) == count && fgetc(file) == EOF && !ferror(file);
    return fclose(file) == 0 && valid;
}

static inline int integer(const char* text, int64_t* output) {
    char* end = NULL;
    errno = 0;
    const long long parsed = strtoll(text, &end, 10);
    if (end == text || *end || errno == ERANGE)
        return 0;
    *output = parsed;
    return 1;
}

static inline int fixture(char** argv, float* history, uint8_t* observed, float* expected,
                          int64_t* controls) {
    float mask[HISTORY];
    if (!read_f32(argv[3], history, HISTORY) || !read_f32(argv[4], mask, HISTORY) ||
        !read_f32(argv[5], expected, HORIZON))
        return 0;
    for (size_t i = 0; i < HISTORY; ++i) {
        if (mask[i] != 0 && mask[i] != 1)
            return 0;
        observed[i] = mask[i] == 1;
    }
    return integer(argv[6], &controls[0]) && integer(argv[7], &controls[1]) &&
           integer(argv[8], &controls[2]);
}
