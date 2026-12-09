/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <stddef.h>
#include <stdio.h>

/* Compare a borrowed result view to the complete validated CLI output. */
static int gpt2_matches_file(const char* path, const void* data, size_t length) {
    FILE* file = fopen(path, "rb");
    if (!file)
        return 0;
    const unsigned char* bytes = (const unsigned char*)data;
    size_t i = 0;
    while (i < length && fgetc(file) == bytes[i])
        ++i;
    const int matched = i == length && fgetc(file) == EOF && !ferror(file);
    fclose(file);
    return matched;
}
