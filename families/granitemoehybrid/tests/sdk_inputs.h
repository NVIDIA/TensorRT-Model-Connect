/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <stdint.h>
#include <stdio.h>

/* The E2E bundles have a context capacity of 128 tokens. */
enum { kIdCapacity = 128 };

static size_t read_sdk_ids(const char* path, int32_t ids[kIdCapacity]) {
    FILE* file = fopen(path, "rb");
    if (!file)
        return 0;
    size_t bytes = fread(ids, 1, kIdCapacity * sizeof(*ids), file);
    int extra = fgetc(file);
    int valid = extra == EOF && !ferror(file) && bytes % sizeof(*ids) == 0;
    fclose(file);
    return valid ? bytes / sizeof(*ids) : 0;
}
