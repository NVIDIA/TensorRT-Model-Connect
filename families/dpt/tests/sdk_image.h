/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <stdio.h>
#include <trtmc/matrix.h>

#define STBI_ONLY_PNG
#define STBI_NO_LINEAR
#define STBI_NO_HDR
#define STB_IMAGE_IMPLEMENTATION
#include "../../../third_party/stb/stb_image.h"

/* Write the full original-grid float32 raster for comparison to the HF reference. */
static int write_depth(const char* path, trtmc_f32_matrix_view_v1 depth, int height, int width) {
    if (!depth.data || depth.rows != (uint64_t)height || depth.columns != (uint64_t)width ||
        depth.count != (uint64_t)height * (uint64_t)width || depth.count > SIZE_MAX / sizeof(float))
        return 0;
    FILE* file = fopen(path, "wb");
    if (!file)
        return 0;
    const size_t written = fwrite(depth.data, sizeof(float), (size_t)depth.count, file);
    return fclose(file) == 0 && written == depth.count;
}
