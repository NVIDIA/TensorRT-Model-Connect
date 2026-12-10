/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/deepseek_vl_hybrid/tests/cpp/image_io.h"

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

unsigned char* deepseek_vl_hybrid_load_rgb(const char* path, int* width, int* height) {
    int channels = 0;
    return stbi_load(path, width, height, &channels, 3);
}

void deepseek_vl_hybrid_free_rgb(unsigned char* pixels) {
    stbi_image_free(pixels);
}
