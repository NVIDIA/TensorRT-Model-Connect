/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <iostream>
#include <limits>
#include <memory>
#include <stb_image.h>
#include <stb_image_write.h>

int main(int argc, char** argv) {
    if (argc != 3)
        return 2;

    int width = 0;
    int height = 0;
    int source_channels = 0;
    constexpr int channels = 3;
    std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> pixels(
        stbi_load(argv[1], &width, &height, &source_channels, channels), stbi_image_free);
    if (!pixels || width <= 0 || height <= 0 ||
        width > std::numeric_limits<int>::max() / channels) {
        std::cerr << "Could not decode the E2E input image\n";
        return 1;
    }
    if (!stbi_write_png(argv[2], width, height, channels, pixels.get(), width * channels)) {
        std::cerr << "Could not save the decoded RGB fixture\n";
        return 1;
    }
}
