/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <stdio.h>
#include <trtmc/trtmc.h>

/* A NULL output denotes a non-output distributed rank. */
static inline int write_flux_pixels(FILE* output, const trtmc_image_result_view_v1* image,
                                    uint32_t height, uint32_t width) {
    if (!output)
        return !image->pixels && !image->pixel_count && !image->width && !image->height &&
               image->channels == 3;
    if (!height || !width || (uint64_t)height * width > SIZE_MAX / (3 * sizeof(float)))
        return 0;
    const size_t count = (size_t)height * width * 3;
    if (image->height != height || image->width != width || image->channels != 3 ||
        image->pixel_count != count || !image->pixels)
        return 0;
    for (size_t i = 0; i < count; ++i)
        if (!(image->pixels[i] >= 0.0F && image->pixels[i] <= 1.0F))
            return 0;
    return fwrite(image->pixels, sizeof(float), count, output) == count;
}
