/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <trtmc/video.h>

static int report_video(const trtmc_image_result_view_v1* frames, uint64_t count,
                        const double* times, uint64_t time_count) {
    if (count != time_count)
        return 1;
    if (!count) {
        if (frames || times)
            return 1;
        puts("{\"worker\":true}");
        return 0;
    }
    if (!frames || !times || count != 189)
        return 1;
    double sum = 0.0, squares = 0.0;
    for (uint64_t i = 0; i < count; ++i) {
        const trtmc_image_result_view_v1 frame = frames[i];
        if (!frame.pixels || frame.width != 1280 || frame.height != 720 || frame.channels != 3 ||
            frame.pixel_count != (uint64_t)frame.width * frame.height * 3 ||
            times[i] != (double)i / 24.0)
            return 1;
        for (uint64_t j = 0; j < frame.pixel_count; ++j) {
            const float channel = frame.pixels[j];
            if (!(channel >= 0 && channel <= 1))
                return 1;
            // Use the same 8-bit RGB conversion as the CLI PNG oracle.
            const double encoded = (uint8_t)(channel * 255.0F + 0.5F) / 255.0;
            sum += encoded;
            squares += encoded * encoded;
        }
    }
    const double samples = (double)count * frames[0].pixel_count;
    const double mean = sum / samples;
    printf("{\"frame_count\":%" PRIu64
           ",\"height\":%u,\"width\":%u,\"pixel_mean\":%.17g,\"pixel_std\":%.17g}\n",
           count, frames[0].height, frames[0].width, mean,
           sqrt(fmax(0.0, squares / samples - mean * mean)));
    return ferror(stdout) != 0;
}
