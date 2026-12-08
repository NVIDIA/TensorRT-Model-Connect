/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "trtmc/internal/image.h"

#include <cstdint>
#include <string_view>
#include <vector>

namespace trtmc::fuyu {

class Tokenizer;

struct ImagePatches {
    int rows;
    int columns;
    std::vector<float> values;
};

ImagePatches patchify(const internal::ImageView& image, int target_height, int target_width,
                      int patch_size);

std::vector<int32_t> prompt_ids(const Tokenizer& tokenizer, std::string_view text,
                                const ImagePatches& patches, int32_t image, int32_t newline,
                                int32_t bos, int32_t answer, size_t budget);

} // namespace trtmc::fuyu
