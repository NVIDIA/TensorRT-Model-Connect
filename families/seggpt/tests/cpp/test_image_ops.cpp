/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/seggpt/runtime/image_ops.h"

#include <iostream>

int main() {
    // Pillow 13 NEAREST maps column 3 to 0 and column 4 to 1 for a 128-to-448 resize.
    const auto source = trtmc::seggpt::exemplar_nearest_indices(128, 448);
    if (source.size() != 448 || source[3] != 0 || source[4] != 1 || source[10] != 2) {
        std::cerr << "exemplar mask nearest resize differs at a Pillow boundary\n";
        return 1;
    }

    // PyTorch nearest rounds the scaled coordinate down to 223 instead of 224.
    const auto segmentation = trtmc::seggpt::segmentation_nearest_indices(448, 46);
    if (segmentation.size() != 46 || segmentation[23] != 223) {
        std::cerr << "segmentation output resize differs at a PyTorch boundary\n";
        return 1;
    }
}
