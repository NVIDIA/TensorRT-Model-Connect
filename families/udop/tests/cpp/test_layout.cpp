/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/udop/runtime/layout.h"

#include <cstdlib>
#include <iostream>
#include <stdexcept>

using namespace trtmc::udop;

void check(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

int main() {
    try {
        const auto layout = make_layout({{7, {}}, {8, {0.25, 0.25, 0.375, 0.375}}});
        check(layout.token_ids[0] == 7 && layout.patch_ids[0] == kPatches,
              "question tokens suppress the visual addition");
        check(layout.patch_ids[1] == 60, "OCR tokens select the patch containing their center");
        check(layout.patch_ids[2] == 1, "reference excludes patch zero even for a question token");
        check(layout.token_ids[2] == kVocabulary, "free patches carry no token embedding");
        check(layout.cells[kSource * 2 + 1] == 383, "cell indices truncate after scaling");
        check(layout.horizontal[1] > 16 && layout.horizontal[kSource] < 16,
              "spatial bias is signed and directional");
        check(layout.mask[2] == 0.0F && layout.mask.back() < -1e30F, "only padding is masked");
        check(relative_bucket(8) == 24 && relative_bucket(-8) == 8 && relative_bucket(100) == 31 &&
                  relative_bucket(-100) == 15,
              "spatial bucket boundaries must match the reference");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
