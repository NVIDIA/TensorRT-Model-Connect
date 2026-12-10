/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../runtime/prompt.h"
#include "../runtime/sampling.h"

#include <cstdlib>
#include <iostream>

int main() {
    using namespace trtmc::helios;
    const std::vector<std::string> added{"</s>", "<extra_id_0>"};
    if (prepare_prompt(" A bright café.\t  A red car. ", added) != "A bright café. A red car.")
        return EXIT_FAILURE;
    for (const auto* invalid : {"Tom &amp; Jerry", "cafÃ©", "</s>", "<extra_id_0>"}) {
        try {
            prepare_prompt(invalid, added);
            return EXIT_FAILURE;
        } catch (const std::invalid_argument&) {
        }
    }
    constexpr std::size_t plane = 2;
    std::vector<float> anchor(kChannels * plane), source(kChannels * kLatentFrames * plane);
    for (std::size_t i = 0; i < anchor.size(); ++i)
        anchor[i] = -100.0F - static_cast<float>(i);
    for (std::size_t i = 0; i < source.size(); ++i)
        source[i] = 1.0F + static_cast<float>(i);
    const auto history = pack_history(anchor, source, plane);
    for (std::size_t c = 0; c < kChannels; ++c) {
        for (std::size_t p = 0; p < plane; ++p) {
            const auto base = c * kLatentFrames * plane + p;
            if (history.short_term[c * 2 * plane + p] != anchor[c * plane + p] ||
                history.short_term[(c * 2 + 1) * plane + p] != source[base + 8 * plane] ||
                history.mid_term[c * 2 * plane + p] != source[base + 6 * plane] ||
                history.mid_term[(c * 2 + 1) * plane + p] != source[base + 7 * plane]) {
                std::cerr << "Incorrect short or mid history" << std::endl;
                return EXIT_FAILURE;
            }
            for (std::size_t f = 0; f < 16; ++f) {
                const auto expected = f < 10 ? 0.0F : source[base + (f - 10) * plane];
                if (history.long_term[(c * 16 + f) * plane + p] != expected) {
                    std::cerr << "Incorrect long history" << std::endl;
                    return EXIT_FAILURE;
                }
            }
        }
    }
    Random random(42), replay(42);
    if (random.normal(33) != replay.normal(33) || random.uniform() != replay.uniform()) {
        std::cerr << "Noise stream cannot be replayed" << std::endl;
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
