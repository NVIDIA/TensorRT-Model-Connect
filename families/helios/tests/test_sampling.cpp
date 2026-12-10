/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../runtime/metadata.h"
#include "../runtime/prompt.h"
#include "../runtime/sampling.h"

#include <cstdlib>
#include <iostream>
#include <utility>

int main() {
    using namespace trtmc::helios;
    const std::vector<std::string> added{"</s>", "<extra_id_0>"};
    const std::vector<std::string> entities{"amp", "copy;", "eacute", "not"};
    const Guidance near_one(1.0 + 0x1p-25);
    if (!near_one.enabled || near_one.coefficient != 1.0F || Guidance(1.0).enabled ||
        !Guidance(5.0).enabled)
        return EXIT_FAILURE;
    if (future_timestamps(std::nullopt).front() != 0.0 ||
        future_timestamps(1.0).front() != 1.0 + 1.0 / kFps)
        return EXIT_FAILURE;
    try {
        future_timestamps(0x1p48);
        return EXIT_FAILURE;
    } catch (const std::invalid_argument&) {
    }
    const std::pair<std::string_view, std::string_view> prompt_examples[] = {
        {" A bright café.\t  A red car. ", "A bright café. A red car."},
        {"a\x1c"
         "b\x0b"
         "c \xef\xbb\xbf“d’s”",
         "abc \"d's\""},
        {"R&D", "R&D"},
        {"Use tag &#topic or &#xplain", "Use tag &#topic or &#xplain"},
        {"ＡＢＣ \x1b[31mred\x1b[0m", "ABC red"},
        {"\x1b[2~x", "[2~x"},
        {"Straße… ÉTÉ ! CAFÉ— Ö°", "Straße… ÉTÉ ! CAFÉ— Ö°"},
        {"« voilà » café…»", "« voilà » café…»"},
        {"ｶﾞ ￥ cafe\xcc\x81", "ガ ¥ café"},
        {"ﬁne ﬅ ﬆ ŉ Ĳ Ǆ ǅ ǳ", "fine ſt st 'n IJ DŽ Dž dz"},
    };
    for (const auto& [input, expected] : prompt_examples) {
        if (prepare_prompt(input, added, entities) != expected) {
            std::cerr << "Incorrect prompt normalization for " << input << std::endl;
            return EXIT_FAILURE;
        }
    }
    for (const auto* invalid : {"Tom &amp; Jerry", "An &notice", "&#65;", "&#x41;", "&#XAf", "\xff",
                                "＆amp;", "＜/s＞", "</s>", "<extra_id_0>"}) {
        try {
            prepare_prompt(invalid, added, entities);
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
    for (const auto byte_values :
         {std::string_view{"{}\0junk", 7}, std::string_view{"{\"x\":0,\"x\":1}"}}) {
        try {
            decode_config({byte_values.begin(), byte_values.end()});
            return EXIT_FAILURE;
        } catch (const std::runtime_error&) {
        }
    }
    for (const auto& invalid : {Json(true), Json(1e100)}) {
        try {
            checked_float(invalid);
            return EXIT_FAILURE;
        } catch (const std::runtime_error&) {
        }
    }
    const auto normals_match = [](const auto& actual, const auto& expected) {
        return std::equal(actual.begin(), actual.end(), expected.begin(), expected.end(),
                          [](float a, float b) { return std::abs(a - b) < 2e-7F; });
    };
    // Diffusers validation replays these draws from NumPy's seeded MT19937 stream.
    Random random(42);
    if (!normals_match(random.normal(5),
                       std::vector<float>{0.4040260911F, -1.341967106F, 0.1291310787F,
                                          0.2905314267F, 0.1465086043F}) ||
        std::abs(random.uniform() - 0.5986584863858297) > 1e-12 ||
        std::abs(random.uniform() - 0.5968501615570858) > 1e-12 ||
        std::abs(random.uniform() - 0.1560186386341229) > 1e-12 ||
        !normals_match(random.normal(3),
                       std::vector<float>{0.7078650594F, 1.0557224751F, 2.0047452450F})) {
        std::cerr << "Noise stream cannot be replayed" << std::endl;
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
