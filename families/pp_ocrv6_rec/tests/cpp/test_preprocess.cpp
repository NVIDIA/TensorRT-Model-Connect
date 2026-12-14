/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/pp_ocrv6_rec/runtime/ctc.h"
#include "families/pp_ocrv6_rec/runtime/preprocess.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
int main() {
    using namespace trtmc;
    using namespace trtmc::pp_ocrv6_rec;
    int errors = 0;
    auto check = [&](bool ok) {
        if (!ok)
            ++errors;
    };
    const uint8_t rgb[]{255, 128, 0};
    const auto result = preprocess({rgb, sizeof(rgb), 1, 1, 3, internal::ImageFormat::UInt8});
    check(result.size() == 3 * 48 * 320);
    check(result[0] == -1 && std::abs(result[48 * 320] - (256.0F / 255 - 1)) < 1e-6F &&
          result[2 * 48 * 320] == 1);
    check(result[47] == -1 && result[48] == 0 && result[319] == 0);
    float f32[]{1, 128.0F / 255, 0};
    auto floats = preprocess({f32, sizeof(f32), 1, 1, 3, internal::ImageFormat::Float32});
    for (size_t i = 0; i < result.size(); ++i)
        check(std::abs(result[i] - floats[i]) < 1e-6F);
    auto rejects = [&](auto fn) {
        bool failed = false;
        try {
            fn();
        } catch (const std::exception&) {
            failed = true;
        }
        check(failed);
    };
    rejects([&] { preprocess({rgb, sizeof(rgb), 1, 10, 3, internal::ImageFormat::UInt8}); });
    f32[0] = std::numeric_limits<float>::infinity();
    rejects([&] { preprocess({f32, sizeof(f32), 1, 1, 3, internal::ImageFormat::Float32}); });
    f32[0] = -1;
    rejects([&] { preprocess({f32, sizeof(f32), 1, 1, 3, internal::ImageFormat::Float32}); });
    const std::vector<std::string> vocab{"blank", "A", "中"};
    const float scores[]{1, 0, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1};
    auto text = decode_ctc(scores, 7, vocab);
    check(text.text == "AA中" && text.token_ids == std::vector<int32_t>{1, 1, 2});
    const float invalid[]{0, std::numeric_limits<float>::quiet_NaN(), 0};
    rejects([&] { decode_ctc(invalid, 1, vocab); });
    const float blank[]{1, 0, 0};
    check(decode_ctc(blank, 1, vocab).text.empty());
    if (errors)
        std::cerr << errors << " failed preprocessing/CTC checks\n";
    return errors ? 1 : 0;
}
