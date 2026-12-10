/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/kolors/runtime/pipeline.h"

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string_view>

int main() {
    try {
        int loads = 0;
        trtmc::kolors::Pipeline pipeline(
            [&]() -> std::unique_ptr<trtmc::ITrtModule> {
                ++loads;
                return nullptr;
            },
            {4, 8, 2});
        const std::int32_t negative[] = {-1};
        const std::int32_t out_of_vocabulary[] = {8};
        const std::int32_t too_long[] = {0, 1, 2};
        const auto reject = [&](const trtmc::internal::TextToTokenFeaturesRequest& request) {
            try {
                pipeline.run(request, {});
            } catch (const std::invalid_argument&) {
                return;
            }
            throw std::runtime_error("expected Kolors to reject the input");
        };
        reject({std::string_view{"no tokenizer"}});
        reject({trtmc::Span<const std::int32_t>{}});
        reject({trtmc::Span<const std::int32_t>{negative, 1}});
        reject({trtmc::Span<const std::int32_t>{out_of_vocabulary, 1}});
        reject({trtmc::Span<const std::int32_t>{too_long, 3}});
        if (loads != 0)
            throw std::runtime_error("invalid Kolors input loaded the engine");

        const std::int32_t valid[] = {0, 7};
        try {
            pipeline.run({trtmc::Span<const std::int32_t>{valid, 2}}, {});
        } catch (const std::runtime_error&) {
            if (loads == 1)
                return 0;
        }
        throw std::runtime_error("valid Kolors input must attempt to load the engine once");
    } catch (const std::exception& failure) {
        std::cerr << failure.what() << '\n';
        return 1;
    }
}
