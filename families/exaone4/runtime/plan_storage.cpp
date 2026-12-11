/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/exaone4/runtime/plan_storage.h"

#include <limits>
#include <stdexcept>
#include <string>
#include <zstd.h>

namespace trtmc::exaone4 {

DecodedPlan decode_plan(const std::vector<char>& encoded, std::uint64_t expected_size) {
    if (encoded.empty() || expected_size == 0 ||
        expected_size > static_cast<std::uint64_t>(std::numeric_limits<std::ptrdiff_t>::max()))
        throw std::invalid_argument("exaone4 invalid encoded plan size");
    const auto frame_size = ZSTD_getFrameContentSize(encoded.data(), encoded.size());
    if (frame_size == ZSTD_CONTENTSIZE_ERROR || frame_size == ZSTD_CONTENTSIZE_UNKNOWN ||
        frame_size != expected_size)
        throw std::invalid_argument("exaone4 plan frame size differs from bundle metadata");
    // The decompressor initializes every byte; avoid zero-filling multi-GB plans first.
    DecodedPlan plan{std::unique_ptr<char[]>(new char[expected_size]),
                     static_cast<std::size_t>(expected_size)};
    const auto decoded =
        ZSTD_decompress(plan.data.get(), plan.size, encoded.data(), encoded.size());
    if (ZSTD_isError(decoded))
        throw std::runtime_error(std::string("exaone4 plan decompression failed: ") +
                                 ZSTD_getErrorName(decoded));
    if (decoded != plan.size)
        throw std::runtime_error("exaone4 decoded plan size differs from bundle metadata");
    return plan;
}

} // namespace trtmc::exaone4
