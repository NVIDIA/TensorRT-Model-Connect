/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/joyimage/runtime/nfc.h"

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <unicode/bytestream.h>
#include <unicode/normalizer2.h>
#include <unicode/stringpiece.h>
#include <unicode/utf8.h>

namespace trtmc::joyimage {

std::string normalize_nfc(std::string_view input) {
    if (input.size() > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()))
        throw std::invalid_argument("JoyImage prompt is too long");
    const auto length = static_cast<std::int32_t>(input.size());
    for (std::int32_t offset = 0; offset < length;) {
        UChar32 scalar;
        U8_NEXT(input.data(), offset, length, scalar);
        if (scalar < 0)
            throw std::invalid_argument("JoyImage prompt must be valid UTF-8");
    }
    UErrorCode status = U_ZERO_ERROR;
    const auto* normalizer = icu::Normalizer2::getNFCInstance(status);
    if (U_FAILURE(status) || normalizer == nullptr)
        throw std::runtime_error("cannot initialize JoyImage NFC normalization");
    std::string normalized;
    icu::StringByteSink sink(&normalized);
    normalizer->normalizeUTF8(0, {input.data(), length}, sink, nullptr, status);
    if (U_FAILURE(status))
        throw std::invalid_argument("JoyImage prompt could not be normalized");
    return normalized;
}

} // namespace trtmc::joyimage
