/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/dia/runtime/tokenizer.h"

#include <stdexcept>
#include <unicode/utf8.h>
namespace trtmc::dia {
std::vector<std::int32_t> tokenize(const std::string& text) {
    if (text.empty() || text.size() > 4096)
        throw std::invalid_argument("dia requires nonempty UTF-8 text");
    int32_t cursor = 0;
    while (cursor < static_cast<int32_t>(text.size())) {
        UChar32 cp;
        U8_NEXT(text.data(), cursor, static_cast<int32_t>(text.size()), cp);
        if (cp < 0)
            throw std::invalid_argument("dia requires valid UTF-8 text");
    }
    std::vector<std::int32_t> ids;
    for (std::size_t i = 0; i < text.size();) {
        if (text.compare(i, 4, "[S1]") == 0) {
            ids.push_back(1);
            i += 4;
        } else if (text.compare(i, 4, "[S2]") == 0) {
            ids.push_back(2);
            i += 4;
        } else if (text.compare(i, 5, "<pad>") == 0) {
            ids.push_back(0);
            i += 5;
        } else
            ids.push_back(static_cast<unsigned char>(text[i++]));
    }
    if (ids.size() > 256)
        throw std::invalid_argument("dia text exceeds its 256-byte token profile");
    return ids;
}
} // namespace trtmc::dia
