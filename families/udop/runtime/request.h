/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/udop/runtime/layout.h"
#include "families/udop/runtime/tokenizer.h"
#include "trtmc/internal/language.h"

namespace trtmc::udop {

struct DocumentRequest {
    const internal::ImageView* image;
    std::string_view prompt;
};

DocumentRequest read_document(const internal::ImagesTextToTextRequest& request);
Span<const internal::ConfigField> config_fields() noexcept;
std::vector<LocatedToken> encode_document(const Tokenizer& tokenizer, std::string_view prompt,
                                          std::string_view ocr_json);

} // namespace trtmc::udop
