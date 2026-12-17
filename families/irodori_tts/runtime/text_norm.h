/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <optional>
#include <string>
#include <string_view>

namespace trtmc::irodori_tts {

std::string strip_annotation_tags(std::string_view text);
std::optional<std::string> tag_dropout_text(std::string_view text);
std::string strip_outer_brackets(std::string_view text);
std::string normalize_text(std::string_view text, bool preserve_tags = false);
std::string trim_whitespace(std::string_view text);

} // namespace trtmc::irodori_tts
