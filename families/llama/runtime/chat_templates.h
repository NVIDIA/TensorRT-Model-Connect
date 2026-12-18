/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <string>
#include <string_view>

namespace trtmc {

// Select the caller bytes retained by this checkpoint's user-message template.
std::string_view llama_user_content(std::string_view prompt, std::string_view format,
                                    bool use_chat_template);
std::string llama_detect_chat_template_format(const std::string& jinja_template);
std::string llama_apply_chat_template(const std::string& format, const std::string& prompt,
                                      bool enable_thinking = true);

} // namespace trtmc
