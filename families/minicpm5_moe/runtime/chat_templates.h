/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <string>

namespace trtmc {

std::string minicpm5_moe_detect_chat_template_format(const std::string& jinja_template);
std::string minicpm5_moe_apply_chat_template(const std::string& format, const std::string& prompt,
                                             bool enable_thinking = true);

} // namespace trtmc
