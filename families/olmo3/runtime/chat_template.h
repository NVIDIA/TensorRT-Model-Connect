/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <string>
#include <string_view>

namespace trtmc::olmo3 {

std::string render_chat(std::string_view user, std::string_view system_prompt);
std::size_t chat_text_bytes(std::string_view user, std::string_view system_prompt);

} // namespace trtmc::olmo3
