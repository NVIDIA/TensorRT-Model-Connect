/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

namespace trtmc::mellum_detail {
char32_t read_utf8(const char*& cursor, const char* end);
bool is_letter(char32_t codepoint);
} // namespace trtmc::mellum_detail
