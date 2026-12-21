/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <iosfwd>
#include <vector>

namespace trtmc::musicflamingo {

std::vector<float> read_pcm16_wav(std::istream& source);
std::vector<float> read_pcm16_wav(const char* path);

} // namespace trtmc::musicflamingo
