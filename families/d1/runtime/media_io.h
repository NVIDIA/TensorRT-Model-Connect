/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "families/d1/runtime/decision.h"
#include "trtmc/task.h"

#include <filesystem>

namespace trtmc::d1 {
// A decision record file: its "images" entries (paths relative to the file) are decoded to RGB and
// moved into the request; the rest of the record becomes the request document.
StructuredDecisionRequest read_request(const std::filesystem::path& path);

// The same, reading every image's size from its header and checking the sizes against `limits`
// before any image is decoded.
StructuredDecisionRequest read_request(const std::filesystem::path& path,
                                       const RequestLimits& limits);
} // namespace trtmc::d1
