/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/swiftformer/runtime/image_preprocess.h"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace trtmc::swiftformer {

struct RuntimeConfig {
    PreprocessConfig preprocess;
    std::int32_t num_classes{0};
    std::vector<std::string> labels;
    std::string vocabulary_id;
};

RuntimeConfig parse_runtime_config(std::string_view data);

} // namespace trtmc::swiftformer
