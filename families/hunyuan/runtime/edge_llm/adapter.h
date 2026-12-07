/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "trtmc/bundle.h"
#include "trtmc/task.h"

#include <nlohmann/json_fwd.hpp>

namespace trtmc::hunyuan::edge_llm {

/// Test the bundle producer receipt against the SDK linked into this family DSO.
bool accepts_release(const nlohmann::json& marker);

/// Create a persistent Edge task from a self-contained bundle; throws on load failure.
ITask* create(const BundleReader& bundle);

} // namespace trtmc::hunyuan::edge_llm
