/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "trtmc/bundle.h"
#include "trtmc/task.h"

#include <nlohmann/json_fwd.hpp>

namespace trtmc::phi4_multimodal::edge_llm {

/// Check producer provenance against the SDK linked into this family runtime.
bool accepts_release(const nlohmann::json& marker);

/// Create a persistent Edge task from a self-contained bundle; throws on load failure.
ITask* create(const BundleReader& bundle);

} // namespace trtmc::phi4_multimodal::edge_llm
