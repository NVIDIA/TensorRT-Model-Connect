/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "trtmc/task.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

namespace trtmc::cosmos3_edge::edge_llm {

#ifdef TRTMC_COSMOS3_EDGE_PATCH_1
inline constexpr const char* kRelease = "0.12.1";
inline constexpr const char* kRevision = "23aa9e4da4a549f15cf0357e0ab1b1d26071132e";
#elif defined(TRTMC_COSMOS3_EDGE_012)
inline constexpr const char* kRelease = "0.12.0";
inline constexpr const char* kRevision = "513dcd18291e587c80928911a480761352f3c2d8";
#else
inline constexpr const char* kRevision = "95515c2f87fba8982db5a519f9022277667b3cc9";
#endif

/// Reject a marker from a different SDK; legacy direct bundles have no flow field.
inline bool accepts_marker(const nlohmann::json& marker) {
    const auto& revision = marker.at("edge_revision");
    const auto flow = marker.value("build_flow", std::string("checkpoint-direct"));
#ifdef TRTMC_COSMOS3_EDGE_PATCH_1
    if (flow != "checkpoint-direct" && flow != "onnx")
        return false;
#else
    if (flow != "checkpoint-direct")
        return false;
#endif
#ifdef TRTMC_COSMOS3_EDGE_012
    return marker.at("edge_release") == kRelease && (revision.is_null() || revision == kRevision);
#else
    return revision == kRevision;
#endif
}

/// Return whether an artifact is a normalized file below one of the two Edge roots.
inline bool safe_artifact_path(const std::string& name) {
    if (name.find('\\') != std::string::npos || name.find('\0') != std::string::npos)
        return false;
    const std::filesystem::path path(name);
    if (path.is_absolute() || path.filename().empty())
        return false;
    for (const auto& part : path)
        if (part == "." || part == "..")
            return false;
    return path.generic_string() == name &&
           (name.rfind("edge_llm/engine/", 0) == 0 || name.rfind("edge_llm/checkpoint/", 0) == 0);
}

} // namespace trtmc::cosmos3_edge::edge_llm
