/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "families/flux/runtime/plugin_helpers.h"

#include <map>
#include <nlohmann/json.hpp>

namespace trtmc::flux {

nlohmann::json parse_plan_runtime(const std::string& text);

// This reader borrows the factory's already-open bundle. It retains only section
// metadata; individual serialized plans live for one backend deserialization.
class PlanSections {
  public:
    PlanSections(const BundleReader& bundle, const nlohmann::json& runtime);
    LoadedModule load(IBackend* backend, const std::string& role,
                      const ModuleCreateOptions& options) const;
    bool chunked() const noexcept { return !plans_.empty(); }

  private:
    std::vector<char> read(const std::string& role) const;
    struct Plan {
        std::size_t length{};
        std::vector<const BundleSectionInfo*> parts;
        std::size_t seen{};
    };
    const BundleReader& bundle_;
    std::map<std::string, Plan> plans_;
};
} // namespace trtmc::flux
