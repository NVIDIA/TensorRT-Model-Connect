/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "trtmc/bundle.h"
#include "trtmc/task.h"

#include <cstdint>
#include <string>

namespace trtmc {

class IBackend;

struct FamilyContext {
    const BundleReader& reader;
    IBackend& backend;
    std::uint64_t kv_cache_size_bytes{0};
    std::string runtime_cache_path{};
    bool cuda_graphs{false};
};

using CreateFamilyFn = ITask* (*)(const FamilyContext& context);

inline constexpr const char* kCreateFamilySymbol = "trtmc_create_family";

} // namespace trtmc

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context);
