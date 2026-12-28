/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "trtmc/bundle.h"
#include "trtmc/task.h"

#include <cstdint>

#ifndef TRTMC_FAMILY_EXPORT
#if defined(_WIN32)
#define TRTMC_FAMILY_EXPORT __declspec(dllexport)
#elif defined(__GNUC__) || defined(__clang__)
#define TRTMC_FAMILY_EXPORT __attribute__((visibility("default")))
#else
#define TRTMC_FAMILY_EXPORT
#endif
#endif

namespace trtmc {

class IBackend;

struct FamilyContext {
    const BundleReader& reader;
    IBackend& backend;
    std::uint64_t kv_cache_size_bytes{0};
};

using CreateFamilyFn = ITask* (*)(const FamilyContext& context);
using FamilyStringFn = const char* (*)() noexcept;

inline constexpr const char* kCreateFamilySymbol = "trtmc_create_family";
inline constexpr const char* kFamilyRuntimeVersionSymbol = "trtmc_family_runtime_version";
inline constexpr const char* kFamilyIdSymbol = "trtmc_family_id";

} // namespace trtmc

extern "C" TRTMC_FAMILY_EXPORT trtmc::ITask*
trtmc_create_family(const trtmc::FamilyContext& context);

#ifdef TRTMC_RUNTIME_VERSION_STRING
#define TRTMC_DECLARE_EXTERNAL_FAMILY(FAMILY_ID_LITERAL)                                           \
    extern "C" TRTMC_FAMILY_EXPORT const char* trtmc_family_runtime_version() noexcept {           \
        return TRTMC_RUNTIME_VERSION_STRING;                                                       \
    }                                                                                              \
    extern "C" TRTMC_FAMILY_EXPORT const char* trtmc_family_id() noexcept {                        \
        return FAMILY_ID_LITERAL;                                                                  \
    }
#endif
