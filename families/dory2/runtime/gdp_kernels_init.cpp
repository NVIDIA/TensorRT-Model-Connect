/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/dory2/runtime/gdp_kernels.h"

#include <new>
#include <stdexcept>
#include <string>

#if TRTMC_DORY2_HAS_GDP_KERNELS
#include <dlfcn.h>
#include <filesystem>
#include <mutex>
#endif

namespace trtmc::dory2 {

#if TRTMC_DORY2_HAS_GDP_KERNELS
namespace {

using LoadByokKernelFn = const char* (*)(const char*, const char*, const char*);

std::filesystem::path find_byok_bridge(const std::filesystem::path& loaded_path,
                                       const std::filesystem::path& canonical_path,
                                       const char* explicit_bridge) {
    if (explicit_bridge != nullptr && explicit_bridge[0] != '\0')
        return std::filesystem::path(explicit_bridge);
    constexpr const char* kBridgeName = "libtrtmc_byok_tvm_ffi.so";
    std::error_code ec;
    const auto staged = loaded_path.parent_path() / kBridgeName;
    if (std::filesystem::is_regular_file(staged, ec))
        return staged;
    ec.clear();
    const auto sibling = canonical_path.parent_path() / kBridgeName;
    if (std::filesystem::is_regular_file(sibling, ec))
        return sibling;
    throw std::runtime_error("Dory2 could not locate libtrtmc_byok_tvm_ffi.so next to " +
                             loaded_path.string() + " or " + canonical_path.string());
}

} // namespace
#endif

void initialize_gdp_kernels(const char* explicit_bridge) {
#if TRTMC_DORY2_HAS_GDP_KERNELS
    static std::once_flag once;
    std::call_once(once, [explicit_bridge] {
        Dl_info info{};
        if (!dladdr(reinterpret_cast<const void*>(&trtmc_dory2_initialize_gdp_kernels), &info) ||
            !info.dli_fname)
            throw std::runtime_error("Dory2 could not locate its native kernel library");
        const auto loaded_path = std::filesystem::path(info.dli_fname);
        const auto canonical_path = std::filesystem::canonical(loaded_path);
        const auto bridge_path = find_byok_bridge(loaded_path, canonical_path, explicit_bridge);
        dlerror();
        void* bridge = dlopen(bridge_path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (bridge == nullptr) {
            const char* err = dlerror();
            throw std::runtime_error("Dory2 failed to load " + bridge_path.string() + ": " +
                                     (err ? err : "unknown dlopen error"));
        }
        dlerror();
        const auto load_kernel =
            reinterpret_cast<LoadByokKernelFn>(dlsym(bridge, "trtmc_load_byok_kernel"));
        const char* sym_err = dlerror();
        if (sym_err != nullptr || load_kernel == nullptr) {
            throw std::runtime_error("Library '" + bridge_path.string() +
                                     "' is missing trtmc_load_byok_kernel");
        }
        if (const char* error =
                load_kernel(canonical_path.c_str(), "dory2_gdp_forward", "dory2.gdp_forward_v1")) {
            throw std::runtime_error(error);
        }
    });
#else
    (void)explicit_bridge;
    throw std::runtime_error("Dory2 dynamic GDP kernels require the TVM-FFI BYOK bridge");
#endif
}

} // namespace trtmc::dory2

extern "C" int trtmc_dory2_has_gdp_kernels() noexcept {
#if TRTMC_DORY2_HAS_GDP_KERNELS
    return 1;
#else
    return 0;
#endif
}

extern "C" const char*
trtmc_dory2_initialize_gdp_kernels_from_bridge(const char* bridge_path) noexcept {
    static thread_local std::string error;
    try {
        trtmc::dory2::initialize_gdp_kernels(bridge_path);
        return nullptr;
    } catch (const std::bad_alloc&) {
        return "Dory2 GDP kernel initialization ran out of memory";
    } catch (const std::exception& exception) {
        try {
            error = exception.what();
            return error.c_str();
        } catch (...) {
            return "Dory2 GDP kernel initialization ran out of memory";
        }
    } catch (...) {
        return "Dory2 GDP kernel initialization failed";
    }
}

extern "C" const char* trtmc_dory2_initialize_gdp_kernels() noexcept {
    return trtmc_dory2_initialize_gdp_kernels_from_bridge(nullptr);
}

extern "C" std::int64_t
trtmc_dory2_gdp_workspace_bytes(std::int64_t max_tokens, std::int32_t num_key_heads,
                                std::int32_t num_value_heads, std::int32_t key_dim,
                                std::int32_t value_dim, std::int32_t num_householder) noexcept {
#if TRTMC_DORY2_HAS_GDP_KERNELS
    return trtmc::dory2::gdp_workspace_bytes(max_tokens, num_key_heads, num_value_heads, key_dim,
                                             value_dim, num_householder);
#else
    (void)max_tokens;
    (void)num_key_heads;
    (void)num_value_heads;
    (void)key_dim;
    (void)value_dim;
    (void)num_householder;
    return -1;
#endif
}
