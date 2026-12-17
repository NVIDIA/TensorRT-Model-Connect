/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/olmo_hybrid/runtime/gdn_kernels.h"

#include <new>
#include <stdexcept>
#include <string>

#if TRTMC_OLMO_HYBRID_HAS_GDN_KERNELS
#include "trtmc/byok.h"

#include <dlfcn.h>
#include <filesystem>
#include <mutex>
#endif

namespace trtmc::olmo_hybrid {

void initialize_gdn_kernels() {
#if TRTMC_OLMO_HYBRID_HAS_GDN_KERNELS
    static std::once_flag once;
    std::call_once(once, [] {
        Dl_info info{};
        if (!dladdr(reinterpret_cast<const void*>(&trtmc_olmo_hybrid_initialize_gdn_kernels),
                    &info) ||
            !info.dli_fname)
            throw std::runtime_error("Olmo Hybrid could not locate its native kernel library");
        const auto library = std::filesystem::canonical(info.dli_fname).string();
        load_byok_kernel(library, "olmo_hybrid_gdn_forward", "olmo_hybrid.gdn_forward_v1");
    });
#else
    throw std::runtime_error("Olmo Hybrid dynamic GDN kernels require the TVM-FFI BYOK bridge");
#endif
}

} // namespace trtmc::olmo_hybrid

extern "C" const char* trtmc_olmo_hybrid_initialize_gdn_kernels() noexcept {
    static thread_local std::string error;
    try {
        trtmc::olmo_hybrid::initialize_gdn_kernels();
        return nullptr;
    } catch (const std::bad_alloc&) {
        return "Olmo Hybrid GDN kernel initialization ran out of memory";
    } catch (const std::exception& exception) {
        try {
            error = exception.what();
            return error.c_str();
        } catch (...) {
            return "Olmo Hybrid GDN kernel initialization ran out of memory";
        }
    } catch (...) {
        return "Olmo Hybrid GDN kernel initialization failed";
    }
}

extern "C" std::int64_t trtmc_olmo_hybrid_gdn_workspace_bytes(std::int64_t max_tokens,
                                                              std::int32_t num_heads,
                                                              std::int32_t key_dim,
                                                              std::int32_t value_dim) noexcept {
#if TRTMC_OLMO_HYBRID_HAS_GDN_KERNELS
    return trtmc::olmo_hybrid::gdn_workspace_bytes(max_tokens, num_heads, key_dim, value_dim);
#else
    (void)max_tokens;
    (void)num_heads;
    (void)key_dim;
    (void)value_dim;
    return -1;
#endif
}
