/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/qwen3_5_moe/runtime/gdn_kernels.h"

#include <new>
#include <stdexcept>
#include <string>

#if TRTMC_QWEN3_5_MOE_HAS_GDN_KERNELS
#include "trtmc/byok.h"

#include <dlfcn.h>
#include <filesystem>
#include <mutex>
#endif

namespace trtmc::qwen3_5_moe {

void initialize_gdn_kernels() {
#if TRTMC_QWEN3_5_MOE_HAS_GDN_KERNELS
    static std::once_flag once;
    std::call_once(once, [] {
        Dl_info info{};
        if (!dladdr(reinterpret_cast<const void*>(&trtmc_qwen3_5_moe_initialize_gdn_kernels),
                    &info) ||
            !info.dli_fname)
            throw std::runtime_error("Qwen3.5-MoE could not locate its native kernel library");
        const auto library = std::filesystem::canonical(info.dli_fname).string();
        load_byok_kernel(library, "qwen3_5_moe_gdn_forward", "qwen3_5_moe.gdn_forward_v1");
    });
#else
    throw std::runtime_error("Qwen3.5-MoE dynamic GDN kernels require the TVM-FFI BYOK bridge");
#endif
}

} // namespace trtmc::qwen3_5_moe

extern "C" const char* trtmc_qwen3_5_moe_initialize_gdn_kernels() noexcept {
    static thread_local std::string error;
    try {
        trtmc::qwen3_5_moe::initialize_gdn_kernels();
        return nullptr;
    } catch (const std::bad_alloc&) {
        return "Qwen3.5-MoE GDN kernel initialization ran out of memory";
    } catch (const std::exception& exception) {
        try {
            error = exception.what();
            return error.c_str();
        } catch (...) {
            return "Qwen3.5-MoE GDN kernel initialization ran out of memory";
        }
    } catch (...) {
        return "Qwen3.5-MoE GDN kernel initialization failed";
    }
}

extern "C" std::int64_t trtmc_qwen3_5_moe_gdn_workspace_bytes(std::int64_t max_tokens,
                                                              std::int32_t conv_dim,
                                                              std::int32_t num_heads,
                                                              std::int32_t head_dim) noexcept {
#if TRTMC_QWEN3_5_MOE_HAS_GDN_KERNELS
    return trtmc::qwen3_5_moe::gdn_workspace_bytes(max_tokens, conv_dim, num_heads, head_dim);
#else
    (void)max_tokens;
    (void)conv_dim;
    (void)num_heads;
    (void)head_dim;
    return -1;
#endif
}
