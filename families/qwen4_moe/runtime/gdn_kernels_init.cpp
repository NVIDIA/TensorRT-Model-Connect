/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/qwen4_moe/runtime/gdn_kernels.h"

#include <new>
#include <stdexcept>
#include <string>

#if TRTMC_QWEN4_MOE_HAS_GDN_KERNELS
#include "trtmc/byok.h"

#include <dlfcn.h>
#include <filesystem>
#include <mutex>
#endif

namespace trtmc::qwen4_moe {

void initialize_gdn_kernels() {
#if TRTMC_QWEN4_MOE_HAS_GDN_KERNELS
    static std::once_flag once;
    std::call_once(once, [] {
        Dl_info info{};
        if (!dladdr(reinterpret_cast<const void*>(&trtmc_qwen4_moe_initialize_gdn_kernels),
                    &info) ||
            !info.dli_fname)
            throw std::runtime_error("Qwen4-MoE could not locate its native kernel library");
        const auto library = std::filesystem::canonical(info.dli_fname).string();
        load_byok_kernel(library, "qwen4_moe_gdn_forward", "qwen4_moe.gdn_forward_v1");
    });
#else
    throw std::runtime_error("Qwen4-MoE dynamic GDN kernels require the TVM-FFI BYOK bridge");
#endif
}

} // namespace trtmc::qwen4_moe

extern "C" const char* trtmc_qwen4_moe_initialize_gdn_kernels() noexcept {
    static thread_local std::string error;
    try {
        trtmc::qwen4_moe::initialize_gdn_kernels();
        return nullptr;
    } catch (const std::bad_alloc&) {
        return "Qwen4-MoE GDN kernel initialization ran out of memory";
    } catch (const std::exception& exception) {
        try {
            error = exception.what();
            return error.c_str();
        } catch (...) {
            return "Qwen4-MoE GDN kernel initialization ran out of memory";
        }
    } catch (...) {
        return "Qwen4-MoE GDN kernel initialization failed";
    }
}
