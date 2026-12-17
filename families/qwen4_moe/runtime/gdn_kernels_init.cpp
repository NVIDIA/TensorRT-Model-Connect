/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/qwen4_moe/runtime/gdn_kernels.h"

#include <new>
#include <stdexcept>
#include <string>

#if TRTMC_QWEN4_MOE_HAS_GDN_KERNELS
#include <dlfcn.h>
#include <filesystem>
#include <mutex>
#endif

namespace trtmc::qwen4_moe {

#if TRTMC_QWEN4_MOE_HAS_GDN_KERNELS
namespace {

using LoadByokKernelFn = const char* (*)(const char*, const char*, const char*) noexcept;

std::filesystem::path find_byok_bridge(const std::filesystem::path& loaded_path,
                                       const std::filesystem::path& canonical_path) {
    constexpr const char* kBridgeName = "libtrtmc_byok_tvm_ffi.so";
    std::error_code ec;
    const auto staged = loaded_path.parent_path() / kBridgeName;
    if (std::filesystem::is_regular_file(staged, ec))
        return std::filesystem::canonical(staged);
    ec.clear();
    const auto sibling = canonical_path.parent_path() / kBridgeName;
    if (std::filesystem::is_regular_file(sibling, ec))
        return std::filesystem::canonical(sibling);
    throw std::runtime_error("Qwen4-MoE could not locate libtrtmc_byok_tvm_ffi.so next to " +
                             loaded_path.string() + " or " + canonical_path.string());
}

} // namespace
#endif

void initialize_gdn_kernels() {
#if TRTMC_QWEN4_MOE_HAS_GDN_KERNELS
    static std::once_flag once;
    std::call_once(once, [] {
        Dl_info info{};
        if (!dladdr(reinterpret_cast<const void*>(&trtmc_qwen4_moe_initialize_gdn_kernels),
                    &info) ||
            !info.dli_fname)
            throw std::runtime_error("Qwen4-MoE could not locate its native kernel library");
        const auto loaded_path = std::filesystem::path(info.dli_fname);
        const auto canonical_path = std::filesystem::canonical(loaded_path);
        const auto bridge_path = find_byok_bridge(loaded_path, canonical_path);
        dlerror();
        void* bridge = dlopen(bridge_path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (bridge == nullptr) {
            const char* err = dlerror();
            throw std::runtime_error("Qwen4-MoE failed to load " + bridge_path.string() + ": " +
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
        if (const char* error = load_kernel(canonical_path.c_str(), "qwen4_moe_gdn_forward",
                                            "qwen4_moe.gdn_forward_v1")) {
            throw std::runtime_error(error);
        }
    });
#else
    throw std::runtime_error("Qwen4-MoE dynamic GDN kernels require the TVM-FFI BYOK bridge");
#endif
}

} // namespace trtmc::qwen4_moe

extern "C" int trtmc_qwen4_moe_has_gdn_kernels() noexcept {
#if TRTMC_QWEN4_MOE_HAS_GDN_KERNELS
    return 1;
#else
    return 0;
#endif
}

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
