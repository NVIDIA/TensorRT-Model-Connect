/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/qwen3_5/runtime/gdn_kernels.h"

#include <new>
#include <stdexcept>
#include <string>

#if TRTMC_QWEN3_5_HAS_GDN_KERNELS
#include <dlfcn.h>
#include <filesystem>
#include <mutex>
#endif

namespace trtmc::qwen3_5 {

#if TRTMC_QWEN3_5_HAS_GDN_KERNELS
namespace {

using LoadByokKernelFn = const char* (*)(const char*, const char*, const char*) noexcept;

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
    throw std::runtime_error("Qwen3.5 could not locate libtrtmc_byok_tvm_ffi.so next to " +
                             loaded_path.string() + " or " + canonical_path.string());
}

} // namespace
#endif

void initialize_gdn_kernels(const char* explicit_bridge) {
#if TRTMC_QWEN3_5_HAS_GDN_KERNELS
    static std::once_flag once;
    std::call_once(once, [explicit_bridge] {
        Dl_info info{};
        if (!dladdr(reinterpret_cast<const void*>(&trtmc_qwen3_5_initialize_gdn_kernels), &info) ||
            !info.dli_fname)
            throw std::runtime_error("Qwen3.5 could not locate its native kernel library");
        const auto loaded_path = std::filesystem::path(info.dli_fname);
        const auto canonical_path = std::filesystem::canonical(loaded_path);
        const auto bridge_path = find_byok_bridge(loaded_path, canonical_path, explicit_bridge);
        dlerror();
        void* bridge = dlopen(bridge_path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (bridge == nullptr) {
            const char* err = dlerror();
            throw std::runtime_error("Qwen3.5 failed to load " + bridge_path.string() + ": " +
                                     (err ? err : "unknown dlopen error"));
        }
        dlerror();
        const auto get_stream =
            reinterpret_cast<TvmFfiGetStreamFn>(dlsym(bridge, "TVMFFIEnvGetStream"));
        const char* stream_err = dlerror();
        dlerror();
        const auto set_error =
            reinterpret_cast<TvmFfiSetErrorFn>(dlsym(bridge, "TVMFFIErrorSetRaisedFromCStr"));
        const char* set_err_sym = dlerror();
        if (stream_err != nullptr || get_stream == nullptr || set_err_sym != nullptr ||
            set_error == nullptr) {
            throw std::runtime_error("Library '" + bridge_path.string() +
                                     "' is missing required TVM-FFI C runtime symbols");
        }
        bind_tvm_ffi_env(get_stream, set_error);

        dlerror();
        const auto load_kernel =
            reinterpret_cast<LoadByokKernelFn>(dlsym(bridge, "trtmc_load_byok_kernel"));
        const char* sym_err = dlerror();
        if (sym_err != nullptr || load_kernel == nullptr) {
            throw std::runtime_error("Library '" + bridge_path.string() +
                                     "' is missing trtmc_load_byok_kernel");
        }
        if (const char* error = load_kernel(canonical_path.c_str(), "qwen3_5_gdn_forward",
                                            "qwen3_5.gdn_forward_v1")) {
            throw std::runtime_error(error);
        }
    });
#else
    (void)explicit_bridge;
    throw std::runtime_error("Qwen3.5 dynamic GDN kernels require the TVM-FFI BYOK bridge");
#endif
}

} // namespace trtmc::qwen3_5

extern "C" int trtmc_qwen3_5_has_gdn_kernels() noexcept {
#if TRTMC_QWEN3_5_HAS_GDN_KERNELS
    return 1;
#else
    return 0;
#endif
}

extern "C" const char*
trtmc_qwen3_5_initialize_gdn_kernels_from_bridge(const char* bridge_path) noexcept {
    static thread_local std::string error;
    try {
        trtmc::qwen3_5::initialize_gdn_kernels(bridge_path);
        return nullptr;
    } catch (const std::bad_alloc&) {
        return "Qwen3.5 GDN kernel initialization ran out of memory";
    } catch (const std::exception& exception) {
        try {
            error = exception.what();
            return error.c_str();
        } catch (...) {
            return "Qwen3.5 GDN kernel initialization ran out of memory";
        }
    } catch (...) {
        return "Qwen3.5 GDN kernel initialization failed";
    }
}

extern "C" const char* trtmc_qwen3_5_initialize_gdn_kernels() noexcept {
    return trtmc_qwen3_5_initialize_gdn_kernels_from_bridge(nullptr);
}

extern "C" std::int64_t trtmc_qwen3_5_gdn_workspace_bytes(std::int64_t max_tokens,
                                                          std::int32_t conv_dim,
                                                          std::int32_t num_heads,
                                                          std::int32_t head_dim) noexcept {
#if TRTMC_QWEN3_5_HAS_GDN_KERNELS
    return trtmc::qwen3_5::gdn_workspace_bytes(max_tokens, conv_dim, num_heads, head_dim);
#else
    (void)max_tokens;
    (void)conv_dim;
    (void)num_heads;
    (void)head_dim;
    return -1;
#endif
}
