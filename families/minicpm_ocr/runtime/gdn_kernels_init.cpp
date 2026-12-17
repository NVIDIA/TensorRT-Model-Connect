/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/minicpm_ocr/runtime/gdn_kernels.h"

#include <new>
#include <stdexcept>
#include <string>

#if TRTMC_MINICPM_OCR_HAS_GDN_KERNELS
#include "trtmc/byok.h"

#include <dlfcn.h>
#include <filesystem>
#include <mutex>
#endif

namespace trtmc::minicpm_ocr {

void initialize_gdn_kernels() {
#if TRTMC_MINICPM_OCR_HAS_GDN_KERNELS
    static std::once_flag once;
    std::call_once(once, [] {
        Dl_info info{};
        if (!dladdr(reinterpret_cast<const void*>(&trtmc_minicpm_ocr_initialize_gdn_kernels),
                    &info) ||
            !info.dli_fname)
            throw std::runtime_error("MiniCPM-OCR could not locate its native kernel library");
        const auto library = std::filesystem::canonical(info.dli_fname).string();
        load_byok_kernel(library, "minicpm_ocr_gdn_forward", "minicpm_ocr.gdn_forward_v1");
    });
#else
    throw std::runtime_error("MiniCPM-OCR dynamic GDN kernels require the TVM-FFI BYOK bridge");
#endif
}

} // namespace trtmc::minicpm_ocr

extern "C" const char* trtmc_minicpm_ocr_initialize_gdn_kernels() noexcept {
    static thread_local std::string error;
    try {
        trtmc::minicpm_ocr::initialize_gdn_kernels();
        return nullptr;
    } catch (const std::bad_alloc&) {
        return "MiniCPM-OCR GDN kernel initialization ran out of memory";
    } catch (const std::exception& exception) {
        try {
            error = exception.what();
            return error.c_str();
        } catch (...) {
            return "MiniCPM-OCR GDN kernel initialization ran out of memory";
        }
    } catch (...) {
        return "MiniCPM-OCR GDN kernel initialization failed";
    }
}

extern "C" std::int64_t trtmc_minicpm_ocr_gdn_workspace_bytes(std::int64_t max_tokens,
                                                              std::int32_t conv_dim,
                                                              std::int32_t num_heads,
                                                              std::int32_t head_dim) noexcept {
#if TRTMC_MINICPM_OCR_HAS_GDN_KERNELS
    return trtmc::minicpm_ocr::gdn_workspace_bytes(max_tokens, conv_dim, num_heads, head_dim);
#else
    (void)max_tokens;
    (void)conv_dim;
    (void)num_heads;
    (void)head_dim;
    return -1;
#endif
}
