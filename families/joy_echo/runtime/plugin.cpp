/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/joy_echo/runtime/pipeline.h"
#include "families/joy_echo/runtime/sampling.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>
#if TRTMC_JOY_ECHO_HAS_BYOK
#include "trtmc/byok.h"

#include <dlfcn.h>
#include <filesystem>
#include <mutex>
#endif

extern "C" const char* trtmc_joy_echo_register_rms_norm() noexcept {
#if TRTMC_JOY_ECHO_HAS_BYOK
    static std::once_flag once;
    static thread_local std::string error;
    try {
        std::call_once(once, [] {
            Dl_info info{};
            if (!dladdr(reinterpret_cast<const void*>(&trtmc_joy_echo_register_rms_norm), &info) ||
                !info.dli_fname)
                throw std::runtime_error("Joy Echo could not locate its native model library");
            trtmc::load_byok_kernel(std::filesystem::canonical(info.dli_fname).string(),
                                    "joy_echo_rms_norm", "joy_echo.rms_norm_fp32_v1");
        });
        return nullptr;
    } catch (const std::exception& exception) {
        try {
            error = exception.what();
            return error.c_str();
        } catch (...) {
            return "Joy Echo RMSNorm registration failed";
        }
    } catch (...) {
        return "Joy Echo RMSNorm registration failed";
    }
#else
    return "Joy Echo's FP32 RMS normalization requires TVM-FFI BYOK";
#endif
}

extern "C" const char* trtmc_joy_echo_register_precision() noexcept {
#if defined(TRTMC_JOY_ECHO_HAS_PRECISION)
    if (const char* error = trtmc_joy_echo_register_rms_norm())
        return error;
    static std::once_flag once;
    static thread_local std::string error;
    try {
        std::call_once(once, [] {
            Dl_info info{};
            if (!dladdr(reinterpret_cast<const void*>(&trtmc_joy_echo_register_precision), &info) ||
                !info.dli_fname)
                throw std::runtime_error("Joy Echo could not locate its native model library");
            const auto path = std::filesystem::canonical(info.dli_fname).string();
            const char* kernels[] = {"attention",    "linear",     "linear_biasless",
                                     "gelu",         "rotary",     "gemma_norm",
                                     "feature_norm", "layer_norm", "pointwise"};
            for (const std::string kernel : kernels)
                trtmc::load_byok_kernel(path, "joy_echo_" + kernel + "_fp32",
                                        "joy_echo." + kernel + "_fp32_v1");
        });
        return nullptr;
    } catch (const std::exception& exception) {
        try {
            error = exception.what();
            return error.c_str();
        } catch (...) {
            return "Joy Echo precision kernel registration failed";
        }
    } catch (...) {
        return "Joy Echo precision kernel registration failed";
    }
#else
    return "Joy Echo requires a native runtime built with the PyTorch CUDA and CUTLASS headers";
#endif
}

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("joy_echo does not support --kv-cache-size");
    if (context.reader.info().task != "text_to_audio_video")
        throw std::invalid_argument("joy_echo unsupported task");
    auto raw = context.reader.read_section("runtime.json");
    auto config = nlohmann::json::parse(raw.begin(), raw.end());
    if (config.at("height") != 256 || config.at("width") != 256 || config.at("frames") != 9 ||
        config.at("fps") != 25. || config.at("text_tokens") != 1024 ||
        config.at("sample_rate") != 48000 || config.at("audio_channels") != 2 ||
        config.at("audio_samples") != 17280 || config.at("decoder_samples") != 15840 ||
        config.at("sigmas").get<std::vector<float>>() !=
            std::vector<float>(trtmc::joy_echo::kSigmas.begin(), trtmc::joy_echo::kSigmas.end()))
        throw std::invalid_argument("joy_echo requires its complete fixed DMD profile");
    for (const char* name :
         {"text.plan", "denoiser.plan", "video_decoder.plan", "audio_decoder.plan"})
        if (!context.reader.find_section(name))
            throw std::invalid_argument("joy_echo missing component");
#if defined(TRTMC_JOY_ECHO_HAS_PRECISION)
    if (const char* error = trtmc_joy_echo_register_precision())
        throw std::runtime_error(error);
#elif TRTMC_JOY_ECHO_HAS_BYOK
    if (const char* error = trtmc_joy_echo_register_rms_norm())
        throw std::runtime_error(error);
#endif
    auto load = [reader = context.reader, backend = &context.backend](const char* name) {
        auto plan = reader.read_section(name);
        return backend->create_module(plan.data(), plan.size(), {});
    };
    auto tokenizer = context.reader.read_section("tokenizer.json");
    return new trtmc::joy_echo::Pipeline(
        std::move(load),
        trtmc::joy_echo::CreateBpeTokenizer(tokenizer.data(), tokenizer.size(), true));
}
