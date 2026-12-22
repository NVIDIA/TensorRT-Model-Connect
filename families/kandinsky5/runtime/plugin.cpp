/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/kandinsky5/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string_view>

#ifdef TRTMC_KANDINSKY5_HAS_BYOK
#include "trtmc/byok.h"

#include <dlfcn.h>
#include <filesystem>
#endif

extern "C" const char* trtmc_kandinsky5_register_rotary() noexcept {
#ifdef TRTMC_KANDINSKY5_HAS_BYOK
    try {
        static const bool registered = [] {
            Dl_info info{};
            if (!dladdr(reinterpret_cast<const void*>(&trtmc_kandinsky5_register_rotary), &info) ||
                !info.dli_fname) {
                throw std::runtime_error("Kandinsky 5 could not locate its native model library");
            }
            trtmc::load_byok_kernel(std::filesystem::canonical(info.dli_fname).string(),
                                    "kandinsky5_rotary", "kandinsky5.rotary_fp32_v1");
            return true;
        }();
        static_cast<void>(registered);
        return nullptr;
    } catch (const std::exception& exception) {
        try {
            static thread_local std::string error;
            error = exception.what();
            return error.c_str();
        } catch (...) {
            return "Kandinsky 5 rotary registration failed";
        }
    } catch (...) {
        return "Kandinsky 5 rotary registration failed";
    }
#else
    return "Kandinsky 5 FP32 rotary requires TVM-FFI BYOK";
#endif
}

extern "C" const char* trtmc_kandinsky5_register_precision() noexcept {
#ifdef TRTMC_KANDINSKY5_HAS_BYOK
    try {
        static const bool registered = [] {
            Dl_info info{};
            if (!dladdr(reinterpret_cast<const void*>(&trtmc_kandinsky5_register_precision),
                        &info) ||
                !info.dli_fname) {
                throw std::runtime_error("Kandinsky 5 could not locate its native model library");
            }
            const auto library = std::filesystem::canonical(info.dli_fname).parent_path() /
                                 "libtrtmc_kandinsky5_precision_native_plugin.so";
            for (const std::string_view operation :
                 {"attention", "masked_attention", "rms_norm", "layer_norm", "linear",
                  "unbiased_linear", "separate_mul_add", "activation", "causal_attention",
                  "quick_gelu", "qwen_rms", "qwen_attention"}) {
                trtmc::load_byok_kernel(library.string(), "kandinsky5_" + std::string(operation),
                                        "kandinsky5." + std::string(operation) + "_fp32_v1");
            }
            return true;
        }();
        static_cast<void>(registered);
        return nullptr;
    } catch (const std::exception& exception) {
        try {
            static thread_local std::string error;
            error = exception.what();
            return error.c_str();
        } catch (...) {
            return "Kandinsky 5 precision registration failed";
        }
    } catch (...) {
        return "Kandinsky 5 precision registration failed";
    }
#else
    return "Kandinsky 5 FP32 precision kernels requires TVM-FFI BYOK";
#endif
}

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("kandinsky5 does not support --kv-cache-size");
    if (context.reader.info().task != "text_to_image")
        throw std::invalid_argument("kandinsky5 bundle task is unsupported");
    const auto raw = context.reader.read_section("runtime.json");
    const auto j = nlohmann::json::parse(raw.begin(), raw.end());
    if (j.value("requires_rotary_kernel", false)) {
        if (const auto* error = trtmc_kandinsky5_register_rotary()) {
            throw std::runtime_error(error);
        }
    }
    if (j.value("requires_precision_kernels", false)) {
        if (const auto* error = trtmc_kandinsky5_register_precision()) {
            throw std::runtime_error(error);
        }
    }
    trtmc::kandinsky5::RuntimeConfig config;
    config.height = j.at("height");
    config.width = j.at("width");
    config.latent_channels = j.at("latent_channels");
    config.latent_side = j.at("latent_side");
    config.text_tokens = j.at("text_tokens");
    config.text_width = j.at("text_width");
    config.prompt_prefix = j.at("prompt_prefix");
    config.prompt_suffix = j.at("prompt_suffix");
    config.pad_token_id = j.at("pad_token_id");
    config.clip_eos_token_id = j.at("clip_eos_token_id");
    config.clip_pad_token_id = j.at("clip_pad_token_id");
    const auto& schedules = j.at("schedules");
    config.schedules.resize(schedules.size());
    for (size_t count = 1; count < schedules.size(); ++count) {
        const auto time = schedules[count].at("time").get<std::vector<float>>();
        const auto delta = schedules[count].at("delta").get<std::vector<float>>();
        if (time.size() != count || delta.size() != count)
            throw std::invalid_argument("kandinsky5 malformed schedule arrays");
        for (size_t i = 0; i < count; ++i)
            config.schedules[count].push_back({time[i], delta[i]});
    }
    const auto tokenizer = context.reader.read_section("tokenizer.json");
    const auto clip_tokenizer = context.reader.read_section("clip_tokenizer.json");
    auto engine = [&](const char* name) {
        auto plan = context.reader.read_section(name);
        return context.backend.create_module(plan.data(), plan.size(), {});
    };
    return new trtmc::kandinsky5::Pipeline(
        engine("text.plan"), engine("clip.plan"), engine("denoiser.plan"), engine("decoder.plan"),
        trtmc::kandinsky5::CreateBpeTokenizer(tokenizer.data(), tokenizer.size(), false),
        trtmc::kandinsky5::CreateBpeTokenizer(clip_tokenizer.data(), clip_tokenizer.size(), true),
        std::move(config));
}
