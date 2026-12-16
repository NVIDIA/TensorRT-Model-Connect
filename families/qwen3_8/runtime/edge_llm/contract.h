/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "trtmc/internal/config.h"
#include "trtmc/task.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace trtmc::qwen3_8::edge_llm {

#if defined(TRTMC_QWEN38_EDGE_0121)
inline constexpr const char* kRelease = "0.12.1";
inline constexpr const char* kRevision = "23aa9e4da4a549f15cf0357e0ab1b1d26071132e";
#elif defined(TRTMC_QWEN38_EDGE_012)
inline constexpr const char* kRelease = "0.12.0";
inline constexpr const char* kRevision = "513dcd18291e587c80928911a480761352f3c2d8";
#else
inline constexpr const char* kRevision = "95515c2f87fba8982db5a519f9022277667b3cc9";
#endif

/// DSpark proposal length excludes the one additional verification token.
inline bool valid_execution_variant(const std::string& variant, int block_size) {
    return (variant == "dspark" && block_size == 7) || (variant == "dflash" && block_size == 8);
}

/// Return whether an artifact is a normalized file below one of the two Edge roots.
inline bool safe_artifact_path(const std::string& name) {
    if (name.find('\\') != std::string::npos || name.find('\0') != std::string::npos)
        return false;
    const std::filesystem::path path(name);
    if (path.is_absolute() || path.filename().empty())
        return false;
    for (const auto& part : path)
        if (part == "." || part == "..")
            return false;
    return path.generic_string() == name &&
           (name.rfind("edge_llm/engine/", 0) == 0 || name.rfind("edge_llm/checkpoint/", 0) == 0);
}

/// Reject invalid sampling settings and controls with no equivalent Edge request API.
inline void validate_generation(const TextGenerationConfig& c) {
    if (!std::isfinite(c.temperature) || c.temperature < 0 || !std::isfinite(c.top_p) ||
        c.top_p <= 0 || c.top_p > 1 || c.top_k < 0 || !std::isfinite(c.repetition_penalty) ||
        c.repetition_penalty <= 0)
        throw std::invalid_argument("Invalid Qwen3.8 Edge sampling parameters");
#ifndef TRTMC_QWEN38_EDGE_0121
    if (c.repetition_penalty != 1)
        throw std::invalid_argument("Qwen3.8 Edge repetition penalty requires 0.12.1");
#endif
    if (c.min_p != 0 || c.seed != -1 || c.eos_token_id != -1 || !c.lora_adapter_id.empty() ||
        !c.system_prompt.empty() || c.stop_on_boxed_answer ||
        (c.text_generation_mode != "auto" && c.text_generation_mode != "autoregressive") ||
        c.source_language_token_id != -1 || c.forced_bos_token_id != -1 || c.guidance_scale != -1 ||
        c.cfg_scale != -1 || c.num_steps != -1 || c.sde_gamma != -1 || !c.initial_latents.empty() ||
        !c.condition_latents.empty() || !c.condition_mask.empty() || !c.sampling_steps.empty() ||
        !c.sde_noises.empty() || c.block_length != 0 || c.confidence_threshold != -1)
        throw std::invalid_argument(
            "Requested generation controls are unsupported by Qwen3.8 Edge");
}

/// Enforce prompt and total capacity without allowing Edge to silently clip generation.
inline void validate_capacity(int prompt_tokens, int input_limit, int capacity,
                              std::int64_t generated_tokens) {
    if (prompt_tokens <= 0 || prompt_tokens > input_limit || generated_tokens <= 0 ||
        generated_tokens > static_cast<std::int64_t>(capacity) - prompt_tokens)
        throw internal::ConfigError("Qwen3.8 Edge prompt and generation exceed bundle capacity");
}

/// Validate external normalized-float HWC images before multiplying dimensions or allocating.
inline std::size_t image_elements(const float* pixels, std::int32_t height, std::int32_t width) {
    if (!pixels && height == 0 && width == 0)
        return 0;
    if (!pixels || height <= 0 || width <= 0)
        throw std::invalid_argument("Qwen3.8 Edge image requires pixels and positive dimensions");
    const auto h = static_cast<std::size_t>(height);
    const auto w = static_cast<std::size_t>(width);
    const auto maximum =
        std::min(std::numeric_limits<std::size_t>::max() / sizeof(float),
                 static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max()));
    if (w > maximum / 3 || h > maximum / (w * 3))
        throw std::invalid_argument("Qwen3.8 Edge image dimensions overflow");
    return h * w * 3;
}

/// Preserve native float-to-byte rounding and clamping; preprocessing belongs to Edge.
inline std::vector<std::uint8_t> image_bytes(const float* pixels, std::int32_t height,
                                             std::int32_t width) {
    const auto size = image_elements(pixels, height, width);
    std::vector<std::uint8_t> result(size);
    for (std::size_t i = 0; i < size; ++i) {
        if (!std::isfinite(pixels[i]))
            throw std::invalid_argument("Qwen3.8 Edge image contains non-finite pixels");
        result[i] =
            static_cast<std::uint8_t>(std::round(std::clamp(pixels[i], 0.0F, 1.0F) * 255.0F));
    }
    return result;
}

} // namespace trtmc::qwen3_8::edge_llm
