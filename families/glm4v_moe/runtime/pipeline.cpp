/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/glm4v_moe/runtime/pipeline.h"

#include "families/glm4v_moe/runtime/positions.h"
#include "families/glm4v_moe/runtime/preprocess.h"

#include <cmath>
#include <stdexcept>
#include <unicode/utf8.h>

namespace trtmc::glm4v_moe {
namespace {
Tensor tensor(void* p, std::vector<std::int64_t> shape, DType type = DType::kBFloat16) {
    Tensor t;
    t.data = p;
    t.shape = std::move(shape);
    t.dtype = type;
    return t;
}
std::vector<std::uint16_t> bf16(const TensorMap& map, const std::string& name,
                                const std::vector<std::int64_t>& shape) {
    const auto it = map.find(name);
    if (it == map.end() || !it->second.data || it->second.dtype != DType::kBFloat16 ||
        it->second.shape != shape)
        throw std::runtime_error("glm4v_moe invalid engine output " + name);
    const auto* p = static_cast<const std::uint16_t*>(it->second.data);
    std::vector<std::uint16_t> result(p, p + it->second.numel());
    for (const auto bits : result)
        if ((bits & 0x7f80U) == 0x7f80U)
            throw std::runtime_error("glm4v_moe nonfinite hidden state");
    return result;
}
void utf8(const std::string& text) {
    if (text.size() > 16384)
        throw std::invalid_argument("glm4v_moe text exceeds its input profile");
    int32_t cursor = 0;
    while (cursor < static_cast<int32_t>(text.size())) {
        UChar32 cp;
        U8_NEXT(text.data(), cursor, static_cast<int32_t>(text.size()), cp);
        if (cp < 0)
            throw std::invalid_argument("glm4v_moe requires valid UTF-8");
    }
}
} // namespace
Pipeline::Pipeline(BundleReader reader, IBackend& backend, Tokenizer tokenizer)
    : reader_(std::move(reader)), backend_(backend), tokenizer_(std::move(tokenizer)) {
    for (const auto* name : {"vision.plan", "embedding.plan", "head.plan"})
        if (!reader_.find_section(name))
            throw std::runtime_error("glm4v_moe missing engine section");
    for (int i = 0; i < 46; ++i)
        if (!reader_.find_section("decoder_" + std::to_string(i) + ".plan"))
            throw std::runtime_error("glm4v_moe missing decoder section");
}
std::unique_ptr<ITrtModule> Pipeline::load(const std::string& name) {
    const auto bytes = reader_.read_section(name);
    auto module = backend_.create_module(bytes.data(), bytes.size(), {});
    if (!module || !module->ok())
        throw std::runtime_error("glm4v_moe failed to load " + name);
    return module;
}
std::int32_t Pipeline::predict(std::vector<std::int32_t>& ids, std::vector<std::uint16_t>& images) {
    const auto n = static_cast<std::int64_t>(ids.size());
    auto positions = image_positions(ids, static_cast<int>(n));
    std::vector<std::uint16_t> mask(n * n, 0);
    for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n; ++j)
            mask[i * n + j] = 0xff7fU;
    std::vector<std::uint16_t> values;
    {
        auto module = load("embedding.plan");
        values = bf16(module->forward({{"input_ids", tensor(ids.data(), {1, n}, DType::kInt32)},
                                       {"image_indices", tensor(positions.image_indices.data(),
                                                                {1, n}, DType::kInt32)},
                                       {"image_features", tensor(images.data(), {1, 64, 4096})}}),
                      "hidden", {1, n, 4096});
    }
    for (int i = 0; i < 46; ++i) {
        auto module = load("decoder_" + std::to_string(i) + ".plan");
        values =
            bf16(module->forward(
                     {{"hidden", tensor(values.data(), {1, n, 4096})},
                      {"positions", tensor(positions.coordinates.data(), {3, n}, DType::kInt32)},
                      {"attention_bias", tensor(mask.data(), {1, 1, n, n})}}),
                 "next_hidden", {1, n, 4096});
    }
    auto module = load("head.plan");
    const auto output =
        module->forward({{"hidden", tensor(values.data() + (n - 1) * 4096, {1, 1, 4096})}});
    const auto logits = output.find("logits"), token = output.find("token");
    if (logits == output.end() || !logits->second.data || logits->second.dtype != DType::kFloat32 ||
        logits->second.shape != std::vector<std::int64_t>{1, 1, 151552} || token == output.end() ||
        !token->second.data || token->second.dtype != DType::kInt32 ||
        token->second.shape != std::vector<std::int64_t>{1, 1, 1})
        throw std::runtime_error("glm4v_moe invalid head output");
    const auto* scores = static_cast<const float*>(logits->second.data);
    for (int i = 0; i < 151552; ++i)
        if (!std::isfinite(scores[i]))
            throw std::runtime_error("glm4v_moe nonfinite logits");
    const auto result = *static_cast<const std::int32_t*>(token->second.data);
    if (result < 0 || result >= 151552)
        throw std::runtime_error("glm4v_moe token outside vocabulary");
    return result;
}
TextResult Pipeline::generate(const std::string& prompt, const float* pixels, int height, int width,
                              const TextGenerationConfig& c) {
    if (c.max_new_tokens < 1 || c.max_new_tokens > 8 ||
        (c.temperature != 0 && c.temperature != 1) || c.top_k != 1 || c.top_p != 1 ||
        c.min_p != 0 || c.repetition_penalty != 1 || c.seed < -1 ||
        (c.eos_token_id != -1 && c.eos_token_id != 151329 && c.eos_token_id != 151336 &&
         c.eos_token_id != 151338) ||
        c.block_length != 0 || c.confidence_threshold != -1 || c.source_language_token_id != -1 ||
        c.forced_bos_token_id != -1 || c.guidance_scale != -1 || c.cfg_scale != -1 ||
        c.sde_gamma != -1 || c.num_steps != -1 || !c.initial_latents.empty() ||
        !c.condition_latents.empty() || !c.condition_mask.empty() || !c.sampling_steps.empty() ||
        !c.sde_noises.empty() || !c.lora_adapter_id.empty() || c.stop_on_boxed_answer ||
        c.text_generation_mode != "auto" ||
        (!c.use_chat_template && (!c.system_prompt.empty() || !c.enable_thinking)) ||
        height != 224 || width != 224)
        throw std::invalid_argument(
            "glm4v_moe supports greedy generation with one 224x224 image and 1-8 new tokens");
    utf8(prompt);
    utf8(c.system_prompt);
    auto ids =
        tokenizer_.encode_prompt(prompt, c.use_chat_template, c.system_prompt, c.enable_thinking);
    if (ids.size() + static_cast<std::size_t>(c.max_new_tokens) > 128)
        throw std::invalid_argument("glm4v_moe image, prompt and output exceed 128 tokens");
    auto prepared = preprocess(pixels, height, width);
    std::vector<std::uint16_t> features;
    {
        auto module = load("vision.plan");
        features = bf16(module->forward({{"pixel_values",
                                          tensor(prepared.data(), {256, 1176}, DType::kFloat32)}}),
                        "image_features", {1, 64, 4096});
    }
    TextResult result;
    for (int i = 0; i < c.max_new_tokens; ++i) {
        const auto next = predict(ids, features);
        result.token_ids.push_back(next);
        // A generated image placeholder terminates the text continuation.
        if (next == kImageTokenId || c.eos_token_id == next ||
            (c.eos_token_id == -1 && (next == 151329 || next == 151336 || next == 151338)))
            break;
        ids.push_back(next);
    }
    result.text = tokenizer_.decode(result.token_ids);
    return result;
}
} // namespace trtmc::glm4v_moe
