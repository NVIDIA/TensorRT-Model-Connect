/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/hunyuan_moe/runtime/pipeline.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <unicode/utf8.h>

namespace trtmc::hunyuan_moe {
namespace {
Tensor tensor(void* p, std::vector<std::int64_t> shape, DType type = DType::kBFloat16) {
    Tensor t;
    t.data = p;
    t.shape = std::move(shape);
    t.dtype = type;
    return t;
}
std::vector<std::uint16_t> hidden(const TensorMap& map, const std::string& name, std::int64_t n) {
    const auto it = map.find(name);
    if (it == map.end() || !it->second.data || it->second.dtype != DType::kBFloat16 ||
        it->second.shape != std::vector<std::int64_t>{1, n, 4096})
        throw std::runtime_error("hunyuan_moe invalid engine output " + name);
    const auto* p = static_cast<const std::uint16_t*>(it->second.data);
    std::vector<std::uint16_t> result(p, p + it->second.numel());
    for (const auto bits : result)
        if ((bits & 0x7f80U) == 0x7f80U)
            throw std::runtime_error("hunyuan_moe nonfinite hidden state");
    return result;
}
void utf8(const std::string& text) {
    if (text.size() > 16384)
        throw std::invalid_argument("hunyuan_moe text exceeds its input profile");
    int32_t cursor = 0;
    while (cursor < static_cast<int32_t>(text.size())) {
        UChar32 cp;
        U8_NEXT(text.data(), cursor, static_cast<int32_t>(text.size()), cp);
        if (cp < 0)
            throw std::invalid_argument("hunyuan_moe requires valid UTF-8");
    }
}
} // namespace

std::string chat(const std::string& prompt, const std::string& system) {
    return "<|startoftext|>" + (system.empty() ? std::string{} : system + "<|extra_4|>") + prompt +
           "<|extra_0|>";
}
Pipeline::Pipeline(BundleReader reader, IBackend& backend, BpeTokenizer tokenizer)
    : reader_(std::move(reader)), backend_(backend), tokenizer_(std::move(tokenizer)) {
    for (const auto* name : {"embedding.plan", "head.plan"})
        if (!reader_.find_section(name))
            throw std::runtime_error("hunyuan_moe missing engine section");
    for (int layer = 0; layer < 32; ++layer)
        if (!reader_.find_section("decoder_" + std::to_string(layer) + ".plan"))
            throw std::runtime_error("hunyuan_moe missing decoder section");
}
std::unique_ptr<ITrtModule> Pipeline::load(const std::string& name) {
    const auto bytes = reader_.read_section(name);
    auto module = backend_.create_module(bytes.data(), bytes.size(), {});
    if (!module || !module->ok())
        throw std::runtime_error("hunyuan_moe failed to load " + name);
    return module;
}
std::int32_t Pipeline::predict(std::vector<std::int32_t>& ids) {
    const auto n = static_cast<std::int64_t>(ids.size());
    std::vector<std::int32_t> positions(n);
    std::vector<std::uint16_t> mask(n * n, 0);
    for (int i = 0; i < n; ++i) {
        positions[i] = i;
        for (int j = i + 1; j < n; ++j)
            mask[i * n + j] = 0xff7fU; // -finfo(bfloat16).max
    }
    std::vector<std::uint16_t> values;
    {
        auto module = load("embedding.plan");
        values = hidden(module->forward({{"input_ids", tensor(ids.data(), {1, n}, DType::kInt32)}}),
                        "hidden", n);
    }
    for (int layer = 0; layer < 32; ++layer) {
        auto module = load("decoder_" + std::to_string(layer) + ".plan");
        float projection_unit = 1.F;
        values =
            hidden(module->forward(
                       {{"hidden", tensor(values.data(), {1, n, 4096})},
                        {"positions", tensor(positions.data(), {1, n}, DType::kInt32)},
                        {"attention_bias", tensor(mask.data(), {1, 1, n, n})},
                        {"projection_unit", tensor(&projection_unit, {1, 1, 1}, DType::kFloat32)}}),
                   "next_hidden", n);
    }
    auto module = load("head.plan");
    const auto output =
        module->forward({{"hidden", tensor(values.data() + (n - 1) * 4096, {1, 1, 4096})}});
    const auto logits = output.find("logits"), token = output.find("token");
    if (logits == output.end() || !logits->second.data || logits->second.dtype != DType::kFloat32 ||
        logits->second.shape != std::vector<std::int64_t>{1, 1, 128167} || token == output.end() ||
        !token->second.data || token->second.dtype != DType::kInt32 ||
        token->second.shape != std::vector<std::int64_t>{1, 1, 1})
        throw std::runtime_error("hunyuan_moe invalid head output");
    const auto* scores = static_cast<const float*>(logits->second.data);
    for (int i = 0; i < 128167; ++i)
        if (!std::isfinite(scores[i]))
            throw std::runtime_error("hunyuan_moe nonfinite logits");
    const auto result = *static_cast<const std::int32_t*>(token->second.data);
    if (result < 0 || result >= 128167)
        throw std::runtime_error("hunyuan_moe token outside vocabulary");
    return result;
}
TextResult Pipeline::generate(const std::string& prompt, const TextGenerationConfig& c) {
    if (c.max_new_tokens < 1 || c.max_new_tokens > 8 ||
        (c.temperature != 0 && c.temperature != 1) || c.top_k != 1 || c.top_p != 1 ||
        c.min_p != 0 || c.repetition_penalty != 1 || c.seed < -1 ||
        (c.eos_token_id != -1 && c.eos_token_id != 127960 && c.eos_token_id != 127967) ||
        c.block_length != 0 || c.confidence_threshold != -1 || c.source_language_token_id != -1 ||
        c.forced_bos_token_id != -1 || c.guidance_scale != -1 || c.cfg_scale != -1 ||
        c.sde_gamma != -1 || c.num_steps != -1 || !c.initial_latents.empty() ||
        !c.condition_latents.empty() || !c.condition_mask.empty() || !c.sampling_steps.empty() ||
        !c.sde_noises.empty() || !c.lora_adapter_id.empty() || c.stop_on_boxed_answer ||
        !c.enable_thinking || (!c.use_chat_template && !c.system_prompt.empty()) ||
        c.text_generation_mode != "auto")
        throw std::invalid_argument("hunyuan_moe supports greedy generation with 1-8 new tokens");
    utf8(prompt);
    utf8(c.system_prompt);
    auto ids = tokenizer_.encode(c.use_chat_template ? chat(prompt, c.system_prompt) : prompt);
    if (ids.empty() || ids.size() > 64)
        throw std::invalid_argument("hunyuan_moe requires 1-64 prompt tokens");
    std::vector<std::int32_t> generated;
    for (int step = 0; step < c.max_new_tokens; ++step) {
        const auto next = predict(ids);
        generated.push_back(next);
        ids.push_back(next);
        if ((c.eos_token_id == -1 && (next == 127960 || next == 127967)) || next == c.eos_token_id)
            break;
    }
    TextResult result;
    result.token_ids = generated;
    result.text = tokenizer_.decode(generated);
    return result;
}
} // namespace trtmc::hunyuan_moe
