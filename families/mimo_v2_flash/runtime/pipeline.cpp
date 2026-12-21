/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/mimo_v2_flash/runtime/pipeline.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <unicode/utf8.h>

namespace trtmc::mimo_v2_flash {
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
        throw std::runtime_error("mimo_v2_flash invalid engine output " + name);
    const auto* p = static_cast<const std::uint16_t*>(it->second.data);
    std::vector<std::uint16_t> result(p, p + it->second.numel());
    for (const auto bits : result)
        if ((bits & 0x7f80U) == 0x7f80U)
            throw std::runtime_error("mimo_v2_flash nonfinite hidden state");
    return result;
}
void utf8(const std::string& text) {
    if (text.size() > 16384)
        throw std::invalid_argument("mimo_v2_flash text exceeds its input profile");
    int32_t cursor = 0;
    while (cursor < static_cast<int32_t>(text.size())) {
        UChar32 cp;
        U8_NEXT(text.data(), cursor, static_cast<int32_t>(text.size()), cp);
        if (cp < 0)
            throw std::invalid_argument("mimo_v2_flash requires valid UTF-8");
    }
}
} // namespace

std::string chat(const std::string& prompt, const std::string& system, bool thinking) {
    const std::string instruction =
        system.empty() ? "You are MiMo, a helpful AI assistant engineered by Xiaomi." : system;
    return "<|im_start|>system\n" + instruction + "<|im_end|><|im_start|>user\n" + prompt +
           "<|im_end|><|im_start|>assistant\n" + (thinking ? "" : "<think></think>");
}
Pipeline::Pipeline(BundleReader reader, IBackend& backend, BpeTokenizer tokenizer,
                   nlohmann::json parameters)
    : reader_(std::move(reader)), backend_(backend), tokenizer_(std::move(tokenizer)),
      parameters_(std::move(parameters)) {
    if (!parameters_.is_object() || parameters_.size() != 50)
        throw std::runtime_error("mimo_v2_flash invalid parameter inventory");
    for (const auto* name : {"embedding.plan", "head.plan"}) {
        if (!reader_.find_section(name) || !parameters_.at(name).is_array() ||
            !parameters_.at(name).empty())
            throw std::runtime_error("mimo_v2_flash invalid embedding or head section");
    }
    for (int layer = 0; layer < 48; ++layer) {
        const auto name = "decoder_" + std::to_string(layer) + ".plan";
        const bool sliding = layer != 0 && (layer + 1) % 6 != 0;
        std::vector<std::vector<std::int64_t>> shapes{
            {96, 32}, {sliding ? 12 : 6, 32}, {sliding ? 8 : 4, 32}};
        if (layer == 0) {
            shapes.insert(shapes.end(), {{128, 32}, {128, 32}, {32, 128}});
        } else {
            shapes.insert(shapes.end(), {{256, 16, 32}, {256, 16, 32}, {256, 32, 16}});
        }
        const auto& entries = parameters_.at(name);
        const bool legacy_unit = entries.size() == shapes.size() + 1;
        if (!reader_.find_section(name) || !entries.is_array() ||
            (!legacy_unit && entries.size() != shapes.size()))
            throw std::runtime_error("mimo_v2_flash invalid decoder parameter inventory");
        for (std::size_t i = 0; i < entries.size(); ++i) {
            const bool unit = legacy_unit && i == 1;
            const auto index = legacy_unit && i > 1 ? i - 1 : i;
            const auto key = unit ? "fp8_unit" : "parameter_" + std::to_string(index);
            const auto shape = entries[i].at("shape").get<std::vector<std::int64_t>>();
            const auto expected = unit ? std::vector<std::int64_t>{1} : shapes[index];
            // Each 192-wide key head can restart its 128-row scale blocks.
            const bool head_scoped_key =
                !unit && index == 1 && shape == std::vector<std::int64_t>{sliding ? 16 : 8, 32};
            if (shape != expected && !head_scoped_key)
                throw std::runtime_error("mimo_v2_flash invalid block scale shape");
            const auto section = name + "." + key + ".f32";
            const auto* info = reader_.find_section(section);
            std::uint64_t size = sizeof(float);
            for (auto dim : shape)
                size *= dim;
            if (entries[i].at("name") != key || entries[i].at("section") != section || !info ||
                info->length != size)
                throw std::runtime_error("mimo_v2_flash invalid block scale section");
        }
    }
}
void Pipeline::parameter_inputs(const std::string& name, TensorMap& inputs,
                                std::vector<std::vector<float>>& storage) {
    const auto& entries = parameters_.at(name);
    storage.resize(entries.size());
    for (std::size_t i = 0; i < entries.size(); ++i) {
        const auto bytes = reader_.read_section(entries[i].at("section").get<std::string>());
        auto& values = storage[i];
        values.resize(bytes.size() / sizeof(float));
        std::memcpy(values.data(), bytes.data(), bytes.size());
        if (entries[i].at("name") == "fp8_unit" && (values.size() != 1 || values[0] != 1.F))
            throw std::runtime_error("mimo_v2_flash invalid FP8 unit scale");
        for (float value : values)
            if (!std::isfinite(value) || value <= 0)
                throw std::runtime_error("mimo_v2_flash invalid block scale value");
        inputs.emplace(entries[i].at("name").get<std::string>(),
                       tensor(values.data(),
                              entries[i].at("shape").get<std::vector<std::int64_t>>(),
                              DType::kFloat32));
    }
}
std::unique_ptr<ITrtModule> Pipeline::load(const std::string& name) {
    const auto bytes = reader_.read_section(name);
    auto module = backend_.create_module(bytes.data(), bytes.size(), {});
    if (!module || !module->ok())
        throw std::runtime_error("mimo_v2_flash failed to load " + name);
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
    for (int layer = 0; layer < 48; ++layer) {
        auto module = load("decoder_" + std::to_string(layer) + ".plan");
        TensorMap inputs{{"hidden", tensor(values.data(), {1, n, 4096})},
                         {"positions", tensor(positions.data(), {1, n}, DType::kInt32)},
                         {"attention_bias", tensor(mask.data(), {1, 1, n, n})}};
        std::vector<std::vector<float>> parameters;
        parameter_inputs("decoder_" + std::to_string(layer) + ".plan", inputs, parameters);
        values = hidden(module->forward(inputs), "next_hidden", n);
    }
    auto module = load("head.plan");
    const auto output =
        module->forward({{"hidden", tensor(values.data() + (n - 1) * 4096, {1, 1, 4096})}});
    const auto logits = output.find("logits"), token = output.find("token");
    if (logits == output.end() || !logits->second.data || logits->second.dtype != DType::kFloat32 ||
        logits->second.shape != std::vector<std::int64_t>{1, 1, 152576} || token == output.end() ||
        !token->second.data || token->second.dtype != DType::kInt32 ||
        token->second.shape != std::vector<std::int64_t>{1, 1, 1})
        throw std::runtime_error("mimo_v2_flash invalid head output");
    const auto* scores = static_cast<const float*>(logits->second.data);
    for (int i = 0; i < 152576; ++i)
        if (!std::isfinite(scores[i]))
            throw std::runtime_error("mimo_v2_flash nonfinite logits");
    const auto result = *static_cast<const std::int32_t*>(token->second.data);
    if (result < 0 || result >= 152576)
        throw std::runtime_error("mimo_v2_flash token outside vocabulary");
    return result;
}
TextResult Pipeline::generate(const std::string& prompt, const TextGenerationConfig& c) {
    if (c.max_new_tokens < 1 || c.max_new_tokens > 8 ||
        (c.temperature != 0 && c.temperature != 1) || c.top_k != 1 || c.top_p != 1 ||
        c.min_p != 0 || c.repetition_penalty != 1 || c.seed < -1 ||
        (c.eos_token_id != -1 && c.eos_token_id != 151645) || c.block_length != 0 ||
        c.confidence_threshold != -1 || c.source_language_token_id != -1 ||
        c.forced_bos_token_id != -1 || c.guidance_scale != -1 || c.cfg_scale != -1 ||
        c.sde_gamma != -1 || c.num_steps != -1 || !c.initial_latents.empty() ||
        !c.condition_latents.empty() || !c.condition_mask.empty() || !c.sampling_steps.empty() ||
        !c.sde_noises.empty() || !c.lora_adapter_id.empty() || c.stop_on_boxed_answer ||
        (!c.use_chat_template && !c.enable_thinking) ||
        (!c.use_chat_template && !c.system_prompt.empty()) || c.text_generation_mode != "auto")
        throw std::invalid_argument("mimo_v2_flash supports greedy generation with 1-8 new tokens");
    utf8(prompt);
    utf8(c.system_prompt);
    auto ids = tokenizer_.encode(
        c.use_chat_template ? chat(prompt, c.system_prompt, c.enable_thinking) : prompt);
    if (ids.empty() || ids.size() > 64)
        throw std::invalid_argument("mimo_v2_flash requires 1-64 prompt tokens");
    using Clock = std::chrono::steady_clock;
    using Milliseconds = std::chrono::duration<double, std::milli>;
    const auto start = Clock::now();
    auto prefilled = start;
    std::vector<std::int32_t> generated;
    for (int step = 0; step < c.max_new_tokens; ++step) {
        const auto next = predict(ids);
        if (step == 0)
            prefilled = Clock::now();
        generated.push_back(next);
        ids.push_back(next);
        if ((c.eos_token_id == -1 && next == 151645) || next == c.eos_token_id)
            break;
    }
    TextResult result;
    result.prefill_ms = Milliseconds(prefilled - start).count();
    if (generated.size() > 1)
        result.decode_ms = Milliseconds(Clock::now() - prefilled).count();
    result.token_ids = generated;
    result.text = tokenizer_.decode(generated);
    return result;
}
} // namespace trtmc::mimo_v2_flash
