/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/seamless_m4t/runtime/pipeline.h"

#include "trtmc/internal/config.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace trtmc::seamless_m4t {
namespace {
Tensor tensor(void* data, std::vector<std::int64_t> shape, DType dtype = DType::kFloat32) {
    Tensor value;
    value.data = data;
    value.shape = std::move(shape);
    value.dtype = dtype;
    return value;
}
std::vector<float> output(const TensorMap& map, const char* name, std::vector<std::int64_t> shape) {
    const auto found = map.find(name);
    if (found == map.end() || !found->second.data || found->second.dtype != DType::kFloat32 ||
        found->second.shape != shape)
        throw std::runtime_error(std::string("seamless_m4t invalid engine output: ") + name);
    const auto* first = static_cast<const float*>(found->second.data);
    std::vector<float> result(first, first + found->second.numel());
    if (!std::all_of(result.begin(), result.end(), [](auto v) { return std::isfinite(v); }))
        throw std::runtime_error("seamless_m4t nonfinite engine output");
    return result;
}
std::vector<std::int32_t> positions(const std::vector<std::int32_t>& ids) {
    std::vector<std::int32_t> result(ids.size());
    int current = 0;
    for (std::size_t i = 0; i < ids.size(); ++i)
        if (ids[i] != 0)
            result[i] = ++current;
    return result;
}
bool language(const std::vector<std::int32_t>& allowed, std::int32_t id) {
    return std::binary_search(allowed.begin(), allowed.end(), id);
}
} // namespace
Pipeline::Pipeline(std::unique_ptr<ITrtModule> encoder, std::unique_ptr<ITrtModule> decoder,
                   Tokenizer tokenizer, Config config)
    : encoder_(std::move(encoder)), decoder_(std::move(decoder)), tokenizer_(std::move(tokenizer)),
      config_(std::move(config)) {
    if (!encoder_ || !encoder_->ok() || !decoder_ || !decoder_->ok() ||
        !std::is_sorted(config_.source_ids.begin(), config_.source_ids.end()) ||
        !std::is_sorted(config_.target_ids.begin(), config_.target_ids.end()) ||
        !language(config_.source_ids, 256047) || !language(config_.target_ids, 256057))
        throw std::invalid_argument("seamless_m4t invalid engine or language vocabulary");
}
TextResult Pipeline::generate(const std::string& prompt, const TextGenerationConfig& request) {
    if (request.top_k != 1 || request.top_p != 1 || request.min_p != 0 ||
        request.temperature != 1 || request.repetition_penalty != 1 || request.use_chat_template ||
        !request.system_prompt.empty() || !request.lora_adapter_id.empty() ||
        (request.text_generation_mode != "auto" && request.text_generation_mode != "raw") ||
        (request.eos_token_id != -1 && request.eos_token_id != 3) || request.block_length != 0 ||
        request.confidence_threshold != -1 || request.stop_on_boxed_answer ||
        request.guidance_scale != -1 || request.cfg_scale != -1 || request.num_steps != -1 ||
        request.sde_gamma != -1 || !request.initial_latents.empty() ||
        !request.condition_latents.empty() || !request.condition_mask.empty() ||
        !request.sampling_steps.empty() || !request.sde_noises.empty())
        throw internal::ConfigError("seamless_m4t supports greedy text translation");
    const auto source =
        request.source_language_token_id == -1 ? 256047 : request.source_language_token_id;
    const auto target = request.forced_bos_token_id == -1 ? 256057 : request.forced_bos_token_id;
    if (!language(config_.source_ids, source) || !language(config_.target_ids, target))
        throw internal::ConfigError("seamless_m4t unsupported source or target language ID");
    auto source_ids = tokenizer_.encode_prompt(prompt, source);
    if (prompt.empty() || source_ids.size() > 256 || request.max_new_tokens < 1 ||
        request.max_new_tokens > 128)
        throw internal::ConfigError(
            "seamless_m4t requires nonempty source text up to 256 tokens and 1 to 128 new tokens");
    std::vector<float> mask(256, -1e30F);
    std::fill(mask.begin(), mask.begin() + source_ids.size(), 0.F);
    source_ids.resize(256, 0);
    auto source_positions = positions(source_ids);
    auto memory =
        output(encoder_->forward(
                   {{"input_ids", tensor(source_ids.data(), {1, 256}, DType::kInt32)},
                    {"position_ids", tensor(source_positions.data(), {1, 256}, DType::kInt32)},
                    {"attention_mask", tensor(mask.data(), {1, 1, 1, 256})}}),
               "encoder_hidden", {1, 256, 1024});
    std::vector<std::int32_t> prefix{3, target};
    TextResult result;
    for (int step = 0; step < request.max_new_tokens; ++step) {
        auto ids = prefix;
        ids.resize(256, 0);
        auto pos = positions(ids);
        std::int32_t last = static_cast<std::int32_t>(prefix.size()) - 1;
        auto logits =
            output(decoder_->forward({{"input_ids", tensor(ids.data(), {1, 256}, DType::kInt32)},
                                      {"position_ids", tensor(pos.data(), {1, 256}, DType::kInt32)},
                                      {"encoder_hidden", tensor(memory.data(), {1, 256, 1024})},
                                      {"attention_mask", tensor(mask.data(), {1, 1, 1, 256})},
                                      {"last_index", tensor(&last, {1}, DType::kInt32)}}),
                   "logits", {1, 1, 256206});
        const auto id = static_cast<std::int32_t>(std::max_element(logits.begin(), logits.end()) -
                                                  logits.begin());
        result.token_ids.push_back(id);
        if (id == 3)
            break;
        prefix.push_back(id);
    }
    result.text = tokenizer_.decode(result.token_ids);
    return result;
}
} // namespace trtmc::seamless_m4t
