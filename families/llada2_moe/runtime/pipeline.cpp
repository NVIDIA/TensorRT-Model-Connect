/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/llada2_moe/runtime/pipeline.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <unicode/utf8.h>
namespace trtmc::llada2_moe {
namespace {
Tensor tensor(void* p, std::vector<std::int64_t> shape, DType type = DType::kFloat32) {
    Tensor t;
    t.data = p;
    t.shape = std::move(shape);
    t.dtype = type;
    return t;
}
std::vector<float> floats(const TensorMap& map, const std::string& name,
                          const std::vector<std::int64_t>& shape) {
    const auto i = map.find(name);
    if (i == map.end() || !i->second.data || i->second.dtype != DType::kFloat32 ||
        i->second.shape != shape ||
        reinterpret_cast<std::uintptr_t>(i->second.data) % alignof(float))
        throw std::runtime_error("llada2_moe invalid engine output " + name);
    const auto* p = static_cast<const float*>(i->second.data);
    std::vector<float> result(p, p + i->second.numel());
    if (!std::all_of(result.begin(), result.end(), [](float v) { return std::isfinite(v); }))
        throw std::runtime_error("llada2_moe nonfinite engine output");
    return result;
}
void utf8(std::string_view s) {
    if ((!s.empty() && !s.data()) || s.size() > 16384)
        throw std::invalid_argument("llada2_moe input exceeds its text profile");
    int32_t cursor = 0;
    while (cursor < static_cast<int32_t>(s.size())) {
        UChar32 cp;
        U8_NEXT(s.data(), cursor, static_cast<int32_t>(s.size()), cp);
        if (cp < 0)
            throw std::invalid_argument("llada2_moe requires valid UTF-8");
    }
}
} // namespace
std::string chat(const std::string& prompt, const std::string& system) {
    return "<role>SYSTEM</role>" + (system.empty() ? std::string{} : system + "\n") +
           "detailed thinking off<|role_end|><role>HUMAN</role>" + prompt +
           "<|role_end|><role>ASSISTANT</role>";
}
Pipeline::Pipeline(Modules modules, BpeTokenizer tokenizer, std::string primary)
    : primary_(std::move(primary)), modules_(std::move(modules)), tokenizer_(std::move(tokenizer)) {
    if (modules_.size() != 3)
        throw std::invalid_argument("llada2_moe requires three engines");
    for (const auto& m : modules_)
        if (!m || !m->ok())
            throw std::invalid_argument("llada2_moe invalid engine");
}
Pipeline::Prediction Pipeline::predict(std::vector<std::int32_t>& ids) {
    const auto length = static_cast<std::int64_t>(ids.size());
    std::vector<std::int32_t> positions(length);
    std::vector<float> bias(length * length);
    for (int i = 0; i < length; ++i) {
        positions[i] = i;
        for (int j = 0; j < length; ++j)
            bias[i * length + j] = i / 8 >= j / 8 ? 1.F : 0.F;
    }
    auto hidden = floats(
        modules_[0]->forward({{"input_ids", tensor(ids.data(), {1, length}, DType::kInt32)}}),
        "hidden", {1, length, 2048});
    hidden = floats(
        modules_[1]->forward({{"hidden", tensor(hidden.data(), {1, length, 2048})},
                              {"positions", tensor(positions.data(), {1, length}, DType::kInt32)},
                              {"attention_bias", tensor(bias.data(), {1, 1, length, length})}}),
        "next_hidden", {1, length, 2048});
    std::array<std::int32_t, 8> selected;
    for (int i = 0; i < 8; ++i)
        selected[i] = static_cast<std::int32_t>(length - 8 + i);
    const auto output =
        modules_[2]->forward({{"hidden", tensor(hidden.data(), {1, length, 2048})},
                              {"block_indices", tensor(selected.data(), {8}, DType::kInt32)}});
    auto confidence = floats(output, "confidence", {1, 8, 1});
    const auto it = output.find("tokens");
    if (it == output.end() || !it->second.data || it->second.dtype != DType::kInt32 ||
        reinterpret_cast<std::uintptr_t>(it->second.data) % alignof(int32_t) ||
        it->second.shape != std::vector<std::int64_t>{1, 8, 1})
        throw std::runtime_error("llada2_moe invalid token output");
    const auto* ptr = static_cast<const std::int32_t*>(it->second.data);
    std::vector<std::int32_t> tokens(ptr, ptr + 8);
    for (int i = 0; i < 8; ++i)
        if (tokens[i] < 0 || tokens[i] >= 157184 || confidence[i] < 0 || confidence[i] > 1)
            throw std::runtime_error("llada2_moe invalid sampled token or confidence");
    return {std::move(tokens), std::move(confidence)};
}
namespace {
using internal::ConfigKind;
const internal::ConfigField fields[] = {
    {"max_new_tokens", ConfigKind::I64, int64_t{128}, "Number of suffix tokens, from 1 to 128."},
    {"generation_mode", ConfigKind::String, std::string_view{"auto"},
     "Block diffusion mode: auto, quality, or speed."},
    {"threshold", ConfigKind::F64, -1.0,
     "Confidence for transferring a token. -1 selects the mode default."},
    {"block_length", ConfigKind::I64, int64_t{8},
     "Eight tokens per block. Zero selects the same default."},
    {"use_chat_template", ConfigKind::Bool, false,
     "Apply the bundled single-user chat format to a UTF-8 prefix."},
    {"enable_thinking", ConfigKind::Bool, true,
     "Accepted for compatibility; the published chat format keeps detailed thinking off."},
    {"system_prompt", ConfigKind::String, std::string_view{}, "Optional chat system message."},
    {"temperature", ConfigKind::F64, 1.0, "Greedy diffusion accepts 0 or 1."},
    {"top_k", ConfigKind::I64, int64_t{1}, "Greedy selection requires 1."},
    {"top_p", ConfigKind::F64, 1.0, "Greedy selection requires 1."},
    {"min_p", ConfigKind::F64, 0.0, "Greedy selection requires 0."},
    {"repetition_penalty", ConfigKind::F64, 1.0, "The unmodified distribution requires 1."},
    {"seed", ConfigKind::I64, int64_t{-1},
     "Accepted for compatibility with deterministic greedy decoding."},
    {"eos_token_id", ConfigKind::I64, int64_t{-1}, "Use -1 or the checkpoint end token 156892."},
};

void validate_controls(const TextGenerationConfig& c) {
    if (c.max_new_tokens < 1 || c.max_new_tokens > 128 ||
        (c.temperature != 0 && c.temperature != 1) || c.top_k != 1 || c.top_p != 1 ||
        c.min_p != 0 || c.repetition_penalty != 1 || c.seed < -1 ||
        c.source_language_token_id != -1 || c.forced_bos_token_id != -1 || c.guidance_scale != -1 ||
        c.cfg_scale != -1 || c.sde_gamma != -1 || c.num_steps != -1 || !c.initial_latents.empty() ||
        !c.condition_latents.empty() || !c.condition_mask.empty() || !c.sampling_steps.empty() ||
        !c.sde_noises.empty() || (c.eos_token_id != -1 && c.eos_token_id != 156892) ||
        (c.block_length != 0 && c.block_length != 8) || !c.lora_adapter_id.empty() ||
        c.stop_on_boxed_answer || (!c.use_chat_template && !c.system_prompt.empty()) ||
        (c.text_generation_mode != "auto" && c.text_generation_mode != "quality" &&
         c.text_generation_mode != "speed") ||
        !std::isfinite(c.confidence_threshold) ||
        (c.confidence_threshold != -1 &&
         (c.confidence_threshold < 0 || c.confidence_threshold > 1)))
        throw std::invalid_argument("llada2_moe supports greedy block diffusion, eight-token "
                                    "blocks and 1-128 output tokens");
}

TextGenerationConfig controls(internal::ConfigView options) {
    internal::validate_config(fields, options);
    TextGenerationConfig c;
    auto integer = [&](std::string_view key) {
        const auto v = *internal::config_get<int64_t>(options, fields, key);
        if (v < INT32_MIN || v > INT32_MAX)
            throw internal::ConfigError(std::string(key) + " must fit int32");
        return static_cast<int32_t>(v);
    };
    auto number = [&](std::string_view key) {
        return *internal::config_get<double>(options, fields, key);
    };
    auto text = [&](std::string_view key) {
        return *internal::config_get<std::string_view>(options, fields, key);
    };
    const auto threshold = number("threshold"), temperature = number("temperature");
    if ((!std::isfinite(threshold) || (threshold != -1 && (threshold < 0 || threshold > 1))) ||
        (temperature != 0 && temperature != 1) || number("min_p") != 0 || number("top_p") != 1 ||
        number("repetition_penalty") != 1)
        throw internal::ConfigError(
            "llada2_moe requires greedy diffusion and a confidence in [0,1] or -1");
    if (threshold > 0 && static_cast<float>(threshold) == 0.0F)
        throw internal::ConfigError("llada2_moe confidence threshold is too small for float32");
    c.max_new_tokens = integer("max_new_tokens");
    c.top_k = integer("top_k");
    c.block_length = integer("block_length");
    c.eos_token_id = integer("eos_token_id");
    c.seed = integer("seed");
    c.temperature = static_cast<float>(temperature);
    c.confidence_threshold = static_cast<float>(threshold);
    const auto mode = text("generation_mode");
    if (mode != "auto" && mode != "quality" && mode != "speed")
        throw internal::ConfigError("llada2_moe unknown generation mode");
    c.text_generation_mode = mode;
    c.use_chat_template = *internal::config_get<bool>(options, fields, "use_chat_template");
    const auto system = text("system_prompt");
    try {
        utf8(system);
        c.system_prompt = system;
        validate_controls(c);
    } catch (const std::invalid_argument& error) {
        throw internal::ConfigError(error.what());
    }
    return c;
}
} // namespace

std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::ITextContinuation>(*this, fields)};
}

TextResult Pipeline::run(const internal::TextContinuationRequest& request,
                         internal::ConfigView options) {
    const auto c = controls(options);
    std::vector<int32_t> prefix;
    if (const auto* text = std::get_if<std::string_view>(&request.prefix)) {
        prefix = encode_prompt(*text, c);
    } else {
        const auto ids = std::get<Span<const int32_t>>(request.prefix);
        if (c.use_chat_template || !c.system_prompt.empty())
            throw internal::ConfigError("supply fully framed llada2_moe token IDs");
        if (ids.empty() || ids.size() > 32 || !ids.data() ||
            reinterpret_cast<std::uintptr_t>(ids.data()) % alignof(int32_t))
            throw std::invalid_argument("llada2_moe requires 1-32 aligned prefix IDs");
        prefix.assign(ids.begin(), ids.end());
    }
    // A continuation prefix is fixed. The release decoder reserves mask IDs for editable positions.
    if (std::find(prefix.begin(), prefix.end(), 156895) != prefix.end())
        throw std::invalid_argument("llada2_moe continuation prefix contains a diffusion mask");
    return continue_ids(std::move(prefix), c);
}

std::vector<int32_t> Pipeline::encode_prompt(std::string_view prompt,
                                             const TextGenerationConfig& c) const {
    utf8(prompt);
    utf8(c.system_prompt);
    const std::string text(prompt);
    return tokenizer_.encode(c.use_chat_template ? chat(text, c.system_prompt) : text);
}

TextResult Pipeline::generate(const std::string& prompt, const TextGenerationConfig& c) {
    validate_controls(c);
    return continue_ids(encode_prompt(prompt, c), c);
}

TextResult Pipeline::continue_ids(std::vector<int32_t> ids, const TextGenerationConfig& c) {
    if (ids.empty() || ids.size() > 32 ||
        std::any_of(ids.begin(), ids.end(), [](int32_t id) { return id < 0 || id >= 157184; }))
        throw std::invalid_argument("llada2_moe requires 1-32 in-vocabulary prompt tokens");
    std::lock_guard<std::mutex> lock(mutex_);
    const auto prompt_length = ids.size();
    const auto total = ((prompt_length + static_cast<std::size_t>(c.max_new_tokens) + 7) / 8) * 8;
    ids.resize(total, 156895);
    const float threshold = c.confidence_threshold == -1
                                ? (c.text_generation_mode == "speed" ? .5F : .7F)
                                : c.confidence_threshold;
    const float editing = c.text_generation_mode == "speed" ? 0.F : .5F;
    for (std::size_t block = prompt_length / 8; block < total / 8; ++block) {
        const auto end = (block + 1) * 8, start = block * 8;
        std::vector<std::int32_t> current(ids.begin(), ids.begin() + end);
        int post_steps = 0;
        bool converged = false;
        for (int iteration = 0; iteration < 1024; ++iteration) {
            int active = 0;
            for (std::size_t i = start; i < end; ++i)
                active += current[i] == 156895;
            if (active == 0 && ++post_steps > 16) {
                converged = true;
                break;
            }
            const auto predicted = predict(current);
            std::array<bool, 8> transfer{};
            int high = 0;
            if (active > 0) {
                for (int i = 0; i < 8; ++i)
                    if (current[start + i] == 156895 && predicted.confidence[i] > threshold) {
                        transfer[i] = true;
                        ++high;
                    }
                if (high == 0) {
                    int best = -1;
                    for (int i = 0; i < 8; ++i)
                        if (current[start + i] == 156895 &&
                            (best < 0 || predicted.confidence[i] > predicted.confidence[best]))
                            best = i;
                    transfer[best] = true;
                }
            }
            bool edited = false;
            for (int i = 0; i < 8; ++i)
                if (current[start + i] != 156895 && start + i >= prompt_length &&
                    predicted.confidence[i] > editing &&
                    predicted.tokens[i] != current[start + i]) {
                    transfer[i] = true;
                    edited = true;
                }
            for (int i = 0; i < 8; ++i)
                if (transfer[i])
                    current[start + i] = predicted.tokens[i];
            if (active == 0 && !edited) {
                converged = true;
                break;
            }
        }
        if (!converged)
            throw std::runtime_error(
                "llada2_moe diffusion did not converge within its request bound");
        std::copy(current.begin(), current.end(), ids.begin());
        if (std::find(ids.begin() + prompt_length, ids.begin() + end, 156892) != ids.begin() + end)
            break;
    }
    std::vector<std::int32_t> result(ids.begin() + prompt_length,
                                     ids.begin() + prompt_length + c.max_new_tokens);
    const auto eos = std::find(result.begin(), result.end(), 156892);
    if (eos != result.end())
        result.erase(eos + 1, result.end());
    TextResult output;
    output.text = tokenizer_.decode(result);
    output.token_ids = std::move(result);
    return output;
}
} // namespace trtmc::llada2_moe
