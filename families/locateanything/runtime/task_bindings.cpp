/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/locateanything/runtime/pipeline.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace trtmc {
namespace {

using internal::ConfigKind;
const internal::ConfigField fields[] = {
    {"max_new_tokens", ConfigKind::I64, std::nullopt,
     "Defaults to 128 for grounding or the text profile length for continuation. Nonpositive "
     "values select 128."},
    {"temperature", ConfigKind::F64, 1.0, "Nonnegative native sampling temperature."},
    {"top_k", ConfigKind::I64, std::int64_t{1},
     "Top-k sampling cutoff. Nonpositive values leave the vocabulary unrestricted when sampling."},
    {"top_p", ConfigKind::F64, 1.0, "Nucleus sampling cutoff."},
    {"min_p", ConfigKind::F64, 0.0, "Minimum relative token probability."},
    {"seed", ConfigKind::I64, std::int64_t{-1},
     "Native sampler seed. Negative selects the default."},
    {"eos_token_id", ConfigKind::I64, std::int64_t{-1},
     "Override the checkpoint end token. Negative selects the checkpoint default."},
    {"use_chat_template", ConfigKind::Bool, false,
     "Only the fixed grounding prompt or raw continuation is supported."},
    {"generation_mode", ConfigKind::String, std::string_view("auto"),
     "Autoregressive decoding (auto, ar, slow, autoregressive)."},
    {"repetition_penalty", ConfigKind::F64, 1.0,
     "Accepted for compatibility. This native sampler does not apply a repetition penalty."},
};

TextGenerationConfig controls(internal::ConfigView options, int32_t vocabulary,
                              int32_t default_budget) {
    internal::validate_config(fields, options);
    if (*internal::config_get<bool>(options, fields, "use_chat_template"))
        throw internal::ConfigError("LocateAnything cannot apply a second chat template");
    const auto integer = [&](std::string_view name, int32_t fallback = 0) {
        const auto value = internal::config_get<int64_t>(options, fields, name).value_or(fallback);
        if (value < INT32_MIN || value > INT32_MAX)
            throw internal::ConfigError(std::string(name) + " exceeds the signed 32-bit range");
        return static_cast<int32_t>(value);
    };
    const auto number = [&](std::string_view name, double maximum) {
        const auto value = *internal::config_get<double>(options, fields, name);
        if (!std::isfinite(value) || value < 0 || value > maximum)
            throw internal::ConfigError(std::string(name) + " is outside the native sampler range");
        const auto single = static_cast<float>(value);
        if (value > 0 && single == 0)
            throw internal::ConfigError(std::string(name) + " is too small for the native sampler");
        return single;
    };
    TextGenerationConfig cfg;
    cfg.max_new_tokens = integer("max_new_tokens", default_budget);
    cfg.eos_token_id = integer("eos_token_id");
    if (cfg.eos_token_id >= vocabulary)
        throw internal::ConfigError("EOS token is outside the vocabulary");
    cfg.top_k = integer("top_k");
    cfg.seed = integer("seed");
    cfg.temperature = number("temperature", std::numeric_limits<float>::max());
    cfg.top_p = number("top_p", 1);
    cfg.min_p = number("min_p", 1);
    if (number("repetition_penalty", std::numeric_limits<float>::max()) <= 0)
        throw internal::ConfigError("repetition_penalty must be positive");
    const auto mode = *internal::config_get<std::string_view>(options, fields, "generation_mode");
    if (mode.size() > std::string_view{"autoregressive"}.size())
        throw internal::ConfigError("unsupported LocateAnything generation mode");
    try {
        cfg.text_generation_mode = locateanything_resolve_generation_mode(std::string(mode));
    } catch (const std::runtime_error& ex) {
        throw internal::ConfigError(ex.what());
    }
    return cfg;
}

} // namespace

std::vector<internal::TaskInstance> LocateAnythingPipeline::task_bindings() {
    std::vector<internal::TaskInstance> bindings;
    const auto pads = vl_preprocess_.num_image_pad_tokens;
    bool image_fits = false;
    if (vision_encoder_ && tokenizer_ && pads > 0 && pads < config_.prefill_max_length) {
        const auto ids = tokenizer_->encode(locateanything_format_prompt("", vl_preprocess_));
        image_fits = ids.size() < static_cast<std::size_t>(config_.prefill_max_length) &&
                     std::count(ids.begin(), ids.end(), config_.image_token_id) == pads;
    }
    if (image_fits)
        bindings.push_back(internal::bind<internal::IImagesTextToText>(*this, fields));
    else if (primary_task_ == internal::IImagesTextToText::kTask)
        throw std::invalid_argument("LocateAnything image prefix does not fit the primary profile");
    bindings.push_back(internal::bind<internal::ITextContinuation>(*this, fields));
    return bindings;
}

void LocateAnythingPipeline::validate_text_size(std::size_t bytes) const {
    if (bytes > 256 * 1024)
        throw internal::ConfigError("LocateAnything text exceeds 256 KiB");
    const auto width = tokenizer_ ? tokenizer_->max_input_bytes_per_token() : 0;
    const auto capacity = state_->max_length();
    if (width && bytes && capacity >= 0 &&
        (bytes - 1) / width >= static_cast<std::size_t>(capacity))
        throw internal::ConfigError("LocateAnything text cannot fit the bundle token profile");
}

void LocateAnythingPipeline::validate_prefix(const std::vector<int32_t>& ids) const {
    const auto capacity = state_->max_length();
    if (ids.size() > INT32_MAX ||
        (capacity >= 0 && ids.size() > static_cast<std::size_t>(capacity)))
        throw internal::ConfigError("LocateAnything prefix exceeds the KV cache capacity");
    if (std::any_of(ids.begin(), ids.end(),
                    [&](auto id) { return id < 0 || id >= config_.vocab_size; }))
        throw std::invalid_argument("LocateAnything prefix contains an ID outside the vocabulary");
}

TextResult LocateAnythingPipeline::run(const internal::TextContinuationRequest& request,
                                       internal::ConfigView options) {
    const auto cfg = controls(options, config_.vocab_size, config_.prefill_max_length);
    if (const auto* text = std::get_if<std::string_view>(&request.prefix)) {
        if (!text->empty() && !text->data())
            throw std::invalid_argument("LocateAnything prefix text is missing");
        validate_text_size(text->size());
        return generate(std::string(*text), cfg);
    }
    const auto ids = std::get<Span<const int32_t>>(request.prefix);
    if (ids.size() > INT32_MAX ||
        (state_->max_length() >= 0 && ids.size() > static_cast<std::size_t>(state_->max_length())))
        throw internal::ConfigError("LocateAnything prefix exceeds the KV cache capacity");
    std::vector<int32_t> copied;
    if (!ids.empty()) {
        if (!ids.data() || reinterpret_cast<std::uintptr_t>(ids.data()) % alignof(int32_t))
            throw std::invalid_argument("LocateAnything token IDs need aligned storage");
        copied.assign(ids.begin(), ids.end());
    }
    std::lock_guard<std::mutex> lock(generation_mutex_);
    return continue_tokens(copied, cfg);
}

TextResult LocateAnythingPipeline::run(const internal::ImagesTextToTextRequest& request,
                                       internal::ConfigView options) {
    if (!request.tools.empty() || request.messages.size() != 1 || !request.messages.data() ||
        request.messages[0].role != internal::MessageRole::User)
        throw std::invalid_argument("LocateAnything grounding requires one user message");
    const auto parts = request.messages[0].parts;
    if (parts.size() != 2 || !parts.data())
        throw std::invalid_argument(
            "LocateAnything requires an image followed by a text instruction");
    const auto* image = std::get_if<internal::ImageView>(&parts[0]);
    const auto* text = std::get_if<internal::TextPartView>(&parts[1]);
    if (!image || !text || (!text->text.empty() && !text->text.data()) || !image->data ||
        !image->width || !image->height || image->channels != 3 || image->width > 8192 ||
        image->height > 8192)
        throw std::invalid_argument(
            "LocateAnything requires packed RGB and a grounding instruction");
    const auto cfg = controls(options, config_.vocab_size, 128);
    if (!vision_encoder_ || !tokenizer_)
        throw std::runtime_error(
            "LocateAnything grounding requires the vision encoder and tokenizer");
    std::lock_guard<std::mutex> lock(generation_mutex_);
    validate_text_size(text->text.size());
    auto ids =
        tokenizer_->encode(locateanything_format_prompt(std::string(text->text), vl_preprocess_));
    validate_prefix(ids);
    if (std::count(ids.begin(), ids.end(), config_.image_token_id) !=
        vl_preprocess_.num_image_pad_tokens)
        throw std::invalid_argument(
            "LocateAnything instruction contains a reserved image placeholder");
    const auto count = static_cast<std::size_t>(image->width) * image->height * 3;
    const auto width = static_cast<int32_t>(image->width);
    const auto height = static_cast<int32_t>(image->height);
    std::vector<uint8_t> converted;
    auto* pixels = static_cast<const uint8_t*>(image->data);
    if (image->format == internal::ImageFormat::Float32) {
        if (count > PTRDIFF_MAX / sizeof(float) || image->byte_size != count * sizeof(float) ||
            reinterpret_cast<std::uintptr_t>(image->data) % alignof(float))
            throw std::invalid_argument("LocateAnything requires aligned normalized RGB floats");
        const auto* values = static_cast<const float*>(image->data);
        converted.reserve(count);
        for (std::size_t i = 0; i < count; ++i) {
            if (!std::isfinite(values[i]) || values[i] < 0 || values[i] > 1)
                throw std::invalid_argument(
                    "LocateAnything normalized RGB values must be in [0,1]");
            converted.push_back(static_cast<uint8_t>(values[i] * 255.0F + 0.5F));
        }
        pixels = converted.data();
    } else if (image->format != internal::ImageFormat::UInt8 || image->byte_size != count) {
        throw std::invalid_argument("LocateAnything RGB byte count does not match its format");
    }
    return ground(
        ids, locateanything_preprocess_rgb({{pixels, count}, width, height}, vl_preprocess_), cfg);
}
} // namespace trtmc
