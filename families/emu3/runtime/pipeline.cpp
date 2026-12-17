/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/emu3/runtime/pipeline.h"

#include "families/emu3/runtime/preprocess.h"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>
#include <stdexcept>
namespace trtmc::emu3 {
namespace {
using internal::ConfigField;
using internal::ConfigKind;
const ConfigField fields[] = {
    {"max_new_tokens", ConfigKind::I64, std::int64_t{128},
     "Maximum generated text tokens, 1 through 128."},
    {"eos_token_id", ConfigKind::I64, std::nullopt,
     "Only the published checkpoint EOS or -1 is valid."},
    {"generation_mode", ConfigKind::String, std::string_view{"auto"},
     "Single-turn image chat accepts auto or chat."},
    {"top_k", ConfigKind::I64, std::int64_t{1}, "Greedy decoding requires one candidate."},
    {"temperature", ConfigKind::F64, 1.0, "Zero or unit temperature for greedy argmax."},
    {"top_p", ConfigKind::F64, 1.0, "Greedy decoding requires the neutral top-p cutoff."},
    {"min_p", ConfigKind::F64, 0.0, "Greedy decoding requires the neutral minimum probability."},
    {"repetition_penalty", ConfigKind::F64, 1.0, "The checkpoint uses unpenalized logits."},
    {"seed", ConfigKind::I64, std::int64_t{-1},
     "Signed 32-bit seed; greedy decoding is deterministic."},
};
Tensor tensor(void* data, std::vector<std::int64_t> shape, DType dtype = DType::kFloat32) {
    Tensor value;
    value.data = data;
    value.shape = std::move(shape);
    value.dtype = dtype;
    return value;
}
std::vector<float> output(const TensorMap& outputs, const char* name,
                          const std::vector<std::int64_t>& shape) {
    const auto found = outputs.find(name);
    if (found == outputs.end() || !found->second.data || found->second.dtype != DType::kFloat32 ||
        found->second.shape != shape ||
        reinterpret_cast<std::uintptr_t>(found->second.data) % alignof(float))
        throw std::runtime_error(std::string("emu3 invalid engine output: ") + name);
    const auto* first = static_cast<const float*>(found->second.data);
    std::vector<float> values(first, first + found->second.numel());
    if (!std::all_of(values.begin(), values.end(), [](float x) { return std::isfinite(x); }))
        throw std::runtime_error(std::string("emu3 nonfinite engine output: ") + name);
    return values;
}
} // namespace
Pipeline::Pipeline(std::unique_ptr<ITrtModule> vision, std::unique_ptr<ITrtModule> text,
                   Tokenizer tokenizer, Config config)
    : vision_(std::move(vision)), text_(std::move(text)), tokenizer_(std::move(tokenizer)),
      config_(std::move(config)) {
    if (!vision_ || !vision_->ok() || !text_ || !text_->ok() || config_.capacity != 4480 ||
        config_.vocab_size != 184622 || config_.code_to_token.size() != 32768)
        throw std::invalid_argument("emu3 invalid engine or multimodal geometry");
}
std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::IImagesTextToText>(*this, fields)};
}
TextResult Pipeline::run(const internal::ImagesTextToTextRequest& request,
                         internal::ConfigView options) {
    if (!request.tools.empty() || request.messages.size() != 1 || !request.messages.data() ||
        request.messages[0].role != internal::MessageRole::User)
        throw std::invalid_argument("emu3 requires one user message without tools");
    const auto parts = request.messages[0].parts;
    if (parts.size() != 2 || !parts.data())
        throw std::invalid_argument("emu3 requires one image and one user prompt");
    const internal::ImageView* image_view = nullptr;
    const internal::TextPartView* question = nullptr;
    for (const auto& part : parts) {
        if (const auto* image = std::get_if<internal::ImageView>(&part); image && !image_view)
            image_view = image;
        else if (const auto* text = std::get_if<internal::TextPartView>(&part); text && !question)
            question = text;
        else
            throw std::invalid_argument("emu3 requires one RGB image and one text part");
    }
    if (!image_view || !question || !image_view->data || image_view->height != 512 ||
        image_view->width != 512 || image_view->channels != 3)
        throw std::invalid_argument("emu3 requires one 512x512 RGB image and one user prompt");
    using internal::config_get;
    internal::validate_config(fields, options);
    const auto mode = *config_get<std::string_view>(options, fields, "generation_mode");
    const auto temp = *config_get<double>(options, fields, "temperature");
    const auto seed = *config_get<std::int64_t>(options, fields, "seed");
    const auto eos = config_get<std::int64_t>(options, fields, "eos_token_id").value_or(-1);
    if ((mode != "auto" && mode != "chat") ||
        *config_get<std::int64_t>(options, fields, "top_k") != 1 ||
        *config_get<double>(options, fields, "top_p") != 1 ||
        *config_get<double>(options, fields, "min_p") != 0 || (temp != 0 && temp != 1) ||
        seed < INT32_MIN || seed > INT32_MAX ||
        *config_get<double>(options, fields, "repetition_penalty") != 1 ||
        (eos != -1 && eos != config_.eos_token_id))
        throw internal::ConfigError("emu3 supports fixed-EOS, one-turn greedy chat");
    const auto limit = *config_get<std::int64_t>(options, fields, "max_new_tokens");
    if (limit < 1 || limit > 128)
        throw internal::ConfigError("emu3 requires 1..128 new tokens");
    auto ids = tokenizer_.encode_prompt(question->text);
    if (ids.size() > static_cast<std::size_t>(config_.capacity - limit))
        throw std::invalid_argument("emu3 prompt and output exceed the bundle sequence capacity");
    int visual = 0;
    for (auto id : ids)
        if (id == config_.image_token_id)
            ++visual;
    if (visual != 4160)
        throw std::invalid_argument("emu3 requires exactly one image placeholder");
    constexpr std::size_t rgb_count = 512 * 512 * 3;
    std::vector<float> normalized;
    const float* pixels = nullptr;
    if (image_view->format == internal::ImageFormat::Float32 &&
        image_view->byte_size == rgb_count * sizeof(float) &&
        reinterpret_cast<std::uintptr_t>(image_view->data) % alignof(float) == 0) {
        pixels = static_cast<const float*>(image_view->data);
    } else if (image_view->format == internal::ImageFormat::UInt8 &&
               image_view->byte_size == rgb_count) {
        const auto* bytes = static_cast<const std::uint8_t*>(image_view->data);
        normalized.reserve(rgb_count);
        std::transform(bytes, bytes + rgb_count, std::back_inserter(normalized),
                       [](std::uint8_t b) { return float(b) / 255.F; });
        pixels = normalized.data();
    } else
        throw std::invalid_argument("emu3 requires packed FP32 or UInt8 RGB storage");
    auto prepared = preprocess(pixels, 512, 512, {.5F, .5F, .5F}, {.5F, .5F, .5F});
    const auto encoded =
        vision_->forward({{"pixel_values", tensor(prepared.data(), {1, 3, 512, 512})}});
    const auto found = encoded.find("image_codes");
    if (found == encoded.end() || !found->second.data || found->second.dtype != DType::kInt32 ||
        found->second.shape != std::vector<std::int64_t>{64, 64} ||
        reinterpret_cast<std::uintptr_t>(found->second.data) % alignof(std::int32_t))
        throw std::runtime_error("emu3 invalid image codes");
    const auto* codes = static_cast<const std::int32_t*>(found->second.data);
    std::vector<std::int32_t> image;
    for (int row = 0; row < 64; ++row) {
        for (int col = 0; col < 64; ++col) {
            const auto code = codes[row * 64 + col];
            if (code < 0 || code >= 32768)
                throw std::runtime_error("emu3 invalid VQ index");
            image.push_back(config_.code_to_token[code]);
        }
        image.push_back(config_.eol_token_id);
    }
    std::size_t index = 0;
    for (auto& id : ids)
        if (id == config_.image_token_id)
            id = image.at(index++);
    TextResult result;
    for (int step = 0; step < limit; ++step) {
        std::vector<std::int32_t> input(config_.capacity, 0);
        std::copy(ids.begin(), ids.end(), input.begin());
        std::int32_t last = static_cast<std::int32_t>(ids.size()) - 1;
        TensorMap inputs{{"input_ids", tensor(input.data(), {1, config_.capacity}, DType::kInt32)},
                         {"last_index", tensor(&last, {1}, DType::kInt32)}};
        auto logits = output(text_->forward(inputs), "logits", {1, 1, config_.vocab_size});
        const auto id = static_cast<std::int32_t>(std::max_element(logits.begin(), logits.end()) -
                                                  logits.begin());
        result.token_ids.push_back(id);
        if (id == config_.eos_token_id)
            break;
        ids.push_back(id);
    }
    result.text = tokenizer_.decode(result.token_ids);
    return result;
}
} // namespace trtmc::emu3
