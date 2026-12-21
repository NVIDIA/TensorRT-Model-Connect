/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/llava_next_video/runtime/pipeline.h"

#include "families/llava_next_video/runtime/preprocess.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
namespace trtmc::llava_next_video {
namespace {
constexpr std::size_t kMaxRawPrefixBytes = 256 * 1024;
Tensor tensor(void* p, std::vector<std::int64_t> shape, DType dtype = DType::kFloat32) {
    Tensor t;
    t.data = p;
    t.shape = std::move(shape);
    t.dtype = dtype;
    return t;
}
std::vector<float> output(const TensorMap& values, const std::string& name,
                          const std::vector<std::int64_t>& shape) {
    const auto i = values.find(name);
    if (i == values.end() || !i->second.data || i->second.dtype != DType::kFloat32 ||
        i->second.shape != shape)
        throw std::runtime_error("llava_next_video invalid output " + name);
    const auto* p = static_cast<const float*>(i->second.data);
    std::vector<float> result(p, p + i->second.numel());
    if (!std::all_of(result.begin(), result.end(), [](float v) { return std::isfinite(v); }))
        throw std::runtime_error("llava_next_video nonfinite output");
    return result;
}
using internal::ConfigKind;
const internal::ConfigField fields[] = {
    {"max_new_tokens", ConfigKind::I64, std::int64_t{128},
     "Generate 1 to 128 tokens, within the 512-token prefix profile"},
    {"generation_mode", ConfigKind::String, std::string_view{"auto"},
     "One-turn video chat: auto or chat"},
    {"temperature", ConfigKind::F64, 1.0, "Requires temperature 1"},
    {"top_k", ConfigKind::I64, std::int64_t{1}, "Requires greedy top-k 1"},
    {"top_p", ConfigKind::F64, 1.0, "Requires top-p 1"},
    {"min_p", ConfigKind::F64, 0.0, "Requires min-p 0"},
    {"seed", ConfigKind::I64, std::int64_t{-1}, "Greedy decoding is independent of the seed"},
    {"repetition_penalty", ConfigKind::F64, 1.0, "Requires the neutral repetition penalty"},
    {"eos_token_id", ConfigKind::I64, std::int64_t{-1},
     "Requires the checkpoint EOS (2) or -1 for the default"},
    {"use_chat_template", ConfigKind::Bool, true, "Requires the checkpoint's one-turn template"},
    {"system_prompt", ConfigKind::String, std::string_view{}, "Requires an empty system prompt"},
};

std::int32_t generation_limit(internal::ConfigView cfg) {
    internal::validate_config(fields, cfg);
    const auto limit = *internal::config_get<std::int64_t>(cfg, fields, "max_new_tokens");
    const auto mode = *internal::config_get<std::string_view>(cfg, fields, "generation_mode");
    const auto eos = *internal::config_get<std::int64_t>(cfg, fields, "eos_token_id");
    const auto seed = *internal::config_get<std::int64_t>(cfg, fields, "seed");
    if (limit < 1 || limit > 128 || (mode != "auto" && mode != "chat") || (eos != -1 && eos != 2) ||
        seed < INT32_MIN || seed > INT32_MAX ||
        *internal::config_get<double>(cfg, fields, "temperature") != 1.0 ||
        *internal::config_get<std::int64_t>(cfg, fields, "top_k") != 1 ||
        *internal::config_get<double>(cfg, fields, "top_p") != 1.0 ||
        *internal::config_get<double>(cfg, fields, "min_p") != 0.0 ||
        *internal::config_get<double>(cfg, fields, "repetition_penalty") != 1.0 ||
        !*internal::config_get<bool>(cfg, fields, "use_chat_template") ||
        !internal::config_get<std::string_view>(cfg, fields, "system_prompt")->empty())
        throw internal::ConfigError(
            "llava_next_video supports one-turn greedy video chat up to 128 new tokens");
    return static_cast<std::int32_t>(limit);
}

template <class T>
bool aligned(const T* pointer) {
    return pointer && reinterpret_cast<std::uintptr_t>(pointer) % alignof(T) == 0;
}
VideoFrameView frame_view(const internal::ImageView& image) {
    constexpr std::size_t count = 336 * 336 * 3;
    if (!image.data || image.height != 336 || image.width != 336 || image.channels != 3)
        throw std::invalid_argument("llava_next_video requires 336x336 RGB frames");
    if (image.format == internal::ImageFormat::UInt8 && image.byte_size == count)
        return {image.data, count, 336, 336, VideoFrameFormat::kRgb8};
    if (image.format == internal::ImageFormat::Float32 &&
        image.byte_size == count * sizeof(float) &&
        reinterpret_cast<std::uintptr_t>(image.data) % alignof(float) == 0)
        return {image.data, count, 336, 336, VideoFrameFormat::kRgbFloat32};
    throw std::invalid_argument(
        "llava_next_video requires packed UInt8 or aligned float32 RGB storage");
}
} // namespace
Pipeline::Pipeline(std::unique_ptr<ITrtModule> vision, std::unique_ptr<ITrtModule> text,
                   Tokenizer tokenizer, Config config)
    : vision_(std::move(vision)), text_(std::move(text)), tokenizer_(std::move(tokenizer)),
      c_(std::move(config)) {
    if (!vision_ || !vision_->ok() || !text_ || !text_->ok() || c_.hidden_size != 4096 ||
        c_.vocab_size != 32064 || c_.mean.size() != 3 || c_.standard_deviation.size() != 3)
        throw std::invalid_argument("llava_next_video invalid runtime geometry");
}
std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::IVideoTextToText>(*this, fields)};
}

TextResult Pipeline::run(const internal::VideoTextToTextRequest& request,
                         internal::ConfigView cfg) {
    const std::lock_guard<std::mutex> lock(generation_mutex_);
    const auto limit = generation_limit(cfg);
    if (!request.tools.empty() || request.messages.size() != 1 ||
        !aligned(request.messages.data()) ||
        request.messages[0].role != internal::MessageRole::User)
        throw std::invalid_argument("llava_next_video requires one user message without tools");
    const auto parts = request.messages[0].parts;
    if (parts.size() != 2 || !aligned(parts.data()))
        throw std::invalid_argument(
            "llava_next_video requires a video followed by its instruction");
    const auto* video = std::get_if<internal::VideoView>(&parts[0]);
    const auto* text = std::get_if<internal::TextPartView>(&parts[1]);
    if (!video || !text || (!text->text.empty() && !text->text.data()) ||
        video->frames.size() != 2 || !aligned(video->frames.data()) ||
        !video->timestamps_seconds.empty())
        throw std::invalid_argument("llava_next_video requires one ordered two-frame video without "
                                    "timestamps followed by text");
    if (text->text.size() > kMaxRawPrefixBytes)
        throw std::invalid_argument("llava_next_video raw prefix exceeds 256 KiB");
    const VideoFrameView frames[] = {frame_view(video->frames[0]), frame_view(video->frames[1])};
    const std::string prompt(text->text);
    auto ids = tokenizer_.encode_prompt(prompt);
    if (ids.empty() ||
        std::any_of(ids.begin(), ids.end(), [&](auto id) { return id < 0 || id >= c_.vocab_size; }))
        throw std::invalid_argument("llava_next_video invalid formatted token prefix");
    if (ids.size() + static_cast<std::size_t>(limit) > 512)
        throw std::invalid_argument("llava_next_video prompt exceeds the 512-token profile");
    std::vector<std::int32_t> padded(512), indices(512, c_.indexed_video_positions ? -1 : 0);
    int visual = 0;
    for (std::size_t i = 0; i < ids.size(); ++i)
        if (ids[i] == 32000)
            indices[i] = visual++;
    if (visual != 288)
        throw std::invalid_argument("llava_next_video requires 288 video placeholders");
    auto pixels = preprocess(frames, c_.mean, c_.standard_deviation);
    auto features =
        output(vision_->forward({{"pixel_values", tensor(pixels.data(), {2, 3, 336, 336})}}),
               "video_features", {2, 144, c_.hidden_size});
    TextResult result;
    for (int step = 0; step < limit; ++step) {
        std::copy(ids.begin(), ids.end(), padded.begin());
        std::int32_t last = static_cast<std::int32_t>(ids.size()) - 1;
        auto logits = output(
            text_->forward({{"input_ids", tensor(padded.data(), {1, 512}, DType::kInt32)},
                            {"video_indices", tensor(indices.data(), {1, 512}, DType::kInt32)},
                            {"video_features", tensor(features.data(), {288, c_.hidden_size})},
                            {"last_index", tensor(&last, {1}, DType::kInt32)}}),
            "logits", {1, 1, c_.vocab_size});
        const auto id = static_cast<std::int32_t>(std::max_element(logits.begin(), logits.end()) -
                                                  logits.begin());
        result.token_ids.push_back(id);
        if (id == 2)
            break;
        ids.push_back(id);
    }
    result.text = tokenizer_.decode(result.token_ids);
    return result;
}
} // namespace trtmc::llava_next_video
