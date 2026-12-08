/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/video_llava/runtime/media.h"
#include "families/video_llava/runtime/request.h"
#include "families/video_llava/runtime/sampler.h"
#include "families/video_llava/runtime/tokenizer.h"
#include "trtmc/internal/language.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace trtmc::video_llava {
namespace {

using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;
using namespace internal;

constexpr std::size_t kMaxPromptBytes = 1U << 20;

double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

void cuda_check(cudaError_t error) {
    if (error != cudaSuccess)
        throw std::runtime_error(std::string("Video-LLaVA CUDA error: ") +
                                 cudaGetErrorString(error));
}

float bf16_to_f32(uint16_t bits) {
    const uint32_t word = static_cast<uint32_t>(bits) << 16;
    float value = 0.0F;
    std::memcpy(&value, &word, sizeof(value));
    return value;
}

std::string read_text(const BundleReader& reader, const char* name) {
    const auto bytes = reader.read_section(name);
    return {bytes.begin(), bytes.end()};
}

std::unique_ptr<ITrtModule> load_module(const FamilyContext& context, const char* name) {
    const auto plan = context.reader.read_section(name);
    auto module = context.backend.create_module(plan.data(), plan.size(), {});
    if (!module || !module->ok())
        throw std::runtime_error(std::string("Video-LLaVA failed to load ") + name);
    module->set_timing_label(name);
    return module;
}

int bounded(const Json& doc, const char* name, int low, int high) {
    const auto& value = doc.at(name);
    if (!value.is_number_unsigned() || value.get<uint64_t>() < static_cast<uint64_t>(low) ||
        value.get<uint64_t>() > static_cast<uint64_t>(high))
        throw std::invalid_argument(std::string("Invalid Video-LLaVA runtime field ") + name);
    return value.get<int>();
}

std::array<float, 3> read_rgb_triple(const Json& doc, const char* name, bool positive) {
    const auto& arr = doc.at(name);
    if (!arr.is_array() || arr.size() != 3)
        throw std::invalid_argument(std::string("Invalid Video-LLaVA array field ") + name);
    std::array<float, 3> out{};
    for (std::size_t i = 0; i < 3; ++i) {
        if (!arr[i].is_number())
            throw std::invalid_argument(std::string("Invalid Video-LLaVA numeric field ") + name);
        const double val = arr[i].get<double>();
        if (!std::isfinite(val) || (positive && !(val >= 1e-6 && val <= 1e6)) ||
            (!positive && std::abs(val) > 1e6))
            throw std::invalid_argument(std::string("Out-of-range Video-LLaVA field ") + name);
        out[i] = static_cast<float>(val);
    }
    return out;
}

void check_tensor(const ITrtModule& module, const std::string& name, DType dtype,
                  const std::vector<int64_t>& shape, bool input) {
    if (!(input ? module.has_input(name) : module.has_output(name)) ||
        module.tensor_dtype(name) != dtype || module.tensor_shape(name) != shape)
        throw std::invalid_argument("Video-LLaVA engine tensor does not match bundle: " + name);
}

void check_profile_bounds(const ITrtModule& module, const std::string& name,
                          const std::vector<int64_t>& min_shape,
                          const std::vector<int64_t>& max_shape) {
    if (module.input_profile_shape(name, module.profile_idx(), ProfileShapeSelector::kMin) !=
            min_shape ||
        module.input_profile_shape(name, module.profile_idx(), ProfileShapeSelector::kMax) !=
            max_shape)
        throw std::invalid_argument("Video-LLaVA engine profile bounds mismatch: " + name);
}

void validate_video_timestamps(const VideoView& video) {
    if (video.timestamps_seconds.empty())
        return;
    if (video.timestamps_seconds.size() != video.frames.size())
        throw std::invalid_argument("Video-LLaVA timestamps must match video frame count");
    double previous = -std::numeric_limits<double>::infinity();
    for (double ts : video.timestamps_seconds) {
        if (!std::isfinite(ts) || ts < previous)
            throw std::invalid_argument("Video-LLaVA timestamps must be finite and nondecreasing");
        previous = ts;
    }
}

class Pipeline final : public IModel,
                       public IImagesTextToText,
                       public IVideoTextToText,
                       public IImageVideoTextToText {
  public:
    explicit Pipeline(const FamilyContext& context)
        : task_(context.reader.info().task),
          runtime_(Json::parse(read_text(context.reader, "runtime.json"))),
          vocab_(bounded(runtime_, "vocab_size", 1, 262144)),
          tokenizer_(read_text(context.reader, "tokenizer.json"), vocab_) {
        if (context.kv_cache_size_bytes != 0)
            throw std::invalid_argument("video_llava does not support --kv-cache-size");
        if ((task_ != IImagesTextToText::kTask && task_ != IVideoTextToText::kTask &&
             task_ != IImageVideoTextToText::kTask) ||
            bounded(runtime_, "format", 1, 1) != 1)
            throw std::invalid_argument("Invalid Video-LLaVA bundle");

        hidden_ = bounded(runtime_, "hidden_size", 1, 8192);
        layers_ = bounded(runtime_, "num_hidden_layers", 1, 80);
        kv_heads_ = bounded(runtime_, "num_key_value_heads", 1, 64);
        head_dim_ = bounded(runtime_, "head_dim", 2, hidden_);
        capacity_ = bounded(runtime_, "max_sequence_length", 1, 32768);
        chunk_ = bounded(runtime_, "max_prefill_chunk", 1, std::min(128, capacity_));
        vision_batch_ = bounded(runtime_, "vision_batch", 1, 16);
        image_size_ = bounded(runtime_, "image_size", 14, 512);
        patch_size_ = bounded(runtime_, "patch_size", 1, 64);
        image_tokens_ = bounded(runtime_, "image_tokens", 1, 1024);
        video_frame_tokens_ = bounded(runtime_, "video_frame_tokens", 2, 1025);
        bos_ = bounded(runtime_, "bos_token_id", 0, vocab_ - 1);
        eos_ = bounded(runtime_, "eos_token_id", 0, vocab_ - 1);
        image_token_ = bounded(runtime_, "image_token_id", 0, vocab_ - 1);
        video_token_ = bounded(runtime_, "video_token_id", 0, vocab_ - 1);
        const int tok_vocab = bounded(runtime_, "tokenizer_vocab_size", 1, vocab_);

        if (head_dim_ % 2 != 0 || hidden_ % head_dim_ != 0 ||
            (hidden_ / head_dim_) % kv_heads_ != 0 || image_size_ % patch_size_ != 0 ||
            image_tokens_ != (image_size_ / patch_size_) * (image_size_ / patch_size_) ||
            video_frame_tokens_ != image_tokens_ + 1 || tok_vocab != tokenizer_.vocab_size() ||
            tokenizer_.id_for_token("<s>") != bos_ || tokenizer_.id_for_token("</s>") != eos_ ||
            tokenizer_.id_for_token("<image>") != image_token_ ||
            tokenizer_.id_for_token("<video>") != video_token_)
            throw std::invalid_argument("Inconsistent Video-LLaVA bundle metadata");

        image_mean_ = read_rgb_triple(runtime_, "image_mean", false);
        image_std_ = read_rgb_triple(runtime_, "image_std", true);
        for (std::size_t c = 0; c < 3; ++c) {
            for (float endpoint : {0.0F, 1.0F}) {
                const float normalized = (endpoint - image_mean_[c]) / image_std_[c];
                if (!std::isfinite(normalized) || std::abs(normalized) > 1e6F)
                    throw std::invalid_argument("Invalid Video-LLaVA normalization range");
            }
        }

        const auto& theta = runtime_.at("rope_theta");
        if (!theta.is_number() || !(theta.get<double>() >= 1e-30 && theta.get<double>() <= 1e30))
            throw std::invalid_argument("Invalid Video-LLaVA RoPE theta");

        const auto raw_embeddings = context.reader.read_section("embeddings.bf16");
        const std::size_t expected_elements = static_cast<std::size_t>(vocab_) * hidden_;
        if (raw_embeddings.size() != expected_elements * sizeof(uint16_t))
            throw std::invalid_argument("Invalid Video-LLaVA embeddings.bf16 size");
        embeddings_.resize(expected_elements);
        std::memcpy(embeddings_.data(), raw_embeddings.data(), raw_embeddings.size());
        for (uint16_t bits : embeddings_) {
            if ((bits & 0x7F80U) == 0x7F80U)
                throw std::invalid_argument("Video-LLaVA embeddings.bf16 contains non-finite data");
        }

        image_vision_ = load_module(context, "image_vision.plan");
        video_vision_ = load_module(context, "video_vision.plan");
        decoder_ = load_module(context, "decoder.plan");

        const int vision_opt = std::min(4, vision_batch_);
        check_tensor(*image_vision_, "pixel_values", DType::kFloat32,
                     {vision_opt, 3, image_size_, image_size_}, true);
        check_profile_bounds(*image_vision_, "pixel_values", {1, 3, image_size_, image_size_},
                             {vision_batch_, 3, image_size_, image_size_});
        check_tensor(*image_vision_, "image_features", DType::kFloat32,
                     {vision_batch_, image_tokens_, hidden_}, false);

        check_tensor(*video_vision_, "pixel_values", DType::kFloat32,
                     {vision_opt, 3, image_size_, image_size_}, true);
        check_profile_bounds(*video_vision_, "pixel_values", {1, 3, image_size_, image_size_},
                             {vision_batch_, 3, image_size_, image_size_});
        check_tensor(*video_vision_, "video_features", DType::kFloat32,
                     {vision_batch_, video_frame_tokens_, hidden_}, false);

        const int opt = std::min(64, chunk_);
        const int kv_width = kv_heads_ * head_dim_;
        check_tensor(*decoder_, "inputs_embeds", DType::kFloat32, {opt, hidden_}, true);
        check_profile_bounds(*decoder_, "inputs_embeds", {1, hidden_}, {chunk_, hidden_});
        check_tensor(*decoder_, "position_id", DType::kInt32, {opt}, true);
        check_profile_bounds(*decoder_, "position_id", {1}, {chunk_});
        check_tensor(*decoder_, "attention_mask", DType::kFloat32, {opt, capacity_ + opt}, true);
        check_profile_bounds(*decoder_, "attention_mask", {1, capacity_ + 1},
                             {chunk_, capacity_ + chunk_});
        check_tensor(*decoder_, "logits", DType::kFloat32, {1, vocab_}, false);

        for (int layer = 0; layer < layers_; ++layer) {
            for (const char* kind : {"k", "v"}) {
                const auto suffix = std::string(kind) + "_" + std::to_string(layer);
                check_tensor(*decoder_, "cache_" + suffix, DType::kBFloat16, {capacity_, kv_width},
                             true);
                check_tensor(*decoder_, "present_" + suffix, DType::kBFloat16, {chunk_, kv_width},
                             false);
                cache_.push_back(DeviceTensor::zeros({capacity_, kv_width}, DType::kBFloat16,
                                                     decoder_->stream()));
                if (!cache_.back().ok())
                    throw std::runtime_error("Video-LLaVA KV cache allocation failed");
                decoder_->bind_external("cache_" + suffix, cache_.back().data());
            }
        }
    }

    const char* task() const noexcept override { return task_.c_str(); }

    std::vector<TaskInstance> task_bindings() override {
        return {bind<IImagesTextToText>(*this, config_view()),
                bind<IVideoTextToText>(*this, config_view()),
                bind<IImageVideoTextToText>(*this, config_view())};
    }

    TextResult run(const ImagesTextToTextRequest& request, ConfigView supplied) override {
        if (!request.tools.empty())
            throw std::invalid_argument("Video-LLaVA does not support tool definitions");
        return run_messages(request.messages, supplied, /*allow_image=*/true,
                            /*allow_video=*/false);
    }

    TextResult run(const VideoTextToTextRequest& request, ConfigView supplied) override {
        if (!request.tools.empty())
            throw std::invalid_argument("Video-LLaVA does not support tool definitions");
        return run_messages(request.messages, supplied, /*allow_image=*/false,
                            /*allow_video=*/true);
    }

    TextResult run(const ImageVideoTextToTextRequest& request, ConfigView supplied) override {
        return run_messages(request.messages, supplied, /*allow_image=*/true, /*allow_video=*/true);
    }

  private:
    std::string task_;
    Json runtime_;
    const int vocab_;
    Tokenizer tokenizer_;
    std::vector<uint16_t> embeddings_;
    std::array<float, 3> image_mean_{};
    std::array<float, 3> image_std_{};
    int hidden_{}, layers_{}, kv_heads_{}, head_dim_{}, capacity_{}, chunk_{};
    int vision_batch_{}, image_size_{}, patch_size_{}, image_tokens_{}, video_frame_tokens_{};
    int32_t bos_{}, eos_{}, image_token_{}, video_token_{};
    // Execution contexts are destroyed before external KV cache storage.
    std::vector<DeviceTensor> cache_;
    std::unique_ptr<ITrtModule> image_vision_, video_vision_, decoder_;
    std::mutex mutex_;

    void validate_user_text(std::string_view text) const {
        for (const auto& special : tokenizer_.special_tokens()) {
            if (text.find(special) != std::string_view::npos)
                throw std::invalid_argument("Video-LLaVA text must not contain reserved token " +
                                            special);
        }
    }

    static void append_prompt(std::string& prompt, std::string_view piece) {
        if (piece.size() > kMaxPromptBytes || prompt.size() + piece.size() > kMaxPromptBytes)
            throw std::invalid_argument("Video-LLaVA prompt exceeds maximum byte length");
        prompt += piece;
    }

    template <typename Message>
    TextResult run_messages(Span<const Message> messages, ConfigView supplied, bool allow_image,
                            bool allow_video) {
        const auto config = read_config(supplied);
        Sampler sampler(config.sampling);
        if (config.max_new_tokens > capacity_ || messages.empty())
            throw std::invalid_argument("Invalid Video-LLaVA generation request");
        const std::size_t budget = static_cast<std::size_t>(capacity_ - config.max_new_tokens + 1);
        const auto setup_start = Clock::now();

        std::string prompt;
        std::vector<const ImageView*> images;
        std::vector<const VideoView*> videos;
        std::size_t media_tokens_total = 0;

        for (std::size_t m_idx = 0; m_idx < messages.size(); ++m_idx) {
            const auto& message = messages[m_idx];
            if (message.role == MessageRole::System) {
                std::string combined;
                for (const auto& part : message.parts) {
                    const auto* text = std::get_if<TextPartView>(&part);
                    if (!text)
                        throw std::invalid_argument("Video-LLaVA system message accepts text only");
                    append_prompt(combined, text->text);
                    append_prompt(combined, " ");
                }
                validate_user_text(combined);
                append_prompt(prompt, combined);
            } else if (message.role == MessageRole::User) {
                append_prompt(prompt, "USER: ");
                bool saw_part = false;
                for (const auto& part : message.parts) {
                    if constexpr (std::is_same_v<Message, ImagesTextMessage> ||
                                  std::is_same_v<Message, ImageVideoTextMessage>) {
                        if (const auto* image = std::get_if<ImageView>(&part)) {
                            if (!allow_image)
                                throw std::invalid_argument("Image part not allowed for this task");
                            if (static_cast<std::size_t>(image_tokens_) >
                                budget - media_tokens_total)
                                throw std::invalid_argument(
                                    "Video-LLaVA images exceed the decoder context");
                            media_tokens_total += static_cast<std::size_t>(image_tokens_);
                            images.push_back(image);
                            append_prompt(prompt, "<image>");
                            saw_part = true;
                            continue;
                        }
                    }
                    if constexpr (std::is_same_v<Message, VideoTextMessage> ||
                                  std::is_same_v<Message, ImageVideoTextMessage>) {
                        if (const auto* video = std::get_if<VideoView>(&part)) {
                            if (!allow_video)
                                throw std::invalid_argument("Video part not allowed for this task");
                            if (video->frames.empty())
                                throw std::invalid_argument(
                                    "Video-LLaVA video input must contain at least one frame");
                            validate_video_timestamps(*video);
                            const std::size_t per_frame =
                                static_cast<std::size_t>(video_frame_tokens_);
                            if (video->frames.size() > (budget - media_tokens_total) / per_frame)
                                throw std::invalid_argument(
                                    "Video-LLaVA video exceeds the decoder context");
                            media_tokens_total += video->frames.size() * per_frame;
                            videos.push_back(video);
                            append_prompt(prompt, "<video>");
                            saw_part = true;
                            continue;
                        }
                    }
                    if (const auto* text = std::get_if<TextPartView>(&part)) {
                        validate_user_text(text->text);
                        if (saw_part && !text->text.empty() && text->text.front() != '\n' &&
                            text->text.front() != ' ')
                            append_prompt(prompt, "\n");
                        append_prompt(prompt, text->text);
                        saw_part = true;
                    } else {
                        throw std::invalid_argument("Unsupported Video-LLaVA message part");
                    }
                }
                append_prompt(prompt, " ");
            } else if (message.role == MessageRole::Assistant) {
                append_prompt(prompt, "ASSISTANT: ");
                std::string combined;
                for (const auto& part : message.parts) {
                    const auto* text = std::get_if<TextPartView>(&part);
                    if (!text)
                        throw std::invalid_argument(
                            "Video-LLaVA assistant history accepts text only");
                    append_prompt(combined, text->text);
                }
                validate_user_text(combined);
                append_prompt(prompt, combined);
                append_prompt(prompt, "</s>");
            } else {
                throw std::invalid_argument(
                    "Video-LLaVA supports system, user and assistant roles");
            }
        }
        append_prompt(prompt, "ASSISTANT:");

        if (images.empty() && videos.empty())
            throw std::invalid_argument("Video-LLaVA requires at least one image or video input");

        const auto ids = tokenizer_.encode(prompt);
        if (ids.empty() || ids.size() > budget)
            throw std::invalid_argument("Video-LLaVA prompt exceeds the decoder context");

        std::lock_guard<std::mutex> lock(mutex_);
        const std::size_t media_slots = images.size() + videos.size();
        const std::size_t text_rows = ids.size() > media_slots ? ids.size() - media_slots : 0;
        if (text_rows > budget - media_tokens_total)
            throw std::invalid_argument("Video-LLaVA input exceeds the built decoder context");
        std::vector<float> rows;
        rows.reserve((text_rows + media_tokens_total) * static_cast<std::size_t>(hidden_));
        std::size_t image_idx = 0;
        std::size_t video_idx = 0;
        for (int32_t id : ids) {
            if (id == image_token_) {
                if (image_idx >= images.size())
                    throw std::invalid_argument("Video-LLaVA prompt has extra image slots");
                append_image(rows, *images[image_idx++], budget);
            } else if (id == video_token_) {
                if (video_idx >= videos.size())
                    throw std::invalid_argument("Video-LLaVA prompt has extra video slots");
                append_video(rows, *videos[video_idx++], budget);
            } else {
                append_embedding(rows, id, budget);
            }
        }
        if (image_idx != images.size() || video_idx != videos.size())
            throw std::invalid_argument("Video-LLaVA prompt lacks media slots");

        for (auto& tensor : cache_)
            cuda_check(cudaMemsetAsync(tensor.data(), 0, tensor.nbytes(), decoder_->stream()));

        TextResult result;
        result.setup_ms = elapsed_ms(setup_start);

        const auto prefill_start = Clock::now();
        const std::size_t seq_len = rows.size() / static_cast<std::size_t>(hidden_);
        std::vector<float> logits;
        for (std::size_t offset = 0; offset < seq_len; offset += static_cast<std::size_t>(chunk_)) {
            const int count =
                static_cast<int>(std::min(seq_len - offset, static_cast<std::size_t>(chunk_)));
            logits = step(rows.data() + offset * static_cast<std::size_t>(hidden_), count,
                          static_cast<int>(offset));
        }
        result.prefill_ms = elapsed_ms(prefill_start);

        const auto decode_start = Clock::now();
        for (int i = 0; i < config.max_new_tokens; ++i) {
            const int32_t token = sampler.next(logits.data(), tokenizer_.vocab_size());
            result.token_ids.push_back(token);
            if (token == eos_ || i + 1 == config.max_new_tokens)
                break;
            rows.clear();
            append_embedding(rows, token, 1);
            logits = step(rows.data(), 1, static_cast<int>(seq_len) + i);
        }
        result.decode_ms = elapsed_ms(decode_start);
        result.text = tokenizer_.decode(result.token_ids);
        return result;
    }

    void check_budget(const std::vector<float>& rows, std::size_t extra, std::size_t budget) const {
        const std::size_t current = rows.size() / static_cast<std::size_t>(hidden_);
        if (extra > budget - current)
            throw std::invalid_argument("Video-LLaVA input exceeds the built decoder context");
    }

    void append_embedding(std::vector<float>& rows, int32_t id, std::size_t budget) const {
        check_budget(rows, 1, budget);
        if (id < 0 || id >= vocab_)
            throw std::invalid_argument("Video-LLaVA token ID is outside the vocabulary");
        const std::size_t offset = static_cast<std::size_t>(id) * static_cast<std::size_t>(hidden_);
        for (int j = 0; j < hidden_; ++j)
            rows.push_back(bf16_to_f32(embeddings_[offset + static_cast<std::size_t>(j)]));
    }

    void encode_vision_batch(ITrtModule& module, const char* output_name, int tokens_per_item,
                             Span<const float> pixels, int count, std::vector<float>& rows) {
        const std::size_t item_pixels = static_cast<std::size_t>(3) * image_size_ * image_size_;
        if (pixels.size() != item_pixels * static_cast<std::size_t>(count))
            throw std::logic_error("Video-LLaVA invalid vision pixel buffer");
        for (int offset = 0; offset < count; offset += vision_batch_) {
            const int batch = std::min(count - offset, vision_batch_);
            const TensorMap input{
                {"pixel_values",
                 {const_cast<float*>(pixels.data() +
                                     static_cast<std::size_t>(offset) * item_pixels),
                  {batch, 3, image_size_, image_size_},
                  DType::kFloat32}}};
            const auto out = module.forward(input).at(output_name);
            const std::vector<int64_t> expected{batch, tokens_per_item, hidden_};
            if (!out.data || out.dtype != DType::kFloat32 || out.shape != expected)
                throw std::runtime_error("Video-LLaVA vision engine output shape mismatch");
            const std::size_t total = static_cast<std::size_t>(batch) * tokens_per_item * hidden_;
            const auto* values = static_cast<const float*>(out.data);
            if (!std::all_of(values, values + total, [](float x) { return std::isfinite(x); }))
                throw std::runtime_error("Video-LLaVA vision engine produced non-finite features");
            rows.insert(rows.end(), values, values + total);
        }
    }

    void append_image(std::vector<float>& rows, const ImageView& view, std::size_t budget) {
        check_budget(rows, static_cast<std::size_t>(image_tokens_), budget);
        const auto pixels = image_pixels(view, image_size_, image_mean_, image_std_);
        encode_vision_batch(*image_vision_, "image_features", image_tokens_,
                            {pixels.data(), pixels.size()}, 1, rows);
    }

    void append_video(std::vector<float>& rows, const VideoView& video, std::size_t budget) {
        const std::size_t frame_count = video.frames.size();
        const std::size_t total_tokens =
            frame_count * static_cast<std::size_t>(video_frame_tokens_);
        check_budget(rows, total_tokens, budget);
        const bool float_resize = video_uses_float_resize(video.frames);
        const std::size_t item_pixels = static_cast<std::size_t>(3) * image_size_ * image_size_;
        std::vector<float> batch_pixels;
        batch_pixels.reserve(frame_count * item_pixels);
        for (const auto& frame : video.frames) {
            const auto pixels =
                video_frame_pixels(frame, image_size_, image_mean_, image_std_, float_resize);
            batch_pixels.insert(batch_pixels.end(), pixels.begin(), pixels.end());
        }
        encode_vision_batch(*video_vision_, "video_features", video_frame_tokens_,
                            {batch_pixels.data(), batch_pixels.size()},
                            static_cast<int>(frame_count), rows);
    }

    std::vector<float> step(const float* embeddings, int count, int offset) {
        std::vector<int32_t> positions(static_cast<std::size_t>(count));
        for (int i = 0; i < count; ++i)
            positions[static_cast<std::size_t>(i)] = offset + i;
        const int keys = capacity_ + count;
        std::vector<float> mask(static_cast<std::size_t>(count) * keys,
                                std::numeric_limits<float>::lowest());
        for (int i = 0; i < count; ++i) {
            std::fill_n(mask.data() + static_cast<std::size_t>(i) * keys, offset, 0.0F);
            std::fill_n(mask.data() + static_cast<std::size_t>(i) * keys + capacity_, i + 1, 0.0F);
        }
        TensorMap input{
            {"inputs_embeds", {const_cast<float*>(embeddings), {count, hidden_}, DType::kFloat32}},
            {"position_id", {positions.data(), {count}, DType::kInt32}},
            {"attention_mask", {mask.data(), {count, keys}, DType::kFloat32}},
        };
        std::vector<float> logits(static_cast<std::size_t>(vocab_));
        const std::size_t row_bytes =
            static_cast<std::size_t>(kv_heads_) * head_dim_ * sizeof(uint16_t);
        try {
            decoder_->forward_async(input);
            cuda_check(cudaMemcpyAsync(logits.data(), decoder_->device_ptr("logits"),
                                       logits.size() * sizeof(float), cudaMemcpyDeviceToHost,
                                       decoder_->stream()));
            for (int layer = 0; layer < layers_; ++layer) {
                for (int kind = 0; kind < 2; ++kind) {
                    const auto name =
                        std::string("present_") + (kind ? "v_" : "k_") + std::to_string(layer);
                    cuda_check(cudaMemcpyAsync(
                        static_cast<uint8_t*>(
                            cache_[static_cast<std::size_t>(2 * layer + kind)].data()) +
                            static_cast<std::size_t>(offset) * row_bytes,
                        decoder_->device_ptr(name), static_cast<std::size_t>(count) * row_bytes,
                        cudaMemcpyDeviceToDevice, decoder_->stream()));
                }
            }
            decoder_->sync();
        } catch (...) {
            cudaStreamSynchronize(decoder_->stream());
            throw;
        }
        if (!std::all_of(logits.begin(), logits.end(), [](float x) { return std::isfinite(x); }))
            throw std::runtime_error("Video-LLaVA decoder produced non-finite logits");
        return logits;
    }
};

} // namespace
} // namespace trtmc::video_llava

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    return new trtmc::video_llava::Pipeline(context);
}
