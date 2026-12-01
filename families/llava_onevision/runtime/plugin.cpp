/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "media.h"
#include "request.h"
#include "sampler.h"
#include "tokenizer.h"
#include "trtmc/internal/language.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cuda_fp16.h>
#include <limits>
#include <mutex>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace trtmc::llava_onevision {
namespace {
using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;
using namespace internal;

double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

void cuda_check(cudaError_t error) {
    if (error != cudaSuccess)
        throw std::runtime_error(std::string("LLaVA-OneVision CUDA error: ") +
                                 cudaGetErrorString(error));
}

std::string read_text(const BundleReader& reader, const char* name) {
    const auto bytes = reader.read_section(name);
    return {bytes.begin(), bytes.end()};
}

std::unique_ptr<ITrtModule> load(const FamilyContext& context, const char* name) {
    const auto plan = context.reader.read_section(name);
    auto module = context.backend.create_module(plan.data(), plan.size(), {});
    if (!module || !module->ok())
        throw std::runtime_error(std::string("LLaVA-OneVision failed to load ") + name);
    module->set_timing_label(name);
    return module;
}

int bounded(const Json& document, const char* name, int low, int high) {
    const auto& value = document.at(name);
    if (!value.is_number_unsigned() || value.get<uint64_t>() < uint64_t(low) ||
        value.get<uint64_t>() > uint64_t(high))
        throw std::invalid_argument(std::string("Invalid LLaVA-OneVision runtime field ") + name);
    return value.get<int>();
}

void check_tensor(const ITrtModule& module, const std::string& name, DType dtype,
                  const std::vector<int64_t>& shape, bool input) {
    if (!(input ? module.has_input(name) : module.has_output(name)) ||
        module.tensor_dtype(name) != dtype || module.tensor_shape(name) != shape)
        throw std::invalid_argument("LLaVA-OneVision engine tensor does not match bundle: " + name);
}

std::string_view role_name(MessageRole role) {
    switch (role) {
    case MessageRole::System:
        return "system";
    case MessageRole::User:
        return "user";
    case MessageRole::Assistant:
        return "assistant";
    default:
        throw std::invalid_argument("LLaVA-OneVision supports system, user and assistant roles");
    }
}

class Pipeline final : public IModel, public IImagesTextToText, public IVideoTextToText {
  public:
    explicit Pipeline(const FamilyContext& context)
        : task_(context.reader.info().task),
          runtime_(Json::parse(read_text(context.reader, "runtime.json"))),
          vocab_(bounded(runtime_, "vocab_size", 1, 262144)),
          tokenizer_(read_text(context.reader, "tokenizer.json"), vocab_) {
        if (context.kv_cache_size_bytes != 0)
            throw std::invalid_argument("llava_onevision does not support --kv-cache-size");
        if ((task_ != IImagesTextToText::kTask && task_ != IVideoTextToText::kTask) ||
            bounded(runtime_, "format", 1, 1) != 1)
            throw std::invalid_argument("Invalid LLaVA-OneVision bundle");
        hidden_ = bounded(runtime_, "hidden_size", 1, 4096);
        layers_ = bounded(runtime_, "num_hidden_layers", 1, 64);
        kv_heads_ = bounded(runtime_, "num_key_value_heads", 1, 64);
        head_dim_ = bounded(runtime_, "head_dim", 2, hidden_);
        capacity_ = bounded(runtime_, "max_sequence_length", 1, 32768);
        chunk_ = bounded(runtime_, "max_prefill_chunk", 1, std::min(128, capacity_));
        vision_batch_ = bounded(runtime_, "vision_batch", 1, 4);
        image_size_ = bounded(runtime_, "image_size", 8, 512);
        side_ = bounded(runtime_, "patch_side", 1, 32);
        image_token_ = bounded(runtime_, "image_token_id", 0, vocab_ - 1);
        video_token_ = bounded(runtime_, "video_token_id", 0, vocab_ - 1);
        eos_ = bounded(runtime_, "eos_token_id", 0, vocab_ - 1);
        if (head_dim_ % 2 || hidden_ % head_dim_ || (hidden_ / head_dim_) % kv_heads_ ||
            tokenizer_.added_token_id("<image>") != image_token_ ||
            tokenizer_.added_token_id("<video>") != video_token_ ||
            tokenizer_.added_token_id("<|im_end|>") != eos_ ||
            tokenizer_.added_token_id("<|im_start|>") < 0)
            throw std::invalid_argument("Inconsistent LLaVA-OneVision bundle metadata");
        const auto& grids = runtime_.at("image_grid_pinpoints");
        if (!grids.is_array() || grids.empty() || grids.size() > 36)
            throw std::invalid_argument("Invalid LLaVA-OneVision grid array");
        for (const auto& grid : grids) {
            if (!grid.is_array() || grid.size() != 2 || !grid.at(0).is_number_unsigned() ||
                !grid.at(1).is_number_unsigned() ||
                grid.at(0).get<uint64_t>() > uint64_t(6 * image_size_) ||
                grid.at(1).get<uint64_t>() > uint64_t(6 * image_size_))
                throw std::invalid_argument("Invalid LLaVA-OneVision grid entry");
            const Size point{grid.at(0).get<int>(), grid.at(1).get<int>()};
            if (point.height == 0 || point.width == 0 || point.height % image_size_ ||
                point.width % image_size_ ||
                std::find(grids_.begin(), grids_.end(), point) != grids_.end())
                throw std::invalid_argument("Invalid or repeated LLaVA-OneVision grid entry");
            grids_.push_back(point);
        }

        embeddings_ = context.reader.read_section("embeddings.f16");
        const auto newline = context.reader.read_section("newline.f32");
        if (embeddings_.size() != size_t(vocab_) * hidden_ * sizeof(__half) ||
            newline.size() != size_t(hidden_) * sizeof(float))
            throw std::invalid_argument("Invalid LLaVA-OneVision embedding table sizes");
        newline_.resize(size_t(hidden_));
        std::memcpy(newline_.data(), newline.data(), newline.size());
        if (!std::all_of(newline_.begin(), newline_.end(),
                         [](float x) { return std::isfinite(x); }))
            throw std::invalid_argument("Invalid LLaVA-OneVision newline embedding");
        const auto& theta = runtime_.at("rope_theta");
        if (!theta.is_number() || !(theta.get<double>() >= 1e-30 && theta.get<double>() <= 1e30))
            throw std::invalid_argument("Invalid LLaVA-OneVision RoPE theta");
        for (int j = 0; j < head_dim_ / 2; ++j)
            inverse_frequency_.push_back(
                1.0F / std::pow(theta.get<float>(), float(2 * j) / float(head_dim_)));

        decoder_ = load(context, "decoder.plan");
        vision_ = load(context, "vision.plan");
        check_tensor(*vision_, "pixel_values", DType::kFloat32,
                     {vision_batch_, 3, image_size_, image_size_}, true);
        check_tensor(*vision_, "image_features", DType::kFloat32,
                     {vision_batch_, side_ * side_, hidden_}, false);
        check_tensor(*decoder_, "inputs_embeds", DType::kFloat32, {std::min(64, chunk_), hidden_},
                     true);
        check_tensor(*decoder_, "rope_cos", DType::kFloat32, {std::min(64, chunk_), head_dim_},
                     true);
        check_tensor(*decoder_, "rope_sin", DType::kFloat32, {std::min(64, chunk_), head_dim_},
                     true);
        check_tensor(*decoder_, "attention_mask", DType::kFloat32,
                     {1, std::min(64, chunk_), capacity_ + std::min(64, chunk_)}, true);
        check_tensor(*decoder_, "logits", DType::kFloat32, {1, vocab_}, false);
        for (int layer = 0; layer < layers_; ++layer)
            for (const char* kind : {"k", "v"}) {
                const auto suffix = std::string(kind) + "_" + std::to_string(layer);
                check_tensor(*decoder_, "cache_" + suffix, DType::kFloat16,
                             {kv_heads_, capacity_, head_dim_}, true);
                check_tensor(*decoder_, "present_" + suffix, DType::kFloat16,
                             {kv_heads_, chunk_, head_dim_}, false);
                cache_.push_back(DeviceTensor::zeros({kv_heads_, capacity_, head_dim_},
                                                     DType::kFloat16, decoder_->stream()));
                if (!cache_.back().ok())
                    throw std::runtime_error("LLaVA-OneVision cache allocation failed");
                decoder_->bind_external("cache_" + suffix, cache_.back().data());
            }
    }

    const char* task() const noexcept override { return task_.c_str(); }

    std::vector<TaskInstance> task_bindings() override {
        return {bind<IImagesTextToText>(*this, config_view()),
                bind<IVideoTextToText>(*this, config_view())};
    }

    TextResult run(const ImagesTextToTextRequest& request, ConfigView supplied) override {
        return run_media<ImageView>(request, supplied, image_token_);
    }

    TextResult run(const VideoTextToTextRequest& request, ConfigView supplied) override {
        return run_media<VideoView>(request, supplied, video_token_);
    }

  private:
    std::string task_;
    Json runtime_;
    const int vocab_;
    Tokenizer tokenizer_;
    std::vector<char> embeddings_;
    std::vector<float> newline_;
    std::vector<Size> grids_;
    int hidden_{}, layers_{}, kv_heads_{}, head_dim_{}, capacity_{}, chunk_{};
    int vision_batch_{}, image_size_{}, side_{};
    int32_t image_token_{}, video_token_{}, eos_{};
    std::vector<float> inverse_frequency_;
    // Execution contexts are destroyed before external cache storage.
    std::vector<DeviceTensor> cache_;
    std::unique_ptr<ITrtModule> decoder_, vision_;
    std::mutex mutex_;

    template <typename Media, typename Request>
    TextResult run_media(const Request& request, ConfigView supplied, int32_t media_token) {
        const auto config = read_config(supplied);
        Sampler sampler(config.sampling);
        if (!request.tools.empty() || config.max_new_tokens > capacity_ || request.messages.empty())
            throw std::invalid_argument("Invalid LLaVA-OneVision generation request");
        const size_t budget = size_t(capacity_ - config.max_new_tokens + 1);
        const auto setup = Clock::now();
        size_t media_count = 0;
        for (const auto& message : request.messages)
            for (const auto& part : message.parts)
                if (std::holds_alternative<Media>(part) && ++media_count > budget)
                    throw std::invalid_argument("LLaVA-OneVision media count exceeds the context");
        if (media_count == 0)
            throw std::invalid_argument("LLaVA-OneVision requires at least one media input");
        if constexpr (std::is_same_v<Media, VideoView>)
            if (media_count != 1)
                throw std::invalid_argument("LLaVA-OneVision accepts one video per request");
        std::string prompt;
        std::vector<const Media*> media;
        const std::string_view marker = media_token == image_token_ ? "<image>" : "<video>";
        for (const auto& message : request.messages) {
            if (prompt.size() > (1U << 20) - 64)
                throw std::invalid_argument("LLaVA-OneVision prompt is too long");
            prompt += "<|im_start|>";
            prompt += role_name(message.role);
            prompt += ' ';
            for (const auto& part : message.parts)
                if (const auto* value = std::get_if<Media>(&part)) {
                    media.push_back(value);
                    prompt += marker;
                }
            for (const auto& part : message.parts) {
                if (const auto* text = std::get_if<TextPartView>(&part)) {
                    if (text->text.size() > (1U << 20) - 64 ||
                        prompt.size() + text->text.size() > (1U << 20) - 64 ||
                        text->text.find("<image>") != std::string_view::npos ||
                        text->text.find("<video>") != std::string_view::npos ||
                        text->text.find("<|im_start|>") != std::string_view::npos ||
                        text->text.find("<|im_end|>") != std::string_view::npos)
                        throw std::invalid_argument("Invalid LLaVA-OneVision message text");
                    prompt += '\n';
                    prompt += text->text;
                } else if (!std::holds_alternative<Media>(part)) {
                    throw std::invalid_argument("Unsupported LLaVA-OneVision message part");
                }
            }
            prompt += "<|im_end|>";
        }
        prompt += "<|im_start|>assistant\n";
        const auto ids = tokenizer_.encode(prompt);
        if (ids.empty() || ids.size() > budget)
            throw std::invalid_argument("LLaVA-OneVision prompt exceeds the decoder context");
        std::lock_guard<std::mutex> lock(mutex_);
        std::vector<float> rows;
        size_t media_index = 0;
        for (const auto id : ids) {
            if (id != media_token) {
                append_embedding(rows, id, budget);
                continue;
            }
            if (media_index >= media.size())
                throw std::invalid_argument("LLaVA-OneVision prompt has extra media slots");
            append_media(rows, *media[media_index++], media_count, budget);
        }
        if (media_index != media.size())
            throw std::invalid_argument("LLaVA-OneVision prompt lacks media slots");

        for (auto& tensor : cache_)
            cuda_check(cudaMemsetAsync(tensor.data(), 0, tensor.nbytes(), decoder_->stream()));
        TextResult result;
        result.setup_ms = elapsed(setup);
        const auto prefill = Clock::now();
        const size_t length = rows.size() / hidden_;
        std::vector<float> logits;
        for (size_t offset = 0; offset < length; offset += size_t(chunk_)) {
            const int count = int(std::min(length - offset, size_t(chunk_)));
            logits = step(rows.data() + offset * hidden_, count, int(offset));
        }
        result.prefill_ms = elapsed(prefill);
        const auto decode = Clock::now();
        for (int i = 0; i < config.max_new_tokens; ++i) {
            const int32_t token = sampler.next(logits.data(), tokenizer_.vocab_size());
            result.token_ids.push_back(token);
            if (token == eos_ || i + 1 == config.max_new_tokens)
                break;
            rows.clear();
            append_embedding(rows, token, 1);
            logits = step(rows.data(), 1, int(length) + i);
        }
        result.decode_ms = elapsed(decode);
        result.text = tokenizer_.decode(result.token_ids);
        return result;
    }

    void check_budget(const std::vector<float>& rows, size_t extra, size_t budget) const {
        if (extra > budget - rows.size() / hidden_)
            throw std::invalid_argument("LLaVA-OneVision input exceeds the built context");
    }

    void append_embedding(std::vector<float>& rows, int32_t id, size_t budget) const {
        check_budget(rows, 1, budget);
        if (id < 0 || id >= vocab_)
            throw std::invalid_argument("LLaVA-OneVision embedding id is outside the vocabulary");
        const auto* source = embeddings_.data() + size_t(id) * hidden_ * sizeof(__half);
        for (int j = 0; j < hidden_; ++j) {
            __half value;
            std::memcpy(&value, source + j * sizeof(value), sizeof(value));
            rows.push_back(__half2float(value));
        }
    }

    std::vector<float> encode_tiles(Span<const float> pixels, int tiles) {
        const size_t tile_size = size_t(image_size_) * image_size_ * 3;
        if (pixels.size() != tile_size * tiles)
            throw std::logic_error("LLaVA-OneVision invalid tile buffer");
        std::vector<float> features;
        features.reserve(size_t(tiles) * side_ * side_ * hidden_);
        for (int offset = 0; offset < tiles; offset += vision_batch_) {
            const int count = std::min(tiles - offset, vision_batch_);
            const TensorMap input{{"pixel_values",
                                   {const_cast<float*>(pixels.data() + size_t(offset) * tile_size),
                                    {count, 3, image_size_, image_size_},
                                    DType::kFloat32}}};
            const auto output = vision_->forward(input).at("image_features");
            const std::vector<int64_t> expected{count, side_ * side_, hidden_};
            if (!output.data || output.dtype != DType::kFloat32 || output.shape != expected)
                throw std::runtime_error(
                    "LLaVA-OneVision vision result does not match its profile");
            const Span<const float> values{static_cast<const float*>(output.data),
                                           size_t(count) * side_ * side_ * hidden_};
            if (!std::all_of(values.begin(), values.end(),
                             [](float x) { return std::isfinite(x); }))
                throw std::runtime_error(
                    "LLaVA-OneVision vision engine returned non-finite features");
            features.insert(features.end(), values.begin(), values.end());
        }
        return features;
    }

    void append_media(std::vector<float>& rows, const ImageView& view, size_t media_count,
                      size_t budget) {
        if (view.height > 8192 || view.width > 8192)
            throw std::invalid_argument("LLaVA-OneVision image dimensions exceed 8192");
        const auto grids =
            media_count == 1 ? Span<const Size>(grids_.data(), grids_.size()) : Span<const Size>();
        const auto layout =
            layout_image({int(view.height), int(view.width)}, grids, image_size_, side_);
        check_budget(rows, size_t(layout.tokens()), budget);
        const auto pixels = image_pixels(view, image_size_, layout);
        const auto features = encode_tiles({pixels.data(), pixels.size()}, layout.tiles());
        const auto packed = pack_image({features.data(), features.size()},
                                       {newline_.data(), newline_.size()}, layout);
        rows.insert(rows.end(), packed.begin(), packed.end());
    }

    void append_media(std::vector<float>& rows, const VideoView& video, size_t, size_t budget) {
        const int side = (side_ + 1) / 2;
        const size_t tokens_per_frame = size_t(side) * side;
        if (video.frames.empty() || video.frames.size() > (budget - 1) / tokens_per_frame)
            throw std::invalid_argument(
                "LLaVA-OneVision video frame count exceeds the decoder context");
        check_budget(rows, video.frames.size() * tokens_per_frame + 1, budget);
        // Transformers composites and promotes the entire video when any frame
        // contains transparency, including opaque frames next to it.
        const bool float_resize = video_uses_float_resize(video.frames);
        for (const auto& frame : video.frames) {
            const auto pixels = video_pixels(frame, image_size_, float_resize);
            const auto features = encode_tiles({pixels.data(), pixels.size()}, 1);
            const auto pooled = pool_frame({features.data(), features.size()}, side_, hidden_);
            rows.insert(rows.end(), pooled.begin(), pooled.end());
        }
        rows.insert(rows.end(), newline_.begin(), newline_.end());
    }

    // One decoder call over `count` new rows at cache offset `offset`.
    std::vector<float> step(const float* embeddings, int count, int offset) {
        const int dim = head_dim_;
        std::vector<float> cosine(size_t(count) * dim), sine(cosine.size());
        for (int i = 0; i < count; ++i)
            for (int j = 0; j < dim / 2; ++j) {
                const float phase = inverse_frequency_[size_t(j)] * float(offset + i);
                for (int half = 0; half < 2; ++half) {
                    cosine[size_t(i) * dim + j + half * (dim / 2)] = std::cos(phase);
                    sine[size_t(i) * dim + j + half * (dim / 2)] = std::sin(phase);
                }
            }
        // Row i sees cache slots [0, offset) and the new rows [0, i].
        const int keys = capacity_ + count;
        std::vector<float> mask(size_t(count) * keys, std::numeric_limits<float>::lowest());
        for (int i = 0; i < count; ++i) {
            std::fill_n(mask.data() + size_t(i) * keys, offset, 0.0F);
            std::fill_n(mask.data() + size_t(i) * keys + capacity_, i + 1, 0.0F);
        }
        TensorMap input{
            {"inputs_embeds", {const_cast<float*>(embeddings), {count, hidden_}, DType::kFloat32}},
            {"rope_cos", {cosine.data(), {count, dim}, DType::kFloat32}},
            {"rope_sin", {sine.data(), {count, dim}, DType::kFloat32}},
            {"attention_mask", {mask.data(), {1, count, keys}, DType::kFloat32}},
        };
        std::vector<float> logits(static_cast<size_t>(vocab_));
        try {
            decoder_->forward_async(input);
            cuda_check(cudaMemcpyAsync(logits.data(), decoder_->device_ptr("logits"),
                                       logits.size() * sizeof(float), cudaMemcpyDeviceToHost,
                                       decoder_->stream()));
            const size_t row = size_t(dim) * sizeof(__half);
            for (int layer = 0; layer < layers_; ++layer)
                for (int kind = 0; kind < 2; ++kind) {
                    const auto name =
                        std::string("present_") + (kind ? "v_" : "k_") + std::to_string(layer);
                    cuda_check(cudaMemcpy2DAsync(
                        static_cast<uint8_t*>(cache_[size_t(2 * layer + kind)].data()) +
                            offset * row,
                        size_t(capacity_) * row, decoder_->device_ptr(name), size_t(count) * row,
                        size_t(count) * row, size_t(kv_heads_), cudaMemcpyDeviceToDevice,
                        decoder_->stream()));
                }
            decoder_->sync();
        } catch (...) {
            cudaStreamSynchronize(decoder_->stream());
            throw;
        }
        if (!std::all_of(logits.begin(), logits.end(), [](float x) { return std::isfinite(x); }))
            throw std::runtime_error("LLaVA-OneVision decoder produced non-finite logits");
        return logits;
    }
};

} // namespace
} // namespace trtmc::llava_onevision

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    return new trtmc::llava_onevision::Pipeline(context);
}
