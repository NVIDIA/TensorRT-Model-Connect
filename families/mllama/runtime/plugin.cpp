/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/mllama/runtime/image_preprocess.h"
#include "families/mllama/runtime/prompt.h"
#include "families/mllama/runtime/tokenizer.h"
#include "trtmc/internal/language.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/text.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cuda_runtime_api.h>
#include <limits>
#include <mutex>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <unordered_set>

namespace trtmc::mllama {
namespace {
using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;
using namespace internal;

double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
void cuda_check(cudaError_t error) {
    if (error != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(error));
}
std::string read_text(const BundleReader& reader, const char* name) {
    auto bytes = reader.read_section(name);
    return {bytes.begin(), bytes.end()};
}
std::unique_ptr<ITrtModule> load(const FamilyContext& context, const char* name) {
    auto plan = context.reader.read_section(name);
    auto module = context.backend.create_module(plan.data(), plan.size(), {});
    if (!module || !module->ok())
        throw std::runtime_error(std::string("Mllama failed to load ") + name);
    module->set_timing_label(name);
    return module;
}
std::vector<uint8_t> rgb_bytes(const ImageView& image) {
    if (image.data == nullptr || image.channels != 3 || image.height == 0 || image.width == 0 ||
        image.height > uint32_t(std::numeric_limits<int32_t>::max()) ||
        image.width > uint32_t(std::numeric_limits<int32_t>::max()))
        throw std::invalid_argument("Mllama requires a non-empty RGB image");
    const size_t values = size_t(image.height) * image.width * 3;
    std::vector<uint8_t> rgb(values);
    if (image.format == ImageFormat::UInt8) {
        if (image.byte_size != values)
            throw std::invalid_argument("Mllama RGB image byte size does not match its shape");
        std::memcpy(rgb.data(), image.data, values);
    } else {
        if (image.byte_size != values * sizeof(float))
            throw std::invalid_argument("Mllama RGB image byte size does not match its shape");
        // Float pixels are the [0, 1] scaling of 8-bit values; the reference
        // resamples the 8-bit image.
        const auto* source = static_cast<const float*>(image.data);
        for (size_t i = 0; i < values; ++i)
            rgb[i] = uint8_t(std::lround(std::clamp(source[i], 0.0F, 1.0F) * 255.0F));
    }
    return rgb;
}

const std::vector<ConfigField>& fields() {
    static const std::vector<ConfigField> result{
        {"max_new_tokens", ConfigKind::I64, int64_t{64},
         "Maximum generated tokens; decoding is greedy and stops at EOS"},
    };
    return result;
}
Span<const ConfigField> field_view() {
    return {fields().data(), fields().size()};
}

class Pipeline final : public IModel, public IImagesTextToText {
  public:
    explicit Pipeline(const FamilyContext& context)
        : task_(context.reader.info().task),
          metadata_(Json::parse(read_text(context.reader, "runtime.json"))) {
        if (context.kv_cache_size_bytes != 0)
            throw std::invalid_argument("mllama does not support --kv-cache-size");
        if (metadata_.at("format") != 1)
            throw std::invalid_argument("Unsupported Mllama bundle format");
        const auto tokenizer_json = read_text(context.reader, "tokenizer.json");
        tokenizer_ = CreateBpeTokenizer(tokenizer_json.data(), tokenizer_json.size(), false);
        vocab_ = metadata_.at("vocab_size");
        layers_ = metadata_.at("num_hidden_layers");
        kv_heads_ = metadata_.at("num_key_value_heads");
        head_dim_ = metadata_.at("head_dim");
        capacity_ = metadata_.at("max_sequence_length");
        image_token_ = metadata_.at("image_token_id");
        self_layers_ = metadata_.at("self_attention_layers").get<std::vector<int32_t>>();
        cross_layers_ = metadata_.at("cross_attention_layers").get<std::vector<int32_t>>();
        inverse_frequency_ = metadata_.at("rope_inverse_frequency").get<std::vector<float>>();
        patches_per_tile_ = metadata_.at("patches_per_tile");
        reserved_text_ = metadata_.at("reserved_text").get<std::vector<std::string>>();
        clean_up_ = metadata_.value("clean_up_tokenization_spaces", false);
        image_.tile_size = metadata_.at("tile_size");
        image_.max_image_tiles = metadata_.at("max_image_tiles");
        image_.rescale_factor = metadata_.at("rescale_factor");
        image_.mean = metadata_.at("image_mean").get<std::array<float, 3>>();
        image_.std = metadata_.at("image_std").get<std::array<float, 3>>();
        for (const int32_t id : metadata_.at("eos_token_ids").get<std::vector<int32_t>>())
            eos_.insert(id);
        if (!tokenizer_ || vocab_ <= 0 || kv_heads_ <= 0 || head_dim_ <= 0 || head_dim_ % 2 ||
            capacity_ <= 0 || eos_.empty() || patches_per_tile_ <= 0 ||
            inverse_frequency_.size() != size_t(head_dim_) / 2 ||
            self_layers_.size() + cross_layers_.size() != size_t(layers_) ||
            tokenizer_->id_for_token("<|image|>") != image_token_)
            throw std::invalid_argument("Invalid Mllama runtime metadata");
        vision_ = load(context, "vision.plan");
        decoder_ = load(context, "decoder.plan");
        const auto keys = int64_t(image_.max_image_tiles) * patches_per_tile_;
        for (const int32_t layer : self_layers_)
            for (const char* kind : {"k", "v"}) {
                cache_.emplace_back(DeviceTensor::zeros({kv_heads_, capacity_, head_dim_},
                                                        DType::kBFloat16, decoder_->stream()));
                if (!cache_.back().ok())
                    throw std::runtime_error("Mllama cache allocation failed");
                decoder_->bind_external(std::string("cache_") + kind + "_" + std::to_string(layer),
                                        cache_.back().data());
            }
        for (const int32_t layer : cross_layers_)
            for (const char* kind : {"k", "v"}) {
                const auto name = std::string("cross_") + kind + "_" + std::to_string(layer);
                const auto shape = vision_->tensor_shape(name);
                if (shape != std::vector<int64_t>{kv_heads_, keys, head_dim_} ||
                    vision_->tensor_dtype(name) != DType::kBFloat16)
                    throw std::invalid_argument("Mllama vision engine image keys do not match the "
                                                "decoder");
                image_kv_.emplace_back(
                    DeviceTensor::zeros(shape, DType::kBFloat16, decoder_->stream()));
                if (!image_kv_.back().ok())
                    throw std::runtime_error("Mllama image key allocation failed");
                decoder_->bind_external(name, image_kv_.back().data());
            }
    }

    const char* task() const noexcept override { return task_.c_str(); }
    std::vector<TaskInstance> task_bindings() override {
        return {bind<IImagesTextToText>(*this, field_view())};
    }

    TextResult run(const ImagesTextToTextRequest& input, ConfigView supplied) override {
        validate_config(field_view(), supplied);
        const auto requested = *config_get<int64_t>(supplied, field_view(), "max_new_tokens");
        if (requested < 1 || requested > capacity_)
            throw std::invalid_argument("Mllama max_new_tokens must be between 1 and the built "
                                        "sequence capacity");
        const auto tokenize = Clock::now();
        const auto prompt = render_chat(input.messages, input.tools, reserved_text_);
        const auto ids = tokenizer_->encode(prompt.text);
        // The last generated token is never fed back, so it needs no cache row.
        if (ids.size() + size_t(requested - 1) > size_t(capacity_))
            throw std::invalid_argument(
                "Mllama prompt and max_new_tokens exceed the built sequence capacity");
        const auto image_row = std::find(ids.begin(), ids.end(), image_token_);
        if (std::count(ids.begin(), ids.end(), image_token_) != 1)
            throw std::runtime_error("Mllama prompt does not tokenize to one image token");
        const double tokenize_ms = elapsed(tokenize);
        std::lock_guard<std::mutex> lock(mutex_);
        const auto setup = Clock::now();
        const auto rgb = rgb_bytes(prompt.image);
        const auto tiled = preprocess_image(rgb.data(), int32_t(prompt.image.height),
                                            int32_t(prompt.image.width), image_);
        encode_image(tiled);
        image_row_ = int(image_row - ids.begin());
        vision_tokens_ = tiled.num_tiles * patches_per_tile_;
        for (auto& tensor : cache_)
            cuda_check(cudaMemsetAsync(tensor.data(), 0, tensor.nbytes(), decoder_->stream()));
        TextResult result;
        result.setup_ms = tokenize_ms + elapsed(setup);
        const auto prefill = Clock::now();
        auto logits = step(ids, 0);
        result.prefill_ms = elapsed(prefill);
        const auto decode = Clock::now();
        for (int64_t i = 0; i < requested; ++i) {
            // Greedy selection keeps the first maximum, like the reference argmax.
            const auto token =
                int32_t(std::max_element(logits.begin(), logits.end()) - logits.begin());
            result.token_ids.push_back(token);
            if (eos_.count(token) != 0 || i + 1 == requested)
                break;
            logits = step({token}, int(ids.size() + size_t(i)));
        }
        result.decode_ms = elapsed(decode);
        result.text = tokenizer_->decode(result.token_ids);
        if (clean_up_)
            result.text = clean_up_tokenization(std::move(result.text));
        return result;
    }

  private:
    std::string task_;
    Json metadata_;
    std::unique_ptr<ITokenizer> tokenizer_;
    int vocab_{}, layers_{}, kv_heads_{}, head_dim_{}, capacity_{}, image_token_{};
    int patches_per_tile_{}, image_row_{}, vision_tokens_{};
    std::vector<int32_t> self_layers_, cross_layers_;
    std::vector<float> inverse_frequency_;
    std::vector<std::string> reserved_text_;
    bool clean_up_{false};
    ImageProcessing image_;
    std::unordered_set<int32_t> eos_;
    // Destroy execution contexts before their external cache storage.
    std::vector<DeviceTensor> cache_, image_kv_;
    std::unique_ptr<ITrtModule> vision_, decoder_;
    std::mutex mutex_;

    // Runs the vision engine and keeps every cross-attention layer's image
    // keys and values for the whole request.
    void encode_image(const TiledImage& tiled) {
        const int64_t tiles = image_.max_image_tiles, size = image_.tile_size;
        auto ratio = tiled.aspect_ratio_id;
        TensorMap input{
            {"pixel_values",
             {const_cast<float*>(tiled.pixel_values.data()),
              {tiles, 3, size, size},
              DType::kFloat32}},
            {"aspect_ratio_id", {&ratio, {1}, DType::kInt32}},
            {"aspect_ratio_mask",
             {const_cast<int32_t*>(tiled.aspect_ratio_mask.data()), {tiles}, DType::kInt32}},
        };
        vision_->forward_async(input);
        size_t index = 0;
        for (const int32_t layer : cross_layers_)
            for (const char* kind : {"k", "v"}) {
                auto& target = image_kv_[index++];
                const auto name = std::string("cross_") + kind + "_" + std::to_string(layer);
                cuda_check(cudaMemcpyAsync(target.data(), vision_->device_ptr(name),
                                           target.nbytes(), cudaMemcpyDeviceToDevice,
                                           vision_->stream()));
            }
        vision_->sync();
    }

    // Runs the token rows that start at sequence index `offset`; earlier
    // tokens come from the cache. Rows at or after the image token attend to
    // the image.
    std::vector<float> step(const std::vector<int32_t>& ids, int offset) {
        const int count = int(ids.size());
        for (const int32_t id : ids)
            if (id < 0 || id >= vocab_ + 8)
                throw std::invalid_argument("Mllama token id is outside the embedding table");
        const size_t width = size_t(head_dim_);
        std::vector<float> cosine(size_t(count) * width), sine(cosine.size());
        for (int i = 0; i < count; ++i) {
            const auto position = float(offset + i);
            for (size_t j = 0; j < width / 2; ++j) {
                // The reference multiplies the float32 frequency and position.
                const float phase = position * inverse_frequency_[j];
                for (size_t half = 0; half < 2; ++half) {
                    cosine[size_t(i) * width + j + half * width / 2] = std::cos(phase);
                    sine[size_t(i) * width + j + half * width / 2] = std::sin(phase);
                }
            }
        }
        const int keys = capacity_ + count;
        std::vector<float> mask(size_t(count) * size_t(keys), std::numeric_limits<float>::lowest());
        std::vector<float> rows(static_cast<size_t>(count));
        for (int i = 0; i < count; ++i) {
            std::fill_n(mask.data() + size_t(i) * size_t(keys), offset, 0.0F);
            std::fill_n(mask.data() + size_t(i) * size_t(keys) + capacity_, i + 1, 0.0F);
            rows[size_t(i)] = offset + i >= image_row_ ? 1.0F : 0.0F;
        }
        int32_t vision_tokens = vision_tokens_;
        TensorMap input{
            {"input_ids", {const_cast<int32_t*>(ids.data()), {count}, DType::kInt32}},
            {"rope_cos", {cosine.data(), {count, head_dim_}, DType::kFloat32}},
            {"rope_sin", {sine.data(), {count, head_dim_}, DType::kFloat32}},
            {"attention_mask", {mask.data(), {1, count, keys}, DType::kFloat32}},
            {"cross_attention_rows", {rows.data(), {count, 1}, DType::kFloat32}},
            {"vision_tokens", {&vision_tokens, {1}, DType::kInt32}},
        };
        decoder_->forward_async(input);
        std::vector<float> logits(static_cast<size_t>(vocab_));
        cuda_check(cudaMemcpyAsync(logits.data(), decoder_->device_ptr("logits"),
                                   logits.size() * sizeof(float), cudaMemcpyDeviceToHost,
                                   decoder_->stream()));
        const size_t row = width * dtype_size(DType::kBFloat16);
        size_t index = 0;
        for (const int32_t layer : self_layers_)
            for (const char* kind : {"k", "v"}) {
                const auto name = std::string("present_") + kind + "_" + std::to_string(layer);
                cuda_check(cudaMemcpy2DAsync(
                    static_cast<uint8_t*>(cache_[index++].data()) + size_t(offset) * row,
                    size_t(capacity_) * row, decoder_->device_ptr(name), size_t(count) * row,
                    size_t(count) * row, size_t(kv_heads_), cudaMemcpyDeviceToDevice,
                    decoder_->stream()));
            }
        decoder_->sync();
        if (!std::all_of(logits.begin(), logits.end(), [](float x) { return std::isfinite(x); }))
            throw std::runtime_error("Mllama decoder produced nonfinite logits");
        return logits;
    }
};
} // namespace
} // namespace trtmc::mllama

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    return new trtmc::mllama::Pipeline(context);
}
