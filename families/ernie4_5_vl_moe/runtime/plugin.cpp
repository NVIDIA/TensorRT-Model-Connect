/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/ernie4_5_vl_moe/runtime/media.h"
#include "families/ernie4_5_vl_moe/runtime/positions.h"
#include "families/ernie4_5_vl_moe/runtime/tokenizer.h"
#include "trtmc/internal/language.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace trtmc::ernie4_5_vl_moe {
namespace {

using namespace internal;
using Clock = std::chrono::steady_clock;
using Json = nlohmann::json;

constexpr int kHidden = 2560;
constexpr int kLayers = 28;
constexpr int kVocab = 103424;
constexpr int kKinds = 2;
constexpr int kPatch = 14;
constexpr int kMergedWidth = 5120;
constexpr std::array<const char*, kKinds> kCache{"cache_k", "cache_v"};
constexpr std::array<const char*, kKinds> kPresent{"present_k", "present_v"};
constexpr std::string_view kSystem = "You are a multimodal AI assistant called ERNIE developed by "
                                     "Baidu based on the PaddlePaddle framework.";

double elapsed(Clock::time_point from) {
    return std::chrono::duration<double, std::milli>(Clock::now() - from).count();
}

void cuda_check(cudaError_t code) {
    if (code != cudaSuccess)
        throw std::runtime_error(std::string("ERNIE VL CUDA error: ") + cudaGetErrorString(code));
}

class Stream {
  public:
    Stream() { cuda_check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking)); }
    ~Stream() {
        if (stream_)
            cudaStreamDestroy(stream_);
    }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
    cudaStream_t get() const { return stream_; }

  private:
    cudaStream_t stream_{};
};

std::string read_string(const BundleReader& reader, std::string_view name) {
    const auto data = reader.read_section(name);
    return {data.begin(), data.end()};
}

int bounded(const Json& data, const char* key, int lo, int hi) {
    const auto& value = data.at(key);
    if (!value.is_number_unsigned() || value.get<uint64_t>() < static_cast<uint64_t>(lo) ||
        value.get<uint64_t>() > static_cast<uint64_t>(hi))
        throw std::invalid_argument(std::string("Invalid ERNIE VL runtime field ") + key);
    return value.get<int>();
}

std::unique_ptr<ITrtModule> load(const FamilyContext& context, const std::string& name,
                                 cudaStream_t stream) {
    const auto plan = context.reader.read_section(name);
    ModuleCreateOptions options;
    options.stream = stream;
    auto module = context.backend.create_module(plan.data(), plan.size(), options);
    if (!module || !module->ok())
        throw std::runtime_error("Could not load ERNIE VL plan " + name);
    module->set_timing_label(name);
    return module;
}

void require_io(const ITrtModule& module, const char* name, DType dtype,
                const std::vector<int64_t>& shape, bool input) {
    if (!(input ? module.has_input(name) : module.has_output(name)) ||
        module.tensor_dtype(name) != dtype || module.tensor_shape(name) != shape)
        throw std::invalid_argument(std::string("Invalid ERNIE VL engine tensor ") + name);
}

void bind(ITrtModule& module, const char* name, DeviceTensor& storage, bool input) {
    require_io(module, name, storage.dtype(), storage.shape(), input);
    module.bind_external(name, storage.data());
}

void require_matrix(const ITrtModule& module, const char* name, DType dtype, int64_t width,
                    bool input) {
    const auto shape = module.tensor_shape(name);
    if (!(input ? module.has_input(name) : module.has_output(name)) ||
        module.tensor_dtype(name) != dtype || shape.size() != 2 || shape[1] != width)
        throw std::invalid_argument(std::string("Invalid ERNIE VL engine matrix ") + name);
}

Span<const ConfigField> config_fields() {
    static const std::array<ConfigField, 2> fields{{
        {"max_new_tokens", ConfigKind::I64, int64_t{128}, "Maximum number of generated tokens."},
        {"thinking_mode", ConfigKind::Bool, true, "Start the assistant response in thinking mode."},
    }};
    return {fields.data(), fields.size()};
}

struct Token {
    int32_t id;
    int32_t modality;
    Position position;
    std::size_t embedding_row;
};

struct Prompt {
    std::vector<Token> tokens;
    std::vector<uint16_t> embeddings;
    int32_t next_position{};
};

class Pipeline final : public IModel, public IImagesTextToText, public IVideoTextToText {
  public:
    explicit Pipeline(const FamilyContext& context)
        : task_(context.reader.info().task),
          tokenizer_(read_string(context.reader, "tokenizer.json")),
          table_(context.reader.read_section("embeddings.bf16")),
          hidden_{DeviceTensor({1, kHidden}, DType::kBFloat16, stream_.get()),
                  DeviceTensor({1, kHidden}, DType::kBFloat16, stream_.get())},
          slot_({1}, DType::kInt32, stream_.get()), phases_({64}, DType::kFloat32, stream_.get()),
          modality_({1, 1}, DType::kInt32, stream_.get()) {
        if (context.kv_cache_size_bytes)
            throw std::invalid_argument("ernie4_5_vl_moe does not support --kv-cache-size");
        if (task_ != IImagesTextToText::kTask && task_ != IVideoTextToText::kTask)
            throw std::invalid_argument("Invalid ERNIE VL bundle task");
        if (table_.size() != std::size_t{kVocab} * kHidden * sizeof(uint16_t))
            throw std::invalid_argument("Invalid ERNIE VL embedding table");
        const auto config = Json::parse(read_string(context.reader, "runtime.json"));
        (void)bounded(config, "format", 1, 1);
        capacity_ = bounded(config, "capacity", 2, kPositionLimit);
        max_patches_ = bounded(config, "max_patches", 4096, 4096);
        max_frames_ = bounded(config, "max_video_frames", 2, 32);
        if (!hidden_[0].ok() || !hidden_[1].ok() || !slot_.ok() || !phases_.ok() || !modality_.ok())
            throw std::runtime_error("Could not allocate ERNIE VL decoding buffers");

        vision_ = load(context, "vision.plan", stream_.get());
        resampler_ = load(context, "resampler.plan", stream_.get());
        require_matrix(*vision_, "patches", DType::kBFloat16, 588, true);
        require_matrix(*vision_, "phases", DType::kFloat32, 80, true);
        require_matrix(*vision_, "spatial", DType::kBFloat16, kMergedWidth, false);
        require_matrix(*resampler_, "first", DType::kBFloat16, kMergedWidth, true);
        require_matrix(*resampler_, "second", DType::kBFloat16, kMergedWidth, true);
        require_matrix(*resampler_, "embeddings", DType::kBFloat16, kHidden, false);
        if (tokenizer_.vocabulary_size() == 0 || tokenizer_.vocabulary_size() > kVocab)
            throw std::invalid_argument("ERNIE VL tokenizer vocabulary does not fit the engine");
        for (int layer = 0; layer < kLayers; ++layer) {
            auto module = load(context, "layer_" + std::to_string(layer) + ".plan", stream_.get());
            bind(*module, "hidden", hidden_[layer % 2], true);
            bind(*module, "next_hidden", hidden_[(layer + 1) % 2], false);
            bind(*module, "slot", slot_, true);
            bind(*module, "phases", phases_, true);
            if (layer != 0)
                bind(*module, "modality", modality_, true);
            for (int kind = 0; kind < kKinds; ++kind) {
                auto& cache = caches_.emplace_back(std::vector<int64_t>{1, 4, capacity_, 128},
                                                   DType::kBFloat16, stream_.get());
                if (!cache.ok())
                    throw std::runtime_error("Could not allocate ERNIE VL KV storage");
                bind(*module, kCache[kind], cache, true);
                require_io(*module, kPresent[kind], cache.dtype(), cache.shape(), false);
                if (module->device_ptr(kPresent[kind]) != cache.data())
                    throw std::runtime_error("ERNIE VL KV output did not alias its input");
            }
            decoder_.push_back(std::move(module));
        }
        head_ = load(context, "lm_head.plan", stream_.get());
        bind(*head_, "hidden", hidden_[0], true);
        require_io(*head_, "logits", DType::kFloat32, {1, kVocab}, false);
    }

    const char* task() const noexcept override { return task_.c_str(); }

    std::vector<TaskInstance> task_bindings() override {
        return {internal::bind<IImagesTextToText>(*this, config_fields()),
                internal::bind<IVideoTextToText>(*this, config_fields())};
    }

    TextResult run(const ImagesTextToTextRequest& request, ConfigView supplied) override {
        return generate<ImageView>(request, supplied);
    }

    TextResult run(const VideoTextToTextRequest& request, ConfigView supplied) override {
        return generate<VideoView>(request, supplied);
    }

  private:
    const std::string task_;
    const Tokenizer tokenizer_;
    const std::vector<char> table_;
    Stream stream_;
    std::array<DeviceTensor, 2> hidden_;
    DeviceTensor slot_, phases_, modality_;
    std::vector<DeviceTensor> caches_;
    std::vector<std::unique_ptr<ITrtModule>> decoder_;
    std::unique_ptr<ITrtModule> vision_, resampler_, head_;
    int capacity_{}, max_patches_{}, max_frames_{};
    std::mutex mutex_;
    std::vector<float> logits_ = std::vector<float>(kVocab);

    void append_text(Prompt& prompt, std::string_view text) const {
        const auto ids = tokenizer_.encode(text);
        if (ids.size() > std::size_t(capacity_) - prompt.tokens.size() ||
            ids.size() > std::size_t(kPositionLimit - prompt.next_position))
            throw ConfigError("ERNIE VL prompt exceeds the built context");
        for (const auto id : ids)
            append_scalar(prompt, id, 0);
    }

    void append_scalar(Prompt& prompt, int32_t id, int32_t modality) const {
        if (prompt.tokens.size() >= std::size_t(capacity_) ||
            prompt.next_position >= kPositionLimit)
            throw ConfigError("ERNIE VL prompt exceeds the built context");
        const auto pos = prompt.next_position++;
        prompt.tokens.push_back({id, modality, {pos, pos, pos}, 0});
    }

    std::vector<uint16_t> frame(const ImageView& view, ImageSize size) {
        auto patches = frame_patches(view, size);
        const auto rows = patches.rows * patches.columns;
        const TensorMap input{
            {"patches", {patches.values.data(), {rows, 588}, DType::kBFloat16}},
            {"phases", {patches.phases.data(), {rows, 80}, DType::kFloat32}},
        };
        const auto result = vision_->forward(input);
        const auto& spatial = result.at("spatial");
        const std::size_t expected = std::size_t(rows / 4) * kMergedWidth;
        if (!spatial.data || spatial.dtype != DType::kBFloat16 || spatial.numel() != expected)
            throw std::runtime_error("Invalid ERNIE VL vision output");
        std::vector<uint16_t> buffer(expected);
        std::memcpy(buffer.data(), spatial.data, expected * sizeof(uint16_t));
        return buffer;
    }

    void merge(Prompt& prompt, std::vector<uint16_t>& first, std::vector<uint16_t>& second) {
        const auto rows = static_cast<int64_t>(first.size() / kMergedWidth);
        const TensorMap input{
            {"first", {first.data(), {rows, kMergedWidth}, DType::kBFloat16}},
            {"second", {second.data(), {rows, kMergedWidth}, DType::kBFloat16}},
        };
        const auto result = resampler_->forward(input);
        const auto& embeddings = result.at("embeddings");
        if (!embeddings.data || embeddings.dtype != DType::kBFloat16 ||
            embeddings.numel() != std::size_t(rows) * kHidden)
            throw std::runtime_error("Invalid ERNIE VL resampler output");
        const auto first_value = prompt.embeddings.size();
        prompt.embeddings.resize(first_value + embeddings.numel());
        std::memcpy(prompt.embeddings.data() + first_value, embeddings.data, embeddings.nbytes());
    }

    void append_visual(Prompt& prompt, Span<const ImageView> frames, bool video) {
        if (frames.empty() || frames.size() > std::size_t(max_frames_))
            throw ConfigError("Invalid ERNIE VL frame count");
        if (frames[0].height > 8192 || frames[0].width > 8192)
            throw ConfigError("ERNIE VL frame is too large");
        const auto size =
            resize_shape({int(frames[0].height), int(frames[0].width)}, video, max_patches_);
        const auto count = static_cast<int32_t>(frames.size());
        const auto padded = video ? count + count % 2 : 1;
        const auto positions = media_positions(padded, size.height / kPatch, size.width / kPatch,
                                               prompt.next_position + 1);
        if (positions.tokens.size() + 2 > std::size_t(capacity_) - prompt.tokens.size())
            throw ConfigError("ERNIE VL media exceeds the remaining context");
        // The reference routes both boundary markers to the media bank.
        append_scalar(prompt, video ? 101306 : 101304, 1);
        const auto start = prompt.embeddings.size() / kHidden;
        for (std::size_t i = 0; i < frames.size(); i += video ? 2 : 1) {
            auto first = frame(frames[i], size);
            if (i + 1 < frames.size()) {
                auto second = frame(frames[i + 1], size);
                merge(prompt, first, second);
            } else {
                merge(prompt, first, first);
            }
        }
        if (prompt.embeddings.size() / kHidden - start != positions.tokens.size())
            throw std::runtime_error(
                "ERNIE VL visual embeddings and positions have different lengths");
        for (std::size_t i = 0; i < positions.tokens.size(); ++i)
            prompt.tokens.push_back({100295, video ? 2 : 1, positions.tokens[i], start + i});
        prompt.next_position = positions.next;
        append_scalar(prompt, video ? 101307 : 101305, 1);
    }

    template <class Media, class Request>
    Prompt prepare_prompt(const Request& request, bool thinking) {
        Prompt prompt;
        if (!request.tools.empty() || request.messages.empty() || request.messages.size() > 2)
            throw ConfigError("ERNIE VL requires one user turn and an optional system message");
        std::string segment;
        append_scalar(prompt, 100273, 0);
        if (request.messages.size() == 2) {
            const auto& message = request.messages[0];
            if (message.role != MessageRole::System)
                throw ConfigError("The first ERNIE VL message must be a system message");
            for (const auto& part : message.parts) {
                const auto* text = std::get_if<TextPartView>(&part);
                if (!text || text->text.size() > (1U << 20) - segment.size())
                    throw ConfigError("Invalid ERNIE VL system message");
                segment += text->text;
            }
        } else {
            segment = kSystem;
        }
        segment += "\nUser: ";
        const auto& user = request.messages[request.messages.size() - 1];
        if (user.role != MessageRole::User)
            throw ConfigError("ERNIE VL expects the last message from the user");
        int media_count = 0;
        for (const auto& part : user.parts) {
            if (const auto* text = std::get_if<TextPartView>(&part)) {
                if (segment.size() > (1U << 20) || text->text.size() > (1U << 20) - segment.size())
                    throw ConfigError("ERNIE VL prompt exceeds the byte limit");
                segment += text->text;
            } else if (const auto* media = std::get_if<Media>(&part)) {
                if (++media_count > 8)
                    throw ConfigError("ERNIE VL accepts at most eight media parts");
                constexpr bool is_video = std::is_same_v<Media, VideoView>;
                segment += (is_video ? " Video " : " Picture ") + std::to_string(media_count) + ":";
                append_text(prompt, segment);
                segment.clear();
                if constexpr (is_video)
                    append_visual(prompt, media->frames, true);
                else
                    append_visual(prompt, {media, 1}, false);
            } else {
                throw ConfigError("Unsupported ERNIE VL message part");
            }
        }
        if (media_count == 0)
            throw ConfigError("ERNIE VL requires media input");
        segment += "\nAssistant: \n<think>\n";
        if (!thinking)
            segment += "\n</think>\n\n";
        append_text(prompt, segment);
        return prompt;
    }

    void upload(DeviceTensor& tensor, const void* data) {
        cuda_check(cudaMemcpyAsync(tensor.data(), data, tensor.nbytes(), cudaMemcpyHostToDevice,
                                   stream_.get()));
    }

    void step(Token token, int32_t slot, const Prompt& prompt, bool want_logits) {
        const void* embedding =
            table_.data() + static_cast<std::size_t>(token.id) * kHidden * sizeof(uint16_t);
        if (token.modality != 0 && token.id == 100295)
            embedding = prompt.embeddings.data() + token.embedding_row * kHidden;
        const auto phases = rotary_phases(token.position, 500000.0F);
        upload(hidden_[0], embedding);
        upload(slot_, &slot);
        upload(phases_, phases.data());
        upload(modality_, &token.modality);
        for (const auto& layer : decoder_)
            layer->forward_device_async({});
        if (want_logits) {
            head_->forward_device_async({});
            cuda_check(cudaMemcpyAsync(logits_.data(), head_->device_ptr("logits"),
                                       logits_.size() * sizeof(float), cudaMemcpyDeviceToHost,
                                       stream_.get()));
        }
        cuda_check(cudaStreamSynchronize(stream_.get()));
    }

    std::vector<int32_t> decode(Prompt& prompt, int64_t count) {
        std::vector<int32_t> ids;
        for (int64_t i = 0; i < count; ++i) {
            const auto token = greedy_token(logits_, tokenizer_.vocabulary_size());
            ids.push_back(token);
            if (token == 2 || i + 1 == count)
                break;
            const auto pos = prompt.next_position++;
            step({token, 0, {pos, pos, pos}, 0}, static_cast<int32_t>(prompt.tokens.size() + i),
                 prompt, true);
        }
        return ids;
    }

    template <class Media, class Request>
    TextResult generate(const Request& request, ConfigView supplied) {
        validate_config(config_fields(), supplied);
        const auto count = config_get<int64_t>(supplied, config_fields(), "max_new_tokens").value();
        const auto thinking = config_get<bool>(supplied, config_fields(), "thinking_mode").value();
        if (count < 1 || count > capacity_)
            throw ConfigError("Invalid ERNIE VL max_new_tokens");
        std::lock_guard lock(mutex_);
        const auto setup = Clock::now();
        try {
            auto prompt = prepare_prompt<Media>(request, thinking);
            if (!generation_fits(capacity_ - static_cast<int64_t>(prompt.tokens.size()),
                                 prompt.next_position, count))
                throw ConfigError("ERNIE VL generation exceeds the built context");
            for (auto& cache : caches_)
                cuda_check(cudaMemsetAsync(cache.data(), 0, cache.nbytes(), stream_.get()));
            const auto prefill_started = Clock::now();
            for (std::size_t i = 0; i < prompt.tokens.size(); ++i)
                step(prompt.tokens[i], static_cast<int32_t>(i), prompt,
                     i + 1 == prompt.tokens.size());
            const auto prefill = elapsed(prefill_started);
            const auto decode_started = Clock::now();
            auto ids = decode(prompt, count);
            auto text = tokenizer_.decode(ids);
            TextResult result{std::move(text), std::move(ids), prefill, elapsed(decode_started)};
            result.setup_ms =
                std::chrono::duration<double, std::milli>(prefill_started - setup).count();
            return result;
        } catch (...) {
            cudaStreamSynchronize(stream_.get());
            throw;
        }
    }
};

} // namespace
} // namespace trtmc::ernie4_5_vl_moe

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    return new trtmc::ernie4_5_vl_moe::Pipeline(context);
}
