/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/anyflow/runtime/pipeline.h"

#include "families/anyflow/runtime/flow_map_schedule.h"
#include "families/anyflow/runtime/json.h"
#include "families/anyflow/runtime/prompt_cleaner.h"
#include "families/anyflow/runtime/prompt_ids.h"
#include "families/anyflow/runtime/torch_random.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/video.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <numeric>
#include <sentencepiece_processor.h>

namespace trtmc::anyflow {
namespace {

using internal::ConfigField;
using internal::ConfigKind;
using Shape = std::vector<int64_t>;
using Clock = std::chrono::steady_clock;
constexpr int kTokens = static_cast<int>(kPromptTokens);
constexpr int kTextWidth = 4096;
constexpr int kLatentChannels = 16;
constexpr int kFreqDim = 256;
constexpr int kDecoderCaches = 32;
constexpr std::array<ConfigField, 3> kFields{
    ConfigField{"seed", ConfigKind::I64, int64_t{0}, "Generation seed."},
    ConfigField{"num_steps", ConfigKind::I64, int64_t{4}, "Flow-map sampling steps."},
    ConfigField{"fps", ConfigKind::F64, 16.0, "Output frame rate."},
};

struct Profile {
    int height, width, frames, prefix_frames;
    std::array<float, kLatentChannels> mean, stdev;

    Shape latent_shape() const { return {frames / 4 + 1, kLatentChannels, height / 8, width / 8}; }
};

std::vector<char> section(const BundleReader& bundle, const char* name) {
    const auto* entry = bundle.find_section(name);
    if (entry == nullptr || entry->length == 0)
        throw std::runtime_error(std::string("Missing AnyFlow bundle section: ") + name);
    return bundle.read_section(name);
}

Profile parse_profile(const std::vector<char>& data, bool edit) {
    if (std::find(data.begin(), data.end(), '\0') != data.end())
        throw std::runtime_error("AnyFlow runtime metadata contains a NUL");
    const auto json = parse_unique_json(std::string_view(data.data(), data.size()));
    auto dimension = [&](const char* name, unsigned maximum) -> int {
        const auto& value = json.at(name);
        if (!value.is_number_unsigned() || value.get<uint64_t>() > maximum)
            throw std::runtime_error(std::string("Invalid AnyFlow profile field: ") + name);
        return value.get<int>();
    };
    Profile result{dimension("height", 480),
                   dimension("width", 832),
                   dimension("frames", 81),
                   dimension("prefix_frames", 17),
                   {},
                   {}};
    if (result.height == 0 || result.width == 0 || result.height % 16 || result.width % 16 ||
        result.frames % 4 != 1 ||
        (edit && (result.prefix_frames % 4 != 1 || result.prefix_frames >= result.frames)) ||
        (!edit && result.prefix_frames != 0))
        throw std::runtime_error("Invalid AnyFlow video geometry");
    auto coefficients = [&](const char* name, auto& destination, bool positive) {
        const auto& values = json.at(name);
        if (!values.is_array() || values.size() != destination.size())
            throw std::runtime_error("AnyFlow VAE requires one coefficient per channel");
        for (std::size_t i = 0; i < destination.size(); ++i) {
            if (!values[i].is_number())
                throw std::runtime_error("AnyFlow VAE coefficient must be numeric");
            const double value = values[i].get<double>();
            if (!std::isfinite(value) || value < (positive ? 1e-6 : -100.0) || value > 100.0)
                throw std::runtime_error("AnyFlow VAE coefficient outside its supported range");
            destination[i] = static_cast<float>(value);
        }
    };
    coefficients("mean", result.mean, false);
    coefficients("std", result.stdev, true);
    return result;
}

std::size_t elements(const Shape& shape) {
    return std::accumulate(shape.begin(), shape.end(), std::size_t{1}, std::multiplies<>{});
}

template <class T>
Tensor input(std::vector<T>& values, Shape shape) {
    if (values.size() != elements(shape))
        throw std::logic_error("AnyFlow engine input size mismatch");
    const auto dtype = std::is_same_v<T, int32_t> ? DType::kInt32 : DType::kFloat32;
    return {values.data(), std::move(shape), dtype};
}

std::span<const float> output_view(const TensorMap& result, const char* name, const Shape& shape) {
    const auto& tensor = result.at(name);
    if (tensor.dtype != DType::kFloat32 || tensor.shape != shape || !tensor.data)
        throw std::runtime_error(std::string("Invalid AnyFlow engine output: ") + name);
    return {static_cast<const float*>(tensor.data), elements(shape)};
}

std::vector<float> forward(ITrtModule& module, TensorMap inputs, const char* name,
                           const Shape& shape) {
    const auto result = module.forward(inputs);
    const auto data = output_view(result, name, shape);
    return {data.begin(), data.end()};
}

void check_binding(ITrtModule& module, const char* name, const Shape& shape, DType dtype,
                   bool is_input) {
    const bool exists = is_input ? module.has_input(name) : module.has_output(name);
    if (!exists || module.tensor_dtype(name) != dtype || module.tensor_shape(name) != shape ||
        (is_input && module.input_is_dynamic(name)))
        throw std::runtime_error(std::string("Invalid AnyFlow engine binding: ") + name);
}

float round_bf16(float value) {
    auto bits = std::bit_cast<uint32_t>(value);
    bits += 0x7fffU + ((bits >> 16U) & 1U);
    return std::bit_cast<float>(bits & 0xffff0000U);
}

void narrow_latents(std::vector<float>& values) {
    for (float& value : values) {
        if (!std::isfinite(value))
            throw std::runtime_error("AnyFlow denoising produced a non-finite latent");
        value = round_bf16(value);
        if (!std::isfinite(value))
            throw std::runtime_error("AnyFlow latent exceeds the BF16 range");
    }
}

void time_features(double timestep, float* output) {
    for (int i = 0; i < kFreqDim / 2; ++i) {
        const float frequency =
            std::exp(-std::log(10000.0F) * static_cast<float>(i) / (kFreqDim / 2));
        const float angle = static_cast<float>(timestep) * frequency;
        output[i] = std::cos(angle);
        output[i + kFreqDim / 2] = std::sin(angle);
    }
}

std::unique_ptr<ITrtModule> load(const FamilyContext& context, const char* name) {
    auto bytes = section(context.reader, name);
    auto module = context.backend.create_module(bytes.data(), bytes.size(), {});
    if (!module || !module->ok())
        throw std::runtime_error(std::string("Unable to load AnyFlow engine: ") + name);
    module->set_timing_label(name);
    return module;
}

class Pipeline final : public internal::IModel,
                       public internal::ITextToVideo,
                       public internal::IVideoTextToVideoEdit {
  public:
    Pipeline(const FamilyContext& context, bool edit)
        : edit_(edit), profile_(parse_profile(section(context.reader, "runtime.json"), edit)) {
        const auto tokenizer = section(context.reader, "tokenizer.model");
        const auto status =
            tokenizer_.LoadFromSerializedProto({tokenizer.data(), tokenizer.size()});
        if (!status.ok() || tokenizer_.eos_id() != 1 || tokenizer_.pad_id() != 0 ||
            tokenizer_.GetPieceSize() != 256000 || tokenizer_.bos_id() != 2 ||
            tokenizer_.unk_id() != 3)
            throw std::runtime_error("Invalid AnyFlow UMT5 SentencePiece model");
        const auto normalization = section(context.reader, "prompt_tables.json");
        cleaner_ = std::make_unique<PromptCleaner>(
            std::string_view(normalization.data(), normalization.size()));
        text_ = load(context, "text_encoder.plan");
        denoiser_ = load(context, "denoiser.plan");
        decoder_first_ = load(context, "vae_decoder.first.plan");
        if (profile_.frames > 1)
            decoder_step_ = load(context, "vae_decoder.step.plan");
        if (edit_)
            encoder_ = load(context, "vae_encoder.plan");
        check_binding(*text_, "input_ids", {1, kTokens}, DType::kInt32, true);
        check_binding(*text_, "attention_mask", {1, kTokens}, DType::kInt32, true);
        check_binding(*text_, "text_embeddings", {1, kTokens, kTextWidth}, DType::kFloat32, false);
        const auto shape = profile_.latent_shape();
        check_binding(*denoiser_, "latents", shape, DType::kFloat32, true);
        check_binding(*denoiser_, "context", {kTokens, kTextWidth}, DType::kFloat32, true);
        check_binding(*denoiser_, "source_time_features", {shape[0], kFreqDim}, DType::kFloat32,
                      true);
        check_binding(*denoiser_, "target_time_features", {1, kFreqDim}, DType::kFloat32, true);
        check_binding(*denoiser_, "velocity", shape, DType::kFloat32, false);
        const Shape decoder_input{1, kLatentChannels, shape[2], shape[3]};
        check_binding(*decoder_first_, "latents", decoder_input, DType::kFloat32, true);
        check_binding(*decoder_first_, "decoded_video", {1, 3, profile_.height, profile_.width},
                      DType::kFloat32, false);
        if (decoder_step_) {
            check_binding(*decoder_step_, "latents", decoder_input, DType::kFloat32, true);
            check_binding(*decoder_step_, "decoded_video", {4, 3, profile_.height, profile_.width},
                          DType::kFloat32, false);
            for (int i = 0; i < kDecoderCaches; ++i) {
                const auto input_name = "cache_" + std::to_string(i);
                const auto output_name = "next_" + input_name;
                if (!decoder_step_->has_input(input_name))
                    throw std::runtime_error("AnyFlow VAE is missing a cache input");
                const auto cache_shape = decoder_step_->tensor_shape(input_name);
                if (cache_shape.size() != 5 || cache_shape[0] != 1 || cache_shape[1] < 1 ||
                    cache_shape[1] > 384 || cache_shape[2] != 2 || cache_shape[3] < 1 ||
                    cache_shape[3] > profile_.height || cache_shape[4] < 1 ||
                    cache_shape[4] > profile_.width)
                    throw std::runtime_error("Invalid AnyFlow VAE cache geometry");
                check_binding(*decoder_step_, input_name.c_str(), cache_shape, DType::kFloat32,
                              true);
                check_binding(*decoder_step_, output_name.c_str(), cache_shape, DType::kFloat32,
                              false);
                check_binding(*decoder_first_, output_name.c_str(), cache_shape, DType::kFloat32,
                              false);
                decoder_caches_.push_back(cache_shape);
            }
        }
        if (encoder_) {
            check_binding(*encoder_, "source_video",
                          {1, 3, profile_.prefix_frames, profile_.height, profile_.width},
                          DType::kFloat32, true);
            check_binding(*encoder_, "encoder_mean",
                          {1, profile_.prefix_frames / 4 + 1, kLatentChannels, shape[2], shape[3]},
                          DType::kFloat32, false);
        }
    }

    const char* task() const noexcept override {
        return edit_ ? internal::IVideoTextToVideoEdit::kTask.data()
                     : internal::ITextToVideo::kTask.data();
    }

    std::vector<internal::TaskInstance> task_bindings() override {
        const Span<const ConfigField> fields{kFields.data(), kFields.size()};
        if (edit_)
            return {internal::bind<internal::IVideoTextToVideoEdit>(*this, fields)};
        return {internal::bind<internal::ITextToVideo>(*this, fields)};
    }

    internal::VideoResult run(const internal::TextToVideoRequest& request,
                              internal::ConfigView config) override {
        return generate(request.prompt, nullptr, config, request.initial_latents);
    }

    internal::VideoResult run(const internal::VideoTextToVideoEditRequest& request,
                              internal::ConfigView config) override {
        return generate(request.prompt, &request.source, config);
    }

  private:
    std::vector<float> encode_prompt(std::string_view prompt) {
        const auto cleaned = cleaner_->clean(prompt);
        auto ids = prompt_ids(cleaned, [this](std::string_view segment) {
            std::vector<int> pieces;
            const auto status = tokenizer_.Encode(segment, &pieces);
            if (!status.ok())
                throw std::invalid_argument("Could not tokenize the AnyFlow prompt");
            return pieces;
        });
        const auto valid = ids.size();
        ids.resize(kTokens, 0);
        std::vector<int32_t> mask(kTokens, 0);
        std::fill_n(mask.begin(), valid, 1);
        auto context = forward(*text_,
                               {{"input_ids", input(ids, {1, kTokens})},
                                {"attention_mask", input(mask, {1, kTokens})}},
                               "text_embeddings", {1, kTokens, kTextWidth});
        std::fill(context.begin() + valid * kTextWidth, context.end(), 0.0F);
        return context;
    }

    std::vector<float> encode_prefix(const internal::VideoView& source) {
        const auto count = source.frames.size();
        if (count == 0 || count > static_cast<std::size_t>(profile_.prefix_frames) ||
            count % 4 != 1)
            throw std::invalid_argument(
                "AnyFlow source length must equal 4n+1 within the bundle prefix profile");
        if (!source.timestamps_seconds.empty() && source.timestamps_seconds.size() != count)
            throw std::invalid_argument("AnyFlow needs one timestamp per source frame");
        const auto pixels = static_cast<std::size_t>(profile_.height) * profile_.width;
        const auto area = pixels * profile_.prefix_frames;
        std::vector<float> data(3 * area, 0.0F);
        double previous = -std::numeric_limits<double>::infinity();
        for (std::size_t i = 0; i < count; ++i) {
            if (!source.timestamps_seconds.empty()) {
                const auto time = source.timestamps_seconds[i];
                if (!std::isfinite(time) || time < previous)
                    throw std::invalid_argument(
                        "AnyFlow source timestamps must be finite and ordered");
                previous = time;
            }
            const auto& frame = source.frames[i];
            const bool bytes = frame.format == internal::ImageFormat::UInt8;
            if (!frame.data || frame.height != static_cast<unsigned>(profile_.height) ||
                frame.width != static_cast<unsigned>(profile_.width) || frame.channels != 3 ||
                (!bytes && frame.format != internal::ImageFormat::Float32) ||
                frame.byte_size != pixels * 3 * (bytes ? 1 : sizeof(float)))
                throw std::invalid_argument(
                    "AnyFlow needs tightly packed RGB source frames at the bundle resolution");
            for (std::size_t p = 0; p < pixels; ++p) {
                for (std::size_t c = 0; c < 3; ++c) {
                    float value = 0.0F;
                    const auto offset = p * 3 + c;
                    const auto* raw = static_cast<const unsigned char*>(frame.data);
                    if (bytes)
                        value = static_cast<float>(raw[offset]) / 255.0F;
                    else
                        std::memcpy(&value, raw + offset * sizeof(float), sizeof(float));
                    if (!std::isfinite(value) || value < 0.0F || value > 1.0F)
                        throw std::invalid_argument("AnyFlow source samples must lie in [0, 1]");
                    data[c * area + i * pixels + p] = (2.0F * value) - 1.0F;
                }
            }
        }
        const auto shape = profile_.latent_shape();
        auto mean = forward(
            *encoder_,
            {{"source_video",
              input(data, {1, 3, profile_.prefix_frames, profile_.height, profile_.width})}},
            "encoder_mean",
            {1, profile_.prefix_frames / 4 + 1, kLatentChannels, shape[2], shape[3]});
        const auto plane = static_cast<std::size_t>(shape[2] * shape[3]);
        mean.resize((count / 4 + 1) * kLatentChannels * plane);
        for (std::size_t i = 0; i < mean.size(); ++i) {
            const auto channel = i / plane % kLatentChannels;
            mean[i] = (mean[i] - profile_.mean[channel]) * (1.0F / profile_.stdev[channel]);
        }
        narrow_latents(mean);
        return mean;
    }

    std::vector<float> decode_frames(const std::vector<float>& latents) {
        const auto shape = profile_.latent_shape();
        const Shape input_shape{1, kLatentChannels, shape[2], shape[3]};
        const std::size_t values_per_latent = elements(input_shape);
        const auto num_latents = static_cast<std::size_t>(shape[0]);
        const std::size_t values_per_frame =
            3 * static_cast<std::size_t>(profile_.height) * profile_.width;
        std::vector<float> decoded;
        decoded.reserve(values_per_frame * profile_.frames);
        std::array<std::vector<float>, kDecoderCaches> caches;

        for (std::size_t f = 0; f < num_latents; ++f) {
            const auto begin = latents.begin() + f * values_per_latent;
            std::vector<float> latent(begin, begin + values_per_latent);
            TensorMap inputs{{"latents", input(latent, input_shape)}};
            if (f != 0) {
                for (std::size_t i = 0; i < decoder_caches_.size(); ++i) {
                    inputs.emplace("cache_" + std::to_string(i),
                                   input(caches[i], decoder_caches_[i]));
                }
            }
            auto& module = f == 0 ? *decoder_first_ : *decoder_step_;
            const auto result = module.forward(inputs);
            const auto frames = output_view(result, "decoded_video",
                                            {f == 0 ? 1 : 4, 3, profile_.height, profile_.width});
            decoded.insert(decoded.end(), frames.begin(), frames.end());
            if (f + 1 == num_latents)
                continue;
            for (std::size_t i = 0; i < decoder_caches_.size(); ++i) {
                const auto name = "next_cache_" + std::to_string(i);
                const auto data = output_view(result, name.c_str(), decoder_caches_[i]);
                caches[i].assign(data.begin(), data.end());
            }
        }
        return decoded;
    }

    internal::VideoResult generate(std::string_view prompt, const internal::VideoView* source,
                                   internal::ConfigView config,
                                   Span<const float> initial_latents = {}) {
        const auto start = Clock::now();
        std::lock_guard lock(mutex_);
        const Span<const ConfigField> fields{kFields.data(), kFields.size()};
        internal::validate_config(fields, config);
        const auto seed = *internal::config_get<int64_t>(config, fields, "seed");
        const auto steps = *internal::config_get<int64_t>(config, fields, "num_steps");
        const auto fps = *internal::config_get<double>(config, fields, "fps");
        if (seed < 0 || seed > std::numeric_limits<uint32_t>::max() || steps < 1 || steps > 1000 ||
            !std::isfinite(fps) || fps < 1.0 || fps > 240.0)
            throw internal::ConfigError("AnyFlow seed, step count or frame rate is out of range");
        if (edit_ != (source != nullptr))
            throw std::invalid_argument("AnyFlow request does not match its bundle task");

        const auto shape = profile_.latent_shape();
        if (!initial_latents.empty()) {
            if (initial_latents.size() != elements(shape))
                throw std::invalid_argument(
                    "AnyFlow initial latent count does not match the bundle");
            constexpr float max_bf16 = 0x1.fep127F;
            if (std::any_of(initial_latents.begin(), initial_latents.end(), [](float value) {
                    return !std::isfinite(value) || std::abs(value) > max_bf16;
                }))
                throw std::invalid_argument(
                    "AnyFlow initial latents must be finite and within BF16 range");
        }
        auto context = encode_prompt(prompt);
        auto prefix = source ? encode_prefix(*source) : std::vector<float>{};
        const auto plane = static_cast<std::size_t>(shape[2] * shape[3]);
        const auto frames = static_cast<std::size_t>(shape[0]);
        const auto frame_values = kLatentChannels * plane;
        const auto prefix_latents = prefix.size() / frame_values;
        std::vector<float> latents(elements(shape));
        if (!initial_latents.empty()) {
            std::copy(initial_latents.begin(), initial_latents.end(), latents.begin());
        } else {
            std::vector<float> channel_first(latents.size());
            TorchCpuGenerator(static_cast<uint32_t>(seed))
                .normal(channel_first.data(), channel_first.size());
            for (std::size_t c = 0; c < kLatentChannels; ++c)
                for (std::size_t f = 0; f < frames; ++f)
                    std::copy_n(channel_first.begin() + (c * frames + f) * plane, plane,
                                latents.begin() + (f * kLatentChannels + c) * plane);
        }
        narrow_latents(latents);
        const auto setup = Clock::now();

        FlowMapSchedule schedule(static_cast<int>(steps), 1000, 5.0);
        std::vector<float> source_time(frames * kFreqDim);
        std::vector<float> target_time(kFreqDim);
        for (std::size_t i = 0; i < static_cast<std::size_t>(steps); ++i) {
            const auto step = schedule.step(i);
            std::copy(prefix.begin(), prefix.end(), latents.begin());
            for (std::size_t f = 0; f < frames; ++f) {
                time_features(f < prefix_latents ? 0.0 : step.source_timestep,
                              source_time.data() + f * kFreqDim);
            }
            time_features(step.target_timestep, target_time.data());
            const auto velocity =
                forward(*denoiser_,
                        {{"latents", input(latents, shape)},
                         {"context", input(context, {kTokens, kTextWidth})},
                         {"source_time_features", input(source_time, {shape[0], kFreqDim})},
                         {"target_time_features", input(target_time, {1, kFreqDim})}},
                        "velocity", shape);
            step.advance(latents, velocity);
            narrow_latents(latents);
        }
        std::copy(prefix.begin(), prefix.end(), latents.begin());
        for (std::size_t i = 0; i < latents.size(); ++i) {
            const auto channel = i / plane % kLatentChannels;
            latents[i] = latents[i] / (1.0F / profile_.stdev[channel]) + profile_.mean[channel];
        }
        const auto decoded = decode_frames(latents);
        ImageResult images{std::vector<float>(decoded.size()), profile_.height, profile_.width, 3,
                           profile_.frames};
        const auto pixels = static_cast<std::size_t>(profile_.height) * profile_.width;
        std::vector<double> timestamps(profile_.frames);
        for (int f = 0; f < profile_.frames; ++f) {
            timestamps[f] = static_cast<double>(f) / fps;
            for (std::size_t p = 0; p < pixels; ++p) {
                for (std::size_t c = 0; c < 3; ++c) {
                    const float sample = decoded[(f * 3 + c) * pixels + p];
                    if (!std::isfinite(sample))
                        throw std::runtime_error("AnyFlow decoder produced a non-finite sample");
                    images.pixels[(f * pixels + p) * 3 + c] =
                        std::clamp((sample + 1.0F) / 2.0F, 0.0F, 1.0F);
                }
            }
        }
        return {std::move(images), std::move(timestamps), source ? source->frames.size() : 0,
                std::chrono::duration<double, std::milli>(setup - start).count(),
                std::chrono::duration<double, std::milli>(Clock::now() - setup).count()};
    }

    bool edit_;
    Profile profile_;
    sentencepiece::SentencePieceProcessor tokenizer_;
    std::unique_ptr<PromptCleaner> cleaner_;
    std::unique_ptr<ITrtModule> text_, denoiser_, decoder_first_, decoder_step_, encoder_;
    std::vector<Shape> decoder_caches_;
    std::mutex mutex_;
};

} // namespace

ITask* make_pipeline(const FamilyContext& context, bool edit) {
    return new Pipeline(context, edit);
}

} // namespace trtmc::anyflow
