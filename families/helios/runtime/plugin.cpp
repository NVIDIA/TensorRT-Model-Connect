/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "prompt.h"
#include "sampling.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/video.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <array>
#include <chrono>
#include <limits>
#include <mutex>
#include <nlohmann/json.hpp>
#include <sentencepiece_processor.h>
#include <set>

namespace trtmc::helios {
namespace {

constexpr auto kTask = internal::IVideoTextToFutureVideo::kTask;
using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;

std::vector<char> read_section(const BundleReader& reader, const char* name) {
    const auto* section = reader.find_section(name);
    if (!section || section->length == 0)
        throw std::runtime_error(std::string("Helios bundle lacks ") + name);
    return reader.read_section(name);
}

template <typename T>
Tensor tensor(std::vector<T>& values, std::initializer_list<int64_t> shape,
              DType dtype = DType::kFloat32) {
    Tensor result;
    result.data = values.data();
    result.shape = shape;
    result.dtype = dtype;
    if (result.numel() != values.size())
        throw std::logic_error("Helios input buffer does not match the engine geometry");
    return result;
}

std::vector<float> read_output(const TensorMap& outputs, const char* name, std::size_t count) {
    const auto it = outputs.find(name);
    if (it == outputs.end() || !it->second.data || it->second.dtype != DType::kFloat32 ||
        it->second.numel() != count)
        throw std::runtime_error(std::string("Invalid Helios TensorRT output ") + name);
    const auto* data = static_cast<const float*>(it->second.data);
    if (!std::all_of(data, data + count, [](float value) { return std::isfinite(value); }))
        throw std::runtime_error(std::string("Nonfinite Helios TensorRT output ") + name);
    return {data, data + count};
}

Json decode_config(const std::vector<char>& raw) {
    std::vector<std::set<std::string>> object_keys;
    return Json::parse(raw.begin(), raw.end(), [&](int, Json::parse_event_t event, Json& data) {
        if (event == Json::parse_event_t::object_start)
            object_keys.emplace_back();
        if (event == Json::parse_event_t::key &&
            !object_keys.back().insert(data.get<std::string>()).second)
            throw std::runtime_error("Duplicate key in Helios bundle metadata");
        if (event == Json::parse_event_t::object_end)
            object_keys.pop_back();
        return true;
    });
}

int checked_integer(const Json& config, const char* key, int minimum, int maximum) {
    const auto& value = config.at(key);
    if (!value.is_number_integer() || value < minimum || value > maximum)
        throw std::runtime_error(std::string("Invalid Helios bundle field ") + key);
    return value.get<int>();
}

void require_tensor(const ITrtModule& module, const char* name,
                    std::initializer_list<int64_t> shape, bool input = true,
                    DType dtype = DType::kFloat32) {
    if (!(input ? module.has_input(name) : module.has_output(name)) ||
        module.tensor_dtype(name) != dtype ||
        module.tensor_shape(name) != std::vector<int64_t>(shape))
        throw std::runtime_error(std::string("Invalid Helios engine binding ") + name);
}

struct Step {
    float sigma;
    float timestep;
    std::optional<std::array<float, 4>> corrector;
    std::array<float, 3> predictor;
};

class Pipeline final : public internal::IModel, public internal::IVideoTextToFutureVideo {
  public:
    Pipeline(const FamilyContext& context)
        : fields_{{{"num_steps", internal::ConfigKind::I64, internal::ConfigValue{int64_t{50}},
                    "Helios UniPC denoising steps"},
                   {"seed", internal::ConfigKind::I64, internal::ConfigValue{int64_t{0}},
                    "Seed for the family noise stream"},
                   {"guidance_scale", internal::ConfigKind::F64, internal::ConfigValue{5.0},
                    "Classifier-free guidance scale"},
                   {"negative_prompt", internal::ConfigKind::String,
                    internal::ConfigValue{std::string_view{}}, "Negative prompt"}}} {
        if (context.kv_cache_size_bytes)
            throw std::invalid_argument("helios does not support --kv-cache-size");
        if (context.reader.info().task != kTask)
            throw std::invalid_argument("Helios requires a video continuation bundle");
        const auto raw = read_section(context.reader, "runtime.json");
        const auto config = decode_config(raw);
        height_ = checked_integer(config, "height", 128, 1920);
        width_ = checked_integer(config, "width", 128, 1920);
        text_length_ = checked_integer(config, "text_length", 2, 512);
        if (height_ % 64 || width_ % 64 || static_cast<int64_t>(height_) * width_ > 384 * 640)
            throw std::runtime_error("Invalid Helios bundle dimensions");
        auto read_normalization = [&](const char* key, bool positive) {
            const auto values = config.at(key).get<std::vector<float>>();
            if (values.size() != kChannels ||
                !std::all_of(values.begin(), values.end(), [positive](float value) {
                    return std::isfinite(value) && (!positive || value > 0.0F);
                }))
                throw std::runtime_error("Invalid Helios latent normalization in bundle");
            return values;
        };
        latent_mean_ = read_normalization("latent_mean", false);
        latent_std_ = read_normalization("latent_std", true);
        for (std::size_t count = 1; count < schedules_.size(); ++count) {
            const auto& schedule = config.at("schedules").at(std::to_string(count));
            if (!schedule.is_array() || schedule.size() != count)
                throw std::runtime_error("Invalid Helios schedule length");
            float last_sigma = 1.0F;
            for (const auto& data : schedule) {
                Step step{data.at("sigma").get<float>(), data.at("timestep").get<float>(),
                          std::nullopt, read_coefficients<3>(data.at("predictor"))};
                if (!(step.sigma > 0.0F && step.sigma < last_sigma) ||
                    !std::isfinite(step.timestep) || step.timestep <= 0.0F ||
                    data.at("corrector").is_null() != schedules_[count].empty())
                    throw std::runtime_error("Invalid Helios schedule");
                if (!data.at("corrector").is_null())
                    step.corrector = read_coefficients<4>(data.at("corrector"));
                last_sigma = step.sigma;
                schedules_[count].push_back(step);
            }
        }
        const auto token_model = read_section(context.reader, "spiece.model");
        const auto vocab_size =
            checked_integer(config, "vocab_size", 1, std::numeric_limits<int>::max());
        added_tokens_ = config.at("added_tokens").get<std::vector<std::string>>();
        if (std::any_of(added_tokens_.begin(), added_tokens_.end(),
                        [](const auto& value) { return value.empty(); }))
            throw std::runtime_error("Invalid Helios added-token spellings");
        if (!tokenizer_.LoadFromSerializedProto({token_model.data(), token_model.size()}).ok() ||
            tokenizer_.pad_id() != 0 || tokenizer_.eos_id() != 1 ||
            tokenizer_.GetPieceSize() > vocab_size)
            throw std::runtime_error("Helios tokenizer is incompatible with its text encoder");
        for (const char* name :
             {"text.plan", "video_encoder.plan", "video_decoder.plan", "denoiser.plan"}) {
            const auto bytes = read_section(context.reader, name);
            auto module = context.backend.create_module(bytes.data(), bytes.size(), {});
            if (!module || !module->ok())
                throw std::runtime_error(std::string("Failed to load Helios ") + name);
            modules_.push_back(std::move(module));
        }
        validate_bindings();
    }

    const char* task() const noexcept override { return kTask.data(); }

    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<internal::IVideoTextToFutureVideo>(*this, fields())};
    }

    internal::VideoResult run(const internal::VideoTextToFutureVideoRequest& request,
                              internal::ConfigView config) override {
        std::scoped_lock lock(mutex_);
        internal::validate_config(fields(), config);
        const auto steps = *internal::config_get<int64_t>(config, fields(), "num_steps");
        const auto seed = *internal::config_get<int64_t>(config, fields(), "seed");
        const auto guidance = *internal::config_get<double>(config, fields(), "guidance_scale");
        const auto negative =
            *internal::config_get<std::string_view>(config, fields(), "negative_prompt");
        if (steps < 1 || steps >= static_cast<int64_t>(schedules_.size()) || seed < 0 ||
            seed > std::numeric_limits<uint32_t>::max() || !std::isfinite(guidance) ||
            guidance < 0 || guidance > 20)
            throw std::invalid_argument("Invalid Helios sampling parameters");

        const auto start = Clock::now();
        Random random(static_cast<uint32_t>(seed));
        auto input = pixels(request.history);
        const auto start_time = future_start(request.history);
        auto positive_context = encode(request.prompt);
        auto negative_context = guidance > 1 ? encode(negative) : std::vector<float>{};
        auto history = encode_history(input, random);
        const auto setup_done = Clock::now();
        auto latents = predict(history, positive_context, negative_context, random,
                               schedules_[steps], static_cast<float>(guidance));
        auto result = decode(latents, start_time);
        result.setup_ms = std::chrono::duration<double, std::milli>(setup_done - start).count();
        result.inference_ms =
            std::chrono::duration<double, std::milli>(Clock::now() - setup_done).count();
        return result;
    }

  private:
    void validate_bindings() const {
        const auto h = height_ / 8, w = width_ / 8;
        const auto& text = *modules_[0];
        require_tensor(text, "input_ids", {1, text_length_}, true, DType::kInt32);
        require_tensor(text, "attention_mask", {1, text_length_}, true, DType::kInt32);
        require_tensor(text, "context", {1, text_length_, 4096}, false);
        const auto& encoder = *modules_[1];
        require_tensor(encoder, "pixels", {1, 3, kFrames, height_, width_});
        require_tensor(encoder, "mean", {1, kChannels, kLatentFrames, h, w}, false);
        require_tensor(encoder, "std", {1, kChannels, kLatentFrames, h, w}, false);
        const auto& decoder = *modules_[2];
        require_tensor(decoder, "latents", {1, kChannels, kLatentFrames, h, w});
        require_tensor(decoder, "video", {1, 3, kFrames, height_, width_}, false);
        const auto& denoiser = *modules_[3];
        require_tensor(denoiser, "latents", {1, kChannels, kLatentFrames, h, w});
        require_tensor(denoiser, "timestep", {1});
        require_tensor(denoiser, "context", {1, text_length_, 4096});
        require_tensor(denoiser, "short", {1, kChannels, 2, h, w});
        require_tensor(denoiser, "mid", {1, kChannels, 2, h, w});
        require_tensor(denoiser, "long", {1, kChannels, 16, h, w});
        require_tensor(denoiser, "prediction", {1, kChannels, kLatentFrames, h, w}, false);
    }

    template <std::size_t N>
    static std::array<float, N> read_coefficients(const Json& data) {
        if (!data.is_array() || data.size() != N)
            throw std::runtime_error("Invalid Helios schedule coefficient count");
        const auto values = data.get<std::array<float, N>>();
        if (!std::all_of(values.begin(), values.end(),
                         [](float value) { return std::isfinite(value); }))
            throw std::runtime_error("Nonfinite Helios schedule coefficient");
        return values;
    }

    Span<const internal::ConfigField> fields() const { return {fields_.data(), fields_.size()}; }
    std::size_t pixel_plane() const { return static_cast<std::size_t>(height_) * width_; }
    std::size_t latent_plane() const { return pixel_plane() / 64; }

    static double future_start(const internal::VideoView& history) {
        const auto times = history.timestamps_seconds;
        if (times.empty())
            return 0.0;
        if (times.size() != kFrames)
            throw std::invalid_argument("Helios expects a timestamp for every input frame");
        double previous = -std::numeric_limits<double>::infinity();
        for (double time : times) {
            if (!std::isfinite(time) || time < previous)
                throw std::invalid_argument("Invalid Helios source timestamps");
            previous = time;
        }
        const auto start = previous + 1.0 / kFps;
        if (!std::isfinite(start) || start <= previous)
            throw std::invalid_argument("Helios cannot advance the source clock");
        return start;
    }

    std::vector<float> pixels(const internal::VideoView& history) const {
        if (history.frames.size() != kFrames)
            throw std::invalid_argument("Helios requires exactly 33 history frames");
        const auto plane = pixel_plane();
        std::vector<float> result(3 * kFrames * plane);
        for (int f = 0; f < kFrames; ++f) {
            const auto& frame = history.frames[f];
            const bool bytes = frame.format == internal::ImageFormat::UInt8;
            if (!frame.data || frame.width != static_cast<uint32_t>(width_) ||
                frame.height != static_cast<uint32_t>(height_) || frame.channels != 3 ||
                (!bytes && frame.format != internal::ImageFormat::Float32) ||
                frame.byte_size != 3 * plane * (bytes ? sizeof(uint8_t) : sizeof(float)))
                throw std::invalid_argument("Helios requires RGB input at the built dimensions");
            for (std::size_t i = 0; i < plane; ++i) {
                for (std::size_t c = 0; c < 3; ++c) {
                    const auto offset = i * 3 + c;
                    const auto value =
                        bytes ? static_cast<const uint8_t*>(frame.data)[offset] / 255.0F
                              : static_cast<const float*>(frame.data)[offset];
                    if (!std::isfinite(value) || value < 0.0F || value > 1.0F)
                        throw std::invalid_argument("Helios RGB values must be in [0, 1]");
                    result[(c * kFrames + f) * plane + i] = 2.0F * value - 1.0F;
                }
            }
        }
        return result;
    }

    std::vector<float> encode(std::string_view prompt) {
        std::vector<int> tokens;
        if (!tokenizer_.Encode(prepare_prompt(prompt, added_tokens_), &tokens).ok())
            throw std::invalid_argument("Helios could not tokenize the prompt");
        if (tokens.size() >= static_cast<std::size_t>(text_length_))
            tokens.resize(text_length_ - 1);
        tokens.push_back(1);
        std::vector<int32_t> ids(text_length_, 0), mask(text_length_, 0);
        std::copy(tokens.begin(), tokens.end(), ids.begin());
        std::fill_n(mask.begin(), tokens.size(), 1);
        return read_output(
            modules_[0]->forward(
                {{"input_ids", tensor(ids, {1, text_length_}, DType::kInt32)},
                 {"attention_mask", tensor(mask, {1, text_length_}, DType::kInt32)}}),
            "context", static_cast<std::size_t>(text_length_) * 4096);
    }

    History encode_history(std::vector<float>& input, Random& random) {
        const auto plane = latent_plane(), frame_size = plane * kChannels;
        const auto encoded =
            modules_[1]->forward({{"pixels", tensor(input, {1, 3, kFrames, height_, width_})}});
        const auto mean = read_output(encoded, "mean", kLatentFrames * frame_size);
        const auto stddev = read_output(encoded, "std", mean.size());
        const auto anchor_noise = random.normal(frame_size);
        const auto source_noise = random.normal(mean.size());
        const auto anchor_mix = static_cast<float>(0.111 + 0.024 * random.uniform());
        const auto anchor_augment = random.normal(frame_size);
        std::array<float, kLatentFrames> clip_mix{};
        for (auto& sigma : clip_mix)
            sigma = static_cast<float>(0.111 + 0.024 * random.uniform());
        const auto source_augment = random.normal(mean.size());
        std::vector<float> anchor(frame_size), source(mean.size());
        for (std::size_t c = 0; c < kChannels; ++c) {
            for (std::size_t t = 0; t < kLatentFrames; ++t) {
                for (std::size_t i = 0; i < plane; ++i) {
                    const auto index = (c * kLatentFrames + t) * plane + i;
                    auto sample = std::fma(stddev[index], source_noise[index], mean[index]);
                    sample = (sample - latent_mean_[c]) / latent_std_[c];
                    source[index] =
                        std::fma(1.0F - clip_mix[t], sample, clip_mix[t] * source_augment[index]);
                    if (t == 0) {
                        const auto j = c * plane + i;
                        auto first = std::fma(stddev[index], anchor_noise[j], mean[index]);
                        first = (first - latent_mean_[c]) / latent_std_[c];
                        anchor[j] =
                            std::fma(1.0F - anchor_mix, first, anchor_mix * anchor_augment[j]);
                    }
                }
            }
        }
        return pack_history(anchor, source, plane);
    }

    std::vector<float> predict(History& history, std::vector<float>& positive,
                               std::vector<float>& negative, Random& random,
                               const std::vector<Step>& schedule, float guidance) {
        const auto h = height_ / 8, w = width_ / 8;
        const auto count = latent_plane() * kChannels * kLatentFrames;
        auto sample = random.normal(count);
        std::vector<float> older_x0(count), last_x0(count), last_corrected(count), timestep(1);
        for (const auto& step : schedule) {
            timestep[0] = step.timestep;
            auto run_denoiser = [&](std::vector<float>& context) {
                return read_output(
                    modules_[3]->forward({
                        {"latents", tensor(sample, {1, kChannels, kLatentFrames, h, w})},
                        {"timestep", tensor(timestep, {1})},
                        {"context", tensor(context, {1, text_length_, 4096})},
                        {"short", tensor(history.short_term, {1, kChannels, 2, h, w})},
                        {"mid", tensor(history.mid_term, {1, kChannels, 2, h, w})},
                        {"long", tensor(history.long_term, {1, kChannels, 16, h, w})},
                    }),
                    "prediction", count);
            };
            auto flow = run_denoiser(positive);
            if (guidance > 1.0F) {
                const auto unconditional = run_denoiser(negative);
                for (std::size_t i = 0; i < count; ++i)
                    flow[i] = std::fma(guidance, flow[i] - unconditional[i], unconditional[i]);
            }
            for (std::size_t i = 0; i < count; ++i) {
                const float x0 = std::fma(-step.sigma, flow[i], sample[i]);
                float corrected = sample[i];
                if (step.corrector) {
                    const auto& k = *step.corrector;
                    corrected = std::fma(
                        k[0], last_corrected[i],
                        std::fma(k[1], last_x0[i], std::fma(k[2], x0, k[3] * older_x0[i])));
                }
                const auto& k = step.predictor;
                sample[i] = std::fma(k[0], corrected, std::fma(k[1], x0, k[2] * last_x0[i]));
                last_corrected[i] = corrected;
                older_x0[i] = last_x0[i];
                last_x0[i] = x0;
            }
        }
        return sample;
    }

    internal::VideoResult decode(std::vector<float>& latents, double start_time) {
        const auto channel_size = latent_plane() * kLatentFrames;
        for (std::size_t i = 0; i < latents.size(); ++i) {
            const auto channel = i / channel_size;
            latents[i] = std::fma(latents[i], latent_std_[channel], latent_mean_[channel]);
        }
        const auto plane = pixel_plane();
        const auto video = read_output(
            modules_[2]->forward({{"latents", tensor(latents, {1, kChannels, kLatentFrames,
                                                               height_ / 8, width_ / 8})}}),
            "video", kFrames * 3 * plane);
        internal::VideoResult result;
        result.frames.width = width_;
        result.frames.height = height_;
        result.frames.channels = 3;
        result.frames.num_frames = kFrames;
        result.frames.pixels.resize(video.size());
        for (int f = 0; f < kFrames; ++f) {
            result.timestamps_seconds.push_back(start_time + static_cast<double>(f) / kFps);
            for (std::size_t c = 0; c < 3; ++c)
                for (std::size_t i = 0; i < plane; ++i)
                    result.frames.pixels[(f * plane + i) * 3 + c] =
                        std::clamp(0.5F * video[(c * kFrames + f) * plane + i] + 0.5F, 0.0F, 1.0F);
        }
        return result;
    }

    int height_{}, width_{}, text_length_{};
    std::vector<float> latent_mean_, latent_std_;
    std::vector<std::unique_ptr<ITrtModule>> modules_;
    sentencepiece::SentencePieceProcessor tokenizer_;
    std::vector<std::string> added_tokens_;
    std::array<std::vector<Step>, 101> schedules_;
    std::array<internal::ConfigField, 4> fields_;
    std::mutex mutex_;
};

} // namespace
} // namespace trtmc::helios

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    return new trtmc::helios::Pipeline(context);
}
