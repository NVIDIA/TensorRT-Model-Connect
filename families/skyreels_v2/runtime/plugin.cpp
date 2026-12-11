/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/skyreels_v2/runtime/tokenizer.h"
#include "families/skyreels_v2/runtime/unipc.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/video.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace trtmc::skyreels_v2 {
namespace {

using Clock = std::chrono::steady_clock;
using Shape = std::vector<int64_t>;
using Json = nlohmann::json;
using internal::ConfigField;
using internal::ConfigKind;
using internal::ConfigValue;
using internal::ITextToVideo;

constexpr int kChannels = 16;
constexpr int kTextLength = 512;
constexpr int kTextDim = 4096;
constexpr int kTimestepDim = 256;
const Shape kPromptShape{1, kTextLength, kTextDim};
const Shape kInputTokens{1, kTextLength};
const Shape kTimestepShape{1, kTimestepDim};

const std::array<ConfigField, 4> kOptions{{
    {"num_steps", ConfigKind::I64, ConfigValue{int64_t{50}}, "UniPC denoising steps"},
    {"guidance_scale", ConfigKind::F64, ConfigValue{6.0}, "Classifier-free guidance scale"},
    {"negative_prompt", ConfigKind::String, ConfigValue{std::string_view{}}, "Negative prompt"},
    {"seed", ConfigKind::I64, ConfigValue{int64_t{42}}, "Seed for Gaussian initial latents"},
}};

int dimension(const Json& data, const char* name, uint64_t limit) {
    const auto& value = data.at(name);
    if (!value.is_number_unsigned() || value.get<uint64_t>() == 0 || value.get<uint64_t>() > limit)
        throw std::invalid_argument(std::string("Invalid SkyReels V2 bundle dimension ") + name);
    return value.get<int>();
}

struct Profile {
    int width;
    int height;
    int frames;

    explicit Profile(const BundleReader& bundle) {
        const auto text = bundle.read_section("runtime.json");
        if (std::find(text.begin(), text.end(), '\0') != text.end())
            throw std::invalid_argument("SkyReels V2 runtime configuration contains a raw NUL");
        const auto data = Json::parse(text.begin(), text.end());
        width = dimension(data, "width", 1280);
        height = dimension(data, "height", 720);
        frames = dimension(data, "frames", 121);
        if (width % 16 != 0 || height % 16 != 0 || (frames - 1) % 4 != 0)
            throw std::invalid_argument("SkyReels V2 bundle has unsupported video geometry");
    }

    Shape latent() const { return {1, kChannels, latent_frames(), height / 8, width / 8}; }
    Shape slice() const { return {1, kChannels, 1, height / 8, width / 8}; }
    int latent_frames() const { return (frames - 1) / 4 + 1; }

    std::vector<Shape> caches() const {
        std::vector<Shape> shapes;
        int h = height / 8;
        int w = width / 8;
        auto add = [&](int channels) { shapes.push_back({1, channels, 2, h, w}); };
        add(kChannels);
        for (int i = 0; i < 4; ++i)
            add(384);
        int channels = 384;
        const std::array<int, 4> levels{384, 384, 192, 96};
        for (std::size_t level = 0; level < levels.size(); ++level) {
            for (int block = 0; block < 3; ++block) {
                add(channels);
                channels = levels[level];
                add(channels);
            }
            if (level < 2)
                add(channels);
            if (level < 3) {
                channels /= 2;
                h *= 2;
                w *= 2;
            }
        }
        add(channels);
        return shapes;
    }
};

struct Options {
    int steps{50};
    double guidance{6.0};
    std::string_view negative;
    uint32_t seed{42};

    explicit Options(internal::ConfigView config) {
        internal::validate_config({kOptions.data(), kOptions.size()}, config);
        for (const auto& field : config) {
            if (field.name == "guidance_scale") {
                guidance = std::get<double>(field.value);
                if (!(0.0 <= guidance && guidance <= 20.0))
                    throw std::invalid_argument("SkyReels V2 guidance scale must be in [0, 20]");
            } else if (field.name == "negative_prompt") {
                negative = std::get<std::string_view>(field.value);
            } else if (field.name == "num_steps") {
                const auto value = std::get<int64_t>(field.value);
                if (value < 1 || value > 50)
                    throw std::invalid_argument("SkyReels V2 steps must be between 1 and 50");
                steps = static_cast<int>(value);
            } else {
                const auto value = std::get<int64_t>(field.value);
                if (value < 0 || value > UINT32_MAX)
                    throw std::invalid_argument("SkyReels V2 seed must fit in uint32");
                seed = static_cast<uint32_t>(value);
            }
        }
    }
};

std::string_view view(const std::vector<char>& value) {
    return {value.data(), value.size()};
}

std::size_t elements(const Shape& shape) {
    std::size_t count = 1;
    for (const auto axis : shape)
        count *= static_cast<std::size_t>(axis);
    return count;
}

void require_tensor(ITrtModule& module, const std::string& name, const Shape& shape, DType dtype,
                    bool input) {
    const bool exists = input ? module.has_input(name) : module.has_output(name);
    if (!exists || module.tensor_shape(name) != shape || module.tensor_dtype(name) != dtype)
        throw std::invalid_argument("SkyReels V2 engine has an invalid tensor contract for " +
                                    name);
}

std::unique_ptr<ITrtModule> module(const FamilyContext& context, const char* name) {
    const auto blob = context.reader.read_section(name);
    auto result = context.backend.create_module(blob.data(), blob.size(), {});
    if (!result || !result->ok())
        throw std::runtime_error(std::string("SkyReels V2 could not load ") + name);
    result->set_timing_label(name);
    return result;
}

TensorMap forward(ITrtModule& engine, const TensorMap& inputs) {
    try {
        return engine.forward(inputs);
    } catch (...) {
        // If enqueue partially succeeded, drain queued work before input memory is freed.
        try {
            engine.sync();
        } catch (...) {
        }
        throw;
    }
}

void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

void* device_buffer(ITrtModule& engine, const std::string& name) {
    auto* buffer = engine.device_ptr(name);
    if (!buffer)
        throw std::runtime_error("SkyReels V2 missing device buffer for " + name);
    return buffer;
}

const float* result_data(const TensorMap& map, const std::string& name, const Shape& shape) {
    const auto& tensor = map.at(name);
    if (tensor.data == nullptr || tensor.shape != shape || tensor.dtype != DType::kFloat32)
        throw std::runtime_error("SkyReels V2 received an invalid tensor for " + name);
    return static_cast<const float*>(tensor.data);
}

void require_finite(const float* data, std::size_t count, const char* label) {
    if (!std::all_of(data, data + count, [](float x) { return std::isfinite(x); }))
        throw std::invalid_argument(std::string("SkyReels V2 nonfinite ") + label);
}

std::array<float, kTimestepDim> time_features(int step) {
    std::array<float, kTimestepDim> features{};
    for (int i = 0; i < kTimestepDim / 2; ++i) {
        const double phase = step * std::pow(10000.0, -2.0 * i / kTimestepDim);
        features[i] = static_cast<float>(std::cos(phase));
        features[i + kTimestepDim / 2] = static_cast<float>(std::sin(phase));
    }
    return features;
}

class Model final : public internal::IModel, public ITextToVideo {
  public:
    explicit Model(const FamilyContext& context)
        : profile_(context.reader), cache_shapes_(profile_.caches()),
          tokenizer_(view(context.reader.read_section("tokenizer.json"))),
          text_(module(context, "text_encoder.plan")), dit_(module(context, "denoiser.plan")),
          vae_first_(module(context, "vae.first_frame.plan")), vae_(module(context, "vae.plan")) {
        require_tensor(*text_, "input_ids", kInputTokens, DType::kInt32, true);
        require_tensor(*text_, "attention_mask", kInputTokens, DType::kInt32, true);
        require_tensor(*text_, "text_embeddings", kPromptShape, DType::kFloat32, false);
        require_tensor(*dit_, "latents", profile_.latent(), DType::kFloat32, true);
        require_tensor(*dit_, "encoder_hidden_states", kPromptShape, DType::kFloat32, true);
        require_tensor(*dit_, "time_features", kTimestepShape, DType::kFloat32, true);
        require_tensor(*dit_, "noise_prediction", profile_.latent(), DType::kFloat32, false);
        check_decoder(*vae_first_, 1);
        check_decoder(*vae_, 4);
    }

    const char* task() const noexcept override { return "text_to_video"; }

    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<ITextToVideo>(*this, {kOptions.data(), kOptions.size()})};
    }

    internal::VideoResult run(const internal::TextToVideoRequest& request,
                              internal::ConfigView config) override {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto start = Clock::now();
        const Options options(config);
        const auto shape = profile_.latent();
        const auto count = elements(shape);
        auto latents = initial(request.initial_latents, options.seed, count);
        auto prompt = encode(request.prompt);
        std::vector<float> negative;
        if (options.guidance > 1.0)
            negative = encode(options.negative);

        UniPC scheduler(options.steps);
        for (int step = 0; step < options.steps; ++step) {
            auto features = time_features(scheduler.timestep(step));
            TensorMap inputs{
                {"latents", {latents.data(), shape}},
                {"time_features", {features.data(), kTimestepShape}},
                {"encoder_hidden_states", {prompt.data(), kPromptShape}},
            };
            const auto diff = forward(*dit_, inputs);
            const float* output = result_data(diff, "noise_prediction", shape);
            std::vector<float> velocity(output, output + count);
            if (!negative.empty()) {
                inputs.at("encoder_hidden_states").data = negative.data();
                const auto uncond = forward(*dit_, inputs);
                const float* base = result_data(uncond, "noise_prediction", shape);
                for (std::size_t i = 0; i < count; ++i) {
                    const double value = base[i];
                    velocity[i] =
                        static_cast<float>(value + options.guidance * (velocity[i] - value));
                }
            }
            require_finite(velocity.data(), velocity.size(), "denoiser output");
            scheduler.step(velocity, latents);
            require_finite(latents.data(), latents.size(), "scheduler output");
        }

        internal::VideoResult output;
        output.frames = decode(latents);
        for (int frame = 0; frame < profile_.frames; ++frame)
            output.timestamps_seconds.push_back(static_cast<double>(frame) / 24.0);
        output.inference_ms =
            std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        return output;
    }

  private:
    void check_decoder(ITrtModule& engine, int frames) const {
        require_tensor(engine, "latent_frame", profile_.slice(), DType::kFloat32, true);
        require_tensor(engine, "video_frame", {1, 3, frames, profile_.height, profile_.width},
                       DType::kFloat32, false);
        for (std::size_t i = 0; i < cache_shapes_.size(); ++i) {
            const std::string id = std::to_string(i);
            require_tensor(engine, "cache_" + id, cache_shapes_[i], DType::kFloat32, true);
            require_tensor(engine, "cache_out_" + id, cache_shapes_[i], DType::kFloat32, false);
        }
    }

    static std::vector<float> initial(Span<const float> values, uint32_t seed, std::size_t count) {
        if (!values.empty()) {
            if (values.size() != count)
                throw std::invalid_argument(
                    "SkyReels V2 replay latents do not match the bundle shape");
            require_finite(values.data(), count, "replay latents");
            return {values.begin(), values.end()};
        }
        std::mt19937 generator(seed);
        std::normal_distribution<float> normal;
        std::vector<float> result(count);
        for (float& value : result)
            value = normal(generator);
        return result;
    }

    std::vector<float> encode(std::string_view prompt) const {
        auto tokens = tokenizer_.encode(prompt);
        const auto length = tokens.size();
        tokens.resize(kTextLength, 0);
        std::array<int32_t, kTextLength> mask{};
        std::fill_n(mask.begin(), length, 1);
        const auto output =
            forward(*text_, {
                                {"input_ids", {tokens.data(), kInputTokens, DType::kInt32}},
                                {"attention_mask", {mask.data(), kInputTokens, DType::kInt32}},
                            });
        const auto* data = result_data(output, "text_embeddings", kPromptShape);
        const auto real_values = length * kTextDim;
        require_finite(data, real_values, "text encoder output");
        std::vector<float> result(elements(kPromptShape));
        std::copy_n(data, real_values, result.begin());
        return result;
    }

    ImageResult decode(const std::vector<float>& latents) const {
        ImageResult result;
        result.height = profile_.height;
        result.width = profile_.width;
        result.num_frames = profile_.frames;
        const std::size_t frame_pixels = static_cast<std::size_t>(result.width) * result.height;
        result.pixels.resize(frame_pixels * 3 * result.num_frames);
        const auto latent_shape = profile_.slice();
        const std::size_t plane = elements(latent_shape) / kChannels;
        std::vector<float> chunk(kChannels * plane);
        std::vector<float> pixels(frame_pixels * 3 * 4);
        ITrtModule* previous = nullptr;
        int offset = 0;
        for (int frame = 0; frame < profile_.latent_frames(); ++frame) {
            std::size_t frames = frame == 0 ? 1 : 4;
            const Shape video_shape{1, 3, static_cast<int64_t>(frames), result.height,
                                    result.width};
            for (int channel = 0; channel < kChannels; ++channel) {
                const std::size_t index =
                    static_cast<std::size_t>(channel) * profile_.latent_frames() + frame;
                std::copy_n(latents.data() + index * plane, plane, chunk.data() + channel * plane);
            }
            auto& engine = frame == 0 ? *vae_first_ : *vae_;
            const auto stream = engine.stream();
            try {
                check_cuda(cudaMemcpyAsync(device_buffer(engine, "latent_frame"), chunk.data(),
                                           chunk.size() * sizeof(float), cudaMemcpyHostToDevice,
                                           stream),
                           "copy SkyReels V2 latent frame");
                for (std::size_t i = 0; i < cache_shapes_.size(); ++i) {
                    const std::string index = std::to_string(i);
                    auto* input = device_buffer(engine, "cache_" + index);
                    const auto bytes = elements(cache_shapes_[i]) * sizeof(float);
                    if (previous) {
                        auto* output = device_buffer(*previous, "cache_out_" + index);
                        if (input != output) {
                            check_cuda(cudaMemcpyAsync(input, output, bytes,
                                                       cudaMemcpyDeviceToDevice, stream),
                                       "copy SkyReels V2 decoder history");
                        }
                    } else {
                        check_cuda(cudaMemsetAsync(input, 0, bytes, stream),
                                   "reset SkyReels V2 decoder history");
                    }
                }
                engine.forward_device_async({});
                check_cuda(cudaMemcpyAsync(pixels.data(), device_buffer(engine, "video_frame"),
                                           elements(video_shape) * sizeof(float),
                                           cudaMemcpyDeviceToHost, stream),
                           "copy SkyReels V2 video frame");
                engine.sync();
            } catch (...) {
                try {
                    engine.sync();
                } catch (...) {
                }
                throw;
            }
            previous = &engine;
            require_finite(pixels.data(), elements(video_shape), "decoded video");
            for (std::size_t t = 0; t < frames; ++t) {
                for (std::size_t p = 0; p < frame_pixels; ++p) {
                    for (std::size_t c = 0; c < 3; ++c) {
                        const float component = pixels[(c * frames + t) * frame_pixels + p];
                        result.pixels[((offset + t) * frame_pixels + p) * 3 + c] =
                            std::clamp(component * 0.5F + 0.5F, 0.0F, 1.0F);
                    }
                }
            }
            offset += static_cast<int>(frames);
        }
        return result;
    }

    Profile profile_;
    std::vector<Shape> cache_shapes_;
    Tokenizer tokenizer_;
    std::unique_ptr<ITrtModule> text_;
    std::unique_ptr<ITrtModule> dit_;
    std::unique_ptr<ITrtModule> vae_first_;
    std::unique_ptr<ITrtModule> vae_;
    std::mutex mutex_;
};

} // namespace
} // namespace trtmc::skyreels_v2

extern "C" const char* trtmc_skyreels_register_precision_kernels() noexcept;

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("skyreels_v2 does not support --kv-cache-size");
    if (context.reader.info().task != "text_to_video")
        throw std::invalid_argument("SkyReels V2 requires a text_to_video bundle");
    if (const char* error = trtmc_skyreels_register_precision_kernels())
        throw std::runtime_error(error);
    return new trtmc::skyreels_v2::Model(context);
}
