/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "sampling.h"
#include "trtmc/internal/image.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <mutex>
#include <nlohmann/json.hpp>
#include <random>
#include <stdexcept>
#include <utility>

namespace trtmc::marigold {
namespace {

constexpr std::int64_t kTimesteps = 1000;
constexpr float kLatentScale = 0.18215F;

using Shape = std::vector<std::int64_t>;
using internal::ConfigField;
using internal::ConfigKind;
const std::array kFields{
    ConfigField{"num_steps", ConfigKind::I64, std::int64_t{4},
                "DDIM denoising steps (1 through 50)."},
    ConfigField{"seed", ConfigKind::I64, std::int64_t{0},
                "An unsigned 32-bit Gaussian noise seed."},
    ConfigField{"output", ConfigKind::String, std::string_view{"albedo"},
                "Appearance map: albedo, roughness or metallicity."},
};

enum class Map { Albedo, Roughness, Metallicity };

Map output_map(std::string_view name) {
    if (name == "albedo")
        return Map::Albedo;
    if (name == "roughness")
        return Map::Roughness;
    if (name == "metallicity")
        return Map::Metallicity;
    throw std::invalid_argument("Marigold output must be albedo, roughness or metallicity");
}

struct Profile {
    std::int32_t height;
    std::int32_t width;

    std::size_t pixels() const { return static_cast<std::size_t>(height) * width; }
    Shape image_shape() const { return {1, 3, height, width}; }
    Shape latent_shape(std::int64_t channels) const { return {1, channels, height / 8, width / 8}; }
};

std::vector<char> section(const BundleReader& bundle, const char* name) {
    const auto* entry = bundle.find_section(name);
    if (!entry || entry->length == 0)
        throw std::runtime_error(std::string("Missing Marigold bundle section ") + name);
    return bundle.read_section(name);
}

std::int32_t dimension(const nlohmann::json& object, const char* name) {
    const auto& value = object.at(name);
    if (!value.is_number_unsigned() || value < 64 || value > 768 ||
        value.get<std::uint32_t>() % 64 != 0)
        throw std::runtime_error("Invalid Marigold image geometry");
    return value.get<std::int32_t>();
}

std::vector<double> schedule(const nlohmann::json& object) {
    const auto& values = object.at("alphas");
    if (!values.is_array() || values.size() != kTimesteps)
        throw std::runtime_error("Invalid Marigold DDIM alpha schedule length");
    std::vector<double> alphas;
    double last = 1.0;
    for (const auto& value : values) {
        if (!value.is_number())
            throw std::runtime_error("Invalid Marigold DDIM alpha");
        const auto alpha = value.get<double>();
        if (!std::isfinite(alpha) || alpha < 0.0 || alpha > last)
            throw std::runtime_error("Invalid Marigold DDIM alpha");
        alphas.push_back(alpha);
        last = alpha;
    }
    if (alphas.front() == 0.0 || alphas.back() != 0.0)
        throw std::runtime_error("Marigold requires a zero-terminal-SNR DDIM schedule");
    return alphas;
}

using Timesteps = std::array<std::vector<std::int64_t>, 50>;

Timesteps timesteps(const nlohmann::json& object) {
    const auto& values = object.at("timesteps");
    Timesteps result;
    if (!values.is_array() || values.size() != result.size())
        throw std::runtime_error("Invalid Marigold DDIM schedules");
    for (std::size_t i = 0; i < result.size(); ++i) {
        const auto& schedule = values[i];
        if (!schedule.is_array() || schedule.size() != i + 1)
            throw std::runtime_error("Invalid Marigold DDIM timestep count");
        auto last = kTimesteps;
        for (const auto& value : schedule) {
            if (!value.is_number_unsigned() || value >= last ||
                (result[i].empty() && value != kTimesteps - 1))
                throw std::runtime_error("Invalid Marigold DDIM timestep");
            const auto step = value.get<std::int64_t>();
            result[i].push_back(step);
            last = step;
        }
    }
    return result;
}

std::unique_ptr<ITrtModule> load_engine(IBackend& backend, const BundleReader& bundle,
                                        const char* name,
                                        std::initializer_list<TensorInfo> contract) {
    const auto plan = section(bundle, name);
    auto module = backend.create_module(plan.data(), plan.size(), {});
    if (!module || !module->ok())
        throw std::runtime_error(std::string("Cannot load Marigold engine ") + name);
    auto actual = module->input_info();
    auto outputs = module->output_info();
    actual.insert(actual.end(), outputs.begin(), outputs.end());
    if (actual.size() != contract.size())
        throw std::runtime_error(std::string("Unexpected Marigold engine I/O count in ") + name);
    for (const auto& expected : contract) {
        const auto found = std::count_if(actual.begin(), actual.end(), [&](const TensorInfo& item) {
            return item.name == expected.name && item.dtype == expected.dtype &&
                   item.shape == expected.shape && item.is_input == expected.is_input;
        });
        if (found != 1)
            throw std::runtime_error("Unexpected Marigold engine tensor " + expected.name);
    }
    return module;
}

std::vector<float> to_planar(const internal::ImageView& image, Profile profile) {
    if (!image.data || image.height != static_cast<std::uint32_t>(profile.height) ||
        image.width != static_cast<std::uint32_t>(profile.width) || image.channels != 3)
        throw std::invalid_argument("Marigold requires one RGB image matching the bundle profile");
    if (image.format != internal::ImageFormat::UInt8 &&
        image.format != internal::ImageFormat::Float32)
        throw std::invalid_argument("Marigold requires UInt8 or FP32 pixels");
    const auto pixels = profile.pixels();
    const auto stride = image.format == internal::ImageFormat::UInt8 ? 1U : sizeof(float);
    if (image.byte_size != pixels * 3 * stride)
        throw std::invalid_argument("Marigold image buffer size does not match the profile");
    const auto* source = static_cast<const unsigned char*>(image.data);
    std::vector<float> planar(pixels * 3);
    for (std::size_t p = 0; p < pixels; ++p) {
        for (std::size_t c = 0; c < 3; ++c) {
            const auto i = p * 3 + c;
            float value;
            if (image.format == internal::ImageFormat::UInt8)
                value = source[i] / 255.0F;
            else
                std::memcpy(&value, source + i * stride, sizeof(value));
            if (!std::isfinite(value) || value < 0.0F || value > 1.0F)
                throw std::invalid_argument("Marigold float pixels must be finite and in [0, 1]");
            planar[c * pixels + p] = 2.0F * value - 1.0F;
        }
    }
    return planar;
}

const float* tensor_values(const TensorMap& outputs, const char* name, const Shape& shape) {
    const auto& tensor = outputs.at(name);
    if (!tensor.data || tensor.dtype != DType::kFloat32 || tensor.shape != shape)
        throw std::runtime_error(std::string("Invalid Marigold output tensor ") + name);
    const auto* values = static_cast<const float*>(tensor.data);
    if (!std::all_of(values, values + tensor.numel(), [](float x) { return std::isfinite(x); }))
        throw std::runtime_error(std::string("Nonfinite Marigold output tensor ") + name);
    return values;
}

internal::ImageResult decode_map(const float* planar, Profile profile, Map map) {
    internal::ImageResult result;
    result.height = profile.height;
    result.width = profile.width;
    const auto pixels = profile.pixels();
    result.pixels.resize(3 * pixels);
    for (std::size_t p = 0; p < pixels; ++p) {
        for (std::size_t c = 0; c < 3; ++c) {
            const auto channel = map == Map::Albedo ? c : (map == Map::Roughness ? 0U : 1U);
            result.pixels[3 * p + c] =
                (std::clamp(planar[channel * pixels + p], -1.0F, 1.0F) + 1.0F) * 0.5F;
        }
    }
    return result;
}

class Pipeline final : public internal::IModel, public internal::IImagesTextToImageEdit {
  public:
    Pipeline(const FamilyContext& context, Profile profile, std::vector<double> alphas,
             Timesteps timings)
        : profile_(profile), alphas_(std::move(alphas)), timesteps_(std::move(timings)),
          encoder_(load_engine(context.backend, context.reader, "encoder.plan",
                               {{"image", profile_.image_shape(), DType::kFloat32, true},
                                {"latent", profile_.latent_shape(4), DType::kFloat32, false}})),
          unet_(load_engine(context.backend, context.reader, "unet.plan",
                            {{"sample", profile_.latent_shape(12), DType::kFloat32, true},
                             {"timestep", {1, 1}, DType::kFloat32, true},
                             {"velocity", profile_.latent_shape(8), DType::kFloat32, false}})),
          decoder_(load_engine(context.backend, context.reader, "decoder.plan",
                               {{"latent", profile_.latent_shape(4), DType::kFloat32, true},
                                {"image", profile_.image_shape(), DType::kFloat32, false}})) {}

    const char* task() const noexcept override { return kTask.data(); }

    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<internal::IImagesTextToImageEdit>(*this,
                                                                 {kFields.data(), kFields.size()})};
    }

    internal::ImageResult run(const internal::ImagesTextToImageEditRequest& request,
                              internal::ConfigView config) override {
        if (request.images.size() != 1 || !request.prompt.empty())
            throw std::invalid_argument("Marigold requires exactly one image and an empty prompt");
        const Span<const ConfigField> fields{kFields.data(), kFields.size()};
        internal::validate_config(fields, config);
        if (request.initial_latents.size() != 0 && internal::config_provided(config, "seed"))
            throw std::invalid_argument("Marigold accepts either a seed or initial latents");
        const auto steps = *internal::config_get<std::int64_t>(config, fields, "num_steps");
        const auto seed = *internal::config_get<std::int64_t>(config, fields, "seed");
        const auto map =
            output_map(*internal::config_get<std::string_view>(config, fields, "output"));
        if (steps < 1 || steps > 50 || seed < 0 || seed > UINT32_MAX)
            throw std::invalid_argument("Marigold num_steps or seed is out of range");
        auto image = to_planar(request.images[0], profile_);
        auto sample = initial_sample(request.initial_latents, static_cast<std::uint32_t>(seed));

        std::lock_guard<std::mutex> lock(mutex_);
        const auto latent = profile_.latent_shape(4);
        const auto count = profile_.pixels() / 16;
        const auto encoded = encoder_->forward({{"image", {image.data(), profile_.image_shape()}}});
        const auto* image_latent = tensor_values(encoded, "latent", latent);
        for (std::size_t i = 0; i < count; ++i)
            sample[i] = image_latent[i] * kLatentScale;
        denoise(sample, count, steps);
        const auto start = count * (map == Map::Albedo ? 1 : 2);
        for (std::size_t i = start; i < start + count; ++i)
            sample[i] /= kLatentScale;
        const auto output = decoder_->forward({{"latent", {sample.data() + start, latent}}});
        return decode_map(tensor_values(output, "image", profile_.image_shape()), profile_, map);
    }

  private:
    std::vector<float> initial_sample(Span<const float> noise, std::uint32_t seed) const {
        const auto count = profile_.pixels() / 16;
        std::vector<float> sample(count * 3);
        if (noise.size() == 0) {
            std::mt19937 random(seed);
            std::normal_distribution<float> normal;
            std::generate(sample.begin() + count, sample.end(), [&] { return normal(random); });
        } else {
            if (noise.size() != count * 2 ||
                !std::all_of(noise.begin(), noise.end(), [](float x) { return std::isfinite(x); }))
                throw std::invalid_argument("Invalid Marigold replay latents");
            std::copy(noise.begin(), noise.end(), sample.begin() + count);
        }
        return sample;
    }

    void denoise(std::vector<float>& sample, std::size_t count, std::int64_t steps) {
        const auto sample_shape = profile_.latent_shape(12);
        const auto velocity_shape = profile_.latent_shape(8);
        for (const auto step : timesteps_[steps - 1]) {
            const auto previous = std::max<std::int64_t>(0, step - kTimesteps / steps);
            const auto weights = ddim_coefficients(alphas_[step], alphas_[previous]);
            auto time = static_cast<float>(step);
            const auto prediction = unet_->forward(
                {{"sample", {sample.data(), sample_shape}}, {"timestep", {&time, {1, 1}}}});
            const auto* velocity = tensor_values(prediction, "velocity", velocity_shape);
            for (std::size_t j = 0; j < count * 2; ++j)
                sample[count + j] = ddim_update(sample[count + j], velocity[j], weights);
        }
    }

    Profile profile_;
    std::vector<double> alphas_;
    Timesteps timesteps_;
    std::unique_ptr<ITrtModule> encoder_, unet_, decoder_;
    std::mutex mutex_;
};

} // namespace
} // namespace trtmc::marigold

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    using namespace trtmc::marigold;
    if (context.kv_cache_size_bytes)
        throw std::invalid_argument("marigold does not support --kv-cache-size");
    const auto bytes = section(context.reader, "runtime.json");
    const auto config = nlohmann::json::parse(bytes.begin(), bytes.end());
    return new Pipeline(context, {dimension(config, "height"), dimension(config, "width")},
                        schedule(config), timesteps(config));
}
