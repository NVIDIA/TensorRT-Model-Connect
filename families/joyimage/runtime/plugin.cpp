/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/joyimage/runtime/sampling.h"
#include "families/joyimage/runtime/source_image.h"
#include "families/joyimage/runtime/tokenizer.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <utility>

namespace trtmc::joyimage {
namespace {

using internal::ConfigField;
using internal::ConfigKind;
using internal::ConfigView;
using Json = nlohmann::json;

struct Settings {
    int height;
    int width;
    int scale;
    int channels;
    int text_hidden_size;
    int sequence;
    int dropped_prefix;
    int image_start;
    int image_tokens;
    std::int32_t image_id;
    std::int32_t pad_id;
    std::int32_t vocab_size;
    std::size_t prompt_byte_limit;
    int train_steps;
    double shift;
    std::string prompt_prefix;
    std::string prompt_suffix;
    std::vector<float> means;
    std::vector<float> stds;

    int latent_h() const { return height / scale; }
    int latent_w() const { return width / scale; }
    std::size_t latent_spatial() const {
        return static_cast<std::size_t>(latent_h()) * static_cast<std::size_t>(latent_w());
    }
    std::size_t latent_count() const {
        return static_cast<std::size_t>(channels) * latent_spatial();
    }
    int text_tokens() const { return sequence - dropped_prefix; }
};

int integer(const Json& object, const char* name, int minimum, int maximum) {
    const auto& value = object.at(name);
    if (!value.is_number_integer() || value < minimum || value > maximum)
        throw std::runtime_error(std::string("invalid JoyImage bundle setting: ") + name);
    return value.get<int>();
}

double number(const Json& value) {
    if (!value.is_number())
        throw std::runtime_error("invalid JoyImage bundle numeric value");
    const auto result = value.get<double>();
    if (!std::isfinite(result) || std::abs(result) > std::numeric_limits<float>::max())
        throw std::runtime_error("JoyImage bundle value is outside Float32 range");
    return result;
}

std::vector<float> latent_statistics(const Json& array, int channels, bool positive) {
    if (!array.is_array() || array.size() != static_cast<std::size_t>(channels))
        throw std::runtime_error("invalid JoyImage bundle latent statistics shape");
    std::vector<float> values;
    values.reserve(array.size());
    for (const auto& item : array) {
        const auto value = bf16(static_cast<float>(number(item)));
        if (!std::isfinite(value) ||
            (positive && (!(value > 0) || !std::isfinite(bf16(1.0F / value)))))
            throw std::runtime_error("invalid JoyImage bundle latent statistics");
        values.push_back(value);
    }
    return values;
}

Settings read_settings(const BundleReader& reader) {
    const auto bytes = reader.read_section("runtime.json");
    const auto json = Json::parse(bytes.begin(), bytes.end());
    const auto h = integer(json, "height", 512, 2048);
    const auto w = integer(json, "width", 512, 2048);
    const auto scale = integer(json, "scale", 1, 32);
    const auto channels = integer(json, "channels", 1, 128);
    const auto text_hidden_size = integer(json, "text_hidden_size", 1, 16384);
    const auto sequence = integer(json, "sequence", 1, 4130);
    const auto dropped = integer(json, "dropped_prefix", 0, sequence - 1);
    const auto image_start = integer(json, "image_start", dropped, sequence - 1);
    const auto image_tokens = integer(json, "image_tokens", 1, sequence - image_start);
    const auto vocab = integer(json, "vocab_size", 1, std::numeric_limits<std::int32_t>::max());
    const auto prompt_byte_limit =
        static_cast<std::size_t>(integer(json, "prompt_byte_limit", 1, 64 << 20));
    const auto image_id = integer(json, "image_id", 0, vocab - 1);
    const auto pad_id = integer(json, "pad_id", 0, vocab - 1);
    const auto train_steps = integer(json, "train_steps", 2, std::numeric_limits<int>::max());
    const auto shift = number(json.at("shift"));
    auto means = latent_statistics(json.at("latents_mean"), channels, false);
    auto stds = latent_statistics(json.at("latents_std"), channels, true);
    if (h % 32 || w % 32 || h % (2 * scale) || w % (2 * scale) ||
        image_tokens != h / 32 * (w / 32) || image_id == pad_id || shift <= 0)
        throw std::runtime_error("inconsistent JoyImage bundle geometry or scheduler");
    return {h,
            w,
            scale,
            channels,
            text_hidden_size,
            sequence,
            dropped,
            image_start,
            image_tokens,
            image_id,
            pad_id,
            vocab,
            prompt_byte_limit,
            train_steps,
            shift,
            json.at("prompt_prefix").get<std::string>(),
            json.at("prompt_suffix").get<std::string>(),
            std::move(means),
            std::move(stds)};
}

struct Prompt {
    std::vector<std::int32_t> ids;
    std::int32_t length;
};

void require_tensor(const ITrtModule& module, bool input, const char* name,
                    const std::vector<std::int64_t>& shape, DType dtype) {
    const bool present = input ? module.has_input(name) : module.has_output(name);
    if (!present || module.tensor_shape(name) != shape || module.tensor_dtype(name) != dtype)
        throw std::runtime_error(std::string("JoyImage engine tensor mismatch: ") + name);
}

std::vector<float> output(const TensorMap& tensors, const char* name, std::size_t count) {
    const auto entry = tensors.find(name);
    if (entry == tensors.end() || entry->second.data == nullptr ||
        entry->second.dtype != DType::kFloat32 || entry->second.numel() != count)
        throw std::runtime_error(std::string("invalid JoyImage engine output: ") + name);
    const auto* values = static_cast<const float*>(entry->second.data);
    if (!std::all_of(values, values + count, [](float x) { return std::isfinite(x); }))
        throw std::runtime_error(std::string("non-finite JoyImage engine output: ") + name);
    return {values, values + count};
}

class Pipeline final : public internal::IModel, public internal::IImagesTextToImageEdit {
  public:
    explicit Pipeline(const FamilyContext& context)
        : reader_(context.reader), backend_(context.backend), settings_(read_settings(reader_)) {
        const auto data = reader_.read_section("tokenizer.json");
        tokenizer_ = CreateBpeTokenizer(data.data(), data.size(), false, settings_.vocab_size);
        if (!tokenizer_)
            throw std::runtime_error("JoyImage requires a Qwen BPE tokenizer");
        // Check the metadata's token identities before accepting requests.
        if (tokenizer_->id_for_token("<|image_pad|>") != settings_.image_id ||
            tokenizer_->id_for_token("<|endoftext|>") != settings_.pad_id)
            throw std::runtime_error("JoyImage tokenizer does not match its bundle metadata");
        (void)tokenize("");
        for (const auto* name :
             {"conditioner.plan", "vae_encoder.plan", "denoiser.plan", "vae_decoder.plan"}) {
            const auto* section = reader_.find_section(name);
            if (section == nullptr || section->length == 0)
                throw std::runtime_error(std::string("missing JoyImage bundle section: ") + name);
        }
    }

    const char* task() const noexcept override { return kTask.data(); }

    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<internal::IImagesTextToImageEdit>(*this, fields())};
    }

    ImageResult run(const internal::ImagesTextToImageEditRequest& request,
                    ConfigView config) override {
        if (request.images.size() != 1)
            throw std::invalid_argument("JoyImage requires one source image");
        internal::validate_config(fields(), config);
        const auto steps = *internal::config_get<std::int64_t>(config, fields(), "num_steps");
        const auto seed_arg = *internal::config_get<std::int64_t>(config, fields(), "seed");
        const auto guidance = *internal::config_get<double>(config, fields(), "cfg_scale");
        const auto negative_text =
            internal::config_get<std::string_view>(config, fields(), "negative_prompt");
        if (steps < 1 || steps > settings_.train_steps || seed_arg < 0 ||
            !std::isfinite(guidance) || guidance < 0 ||
            guidance > static_cast<double>(std::numeric_limits<float>::max()))
            throw internal::ConfigError("invalid JoyImage seed, step count, or guidance scale");

        auto prompt = tokenize(request.prompt);
        Prompt negative{};
        if (guidance > 1.0)
            negative = tokenize(negative_text.value_or(""));
        const auto seed = static_cast<std::uint64_t>(seed_arg);
        auto latents = initial_latents(request.initial_latents, seed);
        auto source = prepare_image(request.images[0], settings_.height, settings_.width);
        const auto sigmas =
            flow_sigmas(static_cast<int>(steps), settings_.train_steps, settings_.shift);

        std::lock_guard<std::mutex> lock(mutex_);
        const auto text = condition(source, prompt, guidance > 1.0 ? &negative : nullptr);
        const auto reference = encode_reference(source, seed);
        denoise(latents, reference, text, sigmas, guidance, prompt.length, negative.length);
        return decode(latents);
    }

  private:
    static Span<const ConfigField> fields() {
        static const ConfigField values[] = {
            {"seed", ConfigKind::I64, std::int64_t{0},
             "Seed for target and source posterior noise"},
            {"num_steps", ConfigKind::I64, std::int64_t{40}, "FlowMatch Euler steps"},
            {"cfg_scale", ConfigKind::F64, 4.0,
             "Classifier-free guidance with channel-norm rescaling"},
            {"negative_prompt", ConfigKind::String, std::nullopt, "Negative editing instruction"},
        };
        return {values, sizeof(values) / sizeof(values[0])};
    }

    Prompt tokenize(std::string_view text) const {
        if (text.size() > settings_.prompt_byte_limit)
            throw std::invalid_argument("JoyImage prompt exceeds the bundle token budget");
        if (text.find("<|") != std::string_view::npos ||
            text.find("<image>") != std::string_view::npos)
            throw std::invalid_argument(
                "JoyImage prompts cannot contain reserved template markers");
        auto ids = tokenizer_->encode(settings_.prompt_prefix + std::string{text} +
                                      settings_.prompt_suffix);
        const auto marker = std::find(ids.begin(), ids.end(), settings_.image_id);
        if (marker == ids.end() || marker - ids.begin() != settings_.image_start ||
            std::find(marker + 1, ids.end(), settings_.image_id) != ids.end())
            throw std::runtime_error("JoyImage template must contain one image slot");
        const auto total = ids.size() + static_cast<std::size_t>(settings_.image_tokens) - 1;
        if (total > static_cast<std::size_t>(settings_.sequence))
            throw std::invalid_argument("JoyImage prompt exceeds the bundle token budget");
        ids.insert(marker, settings_.image_tokens - 1, settings_.image_id);
        ids.resize(settings_.sequence, settings_.pad_id);
        return {std::move(ids), static_cast<std::int32_t>(total) - settings_.dropped_prefix};
    }

    std::vector<float> initial_latents(Span<const float> noise, std::uint64_t seed) const {
        std::vector<float> latents;
        if (noise.empty()) {
            latents = gaussian(settings_.latent_count(), seed);
        } else {
            if (noise.size() != settings_.latent_count())
                throw std::invalid_argument(
                    "JoyImage target noise must match bundle CHW latent dimensions");
            latents.assign(noise.begin(), noise.end());
        }
        for (auto& value : latents) {
            value = bf16(value);
            if (!std::isfinite(value))
                throw std::invalid_argument("JoyImage target noise must be finite in BF16");
        }
        return latents;
    }

    std::unique_ptr<ITrtModule> load(const char* name) {
        // Each request loads one stage at a time so inactive weights and
        // execution contexts do not raise peak device memory.
        const auto data = reader_.read_section(name);
        auto module = backend_.create_module(data.data(), data.size(), ModuleCreateOptions{});
        if (!module || !module->ok())
            throw std::runtime_error(std::string("failed to deserialize JoyImage section: ") +
                                     name);
        module->set_timing_label(name);
        return module;
    }

    using Embeddings = std::pair<std::vector<float>, std::vector<float>>;

    Embeddings condition(SourceImages& source, Prompt& prompt, Prompt* negative) {
        auto module = load("conditioner.plan");
        const std::vector<std::int64_t> image_shape{1, 3, settings_.height, settings_.width};
        const std::vector<std::int64_t> id_shape{settings_.sequence};
        const std::vector<std::int64_t> text_shape{settings_.text_tokens(),
                                                   settings_.text_hidden_size};
        require_tensor(*module, true, "image", image_shape, DType::kFloat32);
        require_tensor(*module, true, "input_ids", id_shape, DType::kInt32);
        require_tensor(*module, false, "text_hidden", text_shape, DType::kFloat32);
        const auto count =
            static_cast<std::size_t>(settings_.text_tokens()) * settings_.text_hidden_size;
        auto run = [&](Prompt& input) {
            TensorMap tensors{
                {"image", Tensor{source.conditioner_chw.data(), image_shape, DType::kFloat32}},
                {"input_ids", Tensor{input.ids.data(), id_shape, DType::kInt32}},
            };
            auto hidden = output(module->forward(tensors), "text_hidden", count);
            const auto valid = static_cast<std::size_t>(input.length) * settings_.text_hidden_size;
            std::fill(hidden.begin() + static_cast<std::ptrdiff_t>(valid), hidden.end(), 0.0F);
            return hidden;
        };
        auto positive = run(prompt);
        return {std::move(positive), negative ? run(*negative) : std::vector<float>{}};
    }

    std::vector<float> encode_reference(SourceImages& source, std::uint64_t seed) {
        auto module = load("vae_encoder.plan");
        const std::vector<std::int64_t> image_shape{1, 3, settings_.height, settings_.width};
        require_tensor(*module, true, "image", image_shape, DType::kFloat32);
        require_tensor(*module, false, "moments",
                       {1, settings_.channels * 2, settings_.latent_h(), settings_.latent_w()},
                       DType::kFloat32);
        const TensorMap inputs{
            {"image", Tensor{source.vae_chw.data(), image_shape, DType::kFloat32}}};
        const auto count = settings_.latent_count();
        const auto moments = output(module->forward(inputs), "moments", 2 * count);
        auto noise = gaussian(count, seed ^ kPosteriorSalt);
        for (std::size_t i = 0; i < count; ++i) {
            const auto c = i / settings_.latent_spatial();
            const auto logvar = std::clamp(moments[count + i], -30.0F, 20.0F);
            const auto std = bf16(std::exp(logvar * 0.5F));
            const auto sample = bf16(moments[i] + bf16(std * bf16(noise[i])));
            noise[i] = bf16(bf16(sample - settings_.means[c]) / settings_.stds[c]);
            if (!std::isfinite(noise[i]))
                throw std::runtime_error("JoyImage reference latents overflow BF16 normalization");
        }
        return noise;
    }

    void denoise(std::vector<float>& latents, const std::vector<float>& reference,
                 const Embeddings& hidden, const std::vector<float>& sigmas, double guidance,
                 std::int32_t prompt_len, std::int32_t negative_len) {
        auto module = load("denoiser.plan");
        const auto count = settings_.latent_count();
        const auto h = settings_.latent_h();
        const auto w = settings_.latent_w();
        const std::vector<std::int64_t> latent_shape{2, settings_.channels, h, w};
        const std::vector<std::int64_t> text_shape{1, settings_.text_tokens(),
                                                   settings_.text_hidden_size};
        require_tensor(*module, true, "latents", latent_shape, DType::kFloat32);
        require_tensor(*module, true, "text_hidden", text_shape, DType::kFloat32);
        require_tensor(*module, true, "text_length", {1}, DType::kInt32);
        require_tensor(*module, true, "timestep", {1}, DType::kFloat32);
        require_tensor(*module, false, "velocity", {settings_.channels, h, w}, DType::kFloat32);
        std::vector<float> slots(count * 2);
        std::copy(reference.begin(), reference.end(),
                  slots.begin() + static_cast<std::ptrdiff_t>(count));
        for (std::size_t i = 0; i + 1 < sigmas.size(); ++i) {
            std::copy(latents.begin(), latents.end(), slots.begin());
            auto time = sigmas[i] * static_cast<float>(settings_.train_steps);
            auto predict = [&](const std::vector<float>& prompt, std::int32_t length) {
                TensorMap inputs{
                    {"latents", Tensor{slots.data(), latent_shape, DType::kFloat32}},
                    {"text_hidden",
                     Tensor{const_cast<float*>(prompt.data()), text_shape, DType::kFloat32}},
                    {"text_length", Tensor{&length, {1}, DType::kInt32}},
                    {"timestep", Tensor{&time, {1}, DType::kFloat32}},
                };
                return output(module->forward(inputs), "velocity", count);
            };
            auto velocity = predict(hidden.first, prompt_len);
            if (guidance > 1.0)
                guide(velocity, predict(hidden.second, negative_len), settings_.latent_spatial(),
                      guidance);
            euler(latents, velocity, sigmas[i], sigmas[i + 1]);
        }
    }

    ImageResult decode(std::vector<float>& latents) {
        auto module = load("vae_decoder.plan");
        const auto latent_spatial = settings_.latent_spatial();
        const std::vector<std::int64_t> latent_shape{1, settings_.channels, settings_.latent_h(),
                                                     settings_.latent_w()};
        const std::vector<std::int64_t> image_shape{1, 3, settings_.height, settings_.width};
        require_tensor(*module, true, "latents", latent_shape, DType::kFloat32);
        require_tensor(*module, false, "image", image_shape, DType::kFloat32);
        for (std::size_t i = 0; i < latents.size(); ++i) {
            const auto c = i / latent_spatial;
            latents[i] = bf16(bf16(latents[i] * settings_.stds[c]) + settings_.means[c]);
        }
        const TensorMap inputs{{"latents", Tensor{latents.data(), latent_shape, DType::kFloat32}}};
        const auto spatial = static_cast<std::size_t>(settings_.height) * settings_.width;
        const auto chw = output(module->forward(inputs), "image", 3 * spatial);
        ImageResult result;
        result.height = settings_.height;
        result.width = settings_.width;
        result.pixels.resize(3 * spatial);
        for (std::size_t i = 0; i < spatial; ++i)
            for (std::size_t c = 0; c < 3; ++c)
                result.pixels[3 * i + c] =
                    std::clamp(chw[c * spatial + i] * 0.5F + 0.5F, 0.0F, 1.0F);
        return result;
    }

    BundleReader reader_;
    IBackend& backend_;
    Settings settings_;
    std::unique_ptr<ITokenizer> tokenizer_;
    std::mutex mutex_;
};

} // namespace
} // namespace trtmc::joyimage

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("joyimage does not support --kv-cache-size");
    return new trtmc::joyimage::Pipeline(context);
}
