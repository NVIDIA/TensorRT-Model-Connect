/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/kandinsky3/runtime/contracts.h"
#include "families/kandinsky3/runtime/sampler.h"
#include "families/kandinsky3/runtime/tokenizer.h"
#include "trtmc/internal/image.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace trtmc::kandinsky3 {
namespace {

constexpr int kContextWidth = 4096;

const std::array<internal::ConfigField, 4> kFields{{
    {"num_steps", internal::ConfigKind::I64, internal::ConfigValue{int64_t{25}},
     "DDPM inference steps (1 to 100)"},
    {"seed", internal::ConfigKind::I64, internal::ConfigValue{int64_t{0}},
     "Seed for initial and per-step Gaussian noise"},
    {"guidance_scale", internal::ConfigKind::F64, internal::ConfigValue{3.0},
     "Classifier-free guidance scale"},
    {"negative_prompt", internal::ConfigKind::String, internal::ConfigValue{std::string_view{}},
     "Optional negative prompt used with classifier-free guidance"},
}};

std::vector<char> require_section(const BundleReader& reader, const char* name) {
    const auto* section = reader.find_section(name);
    if (section == nullptr || section->length == 0)
        throw std::runtime_error(std::string("Missing Kandinsky 3 bundle section: ") + name);
    return reader.read_section(name);
}

std::unique_ptr<ITrtModule> load_engine(const FamilyContext& context, const char* name) {
    auto plan = require_section(context.reader, name);
    auto module = context.backend.create_module(plan.data(), plan.size(), {});
    if (!module || !module->ok())
        throw std::runtime_error(std::string("Cannot load Kandinsky 3 engine: ") + name);
    return module;
}

void require_static_inputs(const ITrtModule& module, std::initializer_list<const char*> names) {
    for (const auto* name : names)
        if (module.input_is_dynamic(name))
            throw std::runtime_error("Unexpected dynamic Kandinsky 3 input: " + std::string(name));
}

void require_context_profile(const ITrtModule& module, const char* name,
                             const std::vector<int64_t>& minimum,
                             const std::vector<int64_t>& maximum) {
    const auto profile = module.profile_idx();
    if (!module.input_is_dynamic(name) || module.optimization_profile_count() != 1 ||
        module.input_profile_shape(name, profile, ProfileShapeSelector::kMin) != minimum ||
        module.input_profile_shape(name, profile, ProfileShapeSelector::kMax) != maximum)
        throw std::runtime_error("Invalid Kandinsky 3 context profile: " + std::string(name));
}

template <typename T>
Tensor view(std::vector<T>& data, std::vector<int64_t> shape, DType dtype) {
    Tensor tensor{data.data(), std::move(shape), dtype};
    if (tensor.numel() != data.size())
        throw std::logic_error("Kandinsky 3 input shape does not match its buffer");
    return tensor;
}

bool is_finite_value(float value) {
    return std::isfinite(value);
}

std::vector<float> read_output(const TensorMap& tensors, const char* name,
                               const std::vector<int64_t>& shape) {
    auto found = tensors.find(name);
    if (found == tensors.end() || !found->second.data || found->second.dtype != DType::kFloat32 ||
        found->second.shape != shape)
        throw std::runtime_error(std::string("Invalid Kandinsky 3 engine output: ") + name);
    const auto* values = static_cast<const float*>(found->second.data);
    auto count = found->second.numel();
    if (!std::all_of(values, values + count, is_finite_value))
        throw std::runtime_error(std::string("Nonfinite Kandinsky 3 engine output: ") + name);
    return {values, values + count};
}

struct Context {
    std::vector<float> values;
    std::vector<int32_t> mask;
};

class Pipeline final : public internal::IModel, public internal::ITextToImage {
  public:
    Pipeline(std::unique_ptr<ITrtModule> encoder, std::unique_ptr<ITrtModule> denoiser,
             std::unique_ptr<ITrtModule> decoder, std::unique_ptr<ITokenizer> tokenizer, int size,
             std::vector<float> alphas)
        : encoder_(std::move(encoder)), denoiser_(std::move(denoiser)),
          decoder_(std::move(decoder)), tokenizer_(std::move(tokenizer)), size_(size),
          alphas_(std::move(alphas)) {}

    const char* task() const noexcept override { return "text_to_image"; }

    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<internal::ITextToImage>(*this, {kFields.data(), kFields.size()})};
    }

    ImageResult run(const internal::TextToImageRequest& request,
                    internal::ConfigView supplied) override {
        const Span<const internal::ConfigField> fields{kFields.data(), kFields.size()};
        internal::validate_config(fields, supplied);
        const auto steps = *internal::config_get<int64_t>(supplied, fields, "num_steps");
        const auto seed = *internal::config_get<int64_t>(supplied, fields, "seed");
        const auto scale = *internal::config_get<double>(supplied, fields, "guidance_scale");
        const auto negative_prompt =
            *internal::config_get<std::string_view>(supplied, fields, "negative_prompt");
        if (steps < 1 || steps > 100 || seed < 0 || seed > std::numeric_limits<uint32_t>::max() ||
            !std::isfinite(scale) || scale < 0.0 || scale > 32.0)
            throw std::invalid_argument("Invalid Kandinsky 3 sampling configuration");

        const auto latent_size = size_ / 8;
        const auto latent_count = static_cast<std::size_t>(4 * latent_size * latent_size);
        auto random = Gaussian(static_cast<uint32_t>(seed));
        std::vector<float> latents(latent_count);
        if (request.initial_latents.size() == 0) {
            std::generate(latents.begin(), latents.end(), [&] { return random.next(); });
        } else {
            if (request.initial_latents.size() != latent_count ||
                !std::all_of(request.initial_latents.begin(), request.initial_latents.end(),
                             is_finite_value))
                throw std::invalid_argument("Invalid Kandinsky 3 initial latents");
            std::copy(request.initial_latents.begin(), request.initial_latents.end(),
                      latents.begin());
        }

        std::lock_guard<std::mutex> lock(mutex_);
        auto positive = encode(request.prompt);
        const auto used = std::count(positive.mask.begin(), positive.mask.end(), 1);
        // Diffusers crops both branches to the positive prompt length plus one
        // padding token, because attention pooling averages that exact span.
        const auto context_length =
            static_cast<int>(std::min<std::ptrdiff_t>(kTokenLimit, used + 1));
        auto crop_context = [context_length](Context& context) {
            context.mask.resize(context_length);
            context.values.resize(context_length * kContextWidth);
        };
        crop_context(positive);
        const bool guided = scale > 1.0;
        Context negative;
        if (guided) {
            if (!internal::config_provided(supplied, "negative_prompt")) {
                negative = {std::vector<float>(positive.values.size()),
                            std::vector<int32_t>(positive.mask.size())};
            } else {
                negative = encode(negative_prompt);
                crop_context(negative);
            }
        }

        const std::vector<int64_t> latent_shape{1, 4, latent_size, latent_size};
        const auto schedule = timesteps(static_cast<int>(steps));
        for (std::size_t i = 0; i < schedule.size(); ++i) {
            const auto t = schedule[i];
            std::vector<int32_t> time{t};
            auto predict = [&](Context& condition) {
                return read_output(
                    denoiser_->forward(
                        {{"latents", view(latents, latent_shape, DType::kFloat32)},
                         {"timestep", view(time, {1}, DType::kInt32)},
                         {"context", view(condition.values, {1, context_length, kContextWidth},
                                          DType::kFloat32)},
                         {"attention_mask",
                          view(condition.mask, {1, context_length}, DType::kInt32)}}),
                    "epsilon", latent_shape);
            };
            auto epsilon = predict(positive);
            if (guided) {
                const auto unconditional = predict(negative);
                for (std::size_t j = 0; j < latent_count; ++j)
                    epsilon[j] =
                        guided_epsilon(epsilon[j], unconditional[j], static_cast<float>(scale));
            }
            const auto previous_alpha = i + 1 < schedule.size() ? alphas_[schedule[i + 1]] : 1.0F;
            const auto update = DdpmStep(alphas_[t], previous_alpha);
            for (std::size_t j = 0; j < latent_count; ++j)
                latents[j] = update.update(latents[j], epsilon[j], random.next());
            if (!std::all_of(latents.begin(), latents.end(), is_finite_value))
                throw std::runtime_error("Nonfinite Kandinsky 3 DDPM state");
        }

        const auto rgb = read_output(
            decoder_->forward({{"latents", view(latents, latent_shape, DType::kFloat32)}}), "image",
            {1, 3, size_, size_});
        ImageResult result;
        result.height = size_;
        result.width = size_;
        result.pixels.resize(rgb.size());
        const int plane = size_ * size_;
        for (int j = 0; j < plane; ++j)
            for (int c = 0; c < 3; ++c)
                result.pixels[3 * j + c] = std::clamp(rgb[c * plane + j] * 0.5F + 0.5F, 0.0F, 1.0F);
        return result;
    }

  private:
    Context encode(std::string_view prompt) {
        auto tokens = tokenize_prompt(*tokenizer_, prompt);
        auto values = read_output(
            encoder_->forward(
                {{"input_ids", view(tokens.ids, {1, kTokenLimit}, DType::kInt32)},
                 {"attention_mask", view(tokens.mask, {1, kTokenLimit}, DType::kInt32)}}),
            "context", {1, kTokenLimit, kContextWidth});
        return {std::move(values), std::move(tokens.mask)};
    }

    std::unique_ptr<ITrtModule> encoder_;
    std::unique_ptr<ITrtModule> denoiser_;
    std::unique_ptr<ITrtModule> decoder_;
    std::unique_ptr<ITokenizer> tokenizer_;
    int size_;
    std::vector<float> alphas_;
    std::mutex mutex_;
};

} // namespace
} // namespace trtmc::kandinsky3

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    using namespace trtmc::kandinsky3;
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("kandinsky3 does not support --kv-cache-size");
    const auto metadata = require_section(context.reader, "runtime.json");
    auto config = parse_runtime({metadata.data(), metadata.size()});
    const int latent_side = config.size / 8;
    const std::vector<int64_t> latent_shape{1, 4, latent_side, latent_side};

    const auto tokenizer_data = require_section(context.reader, "tokenizer.json");
    auto tokenizer =
        CreateUnigramTokenizer(tokenizer_data.data(), tokenizer_data.size(), kVocabularySize);
    if (!tokenizer || tokenizer->id_for_token("<pad>") != 0 || tokenizer->id_for_token("</s>") != 1)
        throw std::runtime_error("Invalid Kandinsky 3 tokenizer");
    auto encoder = load_engine(context, "text.plan");
    check_bindings(encoder->input_info(),
                   {{"input_ids", {1, kTokenLimit}, trtmc::DType::kInt32},
                    {"attention_mask", {1, kTokenLimit}, trtmc::DType::kInt32}},
                   "text encoder inputs");
    require_static_inputs(*encoder, {"input_ids", "attention_mask"});
    check_bindings(encoder->output_info(),
                   {{"context", {1, kTokenLimit, kContextWidth}, trtmc::DType::kFloat32}},
                   "text encoder output");

    auto denoiser = load_engine(context, "unet.plan");
    check_bindings(denoiser->input_info(),
                   {{"latents", latent_shape, trtmc::DType::kFloat32},
                    {"timestep", {1}, trtmc::DType::kInt32},
                    {"context", {1, 32, kContextWidth}, trtmc::DType::kFloat32},
                    {"attention_mask", {1, 32}, trtmc::DType::kInt32}},
                   "UNet inputs");
    require_static_inputs(*denoiser, {"latents", "timestep"});
    require_context_profile(*denoiser, "context", {1, 2, kContextWidth},
                            {1, kTokenLimit, kContextWidth});
    require_context_profile(*denoiser, "attention_mask", {1, 2}, {1, kTokenLimit});
    check_bindings(denoiser->output_info(), {{"epsilon", latent_shape, trtmc::DType::kFloat32}},
                   "UNet output");

    auto decoder = load_engine(context, "movq.plan");
    check_bindings(decoder->input_info(), {{"latents", latent_shape, trtmc::DType::kFloat32}},
                   "MoVQ input");
    require_static_inputs(*decoder, {"latents"});
    check_bindings(decoder->output_info(),
                   {{"image", {1, 3, config.size, config.size}, trtmc::DType::kFloat32}},
                   "MoVQ output");
    return new Pipeline(std::move(encoder), std::move(denoiser), std::move(decoder),
                        std::move(tokenizer), config.size, std::move(config.alphas));
}
