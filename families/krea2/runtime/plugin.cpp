/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/krea2/runtime/tokenizer.h"
#include "trtmc/internal/image.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <mutex>
#include <nlohmann/json.hpp>
#include <random>
#include <stdexcept>

namespace trtmc::krea2 {
namespace {

using internal::ITextToImage;
constexpr int32_t kSize = 1024;
constexpr int32_t kLatentSize = 128;
constexpr int32_t kLatentChannels = 16;
constexpr int32_t kImageTokens = 4096;
constexpr int32_t kTextTokens = 512;
constexpr int32_t kPrefixTokens = 34;
constexpr int32_t kTextLayers = 12;
constexpr int32_t kTextWidth = 2560;
constexpr int32_t kTextInput = kTextTokens + kPrefixTokens;
constexpr int32_t kPackedChannels = 64;
constexpr std::size_t kLatentCount = kImageTokens * kPackedChannels;
constexpr auto kBfloat = DType::kBFloat16;

const internal::ConfigField kFields[] = {
    {"seed", internal::ConfigKind::I64, int64_t{0}, "Seed of the Gaussian initial latents"},
    {"num_steps", internal::ConfigKind::I64, int64_t{8}, "Number of distilled Euler steps"},
};

std::uint16_t bfloat(float value) {
    std::uint32_t bits{};
    std::memcpy(&bits, &value, sizeof(bits));
    bits += 0x7fffU + ((bits >> 16) & 1U);
    return static_cast<std::uint16_t>(bits >> 16);
}

float from_bfloat(std::uint16_t value) {
    const std::uint32_t bits = static_cast<std::uint32_t>(value) << 16;
    float result{};
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

std::string read_string(const BundleReader& reader, const char* name) {
    const auto bytes = reader.read_section(name);
    return {bytes.begin(), bytes.end()};
}

std::unique_ptr<ITrtModule> load(const FamilyContext& context, const char* name) {
    const auto bytes = context.reader.read_section(name);
    auto module = context.backend.create_module(bytes.data(), bytes.size(), {});
    if (!module || !module->ok())
        throw std::runtime_error(std::string("Krea 2 could not load ") + name);
    module->set_timing_label(name);
    return module;
}

void require(ITrtModule& module, const char* name, const std::vector<int64_t>& shape, DType dtype,
             bool input) {
    if ((input ? !module.has_input(name) : !module.has_output(name)) ||
        module.tensor_shape(name) != shape || module.tensor_dtype(name) != dtype)
        throw std::runtime_error(std::string("Krea 2 invalid tensor contract for ") + name);
}

std::size_t packed_index(int32_t channel, int32_t row, int32_t column) {
    const auto patch = (row / 2) * (kLatentSize / 2) + column / 2;
    return patch * kPackedChannels + channel * 4 + (row % 2) * 2 + column % 2;
}

class Pipeline final : public internal::IModel, public ITextToImage {
  public:
    explicit Pipeline(const FamilyContext& context)
        : tokenizer_(read_string(context.reader, "tokenizer.json")),
          text_(load(context, "text.plan")), denoiser_(load(context, "denoiser.plan")),
          decoder_(load(context, "image.plan")) {
        const auto json = nlohmann::json::parse(read_string(context.reader, "runtime.json"));
        prefix_ = json.at("prompt_prefix");
        suffix_ = json.at("suffix_ids").get<std::vector<int64_t>>();
        pad_ = json.at("pad_token");
        if (prefix_.empty() || suffix_.size() != 5 || pad_ < 0)
            throw std::invalid_argument("Krea 2 invalid prompt description");
        require(*text_, "tokens", {1, kTextInput}, DType::kInt64, true);
        require(*text_, "positions", {1, kTextInput}, DType::kInt64, true);
        require(*text_, "valid", {1, kTextInput}, DType::kInt32, true);
        require(*text_, "text", {1, kTextTokens, kTextLayers, kTextWidth}, kBfloat, false);
        require(*denoiser_, "text", {1, kTextTokens, kTextLayers, kTextWidth}, kBfloat, true);
        require(*denoiser_, "latent", {1, kImageTokens, kPackedChannels}, kBfloat, true);
        require(*denoiser_, "time", {1}, kBfloat, true);
        require(*denoiser_, "mask", {1, kTextTokens}, DType::kInt32, true);
        load_denoiser_core(context);
        require(*decoder_, "latents", {1, kLatentChannels, 1, kLatentSize, kLatentSize},
                DType::kFloat32, true);
        require(*decoder_, "image", {1, 3, 1, kSize, kSize}, DType::kFloat32, false);
    }

    const char* task() const noexcept override { return kTask.data(); }
    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<ITextToImage>(*this, kFields)};
    }

    ImageResult run(const internal::TextToImageRequest&, internal::ConfigView) override;

  private:
    void load_denoiser_core(const FamilyContext&);
    TensorMap denoise(const TensorMap& inputs);
    std::vector<std::uint16_t> initialize(const internal::TextToImageRequest&, uint64_t seed);
    ImageResult decode(const std::vector<std::uint16_t>& packed);

    Tokenizer tokenizer_;
    std::unique_ptr<ITrtModule> text_, denoiser_, denoiser_core_, decoder_;
    std::string prefix_;
    std::vector<int64_t> suffix_;
    int64_t pad_;
    std::mutex mutex_;
};

void Pipeline::load_denoiser_core(const FamilyContext& context) {
    const std::vector<int64_t> velocity_shape{1, kImageTokens, kPackedChannels};
    if (!context.reader.find_section("denoiser.core.plan")) {
        require(*denoiser_, "velocity", velocity_shape, kBfloat, false);
        return;
    }

    denoiser_core_ = load(context, "denoiser.core.plan");
    constexpr auto token_count = kTextTokens + kImageTokens;
    const auto hidden_shape = denoiser_->tensor_shape("hidden");
    if (hidden_shape.size() != 3 || hidden_shape[0] != 1 || hidden_shape[1] != token_count ||
        hidden_shape[2] <= 0)
        throw std::runtime_error("Krea 2 invalid denoiser hidden state shape");
    const auto rotary_shape = denoiser_->tensor_shape("cos");
    if (rotary_shape.size() != 2 || rotary_shape[0] != token_count || rotary_shape[1] <= 0)
        throw std::runtime_error("Krea 2 invalid denoiser rotary shape");
    const auto require_handoff = [&](const char* name, const std::vector<int64_t>& shape,
                                     DType type) {
        require(*denoiser_, name, shape, type, false);
        require(*denoiser_core_, name, shape, type, true);
    };
    require_handoff("hidden", hidden_shape, kBfloat);
    require_handoff("time_embedding", {1, 1, hidden_shape[2]}, kBfloat);
    require_handoff("modulation", {1, 1, 6 * hidden_shape[2]}, kBfloat);
    require_handoff("attention_mask", {1, 1, 1, token_count}, DType::kInt32);
    require_handoff("cos", rotary_shape, DType::kFloat32);
    require_handoff("sin", rotary_shape, DType::kFloat32);
    require(*denoiser_core_, "velocity", velocity_shape, kBfloat, false);
}

TensorMap Pipeline::denoise(const TensorMap& inputs) {
    auto result = denoiser_->forward(inputs);
    if (denoiser_core_)
        return denoiser_core_->forward(result);
    return result;
}

std::vector<std::uint16_t> Pipeline::initialize(const internal::TextToImageRequest& request,
                                                uint64_t seed) {
    if (!request.initial_latents.empty() && request.initial_latents.size() != kLatentCount)
        throw std::invalid_argument("Krea 2 expects initial latents with shape [16,128,128]");
    std::mt19937_64 generator(seed);
    std::normal_distribution<float> normal;
    std::vector<std::uint16_t> result(kLatentCount);
    std::size_t index = 0;
    for (int32_t channel = 0; channel < kLatentChannels; ++channel)
        for (int32_t row = 0; row < kLatentSize; ++row)
            for (int32_t col = 0; col < kLatentSize; ++col, ++index) {
                const float value = request.initial_latents.empty()
                                        ? normal(generator)
                                        : request.initial_latents[index];
                if (!std::isfinite(value) || !std::isfinite(from_bfloat(bfloat(value))))
                    throw std::invalid_argument(
                        "Krea 2 initial latents must be finite BF16 values");
                result[packed_index(channel, row, col)] = bfloat(value);
            }
    return result;
}

ImageResult Pipeline::decode(const std::vector<std::uint16_t>& packed) {
    std::vector<float> chw(kLatentCount);
    std::size_t index = 0;
    for (int32_t channel = 0; channel < kLatentChannels; ++channel)
        for (int32_t row = 0; row < kLatentSize; ++row)
            for (int32_t col = 0; col < kLatentSize; ++col)
                chw[index++] = from_bfloat(packed[packed_index(channel, row, col)]);
    const auto result = decoder_->forward({
        {"latents",
         {chw.data(), {1, kLatentChannels, 1, kLatentSize, kLatentSize}, DType::kFloat32}},
    });
    const auto* image = static_cast<const float*>(result.at("image").data);
    ImageResult output;
    output.height = kSize;
    output.width = kSize;
    output.channels = 3;
    output.num_frames = 1;
    const auto area = static_cast<std::size_t>(kSize) * kSize;
    output.pixels.resize(area * output.channels);
    for (std::size_t pixel = 0; pixel < area; ++pixel)
        for (std::size_t channel = 0; channel < 3; ++channel) {
            const auto value = image[channel * area + pixel];
            if (!std::isfinite(value))
                throw std::runtime_error("Krea 2 returned nonfinite pixels");
            output.pixels[pixel * 3 + channel] = (std::clamp(value, -1.0F, 1.0F) + 1) / 2;
        }
    return output;
}

ImageResult Pipeline::run(const internal::TextToImageRequest& request,
                          internal::ConfigView options) {
    internal::validate_config(kFields, options);
    const auto steps = internal::config_get<int64_t>(options, kFields, "num_steps").value_or(8);
    const auto seed = internal::config_get<int64_t>(options, kFields, "seed").value_or(0);
    if (steps < 1 || steps > 64 || seed < 0)
        throw internal::ConfigError("Krea 2 requires 1 to 64 steps and a nonnegative seed");

    const auto suffix_start = kTextInput - suffix_.size();
    const auto ids = tokenizer_.encode(prefix_ + std::string(request.prompt), suffix_start);
    const auto count = ids.size();
    std::vector<int64_t> input(kTextInput, pad_), positions(kTextInput);
    std::vector<int32_t> valid(kTextInput, 0);
    std::copy_n(ids.begin(), count, input.begin());
    std::copy(suffix_.begin(), suffix_.end(), input.begin() + suffix_start);
    std::fill_n(valid.begin(), count, 1);
    std::fill(valid.begin() + suffix_start, valid.end(), 1);
    int64_t position = 0;
    for (int32_t index = 0; index < kTextInput; ++index) {
        position += valid[index];
        positions[index] = std::max<int64_t>(0, position - 1);
    }
    auto latents = initialize(request, static_cast<uint64_t>(seed));

    const std::lock_guard lock(mutex_);
    const auto embeddings =
        text_
            ->forward({
                {"tokens", {input.data(), {1, kTextInput}, DType::kInt64}},
                {"positions", {positions.data(), {1, kTextInput}, DType::kInt64}},
                {"valid", {valid.data(), {1, kTextInput}, DType::kInt32}},
            })
            .at("text");
    const auto shift = std::exp(1.15);
    std::vector<float> sigmas(steps + 1, 0);
    for (int64_t index = 0; index < steps; ++index) {
        const auto raw = 1.0 - static_cast<double>(index) / static_cast<double>(steps);
        sigmas[index] = static_cast<float>(shift / (shift + 1 / raw - 1));
    }
    for (int64_t index = 0; index < steps; ++index) {
        auto time = bfloat(sigmas[index]);
        const auto result = denoise({
            {"latent", {latents.data(), {1, kImageTokens, kPackedChannels}, kBfloat}},
            {"text", embeddings},
            {"time", {&time, {1}, kBfloat}},
            {"mask", {valid.data() + kPrefixTokens, {1, kTextTokens}, DType::kInt32}},
        });
        const auto* velocity = static_cast<const std::uint16_t*>(result.at("velocity").data);
        const float delta = sigmas[index + 1] - sigmas[index];
        for (std::size_t i = 0; i < latents.size(); ++i) {
            const auto next = from_bfloat(latents[i]) + delta * from_bfloat(velocity[i]);
            if (!std::isfinite(next))
                throw std::runtime_error("Krea 2 returned nonfinite latent velocities");
            latents[i] = bfloat(next);
        }
    }
    return decode(latents);
}

} // namespace
} // namespace trtmc::krea2

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("krea2 does not support --kv-cache-size");
    if (context.reader.info().family != "krea2" ||
        context.reader.info().task != trtmc::internal::ITextToImage::kTask)
        throw std::invalid_argument("Krea 2 requires its distilled text_to_image bundle");
    return new trtmc::krea2::Pipeline(context);
}
