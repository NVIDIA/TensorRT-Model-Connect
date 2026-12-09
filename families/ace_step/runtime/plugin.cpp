/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/ace_step/runtime/sampling.h"
#include "families/ace_step/runtime/tokenizer.h"
#include "trtmc/internal/audio.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"
#include "trtmc/runtime/trt_module.h"

#include <chrono>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>

namespace trtmc::ace_step {
using namespace trtmc::internal;

constexpr int32_t kLatentFrames = 750;
constexpr int32_t kAcousticChannels = 64;
constexpr int32_t kPcmFrames = kLatentFrames * 1920;
constexpr int32_t kMaxCaptionTokens = 256;
constexpr int32_t kVocabulary = 151669;
constexpr int32_t kConditionWidth = 2048;
constexpr ConfigField kConfig[] = {
    {"seed", ConfigKind::I64, ConfigValue{std::int64_t{0}}, "Nonnegative noise seed."},
};

class Pipeline final : public IModel, public ITextToAudio {
  public:
    Pipeline(std::unique_ptr<ITrtModule> condition, std::unique_ptr<ITrtModule> flow,
             std::unique_ptr<ITrtModule> decoder, std::unique_ptr<ITokenizer> tokenizer,
             int32_t lyric_tokens, int32_t pad_token)
        : condition_(std::move(condition)), flow_(std::move(flow)), decoder_(std::move(decoder)),
          tokenizer_(std::move(tokenizer)), lyric_tokens_(lyric_tokens), pad_token_(pad_token) {
        if (lyric_tokens_ < 1 || lyric_tokens_ > 64 || pad_token_ < 0 ||
            pad_token_ != tokenizer_->id_for_token("<|endoftext|>"))
            throw std::runtime_error("Invalid ACE-Step prompt configuration");
        const std::vector<int64_t> latent_shape{1, kLatentFrames, kAcousticChannels};
        if (condition_->tensor_shape("prompt_ids") != std::vector<int64_t>{1, kMaxCaptionTokens} ||
            flow_->tensor_shape("condition") !=
                std::vector<int64_t>{1, lyric_tokens_ + 1 + kMaxCaptionTokens, kConditionWidth} ||
            flow_->tensor_shape("latents") != latent_shape ||
            decoder_->tensor_shape("latents") != latent_shape)
            throw std::runtime_error("ACE-Step engine inputs disagree with the bundle contract");
    }

    const char* task() const noexcept override { return "text_to_audio"; }
    std::vector<TaskInstance> task_bindings() override {
        return {bind<ITextToAudio>(*this, kConfig)};
    }

    internal::AudioResult run(const TextToAudioRequest& request, ConfigView config) override {
        validate_config(kConfig, config);
        const auto seed = *config_get<std::int64_t>(config, kConfig, "seed");
        if (seed < 0)
            throw ConfigError("ACE-Step seed must be nonnegative");

        const auto started = std::chrono::steady_clock::now();
        auto ids = tokenizer_->encode(format_caption(request.prompt), kMaxCaptionTokens - 1);
        ids.push_back(pad_token_);
        const auto prompt_length = ids.size();
        ids.resize(kMaxCaptionTokens, pad_token_);
        const int32_t condition_length = lyric_tokens_ + 1 + kMaxCaptionTokens;
        std::vector<float> mask(condition_length, -1e30F);
        std::fill_n(mask.begin(), lyric_tokens_ + 1 + prompt_length, 0.0F);
        auto latents = sample_latents(seed, kLatentFrames * kAcousticChannels);

        const std::lock_guard lock(mutex_);
        auto encoded = condition_->forward({
            {"prompt_ids", {ids.data(), {1, kMaxCaptionTokens}, DType::kInt32}},
        });
        const auto& condition = encoded.at("condition");
        check_output(condition, static_cast<std::size_t>(condition_length) * kConditionWidth);
        constexpr auto sigmas = turbo_sigmas();
        for (std::size_t step = 0; step + 1 < sigmas.size(); ++step) {
            float sigma = sigmas[step];
            float delta = sigmas[step + 1] - sigma;
            const auto result = flow_->forward({
                {"latents",
                 {latents.data(), {1, kLatentFrames, kAcousticChannels}, DType::kFloat32}},
                {"condition", condition},
                {"condition_mask", {mask.data(), {1, 1, 1, 1, condition_length}, DType::kFloat32}},
                {"sigma", {&sigma, {1, 1}, DType::kFloat32}},
                {"delta", {&delta, {1, 1, 1}, DType::kFloat32}},
            });
            const auto& next = result.at("next_latents");
            check_output(next, latents.size());
            std::copy_n(static_cast<const float*>(next.data), latents.size(), latents.begin());
        }

        const auto decoded = decoder_->forward({
            {"latents", {latents.data(), {1, kLatentFrames, kAcousticChannels}, DType::kFloat32}},
        });
        const auto& waveform = decoded.at("pcm");
        check_output(waveform, 2 * kPcmFrames);
        internal::AudioResult output;
        output.samples = normalize_stereo(static_cast<const float*>(waveform.data), kPcmFrames);
        output.channels = 2;
        output.sample_rate = 48000;
        output.inference_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started)
                .count();
        return output;
    }

  private:
    template <class Tensor>
    static void check_output(const Tensor& tensor, std::size_t count) {
        if (tensor.dtype != DType::kFloat32 || tensor.numel() != count || tensor.data == nullptr)
            throw std::runtime_error("ACE-Step engine returned an invalid output tensor");
    }

    std::unique_ptr<ITrtModule> condition_, flow_, decoder_;
    std::unique_ptr<ITokenizer> tokenizer_;
    int32_t lyric_tokens_, pad_token_;
    std::mutex mutex_;
};

} // namespace trtmc::ace_step

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    using namespace trtmc;
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("ace_step does not support --kv-cache-size");
    if (context.reader.info().task != "text_to_audio")
        throw std::invalid_argument("ACE-Step implements text_to_audio only");
    const auto require = [&](const char* name) {
        const auto* section = context.reader.find_section(name);
        if (section == nullptr || section->length == 0)
            throw std::runtime_error(std::string("Missing ACE-Step bundle section: ") + name);
        return context.reader.read_section(name);
    };
    const auto runtime = require("runtime.json");
    const auto config = nlohmann::json::parse(runtime.begin(), runtime.end());
    const auto token_data = require("tokenizer.json");
    auto tokenizer =
        ace_step::CreateBpeTokenizer(token_data.data(), token_data.size(), ace_step::kVocabulary);
    const auto load = [&](const char* name) {
        const auto plan = require(name);
        ModuleCreateOptions options{};
        auto module = context.backend.create_module(plan.data(), plan.size(), options);
        if (!module || !module->ok())
            throw std::runtime_error(std::string("Cannot load ACE-Step engine: ") + name);
        module->set_timing_label(name);
        return module;
    };
    return new ace_step::Pipeline(load("conditioner.plan"), load("flow.plan"), load("decoder.plan"),
                                  std::move(tokenizer), config.at("lyric_tokens"),
                                  config.at("pad_token"));
}
