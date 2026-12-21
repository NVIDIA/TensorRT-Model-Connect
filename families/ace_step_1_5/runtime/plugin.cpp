/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/ace_step_1_5/runtime/sampling.h"
#include "families/ace_step_1_5/runtime/tensor_contract.h"
#include "families/ace_step_1_5/runtime/tokenizer.h"
#include "trtmc/internal/audio.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"
#include "trtmc/runtime/trt_module.h"

#include <chrono>
#include <memory>
#include <mutex>

namespace trtmc::ace_step_1_5 {
using namespace trtmc::internal;

constexpr int32_t kLatentFrames = 750;
constexpr int32_t kAcousticChannels = 64;
constexpr int32_t kPcmFrames = kLatentFrames * 1920;
constexpr int32_t kMaxCaptionTokens = 256;
constexpr int32_t kVocabulary = 151669;
constexpr int32_t kConditionWidth = 2048;
constexpr int32_t kLyricTokens = 11;
constexpr int32_t kPadToken = 151643;
constexpr int32_t kConditionLength = kLyricTokens + 1 + kMaxCaptionTokens;
constexpr ConfigField kConfig[] = {
    {"seed", ConfigKind::I64, ConfigValue{std::int64_t{0}}, "Nonnegative noise seed."},
};

class Pipeline final : public IModel, public ITextToAudio {
  public:
    Pipeline(std::unique_ptr<ITrtModule> condition, std::unique_ptr<ITrtModule> flow,
             std::unique_ptr<ITrtModule> decoder, std::unique_ptr<ITokenizer> tokenizer)
        : condition_(std::move(condition)), flow_(std::move(flow)), decoder_(std::move(decoder)),
          tokenizer_(std::move(tokenizer)) {
        if (tokenizer_->id_for_token("<|endoftext|>") != kPadToken)
            throw std::runtime_error("Invalid ACE-Step 1.5 end-of-text token");

        const auto require_static_inputs = [](const ITrtModule& module, const char* stage) {
            for (const auto& info : module.input_info()) {
                if (module.input_is_dynamic(info.name))
                    throw std::runtime_error(std::string("ACE-Step 1.5 ") + stage +
                                             " engine requires static input: " + info.name);
            }
        };
        require_static_inputs(*condition_, "condition");
        require_static_inputs(*flow_, "flow");
        require_static_inputs(*decoder_, "decoder");

        constexpr auto fp32 = DType::kFloat32;
        const std::vector<int64_t> latents{1, kLatentFrames, kAcousticChannels};
        const std::vector<int64_t> condition_shape{1, kConditionLength, kConditionWidth};
        require_tensors(condition_->input_info(),
                        {
                            {"prompt_ids", {1, kMaxCaptionTokens}, DType::kInt32, true},
                        });
        require_tensors(condition_->output_info(), {
                                                       {"condition", condition_shape, fp32, false},
                                                   });
        require_tensors(flow_->input_info(),
                        {
                            {"latents", latents, fp32, true},
                            {"condition", condition_shape, fp32, true},
                            {"condition_mask", {1, 1, 1, 1, kConditionLength}, fp32, true},
                            {"sigma", {1, 1}, fp32, true},
                            {"delta", {1, 1, 1}, fp32, true},
                        });
        require_tensors(flow_->output_info(), {{"next_latents", latents, fp32, false}});
        require_tensors(decoder_->input_info(), {{"latents", latents, fp32, true}});
        require_tensors(decoder_->output_info(), {{"pcm", {2, kPcmFrames}, fp32, false}});
    }

    const char* task() const noexcept override { return "text_to_audio"; }
    std::vector<TaskInstance> task_bindings() override {
        return {bind<ITextToAudio>(*this, kConfig)};
    }

    internal::AudioResult run(const TextToAudioRequest& request, ConfigView config) override {
        validate_config(kConfig, config);
        const auto seed = *config_get<std::int64_t>(config, kConfig, "seed");
        if (seed < 0)
            throw ConfigError("ACE-Step 1.5 seed must be nonnegative");

        const auto started = std::chrono::steady_clock::now();
        auto caption = prepare_caption_inputs(*tokenizer_, request.prompt, kPadToken,
                                              kMaxCaptionTokens, kLyricTokens + 1);
        auto& ids = caption.prompt_ids;
        auto& mask = caption.condition_mask;
        auto latents = sample_latents(seed, kLatentFrames * kAcousticChannels);

        const std::lock_guard lock(mutex_);
        auto encoded = condition_->forward({
            {"prompt_ids", {ids.data(), {1, kMaxCaptionTokens}, DType::kInt32}},
        });
        const auto& condition = encoded.at("condition");
        check_output(condition, static_cast<std::size_t>(kConditionLength) * kConditionWidth,
                     "condition");
        constexpr auto sigmas = turbo_sigmas();
        for (std::size_t step = 0; step + 1 < sigmas.size(); ++step) {
            float sigma = round_bf16(sigmas[step]);
            float delta = round_bf16(sigmas[step + 1]) - sigma;
            const auto result = flow_->forward({
                {"latents",
                 {latents.data(), {1, kLatentFrames, kAcousticChannels}, DType::kFloat32}},
                {"condition", condition},
                {"condition_mask", {mask.data(), {1, 1, 1, 1, kConditionLength}, DType::kFloat32}},
                {"sigma", {&sigma, {1, 1}, DType::kFloat32}},
                {"delta", {&delta, {1, 1, 1}, DType::kFloat32}},
            });
            const auto& next = result.at("next_latents");
            check_output(next, latents.size(), "next_latents");
            std::copy_n(static_cast<const float*>(next.data), latents.size(), latents.begin());
        }

        const auto decoded = decoder_->forward({
            {"latents", {latents.data(), {1, kLatentFrames, kAcousticChannels}, DType::kFloat32}},
        });
        const auto& waveform = decoded.at("pcm");
        check_output(waveform, 2 * kPcmFrames, "pcm");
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
    static void check_output(const Tensor& tensor, std::size_t count, const char* name) {
        if (tensor.dtype != DType::kFloat32 || tensor.numel() != count || tensor.data == nullptr)
            throw std::runtime_error(
                std::string("ACE-Step 1.5 engine returned an invalid output: ") + name);
        require_finite(static_cast<const float*>(tensor.data), count, name);
    }

    std::unique_ptr<ITrtModule> condition_, flow_, decoder_;
    std::unique_ptr<ITokenizer> tokenizer_;
    std::mutex mutex_;
};

} // namespace trtmc::ace_step_1_5

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    using namespace trtmc;
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("ace_step_1_5 does not support --kv-cache-size");
    if (context.reader.info().task != "text_to_audio")
        throw std::invalid_argument("ACE-Step 1.5 implements text_to_audio only");
    const auto require = [&](const char* name) {
        const auto* section = context.reader.find_section(name);
        if (section == nullptr || section->length == 0)
            throw std::runtime_error(std::string("Missing ACE-Step 1.5 bundle section: ") + name);
        return context.reader.read_section(name);
    };
    const auto token_data = require("tokenizer.json");
    auto tokenizer = ace_step_1_5::CreateBpeTokenizer(token_data.data(), token_data.size(),
                                                      ace_step_1_5::kVocabulary);
    const auto load = [&](const char* name) {
        const auto plan = require(name);
        ModuleCreateOptions options{};
        auto module = context.backend.create_module(plan.data(), plan.size(), options);
        if (!module || !module->ok())
            throw std::runtime_error(std::string("Cannot load ACE-Step 1.5 engine: ") + name);
        module->set_timing_label(name);
        return module;
    };
    return new ace_step_1_5::Pipeline(load("conditioner.plan"), load("flow.plan"),
                                      load("decoder.plan"), std::move(tokenizer));
}
