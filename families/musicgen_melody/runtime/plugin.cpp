/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/musicgen_melody/runtime/tokenizer.h"
#include "trtmc/internal/audio.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"
#include "trtmc/runtime/trt_module.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace trtmc::musicgen_melody {
namespace {

using namespace trtmc::internal;

constexpr ConfigField kFields[] = {
    {"do_sample", ConfigKind::Bool, ConfigValue{true},
     "Sample audio tokens; false selects greedy decoding."},
    {"seed", ConfigKind::I64, ConfigValue{std::int64_t{0}}, "Request-local sampling seed."},
    {"guidance_scale", ConfigKind::F64, ConfigValue{3.0}, "Classifier-free guidance scale."},
    {"top_k", ConfigKind::I64, ConfigValue{std::int64_t{50}},
     "Number of tokens retained for sampling (0 = full vocabulary)."},
    {"temperature", ConfigKind::F64, ConfigValue{1.0}, "Positive sampling temperature."},
};

std::int32_t require_int32(const nlohmann::json& config, const char* key, std::int64_t min_val,
                           std::int64_t max_val) {
    auto it = config.find(key);
    if (it == config.end() || !it->is_number_integer())
        throw std::runtime_error(std::string("Invalid MusicGen Melody runtime.json integer: ") +
                                 key);
    if (it->is_number_unsigned()) {
        const auto u = it->get<std::uint64_t>();
        if ((min_val > 0 && u < static_cast<std::uint64_t>(min_val)) || max_val < 0 ||
            u > static_cast<std::uint64_t>(max_val))
            throw std::runtime_error(std::string("MusicGen Melody runtime.json out of range: ") +
                                     key);
        return static_cast<std::int32_t>(u);
    }
    const auto v = it->get<std::int64_t>();
    if (v < min_val || v > max_val)
        throw std::runtime_error(std::string("MusicGen Melody runtime.json out of range: ") + key);
    return static_cast<std::int32_t>(v);
}

std::uint64_t splitmix64(std::uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

void verify_tensor(const ITrtModule& module, const char* engine_name, const char* tensor_name,
                   bool is_input, DType expected_dtype,
                   const std::vector<int64_t>& expected_shape) {
    const bool present = is_input ? module.has_input(tensor_name) : module.has_output(tensor_name);
    if (!present)
        throw std::runtime_error(std::string("MusicGen Melody ") + engine_name +
                                 " missing tensor: " + tensor_name);
    if (module.tensor_dtype(tensor_name) != expected_dtype)
        throw std::runtime_error(std::string("MusicGen Melody ") + engine_name +
                                 " unexpected dtype for tensor: " + tensor_name);
    if (module.tensor_shape(tensor_name) != expected_shape)
        throw std::runtime_error(std::string("MusicGen Melody ") + engine_name +
                                 " unexpected shape for tensor: " + tensor_name);
}

class Pipeline final : public IModel, public ITextToAudio {
  public:
    Pipeline(std::unique_ptr<ITrtModule> text, std::unique_ptr<ITrtModule> decoder,
             std::unique_ptr<ITrtModule> codec, std::unique_ptr<ITokenizer> tokenizer,
             const nlohmann::json& config)
        : text_(std::move(text)), decoder_(std::move(decoder)), codec_(std::move(codec)),
          tokenizer_(std::move(tokenizer)) {
        if (!config.is_object())
            throw std::runtime_error("MusicGen Melody runtime.json must be a JSON object");
        length_ = require_int32(config, "sequence_length", 11, 1504);
        frames_ = require_int32(config, "audio_frames", 7, 1500);
        text_length_ = require_int32(config, "text_length", 64, 64);
        chroma_length_ = require_int32(config, "chroma_length", 235, 235);
        tail_length_ = require_int32(config, "tail_length", 75, 1568);
        hidden_ = require_int32(config, "hidden_size", 1536, 1536);
        text_vocab_size_ = require_int32(config, "text_vocab_size", 32128, 32128);
        const auto codebooks = require_int32(config, "codebooks", 4, 4);
        vocab_size_ = require_int32(config, "vocab_size", 2048, 2048);
        pad_token_id_ = require_int32(config, "pad_token_id", 2048, 2048);
        sample_rate_ = require_int32(config, "sample_rate", 32000, 32000);
        samples_per_frame_ = require_int32(config, "samples_per_frame", 640, 640);
        if (frames_ != length_ - codebooks || tail_length_ != text_length_ + length_)
            throw std::runtime_error("Inconsistent MusicGen Melody runtime.json dimensions");
        if (tokenizer_->vocab_size() == 0 ||
            tokenizer_->vocab_size() > static_cast<std::size_t>(text_vocab_size_))
            throw std::runtime_error(
                "MusicGen Melody tokenizer vocabulary exceeds text encoder embedding rows");

        verify_tensor(*text_, "text.plan", "input_ids", true, DType::kInt32, {1, text_length_});
        verify_tensor(*text_, "text.plan", "attention_mask", true, DType::kFloat32,
                      {1, 1, 1, text_length_});
        verify_tensor(*text_, "text.plan", "encoder_hidden_states", false, DType::kFloat32,
                      {1, text_length_, hidden_});

        verify_tensor(*decoder_, "decoder.plan", "audio_ids", true, DType::kInt32,
                      {2, 4, tail_length_});
        verify_tensor(*decoder_, "decoder.plan", "text_hidden_states", true, DType::kFloat32,
                      {2, text_length_, hidden_});
        verify_tensor(*decoder_, "decoder.plan", "audio_mask", true, DType::kInt32,
                      {1, tail_length_, 1});
        verify_tensor(*decoder_, "decoder.plan", "position", true, DType::kInt32, {1});
        verify_tensor(*decoder_, "decoder.plan", "logits", false, DType::kFloat32,
                      {2, 4, vocab_size_});

        verify_tensor(*codec_, "codec.plan", "audio_codes", true, DType::kInt32, {4, frames_});
        verify_tensor(*codec_, "codec.plan", "waveform", false, DType::kFloat32,
                      {1, 1, static_cast<int64_t>(frames_) * samples_per_frame_});
    }

    const char* task() const noexcept override { return "text_to_audio"; }
    std::vector<TaskInstance> task_bindings() override {
        return {bind<ITextToAudio>(*this, kFields)};
    }

    internal::AudioResult run(const TextToAudioRequest& request, ConfigView config) override {
        validate_config(kFields, config);
        const bool sample = *config_get<bool>(config, kFields, "do_sample");
        const auto seed = *config_get<std::int64_t>(config, kFields, "seed");
        const auto top_k = *config_get<std::int64_t>(config, kFields, "top_k");
        const double temperature = *config_get<double>(config, kFields, "temperature");
        const double guidance = *config_get<double>(config, kFields, "guidance_scale");
        if (seed < 0 || top_k < 0 || top_k > vocab_size_ || !std::isfinite(temperature) ||
            temperature <= 0.0 || !std::isfinite(guidance) || guidance < 1.0)
            throw ConfigError("MusicGen Melody requires seed >= 0, top_k in [0, 2048], "
                              "temperature > 0, guidance_scale >= 1");

        auto token_ids = tokenizer_->encode_bounded(std::string(request.prompt),
                                                    static_cast<std::size_t>(text_length_));
        if (token_ids.empty() || token_ids.size() > static_cast<std::size_t>(text_length_))
            throw std::invalid_argument(
                "MusicGen Melody prompt must fit in 64 T5 tokens including EOS");
        for (const std::int32_t id : token_ids) {
            if (id < 0 || id >= text_vocab_size_)
                throw std::runtime_error(
                    "MusicGen Melody tokenizer produced out-of-range token ID");
        }
        const auto prompt_len = static_cast<std::int32_t>(token_ids.size());

        std::lock_guard<std::mutex> lock(mutex_);
        const auto started = std::chrono::steady_clock::now();

        std::vector<std::int32_t> input_ids(static_cast<std::size_t>(text_length_), 0);
        std::copy(token_ids.begin(), token_ids.end(), input_ids.begin());
        std::vector<float> mask(static_cast<std::size_t>(text_length_),
                                std::numeric_limits<float>::lowest());
        std::fill_n(mask.begin(), token_ids.size(), 0.0f);

        auto encoded = text_->forward({
            {"input_ids", {input_ids.data(), {1, text_length_}, DType::kInt32}},
            {"attention_mask", {mask.data(), {1, 1, 1, text_length_}, DType::kFloat32}},
        });
        const auto& text_output = encoded.at("encoder_hidden_states");
        if (text_output.dtype != DType::kFloat32 ||
            text_output.numel() != static_cast<std::size_t>(text_length_) * hidden_)
            throw std::runtime_error("Invalid MusicGen Melody text engine output");
        const float* text_data = static_cast<const float*>(text_output.data);
        const std::size_t valid_text_floats =
            static_cast<std::size_t>(prompt_len) * static_cast<std::size_t>(hidden_);
        if (!std::all_of(text_data, text_data + valid_text_floats,
                         [](float v) { return std::isfinite(v); }))
            throw std::runtime_error("MusicGen Melody text engine produced non-finite values");

        // Batch 0 holds conditional text states for [0..prompt_len); positions >= prompt_len
        // and all of batch 1 (unconditional CFG branch) stay zero.
        std::vector<float> text_hidden(static_cast<std::size_t>(2) * text_length_ * hidden_, 0.0f);
        std::copy_n(text_data, valid_text_floats, text_hidden.data());

        // Tail layout: [0..prompt_len) = text, [prompt_len..prompt_len+length_) = audio.
        std::vector<std::int32_t> audio_mask(static_cast<std::size_t>(tail_length_), 0);
        std::fill_n(audio_mask.begin() + prompt_len, length_, 1);

        std::vector<std::int32_t> ids(static_cast<std::size_t>(2) * 4 * tail_length_,
                                      pad_token_id_);
        std::mt19937_64 random(splitmix64(static_cast<std::uint64_t>(seed)));
        std::vector<double> scores(static_cast<std::size_t>(vocab_size_));
        std::vector<std::int32_t> order(static_cast<std::size_t>(vocab_size_));
        std::vector<double> probabilities;
        const int effective_k =
            top_k == 0 ? static_cast<int>(vocab_size_) : static_cast<int>(top_k);

        for (std::int32_t step = 0; step < length_ - 1; ++step) {
            std::int32_t gather_pos = chroma_length_ + prompt_len + step;
            auto outputs = decoder_->forward({
                {"audio_ids", {ids.data(), {2, 4, tail_length_}, DType::kInt32}},
                {"text_hidden_states",
                 {text_hidden.data(), {2, text_length_, hidden_}, DType::kFloat32}},
                {"audio_mask", {audio_mask.data(), {1, tail_length_, 1}, DType::kInt32}},
                {"position", {&gather_pos, {1}, DType::kInt32}},
            });
            const auto& logits_tensor = outputs.at("logits");
            if (logits_tensor.dtype != DType::kFloat32 ||
                logits_tensor.numel() != static_cast<std::size_t>(2) * 4 * vocab_size_)
                throw std::runtime_error("Invalid MusicGen Melody decoder output");
            const float* logits = static_cast<const float*>(logits_tensor.data);
            const std::int32_t next = step + 1;
            for (int cb = 0; cb < 4; ++cb) {
                if (next <= cb || next >= length_ - 4 + 1 + cb)
                    continue;
                for (int tok = 0; tok < vocab_size_; ++tok) {
                    const double cond = static_cast<double>(logits[cb * vocab_size_ + tok]);
                    const double uncond = static_cast<double>(logits[(4 + cb) * vocab_size_ + tok]);
                    if (!std::isfinite(cond) || !std::isfinite(uncond))
                        throw std::runtime_error("MusicGen Melody produced non-finite logits");
                    const double guided = uncond + guidance * (cond - uncond);
                    if (!std::isfinite(guided))
                        throw std::runtime_error(
                            "MusicGen Melody produced non-finite guided logit");
                    scores[static_cast<std::size_t>(tok)] = guided;
                }
                std::int32_t chosen = static_cast<std::int32_t>(
                    std::max_element(scores.begin(), scores.end()) - scores.begin());
                if (sample) {
                    std::iota(order.begin(), order.end(), 0);
                    if (effective_k < vocab_size_) {
                        std::partial_sort(order.begin(), order.begin() + effective_k, order.end(),
                                          [&](std::int32_t a, std::int32_t b) {
                                              const double sa = scores[static_cast<std::size_t>(a)];
                                              const double sb = scores[static_cast<std::size_t>(b)];
                                              return sa == sb ? a < b : sa > sb;
                                          });
                    }
                    const double max_score = scores[static_cast<std::size_t>(chosen)];
                    probabilities.resize(static_cast<std::size_t>(effective_k));
                    double prob_sum = 0.0;
                    for (int i = 0; i < effective_k; ++i) {
                        const double p = std::exp(
                            (scores[static_cast<std::size_t>(order[static_cast<std::size_t>(i)])] -
                             max_score) /
                            temperature);
                        if (!std::isfinite(p) || p < 0.0)
                            throw std::runtime_error("MusicGen Melody sampling probability error");
                        probabilities[static_cast<std::size_t>(i)] = p;
                        prob_sum += p;
                    }
                    if (!std::isfinite(prob_sum) || prob_sum <= 0.0)
                        throw std::runtime_error("MusicGen Melody sampling distribution collapsed");
                    std::discrete_distribution<int> draw(probabilities.begin(),
                                                         probabilities.end());
                    chosen = order[static_cast<std::size_t>(draw(random))];
                }
                const auto slot = static_cast<std::size_t>(prompt_len + next);
                ids[static_cast<std::size_t>(cb) * tail_length_ + slot] = chosen;
                ids[static_cast<std::size_t>(4 + cb) * tail_length_ + slot] = chosen;
            }
        }

        std::vector<std::int32_t> codes(static_cast<std::size_t>(4) * frames_);
        for (int cb = 0; cb < 4; ++cb) {
            const auto src_offset = static_cast<std::size_t>(cb) * tail_length_ +
                                    static_cast<std::size_t>(prompt_len + cb + 1);
            const auto dst_offset = static_cast<std::size_t>(cb) * frames_;
            for (std::int32_t f = 0; f < frames_; ++f) {
                const std::int32_t code = ids[src_offset + static_cast<std::size_t>(f)];
                if (code < 0 || code >= vocab_size_)
                    throw std::runtime_error("MusicGen Melody generated out-of-range audio code");
                codes[dst_offset + static_cast<std::size_t>(f)] = code;
            }
        }

        auto decoded = codec_->forward({
            {"audio_codes", {codes.data(), {4, frames_}, DType::kInt32}},
        });
        const auto& waveform = decoded.at("waveform");
        const std::size_t expected_samples =
            static_cast<std::size_t>(frames_) * static_cast<std::size_t>(samples_per_frame_);
        if (waveform.dtype != DType::kFloat32 || waveform.numel() != expected_samples)
            throw std::runtime_error("MusicGen Melody codec returned wrong waveform shape");
        const float* samples = static_cast<const float*>(waveform.data);
        internal::AudioResult result;
        result.samples.assign(samples, samples + expected_samples);
        if (!std::all_of(result.samples.begin(), result.samples.end(),
                         [](float x) { return std::isfinite(x); }))
            throw std::runtime_error("MusicGen Melody codec returned non-finite PCM");
        result.sample_rate = static_cast<std::uint32_t>(sample_rate_);
        result.channels = 1;
        result.inference_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started)
                .count();
        return result;
    }

  private:
    std::unique_ptr<ITrtModule> text_, decoder_, codec_;
    std::unique_ptr<ITokenizer> tokenizer_;
    std::int32_t length_ = 0;
    std::int32_t frames_ = 0;
    std::int32_t text_length_ = 0;
    std::int32_t chroma_length_ = 0;
    std::int32_t tail_length_ = 0;
    std::int32_t hidden_ = 0;
    std::int32_t text_vocab_size_ = 0;
    std::int32_t vocab_size_ = 0;
    std::int32_t pad_token_id_ = 0;
    std::int32_t sample_rate_ = 0;
    std::int32_t samples_per_frame_ = 0;
    std::mutex mutex_;
};

} // namespace
} // namespace trtmc::musicgen_melody

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    using namespace trtmc;
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("musicgen_melody does not support --kv-cache-size");
    if (context.reader.info().task != "text_to_audio")
        throw std::invalid_argument("MusicGen Melody implements text_to_audio only");
    const auto require = [&](const char* name) {
        const auto* section = context.reader.find_section(name);
        if (section == nullptr || section->length == 0)
            throw std::runtime_error(std::string("Missing MusicGen Melody bundle section: ") +
                                     name);
        return context.reader.read_section(name);
    };
    const auto runtime = require("runtime.json");
    const auto config = nlohmann::json::parse(runtime.begin(), runtime.end());
    const auto tokenizer_json = require("tokenizer.json");
    auto tokenizer =
        musicgen_melody::CreateUnigramTokenizer(tokenizer_json.data(), tokenizer_json.size(), true);
    const auto load = [&](const char* name) {
        const auto plan = require(name);
        ModuleCreateOptions options{};
        auto loaded = context.backend.create_module(plan.data(), plan.size(), options);
        if (!loaded || !loaded->ok())
            throw std::runtime_error(std::string("Cannot load MusicGen Melody engine: ") + name);
        loaded->set_timing_label(name);
        return loaded;
    };
    return new musicgen_melody::Pipeline(load("text.plan"), load("decoder.plan"),
                                         load("codec.plan"), std::move(tokenizer), config);
}
