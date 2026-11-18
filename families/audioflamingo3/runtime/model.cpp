/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/audioflamingo3/runtime/model.h"

#include "families/audioflamingo3/runtime/audio_frontend.h"
#include "families/audioflamingo3/runtime/decoder.h"
#include "families/audioflamingo3/runtime/prompt.h"
#include "families/audioflamingo3/runtime/tokenizer.h"
#include "trtmc/internal/language.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstring>
#include <cuda_runtime_api.h>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <variant>
#include <vector>

namespace trtmc::audioflamingo3 {
namespace {

namespace api = trtmc::internal;
using Json = nlohmann::json;

struct RuntimeConfig {
    DecoderGeometry decoder;
    int32_t audio_rows_per_window{0};
    int32_t audio_token_id{-1};
    std::vector<int32_t> eos_token_ids;
    int32_t default_max_new_tokens{0};
    AudioFrontendConfig audio;
    PromptTokens tokens;
    std::string default_system_prompt;
};

std::vector<char> require_section(const BundleReader& bundle, std::string_view name) {
    const auto* section = bundle.find_section(name);
    if (section == nullptr || section->length == 0)
        throw std::runtime_error("Audio Flamingo 3 bundle section is missing or empty: " +
                                 std::string(name));
    return bundle.read_section(name);
}

int32_t json_int32(const Json& value) {
    if (!value.is_number_integer() ||
        (value.is_number_unsigned() && value.get<uint64_t>() > INT32_MAX))
        throw std::runtime_error("expected a 32-bit JSON integer");
    const auto number = value.get<int64_t>();
    if (number < INT32_MIN || number > INT32_MAX)
        throw std::runtime_error("expected a 32-bit JSON integer");
    return static_cast<int32_t>(number);
}

template <typename T>
T field(const Json& object, const char* name) {
    if (!object.is_object() || !object.contains(name))
        throw std::runtime_error(std::string("Audio Flamingo 3 runtime.json is missing ") + name);
    try {
        const auto& value = object.at(name);
        if constexpr (std::is_same_v<T, int32_t>) {
            return json_int32(value);
        } else if constexpr (std::is_same_v<T, std::vector<int32_t>>) {
            if (!value.is_array())
                throw std::runtime_error("expected an array of JSON integers");
            std::vector<int32_t> integers;
            for (const auto& item : value)
                integers.push_back(json_int32(item));
            return integers;
        } else {
            return value.get<T>();
        }
    } catch (const Json::exception&) {
        throw std::runtime_error(std::string("Audio Flamingo 3 runtime.json has an invalid ") +
                                 name);
    }
}

void expect_keys(const Json& object, std::initializer_list<const char*> names, const char* what) {
    if (!object.is_object() || object.size() != names.size())
        throw std::runtime_error(std::string("Audio Flamingo 3 runtime.json has an unexpected ") +
                                 what + " field set");
    for (const auto* name : names)
        if (!object.contains(name))
            throw std::runtime_error(std::string("Audio Flamingo 3 runtime.json ") + what +
                                     " is missing " + name);
}

RuntimeConfig parse_runtime(const BundleReader& bundle) {
    const auto bytes = require_section(bundle, "runtime.json");
    if (std::find(bytes.begin(), bytes.end(), '\0') != bytes.end())
        throw std::runtime_error("Audio Flamingo 3 runtime.json contains a NUL byte");
    Json json;
    try {
        json = Json::parse(bytes.begin(), bytes.end());
    } catch (const Json::exception& error) {
        throw std::runtime_error(std::string("Audio Flamingo 3 invalid runtime.json: ") +
                                 error.what());
    }
    expect_keys(json,
                {"schema_version", "precision", "hidden_size", "vocab_size", "num_layers", "kv_dim",
                 "max_cache_length", "prefill_chunk", "audio_rows_per_window", "audio_token_id",
                 "eos_token_ids", "default_max_new_tokens", "audio", "tokens",
                 "default_system_prompt"},
                "top-level");
    if (field<int32_t>(json, "schema_version") != 1)
        throw std::runtime_error("Unsupported Audio Flamingo 3 runtime.json schema");
    RuntimeConfig c;
    const auto precision = field<std::string>(json, "precision");
    if (precision != "bf16" && precision != "fp32")
        throw std::runtime_error("Audio Flamingo 3 runtime.json has an invalid precision");
    auto& d = c.decoder;
    d.dtype = precision == "bf16" ? DType::kBFloat16 : DType::kFloat32;
    d.hidden_size = field<int32_t>(json, "hidden_size");
    d.vocab_size = field<int32_t>(json, "vocab_size");
    d.num_layers = field<int32_t>(json, "num_layers");
    d.kv_dim = field<int32_t>(json, "kv_dim");
    d.max_cache_length = field<int32_t>(json, "max_cache_length");
    d.prefill_chunk = field<int32_t>(json, "prefill_chunk");
    c.audio_rows_per_window = field<int32_t>(json, "audio_rows_per_window");
    c.audio_token_id = field<int32_t>(json, "audio_token_id");
    c.eos_token_ids = field<std::vector<int32_t>>(json, "eos_token_ids");
    c.default_max_new_tokens = field<int32_t>(json, "default_max_new_tokens");
    c.default_system_prompt = field<std::string>(json, "default_system_prompt");
    const auto invalid_token = [&](int32_t id) { return id < 0 || id >= d.vocab_size; };
    if (c.eos_token_ids.empty() || invalid_token(c.audio_token_id) ||
        std::any_of(c.eos_token_ids.begin(), c.eos_token_ids.end(), invalid_token) ||
        c.default_max_new_tokens <= 0 || c.audio_rows_per_window <= 0)
        throw std::runtime_error("Audio Flamingo 3 runtime.json has invalid token metadata");

    const auto& audio = json.at("audio");
    expect_keys(audio,
                {"sampling_rate", "n_fft", "hop_length", "num_mel_bins", "window_samples",
                 "window_frames", "max_windows"},
                "audio");
    auto& a = c.audio;
    a.sampling_rate = field<int32_t>(audio, "sampling_rate");
    a.n_fft = field<int32_t>(audio, "n_fft");
    a.hop_length = field<int32_t>(audio, "hop_length");
    a.num_mel_bins = field<int32_t>(audio, "num_mel_bins");
    a.window_samples = field<int32_t>(audio, "window_samples");
    a.window_frames = field<int32_t>(audio, "window_frames");
    a.max_windows = field<int32_t>(audio, "max_windows");

    const auto& tokens = json.at("tokens");
    expect_keys(tokens, {"audio", "message_start", "message_end"}, "tokens");
    c.tokens.audio = field<std::string>(tokens, "audio");
    c.tokens.message_start = field<std::string>(tokens, "message_start");
    c.tokens.message_end = field<std::string>(tokens, "message_end");
    return c;
}

std::vector<float> load_mel_filters(const BundleReader& bundle, const AudioFrontendConfig& audio) {
    if (audio.n_fft <= 0 || audio.num_mel_bins <= 0)
        throw std::runtime_error("Audio Flamingo 3 mel filter bank has invalid dimensions");
    const auto bytes = require_section(bundle, "mel_filters.bin");
    const auto expected = static_cast<std::size_t>(audio.n_fft / 2 + 1) *
                          static_cast<std::size_t>(audio.num_mel_bins);
    if (bytes.size() != expected * sizeof(float))
        throw std::runtime_error("Audio Flamingo 3 mel filter bank has an unexpected size");
    std::vector<float> filters(expected);
    std::memcpy(filters.data(), bytes.data(), bytes.size());
    if (!std::all_of(filters.begin(), filters.end(),
                     [](float value) { return std::isfinite(value); }))
        throw std::runtime_error("Audio Flamingo 3 mel filter bank contains non-finite values");
    return filters;
}

std::shared_ptr<ITokenizer> load_tokenizer(const BundleReader& bundle, const RuntimeConfig& c) {
    const auto data = require_section(bundle, "tokenizer.json");
    std::shared_ptr<ITokenizer> tokenizer = CreateBpeTokenizer(data.data(), data.size(), false);
    if (!tokenizer)
        throw std::runtime_error("Audio Flamingo 3 tokenizer construction failed");
    if (tokenizer->id_for_token(c.tokens.audio) != c.audio_token_id)
        throw std::runtime_error("Audio Flamingo 3 tokenizer disagrees with the audio token id");
    for (const auto* spelling : {&c.tokens.message_start, &c.tokens.message_end})
        if (tokenizer->id_for_token(*spelling) < 0)
            throw std::runtime_error("Audio Flamingo 3 tokenizer lacks the special token " +
                                     *spelling);
    return tokenizer;
}

Span<const api::ConfigField> config_fields() {
    static const std::vector<api::ConfigField> fields{
        {"max_new_tokens", api::ConfigKind::I64, std::nullopt,
         "Generated token budget; default min(runtime default, remaining sequence capacity)"},
        {"temperature", api::ConfigKind::F64, 1.0, "Sampling temperature"},
        {"top_k", api::ConfigKind::I64, int64_t{1}, "Top-k sampling; 1 selects greedy decoding"},
        {"top_p", api::ConfigKind::F64, 1.0, "Nucleus sampling probability"},
        {"seed", api::ConfigKind::I64, int64_t{-1}, "Sampling seed; -1 leaves it unspecified"},
    };
    return {fields.data(), fields.size()};
}

void check_cuda(cudaError_t status, const char* what) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("Audio Flamingo 3: ") + what + ": " +
                                 cudaGetErrorString(status));
}

// The audio engine: one window of FP32 log-mel features to projected audio rows.
class AudioEncoder {
  public:
    AudioEncoder(std::unique_ptr<ITrtModule> engine, const RuntimeConfig& config)
        : engine_(std::move(engine)), frontend_(config.audio), hidden_(config.decoder.hidden_size),
          rows_per_window_(config.audio_rows_per_window), dtype_(config.decoder.dtype) {
        if (!engine_ || !engine_->ok())
            throw std::runtime_error("Audio Flamingo 3 failed to load the audio engine");
        const auto expect = [&](const std::string& name, const std::vector<int64_t>& shape,
                                DType dtype) {
            if ((!engine_->has_input(name) && !engine_->has_output(name)) ||
                engine_->tensor_shape(name) != shape || engine_->tensor_dtype(name) != dtype)
                throw std::runtime_error(
                    "Audio Flamingo 3 audio engine disagrees with runtime.json at " + name);
        };
        expect("input_features", {1, frontend_.num_mel_bins, frontend_.window_frames},
               DType::kFloat32);
        expect("frame_count", {1}, DType::kInt32);
        expect("audio_embeds", {1, rows_per_window_, hidden_}, dtype_);
        if (rows_per_window_ != audio_rows(frontend_.window_frames))
            throw std::runtime_error(
                "Audio Flamingo 3 audio engine rows disagree with the window geometry");
    }

    const AudioFrontendConfig& frontend() const { return frontend_; }

    // Encodes every window and gathers their valid rows into `rows` ([total, hidden] in the build
    // precision).
    int64_t encode(const float* samples, const std::vector<WindowSpan>& windows,
                   DeviceTensor& rows) {
        int64_t total = 0;
        for (const auto& window : windows)
            total += audio_rows(valid_frames(window.length, frontend_));
        const std::size_t row_bytes = static_cast<std::size_t>(hidden_) * dtype_size(dtype_);
        if (total > 0 &&
            (!rows.ok() || rows.nbytes() < row_bytes * static_cast<std::size_t>(total))) {
            rows = DeviceTensor({total, hidden_}, dtype_, engine_->stream());
            if (!rows.ok())
                throw std::runtime_error("Audio Flamingo 3 audio row allocation failed");
        }
        int64_t offset = 0;
        for (const auto& window : windows) {
            int32_t frames = valid_frames(window.length, frontend_);
            const int32_t count = audio_rows(frames);
            if (count == 0)
                continue;
            auto features = log_mel(samples + window.offset, window.length, frontend_);
            TensorMap inputs;
            inputs["input_features"] = Tensor{features.data(),
                                              {1, frontend_.num_mel_bins, frontend_.window_frames},
                                              DType::kFloat32};
            inputs["frame_count"] = Tensor{&frames, {1}, DType::kInt32};
            try {
                engine_->forward_async(inputs);
                const void* output = engine_->device_ptr("audio_embeds");
                if (output == nullptr)
                    throw std::runtime_error(
                        "Audio Flamingo 3 audio engine has no audio_embeds output");
                check_cuda(cudaMemcpyAsync(static_cast<uint8_t*>(rows.data()) +
                                               row_bytes * static_cast<std::size_t>(offset),
                                           output, row_bytes * static_cast<std::size_t>(count),
                                           cudaMemcpyDeviceToDevice, engine_->stream()),
                           "audio row copy");
                // The features buffer is reused by the next window; finish this window first.
                check_cuda(cudaStreamSynchronize(engine_->stream()), "audio window");
            } catch (...) {
                // Host inputs must outlive any copy enqueued before the failure.
                cudaStreamSynchronize(engine_->stream());
                throw;
            }
            offset += count;
        }
        return total;
    }

  private:
    std::unique_ptr<ITrtModule> engine_;
    AudioFrontendConfig frontend_;
    int32_t hidden_;
    int32_t rows_per_window_;
    DType dtype_;
};

BackendDualProfileModules load_decoder(IBackend& backend, const BundleReader& bundle) {
    const auto plan = require_section(bundle, "decoder.plan");
    auto modules = backend.create_dual_profile_modules(plan.data(), plan.size(), {});
    if (!modules.prefill || !modules.prefill->ok() || !modules.decode || !modules.decode->ok())
        throw std::runtime_error("Audio Flamingo 3 failed to load the decoder engine profiles");
    modules.prefill->set_timing_label("audioflamingo3 prefill");
    modules.decode->set_timing_label("audioflamingo3 decode");
    return modules;
}

std::unique_ptr<ITrtModule> load_audio_engine(IBackend& backend, const BundleReader& bundle,
                                              cudaStream_t stream) {
    const auto plan = require_section(bundle, "audio.plan");
    ModuleCreateOptions options;
    options.stream = stream; // one stream for the audio rows and the decoder that reads them
    auto engine = backend.create_module(plan.data(), plan.size(), options);
    if (engine)
        engine->set_timing_label("audioflamingo3 audio");
    return engine;
}

class AudioFlamingo3Model final : public api::IModel, public trtmc::internal::IAudioTextToText {
  public:
    explicit AudioFlamingo3Model(const FamilyContext& context)
        : config_(load_config(context.reader)), tokenizer_(load_tokenizer(context.reader, config_)),
          decoder_(load_decoder(context.backend, context.reader), config_.decoder,
                   config_.eos_token_ids),
          audio_(load_audio_engine(context.backend, context.reader, decoder_.stream()), config_) {
        if (context.reader.info().task != api::IAudioTextToText::kTask)
            throw std::runtime_error("Audio Flamingo 3 bundle task must be audio_text_to_text");
    }

    const char* task() const noexcept override { return api::IAudioTextToText::kTask.data(); }
    std::vector<api::TaskInstance> task_bindings() override {
        return {api::bind<api::IAudioTextToText>(*this, config_fields())};
    }

    TextResult run(const api::AudioTextToTextRequest& request, api::ConfigView supplied) override {
        const auto fields = config_fields();
        api::validate_config(fields, supplied);
        SamplingOptions sampling;
        sampling.temperature = *api::config_get<double>(supplied, fields, "temperature");
        sampling.top_k = *api::config_get<int64_t>(supplied, fields, "top_k");
        sampling.top_p = *api::config_get<double>(supplied, fields, "top_p");
        sampling.seed = *api::config_get<int64_t>(supplied, fields, "seed");
        if (!std::isfinite(sampling.temperature) || sampling.temperature < 0.0 ||
            sampling.top_k < 0 || !std::isfinite(sampling.top_p) || sampling.top_p < 0.0 ||
            sampling.top_p > 1.0)
            throw std::invalid_argument("Audio Flamingo 3 sampling options are out of range");
        const auto requested = api::config_get<int64_t>(supplied, fields, "max_new_tokens");

        std::lock_guard<std::mutex> lock(mutex_);
        const auto setup_start = std::chrono::steady_clock::now();
        std::vector<PromptMessage> messages;
        const api::AudioView* audio = nullptr;
        for (const auto& message : request.messages) {
            PromptMessage item{role(message.role), false, {}};
            if (message.parts.empty())
                throw std::invalid_argument("Audio Flamingo 3 messages must have content");
            for (const auto& part : message.parts) {
                std::visit(
                    [&](const auto& value) {
                        using T = std::decay_t<decltype(value)>;
                        if constexpr (std::is_same_v<T, api::TextPartView>) {
                            if (value.text.find(config_.tokens.audio) != std::string_view::npos)
                                throw std::invalid_argument(
                                    "Audio Flamingo 3 text must not contain the audio "
                                    "placeholder " +
                                    config_.tokens.audio);
                            item.text += value.text;
                        } else {
                            if (item.role != PromptRole::User)
                                throw std::invalid_argument(
                                    "Audio Flamingo 3 accepts audio in user messages only");
                            if (audio != nullptr)
                                throw std::invalid_argument(
                                    "Audio Flamingo 3 accepts one audio clip per request");
                            audio = &value;
                            item.audio = true;
                        }
                    },
                    part);
            }
            messages.push_back(std::move(item));
        }
        if (audio == nullptr)
            throw std::invalid_argument("Audio Flamingo 3 requests need one audio clip");
        const auto& frontend = audio_.frontend();
        if (audio->channels != 1 ||
            audio->sample_rate.value_or(static_cast<uint32_t>(frontend.sampling_rate)) !=
                static_cast<uint32_t>(frontend.sampling_rate))
            throw std::invalid_argument("Audio Flamingo 3 audio must be mono at " +
                                        std::to_string(frontend.sampling_rate) +
                                        " Hz (the checkpoint processor does not resample)");
        if (audio->samples.data() == nullptr || audio->samples.size() == 0)
            throw std::invalid_argument("Audio Flamingo 3 audio must have samples");
        for (std::size_t i = 0; i < audio->samples.size(); ++i)
            if (!std::isfinite(audio->samples.data()[i]))
                throw std::invalid_argument("Audio Flamingo 3 audio samples must be finite");

        // Windows of the first max_windows * 30 s, as the processor keeps; their row count is the
        // placeholder count.
        const auto windows = split_windows(audio->samples.size(), frontend);
        int64_t audio_count = 0;
        for (const auto& window : windows)
            audio_count += audio_rows(valid_frames(window.length, frontend));
        const auto rendered = render_chat(messages, config_.default_system_prompt, config_.tokens);
        DecoderPrompt prompt;
        if (audio_count == 0) {
            prompt.token_ids = tokenizer_->encode(rendered.before + rendered.after);
        } else {
            prompt.token_ids = tokenizer_->encode(rendered.before);
            prompt.token_ids.insert(prompt.token_ids.end(), static_cast<std::size_t>(audio_count),
                                    config_.audio_token_id);
            const auto after = tokenizer_->encode(rendered.after);
            prompt.token_ids.insert(prompt.token_ids.end(), after.begin(), after.end());
        }
        prompt.use_audio.assign(prompt.token_ids.size(), 0);
        if (audio_count > 0) {
            const auto first = std::find(prompt.token_ids.begin(), prompt.token_ids.end(),
                                         config_.audio_token_id) -
                               prompt.token_ids.begin();
            std::fill_n(prompt.use_audio.begin() + first, static_cast<std::size_t>(audio_count), 1);
        }

        // The prompt length is known before any audio is encoded: a request that cannot fit is
        // refused here.
        const auto capacity = static_cast<int64_t>(config_.decoder.max_cache_length) + 1 -
                              static_cast<int64_t>(prompt.token_ids.size());
        const int64_t budget = requested ? *requested
                                         : std::min<int64_t>(config_.default_max_new_tokens,
                                                             std::max<int64_t>(capacity, 1));
        if (budget <= 0 || budget > INT32_MAX)
            throw std::invalid_argument("Audio Flamingo 3 max_new_tokens must be positive");
        if (budget > capacity)
            throw std::invalid_argument("Audio Flamingo 3 prompt (" +
                                        std::to_string(prompt.token_ids.size()) +
                                        " tokens) plus max_new_tokens (" + std::to_string(budget) +
                                        ") exceeds the bundle's sequence capacity (" +
                                        std::to_string(config_.decoder.max_cache_length) +
                                        "); rebuild with a larger max_sequence_length");

        prompt.audio_row_count = audio_.encode(audio->samples.data(), windows, audio_rows_);
        prompt.audio_rows = audio_rows_.ok() ? audio_rows_.data() : nullptr;
        if (prompt.audio_row_count != audio_count)
            throw std::runtime_error("Audio Flamingo 3 audio placeholders and audio rows disagree");
        const double setup_ms = std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - setup_start)
                                    .count();

        auto output = decoder_.generate(prompt, sampling, static_cast<int32_t>(budget));
        std::vector<int32_t> visible = output.token_ids;
        if (output.stopped)
            visible.pop_back();
        TextResult result{replace_invalid_utf8(tokenizer_->decode(visible)),
                          std::move(output.token_ids), output.prefill_ms, output.decode_ms};
        result.setup_ms = setup_ms;
        return result;
    }

  private:
    static RuntimeConfig load_config(const BundleReader& bundle) {
        auto config = parse_runtime(bundle);
        config.audio.mel_filters = load_mel_filters(bundle, config.audio);
        config.audio.validate();
        return config;
    }

    static PromptRole role(api::MessageRole role) {
        switch (role) {
        case api::MessageRole::System:
            return PromptRole::System;
        case api::MessageRole::User:
            return PromptRole::User;
        case api::MessageRole::Assistant:
            return PromptRole::Assistant;
        default:
            throw std::invalid_argument(
                "Audio Flamingo 3 accepts system, user and assistant messages only");
        }
    }

    RuntimeConfig config_;
    std::shared_ptr<ITokenizer> tokenizer_;
    Decoder decoder_;
    AudioEncoder audio_;
    DeviceTensor audio_rows_;
    std::mutex mutex_;
};

} // namespace

ITask* create_model(const FamilyContext& context) {
    return new AudioFlamingo3Model(context);
}

} // namespace trtmc::audioflamingo3
