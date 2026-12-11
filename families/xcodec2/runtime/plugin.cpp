/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "trtmc/internal/audio.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <cmath>
#include <mutex>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace trtmc::xcodec2 {
namespace {
constexpr int64_t kHop = 320;
constexpr int32_t kSampleRate = 16000;
constexpr int32_t kVocabulary = 65536;
constexpr int64_t kMaxFrames = 256;
constexpr auto kTask = "audio_codebook_tokens_to_audio";

class Pipeline final : public internal::IModel, public internal::IAudioCodebookTokensToAudio {
  public:
    Pipeline(std::unique_ptr<ITrtModule> engine, int64_t frames)
        : engine_(std::move(engine)), frames_(frames) {}
    const char* task() const noexcept override { return xcodec2::kTask; }
    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<internal::IAudioCodebookTokensToAudio>(*this)};
    }
    internal::AudioResult run(const internal::AudioCodebookTokensToAudioRequest& request,
                              internal::ConfigView config) override {
        internal::validate_config({}, config);
        const auto& input = request.codes;
        if (input.codebooks != 1 || input.frames != static_cast<uint64_t>(frames_) ||
            input.tokens.size() != static_cast<size_t>(frames_) || !input.tokens.data())
            throw std::invalid_argument(
                "X-Codec2 requires one codebook and the compiled frame count");
        if (!std::all_of(input.tokens.begin(), input.tokens.end(),
                         [](int32_t code) { return code >= 0 && code < kVocabulary; }))
            throw std::invalid_argument("X-Codec2 codec token is outside [0, 65536)");

        Tensor codes;
        codes.data = const_cast<int32_t*>(input.tokens.data());
        codes.dtype = DType::kInt32;
        codes.shape = {1, frames_};
        const std::lock_guard lock(mutex_);
        const auto outputs = engine_->forward({{"codes", codes}});
        const auto result = outputs.find("waveform");
        const auto samples = frames_ * kHop;
        if (result == outputs.end() || result->second.dtype != DType::kFloat32 ||
            result->second.shape != std::vector<int64_t>{1, samples} || !result->second.data)
            throw std::runtime_error("Invalid X-Codec2 waveform output");
        const auto* data = static_cast<const float*>(result->second.data);
        if (!std::all_of(data, data + samples, [](float value) { return std::isfinite(value); }))
            throw std::runtime_error("X-Codec2 returned nonfinite audio");
        internal::AudioResult decoded;
        decoded.samples.assign(data, data + samples);
        decoded.sample_rate = kSampleRate;
        decoded.channels = 1;
        return decoded;
    }

  private:
    std::unique_ptr<ITrtModule> engine_;
    int64_t frames_;
    std::mutex mutex_;
};

std::vector<char> read_section(const BundleReader& reader, const char* name) {
    const auto* section = reader.find_section(name);
    if (!section || !section->length)
        throw std::runtime_error(std::string("X-Codec2 bundle requires ") + name);
    return reader.read_section(name);
}
} // namespace
} // namespace trtmc::xcodec2

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    using namespace trtmc;
    using namespace trtmc::xcodec2;
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("xcodec2 does not support --kv-cache-size");
    if (context.reader.info().task != kTask)
        throw std::invalid_argument("X-Codec2 requires the codebook token decoding Task");
    const auto raw = read_section(context.reader, "runtime.json");
    const auto config = nlohmann::json::parse(raw.begin(), raw.end());
    if (config.at("schema_version") != 1 || !config.at("frames").is_number_integer() ||
        config.at("frames") < 1 || config.at("frames") > kMaxFrames)
        throw std::invalid_argument("Invalid X-Codec2 runtime profile");
    const auto frames = config.at("frames").get<int64_t>();
    const auto plan = read_section(context.reader, "model.plan");
    auto engine = context.backend.create_module(plan.data(), plan.size(), {});
    if (!engine || !engine->ok() || !engine->has_input("codes") ||
        engine->tensor_dtype("codes") != DType::kInt32 ||
        engine->tensor_shape("codes") != std::vector<int64_t>{1, frames})
        throw std::runtime_error("X-Codec2 engine does not match its input profile");
    return new Pipeline(std::move(engine), frames);
}
