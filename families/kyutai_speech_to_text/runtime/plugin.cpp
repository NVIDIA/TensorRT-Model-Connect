/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "transcript.h"
#include "trtmc/internal/audio.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <unordered_set>

namespace trtmc::kyutai_speech_to_text {
namespace {

using Shape = std::vector<std::int64_t>;
constexpr auto kF32 = DType::kFloat32;
constexpr auto kI32 = DType::kInt32;
const internal::ConfigField fields[] = {
    {"max_new_tokens", internal::ConfigKind::I64, std::nullopt, "Maximum decoder steps"},
};

struct RuntimeConfig {
    int frames;
    std::vector<std::string> pieces;
};

std::vector<char> section(const BundleReader& bundle, const char* name, std::uint64_t limit) {
    const auto* info = bundle.find_section(name);
    if (!info || info->length == 0 || info->length > limit)
        throw std::runtime_error(std::string("Kyutai invalid bundle section ") + name);
    return bundle.read_section(name);
}

RuntimeConfig parse_config(const std::vector<char>& data) {
    if (std::find(data.begin(), data.end(), '\0') != data.end())
        throw std::runtime_error("Kyutai runtime.json contains a raw NUL");
    std::unordered_set<std::string> names;
    const auto config =
        nlohmann::json::parse(data.begin(), data.end(), [&](int depth, auto event, auto& value) {
            if (event == nlohmann::json::parse_event_t::key &&
                (depth != 1 || !names.insert(value.template get<std::string>()).second))
                throw std::runtime_error("Kyutai runtime.json contains an invalid key");
            return true;
        });
    if (!config.is_object() || names.size() != 3 || !config.at("version").is_number_unsigned() ||
        config.at("version") != 1 || !config.at("frames").is_number_unsigned() ||
        config.at("frames") < 57 || config.at("frames") > 750)
        throw std::runtime_error("Kyutai invalid runtime configuration");
    auto pieces = config.at("pieces").get<std::vector<std::string>>();
    validate_pieces(pieces);
    return {config.at("frames").get<int>(), std::move(pieces)};
}

void expect(const std::vector<TensorInfo>& tensors, const char* name, const Shape& shape,
            DType type) {
    const auto match = std::find_if(tensors.begin(), tensors.end(),
                                    [name](const auto& tensor) { return tensor.name == name; });
    if (match == tensors.end() || match->shape != shape || match->dtype != type)
        throw std::runtime_error(std::string("Kyutai invalid engine tensor ") + name);
}

void check_cuda(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("Kyutai CUDA transfer failed: ") +
                                 cudaGetErrorString(status));
}

class Pipeline final : public internal::IModel, public internal::ISpeechTranscription {
  public:
    Pipeline(std::unique_ptr<ITrtModule> encoder, std::unique_ptr<ITrtModule> decoder,
             RuntimeConfig config)
        : encoder_(std::move(encoder)), decoder_(std::move(decoder)), config_(std::move(config)),
          cache_shape_{96, std::min(375, config_.frames) - 1, 2048} {
        if (!encoder_ || !encoder_->ok() || !decoder_ || !decoder_->ok())
            throw std::runtime_error("Kyutai failed to load both TensorRT engines");
        const auto encoder_inputs = encoder_->input_info();
        const auto encoder_outputs = encoder_->output_info();
        const auto decoder_inputs = decoder_->input_info();
        const auto decoder_outputs = decoder_->output_info();
        if (encoder_inputs.size() != 1 || encoder_outputs.size() != 1 ||
            decoder_inputs.size() != 3 || decoder_outputs.size() != 2)
            throw std::runtime_error("Kyutai engine tensor count mismatch");
        expect(encoder_inputs, "audio", {1, 1, 1, config_.frames * kFrameSamples}, kF32);
        expect(encoder_outputs, "audio_codes", {config_.frames, kCodebooks}, kI32);
        expect(decoder_inputs, "position", {1}, kI32);
        expect(decoder_inputs, "ids", {kCodebooks + 1}, kI32);
        expect(decoder_inputs, "past", cache_shape_, kF32);
        expect(decoder_outputs, "present", cache_shape_, kF32);
        expect(decoder_outputs, "logits", {1, kVocabulary}, kF32);
    }

    const char* task() const noexcept override {
        return internal::ISpeechTranscription::kTask.data();
    }

    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<internal::ISpeechTranscription>(*this, fields)};
    }

    TextResult run(const internal::SpeechTranscriptionRequest& request,
                   internal::ConfigView options) override {
        internal::validate_config(fields, options);
        const auto& audio = request.audio;
        if (audio.channels != 1 || audio.sample_rate.value_or(kSampleRate) != kSampleRate ||
            request.source_language.value_or("en") != "en")
            throw std::invalid_argument("Kyutai requires mono 24000 Hz English audio");
        const auto frames = frame_count(audio.samples.size(), config_.frames);
        const auto limit =
            internal::config_get<std::int64_t>(options, fields, "max_new_tokens").value_or(frames);
        if (limit < 1 || limit > config_.frames)
            throw std::invalid_argument("Kyutai decoder step limit exceeds its bundle capacity");
        auto waveform = prepare_audio({audio.samples.data(), audio.samples.size()}, config_.frames);

        std::lock_guard lock(mutex_);
        auto codes = encode(waveform);
        auto tokens =
            generate(codes, static_cast<std::int32_t>(std::min<std::int64_t>(frames, limit)));
        TextResult result;
        result.text = decode({tokens.data(), tokens.size()}, config_.pieces);
        result.token_ids = std::move(tokens);
        return result;
    }

  private:
    std::vector<std::int32_t> encode(std::vector<float>& audio) {
        const Shape shape{1, 1, 1, config_.frames * kFrameSamples};
        const Shape codes_shape{config_.frames, kCodebooks};
        try {
            const auto outputs = encoder_->forward({{"audio", {audio.data(), shape, kF32}}});
            const auto& codes = outputs.at("audio_codes");
            if (codes.shape != codes_shape || codes.dtype != kI32 || !codes.data)
                throw std::runtime_error("Kyutai invalid Mimi output");
            const auto* begin = static_cast<const std::int32_t*>(codes.data);
            const auto* end = begin + codes.numel();
            if (!std::all_of(begin, end, [](auto code) { return code >= 0 && code < kAudioBos; }))
                throw std::runtime_error("Kyutai invalid Mimi code");
            return {begin, end};
        } catch (...) {
            cudaStreamSynchronize(encoder_->stream());
            throw;
        }
    }

    std::vector<std::int32_t> generate(const std::vector<std::int32_t>& codes, std::int32_t limit) {
        const auto stream = decoder_->stream();
        DeviceTensor position_tensor({1}, kI32, stream);
        DeviceTensor ids_tensor({kCodebooks + 1}, kI32, stream);
        DeviceTensor cache(cache_shape_, kF32, stream);
        if (!position_tensor.ok() || !ids_tensor.ok() || !cache.ok())
            throw std::runtime_error("Kyutai failed to allocate decoder inputs");
        DeviceTensorMap inputs{
            {"position", &position_tensor}, {"ids", &ids_tensor}, {"past", &cache}};
        std::vector<std::int32_t> tokens;
        tokens.reserve(static_cast<std::size_t>(limit));
        std::array<std::int32_t, kCodebooks> bos;
        bos.fill(kAudioBos);
        std::array<std::int32_t, kCodebooks + 1> ids{};
        std::array<float, kVocabulary> logits{};
        try {
            check_cuda(cudaMemsetAsync(cache.data(), 0, cache.nbytes(), stream));
            for (std::int32_t position = 0; position < limit; ++position) {
                const auto row = position == 0
                                     ? Span<const std::int32_t>(bos.data(), bos.size())
                                     : Span<const std::int32_t>(
                                           codes.data() + (position - 1) * kCodebooks, kCodebooks);
                ids = embedding_indices(position == 0 ? kTextBos : tokens.back(), row);
                if (!position_tensor.copy_from_host(&position) ||
                    !ids_tensor.copy_from_host(ids.data()))
                    throw std::runtime_error("Kyutai failed to upload decoder inputs");
                decoder_->forward_device_async(inputs);
                check_cuda(cudaMemcpyAsync(logits.data(), decoder_->device_ptr("logits"),
                                           sizeof(logits), cudaMemcpyDeviceToHost, stream));
                if (position + 1 < limit)
                    check_cuda(cudaMemcpyAsync(cache.data(), decoder_->device_ptr("present"),
                                               cache.nbytes(), cudaMemcpyDeviceToDevice, stream));
                decoder_->sync();
                if (!std::all_of(logits.begin(), logits.end(),
                                 [](float x) { return std::isfinite(x); }))
                    throw std::runtime_error("Kyutai produced nonfinite text logits");
                tokens.push_back(std::max_element(logits.begin(), logits.end()) - logits.begin());
            }
        } catch (...) {
            cudaStreamSynchronize(stream);
            throw;
        }
        return tokens;
    }

    std::unique_ptr<ITrtModule> encoder_;
    std::unique_ptr<ITrtModule> decoder_;
    RuntimeConfig config_;
    Shape cache_shape_;
    std::mutex mutex_;
};

} // namespace
} // namespace trtmc::kyutai_speech_to_text

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    using namespace trtmc::kyutai_speech_to_text;
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("kyutai_speech_to_text does not support --kv-cache-size");
    if (context.reader.info().task != trtmc::internal::ISpeechTranscription::kTask)
        throw std::invalid_argument("Kyutai unsupported task");
    auto config = parse_config(section(context.reader, "runtime.json", 1ULL << 20));
    const auto module = [&](const char* name) {
        const auto bytes = section(context.reader, name, 16ULL << 30);
        return context.backend.create_module(bytes.data(), bytes.size(), {});
    };
    auto encoder = module("mimi.plan");
    auto decoder = module("decoder.plan");
    return new Pipeline(std::move(encoder), std::move(decoder), std::move(config));
}
