/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "decoding.h"
#include "fbank.h"
#include "trtmc/internal/audio.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace trtmc::speech_to_text {
namespace {

constexpr int kWidth = 256;
constexpr int kLayers = 6;
constexpr const char* kEncoded = "encoder_hidden_states";
constexpr std::size_t kCacheParts = kLayers * 2;
using Shape = std::vector<std::int64_t>;
using Cache = std::array<std::vector<float>, kCacheParts>;

const internal::ConfigField fields[] = {
    {"max_new_tokens", internal::ConfigKind::I64, std::nullopt, "Maximum transcript tokens"},
};

struct RuntimeConfig {
    int capacity;
    std::vector<std::string> pieces;
};

std::vector<char> read_section(const BundleReader& bundle, const char* name, std::uint64_t limit) {
    const auto* section = bundle.find_section(name);
    if (!section || section->length == 0 || section->length > limit)
        throw std::runtime_error(std::string("Speech2Text invalid bundle section ") + name);
    return bundle.read_section(name);
}

RuntimeConfig parse_config(const std::vector<char>& bytes) {
    if (std::find(bytes.begin(), bytes.end(), '\0') != bytes.end())
        throw std::runtime_error("Speech2Text runtime.json contains a raw NUL");
    std::unordered_set<std::string> keys;
    const auto config = nlohmann::json::parse(
        bytes.begin(), bytes.end(), [&keys](int depth, auto event, auto& value) {
            if (event == nlohmann::json::parse_event_t::key &&
                (depth != 1 || !keys.insert(value.template get<std::string>()).second))
                throw std::runtime_error("Speech2Text runtime.json contains an invalid key");
            return true;
        });
    if (keys.size() != 3 || !config.at("version").is_number_unsigned() || config.at("version") != 1)
        throw std::runtime_error("Speech2Text unsupported runtime schema");
    const auto& capacity = config.at("max_new_tokens");
    if (!capacity.is_number_unsigned() || capacity < 1 || capacity > 1024)
        throw std::runtime_error("Speech2Text invalid decoder capacity");
    auto pieces = config.at("pieces").get<std::vector<std::string>>();
    std::unordered_set<std::string> unique(pieces.begin(), pieces.end());
    if (pieces.size() != kVocabulary || unique.size() != kVocabulary ||
        std::any_of(pieces.begin(), pieces.end(),
                    [](const std::string& piece) {
                        return piece.empty() || piece.find('\0') != std::string::npos;
                    }) ||
        pieces[0] != "<s>" || pieces[1] != "<pad>" || pieces[2] != "</s>" || pieces[3] != "<unk>")
        throw std::runtime_error("Speech2Text invalid tokenizer vocabulary");
    return {capacity.get<int>(), std::move(pieces)};
}

std::string cache_name(bool present, std::size_t index) {
    return std::string(present ? "present_" : "past_") + (index % 2 == 0 ? "k_" : "v_") +
           std::to_string(index / 2);
}

void expect(const std::vector<TensorInfo>& tensors, const std::string& name, const Shape& shape,
            DType dtype = DType::kFloat32) {
    const auto it = std::find_if(tensors.begin(), tensors.end(),
                                 [&](const auto& value) { return value.name == name; });
    if (it == tensors.end() || it->shape != shape || it->dtype != dtype)
        throw std::runtime_error("Speech2Text engine tensor layout mismatch: " + name);
}

void validate_engines(const ITrtModule& encoder, const ITrtModule& decoder, int capacity) {
    const auto encoder_inputs = encoder.input_info();
    const auto encoder_outputs = encoder.output_info();
    const auto decoder_inputs = decoder.input_info();
    const auto decoder_outputs = decoder.output_info();
    if (encoder_inputs.size() != 2 || encoder_outputs.size() != 1 ||
        decoder_inputs.size() != 4 + kCacheParts || decoder_outputs.size() != 1 + kCacheParts)
        throw std::runtime_error("Speech2Text engine I/O count mismatch");
    expect(encoder_inputs, "input_features", {1, kMelBins, kMaxFrames, 1});
    expect(encoder_inputs, "frame_count", {1}, DType::kInt32);
    expect(encoder_outputs, kEncoded, {kEncoderFrames, kWidth});
    expect(decoder_inputs, kEncoded, {kEncoderFrames, kWidth});
    expect(decoder_inputs, "encoder_mask", {1, 1, kEncoderFrames}, DType::kInt32);
    expect(decoder_inputs, "input_ids", {1}, DType::kInt32);
    expect(decoder_inputs, "position", {1}, DType::kInt32);
    expect(decoder_outputs, "logits", {1, kVocabulary});
    for (std::size_t i = 0; i < kCacheParts; ++i) {
        expect(decoder_inputs, cache_name(false, i), {capacity, kWidth});
        expect(decoder_outputs, cache_name(true, i), {capacity, kWidth});
    }
}

std::vector<float> copy_output(const TensorMap& outputs, const std::string& name,
                               const Shape& shape) {
    const auto& tensor = outputs.at(name);
    if (!tensor.data || tensor.shape != shape || tensor.dtype != DType::kFloat32)
        throw std::runtime_error("Speech2Text returned invalid engine output: " + name);
    const auto* values = static_cast<const float*>(tensor.data);
    if (!std::all_of(values, values + tensor.numel(), [](float x) { return std::isfinite(x); }))
        throw std::runtime_error("Speech2Text returned nonfinite engine output: " + name);
    return {values, values + tensor.numel()};
}

struct Beam {
    std::vector<std::int32_t> tokens;
    double score{};
    std::shared_ptr<Cache> history;
};

class Pipeline final : public internal::IModel, public internal::ISpeechTranscription {
  public:
    Pipeline(std::unique_ptr<ITrtModule> encoder, std::unique_ptr<ITrtModule> decoder,
             RuntimeConfig config)
        : encoder_(std::move(encoder)), decoder_(std::move(decoder)), config_(std::move(config)) {
        if (!encoder_ || !encoder_->ok() || !decoder_ || !decoder_->ok())
            throw std::runtime_error("Speech2Text failed to load its TensorRT engines");
        validate_engines(*encoder_, *decoder_, config_.capacity);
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
            throw std::invalid_argument("Speech2Text requires mono 16000 Hz English audio");
        const auto limit = internal::config_get<std::int64_t>(options, fields, "max_new_tokens")
                               .value_or(std::min(199, config_.capacity));
        if (limit <= 0 || limit > config_.capacity)
            throw std::invalid_argument(
                "Speech2Text output limit exceeds the bundle decoder capacity");

        auto features = extract_features({audio.samples.data(), audio.samples.size()});
        std::array<std::int32_t, kEncoderFrames> mask{};
        std::fill_n(mask.begin(), (features.frames + 3) / 4, 1);
        std::lock_guard lock(mutex_);
        const auto outputs = encoder_->forward({
            {"input_features",
             {features.values.data(), {1, kMelBins, kMaxFrames, 1}, DType::kFloat32}},
            {"frame_count", {&features.frames, {1}, DType::kInt32}},
        });
        auto encoded = copy_output(outputs, kEncoded, {kEncoderFrames, kWidth});
        auto tokens = search(encoded, mask, static_cast<int>(limit));
        auto text = decode_tokens(tokens, config_.pieces);
        TextResult result;
        result.token_ids = std::move(tokens);
        result.text = std::move(text);
        return result;
    }

  private:
    std::vector<float> step(TensorMap& inputs, Beam& beam, std::int32_t position) {
        auto token = beam.tokens.empty() ? kEos : beam.tokens.back();
        inputs["input_ids"] = {&token, {1}, DType::kInt32};
        inputs["position"] = {&position, {1}, DType::kInt32};
        const Shape shape{config_.capacity, kWidth};
        for (std::size_t i = 0; i < kCacheParts; ++i)
            inputs[cache_name(false, i)] = {(*beam.history)[i].data(), shape, DType::kFloat32};
        const auto outputs = decoder_->forward(inputs);
        auto updated = std::make_shared<Cache>();
        for (std::size_t i = 0; i < kCacheParts; ++i)
            (*updated)[i] = copy_output(outputs, cache_name(true, i), shape);
        beam.history = std::move(updated);
        return copy_output(outputs, "logits", {1, kVocabulary});
    }

    std::vector<std::int32_t> search(std::vector<float>& encoded,
                                     std::array<std::int32_t, kEncoderFrames>& mask, int limit) {
        TensorMap inputs{
            {kEncoded, {encoded.data(), {kEncoderFrames, kWidth}, DType::kFloat32}},
            {"encoder_mask", {mask.data(), {1, 1, kEncoderFrames}, DType::kInt32}},
        };
        auto initial = std::make_shared<Cache>();
        for (auto& part : *initial)
            part.resize(static_cast<std::size_t>(config_.capacity) * kWidth);
        std::vector<Beam> active{{{}, 0.0, std::move(initial)}};
        std::vector<std::int32_t> best;
        double best_score = -std::numeric_limits<double>::infinity();
        int finished = 0;
        for (int position = 0; position < limit && finished < kBeamWidth; ++position) {
            std::vector<std::vector<float>> rows;
            std::vector<double> scores;
            for (auto& beam : active) {
                rows.push_back(step(inputs, beam, position));
                scores.push_back(beam.score);
            }
            const auto candidates = score_continuations(rows, scores, kBeamWidth);
            std::vector<Beam> next;
            for (std::size_t rank = 0; rank < candidates.size(); ++rank) {
                const auto& candidate = candidates[rank];
                const bool complete = candidate.token == kEos || position + 1 == limit;
                if (complete && rank < kBeamWidth) {
                    ++finished;
                    const auto score = candidate.score / (position + 1);
                    if (score > best_score) {
                        best_score = score;
                        best = active[candidate.parent].tokens;
                        best.push_back(candidate.token);
                    }
                } else if (!complete && next.size() < kBeamWidth) {
                    auto continuation = active[candidate.parent];
                    continuation.score = candidate.score;
                    continuation.tokens.push_back(candidate.token);
                    next.push_back(std::move(continuation));
                }
            }
            active = std::move(next);
        }
        return best;
    }

    std::unique_ptr<ITrtModule> encoder_;
    std::unique_ptr<ITrtModule> decoder_;
    RuntimeConfig config_;
    std::mutex mutex_;
};

} // namespace
} // namespace trtmc::speech_to_text

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    using namespace trtmc::speech_to_text;
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("speech_to_text does not support --kv-cache-size");
    if (context.reader.info().task != trtmc::internal::ISpeechTranscription::kTask)
        throw std::invalid_argument("Speech2Text unsupported task");
    auto config = parse_config(read_section(context.reader, "runtime.json", 1 << 20));
    const auto make_module = [&](const char* name) {
        const auto data = read_section(context.reader, name, 1 << 30);
        return context.backend.create_module(data.data(), data.size(), {});
    };
    return new Pipeline(make_module("encoder.plan"), make_module("decoder.plan"),
                        std::move(config));
}
