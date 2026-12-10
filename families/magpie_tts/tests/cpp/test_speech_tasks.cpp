/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/magpie_tts/runtime/cross_memory_contract.h"
#include "families/magpie_tts/runtime/speech_tasks.h"

#include <iostream>
#include <stdexcept>

namespace {
using namespace trtmc;
void check(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}
class NativeSpeech final : public IAudioGeneration, public IStreamingAudioGeneration {
  public:
    std::string prompt;
    AudioGenerationConfig config;
    int calls{}, last_chunk{}, generated_chunks{};
    AudioResult generate_audio(const std::string& text, const AudioGenerationConfig& cfg) override {
        ++calls;
        prompt = text;
        config = cfg;
        return {{0.25F, -0.5F, 0.75F}, 3, 22050, 1};
    }
    int32_t generate_audio_streaming(const std::string& text, const AudioGenerationConfig& cfg,
                                     AudioChunkCallback cb, int32_t frames) override {
        ++calls;
        prompt = text;
        config = cfg;
        last_chunk = frames;
        generated_chunks = 0;
        const float a[] = {0.25F, -0.5F}, b[] = {0.75F};
        ++generated_chunks;
        cb(a, 2, 22050);
        ++generated_chunks;
        cb(b, 1, 22050);
        return 3;
    }
};
void cross_attention_contract() {
    const std::vector<int64_t> shape{3, 2};
    std::vector<TensorInfo> inputs;
    for (int layer = 0; layer < 2; ++layer)
        for (const char* name : {"cross_k", "cross_v"})
            inputs.push_back({magpie_layer_tensor_name(name, layer), shape, DType::kFloat32, true});
    validate_magpie_cross_inputs(inputs, nullptr, shape, 2);
    auto outputs = inputs;
    for (auto& entry : outputs)
        entry.is_input = false;
    validate_magpie_cross_inputs(inputs, &outputs, shape, 2);
    auto rejected = [&](const std::vector<TensorInfo>& in, const std::vector<TensorInfo>* out) {
        try {
            validate_magpie_cross_inputs(in, out, shape, 2);
        } catch (const std::runtime_error&) {
            return true;
        }
        return false;
    };
    auto bad = inputs;
    bad.back().dtype = DType::kFloat16;
    check(rejected(bad, nullptr), "last raw cross V must match float encoder memory");
    bad = inputs;
    bad.back().shape = {3, 4};
    check(rejected(bad, &outputs), "last decoder cross V must fit its projected rows");
    outputs.back().is_input = true;
    check(rejected(inputs, &outputs), "projected cross V must be an output");
    outputs.back().is_input = false;
    outputs.back().dtype = DType::kInt32;
    bad = inputs;
    bad.back().dtype = DType::kInt32;
    check(rejected(bad, &outputs),
          "matching nonfloat projector and decoder types must be rejected");
}

void run(bool distributed) {
    NativeSpeech native;
    MagpieSpeechTasks speech(native, native, 22050, distributed);
    const auto bound = speech.bindings();
    check(bound.size() == 2 && bound[0].key.id == internal::ITextToSpeech::kTask &&
              bound[1].key.id == internal::IStreamingTextToSpeech::kTask &&
              bound[0].key.major == 1 && bound[1].key.major == 1,
          "bound Task IDs/versions");
    auto& full = *static_cast<internal::ITextToSpeech*>(bound[0].implementation);
    auto& streaming = *static_cast<internal::IStreamingTextToSpeech*>(bound[1].implementation);
    const internal::TextToSpeechRequest request{"Read the sentence.", "en"};
    for (const internal::ConfigEntry entry :
         {internal::ConfigEntry{"max_new_tokens", int64_t{INT64_MAX}},
          {"talker_max_new_tokens", int64_t{1}},
          {"seed", int64_t{INT64_MIN}},
          {"chunk_frames", int64_t{1}}}) {
        bool failed = false;
        try {
            (void)full.run(request, {&entry, 1});
        } catch (const internal::ConfigError&) {
            failed = true;
        }
        check(failed && !native.calls, "invalid request reached decoder");
    }
    bool language = false;
    try {
        (void)full.run({request.text, "es"}, {});
    } catch (const std::invalid_argument&) {
        language = true;
    }
    check(language && !native.calls, "unsupported language reached fixed English tokenizer");
    const auto audio = full.run({request.text, {}}, {});
    check(audio.samples == std::vector<float>({0.25F, -0.5F, 0.75F}) &&
              audio.sample_rate == 22050 && audio.channels == 1 && native.prompt == request.text &&
              native.config.seed == -1 && native.config.max_new_tokens == 128,
          "complete PCM and old defaults");
    const internal::ConfigEntry options[] = {
        {"seed", int64_t{42}}, {"max_new_tokens", int64_t{-3}}, {"chunk_frames", int64_t{7}}};
    auto stopped = streaming.run(request, options, [&](const auto& chunk) {
        check(chunk.channels == 1 && chunk.sample_rate == 22050 && chunk.samples.size() == 2,
              "first chunk shape");
        return false;
    });
    check(stopped.outcome == internal::AudioDeliveryOutcome::Stopped &&
              stopped.emitted_sample_count == 2 && stopped.emitted_frame_count == 2 &&
              native.generated_chunks == (distributed ? 2 : 1),
          "stop delivery at first chunk");
    std::vector<float> received;
    const auto complete = streaming.run(request, options, [&](const auto& chunk) {
        received.insert(received.end(), chunk.samples.begin(), chunk.samples.end());
        return true;
    });
    check(complete.outcome == internal::AudioDeliveryOutcome::Complete &&
              received == audio.samples && complete.emitted_sample_count == 3 &&
              complete.emitted_frame_count == 3 && native.last_chunk == 7 &&
              native.config.seed == 42 && native.config.max_new_tokens == 512,
          "same-provider streaming recovery");
}
} // namespace
int main() {
    try {
        cross_attention_contract();
        run(false);
        run(true);
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << '\n';
        return 1;
    }
}
