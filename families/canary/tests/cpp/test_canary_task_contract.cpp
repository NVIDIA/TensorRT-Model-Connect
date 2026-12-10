/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/canary/runtime/canary_config.h"
#include "families/canary/runtime/canary_mel_spectrogram.h"
#include "families/canary/runtime/canary_request.h"
#include "families/canary/runtime/kv_cache.h"
#include "families/canary/runtime/pipeline.h"
#include "families/canary/runtime/plugin_helpers.h"
#include "trtmc/internal/audio.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime_api.h>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

// Host-backed CUDA shims so CanaryPipeline and CanaryKvCache run on CPU-only CI.
extern "C" {
cudaError_t cudaMalloc(void** devPtr, size_t size) {
    if (!devPtr)
        return cudaErrorInvalidValue;
    *devPtr = std::calloc(1, size ? size : 1);
    return *devPtr ? cudaSuccess : cudaErrorMemoryAllocation;
}
cudaError_t cudaFree(void* devPtr) {
    std::free(devPtr);
    return cudaSuccess;
}
cudaError_t cudaMemsetAsync(void* devPtr, int value, size_t count, cudaStream_t) {
    if (devPtr && count)
        std::memset(devPtr, value, count);
    return cudaSuccess;
}
cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t count, cudaMemcpyKind,
                            cudaStream_t) {
    if (dst && src && count)
        std::memmove(dst, src, count);
    return cudaSuccess;
}
cudaError_t cudaStreamSynchronize(cudaStream_t) {
    return cudaSuccess;
}
const char* cudaGetErrorString(cudaError_t) {
    return "host-cuda-shim";
}
}

namespace {

int g_failures = 0;

void check(bool condition, const char* name) {
    if (!condition) {
        std::cerr << "FAIL: " << name << '\n';
        ++g_failures;
    }
}

class FakeTokenizer final : public trtmc::ITokenizer {
  public:
    std::vector<std::int32_t> encode(const std::string&) const override { return {1}; }
    std::string decode(const std::vector<std::int32_t>& ids) const override {
        return ids.empty() ? "" : "ok";
    }
    std::int32_t id_for_token(std::string_view) const override { return 0; }
    std::string token_for_id(std::int32_t) const override { return "ok"; }
};

class RecordingEncoderModule final : public trtmc::ITrtModule {
  public:
    trtmc::TensorMap forward(const trtmc::TensorMap&) override {
        throw std::logic_error("Canary encoder must run through forward_async");
    }
    trtmc::DeviceTensorMap forward_device(const trtmc::DeviceTensorMap&) override { return {}; }
    void forward_device_async(const trtmc::DeviceTensorMap&) override {}
    void forward_async(const trtmc::TensorMap& inputs) override {
        const auto& mel = inputs.at("mel_features");
        const auto& mask = inputs.at("encoder_mask");
        const auto* values = static_cast<const float*>(mel.data);
        const auto* padding = static_cast<const float*>(mask.data);
        if (mel.shape != tensor_shape("mel_features") || mask.numel() != 10)
            throw std::runtime_error("unexpected mel or mask geometry");
        last_mel.assign(values, values + mel.numel());
        valid_positions = static_cast<int>(std::count(padding, padding + mask.numel(), 0.0F));
        ++calls;
    }
    void sync() override {}
    cudaStream_t stream() const override { return nullptr; }
    void enable_cuda_graph() override {}
    bool cuda_graph_active() const override { return false; }
    bool cuda_graph_captured() const override { return false; }
    int32_t profile_idx() const override { return 0; }
    std::vector<trtmc::TensorInfo> input_info() const override {
        return {{"mel_features", tensor_shape("mel_features"), trtmc::DType::kFloat32, true},
                {"encoder_mask", tensor_shape("encoder_mask"), trtmc::DType::kFloat32, true}};
    }
    std::vector<trtmc::TensorInfo> output_info() const override {
        return {{"encoder_output", {1, 10, 4}, trtmc::DType::kFloat32, false}};
    }
    bool has_input(const std::string& name) const override {
        return name == "mel_features" || name == "encoder_mask";
    }
    bool has_output(const std::string& name) const override { return name == "encoder_output"; }
    trtmc::DType tensor_dtype(const std::string&) const override { return trtmc::DType::kFloat32; }
    std::vector<int64_t> tensor_shape(const std::string& name) const override {
        if (name == "mel_features")
            return {1, 8, 2000};
        if (name == "encoder_mask")
            return {1, 1, 1, 10};
        if (name == "encoder_output")
            return {1, 10, 4};
        return {1};
    }
    std::vector<int64_t> input_profile_shape(const std::string& name, int32_t,
                                             trtmc::ProfileShapeSelector) const override {
        return tensor_shape(name);
    }
    int32_t optimization_profile_count() const override { return 1; }
    void* device_ptr(const std::string& name) const override {
        return name == "encoder_output" ? enc_out.data() : nullptr;
    }
    void bind_external(const std::string&, void*) override {}
    void bind_external(const std::string&, void*, const std::vector<int64_t>&) override {}
    int32_t input_rank(const std::string& name) const override {
        return name == "mel_features" ? 3 : 1;
    }
    bool input_is_dynamic(const std::string&) const override { return false; }
    void reset_execution_context() override {}
    void set_timing_label(std::string) override {}
    bool ok() const override { return true; }
    void keep_alive(std::shared_ptr<void>) override {}

    int calls{0};
    int valid_positions{0};
    std::vector<float> last_mel;
    mutable std::array<float, 10 * 4> enc_out{};
};

class RecordingDecoderModule final : public trtmc::ITrtModule {
  public:
    trtmc::TensorMap forward(const trtmc::TensorMap& inputs) override {
        ++calls;
        std::int32_t token = -1;
        if (auto it = inputs.find("token_id"); it != inputs.end() && it->second.data) {
            token = *static_cast<const std::int32_t*>(it->second.data);
        }
        if (token == 0) {
            step_in_seq = 0;
        }
        ++step_in_seq;
        if (step_in_seq == 2)
            source_token = token;
        if (step_in_seq == 3)
            translating = source_token != token;
        // Emit non-EOT token 1 on the last prompt step (step 4), then EOT token 2.
        if (step_in_seq == 4) {
            logits =
                translating ? std::vector<float>{0, 0, 0, 10} : std::vector<float>{0, 10, 0, 0};
        } else {
            logits = {0.0F, 0.0F, 10.0F, 0.0F};
        }
        return {{"logits", {logits.data(), {1, 4}, trtmc::DType::kFloat32}}};
    }
    trtmc::DeviceTensorMap forward_device(const trtmc::DeviceTensorMap&) override { return {}; }
    void forward_device_async(const trtmc::DeviceTensorMap&) override {}
    void forward_async(const trtmc::TensorMap&) override {}
    void sync() override {}
    cudaStream_t stream() const override { return nullptr; }
    void enable_cuda_graph() override {}
    bool cuda_graph_active() const override { return false; }
    bool cuda_graph_captured() const override { return false; }
    int32_t profile_idx() const override { return 0; }
    std::vector<trtmc::TensorInfo> input_info() const override {
        return {{"token_id", {1}, trtmc::DType::kInt32, false}};
    }
    std::vector<trtmc::TensorInfo> output_info() const override {
        return {{"logits", {1, 4}, trtmc::DType::kFloat32, false}};
    }
    bool has_input(const std::string& name) const override { return name == "token_id"; }
    bool has_output(const std::string& name) const override { return name == "logits"; }
    trtmc::DType tensor_dtype(const std::string&) const override { return trtmc::DType::kFloat32; }
    std::vector<int64_t> tensor_shape(const std::string& name) const override {
        if (name == "cache_k_0" || name == "cache_v_0")
            return {1, 256, 4};
        if (name == "attention_mask")
            return {1, 1, 257};
        if (name == "logits")
            return {1, 4};
        return {1};
    }
    std::vector<int64_t> input_profile_shape(const std::string& name, int32_t,
                                             trtmc::ProfileShapeSelector) const override {
        return tensor_shape(name);
    }
    int32_t optimization_profile_count() const override { return 1; }
    void* device_ptr(const std::string&) const override { return nullptr; }
    void bind_external(const std::string&, void*) override {}
    void bind_external(const std::string&, void*, const std::vector<int64_t>&) override {}
    int32_t input_rank(const std::string& name) const override {
        return static_cast<int32_t>(tensor_shape(name).size());
    }
    bool input_is_dynamic(const std::string&) const override { return false; }
    void reset_execution_context() override {}
    void set_timing_label(std::string) override {}
    bool ok() const override { return true; }
    void keep_alive(std::shared_ptr<void>) override {}

    int calls{0};
    int source_token = -1;
    bool translating = false;
    int step_in_seq{0};
    std::vector<float> logits;
};

std::unique_ptr<trtmc::CanaryPipeline>
make_test_pipeline(RecordingEncoderModule** encoder_out = nullptr) {
    trtmc::CanaryConfig cfg;
    cfg.num_mel_bins = 8;
    cfg.max_source_positions = 10;
    cfg.max_target_positions = 256;
    cfg.encoder_layers = 1;
    cfg.decoder_layers = 1;
    cfg.eot_token_id = 2;
    cfg.mel_length = 2000; // 1 second x 16000 samples/s / 8 samples per frame.
    cfg.decoder_start_token_ids = {0, 1, 1, 1};
    cfg.supported_languages = {"en", "es"};
    cfg.language_token_ids = {1, 3};
    cfg.source_language_position = 1;
    cfg.target_language_position = 2;
    cfg.punctuation_position = 3;
    cfg.timestamp_position = 3;
    cfg.punctuation_token_id = 1;
    cfg.no_punctuation_token_id = 1;
    cfg.timestamp_token_id = 1;
    cfg.no_timestamp_token_id = 1;
    cfg.translation_requires_english = true;

    trtmc::MelFilterbank fb;
    fb.n_mel_bins = 8;
    fb.n_freq_bins = 17;
    fb.data.assign(static_cast<std::size_t>(fb.n_mel_bins * fb.n_freq_bins), 0.1F);

    auto encoder = std::make_unique<RecordingEncoderModule>();
    if (encoder_out)
        *encoder_out = encoder.get();
    auto state =
        std::make_unique<trtmc::CanaryKvCache>(1, 256, 4, nullptr, trtmc::DType::kFloat32, 1);

    return std::make_unique<trtmc::CanaryPipeline>(
        std::move(encoder), std::make_unique<RecordingDecoderModule>(), std::move(state),
        std::move(cfg), 4, 1, std::move(fb), 32, 16, 8, 1, 16000, 0.97F, true, nullptr,
        std::make_shared<FakeTokenizer>(),
        std::string(trtmc::internal::ISpeechTranscription::kTask));
}

void test_canary_config_and_validation() {
    trtmc::CanaryConfig model;
    model.max_target_positions = 448;
    model.max_source_positions = 1500;
    model.supported_languages = {"en", "es", "de", "fr"};
    model.language_token_ids = {10, 11, 12, 13};
    model.translation_requires_english = true;
    model.punctuation_token_id = 100;
    model.no_punctuation_token_id = 101;
    model.timestamp_token_id = 102;
    model.no_timestamp_token_id = 103;
    model.source_language_position = 0;
    model.target_language_position = 1;
    model.punctuation_position = 2;
    model.timestamp_position = 3;
    model.decoder_start_token_ids = {1, 2, 3, 4};

    trtmc::TranscriptionConfig valid_cfg;
    valid_cfg.source_language = "en";
    valid_cfg.target_language = "en";
    valid_cfg.task = trtmc::TranscriptionTask::kTranscribe;
    valid_cfg.max_output_tokens = 50;
    valid_cfg.beam_size = 1;
    valid_cfg.length_penalty = 0.0F;

    bool threw = false;
    try {
        trtmc::validate_canary_request(model, valid_cfg);
    } catch (...) {
        threw = true;
    }
    check(!threw, "valid transcription request accepted");
}

void test_task_bindings_and_schema() {
    auto pipeline = make_test_pipeline();
    const auto bindings = pipeline->task_bindings();
    check(bindings.size() == 5, "all five semantic tasks bound");
    for (const auto& binding : bindings) {
        check(binding.fields.size() == 10, "each task binding declares all 10 CLI config fields");
        const auto* max_toks =
            trtmc::internal::find_config_field(binding.fields, "max_output_tokens");
        const auto* lp = trtmc::internal::find_config_field(binding.fields, "length_penalty");
        check(max_toks != nullptr && max_toks->default_value.has_value() &&
                  std::get<std::int64_t>(*max_toks->default_value) == 224,
              "max_output_tokens default is 224");
        check(lp != nullptr && lp->default_value.has_value() &&
                  std::get<double>(*lp->default_value) == 1.0,
              "length_penalty default is 1.0");
    }
}

void test_adapters_mono_stereo_defaults_and_range_checks() {
    RecordingEncoderModule* encoder = nullptr;
    auto pipeline = make_test_pipeline(&encoder);

    // Mono vs stereo downmix through real ISpeechTranscription::run
    std::vector<float> mono_pcm(1600), stereo_pcm(3200);
    for (std::size_t i = 0; i < mono_pcm.size(); ++i) {
        const auto left = (i % 16 < 8 ? 0.25F : -0.25F);
        const auto right = (i % 10 < 5 ? 0.5F : 0.0F);
        stereo_pcm[2 * i] = left;
        stereo_pcm[2 * i + 1] = right;
        mono_pcm[i] = (left + right) * 0.5F;
    }

    trtmc::internal::SpeechTranscriptionRequest mono_req;
    mono_req.audio.samples = {mono_pcm.data(), mono_pcm.size()};
    mono_req.audio.sample_rate = 16000;
    mono_req.audio.channels = 1;
    mono_req.source_language = "en";

    trtmc::internal::SpeechTranscriptionRequest stereo_req;
    stereo_req.audio.samples = {stereo_pcm.data(), stereo_pcm.size()};
    stereo_req.audio.sample_rate = 16000;
    stereo_req.audio.channels = 2;
    stereo_req.source_language = "en";

    const auto mono_res = pipeline->run(mono_req, {});
    const auto mono_mel = encoder->last_mel;
    const auto mono_positions = encoder->valid_positions;
    const auto stereo_res = pipeline->run(stereo_req, {});

    check(mono_res.text == "ok", "non-EOT token yields non-empty decoded text");
    check(mono_res.text == stereo_res.text, "mono and stereo downmix produce matching text");
    check(mono_positions > 0 && mono_positions < 10 && mono_positions == encoder->valid_positions &&
              mono_mel == encoder->last_mel,
          "mono and equivalent stereo produce identical mel values and valid encoder positions");

    // Omitted config vs explicit defaults
    const trtmc::internal::ConfigEntry explicit_defaults[] = {
        {"max_output_tokens", std::int64_t{224}},
        {"beam_size", std::int64_t{1}},
        {"length_penalty", 1.0},
        {"punctuation", true},
        {"timestamps", false},
    };
    const auto explicit_res = pipeline->run(mono_req, {explicit_defaults, 5});
    check(mono_res.text == explicit_res.text, "omitted config matches explicit defaults");

    // The CLI normalizes its duration flags to these semantic field names.
    const trtmc::internal::ConfigEntry durations[] = {
        {"max_input_duration_seconds", 1.0},
        {"segment_duration_seconds", 0.5},
        {"segment_min_duration_seconds", 0.1},
    };
    check(pipeline->run(mono_req, durations).text == mono_res.text,
          "canonical CLI duration options must reach the Canary adapter");
    const trtmc::internal::ConfigEntry short_duration{"max_input_duration_seconds", 0.05};
    bool capped = false;
    try {
        pipeline->run(mono_req, {&short_duration, 1});
    } catch (const trtmc::internal::ConfigError&) {
        capped = true;
    }
    check(capped, "configured audio duration cap must be enforced");

    const auto calls_before_underflow = encoder->calls;
    for (const auto key : {"max_input_duration_seconds", "segment_duration_seconds",
                           "segment_min_duration_seconds"}) {
        const trtmc::internal::ConfigEntry tiny{key, 1.0e-100};
        bool rejected = false;
        try {
            pipeline->run(mono_req, {&tiny, 1});
        } catch (const trtmc::internal::ConfigError&) {
            rejected = true;
        }
        check(rejected, "positive duration must survive conversion to float");
    }
    check(encoder->calls == calls_before_underflow,
          "unrepresentable durations must not reach the encoder");
    check(pipeline->run(mono_req, durations).token_ids == mono_res.token_ids,
          "the model must recover from rejected durations");

    // INT32_MAX passes int32_t range validation and fails on output-budget validation
    const trtmc::internal::ConfigEntry int32_max_entry{
        "max_output_tokens", static_cast<std::int64_t>(std::numeric_limits<std::int32_t>::max())};
    bool int32_max_config_err = false;
    bool int32_max_budget_err = false;
    try {
        pipeline->run(mono_req, {&int32_max_entry, 1});
    } catch (const trtmc::internal::ConfigError&) {
        int32_max_config_err = true;
    } catch (const std::invalid_argument&) {
        int32_max_budget_err = true;
    }
    check(!int32_max_config_err && int32_max_budget_err,
          "INT32_MAX passes ConfigError range check and fails budget std::invalid_argument");

    // 4294967297 fails ConfigError before narrowing
    const trtmc::internal::ConfigEntry overflow_entry{"max_output_tokens",
                                                      std::int64_t{4294967297LL}};
    bool caught_overflow = false;
    try {
        pipeline->run(mono_req, {&overflow_entry, 1});
    } catch (const trtmc::internal::ConfigError&) {
        caught_overflow = true;
    }
    check(caught_overflow, "out-of-range int64_t max_output_tokens rejected with ConfigError");

    // Invalid channels
    trtmc::internal::SpeechTranscriptionRequest bad_ch = stereo_req;
    bad_ch.audio.channels = 0;
    bool caught_ch = false;
    try {
        pipeline->run(bad_ch, {});
    } catch (const std::invalid_argument&) {
        caught_ch = true;
    }
    check(caught_ch, "channels=0 rejected");

    // Translation and batch adapters with non-empty item config
    trtmc::internal::SpeechTranslationRequest trans_req;
    trans_req.audio.samples = {mono_pcm.data(), mono_pcm.size()};
    trans_req.audio.sample_rate = 16000;
    trans_req.audio.channels = 1;
    trans_req.source_language = "es";
    trans_req.target_language = "en";
    const auto trans_res = pipeline->run(trans_req, {});
    check(trans_res.text == "ok", "speech_translation adapter produces non-empty result");

    const trtmc::internal::ConfigEntry item_cfg{"max_output_tokens", std::int64_t{64}};
    const std::vector<trtmc::internal::BatchSpeechTranscriptionItem> btr_items = {
        {mono_req, {&item_cfg, 1}}};
    trtmc::internal::BatchSpeechTranscriptionRequest batch_transcribe;
    batch_transcribe.items = {btr_items.data(), btr_items.size()};
    const auto batch_tr_res = pipeline->run_batch(batch_transcribe);
    check(batch_tr_res.size() == 1 && batch_tr_res[0].text == "ok",
          "batch_speech_transcription accepts item config");

    const std::vector<trtmc::internal::BatchSpeechTranslationItem> btl_items = {
        {trans_req, {&item_cfg, 1}}};
    trtmc::internal::BatchSpeechTranslationRequest batch_translate;
    batch_translate.items = {btl_items.data(), btl_items.size()};
    const auto batch_tl_res = pipeline->run_batch(batch_translate);
    check(batch_tl_res.size() == 1 && batch_tl_res[0].text == "ok",
          "batch_speech_translation accepts item config");

    check(trans_res.token_ids != mono_res.token_ids,
          "ASR/translation must use different language prompts");
    const trtmc::internal::MixedBatchSpeechToTextItem mixed[] = {{trans_req, {&item_cfg, 1}},
                                                                 {mono_req, {}}};
    const auto results = pipeline->run_batch(trtmc::internal::MixedBatchSpeechToTextRequest{mixed});
    check(results.size() == 2 && results[0].token_ids == trans_res.token_ids &&
              results[1].token_ids == mono_res.token_ids,
          "mixed batch preserves item mode, config and output order");
}

} // namespace

int main() {
    test_canary_config_and_validation();
    test_task_bindings_and_schema();
    test_adapters_mono_stereo_defaults_and_range_checks();

    if (g_failures > 0) {
        std::cerr << g_failures << " tests failed\n";
        return 1;
    }
    std::cout << "All canary task contract tests passed\n";
    return 0;
}
