/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/canary/runtime/canary_config.h"
#include "families/canary/runtime/canary_mel_spectrogram.h"
#include "families/canary/runtime/canary_request.h"
#include "families/canary/runtime/pipeline.h"
#include "trtmc/internal/audio.h"

#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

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

class FakeInferenceState final : public trtmc::CanaryInferenceState {
  public:
    void reset() override { pos_ = 0; }
    void bind_to(trtmc::ITrtModule&) override {}
    void prepare_step(trtmc::TensorMap&, int32_t) override {}
    void advance(int32_t n_tokens = 1) override { pos_ += n_tokens; }
    std::unique_ptr<CanaryInferenceState> create_empty() const override {
        return std::make_unique<FakeInferenceState>();
    }
    void copy_from(const CanaryInferenceState& other) override { pos_ = other.position(); }
    int32_t position() const override { return pos_; }
    int32_t max_length() const override { return 64; }
    int32_t num_layers() const override { return 1; }
    bool needs_attention_mask() const override { return false; }
    std::size_t device_memory_bytes() const override { return 0; }

  private:
    int32_t pos_{0};
};

class RecordingEncoderModule final : public trtmc::ITrtModule {
  public:
    trtmc::TensorMap forward(const trtmc::TensorMap&) override {
        ++calls;
        enc_out.assign(static_cast<std::size_t>(1 * 4 * 4), 0.1F);
        enc_len = 4;
        return {
            {"encoder_output", {enc_out.data(), {1, 4, 4}, trtmc::DType::kFloat32}},
            {"encoder_output_length", {&enc_len, {1}, trtmc::DType::kInt32}},
        };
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
        return {{"audio_signal", {1, 8, 10}, trtmc::DType::kFloat32, false},
                {"length", {1}, trtmc::DType::kInt32, false}};
    }
    std::vector<trtmc::TensorInfo> output_info() const override {
        return {{"encoder_output", {1, 4, 4}, trtmc::DType::kFloat32, false},
                {"encoder_output_length", {1}, trtmc::DType::kInt32, false}};
    }
    bool has_input(const std::string& name) const override {
        return name == "audio_signal" || name == "length";
    }
    bool has_output(const std::string& name) const override {
        return name == "encoder_output" || name == "encoder_output_length";
    }
    trtmc::DType tensor_dtype(const std::string&) const override { return trtmc::DType::kFloat32; }
    std::vector<int64_t> tensor_shape(const std::string& name) const override {
        if (name == "audio_signal")
            return {1, 8, 10};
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
    int32_t input_rank(const std::string&) const override { return 1; }
    bool input_is_dynamic(const std::string&) const override { return false; }
    void reset_execution_context() override {}
    void set_timing_label(std::string) override {}
    bool ok() const override { return true; }
    void keep_alive(std::shared_ptr<void>) override {}

    int calls{0};
    std::vector<float> enc_out;
    std::int32_t enc_len{4};
};

class RecordingDecoderModule final : public trtmc::ITrtModule {
  public:
    trtmc::TensorMap forward(const trtmc::TensorMap&) override {
        ++calls;
        logits = {0.0F, 0.0F, 10.0F, 0.0F}; // token 2 is EOT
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
    std::vector<int64_t> tensor_shape(const std::string&) const override { return {1, 4}; }
    std::vector<int64_t> input_profile_shape(const std::string&, int32_t,
                                             trtmc::ProfileShapeSelector) const override {
        return {1};
    }
    int32_t optimization_profile_count() const override { return 1; }
    void* device_ptr(const std::string&) const override { return nullptr; }
    void bind_external(const std::string&, void*) override {}
    void bind_external(const std::string&, void*, const std::vector<int64_t>&) override {}
    int32_t input_rank(const std::string&) const override { return 1; }
    bool input_is_dynamic(const std::string&) const override { return false; }
    void reset_execution_context() override {}
    void set_timing_label(std::string) override {}
    bool ok() const override { return true; }
    void keep_alive(std::shared_ptr<void>) override {}

    int calls{0};
    std::vector<float> logits;
};

std::unique_ptr<trtmc::CanaryPipeline> make_test_pipeline() {
    trtmc::CanaryConfig cfg;
    cfg.num_mel_bins = 8;
    cfg.max_source_positions = 10;
    cfg.max_target_positions = 64;
    cfg.encoder_layers = 1;
    cfg.decoder_layers = 1;
    cfg.eot_token_id = 2;
    cfg.mel_length = 10;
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
    fb.n_mels = 8;
    fb.n_freqs = 17;
    fb.data.assign(static_cast<std::size_t>(fb.n_mels * fb.n_freqs), 0.1F);

    return std::make_unique<trtmc::CanaryPipeline>(
        std::make_unique<RecordingEncoderModule>(), std::make_unique<RecordingDecoderModule>(),
        std::make_unique<FakeInferenceState>(), std::move(cfg), 4, 1, std::move(fb), 32, 16, 8, 10,
        16000, 0.97F, true, nullptr, std::make_shared<FakeTokenizer>(),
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
    check(bindings.size() == 4, "all four semantic tasks bound");
    for (const auto& binding : bindings) {
        check(binding.fields.size() == 10, "each task binding declares all 10 CLI config fields");
        const auto* max_toks =
            trtmc::internal::find_config_field(binding.fields, "max_output_tokens");
        const auto* lp = trtmc::internal::find_config_field(binding.fields, "length_penalty");
        check(max_toks != nullptr && std::get<std::int64_t>(max_toks->default_value) == 224,
              "max_output_tokens default is 224");
        check(lp != nullptr && std::get<double>(lp->default_value) == 1.0,
              "length_penalty default is 1.0");
    }
}

void test_adapters_mono_stereo_defaults_and_range_checks() {
    auto pipeline = make_test_pipeline();

    // Mono vs stereo downmix through real ISpeechTranscription::run
    std::vector<float> mono_pcm(1600, 0.25F);
    std::vector<float> stereo_pcm(3200, 0.25F);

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
    const auto stereo_res = pipeline->run(stereo_req, {});
    check(mono_res.text == stereo_res.text, "mono and stereo downmix produce matching results");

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

    // INT32_MAX accepted; 4294967297 rejected before narrowing
    const trtmc::internal::ConfigEntry int32_max_entry{
        "max_output_tokens", static_cast<std::int64_t>(std::numeric_limits<std::int32_t>::max())};
    bool ok_max = true;
    try {
        pipeline->run(mono_req, {&int32_max_entry, 1});
    } catch (...) {
        ok_max = false;
    }
    check(ok_max, "INT32_MAX max_output_tokens accepted");

    const trtmc::internal::ConfigEntry overflow_entry{"max_output_tokens",
                                                      std::int64_t{4294967297LL}};
    bool caught_overflow = false;
    try {
        pipeline->run(mono_req, {&overflow_entry, 1});
    } catch (const trtmc::internal::ConfigError&) {
        caught_overflow = true;
    }
    check(caught_overflow, "out-of-range int64_t max_output_tokens rejected before narrowing");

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
    check(!trans_res.text.empty(), "speech_translation adapter produces result");

    const trtmc::internal::ConfigEntry item_cfg{"max_output_tokens", std::int64_t{64}};
    trtmc::internal::BatchSpeechTranscriptionRequest batch_transcribe;
    batch_transcribe.items = {{mono_req, {&item_cfg, 1}}};
    const auto batch_tr_res = pipeline->run_batch(batch_transcribe);
    check(batch_tr_res.items.size() == 1, "batch_speech_transcription accepts item config");

    trtmc::internal::BatchSpeechTranslationRequest batch_translate;
    batch_translate.items = {{trans_req, {&item_cfg, 1}}};
    const auto batch_tl_res = pipeline->run_batch(batch_translate);
    check(batch_tl_res.items.size() == 1, "batch_speech_translation accepts item config");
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
