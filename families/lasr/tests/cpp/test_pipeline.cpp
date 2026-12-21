/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/lasr/runtime/pipeline.h"

#include <cmath>
#include <cstdio>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace trtmc;
using trtmc::lasr::Geometry;
using trtmc::lasr::Pipeline;
using trtmc::lasr::Vocabulary;

int failures = 0;

void check(bool condition, const char* what) {
    if (!condition) {
        std::printf("FAIL: %s\n", what);
        ++failures;
    }
}

template <class Expected, class F>
void check_throws_exactly(F&& call, const char* needle, const char* what) {
    try {
        call();
    } catch (const Expected& error) {
        if (std::string(error.what()).find(needle) == std::string::npos) {
            std::printf("FAIL: %s threw \"%s\"\n", what, error.what());
            ++failures;
        }
        return;
    } catch (const std::exception& error) {
        std::printf("FAIL: %s threw another error: %s\n", what, error.what());
        ++failures;
        return;
    }
    std::printf("FAIL: %s did not throw\n", what);
    ++failures;
}

const char* kRuntime = R"({
  "precision": "fp32",
  "sample_rate": 16000,
  "win_length": 400,
  "hop_length": 160,
  "subsampling_conv_kernel_size": 5,
  "subsampling_conv_stride": 2,
  "min_samples": 2320,
  "max_samples": 960000,
  "vocab_size": 8
})";

const char* kVocabulary = R"({
  "blank_id": 0,
  "entries": [
    [0, ""], [0, ""], [0, ""], [0, ""],
    [1, " acute"], [1, " PE"], [1, "."], [1, "s"]
  ]
})";

class Engine final : public ITrtModule {
  public:
    std::vector<TensorInfo> inputs{{"waveform", {-1}, DType::kFloat32, true}};
    // Mirrors TrtModuleImpl::output_info(): inferred at profile_max (960000 -> 1497 frames).
    std::vector<TensorInfo> outputs{{"frame_ids", {1497}, DType::kInt32, false}};
    std::int64_t profile_min{2320};
    std::int64_t profile_max{960000};
    std::int32_t profiles{1};
    bool is_ok{true};
    std::vector<std::int32_t> ids;
    std::int64_t seen{-1};

    TensorMap forward(const TensorMap& map) override {
        const auto found = map.find("waveform");
        seen = found == map.end() ? -1 : static_cast<std::int64_t>(found->second.numel());
        return {{"frame_ids",
                 Tensor{ids.data(), {static_cast<std::int64_t>(ids.size())}, DType::kInt32}}};
    }
    DeviceTensorMap forward_device(const DeviceTensorMap&) override { return {}; }
    void forward_device_async(const DeviceTensorMap&) override {}
    void forward_async(const TensorMap&) override {}
    void sync() override {}
    cudaStream_t stream() const override { return nullptr; }
    void enable_cuda_graph() override {}
    bool cuda_graph_active() const override { return false; }
    bool cuda_graph_captured() const override { return false; }
    int32_t profile_idx() const override { return 0; }
    std::vector<TensorInfo> input_info() const override { return inputs; }
    std::vector<TensorInfo> output_info() const override { return outputs; }
    bool has_input(const std::string& name) const override { return find(inputs, name) != nullptr; }
    bool has_output(const std::string& name) const override {
        return find(outputs, name) != nullptr;
    }
    DType tensor_dtype(const std::string& name) const override {
        const auto* info = find(inputs, name);
        info = info != nullptr ? info : find(outputs, name);
        return info != nullptr ? info->dtype : DType::kFloat32;
    }
    std::vector<int64_t> tensor_shape(const std::string& name) const override {
        const auto* info = find(inputs, name);
        info = info != nullptr ? info : find(outputs, name);
        return info != nullptr ? info->shape : std::vector<int64_t>{};
    }
    std::vector<int64_t> input_profile_shape(const std::string&, int32_t,
                                             ProfileShapeSelector selector) const override {
        return {selector == ProfileShapeSelector::kMin ? profile_min : profile_max};
    }
    int32_t optimization_profile_count() const override { return profiles; }
    void* device_ptr(const std::string&) const override { return nullptr; }
    void bind_external(const std::string&, void*) override {}
    void bind_external(const std::string&, void*, const std::vector<int64_t>&) override {}
    int32_t input_rank(const std::string& name) const override {
        const auto* info = find(inputs, name);
        return info != nullptr ? static_cast<int32_t>(info->shape.size()) : -1;
    }
    bool input_is_dynamic(const std::string& name) const override {
        const auto* info = find(inputs, name);
        return info != nullptr && !info->shape.empty() && info->shape.front() < 0;
    }
    void reset_execution_context() override {}
    void set_timing_label(std::string) override {}
    bool ok() const override { return is_ok; }
    void keep_alive(std::shared_ptr<void>) override {}

  private:
    static const TensorInfo* find(const std::vector<TensorInfo>& list, const std::string& name) {
        for (const auto& info : list)
            if (info.name == name)
                return &info;
        return nullptr;
    }
};

void test_load_validation() {
    const auto g = Geometry::from_json(kRuntime);
    const auto v = Vocabulary::from_json(kVocabulary, g.vocab_size);

    {
        auto eng = std::make_unique<Engine>();
        eng->profile_min = 2321;
        check_throws_exactly<std::runtime_error>([&] { Pipeline(std::move(eng), g, v); },
                                                 "profile does not cover",
                                                 "profile min above min_samples rejected");
    }
    {
        auto eng = std::make_unique<Engine>();
        eng->profile_max = 959999;
        check_throws_exactly<std::runtime_error>([&] { Pipeline(std::move(eng), g, v); },
                                                 "profile does not cover",
                                                 "profile max below max_samples rejected");
    }
    {
        auto eng = std::make_unique<Engine>();
        eng->outputs[0].dtype = DType::kFloat32;
        check_throws_exactly<std::runtime_error>([&] { Pipeline(std::move(eng), g, v); },
                                                 "output frame_ids", "wrong output dtype rejected");
    }
    {
        auto eng = std::make_unique<Engine>();
        eng->profiles = 2;
        check_throws_exactly<std::runtime_error>([&] { Pipeline(std::move(eng), g, v); },
                                                 "one profile", "multiple profiles rejected");
    }
    {
        auto eng = std::make_unique<Engine>();
        eng->outputs[0].shape = {1};
        check_throws_exactly<std::runtime_error>([&] { Pipeline(std::move(eng), g, v); },
                                                 "maximum output frames",
                                                 "mismatched frame_ids shape rejected");
    }
    {
        auto eng = std::make_unique<Engine>();
        eng->inputs[0].shape = {960000};
        eng->outputs[0].shape = {g.output_frames(960000)};
        check_throws_exactly<std::runtime_error>([&] { Pipeline(std::move(eng), g, v); },
                                                 "static input for a variable-length",
                                                 "static input engine rejected for variable range");
    }
    {
        auto eng = std::make_unique<Engine>();
        eng->outputs[0].shape = {-1};
        Pipeline ok_dynamic_neg1(std::move(eng), g, v);
        check(std::string(ok_dynamic_neg1.task()) == "speech_transcription",
              "dynamic input with -1 frame_ids shape accepted");
    }
    {
        auto eng = std::make_unique<Engine>();
        eng->profile_max = 1000000;
        eng->outputs[0].shape = {g.output_frames(960000)};
        check_throws_exactly<std::runtime_error>(
            [&] { Pipeline(std::move(eng), g, v); }, "maximum output frames",
            "frame_ids shape disagreeing with profile max rejected");
    }
    {
        auto fixed_g = g;
        fixed_g.min_samples = 4240;
        fixed_g.max_samples = 4240;
        auto eng = std::make_unique<Engine>();
        eng->profile_min = 4240;
        eng->profile_max = 4240;
        eng->inputs[0].shape = {4240};
        eng->outputs[0].shape = {fixed_g.output_frames(4240)};
        Pipeline ok_fixed(std::move(eng), fixed_g, v);
        check(std::string(ok_fixed.task()) == "speech_transcription",
              "fixed-length profile with matching static frame_ids shape accepted");
    }
    {
        auto fixed_g = g;
        fixed_g.min_samples = 4240;
        fixed_g.max_samples = 4240;
        auto eng = std::make_unique<Engine>();
        eng->profile_min = 4240;
        eng->profile_max = 4240;
        eng->inputs[0].shape = {4240};
        eng->outputs[0].shape = {fixed_g.output_frames(4240) + 1};
        check_throws_exactly<std::runtime_error>(
            [&] { Pipeline(std::move(eng), fixed_g, v); }, "maximum output frames",
            "fixed-length profile with wrong static frame_ids shape rejected");
    }
}

void test_run_and_contract() {
    const auto g = Geometry::from_json(kRuntime);
    const auto v = Vocabulary::from_json(kVocabulary, g.vocab_size);
    auto eng = std::make_unique<Engine>();
    auto* raw = eng.get();
    Pipeline pipeline(std::move(eng), g, v);

    check(std::string(pipeline.task()) == "speech_transcription", "primary task");
    check(pipeline.task_bindings().size() == 1, "one task binding");

    // 4240 samples -> mel = (4240-400)/160 + 1 = 25 -> t1 = 11 -> t2 = 4 frames.
    std::vector<float> clip(4240, 0.1F);
    raw->ids = {0, 4, 5, 6};
    internal::SpeechTranscriptionRequest req{{{clip.data(), clip.size()}, 16000U, 1U}, {}};
    const auto out = pipeline.run(req, {});
    check(raw->seen == 4240, "exact waveform length forwarded");
    check(out.text == "acute PE.", "decoded transcript");
    check(out.token_ids == std::vector<std::int32_t>({4, 5, 6}), "collapsed token ids");

    // Omitted sample_rate uses bundle default.
    internal::SpeechTranscriptionRequest no_rate{{{clip.data(), clip.size()}, std::nullopt, 1U},
                                                 {}};
    const auto out2 = pipeline.run(no_rate, {});
    check(out2.text == "acute PE.", "default sample rate accepted");

    // Sentinel id == vocab_size (from non-finite logit guard) must throw.
    raw->ids = {0, 4, 8, 6};
    check_throws_exactly<std::runtime_error>(
        [&] { pipeline.run(req, {}); }, "outside the vocabulary", "sentinel frame id rejected");

    // Wrong frame count returned by engine must throw.
    raw->ids = {0, 4, 5};
    check_throws_exactly<std::runtime_error>([&] { pipeline.run(req, {}); },
                                             "did not return 4 int32 frame ids",
                                             "frame count mismatch rejected");
    raw->ids = {0, 4, 5, 6};

    // Contract rejections.
    internal::SpeechTranscriptionRequest with_lang = req;
    with_lang.source_language = "en";
    check_throws_exactly<std::invalid_argument>([&] { pipeline.run(with_lang, {}); },
                                                "omit source_language", "source_language rejected");

    internal::SpeechTranscriptionRequest bad_rate{{{clip.data(), clip.size()}, 48000U, 1U}, {}};
    check_throws_exactly<std::invalid_argument>([&] { pipeline.run(bad_rate, {}); }, "16000 Hz",
                                                "wrong sample rate rejected");

    std::vector<float> too_short(2319, 0.0F);
    internal::SpeechTranscriptionRequest short_req{
        {{too_short.data(), too_short.size()}, 16000U, 1U}, {}};
    check_throws_exactly<std::invalid_argument>([&] { pipeline.run(short_req, {}); },
                                                "2320 to 960000", "short clip rejected");

    std::vector<float> bad_nan(4240, 0.0F);
    bad_nan[100] = std::numeric_limits<float>::quiet_NaN();
    internal::SpeechTranscriptionRequest nan_req{{{bad_nan.data(), bad_nan.size()}, 16000U, 1U},
                                                 {}};
    check_throws_exactly<std::invalid_argument>([&] { pipeline.run(nan_req, {}); }, "non-finite",
                                                "NaN sample rejected");
}

} // namespace

int main() {
    test_load_validation();
    test_run_and_contract();
    if (failures == 0)
        std::printf("PASS: lasr pipeline tests\n");
    return failures == 0 ? 0 : 1;
}
