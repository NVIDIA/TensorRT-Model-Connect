/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/fun_asr_nano/runtime/pipeline.h"

#include <limits>
#include <stdexcept>
#include <vector>

namespace {

class Engine final : public trtmc::ITrtModule {
  public:
    explicit Engine(bool audio) : audio_(audio), output_(audio ? 67 * 1024 : 151936, 0.F) {}
    trtmc::TensorMap forward(const trtmc::TensorMap& inputs) override {
        if (audio_) {
            if (inputs.at("input_features").shape != std::vector<int64_t>{1, 67, 560})
                throw std::runtime_error("incorrect audio feature shape");
            const auto* mask = static_cast<const float*>(inputs.at("input_features_mask").data);
            if (mask[0] != 1.F || mask[1] != 0.F)
                throw std::runtime_error("expected exactly one valid feature frame");
            output_[0] = 0.75F;
            return {{"audio_embeddings", {output_.data(), {1, 67, 1024}, trtmc::DType::kFloat32}}};
        }
        const auto* ids = static_cast<const std::int32_t*>(inputs.at("input_ids").data);
        const auto last = *static_cast<const std::int32_t*>(inputs.at("last_position").data);
        const auto* indices = static_cast<const std::int32_t*>(inputs.at("audio_indices").data);
        if (ids[0] < 2 || ids[0] > 5 || ids[1] != 151646 || ids[2] != 7 || indices[1] != 0 ||
            *static_cast<const float*>(inputs.at("audio_embeddings").data) != 0.75F)
            throw std::runtime_error("incorrect language prefix or audio conditioning");
        std::fill(output_.begin(), output_.end(), 0.F);
        output_[last == 2 ? ids[0] : 151645] = 1.F;
        return {{"logits", {output_.data(), {1, 151936}, trtmc::DType::kFloat32}}};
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
    std::vector<trtmc::TensorInfo> input_info() const override { return {}; }
    std::vector<trtmc::TensorInfo> output_info() const override { return {}; }
    bool has_input(const std::string& name) const override { return name == "input_ids"; }
    bool has_output(const std::string& name) const override { return name == "logits"; }
    trtmc::DType tensor_dtype(const std::string&) const override { return trtmc::DType::kFloat32; }
    std::vector<int64_t> tensor_shape(const std::string&) const override { return {}; }
    std::vector<int64_t> input_profile_shape(const std::string&, int32_t,
                                             trtmc::ProfileShapeSelector) const override {
        return {};
    }
    int32_t optimization_profile_count() const override { return 1; }
    void* device_ptr(const std::string&) const override { return nullptr; }
    void bind_external(const std::string&, void*) override {}
    void bind_external(const std::string&, void*, const std::vector<int64_t>&) override {}
    int32_t input_rank(const std::string&) const override { return 4; }
    bool input_is_dynamic(const std::string&) const override { return false; }
    void reset_execution_context() override {}
    void set_timing_label(std::string) override {}
    bool ok() const override { return true; }
    void keep_alive(std::shared_ptr<void>) override {}

  private:
    bool audio_;
    std::vector<float> output_;
};

} // namespace

int main() {
    using namespace trtmc;
    using namespace trtmc::internal;
    fun_asr_nano::Config config;
    config.fbank.window.assign(400, 1.F);
    config.fbank.mel_filters.assign(80 * 257, 1.F);
    config.tokens.resize(151936);
    config.prefixes = {{"", {2}}, {"en", {3}}, {"zh", {4}}, {"ja", {5}}};
    config.suffix = {7};
    for (int i = 2; i <= 5; ++i)
        config.tokens[i] = {static_cast<std::uint8_t>('0' + i)};
    fun_asr_nano::Pipeline model(std::make_unique<Engine>(true), std::make_unique<Engine>(false),
                                 std::move(config));
    const auto bindings = model.task_bindings();
    if (model.task() != ISpeechTranscription::kTask || bindings.size() != 1 ||
        bindings[0].key.id != ISpeechTranscription::kTask || bindings[0].key.major != 1 ||
        bindings[0].key.minor != 0 ||
        bindings[0].implementation != static_cast<ISpeechTranscription*>(&model))
        return 1;
    auto& task = *static_cast<ISpeechTranscription*>(bindings[0].implementation);
    std::vector<float> pcm(400, 0.F);
    AudioView input{{pcm.data(), pcm.size()}, std::nullopt, 1};
    const auto english = task.run({input, std::nullopt}, {});
    if (english.text != "3" || english.token_ids != std::vector<std::int32_t>{3, 151645})
        return 1;
    const ConfigEntry limit[] = {{"max_output_tokens", std::int64_t{1}}};
    for (const auto& [language, id] :
         std::initializer_list<std::pair<std::string_view, int>>{{"auto", 2},
                                                                 {"en", 3},
                                                                 {"english", 3},
                                                                 {"英文", 3},
                                                                 {"zh", 4},
                                                                 {"chinese", 4},
                                                                 {"中文", 4},
                                                                 {"ja", 5},
                                                                 {"japanese", 5},
                                                                 {"日文", 5}}) {
        const auto result = task.run({input, language}, limit);
        if (result.token_ids != std::vector<int>{id} || result.text != std::to_string(id))
            return 1;
    }
    pcm[0] = std::numeric_limits<float>::infinity();
    try {
        task.run({input, "en"}, {});
        return 1;
    } catch (const std::invalid_argument&) {
    }
    pcm[0] = 0.F;
    return task.run({input, std::nullopt}, {}).token_ids == english.token_ids ? 0 : 1;
}
