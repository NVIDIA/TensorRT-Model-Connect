/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/anima/runtime/pipeline.h"

#include <algorithm>
#include <stdexcept>

namespace {
using namespace trtmc;
using Json = nlohmann::json;

void check(bool value) {
    if (!value)
        throw std::runtime_error("Anima image Task contract failed");
}

Json bpe_description() {
    Json vocab = Json::object();
    int extra = 0;
    for (int byte = 0; byte < 256; ++byte) {
        const bool direct =
            (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) || byte >= 174;
        std::string symbol;
        icu::UnicodeString(static_cast<UChar32>(direct ? byte : 256 + extra++))
            .toUTF8String(symbol);
        vocab[symbol] = byte;
    }
    return Json({{"model",
                  {{"type", "BPE"},
                   {"unk_token", nullptr},
                   {"byte_fallback", false},
                   {"ignore_merges", false},
                   {"vocab", std::move(vocab)},
                   {"merges", Json::array()}}},
                 {"normalizer", {{"type", "NFC"}}},
                 {"added_tokens", Json::array()},
                 {"pre_tokenizer",
                  {{"pretokenizers", Json::array({{{"type", "Split"},
                                                   {"behavior", "Isolated"},
                                                   {"invert", false},
                                                   {"pattern", {{"Regex", ".+"}}}},
                                                  {{"type", "ByteLevel"},
                                                   {"add_prefix_space", false},
                                                   {"use_regex", false}}})}}}});
}

anima::T5Tokenizer t5() {
    Json vocab = Json::array({{"<pad>", 0}, {"</s>", 0}, {"<unk>", 0}});
    for (int i = 3; i < 32100; ++i)
        vocab.push_back({"piece" + std::to_string(i), -1});
    return anima::T5Tokenizer(
        {{"model",
          {{"type", "Unigram"},
           {"unk_id", 2},
           {"byte_fallback", false},
           {"vocab", std::move(vocab)}}},
         {"added_tokens", Json::array()},
         // A single empty normalization trie node. No fixture text is rewritten.
         {"normalizer", {{"type", "Precompiled"}, {"precompiled_charsmap", "BAAAAAAAAAA="}}}});
}

class Engine final : public ITrtModule {
  public:
    explicit Engine(int stage) : stage_(stage) {}
    TensorMap forward(const TensorMap& input) override {
        ++calls;
        if (stage_ == 0) {
            check(input.at("input_ids").shape == std::vector<int64_t>({1, 64}));
            return result("text_hidden", {1, 64, 1024}, 0);
        }
        if (stage_ == 1) {
            check(input.at("source_hidden").shape == std::vector<int64_t>({1, 64, 1024}));
            return result("conditioning", {1, 512, 1024}, 0);
        }
        if (stage_ == 2) {
            check(input.at("conditioning").shape == std::vector<int64_t>({1, 512, 1024}));
            return result("noise", {1, 16, 1, 8, 8}, 0);
        }
        if (stage_ == 3) {
            check(*static_cast<const float*>(input.at("guidance").data) == 4.F);
            return result("next_latents", {1, 16, 1, 8, 8},
                          *static_cast<const float*>(input.at("latents").data));
        }
        return result("decoded", {1, 3, 1, 64, 64},
                      *static_cast<const float*>(input.at("latent_input").data));
    }
    int calls{0};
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
    bool has_input(const std::string&) const override { return false; }
    bool has_output(const std::string&) const override { return false; }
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
    TensorMap result(const char* name, std::vector<int64_t> shape, float value) {
        std::size_t count = 1;
        for (auto n : shape)
            count *= n;
        values_.assign(count, value);
        return {{name, {values_.data(), std::move(shape), DType::kFloat32}}};
    }
    int stage_;
    std::vector<float> values_;
};
} // namespace

int main() {
    using namespace trtmc;
    using namespace trtmc::internal;
    anima::Modules modules;
    std::array<Engine*, 5> engines{};
    for (std::size_t i = 0; i < modules.size(); ++i) {
        auto stage = std::make_unique<Engine>(static_cast<int>(i));
        engines[i] = stage.get();
        modules[i] = std::move(stage);
    }
    anima::Schedules schedules;
    for (int n = 1; n <= 8; ++n)
        for (int i = 0; i < n; ++i)
            schedules[n].push_back({1 - static_cast<float>(i) / n, -1.F / n});
    const auto vocabulary = bpe_description();
    auto bad_id = vocabulary;
    bad_id["model"]["vocab"]["a"] = 151936;
    try {
        (void)anima::BpeTokenizer(bad_id);
        return 1;
    } catch (const std::invalid_argument&) {
    }
    auto empty_token = vocabulary;
    empty_token["added_tokens"].push_back({{"id", 1},
                                           {"content", ""},
                                           {"single_word", false},
                                           {"normalized", false},
                                           {"lstrip", false},
                                           {"rstrip", false}});
    try {
        (void)anima::BpeTokenizer(empty_token);
        return 1;
    } catch (const std::invalid_argument&) {
    }
    anima::Pipeline model(std::move(modules), anima::BpeTokenizer(vocabulary), t5(),
                          std::move(schedules));
    const auto binding = model.task_bindings();
    check(binding.size() == 1 && binding[0].key.id == ITextToImage::kTask &&
          binding[0].key.major == 1 && binding[0].key.minor == 0 &&
          binding[0].implementation == static_cast<ITextToImage*>(&model));
    auto& task = *static_cast<ITextToImage*>(binding[0].implementation);
    std::vector<float> latent(1024, 0.25F);
    const TextToImageRequest request{"a", {latent.data(), latent.size()}};
    try {
        (void)task.run({"a", {latent.data(), 1}}, {});
        return 1;
    } catch (const std::invalid_argument&) {
    }
    alignas(float) std::array<unsigned char, 1024 * sizeof(float) + 1> unaligned{};
    try {
        (void)task.run({"a", {reinterpret_cast<const float*>(unaligned.data() + 1), 1024}}, {});
        return 1;
    } catch (const std::invalid_argument&) {
    }
    const ConfigEntry bad{"seed", std::int64_t{INT64_MAX}};
    try {
        (void)task.run(request, {&bad, 1});
        return 1;
    } catch (const ConfigError&) {
    }
    for (auto* engine : engines)
        check(engine->calls == 0);
    const auto image = task.run(request, {});
    check(image.num_frames == 1 && image.width == 64 && image.height == 64 && image.channels == 3);
    check(image.pixels == std::vector<float>(64 * 64 * 3, 0.625F));
    check(engines[0]->calls == 2 && engines[1]->calls == 2 && engines[2]->calls == 8 &&
          engines[3]->calls == 4 && engines[4]->calls == 1);
}
