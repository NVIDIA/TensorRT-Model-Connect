/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/emu3/runtime/pipeline.h"

#include <algorithm>
#include <numeric>
#include <stdexcept>

namespace {
using namespace trtmc;
using Json = nlohmann::json;
void check(bool value) {
    if (!value)
        throw std::runtime_error("Emu3 image chat contract failed");
}
Json tokenizer_description() {
    Json vocab = Json::object();
    int extra = 0;
    for (int byte = 0; byte < 256; ++byte) {
        const bool direct =
            (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) || byte >= 174;
        std::string spelling;
        icu::UnicodeString(static_cast<UChar32>(direct ? byte : 256 + extra++))
            .toUTF8String(spelling);
        vocab[spelling] = byte;
    }
    Json added = Json::array();
    for (const auto& kv : std::map<std::string, int>{{"<image>", 151646},
                                                     {"<|extra_201|>", 151850},
                                                     {"<|extra_203|>", 151852},
                                                     {"<|image token|>", 151847},
                                                     {"<|image start|>", 151844},
                                                     {"<|image end|>", 151845}})
        added.push_back({{"id", kv.second},
                         {"content", kv.first},
                         {"single_word", false},
                         {"normalized", false},
                         {"lstrip", false},
                         {"rstrip", false},
                         {"special", true}});
    return {{"model",
             {{"type", "BPE"},
              {"unk_token", nullptr},
              {"byte_fallback", false},
              {"ignore_merges", false},
              {"vocab", std::move(vocab)},
              {"merges", Json::array()}}},
            {"normalizer", nullptr},
            {"added_tokens", std::move(added)},
            {"pre_tokenizer",
             {{"type", "ByteLevel"}, {"add_prefix_space", false}, {"use_regex", true}}}};
}
class Engine final : public ITrtModule {
  public:
    explicit Engine(bool visual)
        : visual_(visual), codes_(visual ? 4096 : 0), logits_(visual ? 0 : 184622) {}
    TensorMap forward(const TensorMap& inputs) override {
        ++calls;
        if (visual_) {
            const auto& pixels = inputs.at("pixel_values");
            check(pixels.shape == std::vector<int64_t>{1, 3, 512, 512});
            const auto* rgb = static_cast<const float*>(pixels.data);
            check(rgb[0] == 1.F && rgb[1] == -1.F && rgb[512 * 512] == -1.F);
            for (std::size_t i = 0; i < codes_.size(); ++i)
                codes_[i] = static_cast<int32_t>(i % 2);
            return {{"image_codes", {codes_.data(), {64, 64}, DType::kInt32}}};
        }
        const auto& input = inputs.at("input_ids");
        const auto* ids = static_cast<const int32_t*>(input.data);
        const auto last = *static_cast<const int32_t*>(inputs.at("last_index").data);
        check(input.shape == std::vector<int64_t>{1, 4480} && last >= 4160 && last < 4480);
        const auto* begin = std::find(ids, ids + last + 1, 151854);
        check(ids + last + 1 - begin >= 4160);
        for (int row = 0; row < 64; ++row) {
            for (int col = 0; col < 64; ++col)
                check(begin[row * 65 + col] == 151854 + col % 2);
            check(begin[row * 65 + 64] == 151846);
        }
        std::fill(logits_.begin(), logits_.end(), -1.F);
        logits_[ids[last] == 65 ? 151850 : 65] = 1.F;
        return {{"logits", {logits_.data(), {1, 1, 184622}, DType::kFloat32}}};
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
    bool visual_;
    std::vector<int32_t> codes_;
    std::vector<float> logits_;
};
} // namespace

int main() {
    using namespace trtmc;
    using namespace trtmc::internal;
    const auto tokenizer = tokenizer_description();
    auto bad = tokenizer;
    bad["added_tokens"][0]["content"] = "";
    try {
        (void)emu3::Tokenizer(bad);
        return 1;
    } catch (const std::invalid_argument&) {
    }
    emu3::Config config;
    config.code_to_token.resize(32768);
    std::iota(config.code_to_token.begin(), config.code_to_token.end(), 151854);
    auto vision = std::make_unique<Engine>(true);
    auto* observed = vision.get();
    emu3::Pipeline model(std::move(vision), std::make_unique<Engine>(false),
                         emu3::Tokenizer(tokenizer), std::move(config));
    const auto binding = model.task_bindings();
    check(binding.size() == 1 && binding[0].key.id == IImagesTextToText::kTask &&
          binding[0].key.major == 1 && binding[0].key.minor == 0 &&
          binding[0].implementation == static_cast<IImagesTextToText*>(&model));
    auto& task = *static_cast<IImagesTextToText*>(binding[0].implementation);
    std::vector<uint8_t> pixels(512 * 512 * 3);
    pixels[0] = 255;
    const ImageView image{pixels.data(), pixels.size(), 512, 512, 3, ImageFormat::UInt8};
    const ImagesTextPart parts[] = {image, TextPartView{"Describe."}};
    const ImagesTextMessage user{MessageRole::User, parts};
    const ImagesTextToTextRequest request{{&user, 1}};
    auto result = task.run(request, {});
    check(result.text == "A" && result.token_ids == std::vector<int32_t>{65, 151850});
    const ConfigEntry limit[] = {{"max_new_tokens", std::int64_t{1}}};
    check(task.run(request, limit).token_ids == std::vector<int32_t>{65});
    const auto before = observed->calls;
    for (const ConfigEntry entry : {ConfigEntry{"max_new_tokens", std::int64_t{0}},
                                    ConfigEntry{"eos_token_id", std::int64_t{99}},
                                    ConfigEntry{"seed", std::int64_t{INT64_MAX}}}) {
        try {
            (void)task.run(request, {&entry, 1});
            return 1;
        } catch (const ConfigError&) {
        }
    }
    const ImagesTextMessage partial{MessageRole::User, {parts, 1}};
    try {
        (void)task.run({{&partial, 1}}, {});
        return 1;
    } catch (const std::invalid_argument&) {
    }
    const ImagesTextPart extra_image[] = {image, TextPartView{"<image>"}};
    const ImagesTextMessage injected{MessageRole::User, extra_image};
    try {
        (void)task.run({{&injected, 1}}, {});
        return 1;
    } catch (const std::invalid_argument&) {
    }
    check(observed->calls == before);
    const ConfigEntry greedy[] = {
        {"seed", std::int64_t{42}}, {"top_k", std::int64_t{1}}, {"temperature", 0.0}};
    check(task.run(request, greedy).token_ids == result.token_ids);
}
