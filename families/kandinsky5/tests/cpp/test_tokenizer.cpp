/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/kandinsky5/runtime/pipeline.h"

#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct EncodersReached {};

class AdmissionEngine final : public trtmc::ITrtModule {
  public:
    using Forward = std::function<trtmc::TensorMap(const trtmc::TensorMap&)>;
    explicit AdmissionEngine(Forward forward = {}) : forward_(std::move(forward)) {}
    trtmc::TensorMap forward(const trtmc::TensorMap& inputs) override {
        if (!forward_)
            unexpected();
        return forward_(inputs);
    }
    trtmc::DeviceTensorMap forward_device(const trtmc::DeviceTensorMap&) override { unexpected(); }
    void forward_device_async(const trtmc::DeviceTensorMap&) override { unexpected(); }
    void forward_async(const trtmc::TensorMap&) override { unexpected(); }
    void sync() override { unexpected(); }
    cudaStream_t stream() const override { unexpected(); }
    void enable_cuda_graph() override { unexpected(); }
    bool cuda_graph_active() const override { unexpected(); }
    bool cuda_graph_captured() const override { unexpected(); }
    int32_t profile_idx() const override { unexpected(); }
    std::vector<trtmc::TensorInfo> input_info() const override { unexpected(); }
    std::vector<trtmc::TensorInfo> output_info() const override { unexpected(); }
    bool has_input(const std::string&) const override { unexpected(); }
    bool has_output(const std::string&) const override { unexpected(); }
    trtmc::DType tensor_dtype(const std::string&) const override { unexpected(); }
    std::vector<int64_t> tensor_shape(const std::string&) const override { unexpected(); }
    std::vector<int64_t> input_profile_shape(const std::string&, int32_t,
                                             trtmc::ProfileShapeSelector) const override {
        unexpected();
    }
    int32_t optimization_profile_count() const override { unexpected(); }
    void* device_ptr(const std::string&) const override { unexpected(); }
    void bind_external(const std::string&, void*) override { unexpected(); }
    void bind_external(const std::string&, void*, const std::vector<int64_t>&) override {
        unexpected();
    }
    int32_t input_rank(const std::string&) const override { unexpected(); }
    bool input_is_dynamic(const std::string&) const override { unexpected(); }
    void reset_execution_context() override { unexpected(); }
    void set_timing_label(std::string) override { unexpected(); }
    bool ok() const override { return true; }
    void keep_alive(std::shared_ptr<void>) override { unexpected(); }

  private:
    Forward forward_;
    [[noreturn]] static void unexpected() {
        throw std::logic_error("Unexpected admission-test engine operation");
    }
};

void test_pipeline_prompt_admission(const std::string& clip_json, const std::string& qwen_json) {
    using namespace trtmc;
    using namespace trtmc::kandinsky5;

    RuntimeConfig config{};
    config.height = config.width = 1024;
    config.latent_channels = 16;
    config.latent_side = 128;
    config.text_tokens = 512;
    config.text_width = 3584;
    config.prompt_prefix.assign(41, 'd');
    config.clip_pad_token_id = 1;
    config.schedules.resize(1001);
    for (std::size_t count = 1; count < config.schedules.size(); ++count)
        config.schedules[count].assign(count, {1.0F, -1.0F});

    float conditioning[3584]{};
    Pipeline pipeline(
        std::make_unique<AdmissionEngine>([&](const TensorMap& inputs) {
            const auto& tensor = inputs.at("input_ids");
            if (tensor.dtype != DType::kInt32 || tensor.shape != std::vector<int64_t>{1, 42} ||
                static_cast<const int32_t*>(tensor.data)[41] != 0)
                throw std::runtime_error("Qwen did not encode the decoded ASCII letter");
            return TensorMap{{"conditioning", {conditioning, {1, 1, 3584}, DType::kFloat32}}};
        }),
        std::make_unique<AdmissionEngine>([](const TensorMap& inputs) -> TensorMap {
            const auto& tensor = inputs.at("input_ids");
            if (tensor.dtype != DType::kInt32 || tensor.shape != std::vector<int64_t>{1, 77})
                throw std::runtime_error("CLIP input shape disagrees with the tokenizer profile");
            const auto* ids = static_cast<const int32_t*>(tensor.data);
            if (ids[0] != 0 || ids[1] != 2 || ids[2] != 1)
                throw std::runtime_error("CLIP did not encode the decoded ASCII letter");
            throw EncodersReached{};
        }),
        std::make_unique<AdmissionEngine>(), std::make_unique<AdmissionEngine>(),
        CreateBpeTokenizer(qwen_json.data(), qwen_json.size(), false),
        CreateBpeTokenizer(clip_json.data(), clip_json.size(), true), std::move(config));

    auto expect_rejected = [&](const internal::TextToImageRequest& request,
                               std::string_view expected_error) {
        try {
            pipeline.run(request, {});
            throw std::runtime_error("Unsupported request reached the runtime");
        } catch (const std::invalid_argument& error) {
            if (std::string_view(error.what()) != expected_error)
                throw;
        }
    };

    expect_rejected({"a\xc2\xa0"
                     "b"},
                    "kandinsky5 currently accepts ASCII prompts");
    expect_rejected({"&#193;"}, "kandinsky5 requires ASCII after HTML entity decoding");

    constexpr std::size_t max_prompt_bytes = 64 * 1024;
    std::string largest_prompt(max_prompt_bytes - 5, ' ');
    largest_prompt += "&#65;";
    expect_rejected({largest_prompt + " "}, "kandinsky5 prompt exceeds 64 KiB before cleanup");

    std::vector<float> replay(16 * 128 * 128, 0.0F);
    expect_rejected({"&#65;", {replay.data(), replay.size() - 1}},
                    "kandinsky5 replay requires NCHW [1,16,128,128]");
    for (float invalid :
         {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
        replay.back() = invalid;
        expect_rejected({"&#65;", {replay.data(), replay.size()}},
                        "kandinsky5 replay values must be finite");
    }
    replay.back() = 0.0F;
    for (const auto& request :
         {internal::TextToImageRequest{"&#65;"},
          internal::TextToImageRequest{largest_prompt, {replay.data(), replay.size()}}}) {
        try {
            pipeline.run(request, {});
        } catch (const EncodersReached&) {
            continue;
        }
        throw std::runtime_error("Valid request did not reach both encoders");
    }
}

} // namespace

int main() {
    const std::string json =
        R"json({"model": {"type": "BPE", "vocab": {"<|startoftext|>": 0, "<|endoftext|>": 1, "a</w>": 2, "r": 3, "e": 4, "d</w>": 5, "re": 6, "red</w>": 7, ".</w>": 8, "Ġ</w>": 9}, "merges": ["r e", "re d</w>"], "end_of_word_suffix": "</w>"}, "normalizer": {"type": "Sequence", "normalizers": [{"type": "Replace", "pattern": {"Regex": "\\s+"}, "content": " "}, {"type": "Lowercase"}]}, "pre_tokenizer": {"type": "Sequence", "pretokenizers": [{"type": "Split", "pattern": {"Regex": "'s|'t|'re|'ve|'m|'ll|'d|[\\p{L}]+|[\\p{N}]|[^\\s\\p{L}\\p{N}]+"}, "behavior": "Removed", "invert": true}, {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true}]}, "post_processor": {"type": "RobertaProcessing", "cls": ["<|startoftext|>", 0], "sep": ["<|endoftext|>", 1]}, "added_tokens": [{"id": 0, "content": "<|startoftext|>", "special": true}, {"id": 1, "content": "<|endoftext|>", "special": true}]})json";
    auto tokenizer = trtmc::kandinsky5::CreateBpeTokenizer(json.data(), json.size(), true);
    if (tokenizer->encode("A \tRED.") != std::vector<int32_t>{0, 2, 7, 8, 1})
        return 1;
    if (tokenizer->encode("") != std::vector<int32_t>{0, 1})
        return 1;
    if (tokenizer->encode(" \t\n") != std::vector<int32_t>{0, 1})
        return 1;
    const auto clean = trtmc::kandinsky5::clean_prompt(" \tA  Red\n");
    if (clean != "A Red")
        return 1;
    const auto entities = trtmc::kandinsky5::clean_prompt(" A&amp;nbsp; &amp;amp; &#x52;ed ");
    if (entities != "A & Red")
        return 1;
    if (trtmc::kandinsky5::clean_prompt("A&emsp;&Tab;&#10;B") != "A B")
        return 1;
    if (trtmc::kandinsky5::clean_prompt("&notit; &#128; &#0; &noentity;") != "¬it; € � &noentity;")
        return 1;
    if (trtmc::kandinsky5::clean_prompt("\x1c"
                                        "A \x1c  B\x1f") != "A \x1c B")
        return 1;
    if (tokenizer->encode(entities) != tokenizer->encode("A & Red"))
        return 1;
    const std::string qwen_json =
        R"json({"model":{"type":"BPE","vocab":{"A":0,"Ġ":1,"R":2,"e":3,"d":4,"Re":5,"Red":6,"ĠRed":7},"merges":["R e","Re d","Ġ Red"]}})json";
    auto qwen = trtmc::kandinsky5::CreateBpeTokenizer(qwen_json.data(), qwen_json.size(), false);
    if (qwen->encode(clean) != std::vector<int32_t>{0, 7})
        return 1;
    test_pipeline_prompt_admission(json, qwen_json);
    return 0;
}
