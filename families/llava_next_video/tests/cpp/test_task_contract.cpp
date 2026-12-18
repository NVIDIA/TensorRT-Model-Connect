/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/llava_next_video/runtime/pipeline.h"

#include <algorithm>
#include <array>
#include <iostream>
#include <limits>
#include <stdexcept>

// Tokenization is checked against the pinned SentencePiece model in the checkpoint suite.
namespace trtmc::llava_next_video {
Tokenizer::Tokenizer(std::string_view) {}
std::vector<std::int32_t> Tokenizer::encode_prompt(const std::string& text) const {
    std::vector<std::int32_t> ids{1};
    ids.insert(ids.end(), 288, 32000);
    ids.push_back(text == "reverse" ? 4 : 3);
    return ids;
}
std::string Tokenizer::decode(const std::vector<std::int32_t>& ids) const {
    std::string out;
    for (auto id : ids)
        if (id != 2)
            out += std::to_string(id);
    return out;
}
} // namespace trtmc::llava_next_video
namespace {
namespace llava = trtmc::llava_next_video;
using namespace trtmc;
class Module final : public ITrtModule {
  public:
    explicit Module(bool vision) : vision_(vision), buffer_(vision ? 2 * 144 * 4096 : 32064) {}
    int calls{};
    TensorMap forward(const TensorMap& inputs) override {
        ++calls;
        if (vision_) {
            const auto& pixels = inputs.at("pixel_values");
            if (pixels.shape != std::vector<std::int64_t>{2, 3, 336, 336})
                throw std::runtime_error("wrong video shape");
            const auto* rgb = static_cast<float*>(pixels.data);
            buffer_.front() = rgb[0];
            buffer_.back() = rgb[3 * 336 * 336];
            return {{"video_features", {buffer_.data(), {2, 144, 4096}, DType::kFloat32}}};
        }
        const auto* index = static_cast<int32_t*>(inputs.at("video_indices").data);
        const auto* ids = static_cast<int32_t*>(inputs.at("input_ids").data);
        for (int i = 1; i <= 288; ++i)
            if (index[i] != i - 1 || ids[i] != 32000)
                throw std::runtime_error("wrong video placeholder positions");
        const auto* features = static_cast<float*>(inputs.at("video_features").data);
        int32_t last = *static_cast<int32_t*>(inputs.at("last_index").data);
        const int next = last == 289 ? (features[0] < features[288 * 4096 - 1] ? 7 : 8) : 2;
        std::fill(buffer_.begin(), buffer_.end(), 0);
        buffer_[next] = 1;
        return {{"logits", {buffer_.data(), {1, 1, 32064}, DType::kFloat32}}};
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
    bool has_input(const std::string&) const override { return false; }
    bool has_output(const std::string&) const override { return false; }
    trtmc::DType tensor_dtype(const std::string&) const override { return trtmc::DType::kFloat32; }
    std::vector<std::int64_t> tensor_shape(const std::string&) const override { return {}; }
    std::vector<int64_t> input_profile_shape(const std::string&, int32_t,
                                             trtmc::ProfileShapeSelector) const override {
        return {};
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

  private:
    bool vision_;
    std::vector<float> buffer_;
};
void check(bool value, const char* message) {
    if (!value)
        throw std::runtime_error(message);
}
void test() {
    auto vision = std::make_unique<Module>(true);
    auto decoder = std::make_unique<Module>(false);
    auto* v = vision.get();
    auto* d = decoder.get();
    llava::Config c;
    c.mean = {0, 0, 0};
    c.standard_deviation = {1, 1, 1};
    llava::Pipeline model(std::move(vision), std::move(decoder), llava::Tokenizer("fixture"), c);
    auto bindings = model.task_bindings();
    check(bindings.size() == 1 && bindings[0].key.id == "video_text_to_text" &&
              bindings[0].key.major == 1 && bindings[0].key.minor == 0,
          "wrong Task");
    auto* task = static_cast<internal::IVideoTextToText*>(bindings[0].implementation);
    std::vector<std::uint8_t> dark(336 * 336 * 3, 0);
    std::vector<float> bright(dark.size(), 1.0F);
    std::array<internal::ImageView, 2> frames{
        {{dark.data(), dark.size(), 336, 336, 3, internal::ImageFormat::UInt8},
         {bright.data(), bright.size() * sizeof(float), 336, 336, 3,
          internal::ImageFormat::Float32}}};
    const internal::VideoView video{{frames.data(), frames.size()}, {}};
    internal::VideoTextPart parts[] = {video, internal::TextPartView{"describe"}};
    const internal::VideoTextMessage msg{internal::MessageRole::User, {parts, 2}};
    const internal::VideoTextToTextRequest request{{&msg, 1}};
    auto first = task->run(request, {});
    check(first.text == "7" && first.token_ids == std::vector<int32_t>{7, 2},
          "incorrect ordered greedy frames");
    std::swap(frames[0], frames[1]);
    auto second = task->run(request, {});
    check(second.text == "8" && second.token_ids == std::vector<int32_t>{8, 2},
          "reversing frames did not change result");
    const int before = v->calls + d->calls;
    const internal::ConfigEntry bad_options[] = {{"max_new_tokens", std::int64_t{0}},
                                                 {"max_new_tokens", std::int64_t{129}},
                                                 {"seed", std::numeric_limits<std::int64_t>::max()},
                                                 {"generation_mode", std::string_view{"raw"}},
                                                 {"eos_token_id", std::int64_t{3}},
                                                 {"use_chat_template", false},
                                                 {"top_k", std::int64_t{2}}};
    for (const auto& field : bad_options) {
        try {
            (void)task->run(request, {&field, 1});
            throw std::runtime_error("accepted invalid config");
        } catch (const internal::ConfigError&) {
        }
    }
    auto invalid = [&]() {
        try {
            (void)task->run(request, {});
            return false;
        } catch (const std::invalid_argument&) {
            return true;
        }
    };
    const std::string oversized(256 * 1024 + 1, 'x');
    parts[1] = internal::TextPartView{oversized};
    check(invalid(), "accepted oversized text");
    parts[1] = internal::TextPartView{"describe"};
    const auto good = frames[0];
    frames[0].byte_size--;
    check(invalid(), "accepted short frame");
    frames[0] = good;
    alignas(float) std::uint8_t unaligned[5]{};
    frames[0].data = unaligned + 1;
    check(invalid(), "accepted unaligned float frame");
    frames[0] = good;
    std::swap(parts[0], parts[1]);
    check(invalid(), "accepted instruction before video");
    std::swap(parts[0], parts[1]);
    const double times[] = {0.0, 0.5};
    parts[0] = internal::VideoView{{frames.data(), frames.size()}, {times, 2}};
    check(invalid(), "accepted unsupported frame timestamps");
    parts[0] = video;
    check(v->calls + d->calls == before, "invalid request entered engines");
    std::swap(frames[0], frames[1]);
    check(task->run(request, {}).token_ids == first.token_ids, "request failed to recover");
}
} // namespace
int main() {
    try {
        test();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
