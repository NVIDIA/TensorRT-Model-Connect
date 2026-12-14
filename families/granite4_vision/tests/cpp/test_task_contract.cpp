/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/granite4_vision/runtime/pipeline.h"

#include <algorithm>
#include <array>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <unicode/unistr.h>

namespace {
using namespace trtmc;
using namespace trtmc::internal;
using Json = nlohmann::json;
void check(bool value, const char* message) {
    if (!value)
        throw std::runtime_error(message);
}
// A byte vocabulary and the real image/control tokens exercise the production tokenizer.
Json tokenizer_description() {
    Json vocab = Json::object();
    int extra = 0;
    for (int byte = 0; byte < 256; ++byte) {
        const bool direct =
            (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) || byte >= 174;
        std::string piece;
        icu::UnicodeString(static_cast<UChar32>(direct ? byte : 256 + extra++)).toUTF8String(piece);
        vocab[piece] = byte;
    }
    Json added = Json::array();
    for (const auto& [token, id] :
         std::initializer_list<std::pair<const char*, int>>{{"<image>", 100266},
                                                            {"<|end_of_text|>", 100257},
                                                            {"<|start_of_role|>", 100260},
                                                            {"<|end_of_role|>", 100261}})
        added.push_back({{"content", token},
                         {"id", id},
                         {"special", true},
                         {"normalized", false},
                         {"lstrip", false},
                         {"rstrip", false},
                         {"single_word", false}});
    Json split = {{"type", "Split"},
                  {"behavior", "Removed"},
                  {"invert", true},
                  {"pattern", {{"Regex", "(?s).+"}}}};
    Json bytes = {{"type", "ByteLevel"}, {"add_prefix_space", false}, {"use_regex", false}};
    return {{"model",
             {{"type", "BPE"},
              {"unk_token", nullptr},
              {"byte_fallback", false},
              {"ignore_merges", false},
              {"vocab", vocab},
              {"merges", Json::array()}}},
            {"normalizer", nullptr},
            {"added_tokens", added},
            {"pre_tokenizer", {{"pretokenizers", Json::array({split, bytes})}}}};
}
class Module final : public ITrtModule {
  public:
    explicit Module(bool vision) : vision_(vision), buffer_(100352) {}
    int calls{};
    TensorMap forward(const TensorMap& inputs) override {
        ++calls;
        const std::array<int, 8> layers{9, 6, 3, 0, 12, 15, 18, 21};
        if (vision_) {
            const auto& image = inputs.at("pixel_values");
            check(image.shape == std::vector<int64_t>{2, 3, 384, 384}, "wrong paired input views");
            const auto* pixels = static_cast<const float*>(image.data);
            check(pixels[0] == pixels[3 * 384 * 384], "the two checkpoint views differ");
            TensorMap outputs;
            for (size_t i = 0; i < layers.size(); ++i) {
                auto& features = features_[i];
                features.front() = pixels[0] + layers[i];
                outputs["features_" + std::to_string(layers[i])] = {
                    features.data(), {1, 300, 2}, DType::kFloat32};
            }
            return outputs;
        }
        const auto* ids = static_cast<const int32_t*>(inputs.at("input_ids").data);
        const auto last = *static_cast<const int32_t*>(inputs.at("last_index").data);
        const auto* indices = static_cast<const int32_t*>(inputs.at("image_indices").data);
        const auto image = std::find(ids, ids + last + 1, 100266);
        check(image != ids + last + 1 && std::count(ids, ids + last + 1, 100266) == 300,
              "wrong number of image slots");
        for (int i = 0; i < 300; ++i)
            check(indices[image - ids + i] == i, "wrong deepstack image index");
        const auto sign = *static_cast<const float*>(inputs.at("features_0").data);
        for (auto layer : layers) {
            const auto& features = inputs.at("features_" + std::to_string(layer));
            check(features.shape == std::vector<int64_t>{300, 2} &&
                      *static_cast<const float*>(features.data) == sign + layer,
                  "incorrect deepstack layer feature");
        }
        const auto next = ids[last] == 'A' || ids[last] == 'B' ? 100257 : (sign > 0 ? 'A' : 'B');
        std::fill(buffer_.begin(), buffer_.end(), 0);
        buffer_[next] = 1;
        return {{"logits", {buffer_.data(), {1, 1, 100352}, DType::kFloat32}}};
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
    std::array<std::array<float, 600>, 8> features_{};
};
} // namespace
int main() {
    try {
        auto vision = std::make_unique<Module>(true), text = std::make_unique<Module>(false);
        auto* v = vision.get();
        auto* t = text.get();
        granite4_vision::Config geometry;
        geometry.hidden_size = 2;
        geometry.feature_layers = {9, 6, 3, 0, 12, 15, 18, 21};
        geometry.mean = {.5F, .5F, .5F};
        geometry.standard_deviation = geometry.mean;
        granite4_vision::Pipeline model(std::move(vision), std::move(text),
                                        granite4_vision::Tokenizer(tokenizer_description()),
                                        geometry);
        auto bindings = model.task_bindings();
        check(bindings.size() == 1 && bindings[0].key.id == IImagesTextToText::kTask &&
                  bindings[0].key.major == 1 && bindings[0].key.minor == 0,
              "wrong Granite Vision task");
        auto& api = *static_cast<IImagesTextToText*>(bindings.front().implementation);
        std::vector<uint8_t> bytes(384 * 384 * 3, 255);
        std::vector<float> floats(bytes.size(), 0.F);
        ImageView image{bytes.data(), bytes.size(), 384, 384, 3, ImageFormat::UInt8};
        std::array<ImagesTextPart, 2> parts{image, TextPartView{"Q"}};
        const ImagesTextMessage user{MessageRole::User, {parts.data(), parts.size()}};
        const ConfigEntry controls[] = {{"max_new_tokens", int64_t{2}}, {"seed", int64_t{42}}};
        auto run = [&] { return api.run({{&user, 1}, {}}, controls); };
        const auto first = run();
        check(first.text == "A" && first.token_ids == std::vector<int32_t>{65, 100257},
              "wrong raw continuation or EOS");
        const ConfigEntry template_toggle[] = {{"max_new_tokens", int64_t{2}},
                                               {"use_chat_template", false}};
        check(api.run({{&user, 1}, {}}, template_toggle).token_ids == first.token_ids,
              "legacy template toggle changed the published chat");
        parts[0] = ImageView{floats.data(),       floats.size() * sizeof(float), 384, 384, 3,
                             ImageFormat::Float32};
        check(run().text == "B", "image or template leaked between requests");
        const auto calls = v->calls + t->calls;
        std::swap(parts[0], parts[1]);
        bool rejected = false;
        try {
            (void)run();
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        check(rejected, "reversed image accepted");
        std::swap(parts[0], parts[1]);
        for (float bad : {-0.1F, 1.1F, std::numeric_limits<float>::quiet_NaN()}) {
            floats.front() = bad;
            rejected = false;
            try {
                (void)run();
            } catch (const std::invalid_argument&) {
                rejected = true;
            }
            check(rejected, "invalid RGB accepted");
        }
        floats.front() = 0;
        const ImagesTextPart system = TextPartView{"custom"};
        const ImagesTextMessage chat[] = {{MessageRole::System, {&system, 1}}, user};
        rejected = false;
        try {
            (void)api.run({chat, {}}, controls);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        check(rejected, "custom system message accepted");
        const ConfigEntry bad_mode[] = {{"generation_mode", std::string_view("raw")}};
        rejected = false;
        try {
            (void)api.run({{&user, 1}, {}}, bad_mode);
        } catch (const ConfigError&) {
            rejected = true;
        }
        check(rejected, "raw mode accepted");
        const std::string long_prompt(8193, 'a');
        for (const auto invalid : {std::string_view(long_prompt), std::string_view("<image>"),
                                   std::string_view("<chart2csv>")}) {
            parts[1] = TextPartView{invalid};
            rejected = false;
            try {
                (void)run();
            } catch (const std::invalid_argument&) {
                rejected = true;
            }
            check(rejected, "invalid prompt accepted");
        }
        parts[1] = TextPartView{"Q"};
        for (const int64_t bad_limit : {0, 512}) {
            const ConfigEntry invalid_limit[] = {{"max_new_tokens", bad_limit}};
            rejected = false;
            try {
                (void)api.run({{&user, 1}, {}}, invalid_limit);
            } catch (const ConfigError&) {
                rejected = true;
            }
            check(rejected, "out-of-range generation budget accepted");
        }
        const ConfigEntry bad_seed[] = {{"seed", int64_t{INT32_MAX} + 1}};
        rejected = false;
        try {
            (void)api.run({{&user, 1}, {}}, bad_seed);
        } catch (const ConfigError&) {
            rejected = true;
        }
        check(rejected, "oversized seed accepted");
        check(v->calls + t->calls == calls, "an invalid request ran an engine");
        parts[0] = image;
        check(run().token_ids == first.token_ids, "no recovery after a rejected request");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
