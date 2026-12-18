/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/glm4v/runtime/pipeline.h"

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
         std::initializer_list<std::pair<const char*, int>>{{"[gMASK]", 151331},
                                                            {"<sop>", 151333},
                                                            {"<|system|>", 151335},
                                                            {"<|user|>", 151336},
                                                            {"<|assistant|>", 151337},
                                                            {"<|begin_of_image|>", 151339},
                                                            {"<|end_of_image|>", 151340},
                                                            {"<|image|>", 151343},
                                                            {"<|endoftext|>", 151329}})
        added.push_back({{"content", token},
                         {"id", id},
                         {"special", true},
                         {"normalized", false},
                         {"lstrip", false},
                         {"rstrip", false},
                         {"single_word", false}});
    Json split = {{"type", "Split"},
                  {"behavior", "Isolated"},
                  {"invert", false},
                  {"pattern", {{"Regex", "(?s).+"}}}};
    Json bytes = {{"type", "ByteLevel"}, {"add_prefix_space", false}, {"use_regex", false}};
    return {{"model",
             {{"type", "BPE"},
              {"unk_token", nullptr},
              {"byte_fallback", false},
              {"ignore_merges", true},
              {"vocab", vocab},
              {"merges", Json::array()}}},
            {"normalizer", nullptr},
            {"added_tokens", added},
            {"pre_tokenizer", {{"pretokenizers", Json::array({split, bytes})}}}};
}
class Module final : public ITrtModule {
  public:
    explicit Module(bool vision) : vision_(vision), buffer_(vision ? 128 : 151552) {}
    int calls{};
    bool system_seen{};
    TensorMap forward(const TensorMap& inputs) override {
        ++calls;
        if (vision_) {
            const auto& image = inputs.at("pixel_values");
            check(image.shape == std::vector<int64_t>{256, 1176}, "wrong patch grid");
            buffer_.front() = static_cast<const float*>(image.data)[0];
            return {{"image_features", {buffer_.data(), {1, 64, 2}, DType::kFloat32}}};
        }
        const auto* ids = static_cast<int32_t*>(inputs.at("input_ids").data);
        const auto last = *static_cast<int32_t*>(inputs.at("last_index").data);
        const auto* indices = static_cast<int32_t*>(inputs.at("image_indices").data);
        auto image = std::find(ids, ids + last + 1, 151343);
        check(image != ids + last + 1, "image placeholder missing");
        for (int i = 0; i < 64; ++i)
            check(indices[image - ids + i] == i, "incorrect image indices");
        system_seen = std::find(ids, ids + last + 1, 151335) != ids + last + 1;
        auto choice =
            ids[last] == 'A' || ids[last] == 'B'
                ? 151329
                : (static_cast<float*>(inputs.at("image_features").data)[0] > 0 ? 'A' : 'B');
        std::fill(buffer_.begin(), buffer_.end(), 0);
        buffer_[choice] = 1;
        return {{"logits", {buffer_.data(), {1, 1, 151552}, DType::kFloat32}}};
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
} // namespace
int main() {
    try {
        auto vision = std::make_unique<Module>(true), text = std::make_unique<Module>(false);
        auto* v = vision.get();
        auto* t = text.get();
        glm4v::Config geometry;
        geometry.hidden_size = 2;
        glm4v::Pipeline model(std::move(vision), std::move(text),
                              glm4v::Tokenizer(tokenizer_description()), geometry);
        auto bindings = model.task_bindings();
        check(bindings.size() == 1 && bindings[0].key.id == IImagesTextToText::kTask &&
                  bindings[0].key.major == 1 && bindings[0].key.minor == 0,
              "wrong GLM4V task");
        for (const auto* dimension : {"fixed_image_height", "fixed_image_width"})
            check(config_get<int64_t>({}, bindings.front().fields, dimension) == 224,
                  "fixed RGB geometry must be visible to the server");
        auto& api = *static_cast<IImagesTextToText*>(bindings.front().implementation);
        std::vector<uint8_t> bytes(224 * 224 * 3, 255);
        std::vector<float> floats(bytes.size(), 0.F);
        ImageView image{bytes.data(), bytes.size(), 224, 224, 3, ImageFormat::UInt8};
        std::array<ImagesTextPart, 2> parts{image, TextPartView{"Q"}};
        const ImagesTextMessage user{MessageRole::User, {parts.data(), parts.size()}};
        const ConfigEntry controls[] = {{"max_new_tokens", int64_t{2}}, {"seed", int64_t{42}}};
        auto run = [&] { return api.run({{&user, 1}, {}}, controls); };
        const auto first = run();
        check(first.text == "A" && first.token_ids == std::vector<int32_t>{65, 151329},
              "wrong raw continuation or EOS");
        const ImagesTextPart system = TextPartView{"Be concise."};
        const ImagesTextMessage chat[] = {{MessageRole::System, {&system, 1}}, user};
        check(api.run({chat, {}}, controls).token_ids == first.token_ids && t->system_seen,
              "system message was dropped");
        parts[0] = ImageView{floats.data(),       floats.size() * sizeof(float), 224, 224, 3,
                             ImageFormat::Float32};
        check(run().text == "B" && !t->system_seen, "image or template leaked between requests");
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
        for (const auto marker : {std::string_view("<|image|>"), std::string_view("<|video|>")}) {
            const ImagesTextPart bad_system = TextPartView{marker};
            const ImagesTextMessage invalid_messages[] = {{MessageRole::System, {&bad_system, 1}},
                                                          user};
            rejected = false;
            try {
                (void)api.run({invalid_messages, {}}, controls);
            } catch (const ConfigError&) {
                rejected = true;
            }
            check(rejected, "system media placeholder accepted");
            const ConfigEntry config_system[] = {{"use_chat_template", true},
                                                 {"system_prompt", marker}};
            rejected = false;
            try {
                (void)api.run({{&user, 1}, {}}, config_system);
            } catch (const ConfigError&) {
                rejected = true;
            }
            check(rejected, "configured system media placeholder accepted");
        }
        const std::string oversized(256 * 1024 + 1, 'x');
        for (const auto& invalid : {ConfigEntry{"fixed_image_width", int64_t{1}},
                                    ConfigEntry{"fixed_image_height", int64_t{225}},
                                    ConfigEntry{"enable_thinking", false},
                                    ConfigEntry{"system_prompt", std::string_view{oversized}},
                                    ConfigEntry{"generation_mode", std::string_view{oversized}}}) {
            try {
                (void)api.run({{&user, 1}, {}}, {&invalid, 1});
                throw std::runtime_error("GLM4V accepted invalid request controls");
            } catch (const ConfigError&) {
            }
        }
        parts[1] = TextPartView{oversized};
        try {
            (void)run();
            throw std::runtime_error("GLM4V accepted an oversized instruction");
        } catch (const std::invalid_argument&) {
        }
        parts[1] = TextPartView{"Q"};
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
