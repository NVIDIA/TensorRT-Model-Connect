/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/git/runtime/pipeline.h"
#include "trtmc/bundle.h"
#include "trtmc/internal/language.h"

#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace {
class RecordingModule final : public trtmc::ITrtModule {
  public:
    using Forward = std::function<trtmc::TensorMap(const trtmc::TensorMap&)>;
    explicit RecordingModule(Forward forward) : forward_(std::move(forward)) {}
    trtmc::TensorMap forward(const trtmc::TensorMap& inputs) override { return forward_(inputs); }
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
    Forward forward_;
};

class Capture {
  public:
    Capture(const nlohmann::json& metadata, std::unique_ptr<trtmc::git::ITokenizer> tokenizer)
        : capacity_(metadata.at("max_sequence_length")), eos_(metadata.at("eos_token_id")),
          logits_(metadata.at("vocab_size").get<std::size_t>()),
          cache_(static_cast<std::size_t>(capacity_) + 1) {
        logits_.at(eos_) = 1.F;
        trtmc::git::Config config;
        config.preprocess.input_image_h = config.preprocess.input_image_w =
            metadata.at("image_size");
        config.preprocess.shortest_edge = metadata.at("shortest_edge");
        config.preprocess.image_mean = metadata.at("image_mean").get<std::vector<float>>();
        config.preprocess.image_std = metadata.at("image_std").get<std::vector<float>>();
        config.preprocess.resample =
            static_cast<trtmc::GitResample>(metadata.at("resample").get<int>());
        config.hidden_size = config.num_layers = config.visual_tokens = 1;
        config.max_sequence_length = capacity_;
        config.vocab_size = static_cast<std::int32_t>(logits_.size());
        config.bos_token_id = metadata.at("bos_token_id");
        config.eos_token_id = eos_;
        task_ = std::make_unique<trtmc::git::Pipeline>(
            std::make_unique<RecordingModule>([this](const auto& input) {
                const auto& tensor = input.at("pixel_values");
                const auto* values = static_cast<const float*>(tensor.data);
                pixels_.assign(values, values + tensor.numel());
                return trtmc::TensorMap{{"visual_features", {cache_.data(), {1, 1}}}};
            }),
            std::make_unique<RecordingModule>([this](const auto&) {
                return trtmc::TensorMap{{"visual_k_0", {cache_.data(), {1, 1}}},
                                        {"visual_v_0", {cache_.data(), {1, 1}}}};
            }),
            std::make_unique<RecordingModule>([this](const auto& input) {
                ids_.push_back(*static_cast<const std::int32_t*>(input.at("input_ids").data));
                return trtmc::TensorMap{
                    {"present_k_0", {cache_.data(), {capacity_ + 1, 1}}},
                    {"present_v_0", {cache_.data(), {capacity_ + 1, 1}}},
                    {"logits", {logits_.data(), {1, static_cast<std::int64_t>(logits_.size())}}}};
            }),
            std::move(tokenizer), std::move(config));
    }

    trtmc::TextResult record(std::string_view prefix, trtmc::internal::ImageView image,
                             trtmc::internal::ConfigView config = {}, bool include_prefix = true) {
        ids_.clear();
        pixels_.clear();
        const auto bindings = task_->task_bindings();
        using Task = trtmc::internal::IImagesTextToText;
        if (bindings.size() != 1 || bindings[0].key.id != Task::kTask ||
            bindings[0].key.major != 1 || bindings[0].key.minor != 0 ||
            bindings[0].implementation != static_cast<Task*>(task_.get()))
            throw std::runtime_error("invalid GIT caption binding");
        if (trtmc::internal::config_get<std::int64_t>({}, bindings[0].fields, "max_new_tokens") !=
            std::min(16, capacity_ - 1))
            throw std::runtime_error("caption default must fit the decoder");
        const trtmc::internal::ImagesTextPart parts[] = {image,
                                                         trtmc::internal::TextPartView{prefix}};
        const trtmc::internal::ImagesTextMessage message{trtmc::internal::MessageRole::User,
                                                         {parts, include_prefix ? 2U : 1U}};
        return static_cast<Task*>(bindings[0].implementation)->run({{&message, 1}}, config);
    }
    const auto& ids() const { return ids_; }
    const auto& pixels() const { return pixels_; }

  private:
    std::int32_t capacity_;
    std::int32_t eos_;
    std::vector<float> logits_, cache_, pixels_;
    std::vector<std::int32_t> ids_;
    std::unique_ptr<trtmc::git::Pipeline> task_;
};
} // namespace

namespace {
class Tokens final : public trtmc::git::ITokenizer {
  public:
    std::vector<int32_t> encode(const std::string& text) const override {
        return text.empty() ? std::vector<int32_t>{1, 2} : std::vector<int32_t>{1, 3, 2};
    }
    std::string decode(const std::vector<int32_t>&) const override { return ""; }
    int32_t id_for_token(std::string_view) const override { return -1; }
    std::string token_for_id(int32_t) const override { return {}; }
};

int fast_contract() {
    using namespace trtmc::internal;
    const nlohmann::json profile = {{"max_sequence_length", 6},
                                    {"eos_token_id", 2},
                                    {"bos_token_id", 1},
                                    {"vocab_size", 4},
                                    {"image_size", 2},
                                    {"shortest_edge", 2},
                                    {"resample", 3},
                                    {"image_mean", {0.F, 0.F, 0.F}},
                                    {"image_std", {1.F, 1.F, 1.F}}};
    Capture capture(profile, std::make_unique<Tokens>());
    std::array<std::uint8_t, 12> pixels{};
    pixels[0] = 255;
    const ImageView image{pixels.data(), pixels.size(), 2, 2, 3, ImageFormat::UInt8};
    const ConfigEntry limit[] = {{"max_new_tokens", std::int64_t{2}}};
    auto result = capture.record("a", image, limit);
    if (result.token_ids != std::vector<int32_t>{2} ||
        capture.ids() != std::vector<int32_t>{1, 3} || capture.pixels().size() != 12 ||
        capture.pixels()[0] != 1.0F || capture.pixels()[1] != 0.0F)
        return 1;
    try {
        (void)capture.record("", image, limit, false);
        return 1;
    } catch (const std::invalid_argument&) {
    }
    const ConfigEntry invalid[] = {{"seed", std::int64_t{INT64_MAX}}};
    try {
        (void)capture.record("a", image, invalid);
        return 1;
    } catch (const ConfigError&) {
    }
    const std::vector<std::uint8_t> wide(8193 * 3);
    const ImageView oversize{wide.data(), wide.size(), 1, 8193, 3, ImageFormat::UInt8};
    try {
        (void)capture.record("a", oversize, limit);
        return 1;
    } catch (const std::invalid_argument&) {
    }
    auto bad = image;
    bad.byte_size = 1;
    try {
        (void)capture.record("a", bad, limit);
        return 1;
    } catch (const std::invalid_argument&) {
    }
    if (!capture.pixels().empty())
        return 1;
    const ConfigEntry greedy[] = {
        {"max_new_tokens", std::int64_t{2}}, {"seed", std::int64_t{42}}, {"temperature", 0.0}};
    if (capture.record("a", image, greedy).token_ids != result.token_ids)
        return 1;
    if (capture.record("", image, limit).token_ids != result.token_ids ||
        capture.ids() != std::vector<int32_t>{1})
        return 1;
    return 0;
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 1)
            return fast_contract();
        if (argc != 4)
            throw std::invalid_argument(
                "usage: test_git_task_contract [BUNDLE REQUESTS OUTPUT_DIR]");
        const trtmc::BundleReader bundle(argv[1]);
        const auto meta = bundle.read_section("runtime.json"),
                   bytes = bundle.read_section("tokenizer.json");
        Capture capture(nlohmann::json::parse(meta.begin(), meta.end()),
                        trtmc::git::CreateWordPieceTokenizer(bytes.data(), bytes.size(), true));
        std::ifstream inputs(argv[2]);
        const auto requests = nlohmann::json::parse(inputs);
        auto source_ids = nlohmann::json::array();
        for (const auto& r : requests) {
            const auto data = r.at("pixels").get<std::vector<float>>();
            const auto h = r.at("height").get<std::uint32_t>(),
                       w = r.at("width").get<std::uint32_t>();
            const trtmc::internal::ImageView image{
                data.data(), data.size() * sizeof(float),          h, w,
                3,           trtmc::internal::ImageFormat::Float32};
            const trtmc::internal::ConfigEntry limit[] = {
                {"max_new_tokens", r.at("max_new_tokens").get<std::int64_t>()}};
            (void)capture.record(r.at("prompt").get<std::string>(), image, limit);
            std::ofstream out(std::filesystem::path(argv[3]) /
                                  ("pixels-" + std::to_string(source_ids.size()) + ".f32"),
                              std::ios::binary);
            const auto& pixels = capture.pixels();
            if (capture.ids().empty() || pixels.empty() ||
                !out.write(reinterpret_cast<const char*>(pixels.data()),
                           pixels.size() * sizeof(float)))
                throw std::runtime_error("cannot save GIT task input boundaries");
            source_ids.push_back(capture.ids());
        }
        std::cout << source_ids.dump() << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
