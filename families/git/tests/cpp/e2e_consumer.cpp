/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/git/runtime/pipeline.h"
#include "trtmc/bundle.h"
#include "trtmc/runtime/family_loader.h"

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
    Capture(const nlohmann::json& metadata, const std::vector<char>& tokenizer)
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
            trtmc::git::CreateWordPieceTokenizer(tokenizer.data(), tokenizer.size(), true),
            std::move(config));
    }

    std::vector<std::int32_t> record(const std::string& prompt, const float* pixels,
                                     std::int32_t height, std::int32_t width,
                                     const trtmc::TextGenerationConfig& config,
                                     const std::filesystem::path& output) {
        ids_.clear();
        pixels_.clear();
        task_->generate(prompt, pixels, height, width, config);
        std::ofstream stream(output, std::ios::binary);
        stream.write(reinterpret_cast<const char*>(pixels_.data()), pixels_.size() * sizeof(float));
        if (!stream || ids_.empty() || pixels_.empty())
            throw std::runtime_error("cannot save GIT task input boundaries");
        return ids_;
    }

  private:
    std::int32_t capacity_;
    std::int32_t eos_;
    std::vector<float> logits_, cache_, pixels_;
    std::vector<std::int32_t> ids_;
    std::unique_ptr<trtmc::git::Pipeline> task_;
};
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 5)
            throw std::invalid_argument(
                "usage: git_e2e BUNDLE RUNTIME_ROOT REQUESTS_JSON OUTPUT_DIRECTORY");
        std::ifstream input(argv[3]);
        const auto requests = nlohmann::json::parse(input);
        const trtmc::BundleReader bundle(argv[1]);
        const auto metadata = bundle.read_section("runtime.json"),
                   bytes = bundle.read_section("tokenizer.json");
        const auto json = nlohmann::json::parse(metadata.begin(), metadata.end());
        Capture capture(json, bytes);
        auto model = trtmc::load_task(bundle, argv[2]);
        auto* task = dynamic_cast<trtmc::IVisionLanguageGeneration*>(model.get());
        if (!task || std::string(task->task()) != "vision_language_generation")
            throw std::runtime_error(
                "GIT must expose the abstract vision-language generation Task");
        nlohmann::json results = nlohmann::json::array();
        for (const auto& request : requests) {
            auto pixels = request.at("pixels").get<std::vector<float>>();
            const auto height = request.at("height").get<std::int32_t>(),
                       width = request.at("width").get<std::int32_t>();
            if (height <= 0 || width <= 0 ||
                pixels.size() != static_cast<std::size_t>(height) * width * 3)
                throw std::invalid_argument("GIT fixture storage disagrees with its dimensions");
            trtmc::TextGenerationConfig config;
            config.max_new_tokens = request.at("max_new_tokens");
            config.top_k = 1;
            config.use_chat_template = false;
            const auto prompt = request.at("prompt").get<std::string>();
            const auto result = task->generate(prompt, pixels.data(), height, width, config);
            const auto source_ids =
                capture.record(prompt, pixels.data(), height, width, config,
                               std::filesystem::path(argv[4]) /
                                   ("pixels-" + std::to_string(results.size()) + ".f32"));
            results.push_back({{"source_ids", source_ids},
                               {"token_ids", result.token_ids},
                               {"text", result.text}});
        }
        const auto& first = requests.at(0);
        auto pixels = first.at("pixels").get<std::vector<float>>();
        trtmc::TextGenerationConfig config;
        config.top_k = 1;
        config.use_chat_template = false;
        config.max_new_tokens = first.at("max_new_tokens");
        for (int mode = 0; mode < 4; ++mode) {
            auto corrupted = pixels;
            auto invalid = config;
            if (mode == 0)
                corrupted[0] = std::numeric_limits<float>::quiet_NaN();
            if (mode == 1)
                invalid.max_new_tokens = 1000000;
            if (mode == 2)
                invalid.use_chat_template = true;
            bool rejected = false;
            try {
                task->generate(first.at("prompt"), corrupted.data(),
                               mode == 3 ? 0 : first.at("height").get<int>(), first.at("width"),
                               invalid);
            } catch (const std::invalid_argument&) {
                rejected = true;
            }
            if (!rejected)
                throw std::runtime_error("GIT accepted an invalid captioning request");
        }
        if (task->generate("", pixels.data(), first.at("height"), first.at("width"))
                .token_ids.empty())
            throw std::runtime_error("GIT omitted token limit failed on the default profile");
        const auto retry = task->generate(first.at("prompt"), pixels.data(), first.at("height"),
                                          first.at("width"), config);
        if (retry.token_ids != results.at(0).at("token_ids").get<std::vector<std::int32_t>>())
            throw std::runtime_error("GIT request state leaked after rejection");
        std::cout << results.dump() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
