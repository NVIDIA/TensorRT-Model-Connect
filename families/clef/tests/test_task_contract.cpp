/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/clef/runtime/decision_inputs.h"
#include "trtmc/bundle.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>

namespace {
using namespace trtmc;
using Json = nlohmann::json;
void check(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}
template <class Exception, class Operation>
void rejects(Operation fn) {
    try {
        fn();
    } catch (const Exception&) {
        return;
    }
    throw std::runtime_error("Clef accepted an invalid request");
}
class Module final : public ITrtModule {
  public:
    explicit Module(bool head) : head_(head) {}
    TensorMap forward(const TensorMap& inputs) override {
        const auto& options = inputs.at("option_fields");
        check(head_ && options.dtype == DType::kInt32 && options.shape == std::vector<int64_t>{5},
              "wrong option count at the head");
        const auto* ids = static_cast<const int32_t*>(options.data);
        check(std::equal(ids, ids + 5, std::array<int32_t, 5>{0, 0, 1, 1, 1}.begin()),
              "lost option-to-question mapping");
        return {{"logits", {logits_.data(), {5}, DType::kFloat32}}};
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
    void* device_ptr(const std::string&) const override {
        return const_cast<std::uint16_t*>(&hidden_);
    }
    void bind_external(const std::string&, void*) override {}
    void bind_external(const std::string&, void*, const std::vector<int64_t>&) override {}
    int32_t input_rank(const std::string&) const override { return 1; }
    bool input_is_dynamic(const std::string&) const override { return false; }
    void reset_execution_context() override {}
    void set_timing_label(std::string) override {}
    bool ok() const override { return true; }
    void keep_alive(std::shared_ptr<void>) override {}

  private:
    bool head_;
    std::uint16_t hidden_{};
    std::array<float, 5> logits_{1.F, 0.F, 2.F, 0.F, -1.F};
};
class Backend final : public IBackend {
  public:
    std::unique_ptr<ITrtModule> create_module(const void* plan, size_t n,
                                              const ModuleCreateOptions&) override {
        check(plan && n == 1, "missing fixture engine");
        return std::make_unique<Module>(*static_cast<const char*>(plan) == 'H');
    }
    std::unique_ptr<ITrtModule>
    create_module_prebound(const void*, size_t, const ModuleCreateOptions&,
                           const std::vector<ModuleExternalBinding>&) override {
        return nullptr;
    }
    BackendDualProfileModules create_dual_profile_modules(const void*, size_t,
                                                          const ModuleCreateOptions&) override {
        return {};
    }
    const char* name() const override { return "fake"; }
};

void write_bundle(const std::filesystem::path& path, bool visual) {
    Json vocab = Json::object();
    for (char c = '!'; c <= '~'; ++c)
        vocab[std::string(1, c)] = vocab.size();
    for (auto s : {"Ġ", "Ċ", "<|im_start|>", "<|im_end|>", "<|image_pad|>", "<|video_pad|>"})
        vocab[s] = vocab.size();
    Json added = Json::array();
    for (auto s : {"<|im_start|>", "<|im_end|>", "<|image_pad|>", "<|video_pad|>"})
        added.push_back({{"id", vocab.at(s)}, {"content", s}, {"special", true}});
    const Json tokenizer = {
        {"model", {{"type", "BPE"}, {"vocab", vocab}, {"merges", Json::array()}}},
        {"added_tokens", added}};
    const Json config = {
        {"text_config",
         {{"hidden_size", 4},
          {"vocab_size", vocab.size()},
          {"head_dim", 4},
          {"rope_parameters", {{"partial_rotary_factor", 1.0}, {"rope_theta", 10000.0}}}}},
        {"max_sequence_length", 1024},
        {"max_questions", 4},
        {"max_options", 8},
        {"precision", "bf16"}};
    Json header = {{"format", 1},
                   {"task", std::string(internal::IDecisionRecordToScoredAnswers::kTask)},
                   {"family", "clef"},
                   {"backend", "fake"},
                   {"sections", Json::object()}};
    std::string data;
    auto add = [&](const char* name, const std::string& bytes) {
        header["sections"][name] = {{"offset", data.size()}, {"length", bytes.size()}};
        data += bytes;
    };
    add("runtime.json", config.dump());
    add("tokenizer.json", tokenizer.dump());
    const std::string weights(vocab.size() * 4U * 2U, '\0');
    add("embedding.bin", weights);
    add("lexical_embedding.bin", weights);
    add("backbone.plan", "B");
    add("norm.plan", "N");
    add("head.plan", "H");
    if (visual) {
        add("vision.plan", "V");
        add("vision_positions.bin", "Z");
    }
    std::ofstream out(path, std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.write("BUNDLE\1\0", 8);
    const auto json = header.dump();
    for (unsigned shift = 0; shift < 64; shift += 8)
        out.put(static_cast<char>(static_cast<uint64_t>(json.size()) >> shift));
    out << json;
    out.write(data.data(), static_cast<std::streamsize>(data.size()));
}
void check_provider(const std::filesystem::path& path, bool visual) {
    write_bundle(path, visual);
    Backend backend;
    BundleReader reader(path.string());
    std::unique_ptr<ITask> loaded(trtmc_create_family({reader, backend}));
    auto& model = dynamic_cast<internal::IModel&>(*loaded);
    const auto tasks = model.task_bindings();
    check(tasks.size() == (visual ? 2U : 1U) &&
              tasks.front().key.id == internal::IDecisionRecordToScoredAnswers::kTask &&
              tasks.front().key.major == 1 && tasks.front().key.minor == 0,
          "wrong plain decision binding");
    auto& plain =
        *static_cast<internal::IDecisionRecordToScoredAnswers*>(tasks.front().implementation);
    const std::string record =
        R"({"state":"ordinary state","questions":{"available":{"type":"noul","instructions":"Valid status"},"priority":{"type":"choice","criteria":{"low":"Low","mid":"Middle","high":"High"}}}})";
    const internal::ConfigEntry invalid{"max_state_tokens", int64_t{-2}};
    rejects<internal::ConfigError>([&] { (void)plain.run({record}, {&invalid, 1}); });
    rejects<std::invalid_argument>([&] { (void)plain.run({"{"}, {}); });
    const auto scored = plain.run({record}, {});
    check(scored.input_tokens > 0 && scored.scores.size() == 2, "missing scores or usage");
    const auto& first = scored.scores.at(0);
    const auto& second = scored.scores.at(1);
    check(first.question_id == "available" &&
              first.option_ids == std::vector<std::string>{"true", "false"} &&
              first.logits == std::vector<float>{1.F, 0.F} && second.question_id == "priority" &&
              second.option_ids == std::vector<std::string>{"high", "low", "mid"} &&
              second.logits == std::vector<float>{2.F, 0.F, -1.F},
          "changed ragged score rows or IDs");
    const auto doc = Json::parse(scored.document);
    check(doc.at("usage").at("input_tokens") == scored.input_tokens &&
              doc.at("answers").at("priority").at("choice") == "high" &&
              std::abs(first.probabilities[0] - 0.7310586F) < 1e-5F,
          "incorrect decision document, probability or usage");
    const internal::ConfigEntry limit{"max_state_tokens", int64_t{0}};
    check(plain.run({record}, {&limit, 1}).input_tokens < scored.input_tokens,
          "state token limit ignored");
    if (visual) {
        check(tasks.back().key.id == internal::IVisualDecisionRecordToScoredAnswers::kTask,
              "missing visual binding");
        auto& with_media = *static_cast<internal::IVisualDecisionRecordToScoredAnswers*>(
            tasks.back().implementation);
        rejects<std::invalid_argument>([&] { (void)with_media.run({record, {}, {}}, {}); });
    }
}
} // namespace
int main(int argc, char** argv) {
    try {
        if (argc != 2)
            return 2;
        const std::filesystem::path root(argv[1]);
        std::filesystem::create_directories(root);
        check_provider(root / "text.bundle", false);
        check_provider(root / "visual.bundle", true);
        const uint8_t pixels[] = {1, 127, 255};
        const float normalized[] = {0.F, 0.5F, 1.F};
        const trtmc::internal::ImageView img{pixels, 3, 1,
                                             1,      3, trtmc::internal::ImageFormat::UInt8};
        const trtmc::internal::ImageView frame{
            normalized, sizeof(normalized), 1, 1, 3, trtmc::internal::ImageFormat::Float32};
        const trtmc::internal::ImageView frames[] = {img, frame};
        const trtmc::internal::VideoView clip{{frames, 2}, {}};
        const auto r = trtmc::clef::make_visual_record({"{}", {&img, 1}, {&clip, 1}}, 17);
        check(r.images.size() == 1 && r.videos.size() == 1 && r.max_state_tokens == 17 &&
                  r.images.front().pixels == std::vector<float>{1, 127, 255} &&
                  r.videos.front().num_frames == 2 &&
                  r.videos.front().pixels == std::vector<float>{1, 127, 255, 0, 128, 255},
              "media layout or intensity conversion changed");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
