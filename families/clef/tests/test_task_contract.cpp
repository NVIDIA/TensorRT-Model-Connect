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
    explicit Module(char kind) : kind_(kind) {}
    TensorMap forward(const TensorMap& inputs) override {
        if (kind_ == 'V') {
            const auto& patches = inputs.at("patches");
            check(patches.shape == std::vector<int64_t>{4, 1536},
                  "two sampled 32-by-32 frames should produce four temporal patches");
            const auto* data = static_cast<const float*>(patches.data);
            check(data[0] == -1.F && data[256] == 1.F,
                  "incorrect first or last sampled frame values");
            return {{"visual_embeddings", {visual_.data(), {1, 4}, DType::kBFloat16}}};
        }
        const auto& options = inputs.at("option_fields");
        check(kind_ == 'H' && options.dtype == DType::kInt32 &&
                  options.shape == std::vector<int64_t>{5},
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
        return {1024, 1536};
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
    char kind_;
    std::array<uint16_t, 4> visual_{};
    std::uint16_t hidden_{};
    std::array<float, 5> logits_{1.F, 0.F, 2.F, 0.F, -1.F};
};
class Backend final : public IBackend {
  public:
    std::unique_ptr<ITrtModule> create_module(const void* plan, size_t n,
                                              const ModuleCreateOptions&) override {
        check(plan && n == 1, "missing fixture engine");
        return std::make_unique<Module>(*static_cast<const char*>(plan));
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
    Json config = {
        {"text_config",
         {{"hidden_size", 4},
          {"vocab_size", vocab.size()},
          {"head_dim", 4},
          {"rope_parameters", {{"partial_rotary_factor", 1.0}, {"rope_theta", 10000.0}}}}},
        {"max_sequence_length", 1024},
        {"max_questions", 4},
        {"max_options", 8},
        {"precision", "bf16"}};
    config["text_config"]["rope_parameters"]["mrope_section"] = {0, 0, 0};
    config["vision_config"] = {
        {"hidden_size", 4}, {"num_heads", 1}, {"num_position_embeddings", 4}};
    const Json processor = {{"size", {{"shortest_edge", 2048}, {"longest_edge", 2048}}},
                            {"fps", 24.0},
                            {"min_frames", 2},
                            {"max_frames", 128}};
    config["processor_config"] = {{"video_processor", processor}, {"image_processor", processor}};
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
        add("vision_positions.bin", std::string(32, '\0'));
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
    auto nested = record;
    const std::string state = R"("ordinary state")";
    nested.replace(nested.find(state), state.size(),
                   std::string(64, '[') + "0" + std::string(64, ']'));
    const auto oversized = record + std::string(4 * 1024 * 1024, ' ');
    try {
        (void)plain.run({nested}, {});
        throw std::runtime_error("excessive record nesting passed");
    } catch (const std::invalid_argument& error) {
        check(std::string_view(error.what()).find("nesting") != std::string_view::npos,
              "expected a record nesting error");
    }
    rejects<std::invalid_argument>([&] { (void)plain.run({oversized}, {}); });
    const auto trailing = record + std::string("\0{}", 3);
    rejects<std::invalid_argument>([&] { (void)plain.run({trailing}, {}); });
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
        auto visual_doc = Json::parse(record);
        visual_doc["media_kwargs"] = {{"num_frames", 2}};
        const std::string text = visual_doc.dump();
        std::vector<uint8_t> black(64 * 64 * 3, 0), white(black.size(), 255);
        internal::ImageView frame{
            black.data(), black.size(), 64, 64, 3, internal::ImageFormat::UInt8};
        std::vector<internal::ImageView> frames(128, frame);
        frames.back().data = white.data();
        internal::VideoView repeated{{frames.data(), frames.size()}, {}};
        rejects<std::invalid_argument>(
            [&] { (void)with_media.run({trailing, {}, {&repeated, 1}}, {}); });
        for (const auto* field : {"num_frames", "min_pixels", "max_pixels"}) {
            auto fractional = visual_doc;
            fractional["media_kwargs"][field] = 2.5;
            const auto invalid_count = fractional.dump();
            rejects<std::invalid_argument>(
                [&] { (void)with_media.run({invalid_count, {}, {&repeated, 1}}, {}); });
        }
        auto result = with_media.run({text, {}, {&repeated, 1}}, {});
        check(result.scores.size() == scored.scores.size() &&
                  result.input_tokens > scored.input_tokens,
              "sampling a repeated borrowed clip must preserve question rows and report visual "
              "tokens");
        const double time = 0;
        repeated.timestamps_seconds = {&time, 1};
        rejects<std::invalid_argument>(
            [&] { (void)with_media.run({text, {}, {&repeated, 1}}, {}); });
        repeated.timestamps_seconds = {};
        const std::array<internal::ImageView, 2> selected{frames.front(), frames.back()};
        internal::VideoView pair{{selected.data(), selected.size()}, {}};
        check(with_media.run({text, {}, {&pair, 1}}, {}).scores[0].logits ==
                  result.scores[0].logits,
              "visual model did not recover after invalid timing metadata");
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
        std::vector<uint8_t> pixels(64 * 64 * 3, 127);
        const trtmc::internal::ImageView img{
            pixels.data(), pixels.size(), 64, 64, 3, trtmc::internal::ImageFormat::UInt8};
        std::vector<trtmc::internal::ImageView> repeated(128, img);
        trtmc::clef::MediaFrames borrowed({repeated.data(), repeated.size()});
        std::vector<uint8_t> scratch;
        check(borrowed.size() == 128 && borrowed.rgb_bytes(127, scratch) == pixels.data() &&
                  scratch.empty(),
              "repeated UInt8 views must borrow the selected source without duplicating the clip");
        const float normalized[] = {0.F, 0.5F, 1.F};
        const trtmc::internal::ImageView frame{
            normalized, sizeof(normalized), 1, 1, 3, trtmc::internal::ImageFormat::Float32};
        trtmc::clef::MediaFrames fp({&frame, 1});
        check(fp.rgb_bytes(0, scratch) == scratch.data() &&
                  scratch == std::vector<uint8_t>{0, 128, 255},
              "normalized RGB must be quantized once for the selected frame");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
