/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/solar_open/runtime/pipeline.h"
#include "runtime/bundle/bundle_format.h"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <utility>

namespace {
using namespace trtmc;
using nlohmann::json;

constexpr std::int32_t kToken = 'a';

class FixtureModule final : public ITrtModule {
  public:
    explicit FixtureModule(char stage) : stage_(stage) {}

    TensorMap forward(const TensorMap& inputs) override {
        if (stage_ == 'H') {
            return {{"logits", {logits_.data(), {1, 1, 196608}, DType::kFloat32}},
                    {"token", {&token_, {1, 1, 1}, DType::kInt32}}};
        }
        const bool embedding = stage_ == 'E';
        const auto length = inputs.at(embedding ? "input_ids" : "hidden").shape.at(1);
        hidden_.resize(length * 4096);
        return {{embedding ? "hidden" : "next_hidden",
                 {hidden_.data(), {1, length, 4096}, DType::kBFloat16}}};
    }

    DeviceTensorMap forward_device(const DeviceTensorMap&) override { return {}; }
    void forward_device_async(const DeviceTensorMap&) override {}
    void forward_async(const TensorMap&) override {}
    void sync() override {}
    cudaStream_t stream() const override { return nullptr; }
    void enable_cuda_graph() override {}
    bool cuda_graph_active() const override { return false; }
    bool cuda_graph_captured() const override { return false; }
    std::int32_t profile_idx() const override { return 0; }
    std::vector<TensorInfo> input_info() const override { return {}; }
    std::vector<TensorInfo> output_info() const override { return {}; }
    bool has_input(const std::string&) const override { return false; }
    bool has_output(const std::string&) const override { return false; }
    DType tensor_dtype(const std::string&) const override { return DType::kFloat32; }
    std::vector<std::int64_t> tensor_shape(const std::string&) const override { return {}; }
    std::vector<std::int64_t> input_profile_shape(const std::string&, std::int32_t,
                                                  ProfileShapeSelector) const override {
        return {};
    }
    std::int32_t optimization_profile_count() const override { return 1; }
    void* device_ptr(const std::string&) const override { return nullptr; }
    void bind_external(const std::string&, void*) override {}
    void bind_external(const std::string&, void*, const std::vector<std::int64_t>&) override {}
    std::int32_t input_rank(const std::string&) const override { return 0; }
    bool input_is_dynamic(const std::string&) const override { return false; }
    void reset_execution_context() override {}
    void set_timing_label(std::string) override {}
    bool ok() const override { return true; }
    void keep_alive(std::shared_ptr<void>) override {}

  private:
    char stage_;
    std::int32_t token_{kToken};
    std::vector<float> logits_ = stage_ == 'H' ? std::vector<float>(196608) : std::vector<float>{};
    std::vector<std::uint16_t> hidden_;
};

class FixtureBackend final : public IBackend {
  public:
    std::unique_ptr<ITrtModule> create_module(const void* data, std::size_t size,
                                              const ModuleCreateOptions&) override {
        if (size != 1)
            throw std::runtime_error("expected one byte identifying the fixture engine");
        return std::make_unique<FixtureModule>(*static_cast<const char*>(data));
    }
    std::unique_ptr<ITrtModule>
    create_module_prebound(const void*, std::size_t, const ModuleCreateOptions&,
                           const std::vector<ModuleExternalBinding>&) override {
        throw std::runtime_error("unexpected prebound engine");
    }
    BackendDualProfileModules create_dual_profile_modules(const void*, std::size_t,
                                                          const ModuleCreateOptions&) override {
        throw std::runtime_error("unexpected dual-profile engine");
    }
    const char* name() const override { return "trt"; }
};

class FixtureBundle {
  public:
    FixtureBundle() {
        char directory[] = "/tmp/trtmc_solar_defaults_XXXXXX";
        if (!mkdtemp(directory))
            throw std::runtime_error("could not create temporary bundle directory");
        directory_ = directory;
    }

    ~FixtureBundle() {
        std::error_code ignored;
        std::filesystem::remove_all(directory_, ignored);
    }

    std::string write() const {
        const auto path = directory_ / "fixture.bundle";
        json sections = {{"embedding.plan", {{"offset", 0}, {"length", 1}}},
                         {"head.plan", {{"offset", 1}, {"length", 1}}}};
        for (int layer = 0; layer < 48; ++layer)
            sections["decoder_" + std::to_string(layer) + ".plan"] = {{"offset", layer + 2},
                                                                      {"length", 1}};
        const auto header = json{{"format", 1},
                                 {"family", "solar_open"},
                                 {"task", "text_generation"},
                                 {"backend", "trt"},
                                 {"sections", std::move(sections)}}
                                .dump();
        std::ofstream output(path, std::ios::binary);
        output.exceptions(std::ios::failbit | std::ios::badbit);
        output.write(reinterpret_cast<const char*>(kBundleMagic), sizeof(kBundleMagic));
        const std::uint64_t size = header.size();
        for (unsigned shift = 0; shift < 64; shift += 8)
            output.put(static_cast<char>((size >> shift) & 0xffU));
        output << header << "EH" << std::string(48, 'D');
        output.close();
        return path.string();
    }

  private:
    std::filesystem::path directory_;
};

solar_open::BpeTokenizer tokenizer() {
    auto description = json::parse(R"({
        "normalizer": null,
        "model": {"type": "BPE", "unk_token": null, "byte_fallback": false, "merges": []},
        "added_tokens": [],
        "pre_tokenizer": {"pretokenizers": [
            {"type": "Split", "behavior": "Isolated", "invert": false, "pattern": {"Regex": "."}},
            {"type": "ByteLevel", "add_prefix_space": false, "use_regex": false}
        ]}
    })");
    auto& vocab = description["model"]["vocab"];
    int extra = 0;
    for (int byte = 0; byte < 256; ++byte) {
        const bool direct =
            (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) || byte >= 174;
        const auto codepoint = static_cast<UChar32>(direct ? byte : 256 + extra++);
        std::string symbol;
        icu::UnicodeString(codepoint).toUTF8String(symbol);
        vocab[symbol] = byte;
    }
    return solar_open::BpeTokenizer(description);
}

void require_same_result(const TextResult& actual, const TextResult& expected, const char* api) {
    if (actual.token_ids != expected.token_ids || actual.text != expected.text)
        throw std::runtime_error(std::string(api) + " result differs from explicit limit of 8");
}
} // namespace

int main() {
    try {
        const FixtureBundle bundle;
        FixtureBackend backend;
        solar_open::Pipeline pipeline(BundleReader(bundle.write()), backend, tokenizer());
        ITextGeneration& task = pipeline;
        TextGenerationConfig config;
        config.max_new_tokens = 8;
        const auto expected = pipeline.generate("a", config);
        if (expected.token_ids != std::vector<std::int32_t>(8, kToken) ||
            expected.text != std::string(8, 'a'))
            throw std::runtime_error("explicit limit must produce all eight fixture tokens");
        require_same_result(pipeline.generate("a"), expected, "Pipeline");
        require_same_result(task.generate("a"), expected, "ITextGeneration");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
