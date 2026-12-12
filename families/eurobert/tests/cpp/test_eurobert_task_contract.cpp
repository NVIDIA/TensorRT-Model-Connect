/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// CPU contract of the token classifier and its bundle factory, with a fake
// engine and backend: what reaches the engine, what the Task returns, and which
// inputs, configurations, engines and bundles are refused.

#include "families/eurobert/runtime/pipeline.h"
#include "families/eurobert/runtime/tokenizer.h"
#include "runtime/bundle/bundle_format.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {
using namespace trtmc;
using namespace trtmc::internal;
using trtmc::eurobert::RuntimeConfig;
using trtmc::eurobert::TokenClassifier;

constexpr std::int64_t kLabels = 3;

void check(bool condition, const char* what) {
    if (!condition)
        throw std::runtime_error(std::string("eurobert task contract: ") + what);
}

template <class Error, class Function>
void rejects(Function&& function, const char* what) {
    try {
        function();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error(std::string("eurobert accepted ") + what);
}

class Engine final : public ITrtModule {
  public:
    int calls{0};
    int fault{0};
    bool dynamic{true};
    std::int64_t minimum{1};
    std::int64_t capacity{4};
    std::int64_t labels{kLabels};
    std::vector<std::vector<std::int32_t>> inputs;
    std::vector<float> logits;

    TensorMap forward(const TensorMap& input) override {
        ++calls;
        if (fault == 1)
            throw std::runtime_error("engine failure");
        const auto& ids = input.at("input_ids");
        check(input.size() == 1 && ids.dtype == DType::kInt32 && ids.shape.size() == 1,
              "engine input");
        const auto* data = static_cast<const std::int32_t*>(ids.data);
        inputs.emplace_back(data, data + ids.numel());
        logits.clear();
        for (const auto id : inputs.back())
            for (std::int64_t label = 0; label < kLabels; ++label)
                logits.push_back(static_cast<float>(id) * static_cast<float>(label + 1) - 0.5f);
        Tensor output{logits.data(), {ids.shape[0], kLabels}, DType::kFloat32};
        if (fault == 2)
            return {};
        if (fault == 3)
            output.dtype = DType::kFloat16;
        if (fault == 4)
            output.shape[0] += 1;
        if (fault == 5)
            output.shape[1] = kLabels + 1;
        if (fault == 6)
            output.data = nullptr;
        return {{"logits", output}};
    }
    DeviceTensorMap forward_device(const DeviceTensorMap&) override {
        throw std::logic_error("unused");
    }
    void forward_device_async(const DeviceTensorMap&) override { throw std::logic_error("unused"); }
    void forward_async(const TensorMap&) override { throw std::logic_error("unused"); }
    void sync() override {}
    cudaStream_t stream() const override { return nullptr; }
    void enable_cuda_graph() override {}
    bool cuda_graph_active() const override { return false; }
    bool cuda_graph_captured() const override { return false; }
    std::int32_t profile_idx() const override { return 0; }
    std::vector<TensorInfo> input_info() const override { return {}; }
    std::vector<TensorInfo> output_info() const override { return {}; }
    bool has_input(const std::string&) const override { return true; }
    bool has_output(const std::string&) const override { return true; }
    DType tensor_dtype(const std::string& name) const override {
        return name == "input_ids" ? DType::kInt32 : DType::kFloat32;
    }
    std::vector<std::int64_t> tensor_shape(const std::string& name) const override {
        return name == "logits" ? std::vector<std::int64_t>{-1, labels}
                                : std::vector<std::int64_t>{-1};
    }
    std::vector<std::int64_t> input_profile_shape(const std::string&, std::int32_t,
                                                  ProfileShapeSelector which) const override {
        return {which == ProfileShapeSelector::kMin ? minimum : capacity};
    }
    std::int32_t optimization_profile_count() const override { return 1; }
    void* device_ptr(const std::string&) const override { return nullptr; }
    void bind_external(const std::string&, void*) override {}
    void bind_external(const std::string&, void*, const std::vector<std::int64_t>&) override {}
    std::int32_t input_rank(const std::string&) const override { return 1; }
    bool input_is_dynamic(const std::string&) const override { return dynamic; }
    void reset_execution_context() override {}
    void set_timing_label(std::string) override {}
    bool ok() const override { return true; }
    void keep_alive(std::shared_ptr<void>) override {}
};

std::vector<std::int32_t> encode(std::string_view text) {
    if (text == "empty")
        return {};
    if (text == "oversize")
        return {1, 2, 3, 4, 5};
    if (text == "invalid")
        return {100};
    return {1, 2};
}

constexpr RuntimeConfig kConfig{100, 4, kLabels};

void task_contract() {
    auto engine = std::make_unique<Engine>();
    auto* observed = engine.get();
    TokenClassifier model(std::move(engine), encode, kConfig);
    check(std::string(model.task()) == "text_to_head_scores", "primary task");
    auto bindings = model.task_bindings();
    check(bindings.size() == 1 && bindings[0].key.id == ITextToHeadScores::kTask &&
              bindings[0].fields.empty(),
          "one head-scores binding without configuration fields");
    auto* task = static_cast<ITextToHeadScores*>(bindings[0].implementation);

    const auto result = task->run({std::string_view("text")}, {});
    check(observed->inputs.back() == std::vector<std::int32_t>({1, 2}),
          "the tokenizer's ids reach the engine");
    check(result.shape == std::vector<std::uint64_t>({2, kLabels}), "shape is [tokens, labels]");
    check(result.values == std::vector<float>({0.5f, 1.5f, 2.5f, 1.5f, 3.5f, 5.5f}),
          "logits are returned as is");
    check(result.kind == ScoreKind::Logit && result.pooling == "none" &&
              result.normalization == "none",
          "raw per-token logits");

    std::vector<std::int32_t> ids{7, 99, 0, 3};
    const auto given = task->run({Span<const std::int32_t>(ids.data(), ids.size())}, {});
    check(observed->inputs.back() == ids && given.shape == std::vector<std::uint64_t>({4, kLabels}),
          "token ids are used as given");

    for (const auto* text : {"empty", "oversize", "invalid"}) {
        const auto before = observed->calls;
        rejects<std::invalid_argument>([&] { task->run({std::string_view(text)}, {}); }, text);
        check(before == observed->calls, "rejected text never reaches the engine");
    }
    for (const auto id : {-1, 100}) {
        ids = {id};
        rejects<std::invalid_argument>(
            [&] { task->run({Span<const std::int32_t>(ids.data(), ids.size())}, {}); },
            "an id outside the vocabulary");
    }
    rejects<std::invalid_argument>([&] { task->run({Span<const std::int32_t>{}}, {}); },
                                   "no token ids");
    const auto before_oversize = observed->calls;
    try {
        task->run({Span<const std::int32_t>(nullptr, 5)}, {});
        throw std::runtime_error("oversized token span accepted");
    } catch (const std::invalid_argument& error) {
        check(std::string_view(error.what()).find("accepts at most 4") != std::string_view::npos,
              "an oversized span is rejected by length without accessing storage");
    }
    rejects<std::invalid_argument>([&] { task->run({Span<const std::int32_t>(nullptr, 1)}, {}); },
                                   "null token storage");
    check(observed->calls == before_oversize, "rejected explicit ids never reach the engine");
    ConfigEntry entry{"window", std::int64_t(1)};
    rejects<ConfigError>([&] { task->run({std::string_view("text")}, {&entry, 1}); },
                         "a configuration value");
    for (int fault = 1; fault <= 6; ++fault) {
        observed->fault = fault;
        rejects<std::runtime_error>([&] { task->run({std::string_view("text")}, {}); },
                                    "a faulty engine result");
    }
}

void engine_contract() {
    const auto engine_with = [](auto&& edit) {
        auto engine = std::make_unique<Engine>();
        edit(*engine);
        return engine;
    };
    rejects<std::invalid_argument>(
        [&] {
            TokenClassifier(engine_with([](Engine& e) { e.dynamic = false; }), encode, kConfig);
        },
        "a fixed-length engine");
    rejects<std::invalid_argument>(
        [&] { TokenClassifier(engine_with([](Engine& e) { e.capacity = 3; }), encode, kConfig); },
        "a profile below the bundle bound");
    rejects<std::invalid_argument>(
        [&] { TokenClassifier(engine_with([](Engine& e) { e.minimum = 2; }), encode, kConfig); },
        "a profile excluding single-token requests");
    rejects<std::invalid_argument>(
        [&] { TokenClassifier(engine_with([](Engine& e) { e.labels = 2; }), encode, kConfig); },
        "an engine with another label count");
    rejects<std::invalid_argument>(
        [&] { TokenClassifier(std::make_unique<Engine>(), nullptr, kConfig); },
        "a missing tokenizer");
}

class Backend final : public IBackend {
  public:
    int calls{0};
    std::unique_ptr<ITrtModule> create_module(const void*, std::size_t,
                                              const ModuleCreateOptions&) override {
        ++calls;
        return std::make_unique<Engine>();
    }
    std::unique_ptr<ITrtModule>
    create_module_prebound(const void*, std::size_t, const ModuleCreateOptions&,
                           const std::vector<ModuleExternalBinding>&) override {
        throw std::runtime_error("unexpected backend call");
    }
    BackendDualProfileModules create_dual_profile_modules(const void*, std::size_t,
                                                          const ModuleCreateOptions&) override {
        throw std::runtime_error("unexpected backend call");
    }
    const char* name() const override { return "trt"; }
};

std::string byte_symbol(int byte) {
    const auto printable = [](int b) {
        return (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
    };
    int extra = 0;
    for (int b = 0; b < byte; ++b)
        extra += printable(b) ? 0 : 1;
    const unsigned cp =
        printable(byte) ? static_cast<unsigned>(byte) : 256U + static_cast<unsigned>(extra);
    if (cp < 0x80)
        return std::string(1, static_cast<char>(cp));
    return {static_cast<char>(0xC0 | (cp >> 6)), static_cast<char>(0x80 | (cp & 0x3F))};
}

// The 256 byte symbols and no merges: every byte is one token, its own id.
std::string byte_tokenizer_json() {
    nlohmann::json vocab = nlohmann::json::object();
    for (int byte = 0; byte < 256; ++byte)
        vocab[byte_symbol(byte)] = byte;
    constexpr auto pattern =
        R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
    const nlohmann::json json = {
        {"version", "1.0"},
        {"added_tokens", nlohmann::json::array({{{"content", "<|end_of_text|>"}, {"id", 256}}})},
        {"normalizer", nullptr},
        {"pre_tokenizer",
         {{"type", "Sequence"},
          {"pretokenizers",
           {{{"type", "Split"},
             {"pattern", {{"Regex", pattern}}},
             {"behavior", "Isolated"},
             {"invert", false}},
            {{"type", "ByteLevel"}, {"add_prefix_space", false}, {"use_regex", false}}}}}},
        {"post_processor", nlohmann::json::parse(R"({
            "type":"Sequence",
            "processors":[{"type":"ByteLevel"},{"type":"TemplateProcessing",
                "single":[{"Sequence":{"id":"A","type_id":0}},{"SpecialToken":{"id":"<|end_of_text|>","type_id":0}}],
                "special_tokens":{"<|end_of_text|>":{"id":"<|end_of_text|>","ids":[256],"tokens":["<|end_of_text|>"]}}
            }]
        })")},
        {"model",
         {{"type", "BPE"},
          {"ignore_merges", true},
          {"vocab", vocab},
          {"merges", nlohmann::json::array()}}},
    };
    return json.dump();
}

void tokenizer_contract() {
    using nlohmann::json;
    using trtmc::eurobert::Tokenizer;
    const auto valid = json::parse(byte_tokenizer_json());
    const auto reject = [&](const json& malformed, const char* message) {
        rejects<std::invalid_argument>([&] { Tokenizer::from_json(malformed.dump()); }, message);
    };
    auto malformed = valid;
    malformed["version"] = "2.0";
    reject(malformed, "an unknown tokenizer version");

    malformed = valid;
    malformed["model"]["vocab"]["a"] = 98;
    reject(malformed, "a duplicate base vocabulary ID");
    malformed["model"]["vocab"]["a"] = 260;
    reject(malformed, "a noncontiguous base vocabulary ID");

    malformed = valid;
    auto& model = malformed["model"];
    model["vocab"]["ab"] = 256;
    malformed["added_tokens"][0]["id"] = 257;
    malformed["post_processor"]["processors"][1]["special_tokens"]["<|end_of_text|>"]["ids"] = {
        257};
    model["merges"] = json::array({json::array({"a", "b", "c"})});
    reject(malformed, "a three-part merge");
    model["merges"] = json::array({"a b"});
    reject(malformed, "a string-format merge");
    model["merges"] = json::array({json::array({"a", "b"}), json::array({"a", "b"})});
    reject(malformed, "a duplicate merge");
    model["merges"] = json::array({json::array({"a", "bc"})});
    model["vocab"].erase("ab");
    model["vocab"]["abc"] = 256;
    reject(malformed, "a merge whose operand is absent");

    const auto tokenizer = Tokenizer::from_json(valid.dump());
    check(tokenizer.encode("a", 2) == std::vector<std::int32_t>({'a', 256}),
          "the text budget includes EOS");
    rejects<std::invalid_argument>([&] { tokenizer.encode("a", 1); },
                                   "a sequence whose EOS exceeds the budget");
    try {
        tokenizer.encode(std::string(2 * 1024 * 1024, '!'), 4);
        throw std::runtime_error("oversized BPE piece accepted");
    } catch (const std::invalid_argument& error) {
        check(std::string_view(error.what()).find("text byte length cannot fit") !=
                  std::string_view::npos,
              "oversized input is rejected before decoding");
    }
    auto whitespace_tokens = valid;
    whitespace_tokens["added_tokens"].push_back({{"content", " <x>"}, {"id", 257}});
    whitespace_tokens["added_tokens"].push_back(
        {{"content", " <y>"}, {"id", 258}, {"lstrip", true}});
    const auto whitespace_tokenizer = Tokenizer::from_json(whitespace_tokens.dump());
    check(whitespace_tokenizer.encode("a <x>b", 4) ==
              std::vector<std::int32_t>({'a', 257, 'b', 256}),
          "an added token can start with whitespace");
    check(whitespace_tokenizer.encode("a  <x>", 4) ==
              std::vector<std::int32_t>({'a', ' ', 257, 256}),
          "a plain added token retains preceding whitespace");
    check(whitespace_tokenizer.encode("a  <y>", 3) == std::vector<std::int32_t>({'a', 258, 256}),
          "a whitespace-prefixed token can strip a preceding space");
    check(whitespace_tokenizer.encode(std::string(2 * 1024 * 1024, ' ') + "<y>", 2) ==
              std::vector<std::int32_t>({258, 256}),
          "whitespace-prefixed tokens preserve bounded scanning");
    check(whitespace_tokenizer.encode("a b", 4) == std::vector<std::int32_t>({'a', ' ', 'b', 256}),
          "unmatched whitespace is still encoded by BPE");

    auto with_mask = valid;
    with_mask["added_tokens"].push_back({{"content", "<|mask|>"}, {"id", 257}, {"lstrip", true}});
    const auto stripping_tokenizer = Tokenizer::from_json(with_mask.dump());
    check(stripping_tokenizer.encode(std::string(2 * 1024 * 1024, ' ') + "<|mask|>", 2) ==
              std::vector<std::int32_t>({257, 256}),
          "the byte budget preserves whitespace removed by a mask token");
    try {
        stripping_tokenizer.encode(std::string("\xff") + std::string(8192, '!'), 4);
        throw std::runtime_error("invalid UTF-8 accepted");
    } catch (const std::invalid_argument& error) {
        check(std::string_view(error.what()).find("UTF-8") != std::string_view::npos,
              "stripping mode rejects a malformed prefix before scanning the rest");
    }
    try {
        stripping_tokenizer.encode(std::string(2 * 1024 * 1024, '!') + "<|mask|>", 4);
        throw std::runtime_error("oversized BPE piece accepted");
    } catch (const std::invalid_argument& error) {
        check(std::string_view(error.what()).find("text byte length cannot fit") !=
                  std::string_view::npos,
              "oversized BPE input is rejected before splitting");
    }
}

class BundleFile {
  public:
    BundleFile(const std::string& task,
               const std::vector<std::pair<std::string, std::string>>& sections) {
        char pattern[] = "/tmp/trtmc-eurobert-XXXXXX";
        const int fd = mkstemp(pattern);
        if (fd < 0)
            throw std::runtime_error("cannot create a test bundle");
        close(fd);
        path_ = pattern;
        nlohmann::json index = nlohmann::json::object();
        std::uint64_t offset = 0;
        for (const auto& [name, data] : sections) {
            index[name] = {{"offset", offset}, {"length", data.size()}};
            offset += data.size();
        }
        const std::string header = nlohmann::json{
            {"format", 1},
            {"family", "eurobert"},
            {"task", task},
            {"backend", "trt"},
            {"sections", index}}.dump();
        std::ofstream output(path_, std::ios::binary);
        output.write(reinterpret_cast<const char*>(kBundleMagic), 8);
        for (int shift = 0; shift < 64; shift += 8)
            output.put(static_cast<char>((header.size() >> shift) & 0xffU));
        output << header;
        for (const auto& section : sections)
            output << section.second;
    }
    ~BundleFile() {
        std::error_code ignored;
        std::filesystem::remove(path_, ignored);
    }
    const std::string& path() const { return path_; }

  private:
    std::string path_;
};

void factory_contract() {
    const std::string runtime =
        R"({"vocab_size":300,"labels":["O","B-x","I-x"],"max_sequence_length":4})";
    {
        BundleFile file("text_to_head_scores", {{"runtime.json", runtime},
                                                {"tokenizer.json", byte_tokenizer_json()},
                                                {"engine.plan", "PLAN"}});
        BundleReader reader(file.path());
        Backend backend;
        std::unique_ptr<ITask> task(trtmc_create_family({reader, backend}));
        auto* model = dynamic_cast<TokenClassifier*>(task.get());
        check(model != nullptr && backend.calls == 1, "the factory loads one engine");
        const auto result = model->run(TextToHeadScoresRequest{std::string_view("Hi!")}, {});
        check(result.shape == std::vector<std::uint64_t>({4, kLabels}),
              "the bundle tokenizer appends EOS");
        check(result.values[0] == 'H' * 1.0f - 0.5f && result.values[3] == 'i' * 1.0f - 0.5f &&
                  result.values[6] == '!' * 1.0f - 0.5f && result.values[9] == 255.5f,
              "byte ids reach the engine");
        rejects<std::invalid_argument>(
            [&] { model->run(TextToHeadScoresRequest{std::string_view("12345")}, {}); },
            "text above the bound");
        rejects<std::invalid_argument>(
            [&] { model->run(TextToHeadScoresRequest{std::string_view("\xFF")}, {}); },
            "malformed UTF-8");
    }
    for (const auto* task : {"text_to_token_features", "text_to_pooled_features"}) {
        BundleFile file(task, {{"runtime.json", runtime}, {"engine.plan", "PLAN"}});
        BundleReader reader(file.path());
        Backend backend;
        rejects<std::runtime_error>(
            [&] { std::unique_ptr<ITask> made(trtmc_create_family({reader, backend})); },
            "a bundle of another task");
        check(backend.calls == 0, "an unsupported bundle never reaches the backend");
    }
    {
        BundleFile file("text_to_head_scores",
                        {{"runtime.json", R"({"vocab_size":300,"max_sequence_length":4})"},
                         {"tokenizer.json", byte_tokenizer_json()},
                         {"engine.plan", "PLAN"}});
        BundleReader reader(file.path());
        Backend backend;
        rejects<std::runtime_error>(
            [&] { std::unique_ptr<ITask> made(trtmc_create_family({reader, backend})); },
            "a runtime.json without labels");
        check(backend.calls == 0, "an invalid runtime.json never reaches the backend");
    }
    {
        BundleFile file(
            "text_to_head_scores",
            {{"runtime.json", R"({"vocab_size":200,"labels":["O"],"max_sequence_length":4})"},
             {"tokenizer.json", byte_tokenizer_json()},
             {"engine.plan", "PLAN"}});
        BundleReader reader(file.path());
        Backend backend;
        rejects<std::runtime_error>(
            [&] { std::unique_ptr<ITask> made(trtmc_create_family({reader, backend})); },
            "a tokenizer larger than the embedding table");
    }
}

} // namespace

int main() {
    try {
        task_contract();
        engine_contract();
        tokenizer_contract();
        factory_contract();
        std::cout << "eurobert task contracts passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
