/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/t5gemma2/runtime/plugin.cpp"

#include <cerrno>
#include <chrono>
#include <functional>
#include <future>
#include <iostream>
#include <nlohmann/json.hpp>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

namespace {

struct EncoderReached {};

class AdmissionEngine final : public trtmc::ITrtModule {
  public:
    using Forward = std::function<trtmc::TensorMap(const trtmc::TensorMap&)>;
    explicit AdmissionEngine(Forward forward = {}) : forward_(std::move(forward)) {}
    trtmc::TensorMap forward(const trtmc::TensorMap& inputs) override {
        if (forward_)
            return forward_(inputs);
        throw EncoderReached{};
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
    bool ok() const override { unexpected(); }
    void keep_alive(std::shared_ptr<void>) override { unexpected(); }

  private:
    Forward forward_;
    [[noreturn]] static void unexpected() {
        throw std::logic_error("Unexpected admission-test engine operation");
    }
};

class ObservedTokenizer final : public trtmc::ITokenizer {
  public:
    explicit ObservedTokenizer(std::atomic<int>& encodes) : encodes_(encodes) {}
    std::vector<int32_t> encode(const std::string&) const override {
        ++encodes_;
        return {3};
    }
    std::string decode(const std::vector<int32_t>&) const override { return "decoded"; }
    int32_t id_for_token(std::string_view) const override { return -1; }
    std::string token_for_id(int32_t) const override { return {}; }

  private:
    std::atomic<int>& encodes_;
};

struct ResumeOnExit {
    std::promise<void>& resume;
    ~ResumeOnExit() { resume.set_value(); }
};

void test_overlapping_requests() {
    float hidden[4]{}, logits[6]{0, 1, 0, 0, 0, 0};
    std::atomic<int> encodes{0}, forwards{0};
    std::atomic<bool> fail_encoder{false};
    std::promise<void> entered, resume;
    auto entered_future = entered.get_future();
    auto release = resume.get_future().share();
    const auto encoder_output = [&](const trtmc::TensorMap&) {
        return trtmc::TensorMap{{"encoder_hidden", {hidden, {4, 1}, trtmc::DType::kFloat32}}};
    };
    const auto decoder_output = [&](const trtmc::TensorMap&) {
        return trtmc::TensorMap{{"logits", {logits, {6}, trtmc::DType::kFloat32}}};
    };
    const nlohmann::json profile{{"sequence_length", 4}, {"hidden_size", 1}, {"vocab_size", 6},
                                 {"pad_id", 0},          {"eos_id", 1},      {"bos_id", 2}};
    trtmc::t5gemma2::Pipeline pipeline(
        std::make_unique<AdmissionEngine>([&](const trtmc::TensorMap& inputs) {
            if (forwards.fetch_add(1) == 0) {
                entered.set_value();
                release.wait();
            } else if (release.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
                throw std::runtime_error("An overlapping call reached the encoder");
            }
            if (fail_encoder.exchange(false))
                throw std::runtime_error("injected encoder failure");
            return encoder_output(inputs);
        }),
        std::make_unique<AdmissionEngine>(decoder_output),
        std::make_unique<ObservedTokenizer>(encodes), profile);
    const int32_t ids[4]{3, 3, 3, 3};
    trtmc::internal::TextContinuationRequest input;
    input.prefix = trtmc::Span<const int32_t>{ids, 4};
    auto first = std::async(std::launch::async, [&] { return pipeline.run(input, {}); });
    {
        // Unblock the worker before its future is destroyed, including on a failed assertion.
        const ResumeOnExit unblock{resume};
        if (entered_future.wait_for(std::chrono::seconds(10)) != std::future_status::ready)
            throw std::runtime_error("The first request did not reach the encoder");
        trtmc::internal::TextContinuationRequest overlapping;
        overlapping.prefix = std::string_view("a");
        for (int attempt = 0; attempt < 2; ++attempt) {
            bool rejected = false;
            try {
                pipeline.run(overlapping, {});
            } catch (const std::invalid_argument& error) {
                rejected = std::string_view(error.what()).find("overlapping requests") !=
                           std::string_view::npos;
            }
            if (!rejected || encodes.load() != 0 || forwards.load() != 1)
                throw std::runtime_error("Overlapping input reached the tokenizer or engine");
        }
        trtmc::t5gemma2::Pipeline independent(std::make_unique<AdmissionEngine>(encoder_output),
                                              std::make_unique<AdmissionEngine>(decoder_output),
                                              std::make_unique<ObservedTokenizer>(encodes),
                                              profile);
        if (independent.run(input, {}).token_ids != std::vector<int32_t>{1})
            throw std::runtime_error("Independent pipelines must admit independent calls");
    }
    if (first.get().token_ids != std::vector<int32_t>{1} || forwards.load() != 1)
        throw std::runtime_error("Rejected overlap interfered with the active request");
    trtmc::internal::TextContinuationRequest text;
    text.prefix = std::string_view("a");
    if (pipeline.run(text, {}).text != "decoded" || encodes.load() != 1)
        throw std::runtime_error("Admission was not released after successful generation");
    trtmc::internal::TextContinuationRequest empty;
    empty.prefix = trtmc::Span<const int32_t>{};
    try {
        pipeline.run(empty, {});
        throw std::runtime_error("Empty input was unexpectedly accepted");
    } catch (const std::invalid_argument&) {
    }
    fail_encoder = true;
    bool failed_in_encoder = false;
    try {
        pipeline.run(input, {});
    } catch (const std::runtime_error& error) {
        failed_in_encoder = std::string_view(error.what()) == "injected encoder failure";
    }
    if (!failed_in_encoder || pipeline.run(input, {}).token_ids != std::vector<int32_t>{1})
        throw std::runtime_error("Admission was not released after an exception");
}

void test_token_span_admission() {
    const nlohmann::json profile{{"sequence_length", 4},
                                 {"hidden_size", 1},
                                 {"vocab_size", 6},
                                 {"pad_id", 0},
                                 {"eos_id", 1}};
    // Isolate a regression's invalid read so it becomes an ordinary test failure.
    const auto child = fork();
    if (child < 0)
        throw std::runtime_error("Could not fork the protected-span check");
    if (child == 0) {
        const rlimit no_core{0, 0};
        if (setrlimit(RLIMIT_CORE, &no_core) != 0)
            _exit(1);
        const auto page_size = sysconf(_SC_PAGESIZE);
        if (page_size < static_cast<long>(5 * sizeof(int32_t)))
            _exit(1);
        void* guard = mmap(nullptr, static_cast<std::size_t>(page_size), PROT_NONE,
                           MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (guard == MAP_FAILED)
            _exit(1);
        try {
            trtmc::t5gemma2::Pipeline admission(std::make_unique<AdmissionEngine>(), nullptr,
                                                nullptr, profile);
            trtmc::internal::TextContinuationRequest input;
            input.prefix = trtmc::Span<const int32_t>{static_cast<const int32_t*>(guard), 5};
            admission.run(input, {});
        } catch (const std::invalid_argument& error) {
            _exit(std::string(error.what()).find("encoder input") != std::string::npos ? 0 : 1);
        } catch (...) {
            _exit(1);
        }
        _exit(1);
    }
    int status = 0;
    pid_t waited;
    do {
        waited = waitpid(child, &status, 0);
    } while (waited < 0 && errno == EINTR);
    if (waited != child || !WIFEXITED(status) || WEXITSTATUS(status) != 0)
        throw std::runtime_error("Oversized token span was read or was not rejected early");

    trtmc::t5gemma2::Pipeline admission(std::make_unique<AdmissionEngine>(), nullptr, nullptr,
                                        profile);
    const int32_t ids[4]{3, 3, 3, 3};
    trtmc::internal::TextContinuationRequest input;
    input.prefix = trtmc::Span<const int32_t>{ids, 4};
    try {
        admission.run(input, {});
    } catch (const EncoderReached&) {
        return;
    }
    throw std::runtime_error("Token span at the encoder limit did not reach the engine");
}

} // namespace

int main() {
    const std::string raw =
        R"json({"model":{"type":"BPE","vocab":{"<pad>":0,"<eos>":1,"<bos>":2,"a":3,"b":4,"ab":5},"merges":[["a","b"]]},"added_tokens":[{"id":0,"content":"<pad>","special":true},{"id":1,"content":"<eos>","special":true},{"id":2,"content":"<bos>","special":true}],"normalizer":{"type":"Replace","pattern":{"String":" "},"content":"▁"},"post_processor":{"type":"TemplateProcessing","single":[{"SpecialToken":{"id":"<bos>","type_id":0}},{"Sequence":{"id":"A","type_id":0}}],"special_tokens":{"<bos>":{"id":"<bos>","ids":[2],"tokens":["<bos>"]}}}})json";
    try {
        auto tokenizer = trtmc::CreateBpeTokenizer(raw.data(), raw.size(), true);
        if (tokenizer->encode("ab") != std::vector<int32_t>{2, 5})
            throw std::runtime_error("Encoder BOS or ranked BPE merge mismatch");
        if (tokenizer->decode({2, 5, 1}) != "ab")
            throw std::runtime_error("Decoder special tokens were not filtered");
        if (tokenizer->encode("") != std::vector<int32_t>{2})
            throw std::runtime_error("Empty input must retain the BOS template");
        auto bare = trtmc::CreateBpeTokenizer(raw.data(), raw.size(), false);
        if (!bare->encode("").empty())
            throw std::runtime_error("Empty input without special tokens must stay empty");
        auto merge_config = nlohmann::json::parse(raw);
        merge_config["model"]["vocab"]["!"] = 6;
        merge_config["model"]["vocab"]["a!"] = 7;
        merge_config["model"]["merges"].push_back({"a", "!"});
        merge_config["pre_tokenizer"] = nullptr;
        auto serialized = merge_config.dump();
        auto unsplit = trtmc::CreateBpeTokenizer(serialized.data(), serialized.size(), false);
        if (unsplit->encode("a!") != std::vector<int32_t>{7})
            throw std::runtime_error("An absent pre-tokenizer must permit cross-boundary merges");

        merge_config["pre_tokenizer"] = {
            {"type", "ByteLevel"}, {"use_regex", false}, {"add_prefix_space", false}};
        serialized = merge_config.dump();
        unsplit = trtmc::CreateBpeTokenizer(serialized.data(), serialized.size(), false);
        if (unsplit->encode("a!") != std::vector<int32_t>{7})
            throw std::runtime_error("ByteLevel use_regex=false must permit cross-boundary merges");

        auto unicode_config = nlohmann::json::parse(
            R"({"model":{"vocab":{"▁":0,"é":1,"a":2,"!":3,"a!":4,"Ġ":5,"Ġa":6},"merges":[["a","!"],["Ġ","a"]]},"pre_tokenizer":null,"normalizer":null})");
        serialized = unicode_config.dump();
        auto unicode = trtmc::CreateBpeTokenizer(serialized.data(), serialized.size(), false);
        if (unicode->encode("é") != std::vector<int32_t>{1} ||
            unicode->encode("a!") != std::vector<int32_t>{4})
            throw std::runtime_error(
                "Bare BPE must preserve Unicode without SentencePiece or byte mapping");
        unicode_config["pre_tokenizer"] = {
            {"type", "ByteLevel"}, {"use_regex", false}, {"add_prefix_space", true}};
        serialized = unicode_config.dump();
        auto prefixed = trtmc::CreateBpeTokenizer(serialized.data(), serialized.size(), false);
        if (prefixed->encode("a") != std::vector<int32_t>{6} ||
            prefixed->encode(" a") != std::vector<int32_t>{6})
            throw std::runtime_error(
                "ByteLevel prefix spaces must apply once without regex splitting");
        const std::string truncated =
            R"({"model":{"vocab":{"Ã":0,"©":1},"merges":[]},"decoder":{"type":"ByteLevel"}})";
        auto bytelevel = trtmc::CreateBpeTokenizer(truncated.data(), truncated.size(), false);
        if (bytelevel->decode({0}) != "\xef\xbf\xbd" || bytelevel->decode({0, 1}) != "é")
            throw std::runtime_error(
                "ByteLevel must replace incomplete UTF-8 after joining tokens");

        const std::string fallback_encoder =
            R"json({"model":{"vocab":{"▁":0,"a":1,"<0xC3>":2,"<0xA9>":3},"merges":[],"byte_fallback":true},"normalizer":{"type":"Replace","pattern":{"String":" "},"content":"▁"}})json";
        auto fallback =
            trtmc::CreateBpeTokenizer(fallback_encoder.data(), fallback_encoder.size(), false);
        if (fallback->encode("é") != std::vector<int32_t>{2, 3} ||
            fallback->encode("a") != std::vector<int32_t>{1})
            throw std::runtime_error("SentencePiece byte fallback must retain known symbols");

        auto bare_config = nlohmann::json::parse(fallback_encoder);
        bare_config["normalizer"] = nullptr;
        bare_config["pre_tokenizer"] = nullptr;
        serialized = bare_config.dump();
        auto bare_fallback = trtmc::CreateBpeTokenizer(serialized.data(), serialized.size(), false);
        if (bare_fallback->encode("é") != std::vector<int32_t>{2, 3} ||
            bare_fallback->encode("a") != std::vector<int32_t>{1})
            throw std::runtime_error("Bare BPE byte fallback must retain known symbols");

        const auto byte_config = nlohmann::json::parse(
            R"json({"model":{"vocab":{"<0x":0,"41>":1,"<0x41>":2,"<0xC3>":3,"<0xA9>":4,"<0xE2>":5,"<0x82>":6},"merges":[]},"decoder":{"type":"Sequence","decoders":[{"type":"ByteFallback"},{"type":"Fuse"}]}})json");
        serialized = byte_config.dump();
        auto bytes = trtmc::CreateBpeTokenizer(serialized.data(), serialized.size(), false);
        if (bytes->decode({0, 1}) != "<0x41>" || bytes->decode({2}) != "A")
            throw std::runtime_error("ByteFallback must preserve original token boundaries");
        if (bytes->decode({3, 4}) != "é" || bytes->decode({3}) != "\xef\xbf\xbd" ||
            bytes->decode({5, 6}) != "\xef\xbf\xbd\xef\xbf\xbd")
            throw std::runtime_error("ByteFallback UTF-8 replacement must match the reference");
        // JSON serialization must succeed even if generation stops mid-character.
        (void)nlohmann::json{{"text", bytes->decode({5, 6})}}.dump();
        trtmc::t5gemma2::Pipeline short_profile(nullptr, nullptr, nullptr,
                                                {{"sequence_length", 2}});
        const auto fields = short_profile.task_bindings().at(0).fields;
        if (*trtmc::internal::config_get<int64_t>({}, fields, "max_new_tokens") != 1)
            throw std::runtime_error("Omitted generation must fit the shortest valid profile");

        trtmc::t5gemma2::Pipeline admission(nullptr, nullptr,
                                            trtmc::CreateBpeTokenizer(raw.data(), raw.size(), true),
                                            {{"sequence_length", 4},
                                             {"hidden_size", 1},
                                             {"vocab_size", 6},
                                             {"pad_id", 0},
                                             {"eos_id", 1}});
        const auto rejected = [&](const trtmc::internal::TextContinuationRequest& input,
                                  const char* diagnostic) {
            try {
                admission.run(input, {});
            } catch (const std::invalid_argument& error) {
                return std::string(error.what()).find(diagnostic) != std::string::npos;
            }
            return false;
        };
        trtmc::internal::TextContinuationRequest input;
        const std::string oversized_prompt(65537, 'a');
        input.prefix = std::string_view(oversized_prompt);
        if (!rejected(input, "65536-byte"))
            throw std::runtime_error("Oversized text must fail before tokenization");
        test_token_span_admission();
        test_overlapping_requests();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
