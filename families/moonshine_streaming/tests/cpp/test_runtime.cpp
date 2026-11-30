/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/moonshine_streaming/runtime/plugin.cpp"

#include <iostream>

namespace {
using namespace trtmc;
class FixedOutput final : public ITrtModule {
  public:
    explicit FixedOutput(TensorMap outputs) : outputs_(std::move(outputs)) {}
    TensorMap forward(const TensorMap&) override { return outputs_; }
    DeviceTensorMap forward_device(const DeviceTensorMap&) override {
        throw std::logic_error("Unexpected module operation");
    }
    void forward_device_async(const DeviceTensorMap&) override {
        throw std::logic_error("Unexpected module operation");
    }
    void forward_async(const TensorMap&) override {
        throw std::logic_error("Unexpected module operation");
    }
    void sync() override { throw std::logic_error("Unexpected module operation"); }
    cudaStream_t stream() const override { throw std::logic_error("Unexpected module operation"); }
    void enable_cuda_graph() override { throw std::logic_error("Unexpected module operation"); }
    bool cuda_graph_active() const override {
        throw std::logic_error("Unexpected module operation");
    }
    bool cuda_graph_captured() const override {
        throw std::logic_error("Unexpected module operation");
    }
    int32_t profile_idx() const override { throw std::logic_error("Unexpected module operation"); }
    std::vector<TensorInfo> input_info() const override {
        throw std::logic_error("Unexpected module operation");
    }
    std::vector<TensorInfo> output_info() const override {
        throw std::logic_error("Unexpected module operation");
    }
    bool has_input(const std::string&) const override {
        throw std::logic_error("Unexpected module operation");
    }
    bool has_output(const std::string&) const override {
        throw std::logic_error("Unexpected module operation");
    }
    DType tensor_dtype(const std::string&) const override {
        throw std::logic_error("Unexpected module operation");
    }
    std::vector<int64_t> tensor_shape(const std::string&) const override {
        throw std::logic_error("Unexpected module operation");
    }
    std::vector<int64_t> input_profile_shape(const std::string&, int32_t,
                                             ProfileShapeSelector) const override {
        throw std::logic_error("Unexpected module operation");
    }
    int32_t optimization_profile_count() const override {
        throw std::logic_error("Unexpected module operation");
    }
    void* device_ptr(const std::string&) const override {
        throw std::logic_error("Unexpected module operation");
    }
    void bind_external(const std::string&, void*) override {
        throw std::logic_error("Unexpected module operation");
    }
    void bind_external(const std::string&, void*, const std::vector<int64_t>&) override {
        throw std::logic_error("Unexpected module operation");
    }
    int32_t input_rank(const std::string&) const override {
        throw std::logic_error("Unexpected module operation");
    }
    bool input_is_dynamic(const std::string&) const override {
        throw std::logic_error("Unexpected module operation");
    }
    void reset_execution_context() override {
        throw std::logic_error("Unexpected module operation");
    }
    void set_timing_label(std::string) override {
        throw std::logic_error("Unexpected module operation");
    }
    bool ok() const override { throw std::logic_error("Unexpected module operation"); }
    void keep_alive(std::shared_ptr<void>) override {
        throw std::logic_error("Unexpected module operation");
    }

  private:
    TensorMap outputs_;
};
} // namespace

int main() {
    try {
        trtmc::moonshine_streaming::Pipeline pipeline(nullptr, nullptr, nullptr,
                                                      {{"decoder_length", 64}});
        const auto fields = pipeline.task_bindings().at(0).fields;
        if (*trtmc::internal::config_get<int64_t>({}, fields, "max_output_tokens") != 63)
            throw std::runtime_error("Default must reserve a decoder BOS slot");
        const trtmc::internal::ConfigEntry explicit_budget{"max_output_tokens", int64_t{128}};
        if (*trtmc::internal::config_get<int64_t>({&explicit_budget, 1}, fields,
                                                  "max_output_tokens") != 128)
            throw std::runtime_error("Explicit budgets must reach the range validator unchanged");

        using namespace trtmc;
        float hidden[2]{}, mask[1]{1}, logits[3]{0, 0, 1}, audio[4]{};
        const std::string minimal =
            R"({"model":{"vocab":{"pad":0,"bos":1,"eos":2}},"decoder":{"type":"ByteLevel"}})";
        const nlohmann::json profile{{"decoder_length", 64}, {"max_samples", 4},
                                     {"frame_length", 1},    {"encoded_frames", 1},
                                     {"source_width", 2},    {"vocab_size", 3},
                                     {"sample_rate", 16000}, {"pad_id", 0},
                                     {"bos_id", 1},          {"eos_id", 2}};
        const auto make_pipeline = [&](bool transposed) {
            return moonshine_streaming::Pipeline(
                std::make_unique<FixedOutput>(TensorMap{
                    {"encoder_hidden",
                     {hidden, transposed ? std::vector<int64_t>{2, 1} : std::vector<int64_t>{1, 2},
                      DType::kFloat32}},
                    {"encoder_mask", {mask, {1}, DType::kFloat32}}}),
                std::make_unique<FixedOutput>(
                    TensorMap{{"logits", {logits, {3}, DType::kFloat32}}}),
                CreateBpeTokenizer(minimal.data(), minimal.size(), false, 3, true), profile);
        };
        internal::SpeechTranscriptionRequest request;
        request.audio.samples = {audio, 4};
        request.audio.channels = 1;
        auto valid_pipeline = make_pipeline(false);
        if (valid_pipeline.run(request, {}).token_ids != std::vector<int32_t>{2})
            throw std::runtime_error(
                "Omitted cap must complete transcription on a 64-position profile");
        bool oversized = false;
        try {
            valid_pipeline.run(request, {&explicit_budget, 1});
        } catch (const std::invalid_argument& error) {
            oversized = std::string(error.what()).find("decoder profile") != std::string::npos;
        }
        if (!oversized)
            throw std::runtime_error("Oversized explicit cap must fail transcription");
        bool transposed = false;
        try {
            make_pipeline(true).run(request, {});
        } catch (const std::runtime_error& error) {
            transposed = std::string(error.what()).find("output shape") != std::string::npos;
        }
        if (!transposed)
            throw std::runtime_error("Transposed encoder memory must fail before decoding");

        const std::vector<trtmc::TensorInfo> declared{{"input_ids", {64}, trtmc::DType::kInt32}};
        trtmc::moonshine_streaming::require_inputs(declared, declared);
        bool mismatched = false;
        try {
            trtmc::moonshine_streaming::require_inputs({{"input_ids", {256}, trtmc::DType::kInt32}},
                                                       declared);
        } catch (const std::runtime_error& error) {
            mismatched = std::string(error.what()).find("profile mismatch") != std::string::npos;
        }
        if (!mismatched)
            throw std::runtime_error("Mismatched plan shape was accepted");
        nlohmann::json json = {
            {"model", {{"vocab", {{"word", 0}}}}},
            {"added_tokens", {{{"content", "</s>"}, {"id", 1}, {"special", true}}}},
            {"pre_tokenizer", {{"type", "UnusedEncodeOnlyConfiguration"}}},
            {"decoder", {{"type", "ByteLevel"}}}};
        auto serialized = json.dump();
        auto tokenizer =
            trtmc::CreateBpeTokenizer(serialized.data(), serialized.size(), false, 2, true);
        if (tokenizer->decode({0, 1}) != "word")
            throw std::runtime_error("Decode-only configuration must ignore encoding stages");
        json["added_tokens"][0]["id"] = 2;
        serialized = json.dump();
        bool rejected = false;
        try {
            trtmc::CreateBpeTokenizer(serialized.data(), serialized.size(), false, 2, true);
        } catch (const std::runtime_error& error) {
            rejected = std::string(error.what()).find("model vocabulary") != std::string::npos;
        }
        if (!rejected)
            throw std::runtime_error("Oversized added-token ID was accepted");
        json["model"]["vocab"] = {{"word", 0}, {"tail", 2}};
        json["added_tokens"][0]["id"] = 1;
        serialized = json.dump();
        tokenizer = trtmc::CreateBpeTokenizer(serialized.data(), serialized.size(), false, 3, true);
        if (tokenizer->decode({0, 2}) != "wordtail")
            throw std::runtime_error("Sparse ID lost");
        json["added_tokens"][0]["content"] = "word";
        json["added_tokens"][0]["id"] = 0;
        serialized = json.dump();
        trtmc::CreateBpeTokenizer(serialized.data(), serialized.size(), false, 3, true);
        for (const auto& invalid :
             {nlohmann::json(0.5), nlohmann::json(4294967296ULL), nlohmann::json(-1)}) {
            json["added_tokens"][0]["id"] = invalid;
            serialized = json.dump();
            bool caught = false;
            try {
                trtmc::CreateBpeTokenizer(serialized.data(), serialized.size(), false, 3, true);
            } catch (const std::runtime_error& error) {
                caught = std::string(error.what()).find("integer") != std::string::npos;
            }
            if (!caught)
                throw std::runtime_error("Invalid token ID accepted");
        }
        const std::string occupied_empty =
            R"({"model":{"vocab":{"":0},"merges":[]},"added_tokens":[{"content":"x","id":0,"special":true}],"decoder":{"type":"ByteLevel"}})";
        bool conflict = false;
        try {
            trtmc::CreateBpeTokenizer(occupied_empty.data(), occupied_empty.size(), false, 1, true);
        } catch (const std::runtime_error& error) {
            conflict = std::string(error.what()).find("Conflicting") != std::string::npos;
        }
        if (!conflict)
            throw std::runtime_error("An occupied empty-token ID was overwritten");
        if (trtmc::moonshine_streaming::frame_count(INT32_MAX, 1) != 536870912)
            throw std::runtime_error("Frame count overflow");
        bool caught = false;
        try {
            trtmc::moonshine_streaming::Pipeline bad(nullptr, nullptr, nullptr,
                                                     {{"decoder_length", 4294967360ULL}});
        } catch (const std::runtime_error&) {
            caught = true;
        }
        if (!caught)
            throw std::runtime_error("Narrowed decoder length accepted");
        json = {{"model", {{"vocab", {{"<0xC3>", 0}, {"<0xA9>", 1}}}}},
                {"decoder",
                 {{"type", "Sequence"},
                  {"decoders", {{{"type", "ByteFallback"}}, {{"type", "Fuse"}}}}}}};
        serialized = json.dump();
        tokenizer = trtmc::CreateBpeTokenizer(serialized.data(), serialized.size(), false, 2, true);
        if (tokenizer->decode({0}) != "\xEF\xBF\xBD" || tokenizer->decode({0, 1}) != "\xC3\xA9" ||
            tokenizer->decode({0, 1, 0}) != "\xEF\xBF\xBD\xEF\xBF\xBD\xEF\xBF\xBD")
            throw std::runtime_error("Invalid UTF-8 fallback result");
        nlohmann::json(tokenizer->decode({0})).dump();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
