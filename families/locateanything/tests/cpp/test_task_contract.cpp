/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/locateanything/runtime/pipeline.h"

#include <array>
#include <cstring>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>

namespace {
using namespace trtmc;
class State final : public LocateanythingInferenceState {
  public:
    int pos{0};
    int resets{0};
    void reset() override {
        ++resets;
        pos = 0;
    }
    void bind_to(ITrtModule&) override {}
    void prepare_step(TensorMap& inputs, int32_t) override {
        inputs["position"] = {&pos, {1}, DType::kInt32};
    }
    void advance(int32_t count) override { pos += count; }
    int32_t position() const override { return pos; }
    int32_t max_length() const override { return 132; }
    int32_t num_layers() const override { return 1; }
    bool needs_attention_mask() const override { return false; }
    std::size_t device_memory_bytes() const override { return 0; }
    const char* state_type() const override { return "test"; }
    bool ok() const override { return true; }
};

class Tokenizer final : public ITokenizer {
  public:
    std::size_t width = 10;
    std::size_t max_input_bytes_per_token() const noexcept override { return width; }
    std::vector<std::int32_t> encode(const std::string& text) const override {
        if (text == "USER: <image><image>\n ASSISTANT:")
            return {1, 6, 6, 2};
        if (text == "USER: <image><image>\ncolor? ASSISTANT:")
            return {1, 6, 6, 2};
        if (text == "prefix")
            return {1, 2};
        throw std::runtime_error("unexpected formatted prompt");
    }
    std::string decode(const std::vector<std::int32_t>& ids) const override {
        std::string text;
        for (auto id : ids)
            text += static_cast<char>('0' + id);
        return text;
    }
    std::int32_t id_for_token(std::string_view token) const override {
        return token == "<image>" ? 6 : -1;
    }
    std::string token_for_id(std::int32_t id) const override {
        if (id == 4)
            return "<box>";
        if (id == 6)
            return "<321>";
        if (id == 7)
            return "</box>";
        return {};
    }
};

class Engine final : public ITrtModule {
  public:
    explicit Engine(bool visual) : vision(visual) {}
    bool vision;
    int calls{0};
    std::vector<float> embeddings;
    TensorMap forward(const TensorMap& inputs) override {
        ++calls;
        if (vision) {
            const auto& px = inputs.at("pixel_values");
            if (px.dtype != DType::kFloat32 || px.numel() != 12)
                throw std::logic_error("unexpected normalized image");
            return {{"image_features", {features.data(), {1, 2, 2}, DType::kFloat32}}};
        }
        if (*static_cast<const float*>(inputs.at("use_input_embed").data) != 0)
            embeddings.push_back(*static_cast<const float*>(inputs.at("input_embed").data));
        const auto pos = *static_cast<const int*>(inputs.at("position").data);
        const auto token = *static_cast<const int*>(inputs.at("token_id").data);
        const int best = (token + pos + 1) % 8;
        logits.fill(0);
        logits[best] = 1;
        logits[(best + 1) % 8] = 0.8F;
        return {{"logits", {logits.data(), {1, 8}, DType::kFloat32}}};
    }
    void forward_async(const TensorMap&) override {
        throw std::logic_error("unexpected async path");
    }
    DeviceTensorMap forward_device(const DeviceTensorMap&) override { return {}; }
    void forward_device_async(const DeviceTensorMap&) override {}
    void sync() override {}
    cudaStream_t stream() const override { return {}; }
    void enable_cuda_graph() override {}
    bool cuda_graph_active() const override { return false; }
    bool cuda_graph_captured() const override { return false; }
    int32_t profile_idx() const override { return 0; }
    std::vector<TensorInfo> input_info() const override { return {}; }
    std::vector<TensorInfo> output_info() const override { return {}; }
    bool has_input(const std::string& n) const override { return !vision && n == "input_embed"; }
    bool has_output(const std::string&) const override { return true; }
    DType tensor_dtype(const std::string&) const override { return DType::kFloat32; }
    std::vector<int64_t> tensor_shape(const std::string& n) const override {
        return n == "input_embed" ? std::vector<int64_t>{1, 2} : std::vector<int64_t>{1};
    }
    std::vector<int64_t> input_profile_shape(const std::string&, int32_t,
                                             ProfileShapeSelector) const override {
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
    std::array<float, 4> features{1, 2, 3, 4};
    std::array<float, 8> logits{};
};

void check(bool condition, const char* why) {
    if (!condition)
        throw std::runtime_error(why);
}
void check_sparse_vocabulary() {
    const std::string data = R"({"model":{"type":"BPE","vocab":{"a":0},"merges":[]}})";
    auto tokenizer = CreateBpeTokenizer(data.data(), data.size());
    check(tokenizer->max_input_bytes_per_token() == 0 &&
              tokenizer->encode(std::string(1000, 'x') + "a") == std::vector<int32_t>{0},
          "unmapped source bytes do not impose a token-count bound");
}

void check_splitter_bound() {
    nlohmann::json vocab = nlohmann::json::object();
    // Cover every character in the byte encoder alphabet, including its remapped control bytes.
    for (unsigned cp = 33; cp < 384; ++cp) {
        std::string symbol;
        if (cp < 128) {
            symbol.push_back(static_cast<char>(cp));
        } else {
            symbol.push_back(static_cast<char>(0xc0 | (cp >> 6)));
            symbol.push_back(static_cast<char>(0x80 | (cp & 63)));
        }
        vocab[symbol] = cp;
    }
    auto make = [&](const char* pattern, const char* behavior, bool invert,
                    const nlohmann::json& added = nlohmann::json::array()) {
        nlohmann::json split{{"type", "Split"},
                             {"pattern", {{"Regex", pattern}}},
                             {"behavior", behavior},
                             {"invert", invert}};
        nlohmann::json document{
            {"model", {{"type", "BPE"}, {"vocab", vocab}, {"merges", nlohmann::json::array()}}},
            {"pre_tokenizer", {{"type", "Sequence"}, {"pretokenizers", {split}}}}};
        document["added_tokens"] = added;
        const auto data = document.dump();
        return CreateBpeTokenizer(data.data(), data.size());
    };
    auto qwen = make(R"([^\r\n\p{L}])", "Isolated", false);
    check(qwen->max_input_bytes_per_token() == 2, "complete byte-preserving splitter has a bound");
    const std::string long_alias = "<long-input-spelling-for-one-token>";
    auto aliases =
        make(R"([^\r\n\p{L}])", "Isolated", false,
             {{{"id", 400}, {"content", long_alias}}, {{"id", 400}, {"content", "<a>"}}});
    check(aliases->token_for_id(400) == "<a>" &&
              aliases->encode(long_alias + long_alias) == std::vector<int32_t>({400, 400}) &&
              aliases->max_input_bytes_per_token() == long_alias.size(),
          "all recognized source spellings contribute to the input bound");
    auto clip = make(R"(startoftext|\p{L}+|\p{N})", "Removed", true);
    check(clip->max_input_bytes_per_token() == 0 &&
              clip->encode(std::string(1000, ' ') + "a") == std::vector<int32_t>{'a'},
          "removed whitespace must not impose a token-count bound");
}

void check_processor_recipe() {
    const nlohmann::json original = {{"preprocessor_type", "patchify_chw"},
                                     {"image_token_id", 6},
                                     {"fixed_image_size", 448},
                                     {"patch_size", 14},
                                     {"merge_size", 2},
                                     {"temporal_patch_size", 1},
                                     {"num_image_pad_tokens", 256},
                                     {"vision_output_dim", 2},
                                     {"vl_prompt_template", "{image_pads}{prompt}"},
                                     {"image_token_str", "<image>"},
                                     {"interpolation", "bicubic"},
                                     {"image_mean", {0.5, 0.5, 0.5}},
                                     {"image_std", {0.5, 0.5, 0.5}}};
    check(locateanything_parse_preprocess_config(original.dump()).num_image_pad_tokens == 256,
          "canonical MoonViT recipe");
    const nlohmann::json invalid = {{"preprocessor_type", "merge_group_chw"},
                                    {"fixed_image_size", 224},
                                    {"temporal_patch_size", 2},
                                    {"num_image_pad_tokens", 257},
                                    {"merge_size", 3},
                                    {"patch_size", 0},
                                    {"interpolation", "nearest"}};
    for (const auto& entry : invalid.items()) {
        auto altered = original;
        altered[entry.key()] = entry.value();
        try {
            (void)locateanything_parse_preprocess_config(altered.dump());
        } catch (const std::runtime_error&) {
            continue;
        }
        throw std::runtime_error("unexpected processor accepted: " + entry.key());
    }
}

void exercise() {
    auto decoder = std::make_unique<Engine>(false), vision = std::make_unique<Engine>(true);
    auto* dec = decoder.get();
    auto* encoder = vision.get();
    auto state = std::make_unique<State>();
    auto* cache = state.get();
    LocateAnythingConfig config;
    config.vocab_size = 8;
    config.id_eos = 4;
    config.image_token_id = 6;
    config.vision_output_dim = 2;
    config.prefill_max_length = 132;
    LocateAnythingPreprocessConfig prep;
    prep.fixed_image_size = 2;
    prep.patch_size = 1;
    prep.preprocessor_type = "patchify_chw";
    prep.image_token_str = "<image>";
    prep.vl_prompt_template = "USER: {image_pads}\n{prompt} ASSISTANT:";
    prep.num_image_pad_tokens = 2;
    prep.image_token_id = 6;
    prep.vision_output_dim = 2;
    auto oversized_frame = prep;
    oversized_frame.num_image_pad_tokens = 2;
    oversized_frame.image_token_str.assign(128 * 1024, 'x');
    try {
        (void)locateanything_format_prompt("", oversized_frame);
        throw std::runtime_error("oversized image template expansion was accepted");
    } catch (const std::invalid_argument&) {
    }
    auto tokenizer = std::make_shared<Tokenizer>();
    LocateAnythingPipeline model(std::move(decoder), std::move(vision), std::move(state), config,
                                 prep, nullptr, tokenizer);
    auto bindings = model.task_bindings();
    using Visual = internal::IImagesTextToText;
    using Text = internal::ITextContinuation;
    check(bindings.size() == 2 && model.task() == Visual::kTask &&
              bindings[0].key.id == Visual::kTask && bindings[1].key.id == Text::kTask &&
              bindings[0].key.major == 1 && bindings[1].key.major == 1,
          "task inventory");
    for (const auto& task : bindings)
        check(internal::config_get<std::int64_t>({}, task.fields, "max_new_tokens") ==
                  config.prefill_max_length,
              "the worker must discover the loaded bundle's token budget");
    for (const auto* primary : {"text_continuation", "vision_language_generation"}) {
        for (const auto length : {1, 2, 4}) {
            auto small = config;
            small.prefill_max_length = length;
            LocateAnythingPipeline short_model(std::make_unique<Engine>(false),
                                               std::make_unique<Engine>(true),
                                               std::make_unique<State>(), small, prep, nullptr,
                                               std::make_shared<Tokenizer>(), "", nullptr, primary);
            const auto available = short_model.task_bindings();
            check(available.size() == 1 && available.front().key.id == Text::kTask,
                  "short profiles expose only the usable continuation binding");
        }
    }
    auto short_config = config;
    short_config.prefill_max_length = 4;
    LocateAnythingPipeline inconsistent(std::make_unique<Engine>(false),
                                        std::make_unique<Engine>(true), std::make_unique<State>(),
                                        short_config, prep, nullptr, tokenizer);
    try {
        (void)inconsistent.task_bindings();
        throw std::runtime_error("accepted an unusable primary image Task");
    } catch (const std::invalid_argument&) {
    }
    auto& visual = *static_cast<Visual*>(bindings[0].implementation);
    auto& text = *static_cast<Text*>(bindings[1].implementation);
    const auto simple = text.run({std::string_view{"prefix"}}, {});
    check(simple.token_ids == std::vector<std::int32_t>{4} && simple.text == "<box>" &&
              !encoder->calls,
          "text-only path or bundled EOS");
    const int32_t raw[] = {1, 2};
    const internal::ConfigEntry override_eos[] = {{"eos_token_id", std::int64_t{3}},
                                                  {"max_new_tokens", std::int64_t{2}}};
    auto from_ids = text.run({Span<const int32_t>{raw}}, override_eos);
    check(from_ids.token_ids == std::vector<int32_t>({4, 7}) && from_ids.text == "<box></box>" &&
              cache->resets == 2,
          "raw ids or stop list replacement");
    const std::uint8_t pixels[12] = {};
    const internal::ImageView image{pixels, sizeof(pixels), 2, 2, 3, internal::ImageFormat::UInt8};
    std::array<internal::ImagesTextPart, 2> parts{image, internal::TextPartView{"color?"}};
    internal::ImagesTextMessage message{internal::MessageRole::User, {parts.data(), parts.size()}};
    const internal::ImagesTextToTextRequest req{{&message, 1}, {}};
    const auto before = dec->calls;
    auto reject = [&](internal::ConfigView opts = {}) {
        bool bad = false;
        try {
            (void)visual.run(req, opts);
        } catch (const std::invalid_argument&) {
            bad = true;
        }
        check(bad && !encoder->calls && before == dec->calls, "bad request reached engine");
    };
    std::swap(parts[0], parts[1]);
    reject();
    std::swap(parts[0], parts[1]);
    auto bad = image;
    bad.byte_size--;
    parts[0] = bad;
    reject();
    std::array<float, 12> vals{};
    vals[0] = std::numeric_limits<float>::quiet_NaN();
    parts[0] =
        internal::ImageView{vals.data(), sizeof(vals), 2, 2, 3, internal::ImageFormat::Float32};
    reject();
    parts[0] = image;
    const std::vector<uint8_t> wide(8193 * 3);
    parts[0] =
        internal::ImageView{wide.data(), wide.size(), 1, 8193, 3, internal::ImageFormat::UInt8};
    reject();
    parts[0] = image;
    const std::string oversized(256 * 1024 + 1, 'x');
    tokenizer->width = 0;
    parts[1] = internal::TextPartView{oversized};
    reject();
    parts[1] = internal::TextPartView{"color?"};
    try {
        (void)text.run({std::string_view{oversized}}, {});
        throw std::runtime_error("oversized input accepted without a tokenizer width bound");
    } catch (const internal::ConfigError&) {
    }
    const internal::ConfigEntry mode{"generation_mode", std::string_view{oversized}};
    reject({&mode, 1});
    const internal::ConfigEntry chat{"use_chat_template", true};
    reject({&chat, 1});
    tokenizer->width = 10;
    const internal::ConfigEntry too_large{"max_new_tokens", std::int64_t{INT64_MAX}};
    reject({&too_large, 1});
    alignas(int32_t) unsigned char storage[sizeof(int32_t) + 1]{};
    const int32_t invalid = 8;
    for (auto ids : {Span<const int32_t>{&invalid, 1},
                     {reinterpret_cast<const int32_t*>(storage + 1), 1},
                     {nullptr, 1}}) {
        bool bad_ids = false;
        try {
            (void)text.run({ids}, {});
        } catch (const std::invalid_argument&) {
            bad_ids = true;
        }
        check(bad_ids && dec->calls == before, "invalid token buffer reached decoder");
    }
    for (internal::ConfigEntry bad_option : {internal::ConfigEntry{"top_p", 1.0000001},
                                             {"temperature", 1e-100},
                                             {"eos_token_id", std::int64_t{8}},
                                             {"repetition_penalty", 0.0},
                                             {"generation_mode", std::string_view{"hybrid"}},
                                             {"seed", std::int64_t{INT64_MAX}}})
        reject({&bad_option, 1});
    const std::string too_long(1321, 'x');
    bool rejected_text = false;
    try {
        (void)text.run({std::string_view{too_long}}, {});
    } catch (const internal::ConfigError&) {
        rejected_text = true;
    }
    check(rejected_text && dec->calls == before,
          "impossible text reached the tokenizer or decoder");
    parts[1] = internal::TextPartView{too_long};
    bool rejected_vision = false;
    try {
        (void)visual.run(req, {});
    } catch (const internal::ConfigError&) {
        rejected_vision = true;
    }
    check(rejected_vision && encoder->calls == 0 && dec->calls == before,
          "overlong image prompt must report capacity before inference");
    parts[1] = internal::TextPartView{"color?"};
    const internal::ConfigEntry server{"use_chat_template", false};
    check(text.run({std::string_view{"prefix"}}, {&server, 1}).token_ids == simple.token_ids,
          "raw text completion server setting changed generation");
    const internal::ConfigEntry one{"max_new_tokens", std::int64_t{1}};
    const auto result = visual.run(req, {&one, 1});
    check(result.token_ids == std::vector<int32_t>{6} && result.text == "<321>" &&
              encoder->calls == 1 && dec->embeddings == std::vector<float>({1, 3}),
          "image patch sequence and model output");
    check(text.run({Span<const int32_t>{raw}}, {}).token_ids == simple.token_ids &&
              encoder->calls == 1,
          "text request after image state");
    const internal::ConfigEntry ar[] = {{"generation_mode", std::string_view{"slow"}},
                                        {"repetition_penalty", 1.2},
                                        {"max_new_tokens", std::int64_t{INT32_MAX}}};
    check(text.run({Span<const int32_t>{raw}}, ar).token_ids == simple.token_ids,
          "native AR alias and EOS clipping");
    internal::ConfigEntry sampling[] = {{"top_k", std::int64_t{0}},
                                        {"top_p", 0.9},
                                        {"temperature", 0.8},
                                        {"seed", std::int64_t{11}},
                                        {"max_new_tokens", std::int64_t{8}}};
    const auto seeded = text.run({Span<const int32_t>{raw}}, sampling);
    sampling[0].value = std::int64_t{-2};
    check(!seeded.token_ids.empty() &&
              text.run({Span<const int32_t>{raw}}, sampling).token_ids == seeded.token_ids,
          "unrestricted signed top-k or seeded reset");
    const internal::ConfigEntry fallback[] = {{"max_new_tokens", std::int64_t{0}},
                                              {"eos_token_id", std::int64_t{-9}}};
    check(text.run({Span<const int32_t>{raw}}, fallback).token_ids == simple.token_ids,
          "legacy nonpositive budget and negative EOS defaults");
    const auto resets = cache->resets;
    const auto empty = text.run({Span<const int32_t>{}}, {});
    check(empty.token_ids.empty() && empty.text.empty() && empty.setup_ms == 0 &&
              cache->resets == resets,
          "an empty pretokenized prefix performed no model setup");
}
} // namespace
int main() {
    try {
        check_sparse_vocabulary();
        check_splitter_bound();
        check_processor_recipe();
        exercise();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
