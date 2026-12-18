/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/internvl/runtime/pipeline.h"
#include "families/internvl/runtime/plugin_helpers.h"

#include <array>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <sys/mman.h>
#include <unistd.h>

namespace {
using namespace trtmc;
class State final : public InternvlInferenceState {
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
    std::size_t max_input_bytes_per_token() const noexcept override { return 10; }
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
    std::string token_for_id(std::int32_t id) const override { return std::to_string(id); }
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
        if (n == "pixel_values")
            return {3, 2, 2};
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

void check_framed_tokenizer(const std::string& tokenizer_json, size_t expected_width) {
    const std::string runtime =
        R"({"tokenizer_add_special_tokens":false,"tokenizer_prefix_ids":[1],"tokenizer_suffix_ids":[2]})";
    const nlohmann::json header{
        {"format", 1},
        {"family", "internvl"},
        {"task", "images_text_to_text"},
        {"backend", "trt"},
        {"sections",
         {{"runtime.json", {{"offset", 0}, {"length", runtime.size()}}},
          {"tokenizer.json", {{"offset", runtime.size()}, {"length", tokenizer_json.size()}}}}}};
    const auto doc = header.dump();
    const auto close = [](FILE* file) { std::fclose(file); };
    std::unique_ptr<FILE, decltype(close)> fixture(std::tmpfile(), close);
    if (!fixture)
        throw std::runtime_error("cannot allocate tokenizer bundle fixture");
    const unsigned char magic[] = {'B', 'U', 'N', 'D', 'L', 'E', 1, 0};
    std::array<unsigned char, 8> size{};
    for (unsigned i = 0; i < size.size(); ++i)
        size[i] = static_cast<unsigned char>(static_cast<uint64_t>(doc.size()) >> (8 * i));
    for (std::string_view chunk :
         {std::string_view(reinterpret_cast<const char*>(magic), sizeof(magic)),
          std::string_view(reinterpret_cast<const char*>(size.data()), size.size()),
          std::string_view(doc), std::string_view(runtime), std::string_view(tokenizer_json)})
        if (std::fwrite(chunk.data(), 1, chunk.size(), fixture.get()) != chunk.size())
            throw std::runtime_error("cannot write tokenizer bundle fixture");
    if (std::fflush(fixture.get()) != 0)
        throw std::runtime_error("cannot finish tokenizer bundle fixture");
    const BundleReader bundle("/proc/self/fd/" + std::to_string(fileno(fixture.get())));
    auto framed = create_tokenizer_from_bundle(bundle);
    auto plain = CreateBpeTokenizer(tokenizer_json.data(), tokenizer_json.size());
    check(plain->max_input_bytes_per_token() == expected_width,
          "underlying fixture tokenizer has the expected source-byte bound");
    check(framed->max_input_bytes_per_token() == plain->max_input_bytes_per_token(),
          "framing preserves the source-byte bound of its tokenizer");
    auto expected = plain->encode("a");
    expected.insert(expected.begin(), 1);
    expected.push_back(2);
    check(framed->encode("a") == expected, "valid text retains its prefix and suffix IDs");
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
    auto fixture = [&](const char* pattern, const char* behavior, bool invert,
                       nlohmann::json added_tokens = nlohmann::json::array()) {
        nlohmann::json split{{"type", "Split"},
                             {"pattern", {{"Regex", pattern}}},
                             {"behavior", behavior},
                             {"invert", invert}};
        nlohmann::json document{
            {"model", {{"type", "BPE"}, {"vocab", vocab}, {"merges", nlohmann::json::array()}}},
            {"pre_tokenizer", {{"type", "Sequence"}, {"pretokenizers", {split}}}}};
        document["added_tokens"] = std::move(added_tokens);
        return document.dump();
    };
    auto make = [&](const char* pattern, const char* behavior, bool invert,
                    nlohmann::json added = nlohmann::json::array()) {
        const auto data = fixture(pattern, behavior, invert, std::move(added));
        return CreateBpeTokenizer(data.data(), data.size());
    };
    check_framed_tokenizer(fixture(R"([^\r\n\p{L}])", "Isolated", false), 2);
    check_framed_tokenizer(fixture(R"(startoftext|\p{L}+|\p{N})", "Removed", true), 0);
    auto qwen = make(R"([^\r\n\p{L}])", "Isolated", false);
    check(qwen->max_input_bytes_per_token() == 2, "complete byte-preserving splitter has a bound");
    const std::string long_alias(400, 'z');
    auto aliases = make(R"([^\r\n\p{L}])", "Isolated", false,
                        nlohmann::json::array({{{"content", long_alias}, {"id", 700}},
                                               {{"content", "tiny"}, {"id", 700}}}));
    check(aliases->token_for_id(700) == "tiny" &&
              aliases->max_input_bytes_per_token() == long_alias.size() &&
              aliases->encode(long_alias + long_alias) == std::vector<int32_t>({700, 700}),
          "a still-matchable long alias must count even when its ID displays a shorter spelling");
    auto clip = make(R"(startoftext|\p{L}+|\p{N})", "Removed", true);
    check(clip->max_input_bytes_per_token() == 0 &&
              clip->encode(std::string(1000, ' ') + "a") == std::vector<int32_t>{'a'},
          "removed whitespace must not impose a token-count bound");
}

void exercise() {
    auto decoder = std::make_unique<Engine>(false), vision = std::make_unique<Engine>(true);
    auto* dec = decoder.get();
    auto* encoder = vision.get();
    auto state = std::make_unique<State>();
    auto* cache = state.get();
    InternVlConfig config;
    config.vocab_size = 8;
    config.id_eos = 4;
    config.image_token_id = 6;
    config.vision_output_dim = 2;
    config.prefill_max_length = 132;
    InternVlPreprocessConfig prep;
    prep.fixed_image_size = 2;
    prep.patch_size = 1;
    prep.preprocessor_type = "dynamic_tiles_chw";
    prep.temporal_patch_size = 1;
    prep.min_image_tiles = 1;
    prep.max_image_tiles = 1;
    prep.image_token_str = "<image>";
    prep.vl_prompt_template = "USER: {image_pads}\n{prompt} ASSISTANT:";
    prep.num_image_pad_tokens = 2;
    prep.image_token_id = 6;
    prep.vision_output_dim = 2;
    InternVlPipeline model(std::move(decoder), std::move(vision), std::move(state), config, prep,
                           nullptr, std::make_shared<Tokenizer>());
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
              "the worker must discover the loaded profile budget");
    auto short_tasks = [&](const char* primary) {
        auto small = config;
        small.primary_task = primary;
        small.prefill_max_length = 4;
        InternVlPipeline profile(std::make_unique<Engine>(false), std::make_unique<Engine>(true),
                                 std::make_unique<State>(), small, prep, nullptr,
                                 std::make_shared<Tokenizer>());
        const auto tasks = profile.task_bindings();
        return tasks.size() == 1 && tasks[0].key.id == Text::kTask;
    };
    check(short_tasks("text_continuation") && short_tasks("vision_language_generation"),
          "short profiles must retain only usable text continuation");
    try {
        (void)short_tasks("images_text_to_text");
        throw std::runtime_error("accepted an unusable primary image Task");
    } catch (const std::invalid_argument&) {
    }
    try {
        (void)internvl_format_prompt("", prep, INT32_MAX);
        throw std::runtime_error("unbounded image expansion");
    } catch (const std::invalid_argument&) {
    }
    auto& visual = *static_cast<Visual*>(bindings[0].implementation);
    auto& text = *static_cast<Text*>(bindings[1].implementation);
    const auto simple = text.run({std::string_view{"prefix"}}, {});
    check(simple.token_ids == std::vector<std::int32_t>{4} && simple.text == "4" && !encoder->calls,
          "text-only path or bundled EOS");
    const int32_t raw[] = {1, 2};
    const internal::ConfigEntry override_eos[] = {{"eos_token_id", std::int64_t{3}},
                                                  {"max_new_tokens", std::int64_t{2}}};
    auto from_ids = text.run({Span<const int32_t>{raw}}, override_eos);
    check(from_ids.token_ids == std::vector<int32_t>({4, 7}) && from_ids.text == "47" &&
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
    const internal::ConfigEntry system{"system_prompt", std::string_view{"unexpected"}};
    reject({&system, 1});
    const internal::ConfigEntry unsupported{"generation_mode", std::string_view{"unknown"}};
    reject({&unsupported, 1});
    try {
        (void)text.run({Span<const int32_t>{raw}}, {&unsupported, 1});
        throw std::runtime_error("unknown generation mode was accepted");
    } catch (const internal::ConfigError&) {
    }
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
                                             {"seed", std::int64_t{INT64_MAX}}})
        reject({&bad_option, 1});
    const auto blocked_size = static_cast<size_t>(cache->max_length()) * 10 + 1;
    void* const guard = mmap(nullptr, blocked_size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    check(guard != MAP_FAILED, "could not map guarded text storage");
    const std::string_view oversized(static_cast<const char*>(guard), blocked_size);
    bool raw_rejected = false, visual_rejected = false;
    try {
        (void)text.run({oversized}, {});
    } catch (const internal::ConfigError&) {
        raw_rejected = true;
    }
    parts[1] = internal::TextPartView{oversized};
    try {
        (void)visual.run(req, {});
    } catch (const internal::ConfigError&) {
        visual_rejected = true;
    }
    munmap(guard, blocked_size);
    check(raw_rejected && visual_rejected && dec->calls == before && !encoder->calls,
          "oversized text must be rejected before reading borrowed storage");
    parts[1] = internal::TextPartView{"color?"};
    const internal::ConfigEntry one{"max_new_tokens", std::int64_t{1}};
    const auto result = visual.run(req, {&one, 1});
    check(result.token_ids == std::vector<int32_t>{6} && result.text == "6" &&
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
        exercise();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
