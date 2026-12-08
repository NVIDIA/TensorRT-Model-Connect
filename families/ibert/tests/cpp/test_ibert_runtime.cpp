/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/ibert/runtime/config.h"
#include "families/ibert/runtime/pipeline.h"
#include "families/ibert/runtime/tokenizer.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(std::string("test_ibert_runtime failed: ") + message);
    }
}

template <typename Fn>
void require_throws(Fn&& fn, const char* message) {
    bool threw = false;
    try {
        fn();
    } catch (const std::exception&) {
        threw = true;
    }
    require(threw, message);
}

std::string build_minimal_tokenizer_json(bool add_prefix_space = false, bool use_regex = true,
                                         bool extra_merges = true) {
    nlohmann::json vocab = nlohmann::json::object();
    vocab["<s>"] = 0;
    vocab["<pad>"] = 1;
    vocab["</s>"] = 2;
    vocab["<unk>"] = 3;
    int next_id = 4;
    int next_cp = 256;
    auto utf8_cp = [](int cp) {
        std::string s;
        if (cp < 0x80) {
            s.push_back(static_cast<char>(cp));
        } else {
            s.push_back(static_cast<char>(0xC0 | ((cp >> 6) & 0x1F)));
            s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
        return s;
    };
    for (int b = 0; b < 256; ++b) {
        const bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174);
        const std::string sym = utf8_cp(direct ? b : next_cp++);
        if (!vocab.contains(sym)) {
            vocab[sym] = next_id++;
        }
    }
    vocab["<mask>"] = next_id++;
    nlohmann::json merges = nlohmann::json::array();
    if (extra_merges) {
        // Ġ is U+0120 (UTF-8: 0xC4 0xA0), representing space (byte 32).
        const std::string g_space = utf8_cp(288);
        vocab["he"] = next_id++;
        vocab["ll"] = next_id++;
        vocab["llo"] = next_id++;
        vocab["hello"] = next_id++;
        vocab[g_space + "w"] = next_id++;
        vocab[g_space + "wo"] = next_id++;
        merges = nlohmann::json::array(
            {"h e", "l l", "ll o", "he llo", g_space + " w", g_space + "w o"});
    }
    const int mask_id = vocab["<mask>"].get<int>();
    nlohmann::json doc = {
        {"version", "1.0"},
        {"truncation", nullptr},
        {"padding", nullptr},
        {"normalizer", nullptr},
        {"added_tokens", nlohmann::json::array({{{"id", 0},
                                                 {"special", true},
                                                 {"content", "<s>"},
                                                 {"single_word", false},
                                                 {"lstrip", false},
                                                 {"rstrip", false},
                                                 {"normalized", true}},
                                                {{"id", 1},
                                                 {"special", true},
                                                 {"content", "<pad>"},
                                                 {"single_word", false},
                                                 {"lstrip", false},
                                                 {"rstrip", false},
                                                 {"normalized", true}},
                                                {{"id", 2},
                                                 {"special", true},
                                                 {"content", "</s>"},
                                                 {"single_word", false},
                                                 {"lstrip", false},
                                                 {"rstrip", false},
                                                 {"normalized", true}},
                                                {{"id", 3},
                                                 {"special", true},
                                                 {"content", "<unk>"},
                                                 {"single_word", false},
                                                 {"lstrip", false},
                                                 {"rstrip", false},
                                                 {"normalized", true}},
                                                {{"id", mask_id},
                                                 {"special", true},
                                                 {"content", "<mask>"},
                                                 {"single_word", false},
                                                 {"lstrip", true},
                                                 {"rstrip", false},
                                                 {"normalized", true}}})},
        {"pre_tokenizer",
         {{"type", "ByteLevel"},
          {"add_prefix_space", add_prefix_space},
          {"trim_offsets", true},
          {"use_regex", use_regex}}},
        {"post_processor",
         {{"type", "RobertaProcessing"},
          {"sep", nlohmann::json::array({"</s>", 2})},
          {"cls", nlohmann::json::array({"<s>", 0})},
          {"trim_offsets", true},
          {"add_prefix_space", add_prefix_space}}},
        {"decoder", {{"type", "ByteLevel"}, {"add_prefix_space", true}, {"trim_offsets", true}}},
        {"model",
         {{"dropout", nullptr},
          {"unk_token", nullptr},
          {"continuing_subword_prefix", ""},
          {"end_of_word_suffix", ""},
          {"fuse_unk", false},
          {"vocab", vocab},
          {"merges", merges}}},
    };
    return doc.dump();
}

class MockEngine final : public trtmc::ITrtModule {
  public:
    MockEngine(std::int32_t seq_len, std::int32_t vocab_size)
        : seq_len_(seq_len), vocab_size_(vocab_size),
          output_buffer_(static_cast<std::size_t>(seq_len) * static_cast<std::size_t>(vocab_size),
                         0.0f) {}

    bool ok() const override { return true; }

    std::vector<trtmc::TensorInfo> input_info() const override {
        return {
            {"input_ids", {seq_len_}, trtmc::DType::kInt32},
            {"position_ids", {seq_len_}, trtmc::DType::kInt32},
            {"attention_mask", {seq_len_}, trtmc::DType::kInt32},
        };
    }

    std::vector<trtmc::TensorInfo> output_info() const override {
        return {{"logits", {seq_len_, vocab_size_}, trtmc::DType::kFloat32}};
    }

    bool has_input(const std::string& name) const override {
        return name == "input_ids" || name == "position_ids" || name == "attention_mask";
    }

    bool has_output(const std::string& name) const override { return name == "logits"; }

    trtmc::DType tensor_dtype(const std::string& name) const override {
        return name == "logits" ? trtmc::DType::kFloat32 : trtmc::DType::kInt32;
    }

    std::vector<std::int64_t> tensor_shape(const std::string& name) const override {
        if (name == "logits") {
            return {seq_len_, vocab_size_};
        }
        return {seq_len_};
    }

    trtmc::TensorMap forward(const trtmc::TensorMap& inputs) override {
        const auto copy_int = [&](const char* name) {
            const auto& t = inputs.at(name);
            const auto* p = static_cast<const std::int32_t*>(t.data);
            return std::vector<std::int32_t>(p, p + seq_len_);
        };
        last_input_ids = copy_int("input_ids");
        last_position_ids = copy_int("position_ids");
        last_attention_mask = copy_int("attention_mask");

        if (throw_on_forward) {
            throw std::runtime_error("simulated forward failure");
        }
        for (std::int32_t row = 0; row < seq_len_; ++row) {
            for (std::int32_t col = 0; col < vocab_size_; ++col) {
                const auto idx =
                    static_cast<std::size_t>(row) * static_cast<std::size_t>(vocab_size_) +
                    static_cast<std::size_t>(col);
                output_buffer_[idx] = static_cast<float>(row * 1000 + col) +
                                      0.01f * static_cast<float>(last_position_ids[row]);
            }
        }
        if (emit_nan) {
            output_buffer_[0] = std::numeric_limits<float>::quiet_NaN();
        }
        trtmc::TensorMap out;
        out["logits"] = {output_buffer_.data(), {seq_len_, vocab_size_}, trtmc::DType::kFloat32};
        return out;
    }

    void sync() override {
        sync_called = true;
        if (throw_on_sync) {
            throw std::runtime_error("simulated sync failure");
        }
    }

    trtmc::DeviceTensorMap forward_device(const trtmc::DeviceTensorMap&) override { return {}; }
    void forward_device_async(const trtmc::DeviceTensorMap&) override {}
    void forward_async(const trtmc::TensorMap&) override {}
    cudaStream_t stream() const override { return nullptr; }
    void enable_cuda_graph() override {}
    bool cuda_graph_active() const override { return false; }
    bool cuda_graph_captured() const override { return false; }
    std::int32_t profile_idx() const override { return 0; }
    std::vector<std::int64_t> input_profile_shape(const std::string&, std::int32_t,
                                                  trtmc::ProfileShapeSelector) const override {
        return {};
    }
    std::int32_t optimization_profile_count() const override { return 1; }
    void* device_ptr(const std::string&) const override { return nullptr; }
    void bind_external(const std::string&, void*) override {}
    void bind_external(const std::string&, void*, const std::vector<std::int64_t>&) override {}
    std::int32_t input_rank(const std::string&) const override { return 1; }
    bool input_is_dynamic(const std::string&) const override { return false; }
    void reset_execution_context() override {}
    void set_timing_label(std::string) override {}
    void keep_alive(std::shared_ptr<void>) override {}

    bool throw_on_forward = false;
    bool throw_on_sync = false;
    bool emit_nan = false;
    bool sync_called = false;
    std::vector<std::int32_t> last_input_ids;
    std::vector<std::int32_t> last_position_ids;
    std::vector<std::int32_t> last_attention_mask;

  private:
    std::int32_t seq_len_;
    std::int32_t vocab_size_;
    std::vector<float> output_buffer_;
};

void test_config_parsing() {
    using trtmc::ibert::parse_runtime_config;
    const std::string valid = R"({
      "sequence_length": 16,
      "vocab_size": 267,
      "max_position_embeddings": 20,
      "pad_token_id": 1,
      "bos_token_id": 0,
      "eos_token_id": 2,
      "mask_token_id": 260,
      "vocabulary_id": "ibert"
    })";
    const auto cfg = parse_runtime_config(valid);
    require(cfg.sequence_length == 16 && cfg.vocab_size == 267 && cfg.mask_token_id == 260,
            "valid config parsed");

    // Float truncation rejected.
    require_throws(
        [] {
            parse_runtime_config(R"({
              "sequence_length": 16.5,
              "vocab_size": 267,
              "max_position_embeddings": 20,
              "pad_token_id": 1,
              "bos_token_id": 0,
              "eos_token_id": 2,
              "mask_token_id": 260,
              "vocabulary_id": "ibert"
            })");
        },
        "float sequence_length rejected");

    // Duplicate key rejected.
    require_throws(
        [] {
            parse_runtime_config(R"({
              "sequence_length": 16,
              "sequence_length": 16,
              "vocab_size": 267,
              "max_position_embeddings": 20,
              "pad_token_id": 1,
              "bos_token_id": 0,
              "eos_token_id": 2,
              "mask_token_id": 260,
              "vocabulary_id": "ibert"
            })");
        },
        "duplicate key rejected");

    // Usable position capacity exceeded (pad_id=1, max_pos=17 => max usable is 15 < 16).
    require_throws(
        [] {
            parse_runtime_config(R"({
              "sequence_length": 16,
              "vocab_size": 267,
              "max_position_embeddings": 17,
              "pad_token_id": 1,
              "bos_token_id": 0,
              "eos_token_id": 2,
              "mask_token_id": 260,
              "vocabulary_id": "ibert"
            })");
        },
        "sequence_length exceeding max_position_embeddings - pad_id - 1 rejected");
}

void test_tokenizer() {
    using trtmc::ibert::ByteLevelBpeTokenizer;
    const std::string tok_json = build_minimal_tokenizer_json(false, true, true);
    const auto parsed = nlohmann::json::parse(tok_json);
    const auto vocab_size = static_cast<std::int32_t>(parsed["model"]["vocab"].size());
    const auto mask_id = parsed["model"]["vocab"]["<mask>"].get<std::int32_t>();
    const auto hello_id = parsed["model"]["vocab"]["hello"].get<std::int32_t>();

    ByteLevelBpeTokenizer tok(tok_json, vocab_size, 0, 2, mask_id);

    // Mismatched mask_token_id or missing <mask> or duplicate added_tokens IDs rejected.
    require_throws([&] { ByteLevelBpeTokenizer bad(tok_json, vocab_size, 0, 2, mask_id - 1); },
                   "mismatched mask_token_id rejected");
    {
        auto no_mask = parsed;
        no_mask["added_tokens"].erase(no_mask["added_tokens"].end() - 1);
        require_throws(
            [&] { ByteLevelBpeTokenizer bad(no_mask.dump(), vocab_size, 0, 2, mask_id); },
            "missing <mask> added token rejected");
    }
    {
        auto dup_added_id = parsed;
        dup_added_id["added_tokens"].push_back(
            {{"id", 0}, {"special", true}, {"content", "<dup>"}, {"lstrip", false}});
        require_throws(
            [&] { ByteLevelBpeTokenizer bad(dup_added_id.dump(), vocab_size, 0, 2, mask_id); },
            "duplicate added token ID rejected");
    }

    {
        auto null_type = parsed;
        null_type["model"]["type"] = nullptr;
        require_throws(
            [&] { ByteLevelBpeTokenizer bad(null_type.dump(), vocab_size, 0, 2, mask_id); },
            "explicit null model.type rejected");
    }

    {
        // Reject gapped ID space (vocab_size + 1 leaves one ID unassigned).
        require_throws([&] { ByteLevelBpeTokenizer bad(tok_json, vocab_size + 1, 0, 2, mask_id); },
                       "gapped tokenizer ID space rejected");
    }

    // Basic merge + lstrip on <mask>: "hello <mask>" consumes the space before <mask>.
    const auto ids = tok.encode_body("hello <mask>", 32);
    require(ids.size() == 2 && ids[0] == hello_id && ids[1] == mask_id,
            "hello <mask> merges hello and lstrips space before <mask>");

    // Multiple spaces before <mask> are all consumed by lstrip.
    const auto ids_spaces = tok.encode_body("hello   <mask>", 32);
    require(ids_spaces == ids, "lstrip consumes multiple spaces before <mask>");

    // Added token is kept out of base BPE even next to ASCII letters.
    const auto ids_tight = tok.encode_body("hello<mask>hello", 32);
    require(ids_tight.size() == 3 && ids_tight[0] == hello_id && ids_tight[1] == mask_id &&
                ids_tight[2] == hello_id,
            "added token split out of base BPE");

    // Exact-budget fit preserves exact merged token IDs (regression for pigeonhole boundary).
    const auto exact_one = tok.encode_body("hello", 1);
    require(exact_one.size() == 1 && exact_one[0] == hello_id,
            "exact 1-token budget returns merged hello ID");
    const auto exact_two = tok.encode_body("hello <mask>", 2);
    require(exact_two == ids, "exact 2-token budget returns exact merged + added IDs");

    // Token budget cap stops early, including on a single very long piece.
    const auto capped = tok.encode_body("hello hello hello hello", 2);
    require(capped.size() == 3, "encode_body stops at max_body_tokens + 1");
    const std::string huge_word(100000, 'a');
    const auto capped_word = tok.encode_body(huge_word, 4);
    require(capped_word.size() == 5, "oversized single piece trips budget cap without full BPE");

    {
        auto ignore_merges = parsed;
        ignore_merges["model"]["ignore_merges"] = true;
        require_throws(
            [&] { ByteLevelBpeTokenizer bad(ignore_merges.dump(), vocab_size, 0, 2, mask_id); },
            "ignore_merges=true rejected");
    }

    // add_prefix_space=true applies to every plain segment after added-token extraction.
    {
        const std::string pfx_json = build_minimal_tokenizer_json(true, true, true);
        const auto pfx_parsed = nlohmann::json::parse(pfx_json);
        const auto pfx_vocab = static_cast<std::int32_t>(pfx_parsed["model"]["vocab"].size());
        const auto pfx_mask = pfx_parsed["model"]["vocab"]["<mask>"].get<std::int32_t>();
        const auto gw_id = pfx_parsed["model"]["vocab"]["\xC4\xA0w"].get<std::int32_t>();
        ByteLevelBpeTokenizer pfx_tok(pfx_json, pfx_vocab, 0, 2, pfx_mask);
        const auto after_mask = pfx_tok.encode_body("<mask>w", 16);
        require(after_mask.size() == 2 && after_mask[0] == pfx_mask && after_mask[1] == gw_id,
                "add_prefix_space prefixes each plain segment after an added token");
    }

    // single_word honors Unicode combining marks and connector punctuation as word characters.
    {
        auto sw_parsed = parsed;
        sw_parsed["added_tokens"].push_back({{"id", vocab_size},
                                             {"special", false},
                                             {"content", "tag"},
                                             {"single_word", true},
                                             {"lstrip", false},
                                             {"rstrip", false},
                                             {"normalized", true}});
        ByteLevelBpeTokenizer sw_tok(sw_parsed.dump(), vocab_size + 1, 0, 2, mask_id);
        const auto standalone = sw_tok.encode_body("tag", 16);
        require(standalone.size() == 1 && standalone[0] == vocab_size,
                "single_word matches standalone added token");
        // Combining acute accent (U+0301: 0xCC 0x81) is a word character, blocking match.
        const auto with_mark = sw_tok.encode_body("tag\xCC\x81", 16);
        require(with_mark.empty() || with_mark[0] != vocab_size,
                "single_word does not match before combining mark");
        // Connector punctuation (U+203F undertie: 0xE2 0x80 0xBF) also blocks match.
        const auto with_pc = sw_tok.encode_body("tag\xE2\x80\xBF", 16);
        require(with_pc.empty() || with_pc[0] != vocab_size,
                "single_word does not match before connector punctuation");
    }

    // Malformed UTF-8 rejected.
    const std::string bad_utf8("\xC3\x28", 2);
    require_throws([&] { (void)tok.encode_body(bad_utf8, 16); }, "malformed UTF-8 rejected");

    // Duplicate key in an otherwise valid tokenizer.json rejected.
    {
        const std::string dup_tok_json = "{\"version\":\"1.0\"," + tok_json.substr(1);
        require_throws([&] { ByteLevelBpeTokenizer bad(dup_tok_json, vocab_size, 0, 2, mask_id); },
                       "duplicate key in otherwise valid tokenizer.json rejected");
    }
}

void test_pipeline_contract() {
    using namespace trtmc::ibert;
    const std::string tok_json = build_minimal_tokenizer_json(false, true, true);
    const auto parsed = nlohmann::json::parse(tok_json);
    const auto vocab_size = static_cast<std::int32_t>(parsed["model"]["vocab"].size());
    const auto mask_id = parsed["model"]["vocab"]["<mask>"].get<std::int32_t>();
    const auto hello_id = parsed["model"]["vocab"]["hello"].get<std::int32_t>();

    auto tokenizer = std::make_shared<ByteLevelBpeTokenizer>(tok_json, vocab_size, 0, 2, mask_id);
    RuntimeConfig cfg{8, vocab_size, 16, 1, 0, 2, mask_id, "ibert"};

    auto engine_owner = std::make_unique<MockEngine>(8, vocab_size);
    auto* mock = engine_owner.get();
    IBertPipeline pipeline(std::move(engine_owner), tokenizer, cfg);

    // 1. UTF-8 text with <mask>: framed [0, hello_id, mask_id, 2], returns only mask row (index 2).
    const auto res_mask = pipeline.run({std::string_view("hello <mask>")}, {});
    require(res_mask.vocabulary_id == "ibert", "vocabulary_id matches");
    require(res_mask.logits.rows == 1 &&
                res_mask.logits.columns == static_cast<std::uint64_t>(vocab_size),
            "single mask row shape");
    require(res_mask.positions.size() == 1 && res_mask.positions[0].token_id == mask_id &&
                res_mask.positions[0].token_index == 2 && res_mask.positions[0].input_index == 0,
            "mask position metadata");
    // Position IDs: [2, 3, 4, 5, 1, 1, 1, 1] (pad=1 -> non-pad starts at 2).
    const std::vector<std::int32_t> expected_pos{2, 3, 4, 5, 1, 1, 1, 1};
    const std::vector<std::int32_t> expected_att{1, 1, 1, 1, 0, 0, 0, 0};
    require(mock->last_position_ids == expected_pos, "RoBERTa position_ids match");
    require(mock->last_attention_mask == expected_att, "attention_mask matches");

    // 2. UTF-8 text without <mask>: returns every framed token, marking <s>/</s> input_index=-1.
    const auto res_all = pipeline.run({std::string_view("hello")}, {});
    require(res_all.positions.size() == 3, "no-mask returns all 3 framed rows");
    require(res_all.positions[0].token_id == 0 && res_all.positions[0].input_index == -1,
            "BOS marked inserted");
    require(res_all.positions[1].token_id == hello_id && res_all.positions[1].input_index == 0,
            "body token marked input");
    require(res_all.positions[2].token_id == 2 && res_all.positions[2].input_index == -1,
            "EOS marked inserted");

    // 3. Caller token IDs containing an internal pad token: position_ids skips pad cleanly.
    const std::vector<std::int32_t> caller_ids{0, 1, mask_id, 2};
    const auto res_ids =
        pipeline.run({trtmc::Span<const std::int32_t>{caller_ids.data(), caller_ids.size()}}, {});
    require(res_ids.positions.size() == 1 && res_ids.positions[0].token_index == 2,
            "caller IDs mask selected");
    const std::vector<std::int32_t> expected_pad_pos{2, 1, 3, 4, 1, 1, 1, 1};
    require(mock->last_position_ids == expected_pad_pos,
            "internal pad keeps pad position and increments non-pad sequentially");

    // 4. Reject out-of-range token ID and empty IDs.
    const std::vector<std::int32_t> bad_ids{0, vocab_size};
    require_throws(
        [&] {
            (void)pipeline.run({trtmc::Span<const std::int32_t>{bad_ids.data(), bad_ids.size()}},
                               {});
        },
        "out-of-range caller token ID rejected");
    require_throws([&] { (void)pipeline.run({trtmc::Span<const std::int32_t>{nullptr, 0}}, {}); },
                   "empty caller token IDs rejected");

    // 5. Reject non-finite engine output.
    mock->emit_nan = true;
    require_throws([&] { (void)pipeline.run({std::string_view("hello")}, {}); },
                   "NaN engine output rejected");
    mock->emit_nan = false;

    // 6. Forward failure on a fresh pipeline enters forward(), attempts sync(), and locks out
    // subsequent calls.
    {
        auto fail_engine_owner = std::make_unique<MockEngine>(8, vocab_size);
        auto* fail_mock = fail_engine_owner.get();
        IBertPipeline fail_pipeline(std::move(fail_engine_owner), tokenizer, cfg);
        fail_mock->throw_on_forward = true;
        fail_mock->throw_on_sync = true;
        require(fail_mock->last_input_ids.empty() && !fail_mock->sync_called,
                "fresh mock starts clean before forward failure");
        require_throws([&] { (void)fail_pipeline.run({std::string_view("hello")}, {}); },
                       "forward failure propagates");
        require(!fail_mock->last_input_ids.empty(), "failing call entered MockEngine::forward()");
        require(fail_mock->sync_called, "sync attempted after forward failure");
        fail_mock->throw_on_forward = false;
        fail_mock->throw_on_sync = false;
        require_throws([&] { (void)fail_pipeline.run({std::string_view("hello")}, {}); },
                       "subsequent calls rejected after failed execution");
    }
}

} // namespace

int main() {
    try {
        test_config_parsing();
        test_tokenizer();
        test_pipeline_contract();
        std::cout << "test_ibert_runtime: all tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
