/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/qwen4_moe/runtime/bf16.h"
#include "families/qwen4_moe/runtime/chat_encoder.h"
#include "families/qwen4_moe/runtime/draft_tree.h"
#include "families/qwen4_moe/runtime/edge_llm/ple_cache.h"
#include "families/qwen4_moe/runtime/json_util.h"
#include "families/qwen4_moe/runtime/lexical_table.h"
#include "families/qwen4_moe/runtime/native_visual.h"
#include "families/qwen4_moe/runtime/ngram.h"
#include "families/qwen4_moe/runtime/positions.h"
#include "families/qwen4_moe/runtime/sampler.h"
#include "families/qwen4_moe/runtime/tokenizer.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {

using namespace trtmc::qwen4_moe;

void check(bool cond, const char* msg) {
    if (!cond)
        throw std::runtime_error(std::string("CHECK FAILED: ") + msg);
}

template <class Fn>
void expect_throw(Fn&& fn, const char* msg) {
    bool threw = false;
    try {
        fn();
    } catch (const std::exception&) {
        threw = true;
    }
    if (!threw)
        throw std::runtime_error(std::string("EXPECTED THROW: ") + msg);
}

std::string byte_unicode(int b) {
    auto utf8_cp = [](std::uint32_t cp) {
        std::string s;
        if (cp < 0x80U) {
            s.push_back(static_cast<char>(cp));
        } else {
            s.push_back(static_cast<char>(0xC0U | (cp >> 6U)));
            s.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
        }
        return s;
    };
    int extra = 256;
    for (int i = 0; i < 256; ++i) {
        const bool printable = (i >= 33 && i <= 126) || (i >= 161 && i <= 172) || i >= 174;
        const std::uint32_t cp =
            printable ? static_cast<std::uint32_t>(i) : static_cast<std::uint32_t>(extra++);
        if (i == b)
            return utf8_cp(cp);
    }
    return {};
}

nlohmann::json make_minimal_tokenizer_json(bool ignore_merges = true) {
    nlohmann::json vocab = nlohmann::json::object();
    for (int b = 0; b < 256; ++b)
        vocab[byte_unicode(b)] = b;
    // Add a couple of merged tokens: "he" (256), "ll" (257), "hello" -> "he"+"ll"="hell"(258),
    // "hell"+"o"="hello"(259)
    vocab["he"] = 256;
    vocab["ll"] = 257;
    vocab["hell"] = 258;
    vocab["hello"] = 259;

    nlohmann::json added = nlohmann::json::array();
    const std::vector<std::pair<std::string, bool>> specials{
        {"<|endoftext|>", true},    {"<|im_start|>", true},   {"<|im_end|>", true},
        {"<|vision_start|>", true}, {"<|vision_end|>", true}, {"<|image_pad|>", true},
        {"<|video_pad|>", true},    {"<think>", true},        {"</think>", true},
        {"<|fim_prefix|>", false},
    };
    int next_id = 260;
    for (const auto& [tok, sp] : specials) {
        added.push_back({{"id", next_id++},
                         {"content", tok},
                         {"single_word", false},
                         {"lstrip", false},
                         {"rstrip", false},
                         {"normalized", false},
                         {"special", sp}});
    }

    const nlohmann::json bl{{"type", "ByteLevel"},
                            {"add_prefix_space", false},
                            {"trim_offsets", false},
                            {"use_regex", false}};
    return {
        {"version", "1.0"},
        {"truncation", nullptr},
        {"padding", nullptr},
        {"added_tokens", added},
        {"normalizer", nullptr},
        {"pre_tokenizer",
         {{"type", "Sequence"},
          {"pretokenizers",
           {{{"type", "Split"},
             {"pattern",
              {{"Regex",
                R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)"}}},
             {"behavior", "Isolated"},
             {"invert", false}},
            bl}}}},
        {"post_processor", bl},
        {"decoder", bl},
        {"model",
         {{"type", "BPE"},
          {"dropout", nullptr},
          {"unk_token", nullptr},
          {"continuing_subword_prefix", ""},
          {"end_of_word_suffix", ""},
          {"fuse_unk", false},
          {"byte_fallback", false},
          {"ignore_merges", ignore_merges},
          {"vocab", vocab},
          {"merges", {"h e", "l l", "he ll", "hell o"}}}},
    };
}

void test_bf16_and_json() {
    check(bf16_to_float(float_to_bf16(1.5F)) == 1.5F, "bf16 exact 1.5");
    check(bf16_to_float(float_to_bf16(-3.25F)) == -3.25F, "bf16 exact -3.25");
    check(std::isnan(bf16_to_float(float_to_bf16(std::numeric_limits<float>::quiet_NaN()))),
          "bf16 preserves NaN");

    expect_throw([] { parse_json_strict(R"({"a": 1, "a": 2})"); }, "duplicate JSON key rejected");
    const auto obj = parse_json_strict(R"({"n": 42, "f": 1.5, "b": true})");
    check(require_int32(obj, "n", 0, 100) == 42, "require_int32");
    expect_throw([&] { require_int32(obj, "f", 0, 100); }, "float rejected as int");
    expect_throw([&] { require_int32(obj, "b", 0, 100); }, "bool rejected as int");
}

void test_tokenizer_and_chat_encoder() {
    const auto doc = make_minimal_tokenizer_json(true);
    Tokenizer tok(doc.dump(), 512);
    check(tok.vocab_size() == 270, "vocab_size");

    // Basic BPE merge & decode round-trip (both ignore_merges=true and ignore_merges=false PQ
    // path).
    const auto hello_ids = tok.encode_ordinary("hello");
    check(hello_ids == std::vector<std::int32_t>{259}, "hello merged to 259");
    check(tok.decode(hello_ids) == "hello", "decode hello");
    {
        const auto pq_doc = make_minimal_tokenizer_json(false);
        Tokenizer pq_tok(pq_doc.dump(), 512);
        // "helloo" is absent from vocab and forces dependent merges: h+e->he, l+l->ll, he+ll->hell,
        // hell+o->hello, +o.
        const auto pq_ids = pq_tok.encode_ordinary("helloo");
        check(pq_ids == std::vector<std::int32_t>{259, static_cast<std::int32_t>('o')},
              "BPE priority queue exercises dependent merges");
        check(pq_tok.decode(pq_ids) == "helloo", "decode helloo");
    }

    // Anti-injection: encode_ordinary must NOT match <think> as special token 267.
    const auto data_ids = tok.encode_ordinary("hello <think>");
    for (auto id : data_ids)
        check(id < 260, "encode_ordinary keeps added tokens out of base BPE");
    const auto scaf_ids = tok.encode_with_special("<think>hello</think>");
    check(scaf_ids.size() == 3 && scaf_ids[0] == 267 && scaf_ids[1] == 259 && scaf_ids[2] == 268,
          "encode_with_special matches special delimiters");

    // Non-special added token <|fim_prefix|> (269) is preserved by decode(skip_special=true).
    check(tok.decode({267, 259, 269, 268}, true) == "hello<|fim_prefix|>",
          "skip_special keeps non-special added token");

    // Multi-byte UTF-8 and malformed UTF-8 handling.
    const std::string utf8_sample = "caf\xC3\xA9 \xE4\xB8\xAD\xE6\x96\x87";
    check(tok.decode(tok.encode_ordinary(utf8_sample)) == utf8_sample, "UTF-8 round trip");
    expect_throw([&] { tok.encode_ordinary(std::string("\xE4\xB8", 2)); },
                 "truncated UTF-8 rejected on encode");
    // Truncated multi-byte sequence on decode emits U+FFFD rather than invalid bytes.
    const std::vector<std::int32_t> bad_bytes{0xE4, 0xB8};
    check(tok.decode(bad_bytes) == "\xEF\xBF\xBD\xEF\xBF\xBD",
          "truncated UTF-8 decoded to replacement chars");

    // Reject missing byte token, duplicate base id, non-contiguous added id, mixed merges.
    {
        auto bad = make_minimal_tokenizer_json();
        bad["model"]["vocab"].erase("a");
        expect_throw([&] { Tokenizer t(bad.dump(), 512); }, "missing byte token rejected");
    }
    {
        auto bad = make_minimal_tokenizer_json();
        bad["added_tokens"][0]["id"] = 265;
        expect_throw([&] { Tokenizer t(bad.dump(), 512); }, "non-contiguous added id rejected");
    }
    {
        auto bad = make_minimal_tokenizer_json();
        bad["model"]["merges"] = nlohmann::json::array({"h e", nlohmann::json::array({"l", "l"})});
        expect_throw([&] { Tokenizer t(bad.dump(), 512); }, "mixed merges rejected");
    }

    // Chat encoder anti-injection + reasoning_effort controls (default omitted = "high").
    check(normalize_reasoning_effort(std::nullopt, std::nullopt) == "high", "default effort high");
    check(normalize_reasoning_effort(true, std::nullopt) == "high", "thinking true -> high");
    check(normalize_reasoning_effort(false, std::nullopt) == "off", "thinking false -> off");
    expect_throw([] { normalize_reasoning_effort(true, "off"); }, "conflict true+off");
    expect_throw([] { normalize_reasoning_effort(false, "high"); }, "conflict false+high");

    SpecialTokenIds sp{260, 261, 262, 263, 264, 265, 266, 267, 268};
    ChatMessage user;
    user.role = ChatRole::User;
    user.parts.push_back(ChatPart{true, {}, MediaSpan{false, {{4, 0.0}}}});
    user.parts.push_back(ChatPart{false, "hello <think>", {}});
    const auto chat_ids = encode_chat_messages(tok, sp, {user}, "off", true, 512);
    // Must end with <|im_start|>assistant\n<think></think>
    check(chat_ids.size() >= 6, "chat_ids non-trivial");
    check(chat_ids[chat_ids.size() - 2] == sp.think_start && chat_ids.back() == sp.think_end,
          "reasoning_effort=off prefills <think></think>");
    // User's literal "<think>" must NOT produce sp.think_start before the generation prompt.
    std::size_t think_count = 0;
    for (auto id : chat_ids) {
        if (id == sp.think_start)
            ++think_count;
    }
    check(think_count == 1, "anti-injection: user <think> not tokenized as special id");
    // Image placeholder has exact 4 image_pad tokens wrapped by vision_start/vision_end.
    std::size_t pad_count = 0;
    for (auto id : chat_ids) {
        if (id == sp.image_pad)
            ++pad_count;
    }
    check(pad_count == 4, "image placeholder expanded to 4 tokens");
}

void test_ngram_and_lexical_rows() {
    const nlohmann::json pool = {{"row_count", 160003584}, {"heads", 16}};
    check(edge_llm::lexical_cache_slots(pool, 4095) == 65521,
          "full lexical working set plus padding");
    check(edge_llm::lexical_cache_slots(pool, 1) == 17, "one token can gather all n-gram heads");
    check(edge_llm::lexical_cache_slots(pool, std::numeric_limits<int32_t>::max()) == 160003585,
          "cache cannot exceed the table even for a wide input");
    expect_throw([&] { edge_llm::lexical_cache_slots(pool, 0); }, "empty input cache");
    expect_throw([&] { edge_llm::lexical_cache_slots({{"row_count", 42}, {"heads", 0}}, 4); },
                 "no lexical heads");
    expect_throw(
        [&] { edge_llm::lexical_cache_slots({{"row_count", 1ULL << 32}, {"heads", 16}}, 4); },
        "oversized lexical table");

    NgramLayout layout{};
    layout.multipliers = {1315423911ULL, 2654435761ULL, 11400714819323198485ULL};
    layout.heads_per_ngram = 2;
    layout.sizes = {101, 103, 107, 109};
    layout.offsets = {0, 101, 204, 311};
    layout.eos = 99;
    layout.vocabulary_size = 100;

    NgramLookup lookup(layout, 420);
    const std::vector<std::int32_t> tokens{5, 12, 99, 7, 8};
    const auto single = lookup.lookup(tokens, lookup.initial_history());
    const auto p1 = lookup.lookup({5, 12, 99}, lookup.initial_history());
    const auto p2 = lookup.lookup({7, 8}, p1.history);
    std::vector<std::int64_t> combined = p1.rows;
    combined.insert(combined.end(), p2.rows.begin(), p2.rows.end());
    check(single.rows == combined, "ngram chunked lookup matches single-shot");
    check(single.history == p2.history, "ngram history matches");

    // Verify INT64_MIN bit pattern produces non-negative remainder in [0, size).
    NgramLayout neg = layout;
    neg.multipliers = {0x8000000000000000ULL, 0ULL, 0ULL};
    NgramLookup neg_lookup(neg, 420);
    const auto neg_res = neg_lookup.lookup({1}, neg_lookup.initial_history());
    for (std::size_t h = 0; h < 4; ++h) {
        const std::int64_t rel = neg_res.rows[h] - neg.offsets[h];
        check(rel >= 0 && rel < neg.sizes[h], "INT64_MIN remainder in range");
    }

    // Verify BF16 row reader.
    std::string table(420 * 4 * 2, '\0');
    const std::uint16_t marker = float_to_bf16(2.5F);
    std::memcpy(table.data() + (10 * 4 + 2) * 2, &marker, sizeof(marker));
    std::istringstream stream(table);
    const auto rows = read_ple_bf16_rows(stream, 0, table.size(), 4, 4, {0, 10, 1, 2});
    check(rows.size() == 16 && rows[4 + 2] == marker, "read_ple_bf16_rows exact offset");
    expect_throw([&] { read_ple_bf16_rows(stream, 0, table.size(), 4, 4, {0, 420, 1, 2}); },
                 "out-of-range row rejected");
}

void test_positions_and_visual() {
    const std::vector<std::uint8_t> types{0, 1, 1, 1, 1, 0};
    const auto pos = prompt_positions(types, {{1, 4, 4}}, {}, 2, 64);
    check(pos.next == 4, "M-RoPE next position after 2x2 image");
    check(pos.prompt[0] == Position{0, 0, 0}, "text token 0");
    check(pos.prompt[1] == Position{1, 1, 1}, "img (0,0)");
    check(pos.prompt[2] == Position{1, 1, 2}, "img (0,1)");
    check(pos.prompt[3] == Position{1, 2, 1}, "img (1,0)");
    check(pos.prompt[4] == Position{1, 2, 2}, "img (1,1)");
    check(pos.prompt[5] == Position{3, 3, 3}, "text token after image");

    const auto r = rotary_row({1, 2, 3}, 10000000.0F, {11, 11, 10});
    check(r.size() == 64 && std::isfinite(r[0]) && std::isfinite(r[63]), "rotary_row size 64");

    NativeVisionConfig vc;
    vc.hidden = 64;
    vc.patch = 16;
    vc.temporal = 2;
    vc.merge = 2;
    vc.positions = 16;
    vc.head_dim = 16;
    vc.max_tokens = 256;
    vc.image_min_pixels = 1024;
    vc.image_max_pixels = 16384;
    const auto sz = native_visual_size(vc, 1, false, 64, 64);
    check(sz[0] == 64 && sz[1] == 64, "smart_resize exact multiple");
    expect_throw([&] { native_visual_size(vc, 1, false, 1000, 1); }, "aspect > 200 rejected");

    std::vector<std::uint8_t> rgb(64 * 64 * 3, 128);
    trtmc::internal::ImageView view{rgb.data(), rgb.size(), 64,
                                    64,         3,          trtmc::internal::ImageFormat::UInt8};
    const auto vis_in = native_visual_inputs(vc, {&view, 1}, 64, 64);
    check(vis_in.height == 4 && vis_in.width == 4, "patch grid 4x4");
    for (std::size_t t = 0; t < 16; ++t) {
        float wsum = 0.0F;
        for (std::size_t k = 0; k < 4; ++k)
            wsum += vis_in.position_weights[k * 16 + t];
        check(std::abs(wsum - 1.0F) < 1e-5F, "bilinear weights sum to 1");
    }

    // Non-uniform gradient image resized from 50x70 to 64x64 must stay quantized on the uint8 grid.
    std::vector<std::uint8_t> grad(50 * 70 * 3);
    for (std::size_t y = 0; y < 50; ++y) {
        for (std::size_t x = 0; x < 70; ++x) {
            const std::size_t idx = (y * 70 + x) * 3;
            grad[idx + 0] = static_cast<std::uint8_t>((x * 255) / 69);
            grad[idx + 1] = static_cast<std::uint8_t>((y * 255) / 49);
            grad[idx + 2] = static_cast<std::uint8_t>(((x + y) * 255) / 118);
        }
    }
    trtmc::internal::ImageView grad_view{
        grad.data(), grad.size(), 50, 70, 3, trtmc::internal::ImageFormat::UInt8};
    const auto grad_in = native_visual_inputs(vc, {&grad_view, 1}, 64, 64);
    for (std::uint16_t bits : grad_in.patches) {
        const float v = bf16_to_float(bits);
        check(std::isfinite(v) && v >= -1.01F && v <= 1.01F, "gradient patch value in [-1, 1]");
    }

    // Pillow RGB8 two-pass bicubic regression: 2x2 grayscale [[0, 255], [255, 255]] -> 32x32.
    // Horizontal pass clips negative overshoot to 0 before the vertical pass, matching PIL.
    const std::vector<std::uint8_t> edge2x2{
        0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    };
    trtmc::internal::ImageView edge_view{
        edge2x2.data(), edge2x2.size(), 2, 2, 3, trtmc::internal::ImageFormat::UInt8};
    const auto edge_in = native_visual_inputs(vc, {&edge_view, 1}, 32, 32);
    // Top-left pixel (y=0, x=0) in patch 0, channel 0, temporal 0: Pillow outputs 0 -> norm = -1.0.
    // Without horizontal uint8 clipping, bicubic overshoot would alter vertical samples along x=0.
    check(std::abs(bf16_to_float(edge_in.patches[0]) - (-1.0F)) < 1e-3F,
          "2x2 corner matches Pillow RGB8 bicubic");
    // Single 2x2 merge block (32x32 -> gh=2, gw=2): patches (0,0), (0,1), (1,0), (1,1).
    // Exact Pillow RGB8 bicubic values: (y=8,x=0)=4, (y=0,x=16)=123, (y=16,x=0)=137.
    const auto expect_px = [](std::uint8_t byte) {
        return bf16_to_float(float_to_bf16((static_cast<float>(byte) / 255.0F - 0.5F) / 0.5F));
    };
    const std::size_t patch_stride = 3U * 2U * 16U * 16U;
    check(bf16_to_float(edge_in.patches[8U * 16U]) == expect_px(4),
          "2x2 (y=8,x=0) exact Pillow RGB8 bicubic match");
    check(bf16_to_float(edge_in.patches[1U * patch_stride]) == expect_px(123),
          "2x2 (y=0,x=16) exact Pillow RGB8 bicubic match");
    check(bf16_to_float(edge_in.patches[2U * patch_stride]) == expect_px(137),
          "2x2 (y=16,x=0) exact Pillow RGB8 bicubic match");

    // Float pixel NaN must be rejected.
    std::vector<float> bad_f(64 * 64 * 3, 0.5F);
    bad_f[10] = std::numeric_limits<float>::quiet_NaN();
    trtmc::internal::ImageView bad_view{bad_f.data(),
                                        bad_f.size() * sizeof(float),
                                        64,
                                        64,
                                        3,
                                        trtmc::internal::ImageFormat::Float32};
    expect_throw([&] { native_visual_inputs(vc, {&bad_view, 1}, 64, 64); }, "NaN pixel rejected");
}

void test_sampler() {
    // The greedy chain goes through token 10, but two prefixes through token 11
    // have higher joint probability. Renormalizing just the retained top-2 would
    // incorrectly move a child of 10 ahead of both children of 11.
    auto branch = [](int depth, int parent) -> std::vector<std::pair<int, float>> {
        if (depth == 0)
            return {{10, std::log(.50F)}, {11, std::log(.47F)}, {12, std::log(.03F)}};
        if (parent == 10)
            return {{20, std::log(.45F)}, {21, std::log(.30F)}, {22, std::log(.25F)}};
        return {{21, std::log(.50F)}, {22, std::log(.499F)}, {20, std::log(.001F)}};
    };
    const auto tree = trtmc::qwen4_moe::grow_draft_tree(3, 2, 2, 5, branch);
    check(tree.size() == 5 && tree[0].parent == -1 && tree[1].token == 10 && tree[2].token == 11 &&
              tree[3].token == 21 && tree[3].parent == 2 && tree[4].token == 22 &&
              tree[4].parent == 2,
          "DFlash2 tree ranks complete conditional prefixes, not a tiled greedy chain");
    const auto chain = trtmc::qwen4_moe::grow_draft_tree(3, 2, 1, 8, branch);
    check(chain.size() == 3 && chain.back().token == 20, "DFlash2 top-1 is a chain");

    const std::vector<float> logits{0.1F, 2.5F, 1.2F, -0.5F, 2.4F};
    Sampler greedy(SamplingParams{0.0, 0, 1.0, 42});
    check(greedy.next(logits.data(), 5) == 1, "greedy argmax");

    // top_k=0 samples across the full vocabulary deterministically for a fixed seed.
    Sampler s1(SamplingParams{1.0, 0, 1.0, 123});
    Sampler s2(SamplingParams{1.0, 0, 1.0, 123});
    bool saw_tail = false;
    for (int i = 0; i < 64; ++i) {
        const auto a = s1.next(logits.data(), 5);
        const auto b = s2.next(logits.data(), 5);
        check(a == b && a >= 0 && a < 5, "deterministic seeded sampling");
        if (a == 3)
            saw_tail = true;
    }
    check(saw_tail, "top_k=0 reaches lowest-logit token");

    std::vector<float> nan_logits = logits;
    nan_logits[2] = std::numeric_limits<float>::quiet_NaN();
    expect_throw([&] { greedy.next(nan_logits.data(), 5); }, "NaN logit rejected");
    expect_throw([] { Sampler(SamplingParams{-0.1, 0, 1.0, 0}); }, "negative temp rejected");
    expect_throw([] { Sampler(SamplingParams{1.0, 0, 0.0, 0}); }, "zero top_p rejected");
}

void test_scratch_parent_security() {
    namespace fs = std::filesystem;
    std::string dir_tmpl = (fs::temp_directory_path() / "qwen4-scratch-test-XXXXXX").string();
    std::vector<char> dir_buf(dir_tmpl.begin(), dir_tmpl.end());
    dir_buf.push_back('\0');
    char* test_dir_c = ::mkdtemp(dir_buf.data());
    check(test_dir_c != nullptr, "mkdtemp for scratch security test");
    const fs::path test_dir(test_dir_c);
    try {
        check(::chmod(test_dir.c_str(), 0777) == 0, "chmod 0777");
        expect_throw([&] { (void)open_safe_scratch_file(test_dir); },
                     "non-sticky world-writable scratch parent rejected");

        check(::chmod(test_dir.c_str(), 0775) == 0, "chmod 0775");
        expect_throw([&] { (void)open_safe_scratch_file(test_dir); },
                     "non-sticky group-writable scratch parent rejected");

        check(::chmod(test_dir.c_str(), 01777) == 0, "chmod 1777 sticky");
        const int sticky_fd = open_safe_scratch_file(test_dir);
        check(sticky_fd >= 0, "sticky scratch parent accepted");
        ::close(sticky_fd);

        check(::chmod(test_dir.c_str(), 0700) == 0, "chmod 0700");
        for (bool allow_tmpfile : {true, false}) {
            const int sfd = open_safe_scratch_file(test_dir, allow_tmpfile);
            check(sfd >= 0, "owner-only scratch parent accepted");
            struct stat st{};
            check(::fstat(sfd, &st) == 0 && (st.st_mode & 0777) == 0600, "scratch fd mode 0600");
            const char msg[] = "ok";
            check(::pwrite(sfd, msg, 2, 0) == 2, "scratch fd writable");
            char buf[2] = {};
            check(::pread(sfd, buf, 2, 0) == 2 && buf[0] == 'o' && buf[1] == 'k',
                  "scratch fd readable");
            ::close(sfd);
            check(fs::is_empty(test_dir), "unlinked scratch file leaves no named entry");
        }
    } catch (...) {
        std::error_code ignored;
        fs::remove_all(test_dir, ignored);
        throw;
    }
    std::error_code ignored_rm;
    fs::remove_all(test_dir, ignored_rm);
}

} // namespace

int main() {
    try {
        test_bf16_and_json();
        test_tokenizer_and_chat_encoder();
        test_ngram_and_lexical_rows();
        test_positions_and_visual();
        test_sampler();
        test_scratch_parent_security();
    } catch (const std::exception& err) {
        std::cerr << err.what() << '\n';
        return 1;
    }
    std::cout << "test_qwen4_moe_host: all checks passed\n";
    return 0;
}
