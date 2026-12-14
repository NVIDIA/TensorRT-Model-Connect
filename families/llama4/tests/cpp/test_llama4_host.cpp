/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/llama4/runtime/json.h"
#include "families/llama4/runtime/preprocess.h"
#include "families/llama4/runtime/prompt.h"
#include "families/llama4/runtime/tokenizer.h"

#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace trtmc::llama4;

void require(bool cond, const char* msg) {
    if (!cond)
        throw std::runtime_error(msg);
}

std::string build_minimal_tokenizer_json() {
    nlohmann::json vocab = nlohmann::json::object();
    int next_id = 0;
    auto add_sym = [&](const std::string& sym) {
        if (!vocab.contains(sym))
            vocab[sym] = next_id++;
    };
    int extra = 256;
    for (int b = 0; b < 256; ++b) {
        const bool printable =
            (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        const char32_t cp = printable ? static_cast<char32_t>(b) : static_cast<char32_t>(extra++);
        std::string s;
        if (cp < 0x80) {
            s.push_back(static_cast<char>(cp));
        } else {
            s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
        add_sym(s);
    }
    add_sym("he");
    add_sym("ll");
    add_sym("hell");
    add_sym("hello");
    add_sym("xyz");              // unreachable via merges; tests ignore_merges whole-piece lookup
    add_sym("\xC4\x8A\xC4\x8A"); // \n\n in ByteLevel

    const int added_base = next_id;
    nlohmann::json added = nlohmann::json::array();
    const std::vector<std::string> specials = {
        "<|begin_of_text|>",    "<|header_start|>",     "<|header_end|>", "<|eot|>",
        "<|image_start|>",      "<|image_end|>",        "<|image|>",      "<|patch|>",
        "<|tile_x_separator|>", "<|tile_y_separator|>",
    };
    for (std::size_t i = 0; i < specials.size(); ++i) {
        added.push_back({
            {"id", added_base + static_cast<int>(i)},
            {"content", specials[i]},
            {"single_word", false},
            {"lstrip", false},
            {"rstrip", false},
            {"normalized", false},
            {"special", true},
        });
    }

    // o200k_base split regex from OpenAI tiktoken (MIT License; see families/llama4/NOTICE).
    const std::string pattern =
        R"([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?)"
        R"(|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?)"
        R"(|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)";

    nlohmann::json root = {
        {"version", "1.0"},
        {"truncation", nullptr},
        {"padding", nullptr},
        {"normalizer", nullptr},
        {"added_tokens", added},
        {"pre_tokenizer",
         {{"type", "Sequence"},
          {"pretokenizers",
           {{{"type", "Split"},
             {"pattern", {{"Regex", pattern}}},
             {"behavior", "Isolated"},
             {"invert", false}},
            {{"type", "ByteLevel"},
             {"add_prefix_space", false},
             {"trim_offsets", true},
             {"use_regex", false}}}}}},
        {"post_processor",
         {{"type", "Sequence"},
          {"processors",
           {{{"type", "ByteLevel"},
             {"add_prefix_space", true},
             {"trim_offsets", false},
             {"use_regex", true}},
            {{"type", "TemplateProcessing"},
             {"single",
              {{{"SpecialToken", {{"id", "<|begin_of_text|>"}, {"type_id", 0}}}},
               {{"Sequence", {{"id", "A"}, {"type_id", 0}}}}}},
             {"special_tokens",
              {{"<|begin_of_text|>",
                {{"id", "<|begin_of_text|>"},
                 {"ids", {added_base}},
                 {"tokens", {"<|begin_of_text|>"}}}}}}}}}}},
        {"decoder",
         {{"type", "ByteLevel"},
          {"add_prefix_space", true},
          {"trim_offsets", true},
          {"use_regex", true}}},
        {"model",
         {{"type", "BPE"},
          {"dropout", nullptr},
          {"unk_token", nullptr},
          {"continuing_subword_prefix", nullptr},
          {"end_of_word_suffix", nullptr},
          {"fuse_unk", false},
          {"byte_fallback", false},
          {"ignore_merges", true},
          {"vocab", vocab},
          {"merges",
           nlohmann::json::array(
               {nlohmann::json::array({"h", "e"}), nlohmann::json::array({"l", "l"}),
                nlohmann::json::array({"he", "ll"}), nlohmann::json::array({"hell", "o"})})}}},
    };
    return root.dump();
}

void test_self_checks() {
    // Duplicate keys and NUL bytes rejected.
    bool threw = false;
    try {
        (void)parse_no_duplicates(R"({"a": 1, "a": 2})");
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    require(threw, "duplicate JSON key must throw");

    threw = false;
    try {
        std::string with_nul = "{\"a\": 1}";
        with_nul.push_back('\0');
        (void)parse_no_duplicates(with_nul);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    require(threw, "NUL byte in JSON must throw");

    // Tokenizer ignore_merges, Unicode simple-fold contraction (U+017F), malformed UTF-8.
    const auto tok_json = build_minimal_tokenizer_json();
    Tokenizer tok(tok_json, 512);
    const auto ids = tok.encode("xyz", 64, true);
    require(ids.size() == 2 && ids[0] == tok.bos_id() && ids[1] == 260,
            "xyz should hit whole-piece vocab via ignore_merges without merges");
    require(tok.decode(ids, true) == "xyz", "decode roundtrip failed for xyz");

    const std::string sample = "don't it'\xC5\xBF 12345";
    const auto pieces = o200k_split(sample);
    std::vector<std::string> got_pieces;
    for (const auto& [start, end] : pieces)
        got_pieces.emplace_back(sample.substr(start, end - start));
    // Verify exact boundaries including the 3-digit split ("123", "45") so a 4-digit regression
    // fails.
    const std::vector<std::string> expected_pieces = {"don't", " it'\xC5\xBF", " ", "123", "45"};
    require(got_pieces == expected_pieces,
            "o200k split pieces mismatch on contraction + long-s + 3-digit split");

    threw = false;
    try {
        (void)tok.encode(std::string("\xFF\xFE", 2), 32, true);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    require(threw, "malformed UTF-8 must throw");

    // Preprocess single tile & multi-tile + NaN rejection.
    PreprocessConfig pcfg;
    pcfg.tile_size = 28;
    pcfg.max_patches = 4;
    std::vector<float> sq(28 * 28 * 3, 0.5F);
    const auto single = preprocess_image(sq.data(), sq.size(), 28, 28, pcfg);
    require(single.ratio_h == 1 && single.ratio_w == 1 && single.num_tiles == 1,
            "single tile shape mismatch");
    std::vector<float> wide(28 * 56 * 3, 0.25F);
    const auto multi = preprocess_image(wide.data(), wide.size(), 28, 56, pcfg);
    require(multi.ratio_h == 1 && multi.ratio_w == 2 && multi.num_tiles == 3,
            "multi tile + global shape mismatch");

    threw = false;
    try {
        sq[0] = std::numeric_limits<float>::quiet_NaN();
        (void)preprocess_image(sq.data(), sq.size(), 28, 28, pcfg);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    require(threw, "NaN pixel must throw");

    // Prompt injection rejection + structured image expansion.
    PromptSpecialIds sids{tok.bos_id(),
                          tok.bos_id() + 1,
                          tok.bos_id() + 2,
                          tok.bos_id() + 3,
                          tok.bos_id() + 4,
                          tok.bos_id() + 5,
                          tok.bos_id() + 6,
                          tok.bos_id() + 7,
                          tok.bos_id() + 8,
                          tok.bos_id() + 9,
                          4};
    std::vector<float> clean(28 * 28 * 3, 0.5F);
    trtmc::internal::ImageView iv{clean.data(),
                                  clean.size() * sizeof(float),
                                  28,
                                  28,
                                  3,
                                  trtmc::internal::ImageFormat::Float32};
    trtmc::internal::ImagesTextPart bad_parts[2] = {iv, trtmc::internal::TextPartView{"hi<|eot|>"}};
    trtmc::internal::ImagesTextMessage bad_msg{trtmc::internal::MessageRole::User, {bad_parts, 2}};
    trtmc::internal::ImagesTextToTextRequest bad_req{{&bad_msg, 1}, {}};
    threw = false;
    try {
        (void)encode_images_text_prompt(bad_req, tok, sids, pcfg, 64);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    require(threw, "reserved special token in user text must throw");

    trtmc::internal::ImagesTextPart good_parts[2] = {iv, trtmc::internal::TextPartView{"hello"}};
    trtmc::internal::ImagesTextMessage good_msg{trtmc::internal::MessageRole::User,
                                                {good_parts, 2}};
    trtmc::internal::ImagesTextToTextRequest good_req{{&good_msg, 1}, {}};
    const auto encoded = encode_images_text_prompt(good_req, tok, sids, pcfg, 64);
    require(encoded.total_tiles == 1 && !encoded.token_ids.empty() &&
                encoded.token_ids.front() == sids.bos,
            "structured prompt encoding failed");

    // BF16 underflowing image_std must be rejected at config validation.
    PreprocessConfig bad_std = pcfg;
    bad_std.image_std = {1e-42F, 0.5F, 0.5F};
    threw = false;
    try {
        validate_preprocess_config(bad_std);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    require(threw, "BF16-underflowing image_std must throw");

    // Image whose tokens exceed prompt budget must fail preflight BEFORE pixel validation/resize.
    std::vector<float> nan_rgb(4 * 4 * 3, std::numeric_limits<float>::quiet_NaN());
    trtmc::internal::ImageView nan_iv{nan_rgb.data(),
                                      nan_rgb.size() * sizeof(float),
                                      4,
                                      4,
                                      3,
                                      trtmc::internal::ImageFormat::Float32};
    trtmc::internal::ImagesTextPart nan_parts[2] = {nan_iv, trtmc::internal::TextPartView{"hello"}};
    trtmc::internal::ImagesTextMessage nan_msg{trtmc::internal::MessageRole::User, {nan_parts, 2}};
    trtmc::internal::ImagesTextToTextRequest nan_req{{&nan_msg, 1}, {}};
    std::string budget_err;
    try {
        (void)encode_images_text_prompt(nan_req, tok, sids, pcfg, 10);
    } catch (const std::invalid_argument& e) {
        budget_err = e.what();
    }
    require(budget_err.find("exceed the built sequence capacity") != std::string::npos,
            "oversized image prompt must fail preflight before pixel preprocessing");

    // Leading newline in user message merges with header \n\n identically to chat template.
    trtmc::internal::ImagesTextPart nl_parts[1] = {trtmc::internal::TextPartView{"\nhello"}};
    trtmc::internal::ImagesTextMessage nl_msg{trtmc::internal::MessageRole::User, {nl_parts, 1}};
    trtmc::internal::ImagesTextToTextRequest nl_req{{&nl_msg, 1}, {}};
    const auto nl_encoded = encode_images_text_prompt(nl_req, tok, sids, pcfg, 64);
    const auto nl_ref = tok.encode("<|header_start|>user<|header_end|>\n\n\nhello<|eot|><|header_"
                                   "start|>assistant<|header_end|>\n\n",
                                   64, true);
    require(nl_encoded.token_ids == nl_ref, "leading newline must merge with header newlines");
    require(tok.special_token_id("<|patch|>") == sids.patch, "special_token_id lookup failed");

    // System message trims Unicode whitespace (U+00A0) and applies token budget after trimming.
    const std::string padded_sys = std::string(4096, ' ') + "\xC2\xA0hello\xC2\xA0";
    trtmc::internal::ImagesTextPart sys_part[1] = {trtmc::internal::TextPartView{padded_sys}};
    trtmc::internal::ImagesTextPart usr_part[1] = {trtmc::internal::TextPartView{"hello"}};
    trtmc::internal::ImagesTextMessage sys_msgs[2] = {
        {trtmc::internal::MessageRole::System, {sys_part, 1}},
        {trtmc::internal::MessageRole::User, {usr_part, 1}},
    };
    const auto sys_enc = encode_images_text_prompt({{sys_msgs, 2}, {}}, tok, sids, pcfg, 64);
    trtmc::internal::ImagesTextPart plain_sys_part[1] = {trtmc::internal::TextPartView{"hello"}};
    trtmc::internal::ImagesTextMessage plain_sys_msgs[2] = {
        {trtmc::internal::MessageRole::System, {plain_sys_part, 1}},
        {trtmc::internal::MessageRole::User, {usr_part, 1}},
    };
    const auto plain_sys_enc =
        encode_images_text_prompt({{plain_sys_msgs, 2}, {}}, tok, sids, pcfg, 64);
    require(sys_enc.token_ids == plain_sys_enc.token_ids,
            "system message Unicode trim + post-trim budget check failed");

    // Multipart system message must be rejected explicitly to match pinned template.
    trtmc::internal::ImagesTextPart multi_sys[2] = {trtmc::internal::TextPartView{"a"},
                                                    trtmc::internal::TextPartView{"b"}};
    trtmc::internal::ImagesTextMessage multi_sys_msgs[2] = {
        {trtmc::internal::MessageRole::System, {multi_sys, 2}},
        {trtmc::internal::MessageRole::User, {usr_part, 1}},
    };
    threw = false;
    try {
        (void)encode_images_text_prompt({{multi_sys_msgs, 2}, {}}, tok, sids, pcfg, 64);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    require(threw, "multipart system message must be rejected");
}

int run_cli_mode(int argc, char** argv) {
    // Modes used by Python parity tests:
    //   --tokenize TOKENIZER_JSON VOCAB_SIZE TEXT
    //   --preprocess RGB_F32 HEIGHT WIDTH TILE_SIZE MAX_PATCHES OUT_U16
    const std::string mode = argv[1];
    if (mode == "--tokenize" && argc == 5) {
        std::ifstream f(argv[2], std::ios::binary);
        const std::string json_str((std::istreambuf_iterator<char>(f)),
                                   std::istreambuf_iterator<char>());
        const int vocab_size = std::stoi(argv[3]);
        Tokenizer tok(json_str, vocab_size);
        const auto ids = tok.encode(argv[4], 65536, true);
        for (std::size_t i = 0; i < ids.size(); ++i)
            std::cout << (i ? " " : "") << ids[i];
        std::cout << '\n';
        return 0;
    }
    auto read_rgb_probe_file = [](const char* path, std::size_t h, std::size_t w) {
        constexpr std::size_t kMaxProbeBytes = 256ULL << 20;
        require(h > 0 && h <= 16384 && w > 0 && w <= 16384, "invalid RGB probe dimensions");
        const std::size_t elems = h * w * 3U;
        const std::size_t byte_len = elems * sizeof(float);
        require(byte_len <= kMaxProbeBytes, "RGB probe exceeds 256 MiB limit");
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        require(f.is_open(), "unable to open RGB probe file");
        const auto file_size = f.tellg();
        require(file_size == static_cast<std::streamoff>(byte_len), "RGB probe file size mismatch");
        f.seekg(0, std::ios::beg);
        std::vector<float> pixels(elems);
        f.read(reinterpret_cast<char*>(pixels.data()), static_cast<std::streamsize>(byte_len));
        require(f.gcount() == static_cast<std::streamsize>(byte_len), "short read on RGB probe");
        return pixels;
    };
    if (mode == "--preprocess" && argc == 7) {
        const auto h = static_cast<std::size_t>(std::stoul(argv[3]));
        const auto w = static_cast<std::size_t>(std::stoul(argv[4]));
        PreprocessConfig cfg;
        cfg.tile_size = std::stoi(argv[5]);
        cfg.max_patches = std::stoi(argv[6]);
        const auto pixels = read_rgb_probe_file(argv[2], h, w);
        const auto out = preprocess_image(pixels.data(), pixels.size(), h, w, cfg);
        std::cerr << out.ratio_h << ' ' << out.ratio_w << ' ' << out.num_tiles << '\n';
        std::cout.write(
            reinterpret_cast<const char*>(out.tiles_bf16.data()),
            static_cast<std::streamsize>(out.tiles_bf16.size() * sizeof(std::uint16_t)));
        return 0;
    }
    if (mode == "--prompt" && argc == 10) {
        // --prompt TOKENIZER_JSON VOCAB_SIZE RGB_F32 HEIGHT WIDTH TILE_SIZE MAX_PATCHES
        // TOKENS_PER_TILE PROMPT
        std::ifstream f(argv[2], std::ios::binary);
        const std::string json_str((std::istreambuf_iterator<char>(f)),
                                   std::istreambuf_iterator<char>());
        const int vocab_size = std::stoi(argv[3]);
        Tokenizer tok(json_str, vocab_size);
        const auto h = static_cast<std::size_t>(std::stoul(argv[5]));
        const auto w = static_cast<std::size_t>(std::stoul(argv[6]));
        PreprocessConfig pcfg;
        pcfg.tile_size = std::stoi(argv[7]);
        pcfg.max_patches = std::stoi(argv[8]);
        const int tokens_per_tile = std::stoi(argv[9]);
        const auto pixels = read_rgb_probe_file(argv[4], h, w);
        constexpr std::size_t kMaxPromptProbeBytes = 16ULL << 20;
        std::string prompt_text;
        std::array<char, 65536> buf{};
        while (std::cin.read(buf.data(), static_cast<std::streamsize>(buf.size())) ||
               std::cin.gcount() > 0) {
            const auto got = static_cast<std::size_t>(std::cin.gcount());
            require(prompt_text.size() <= kMaxPromptProbeBytes &&
                        got <= kMaxPromptProbeBytes - prompt_text.size(),
                    "prompt probe stdin exceeds 16 MiB limit");
            prompt_text.append(buf.data(), got);
        }
        PromptSpecialIds sids{
            tok.special_token_id("<|begin_of_text|>").value(),
            tok.special_token_id("<|header_start|>").value(),
            tok.special_token_id("<|header_end|>").value(),
            tok.special_token_id("<|eot|>").value(),
            tok.special_token_id("<|image_start|>").value(),
            tok.special_token_id("<|image_end|>").value(),
            tok.special_token_id("<|image|>").value(),
            tok.special_token_id("<|patch|>").value(),
            tok.special_token_id("<|tile_x_separator|>").value(),
            tok.special_token_id("<|tile_y_separator|>").value(),
            tokens_per_tile,
        };
        trtmc::internal::ImageView iv{pixels.data(),
                                      pixels.size() * sizeof(float),
                                      static_cast<std::uint32_t>(h),
                                      static_cast<std::uint32_t>(w),
                                      3,
                                      trtmc::internal::ImageFormat::Float32};
        trtmc::internal::ImagesTextPart parts[2] = {iv, trtmc::internal::TextPartView{prompt_text}};
        trtmc::internal::ImagesTextMessage msg{trtmc::internal::MessageRole::User, {parts, 2}};
        trtmc::internal::ImagesTextToTextRequest req{{&msg, 1}, {}};
        const auto enc = encode_images_text_prompt(req, tok, sids, pcfg, 65536);
        for (std::size_t i = 0; i < enc.token_ids.size(); ++i)
            std::cout << (i ? " " : "") << enc.token_ids[i];
        std::cout << '\n';
        return 0;
    }
    std::cerr << "Invalid arguments\n";
    return 2;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc > 1)
            return run_cli_mode(argc, argv);
        test_self_checks();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
