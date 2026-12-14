/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/hunyuan_video1_5/runtime/json_config.h"
#include "families/hunyuan_video1_5/runtime/pipeline.h"
#include "families/hunyuan_video1_5/runtime/tokenizer.h"

#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <unicode/unistr.h>
#include <vector>

using trtmc::hunyuan_video1_5::glyph_text;
using trtmc::hunyuan_video1_5::parse_json_bytes;
using trtmc::hunyuan_video1_5::parse_runtime_config;
using trtmc::hunyuan_video1_5::Tokenizer;

namespace {

void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

std::string cp_utf8(UChar32 cp) {
    std::string out;
    icu::UnicodeString(cp).toUTF8String(out);
    return out;
}

nlohmann::json synthetic_tokenizer_json() {
    nlohmann::json vocab = nlohmann::json::object();
    int id = 0;
    int extra = 0;
    for (int byte = 0; byte < 256; ++byte) {
        const bool direct =
            (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) || byte >= 174;
        const int code = direct ? byte : 256 + extra++;
        vocab[cp_utf8(static_cast<UChar32>(code))] = id++;
    }
    vocab["ab"] = id++;
    return {
        {"vocab", vocab},
        {"merges", nlohmann::json::array({nlohmann::json::array({"a", "b"})})},
        {"text_pad", 300},
        {"text_special",
         nlohmann::json::array({
             {{"content", "<|endoftext|>"}, {"id", 300}, {"lstrip", false}, {"rstrip", false}},
             {{"content", "<|im_start|>"}, {"id", 301}, {"lstrip", false}, {"rstrip", false}},
             {{"content", "<|im_end|>"}, {"id", 302}, {"lstrip", false}, {"rstrip", false}},
         })},
        {"glyph_special",
         nlohmann::json::array({
             {{"content", "<pad>"}, {"id", 0}, {"lstrip", false}, {"rstrip", false}},
             {{"content", "</s>"}, {"id", 1}, {"lstrip", false}, {"rstrip", false}},
         })},
    };
}

} // namespace

int main() {
    // Glyph extraction: straight + curly double quotes, single-pass order-preserving dedup,
    // ignores single quotes, excludes LF in dot match.
    require(glyph_text("A cat walks on grass.").empty(), "no quotes -> empty glyph");
    require(glyph_text("It's 'ignored' here.").empty(), "single quotes ignored");
    require(glyph_text("Sign reads \"HELLO\" and \xE2\x80\x9CWORLD\xE2\x80\x9D and \"HELLO\"") ==
                "Text \"HELLO\". Text \"WORLD\". ",
            "dedup and formatting mismatch");
    require(glyph_text("Empty \"\" quote") == "Text \"\". ", "empty double quotes");
    require(glyph_text("Line1 \"a\nb\" \"ok\"") == "Text \" \". ",
            "cross-line quote regex matches Python re.findall");

    // Rejects invalid UTF-8 in glyph_text and raw NUL in JSON parser.
    bool threw = false;
    try {
        (void)glyph_text(std::string("\xFF\xFE", 2));
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    require(threw, "invalid UTF-8 must throw");

    threw = false;
    try {
        const std::vector<char> nul_json{'{', '}', '\0'};
        (void)parse_json_bytes(nul_json, "test.json");
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    require(threw, "raw NUL in JSON must throw");

    for (const std::string& dup :
         {std::string(R"({"a":1,"a":2})"), std::string(R"({"scheduler":{"shift":5,"shift":6}})")}) {
        threw = false;
        try {
            const std::vector<char> dup_bytes(dup.begin(), dup.end());
            (void)parse_json_bytes(dup_bytes, "dup.json");
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        require(threw, "duplicate JSON key must throw");
    }

    // Reject unsupported single_word / normalized flags on Qwen added tokens.
    {
        auto bad = synthetic_tokenizer_json();
        bad["text_special"][0]["single_word"] = true;
        threw = false;
        try {
            Tokenizer invalid_sw(bad, 310, 260);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        require(threw, "single_word=true must throw");
    }
    {
        auto bad = synthetic_tokenizer_json();
        bad["text_special"][0]["normalized"] = true;
        threw = false;
        try {
            Tokenizer invalid_norm(bad, 310, 260);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        require(threw, "normalized=true on Qwen added token must throw");
    }
    {
        auto bad = synthetic_tokenizer_json();
        bad["text_special"].push_back(
            {{"content", "<|im_start|>"}, {"id", 305}, {"lstrip", false}, {"rstrip", false}});
        threw = false;
        try {
            Tokenizer dup_lit(bad, 310, 260);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        require(threw, "duplicate added token literal must throw");
    }
    {
        auto bad = synthetic_tokenizer_json();
        bad["text_special"].push_back(
            {{"content", "<|collide|>"}, {"id", 0}, {"lstrip", false}, {"rstrip", false}});
        threw = false;
        try {
            Tokenizer collide(bad, 310, 260);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        require(threw, "added token colliding with base vocab id must throw");
    }

    // ByT5 tokenization on synthetic vocab.
    Tokenizer tok(synthetic_tokenizer_json(), 310, 260);
    const auto empty_glyph = tok.glyph("No quotes");
    require(empty_glyph.ids.empty() && empty_glyph.mask.size() == 256,
            "absent glyph produces empty ids and zero mask");
    const auto with_glyph = tok.glyph("Sign \"Hi\"");
    require(with_glyph.ids.size() == 256 && with_glyph.mask.size() == 256, "glyph padded to 256");
    // "Text \"Hi\". " = 11 ASCII bytes + EOS(1) = 12 active tokens.
    require(with_glyph.ids[0] == static_cast<std::int32_t>('T') + 3 && with_glyph.ids[11] == 1 &&
                with_glyph.ids[12] == 0 && with_glyph.mask[11] == 1.0F &&
                with_glyph.mask[12] == 0.0F,
            "glyph byte+3 encoding and EOS/pad mismatch");

    // Runtime config validation rejects temporal_factor=0 without dividing by zero.
    nlohmann::json valid_rt = {
        {"height", 480},
        {"width", 848},
        {"num_frames", 9},
        {"spatial_factor", 16},
        {"temporal_factor", 4},
        {"latent_channels", 32},
        {"text_tokens", 1000},
        {"text_width", 3584},
        {"glyph_tokens", 256},
        {"glyph_width", 1472},
        {"scheduler", {{"shift", 5.0}, {"train_timesteps", 1000}}},
        {"guider", {{"scale", 6.0}}},
    };
    const auto parsed_rt = parse_runtime_config(valid_rt);
    require(parsed_rt.num_frames == 9 && parsed_rt.spatial_factor == 16, "valid runtime config");
    for (const auto& mut : std::vector<nlohmann::json>{
             nlohmann::json{{"temporal_factor", 0}},
             nlohmann::json{{"spatial_factor", 0}},
             nlohmann::json{{"height", 2048}, {"width", 2048}, {"num_frames", 1}},
             nlohmann::json{{"scheduler", {{"shift", 50000.0}, {"train_timesteps", 1000}}}},
             nlohmann::json{{"scheduler", {{"shift", 1e12}, {"train_timesteps", 1000}}}},
         }) {
        auto bad_rt = valid_rt;
        bad_rt.update(mut);
        threw = false;
        try {
            (void)parse_runtime_config(bad_rt);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        require(threw, "malformed runtime config must throw");
    }
    return 0;
}
