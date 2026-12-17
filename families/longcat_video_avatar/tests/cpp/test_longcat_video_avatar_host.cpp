/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/longcat_video_avatar/runtime/audio_frontend.h"
#include "families/longcat_video_avatar/runtime/image_preprocess.h"
#include "families/longcat_video_avatar/runtime/json_utils.h"
#include "families/longcat_video_avatar/runtime/pipeline.h"
#include "families/longcat_video_avatar/runtime/runtime_config.h"
#include "families/longcat_video_avatar/runtime/scheduler.h"
#include "families/longcat_video_avatar/runtime/tokenizer.h"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace trtmc::longcat_video_avatar;

#define REQUIRE(cond)                                                                              \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::cerr << "FAIL at " << __FILE__ << ":" << __LINE__ << ": " << #cond << "\n";       \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

#define REQUIRE_THROWS(expr)                                                                       \
    do {                                                                                           \
        bool _threw = false;                                                                       \
        try {                                                                                      \
            (void)(expr);                                                                          \
        } catch (const std::exception&) {                                                          \
            _threw = true;                                                                         \
        }                                                                                          \
        REQUIRE(_threw);                                                                           \
    } while (0)

int test_runtime_config() {
    const std::string valid_json = R"({
      "schema_version": 1,
      "family": "longcat_video_avatar",
      "task": "audio_image_text_to_video",
      "precision": "bf16",
      "height": 480,
      "width": 832,
      "num_frames": 93,
      "num_latent_frames": 24,
      "h_lat": 60,
      "w_lat": 104,
      "fps": 25.0,
      "default_num_steps": 8,
      "distill_mix_steps": 4,
      "distill_mix_alpha": 1.0,
      "num_train_timesteps": 1000,
      "flow_shift": 7.0,
      "max_sequence_length": 512,
      "umt5_vocab_size": 256384,
      "umt5_d_model": 4096,
      "umt5_eos_id": 1,
      "umt5_pad_id": 0,
      "umt5_chunks": 2,
      "whisper_d_model": 1280,
      "whisper_num_mel_bins": 128,
      "whisper_max_source_positions": 1500,
      "whisper_sampling_rate": 16000,
      "whisper_n_fft": 400,
      "whisper_hop_length": 160,
      "whisper_chunk_length_s": 30,
      "audio_window": 5,
      "audio_blocks": 5,
      "audio_channels": 1280,
      "audio_context_tokens": 32,
      "audio_output_dim": 768,
      "vae_z_dim": 16,
      "vae_base_dim": 96,
      "vae_dim_mult": [1, 2, 4, 4],
      "vae_num_res_blocks": 2,
      "vae_temperal_downsample": [false, true, true],
      "vae_scale_temporal": 4,
      "vae_scale_spatial": 8,
      "vae_decoder_caches": 32,
      "dit_hidden_size": 4096,
      "dit_adaln_tembed_dim": 512,
      "dit_patch_size": [1, 2, 2],
      "dit_chunks": 6
    })";
    const auto cfg = parse_runtime_config(valid_json);
    REQUIRE(cfg.height == 480 && cfg.width == 832 && cfg.num_frames == 93);
    REQUIRE(cfg.num_latent_frames == 24 && cfg.dit_chunks == 6);
    REQUIRE(compute_vae_decoder_cache_shapes(cfg).size() == 32U);
    // Default-constructed RuntimeConfig agrees with its own derived VAE decoder cache count
    const RuntimeConfig default_cfg{};
    REQUIRE(static_cast<std::size_t>(default_cfg.vae_decoder_caches) ==
            compute_vae_decoder_cache_shapes(default_cfg).size());

    // Family guard rejects non-longcat_video_avatar family on an otherwise valid config
    {
        auto bad_family = valid_json;
        bad_family.replace(bad_family.find("\"family\": \"longcat_video_avatar\""), 32,
                           "\"family\": \"other\"");
        bool threw_family = false;
        try {
            (void)parse_runtime_config(bad_family);
        } catch (const std::exception& ex) {
            threw_family = std::string(ex.what()).find("family") != std::string::npos;
        }
        REQUIRE(threw_family);
    }
    // Duplicate key rejection
    REQUIRE_THROWS(parse_strict_json(R"({"a": 1, "a": 2})", "dup"));
    // Raw NUL byte rejection
    std::string nul_json = R"({"a": 1})";
    nul_json.push_back('\0');
    REQUIRE_THROWS(parse_strict_json(nul_json, "nul"));
    // Non-NUL trailing garbage rejection
    REQUIRE_THROWS(parse_strict_json(R"({"a": 1} trailing)", "trailing"));
    // Boolean rejected for integer field
    const auto bool_doc = parse_strict_json(R"({"v": true})", "bool");
    REQUIRE_THROWS(require_i32(bool_doc, "v", 0, 10));
    // vae_scale_temporal == 1 rejected
    auto bad_temporal = valid_json;
    bad_temporal.replace(bad_temporal.find("\"vae_scale_temporal\": 4"), 23,
                         "\"vae_scale_temporal\": 1");
    bad_temporal.replace(bad_temporal.find("\"num_frames\": 93"), 16, "\"num_frames\": 24");
    REQUIRE_THROWS(parse_runtime_config(bad_temporal));
    // Load-time parse_runtime_config rejects shift=100.0 with 8 default steps (collapses BF16)
    auto bad_sched = valid_json;
    bad_sched.replace(bad_sched.find("\"flow_shift\": 7.0"), 17, "\"flow_shift\": 100.0");
    REQUIRE_THROWS(parse_runtime_config(bad_sched));
    // vae_decoder_caches mismatch with topology rejected
    auto bad_cache_cnt = valid_json;
    bad_cache_cnt.replace(bad_cache_cnt.find("\"vae_decoder_caches\": 32"), 24,
                          "\"vae_decoder_caches\": 30");
    REQUIRE_THROWS(parse_runtime_config(bad_cache_cnt));
    // Even audio_window rejected
    auto bad_win = valid_json;
    bad_win.replace(bad_win.find("\"audio_window\": 5"), 17, "\"audio_window\": 4");
    REQUIRE_THROWS(parse_runtime_config(bad_win));
    // Non-integer dit_patch_size element rejected
    auto bad_patch = valid_json;
    bad_patch.replace(bad_patch.find("[1, 2, 2]"), 9, "[1, \"2\", 2]");
    REQUIRE_THROWS(parse_runtime_config(bad_patch));
    // Whisper chunk geometry mismatch rejected
    auto bad_whisper = valid_json;
    bad_whisper.replace(bad_whisper.find("\"whisper_chunk_length_s\": 30"), 28,
                        "\"whisper_chunk_length_s\": 20");
    REQUIRE_THROWS(parse_runtime_config(bad_whisper));
    // Whisper encoder rate mismatch against video fps rejected (hop=80, chunk=15 keeps
    // chunk_length*sr == 2*max_source_positions*hop, but yields 100 pos/s != 2 * 25 fps).
    auto bad_whisper_rate = valid_json;
    bad_whisper_rate.replace(bad_whisper_rate.find("\"whisper_chunk_length_s\": 30"), 28,
                             "\"whisper_chunk_length_s\": 15");
    bad_whisper_rate.replace(bad_whisper_rate.find("\"whisper_hop_length\": 160"), 25,
                             "\"whisper_hop_length\": 80");
    REQUIRE_THROWS(parse_runtime_config(bad_whisper_rate));
    // Fractional FPS (25.5) must not truncate to 25 and pass the 16000 Hz Whisper rate check.
    auto bad_fractional_fps = valid_json;
    bad_fractional_fps.replace(bad_fractional_fps.find("\"fps\": 25.0"), 11, "\"fps\": 25.5");
    REQUIRE_THROWS(parse_runtime_config(bad_fractional_fps));
    return 0;
}

int test_tokenizer() {
    const std::string tok_json = R"({
      "normalizer": {"type": "NFKC"},
      "pre_tokenizer": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "always", "split": true},
      "model": {
        "type": "Unigram",
        "unk_id": 2,
        "vocab": [
          ["<pad>", 0.0],
          ["</s>", 0.0],
          ["<unk>", 0.0],
          ["\u2581hello", -1.0],
          ["\u2581world", -1.2],
          ["\u2581", -2.5],
          ["h", -4.0],
          ["e", -4.0],
          ["l", -4.0],
          ["o", -4.0]
        ]
      },
      "added_tokens": [
        {"id": 0, "content": "<pad>", "special": true},
        {"id": 1, "content": "</s>", "special": true}
      ]
    })";
    Umt5UnigramTokenizer tok(tok_json, 1, 0, 10);
    const auto enc = tok.encode("  hello \xC2\xA0\xE3\x80\x80 world \n ", 8);
    REQUIRE(enc.ids.size() == 8U);
    REQUIRE(enc.ids[0] == 3);
    REQUIRE(enc.ids[1] == 4);
    REQUIRE(enc.ids[2] == 1);
    REQUIRE(enc.ids[3] == 0);
    REQUIRE(enc.attention_mask[0] == 1.0F);
    REQUIRE(enc.attention_mask[2] == 1.0F);
    REQUIRE(enc.attention_mask[3] == 0.0F);

    // Metaspace split=true preserves space + literal U+2581 as separate markers ([3, 5, 4, 1]).
    const auto split_lit = tok.encode("hello \xE2\x96\x81world", 8);
    REQUIRE(split_lit.ids[0] == 3);
    REQUIRE(split_lit.ids[1] == 5);
    REQUIRE(split_lit.ids[2] == 4);
    REQUIRE(split_lit.ids[3] == 1);

    // Metaspace split=false does not double-prepend U+2581 when input already starts with U+2581,
    // while keeping "hello world" unchanged.
    const std::string tok_nosplit_json = R"({
      "normalizer": {"type": "NFKC"},
      "pre_tokenizer": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "always", "split": false},
      "model": {
        "type": "Unigram",
        "unk_id": 2,
        "vocab": [
          ["<pad>", 0.0],
          ["</s>", 0.0],
          ["<unk>", 0.0],
          ["\u2581hello", -1.0],
          ["\u2581world", -1.2],
          ["\u2581", -2.5]
        ]
      }
    })";
    const Umt5UnigramTokenizer tok_nosplit(tok_nosplit_json, 1, 0, 6);
    const auto nosplit_lit = tok_nosplit.encode("\xE2\x96\x81hello", 6);
    REQUIRE(nosplit_lit.ids[0] == 3);
    REQUIRE(nosplit_lit.ids[1] == 1);
    const auto nosplit_hw = tok_nosplit.encode("hello world", 6);
    REQUIRE(nosplit_hw.ids[0] == 3);
    REQUIRE(nosplit_hw.ids[1] == 4);
    REQUIRE(nosplit_hw.ids[2] == 1);

    // Exact published Sequence([Replace(" {2,}")]) preserves compatibility chars (no NFKC),
    // whereas NFKC normalizes "①" (U+2460) -> "1".
    const std::string seq_ok = R"({
      "normalizer": {"type": "Sequence", "normalizers": [
        {"type": "Replace", "pattern": {"Regex": " {2,}"}, "content": " "}
      ]},
      "pre_tokenizer": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "always"},
      "model": {"type": "Unigram", "unk_id": 2, "vocab": [
        ["<pad>",0],["</s>",0],["<unk>",0],["\u2581", -2.0],["1", -1.0],["\u2460", -1.0]
      ]}
    })";
    const Umt5UnigramTokenizer seq_tok(seq_ok, 1, 0, 6);
    const auto seq_enc = seq_tok.encode("\xE2\x91\xA0", 4);
    REQUIRE(seq_enc.ids[0] == 3 && seq_enc.ids[1] == 5);
    const std::string nfkc_cmp = R"({
      "normalizer": {"type": "NFKC"},
      "pre_tokenizer": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "always"},
      "model": {"type": "Unigram", "unk_id": 2, "vocab": [
        ["<pad>",0],["</s>",0],["<unk>",0],["\u2581", -2.0],["1", -1.0],["\u2460", -1.0]
      ]}
    })";
    const Umt5UnigramTokenizer nfkc_tok(nfkc_cmp, 1, 0, 6);
    const auto nfkc_enc = nfkc_tok.encode("\xE2\x91\xA0", 4);
    REQUIRE(nfkc_enc.ids[0] == 3 && nfkc_enc.ids[1] == 4);

    // Compatibility spelling "＜spec＞" must NOT match normalized=false added_token "<spec>"
    // (id=7), whereas literal "<spec>" DOES match id=7 directly (no leading Metaspace).
    const std::string added_nfkc = R"({
      "normalizer": {"type": "NFKC"},
      "pre_tokenizer": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "always"},
      "added_tokens": [{"id": 7, "content": "<spec>", "special": true, "normalized": false}],
      "model": {"type": "Unigram", "unk_id": 2, "vocab": [
        ["<pad>",0],["</s>",0],["<unk>",0],["\u2581", -2.0],["<", -1.0],["spec", -1.0],[">", -1.0]
      ]}
    })";
    const Umt5UnigramTokenizer added_tok(added_nfkc, 1, 0, 8);
    const auto lit_enc = added_tok.encode("<spec>", 6);
    REQUIRE(lit_enc.ids[0] == 7 && lit_enc.ids[1] == 1);
    const auto fw_enc = added_tok.encode("\xEF\xBC\x9Cspec\xEF\xBC\x9E", 6);
    REQUIRE(fw_enc.ids[0] == 3 && fw_enc.ids[1] == 4 && fw_enc.ids[2] == 5 && fw_enc.ids[3] == 6 &&
            fw_enc.ids[4] == 1);

    // Compatibility spelling "＜pad＞" must NOT emit literal-only added_token "<pad>" (id=0) even
    // when "<pad>" also appears in the base vocabulary, while literal "<pad>" still emits id=0.
    const std::string both_tries_nfkc = R"({
      "normalizer": {"type": "NFKC"},
      "pre_tokenizer": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "always"},
      "added_tokens": [{"id": 0, "content": "<pad>", "special": true, "normalized": false}],
      "model": {"type": "Unigram", "unk_id": 2, "vocab": [
        ["<pad>", 0.0],["</s>", 0.0],["<unk>", 0.0],
        ["\u2581", -2.0],["<", -1.0],["pad", -1.0],[">", -1.0]
      ]}
    })";
    const Umt5UnigramTokenizer both_tok(both_tries_nfkc, 1, 0, 7);
    const auto lit_pad = both_tok.encode("<pad>", 8);
    REQUIRE(lit_pad.ids[0] == 0 && lit_pad.ids[1] == 1);
    const auto fw_pad = both_tok.encode("\xEF\xBC\x9Cpad\xEF\xBC\x9E", 8);
    REQUIRE(fw_pad.ids[0] == 3 && fw_pad.ids[1] == 4 && fw_pad.ids[2] == 5 && fw_pad.ids[3] == 6 &&
            fw_pad.ids[4] == 1);

    // Added token id aliasing a different base vocab piece must be rejected.
    const std::string alias_added = R"({
      "normalizer": {"type": "NFKC"},
      "pre_tokenizer": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "always"},
      "added_tokens": [{"id": 6, "content": "<spec>", "special": true, "normalized": false}],
      "model": {"type": "Unigram", "unk_id": 2, "vocab": [
        ["<pad>",0],["</s>",0],["<unk>",0],["\u2581", -2.0],["<", -1.0],["spec", -1.0],[">", -1.0]
      ]}
    })";
    REQUIRE_THROWS(Umt5UnigramTokenizer(alias_added, 1, 0, 7));
    const std::string seq_bad = R"({
      "normalizer": {"type": "Sequence", "normalizers": [
        {"type": "Replace", "pattern": {"Regex": "\\s+"}, "content": " "}
      ]},
      "pre_tokenizer": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "always"},
      "model": {"type": "Unigram", "unk_id": 2, "vocab": [["<pad>",0],["</s>",0],["<unk>",0]]}
    })";
    REQUIRE_THROWS(Umt5UnigramTokenizer(seq_bad, 1, 0, 3));
    const std::string bad_special_type = R"({
      "normalizer": {"type": "NFKC"},
      "pre_tokenizer": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "always"},
      "model": {"type": "Unigram", "unk_id": 2, "vocab": [["<pad>",0],["</s>",0],["<unk>",0]]},
      "added_tokens": [{"id": 1, "content": "</s>", "special": "yes"}]
    })";
    REQUIRE_THROWS(Umt5UnigramTokenizer(bad_special_type, 1, 0, 3));

    // Oversized prompt rejected
    std::string huge_prompt(Umt5UnigramTokenizer::kMaxPromptBytes + 1U, 'a');
    REQUIRE_THROWS(tok.encode(huge_prompt, 8));

    // Vocab size > vocab_limit rejected
    REQUIRE_THROWS(Umt5UnigramTokenizer(tok_json, 1, 0, 5));

    // Out-of-range added_token id rejected
    const std::string bad_added = R"({
      "normalizer": {"type": "NFKC"},
      "pre_tokenizer": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "always"},
      "model": {"type": "Unigram", "unk_id": 2, "vocab": [["<pad>",0],["</s>",0],["<unk>",0]]},
      "added_tokens": [{"id": 99, "content": "<x>", "special": true}]
    })";
    REQUIRE_THROWS(Umt5UnigramTokenizer(bad_added, 1, 0, 3));

    // 64-bit wrapping unk_id (4294967297 == 2^32 + 1) must be rejected before narrowing
    const std::string wrap_unk = R"({
      "normalizer": {"type": "NFKC"},
      "pre_tokenizer": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "always"},
      "model": {"type": "Unigram", "unk_id": 4294967297, "vocab": [["<pad>",0],["</s>",0],["<unk>",0]]}
    })";
    REQUIRE_THROWS(Umt5UnigramTokenizer(wrap_unk, 1, 0, 3));

    // 64-bit wrapping added_token id (4294967299 == 2^32 + 3, where id 3 is a valid added-only id)
    // must be rejected before narrowing rather than falling through to the base-vocab alias guard.
    const std::string wrap_added = R"({
      "normalizer": {"type": "NFKC"},
      "pre_tokenizer": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "always"},
      "model": {"type": "Unigram", "unk_id": 2, "vocab": [["<pad>",0],["</s>",0],["<unk>",0]]},
      "added_tokens": [{"id": 4294967299, "content": "<wrap>", "special": true}]
    })";
    REQUIRE_THROWS(Umt5UnigramTokenizer(wrap_added, 1, 0, 5));

    // Duplicate added_token id and duplicate content rejected (added-only IDs >= vocab_size so
    // each test reaches its target guard instead of failing the base-vocab alias check).
    const std::string dup_added_id = R"({
      "normalizer": {"type": "NFKC"},
      "pre_tokenizer": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "always"},
      "model": {"type": "Unigram", "unk_id": 2, "vocab": [["<pad>",0],["</s>",0],["<unk>",0]]},
      "added_tokens": [
        {"id": 3, "content": "<a1>", "special": true},
        {"id": 3, "content": "<a2>", "special": true}
      ]
    })";
    REQUIRE_THROWS(Umt5UnigramTokenizer(dup_added_id, 1, 0, 5));
    const std::string dup_added_content = R"({
      "normalizer": {"type": "NFKC"},
      "pre_tokenizer": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "always"},
      "model": {"type": "Unigram", "unk_id": 2, "vocab": [["<pad>",0],["</s>",0],["<unk>",0]]},
      "added_tokens": [
        {"id": 3, "content": "<dup>", "special": true},
        {"id": 4, "content": "<dup>", "special": true}
      ]
    })";
    REQUIRE_THROWS(Umt5UnigramTokenizer(dup_added_content, 1, 0, 5));
    const std::string long_added_content =
        std::string(R"({"normalizer":{"type":"NFKC"},"pre_tokenizer":{"type":"Metaspace",)") +
        R"("replacement":"\u2581","prepend_scheme":"always"},"model":{"type":"Unigram",)" +
        R"("unk_id":2,"vocab":[["<pad>",0],["</s>",0],["<unk>",0]]},"added_tokens":[)" +
        R"({"id":3,"content":")" +
        std::string(Umt5UnigramTokenizer::kMaxAddedTokenBytes + 1U, 'x') + R"(","special":true}]})";
    REQUIRE_THROWS(Umt5UnigramTokenizer(long_added_content, 1, 0, 5));

    // Special-token trie traversal must charge the shared per-request work budget
    const std::string prefix_added_json =
        std::string(R"({"normalizer":{"type":"NFKC"},"pre_tokenizer":{"type":"Metaspace",)") +
        R"("replacement":"\u2581","prepend_scheme":"always"},"model":{"type":"Unigram",)" +
        R"("unk_id":2,"vocab":[["<pad>",0],["</s>",0],["<unk>",0],["a",-1.0]]},"added_tokens":[)" +
        R"({"id":4,"content":")" +
        std::string(Umt5UnigramTokenizer::kMaxAddedTokenBytes - 1U, 'a') +
        R"(b","special":true}]})";
    Umt5UnigramTokenizer budget_tok(prefix_added_json, 1, 0, 5);
    const std::string adversarial_prompt(Umt5UnigramTokenizer::kMaxPromptBytes, 'a');
    REQUIRE_THROWS(budget_tok.encode(adversarial_prompt, 512));

    // Missing/null/Strip normalizer and missing/null pre_tokenizer rejected
    const std::string null_norm = R"({
      "normalizer": null,
      "pre_tokenizer": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "always"},
      "model": {"type": "Unigram", "unk_id": 2, "vocab": [["<pad>",0],["</s>",0],["<unk>",0]]}
    })";
    REQUIRE_THROWS(Umt5UnigramTokenizer(null_norm, 1, 0, 3));
    const std::string strip_norm = R"({
      "normalizer": {"type": "Strip"},
      "pre_tokenizer": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "always"},
      "model": {"type": "Unigram", "unk_id": 2, "vocab": [["<pad>",0],["</s>",0],["<unk>",0]]}
    })";
    REQUIRE_THROWS(Umt5UnigramTokenizer(strip_norm, 1, 0, 3));
    const std::string missing_pre = R"({
      "normalizer": {"type": "NFKC"},
      "model": {"type": "Unigram", "unk_id": 2, "vocab": [["<pad>",0],["</s>",0],["<unk>",0]]}
    })";
    REQUIRE_THROWS(Umt5UnigramTokenizer(missing_pre, 1, 0, 3));

    // Unsupported byte_fallback rejected
    const std::string bad_bf = R"({
      "normalizer": {"type": "NFKC"},
      "pre_tokenizer": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "always"},
      "model": {"type": "Unigram", "unk_id": 2, "byte_fallback": true, "vocab": [["<pad>",0],["</s>",0],["<unk>",0]]}
    })";
    REQUIRE_THROWS(Umt5UnigramTokenizer(bad_bf, 1, 0, 3));
    return 0;
}

int test_scheduler_and_rng() {
    RuntimeConfig cfg{};
    const auto sched = build_distill_schedule(8, cfg);
    REQUIRE(sched.sigmas.size() == 9U);
    REQUIRE(sched.timesteps.size() == 8U);
    REQUIRE(std::fabs(sched.sigmas[0] - 1.0F) < 1e-5F);
    REQUIRE(sched.sigmas[8] == 0.0F);
    for (std::size_t i = 0; i < 8U; ++i) {
        REQUIRE(sched.sigmas[i] > sched.sigmas[i + 1U]);
    }

    const auto s0 = lora_mix_scales(0, cfg);
    const auto s3 = lora_mix_scales(3, cfg);
    const auto s4 = lora_mix_scales(4, cfg);
    REQUIRE(s0.first == 1.0F && s0.second == 0.0F);
    REQUIRE(s3.first == 1.0F && s3.second == 0.0F);
    REQUIRE(s4.first == 0.0F && s4.second == 1.0F);

    // Verify cond latent frame 0 is untouched by apply_euler_flow_step.
    std::vector<float> latents(2 * 3 * 2 * 2, 1.0F);
    std::vector<float> pred(latents.size(), 2.0F);
    apply_euler_flow_step(latents, pred.data(), 2, 3, 2, 2, 0.8F, 0.5F);
    for (int c = 0; c < 2; ++c) {
        const std::size_t c_base = static_cast<std::size_t>(c) * 3U * 4U;
        for (int i = 0; i < 4; ++i) {
            REQUIRE(std::fabs(latents[c_base + static_cast<std::size_t>(i)] - 1.0F) < 1e-6F);
        }
        for (int i = 4; i < 12; ++i) {
            REQUIRE(std::fabs(latents[c_base + static_cast<std::size_t>(i)] - 1.6F) < 1e-5F);
        }
    }

    const auto r1 = torch_cpu_randn(32, 42ULL);
    const auto r2 = torch_cpu_randn(32, 42ULL);
    REQUIRE(r1 == r2);
    for (float v : r1) {
        REQUIRE(std::isfinite(v));
    }
    return 0;
}

int test_audio_and_image_frontends() {
    RuntimeConfig cfg{};
    cfg.num_frames = 9;
    cfg.num_latent_frames = 3;
    cfg.fps = 25.0F;
    cfg.audio_blocks = 2;
    cfg.audio_channels = 4;
    cfg.whisper_d_model = 4;

    std::vector<float> stereo(3200, 0.25F);
    const auto pcm = prepare_speech_pcm(stereo.data(), stereo.size(), 16000, 2, cfg);
    REQUIRE(pcm.size() >= static_cast<std::size_t>(16000));

    // Reject odd sample count for stereo audio
    std::vector<float> bad_stereo(3, 0.1F);
    REQUIRE_THROWS(prepare_speech_pcm(bad_stereo.data(), bad_stereo.size(), 16000, 2, cfg));

    // Reject NaN/Inf in raw audio BEFORE downmix
    std::vector<float> nan_stereo = {1.0F, std::numeric_limits<float>::quiet_NaN(), 0.0F, 0.0F};
    REQUIRE_THROWS(prepare_speech_pcm(nan_stereo.data(), nan_stereo.size(), 16000, 2, cfg));

    // Long audio is bounded to audio_process_duration without reading past the window
    std::vector<float> long_audio(480000, 0.1F);
    const auto bounded_pcm =
        prepare_speech_pcm(long_audio.data(), long_audio.size(), 48000, 1, cfg);
    const std::size_t expected_max =
        static_cast<std::size_t>(std::floor((9.0 / 25.0 + 1.0) * 16000.0));
    REQUIRE(bounded_pcm.size() >= expected_max && bounded_pcm.size() <= expected_max + 1U);

    // Reject absurd sample_rate and channel count
    std::vector<float> tiny_audio(128, 0.1F);
    REQUIRE_THROWS(prepare_speech_pcm(tiny_audio.data(), tiny_audio.size(), 1000000, 1, cfg));
    REQUIRE_THROWS(prepare_speech_pcm(tiny_audio.data(), tiny_audio.size(), 16000, 65, cfg));

    // Stereo large finite FP32 PCM (~3e38) must average in FP64 without overflowing to Inf
    std::vector<float> stereo_huge(320, 3.0e38F);
    const auto stereo_mono =
        prepare_speech_pcm(stereo_huge.data(), stereo_huge.size(), 16000, 2, cfg);
    REQUIRE(stereo_mono.size() >= 160U);
    for (std::size_t i = 0; i < 160U; ++i) {
        REQUIRE(std::isfinite(stereo_mono[i]));
        REQUIRE(stereo_mono[i] > 2.9e38F);
    }
    for (float s : stereo_mono) {
        REQUIRE(std::isfinite(s));
    }

    // Large finite FP32 PCM (~1e20) must not overflow power spectrum into Inf*0=NaN
    std::vector<float> large_pcm(160, 1e20F);
    std::vector<float> filters(9 * 4, 0.0F);
    filters[0] = 1.0F;
    const auto large_mel =
        extract_whisper_log_mel(large_pcm.data(), 160, filters.data(), 9, 4, 16, 20, 1, 160);
    for (float v : large_mel) {
        REQUIRE(std::isfinite(v));
    }

    // Verify align_corners=True linear interpolation
    std::vector<float> feats = {0.0F, 1.0F, 2.0F, 3.0F}; // in_len=4, blocks=1, d=1
    const auto interp = interpolate_audio_features(feats.data(), 4, 2, 1, 1);
    REQUIRE(std::fabs(interp[0] - 0.0F) < 1e-6F);
    REQUIRE(std::fabs(interp[1] - 3.0F) < 1e-6F);

    // Verify windowed audio inputs dimensions, exact per-frame ordering, and boundary clamping.
    // cfg: audio_window=5 (half_w=2), vae_scale_temporal=4, num_latent_frames=3 (n_noise=2,
    // seq_vf=8), audio_blocks=2, audio_channels=4 (elem_per_frame=8), total_video_frames=12.
    std::vector<float> full_emb(static_cast<std::size_t>(12 * 2 * 4), 0.0F);
    for (int f = 0; f < 12; ++f) {
        for (int k = 0; k < 8; ++k) {
            full_emb[static_cast<std::size_t>(f * 8 + k)] = static_cast<float>(f * 16 + k);
        }
    }
    const auto win = build_windowed_audio_inputs(full_emb.data(), 12, cfg);
    REQUIRE(win.first_frame_bf16.size() == static_cast<std::size_t>(5 * 2 * 4));
    REQUIRE(win.latter_frames_bf16.size() == static_cast<std::size_t>(2 * 8 * 2 * 4));
    // First-frame window (center=0, offsets [-2,-1,0,1,2]) clamps to frames [0, 0, 0, 1, 2].
    const int expected_first[5] = {0, 0, 0, 1, 2};
    for (int wi = 0; wi < 5; ++wi) {
        for (int k = 0; k < 8; ++k) {
            const float got =
                bf16_to_f32(win.first_frame_bf16[static_cast<std::size_t>(wi * 8 + k)]);
            const float want = static_cast<float>(expected_first[wi] * 16 + k);
            REQUIRE(std::fabs(got - want) < 1e-6F);
        }
    }
    // Latter latent lf=0 (base_f=1, vae_scale=4): frames [0, 0, 1, 2, 3, 4, 5, 6].
    // Latter latent lf=1 (base_f=5, vae_scale=4): frames [3, 4, 5, 6, 7, 8, 9, 10].
    const int expected_latter[2][8] = {
        {0, 0, 1, 2, 3, 4, 5, 6},
        {3, 4, 5, 6, 7, 8, 9, 10},
    };
    for (int lf = 0; lf < 2; ++lf) {
        for (int s = 0; s < 8; ++s) {
            for (int k = 0; k < 8; ++k) {
                const float got = bf16_to_f32(
                    win.latter_frames_bf16[static_cast<std::size_t>((lf * 8 + s) * 8 + k)]);
                const float want = static_cast<float>(expected_latter[lf][s] * 16 + k);
                REQUIRE(std::fabs(got - want) < 1e-6F);
            }
        }
    }
    // Also verify upper boundary clamp when total_video_frames == 9 (last latent extends past frame
    // 8).
    const auto win_clamped = build_windowed_audio_inputs(full_emb.data(), 9, cfg);
    const int expected_last_clamped[8] = {3, 4, 5, 6, 7, 8, 8, 8};
    for (int s = 0; s < 8; ++s) {
        const float got =
            bf16_to_f32(win_clamped.latter_frames_bf16[static_cast<std::size_t>((1 * 8 + s) * 8)]);
        const float want = static_cast<float>(expected_last_clamped[s] * 16);
        REQUIRE(std::fabs(got - want) < 1e-6F);
    }

    // Verify image preprocess + postprocess roundtrip on exact size
    std::vector<std::uint8_t> rgb(16 * 16 * 3, 128U);
    const auto chw = preprocess_conditioning_image(rgb.data(), 16, 16, 3, 16, 16);
    REQUIRE(chw.size() == 3U * 16U * 16U);
    std::vector<std::uint8_t> roundtrip(16 * 16 * 3, 0U);
    postprocess_video_frames(chw.data(), 1, 16, 16, roundtrip.data());
    REQUIRE(roundtrip[0] == 128U);
    return 0;
}

class FakeBadModule final : public trtmc::ITrtModule {
  public:
    explicit FakeBadModule(int* forward_counter) : forward_counter_(forward_counter) {}
    trtmc::TensorMap forward(const trtmc::TensorMap&) override {
        if (forward_counter_ != nullptr) {
            ++(*forward_counter_);
        }
        return {};
    }
    trtmc::DeviceTensorMap forward_device(const trtmc::DeviceTensorMap&) override { return {}; }
    void forward_device_async(const trtmc::DeviceTensorMap&) override {}
    void forward_async(const trtmc::TensorMap&) override {}
    void sync() override {}
    cudaStream_t stream() const override { return nullptr; }
    void enable_cuda_graph() override {}
    bool cuda_graph_active() const override { return false; }
    bool cuda_graph_captured() const override { return false; }
    std::int32_t profile_idx() const override { return 0; }
    bool has_input(const std::string& name) const override {
        return name == "hidden_states" || name == "attention_mask";
    }
    bool has_output(const std::string& name) const override { return name == "hidden_states_out"; }
    std::vector<std::int64_t> tensor_shape(const std::string& name) const override {
        if (name == "attention_mask")
            return {1, 1, 1, 4};
        if (name == "hidden_states_out")
            return {1, 4, 999}; // deliberately wrong output shape
        return {1, 4, 4};
    }
    trtmc::DType tensor_dtype(const std::string& name) const override {
        return (name == "attention_mask") ? trtmc::DType::kFloat32 : trtmc::DType::kBFloat16;
    }
    std::vector<std::int64_t> input_profile_shape(const std::string&, std::int32_t,
                                                  trtmc::ProfileShapeSelector) const override {
        return {};
    }
    std::int32_t optimization_profile_count() const override { return 1; }
    void* device_ptr(const std::string&) const override { return nullptr; }
    void bind_external(const std::string&, void*) override {}
    void bind_external(const std::string&, void*, const std::vector<std::int64_t>&) override {}
    std::int32_t input_rank(const std::string&) const override { return 3; }
    bool input_is_dynamic(const std::string&) const override { return false; }
    std::vector<trtmc::TensorInfo> input_info() const override {
        return {{"hidden_states", {1, 4, 4}, trtmc::DType::kBFloat16},
                {"attention_mask", {1, 1, 1, 4}, trtmc::DType::kFloat32}};
    }
    std::vector<trtmc::TensorInfo> output_info() const override {
        return {{"hidden_states_out", {1, 4, 999}, trtmc::DType::kBFloat16}};
    }
    void reset_execution_context() override {}
    void set_timing_label(std::string) override {}
    bool ok() const override { return true; }
    void keep_alive(std::shared_ptr<void>) override {}

  private:
    int* forward_counter_{nullptr};
};

class ScriptedModule final : public trtmc::ITrtModule {
  public:
    ScriptedModule(std::vector<trtmc::TensorInfo> inputs, std::vector<trtmc::TensorInfo> outputs,
                   int* forward_counter = nullptr, float fill_f32 = 0.0F,
                   std::string fill_only_output = "")
        : inputs_(std::move(inputs)), outputs_(std::move(outputs)),
          forward_counter_(forward_counter), fill_f32_(fill_f32),
          fill_only_output_(std::move(fill_only_output)) {}

    trtmc::TensorMap forward(const trtmc::TensorMap&) override {
        if (forward_counter_ != nullptr) {
            ++(*forward_counter_);
        }
        buffers_.clear();
        trtmc::TensorMap result;
        for (const auto& info : outputs_) {
            const float val =
                (fill_only_output_.empty() || info.name == fill_only_output_) ? fill_f32_ : 0.0F;
            std::size_t elems = 1U;
            for (auto d : info.shape) {
                elems *= static_cast<std::size_t>(d);
            }
            if (info.dtype == trtmc::DType::kFloat32) {
                std::vector<std::uint8_t> bytes(elems * sizeof(float), 0U);
                auto* ptr = reinterpret_cast<float*>(bytes.data());
                std::fill(ptr, ptr + elems, val);
                buffers_.push_back(std::move(bytes));
            } else if (info.dtype == trtmc::DType::kBFloat16) {
                std::vector<std::uint8_t> bytes(elems * sizeof(std::uint16_t), 0U);
                auto* ptr = reinterpret_cast<std::uint16_t*>(bytes.data());
                std::fill(ptr, ptr + elems, trtmc::longcat_video_avatar::f32_to_bf16(val));
                buffers_.push_back(std::move(bytes));
            } else {
                buffers_.emplace_back(elems * sizeof(std::uint16_t), 0U);
            }
            result[info.name] = trtmc::Tensor{buffers_.back().data(), info.shape, info.dtype};
        }
        return result;
    }
    trtmc::DeviceTensorMap forward_device(const trtmc::DeviceTensorMap&) override { return {}; }
    void forward_device_async(const trtmc::DeviceTensorMap&) override {}
    void forward_async(const trtmc::TensorMap&) override {}
    void sync() override {}
    cudaStream_t stream() const override { return nullptr; }
    void enable_cuda_graph() override {}
    bool cuda_graph_active() const override { return false; }
    bool cuda_graph_captured() const override { return false; }
    std::int32_t profile_idx() const override { return 0; }
    bool has_input(const std::string& name) const override {
        return find_info(inputs_, name) != nullptr;
    }
    bool has_output(const std::string& name) const override {
        return find_info(outputs_, name) != nullptr;
    }
    std::vector<std::int64_t> tensor_shape(const std::string& name) const override {
        if (const auto* p = find_info(inputs_, name))
            return p->shape;
        if (const auto* p = find_info(outputs_, name))
            return p->shape;
        return {};
    }
    trtmc::DType tensor_dtype(const std::string& name) const override {
        if (const auto* p = find_info(inputs_, name))
            return p->dtype;
        if (const auto* p = find_info(outputs_, name))
            return p->dtype;
        return trtmc::DType::kFloat32;
    }
    std::vector<std::int64_t> input_profile_shape(const std::string&, std::int32_t,
                                                  trtmc::ProfileShapeSelector) const override {
        return {};
    }
    std::int32_t optimization_profile_count() const override { return 1; }
    void* device_ptr(const std::string&) const override { return nullptr; }
    void bind_external(const std::string&, void*) override {}
    void bind_external(const std::string&, void*, const std::vector<std::int64_t>&) override {}
    std::int32_t input_rank(const std::string& name) const override {
        return static_cast<std::int32_t>(tensor_shape(name).size());
    }
    bool input_is_dynamic(const std::string&) const override { return false; }
    std::vector<trtmc::TensorInfo> input_info() const override { return inputs_; }
    std::vector<trtmc::TensorInfo> output_info() const override { return outputs_; }
    void reset_execution_context() override {}
    void set_timing_label(std::string) override {}
    bool ok() const override { return true; }
    void keep_alive(std::shared_ptr<void>) override {}

  private:
    static const trtmc::TensorInfo* find_info(const std::vector<trtmc::TensorInfo>& vec,
                                              const std::string& name) {
        for (const auto& it : vec) {
            if (it.name == name)
                return &it;
        }
        return nullptr;
    }

    std::vector<trtmc::TensorInfo> inputs_;
    std::vector<trtmc::TensorInfo> outputs_;
    int* forward_counter_{nullptr};
    float fill_f32_{0.0F};
    std::string fill_only_output_;
    std::vector<std::vector<std::uint8_t>> buffers_;
};

struct ScopedTempDir {
    std::filesystem::path dir;
    ScopedTempDir() {
        const auto base = std::filesystem::temp_directory_path();
        std::random_device rd;
        std::mt19937_64 rng((static_cast<std::uint64_t>(rd()) << 32U) ^
                            static_cast<std::uint64_t>(rd()));
        for (int attempt = 0; attempt < 64; ++attempt) {
            const auto candidate = base / ("trtmc_lva_host_" + std::to_string(rng()));
            std::error_code ec;
            if (std::filesystem::create_directory(candidate, ec) && !ec) {
                dir = candidate;
                return;
            }
        }
        throw std::runtime_error("Failed to create unique temporary test directory");
    }
    ~ScopedTempDir() {
        if (!dir.empty()) {
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
        }
    }
    ScopedTempDir(const ScopedTempDir&) = delete;
    ScopedTempDir& operator=(const ScopedTempDir&) = delete;
};

std::filesystem::path write_minimal_test_bundle(const std::filesystem::path& dir) {
    const auto path = dir / "preflight.bundle";
    // umt5.embed.bf16: vocab_size=3, d_model=4 -> 3 * 4 * 2 = 24 bytes
    const std::string header =
        R"({"format":1,"family":"longcat_video_avatar","task":"audio_image_text_to_video","backend":"trt","sections":{"umt5.embed.bf16":{"offset":0,"length":24}}})";
    static constexpr unsigned char kMagic[8] = {'B', 'U', 'N', 'D', 'L', 'E', '\x01', '\0'};
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(kMagic), 8);
    const std::uint64_t len = header.size();
    for (int shift = 0; shift < 64; shift += 8) {
        out.put(static_cast<char>((len >> shift) & 0xffU));
    }
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    std::vector<char> zeros(24, 0);
    out.write(zeros.data(), static_cast<std::streamsize>(zeros.size()));
    out.close();
    return path;
}

int test_pipeline_preflight() {
    const std::string tok_json = R"({
      "normalizer": {"type": "NFKC"},
      "pre_tokenizer": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "always"},
      "model": {"type": "Unigram", "unk_id": 2, "vocab": [["<pad>",0],["</s>",0],["<unk>",0]]}
    })";
    RuntimeConfig cfg{};
    cfg.height = 16;
    cfg.width = 16;
    cfg.h_lat = 8;
    cfg.w_lat = 8;
    cfg.num_frames = 5;
    cfg.num_latent_frames = 3;
    cfg.vae_z_dim = 4;
    cfg.vae_base_dim = 8;
    cfg.vae_dim_mult = {1, 1};
    cfg.vae_num_res_blocks = 1;
    cfg.vae_temperal_downsample = {true};
    cfg.vae_scale_temporal = 2;
    cfg.vae_scale_spatial = 2;
    const auto expected_caches = compute_vae_decoder_cache_shapes(cfg);
    cfg.vae_decoder_caches = static_cast<std::int32_t>(expected_caches.size());
    cfg.max_sequence_length = 4;
    cfg.umt5_vocab_size = 3;
    cfg.umt5_d_model = 4;
    cfg.umt5_chunks = 1;
    cfg.whisper_d_model = 4;
    cfg.whisper_num_mel_bins = 4;
    cfg.whisper_max_source_positions = 4;
    cfg.whisper_sampling_rate = 160;
    cfg.whisper_n_fft = 16;
    cfg.whisper_hop_length = 20;
    cfg.whisper_chunk_length_s = 1;
    cfg.audio_window = 5;
    cfg.audio_blocks = 5;
    cfg.audio_channels = 4;
    cfg.audio_context_tokens = 2;
    cfg.audio_output_dim = 4;
    cfg.dit_hidden_size = 4;
    cfg.dit_adaln_tembed_dim = 4;
    cfg.dit_chunks = 1;
    cfg.default_num_steps = 1;
    cfg.distill_mix_steps = 1;

    ScopedTempDir tmp_dir;
    const auto bundle_path = write_minimal_test_bundle(tmp_dir.dir);
    int loader_calls = 0;
    int bad_forward_calls = 0;
    ModuleLoader counting_loader = [&](const std::string&) -> std::unique_ptr<trtmc::ITrtModule> {
        ++loader_calls;
        return std::make_unique<FakeBadModule>(&bad_forward_calls);
    };
    std::vector<float> mel_filters(
        static_cast<std::size_t>((cfg.whisper_n_fft / 2 + 1) * cfg.whisper_num_mel_bins), 0.1F);
    LongCatVideoAvatarPipeline pipe(counting_loader, trtmc::BundleReader(bundle_path.string()),
                                    Umt5UnigramTokenizer(tok_json, 1, 0, 3), mel_filters, cfg);

    // 1. Bad replay latent length rejected BEFORE loader_ is invoked
    std::vector<std::uint8_t> img(16 * 16 * 3, 128U);
    std::vector<float> audio(160, 0.1F);
    std::vector<float> bad_latents(3, 0.0F);
    trtmc::internal::AudioImageTextToVideoRequest req{};
    req.prompt = "hi";
    req.initial_image = {img.data(), img.size(), 16U, 16U, 3U, trtmc::internal::ImageFormat::UInt8};
    req.audio = {{audio.data(), audio.size()}, 160U, 1U};
    req.initial_latents = {bad_latents.data(), bad_latents.size()};
    REQUIRE_THROWS(pipe.run(req, {}));
    REQUIRE(loader_calls == 0);

    // 2. Non-finite replay latent rejected BEFORE loader_ is invoked
    std::vector<float> nan_latents(static_cast<std::size_t>(4 * 3 * 8 * 8), 0.0F);
    nan_latents[0] = std::numeric_limits<float>::quiet_NaN();
    req.initial_latents = {nan_latents.data(), nan_latents.size()};
    REQUIRE_THROWS(pipe.run(req, {}));
    REQUIRE(loader_calls == 0);

    // 3. Non-finite Float32 conditioning image rejected BEFORE loader_ is invoked
    std::vector<float> f32_img(16 * 16 * 3, 0.5F);
    f32_img[5] = std::numeric_limits<float>::infinity();
    req.initial_image = {f32_img.data(),
                         f32_img.size() * sizeof(float),
                         16U,
                         16U,
                         3U,
                         trtmc::internal::ImageFormat::Float32};
    req.initial_latents = {};
    REQUIRE_THROWS(pipe.run(req, {}));
    REQUIRE(loader_calls == 0);

    // 4. Valid request reaches loader_, validate_module_io rejects mismatched output shape BEFORE
    // forward()
    req.initial_image = {img.data(), img.size(), 16U, 16U, 3U, trtmc::internal::ImageFormat::UInt8};
    std::string shape_err;
    try {
        (void)pipe.run(req, {});
    } catch (const std::exception& ex) {
        shape_err = ex.what();
    }
    REQUIRE(shape_err.find("hidden_states_out") != std::string::npos);
    REQUIRE(shape_err.find("shape mismatch") != std::string::npos);
    REQUIRE(loader_calls == 1);
    REQUIRE(bad_forward_calls == 0);

    // 5. Decoder cache topology mismatch rejected BEFORE allocation / forward(), and non-finite
    // decoder pixel output rejected with explicit diagnostic.
    auto make_full_loader = [&](std::vector<std::int64_t> first_cache0_shape,
                                std::vector<std::int64_t> step_cache0_shape, float dec_fill,
                                int* dec_forwards) -> ModuleLoader {
        return [cfg, expected_caches, first_cache0_shape, step_cache0_shape, dec_fill,
                dec_forwards](const std::string& plan) -> std::unique_ptr<trtmc::ITrtModule> {
            using TI = trtmc::TensorInfo;
            const auto bf16 = trtmc::DType::kBFloat16;
            const auto f32 = trtmc::DType::kFloat32;
            const std::int64_t tok_count = static_cast<std::int64_t>(cfg.num_latent_frames) *
                                           (cfg.h_lat / 2) * (cfg.w_lat / 2);
            if (plan == "umt5.chunk.0.plan") {
                return std::make_unique<ScriptedModule>(
                    std::vector<TI>{{"hidden_states", {1, 4, 4}, bf16},
                                    {"attention_mask", {1, 1, 1, 4}, f32}},
                    std::vector<TI>{{"hidden_states_out", {1, 4, 4}, bf16}});
            }
            if (plan == "whisper.encoder.plan") {
                return std::make_unique<ScriptedModule>(
                    std::vector<TI>{{"mel_features", {1, 4, 8}, trtmc::DType::kFloat16}},
                    std::vector<TI>{{"audio_features", {1, 4, 5, 4}, f32}});
            }
            if (plan == "vae.encoder.plan") {
                return std::make_unique<ScriptedModule>(
                    std::vector<TI>{{"image", {1, 3, 1, 16, 16}, f32}},
                    std::vector<TI>{{"cond_latent", {1, 4, 1, 8, 8}, f32}});
            }
            if (plan == "dit.cond.plan") {
                const std::int64_t latter_win =
                    static_cast<std::int64_t>(cfg.audio_window + cfg.vae_scale_temporal - 1);
                return std::make_unique<ScriptedModule>(
                    std::vector<TI>{
                        {"prompt_embeds", {1, 4, 4}, bf16},
                        {"prompt_attention_mask", {1, 4}, f32},
                        {"audio_first", {1, 1, cfg.audio_window, 5, 4}, bf16},
                        {"audio_latter", {1, cfg.num_latent_frames - 1, latter_win, 5, 4}, bf16},
                    },
                    std::vector<TI>{
                        {"y_proj", {1, 4, 4}, bf16},
                        {"audio_hidden",
                         {cfg.num_latent_frames - 1, cfg.audio_context_tokens, 4},
                         bf16},
                    });
            }
            if (plan == "dit.in.plan") {
                return std::make_unique<ScriptedModule>(
                    std::vector<TI>{
                        {"hidden_states", {1, 4, 3, 8, 8}, bf16},
                        {"timestep", {1, 3}, f32},
                    },
                    std::vector<TI>{
                        {"x", {1, tok_count, 4}, bf16},
                        {"t_emb", {1, 3, 4}, f32},
                    });
            }
            if (plan == "dit.chunk.0.plan") {
                return std::make_unique<ScriptedModule>(
                    std::vector<TI>{
                        {"x", {1, tok_count, 4}, bf16},
                        {"y", {1, 4, 4}, bf16},
                        {"t_emb", {1, 3, 4}, f32},
                        {"audio_hidden",
                         {cfg.num_latent_frames - 1, cfg.audio_context_tokens, 4},
                         bf16},
                        {"lora_a_scale", {1}, f32},
                        {"lora_b_scale", {1}, f32},
                    },
                    std::vector<TI>{{"x_out", {1, tok_count, 4}, bf16}});
            }
            if (plan == "dit.out.plan") {
                return std::make_unique<ScriptedModule>(
                    std::vector<TI>{{"x", {1, tok_count, 4}, bf16}, {"t_emb", {1, 3, 4}, f32}},
                    std::vector<TI>{{"noise_pred", {1, 4, 3, 8, 8}, f32}});
            }
            if (plan == "vae.decoder.first.plan") {
                std::vector<TI> ins = {{"latent_frame", {1, 4, 1, 8, 8}, f32}};
                std::vector<TI> outs = {{"video_frame", {1, 3, 1, 16, 16}, f32}};
                for (std::size_t i = 0; i < expected_caches.size(); ++i) {
                    const auto& sh = (i == 0U) ? first_cache0_shape : expected_caches[i];
                    ins.push_back({"cache_" + std::to_string(i), sh, f32});
                    outs.push_back({"cache_out_" + std::to_string(i), sh, f32});
                }
                return std::make_unique<ScriptedModule>(std::move(ins), std::move(outs),
                                                        dec_forwards, dec_fill);
            }
            if (plan == "vae.decoder.step.plan") {
                std::vector<TI> ins = {{"latent_frame", {1, 4, 1, 8, 8}, f32}};
                std::vector<TI> outs = {{"video_frame", {1, 3, 2, 16, 16}, f32}};
                for (std::size_t i = 0; i < expected_caches.size(); ++i) {
                    const auto& sh = (i == 0U) ? step_cache0_shape : expected_caches[i];
                    ins.push_back({"cache_" + std::to_string(i), sh, f32});
                    outs.push_back({"cache_out_" + std::to_string(i), sh, f32});
                }
                return std::make_unique<ScriptedModule>(std::move(ins), std::move(outs),
                                                        dec_forwards, dec_fill);
            }
            throw std::runtime_error("Unexpected plan name: " + plan);
        };
    };

    // 5a. Both first & step plans agree on a plausible but topology-wrong cache shape -> rejected
    // before either plan runs.
    int dec_forwards_topo = 0;
    LongCatVideoAvatarPipeline pipe_bad_topo(
        make_full_loader({1, 8, 2, 8, 8}, {1, 8, 2, 8, 8}, 0.0F, &dec_forwards_topo),
        trtmc::BundleReader(bundle_path.string()), Umt5UnigramTokenizer(tok_json, 1, 0, 3),
        mel_filters, cfg);
    std::string topo_err;
    try {
        (void)pipe_bad_topo.run(req, {});
    } catch (const std::exception& ex) {
        topo_err = ex.what();
    }
    REQUIRE(topo_err.find("cache_0") != std::string::npos);
    REQUIRE(topo_err.find("invalid cache shape") != std::string::npos);
    REQUIRE(dec_forwards_topo == 0);

    // 5b. Cross-plan cache disagreement rejected before either plan runs.
    int dec_forwards_mismatch = 0;
    LongCatVideoAvatarPipeline pipe_bad_cache(
        make_full_loader(expected_caches[0], {1, 8, 2, 8, 8}, 0.0F, &dec_forwards_mismatch),
        trtmc::BundleReader(bundle_path.string()), Umt5UnigramTokenizer(tok_json, 1, 0, 3),
        mel_filters, cfg);
    std::string cache_err;
    try {
        (void)pipe_bad_cache.run(req, {});
    } catch (const std::exception& ex) {
        cache_err = ex.what();
    }
    REQUIRE(cache_err.find("cache_0") != std::string::npos);
    REQUIRE(cache_err.find("disagree on cache shape") != std::string::npos);
    REQUIRE(dec_forwards_mismatch == 0);

    int dec_forwards_nan = 0;
    LongCatVideoAvatarPipeline pipe_nan_dec(
        make_full_loader(expected_caches[0], expected_caches[0],
                         std::numeric_limits<float>::quiet_NaN(), &dec_forwards_nan),
        trtmc::BundleReader(bundle_path.string()), Umt5UnigramTokenizer(tok_json, 1, 0, 3),
        mel_filters, cfg);
    std::string nan_err;
    try {
        (void)pipe_nan_dec.run(req, {});
    } catch (const std::exception& ex) {
        nan_err = ex.what();
    }
    REQUIRE(nan_err.find("non-finite") != std::string::npos);
    REQUIRE(dec_forwards_nan == 1);

    int dec_forwards_inf = 0;
    LongCatVideoAvatarPipeline pipe_inf_dec(
        make_full_loader(expected_caches[0], expected_caches[0],
                         std::numeric_limits<float>::infinity(), &dec_forwards_inf),
        trtmc::BundleReader(bundle_path.string()), Umt5UnigramTokenizer(tok_json, 1, 0, 3),
        mel_filters, cfg);
    std::string inf_err;
    try {
        (void)pipe_inf_dec.run(req, {});
    } catch (const std::exception& ex) {
        inf_err = ex.what();
    }
    REQUIRE(inf_err.find("non-finite") != std::string::npos);
    REQUIRE(dec_forwards_inf == 1);

    // 6. Whisper chunk loop stops early once target_enc_frames is filled (does not process excess
    // chunks). With fps=2, num_frames=5, sr=160, hop=8, max_source_positions=10:
    // prepare_speech_pcm keeps (5/2 + 1.0) * 160 = 560 samples = 4 chunks of 160 samples;
    // target_enc_frames = max(5, floor(3.5 * 2)) * 2 = 14, so chunk loop stops after 2 chunks.
    RuntimeConfig cap_cfg = cfg;
    cap_cfg.fps = 2;
    cap_cfg.whisper_hop_length = 8;
    cap_cfg.whisper_max_source_positions = 10;
    int whisper_calls = 0;
    LongCatVideoAvatarPipeline pipe_whisper_cap(
        [&](const std::string& plan) -> std::unique_ptr<trtmc::ITrtModule> {
            using TI = trtmc::TensorInfo;
            const auto f16 = trtmc::DType::kFloat16;
            const auto f32 = trtmc::DType::kFloat32;
            if (plan == "whisper.encoder.plan") {
                return std::make_unique<ScriptedModule>(
                    std::vector<TI>{{"mel_features", {1, 4, 20}, f16}},
                    std::vector<TI>{{"audio_features", {1, 10, 5, 4}, f32}}, &whisper_calls);
            }
            return make_full_loader(expected_caches[0], expected_caches[0], 0.0F, nullptr)(plan);
        },
        trtmc::BundleReader(bundle_path.string()), Umt5UnigramTokenizer(tok_json, 1, 0, 3),
        mel_filters, cap_cfg);
    trtmc::internal::AudioImageTextToVideoRequest long_req = req;
    std::vector<float> long_audio(800, 0.01F);
    long_req.audio = {{long_audio.data(), long_audio.size()}, 160U, 1U};
    const auto long_out = pipe_whisper_cap.run(long_req, {});
    REQUIRE(long_out.frames.num_frames == 5U);
    REQUIRE(whisper_calls == 2);

    // 7. Non-finite Whisper encoder feature rejected before interpolation / DiT, and malformed
    // conditioning image dimensions/channels rejected before allocation.
    trtmc::internal::AudioImageTextToVideoRequest bad_img_req = req;
    bad_img_req.initial_image.channels = 5U;
    REQUIRE_THROWS(pipe_whisper_cap.run(bad_img_req, {}));
    bad_img_req.initial_image.channels = 3U;
    bad_img_req.initial_image.width = 100000U;
    bad_img_req.initial_image.height = 100000U;
    REQUIRE_THROWS(pipe_whisper_cap.run(bad_img_req, {}));

    LongCatVideoAvatarPipeline pipe_inf_whisper(
        [&](const std::string& plan) -> std::unique_ptr<trtmc::ITrtModule> {
            using TI = trtmc::TensorInfo;
            const auto f16 = trtmc::DType::kFloat16;
            const auto f32 = trtmc::DType::kFloat32;
            if (plan == "whisper.encoder.plan") {
                return std::make_unique<ScriptedModule>(
                    std::vector<TI>{{"mel_features", {1, 4, 8}, f16}},
                    std::vector<TI>{{"audio_features", {1, 4, 5, 4}, f32}}, nullptr,
                    std::numeric_limits<float>::infinity());
            }
            return make_full_loader(expected_caches[0], expected_caches[0], 0.0F, nullptr)(plan);
        },
        trtmc::BundleReader(bundle_path.string()), Umt5UnigramTokenizer(tok_json, 1, 0, 3),
        mel_filters, cfg);
    std::string wh_err;
    try {
        (void)pipe_inf_whisper.run(req, {});
    } catch (const std::exception& ex) {
        wh_err = ex.what();
    }
    REQUIRE(wh_err.find("non-finite") != std::string::npos);

    // 9. num_steps=1000 collapses BF16 timesteps and is rejected BEFORE loader_ is invoked
    loader_calls = 0;
    const std::string steps_key = "num_steps";
    const trtmc::internal::ConfigEntry bad_steps_entry{
        steps_key, trtmc::internal::ConfigValue{static_cast<std::int64_t>(1000)}};
    std::string steps_err;
    try {
        (void)pipe.run(req, {&bad_steps_entry, 1});
    } catch (const std::invalid_argument& ex) {
        steps_err = ex.what();
    }
    REQUIRE(loader_calls == 0);
    REQUIRE(steps_err.find("BF16 timesteps") != std::string::npos);

    // 10. Non-finite DiT noise_pred throws BEFORE next DiT step or VAE decode is reached
    int dit_out_calls = 0;
    int vae_dec_calls = 0;
    cfg.default_num_steps = 2;
    const std::int64_t tok_count = static_cast<std::int64_t>(cfg.num_latent_frames) *
                                   (cfg.h_lat / cfg.dit_patch_size[1]) *
                                   (cfg.w_lat / cfg.dit_patch_size[2]);
    LongCatVideoAvatarPipeline pipe_nan_dit(
        [&](const std::string& plan) -> std::unique_ptr<trtmc::ITrtModule> {
            using TI = trtmc::TensorInfo;
            const auto f32 = trtmc::DType::kFloat32;
            const auto bf16 = trtmc::DType::kBFloat16;
            if (plan == "dit.out.plan") {
                return std::make_unique<ScriptedModule>(
                    std::vector<TI>{{"x", {1, tok_count, 4}, bf16}, {"t_emb", {1, 3, 4}, f32}},
                    std::vector<TI>{{"noise_pred", {1, 4, 3, 8, 8}, f32}}, &dit_out_calls,
                    std::numeric_limits<float>::quiet_NaN());
            }
            if (plan == "vae.decoder.first.plan") {
                std::vector<TI> ins = {{"latent_frame", {1, 4, 1, 8, 8}, f32}};
                std::vector<TI> outs = {{"video_frame", {1, 3, 1, 16, 16}, f32}};
                for (std::size_t i = 0; i < expected_caches.size(); ++i) {
                    ins.push_back({"cache_" + std::to_string(i), expected_caches[i], f32});
                    outs.push_back({"cache_out_" + std::to_string(i), expected_caches[i], f32});
                }
                return std::make_unique<ScriptedModule>(std::move(ins), std::move(outs),
                                                        &vae_dec_calls);
            }
            return make_full_loader(expected_caches[0], expected_caches[0], 0.0F, nullptr)(plan);
        },
        trtmc::BundleReader(bundle_path.string()), Umt5UnigramTokenizer(tok_json, 1, 0, 3),
        mel_filters, cfg);
    std::string dit_err;
    try {
        (void)pipe_nan_dit.run(req, {});
    } catch (const std::runtime_error& ex) {
        dit_err = ex.what();
    }
    REQUIRE(dit_err.find("non-finite") != std::string::npos);
    REQUIRE(dit_out_calls == 1);
    REQUIRE(vae_dec_calls == 0);
    cfg.default_num_steps = 1;

    // 11. Non-finite / BF16-overflowing VAE encoder latent throws BEFORE dit.in.plan is called
    for (const float bad_val : {std::numeric_limits<float>::quiet_NaN(), 3.40e38F}) {
        int dit_in_calls = 0;
        LongCatVideoAvatarPipeline pipe_bad_vae(
            [&](const std::string& plan) -> std::unique_ptr<trtmc::ITrtModule> {
                using TI = trtmc::TensorInfo;
                const auto f32 = trtmc::DType::kFloat32;
                const auto bf16 = trtmc::DType::kBFloat16;
                if (plan == "vae.encoder.plan") {
                    return std::make_unique<ScriptedModule>(
                        std::vector<TI>{{"image", {1, 3, 1, 16, 16}, f32}},
                        std::vector<TI>{{"cond_latent", {1, 4, 1, 8, 8}, f32}}, nullptr, bad_val);
                }
                if (plan == "dit.in.plan") {
                    return std::make_unique<ScriptedModule>(
                        std::vector<TI>{{"hidden_states", {1, 4, 3, 8, 8}, bf16},
                                        {"timestep", {1, 3}, f32}},
                        std::vector<TI>{{"x", {1, tok_count, 4}, bf16}, {"t_emb", {1, 3, 4}, f32}},
                        &dit_in_calls);
                }
                return make_full_loader(expected_caches[0], expected_caches[0], 0.0F,
                                        nullptr)(plan);
            },
            trtmc::BundleReader(bundle_path.string()), Umt5UnigramTokenizer(tok_json, 1, 0, 3),
            mel_filters, cfg);
        std::string vae_err;
        try {
            (void)pipe_bad_vae.run(req, {});
        } catch (const std::runtime_error& ex) {
            vae_err = ex.what();
        }
        REQUIRE(vae_err.find("non-finite") != std::string::npos);
        REQUIRE(dit_in_calls == 0);
    }

    // 11b. Non-finite BF16 output `x` (with finite FP32 `t_emb`) from dit.in.plan throws BEFORE
    // dit.chunk.0.plan
    {
        int block0_calls = 0;
        LongCatVideoAvatarPipeline pipe_nan_bf16(
            [&](const std::string& plan) -> std::unique_ptr<trtmc::ITrtModule> {
                using TI = trtmc::TensorInfo;
                const auto f32 = trtmc::DType::kFloat32;
                const auto bf16 = trtmc::DType::kBFloat16;
                if (plan == "dit.in.plan") {
                    return std::make_unique<ScriptedModule>(
                        std::vector<TI>{{"hidden_states", {1, 4, 3, 8, 8}, bf16},
                                        {"timestep", {1, 3}, f32}},
                        std::vector<TI>{{"x", {1, tok_count, 4}, bf16}, {"t_emb", {1, 3, 4}, f32}},
                        nullptr, std::numeric_limits<float>::quiet_NaN(), "x");
                }
                if (plan == "dit.chunk.0.plan") {
                    auto base = make_full_loader(expected_caches[0], expected_caches[0], 0.0F,
                                                 nullptr)(plan);
                    return std::make_unique<ScriptedModule>(base->input_info(), base->output_info(),
                                                            &block0_calls);
                }
                return make_full_loader(expected_caches[0], expected_caches[0], 0.0F,
                                        nullptr)(plan);
            },
            trtmc::BundleReader(bundle_path.string()), Umt5UnigramTokenizer(tok_json, 1, 0, 3),
            mel_filters, cfg);
        std::string bf16_err;
        try {
            (void)pipe_nan_bf16.run(req, {});
        } catch (const std::runtime_error& ex) {
            bf16_err = ex.what();
        }
        REQUIRE(bf16_err.find("BF16") != std::string::npos);
        REQUIRE(bf16_err.find("non-finite") != std::string::npos);
        REQUIRE(bf16_err.find(": x") != std::string::npos);
        REQUIRE(block0_calls == 0);
    }

    // 11b. Non-finite FP32 t_emb from dit.in.plan is rejected BEFORE dit.chunk.0.plan runs.
    {
        int chunk0_calls = 0;
        LongCatVideoAvatarPipeline pipe_nan_temb(
            [&](const std::string& plan) -> std::unique_ptr<trtmc::ITrtModule> {
                if (plan == "dit.in.plan") {
                    auto base = make_full_loader(expected_caches[0], expected_caches[0], 0.0F,
                                                 nullptr)(plan);
                    return std::make_unique<ScriptedModule>(
                        base->input_info(), base->output_info(), nullptr,
                        std::numeric_limits<float>::quiet_NaN(), "t_emb");
                }
                if (plan == "dit.chunk.0.plan") {
                    auto base = make_full_loader(expected_caches[0], expected_caches[0], 0.0F,
                                                 nullptr)(plan);
                    return std::make_unique<ScriptedModule>(base->input_info(), base->output_info(),
                                                            &chunk0_calls);
                }
                return make_full_loader(expected_caches[0], expected_caches[0], 0.0F,
                                        nullptr)(plan);
            },
            trtmc::BundleReader(bundle_path.string()), Umt5UnigramTokenizer(tok_json, 1, 0, 3),
            mel_filters, cfg);
        std::string temb_err;
        try {
            (void)pipe_nan_temb.run(req, {});
        } catch (const std::runtime_error& ex) {
            temb_err = ex.what();
        }
        REQUIRE(temb_err.find("non-finite") != std::string::npos);
        REQUIRE(chunk0_calls == 0);
    }

    // 11c. Decoded image exceeding 16 Mi-pixel budget is rejected before byte_size / Float32 read.
    {
        std::uint8_t dummy = 0U;
        auto req_huge_img = req;
        req_huge_img.initial_image = trtmc::internal::ImageView{
            &dummy, sizeof(dummy), 4097U, 4097U, 4U, trtmc::internal::ImageFormat::Float32,
        };
        std::string pixel_err;
        try {
            (void)pipe.run(req_huge_img, {});
        } catch (const std::invalid_argument& ex) {
            pixel_err = ex.what();
        }
        REQUIRE(pixel_err.find("pixel budget") != std::string::npos);
    }

    // 12. validate_all_plans() rejects wrong plan binding at load time before run()
    LongCatVideoAvatarPipeline pipe_bad_binding(
        [&](const std::string& plan) -> std::unique_ptr<trtmc::ITrtModule> {
            using TI = trtmc::TensorInfo;
            const auto bf16 = trtmc::DType::kBFloat16;
            const auto f32 = trtmc::DType::kFloat32;
            if (plan == "dit.out.plan") {
                return std::make_unique<ScriptedModule>(
                    std::vector<TI>{{"x", {1, tok_count, 4}, bf16}, {"t_emb", {1, 3, 4}, f32}},
                    std::vector<TI>{{"wrong_output_name", {1, 4, 3, 8, 8}, f32}});
            }
            return make_full_loader(expected_caches[0], expected_caches[0], 0.0F, nullptr)(plan);
        },
        trtmc::BundleReader(bundle_path.string()), Umt5UnigramTokenizer(tok_json, 1, 0, 3),
        mel_filters, cfg);
    REQUIRE_THROWS(pipe_bad_binding.validate_all_plans());

    // 12. Valid plans pass validate_all_plans() cleanly
    LongCatVideoAvatarPipeline pipe_valid_plans(
        make_full_loader(expected_caches[0], expected_caches[0], 0.0F, nullptr),
        trtmc::BundleReader(bundle_path.string()), Umt5UnigramTokenizer(tok_json, 1, 0, 3),
        mel_filters, cfg);
    pipe_valid_plans.validate_all_plans();
    return 0;
}

int test_review_regressions() {
    // Anti-aliased downsampler: 12 kHz tone at 48 kHz (above 8 kHz Nyquist of 16 kHz) is
    // strongly attenuated, while a 1 kHz in-band tone passes cleanly.
    RuntimeConfig cfg{};
    cfg.num_frames = 5;
    cfg.fps = 25.0F;
    cfg.whisper_sampling_rate = 16000;
    const std::size_t n48 = 48000U / 5U; // 0.2 s at 48 kHz
    std::vector<float> hi_tone(n48);
    std::vector<float> lo_tone(n48);
    constexpr double kTwoPi = 6.28318530717958647692;
    for (std::size_t i = 0; i < n48; ++i) {
        const double t = static_cast<double>(i) / 48000.0;
        hi_tone[i] = static_cast<float>(std::sin(kTwoPi * 12000.0 * t));
        lo_tone[i] = static_cast<float>(std::sin(kTwoPi * 1000.0 * t));
    }
    const auto hi_out = prepare_speech_pcm(hi_tone.data(), hi_tone.size(), 48000, 1, cfg);
    const auto lo_out = prepare_speech_pcm(lo_tone.data(), lo_tone.size(), 48000, 1, cfg);
    auto interior_rms = [](const std::vector<float>& v) {
        double sum = 0.0;
        const std::size_t lo = 100U;
        const std::size_t hi = std::min<std::size_t>(v.size() - 100U, 3000U);
        for (std::size_t i = lo; i < hi; ++i) {
            sum += static_cast<double>(v[i]) * static_cast<double>(v[i]);
        }
        return std::sqrt(sum / static_cast<double>(hi - lo));
    };
    REQUIRE(interior_rms(hi_out) < 0.03);
    REQUIRE(interior_rms(lo_out) > 0.65);

    // Asymmetric 37x25 -> 11x13 center-crop antialiased bilinear resize matches Pillow
    // Image.Resampling.BILINEAR (with uint8 horizontal intermediate quantization) pixel-for-pixel.
    {
        constexpr int kSrcW = 37;
        constexpr int kSrcH = 25;
        constexpr int kDstW = 11;
        constexpr int kDstH = 13;
        std::vector<std::uint8_t> src(static_cast<std::size_t>(kSrcW * kSrcH * 3), 0U);
        for (int y = 0; y < kSrcH; ++y) {
            for (int x = 0; x < kSrcW; ++x) {
                const std::size_t idx = static_cast<std::size_t>(y * kSrcW + x) * 3U;
                src[idx + 0U] = ((x * 3 + y * 5) % 2 == 0) ? 255U : 0U;
                src[idx + 1U] = static_cast<std::uint8_t>((x * 7 + y * 11) % 256);
                src[idx + 2U] = (x % 3 == 0) ? 255U : 30U;
            }
        }
        const auto resized =
            preprocess_conditioning_image(src.data(), kSrcW, kSrcH, 3, kDstW, kDstH);
        REQUIRE(resized.size() == static_cast<std::size_t>(3 * kDstW * kDstH));
        // Reference RGB pixels generated with Pillow Image.Resampling.BILINEAR + center crop.
        constexpr std::uint8_t kPillowRef[13 * 11 * 3] = {
            128, 65,  102, 128, 78,  83,  128, 92,  136, 128, 106, 92,  128, 119, 83,  128, 133,
            144, 128, 147, 83,  128, 160, 92,  128, 174, 136, 128, 188, 83,  128, 201, 102, 128,
            84,  102, 128, 97,  83,  128, 111, 136, 128, 125, 92,  128, 138, 83,  128, 152, 144,
            128, 166, 83,  128, 179, 92,  128, 193, 136, 128, 207, 83,  128, 220, 102, 128, 105,
            102, 128, 118, 83,  128, 132, 136, 128, 146, 92,  128, 159, 83,  128, 173, 144, 128,
            187, 83,  128, 200, 92,  128, 214, 136, 128, 228, 83,  128, 216, 102, 128, 126, 102,
            128, 139, 83,  128, 153, 136, 128, 167, 92,  128, 180, 83,  128, 194, 144, 128, 208,
            83,  128, 221, 92,  128, 228, 136, 128, 186, 83,  128, 90,  102, 128, 147, 102, 128,
            160, 83,  128, 174, 136, 128, 188, 92,  128, 201, 83,  128, 215, 144, 128, 228, 83,
            128, 221, 92,  128, 95,  136, 128, 33,  83,  128, 27,  102, 128, 168, 102, 128, 181,
            83,  128, 195, 136, 128, 209, 92,  128, 222, 83,  128, 236, 144, 128, 169, 83,  128,
            55,  92,  128, 23,  136, 128, 35,  83,  128, 48,  102, 128, 190, 102, 128, 203, 83,
            128, 217, 136, 128, 231, 92,  128, 228, 83,  128, 97,  144, 128, 32,  83,  128, 29,
            92,  128, 43,  136, 128, 57,  83,  128, 70,  102, 128, 212, 102, 128, 225, 83,  128,
            220, 136, 128, 156, 92,  128, 61,  83,  128, 24,  144, 128, 38,  83,  128, 51,  92,
            128, 65,  136, 128, 79,  83,  128, 92,  102, 128, 230, 102, 128, 198, 83,  128, 85,
            136, 128, 21,  92,  128, 31,  83,  128, 45,  144, 128, 59,  83,  128, 72,  92,  128,
            86,  136, 128, 100, 83,  128, 113, 102, 128, 157, 102, 128, 37,  83,  128, 27,  136,
            128, 39,  92,  128, 52,  83,  128, 66,  144, 128, 80,  83,  128, 93,  92,  128, 107,
            136, 128, 121, 83,  128, 134, 102, 128, 29,  102, 128, 32,  83,  128, 46,  136, 128,
            60,  92,  128, 73,  83,  128, 87,  144, 128, 101, 83,  128, 114, 92,  128, 128, 136,
            128, 142, 83,  128, 155, 102, 128, 40,  102, 128, 53,  83,  128, 67,  136, 128, 81,
            92,  128, 94,  83,  128, 108, 144, 128, 122, 83,  128, 135, 92,  128, 149, 136, 128,
            163, 83,  128, 176, 102, 128, 59,  102, 128, 72,  83,  128, 86,  136, 128, 100, 92,
            128, 113, 83,  128, 127, 144, 128, 141, 83,  128, 154, 92,  128, 168, 136, 128, 182,
            83,  128, 195, 102};
        const std::size_t plane = static_cast<std::size_t>(kDstW * kDstH);
        for (int y = 0; y < kDstH; ++y) {
            for (int x = 0; x < kDstW; ++x) {
                const std::size_t pix = static_cast<std::size_t>(y * kDstW + x);
                for (int c = 0; c < 3; ++c) {
                    const float got = resized[static_cast<std::size_t>(c) * plane + pix];
                    const auto got_u8 =
                        static_cast<std::uint8_t>(std::lround((got + 1.0F) * 127.5F));
                    const std::uint8_t want_u8 = kPillowRef[pix * 3U + static_cast<std::size_t>(c)];
                    REQUIRE(got_u8 == want_u8);
                }
            }
        }

        // Exact 2x2 [0, 5] -> 5x5 Pillow fixed-point coefficient quantization parity:
        // col 1 rounds to 0 (419430*5 + 2^21 < 2^22), matching Pillow [0, 0, 3, 5, 5].
        const std::uint8_t quant2x2[2 * 2 * 3] = {
            0, 0, 0, 5, 5, 5, 0, 0, 0, 5, 5, 5,
        };
        const std::uint8_t want_row5[5] = {0, 0, 3, 5, 5};
        const auto quant_out = preprocess_conditioning_image(quant2x2, 2, 2, 3, 5, 5);
        for (int y = 0; y < 5; ++y) {
            for (int x = 0; x < 5; ++x) {
                const auto got_u8 = static_cast<std::uint8_t>(
                    std::lround((quant_out[static_cast<std::size_t>(y * 5 + x)] + 1.0F) * 127.5F));
                REQUIRE(got_u8 == want_row5[x]);
            }
        }

        // Exact 2x2 -> 3x3 two-pass quantization parity with Pillow (zero tolerance):
        // [[0,1],[2,3]] -> [[0,1,1],[1,2,2],[2,3,3]].
        const std::uint8_t tiny2x2[2 * 2 * 3] = {
            0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3,
        };
        const std::uint8_t want3x3[9] = {0, 1, 1, 1, 2, 2, 2, 3, 3};
        const auto tiny_out = preprocess_conditioning_image(tiny2x2, 2, 2, 3, 3, 3);
        for (std::size_t i = 0; i < 9U; ++i) {
            const float want = (static_cast<float>(want3x3[i]) / 127.5F) - 1.0F;
            REQUIRE(std::abs(tiny_out[i] - want) < 1e-6F);
        }

        // Ties-to-even resize rounding parity with Python round(): 131x64 -> 832x480 has
        // 131 * (480 / 64) = 982.5 -> 982 (even), matching Pillow crop values across the seam.
        std::vector<std::uint8_t> step_img(64U * 131U * 3U, 0U);
        for (int y = 0; y < 64; ++y) {
            for (int x = 66; x < 131; ++x) {
                const std::size_t idx = static_cast<std::size_t>((y * 131 + x) * 3);
                step_img[idx] = 255U;
                step_img[idx + 1U] = 255U;
                step_img[idx + 2U] = 255U;
            }
        }
        const auto step_out = preprocess_conditioning_image(step_img.data(), 131, 64, 3, 832, 480);
        const std::uint8_t want_seam[12] = {0, 0, 0, 0, 0, 0, 17, 51, 85, 119, 153, 187};
        for (int k = 0; k < 12; ++k) {
            const float got = step_out[static_cast<std::size_t>(410 + k)];
            const float want = (static_cast<float>(want_seam[k]) / 127.5F) - 1.0F;
            REQUIRE(std::abs(got - want) < 1e-5F);
        }

        // Multiply-before-divide crop parity: 1243x704 -> 832x480 has 1243*480/704 = 847.5 -> 848
        // (crop_left=8), whereas 1243*(480.0/704) = 847.4999999999999 -> 847 (crop_left=7).
        std::vector<std::uint8_t> step_1243(704U * 1243U * 3U, 0U);
        for (int y = 0; y < 704; ++y) {
            for (int x = 622; x < 1243; ++x) {
                const std::size_t idx = static_cast<std::size_t>((y * 1243 + x) * 3);
                step_1243[idx] = 255U;
                step_1243[idx + 1U] = 255U;
                step_1243[idx + 2U] = 255U;
            }
        }
        const auto out_1243 =
            preprocess_conditioning_image(step_1243.data(), 1243, 704, 3, 832, 480);
        const std::uint8_t want_1243[10] = {0, 0, 0, 0, 167, 255, 255, 255, 255, 255};
        for (int k = 0; k < 10; ++k) {
            const float got = out_1243[static_cast<std::size_t>(412 + k)];
            const float want = (static_cast<float>(want_1243[k]) / 127.5F) - 1.0F;
            REQUIRE(std::abs(got - want) < 1e-5F);
        }

        // Extreme aspect ratio (1x16384 -> 16x16) runs cleanly with bounded crop-only scratch.
        std::vector<std::uint8_t> tall(16384U * 3U, 128U);
        const auto tall_out = preprocess_conditioning_image(tall.data(), 1, 16384, 3, 16, 16);
        REQUIRE(tall_out.size() == 3U * 16U * 16U);
    }

    // Metaspace literal-marker parity with HuggingFace tokenizers:
    // "hello" and "▁hello" must both produce ["▁hello", "</s>"], and "hello▁world" splits on "▁".
    {
        const std::string meta_tok_json = R"({
          "normalizer": {"type": "NFKC"},
          "pre_tokenizer": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "always"},
          "model": {
            "type": "Unigram",
            "unk_id": 2,
            "vocab": [
              ["<pad>", 0.0], ["</s>", 0.0], ["<unk>", 0.0],
              ["\u2581hello", -1.0], ["\u2581world", -1.0], ["\u2581", -2.0]
            ]
          }
        })";
        Umt5UnigramTokenizer mtok(meta_tok_json, 1, 0, 8);
        const auto e_plain = mtok.encode("hello", 4);
        const auto e_prefixed = mtok.encode("\xe2\x96\x81hello", 4);
        const auto e_joined = mtok.encode("hello\xe2\x96\x81world", 4);
        REQUIRE(e_plain.ids == std::vector<std::int32_t>({3, 1, 0, 0}));
        REQUIRE(e_prefixed.ids == std::vector<std::int32_t>({3, 1, 0, 0}));
        REQUIRE(e_joined.ids == std::vector<std::int32_t>({3, 4, 1, 0}));
    }

    // Tokenizer post_processor validation: valid UMT5 TemplateProcessing accepted, BOS/wrong EOS
    // rejected.
    const std::string valid_pp = R"({
      "normalizer": {"type": "NFKC"},
      "pre_tokenizer": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "always"},
      "post_processor": {
        "type": "TemplateProcessing",
        "single": [{"Sequence": {"id": "A", "type_id": 0}}, {"SpecialToken": {"id": "</s>", "type_id": 0}}],
        "special_tokens": {"</s>": {"id": "</s>", "ids": [1], "tokens": ["</s>"]}}
      },
      "model": {"type": "Unigram", "unk_id": 2, "vocab": [["<pad>", 0.0], ["</s>", 0.0], ["<unk>", 0.0]]}
    })";
    Umt5UnigramTokenizer ok_tok(valid_pp, 1, 0, 3);
    REQUIRE(ok_tok.encode("", 4).ids[0] == 1);

    const std::string bad_pp_bos = R"({
      "normalizer": {"type": "NFKC"},
      "pre_tokenizer": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "always"},
      "post_processor": {
        "type": "TemplateProcessing",
        "single": [{"SpecialToken": {"id": "<s>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}, {"SpecialToken": {"id": "</s>", "type_id": 0}}],
        "special_tokens": {"</s>": {"id": "</s>", "ids": [1], "tokens": ["</s>"]}}
      },
      "model": {"type": "Unigram", "unk_id": 2, "vocab": [["<pad>", 0.0], ["</s>", 0.0], ["<unk>", 0.0]]}
    })";
    REQUIRE_THROWS(Umt5UnigramTokenizer(bad_pp_bos, 1, 0, 3));

    const std::string bad_pp_eos = R"({
      "normalizer": {"type": "NFKC"},
      "pre_tokenizer": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "always"},
      "post_processor": {
        "type": "TemplateProcessing",
        "single": [{"Sequence": {"id": "A", "type_id": 0}}, {"SpecialToken": {"id": "</s>", "type_id": 0}}],
        "special_tokens": {"</s>": {"id": "</s>", "ids": [2], "tokens": ["</s>"]}}
      },
      "model": {"type": "Unigram", "unk_id": 2, "vocab": [["<pad>", 0.0], ["</s>", 0.0], ["<unk>", 0.0]]}
    })";
    REQUIRE_THROWS(Umt5UnigramTokenizer(bad_pp_eos, 1, 0, 3));

    const std::string null_pp = R"({
      "normalizer": {"type": "NFKC"},
      "pre_tokenizer": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "always"},
      "post_processor": null,
      "model": {"type": "Unigram", "unk_id": 2, "vocab": [["<pad>", 0.0], ["</s>", 0.0], ["<unk>", 0.0]]}
    })";
    REQUIRE_THROWS(Umt5UnigramTokenizer(null_pp, 1, 0, 3));

    const std::string dual_op_pp = R"({
      "normalizer": {"type": "NFKC"},
      "pre_tokenizer": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "always"},
      "post_processor": {
        "type": "TemplateProcessing",
        "single": [{"Sequence": {"id": "A", "type_id": 0}, "SpecialToken": {"id": "</s>"}}, {"SpecialToken": {"id": "</s>", "type_id": 0}}],
        "special_tokens": {"</s>": {"id": "</s>", "ids": [1], "tokens": ["</s>"]}}
      },
      "model": {"type": "Unigram", "unk_id": 2, "vocab": [["<pad>", 0.0], ["</s>", 0.0], ["<unk>", 0.0]]}
    })";
    REQUIRE_THROWS(Umt5UnigramTokenizer(dual_op_pp, 1, 0, 3));

    // Metaspace split must be boolean when present; omission defaults to true.
    {
        const std::string bad_split_null = R"({
          "normalizer": {"type": "NFKC"},
          "pre_tokenizer": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "always", "split": null},
          "model": {"type": "Unigram", "unk_id": 2, "vocab": [["<pad>", 0.0], ["</s>", 0.0], ["<unk>", 0.0]]}
        })";
        REQUIRE_THROWS(Umt5UnigramTokenizer(bad_split_null, 1, 0, 3));

        const std::string bad_split_str = R"({
          "normalizer": {"type": "NFKC"},
          "pre_tokenizer": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "always", "split": "false"},
          "model": {"type": "Unigram", "unk_id": 2, "vocab": [["<pad>", 0.0], ["</s>", 0.0], ["<unk>", 0.0]]}
        })";
        REQUIRE_THROWS(Umt5UnigramTokenizer(bad_split_str, 1, 0, 3));

        const std::string bad_byte_fallback = R"({
          "normalizer": {"type": "NFKC"},
          "pre_tokenizer": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "always"},
          "model": {"type": "Unigram", "byte_fallback": "true", "unk_id": 2, "vocab": [["<pad>", 0.0], ["</s>", 0.0], ["<unk>", 0.0]]}
        })";
        REQUIRE_THROWS(Umt5UnigramTokenizer(bad_byte_fallback, 1, 0, 3));
    }

    // Spaces adjacent to literal added tokens must be preserved across NFKC chunks, matching
    // HuggingFace tokenizers Metaspace(replacement="▁", prepend_scheme="always", split=True).
    {
        const std::string spec_tok_json = R"({
          "added_tokens": [{"id": 3, "content": "<spec>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}],
          "normalizer": {"type": "Sequence", "normalizers": [{"type": "NFKC"}, {"type": "Replace", "pattern": {"Regex": " {2,}"}, "content": " "}]},
          "pre_tokenizer": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "always"},
          "model": {"type": "Unigram", "unk_id": 2, "vocab": [
            ["<pad>", 0.0], ["</s>", 0.0], ["<unk>", 0.0], ["<spec>", 0.0],
            ["\u2581", -1.0], ["\u2581hello", -0.5], ["\u2581world", -0.5], ["hello", -2.0], ["world", -2.0]
          ]}
        })";
        Umt5UnigramTokenizer spec_tok(spec_tok_json, 1, 0, 9);
        const auto enc1 = spec_tok.encode("hello <spec>", 8);
        REQUIRE(enc1.ids[0] == 5); // "▁hello"
        REQUIRE(enc1.ids[1] == 4); // "▁" (trailing space before <spec> preserved!)
        REQUIRE(enc1.ids[2] == 3); // "<spec>"
        REQUIRE(enc1.ids[3] == 1); // "</s>"

        const auto enc2 = spec_tok.encode("<spec> world", 8);
        REQUIRE(enc2.ids[0] == 3); // "<spec>"
        REQUIRE(enc2.ids[1] == 6); // "▁world"
        REQUIRE(enc2.ids[2] == 1); // "</s>"

        const auto enc3 = spec_tok.encode("hello <spec> world", 8);
        REQUIRE(enc3.ids[0] == 5);
        REQUIRE(enc3.ids[1] == 4);
        REQUIRE(enc3.ids[2] == 3);
        REQUIRE(enc3.ids[3] == 6);
        REQUIRE(enc3.ids[4] == 1);
    }
    return 0;
}

} // namespace

int main() {
    if (test_runtime_config() != 0)
        return 1;
    if (test_tokenizer() != 0)
        return 1;
    if (test_scheduler_and_rng() != 0)
        return 1;
    if (test_audio_and_image_frontends() != 0)
        return 1;
    if (test_pipeline_preflight() != 0)
        return 1;
    if (test_review_regressions() != 0)
        return 1;
    std::cout << "longcat_video_avatar_host tests passed\n";
    return 0;
}
