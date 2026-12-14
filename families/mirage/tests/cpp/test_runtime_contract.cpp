/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/mirage/runtime/engram.h"
#include "families/mirage/runtime/image_preprocess.h"
#include "families/mirage/runtime/pipeline.h"
#include "families/mirage/runtime/proposals.h"
#include "families/mirage/runtime/tokenizer.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using namespace trtmc;
using namespace trtmc::mirage;

void check(bool cond, const char* msg) {
    if (!cond)
        throw std::runtime_error(std::string("FAIL: ") + msg);
}

template <typename Fn>
void check_throws(Fn&& fn, const char* msg) {
    try {
        fn();
    } catch (const std::exception&) {
        return;
    }
    throw std::runtime_error(std::string("FAIL (expected exception): ") + msg);
}

void test_image_preprocess() {
    // 640x480 landscape -> fit(640, 0.8)=512, fit(480, 0.8)=384
    std::vector<std::uint8_t> rgb(640ULL * 480ULL * 3, 255);
    internal::ImageView view{rgb.data(), rgb.size(), 480, 640, 3, internal::ImageFormat::UInt8};
    const auto lb = letterbox_nchw(view, 512);
    check(lb.lb_width == 512 && lb.lb_height == 384, "landscape letterbox dimensions");
    check(lb.grid_w == 16 && lb.grid_h == 12, "landscape coarse grid");
    check(lb.canvas_nchw.size() == 3ULL * 512ULL * 512ULL, "canvas NCHW size");
    // Inside valid area: 255/127.5 - 1 = 1.0; outside: 0.0
    check(std::fabs(lb.canvas_nchw[0] - 1.0F) < 1e-5F, "valid pixel normalized to +1");
    check(std::fabs(lb.canvas_nchw[384ULL * 512ULL]) < 1e-6F, "padded pixel is zero");

    // Grayscale float32 image
    std::vector<float> gray(64ULL * 32ULL, 0.0F);
    internal::ImageView gview{gray.data(), gray.size() * sizeof(float),   64, 32,
                              1,           internal::ImageFormat::Float32};
    const auto glb = letterbox_nchw(gview, 512);
    check(glb.lb_height == 512 && glb.lb_width == 256, "portrait letterbox dimensions");
    check(std::fabs(glb.canvas_nchw[0] + 1.0F) < 1e-5F, "black pixel normalized to -1");

    // Reject out-of-range float32 pixel
    std::vector<float> bad(12, 1.5F);
    internal::ImageView bview{bad.data(), bad.size() * sizeof(float),    2, 2,
                              3,          internal::ImageFormat::Float32};
    check_throws([&] { (void)to_rgb8(bview); }, "reject out-of-range float32");

    // Reject float32 RGBA with NaN or out-of-range alpha
    std::vector<float> bad_rgba{0.5F, 0.5F, 0.5F, std::numeric_limits<float>::quiet_NaN()};
    internal::ImageView rgba_nan{
        bad_rgba.data(), bad_rgba.size() * sizeof(float), 1, 1, 4, internal::ImageFormat::Float32};
    check_throws([&] { (void)to_rgb8(rgba_nan); }, "reject NaN alpha in float32 RGBA");
    bad_rgba[3] = 1.2F;
    check_throws([&] { (void)to_rgb8(rgba_nan); }, "reject out-of-range alpha in float32 RGBA");
}

void test_engram_hashing() {
    const std::vector<std::int32_t> orders{2, 3};
    // At t=0 (1 token): neither order 2 nor order 3 is valid
    auto s0 = compute_engram_step({8192}, 2, orders, 2, 18432);
    check(s0.ids.size() == 8 && s0.valid.size() == 8, "engram output sizes");
    for (float v : s0.valid)
        check(v == 0.0F, "no valid n-grams at t=0");

    // At t=1 (2 tokens): order 2 valid (tables 0, 1), order 3 invalid (tables 2, 3)
    auto s1 = compute_engram_step({8192, 42}, 2, orders, 2, 18432);
    check(s1.valid[0] == 1.0F && s1.valid[1] == 1.0F, "order-2 tables valid at t=1");
    check(s1.valid[2] == 0.0F && s1.valid[3] == 0.0F, "order-3 tables invalid at t=1");
    check(s1.ids[0] == s1.ids[4] && s1.ids[1] == s1.ids[5], "identical ids across sites");
    check(s1.ids[0] >= 0 && s1.ids[0] < 18432, "table 0 slot bounds");
    check(s1.ids[1] >= 18432 && s1.ids[1] < 36864, "table 1 slot bounds");

    // At t=2 (3 tokens): all 4 tables valid
    auto s2 = compute_engram_step({8192, 42, 7}, 2, orders, 2, 18432);
    for (float v : s2.valid)
        check(v == 1.0F, "all tables valid at t=2");
}

void test_proposals_and_memory_plan() {
    LetterboxResult lb;
    lb.orig_width = 512;
    lb.orig_height = 512;
    lb.lb_width = 512;
    lb.lb_height = 512;
    lb.grid_h = 16;
    lb.grid_w = 16;
    lb.scale_x = 1.0;
    lb.scale_y = 1.0;

    std::vector<float> enc_mem(256ULL * 512ULL, 1.0F);
    std::vector<float> dense_map(64ULL * 64ULL * 128ULL, 0.25F);
    std::vector<float> det_map(64ULL * 64ULL * 10ULL, -10.0F);

    // Plant one object peak at (row=20, col=30) and one text peak at (row=10, col=12)
    float* obj = det_map.data() + (20ULL * 64ULL + 30ULL) * 10ULL;
    obj[0] = 2.0F; // sigmoid(2.0) > 0.3
    obj[2] = 8.0F;
    obj[3] = 8.0F;
    obj[6] = 0.0F;
    obj[7] = 0.0F;

    float* txt = det_map.data() + (10ULL * 64ULL + 12ULL) * 10ULL;
    txt[1] = 1.5F;
    txt[4] = 6.0F;
    txt[5] = 4.0F;
    txt[8] = 0.0F;
    txt[9] = 0.0F;

    ProposalConfig pcfg;
    const auto plan = build_memory_plan(enc_mem.data(), dense_map.data(), det_map.data(), lb, pcfg);
    check(plan.objects.size() == 1 && plan.texts.size() == 1, "one object and one text peak");
    check(plan.objects[0].ref_id == 8203, "first object ref_id");
    check(plan.texts[0].ref_id == 8267, "first text ref_id (ref_base + 64)");
    check(plan.cross_valid[256] == 1 && plan.cross_valid[257] == 1 && plan.cross_valid[258] == 0,
          "cross_valid slot mask");
    check(plan.allowed_vocab[8203] == 1 && plan.allowed_vocab[8204] == 0,
          "allowed_vocab active object ref only");
    check(plan.allowed_vocab[8267] == 1 && plan.allowed_vocab[8192] == 0,
          "allowed_vocab active text ref, language tags masked");
    check(std::fabs(plan.slot_pooled[0] - 1.0F) < 1e-5F, "pooled encoder memory mean");

    // Half-tie coordinate (4/64 * 1000 = 62.5) must round away from zero to 63 (matching reference)
    std::vector<float> tie_det(64ULL * 64ULL * 10ULL, -10.0F);
    float* tie = tie_det.data() + (4ULL * 64ULL + 4ULL) * 10ULL;
    tie[0] = 2.0F;
    tie[2] = 2.0F;
    tie[3] = 2.0F;
    tie[6] = 1.0F;
    tie[7] = 1.0F;
    const auto tie_plan =
        build_memory_plan(enc_mem.data(), dense_map.data(), tie_det.data(), lb, pcfg);
    check(tie_plan.objects.size() == 1 && tie_plan.objects[0].bbox[0] == 63 &&
              tie_plan.objects[0].bbox[1] == 63,
          "half-tie 62.5 rounds away from zero to 63");

    // Saturated high logits (both sigmoid -> 1.0F) must rank by raw logit when capped at max_n=1
    std::vector<float> sat_det(64ULL * 64ULL * 10ULL, -10.0F);
    float* weaker = sat_det.data() + (4ULL * 64ULL + 4ULL) * 10ULL;
    weaker[0] = 20.0F;
    weaker[2] = 4.0F;
    weaker[3] = 4.0F;
    weaker[6] = 0.0F;
    weaker[7] = 0.0F;
    float* stronger = sat_det.data() + (20ULL * 64ULL + 20ULL) * 10ULL;
    stronger[0] = 30.0F;
    stronger[2] = 4.0F;
    stronger[3] = 4.0F;
    stronger[6] = 0.0F;
    stronger[7] = 0.0F;
    ProposalConfig cap2 = pcfg;
    cap2.max_objects = 2;
    const auto both_plan =
        build_memory_plan(enc_mem.data(), dense_map.data(), sat_det.data(), lb, cap2);
    check(both_plan.objects.size() == 2, "both saturated peaks survive with max_objects=2");
    ProposalConfig cap1 = pcfg;
    cap1.max_objects = 1;
    const auto sat_plan =
        build_memory_plan(enc_mem.data(), dense_map.data(), sat_det.data(), lb, cap1);
    check(sat_plan.objects.size() == 1 && sat_plan.objects[0].row == 20 &&
              sat_plan.objects[0].col == 20,
          "saturated high-logit peak ranks above weaker earlier peak");

    // Non-finite det_map, dense_map, or encoder_memory must be rejected before scoring/sorting
    auto bad_det = det_map;
    bad_det[0] = std::numeric_limits<float>::quiet_NaN();
    check_throws(
        [&] {
            (void)build_memory_plan(enc_mem.data(), dense_map.data(), bad_det.data(), lb, pcfg);
        },
        "reject NaN det_map");

    auto bad_dense = dense_map;
    bad_dense[10] = std::numeric_limits<float>::infinity();
    check_throws(
        [&] {
            (void)build_memory_plan(enc_mem.data(), bad_dense.data(), det_map.data(), lb, pcfg);
        },
        "reject Inf dense_map");

    auto bad_mem = enc_mem;
    bad_mem[5] = std::numeric_limits<float>::quiet_NaN();
    check_throws(
        [&] {
            (void)build_memory_plan(bad_mem.data(), dense_map.data(), det_map.data(), lb, pcfg);
        },
        "reject NaN encoder_memory");
}

void test_tokenizer_and_request_contract() {
    TokenizerData td;
    td.pieces = {"<pad>",
                 "</s>",
                 "<s>",
                 "<unk>",
                 "\xE2\x96\x81"
                 "car",
                 "<0x21>",
                 "<0xC3>",
                 "<0xA9>",
                 "<0xE4>",
                 "<0xB8>",
                 "<0xAD>",
                 "<0xFF>"};
    td.types = {1, 1, 1, 2, 0, 4, 4, 4, 4, 4, 4, 4};
    MirageDetokenizer detok(td);
    std::unordered_map<std::int32_t, std::array<std::int32_t, 4>> boxes{{8203, {10, 20, 300, 400}}};
    const auto decoded = detok.decode({4, 8203, 5, 1}, 8203, boxes);
    check(decoded == "car[10,20,300,400]!", "detokenizer decodes text, ref bbox, byte, skips eos");

    // Complete 2-byte ('\xC3\xA9') and 3-byte ('\xE4\xB8\xAD') UTF-8 byte-fallback sequences
    check(detok.decode({6, 7}, 8203, boxes) == "\xC3\xA9", "complete 2-byte UTF-8 sequence");
    check(detok.decode({8, 9, 10}, 8203, boxes) == "\xE4\xB8\xAD",
          "complete 3-byte UTF-8 sequence");
    // Truncated multibyte UTF-8 sequences must produce valid UTF-8 replacement (U+FFFD)
    check(detok.decode({6}, 8203, boxes) == "\xEF\xBF\xBD",
          "truncated 2-byte UTF-8 replaced with U+FFFD");
    check(detok.decode({8, 9}, 8203, boxes) == "\xEF\xBF\xBD",
          "truncated 3-byte UTF-8 replaced with single U+FFFD");
    check(detok.decode({11, 5}, 8203, boxes) == "\xEF\xBF\xBD!",
          "invalid leading byte replaced without corrupting following ASCII");

    std::unordered_map<std::string, std::vector<std::int32_t>> prefixes{{"en", {8192, 10}},
                                                                        {"de", {8193, 11}}};
    std::vector<std::uint8_t> px(12, 0);
    internal::ImageView iv{px.data(), px.size(), 2, 2, 3, internal::ImageFormat::UInt8};

    // Empty prompt -> en
    internal::ImagesTextPart p_en[] = {iv, internal::TextPartView{""}};
    internal::ImagesTextMessage m_en{internal::MessageRole::User, {p_en, 2}};
    const auto r_en = parse_request({{&m_en, 1}, {}}, prefixes);
    check(r_en.language == "en", "empty prompt defaults to en");

    // Explicit language prefix -> de
    internal::ImagesTextPart p_de[] = {iv, internal::TextPartView{" lang: DE "}};
    internal::ImagesTextMessage m_de{internal::MessageRole::User, {p_de, 2}};
    const auto r_de = parse_request({{&m_de, 1}, {}}, prefixes);
    check(r_de.language == "de", "lang: DE resolves to de");

    // Reject unknown prompt
    internal::ImagesTextPart p_bad[] = {iv, internal::TextPartView{"Describe this"}};
    internal::ImagesTextMessage m_bad{internal::MessageRole::User, {p_bad, 2}};
    check_throws([&] { (void)parse_request({{&m_bad, 1}, {}}, prefixes); },
                 "reject unsupported free-form prompt");

    // Reject multiple user messages
    internal::ImagesTextPart p_txt[] = {internal::TextPartView{"de"}};
    internal::ImagesTextMessage m_two[2] = {m_en, {internal::MessageRole::User, {p_txt, 1}}};
    check_throws([&] { (void)parse_request({{m_two, 2}, {}}, prefixes); },
                 "reject multiple user messages");

    // Greedy masked argmax
    std::vector<float> logits{1.0F, 9.0F, 5.0F};
    std::vector<std::uint8_t> allowed{1, 0, 1};
    check(greedy_allowed_token(logits.data(), allowed) == 2, "greedy respects allowed mask");
}

std::vector<char> to_bytes(const std::string& s) {
    return std::vector<char>(s.begin(), s.end());
}

std::string valid_runtime_json() {
    return R"({
        "precision": "fp32",
        "canvas": 512,
        "dim": 512,
        "dense_dim": 128,
        "coarse_grid": 16,
        "max_objects": 64,
        "max_text_lines": 32,
        "max_memory_length": 352,
        "dec_layers": 8,
        "dec_q_heads": 8,
        "dec_kv_heads": 2,
        "dec_qk_dim": 48,
        "dec_v_dim": 64,
        "dec_taps": 3,
        "engram_sites": [3, 7],
        "engram_orders": [2, 3],
        "engram_slots": 18432,
        "engram_hashes": 2,
        "engram_taps": 4,
        "engram_dilation": 3,
        "vocab_size": 8299,
        "ref_base": 8203,
        "lang_tag_start": 8192,
        "pad_id": 0,
        "eos_id": 1,
        "bos_id": 2,
        "unk_id": 3,
        "max_sequence_length": 1024,
        "default_conf": 0.3,
        "default_text_conf": 0.3,
        "language_prefixes": {"en": [8192, 10]}
    })";
}

void test_bundle_json_and_engine_validation() {
    const std::string base = valid_runtime_json();
    const auto cfg = parse_runtime_config(to_bytes(base));
    check(cfg.canvas == 512 && cfg.eos_id == 1, "valid runtime.json parses cleanly");

    // Embedded NUL + trailing bytes rejected
    auto with_nul = to_bytes(base);
    with_nul.push_back('\0');
    with_nul.push_back('x');
    check_throws([&] { (void)parse_runtime_config(with_nul); }, "reject embedded NUL");

    // Duplicate JSON key rejected
    auto dup_key = base;
    dup_key.insert(dup_key.rfind('}'), R"(, "canvas": 512)");
    check_throws([&] { (void)parse_runtime_config(to_bytes(dup_key)); }, "reject duplicate key");

    // Float / bool / out-of-range integer rejected
    auto replace_once = [](std::string s, const std::string& from, const std::string& to) {
        const auto pos = s.find(from);
        if (pos == std::string::npos)
            throw std::runtime_error("test setup failed to find " + from);
        return s.replace(pos, from.size(), to);
    };
    check_throws(
        [&] { (void)parse_runtime_config(to_bytes(replace_once(base, "512,", "512.5,"))); },
        "reject float for integer field");
    check_throws(
        [&] {
            (void)parse_runtime_config(
                to_bytes(replace_once(base, "\"canvas\": 512", "\"canvas\": 256")));
        },
        "reject unsupported canvas geometry");
    check_throws(
        [&] {
            (void)parse_runtime_config(
                to_bytes(replace_once(base, "\"eos_id\": 1", "\"eos_id\": 8195")));
        },
        "reject masked-out eos_id");
    check_throws(
        [&] {
            (void)parse_runtime_config(to_bytes(replace_once(base, "[8192, 10]", "[9000, 10]")));
        },
        "reject out-of-range prefix ID");
    check_throws(
        [&] {
            (void)parse_runtime_config(to_bytes(replace_once(base, "[8192, 10]", "[8192, 3]")));
        },
        "reject unknown token ID in prefix");
    {
        auto oversized = to_bytes(base);
        oversized.resize((1U << 20) + 1U, ' ');
        bool saw_size_limit = false;
        try {
            (void)parse_runtime_config(oversized);
        } catch (const std::runtime_error& e) {
            saw_size_limit = std::string(e.what()).find("exceeds size limit") != std::string::npos;
        }
        check(saw_size_limit, "reject oversized valid runtime.json with size-limit diagnostic");
    }
    {
        RuntimeConfig mismatched_cfg = cfg;
        mismatched_cfg.ref_base = 5;
        mismatched_cfg.lang_tag_start = 4;
        mismatched_cfg.language_prefixes = {{"en", {4}}, {"de", {4}}};
        TokenizerData lang_td;
        lang_td.pieces = {"<pad>", "</s>", "<s>", "<unk>", "<|en|>"};
        lang_td.types = {1, 1, 1, 2, 0};
        check_throws([&] { validate_runtime_and_tokenizer(mismatched_cfg, lang_td); },
                     "reject language prefix starting with mismatched tag");
        RuntimeConfig shifted_cutoff = cfg;
        shifted_cutoff.ref_base = 6;
        shifted_cutoff.lang_tag_start = 5;
        shifted_cutoff.language_prefixes = {{"en", {4}}};
        TokenizerData shifted_td;
        shifted_td.pieces = {"<pad>", "</s>", "<s>", "<unk>", "<|en|>", "<|de|>"};
        shifted_td.types = {1, 1, 1, 2, 0, 0};
        check_throws([&] { validate_runtime_and_tokenizer(shifted_cutoff, shifted_td); },
                     "reject lang_tag_start mismatched with English prefix tag");
    }
    check_throws(
        [&] {
            (void)parse_runtime_config(
                to_bytes(replace_once(base, "\"default_conf\": 0.3", "\"default_conf\": 1e100")));
        },
        "reject out-of-range finite double probability");
    check_throws(
        [&] { (void)parse_runtime_config(to_bytes(replace_once(base, "[3, 7]", "[7, 3]"))); },
        "reject out-of-order engram_sites");
    check_throws(
        [&] {
            (void)parse_runtime_config(
                to_bytes(replace_once(base, "\"engram_slots\": 18432", "\"engram_slots\": 4096")));
        },
        "reject mismatched baked engram_slots");
    check_throws(
        [&] {
            (void)parse_runtime_config(to_bytes(
                replace_once(base, "\"default_conf\": 0.3", "\"default_conf\": 0.99999999")));
        },
        "reject float32-rounding-to-1 confidence");
    check_throws(
        [&] {
            (void)parse_runtime_config(
                to_bytes(replace_once(base, "\"default_conf\": 0.3", "\"default_conf\": 1e-46")));
        },
        "reject float32-rounding-to-0 confidence");

    // Tokenizer JSON duplicate key, duplicate piece, invalid byte piece, incomplete fallback
    // rejected
    const std::string tok_json =
        R"({"pieces":["<pad>","</s>","<s>","<unk>"],"types":[1,1,1,2],"pad_id":0,"eos_id":1,"bos_id":2,"unk_id":3,"add_dummy_prefix":false,"byte_fallback":false})";
    const auto td = parse_tokenizer_data(to_bytes(tok_json));
    check(td.pieces.size() == 4, "valid tokenizer.json parses");
    auto tok_nul = to_bytes(tok_json);
    tok_nul.push_back('\0');
    check_throws([&] { (void)parse_tokenizer_data(tok_nul); }, "reject tokenizer embedded NUL");
    auto tok_dup = tok_json;
    tok_dup.insert(tok_dup.rfind('}'), R"(, "pad_id": 0)");
    check_throws([&] { (void)parse_tokenizer_data(to_bytes(tok_dup)); },
                 "reject tokenizer duplicate key");
    const std::string tok_bad_byte =
        R"({"pieces":["<pad>","</s>","<s>","<unk>","<0x+1>"],"types":[1,1,1,2,4],"pad_id":0,"eos_id":1,"bos_id":2,"unk_id":3,"add_dummy_prefix":false,"byte_fallback":false})";
    check_throws([&] { (void)parse_tokenizer_data(to_bytes(tok_bad_byte)); },
                 "reject malformed byte piece");
    const std::string tok_partial_fb =
        R"({"pieces":["<pad>","</s>","<s>","<unk>","<0x41>"],"types":[1,1,1,2,4],"pad_id":0,"eos_id":1,"bos_id":2,"unk_id":3,"add_dummy_prefix":false,"byte_fallback":true})";
    check_throws([&] { (void)parse_tokenizer_data(to_bytes(tok_partial_fb)); },
                 "reject byte_fallback without all 256 byte pieces");

    // Engine I/O direction & complete binding validation
    class FakeModule final : public ITrtModule {
      public:
        std::vector<TensorInfo> ins, outs;
        TensorMap forward(const TensorMap&) override { return {}; }
        DeviceTensorMap forward_device(const DeviceTensorMap&) override { return {}; }
        void forward_device_async(const DeviceTensorMap&) override {}
        void forward_async(const TensorMap&) override {}
        void sync() override {}
        cudaStream_t stream() const override { return nullptr; }
        void enable_cuda_graph() override {}
        bool cuda_graph_active() const override { return false; }
        bool cuda_graph_captured() const override { return false; }
        int32_t profile_idx() const override { return 0; }
        std::vector<TensorInfo> input_info() const override { return ins; }
        std::vector<TensorInfo> output_info() const override { return outs; }
        bool has_input(const std::string& n) const override {
            for (const auto& t : ins)
                if (t.name == n)
                    return true;
            return false;
        }
        bool has_output(const std::string& n) const override {
            for (const auto& t : outs)
                if (t.name == n)
                    return true;
            return false;
        }
        DType tensor_dtype(const std::string& n) const override {
            for (const auto& t : ins)
                if (t.name == n)
                    return t.dtype;
            for (const auto& t : outs)
                if (t.name == n)
                    return t.dtype;
            throw std::runtime_error("missing tensor " + n);
        }
        std::vector<int64_t> tensor_shape(const std::string& n) const override {
            for (const auto& t : ins)
                if (t.name == n)
                    return t.shape;
            for (const auto& t : outs)
                if (t.name == n)
                    return t.shape;
            throw std::runtime_error("missing tensor " + n);
        }
        std::vector<int64_t> input_profile_shape(const std::string&, int32_t,
                                                 ProfileShapeSelector) const override {
            return {};
        }
        int32_t optimization_profile_count() const override { return 1; }
        void* device_ptr(const std::string&) const override { return nullptr; }
        void bind_external(const std::string&, void*) override {}
        void bind_external(const std::string&, void*, const std::vector<int64_t>&) override {}
        int32_t input_rank(const std::string&) const override { return 0; }
        bool input_is_dynamic(const std::string&) const override { return false; }
        void reset_execution_context() override {}
        void set_timing_label(std::string) override {}
        bool ok() const override { return true; }
        void keep_alive(std::shared_ptr<void>) override {}
    };

    FakeModule enc, kv, dec;
    enc.ins = {{"canvas", {1, 3, 512, 512}, DType::kFloat32}, {"valid_grid", {2}, DType::kInt32}};
    enc.outs = {{"encoder_memory", {256, 512}, DType::kFloat32},
                {"dense_map", {64, 64, 128}, DType::kFloat32},
                {"det_map", {64, 64, 10}, DType::kFloat32}};
    kv.ins = {{"encoder_memory", {256, 512}, DType::kFloat32},
              {"slot_features", {96, 192}, DType::kFloat32},
              {"slot_pooled", {96, 512}, DType::kFloat32},
              {"slot_ref_ids", {96}, DType::kInt32}};
    kv.outs = {{"cross_key", {8, 8, 352, 48}, DType::kFloat32},
               {"cross_value", {8, 8, 352, 64}, DType::kFloat32}};
    dec.ins = {{"token_id", {1}, DType::kInt32},
               {"position", {1}, DType::kInt32},
               {"engram_ids", {2, 4}, DType::kInt32},
               {"engram_valid", {2, 4, 1}, DType::kFloat32},
               {"cross_key", {8, 8, 352, 48}, DType::kFloat32},
               {"cross_value", {8, 8, 352, 64}, DType::kFloat32},
               {"cross_valid", {1, 1, 1, 352}, DType::kInt32},
               {"cache_key", {8, 2, 1024, 48}, DType::kFloat32},
               {"cache_value", {8, 2, 1024, 64}, DType::kFloat32},
               {"prev_q", {8, 2, 384}, DType::kFloat32},
               {"prev_k", {8, 2, 96}, DType::kFloat32},
               {"prev_v", {8, 2, 128}, DType::kFloat32},
               {"prev_ev", {2, 9, 512}, DType::kFloat32}};
    dec.outs = {{"logits", {1, 8299}, DType::kFloat32},
                {"new_key", {8, 2, 1, 48}, DType::kFloat32},
                {"new_value", {8, 2, 1, 64}, DType::kFloat32},
                {"next_prev_q", {8, 2, 384}, DType::kFloat32},
                {"next_prev_k", {8, 2, 96}, DType::kFloat32},
                {"next_prev_v", {8, 2, 128}, DType::kFloat32},
                {"next_prev_ev", {2, 9, 512}, DType::kFloat32}};
    validate_engines(enc, kv, dec, cfg);

    // Reversed tensor direction (swap encoder_memory input with cross_key output, preserving both
    // counts)
    FakeModule bad_kv = kv;
    std::swap(bad_kv.ins[0], bad_kv.outs[0]);
    check_throws([&] { validate_engines(enc, bad_kv, dec, cfg); },
                 "reject reversed tensor direction on cross_kv");

    // Extra unexpected output tensor must fail
    FakeModule extra_enc = enc;
    extra_enc.outs.push_back({"extra", {1}, DType::kFloat32});
    check_throws([&] { validate_engines(extra_enc, kv, dec, cfg); },
                 "reject unexpected extra output binding");
}

} // namespace

int main() {
    test_image_preprocess();
    test_engram_hashing();
    test_proposals_and_memory_plan();
    test_tokenizer_and_request_contract();
    test_bundle_json_and_engine_validation();
    std::cout << "mirage runtime contract tests passed\n";
    return 0;
}
