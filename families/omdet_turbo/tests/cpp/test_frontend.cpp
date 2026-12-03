/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/omdet_turbo/runtime/image_preprocess.h"
#include "families/omdet_turbo/runtime/postprocess.h"
#include "families/omdet_turbo/runtime/tokenizer.h"

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace trtmc::omdet_turbo;

void check(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        std::exit(1);
    }
}

template <typename Fn>
void expect_throw(Fn&& fn, const char* message) {
    try {
        fn();
    } catch (const std::exception&) {
        return;
    }
    std::cerr << "FAIL (expected throw): " << message << '\n';
    std::exit(1);
}

std::string build_minimal_tokenizer_json(int max_length = 12) {
    nlohmann::json vocab = nlohmann::json::object();
    int id = 0;
    int extra = 256;
    for (int b = 0; b < 256; ++b) {
        const bool visible = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174);
        const std::uint32_t cp = static_cast<std::uint32_t>(visible ? b : extra++);
        std::string sym;
        if (cp <= 0x7FU) {
            sym.push_back(static_cast<char>(cp));
        } else {
            sym.push_back(static_cast<char>(0xC0U | ((cp >> 6U) & 0x1FU)));
            sym.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
        }
        vocab[sym] = id++;
        vocab[sym + "</w>"] = id++;
    }
    vocab["ca"] = id++;
    vocab["car</w>"] = id++;
    vocab["'t</w>"] = id++;
    const int bos_id = id++;
    const int eos_id = id++;
    vocab["<|startoftext|>"] = bos_id;
    vocab["<|endoftext|>"] = eos_id;

    nlohmann::json payload = {
        {"version", "1.0"},
        {"type", "clip_bpe"},
        {"max_length", max_length},
        {"bos_token", "<|startoftext|>"},
        {"bos_token_id", bos_id},
        {"eos_token", "<|endoftext|>"},
        {"eos_token_id", eos_id},
        {"pad_token_id", eos_id},
        {"end_of_word_suffix", "</w>"},
        {"vocab", vocab},
        {"merges", nlohmann::json::array({"c a", "ca r</w>", "' t</w>"})},
    };
    return payload.dump();
}

void test_tokenizer() {
    // In build_minimal_tokenizer_json, byte b has byte_id = 2*b and last_byte_id = 2*b + 1.
    ClipBpeTokenizer tok(build_minimal_tokenizer_json(10));
    const int bos = tok.vocab_size() - 2;
    const int eos = tok.vocab_size() - 1;
    check(tok.max_length() == 10, "max_length");

    const auto enc = tok.encode("  CAR  ");
    check(enc.input_ids.size() == 10, "encoded length equals max_length");
    check(enc.attention_length == 3, "BOS + car</w> + EOS = 3 tokens");
    check(enc.eos_index == 2, "eos_index points to terminating EOS");
    check(enc.input_ids[0] == bos && enc.input_ids[1] == 513 && enc.input_ids[2] == eos &&
              enc.input_ids[3] == eos,
          "CAR exact token ids");

    // Truncation preserves terminating EOS at max_length - 1.
    const auto trunc = tok.encode("car car car car car car car car car car");
    check(trunc.attention_length == 10, "truncated attention_length");
    check(trunc.eos_index == 9, "truncated eos_index");
    check(trunc.input_ids[9] == eos, "truncated last token is EOS");

    // Embedded EOS is preserved as a single special token outside BPE.
    const auto embedded = tok.encode("car<|endoftext|>car");
    check(embedded.attention_length == 5, "BOS + car + EOS + car + EOS = 5 tokens");
    check(embedded.input_ids[0] == bos && embedded.input_ids[1] == 513 &&
              embedded.input_ids[2] == eos && embedded.input_ids[3] == 513 &&
              embedded.input_ids[4] == eos,
          "embedded EOS exact token ids");
    check(embedded.eos_index == 2, "eos_index selects first EOS (argmax semantics)");

    // Digits split individually: '4' (0x34) and '2' (0x32) each get last_byte_id = 2*b + 1.
    const auto digits = tok.encode("42");
    check(digits.attention_length == 4, "BOS + '4' + '2' + EOS = 4 tokens");
    check(digits.input_ids[0] == bos && digits.input_ids[1] == 2 * '4' + 1 &&
              digits.input_ids[2] == 2 * '2' + 1 && digits.input_ids[3] == eos,
          "digits exact token ids");

    // Contraction "'t" stays separate from "don" and merges to "'t</w>" (id 514).
    const auto contr = tok.encode("don't");
    check(contr.attention_length == 6, "BOS + d + o + n</w> + 't</w> + EOS");
    check(contr.input_ids[0] == bos && contr.input_ids[1] == 2 * 'd' &&
              contr.input_ids[2] == 2 * 'o' && contr.input_ids[3] == 2 * 'n' + 1 &&
              contr.input_ids[4] == 514 && contr.input_ids[5] == eos,
          "contraction exact token ids");

    // Per-scalar Unicode lowercasing turns trailing Greek Sigma (U+03A3) into medial sigma
    // (U+03C3 = UTF-8 0xCF 0x83), not context-dependent final sigma (U+03C2 = 0xCF 0x82).
    const auto greek = tok.encode("ΑΣ");
    // Lowercased: α (0xCE 0xB1) + σ (0xCF 0x83) -> 4 UTF-8 bytes in one word.
    check(greek.attention_length == 6, "BOS + 4 UTF-8 bytes + EOS");
    check(greek.input_ids[0] == bos && greek.input_ids[1] == 2 * 0xCE &&
              greek.input_ids[2] == 2 * 0xB1 && greek.input_ids[3] == 2 * 0xCF &&
              greek.input_ids[4] == 2 * 0x83 + 1 && greek.input_ids[5] == eos,
          "per-scalar Greek sigma exact token ids");

    // Default generated task over 8192 bytes (128 x 70-byte labels) truncates cleanly while
    // explicit caller text over 8192 bytes is still rejected.
    std::vector<std::string> many_classes;
    for (int i = 0; i < 128; ++i)
        many_classes.push_back("car" + std::string(67, 'a'));
    const std::string long_task = build_task_prompt(many_classes, "");
    check(long_task.size() > 8192U, "generated default task exceeds 8192 bytes");
    expect_throw([&] { tok.encode(long_task); }, "explicit encode rejects > 8192 bytes");
    const auto gen_enc = tok.encode_generated_task(long_task);
    check(gen_enc.attention_length == 10 && gen_enc.eos_index == 9 && gen_enc.input_ids[0] == bos &&
              gen_enc.input_ids[9] == eos,
          "encode_generated_task truncates long default task cleanly");

    // Invalid UTF-8 rejected.
    expect_throw([&] { tok.encode(std::string("\xFF\xFE", 2)); }, "invalid UTF-8 rejected");
    // Malformed or duplicate-key JSON rejected (duplicate injected into an otherwise valid
    // payload).
    expect_throw([&] { ClipBpeTokenizer("{}"); }, "empty tokenizer json rejected");
    const std::string valid_json = build_minimal_tokenizer_json(10);
    const std::string dup_json = "{\"version\":\"1.0\"," + valid_json.substr(1);
    bool saw_duplicate_error = false;
    try {
        ClipBpeTokenizer bad_tok(dup_json);
    } catch (const std::invalid_argument& e) {
        saw_duplicate_error = std::string(e.what()).find("Duplicate JSON key") != std::string::npos;
    }
    check(saw_duplicate_error, "duplicate JSON key rejected with explicit diagnostic");
}

void test_prompt_and_task() {
    const auto classes = split_classes(" car ,  mountain , , sky ", 10);
    check(classes.size() == 3, "split_classes count");
    check(classes[0] == "car" && classes[1] == "mountain" && classes[2] == "sky",
          "split_classes trimmed");
    check(build_task_prompt(classes, "") == "Detect car, mountain, sky.", "default task prompt");
    check(build_task_prompt(classes, "  Find objects. ") == "Find objects.",
          "explicit task prompt");

    expect_throw([] { split_classes(" , , ", 10); }, "blank prompt rejected");
    expect_throw([] { split_classes("a, b, c", 2); }, "exceeding max_classes rejected");
    expect_throw([] { split_classes(std::string(8193, 'x'), 10); },
                 "oversized single class label rejected");
    expect_throw([&] { build_task_prompt(classes, std::string(8193, 'x')); },
                 "oversized explicit task rejected before copying");
}

void test_preprocess() {
    PreprocessConfig cfg;
    cfg.input_image_h = 2;
    cfg.input_image_w = 2;
    cfg.image_mean = {100.0F, 50.0F, 0.0F};
    cfg.image_std = {100.0F, 50.0F, 255.0F};
    cfg.pixel_scale = 255.0F;

    // Fast path (exact size).
    const std::vector<float> img(2 * 2 * 3, 1.0F);
    const auto out = preprocess_image(img.data(), 2, 2, cfg);
    check(out.size() == 3 * 2 * 2, "preprocess output size");
    check(std::abs(out[0] - (255.0F - 100.0F) / 100.0F) < 1e-5F, "channel 0 normalize");
    check(std::abs(out[4] - (255.0F - 50.0F) / 50.0F) < 1e-5F, "channel 1 normalize");
    check(std::abs(out[8] - 1.0F) < 1e-5F, "channel 2 normalize");

    // Constant image downsampled 4x4 -> 2x2 stays constant.
    const std::vector<float> big(4 * 4 * 3, 0.5F);
    const auto down = preprocess_image(big.data(), 4, 4, cfg);
    check(std::abs(down[8] - 0.5F) < 1e-5F, "constant downsample preserves value");

    // Verify both separable pass orders (vertical-first tall image and horizontal-first wide
    // image) preserve constant and boundary [0, 1] values accurately.
    PreprocessConfig cfg16;
    cfg16.input_image_h = 16;
    cfg16.input_image_w = 16;
    cfg16.image_mean = {0.0F, 0.0F, 0.0F};
    cfg16.image_std = {1.0F, 1.0F, 1.0F};
    cfg16.pixel_scale = 1.0F;
    const std::vector<float> tall(1024 * 8 * 3, 0.25F);
    const auto tall_out = preprocess_image(tall.data(), 1024, 8, cfg16);
    check(tall_out.size() == 3U * 16U * 16U && std::abs(tall_out[0] - 0.25F) < 1e-5F &&
              std::abs(tall_out.back() - 0.25F) < 1e-5F,
          "vertical-first tall resize preserves value");
    const std::vector<float> wide(8 * 1024 * 3, 0.75F);
    const auto wide_out = preprocess_image(wide.data(), 8, 1024, cfg16);
    check(wide_out.size() == 3U * 16U * 16U && std::abs(wide_out[0] - 0.75F) < 1e-5F &&
              std::abs(wide_out.back() - 0.75F) < 1e-5F,
          "horizontal-first wide resize preserves value");

    // Endpoints 0.0 and 1.0 are accepted; out-of-range and non-finite pixels are rejected.
    const std::vector<float> zero_img(2 * 2 * 3, 0.0F);
    const auto zero_out = preprocess_image(zero_img.data(), 2, 2, cfg);
    check(std::abs(zero_out[8]) < 1e-5F, "pixel 0.0 accepted");
    for (float bad_val : {std::numeric_limits<float>::quiet_NaN(), -0.01F, 1.01F,
                          std::numeric_limits<float>::max()}) {
        std::vector<float> bad = img;
        bad[0] = bad_val;
        expect_throw([&] { preprocess_image(bad.data(), 2, 2, cfg); },
                     "out-of-range or NaN pixel rejected (exact size)");
        std::vector<float> bad_big = big;
        bad_big[0] = bad_val;
        expect_throw([&] { preprocess_image(bad_big.data(), 4, 4, cfg); },
                     "out-of-range or NaN pixel rejected (resized)");
    }

    // Oversized image exceeding the 256 MiB resize working-memory budget is rejected before
    // allocating or reading pixels.
    PreprocessConfig cfg640;
    cfg640.input_image_h = 640;
    cfg640.input_image_w = 640;
    cfg640.image_mean = {0.0F, 0.0F, 0.0F};
    cfg640.image_std = {1.0F, 1.0F, 1.0F};
    cfg640.pixel_scale = 1.0F;
    const float dummy = 0.0F;
    expect_throw([&] { preprocess_image(&dummy, 20000, 20000, cfg640); },
                 "oversized resize working memory rejected before allocation");
}

void test_postprocess_and_nms() {
    // Stable sigmoid does not overflow on extreme negative logits.
    check(std::isfinite(stable_sigmoid(-1000.0F)) && stable_sigmoid(-1000.0F) == 0.0F,
          "stable_sigmoid(-1000) == 0");
    check(std::isfinite(stable_sigmoid(1000.0F)) && stable_sigmoid(1000.0F) == 1.0F,
          "stable_sigmoid(1000) == 1");

    // Two overlapping boxes of class 0 (should NMS to 1) + one overlapping box of class 1 (kept).
    const std::vector<std::string> classes = {"car", "sky"};
    // 3 queries x 2 classes
    const std::vector<float> logits = {
        2.0F,  -5.0F, // q0: car high
        1.0F,  -5.0F, // q1: car overlapping q0 -> suppressed
        -5.0F, 1.5F,  // q2: sky overlapping q0 -> different class, kept
    };
    const std::vector<float> coords = {
        0.5F, 0.5F, 0.4F, 0.4F, // q0: [30, 30, 70, 70] on 100x100
        0.5F, 0.5F, 0.4F, 0.4F, // q1: identical box -> IoU 1.0
        0.5F, 0.5F, 0.4F, 0.4F, // q2: same box, class 1
    };
    const auto dets =
        postprocess_detections(logits.data(), coords.data(), 3, classes, 100, 100, 0.5F, 0.5F, 3);
    check(dets.size() == 2, "per-class NMS keeps 1 car and 1 sky");
    check(dets[0].label == "car" && dets[1].label == "sky", "sorted descending by score");
    check(std::abs(dets[0].box.x_min - 30.0F) < 1e-4F &&
              std::abs(dets[0].box.x_max - 70.0F) < 1e-4F,
          "box coordinates scaled accurately");

    // Non-finite logit rejected.
    std::vector<float> bad_logits = logits;
    bad_logits[0] = std::numeric_limits<float>::infinity();
    expect_throw(
        [&] {
            postprocess_detections(bad_logits.data(), coords.data(), 3, classes, 100, 100, 0.5F,
                                   0.5F, 3);
        },
        "Inf logit rejected");
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 3 && std::string(argv[1]) == "--batch-encode") {
        std::ifstream tok_file(argv[2], std::ios::binary);
        if (!tok_file) {
            std::cerr << "unable to read tokenizer file: " << argv[2] << '\n';
            return 2;
        }
        std::ostringstream tok_buf;
        tok_buf << tok_file.rdbuf();
        ClipBpeTokenizer tok(tok_buf.str());
        std::ostringstream in_buf;
        in_buf << std::cin.rdbuf();
        const auto prompts = nlohmann::json::parse(in_buf.str());
        nlohmann::json out = nlohmann::json::array();
        for (const auto& item : prompts) {
            const auto enc = tok.encode(item.get<std::string>());
            out.push_back({{"input_ids", enc.input_ids},
                           {"attention_length", enc.attention_length},
                           {"eos_index", enc.eos_index}});
        }
        std::cout << out.dump() << '\n';
        return 0;
    }
    test_tokenizer();
    test_prompt_and_task();
    test_preprocess();
    test_postprocess_and_nms();
    std::cout << "omdet_turbo frontend tests passed\n";
    return 0;
}
