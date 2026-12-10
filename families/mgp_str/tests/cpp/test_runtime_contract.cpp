/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/mgp_str/runtime/decoder.h"
#include "families/mgp_str/runtime/image_preprocess.h"
#include "families/mgp_str/runtime/pipeline.h"
#include "families/mgp_str/tests/cpp/goldens.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>

namespace {

int g_failures = 0;

void check(bool condition, const std::string& label) {
    if (!condition) {
        std::cerr << "FAIL: " << label << '\n';
        ++g_failures;
    }
}

template <typename Exception>
void check_throws(const std::function<void()>& call, const std::string& label) {
    try {
        call();
    } catch (const Exception&) {
        return;
    }
    check(false, label + " must throw");
}

std::vector<std::uint8_t> make_pattern(int height, int width) {
    std::vector<std::uint8_t> rgb(static_cast<std::size_t>(height) * width * 3);
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x)
            for (int c = 0; c < 3; ++c)
                rgb[(static_cast<std::size_t>(y) * width + x) * 3 + c] =
                    static_cast<std::uint8_t>((y * 31 + x * 17 + c * 7 + (x * y) % 13) % 256);
    return rgb;
}

std::uint32_t compute_checksum(const std::vector<std::uint8_t>& values) {
    std::uint64_t total = 0;
    for (const auto value : values)
        total = (total * 1000003 + value) % (std::uint64_t{1} << 32);
    return static_cast<std::uint32_t>(total);
}

trtmc::internal::ImageView make_u8_view(const std::vector<std::uint8_t>& data, int h, int w,
                                        std::uint32_t channels = 3) {
    trtmc::internal::ImageView img;
    img.data = data.data();
    img.byte_size = data.size();
    img.height = static_cast<std::uint32_t>(h);
    img.width = static_cast<std::uint32_t>(w);
    img.channels = channels;
    img.format = trtmc::internal::ImageFormat::UInt8;
    return img;
}

void test_pillow_resize_parity() {
    for (const auto& item : mgp_str_goldens::resize_cases()) {
        const auto src = make_pattern(item.height, item.width);
        const auto resized =
            trtmc::mgp_str::resize_pillow(src.data(), item.height, item.width, item.output_height,
                                          item.output_width, item.resample);
        const auto name = "Pillow resample=" + std::to_string(item.resample) + " " +
                          std::to_string(item.height) + "x" + std::to_string(item.width) + " -> " +
                          std::to_string(item.output_height) + "x" +
                          std::to_string(item.output_width);
        check(compute_checksum(resized) == item.checksum, name);
        if (!item.values.empty())
            check(resized == item.values, name + " exact bytes");
    }
    // Tall 120x60 -> 32x128 uses Pillow 13's vertical-first order and differs from
    // horizontal-first.
    const auto tall_src = make_pattern(120, 60);
    const auto pillow13_order = trtmc::mgp_str::resize_pillow(tall_src.data(), 120, 60, 32, 128, 3);
    const auto horiz_first_mid =
        trtmc::mgp_str::resize_pillow(tall_src.data(), 120, 60, 120, 128, 3);
    const auto horiz_first =
        trtmc::mgp_str::resize_pillow(horiz_first_mid.data(), 120, 128, 32, 128, 3);
    check(pillow13_order != horiz_first,
          "120x60 -> 32x128 vertical-first pass order is distinct from horizontal-first");

    // 5000x3000 -> 32x4096 has source=15M <= 16.7M and vertical-first intermediate 32x3000=96k
    // <= 16.7M even though the unused horizontal-first intermediate 5000x4096=20.48M would exceed
    // the cap.
    const std::vector<std::uint8_t> tall_wide_src(5000ULL * 3000 * 3, 127);
    const auto tall_wide_out =
        trtmc::mgp_str::resize_pillow(tall_wide_src.data(), 5000, 3000, 32, 4096, 2);
    check(tall_wide_out.size() == 32ULL * 4096 * 3,
          "5000x3000 -> 32x4096 checks only selected vertical-first intermediate");

    const std::vector<std::uint8_t> one(3, 128);
    check_throws<std::invalid_argument>(
        [&] { trtmc::mgp_str::resize_pillow(one.data(), 1, 1, 1, 1, 1); },
        "unsupported nearest filter");
}

void test_rescale_and_normalize_parity() {
    std::vector<std::uint8_t> strip(256 * 3);
    for (int level = 0; level < 256; ++level)
        for (int c = 0; c < 3; ++c)
            strip[static_cast<std::size_t>(level) * 3 + c] = static_cast<std::uint8_t>(level);

    trtmc::mgp_str::PreprocessConfig no_norm;
    no_norm.height = 1;
    no_norm.width = 256;
    no_norm.resample = 3;
    no_norm.do_normalize = false;
    const auto rescaled = trtmc::mgp_str::preprocess(make_u8_view(strip, 1, 256), no_norm);
    bool rescaled_ok = rescaled.size() == 3 * 256;
    for (int c = 0; rescaled_ok && c < 3; ++c) {
        for (int level = 0; level < 256; ++level) {
            std::uint32_t bits = 0;
            std::memcpy(&bits, &rescaled[static_cast<std::size_t>(c) * 256 + level], sizeof(bits));
            rescaled_ok = rescaled_ok && bits == mgp_str_goldens::rescaled_bits[level];
        }
    }
    check(rescaled_ok, "do_normalize=false rescale is bit-identical to numpy");

    trtmc::mgp_str::PreprocessConfig with_norm = no_norm;
    with_norm.do_normalize = true;
    with_norm.image_mean = {0.5F, 0.5F, 0.5F};
    with_norm.image_std = {0.5F, 0.5F, 0.5F};
    const auto normed = trtmc::mgp_str::preprocess(make_u8_view(strip, 1, 256), with_norm);
    bool normed_ok = normed.size() == 3 * 256;
    for (int c = 0; normed_ok && c < 3; ++c) {
        for (int level = 0; level < 256; ++level) {
            std::uint32_t bits = 0;
            std::memcpy(&bits, &normed[static_cast<std::size_t>(c) * 256 + level], sizeof(bits));
            normed_ok = normed_ok && bits == mgp_str_goldens::normalized_bits[level];
        }
    }
    check(normed_ok, "do_normalize=true rescale+normalize is bit-identical to numpy");
}

void test_image_formats_and_bounds() {
    const std::vector<std::uint8_t> gray{15, 240};
    check(trtmc::mgp_str::to_rgb8(make_u8_view(gray, 1, 2, 1)) ==
              std::vector<std::uint8_t>({15, 15, 15, 240, 240, 240}),
          "grayscale replication");
    const std::vector<std::uint8_t> rgba{10, 20, 30, 0, 40, 50, 60, 255};
    check(trtmc::mgp_str::to_rgb8(make_u8_view(rgba, 1, 2, 4)) ==
              std::vector<std::uint8_t>({10, 20, 30, 40, 50, 60}),
          "RGBA drops alpha");

    std::vector<float> floats(256 * 3);
    for (std::size_t idx = 0; idx < floats.size(); ++idx)
        floats[idx] = static_cast<float>(idx / 3) / 255.0F;
    trtmc::internal::ImageView fview;
    fview.data = floats.data();
    fview.byte_size = floats.size() * sizeof(float);
    fview.height = 1;
    fview.width = 256;
    fview.channels = 3;
    fview.format = trtmc::internal::ImageFormat::Float32;
    const auto levels = trtmc::mgp_str::to_rgb8(fview);
    bool exact = levels.size() == floats.size();
    for (std::size_t idx = 0; exact && idx < levels.size(); ++idx)
        exact = exact && levels[idx] == idx / 3;
    check(exact, "float32 [0, 1] recovers exact 8-bit levels");

    // Values immediately below (k - 0.5) / 255 must round down to k - 1 without float32
    // double-rounding.
    std::vector<float> half_step(3);
    for (int k = 1; k < 256; ++k) {
        const double threshold = (static_cast<double>(k) - 0.5) / 255.0;
        float below = static_cast<float>(threshold);
        while (static_cast<double>(below) >= threshold)
            below = std::nextafter(below, 0.0F);
        float above = static_cast<float>(threshold);
        while (static_cast<double>(above) < threshold)
            above = std::nextafter(above, 1.0F);
        half_step = {below, above, below};
        trtmc::internal::ImageView hv{half_step.data(),
                                      half_step.size() * sizeof(float),
                                      1,
                                      1,
                                      3,
                                      trtmc::internal::ImageFormat::Float32};
        const auto rounded = trtmc::mgp_str::to_rgb8(hv);
        if (rounded.size() != 3 || rounded[0] != static_cast<std::uint8_t>(k - 1) ||
            rounded[1] != static_cast<std::uint8_t>(k)) {
            check(false, "half-step boundary at k=" + std::to_string(k));
            break;
        }
    }

    for (const float bad : {-0.01F, 1.01F, std::numeric_limits<float>::quiet_NaN(),
                            std::numeric_limits<float>::infinity()}) {
        floats[7] = bad;
        check_throws<std::invalid_argument>([&] { trtmc::mgp_str::to_rgb8(fview); },
                                            "out-of-range or non-finite float32 pixel");
    }
    floats[7] = 0.0F;

    // Float32 RGBA must validate alpha in [0, 1] and finite before discarding it.
    for (const float bad_alpha : {-0.1F, 1.5F, std::numeric_limits<float>::quiet_NaN(),
                                  std::numeric_limits<float>::infinity()}) {
        std::vector<float> rgba_f{0.2F, 0.4F, 0.6F, bad_alpha};
        trtmc::internal::ImageView rgba_view{rgba_f.data(),
                                             rgba_f.size() * sizeof(float),
                                             1,
                                             1,
                                             4,
                                             trtmc::internal::ImageFormat::Float32};
        check_throws<std::invalid_argument>([&] { trtmc::mgp_str::to_rgb8(rgba_view); },
                                            "invalid float32 RGBA alpha");
    }

    check_throws<std::invalid_argument>(
        [&] { trtmc::mgp_str::to_rgb8(make_u8_view(gray, 1, 1, 2)); }, "two-channel image");
    check_throws<std::invalid_argument>(
        [&] { trtmc::mgp_str::to_rgb8(make_u8_view(gray, 0, 2, 1)); }, "zero-height image");
    check_throws<std::invalid_argument>(
        [&] {
            trtmc::internal::ImageView huge{gray.data(), 0, 8192,
                                            4096,        3, trtmc::internal::ImageFormat::UInt8};
            (void)trtmc::mgp_str::to_rgb8(huge);
        },
        "oversized 8192x4096 image exceeds 16M pixel cap");
}

void test_utf8_replacement() {
    for (const auto& item : mgp_str_goldens::utf8_cases) {
        const auto actual =
            trtmc::mgp_str::utf8_replace_invalid(std::string_view(item.bytes, item.size));
        check(actual == item.expected, "utf8_replace_invalid size=" + std::to_string(item.size));
    }
}

trtmc::mgp_str::MultiGranularityDecoder build_synthetic_decoder() {
    std::vector<std::string> char_vocab{"[GO]", "[s]", "h", "o", "u", "s", "e", "\xc3\xa9"};

    // Build a valid 50257-entry GPT-2 byte-level vocabulary:
    // 0='!', 1='"', 2='#', 3..258 = remaining single-byte tokens, plus multi-byte entries.
    std::vector<std::string> bpe_vocab;
    bpe_vocab.reserve(50257);
    auto encode_gpt2_byte = [](int byte) -> std::string {
        int next = 256;
        for (int b = 0; b < 256; ++b) {
            const bool printable =
                (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
            const int cp = printable ? b : next++;
            if (b == byte) {
                if (cp < 0x80)
                    return std::string(1, static_cast<char>(cp));
                std::string u8;
                u8.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                u8.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                return u8;
            }
        }
        return {};
    };
    auto push_range = [&](int lo, int hi) {
        for (int b = lo; b <= hi; ++b)
            bpe_vocab.push_back(encode_gpt2_byte(b));
    };
    push_range(33, 126);
    push_range(161, 172);
    push_range(174, 255);
    for (int b = 0; b < 256; ++b) {
        const bool printable =
            (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        if (!printable)
            bpe_vocab.push_back(encode_gpt2_byte(b));
    }
    // 256 = "ticket", 257 = " world" (Ġworld), 258 = partial UTF-8 0xE2 0x82, 259 = 0xAC!
    bpe_vocab.push_back("ticket");
    bpe_vocab.push_back(encode_gpt2_byte(' ') + "world");
    bpe_vocab.push_back(encode_gpt2_byte(0xE2) + encode_gpt2_byte(0x82));
    bpe_vocab.push_back(encode_gpt2_byte(0xAC) + "!");
    while (bpe_vocab.size() < 50256)
        bpe_vocab.push_back("tok_" + std::to_string(bpe_vocab.size()));
    bpe_vocab.push_back("<|endoftext|>"); // id 50256

    std::vector<std::string> wp_vocab(30522);
    for (std::size_t i = 0; i < wp_vocab.size(); ++i)
        wp_vocab[i] = "t" + std::to_string(i);
    wp_vocab[0] = "[PAD]";
    wp_vocab[100] = "[UNK]";
    wp_vocab[101] = "[CLS]";
    wp_vocab[102] = "[SEP]"; // id 102 = EOS
    wp_vocab[103] = "[MASK]";
    wp_vocab[200] = "house";
    wp_vocab[201] = "##s";
    wp_vocab[202] = "###";

    // Also verify duplicate and missing-byte rejections with diagnostics.
    {
        auto dup_char = char_vocab;
        dup_char[3] = dup_char[2];
        try {
            (void)trtmc::mgp_str::MultiGranularityDecoder(dup_char, bpe_vocab, wp_vocab);
            check(false, "duplicate char vocab must throw");
        } catch (const std::invalid_argument& err) {
            check(std::string(err.what()).find("duplicate") != std::string::npos,
                  "duplicate char diagnostic");
        }

        auto missing_byte_bpe = bpe_vocab;
        missing_byte_bpe[10] = "missing_single_byte_replacement";
        try {
            (void)trtmc::mgp_str::MultiGranularityDecoder(char_vocab, missing_byte_bpe, wp_vocab);
            check(false, "missing GPT-2 byte token must throw");
        } catch (const std::invalid_argument& err) {
            check(std::string(err.what()).find("missing required byte") != std::string::npos,
                  "missing GPT-2 byte diagnostic");
        }

        auto dup_wp = wp_vocab;
        dup_wp[205] = "house";
        try {
            (void)trtmc::mgp_str::MultiGranularityDecoder(char_vocab, bpe_vocab, dup_wp);
            check(false, "duplicate wp vocab must throw");
        } catch (const std::invalid_argument& err) {
            check(std::string(err.what()).find("duplicate") != std::string::npos,
                  "duplicate wp diagnostic");
        }

        auto swapped_bpe = bpe_vocab;
        std::swap(swapped_bpe[10], swapped_bpe[11]);
        try {
            (void)trtmc::mgp_str::MultiGranularityDecoder(char_vocab, swapped_bpe, wp_vocab);
            check(false, "swapped GPT-2 canonical byte IDs must throw");
        } catch (const std::invalid_argument& err) {
            check(std::string(err.what()).find("canonical order") != std::string::npos,
                  "swapped GPT-2 canonical order diagnostic");
        }

        auto bad_wp_mask = wp_vocab;
        bad_wp_mask[103] = "not_mask";
        try {
            (void)trtmc::mgp_str::MultiGranularityDecoder(char_vocab, bpe_vocab, bad_wp_mask);
            check(false, "BERT [MASK] slot mismatch must throw");
        } catch (const std::invalid_argument& err) {
            check(std::string(err.what()).find("BERT uncased") != std::string::npos,
                  "BERT [MASK] slot diagnostic");
        }
    }

    return trtmc::mgp_str::MultiGranularityDecoder(std::move(char_vocab), std::move(bpe_vocab),
                                                   std::move(wp_vocab));
}

void test_multi_granularity_decoder() {
    const auto decoder = build_synthetic_decoder();

    // WordPiece subword joining & leading ## / ### semantics matching MgpstrProcessor.wp_decode.
    check(decoder.decode_wp_ids({200, 201, 102}) == "houses[SEP]", "wp joins ##s");
    check(decoder.decode_wp_ids({200, 202, 102}) == "house#[SEP]", "wp strips leading ## from ###");
    check(decoder.decode_wp_ids({202, 200, 102}) == "###house[SEP]",
          "wp keeps leading ### at position 0");
    check(decoder.decode_wp_ids({101, 201, 102}) == "[CLS]s[SEP]", "wp strips ## after [CLS]");

    // BPE multi-token UTF-8 assembly and <|endoftext|> boundary flushing.
    check(decoder.decode_bpe_ids({258, 259, 2}) == "\xe2\x82\xac!#",
          "bpe joins split multi-byte UTF-8 across tokens");
    check(decoder.decode_bpe_ids({258, 50256, 259, 2}) == "\xef\xbf\xbd<|endoftext|>\xef\xbf\xbd!#",
          "bpe flushes incomplete UTF-8 around <|endoftext|>");

    constexpr int kLen = 5;
    std::vector<float> char_logits(kLen * 8, -15.0F);
    std::vector<float> bpe_logits(kLen * 50257, -15.0F);
    std::vector<float> wp_logits(kLen * 30522, -15.0F);

    auto set_seq = [](std::vector<float>& buf, std::size_t vocab, const std::vector<int>& ids,
                      float peak) {
        std::fill(buf.begin(), buf.end(), -15.0F);
        for (std::size_t t = 0; t < ids.size(); ++t)
            buf[t * vocab + static_cast<std::size_t>(ids[t])] = peak;
    };

    // 1) Character head wins ("ho")
    set_seq(char_logits, 8, {0, 2, 3, 1, 1}, 25.0F);
    set_seq(bpe_logits, 50257, {0, 256, 2, 2, 2}, -14.5F);
    set_seq(wp_logits, 30522, {0, 200, 102, 102, 102}, -14.5F);
    auto out = decoder.decode_logits(char_logits.data(), bpe_logits.data(), wp_logits.data(), kLen);
    check(out.generated_text == "ho" && out.char_pred == "ho", "char head wins with highest score");

    // 2) BPE head wins ("ticket")
    set_seq(char_logits, 8, {0, 2, 3, 1, 1}, -14.5F);
    set_seq(bpe_logits, 50257, {0, 256, 2, 2, 2}, 30.0F);
    set_seq(wp_logits, 30522, {0, 200, 102, 102, 102}, -14.5F);
    out = decoder.decode_logits(char_logits.data(), bpe_logits.data(), wp_logits.data(), kLen);
    check(out.generated_text == "ticket" && out.bpe_pred == "ticket", "bpe head wins");

    // 3) WordPiece head wins ("houses")
    set_seq(char_logits, 8, {0, 2, 3, 1, 1}, -14.5F);
    set_seq(bpe_logits, 50257, {0, 256, 2, 2, 2}, -14.5F);
    set_seq(wp_logits, 30522, {0, 200, 201, 102, 102}, 30.0F);
    out = decoder.decode_logits(char_logits.data(), bpe_logits.data(), wp_logits.data(), kLen);
    check(out.generated_text == "houses" && out.wp_pred == "houses", "wp head wins");

    // 4) EOS absent: drops last UTF-8 code point (matching s[:-1]) and sets score=0, tie -> char
    // wins
    set_seq(char_logits, 8, {0, 2, 3, 4, 7}, 20.0F); // "houé" without [s] -> "hou", score=0
    set_seq(bpe_logits, 50257, {0, 256, 256, 256, 256}, 20.0F); // no '#' -> score=0
    set_seq(wp_logits, 30522, {0, 200, 200, 200, 200}, 20.0F);  // no '[SEP]' -> score=0
    out = decoder.decode_logits(char_logits.data(), bpe_logits.data(), wp_logits.data(), kLen);
    check(out.score == 0.0F && out.char_pred == "hou" && out.generated_text == "hou",
          "missing EOS drops last UTF-8 code point, yields score=0, and tie picks char first");

    // 5) Non-finite logit at row 0 and at row > 0 rejected
    char_logits[0] = std::numeric_limits<float>::quiet_NaN();
    check_throws<std::runtime_error>(
        [&] {
            decoder.decode_logits(char_logits.data(), bpe_logits.data(), wp_logits.data(), kLen);
        },
        "NaN logit at step 0");
    char_logits[0] = 0.0F;
    wp_logits[2 * 30522 + 5] = std::numeric_limits<float>::infinity();
    check_throws<std::runtime_error>(
        [&] {
            decoder.decode_logits(char_logits.data(), bpe_logits.data(), wp_logits.data(), kLen);
        },
        "Inf logit at step 2");
}

void test_strict_json_config() {
    const std::string valid_json = R"({
        "precision": "fp32",
        "image_height": 32,
        "image_width": 128,
        "resample": 3,
        "rescale_factor": 0.00392156862745098,
        "do_normalize": false,
        "image_mean": [0.0, 0.0, 0.0],
        "image_std": [1.0, 1.0, 1.0],
        "max_token_length": 27,
        "num_character_labels": 38,
        "num_bpe_labels": 50257,
        "num_wordpiece_labels": 30522
    })";
    const auto cfg = trtmc::mgp_str::parse_runtime_config(valid_json);
    check(cfg.preprocess.height == 32 && cfg.preprocess.width == 128 && cfg.max_token_length == 27,
          "valid runtime.json parses");

    // Raw NUL inside iterator-range JSON must be rejected.
    std::string with_nul = valid_json + " ";
    with_nul.back() = '\0';
    check_throws<std::runtime_error>([&] { trtmc::mgp_str::parse_runtime_config(with_nul); },
                                     "raw NUL in runtime.json");

    // Duplicate key must be rejected.
    const std::string dup_key = R"({
        "precision": "fp32",
        "precision": "fp16",
        "image_height": 32,
        "image_width": 128,
        "resample": 3,
        "rescale_factor": 0.0039215686,
        "do_normalize": false,
        "image_mean": [0.0, 0.0, 0.0],
        "image_std": [1.0, 1.0, 1.0],
        "max_token_length": 27,
        "num_character_labels": 38,
        "num_bpe_labels": 50257,
        "num_wordpiece_labels": 30522
    })";
    check_throws<std::runtime_error>([&] { trtmc::mgp_str::parse_runtime_config(dup_key); },
                                     "duplicate key in runtime.json");

    // Float 32.0 or boolean true for integer must fail specifically on image_height.
    const std::string target_field = "\"image_height\": 32";
    for (const char* bad_height : {"32.0", "32.5", "true", "null", "0", "999999999999"}) {
        std::string mutated = valid_json;
        const auto pos = mutated.find(target_field);
        check(pos != std::string::npos, "located image_height field");
        mutated.replace(pos, target_field.size(), std::string("\"image_height\": ") + bad_height);
        try {
            (void)trtmc::mgp_str::parse_runtime_config(mutated);
            check(false, std::string("bad image_height=") + bad_height + " must throw");
        } catch (const std::runtime_error& err) {
            check(std::string(err.what()).find("image_height") != std::string::npos,
                  std::string("diagnostic names image_height for ") + bad_height);
        }
    }

    // Oversized valid JSON section and out-of-range double (> FLT_MAX) must fail cleanly.
    const std::string huge_json = valid_json.substr(0, valid_json.size() - 1) +
                                  std::string(trtmc::mgp_str::kMaxRuntimeJsonBytes, ' ') + "}";
    try {
        (void)trtmc::mgp_str::parse_runtime_config(huge_json);
        check(false, "oversized runtime.json must throw");
    } catch (const std::runtime_error& err) {
        check(std::string(err.what()).find("exceeds maximum section size") != std::string::npos,
              "oversized runtime.json size diagnostic");
    }
    std::string overflow_mean = valid_json;
    const auto mean_pos = overflow_mean.find("[0.0, 0.0, 0.0]");
    overflow_mean.replace(mean_pos, 15, "[1e300, 0.0, 0.0]");
    check_throws<std::runtime_error>([&] { trtmc::mgp_str::parse_runtime_config(overflow_mean); },
                                     "1e300 image_mean");
    std::string overflow_rescale = valid_json;
    const auto resc_pos = overflow_rescale.find("0.00392156862745098");
    overflow_rescale.replace(resc_pos, 19, "1e300");
    check_throws<std::invalid_argument>(
        [&] { trtmc::mgp_str::parse_runtime_config(overflow_rescale); }, "1e300 rescale_factor");
    const std::string huge_vocab = std::string("{\"char\":[],\"bpe\":[],\"wp\":[]") +
                                   std::string(trtmc::mgp_str::kMaxVocabJsonBytes, ' ') + "}";
    try {
        (void)trtmc::mgp_str::parse_vocabularies(huge_vocab, cfg);
        check(false, "oversized vocabularies.json must throw");
    } catch (const std::runtime_error& err) {
        check(std::string(err.what()).find("exceeds maximum section size") != std::string::npos,
              "oversized vocabularies.json size diagnostic");
    }
}

class FakeTrtModule final : public trtmc::ITrtModule {
  public:
    std::vector<trtmc::TensorInfo> tensors;

    trtmc::TensorMap forward(const trtmc::TensorMap&) override { return {}; }
    trtmc::DeviceTensorMap forward_device(const trtmc::DeviceTensorMap&) override { return {}; }
    void forward_device_async(const trtmc::DeviceTensorMap&) override {}
    void forward_async(const trtmc::TensorMap&) override {}
    void sync() override {}
    cudaStream_t stream() const override { return nullptr; }
    void enable_cuda_graph() override {}
    bool cuda_graph_active() const override { return false; }
    bool cuda_graph_captured() const override { return false; }
    int32_t profile_idx() const override { return 0; }
    std::vector<trtmc::TensorInfo> input_info() const override {
        std::vector<trtmc::TensorInfo> out;
        for (const auto& t : tensors)
            if (t.is_input)
                out.push_back(t);
        return out;
    }
    std::vector<trtmc::TensorInfo> output_info() const override {
        std::vector<trtmc::TensorInfo> out;
        for (const auto& t : tensors)
            if (!t.is_input)
                out.push_back(t);
        return out;
    }
    bool has_input(const std::string& name) const override {
        for (const auto& t : tensors)
            if (t.is_input && t.name == name)
                return true;
        return false;
    }
    bool has_output(const std::string& name) const override {
        for (const auto& t : tensors)
            if (!t.is_input && t.name == name)
                return true;
        return false;
    }
    trtmc::DType tensor_dtype(const std::string& name) const override {
        for (const auto& t : tensors)
            if (t.name == name)
                return t.dtype;
        return trtmc::DType::kInt32;
    }
    std::vector<int64_t> tensor_shape(const std::string& name) const override {
        for (const auto& t : tensors)
            if (t.name == name)
                return t.shape;
        return {};
    }
    std::vector<int64_t> input_profile_shape(const std::string&, int32_t,
                                             trtmc::ProfileShapeSelector) const override {
        return {};
    }
    int32_t optimization_profile_count() const override { return 1; }
    void* device_ptr(const std::string&) const override { return nullptr; }
    void bind_external(const std::string&, void*) override {}
    void bind_external(const std::string&, void*, const std::vector<int64_t>&) override {}
    int32_t input_rank(const std::string& name) const override {
        return static_cast<int32_t>(tensor_shape(name).size());
    }
    bool input_is_dynamic(const std::string&) const override { return false; }
    void reset_execution_context() override {}
    void set_timing_label(std::string) override {}
    bool ok() const override { return true; }
    void keep_alive(std::shared_ptr<void>) override {}
};

void test_verify_engine_io_contract() {
    // Public BundleWriter emits trtmc.provenance.json — verify envelope accepts it and rejects
    // _trtmc.provenance.
    trtmc::BundleInfo env_ok;
    env_ok.format = 1;
    env_ok.family = "mgp_str";
    env_ok.task = "images_text_to_text";
    env_ok.backend = "trt";
    env_ok.sections = {
        {"model.plan", 0, 16},
        {"runtime.json", 16, 16},
        {"vocabularies.json", 32, 16},
        {"vocabulary_provenance.json", 48, 16},
        {"NOTICE", 64, 16},
        {"APACHE_LICENSE_2_0.txt", 80, 16},
        {"trtmc.provenance.json", 96, 16},
    };
    trtmc::mgp_str::validate_bundle_envelope(env_ok);

    trtmc::BundleInfo env_legacy_bad = env_ok;
    env_legacy_bad.sections.back().name = "_trtmc.provenance";
    check_throws<std::runtime_error>(
        [&] { trtmc::mgp_str::validate_bundle_envelope(env_legacy_bad); },
        "legacy _trtmc.provenance rejected");

    // Also verify a serialized BUNDLE v1 file with trtmc.provenance.json opens via BundleReader.
    const std::string header_json =
        R"({"format":1,"family":"mgp_str","task":"images_text_to_text","backend":"trt","sections":{"model.plan":{"offset":0,"length":4},"runtime.json":{"offset":4,"length":2},"vocabularies.json":{"offset":6,"length":2},"vocabulary_provenance.json":{"offset":8,"length":2},"NOTICE":{"offset":10,"length":2},"APACHE_LICENSE_2_0.txt":{"offset":12,"length":2},"trtmc.provenance.json":{"offset":14,"length":2}}})";
    struct TempDirGuard {
        std::filesystem::path dir;
        ~TempDirGuard() {
            if (!dir.empty()) {
                std::error_code ec;
                std::filesystem::remove_all(dir, ec);
            }
        }
    };
    const std::string tmpl =
        (std::filesystem::temp_directory_path() / "mgp_str_env_XXXXXX").string();
    std::vector<char> tmpl_buf(tmpl.begin(), tmpl.end());
    tmpl_buf.push_back('\0');
    const char* created_dir = ::mkdtemp(tmpl_buf.data());
    if (created_dir == nullptr) {
        check(false, "mkdtemp for bundle envelope test");
        return;
    }
    TempDirGuard guard{std::filesystem::path(created_dir)};
    const auto tmp_bundle = guard.dir / "test.bundle";
    {
        std::ofstream out(tmp_bundle, std::ios::binary | std::ios::trunc);
        out.write("BUNDLE\x01\x00", 8);
        const std::uint64_t hlen = header_json.size();
        out.write(reinterpret_cast<const char*>(&hlen), 8);
        out.write(header_json.data(), static_cast<std::streamsize>(header_json.size()));
        out.write("PLAN{}{}{}NAAP{}", 16);
    }
    {
        trtmc::BundleReader reader(tmp_bundle.string());
        trtmc::mgp_str::validate_bundle_envelope(reader.info());
    }

    trtmc::mgp_str::RuntimeConfig cfg;
    FakeTrtModule good;
    good.tensors = {
        {"pixel_values", {1, 3, 32, 128}, trtmc::DType::kFloat32, true},
        {"char_logits", {1, 27, 38}, trtmc::DType::kFloat32, false},
        {"bpe_logits", {1, 27, 50257}, trtmc::DType::kFloat32, false},
        {"wp_logits", {1, 27, 30522}, trtmc::DType::kFloat32, false},
    };
    trtmc::mgp_str::verify_engine_io(good, cfg);

    // Reversed binding direction must be rejected.
    FakeTrtModule reversed = good;
    reversed.tensors[0].is_input = false;
    reversed.tensors[1].is_input = true;
    check_throws<std::runtime_error>([&] { trtmc::mgp_str::verify_engine_io(reversed, cfg); },
                                     "reversed I/O direction");

    // Extra unexpected input must be rejected.
    FakeTrtModule extra_in = good;
    extra_in.tensors.push_back({"extra_input", {1}, trtmc::DType::kFloat32, true});
    check_throws<std::runtime_error>([&] { trtmc::mgp_str::verify_engine_io(extra_in, cfg); },
                                     "extra required input");

    // Wrong output dtype must be rejected.
    FakeTrtModule bad_dtype = good;
    bad_dtype.tensors[1].dtype = trtmc::DType::kFloat16;
    check_throws<std::runtime_error>([&] { trtmc::mgp_str::verify_engine_io(bad_dtype, cfg); },
                                     "fp16 output logit tensor");
}

void test_request_and_run_config_contracts() {
    using namespace trtmc::internal;
    const std::vector<std::uint8_t> rgb(3, 0);
    const ImageView img = make_u8_view(rgb, 1, 1);

    const std::vector<ImagesTextPart> valid_parts{img, TextPartView{""}};
    const std::vector<ImagesTextMessage> valid_msgs{
        {MessageRole::User, {valid_parts.data(), valid_parts.size()}}};
    check(&trtmc::mgp_str::single_image({{valid_msgs.data(), valid_msgs.size()}}) ==
              &std::get<ImageView>(valid_parts[0]),
          "single user image with empty text accepted");

    check_throws<std::invalid_argument>([&] { trtmc::mgp_str::single_image({}); },
                                        "empty messages rejected");

    const std::vector<ImagesTextPart> prompted{img, TextPartView{"OCR this"}};
    const std::vector<ImagesTextMessage> prompted_msgs{
        {MessageRole::User, {prompted.data(), prompted.size()}}};
    check_throws<std::invalid_argument>(
        [&] { trtmc::mgp_str::single_image({{prompted_msgs.data(), prompted_msgs.size()}}); },
        "non-empty prompt rejected");

    const std::vector<ImagesTextPart> two_imgs{img, img};
    const std::vector<ImagesTextMessage> two_msgs{
        {MessageRole::User, {two_imgs.data(), two_imgs.size()}}};
    check_throws<std::invalid_argument>(
        [&] { trtmc::mgp_str::single_image({{two_msgs.data(), two_msgs.size()}}); },
        "two images rejected");

    const std::vector<ImagesTextPart> no_img{TextPartView{""}};
    const std::vector<ImagesTextMessage> blind_msgs{
        {MessageRole::User, {no_img.data(), no_img.size()}}};
    check_throws<std::invalid_argument>(
        [&] { trtmc::mgp_str::single_image({{blind_msgs.data(), blind_msgs.size()}}); },
        "missing image rejected");

    const std::vector<ImagesTextMessage> sys_msgs{
        {MessageRole::System, {no_img.data(), no_img.size()}},
        {MessageRole::User, {valid_parts.data(), valid_parts.size()}}};
    check_throws<std::invalid_argument>(
        [&] { trtmc::mgp_str::single_image({{sys_msgs.data(), sys_msgs.size()}}); },
        "system role rejected");

    trtmc::mgp_str::validate_run_config({});
    const ConfigEntry extra[] = {{"max_new_tokens", std::int64_t{10}}};
    check_throws<ConfigError>([&] { trtmc::mgp_str::validate_run_config(extra); },
                              "unexpected runtime config entry rejected");
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 1) {
        if (argc == 3 && std::string(argv[1]) == "--validate-bundle-envelope") {
            trtmc::BundleReader reader(argv[2]);
            trtmc::mgp_str::validate_bundle_envelope(reader.info());
            return 0;
        }
        std::cerr << "Usage: " << argv[0] << " [--validate-bundle-envelope BUNDLE]\n";
        return 2;
    }
    test_pillow_resize_parity();
    test_rescale_and_normalize_parity();
    test_image_formats_and_bounds();
    test_utf8_replacement();
    test_multi_granularity_decoder();
    test_strict_json_config();
    test_verify_engine_io_contract();
    test_request_and_run_config_contracts();
    if (g_failures != 0) {
        std::cerr << g_failures << " MGP-STR runtime contract check(s) failed\n";
        return 1;
    }
    std::cout << "MGP-STR runtime contract: all checks passed\n";
    return 0;
}
