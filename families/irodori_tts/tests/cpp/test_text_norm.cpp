/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/irodori_tts/runtime/text_norm.h"

#include <iostream>
#include <string>

int main() {
    using namespace trtmc::irodori_tts;

    // Outer brackets stripped, fullwidth punctuation normalized, wave dash -> prolonged mark.
    const std::string a = normalize_text("「こんにちは〜！？」", true);
    if (a != "こんにちはー!?") {
        std::cerr << "Mismatch a: got [" << a << "]\n";
        return 1;
    }

    // Protected tags stay verbatim even with NFKC and bracket stripping.
    const std::string b = normalize_text("<whisper>「静かに…」</whisper> １２３...", true);
    if (b != "<whisper>「静かに…」</whisper> 123…") {
        std::cerr << "Mismatch b: got [" << b << "]\n";
        return 1;
    }

    // Ellipsis collapse: 3+ '…' -> '……', including runs joined after removing decorative chars.
    const std::string c = normalize_text("ええと………", true);
    if (c != "ええと……") {
        std::cerr << "Mismatch c: got [" << c << "]\n";
        return 1;
    }
    const std::string c_sep = normalize_text("ええと…▼……", true);
    if (c_sep != "ええと……") {
        std::cerr << "Mismatch c_sep: got [" << c_sep << "]\n";
        return 1;
    }

    // Tag dropout removes both <tag> and [desc] annotations.
    const auto dropped = tag_dropout_text("<whisper>こんにちは</whisper>[laugh]");
    if (!dropped || *dropped != "こんにちは") {
        std::cerr << "Mismatch tag_dropout_text\n";
        return 1;
    }
    if (tag_dropout_text("普通のテキスト").has_value()) {
        std::cerr << "Expected nullopt when no tags exist\n";
        return 1;
    }
    if (tag_dropout_text("<whisper></whisper>").has_value()) {
        std::cerr << "Expected nullopt when only tags exist\n";
        return 1;
    }

    // Enclosing vs non-enclosing outer brackets and linear-time stripping at the raw byte limit.
    if (strip_outer_brackets("(a)(b)") != "(a)(b)" || strip_outer_brackets("(「a」)") != "a" ||
        strip_outer_brackets("(「a」「b」)") != "「a」「b」") {
        std::cerr << "Mismatch on nested/adjacent outer bracket stripping\n";
        return 1;
    }
    const std::size_t depth = 8190; // 16381 bytes, right at 256 * 64 raw input limit.
    const std::string deep = std::string(depth, '(') + "x" + std::string(depth, ')');
    if (strip_outer_brackets(deep) != "x") {
        std::cerr << "Failed linear-time nested bracket stripping at raw input limit\n";
        return 1;
    }

    // Tag-dense prompt near the 16 KiB raw input limit must restore in a single pass.
    std::string tag_dense;
    tag_dense.reserve(16384);
    for (int i = 0; i < 1600; ++i)
        tag_dense += "[laugh]a";
    const std::string tag_norm = normalize_text(tag_dense, true);
    if (tag_norm != tag_dense) {
        std::cerr << "Mismatch on tag-dense linear-time restoration\n";
        return 1;
    }

    // Outer brackets enclosing protected tags must still strip cleanly without touching tags.
    if (normalize_text("「<whisper>こんにちは〜</whisper>」", true) !=
        "<whisper>こんにちはー</whisper>") {
        std::cerr << "Mismatch on outer brackets enclosing protected tags\n";
        return 1;
    }

    // Adversarial long PUA run combined with dense tags must stay O(N) in both time and memory.
    std::string pua_stress;
    pua_stress.reserve(16000);
    for (int i = 0; i < 4000; ++i)
        pua_stress += "\xEE\x80\x81";
    for (int i = 0; i < 1000; ++i)
        pua_stress += "<w>";
    pua_stress += "\xEE\x80\x80<whisper>静かに</whisper>\xEE\x80\x81\xEE\x80\x80";
    if (normalize_text(pua_stress, true) != pua_stress) {
        std::cerr << "Mismatch on adversarial PUA + dense-tag protection\n";
        return 1;
    }

    // Repeated expanding "a.." replacements near the 16 KiB raw input limit must stay linear-time.
    std::string dot_stress;
    std::string dot_expected;
    dot_stress.reserve(16200);
    dot_expected.reserve(21600);
    for (int i = 0; i < 5400; ++i) {
        dot_stress += "a..";
        dot_expected += "a\xE2\x80\xA6";
    }
    if (normalize_text(dot_stress, true) != dot_expected) {
        std::cerr << "Mismatch on repeated expanding dot replacement\n";
        return 1;
    }
    return 0;
}
