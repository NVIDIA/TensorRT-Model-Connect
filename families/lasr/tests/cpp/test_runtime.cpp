/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/lasr/runtime/ctc.h"

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using trtmc::lasr::collapse;
using trtmc::lasr::Geometry;
using trtmc::lasr::mix_mono;
using trtmc::lasr::valid_utf8;
using trtmc::lasr::Vocabulary;

int failures = 0;

void check(bool condition, const char* what) {
    if (!condition) {
        std::printf("FAIL: %s\n", what);
        ++failures;
    }
}

template <class F>
void check_throws(F&& call, const char* what) {
    try {
        call();
    } catch (const std::exception&) {
        return;
    }
    std::printf("FAIL: %s did not throw\n", what);
    ++failures;
}

const char* kValidRuntime = R"({
  "precision": "fp32",
  "sample_rate": 16000,
  "win_length": 400,
  "hop_length": 160,
  "subsampling_conv_kernel_size": 5,
  "subsampling_conv_stride": 2,
  "min_samples": 2320,
  "max_samples": 960000,
  "vocab_size": 512
})";

const char* kValidVocab = R"({
  "blank_id": 0,
  "entries": [
    [0, ""],
    [0, ""],
    [0, ""],
    [0, ""],
    [1, " "],
    [1, " hello"],
    [1, " world"],
    [1, "s"],
    [1, "."]
  ]
})";

void test_geometry() {
    const auto g = Geometry::from_json(kValidRuntime);
    check(!g.bf16, "fp32 precision");
    check(g.sample_rate == 16000, "sample_rate");
    check(g.mel_frames(399) == 0, "mel_frames below win_length");
    check(g.mel_frames(400) == 1, "mel_frames at win_length");
    check(g.mel_frames(2319) == 12, "mel_frames at 2319");
    check(g.mel_frames(2320) == 13, "mel_frames at 2320");
    check(g.output_frames(2319) == 0, "output_frames at 2319");
    check(g.output_frames(2320) == 1, "output_frames at 2320");
    check(g.output_frames(700800) == 1092, "output_frames for 43.8s medasr clip");
    check(g.output_frames(373040) == 580, "output_frames for librispeech clip");

    check_throws([] { Geometry::from_json("[]"); }, "non-object runtime.json");
    try {
        Geometry::from_json(R"({
          "precision": "fp32",
          "precision": "bf16",
          "sample_rate": 16000,
          "win_length": 400,
          "hop_length": 160,
          "subsampling_conv_kernel_size": 5,
          "subsampling_conv_stride": 2,
          "min_samples": 2320,
          "max_samples": 960000,
          "vocab_size": 512
        })");
        std::printf("FAIL: duplicate key in complete runtime.json did not throw\n");
        ++failures;
    } catch (const std::exception& error) {
        check(std::string(error.what()).find("repeats the key") != std::string::npos,
              "duplicate key throws repeats the key");
    }
    check_throws(
        [] {
            Geometry::from_json(R"({
              "precision": "fp16", "sample_rate": 16000, "win_length": 400, "hop_length": 160,
              "subsampling_conv_kernel_size": 5, "subsampling_conv_stride": 2,
              "min_samples": 2320, "max_samples": 960000, "vocab_size": 512
            })");
        },
        "unsupported precision");
    check_throws(
        [] {
            Geometry::from_json(R"({
              "precision": "fp32", "sample_rate": 16000.5, "win_length": 400, "hop_length": 160,
              "subsampling_conv_kernel_size": 5, "subsampling_conv_stride": 2,
              "min_samples": 2320, "max_samples": 960000, "vocab_size": 512
            })");
        },
        "float sample_rate rejected");
    check_throws(
        [] {
            Geometry::from_json(R"({
              "precision": "fp32", "sample_rate": 16000, "win_length": 400, "hop_length": 160,
              "subsampling_conv_kernel_size": 5, "subsampling_conv_stride": 2,
              "min_samples": 2319, "max_samples": 960000, "vocab_size": 512
            })");
        },
        "min_samples yielding zero frames rejected");
    check_throws(
        [] {
            Geometry::from_json(R"({
              "precision": "fp32", "sample_rate": 48000, "win_length": 400, "hop_length": 160,
              "subsampling_conv_kernel_size": 5, "subsampling_conv_stride": 2,
              "min_samples": 2320, "max_samples": 960000, "vocab_size": 512
            })");
        },
        "non-16000 sample_rate rejected");
    check_throws(
        [] {
            std::string with_nul = kValidRuntime;
            with_nul.push_back('\0');
            with_nul += "trailing";
            Geometry::from_json(with_nul);
        },
        "embedded NUL byte in runtime.json rejected");
    check_throws(
        [] {
            std::string with_nul = kValidVocab;
            with_nul.push_back('\0');
            Vocabulary::from_json(with_nul, 9);
        },
        "embedded NUL byte in vocab.json rejected");
    check_throws(
        [] {
            Geometry::from_json(R"({
              "precision": "fp32", "sample_rate": 16000, "win_length": 400, "hop_length": 160,
              "subsampling_conv_kernel_size": 5, "subsampling_conv_stride": 2,
              "min_samples": 5000, "max_samples": 4000, "vocab_size": 512
            })");
        },
        "empty sample range rejected");
    check_throws(
        [] {
            Geometry::from_json(R"({
              "precision": "fp32", "sample_rate": 16000, "win_length": 400, "hop_length": 160,
              "subsampling_conv_kernel_size": 5, "subsampling_conv_stride": 2,
              "min_samples": 2320, "max_samples": 9600001, "vocab_size": 512
            })");
        },
        "max_samples above 600 s cap rejected");
}

void test_mix_mono() {
    const std::vector<float> stereo{1.0F, 3.0F, -2.0F, 4.0F};
    const auto mono = mix_mono(stereo.data(), stereo.size(), 2);
    check(mono.size() == 2 && std::fabs(mono[0] - 2.0F) < 1e-6F &&
              std::fabs(mono[1] - 1.0F) < 1e-6F,
          "stereo downmix average");
    // Double accumulation prevents overflow on large finite float32 samples.
    const std::vector<float> huge{3.0e38F, 3.0e38F};
    const auto huge_mono = mix_mono(huge.data(), huge.size(), 2);
    check(huge_mono.size() == 1 && std::isfinite(huge_mono[0]) && huge_mono[0] > 2.9e38F,
          "double accumulation prevents stereo overflow");
    check_throws([] { mix_mono(nullptr, 2, 1); }, "null samples");
    check_throws([&] { mix_mono(stereo.data(), 3, 2); }, "incomplete stereo frame");
    check_throws([&] { mix_mono(stereo.data(), 4, 0); }, "zero channels");
}

void test_collapse_and_vocabulary() {
    const std::vector<std::int32_t> frames{0, 5, 5, 0, 5, 7, 0, 1, 2, 3, 6, 6, 8, 0};
    const auto ids = collapse(frames.data(), static_cast<std::int64_t>(frames.size()), 0);
    const std::vector<std::int32_t> expected{5, 5, 7, 1, 2, 3, 6, 8};
    check(ids == expected, "greedy CTC collapse");

    const auto vocab = Vocabulary::from_json(kValidVocab, 9);
    check(vocab.blank_id() == 0 && vocab.size() == 9, "vocab metadata");
    check(vocab.decode(ids) == "hello hellos world.", "metaspace decode skips specials");
    check(vocab.decode({0, 1, 2, 3}) == "", "specials only decode empty");
    check(vocab.decode({4, 5}) == " hello", "single leading space stripped only");
    check_throws([&] { vocab.decode({9}); }, "out-of-range id rejected");
    check_throws([&] { vocab.decode({-1}); }, "negative id rejected");

    check(valid_utf8("hello \xE2\x96\x81 world"), "valid utf8");
    check(!valid_utf8("\xC0\xAF"), "overlong utf8 rejected");
    check(!valid_utf8("\xED\xA0\x80"), "surrogate utf8 rejected");
    check(!valid_utf8("\xF4\x90\x80\x80"), "above U+10FFFF rejected");
    check(!valid_utf8("\xE2\x96"), "truncated utf8 rejected");

    check_throws([] { Vocabulary::from_json(kValidVocab, 8); }, "vocab size mismatch");
    check_throws([] { Vocabulary::from_json(R"({"blank_id": 0, "entries": [[0, "x"]]})", 1); },
                 "non-empty skip entry rejected");
    check_throws([] { Vocabulary::from_json(R"({"blank_id": 0, "entries": [[2, "a"]]})", 1); },
                 "unknown entry kind rejected");
}

} // namespace

int main() {
    test_geometry();
    test_mix_mono();
    test_collapse_and_vocabulary();
    if (failures == 0)
        std::printf("PASS: lasr runtime tests\n");
    return failures == 0 ? 0 : 1;
}
