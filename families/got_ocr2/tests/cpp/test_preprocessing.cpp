/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/got_ocr2/runtime/image.h"
#include "families/got_ocr2/runtime/submission.h"
#include "families/got_ocr2/runtime/tokenizer.h"

#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string_view>

namespace {
void require(bool valid, const char* message) {
    if (!valid)
        throw std::runtime_error(message);
}

template <typename Callback>
void require_rejection(Callback callback, const char* message) {
    try {
        callback();
    } catch (const std::exception&) {
        return;
    }
    throw std::runtime_error(message);
}

struct SubmissionState {
    bool submitted{};
    bool drained{};
    bool destroyed{};
};

struct FailedModule {
    FailedModule(SubmissionState& state, bool fail_sync) : state(state), fail_sync(fail_sync) {}

    SubmissionState& state;
    bool fail_sync;

    ~FailedModule() { state.destroyed = true; }

    int forward(const int&) {
        state.submitted = true;
        throw std::invalid_argument("backend submission failed");
    }

    void sync() {
        if (!state.submitted || state.destroyed)
            throw std::logic_error("stream drained at the wrong time");
        state.drained = true;
        if (fail_sync)
            throw std::runtime_error("stream failed");
    }
};

void submission_contract() {
    for (const bool fail_sync : {false, true}) {
        SubmissionState state;
        auto module = std::make_unique<FailedModule>(state, fail_sync);
        bool reload_required = false;
        try {
            trtmc::got_ocr2::submit(module, 0);
        } catch (const std::runtime_error& error) {
            const std::string_view message(error.what());
            reload_required = message.find("reload") != message.npos &&
                              message.find("backend submission failed") != message.npos;
        } catch (const std::invalid_argument&) {
            throw std::runtime_error("Backend submission failure was reported as invalid input");
        }
        require(reload_required,
                "Submission failure did not preserve the diagnostic and reload requirement");
        require(state.drained, "Failed submission did not attempt to drain its stream");
        require(state.destroyed && !module, "Failed module remains available for reuse");
    }
}

void image_contract() {
    using namespace trtmc;
    using namespace trtmc::got_ocr2;
    const std::array<std::uint8_t, 6> data{0, 64, 255, 0, 64, 255};
    internal::ImageView view{};
    view.data = data.data();
    view.byte_size = data.size();
    view.height = 1;
    view.width = 2;
    view.channels = 3;
    view.format = internal::ImageFormat::UInt8;
    ImageConfig config;
    config.mean = {0, 0.25F, 0.5F};
    config.standard_deviation = {1, 1, 0.25F};
    const auto result = preprocess(view, config);
    constexpr std::size_t area = kImageSize * kImageSize;
    require(result.size() == 3 * area, "Non-square input did not resize to the fixed canvas");
    for (std::size_t pixel = 0; pixel < area; ++pixel) {
        require(result[pixel] == 0.0F, "Red channel differs");
        require(std::abs(result[pixel + area] - (64.F / 255.F - 0.25F)) < 1e-7F,
                "Green channel differs");
        require(result[pixel + 2 * area] == 2.0F, "Blue channel differs");
    }
    view.width = std::numeric_limits<std::uint32_t>::max();
    require_rejection([&] { preprocess(view, config); }, "Oversized width accepted");
    view.width = 2;
    --view.byte_size;
    require_rejection([&] { preprocess(view, config); }, "Truncated image accepted");
    const std::array<float, 6> malformed{0, 0, 0, 0, std::numeric_limits<float>::quiet_NaN(), 0};
    view.data = malformed.data();
    view.byte_size = sizeof(malformed);
    view.format = internal::ImageFormat::Float32;
    require_rejection([&] { preprocess(view, config); }, "NaN input accepted");
}

void bicubic_contract() {
    using namespace trtmc;
    using namespace trtmc::got_ocr2;
    constexpr unsigned width = 1093;
    constexpr unsigned height = 9;
    constexpr std::array<unsigned, 3> phases{0, 47, 103};
    std::vector<std::uint8_t> rgb(width * height * phases.size());
    for (unsigned y = 0; y < height; ++y)
        for (unsigned x = 0; x < width; ++x)
            for (unsigned channel = 0; channel < phases.size(); ++channel)
                rgb[(y * width + x) * phases.size() + channel] =
                    static_cast<std::uint8_t>(31 * x + 29 * y + phases[channel]);

    const auto output =
        preprocess({rgb.data(), rgb.size(), height, width, 3, internal::ImageFormat::UInt8},
                   {1.0 / 255.0, {0, 0, 0}, {1, 1, 1}});
    // FNV-1a of all CHW bytes from Pillow 13.0.0 RGB resize, BICUBIC.
    // Width shrinks and height grows, exercising both filter regimes and byte rounding.
    std::uint64_t hash = 14695981039346656037ULL;
    for (float value : output)
        hash = (hash ^ static_cast<std::uint8_t>(std::lround(value * 255))) * 1099511628211ULL;
    require(hash == 0xc1eadf9fb58a7665ULL, "Mixed-scale bicubic pixels differ from Pillow");
}

void token_contract() {
    using trtmc::got_ocr2::Tokenizer;
    const Tokenizer tokenizer(
        R"({"model":{"type":"BPE","vocab":{"Ã":0,"©":1,"z":2}},"decoder":{"type":"ByteLevel"},"added_tokens":[{"content":"<eos>","id":3,"special":true}]})",
        4);
    require(tokenizer.decode({0, 1, 3, 2}) == "éz", "Split UTF-8 or EOS decoded differently");
    const Tokenizer chart(
        R"({"model":{"type":"BPE","vocab":{"a":0}},"decoder":{"type":"ByteLevel"},"added_tokens":[{"content":"<|extra_0|>","id":1,"special":false},{"content":"Ã©","id":2,"special":false},{"content":"漢","id":3,"special":false}]})",
        4);
    require(chart.decode({0, 1, 2, 3}) == "a<|extra_0|>é漢",
            "Ordinary added tokens differ from ByteLevel");
    require_rejection(
        [] {
            Tokenizer(
                R"({"model":{"type":"BPE","vocab":{"a":0}},"decoder":{"type":"ByteLevel"},"added_tokens":[{"content":"x","id":1,"special":1}]})",
                2);
        },
        "Non-boolean added-token flag accepted");
    require(tokenizer.decode({0}) == "�", "Truncated sequence did not produce replacement");
    require_rejection([&] { tokenizer.decode({4}); }, "Out-of-range token accepted");
    require_rejection(
        [] {
            Tokenizer(
                R"({"model":{"type":"BPE","vocab":{"a":0,"b":0}},"decoder":{"type":"ByteLevel"},"added_tokens":[]})",
                2);
        },
        "Duplicate ID accepted");
    require_rejection(
        [] {
            Tokenizer(
                R"({"model":{"type":"BPE","vocab":{"a":0.5}},"decoder":{"type":"ByteLevel"},"added_tokens":[]})",
                1);
        },
        "Fractional ID accepted");
}
void decode_checkpoint(const char* path) {
    std::ifstream input(path);
    require(input.is_open(), "Could not open tokenizer document");
    const std::string document((std::istreambuf_iterator<char>(input)),
                               std::istreambuf_iterator<char>());
    const trtmc::got_ocr2::Tokenizer tokenizer(document, 151860);
    const auto ids = nlohmann::json::parse(std::cin).get<std::vector<std::vector<std::int32_t>>>();
    auto outputs = nlohmann::json::array();
    for (const auto& sequence : ids)
        outputs.push_back(tokenizer.decode(sequence));
    std::cout << outputs.dump() << '\n';
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2) {
            decode_checkpoint(argv[1]);
            return 0;
        }
        require(argc == 1, "Expected at most one tokenizer document");
        submission_contract();
        image_contract();
        bicubic_contract();
        token_contract();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
