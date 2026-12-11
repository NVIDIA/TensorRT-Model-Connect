/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/allegro/runtime/request_config.h"
#include "families/allegro/runtime/sampling.h"
#include "families/allegro/runtime/t5_tokenizer.h"
#include "families/allegro/runtime/torch_random.h"

#include <charconv>
#include <cmath>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace {

void require(bool value) {
    if (!value)
        throw std::runtime_error("Allegro host test failed");
}

template <typename Callback>
void require_rejection(Callback callback, std::string_view diagnostic) {
    try {
        callback();
    } catch (const std::exception& error) {
        require(std::string_view(error.what()).find(diagnostic) != std::string_view::npos);
        return;
    }
    throw std::runtime_error("Expected Allegro to reject input");
}

void check_tokenizer(const char* tokenizer_path, const char* cases_path) {
    using namespace trtmc::allegro;
    std::ifstream file(tokenizer_path);
    std::ifstream expected(cases_path);
    require(file.good() && expected.good());
    const std::string asset{std::istreambuf_iterator<char>(file), {}};
    const T5Tokenizer tokenizer(asset.data(), asset.size(), 32128);
    const auto cases = nlohmann::json::parse(expected);
    require(cases.is_array() && !cases.empty());
    auto actual = nlohmann::json::array();
    for (const auto& test : cases) {
        const auto prompt = test.at("prompt").get<std::string>();
        std::size_t used = 0;
        const auto ids = tokenizer.encode_padded(normalize_prompt(prompt), 512, used);
        actual.push_back({{"name", test.at("name")}, {"ids", ids}, {"used", used}});
    }
    require_rejection([&] { tokenizer.encode("\xC0\xAF"); }, "UTF-8");
    std::cout << actual.dump() << '\n';
}

void write_noise(std::string_view seed_text, std::string_view count_text,
                 std::string_view steps_text) {
    using namespace trtmc::allegro;
    const auto parse = [](std::string_view text, unsigned long maximum) {
        unsigned long result = 0;
        const auto parsed = std::from_chars(text.data(), text.data() + text.size(), result);
        require(parsed.ec == std::errc{} && parsed.ptr == text.data() + text.size() &&
                result <= maximum);
        return result;
    };
    TorchCpuGenerator generator(parse(seed_text, std::numeric_limits<std::uint32_t>::max()));
    std::vector<float> draw(parse(count_text, 4 * 22 * 90 * 160));
    const auto steps = parse(steps_text, 1000);
    require(draw.size() >= 16 && steps > 0);
    for (unsigned long i = 0; i <= steps; ++i) {
        generator.normal(draw.data(), draw.size());
        for (auto& sample : draw)
            sample = round_to_bf16(sample);
        std::cout.write(reinterpret_cast<const char*>(draw.data()),
                        static_cast<std::streamsize>(draw.size() * sizeof(float)));
        require(std::cout.good());
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 5 && std::string_view(argv[1]) == "--noise") {
        write_noise(argv[2], argv[3], argv[4]);
        return 0;
    }

    if (argc == 3 && std::string_view(argv[1]) == "--schedule") {
        const auto steps = trtmc::allegro::euler_schedule(std::stoi(argv[2]));
        auto payload = nlohmann::json::array();
        for (const auto& step : steps)
            payload.push_back({step.sigma, step.sigma_down, step.sigma_up});
        std::cout << payload.dump() << '\n';
        return 0;
    }
    if (argc == 3) {
        check_tokenizer(argv[1], argv[2]);
        return 0;
    }
    require(argc == 1);
    using namespace trtmc::allegro;
    const auto geometry = parse_runtime_config(R"({"frames":88,"height":720,"width":1280})");
    require(geometry.height == 720 && geometry.width == 1280 && geometry.frames == 88);
    require_rejection([] { parse_runtime_config(R"({"frames":24,"height":520,"width":320})"); },
                      "patches");
    require_rejection([] { parse_runtime_config(R"({"frames":24,"height":320,"width":336})"); },
                      "partial tile");
    require_rejection(
        [] { parse_runtime_config(R"({"frames":24,"frames":24,"height":320,"width":320})"); },
        "duplicate");
    require_rejection(
        [] { parse_runtime_config(R"({"frames":{"value":24},"height":320,"width":320})"); },
        "nested");
    require_rejection([] { parse_runtime_config(R"({"frames":24.0,"height":320,"width":320})"); },
                      "dimension");
    require(normalize_prompt("ZÜRICH Café É") == "zürich café é");
    require(normalize_prompt("").empty());
    require(normalize_prompt("\x1c\x1f").empty());
    require(normalize_prompt("  A\x1c"
                             "B\xc2\xa0") == "a\x1c"
                                             "b");
    require_rejection([] { normalize_prompt("\xC0\xAF"); }, "UTF-8");
    require_rejection(
        [] {
            constexpr char invalid_json[] = "{}\0trailing";
            T5Tokenizer tokenizer(invalid_json, sizeof(invalid_json) - 1);
        },
        "raw NUL");

    const auto steps = euler_schedule(7);
    require(steps.size() == 7 && steps.front().timestep == 999.0F);
    require(steps[1].timestep == 832.5F && steps.back().timestep == 0.0F);
    require(std::abs(steps.front().sigma - 157.40727F) < 0.02F);
    require(steps.back().sigma_up == 0.0F);
    require(euler_schedule(1).front().timestep == 0.0F);
    const EulerStep synthetic{1.0F, 2.0F, 0.0F, 0.0F};
    // The intermediate multiply by 2 overflows F32,
    // although the scheduler's final result is representable from a wider accumulator.
    require(std::isfinite(euler_update(3.0e38F, 2.0e38F, 0.0F, synthetic)));
    // Midpoint ties round to even on each side of the BF16 interval.
    require(round_to_bf16(1.00390625F) == 1.0F);
    require(round_to_bf16(1.01171875F) == 1.015625F);
    require(std::isnan(round_to_bf16(std::numeric_limits<float>::quiet_NaN())));
    require(blend_weight(0, 1, 3, 24, 8) == 0.0F);
    for (int i = 0; i < 8; ++i) {
        require(blend_weight(16 + i, 0, 2, 24, 8) + blend_weight(i, 1, 2, 24, 8) == 1.0F);
    }
    require(blend_weight(23, 1, 2, 24, 8) == 1.0F);
}
