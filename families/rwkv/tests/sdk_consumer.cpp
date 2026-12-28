/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <charconv>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string_view>
#include <trtmc/trtmc.hpp>
#include <vector>

static std::int32_t number(std::string_view text) {
    std::int32_t value = 0;
    const auto end = text.data() + text.size();
    const auto parsed = std::from_chars(text.data(), end, value);
    if (parsed.ec != std::errc{} || parsed.ptr != end || value < 0)
        throw std::invalid_argument("expected a nonnegative int32");
    return value;
}

static nlohmann::json output(const trtmc::TextContinuationResult& result) {
    const auto ids = result.token_ids();
    std::vector<std::int32_t> tokens;
    for (std::size_t i = 0; i < ids.size(); ++i)
        tokens.push_back(ids[i]);
    return {{"text", result.text()},
            {"token_ids", tokens},
            {"setup_ms", result.setup_ms()},
            {"prefill_ms", result.prefill_ms()},
            {"decode_ms", result.decode_ms()}};
}

template <class Call>
static void expect_error(Call call, int code) {
    try {
        call();
    } catch (const trtmc::Error& error) {
        if (error.code() != code)
            throw;
        return;
    }
    throw std::runtime_error("invalid continuation request accepted");
}

int main(int argc, char** argv) try {
    if (argc < 6)
        throw std::invalid_argument("expected BUNDLE RUNTIME_ROOT PROMPT LIMIT PREFIX_ID ...");
    auto results = [&] {
        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        auto model = trtmc::Model::load(argv[1], options);
        if (model.tasks().size() != 1 || !model.supports<trtmc::TextContinuation>())
            throw std::runtime_error("unexpected RWKV task bindings");
        auto task = model.task<trtmc::TextContinuation>();
        const trtmc::Config config{{"max_new_tokens", std::int64_t{number(argv[4])}}};
        std::vector<std::int32_t> prefix;
        for (int i = 5; i < argc; ++i)
            prefix.push_back(number(argv[i]));

        auto first = task.run({std::string(argv[3])}, config);
        const auto before = output(first);
        expect_error([&] { task.run({std::vector<std::int32_t>{-1}}, config); },
                     TRTMC_INVALID_ARGUMENT);
        expect_error([&] { task.run({prefix}, {{"max_new_tokens", true}}); }, TRTMC_INVALID_CONFIG);
        task.run({std::string("A different prompt")}, {{"max_new_tokens", std::int64_t{1}}});
        auto repeated = task.run({std::move(prefix)}, config);
        if (output(first) != before)
            throw std::runtime_error("a later request changed the retained result");
        return std::make_pair(std::move(first), std::move(repeated));
    }();
    std::cout << output(results.first) << '\n' << output(results.second) << '\n';
    return std::cout ? 0 : 1;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
