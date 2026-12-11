/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/flex_olmo/runtime/tokenizer.h"
#include "trtmc/language.hpp"
#include "trtmc/text.hpp"

#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace {

nlohmann::json evidence(const trtmc::TextContinuationResult& result) {
    const auto ids = result.token_ids();
    return {{"token_ids", std::vector<std::int32_t>(ids.begin(), ids.end())},
            {"text", std::string(result.text())}};
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 6)
            throw std::invalid_argument(
                "usage: flex_olmo_e2e BUNDLE RUNTIME_ROOT REQUESTS TOKENIZER CAPACITY");
        const int capacity = std::stoi(argv[5]);
        std::ifstream input(argv[3]);
        const auto requests = nlohmann::json::parse(input);
        std::ifstream tokenizer_file(argv[4], std::ios::binary);
        const std::string document((std::istreambuf_iterator<char>(tokenizer_file)),
                                   std::istreambuf_iterator<char>());
        const trtmc::flex_olmo::Tokenizer tokenizer(document, 100352);

        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        const auto model = trtmc::Model::load(argv[1], options);
        const auto task = model.task<trtmc::TextContinuation>();
        auto generate = [&](const nlohmann::json& request) {
            const auto prompt = request.at("prompt").get<std::string>();
            const auto source_ids = tokenizer.encode(prompt);
            const trtmc::Config config{
                {"max_new_tokens", request.at("max_new_tokens").get<std::int64_t>()}};
            auto result = evidence(task.run({source_ids}, config));
            if (evidence(task.run({prompt}, config)) != result)
                throw std::runtime_error("FlexOlmo text and token prefix paths diverged");
            result["source_ids"] = source_ids;
            return result;
        };
        auto results = nlohmann::json::array();
        for (const auto& request : requests)
            results.push_back(generate(request));

        const auto reject = [&](const trtmc::TextContinuationRequest& request,
                                const trtmc::Config& config, std::string_view message,
                                trtmc_status expected = TRTMC_INVALID_ARGUMENT) {
            try {
                (void)task.run(request, config);
            } catch (const trtmc::Error& error) {
                if (error.code() == expected &&
                    std::string_view(error.what()).find(message) != std::string_view::npos)
                    return;
                throw;
            }
            throw std::runtime_error("FlexOlmo accepted an invalid request");
        };
        const auto token = tokenizer.encode("hello").at(0);
        const trtmc::Config one_token{{"max_new_tokens", 1}};
        reject({std::vector<std::int32_t>{token}}, {{"max_new_tokens", capacity + 1}},
               "generation length", TRTMC_INVALID_CONFIG);
        const trtmc::Config full_length{{"max_new_tokens", capacity}};
        reject({std::vector<std::int32_t>{token, token}}, full_length, "token prefix exceeds");
        const auto maximum = task.run({std::vector<std::int32_t>{token}}, full_length);
        if (maximum.token_ids().empty() ||
            maximum.token_ids().size() > static_cast<std::size_t>(capacity))
            throw std::runtime_error(
                "FlexOlmo did not accept a one-token prefix at the generation limit");
        reject({std::vector<std::int32_t>{-1}}, one_token, "input token ID");
        reject({std::vector<std::int32_t>(capacity + 1, token)}, one_token, "token prefix exceeds");
        reject({std::string(16385, 'a')}, one_token, "prompt exceeds tokenizer byte budget");
        std::string oversized_text;
        for (int index = 0; index <= capacity; ++index)
            oversized_text += "<|im_start|>";
        if (tokenizer.encode(oversized_text).size() != static_cast<std::size_t>(capacity + 1))
            throw std::runtime_error("FlexOlmo text boundary fixture has the wrong token count");
        reject({oversized_text}, one_token, "prompt and generation exceed");
        if (task.run({std::vector<std::int32_t>(capacity, token)}, one_token).token_ids().size() !=
            1)
            throw std::runtime_error("FlexOlmo did not process the exact-capacity prefix");
        if (generate(requests.at(0)) != results.at(0))
            throw std::runtime_error("FlexOlmo request state leaked across generations");

        std::cout << results.dump() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
