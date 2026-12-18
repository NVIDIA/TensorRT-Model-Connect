/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "trtmc/decision.hpp"

#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <nlohmann/json.hpp>

extern "C" int laya_c_decide(const trtmc_core_api_v1*, const char*, const char*, trtmc_string_view,
                             trtmc_result**, trtmc_scored_decision_view_v1*);

namespace {
using Json = nlohmann::json;
Json observation(const trtmc_scored_decision_view_v1& result) {
    Json rows = Json::array();
    for (std::uint64_t i = 0; i < result.score_count; ++i) {
        const auto& row = result.scores[i];
        Json ids = Json::array(), logits = Json::array(), probabilities = Json::array();
        for (std::uint64_t j = 0; j < row.option_ids.size; ++j) {
            const auto id = row.option_ids.data[j];
            ids.push_back(std::string(id.data, id.size));
            logits.push_back(row.logits.data[j]);
            probabilities.push_back(row.probabilities.data[j]);
        }
        rows.push_back({{"question_id", std::string(row.question_id.data, row.question_id.size)},
                        {"option_ids", std::move(ids)},
                        {"logits", std::move(logits)},
                        {"probabilities", std::move(probabilities)}});
    }
    return {{"scores", std::move(rows)},
            {"input_tokens", result.input_tokens},
            {"response",
             Json::parse(result.document.data, result.document.data + result.document.size)}};
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 4)
            throw std::invalid_argument("usage: laya_sdk_probe BUNDLE RUNTIME_ROOT RECORD");
        std::ifstream file(argv[3]);
        if (!file)
            throw std::runtime_error("cannot read Laya record");
        const std::string document(std::istreambuf_iterator<char>(file), {});
        const auto cpp = [&] {
            trtmc::LoadOptions options;
            options.runtime_root = argv[2];
            auto model = trtmc::Model::load(argv[1], options);
            auto task = model.task<trtmc::DecisionRecordToScoredAnswers>();
            if (!task.config_fields().empty() ||
                model.supports<trtmc::VisualDecisionRecordToScoredAnswers>())
                throw std::runtime_error("unexpected Laya Task capability");
            auto result = task.run({document});
            const auto response = Json::parse(result.document());
            if (response.contains("routing")) {
                Json input{{"state", ""}, {"questions", Json::object()}};
                for (const auto* field : {"model", "task", "lang", "lang_guess", "default"}) {
                    input[field] = 42;
                    try {
                        (void)task.run({input.dump()});
                        throw std::runtime_error("invalid router selector was accepted");
                    } catch (const trtmc::Error& error) {
                        if (error.code() != TRTMC_INVALID_ARGUMENT)
                            throw;
                    }
                    input.erase(field);
                }
                if (observation(task.run({document}).view()) != observation(result.view()))
                    throw std::runtime_error("router did not recover after invalid selectors");
            }
            return result;
        }();
        const auto expected = observation(cpp.view());
        const trtmc_core_api_v1* core = nullptr;
        if (trtmc_get_api(1, 0, &core) != TRTMC_OK || !core ||
            core->header.byte_size < sizeof(*core))
            throw std::runtime_error("unavailable C API");
        trtmc_result* result = nullptr;
        trtmc_scored_decision_view_v1 view{};
        const auto ok = laya_c_decide(core, argv[1], argv[2], {document.data(), document.size()},
                                      &result, &view);
        const std::unique_ptr<trtmc_result, decltype(core->result_release)> owner(
            result, core->result_release);
        if (!ok || observation(view) != expected)
            throw std::runtime_error("C and C++ decisions differ");
        std::cout << expected.dump() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
