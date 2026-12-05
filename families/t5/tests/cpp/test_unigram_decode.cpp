/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/t5/runtime/tokenizer.h"

#include <iostream>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

int main() {
    nlohmann::json config = {{"model",
                              {{"type", "Unigram"},
                               {"unk_id", 0},
                               {"vocab", nlohmann::json::array({{"<unk>", 0.0},
                                                                {"</s>", 0.0},
                                                                {"<pad>", 0.0},
                                                                {u8"▁", -1.0},
                                                                {u8"▁A", -1.0},
                                                                {"B", -1.0},
                                                                {u8"A▁B", -1.0},
                                                                {u8"▁▁A", -1.0},
                                                                {"", -1.0},
                                                                {" A", -1.0}})}}},
                             {"added_tokens",
                              {{{"id", 0}, {"content", "<unk>"}, {"special", true}},
                               {{"id", 1}, {"content", "</s>"}, {"special", true}},
                               {{"id", 2}, {"content", "<pad>"}, {"special", true}},
                               {{"id", 10}, {"content", "<extra_id_0>"}, {"special", true}},
                               {{"id", 11}, {"content", "<literal>"}, {"special", false}}}}};
    int failures = 0;
    const auto check = [&](const nlohmann::json& cfg, const std::vector<int32_t>& ids,
                           const std::string& expected) {
        const auto bytes = cfg.dump();
        for (bool frame : {false, true}) {
            const auto tokenizer = trtmc::CreateUnigramTokenizer(bytes.data(), bytes.size(), frame);
            const auto actual = tokenizer->decode(ids);
            if (actual != expected) {
                std::cerr << nlohmann::json(ids).dump() << ": expected "
                          << nlohmann::json(expected).dump() << ", got "
                          << nlohmann::json(actual).dump() << '\n';
                ++failures;
            }
        }
    };
    check(config, {}, "");
    check(config, {0, 1, 2, 10}, "");
    check(config, {4, 10, 5}, "AB");
    check(config, {3, 3, 4}, "  A");
    check(config, {3, 3}, " ");
    check(config, {2, 10, 3, 3, 4, 1}, "  A");
    check(config, {4, 3, 3, 5}, "A  B");
    check(config, {6}, "AB");
    check(config, {5, 6}, "BA B");
    check(config, {7}, "A");
    check(config, {5, 7}, "B  A");
    check(config, {8, 4}, " A");
    check(config, {9}, " A");
    check(config, {11, 4}, "<literal> A");
    check(config, {99, 3, 4, 99}, " A");
    config["added_tokens"][0]["special"] = false;
    check(config, {0, 4}, "<unk> A");
    config["added_tokens"].push_back({{"id", 15}, {"content", "<other>"}});
    check(config, {14, 4}, "A");
    check(config, {8, 14, 4}, " A");
    check(config, {14, 3, 4}, " A");
    return failures ? 1 : 0;
}
