/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "trtmc/runtime/family_loader.h"

#include <fstream>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
int main(int argc, char** argv) {
    try {
        if (argc != 4)
            throw std::invalid_argument("usage: bros_e2e BUNDLE RUNTIME REQUESTS");
        auto loaded = trtmc::load_task(argv[1], argv[2]);
        auto* task = dynamic_cast<trtmc::IDocumentEncoding*>(loaded.get());
        if (!task || std::string(task->task()) != "document_encoding")
            throw std::runtime_error("BROS document Task missing");
        std::ifstream file(argv[3]);
        const auto requests = nlohmann::json::parse(file);
        nlohmann::json results = nlohmann::json::array();
        trtmc::DocumentEncodingRequest first;
        trtmc::DocumentEncodingResult expected;
        for (const auto& input : requests) {
            trtmc::DocumentEncodingRequest request;
            request.token_ids = input.at("token_ids").get<std::vector<std::int32_t>>();
            request.boxes = input.at("boxes").get<std::vector<std::array<float, 4>>>();
            request.attention_mask = input.value("attention_mask", std::vector<std::int32_t>{});
            request.token_type_ids = input.value("token_type_ids", std::vector<std::int32_t>{});
            const auto result = task->encode(request);
            if (results.empty()) {
                first = request;
                expected = result;
            }
            results.push_back({{"token_features", result.token_features},
                               {"pooled_features", result.pooled_features},
                               {"tokens", result.tokens},
                               {"dim", result.dim}});
        }
        for (int mode = 0; mode < 13; ++mode) {
            auto bad = first;
            switch (mode) {
            case 0:
                bad.token_ids.clear();
                break;
            case 1:
                bad.token_ids.resize(129);
                bad.boxes.resize(129);
                break;
            case 2:
                bad.boxes.pop_back();
                break;
            case 3:
                bad.attention_mask = {1};
                break;
            case 4:
                bad.token_type_ids = {0};
                break;
            case 5:
                bad.token_ids[0] = -1;
                break;
            case 6:
                bad.token_ids[0] = 30522;
                break;
            case 7:
                bad.token_type_ids.assign(first.token_ids.size(), 2);
                break;
            case 8:
                bad.attention_mask.assign(first.token_ids.size(), 2);
                break;
            case 9:
                bad.attention_mask.assign(first.token_ids.size(), 0);
                break;
            case 10:
                bad.boxes[0][0] = std::numeric_limits<float>::quiet_NaN();
                break;
            case 11:
                bad.boxes[0][0] = -0.1F;
                break;
            case 12:
                bad.boxes[0] = {0.9F, 0.2F, 0.1F, 0.3F};
                break;
            }
            bool rejected = false;
            try {
                (void)task->encode(bad);
            } catch (const std::invalid_argument&) {
                rejected = true;
            }
            if (!rejected)
                throw std::runtime_error("BROS accepted malformed document");
            const auto result = task->encode(first);
            if (result.token_features != expected.token_features ||
                result.pooled_features != expected.pooled_features ||
                result.tokens != expected.tokens || result.dim != expected.dim)
                throw std::runtime_error("BROS state leaked after invalid document");
        }
        std::cout << results.dump() << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
