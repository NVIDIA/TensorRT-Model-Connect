/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <fstream>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <trtmc/features.hpp>
extern "C" int verify_bros_c(const char*, const char*,
                             trtmc_document_tokens_to_token_and_pooled_features_request_v1,
                             trtmc_f32_matrix_view_v1, trtmc_f32_view);

namespace {
struct Page {
    std::vector<std::int32_t> token_ids, attention_mask, token_type_ids;
    std::vector<float> boxes;

    trtmc::DocumentTokensToTokenAndPooledFeaturesRequest input() const {
        return {{token_ids.data(), token_ids.size()},
                {{boxes.data(), boxes.size()}, boxes.size() / 4, 4},
                {attention_mask.data(), attention_mask.size()},
                {token_type_ids.data(), token_type_ids.size()}};
    }
};

nlohmann::json encode(const trtmc::DocumentTokenAndPooledFeaturesResult& result) {
    const auto tokens = result.token_features();
    const auto pooled = result.pooled_features();
    return {{"token_features", std::vector<float>(tokens.values.begin(), tokens.values.end())},
            {"pooled_features", std::vector<float>(pooled.begin(), pooled.end())},
            {"tokens", tokens.rows},
            {"dim", tokens.columns}};
}
} // namespace
int main(int argc, char** argv) {
    try {
        if (argc != 4)
            throw std::invalid_argument("usage: test_bros_sdk_cpp BUNDLE RUNTIME REQUESTS");
        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        auto model = trtmc::Model::load(argv[1], options);
        auto task = model.task<trtmc::DocumentTokensToTokenAndPooledFeatures>();
        const auto tasks = model.tasks();
        if (tasks.size() != 1 || tasks[0].id != task.kTask || tasks[0].major != 1 ||
            tasks[0].minor != 0 || !task.config_fields().empty())
            throw std::runtime_error("unexpected BROS document Task or configuration");
        std::ifstream file(argv[3]);
        const auto requests = nlohmann::json::parse(file);
        auto results = nlohmann::json::array();
        Page first;
        for (const auto& input : requests) {
            Page request;
            request.token_ids = input.at("token_ids").get<std::vector<std::int32_t>>();
            for (const auto& item : input.at("boxes")) {
                const auto box = item.get<std::array<float, 4>>();
                request.boxes.insert(request.boxes.end(), box.begin(), box.end());
            }
            request.attention_mask = input.value("attention_mask", std::vector<std::int32_t>{});
            request.token_type_ids = input.value("token_type_ids", std::vector<std::int32_t>{});
            const auto result = task.run(request.input());
            if (results.empty())
                first = request;
            const trtmc_document_tokens_to_token_and_pooled_features_request_v1 wire{
                {request.token_ids.data(), request.token_ids.size()},
                request.input().boxes.c_view(),
                {request.attention_mask.data(), request.attention_mask.size()},
                {request.token_type_ids.data(), request.token_type_ids.size()}};
            const auto pooled = result.pooled_features();
            if (!verify_bros_c(argv[1], argv[2], wire, result.token_features().c_view(),
                               {pooled.data(), pooled.size()}))
                throw std::runtime_error("BROS C and C++ feature results differ");
            results.push_back(encode(result));
        }
        for (int mode = 0; mode < 13; ++mode) {
            auto bad = first;
            switch (mode) {
            case 0:
                bad.token_ids.clear();
                break;
            case 1:
                bad.token_ids.resize(129);
                bad.boxes.resize(129 * 4);
                break;
            case 2:
                bad.boxes.resize(bad.boxes.size() - 4);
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
                bad.boxes[0] = std::numeric_limits<float>::quiet_NaN();
                break;
            case 11:
                bad.boxes[0] = -0.1F;
                break;
            case 12:
                bad.boxes[0] = 0.9F;
                bad.boxes[2] = 0.1F;
                break;
            }
            try {
                (void)task.run(bad.input());
                throw std::runtime_error("BROS accepted malformed document");
            } catch (const trtmc::Error& error) {
                if (error.code() != TRTMC_INVALID_ARGUMENT)
                    throw;
            }
            if (encode(task.run(first.input())) != results.at(0))
                throw std::runtime_error("BROS state leaked after invalid document");
        }
        std::cout << results.dump() << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
