/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "sdk_consumer.h"

#include <algorithm>
#include <trtmc/trtmc.hpp>
void check_gptj_sdk(const char* path, const char* root, const nlohmann::json& requests,
                    const nlohmann::json& results) {
    std::vector<GptjSample> samples;
    std::vector<std::vector<int32_t>> sources(requests.size()), targets(requests.size());
    {
        trtmc::LoadOptions load;
        load.runtime_root = root;
        auto task = trtmc::Model::load(path, load).task<trtmc::TextContinuation>();
        for (size_t i = 0; i < requests.size(); ++i) {
            const auto& r = results.at(i);
            const auto& want = r.at("text").get_ref<const std::string&>();
            auto& target = targets[i];
            target = r.at("token_ids").get<std::vector<int32_t>>();
            auto& ids = sources[i];
            ids = r.at("source_ids").get<std::vector<int32_t>>();
            const auto limit = requests.at(i).at("max_new_tokens").get<int64_t>();
            const trtmc::Config options{{"max_new_tokens", limit}};
            auto check = [&](const trtmc::TextContinuationRequest& req) {
                const auto out = task.run(req, options);
                auto generated = out.token_ids();
                if (!std::equal(generated.begin(), generated.end(), target.begin(), target.end()) ||
                    out.text() != want)
                    throw std::runtime_error(
                        "GPT-J C++ continuation differs from the native decoder");
            };
            check({requests.at(i).at("prompt").get<std::string>()});
            check({ids});
            samples.push_back({{ids.data(), ids.size()},
                               {target.data(), target.size()},
                               {want.data(), want.size()},
                               limit});
        }
    }
    if (!check_gptj_c(path, root, samples.data(), samples.size()))
        throw std::runtime_error("GPT-J C11 output, recovery or result ownership differs");
}
