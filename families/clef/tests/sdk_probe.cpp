/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/clef/runtime/media_io.h"
#include "families/clef/runtime/sdk_cli.h"
#include "families/clef/tests/sdk_consumer.h"

#include <iostream>
#include <nlohmann/json.hpp>

namespace {
using Json = nlohmann::json;
std::string text(trtmc_string_view s) {
    if (!s.data && s.size)
        throw std::runtime_error("invalid string in decision result");
    return s.size ? std::string(s.data, s.size) : std::string();
}
Json snapshot(const trtmc_scored_decision_view_v1& view, std::string_view selected_task) {
    Json rows = Json::array();
    if (view.score_count && !view.scores)
        throw std::runtime_error("missing Clef score rows");
    for (size_t i = 0; i < view.score_count; ++i) {
        const auto& row = view.scores[i];
        if (!row.option_ids.size || row.logits.size != row.option_ids.size ||
            row.probabilities.size != row.option_ids.size || !row.option_ids.data ||
            !row.logits.data || !row.probabilities.data)
            throw std::runtime_error("invalid Clef option arrays");
        Json ids = Json::array();
        for (size_t j = 0; j < row.option_ids.size; ++j)
            ids.push_back(text(row.option_ids.data[j]));
        rows.push_back(
            {{"question_id", text(row.question_id)},
             {"option_ids", std::move(ids)},
             {"logits", std::vector<float>(row.logits.data, row.logits.data + row.logits.size)},
             {"probabilities",
              std::vector<float>(row.probabilities.data,
                                 row.probabilities.data + row.probabilities.size)}});
    }
    auto doc = Json::parse(text(view.document));
    if (doc.at("usage").at("input_tokens") != view.input_tokens)
        throw std::runtime_error("wrong input token count");
    return {{"response", std::move(doc)},
            {"scores", std::move(rows)},
            {"selected_task", std::string(selected_task)}};
}
int check(void* expected, size_t i, const char* task, const trtmc_scored_decision_view_v1* view) {
    try {
        return static_cast<const Json*>(expected)->at(i) == snapshot(*view, task);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 0;
    }
}

struct WireMedia {
    std::vector<trtmc_image_input_v1> images;
    std::vector<std::vector<trtmc_image_input_v1>> frames;
    std::vector<trtmc_video_view_v1> videos;
    trtmc_visual_decision_record_request_v1 make(const trtmc::VisualDecisionRecordRequest& input) {
        for (const auto& image : input.images)
            images.push_back(image.wire);
        for (const auto& clip : input.videos) {
            auto& buffer = frames.emplace_back();
            for (const auto& image : clip.frames)
                buffer.push_back(image.wire);
            videos.push_back({buffer.data(),
                              buffer.size(),
                              {clip.timestamps_seconds.data(), clip.timestamps_seconds.size()}});
        }
        return {{input.document.data(), input.document.size()},
                images.data(),
                images.size(),
                videos.data(),
                videos.size()};
    }
};
} // namespace
int main(int argc, char** argv) {
    try {
        if (argc < 4)
            throw std::invalid_argument("usage: clef_sdk_probe BUNDLE RUNTIME_ROOT RECORD...");
        std::vector<trtmc::StructuredDecisionRequest> records;
        for (int i = 3; i < argc; ++i)
            records.push_back(trtmc::clef::read_request(argv[i]));
        std::vector<std::unique_ptr<trtmc::clef::SdkDecisionInput>> inputs;
        std::vector<WireMedia> wire(records.size());
        std::vector<trtmc_visual_decision_record_request_v1> cases;
        Json expected = Json::array();
        {
            trtmc::LoadOptions options;
            options.runtime_root = argv[2];
            auto model = trtmc::Model::load(argv[1], options);
            for (size_t i = 0; i < records.size(); ++i) {
                auto& input = inputs.emplace_back(
                    std::make_unique<trtmc::clef::SdkDecisionInput>(records[i]));
                const auto result = input->run(model);
                expected.push_back(
                    snapshot(result.view(), input->has_media()
                                                ? trtmc::VisualDecisionRecordToScoredAnswers::kTask
                                                : trtmc::DecisionRecordToScoredAnswers::kTask));
                cases.push_back(wire[i].make(input->visual()));
            }
        }
        if (!check_clef_c(argv[1], argv[2], cases.data(), cases.size(), &expected, check))
            throw std::runtime_error("C11 decision result differs from the C++17 client");
        std::cout << expected.dump() << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
