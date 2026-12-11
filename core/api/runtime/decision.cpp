/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "trtmc/internal/decision.h"

#include "api_internal.h"
#include "trtmc/decision.h"

#include <cmath>

namespace trtmc::api {
namespace {
template <class T>
bool aligned(const T* address) {
    return reinterpret_cast<std::uintptr_t>(address) % alignof(T) == 0;
}
template <class T>
Span<const T> decision_array(const T* data, std::uint64_t count) {
    auto result = checked_span(data, count);
    require(result.empty() || aligned(data), "misaligned decision input array");
    return result;
}
// Check each typed address before the shared converter borrows or visits its entries.
void check_config_storage(const trtmc_config_view_v1* config) {
    if (!config)
        return;
    require(aligned(config), "misaligned decision config header");
    for (const auto& entry : decision_array(config->entries, config->count)) {
        const auto& value = entry.value;
        switch (value.kind) {
        case TRTMC_CONFIG_I64_LIST:
            (void)decision_array(value.as.i64_list.data, value.as.i64_list.size);
            break;
        case TRTMC_CONFIG_F64_LIST:
            (void)decision_array(value.as.f64_list.data, value.as.f64_list.size);
            break;
        case TRTMC_CONFIG_STRING_LIST:
            (void)decision_array(value.as.string_list.data, value.as.string_list.size);
            break;
        default:
            break;
        }
    }
}
std::string_view record_text(trtmc_string_view document) {
    const auto value = string_view(document);
    require(!value.empty(), "a decision record is required");
    return value;
}
class DecisionInputs {
  public:
    internal::DecisionRecordRequest request(const trtmc_decision_record_request_v1& in) const {
        return {record_text(in.document)};
    }
    internal::VisualDecisionRecordRequest
    request(const trtmc_visual_decision_record_request_v1& in) {
        const auto document = record_text(in.document);
        const auto images = decision_array(in.images, in.image_count);
        const auto videos = decision_array(in.videos, in.video_count);
        require(!images.empty() || !videos.empty(), "visual decisions require an image or a video");
        images_.reserve(images.size());
        for (const auto& image : images)
            images_.push_back(image_input(image));
        frames_.resize(videos.size());
        videos_.reserve(videos.size());
        for (std::size_t i = 0; i < videos.size(); ++i) {
            const auto& clip = videos[i];
            (void)decision_array(clip.frames, clip.frame_count);
            (void)decision_array(clip.timestamps_seconds.data, clip.timestamps_seconds.size);
            videos_.push_back(video_input(clip, frames_[i]));
        }
        return {document, {images_.data(), images_.size()}, {videos_.data(), videos_.size()}};
    }

  private:
    std::vector<internal::ImageView> images_;
    std::vector<std::vector<internal::ImageView>> frames_;
    std::vector<internal::VideoView> videos_;
};
class DecisionStorage final : public ResultStorage {
  public:
    explicit DecisionStorage(StructuredDecisionResult result)
        : result_(std::move(result)), option_ids_(result_.scores.size()) {
        if (result_.document.empty() || result_.input_tokens < 0)
            throw ApiFailure{TRTMC_INTERNAL_ERROR,
                             "family returned an invalid decision document or token count"};
        scores_.reserve(result_.scores.size());
        for (std::size_t i = 0; i < result_.scores.size(); ++i) {
            const auto& row = result_.scores[i];
            if (row.option_ids.size() != row.logits.size() ||
                row.logits.size() != row.probabilities.size())
                throw ApiFailure{TRTMC_INTERNAL_ERROR,
                                 "family returned inconsistent decision score lengths"};
            auto& options = option_ids_[i];
            options.reserve(row.option_ids.size());
            for (std::size_t k = 0; k < row.option_ids.size(); ++k) {
                if (!std::isfinite(row.logits[k]) ||
                    !(row.probabilities[k] >= 0.F && row.probabilities[k] <= 1.F))
                    throw ApiFailure{TRTMC_INTERNAL_ERROR,
                                     "family returned an invalid decision score"};
                options.push_back(borrowed_string(row.option_ids[k]));
            }
            scores_.push_back({borrowed_string(row.question_id),
                               {options.data(), options.size()},
                               {row.logits.data(), row.logits.size()},
                               {row.probabilities.data(), row.probabilities.size()}});
        }
    }
    trtmc_scored_decision_view_v1 view() const noexcept {
        return {borrowed_string(result_.document), scores_.data(), scores_.size(),
                static_cast<uint64_t>(result_.input_tokens)};
    }

  private:
    StructuredDecisionResult result_;
    std::vector<std::vector<trtmc_string_view>> option_ids_;
    std::vector<trtmc_question_option_scores_v1> scores_;
};
template <class Interface, class Request>
trtmc_status TRTMC_CALL run(trtmc_model* model, const Request* request,
                            const trtmc_config_view_v1* config, trtmc_result** out,
                            trtmc_error** error) noexcept {
    if (out && aligned(out))
        *out = nullptr;
    return guarded(error, [&] {
        require(request && aligned(request) && out && aligned(out),
                "aligned decision request and result output are required");
        const std::lock_guard<std::mutex> lock(model_mutex(model));
        auto& family = require_interface<Interface>(model, Interface::kTask);
        check_config_storage(config);
        const ConvertedConfig options(config);
        validate_task_config(model_owner(model), internal::contract_key<Interface>(),
                             options.view());
        DecisionInputs inputs;
        *out = make_result<DecisionStorage>(family.run(inputs.request(*request), options.view()));
    });
}
trtmc_status TRTMC_CALL decision_view(const trtmc_result* result,
                                      trtmc_scored_decision_view_v1* out,
                                      trtmc_error** error) noexcept {
    if (out && aligned(out))
        *out = {};
    return guarded(error, [&] {
        require(out && aligned(out), "aligned decision result view is required");
        *out = require_result<DecisionStorage>(result).view();
    });
}
const trtmc_decision_record_to_scored_answers_api_v1 record_api = {
    {1, 0, sizeof(trtmc_decision_record_to_scored_answers_api_v1)},
    run<internal::IDecisionRecordToScoredAnswers, trtmc_decision_record_request_v1>,
    decision_view};
const trtmc_visual_decision_record_to_scored_answers_api_v1 visual_api = {
    {1, 0, sizeof(trtmc_visual_decision_record_to_scored_answers_api_v1)},
    run<internal::IVisualDecisionRecordToScoredAnswers, trtmc_visual_decision_record_request_v1>,
    decision_view};
} // namespace
Span<const TaskBinding> decision_task_bindings() noexcept {
    static const TaskBinding bindings[] = {
        {internal::IDecisionRecordToScoredAnswers::kTask, 1, 0, &record_api.header},
        {internal::IVisualDecisionRecordToScoredAnswers::kTask, 1, 0, &visual_api.header}};
    return {bindings};
}
} // namespace trtmc::api
