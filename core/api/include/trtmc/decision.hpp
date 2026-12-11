/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "trtmc/decision.h"
#include "trtmc/video.hpp"

namespace trtmc {
struct DecisionRecordRequest {
    std::string_view document;
};
struct VisualDecisionRecordRequest {
    std::string_view document;
    std::vector<ImageInput> images;
    std::vector<VideoInput> videos;
};
class ScoredAnswersResult : public detail::ViewResult<trtmc_scored_decision_view_v1> {
  public:
    using ViewResult::ViewResult;
    std::string_view document() const { return detail::string_view(view().document); }
    Span<const trtmc_question_option_scores_v1> scores() const {
        const auto v = view();
        return {v.scores, static_cast<std::size_t>(v.score_count)};
    }
    std::uint64_t input_tokens() const { return view().input_tokens; }
};
namespace detail {
struct DecisionRecordTraits {
    using Request = DecisionRecordRequest;
    using Table = trtmc_decision_record_to_scored_answers_api_v1;
    static constexpr std::string_view id = TRTMC_TASK_DECISION_RECORD_TO_SCORED_ANSWERS;
};
struct VisualDecisionRecordTraits {
    using Request = VisualDecisionRecordRequest;
    using Table = trtmc_visual_decision_record_to_scored_answers_api_v1;
    static constexpr std::string_view id = TRTMC_TASK_VISUAL_DECISION_RECORD_TO_SCORED_ANSWERS;
};
class DecisionWireInputs {
  public:
    trtmc_decision_record_request_v1 request(const DecisionRecordRequest& input) const {
        return {c_string(input.document)};
    }
    trtmc_visual_decision_record_request_v1 request(const VisualDecisionRecordRequest& input) {
        images_.reserve(input.images.size());
        videos_.reserve(input.videos.size());
        for (const auto& image : input.images)
            images_.push_back(image.wire);
        for (const auto& video : input.videos)
            videos_.push_back(video_inputs_.video(video));
        return {c_string(input.document), images_.data(), images_.size(), videos_.data(),
                videos_.size()};
    }

  private:
    std::vector<trtmc_image_input_v1> images_;
    std::vector<trtmc_video_view_v1> videos_;
    VideoWireInputs video_inputs_;
};
template <class Traits>
class DecisionTask {
  public:
    static constexpr std::string_view kTask = Traits::id;
    static constexpr std::uint32_t kMajor = 1, kMinor = 0;
    static void validate_table(const trtmc_api_header* header) {
        if (!header || header->major != kMajor || header->minor != kMinor ||
            header->byte_size < sizeof(typename Traits::Table))
            throw Error(TRTMC_VERSION_MISMATCH, "incompatible scored decision Task table");
    }
    std::vector<ConfigField> config_fields() const {
        return detail::config_fields(model_, kTask, kMajor, kMinor);
    }
    ScoredAnswersResult run(const typename Traits::Request& input,
                            const Config& config = {}) const {
        DecisionWireInputs storage;
        const auto wire = storage.request(input);
        const auto entries = config.c_entries();
        const auto options = entries.view();
        trtmc_result* raw = nullptr;
        trtmc_error* error = nullptr;
        const auto status = api_->run(model_->handle, &wire, &options, &raw, &error);
        ResultOwner owner(model_, raw);
        check(model_->api, status, error);
        return {std::move(owner), api_->result_view};
    }

  private:
    friend class ::trtmc::Model;
    DecisionTask(std::shared_ptr<ModelState> model, const trtmc_api_header* header) noexcept
        : model_(std::move(model)), api_(reinterpret_cast<const typename Traits::Table*>(header)) {}
    std::shared_ptr<ModelState> model_;
    const typename Traits::Table* api_;
};
} // namespace detail
using DecisionRecordToScoredAnswers = detail::DecisionTask<detail::DecisionRecordTraits>;
using VisualDecisionRecordToScoredAnswers =
    detail::DecisionTask<detail::VisualDecisionRecordTraits>;
} // namespace trtmc
