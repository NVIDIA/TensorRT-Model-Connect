/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "trtmc/internal/decision.h"
#include "trtmc/runtime/family_factory.h"

#include <cmath>
#include <limits>

namespace {
using namespace trtmc;
using namespace trtmc::internal;
class DecisionFixture final : public IModel,
                              public IDecisionRecordToScoredAnswers,
                              public IVisualDecisionRecordToScoredAnswers {
  public:
    explicit DecisionFixture(const BundleReader& reader)
        : task_(reader.info().task), record_(reader.find_section("visual_only") == nullptr) {}
    const char* task() const noexcept override { return task_.c_str(); }
    std::vector<TaskInstance> task_bindings() override {
        std::vector<TaskInstance> bindings;
        if (record_)
            bindings.push_back(bind<IDecisionRecordToScoredAnswers>(*this, fields_));
        if (task_ == IVisualDecisionRecordToScoredAnswers::kTask)
            bindings.push_back(bind<IVisualDecisionRecordToScoredAnswers>(*this, fields_));
        return bindings;
    }
    StructuredDecisionResult run(const DecisionRecordRequest& request, ConfigView config) override {
        const auto limit = *config_get<std::int64_t>(config, fields_, "max_state_tokens");
        if (limit < -1 || limit > INT32_MAX)
            throw ConfigError("fixture state budget is outside int32");
        StructuredDecisionResult result;
        result.document = std::string(request.document);
        if (request.document == "{}")
            return result;
        result.input_tokens = limit < 0 ? 17 : static_cast<std::int32_t>(limit);
        result.scores = {{"q2", {"z", "a"}, {2.F, -1.F}, {.75F, .25F}},
                         {"q1", {"only"}, {4.F}, {1.F}}};
        if (request.document == "\"bad-width\"")
            result.scores[0].logits.pop_back();
        if (request.document == "\"bad-number\"")
            result.scores[0].probabilities[0] = std::numeric_limits<float>::quiet_NaN();
        if (request.document == "\"bad-count\"")
            result.input_tokens = -1;
        return result;
    }
    StructuredDecisionResult run(const VisualDecisionRecordRequest& request,
                                 ConfigView config) override {
        auto result = run(DecisionRecordRequest{request.document}, config);
        DecisionScores media{"visual", {}, {}, {}};
        auto add = [&](const ImageView& image, const char* label) {
            if (image.height != 1 || image.width != 1 || image.channels != 3)
                throw std::invalid_argument("fixture requires one RGB pixel");
            const auto red =
                image.format == ImageFormat::UInt8
                    ? static_cast<float>(static_cast<const std::uint8_t*>(image.data)[0])
                    : std::round(static_cast<const float*>(image.data)[0] * 255.F);
            media.option_ids.emplace_back(label);
            media.logits.push_back(red);
            media.probabilities.push_back(.5F);
        };
        for (const auto& image : request.images)
            add(image, "image");
        for (const auto& video : request.videos) {
            if (!video.timestamps_seconds.empty())
                throw std::invalid_argument("fixture rejects timestamps");
            for (const auto& frame : video.frames)
                add(frame, "frame");
        }
        result.scores.push_back(std::move(media));
        return result;
    }

  private:
    std::string task_;
    bool record_;
    const ConfigField fields_[1] = {
        {"max_state_tokens", ConfigKind::I64, std::int64_t{-1}, "Fixture state token budget"}};
};
} // namespace
extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    return new DecisionFixture(context.reader);
}
