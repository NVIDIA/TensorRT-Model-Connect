/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef TRTMC_DECISION_H
#define TRTMC_DECISION_H
#include "trtmc/video.h"
#ifdef __cplusplus
extern "C" {
#endif

/* UTF-8 JSON in the loaded family's schema. Inputs borrow through synchronous run. */
typedef struct {
    trtmc_string_view document;
} trtmc_decision_record_request_v1;
/* Supply at least one image or video. Both collections preserve their order, including
 * the frame order within each clip. The family owns supported media geometry and timing. */
typedef struct {
    trtmc_string_view document;
    const trtmc_image_input_v1* images;
    uint64_t image_count;
    const trtmc_video_view_v1* videos;
    uint64_t video_count;
} trtmc_visual_decision_record_request_v1;
/* All three per-option views have equal lengths and retain the family's ordering. */
typedef struct {
    trtmc_string_view question_id;
    trtmc_strings_view option_ids;
    trtmc_f32_view logits;
    trtmc_f32_view probabilities;
} trtmc_question_option_scores_v1;
/* All nested views borrow from the result handle and remain valid after model release.
 * A family may return zero rows. Each row has its own option count. */
typedef struct {
    trtmc_string_view document;
    const trtmc_question_option_scores_v1* scores;
    uint64_t score_count;
    uint64_t input_tokens;
} trtmc_scored_decision_view_v1;

#define TRTMC_TASK_DECISION_RECORD_TO_SCORED_ANSWERS "decision_record_to_scored_answers"
#define TRTMC_TASK_VISUAL_DECISION_RECORD_TO_SCORED_ANSWERS                                        \
    "visual_decision_record_to_scored_answers"
typedef struct {
    trtmc_api_header header;
    trtmc_status(TRTMC_CALL* run)(trtmc_model*, const trtmc_decision_record_request_v1*,
                                  const trtmc_config_view_v1*, trtmc_result**, trtmc_error**);
    trtmc_status(TRTMC_CALL* result_view)(const trtmc_result*, trtmc_scored_decision_view_v1*,
                                          trtmc_error**);
} trtmc_decision_record_to_scored_answers_api_v1;
typedef struct {
    trtmc_api_header header;
    trtmc_status(TRTMC_CALL* run)(trtmc_model*, const trtmc_visual_decision_record_request_v1*,
                                  const trtmc_config_view_v1*, trtmc_result**, trtmc_error**);
    trtmc_status(TRTMC_CALL* result_view)(const trtmc_result*, trtmc_scored_decision_view_v1*,
                                          trtmc_error**);
} trtmc_visual_decision_record_to_scored_answers_api_v1;
#ifdef __cplusplus
}
#endif
#endif /* TRTMC_DECISION_H */
