/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef TRTMC_FEATURES_H
#define TRTMC_FEATURES_H

#include "trtmc/audio.h"
#include "trtmc/image.h"
#include "trtmc/matrix.h"
#include "trtmc/perception.h"
#include "trtmc/scores.h"
#include "trtmc/video.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const uint8_t* data;
    uint64_t size;
} trtmc_feature_u8_view;
typedef struct {
    const uint64_t* data;
    uint64_t size;
} trtmc_feature_u64_view;

enum { TRTMC_FEATURE_INPUT_PADDING = -2, TRTMC_FEATURE_INPUT_SPECIAL = -1 };
/* token_index is in the complete tokenized sequence, including special/padding
 * rows. input_index is 0/1 for the corresponding text, SPECIAL for an inserted
 * special token, or PADDING for padding. Included padding retains token_id,
 * token_index and raw features; has_byte_offsets must be zero for padding.
 * Other byte offsets are optional UTF-8 byte offsets, end-exclusive. */
typedef struct {
    int64_t token_id;
    int32_t input_index;
    uint64_t token_index;
    uint32_t has_byte_offsets;
    uint64_t byte_begin;
    uint64_t byte_end;
} trtmc_feature_token_v1;
typedef struct {
    /* Family-owned valid-only or full-profile rows, never implicitly trimmed. */
    trtmc_f32_matrix_view_v1 features;
    const trtmc_feature_token_v1* tokens;
    uint64_t token_count;
} trtmc_token_features_view_v1;
typedef struct {
    const float* values;
    uint64_t count;
    trtmc_string_view pooling;
    trtmc_string_view normalization;
} trtmc_pooled_features_view_v1;
typedef struct {
    const float* values;
    uint64_t count;
    const uint64_t* shape;
    uint64_t rank;
    uint32_t kind;
    trtmc_string_view pooling;
    trtmc_string_view normalization;
} trtmc_head_scores_view_v1;
typedef struct {
    const float* values;
    uint64_t count;
    /* Empty means the checkpoint space is unknown, not a shared space ID.
     * Do not infer cross-model compatibility from two empty identifiers. */
    trtmc_string_view embedding_space;
    trtmc_string_view pooling;
    trtmc_string_view normalization;
} trtmc_semantic_embedding_view_v1;
enum { TRTMC_EMBEDDING_DEFAULT = 0, TRTMC_EMBEDDING_QUERY = 1, TRTMC_EMBEDDING_DOCUMENT = 2 };
typedef struct {
    trtmc_f32_matrix_view_v1 logits; /* [selected position, vocabulary ID]. */
    const trtmc_feature_token_v1* positions;
    uint64_t position_count;
    trtmc_string_view vocabulary_id;
} trtmc_vocabulary_scores_view_v1;
typedef struct {
    const float* logits; /* Positive values favor replaced rather than original. */
    const trtmc_feature_token_v1* tokens;
    uint64_t token_count;
} trtmc_replaced_token_scores_view_v1;
enum {
    TRTMC_IMAGE_TOKEN_PATCH = 1,
    TRTMC_IMAGE_TOKEN_CLASS = 2,
    TRTMC_IMAGE_TOKEN_REGISTER = 3,
    /* A global pooled row retained in the token matrix, not a class token. */
    TRTMC_IMAGE_TOKEN_GLOBAL_POOLED = 4
};
typedef struct {
    uint32_t role;
    uint64_t grid_row;
    uint64_t grid_column;
    float x_min, y_min, x_max, y_max; /* Patch footprint in normalized original image. */
} trtmc_image_feature_token_v1;
typedef struct {
    trtmc_f32_matrix_view_v1 features;
    const trtmc_image_feature_token_v1* tokens;
    uint64_t token_count;
    uint64_t grid_rows;
    uint64_t grid_columns;
} trtmc_image_token_features_view_v1;
enum {
    TRTMC_VIDEO_TOKEN_PATCH = 1,
    TRTMC_VIDEO_TOKEN_CLASS = 2,
    TRTMC_VIDEO_TOKEN_REGISTER = 3,
    TRTMC_VIDEO_TOKEN_GLOBAL_POOLED = 4
};
typedef struct {
    uint32_t role;
    uint64_t grid_frame, grid_row, grid_column;
    /* Patch support [begin,end) in input frame indices, not seconds or a
     * receptive field. Spatial bounds are normalized original-frame edges. */
    uint64_t frame_begin, frame_end;
    float x_min, y_min, x_max, y_max;
} trtmc_video_feature_token_v1;
typedef struct {
    trtmc_f32_matrix_view_v1 features;
    const trtmc_video_feature_token_v1* tokens;
    uint64_t token_count;
    uint64_t grid_frames, grid_rows, grid_columns, source_frame_count;
} trtmc_video_token_features_view_v1;
typedef struct {
    trtmc_video_view_v1 video;
} trtmc_video_to_token_features_request_v1;
#define TRTMC_TASK_VIDEO_TO_TOKEN_FEATURES "video_to_token_features"
typedef struct {
    trtmc_api_header header;
    trtmc_status(TRTMC_CALL* run)(trtmc_model*, const trtmc_video_to_token_features_request_v1*,
                                  const trtmc_config_view_v1*, trtmc_result**, trtmc_error**);
    trtmc_status(TRTMC_CALL* result_view)(const trtmc_result*, trtmc_video_token_features_view_v1*,
                                          trtmc_error**);
} trtmc_video_to_token_features_api_v1;
typedef struct {
    trtmc_image_token_features_view_v1 tokens;
    trtmc_pooled_features_view_v1 pooled;
} trtmc_image_token_and_pooled_features_view_v1;
typedef struct {
    trtmc_string_view name;
    const float* values; /* Contiguous CHW. */
    uint64_t count;
    uint64_t channels;
    uint64_t height;
    uint64_t width;
    double stride_y; /* Processed-image pixel units. */
    double stride_x;
} trtmc_spatial_feature_map_v1;
typedef struct {
    /* Edge coordinates: corner=(0,0), first pixel center=(0.5,0.5).
     * processed_x = scale_x * source_x + offset_x; likewise for y.
     * This transports resize/crop geometry, not feature receptive fields. */
    double scale_x;
    double scale_y;
    double offset_x;
    double offset_y;
} trtmc_feature_image_transform_v1;
typedef struct {
    const trtmc_spatial_feature_map_v1* maps;
    uint64_t map_count;
    uint64_t processed_image_height;
    uint64_t processed_image_width;
    trtmc_feature_image_transform_v1 source_to_processed;
} trtmc_spatial_features_view_v1;
typedef struct {
    float score;
    uint32_t kind;
} trtmc_relevance_view_v1;
typedef struct {
    const float* scores;
    uint64_t count;
    uint32_t kind;
} trtmc_document_relevance_view_v1;
/* One clip and a nonempty list of candidate texts. Candidates may repeat.
 * The result owns one finite float32 logit per candidate, in request order. */
typedef struct {
    trtmc_video_view_v1 video;
    trtmc_strings_view candidates;
} trtmc_text_video_to_relevance_request_v1;
#define TRTMC_TASK_TEXT_VIDEO_TO_RELEVANCE "text_video_to_relevance"
typedef struct {
    trtmc_api_header header;
    trtmc_status(TRTMC_CALL* run)(trtmc_model*, const trtmc_text_video_to_relevance_request_v1*,
                                  const trtmc_config_view_v1*, trtmc_result**, trtmc_error**);
    trtmc_status(TRTMC_CALL* result_view)(const trtmc_result*, trtmc_f32_view*, trtmc_error**);
} trtmc_text_video_to_relevance_api_v1;

typedef struct {
    trtmc_string_view query;
    trtmc_strings_view documents;
} trtmc_text_query_documents_to_relevance_request_v1;

/* Scores retain document order, including an empty list. The shared runtime
 * invokes the family once. Native batching, profile chunks or serial execution
 * are family-owned and require separate performance evidence. */
#define TRTMC_TASK_TEXT_QUERY_DOCUMENTS_TO_RELEVANCE "text_query_documents_to_relevance"
typedef struct {
    trtmc_api_header header;
    trtmc_status(TRTMC_CALL* run)(trtmc_model*,
                                  const trtmc_text_query_documents_to_relevance_request_v1*,
                                  const trtmc_config_view_v1*, trtmc_result**, trtmc_error**);
    trtmc_status(TRTMC_CALL* result_view)(const trtmc_result*, trtmc_document_relevance_view_v1*,
                                          trtmc_error**);
} trtmc_text_query_documents_to_relevance_api_v1;

typedef struct {
    trtmc_text_source_v1 text;
} trtmc_text_to_token_features_request_v1;
enum { TRTMC_FEATURE_TEXT_PAIR = 1, TRTMC_FEATURE_TOKENIZED_PAIR = 2 };
typedef struct {
    trtmc_string_view first;
    trtmc_string_view second;
} trtmc_feature_text_pair_v1;
typedef struct {
    trtmc_i32_view token_ids;
    /* Required model-specific segment IDs, one per token. The family interprets
     * their meanings; the shared C layer does not drop or remap them. */
    trtmc_i32_view segment_ids;
    /* Empty means every token is valid; otherwise exactly one 0/1 per token. */
    trtmc_feature_u8_view attention_mask;
} trtmc_feature_tokenized_pair_v1;
typedef struct {
    uint32_t kind;
    union {
        trtmc_feature_text_pair_v1 text;
        trtmc_feature_tokenized_pair_v1 tokens;
    } as;
} trtmc_text_pair_to_token_features_request_v1;
typedef struct {
    trtmc_text_source_v1 text;
} trtmc_text_to_pooled_features_request_v1;
typedef struct {
    trtmc_text_source_v1 text;
} trtmc_text_to_head_scores_request_v1;
typedef struct {
    trtmc_string_view text;
    uint32_t role;
} trtmc_text_to_embedding_request_v1;
typedef struct {
    trtmc_string_view title;
    trtmc_string_view body;
} trtmc_title_body_to_embedding_request_v1;
typedef struct {
    trtmc_text_source_v1 text;
} trtmc_masked_text_to_token_scores_request_v1;
typedef struct {
    trtmc_string_view first;
    trtmc_string_view second;
} trtmc_text_pair_to_pretraining_relation_scores_request_v1;
typedef struct {
    trtmc_text_source_v1 text;
} trtmc_text_to_replaced_token_scores_request_v1;
typedef struct {
    trtmc_i64_view token_ids;
    trtmc_feature_u8_view attention_mask;
    trtmc_i64_view segment_ids;
    trtmc_feature_u8_view blocked_attention;
    trtmc_feature_u64_view prediction_positions;
} trtmc_text_prediction_positions_to_token_scores_request_v1;
typedef struct {
    trtmc_image_input_v1 image;
} trtmc_image_to_token_features_request_v1;
typedef struct {
    trtmc_image_input_v1 image;
} trtmc_image_to_token_and_pooled_features_request_v1;
typedef struct {
    trtmc_image_input_v1 image;
} trtmc_image_to_spatial_features_request_v1;
typedef struct {
    trtmc_image_input_v1 image;
} trtmc_image_to_pooled_features_request_v1;
typedef struct {
    trtmc_image_input_v1 image;
} trtmc_image_to_embedding_request_v1;
typedef struct {
    trtmc_audio_view_v1 audio;
} trtmc_audio_to_speaker_embedding_request_v1;
typedef struct {
    trtmc_image_input_v1 image;
    trtmc_string_view text;
} trtmc_image_text_to_embedding_request_v1;
typedef struct {
    /* Row-major [num_points, input_dim] float32. The family defines the column
     * meaning and validates the point counts and input_dim it supports. */
    const float* points;
    uint64_t num_points;
    uint32_t input_dim;
} trtmc_points_to_embedding_request_v1;
typedef struct {
    trtmc_string_view query;
    trtmc_string_view document;
} trtmc_text_pair_to_relevance_request_v1;
typedef struct {
    trtmc_string_view query;
    trtmc_image_input_v1 document;
} trtmc_text_image_to_relevance_request_v1;
typedef struct {
    trtmc_string_view query;
    trtmc_image_input_v1 image;
    trtmc_string_view document_text;
} trtmc_text_image_text_to_relevance_request_v1;
typedef struct {
    trtmc_image_input_v1 image;
} trtmc_image_to_class_scores_request_v1;

/* XLNet-style input: blocked_attention is [L,L], row=query and column=key,
 * with 1 blocking attention. prediction_positions retains order and duplicates.
 * No persistent memory state is accepted by this synchronous Task.
 * Input buffers are borrowed only through run; every result view is owned by
 * its trtmc_result handle and survives model_release. */

#define TRTMC_TASK_TEXT_TO_TOKEN_FEATURES "text_to_token_features"
typedef struct {
    trtmc_api_header header;
    trtmc_status(TRTMC_CALL* run)(trtmc_model*, const trtmc_text_to_token_features_request_v1*,
                                  const trtmc_config_view_v1*, trtmc_result**, trtmc_error**);
    trtmc_status(TRTMC_CALL* result_view)(const trtmc_result*, trtmc_token_features_view_v1*,
                                          trtmc_error**);
} trtmc_text_to_token_features_api_v1;

#define TRTMC_TASK_TEXT_PAIR_TO_TOKEN_FEATURES "text_pair_to_token_features"
typedef struct {
    trtmc_api_header header;
    trtmc_status(TRTMC_CALL* run)(trtmc_model*, const trtmc_text_pair_to_token_features_request_v1*,
                                  const trtmc_config_view_v1*, trtmc_result**, trtmc_error**);
    trtmc_status(TRTMC_CALL* result_view)(const trtmc_result*, trtmc_token_features_view_v1*,
                                          trtmc_error**);
} trtmc_text_pair_to_token_features_api_v1;

#define TRTMC_TASK_TEXT_TO_POOLED_FEATURES "text_to_pooled_features"
typedef struct {
    trtmc_api_header header;
    trtmc_status(TRTMC_CALL* run)(trtmc_model*, const trtmc_text_to_pooled_features_request_v1*,
                                  const trtmc_config_view_v1*, trtmc_result**, trtmc_error**);
    trtmc_status(TRTMC_CALL* result_view)(const trtmc_result*, trtmc_pooled_features_view_v1*,
                                          trtmc_error**);
} trtmc_text_to_pooled_features_api_v1;

/* Head scores retain their actual positive shape and raw/transformed score kind.
 * The family performs all reductions and declares pooling/normalization; these
 * are not vocabulary scores, hidden states or a trained embedding-space claim.
 * Input buffers are borrowed through run; all output views belong to the result. */
#define TRTMC_TASK_TEXT_TO_HEAD_SCORES "text_to_head_scores"
typedef struct {
    trtmc_api_header header;
    trtmc_status(TRTMC_CALL* run)(trtmc_model*, const trtmc_text_to_head_scores_request_v1*,
                                  const trtmc_config_view_v1*, trtmc_result**, trtmc_error**);
    trtmc_status(TRTMC_CALL* result_view)(const trtmc_result*, trtmc_head_scores_view_v1*,
                                          trtmc_error**);
} trtmc_text_to_head_scores_api_v1;

#define TRTMC_TASK_TEXT_TO_EMBEDDING "text_to_embedding"
typedef struct {
    trtmc_api_header header;
    trtmc_status(TRTMC_CALL* run)(trtmc_model*, const trtmc_text_to_embedding_request_v1*,
                                  const trtmc_config_view_v1*, trtmc_result**, trtmc_error**);
    trtmc_status(TRTMC_CALL* result_view)(const trtmc_result*, trtmc_semantic_embedding_view_v1*,
                                          trtmc_error**);
} trtmc_text_to_embedding_api_v1;

#define TRTMC_TASK_TITLE_BODY_TO_EMBEDDING "title_body_to_embedding"
typedef struct {
    trtmc_api_header header;
    trtmc_status(TRTMC_CALL* run)(trtmc_model*, const trtmc_title_body_to_embedding_request_v1*,
                                  const trtmc_config_view_v1*, trtmc_result**, trtmc_error**);
    trtmc_status(TRTMC_CALL* result_view)(const trtmc_result*, trtmc_semantic_embedding_view_v1*,
                                          trtmc_error**);
} trtmc_title_body_to_embedding_api_v1;

#define TRTMC_TASK_MASKED_TEXT_TO_TOKEN_SCORES "masked_text_to_token_scores"
typedef struct {
    trtmc_api_header header;
    trtmc_status(TRTMC_CALL* run)(trtmc_model*, const trtmc_masked_text_to_token_scores_request_v1*,
                                  const trtmc_config_view_v1*, trtmc_result**, trtmc_error**);
    trtmc_status(TRTMC_CALL* result_view)(const trtmc_result*, trtmc_vocabulary_scores_view_v1*,
                                          trtmc_error**);
} trtmc_masked_text_to_token_scores_api_v1;

#define TRTMC_TASK_TEXT_PAIR_TO_PRETRAINING_RELATION_SCORES                                        \
    "text_pair_to_pretraining_relation_scores"
typedef struct {
    trtmc_api_header header;
    trtmc_status(TRTMC_CALL* run)(trtmc_model*,
                                  const trtmc_text_pair_to_pretraining_relation_scores_request_v1*,
                                  const trtmc_config_view_v1*, trtmc_result**, trtmc_error**);
    trtmc_status(TRTMC_CALL* result_view)(const trtmc_result*, trtmc_label_scores_view_v1*,
                                          trtmc_error**);
} trtmc_text_pair_to_pretraining_relation_scores_api_v1;

/* One tokenized text sequence followed by visual regions. Optional masks contain
 * 0 (masked) or 1 (visible); omitted masks mean all visible. Omitted segment
 * IDs use checkpoint defaults. Alignment, when present, has one row per region
 * with zero-based text token indices and -1 for unused slots. Buffers are
 * borrowed for the duration of run. */
typedef struct {
    trtmc_i64_view token_ids;
    trtmc_feature_u8_view text_attention_mask;
    trtmc_i64_view text_segment_ids;
    trtmc_f32_matrix_view_v1 region_features;
    trtmc_feature_u8_view region_attention_mask;
    trtmc_i64_view region_segment_ids;
    trtmc_i64_view alignment;
    uint64_t alignment_columns;
} trtmc_text_region_features_to_pretraining_scores_request_v1;

/* Vocabulary logits have one row per input token and then one row per region,
 * including masked rows. Relation scores are raw logits with explicit labels.
 * The result owns all view data. */
typedef struct {
    trtmc_f32_matrix_view_v1 token_logits;
    trtmc_label_scores_view_v1 relation_scores;
} trtmc_region_pretraining_scores_view_v1;

#define TRTMC_TASK_TEXT_REGION_FEATURES_TO_PRETRAINING_SCORES                                      \
    "text_region_features_to_pretraining_scores"
typedef struct {
    trtmc_api_header header;
    trtmc_status(TRTMC_CALL* run)(
        trtmc_model*, const trtmc_text_region_features_to_pretraining_scores_request_v1*,
        const trtmc_config_view_v1*, trtmc_result**, trtmc_error**);
    trtmc_status(TRTMC_CALL* result_view)(const trtmc_result*,
                                          trtmc_region_pretraining_scores_view_v1*, trtmc_error**);
} trtmc_text_region_features_to_pretraining_scores_api_v1;

#define TRTMC_TASK_TEXT_TO_REPLACED_TOKEN_SCORES "text_to_replaced_token_scores"
typedef struct {
    trtmc_api_header header;
    trtmc_status(TRTMC_CALL* run)(trtmc_model*,
                                  const trtmc_text_to_replaced_token_scores_request_v1*,
                                  const trtmc_config_view_v1*, trtmc_result**, trtmc_error**);
    trtmc_status(TRTMC_CALL* result_view)(const trtmc_result*, trtmc_replaced_token_scores_view_v1*,
                                          trtmc_error**);
} trtmc_text_to_replaced_token_scores_api_v1;

#define TRTMC_TASK_TEXT_PREDICTION_POSITIONS_TO_TOKEN_SCORES                                       \
    "text_prediction_positions_to_token_scores"
typedef struct {
    trtmc_api_header header;
    trtmc_status(TRTMC_CALL* run)(trtmc_model*,
                                  const trtmc_text_prediction_positions_to_token_scores_request_v1*,
                                  const trtmc_config_view_v1*, trtmc_result**, trtmc_error**);
    trtmc_status(TRTMC_CALL* result_view)(const trtmc_result*, trtmc_vocabulary_scores_view_v1*,
                                          trtmc_error**);
} trtmc_text_prediction_positions_to_token_scores_api_v1;

#define TRTMC_TASK_IMAGE_TO_TOKEN_FEATURES "image_to_token_features"
typedef struct {
    trtmc_api_header header;
    trtmc_status(TRTMC_CALL* run)(trtmc_model*, const trtmc_image_to_token_features_request_v1*,
                                  const trtmc_config_view_v1*, trtmc_result**, trtmc_error**);
    trtmc_status(TRTMC_CALL* result_view)(const trtmc_result*, trtmc_image_token_features_view_v1*,
                                          trtmc_error**);
} trtmc_image_to_token_features_api_v1;

#define TRTMC_TASK_IMAGE_TO_SPATIAL_FEATURES "image_to_spatial_features"
typedef struct {
    trtmc_api_header header;
    trtmc_status(TRTMC_CALL* run)(trtmc_model*, const trtmc_image_to_spatial_features_request_v1*,
                                  const trtmc_config_view_v1*, trtmc_result**, trtmc_error**);
    trtmc_status(TRTMC_CALL* result_view)(const trtmc_result*, trtmc_spatial_features_view_v1*,
                                          trtmc_error**);
} trtmc_image_to_spatial_features_api_v1;

#define TRTMC_TASK_IMAGE_TO_POOLED_FEATURES "image_to_pooled_features"
typedef struct {
    trtmc_api_header header;
    trtmc_status(TRTMC_CALL* run)(trtmc_model*, const trtmc_image_to_pooled_features_request_v1*,
                                  const trtmc_config_view_v1*, trtmc_result**, trtmc_error**);
    trtmc_status(TRTMC_CALL* result_view)(const trtmc_result*, trtmc_pooled_features_view_v1*,
                                          trtmc_error**);
} trtmc_image_to_pooled_features_api_v1;

#define TRTMC_TASK_IMAGE_TO_EMBEDDING "image_to_embedding"
typedef struct {
    trtmc_api_header header;
    trtmc_status(TRTMC_CALL* run)(trtmc_model*, const trtmc_image_to_embedding_request_v1*,
                                  const trtmc_config_view_v1*, trtmc_result**, trtmc_error**);
    trtmc_status(TRTMC_CALL* result_view)(const trtmc_result*, trtmc_semantic_embedding_view_v1*,
                                          trtmc_error**);
} trtmc_image_to_embedding_api_v1;

#define TRTMC_TASK_AUDIO_TO_SPEAKER_EMBEDDING "audio_to_speaker_embedding"
typedef struct {
    trtmc_api_header header;
    trtmc_status(TRTMC_CALL* run)(trtmc_model*, const trtmc_audio_to_speaker_embedding_request_v1*,
                                  const trtmc_config_view_v1*, trtmc_result**, trtmc_error**);
    trtmc_status(TRTMC_CALL* result_view)(const trtmc_result*, trtmc_semantic_embedding_view_v1*,
                                          trtmc_error**);
} trtmc_audio_to_speaker_embedding_api_v1;

#define TRTMC_TASK_IMAGE_TEXT_TO_EMBEDDING "image_text_to_embedding"
typedef struct {
    trtmc_api_header header;
    trtmc_status(TRTMC_CALL* run)(trtmc_model*, const trtmc_image_text_to_embedding_request_v1*,
                                  const trtmc_config_view_v1*, trtmc_result**, trtmc_error**);
    trtmc_status(TRTMC_CALL* result_view)(const trtmc_result*, trtmc_semantic_embedding_view_v1*,
                                          trtmc_error**);
} trtmc_image_text_to_embedding_api_v1;

#define TRTMC_TASK_POINTS_TO_EMBEDDING "points_to_embedding"
typedef struct {
    trtmc_api_header header;
    trtmc_status(TRTMC_CALL* run)(trtmc_model*, const trtmc_points_to_embedding_request_v1*,
                                  const trtmc_config_view_v1*, trtmc_result**, trtmc_error**);
    trtmc_status(TRTMC_CALL* result_view)(const trtmc_result*, trtmc_semantic_embedding_view_v1*,
                                          trtmc_error**);
} trtmc_points_to_embedding_api_v1;

#define TRTMC_TASK_TEXT_PAIR_TO_RELEVANCE "text_pair_to_relevance"
typedef struct {
    trtmc_api_header header;
    trtmc_status(TRTMC_CALL* run)(trtmc_model*, const trtmc_text_pair_to_relevance_request_v1*,
                                  const trtmc_config_view_v1*, trtmc_result**, trtmc_error**);
    trtmc_status(TRTMC_CALL* result_view)(const trtmc_result*, trtmc_relevance_view_v1*,
                                          trtmc_error**);
} trtmc_text_pair_to_relevance_api_v1;

#define TRTMC_TASK_TEXT_IMAGE_TO_RELEVANCE "text_image_to_relevance"
typedef struct {
    trtmc_api_header header;
    trtmc_status(TRTMC_CALL* run)(trtmc_model*, const trtmc_text_image_to_relevance_request_v1*,
                                  const trtmc_config_view_v1*, trtmc_result**, trtmc_error**);
    trtmc_status(TRTMC_CALL* result_view)(const trtmc_result*, trtmc_relevance_view_v1*,
                                          trtmc_error**);
} trtmc_text_image_to_relevance_api_v1;

#define TRTMC_TASK_TEXT_IMAGE_TEXT_TO_RELEVANCE "text_image_text_to_relevance"
typedef struct {
    trtmc_api_header header;
    trtmc_status(TRTMC_CALL* run)(trtmc_model*,
                                  const trtmc_text_image_text_to_relevance_request_v1*,
                                  const trtmc_config_view_v1*, trtmc_result**, trtmc_error**);
    trtmc_status(TRTMC_CALL* result_view)(const trtmc_result*, trtmc_relevance_view_v1*,
                                          trtmc_error**);
} trtmc_text_image_text_to_relevance_api_v1;

#define TRTMC_TASK_IMAGE_TO_CLASS_SCORES "image_to_class_scores"
/* Nonempty scores, indexed by class ordinal. Empty labels and vocabulary_id mean
 * model-local ordinal order with unknown identity, not cross-model compatibility.
 * Supplied labels have one entry per score; without a vocabulary_id every label
 * must be nonempty. score_kind declares interpretation; shared code does not
 * normalize, reorder or relabel the scores.
 * The same contract applies to each native batch item below. */
typedef struct {
    trtmc_api_header header;
    trtmc_status(TRTMC_CALL* run)(trtmc_model*, const trtmc_image_to_class_scores_request_v1*,
                                  const trtmc_config_view_v1*, trtmc_result**, trtmc_error**);
    trtmc_status(TRTMC_CALL* result_view)(const trtmc_result*, trtmc_label_scores_view_v1*,
                                          trtmc_error**);
} trtmc_image_to_class_scores_api_v1;

#define TRTMC_TASK_IMAGE_TO_TOKEN_AND_POOLED_FEATURES "image_to_token_and_pooled_features"
typedef struct {
    trtmc_api_header header;
    /* One family extraction returns both outputs; no implicit second Task call. */
    trtmc_status(TRTMC_CALL* run)(trtmc_model*,
                                  const trtmc_image_to_token_and_pooled_features_request_v1*,
                                  const trtmc_config_view_v1*, trtmc_result**, trtmc_error**);
    trtmc_status(TRTMC_CALL* result_view)(const trtmc_result*,
                                          trtmc_image_token_and_pooled_features_view_v1*,
                                          trtmc_error**);
} trtmc_image_to_token_and_pooled_features_api_v1;

/* Native feature batches contain independent complete requests and per-item
 * config. At least one item is required. Results retain input order and expose
 * the exact scalar view, including its axes and metadata. Item views borrow
 * the batch result and remain valid until its result_release.
 * An error returns no partial batch handle; this is not a transaction and
 * does not roll back native side effects. No implicit scalar execution. */
typedef struct {
    trtmc_image_to_class_scores_request_v1 input;
    trtmc_config_view_v1 config;
} trtmc_batch_image_to_class_scores_item_v1;
typedef struct {
    const trtmc_batch_image_to_class_scores_item_v1* items;
    uint64_t count;
} trtmc_batch_image_to_class_scores_request_v1;
#define TRTMC_TASK_BATCH_IMAGE_TO_CLASS_SCORES "batch_image_to_class_scores"
typedef struct {
    trtmc_api_header header;
    trtmc_status(TRTMC_CALL* run)(trtmc_model*, const trtmc_batch_image_to_class_scores_request_v1*,
                                  trtmc_result**, trtmc_error**);
    trtmc_status(TRTMC_CALL* result_count)(const trtmc_result*, uint64_t*, trtmc_error**);
    trtmc_status(TRTMC_CALL* result_item_view)(const trtmc_result*, uint64_t,
                                               trtmc_label_scores_view_v1*, trtmc_error**);
} trtmc_batch_image_to_class_scores_api_v1;

typedef struct {
    trtmc_image_to_token_features_request_v1 input;
    trtmc_config_view_v1 config;
} trtmc_batch_image_to_token_features_item_v1;
typedef struct {
    const trtmc_batch_image_to_token_features_item_v1* items;
    uint64_t count;
} trtmc_batch_image_to_token_features_request_v1;
#define TRTMC_TASK_BATCH_IMAGE_TO_TOKEN_FEATURES "batch_image_to_token_features"
typedef struct {
    trtmc_api_header header;
    trtmc_status(TRTMC_CALL* run)(trtmc_model*,
                                  const trtmc_batch_image_to_token_features_request_v1*,
                                  trtmc_result**, trtmc_error**);
    trtmc_status(TRTMC_CALL* result_count)(const trtmc_result*, uint64_t*, trtmc_error**);
    trtmc_status(TRTMC_CALL* result_item_view)(const trtmc_result*, uint64_t,
                                               trtmc_image_token_features_view_v1*, trtmc_error**);
} trtmc_batch_image_to_token_features_api_v1;
typedef struct {
    trtmc_image_to_spatial_features_request_v1 input;
    trtmc_config_view_v1 config;
} trtmc_batch_image_to_spatial_features_item_v1;
typedef struct {
    const trtmc_batch_image_to_spatial_features_item_v1* items;
    uint64_t count;
} trtmc_batch_image_to_spatial_features_request_v1;
#define TRTMC_TASK_BATCH_IMAGE_TO_SPATIAL_FEATURES "batch_image_to_spatial_features"
typedef struct {
    trtmc_api_header header;
    trtmc_status(TRTMC_CALL* run)(trtmc_model*,
                                  const trtmc_batch_image_to_spatial_features_request_v1*,
                                  trtmc_result**, trtmc_error**);
    trtmc_status(TRTMC_CALL* result_count)(const trtmc_result*, uint64_t*, trtmc_error**);
    trtmc_status(TRTMC_CALL* result_item_view)(const trtmc_result*, uint64_t,
                                               trtmc_spatial_features_view_v1*, trtmc_error**);
} trtmc_batch_image_to_spatial_features_api_v1;
typedef struct {
    trtmc_image_to_pooled_features_request_v1 input;
    trtmc_config_view_v1 config;
} trtmc_batch_image_to_pooled_features_item_v1;
typedef struct {
    const trtmc_batch_image_to_pooled_features_item_v1* items;
    uint64_t count;
} trtmc_batch_image_to_pooled_features_request_v1;
#define TRTMC_TASK_BATCH_IMAGE_TO_POOLED_FEATURES "batch_image_to_pooled_features"
typedef struct {
    trtmc_api_header header;
    trtmc_status(TRTMC_CALL* run)(trtmc_model*,
                                  const trtmc_batch_image_to_pooled_features_request_v1*,
                                  trtmc_result**, trtmc_error**);
    trtmc_status(TRTMC_CALL* result_count)(const trtmc_result*, uint64_t*, trtmc_error**);
    trtmc_status(TRTMC_CALL* result_item_view)(const trtmc_result*, uint64_t,
                                               trtmc_pooled_features_view_v1*, trtmc_error**);
} trtmc_batch_image_to_pooled_features_api_v1;
typedef struct {
    trtmc_text_to_embedding_request_v1 input;
    trtmc_config_view_v1 config;
} trtmc_batch_text_to_embedding_item_v1;
typedef struct {
    const trtmc_batch_text_to_embedding_item_v1* items;
    uint64_t count;
} trtmc_batch_text_to_embedding_request_v1;
#define TRTMC_TASK_BATCH_TEXT_TO_EMBEDDING "batch_text_to_embedding"
typedef struct {
    trtmc_api_header header;
    trtmc_status(TRTMC_CALL* run)(trtmc_model*, const trtmc_batch_text_to_embedding_request_v1*,
                                  trtmc_result**, trtmc_error**);
    trtmc_status(TRTMC_CALL* result_count)(const trtmc_result*, uint64_t*, trtmc_error**);
    trtmc_status(TRTMC_CALL* result_item_view)(const trtmc_result*, uint64_t,
                                               trtmc_semantic_embedding_view_v1*, trtmc_error**);
} trtmc_batch_text_to_embedding_api_v1;
typedef struct {
    trtmc_text_to_token_features_request_v1 input;
    trtmc_config_view_v1 config;
} trtmc_batch_text_to_token_features_item_v1;
typedef struct {
    const trtmc_batch_text_to_token_features_item_v1* items;
    uint64_t count;
} trtmc_batch_text_to_token_features_request_v1;
#define TRTMC_TASK_BATCH_TEXT_TO_TOKEN_FEATURES "batch_text_to_token_features"
typedef struct {
    trtmc_api_header header;
    trtmc_status(TRTMC_CALL* run)(trtmc_model*,
                                  const trtmc_batch_text_to_token_features_request_v1*,
                                  trtmc_result**, trtmc_error**);
    trtmc_status(TRTMC_CALL* result_count)(const trtmc_result*, uint64_t*, trtmc_error**);
    trtmc_status(TRTMC_CALL* result_item_view)(const trtmc_result*, uint64_t,
                                               trtmc_token_features_view_v1*, trtmc_error**);
} trtmc_batch_text_to_token_features_api_v1;
typedef struct {
    trtmc_image_to_token_and_pooled_features_request_v1 input;
    trtmc_config_view_v1 config;
} trtmc_batch_image_to_token_and_pooled_features_item_v1;
typedef struct {
    const trtmc_batch_image_to_token_and_pooled_features_item_v1* items;
    uint64_t count;
} trtmc_batch_image_to_token_and_pooled_features_request_v1;
#define TRTMC_TASK_BATCH_IMAGE_TO_TOKEN_AND_POOLED_FEATURES                                        \
    "batch_image_to_token_and_pooled_features"
typedef struct {
    trtmc_api_header header;
    trtmc_status(TRTMC_CALL* run)(trtmc_model*,
                                  const trtmc_batch_image_to_token_and_pooled_features_request_v1*,
                                  trtmc_result**, trtmc_error**);
    trtmc_status(TRTMC_CALL* result_count)(const trtmc_result*, uint64_t*, trtmc_error**);
    trtmc_status(TRTMC_CALL* result_item_view)(const trtmc_result*, uint64_t,
                                               trtmc_image_token_and_pooled_features_view_v1*,
                                               trtmc_error**);
} trtmc_batch_image_to_token_and_pooled_features_api_v1;

/* One host float32 CHW feature map. Names and coordinate meaning are specified
 * by the loaded family; Core performs no feature extraction or normalization. */
typedef struct {
    trtmc_string_view name;
    trtmc_f32_view values;
    uint64_t channels, height, width;
} trtmc_spatial_feature_input_v1;
typedef struct {
    const trtmc_spatial_feature_input_v1* inputs;
    uint64_t count; /* One example with unique, nonempty input names. */
} trtmc_spatial_features_to_class_scores_request_v1;
typedef struct {
    trtmc_f32_view values; /* [class,height,width]; classes may overlap. */
    uint64_t classes, height, width;
    trtmc_strings_view class_names; /* Nonempty class names in score order. */
    uint32_t score_kind;            /* Probability does not imply a sum of one across classes. */
} trtmc_spatial_class_scores_view_v1;

#define TRTMC_TASK_SPATIAL_FEATURES_TO_CLASS_SCORES "spatial_features_to_class_scores"
typedef struct {
    trtmc_api_header header;
    trtmc_status(TRTMC_CALL* run)(trtmc_model*,
                                  const trtmc_spatial_features_to_class_scores_request_v1*,
                                  const trtmc_config_view_v1*, trtmc_result**, trtmc_error**);
    trtmc_status(TRTMC_CALL* result_view)(const trtmc_result*, trtmc_spatial_class_scores_view_v1*,
                                          trtmc_error**);
} trtmc_spatial_features_to_class_scores_api_v1;
/* Borrowed nonempty [time frame, spectral feature] matrix. The loaded family
 * defines spectral convention and normalization; shared code never transforms it. */
typedef struct {
    trtmc_f32_matrix_view_v1 spectrogram;
} trtmc_spectrogram_to_frame_features_request_v1;
typedef struct {
    trtmc_f32_matrix_view_v1 features;
    trtmc_feature_u64_view input_frame_indices;
    uint64_t source_frame_count;
} trtmc_spectrogram_frame_features_view_v1;
#define TRTMC_TASK_SPECTROGRAM_TO_FRAME_FEATURES "spectrogram_to_frame_features"
typedef struct {
    trtmc_api_header header;
    trtmc_status(TRTMC_CALL* run)(trtmc_model*,
                                  const trtmc_spectrogram_to_frame_features_request_v1*,
                                  const trtmc_config_view_v1*, trtmc_result**, trtmc_error**);
    trtmc_status(TRTMC_CALL* result_view)(const trtmc_result*,
                                          trtmc_spectrogram_frame_features_view_v1*, trtmc_error**);
} trtmc_spectrogram_to_frame_features_api_v1;

/* One feature row per supplied token, in input order, including masked tokens.
 * Boxes are a [token_count, 4] matrix of normalized page-space XYXY corners.
 * Optional masks and token type IDs have zero or token_count elements. */
typedef struct {
    trtmc_i32_view token_ids;
    trtmc_f32_matrix_view_v1 boxes;
    trtmc_i32_view attention_mask;
    trtmc_i32_view token_type_ids;
} trtmc_document_tokens_to_token_and_pooled_features_request_v1;
typedef struct {
    trtmc_f32_matrix_view_v1 token_features;
    trtmc_f32_view pooled_features;
} trtmc_document_token_and_pooled_features_view_v1;
#define TRTMC_TASK_DOCUMENT_TOKENS_TO_TOKEN_AND_POOLED_FEATURES                                    \
    "document_tokens_to_token_and_pooled_features"
typedef struct {
    trtmc_api_header header;
    trtmc_status(TRTMC_CALL* run)(
        trtmc_model*, const trtmc_document_tokens_to_token_and_pooled_features_request_v1*,
        const trtmc_config_view_v1*, trtmc_result**, trtmc_error**);
    trtmc_status(TRTMC_CALL* result_view)(const trtmc_result*,
                                          trtmc_document_token_and_pooled_features_view_v1*,
                                          trtmc_error**);
} trtmc_document_tokens_to_token_and_pooled_features_api_v1;

/* Caller-supplied words in reading order with original-image XYXY pixel boxes.
 * The shared boundary never runs OCR or normalizes boxes into checkpoint units. */
typedef struct {
    trtmc_string_view text;
    trtmc_pixel_box_v1 box;
} trtmc_document_word_v1;
typedef struct {
    trtmc_image_input_v1 image;
    const trtmc_document_word_v1* words;
    uint64_t word_count;
} trtmc_document_words_to_token_features_request_v1;
typedef struct {
    int64_t token_id;
    /* Zero-based input-word index; -1 denotes a special token, -2 padding. */
    int64_t word_index;
    /* Position in the model token sequence, which may differ from the returned row index. */
    uint64_t token_index;
} trtmc_document_feature_token_v1;
typedef struct {
    trtmc_f32_matrix_view_v1 features;
    /* tokens[i] describes feature row i; token_count equals features.rows. */
    const trtmc_document_feature_token_v1* tokens;
    uint64_t token_count, source_word_count;
} trtmc_document_token_features_view_v1;
#define TRTMC_TASK_DOCUMENT_WORDS_TO_TOKEN_FEATURES "document_words_to_token_features"
typedef struct {
    trtmc_api_header header;
    trtmc_status(TRTMC_CALL* run)(trtmc_model*,
                                  const trtmc_document_words_to_token_features_request_v1*,
                                  const trtmc_config_view_v1*, trtmc_result**, trtmc_error**);
    trtmc_status(TRTMC_CALL* result_view)(const trtmc_result*,
                                          trtmc_document_token_features_view_v1*, trtmc_error**);
} trtmc_document_words_to_token_features_api_v1;

/* End-exclusive UTF-8 byte offsets into the supplied text. Entity spans are
 * nonempty, disjoint and retain subject/object roles regardless of text order. */
typedef struct {
    uint64_t begin, end;
} trtmc_entity_byte_span_v1;
typedef struct {
    trtmc_string_view text;
    trtmc_entity_byte_span_v1 subject, object;
} trtmc_text_entity_pair_to_relation_scores_request_v1;
#define TRTMC_TASK_TEXT_ENTITY_PAIR_TO_RELATION_SCORES "text_entity_pair_to_relation_scores"
typedef struct {
    trtmc_api_header header;
    trtmc_status(TRTMC_CALL* run)(trtmc_model*,
                                  const trtmc_text_entity_pair_to_relation_scores_request_v1*,
                                  const trtmc_config_view_v1*, trtmc_result**, trtmc_error**);
    trtmc_status(TRTMC_CALL* result_view)(const trtmc_result*, trtmc_label_scores_view_v1*,
                                          trtmc_error**);
} trtmc_text_entity_pair_to_relation_scores_api_v1;

#ifdef __cplusplus
}
#endif

#endif /* TRTMC_FEATURES_H */
