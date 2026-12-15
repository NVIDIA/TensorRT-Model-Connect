/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "families/d1/runtime/media.h"
#include "families/d1/runtime/prompt.h"
#include "families/d1/runtime/tokenizer.h"
#include "trtmc/task.h"

#include <memory>
#include <string_view>
#include <utility>
#include <vector>

namespace trtmc::d1 {

// runtime.json and the host tables of a bundle.
struct Runtime {
    std::int32_t max_sequence_length{0};
    std::int64_t text_width{0};
    std::int64_t head_dim{0};
    std::int64_t vocab_size{0};
    float rope_theta{0};
    std::vector<float> inverse_frequencies; // [head_dim / 2], float32 as the release
    std::int64_t vision_width{0};
    std::int32_t position_side{0};
    std::int64_t patch_values{0};
    std::int32_t image_token{-1};
    ImageSettings image;
    std::shared_ptr<const Tokenizer> tokenizer;
    std::vector<std::uint16_t> embedding; // [vocab_size, text_width] BF16
    std::vector<std::uint16_t> positions; // [position_side^2, vision_width] BF16
};

// Validates runtime.json and the tokenizer the way the builder does; the tables stay empty.
Runtime parse_runtime(std::string_view runtime_json, std::string_view tokenizer_json);

// What a request's images may be, from runtime.json alone: the CLI checks image sizes against it
// before it decodes any image.
struct RequestLimits {
    ImageSettings image;
    std::int32_t max_sequence_length{0};
};
RequestLimits request_limits(std::string_view runtime_json);

// Maximum cumulative RGB-float decoded image bytes held for one request (512 MiB).
inline constexpr std::int64_t kMaxDecodedImageBytes = std::int64_t{512} << 20;

// Refuses any image with non-positive dimensions or images whose cumulative decoded RGB-float
// buffers would exceed kMaxDecodedImageBytes.
void check_decoded_image_bytes(const std::vector<std::pair<std::int32_t, std::int32_t>>& sizes);

// Refuses images that exceed kMaxDecodedImageBytes or whose prompt tokens exceed the sequence
// capacity, from their (height, width) sizes alone.
void check_image_sizes(const std::vector<std::pair<std::int32_t, std::int32_t>>& sizes,
                       const RequestLimits& limits);

// One decoder pass: a question's whole prompt. Image features go to the image tokens of its first
// `image_span` ids (the shared state); question text never receives features.
struct Pass {
    std::vector<std::int32_t> ids;
    std::size_t image_span{0};
};

struct PassPlan {
    std::vector<Pass> passes;                 // one per question, in record order
    std::vector<std::size_t> image_positions; // image-token indices inside every image span
    std::int32_t input_tokens{0};             // the release's usage count
};

// The released runner's token layout: one question reads the whole rendered prompt; several
// questions share the tokenized state (the trunk) and each adds its own tokenized question.
PassPlan plan_passes(const Runtime& runtime, const Record& record,
                     const std::vector<PreparedImage>& images);

// Validates the Task images (RGB, one frame, integer values 0..255) and prepares them, refusing
// images whose prompt tokens exceed the sequence capacity before any image is resized.
std::vector<PreparedImage> prepare_request_images(const std::vector<ImageResult>& images,
                                                  const Runtime& runtime);

// BF16 input rows of a pass: token embeddings, image features at the image positions.
std::vector<std::uint16_t> embed(const Runtime& runtime, const Pass& pass,
                                 const std::vector<std::size_t>& image_positions,
                                 const std::vector<std::uint16_t>& features);

// FP32 rotary tables [length, head_dim] (both halves equal), as the release computes them.
void rotary_tables(const Runtime& runtime, std::int64_t length, std::vector<float>& cos,
                   std::vector<float>& sin);

struct Decision {
    std::vector<float> scores;         // each option's best log-probability
    std::vector<double> probabilities; // softmax over the options
};

// The release's readout from the last token's logits.
Decision read_decision(const Runtime& runtime, const Question& question,
                       const std::vector<float>& logits);
DecisionScores to_task_scores(const Question& question, const Decision& decision);

} // namespace trtmc::d1
