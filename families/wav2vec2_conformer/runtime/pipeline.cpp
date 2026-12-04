/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/wav2vec2_conformer/runtime/pipeline.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace trtmc::wav2vec2_conformer {

Pipeline::Pipeline(std::unique_ptr<ITrtModule> module, Config config)
    : module_(std::move(module)), config_(std::move(config)) {
    if (!module_ || !module_->ok() || config_.labels.empty() || config_.blank_id < 0 ||
        static_cast<std::size_t>(config_.blank_id) >= config_.labels.size() ||
        config_.max_frames <= 0 || config_.min_samples <= 0 ||
        config_.max_samples < config_.min_samples || config_.sample_rate != 16000)
        throw std::invalid_argument("wav2vec2_conformer invalid CTC geometry");
}

std::int32_t Pipeline::default_max_output_tokens() const noexcept {
    return std::min(TranscriptionConfig{}.max_output_tokens, config_.max_frames);
}

TextResult Pipeline::transcribe(const float* samples, std::int32_t count,
                                const TranscriptionConfig& request) {
    if (!samples || count < config_.min_samples || count > config_.max_samples ||
        !std::all_of(samples, samples + count, [](float value) { return std::isfinite(value); }))
        throw std::invalid_argument(
            "wav2vec2_conformer requires finite mono audio within the bundle sample capacity");
    if ((request.input_sample_rate != 0 && request.input_sample_rate != config_.sample_rate) ||
        request.beam_size != 1 || request.length_penalty != 1.0F || request.timestamps ||
        request.task != TranscriptionTask::kTranscribe || request.source_language != "en" ||
        request.target_language != "en" || !request.punctuation ||
        request.max_input_duration_seconds != 0.0F || request.segment_duration_seconds != 0.0F ||
        request.segment_min_duration_seconds != 0.0F || request.segment_overlap_seconds != 0.0F ||
        request.lcs_merge)
        throw std::invalid_argument(
            "wav2vec2_conformer supports unsegmented greedy English CTC at 16000 Hz");
    if (request.max_output_tokens <= 0 || request.max_output_tokens > config_.max_frames)
        throw std::invalid_argument(
            "wav2vec2_conformer output limit exceeds the bundle frame capacity");
    Tensor input;
    input.data = const_cast<float*>(samples);
    input.shape = {count};
    input.dtype = DType::kFloat32;
    const auto outputs = module_->forward({{"input_values", input}});
    const auto found = outputs.find("logits");
    if (found == outputs.end())
        throw std::runtime_error("wav2vec2_conformer missing logits");
    const auto& logits = found->second;
    const auto width = static_cast<std::int64_t>(config_.labels.size());
    if (logits.dtype != DType::kFloat32 || !logits.data || logits.shape.size() != 2 ||
        logits.shape[0] <= 0 || logits.shape[0] > config_.max_frames || logits.shape[1] != width)
        throw std::runtime_error("wav2vec2_conformer invalid dynamic logits shape");
    const auto* data = static_cast<const float*>(logits.data);
    if (!std::all_of(data, data + logits.numel(), [](float value) { return std::isfinite(value); }))
        throw std::runtime_error("wav2vec2_conformer nonfinite logits");
    TextResult result;
    std::int32_t previous = -1;
    for (std::int64_t frame = 0; frame < logits.shape[0]; ++frame) {
        const auto* row = data + frame * width;
        const auto label = static_cast<std::int32_t>(std::max_element(row, row + width) - row);
        // Collapse consecutive labels before removing blanks. A blank separates
        // two identical characters, so it must also update the previous label.
        if (label != previous && label != config_.blank_id) {
            result.token_ids.push_back(label);
            const auto& symbol = config_.labels[label];
            result.text += symbol == "|" ? " " : symbol;
            if (result.token_ids.size() == static_cast<std::size_t>(request.max_output_tokens))
                break;
        }
        previous = label;
    }
    const auto start = result.text.find_first_not_of(' ');
    if (start == std::string::npos)
        result.text.clear();
    else
        result.text = result.text.substr(start, result.text.find_last_not_of(' ') - start + 1);
    return result;
}

} // namespace trtmc::wav2vec2_conformer
