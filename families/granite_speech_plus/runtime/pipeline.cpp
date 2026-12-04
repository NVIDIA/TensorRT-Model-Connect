/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/granite_speech_plus/runtime/pipeline.h"

#include "trtmc/internal/config.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace trtmc::granite_speech_plus {
namespace {
Tensor tensor(void* p, std::vector<std::int64_t> shape, DType dtype = DType::kFloat32) {
    Tensor t;
    t.data = p;
    t.shape = std::move(shape);
    t.dtype = dtype;
    return t;
}
void require_binding(const ITrtModule& module, const std::string& name, bool input,
                     std::vector<std::int64_t> shape, DType type = DType::kFloat32) {
    if (!(input ? module.has_input(name) : module.has_output(name)) ||
        module.tensor_shape(name) != shape || module.tensor_dtype(name) != type)
        throw std::invalid_argument("granite_speech_plus unexpected engine binding: " + name);
}

std::vector<float> output(const TensorMap& values, const std::string& name,
                          const std::vector<std::int64_t>& shape) {
    const auto i = values.find(name);
    if (i == values.end() || !i->second.data || i->second.dtype != DType::kFloat32 ||
        i->second.shape != shape)
        throw std::runtime_error("granite_speech_plus invalid output " + name);
    const auto* p = static_cast<const float*>(i->second.data);
    std::vector<float> r(p, p + i->second.numel());
    if (!std::all_of(r.begin(), r.end(), [](float x) { return std::isfinite(x); }))
        throw std::runtime_error("granite_speech_plus nonfinite output");
    return r;
}
} // namespace
std::string decode_tokens(const std::vector<std::int32_t>& ids, const Config& config) {
    std::vector<std::uint8_t> bytes;
    for (const auto id : ids) {
        if (id < 0 || static_cast<std::size_t>(id) >= config.tokens.size())
            throw std::invalid_argument("granite_speech_plus invalid decode token");
        bytes.insert(bytes.end(), config.tokens[id].begin(), config.tokens[id].end());
    }
    std::string result;
    for (std::size_t i = 0; i < bytes.size();) {
        const auto lead = bytes[i];
        if (lead < 128) {
            result.push_back(static_cast<char>(lead));
            ++i;
            continue;
        }
        const int width = lead >= 0xC2 && lead <= 0xDF   ? 2
                          : lead >= 0xE0 && lead <= 0xEF ? 3
                          : lead >= 0xF0 && lead <= 0xF4 ? 4
                                                         : 0;
        if (!width) {
            result += "\xEF\xBF\xBD";
            ++i;
            continue;
        }
        std::size_t valid = 1;
        for (int j = 1; j < width && i + valid < bytes.size(); ++j) {
            const auto b = bytes[i + valid];
            if (b < 0x80 || b > 0xBF ||
                (j == 1 && ((lead == 0xE0 && b < 0xA0) || (lead == 0xED && b > 0x9F) ||
                            (lead == 0xF0 && b < 0x90) || (lead == 0xF4 && b > 0x8F))))
                break;
            ++valid;
        }
        if (valid == static_cast<std::size_t>(width))
            result.append(reinterpret_cast<const char*>(bytes.data() + i), valid);
        else
            result += "\xEF\xBF\xBD";
        i += valid;
    }
    return result;
}
Pipeline::Pipeline(std::unique_ptr<ITrtModule> audio, std::unique_ptr<ITrtModule> text,
                   Config config)
    : audio_(std::move(audio)), text_(std::move(text)), c_(std::move(config)) {
    if (!audio_ || !audio_->ok() || !text_ || !text_->ok() ||
        c_.tokens.size() != static_cast<std::size_t>(c_.vocab_size) || c_.hidden_size <= 0 ||
        c_.prompt_ids.empty() ||
        std::count(c_.prompt_ids.begin(), c_.prompt_ids.end(), c_.audio_token_id) != 42)
        throw std::invalid_argument("granite_speech_plus invalid runtime profile");

    require_binding(*audio_, "input_features", true, {1, 208, 160});
    require_binding(*audio_, "audio_features", false, {1, 42, c_.hidden_size});
    require_binding(*text_, "input_ids", true, {1, 256}, DType::kInt32);
    require_binding(*text_, "audio_indices", true, {1, 256}, DType::kInt32);
    require_binding(*text_, "audio_features", true, {42, c_.hidden_size});
    require_binding(*text_, "last_index", true, {1}, DType::kInt32);
    require_binding(*text_, "logits", false, {1, 1, c_.vocab_size});
}
TextResult Pipeline::transcribe(const float* samples, std::int32_t count,
                                const TranscriptionConfig& c) {
    if (!samples || count != 66560 || (c.input_sample_rate != 0 && c.input_sample_rate != 16000) ||
        c.max_output_tokens < 1 || c.max_output_tokens > 128 ||
        c.task != TranscriptionTask::kTranscribe || c.beam_size != 1 || c.length_penalty != 1 ||
        c.source_language != "en" || (c.target_language != "" && c.target_language != "en") ||
        !c.punctuation || c.timestamps || c.max_input_duration_seconds != 0 ||
        c.segment_duration_seconds != 0 || c.segment_min_duration_seconds != 0 ||
        c.segment_overlap_seconds != 0 || c.lcs_merge)
        throw internal::ConfigError("granite_speech_plus requires 66560 samples at 16 kHz and "
                                    "greedy English transcription up to 128 tokens");
    auto features = mel_features(samples, count, c_.mel);
    auto embeddings =
        output(audio_->forward({{"input_features", tensor(features.data(), {1, 208, 160})}}),
               "audio_features", {1, 42, c_.hidden_size});
    auto sequence = c_.prompt_ids;
    if (sequence.size() + static_cast<std::size_t>(c.max_output_tokens) > 256)
        throw internal::ConfigError("granite_speech_plus request exceeds text capacity");
    std::vector<std::int32_t> ids(256), indices(256);
    int visual = 0;
    for (std::size_t i = 0; i < sequence.size(); ++i)
        if (sequence[i] == c_.audio_token_id)
            indices[i] = visual++;
    TextResult result;
    for (int step = 0; step < c.max_output_tokens; ++step) {
        std::copy(sequence.begin(), sequence.end(), ids.begin());
        std::int32_t last = static_cast<std::int32_t>(sequence.size()) - 1;
        const auto logits = output(
            text_->forward({{"input_ids", tensor(ids.data(), {1, 256}, DType::kInt32)},
                            {"audio_indices", tensor(indices.data(), {1, 256}, DType::kInt32)},
                            {"audio_features", tensor(embeddings.data(), {42, c_.hidden_size})},
                            {"last_index", tensor(&last, {1}, DType::kInt32)}}),
            "logits", {1, 1, c_.vocab_size});
        const auto id = static_cast<std::int32_t>(std::max_element(logits.begin(), logits.end()) -
                                                  logits.begin());
        result.token_ids.push_back(id);
        if (id == c_.eos_token_id)
            break;
        sequence.push_back(id);
    }
    result.text = decode_tokens(result.token_ids, c_);
    return result;
}
} // namespace trtmc::granite_speech_plus
