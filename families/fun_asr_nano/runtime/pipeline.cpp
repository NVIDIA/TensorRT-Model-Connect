/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/fun_asr_nano/runtime/pipeline.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
namespace trtmc::fun_asr_nano {
namespace {
Tensor tensor(void* data, std::vector<std::int64_t> shape, DType dtype) {
    Tensor t;
    t.data = data;
    t.shape = std::move(shape);
    t.dtype = dtype;
    return t;
}
const float* output(const TensorMap& values, const char* name,
                    const std::vector<std::int64_t>& shape) {
    const auto found = values.find(name);
    if (found == values.end() || !found->second.data || found->second.dtype != DType::kFloat32 ||
        found->second.shape != shape)
        throw std::runtime_error(std::string("fun_asr_nano invalid engine output: ") + name);
    const auto* data = static_cast<const float*>(found->second.data);
    if (!std::all_of(data, data + found->second.numel(), [](float x) { return std::isfinite(x); }))
        throw std::runtime_error("fun_asr_nano nonfinite engine output");
    return data;
}

using internal::ConfigField;
using internal::ConfigKind;
const ConfigField fields[] = {
    {"max_output_tokens", ConfigKind::I64, std::int64_t{224}, "Greedy output limit, 1 to 224"},
    {"beam_size", ConfigKind::I64, std::int64_t{1}, "Greedy decoding requires one beam"},
    {"length_penalty", ConfigKind::F64, 1.0, "Greedy decoding requires a penalty of 1"},
    {"punctuation", ConfigKind::Bool, true, "The checkpoint emits punctuation"},
    {"timestamps", ConfigKind::Bool, false, "Timestamp output is unsupported"},
    {"max_input_duration_seconds", ConfigKind::F64, 0.0, "Whole-clip input only; must be zero"},
    {"segment_duration_seconds", ConfigKind::F64, 0.0, "Whole-clip input only; must be zero"},
    {"segment_min_duration_seconds", ConfigKind::F64, 0.0, "Whole-clip input only; must be zero"},
    {"segment_overlap_seconds", ConfigKind::F64, 0.0, "Whole-clip input only; must be zero"},
    {"lcs_merge", ConfigKind::Bool, false, "Segment merging is unsupported"},
};
} // namespace
std::string decode_tokens(const std::vector<std::int32_t>& ids, const Config& config) {
    std::vector<std::uint8_t> bytes;
    for (const auto id : ids) {
        if (id < 0 || static_cast<std::size_t>(id) >= config.tokens.size())
            throw std::invalid_argument("fun_asr_nano invalid decode token");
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
    if (!audio_ || !text_ || !audio_->ok() || !text_->ok() || c_.tokens.size() != 151936 ||
        c_.prefixes.size() != 4 || c_.suffix.empty())
        throw std::invalid_argument(
            "fun_asr_nano requires loaded audio/text engines and its tokenizer contract");
    const auto valid_prompt = [this](const std::vector<std::int32_t>& ids) {
        return ids.size() <= 512 && std::all_of(ids.begin(), ids.end(), [this](std::int32_t id) {
                   return id >= 0 && static_cast<std::size_t>(id) < c_.tokens.size();
               });
    };
    if (!valid_prompt(c_.suffix))
        throw std::invalid_argument("fun_asr_nano invalid prompt suffix");
    for (const auto* language : {"", "en", "zh", "ja"}) {
        const auto it = c_.prefixes.find(language);
        if (it == c_.prefixes.end() || !valid_prompt(it->second))
            throw std::invalid_argument("fun_asr_nano invalid language prefix");
    }
}
std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::ISpeechTranscription>(*this, fields)};
}

TextResult Pipeline::run(const internal::SpeechTranscriptionRequest& request,
                         internal::ConfigView options) {
    using internal::config_get;
    internal::validate_config(fields, options);
    const auto max_tokens = *config_get<std::int64_t>(options, fields, "max_output_tokens");
    if (max_tokens < 1 || max_tokens > 224 ||
        *config_get<std::int64_t>(options, fields, "beam_size") != 1 ||
        *config_get<double>(options, fields, "length_penalty") != 1.0 ||
        !*config_get<bool>(options, fields, "punctuation") ||
        *config_get<bool>(options, fields, "timestamps") ||
        *config_get<double>(options, fields, "max_input_duration_seconds") != 0.0 ||
        *config_get<double>(options, fields, "segment_duration_seconds") != 0.0 ||
        *config_get<double>(options, fields, "segment_min_duration_seconds") != 0.0 ||
        *config_get<double>(options, fields, "segment_overlap_seconds") != 0.0 ||
        *config_get<bool>(options, fields, "lcs_merge"))
        throw internal::ConfigError(
            "fun_asr_nano requires whole-clip greedy transcription up to 224 tokens");

    const auto samples = request.audio.samples;
    if (request.audio.channels != 1 || request.audio.sample_rate.value_or(16000) != 16000 ||
        samples.size() < 400 || samples.size() > 64000 || !samples.data() ||
        reinterpret_cast<std::uintptr_t>(samples.data()) % alignof(float) != 0 ||
        !std::all_of(samples.begin(), samples.end(), [](float x) { return std::isfinite(x); }))
        throw std::invalid_argument(
            "fun_asr_nano needs 400..64000 finite mono PCM samples at 16 kHz");
    auto language = request.source_language.value_or("en");
    if (language == "auto")
        language = "";
    else if (language == "english" || language == "英文")
        language = "en";
    else if (language == "chinese" || language == "中文")
        language = "zh";
    else if (language == "japanese" || language == "日文")
        language = "ja";
    else if (!language.empty() && language != "en" && language != "zh" && language != "ja")
        throw std::invalid_argument(
            "fun_asr_nano supports automatic, zh, en and ja language prompts");
    const auto& prefix = c_.prefixes.at(std::string(language));
    auto features = compute_lfr_features(samples.data(), samples.size(), c_.fbank);
    const auto frames = features.size() / 560;
    if (frames < 1 || frames > 67 || features.size() != frames * 560)
        throw std::runtime_error("fun_asr_nano frontend returned invalid LFR dimensions");
    std::vector<float> valid(67, 0);
    std::fill_n(valid.begin(), frames, 1.F);
    features.resize(67 * 560, 0);
    const auto encoded =
        audio_->forward({{"input_features", tensor(features.data(), {1, 67, 560}, DType::kFloat32)},
                         {"input_features_mask", tensor(valid.data(), {1, 67}, DType::kFloat32)}});
    const auto* data = output(encoded, "audio_embeddings", {1, 67, 1024});
    std::vector<float> embeddings(data, data + 67 * 1024);
    std::vector<std::int32_t> sequence = prefix;
    const auto audio_start = sequence.size();
    sequence.insert(sequence.end(), frames, 151646);
    sequence.insert(sequence.end(), c_.suffix.begin(), c_.suffix.end());
    if (sequence.size() > static_cast<std::size_t>(512 - max_tokens))
        throw std::invalid_argument("fun_asr_nano prompt exceeds text capacity");
    std::vector<std::int32_t> ids(512, 0), indices(512, -1), last(1);
    for (std::size_t i = 0; i < frames; ++i)
        indices[audio_start + i] = static_cast<std::int32_t>(i);
    std::vector<float> mask(512 * 512, -std::numeric_limits<float>::max());
    TextResult result;
    for (int step = 0; step < max_tokens; ++step) {
        std::copy(sequence.begin(), sequence.end(), ids.begin());
        last[0] = static_cast<std::int32_t>(sequence.size() - 1);
        std::fill(mask.begin(), mask.end(), -std::numeric_limits<float>::max());
        for (std::size_t i = 0; i < 512; ++i)
            std::fill_n(mask.begin() + i * 512, std::min(i + 1, sequence.size()), 0.F);
        const auto outputs = text_->forward(
            {{"input_ids", tensor(ids.data(), {1, 512}, DType::kInt32)},
             {"audio_indices", tensor(indices.data(), {1, 512}, DType::kInt32)},
             {"audio_embeddings", tensor(embeddings.data(), {67, 1024}, DType::kFloat32)},
             {"attention_mask", tensor(mask.data(), {1, 1, 512, 512}, DType::kFloat32)},
             {"last_position", tensor(last.data(), {1}, DType::kInt32)}});
        const auto* logits = output(outputs, "logits", {1, 151936});
        const auto token =
            static_cast<std::int32_t>(std::max_element(logits, logits + 151936) - logits);
        result.token_ids.push_back(token);
        if (token == 151645)
            break;
        sequence.push_back(token);
    }
    result.text = decode_tokens(result.token_ids, c_);
    return result;
}
} // namespace trtmc::fun_asr_nano
