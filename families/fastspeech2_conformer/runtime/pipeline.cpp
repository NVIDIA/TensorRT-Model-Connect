/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/fastspeech2_conformer/runtime/pipeline.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace trtmc::fastspeech2_conformer {
namespace {
bool letter(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}
bool space(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}
std::vector<float> output(const TensorMap& values, const char* name, size_t count) {
    auto found = values.find(name);
    if (found == values.end() || !found->second.data || found->second.dtype != DType::kFloat32 ||
        found->second.numel() != count)
        throw std::runtime_error("fastspeech2_conformer invalid component output");
    const auto* begin = static_cast<const float*>(found->second.data);
    std::vector<float> result(begin, begin + count);
    for (float value : result)
        if (!std::isfinite(value))
            throw std::runtime_error("fastspeech2_conformer nonfinite component output");
    return result;
}
} // namespace
std::vector<int32_t> phonemize(std::string_view text, const RuntimeConfig& config) {
    std::vector<int32_t> ids;
    bool has_word = false, after_word = false;
    for (size_t i = 0; i < text.size();) {
        if (space(text[i])) {
            ++i;
            continue;
        }
        if (letter(text[i])) {
            std::string word;
            while (i < text.size() && (letter(text[i]) || text[i] == '\'')) {
                char c = text[i++];
                word.push_back(c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c);
            }
            const auto found = config.lexicon.find(word);
            if (found == config.lexicon.end())
                throw std::invalid_argument("fastspeech2_conformer word is outside its unambiguous "
                                            "CMU dictionary profile: " +
                                            word);
            ids.insert(ids.end(), found->second.begin(), found->second.end());
            has_word = after_word = true;
        } else {
            const auto found = config.punctuation.find(std::string(1, text[i]));
            if (found == config.punctuation.end() || !after_word ||
                (i + 1 < text.size() && !space(text[i + 1])))
                throw std::invalid_argument("fastspeech2_conformer accepts ASCII dictionary words "
                                            "and single punctuation followed by whitespace or end");
            ids.push_back(found->second);
            ++i;
            after_word = false;
        }
        if (ids.size() >= static_cast<size_t>(config.max_tokens))
            throw std::invalid_argument(
                "fastspeech2_conformer utterance exceeds 128 phoneme tokens including EOS");
    }
    if (!has_word)
        throw std::invalid_argument("fastspeech2_conformer requires at least one dictionary word");
    ids.push_back(config.eos_token_id);
    return ids;
}
std::vector<float> expand_durations(const std::vector<float>& hidden,
                                    std::vector<int32_t> durations, size_t limit) {
    if (durations.empty() || hidden.size() != durations.size() * 384)
        throw std::invalid_argument("fastspeech2_conformer invalid duration geometry");
    size_t frames = 0;
    for (int32_t duration : durations) {
        if (duration < 0 || static_cast<size_t>(duration) > limit - frames)
            throw std::invalid_argument(
                "fastspeech2_conformer predicted duration exceeds the frame profile");
        frames += static_cast<size_t>(duration);
    }
    if (frames == 0) {
        durations.assign(durations.size(), 1);
        frames = durations.size();
    }
    if (frames > limit)
        throw std::invalid_argument(
            "fastspeech2_conformer expanded sequence exceeds the frame profile");
    std::vector<float> expanded;
    expanded.reserve(frames * 384);
    for (size_t i = 0; i < durations.size(); ++i)
        for (int32_t repeat = 0; repeat < durations[i]; ++repeat)
            expanded.insert(expanded.end(), hidden.begin() + i * 384,
                            hidden.begin() + (i + 1) * 384);
    return expanded;
}
Pipeline::Pipeline(std::unique_ptr<ITrtModule> acoustic, std::unique_ptr<ITrtModule> decoder,
                   std::unique_ptr<ITrtModule> vocoder, RuntimeConfig config)
    : acoustic_(std::move(acoustic)), decoder_(std::move(decoder)), vocoder_(std::move(vocoder)),
      config_(std::move(config)) {
    if (!acoustic_ || !decoder_ || !vocoder_ || !acoustic_->ok() || !decoder_->ok() ||
        !vocoder_->ok() || config_.lexicon.empty() || config_.max_tokens != 128 ||
        config_.max_frames != 4096 || config_.sample_rate != 22050 || config_.eos_token_id != 77)
        throw std::invalid_argument(
            "fastspeech2_conformer requires its complete published speech profile");
}
std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::ITextToSpeech>(*this)};
}
internal::AudioResult Pipeline::run(const internal::TextToSpeechRequest& request,
                                    internal::ConfigView config) {
    internal::validate_config({}, config);
    if (request.language && *request.language != "en")
        throw std::invalid_argument("fastspeech2_conformer supports English en");
    auto ids = phonemize(request.text, config_);
    auto values = acoustic_->forward(
        {{"input_ids", {ids.data(), {1, static_cast<int64_t>(ids.size())}, DType::kInt32}}});
    auto hidden = output(values, "hidden", ids.size() * 384);
    const auto found = values.find("durations");
    if (found == values.end() || !found->second.data || found->second.dtype != DType::kInt32 ||
        found->second.numel() != ids.size())
        throw std::runtime_error("fastspeech2_conformer invalid duration output");
    const auto* begin = static_cast<const int32_t*>(found->second.data);
    auto expanded = expand_durations(hidden, {begin, begin + ids.size()}, config_.max_frames);
    const auto frames = expanded.size() / 384;
    auto mel =
        output(decoder_->forward(
                   {{"hidden",
                     {expanded.data(), {1, static_cast<int64_t>(frames), 384}, DType::kFloat32}}}),
               "spectrogram", frames * 80);
    internal::AudioResult result;
    result.sample_rate = config_.sample_rate;
    result.channels = 1;
    result.samples = output(
        vocoder_->forward({{"spectrogram",
                            {mel.data(), {1, static_cast<int64_t>(frames), 80}, DType::kFloat32}}}),
        "audio", frames * 256);
    return result;
}
} // namespace trtmc::fastspeech2_conformer
