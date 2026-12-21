/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "trtmc/task.h"

#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>

static_assert(std::is_abstract_v<trtmc::ITextGeneration>);
static_assert(std::is_abstract_v<trtmc::IVisionLanguageGeneration>);
static_assert(std::is_abstract_v<trtmc::IImageGeneration>);
static_assert(std::is_abstract_v<trtmc::IImageEditing>);
static_assert(std::is_abstract_v<trtmc::IImageBatchGeneration>);
static_assert(std::is_abstract_v<trtmc::IWorldModelGeneration>);
static_assert(std::is_abstract_v<trtmc::IAudioGeneration>);
static_assert(std::is_abstract_v<trtmc::IStreamingAudioGeneration>);
static_assert(std::is_abstract_v<trtmc::IMultichannelStreamingAudioGeneration>);
static_assert(std::is_abstract_v<trtmc::ITranscription>);
static_assert(std::is_abstract_v<trtmc::IBatchTranscription>);
static_assert(std::is_abstract_v<trtmc::IStreamingTranscription>);
static_assert(std::is_abstract_v<trtmc::ISpeechToSpeech>);
static_assert(std::is_abstract_v<trtmc::ISpeechSessionProvider>);
static_assert(std::is_abstract_v<trtmc::ISpeechBatchSessionProvider>);
static_assert(std::is_abstract_v<trtmc::ISpeechToolSessionProvider>);
static_assert(std::is_abstract_v<trtmc::IEmbedding>);
static_assert(std::is_abstract_v<trtmc::IEncoding>);
static_assert(std::is_abstract_v<trtmc::IReranking>);
static_assert(std::is_abstract_v<trtmc::ISegmentation>);
static_assert(std::is_abstract_v<trtmc::IPointPromptedSegmentation>);
static_assert(std::is_abstract_v<trtmc::ITextPromptedSegmentation>);
static_assert(std::is_abstract_v<trtmc::IStereoDisparity>);
static_assert(std::is_abstract_v<trtmc::IImageClassification>);
static_assert(std::is_abstract_v<trtmc::IObjectDetection>);
static_assert(std::is_abstract_v<trtmc::IDocumentLayout>);
static_assert(std::is_abstract_v<trtmc::IPoseHypothesisRefinement>);
static_assert(std::is_abstract_v<trtmc::IImageFeatureExtractor>);
static_assert(std::is_abstract_v<trtmc::IVideoSegmentation>);
static_assert(std::is_abstract_v<trtmc::IVideoSegmentationSession>);
static_assert(std::is_abstract_v<trtmc::INeuralOperator>);
static_assert(std::is_abstract_v<trtmc::ITimeSeriesForecast>);
static_assert(std::is_abstract_v<trtmc::IRobotControl>);
static_assert(std::is_abstract_v<trtmc::ILoraAdapterManager>);
static_assert(!std::is_same_v<trtmc::TextGenerationConfig, trtmc::ImageGenerationConfig>);
static_assert(!std::is_same_v<trtmc::AudioGenerationConfig, trtmc::SpeechToSpeechConfig>);

namespace {

class TextAndEmbedding final : public trtmc::ITextGeneration,
                               public trtmc::ITextGenerationDefaults,
                               public trtmc::IEmbedding {
  public:
    const char* task() const noexcept override { return trtmc::ITextGeneration::kTask; }
    std::int32_t default_max_new_tokens() const override { return 8; }

    trtmc::TextResult generate(const std::string& prompt,
                               const trtmc::TextGenerationConfig& config) override {
        return {prompt, {config.max_new_tokens}};
    }

    trtmc::EmbeddingResult embed(const std::string& text) override {
        return {{static_cast<float>(text.size())}, 1};
    }
};

class LegacyText final : public trtmc::ITextGeneration {
  public:
    std::int32_t default_max_new_tokens() const override { return 512; }

    trtmc::TextResult generate(const std::string& prompt,
                               const trtmc::TextGenerationConfig& config) override {
        return {prompt, {config.max_new_tokens}};
    }
};

class RequestDefaultsText final : public trtmc::ITextGeneration,
                                  public trtmc::ITextGenerationRequestDefaults {
  public:
    std::int32_t default_max_new_tokens() const override { return 16; }

    trtmc::TextResult generate(const std::string& prompt,
                               const trtmc::TextGenerationConfig& config) override {
        return {prompt, {config.max_new_tokens, config.eos_token_id}};
    }

    trtmc::TextResult generate_with_default_limit(const std::string& prompt,
                                                  trtmc::TextGenerationConfig config) override {
        config.max_new_tokens = 4;
        return generate(prompt, config);
    }
};

void test_request_defaults_dispatch() {
    RequestDefaultsText task;
    auto& text = static_cast<trtmc::ITextGeneration&>(task);
    const auto automatic = text.generate_with_default_limit("hello");
    if (automatic.text != "hello" || automatic.token_ids != std::vector<std::int32_t>{4, -1})
        throw std::runtime_error("default generation did not use the request defaults capability");

    trtmc::TextGenerationConfig config;
    config.max_new_tokens = 8;
    config.eos_token_id = 7;
    const auto configured = text.generate_with_default_limit("hello", config);
    if (configured.text != "hello" || configured.token_ids != std::vector<std::int32_t>{4, 7})
        throw std::runtime_error("request defaults dispatch lost generation configuration");
    if (text.generate("hello", config).token_ids != std::vector<std::int32_t>{8, 7})
        throw std::runtime_error("explicit generation did not preserve its token limit");
}

void test_robot_observation() {
    const float pixels[] = {0.0F, 0.5F, 1.0F};
    const float state[] = {0.25F};
    const trtmc::RobotObservation observation{{pixels, 3}, 1, 1, 3, {state, 1}};
    if (observation.image_pixels.size() != 3 || observation.state.size() != 1)
        throw std::runtime_error("RobotObservation did not preserve its input spans");
}
class DetectionTask final : public trtmc::IObjectDetection {
  public:
    const char* task() const noexcept override { return trtmc::IObjectDetection::kTask; }

    trtmc::ObjectDetectionResult detect(const float*, std::int32_t, std::int32_t) override {
        trtmc::ObjectDetectionResult result;
        result.boxes.push_back(trtmc::DetectionBox{1.0F, 2.0F, 3.0F, 4.0F, 0.9F, 3});
        result.image_height = 2;
        result.image_width = 2;
        return result;
    }
};

void test_object_detection_task() {
    const float pixels[] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
    DetectionTask detection_task;
    auto result = detection_task.detect(pixels, 2, 2);
    if (result.boxes.size() != 1 || result.boxes[0].class_id != 3 ||
        result.boxes[0].score != 0.9F || result.boxes[0].x_max != 3.0F ||
        result.image_height != 2 || result.image_width != 2) {
        throw std::runtime_error("DetectionTask did not preserve the detection result");
    }
}

void test_text_and_embedding() {
    std::unique_ptr<trtmc::ITask> task = std::make_unique<TextAndEmbedding>();
    if (std::string(task->task()) != trtmc::ITextGeneration::kTask)
        throw std::runtime_error("text generation or embedding contract mismatch");

    auto* text = dynamic_cast<trtmc::ITextGeneration*>(task.get());
    auto* embedding = dynamic_cast<trtmc::IEmbedding*>(task.get());
    if (text == nullptr || embedding == nullptr)
        throw std::runtime_error("text generation or embedding contract mismatch");
    LegacyText legacy;
    auto& legacy_task = static_cast<trtmc::ITextGeneration&>(legacy);
    if (legacy_task.generate("hello").token_ids != std::vector<std::int32_t>{128})
        throw std::runtime_error("text generation or embedding contract mismatch");
    const auto default_result = text->generate("hello");
    if (default_result.text != "hello" || default_result.token_ids != std::vector<std::int32_t>{8})
        throw std::runtime_error("text generation or embedding contract mismatch");
    trtmc::TextGenerationConfig explicit_config;
    explicit_config.max_new_tokens = 128;
    const auto explicit_result = text->generate("hello", explicit_config);
    if (explicit_result.token_ids != std::vector<std::int32_t>{128})
        throw std::runtime_error("text generation or embedding contract mismatch");
    if (text->generate_with_default_limit("hello").token_ids !=
        std::vector<std::int32_t>{text->default_max_new_tokens()})
        throw std::runtime_error("named default generation budget mismatch");
    if (embedding->embed("abc").data != std::vector<float>{3.0F})
        throw std::runtime_error("text generation or embedding contract mismatch");
}

} // namespace

int main() {
    trtmc::AudioGenerationConfig audio_config;
    if (audio_config.talker_max_new_tokens != 0)
        return 1;
    audio_config.talker_max_new_tokens = 32;
    if (audio_config.talker_max_new_tokens != 32)
        return 1;

    const float forecast_values[] = {1.0F, 2.0F};
    const float forecast_mask[] = {1.0F, 1.0F};
    const trtmc::ForecastRequest forecast_request{{forecast_values, 2}, {forecast_mask, 2}, 7};
    if (forecast_request.frequency != 7)
        return 1;

    test_robot_observation();
    test_object_detection_task();

    test_text_and_embedding();
    test_request_defaults_dispatch();

    std::cerr << "ALL PASSED\n";
    return 0;
}
