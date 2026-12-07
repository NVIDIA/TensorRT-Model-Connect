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
static_assert(std::is_abstract_v<trtmc::IVideoGeneration>);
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

void test_structured_video_generation_contract() {
    trtmc::AudioResult stereo;
    stereo.samples = {0.25F, -0.25F, 0.5F, -0.5F};
    stereo.num_samples = static_cast<std::int32_t>(stereo.samples.size());
    stereo.sample_rate = 32000;
    stereo.num_channels = 2;

    trtmc::VideoGenerationRequest request;
    request.prompt = "ordered references";
    request.mode = trtmc::VideoGenerationMode::kReferenceToVideoAudio;
    request.config.video_num_frames = 124;

    trtmc::VideoReferenceInput image;
    image.kind = trtmc::VideoReferenceKind::kImage;
    trtmc::VideoReferenceInput audio;
    audio.kind = trtmc::VideoReferenceKind::kAudio;
    audio.audio = stereo;
    trtmc::VideoReferenceInput video;
    video.kind = trtmc::VideoReferenceKind::kVideo;
    video.video.soundtrack = stereo;
    request.references = {image, audio, video};

    if (stereo.num_channels != 2 || stereo.num_samples != 4 ||
        request.mode != trtmc::VideoGenerationMode::kReferenceToVideoAudio ||
        request.config.video_num_frames != 124 || request.references.size() != 3 ||
        request.references[0].kind != trtmc::VideoReferenceKind::kImage ||
        request.references[1].kind != trtmc::VideoReferenceKind::kAudio ||
        request.references[2].kind != trtmc::VideoReferenceKind::kVideo ||
        request.references[2].video.soundtrack.num_channels != 2) {
        throw std::runtime_error("structured video request did not preserve mode or media order");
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
    test_structured_video_generation_contract();

    test_text_and_embedding();

    std::cerr << "ALL PASSED\n";
    return 0;
}
