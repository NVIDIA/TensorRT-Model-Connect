/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "trtmc/bundle.h"
#include "trtmc/task.h"

#include <cstdint>
#include <iosfwd>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace trtmc {
class Model;
}

namespace trtmc::cli {

enum class CommandKind {
    kHelp,
    kVersion,
    kInspect,
    kRun,
    kEncode,
    kEmbed,
    kEmbedAudioVideo,
    kRerank,
    kClassify,
    kDetect,
    kLayout,
    kDetectKeypoints,
    kExtractFeatures,
    kExtractAudioFeatures,
    kPredictStructure,
    kDisparity,
    kDepth,
    kGeometry,
    kSegment,
    kSegmentPrompted,
    kVideoSegment,
    kDescribeVideo,
    kGenerateAudio,
    kGenerateAudioDiffusion,
    kTranscribe,
    kTranscribeBatch,
    kTranscribeStreaming,
    kSpeak,
    kSpeechSession,
    kGenerateImage,
    kGenerateImageBatch,
    kGenerateVideo,
    kSolve,
    kForecast,
    kForecastConditioned,
    kControl,
    kGenerateWorld,
    kEncodeAudio,
    kDecodeAudio,
    kClassifyVideo,
    kEncodeDocument,
    kRetrieveEmbeddings,
};

struct Command {
    CommandKind kind{CommandKind::kHelp};
    std::string name;
    std::string bundle;
    std::string runtime_root;
    std::unordered_map<std::string, std::string> options;
    std::vector<std::string> frames;
    std::vector<std::string> inputs;
    std::uint64_t kv_cache_size_bytes{0};
    std::string runtime_cache_path;
    bool cuda_graphs{false};
    std::string selected_task{};
    std::vector<std::pair<std::string, std::string>> config_entries{};
};

Command parse_args(int argc, char** argv);
int dispatch(const Command& command, ITask& task, std::ostream& output);
int dispatch(const Command& command, const Model& model, std::ostream& output);
void print_usage(std::ostream& output);
int run(int argc, char** argv, std::ostream& output, std::ostream& error);

} // namespace trtmc::cli
