/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "cli/cli.h"

#include "bundle_provenance.h"
#include "cli/codec_output.h"
#include "cli/family_cli.h"
#include "cli/io.h"
#include "cli/sdk_dispatch.h"
#include "config.h"
#include "task_runtime.h"
#include "trtmc/audio.hpp"
#include "trtmc/control.hpp"
#include "trtmc/runtime/family_loader.h"
#include "trtmc/stream.hpp"
#include "trtmc/text.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <limits>
#include <memory>
#include <nlohmann/json.hpp>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace trtmc::cli {

namespace detail {

namespace fs = std::filesystem;

struct CommandSpec {
    CommandKind kind;
    std::unordered_set<std::string> options;
};

const std::unordered_map<std::string, CommandSpec>& command_specs() {
    static const std::unordered_map<std::string, CommandSpec> specs{
        {"run",
         {CommandKind::kRun,
          {"--prompt",
           "--system-prompt",
           "--token-ids",
           "--prompts",
           "--prefix",
           "--suffix",
           "--context",
           "--source-language",
           "--target-language",
           "--image",
           "--images",
           "--max-new-tokens",
           "--source-language-token-id",
           "--forced-bos-token-id",
           "--temperature",
           "--top-k",
           "--top-p",
           "--min-p",
           "--seed",
           "--repetition-penalty",
           "--generation-mode",
           "--block-length",
           "--threshold",
           "--use-chat-template",
           "--enable-thinking",
           "--lora-adapter",
           "--lora-adapter-id",
           "--num-steps",
           "--guidance-scale",
           "--cfg-scale",
           "--sde-gamma",
           "--initial-latents-raw",
           "--condition-latents-raw",
           "--condition-mask-raw",
           "--sampling-steps-raw",
           "--sde-noise-raw"}}},
        {"encode",
         {CommandKind::kEncode,
          {"--text", "--text-pair", "--token-ids", "--segment-ids", "--attention-mask",
           "--blocked-attention", "--prediction-positions"}}},
        {"encode-document", {CommandKind::kEncodeDocument, {"--input"}}},
        {"embed",
         {CommandKind::kEmbed,
          {"--text", "--token-ids", "--image", "--title", "--body", "--role"}}},
        {"retrieve-embeddings", {CommandKind::kRetrieveEmbeddings, {"--query", "--image"}}},
        {"embed-av", {CommandKind::kEmbedAudioVideo, {"--text", "--audio", "--frame"}}},
        {"rerank", {CommandKind::kRerank, {"--query", "--document", "--image", "--documents"}}},
        {"classify", {CommandKind::kClassify, {"--image", "--audio"}}},
        {"classify-video", {CommandKind::kClassifyVideo, {"--frame"}}},
        {"detect-keypoints", {CommandKind::kDetectKeypoints, {"--image", "--regions"}}},
        {"detect", {CommandKind::kDetect, {"--image", "--prompt"}}},
        {"layout", {CommandKind::kLayout, {"--image"}}},
        {"extract-audio-features", {CommandKind::kExtractAudioFeatures, {"--input"}}},
        {"extract-features", {CommandKind::kExtractFeatures, {"--image"}}},
        {"predict-structure",
         {CommandKind::kPredictStructure,
          {"--input", "--input-encoding", "--output", "--output-json", "--num-steps", "--seed"}}},
        {"disparity", {CommandKind::kDisparity, {"--left", "--right"}}},
        {"depth", {CommandKind::kDepth, {"--image"}}},
        {"geometry", {CommandKind::kGeometry, {"--image", "--output"}}},
        {"segment", {CommandKind::kSegment, {"--image"}}},
        {"segment-prompted",
         {CommandKind::kSegmentPrompted,
          {"--image", "--prompt", "--point-x", "--point-y", "--foreground"}}},
        {"describe-video",
         {CommandKind::kDescribeVideo,
          {"--frame", "--prompt", "--max-new-tokens", "--temperature", "--top-k", "--top-p",
           "--min-p", "--seed", "--repetition-penalty", "--use-chat-template", "--generation-mode",
           "--system-prompt"}}},
        {"video-segment", {CommandKind::kVideoSegment, {"--frame", "--prompt"}}},
        {"encode-audio", {CommandKind::kEncodeAudio, {"--input", "--output", "--num-codebooks"}}},
        {"decode-audio", {CommandKind::kDecodeAudio, {"--input", "--output"}}},
        {"generate-audio",
         {CommandKind::kGenerateAudio,
          {"--prompt", "--description", "--output", "--max-new-tokens", "--talker-max-new-tokens",
           "--seed", "--stream", "--chunk-frames", "--language"}}},
        {"generate-audio-diffusion",
         {CommandKind::kGenerateAudioDiffusion,
          {"--prompt", "--negative-prompt", "--output", "--num-steps", "--guidance-scale",
           "--duration-seconds", "--seed", "--initial-latents-raw"}}},
        {"transcribe",
         {CommandKind::kTranscribe,
          {"--input", "--max-output-tokens", "--source-language", "--target-language",
           "--translate", "--beam-size", "--length-penalty", "--punctuation", "--timestamps",
           "--max-input-seconds", "--segment-length-seconds", "--segment-min-seconds",
           "--segment-overlap-seconds", "--lcs-merge"}}},
        {"transcribe-batch",
         {CommandKind::kTranscribeBatch,
          {"--input", "--max-output-tokens", "--source-language", "--target-language",
           "--translate", "--beam-size", "--length-penalty", "--punctuation", "--timestamps",
           "--max-input-seconds", "--segment-length-seconds", "--segment-min-seconds",
           "--segment-overlap-seconds", "--lcs-merge"}}},
        {"transcribe-streaming",
         {CommandKind::kTranscribeStreaming,
          {"--input", "--chunk-samples", "--max-new-tokens", "--att-context-left",
           "--att-context-right", "--language"}}},
        {"speak",
         {CommandKind::kSpeak,
          {"--input", "--output", "--max-new-tokens", "--seed", "--tail-frames"}}},
        {"speech-session",
         {CommandKind::kSpeechSession, {"--input", "--output", "--system-prompt", "--timeout-ms"}}},
        {"generate-image",
         {CommandKind::kGenerateImage,
          {"--prompt", "--image", "--images", "--mask", "--output", "--negative-prompt", "--height",
           "--width", "--num-steps", "--seed", "--guidance-scale", "--cfg-scale",
           "--initial-latents-raw"}}},
        {"generate-image-batch",
         {CommandKind::kGenerateImageBatch,
          {"--prompts", "--seeds", "--output", "--negative-prompt", "--height", "--width",
           "--num-steps", "--guidance-scale", "--cfg-scale"}}},
        {"generate-video",
         {CommandKind::kGenerateVideo,
          {"--prompt", "--image", "--audio", "--output", "--negative-prompt", "--height", "--width",
           "--num-frames", "--num-steps", "--seed", "--guidance-scale", "--cfg-scale",
           "--initial-latents-raw"}}},
        {"solve", {CommandKind::kSolve, {"--branch", "--trunk"}}},
        {"forecast", {CommandKind::kForecast, {"--input", "--mask", "--frequency"}}},
        {"forecast-conditioned", {CommandKind::kForecastConditioned, {"--input"}}},
        {"control", {CommandKind::kControl, {"--image", "--state", "--output"}}},
        {"generate-world",
         {CommandKind::kGenerateWorld,
          {"--prompt", "--image", "--action", "--camera-trajectory", "--intrinsics", "--num-frames",
           "--output", "--initial-latents-raw", "--height", "--width", "--num-steps", "--seed",
           "--guidance-scale", "--cfg-scale"}}},
    };
    return specs;
}

bool is_byok_option(const std::string& option) {
    return option == "--byok-library" || option == "--byok-function" || option == "--byok-name";
}

void load_byok_extension(const Command& command) {
    trtmc::load_byok_kernel(command.options.at("--byok-library"),
                            command.options.at("--byok-function"),
                            command.options.at("--byok-name"), command.runtime_root);
}

std::string take_value(int argc, char** argv, int& index, const std::string& option,
                       bool allow_empty = false) {
    if (index + 1 >= argc)
        throw std::invalid_argument(option + " requires a value");
    ++index;
    std::string value = argv[index];
    const bool text_input = option == "--prompt" || option == "--prefix" || option == "--suffix" ||
                            option == "--context" || option == "--text" || option == "--query" ||
                            option == "--document" || option == "--system-prompt" ||
                            option == "--text-pair" || option == "--title" || option == "--body";
    if (value.empty() && !text_input && !allow_empty)
        throw std::invalid_argument(option + " requires a non-empty value");
    return value;
}

std::uint64_t parse_byte_size(const std::string& text) {
    std::uint64_t multiplier = 1;
    std::string number = text;
    if (text.size() > 3 && text.compare(text.size() - 3, 3, "GiB") == 0) {
        multiplier = 1024ULL * 1024ULL * 1024ULL;
        number.resize(number.size() - 3);
    } else if (text.size() > 2 && text.compare(text.size() - 2, 2, "GB") == 0) {
        multiplier = 1000ULL * 1000ULL * 1000ULL;
        number.resize(number.size() - 2);
    }
    if (number.empty() || !std::all_of(number.begin(), number.end(), [](unsigned char value) {
            return value >= '0' && value <= '9';
        })) {
        throw std::invalid_argument(
            "--kv-cache-size must be positive integer bytes or a value like 1GB or 1GiB");
    }
    std::size_t consumed = 0;
    std::uint64_t value = 0;
    try {
        value = std::stoull(number, &consumed);
    } catch (const std::exception&) {
        throw std::invalid_argument("--kv-cache-size is outside its valid range");
    }
    if (value == 0 || consumed != number.size() ||
        value > std::numeric_limits<std::uint64_t>::max() / multiplier) {
        throw std::invalid_argument("--kv-cache-size is outside its valid range");
    }
    return value * multiplier;
}

std::string require_option(const Command& command, const std::string& option) {
    const auto found = command.options.find(option);
    if (found == command.options.end())
        throw std::invalid_argument(command.name + " requires " + option);
    return found->second;
}

bool has_option(const Command& command, const std::string& option) {
    return command.options.find(option) != command.options.end();
}

std::int32_t parse_int32(const std::string& value, const std::string& option,
                         std::int32_t minimum = std::numeric_limits<std::int32_t>::min()) {
    std::size_t consumed = 0;
    long long parsed = 0;
    try {
        parsed = std::stoll(value, &consumed);
    } catch (const std::exception&) {
        throw std::invalid_argument(option + " must be an integer");
    }
    if (consumed != value.size() || parsed < minimum ||
        parsed > std::numeric_limits<std::int32_t>::max()) {
        throw std::invalid_argument(option + " is outside its valid integer range");
    }
    return static_cast<std::int32_t>(parsed);
}

float parse_float(const std::string& value, const std::string& option) {
    std::size_t consumed = 0;
    float parsed = 0.0F;
    try {
        parsed = std::stof(value, &consumed);
    } catch (const std::exception&) {
        throw std::invalid_argument(option + " must be a number");
    }
    if (consumed != value.size() || !std::isfinite(parsed))
        throw std::invalid_argument(option + " must be a finite number");
    return parsed;
}

bool parse_bool(const std::string& value, const std::string& option) {
    if (value == "true")
        return true;
    if (value == "false")
        return false;
    throw std::invalid_argument(option + " must be true or false");
}

std::int32_t int_option(const Command& command, const std::string& option,
                        std::int32_t default_value,
                        std::int32_t minimum = std::numeric_limits<std::int32_t>::min()) {
    const auto found = command.options.find(option);
    if (found == command.options.end())
        return default_value;
    return parse_int32(found->second, option, minimum);
}

float float_option(const Command& command, const std::string& option, float default_value) {
    const auto found = command.options.find(option);
    if (found == command.options.end())
        return default_value;
    return parse_float(found->second, option);
}

std::int32_t checked_count(std::size_t count, const std::string& field) {
    if (count > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()))
        throw std::runtime_error(field + " has too many elements");
    return static_cast<std::int32_t>(count);
}

constexpr std::uint64_t kMaxRawLatentBytes = 256ULL * 1024ULL * 1024ULL;

std::vector<float> read_float32_file(const std::string& path, std::uint64_t max_bytes) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input)
        throw std::runtime_error("unable to open float32 file: " + path);
    const std::streampos end = input.tellg();
    if (end <= 0)
        throw std::runtime_error("float32 file is empty: " + path);
    const auto bytes = static_cast<std::uint64_t>(end);
    if (max_bytes > 0 && bytes > max_bytes)
        throw std::invalid_argument("float32 file exceeds the input size limit: " + path);
    if (bytes % sizeof(float) != 0)
        throw std::runtime_error("float32 file size is not a multiple of 4 bytes: " + path);
    if (bytes > static_cast<std::uint64_t>(std::numeric_limits<std::streamsize>::max()) ||
        bytes / sizeof(float) >
            static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
        throw std::runtime_error("float32 file is too large: " + path);
    }
    std::vector<float> values(static_cast<std::size_t>(bytes / sizeof(float)));
    input.seekg(0, std::ios::beg);
    input.read(reinterpret_cast<char*>(values.data()), static_cast<std::streamsize>(bytes));
    if (input.gcount() != static_cast<std::streamsize>(bytes))
        throw std::runtime_error("float32 file ended while reading: " + path);
    for (const float value : values) {
        if (!std::isfinite(value))
            throw std::runtime_error("float32 file contains a non-finite value: " + path);
    }
    return values;
}

std::vector<std::string> read_lines(const std::string& path) {
    std::ifstream input(path);
    if (!input)
        throw std::runtime_error("unable to open text file: " + path);
    std::vector<std::string> lines;
    for (std::string line; std::getline(input, line);) {
        lines.push_back(std::move(line));
    }
    if (lines.empty())
        throw std::runtime_error("text file has no lines: " + path);
    return lines;
}

std::string read_structure_document(const std::string& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input)
        throw std::runtime_error("unable to open structure request: " + path);
    std::string document{std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
    if (input.bad())
        throw std::runtime_error("failed to read structure request: " + path);
    if (document.empty())
        throw std::invalid_argument("structure request must not be empty");
    return document;
}

std::vector<std::string> read_nonempty_lines(const std::string& path) {
    auto lines = read_lines(path);
    lines.erase(std::remove(lines.begin(), lines.end(), std::string{}), lines.end());
    if (lines.empty())
        throw std::runtime_error("text file has no non-empty lines: " + path);
    return lines;
}

std::vector<std::uint32_t> parse_seeds(const std::string& text) {
    std::vector<std::uint32_t> seeds;
    std::istringstream input(text);
    for (std::string token; std::getline(input, token, ',');) {
        std::size_t consumed = 0;
        unsigned long long value = 0;
        try {
            value = std::stoull(token, &consumed);
        } catch (const std::exception&) {
            throw std::invalid_argument("--seeds must be comma-separated uint32 values");
        }
        if (consumed != token.size() || value > std::numeric_limits<std::uint32_t>::max())
            throw std::invalid_argument("--seeds must be comma-separated uint32 values");
        seeds.push_back(static_cast<std::uint32_t>(value));
    }
    if (seeds.empty())
        throw std::invalid_argument("--seeds must not be empty");
    return seeds;
}

io::LoadedImage read_image(const std::string& path, int expected_height, int expected_width,
                           std::size_t max_pixels = 0, std::size_t max_decode_bytes = 0) {
    io::LoadedImage image =
        io::read_image(path, expected_height, expected_width, max_pixels, max_decode_bytes);
    if (image.empty())
        throw std::runtime_error("unable to decode image: " + path);
    return image;
}

io::LoadedImage read_image(const std::string& path, std::size_t max_pixels,
                           std::size_t max_decode_bytes) {
    return read_image(path, 0, 0, max_pixels, max_decode_bytes);
}

constexpr std::streamoff kMaxCodecInputBytes = 8 * 1024 * 1024;

AudioResult read_audio(const std::string& path) {
    AudioResult audio = io::read_wav(path);
    if (audio.samples.empty() || audio.sample_rate <= 0)
        throw std::runtime_error("WAV contains no audio: " + path);
    return audio;
}

template <typename Interface>
Interface& require_interface(ITask& task) {
    auto* interface = dynamic_cast<Interface*>(&task);
    if (interface == nullptr)
        throw std::runtime_error("loaded family does not implement the requested Task API");
    return *interface;
}

void require_finite(const std::vector<float>& values, const std::string& field) {
    for (const float value : values) {
        if (!std::isfinite(value))
            throw std::runtime_error(field + " contains a non-finite value");
    }
}

void write_json(std::ostream& output, const nlohmann::json& value) {
    output << value.dump() << '\n';
}

using app::read_provenance;

nlohmann::json text_json(const TextResult& result) {
    nlohmann::json value{{"text", result.text},
                         {"token_ids", result.token_ids},
                         {"setup_ms", result.setup_ms},
                         {"prefill_ms", result.prefill_ms},
                         {"decode_ms", result.decode_ms}};
    if (!result.segments.empty()) {
        value["segments"] = nlohmann::json::array();
        for (const auto& segment : result.segments) {
            value["segments"].push_back({{"start_seconds", segment.start_seconds},
                                         {"end_seconds", segment.end_seconds},
                                         {"text", segment.text},
                                         {"token_ids", segment.token_ids}});
        }
    }
    return value;
}

nlohmann::json text_json(const TextResultView& result) {
    nlohmann::json ids = nlohmann::json::array();
    for (const auto id : result.token_ids)
        ids.push_back(id);
    nlohmann::json value{{"text", std::string(result.text)},
                         {"token_ids", std::move(ids)},
                         {"setup_ms", result.setup_ms},
                         {"prefill_ms", result.prefill_ms},
                         {"decode_ms", result.decode_ms}};
    if (!result.segments.empty()) {
        value["segments"] = nlohmann::json::array();
        for (const auto& segment : result.segments) {
            nlohmann::json token_ids = nlohmann::json::array();
            for (const auto id : segment.token_ids)
                token_ids.push_back(id);
            value["segments"].push_back({{"start_seconds", segment.start_seconds},
                                         {"end_seconds", segment.end_seconds},
                                         {"text", std::string(segment.text)},
                                         {"token_ids", std::move(token_ids)}});
        }
    }
    return value;
}

nlohmann::json text_json(const TextContinuationResult& result) {
    return text_json(TextResultView{result.text(), result.token_ids(), result.setup_ms(),
                                    result.prefill_ms(), result.decode_ms(), result.segments()});
}

Config task_config(const Command& command, const std::vector<ConfigField>& fields,
                   std::initializer_list<std::string_view> input_options) {
    Config config;
    auto add = [&](std::string name, const std::string& text) {
        const auto field =
            std::find_if(fields.begin(), fields.end(),
                         [&](const ConfigField& field) { return field.name == name; });
        if (field == fields.end())
            throw std::invalid_argument("selected model/Task does not declare config '" + name +
                                        "'");
        config.add(std::move(name), app::parse_config_value(text, *field));
    };
    for (const auto& [option, value] : command.options) {
        if (is_byok_option(option) || option == "--lora-adapter" ||
            std::find(input_options.begin(), input_options.end(), option) != input_options.end())
            continue;
        auto name = option.substr(2);
        std::replace(name.begin(), name.end(), '-', '_');
        add(std::move(name), value);
    }
    for (const auto& [name, value] : command.config_entries)
        add(name, value); // Preserve duplicates so the family rejects them.
    return config;        // Missing keys stay missing; no application defaults.
}

AudioCodecTokens read_codec_packet(const std::string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const auto size = file.tellg();
    if (size <= 0 || size > kMaxCodecInputBytes)
        throw std::invalid_argument("codec token JSON must be nonempty and at most 8 MiB");
    std::string bytes(static_cast<std::size_t>(size), '\0');
    if (!file.seekg(0) || !file.read(bytes.data(), size))
        throw std::runtime_error("unable to read codec input");
    const auto json = nlohmann::json::parse(bytes);
    auto integer = [](const nlohmann::json& value) -> std::int64_t {
        if (!value.is_number_integer() ||
            (value.is_number_unsigned() &&
             value.get<std::uint64_t>() >
                 static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())))
            throw std::invalid_argument("codec metadata requires signed-range integers");
        return value.get<std::int64_t>();
    };
    auto integer32 = [&](const nlohmann::json& value) -> std::int32_t {
        const auto number = integer(value);
        if (number < std::numeric_limits<std::int32_t>::min() ||
            number > std::numeric_limits<std::int32_t>::max())
            throw std::invalid_argument("codec integer exceeds int32 range");
        return static_cast<std::int32_t>(number);
    };
    AudioCodecTokens tokens;
    tokens.codebooks = integer32(json.at("codebooks"));
    tokens.frames = integer(json.at("frames"));
    tokens.audio_frames = integer(json.at("audio_frames"));
    tokens.sample_rate = integer32(json.at("sample_rate"));
    tokens.channels = integer32(json.at("channels"));
    tokens.codec_id = json.at("codec_id").get<std::string>();
    if (!json.at("codes").is_array())
        throw std::invalid_argument("codec codes must be an integer array");
    for (const auto& code : json.at("codes"))
        tokens.codes.push_back(integer32(code));
    return tokens;
}

CodecTokenPacketView codec_packet_view(const AudioCodecTokens& tokens) {
    if (tokens.codebooks <= 0 || tokens.frames <= 0 || tokens.audio_frames <= 0 ||
        tokens.sample_rate <= 0 || tokens.channels <= 0)
        throw std::invalid_argument("codec packet dimensions and audio format must be positive");
    return {{{tokens.codes.data(), tokens.codes.size()},
             static_cast<std::uint64_t>(tokens.codebooks),
             static_cast<std::uint64_t>(tokens.frames)},
            static_cast<std::uint64_t>(tokens.audio_frames),
            static_cast<std::uint32_t>(tokens.sample_rate),
            static_cast<std::uint32_t>(tokens.channels),
            tokens.codec_id};
}

void write_encoded_packet(const std::string& path, const CodecTokenPacketView& packet,
                          std::ostream& output) {
    nlohmann::json codes = nlohmann::json::array();
    for (const auto code : packet.codes.tokens)
        codes.push_back(code);
    const nlohmann::json encoded{
        {"codes", std::move(codes)},         {"codebooks", packet.codes.codebooks},
        {"frames", packet.codes.frames},     {"audio_frames", packet.audio_frames},
        {"sample_rate", packet.sample_rate}, {"channels", packet.channels},
        {"codec_id", packet.codec_id}};
    write_codec_output(path, [&](std::ostream& file) { file << encoded.dump() << '\n'; });
    write_json(
        output,
        {{"output", path}, {"codebooks", packet.codes.codebooks}, {"frames", packet.codes.frames}});
}

nlohmann::json stream_result_json(const TranscriptionStreamResult& result) {
    return {{"text", result.text},
            {"token_ids", result.token_ids},
            {"is_final", result.is_final},
            {"chunk_index", result.chunk_index},
            {"accepted_samples", result.accepted_samples},
            {"sample_rate", result.sample_rate}};
}

nlohmann::json embedding_json(const EmbeddingResult& result) {
    require_finite(result.data, "embedding");
    return {{"dim", result.dim}, {"values", result.data}};
}

TranscriptionConfig transcription_config(const Command& command, std::int32_t input_sample_rate) {
    TranscriptionConfig config;
    config.input_sample_rate = input_sample_rate;
    config.max_output_tokens =
        int_option(command, "--max-output-tokens", config.max_output_tokens, 1);
    config.beam_size = int_option(command, "--beam-size", config.beam_size, 1);
    config.length_penalty = float_option(command, "--length-penalty", config.length_penalty);
    if (has_option(command, "--source-language"))
        config.source_language = command.options.at("--source-language");
    if (has_option(command, "--target-language"))
        config.target_language = command.options.at("--target-language");
    if (has_option(command, "--translate") &&
        parse_bool(command.options.at("--translate"), "--translate")) {
        config.task = TranscriptionTask::kTranslate;
    }
    if (has_option(command, "--punctuation"))
        config.punctuation = parse_bool(command.options.at("--punctuation"), "--punctuation");
    if (has_option(command, "--timestamps"))
        config.timestamps = parse_bool(command.options.at("--timestamps"), "--timestamps");
    config.max_input_duration_seconds =
        float_option(command, "--max-input-seconds", config.max_input_duration_seconds);
    config.segment_duration_seconds =
        float_option(command, "--segment-length-seconds", config.segment_duration_seconds);
    config.segment_min_duration_seconds =
        float_option(command, "--segment-min-seconds", config.segment_min_duration_seconds);
    config.segment_overlap_seconds =
        float_option(command, "--segment-overlap-seconds", config.segment_overlap_seconds);
    if (has_option(command, "--lcs-merge"))
        config.lcs_merge = parse_bool(command.options.at("--lcs-merge"), "--lcs-merge");
    if (config.length_penalty < 0.0F)
        throw std::invalid_argument("--length-penalty must be non-negative");
    if (has_option(command, "--max-input-seconds") && config.max_input_duration_seconds <= 0.0F)
        throw std::invalid_argument("--max-input-seconds must be positive");
    if (has_option(command, "--segment-length-seconds") && config.segment_duration_seconds <= 0.0F)
        throw std::invalid_argument("--segment-length-seconds must be positive");
    if (has_option(command, "--segment-min-seconds") &&
        config.segment_min_duration_seconds <= 0.0F) {
        throw std::invalid_argument("--segment-min-seconds must be positive");
    }
    if (config.segment_overlap_seconds < 0.0F)
        throw std::invalid_argument("--segment-overlap-seconds must be non-negative");
    return config;
}

ImageGenerationConfig image_config(const Command& command) {
    ImageGenerationConfig config;
    if (has_option(command, "--negative-prompt"))
        config.negative_prompt = command.options.at("--negative-prompt");
    config.height = int_option(command, "--height", 0, 1);
    config.width = int_option(command, "--width", 0, 1);
    config.num_steps = int_option(command, "--num-steps", -1, 1);
    config.seed = int_option(command, "--seed", -1);
    config.guidance_scale = float_option(command, "--guidance-scale", -1.0F);
    config.cfg_scale = float_option(command, "--cfg-scale", -1.0F);
    if (has_option(command, "--initial-latents-raw")) {
        const std::uint64_t max_bytes = (command.kind == CommandKind::kGenerateVideo ||
                                         command.kind == CommandKind::kGenerateWorld)
                                            ? kMaxRawLatentBytes
                                            : 0ULL;
        config.initial_latents =
            read_float32_file(command.options.at("--initial-latents-raw"), max_bytes);
    }
    if (has_option(command, "--guidance-scale") && config.guidance_scale < 0.0F)
        throw std::invalid_argument("--guidance-scale must be non-negative");
    if (has_option(command, "--cfg-scale") && config.cfg_scale < 0.0F)
        throw std::invalid_argument("--cfg-scale must be non-negative");
    return config;
}

void validate_image_result(const ImageResult& result) {
    if (result.height <= 0 || result.width <= 0 || result.channels != 3 || result.num_frames <= 0) {
        throw std::runtime_error("image result must be non-empty RGB HWC/THWC data");
    }
    const auto frame_size =
        static_cast<std::size_t>(result.height) * static_cast<std::size_t>(result.width) * 3U;
    const auto expected = frame_size * static_cast<std::size_t>(result.num_frames);
    if (result.pixels.size() != expected)
        throw std::runtime_error("image result size does not match its dimensions");
    require_finite(result.pixels, "image result");
}

nlohmann::json write_image(const ImageResult& result, const std::string& path) {
    if (result.pixels.empty() && result.height == 0 && result.width == 0 && result.channels == 3 &&
        result.num_frames == 0) {
        return {{"worker", true}};
    }
    validate_image_result(result);
    if (result.num_frames != 1)
        throw std::runtime_error("generate-image received multiple frames; use generate-video");
    io::save_png(result, path);
    return {{"output", path}, {"height", result.height}, {"width", result.width}};
}

nlohmann::json write_video(const ImageResult& result, const std::string& directory) {
    if (result.pixels.empty() && result.height == 0 && result.width == 0 && result.channels == 3 &&
        result.num_frames == 0) {
        return {{"worker", true}};
    }
    validate_image_result(result);
    fs::create_directories(directory);
    const auto frame_size =
        static_cast<std::size_t>(result.height) * static_cast<std::size_t>(result.width) * 3U;
    nlohmann::json files = nlohmann::json::array();
    for (std::int32_t frame = 0; frame < result.num_frames; ++frame) {
        std::ostringstream filename;
        filename << "frame-" << std::setw(6) << std::setfill('0') << frame << ".png";
        const fs::path path = fs::path(directory) / filename.str();
        const auto offset = frame_size * static_cast<std::size_t>(frame);
        const auto begin = result.pixels.begin() + static_cast<std::ptrdiff_t>(offset);
        std::vector<float> pixels(begin, begin + static_cast<std::ptrdiff_t>(frame_size));
        io::save_png(path.string(), pixels, result.width, result.height);
        files.push_back(path.string());
    }
    return {{"output", directory},
            {"frames", std::move(files)},
            {"height", result.height},
            {"width", result.width}};
}

ImageResult generate_image(const Command& command, ITask& task) {
    const std::string prompt = require_option(command, "--prompt");
    const ImageGenerationConfig config = image_config(command);
    if (has_option(command, "--image")) {
        const io::LoadedImage image = read_image(require_option(command, "--image"));
        return require_interface<IImageEditing>(task).generate_image(
            prompt, image.pixels.data(), image.height, image.width, config);
    }
    return require_interface<IImageGeneration>(task).generate_image(prompt, config);
}

const char* event_kind_name(SpeechSessionEventKind kind) {
    switch (kind) {
    case SpeechSessionEventKind::kAgentAudio:
        return "agent_audio";
    case SpeechSessionEventKind::kAgentText:
        return "agent_text";
    case SpeechSessionEventKind::kUserTranscript:
        return "user_transcript";
    case SpeechSessionEventKind::kTurnStarted:
        return "turn_started";
    case SpeechSessionEventKind::kTurnFinished:
        return "turn_finished";
    case SpeechSessionEventKind::kYielded:
        return "yielded";
    case SpeechSessionEventKind::kCancelled:
        return "cancelled";
    case SpeechSessionEventKind::kReset:
        return "reset";
    case SpeechSessionEventKind::kError:
        return "error";
    case SpeechSessionEventKind::kInputFinished:
        return "input_finished";
    case SpeechSessionEventKind::kUserSpeechStarted:
        return "user_speech_started";
    case SpeechSessionEventKind::kUserSpeechStopped:
        return "user_speech_stopped";
    case SpeechSessionEventKind::kFunctionCall:
        return "function_call";
    case SpeechSessionEventKind::kFunctionCallStarted:
        return "function_call_started";
    case SpeechSessionEventKind::kFunctionResponseFinished:
        return "function_response_finished";
    case SpeechSessionEventKind::kInputCleared:
        return "input_cleared";
    }
    throw std::logic_error("unknown speech event kind");
}

int dispatch_run(const Command& command, ITask& task, std::ostream& output) {
    if (!has_option(command, "--prompt") && !has_option(command, "--initial-latents-raw")) {
        throw std::invalid_argument("run requires --prompt or --initial-latents-raw");
    }
    const std::string prompt =
        has_option(command, "--prompt") ? command.options.at("--prompt") : std::string{};
    TextGenerationConfig config;
    config.source_language_token_id =
        int_option(command, "--source-language-token-id", config.source_language_token_id, 0);
    config.forced_bos_token_id =
        int_option(command, "--forced-bos-token-id", config.forced_bos_token_id, 0);
    config.temperature = float_option(command, "--temperature", 1.0F);
    config.top_k = int_option(command, "--top-k", 1, 0);
    config.top_p = float_option(command, "--top-p", 1.0F);
    config.min_p = float_option(command, "--min-p", 0.0F);
    config.seed = int_option(command, "--seed", -1);
    config.repetition_penalty = float_option(command, "--repetition-penalty", 1.0F);
    if (has_option(command, "--generation-mode"))
        config.text_generation_mode = command.options.at("--generation-mode");
    config.block_length = int_option(command, "--block-length", 0);
    config.confidence_threshold = float_option(command, "--threshold", -1.0F);
    config.num_steps = int_option(command, "--num-steps", -1, 1);
    config.guidance_scale = float_option(command, "--guidance-scale", -1.0F);
    config.cfg_scale = float_option(command, "--cfg-scale", -1.0F);
    config.sde_gamma = float_option(command, "--sde-gamma", -1.0F);
    if (config.temperature < 0.0F)
        throw std::invalid_argument("--temperature must be non-negative");
    if (config.top_p < 0.0F || config.top_p > 1.0F)
        throw std::invalid_argument("--top-p must be in [0, 1]");
    if (config.min_p < 0.0F || config.min_p > 1.0F)
        throw std::invalid_argument("--min-p must be in [0, 1]");
    if (config.repetition_penalty <= 0.0F)
        throw std::invalid_argument("--repetition-penalty must be positive");
    if (has_option(command, "--guidance-scale") && config.guidance_scale < 0.0F)
        throw std::invalid_argument("--guidance-scale must be non-negative");
    if (has_option(command, "--cfg-scale") && config.cfg_scale < 0.0F)
        throw std::invalid_argument("--cfg-scale must be non-negative");
    if (has_option(command, "--sde-gamma") && config.sde_gamma < 0.0F)
        throw std::invalid_argument("--sde-gamma must be non-negative");
    if (has_option(command, "--initial-latents-raw"))
        config.initial_latents = read_float32_file(command.options.at("--initial-latents-raw"));
    if (has_option(command, "--condition-latents-raw")) {
        config.condition_latents = read_float32_file(command.options.at("--condition-latents-raw"));
    }
    if (has_option(command, "--condition-mask-raw"))
        config.condition_mask = read_float32_file(command.options.at("--condition-mask-raw"));
    if (has_option(command, "--sampling-steps-raw"))
        config.sampling_steps = read_float32_file(command.options.at("--sampling-steps-raw"));
    if (has_option(command, "--sde-noise-raw"))
        config.sde_noises = read_float32_file(command.options.at("--sde-noise-raw"));
    if (has_option(command, "--use-chat-template"))
        config.use_chat_template =
            parse_bool(command.options.at("--use-chat-template"), "--use-chat-template");
    if (has_option(command, "--enable-thinking"))
        config.enable_thinking =
            parse_bool(command.options.at("--enable-thinking"), "--enable-thinking");
    if (has_option(command, "--system-prompt"))
        config.system_prompt = command.options.at("--system-prompt");
    const bool has_lora_path = has_option(command, "--lora-adapter");
    const bool has_lora_id = has_option(command, "--lora-adapter-id");
    if (has_lora_path != has_lora_id)
        throw std::invalid_argument("--lora-adapter and --lora-adapter-id must be used together");
    if (has_lora_path) {
        config.lora_adapter_id = command.options.at("--lora-adapter-id");
        require_interface<ILoraAdapterManager>(task).load_lora_adapter(
            config.lora_adapter_id, command.options.at("--lora-adapter"));
    }
    if (!has_option(command, "--image")) {
        auto& interface = require_interface<ITextGeneration>(task);
        if (has_option(command, "--max-new-tokens")) {
            config.max_new_tokens = int_option(command, "--max-new-tokens", 1, 1);
            write_json(output, text_json(interface.generate(prompt, config)));
        } else {
            config.max_new_tokens = interface.default_max_new_tokens();
            write_json(output, text_json(interface.generate_with_default_limit(prompt, config)));
        }
        return EXIT_SUCCESS;
    }
    const io::LoadedImage image = read_image(require_option(command, "--image"));
    auto& interface = require_interface<IVisionLanguageGeneration>(task);
    config.max_new_tokens =
        int_option(command, "--max-new-tokens", interface.default_vision_max_new_tokens(), 1);
    write_json(output, text_json(interface.generate(prompt, image.pixels.data(), image.height,
                                                    image.width, config)));
    return EXIT_SUCCESS;
}

} // namespace detail

using namespace detail;

Command parse_args(int argc, char** argv) {
    if (argc < 2)
        throw std::invalid_argument("a command is required");
    const std::string name = argv[1];
    if (name == "help") {
        if (argc != 2)
            throw std::invalid_argument("help does not accept arguments");
        return {CommandKind::kHelp, name, {}, {}, {}, {}, {}, 0, {}, false};
    }
    if (name == "version") {
        if (argc != 2)
            throw std::invalid_argument("version does not accept arguments");
        return {CommandKind::kVersion, name, {}, {}, {}, {}, {}, 0, {}, false};
    }
    if (name == "inspect") {
        if (argc != 3 || std::string(argv[2]).empty())
            throw std::invalid_argument("inspect requires exactly one BUNDLE path");
        return {CommandKind::kInspect, name, argv[2], {}, {}, {}, {}, 0, {}, false};
    }

    const auto spec = command_specs().find(name);
    if (spec == command_specs().end())
        throw std::invalid_argument("unknown command: " + name);
    if (argc < 3 || std::string(argv[2]).empty())
        throw std::invalid_argument(name + " requires a BUNDLE path");

    Command command{spec->second.kind, name, argv[2], {}, {}, {}, {}, 0, {}, false};
    for (int index = 3; index < argc; ++index) {
        const std::string option = argv[index];
        if (option == "--task") {
            if (!command.selected_task.empty())
                throw std::invalid_argument("--task may be specified only once");
            command.selected_task = take_value(argc, argv, index, option);
            continue;
        }
        if (option == "--set") {
            const auto entry = take_value(argc, argv, index, option);
            const auto separator = entry.find('=');
            if (separator == std::string::npos || separator == 0)
                throw std::invalid_argument("--set requires NAME=VALUE");
            command.config_entries.emplace_back(entry.substr(0, separator),
                                                entry.substr(separator + 1));
            continue;
        }
        if (option == "--runtime-root") {
            if (!command.runtime_root.empty())
                throw std::invalid_argument("--runtime-root may be specified only once");
            command.runtime_root = take_value(argc, argv, index, option);
            continue;
        }
        if (option == "--kv-cache-size") {
            if (command.kv_cache_size_bytes != 0)
                throw std::invalid_argument("--kv-cache-size may be specified only once");
            command.kv_cache_size_bytes = parse_byte_size(take_value(argc, argv, index, option));
            continue;
        }
        if (option == "--runtime-cache") {
            if (!command.runtime_cache_path.empty())
                throw std::invalid_argument("--runtime-cache may be specified only once");
            command.runtime_cache_path = take_value(argc, argv, index, option);
            continue;
        }
        if (option == "--cuda-graphs") {
            if (command.cuda_graphs)
                throw std::invalid_argument("--cuda-graphs may be specified only once");
            command.cuda_graphs = true;
            continue;
        }
        if (!is_byok_option(option) && spec->second.options.count(option) == 0)
            throw std::invalid_argument("unknown argument for " + name + ": " + option);
        if (option == "--frame") {
            command.frames.push_back(take_value(argc, argv, index, option));
            continue;
        }
        if (option == "--input" && command.kind == CommandKind::kTranscribeBatch) {
            command.inputs.push_back(take_value(argc, argv, index, option));
            continue;
        }
        if (command.options.count(option) != 0)
            throw std::invalid_argument(option + " may be specified only once");
        const bool optional_negative_prompt =
            command.kind == CommandKind::kGenerateAudioDiffusion && option == "--negative-prompt";
        command.options.emplace(option,
                                take_value(argc, argv, index, option, optional_negative_prompt));
    }
    const int byok_option_count = static_cast<int>(command.options.count("--byok-library") +
                                                   command.options.count("--byok-function") +
                                                   command.options.count("--byok-name"));
    if (byok_option_count != 0 && byok_option_count != 3) {
        throw std::invalid_argument(
            "--byok-library, --byok-function, and --byok-name must be used together");
    }
    return command;
}

int dispatch(const Command& command, ITask& task, std::ostream& output) {
    if (!command.selected_task.empty() || !command.config_entries.empty())
        throw std::invalid_argument("--task and --set require a family migrated to the Task SDK");
    auto reject_sdk_inputs = [&](std::initializer_list<const char*> inputs) {
        for (const auto* option : inputs) {
            if (has_option(command, option))
                throw std::invalid_argument(
                    std::string(option) +
                    " requires an explicit Task SDK contract, not the existing interface");
        }
    };
    if (command.kind == CommandKind::kRun)
        reject_sdk_inputs({"--prompts", "--token-ids", "--images", "--prefix", "--suffix",
                           "--context", "--source-language", "--target-language"});
    if (command.kind == CommandKind::kEncode)
        reject_sdk_inputs({"--text-pair", "--token-ids", "--segment-ids", "--attention-mask",
                           "--blocked-attention", "--prediction-positions"});
    if (command.kind == CommandKind::kEmbed)
        reject_sdk_inputs({"--token-ids", "--image", "--title", "--body", "--role"});
    if (command.kind == CommandKind::kRerank)
        reject_sdk_inputs({"--image", "--documents"});
    if (command.kind == CommandKind::kPredictStructure)
        reject_sdk_inputs({"--input-encoding"});
    if (command.kind == CommandKind::kGenerateAudio)
        reject_sdk_inputs({"--language"});
    if (command.kind == CommandKind::kGenerateImage)
        reject_sdk_inputs({"--images", "--mask"});
    if (command.kind == CommandKind::kGenerateWorld)
        reject_sdk_inputs({"--camera-trajectory"});
    if (command.kind == CommandKind::kDetect)
        reject_sdk_inputs({"--prompt"});
    switch (command.kind) {
    case CommandKind::kRun:
        return dispatch_run(command, task, output);
    case CommandKind::kEncode: {
        const auto result =
            require_interface<IEncoding>(task).encode(require_option(command, "--text"));
        write_json(output, embedding_json(result));
        return EXIT_SUCCESS;
    }
    case CommandKind::kEmbed: {
        const auto result =
            require_interface<IEmbedding>(task).embed(require_option(command, "--text"));
        write_json(output, embedding_json(result));
        return EXIT_SUCCESS;
    }
    case CommandKind::kRetrieveEmbeddings: {
        if (has_option(command, "--query") == has_option(command, "--image"))
            throw std::invalid_argument(
                "retrieve-embeddings requires exactly one of --query or --image");
        auto& retrieval = require_interface<IMultiVectorRetrieval>(task);
        MultiVectorEmbeddingResult result;
        if (has_option(command, "--query")) {
            result = retrieval.embed_query(require_option(command, "--query"));
        } else {
            const auto [height, width] = retrieval.document_image_shape();
            const auto image = read_image(require_option(command, "--image"), height, width);
            result = retrieval.embed_document({image.pixels.data(), image.pixels.size()},
                                              image.height, image.width);
        }
        require_finite(result.data, "retrieval embeddings");
        if (result.num_vectors <= 0 || result.dim <= 0 ||
            static_cast<std::uint64_t>(result.num_vectors) * result.dim != result.data.size())
            throw std::runtime_error("retrieval returned invalid embedding geometry");
        write_json(
            output,
            {{"data", result.data}, {"num_vectors", result.num_vectors}, {"dim", result.dim}});
        return EXIT_SUCCESS;
    }
    case CommandKind::kEmbedAudioVideo: {
        auto& embedding = require_interface<IAudioVideoTextEmbedding>(task);
        const bool text_mode = has_option(command, "--text");
        const bool media_mode = has_option(command, "--audio") || !command.frames.empty();
        if (text_mode == media_mode)
            throw std::invalid_argument(
                "embed-av requires --text or paired --audio and --frame inputs");
        if (text_mode) {
            write_json(output,
                       embedding_json(embedding.embed_text(require_option(command, "--text"))));
            return EXIT_SUCCESS;
        }
        if (!has_option(command, "--audio") || command.frames.empty())
            throw std::invalid_argument("embed-av requires --audio and at least one --frame");
        constexpr std::uint64_t kMaxMediaWavBytes = 16 * 1024 * 1024;
        const auto profile = embedding.audio_profile();
        const auto audio = io::read_wav_interleaved(require_option(command, "--audio"),
                                                    kMaxMediaWavBytes, profile.sample_count);
        if (audio.channels != 1)
            throw std::invalid_argument("embed-av requires mono audio");
        if (profile.sample_count && audio.samples.size() != profile.sample_count)
            throw std::invalid_argument("embed-av requires " +
                                        std::to_string(profile.sample_count) + " audio samples");
        if (profile.sample_rate && audio.sample_rate != profile.sample_rate)
            throw std::invalid_argument("embed-av requires audio at " +
                                        std::to_string(profile.sample_rate) + " Hz");
        std::vector<io::LoadedImage> images;
        images.reserve(command.frames.size());
        for (const auto& path : command.frames)
            images.push_back(read_image(path));
        std::vector<VideoFrameView> frames;
        frames.reserve(images.size());
        for (const auto& image : images)
            frames.push_back({image.pixels.data(), image.pixels.size(), image.height, image.width,
                              VideoFrameFormat::kRgbFloat32});
        write_json(output, embedding_json(embedding.embed_audio_video(
                               {audio.samples.data(), audio.samples.size()}, audio.sample_rate,
                               {frames.data(), frames.size()})));
        return EXIT_SUCCESS;
    }
    case CommandKind::kRerank: {
        const float score = require_interface<IReranking>(task).rerank(
            require_option(command, "--query"), require_option(command, "--document"));
        if (!std::isfinite(score))
            throw std::runtime_error("reranking returned a non-finite score");
        write_json(output, {{"score", score}});
        return EXIT_SUCCESS;
    }
    case CommandKind::kEncodeDocument: {
        auto& encoder = require_interface<IDocumentEncoding>(task);
        constexpr std::streamoff kMaxDocumentBytes = 1024 * 1024;
        std::ifstream file(require_option(command, "--input"), std::ios::binary | std::ios::ate);
        const auto size = file.tellg();
        if (size <= 0 || size > kMaxDocumentBytes)
            throw std::invalid_argument("document JSON must be nonempty and at most 1 MiB");
        std::string bytes(static_cast<std::size_t>(size), '\0');
        if (!file.seekg(0) || !file.read(bytes.data(), size))
            throw std::invalid_argument("cannot read document JSON");
        const auto input = nlohmann::json::parse(bytes);
        auto integers = [&](const char* name, bool required) {
            std::vector<std::int32_t> values;
            if (!input.contains(name) && !required)
                return values;
            const auto& array = input.at(name);
            if (!array.is_array())
                throw std::invalid_argument(std::string(name) + " must be an integer array");
            for (const auto& value : array) {
                if (!value.is_number_integer() ||
                    (value.is_number_unsigned() && value.get<std::uint64_t>() > 2147483647ULL) ||
                    (!value.is_number_unsigned() && (value.get<std::int64_t>() < -2147483648LL ||
                                                     value.get<std::int64_t>() > 2147483647LL)))
                    throw std::invalid_argument(std::string(name) +
                                                " requires signed 32-bit integers");
                values.push_back(value.get<std::int32_t>());
            }
            return values;
        };
        DocumentEncodingRequest request;
        request.token_ids = integers("token_ids", true);
        request.attention_mask = integers("attention_mask", false);
        request.token_type_ids = integers("token_type_ids", false);
        const auto& boxes = input.at("boxes");
        if (!boxes.is_array())
            throw std::invalid_argument("boxes must be an array of rectangles");
        for (const auto& box : boxes) {
            if (!box.is_array() || box.size() != 4)
                throw std::invalid_argument(
                    "boxes must contain exactly four coordinates per rectangle");
            if (!std::all_of(box.begin(), box.end(),
                             [](const auto& value) { return value.is_number(); }))
                throw std::invalid_argument("box coordinates must be numbers");
            request.boxes.push_back(box.get<std::array<float, 4>>());
        }
        const auto result = encoder.encode(request);
        require_finite(result.token_features, "document token features");
        require_finite(result.pooled_features, "document pooled features");
        write_json(output, {{"token_features", result.token_features},
                            {"pooled_features", result.pooled_features},
                            {"tokens", result.tokens},
                            {"dim", result.dim}});
        return EXIT_SUCCESS;
    }
    case CommandKind::kClassify: {
        const io::LoadedImage image = read_image(require_option(command, "--image"));
        const auto result = require_interface<IImageClassification>(task).classify(
            image.pixels.data(), image.height, image.width);
        require_finite(result.logits, "classification logits");
        if (!std::isfinite(result.top_score))
            throw std::runtime_error("classification returned a non-finite top score");
        write_json(output, {{"logits", result.logits},
                            {"top_class", result.top_class},
                            {"top_score", result.top_score}});
        return EXIT_SUCCESS;
    }
    case CommandKind::kClassifyVideo: {
        auto& classifier = require_interface<IVideoClassification>(task);
        if (command.frames.empty())
            throw std::invalid_argument("classify-video requires at least one --frame");
        std::vector<io::LoadedImage> images;
        images.reserve(command.frames.size());
        for (const auto& path : command.frames)
            images.push_back(read_image(path));
        VideoClassificationRequest request;
        for (const auto& image : images)
            request.frames.push_back({image.pixels.data(), image.pixels.size(), image.height,
                                      image.width, VideoFrameFormat::kRgbFloat32});
        const auto result = classifier.classify(request);
        require_finite(result.logits, "video classification logits");
        if (!std::isfinite(result.top_score))
            throw std::runtime_error("video classification returned a non-finite top score");
        write_json(output, {{"logits", result.logits},
                            {"top_class", result.top_class},
                            {"top_score", result.top_score}});
        return EXIT_SUCCESS;
    }
    case CommandKind::kExtractAudioFeatures: {
        auto& extractor = require_interface<IAudioFeatureExtractor>(task);
        const auto audio = io::read_wav_interleaved(require_option(command, "--input"),
                                                    std::numeric_limits<std::uint64_t>::max(),
                                                    extractor.max_input_samples());
        const auto result = extractor.extract(
            {{audio.samples.data(), audio.samples.size()}, audio.sample_rate, audio.channels});
        require_finite(result.features, "audio features");
        write_json(output, {{"features", result.features},
                            {"frames", result.frames},
                            {"dim", result.dim},
                            {"sample_rate", result.sample_rate},
                            {"hop_length", result.hop_length}});
        return EXIT_SUCCESS;
    }
    case CommandKind::kDetectKeypoints: {
        const auto image = read_image(require_option(command, "--image"));
        KeypointDetectionRequest request;
        request.pixels = {image.pixels.data(), image.pixels.size()};
        request.height = image.height;
        request.width = image.width;
        if (has_option(command, "--regions")) {
            std::ifstream file(command.options.at("--regions"), std::ios::binary | std::ios::ate);
            const auto size = file.tellg();
            if (!file || size < 0 || size > 16 * 1024)
                throw std::invalid_argument(
                    "keypoint regions JSON must be readable and at most 16 KiB");
            std::string contents(static_cast<std::size_t>(size), '\0');
            file.seekg(0);
            if (!file.read(contents.data(), size))
                throw std::invalid_argument("cannot read keypoint regions JSON");
            const auto regions = nlohmann::json::parse(contents);
            if (!regions.is_array())
                throw std::invalid_argument("keypoint regions must be an array");
            for (const auto& region : regions) {
                if (!region.is_array() || region.size() != 4 ||
                    !std::all_of(region.begin(), region.end(),
                                 [](const auto& value) { return value.is_number(); }))
                    throw std::invalid_argument(
                        "each keypoint region requires four numeric coordinates");
            }
            request.regions = regions.get<std::vector<std::array<float, 4>>>();
        }
        const auto result = require_interface<IKeypointDetection>(task).detect_keypoints(request);
        auto instances = nlohmann::json::array();
        for (const auto& instance : result.instances) {
            auto points = nlohmann::json::array();
            for (const auto& point : instance.keypoints) {
                if (!std::isfinite(point.x) || !std::isfinite(point.y) ||
                    !std::isfinite(point.score))
                    throw std::runtime_error(
                        "keypoint detection returned nonfinite coordinates or scores");
                points.push_back({{"x", point.x},
                                  {"y", point.y},
                                  {"score", point.score},
                                  {"label", point.label}});
            }
            for (float coordinate : instance.box)
                if (!std::isfinite(coordinate))
                    throw std::runtime_error("keypoint detection returned a nonfinite region");
            instances.push_back({{"keypoints", std::move(points)}, {"box", instance.box}});
        }
        write_json(output, {{"instances", std::move(instances)},
                            {"height", result.height},
                            {"width", result.width}});
        return EXIT_SUCCESS;
    }
    case CommandKind::kDetect: {
        const io::LoadedImage image = read_image(require_option(command, "--image"));
        const auto result = require_interface<IObjectDetection>(task).detect(
            image.pixels.data(), image.height, image.width);
        std::vector<float> boxes;
        std::vector<float> scores;
        std::vector<std::int32_t> classes;
        boxes.reserve(result.boxes.size() * 4);
        scores.reserve(result.boxes.size());
        classes.reserve(result.boxes.size());
        for (const auto& box : result.boxes) {
            boxes.insert(boxes.end(), {box.x_min, box.y_min, box.x_max, box.y_max});
            scores.push_back(box.score);
            classes.push_back(box.class_id);
        }
        require_finite(boxes, "detection boxes");
        require_finite(scores, "detection scores");
        write_json(output, {{"boxes", boxes},
                            {"scores", scores},
                            {"classes", classes},
                            {"image_height", result.image_height},
                            {"image_width", result.image_width}});
        return EXIT_SUCCESS;
    }
    case CommandKind::kLayout: {
        const io::LoadedImage image = read_image(require_option(command, "--image"));
        const auto result = require_interface<IDocumentLayout>(task).analyze_layout(
            image.pixels.data(), image.height, image.width);
        nlohmann::json regions = nlohmann::json::array();
        for (const auto& region : result.regions) {
            const auto& box = region.box;
            require_finite({box.x_min, box.y_min, box.x_max, box.y_max, box.score},
                           "layout region");
            for (const auto& vertex : region.polygon)
                require_finite({vertex[0], vertex[1]}, "layout polygon");
            regions.push_back({{"box", {box.x_min, box.y_min, box.x_max, box.y_max}},
                               {"score", box.score},
                               {"class_id", box.class_id},
                               {"polygon", region.polygon}});
        }
        write_json(output, {{"regions", regions},
                            {"image_height", result.image_height},
                            {"image_width", result.image_width}});
        return EXIT_SUCCESS;
    }
    case CommandKind::kExtractFeatures: {
        const io::LoadedImage image = read_image(require_option(command, "--image"));
        const auto result = require_interface<IImageFeatureExtractor>(task).extract_image_features(
            image.pixels.data(), image.height, image.width);
        require_finite(result.last_hidden_state, "last_hidden_state");
        require_finite(result.pooler_output, "pooler_output");
        write_json(output, {{"last_hidden_state", result.last_hidden_state},
                            {"last_hidden_state_shape", result.last_hidden_state_shape},
                            {"pooler_output", result.pooler_output},
                            {"pooler_output_shape", result.pooler_output_shape}});
        return EXIT_SUCCESS;
    }
    case CommandKind::kPredictStructure: {
        const std::string input_path = require_option(command, "--input");
        StructurePredictionRequest request;
        request.document = read_structure_document(input_path);
        request.source_path = input_path;
        request.config.sampling_steps =
            int_option(command, "--num-steps", request.config.sampling_steps, 1);
        request.config.seed = int_option(command, "--seed", request.config.seed);
        auto& predictor = require_interface<IStructurePrediction>(task);
        const auto result = predictor.predict_structure(request);

        const fs::path structure_path = require_option(command, "--output");
        const fs::path metadata_path = has_option(command, "--output-json")
                                           ? command.options.at("--output-json")
                                           : structure_path.string() + ".metadata.json";
        if (fs::absolute(structure_path).lexically_normal() ==
            fs::absolute(metadata_path).lexically_normal())
            throw std::invalid_argument("--output and --output-json must use different paths");
        auto indexed_path = [](const fs::path& path, std::size_t index) {
            if (index == 0)
                return path;
            return path.parent_path() / (path.stem().string() + "_sample_" + std::to_string(index) +
                                         path.extension().string());
        };
        const auto sample_count = result.samples.empty() ? 1U : result.samples.size();
        std::vector<std::pair<fs::path, fs::path>> output_paths;
        output_paths.reserve(sample_count);
        std::unordered_set<std::string> normalized_paths;
        for (std::size_t index = 0; index < sample_count; ++index) {
            auto current_structure = indexed_path(structure_path, index);
            auto current_metadata = has_option(command, "--output-json")
                                        ? indexed_path(metadata_path, index)
                                        : fs::path(current_structure.string() + ".metadata.json");
            for (const auto& path : {current_structure, current_metadata}) {
                const auto normalized = fs::absolute(path).lexically_normal().string();
                if (!normalized_paths.insert(normalized).second)
                    throw std::invalid_argument(
                        "--output and --output-json must use different paths");
            }
            output_paths.emplace_back(std::move(current_structure), std::move(current_metadata));
        }
        auto write_output = [](const fs::path& path, const std::string& payload,
                               const char* label) {
            if (!path.parent_path().empty())
                fs::create_directories(path.parent_path());
            std::ofstream stream(path, std::ios::binary);
            stream.write(payload.data(), static_cast<std::streamsize>(payload.size()));
            if (!stream)
                throw std::runtime_error(std::string("failed to write ") + label + ": " +
                                         path.string());
        };
        nlohmann::json sample_outputs = nlohmann::json::array();
        auto append_sample = [&](std::size_t index, const std::string& structure,
                                 const std::string& metadata,
                                 const StructureConfidence& confidence) {
            const auto& [current_structure, current_metadata] = output_paths.at(index);
            write_output(current_structure, structure, "structure output");
            write_output(current_metadata, metadata, "structure metadata");
            sample_outputs.push_back({{"structure_path", current_structure.string()},
                                      {"metadata_path", current_metadata.string()},
                                      {"confidence_score", confidence.confidence_score},
                                      {"complex_plddt", confidence.complex_plddt},
                                      {"ptm", confidence.ptm}});
        };
        if (result.samples.empty())
            append_sample(0, result.structure, result.metadata_json, result.confidence);
        for (std::size_t index = 0; index < result.samples.size(); ++index) {
            const auto& sample = result.samples[index];
            append_sample(index, sample.structure, sample.metadata_json, sample.confidence);
        }
        if (sample_outputs.size() == 1)
            write_json(output, sample_outputs.front());
        else
            write_json(output, {{"samples", std::move(sample_outputs)}});
        return EXIT_SUCCESS;
    }
    case CommandKind::kDisparity: {
        const io::LoadedImage left = read_image(require_option(command, "--left"));
        const io::LoadedImage right = read_image(require_option(command, "--right"));
        if (left.height != right.height || left.width != right.width)
            throw std::invalid_argument("--left and --right images must have the same dimensions");
        const auto result = require_interface<IStereoDisparity>(task).estimate_disparity(
            left.pixels.data(), right.pixels.data(), left.height, left.width);
        require_finite(result.disparity, "disparity");
        write_json(
            output,
            {{"disparity", result.disparity}, {"height", result.height}, {"width", result.width}});
        return EXIT_SUCCESS;
    }
    case CommandKind::kDepth: {
        const io::LoadedImage image = read_image(require_option(command, "--image"));
        const auto result = require_interface<IMonocularDepth>(task).estimate_depth(
            image.pixels.data(), image.height, image.width);
        require_finite(result.depth, "depth");
        write_json(output,
                   {{"depth", result.depth}, {"height", result.height}, {"width", result.width}});
        return EXIT_SUCCESS;
    }
    case CommandKind::kGeometry: {
        const io::LoadedImage image = read_image(require_option(command, "--image"));
        const auto result = require_interface<IMonocularGeometry>(task).estimate_geometry(
            image.pixels.data(), image.height, image.width);
        const auto area = static_cast<std::size_t>(result.height) * result.width;
        if (result.height <= 0 || result.width <= 0 || result.points.size() != area * 3U ||
            result.depth.size() != area || result.mask.size() != area) {
            throw std::runtime_error("monocular geometry returned incomplete maps");
        }
        const fs::path directory = require_option(command, "--output");
        fs::create_directories(directory);
        write_binary(directory / "points.f32", result.points);
        write_binary(directory / "depth.f32", result.depth);
        write_binary(directory / "mask.u8", result.mask);
        const nlohmann::json intrinsics = {
            {result.intrinsics[0], result.intrinsics[1], result.intrinsics[2]},
            {result.intrinsics[3], result.intrinsics[4], result.intrinsics[5]},
            {result.intrinsics[6], result.intrinsics[7], result.intrinsics[8]},
        };
        std::ofstream matrix_output(directory / "intrinsics.json");
        if (!matrix_output)
            throw std::runtime_error("failed to create intrinsics.json");
        matrix_output << nlohmann::json{{"height", result.height},
                                        {"width", result.width},
                                        {"intrinsics", intrinsics},
                                        {"normalized", true}}
                             .dump(2)
                      << '\n';
        write_json(
            output,
            {{"output", directory.string()}, {"height", result.height}, {"width", result.width}});
        return EXIT_SUCCESS;
    }
    case CommandKind::kSegment: {
        const io::LoadedImage image = read_image(require_option(command, "--image"));
        const auto result = require_interface<ISegmentation>(task).segment(
            image.pixels.data(), image.height, image.width);
        write_json(output,
                   {{"mask", result.mask}, {"height", result.height}, {"width", result.width}});
        return EXIT_SUCCESS;
    }
    case CommandKind::kSegmentPrompted: {
        const io::LoadedImage image = read_image(require_option(command, "--image"));
        PromptedSegmentationResult result;
        if (!has_option(command, "--prompt")) {
            const float point_x = float_option(command, "--point-x", 0.5F);
            const float point_y = float_option(command, "--point-y", 0.5F);
            const bool foreground =
                has_option(command, "--foreground")
                    ? parse_bool(command.options.at("--foreground"), "--foreground")
                    : true;
            result = require_interface<IPointPromptedSegmentation>(task).segment_prompted(
                image.pixels.data(), image.height, image.width, point_x, point_y, foreground);
        } else {
            if (has_option(command, "--point-x") || has_option(command, "--point-y") ||
                has_option(command, "--foreground")) {
                throw std::invalid_argument(
                    "text_prompted_segmentation accepts --prompt, not point options");
            }
            result = require_interface<ITextPromptedSegmentation>(task).segment_prompted_text(
                image.pixels.data(), image.height, image.width,
                require_option(command, "--prompt"));
        }
        require_finite(result.masks, "segmentation masks");
        require_finite(result.iou_scores, "segmentation IoU scores");
        require_finite(result.boxes, "segmentation boxes");
        write_json(output, {{"masks", result.masks},
                            {"iou_scores", result.iou_scores},
                            {"boxes", result.boxes},
                            {"num_masks", result.num_masks},
                            {"height", result.height},
                            {"width", result.width}});
        return EXIT_SUCCESS;
    }
    case CommandKind::kDescribeVideo: {
        if (command.frames.empty())
            throw std::invalid_argument("describe-video requires at least one --frame");
        const auto prompt = require_option(command, "--prompt");
        std::vector<io::LoadedImage> images;
        images.reserve(command.frames.size());
        for (const auto& path : command.frames)
            images.push_back(read_image(path));
        std::vector<VideoFrameView> frames;
        frames.reserve(images.size());
        for (const auto& image : images)
            frames.push_back({image.pixels.data(), image.pixels.size(), image.height, image.width,
                              VideoFrameFormat::kRgbFloat32});
        TextGenerationConfig config;
        config.max_new_tokens = int_option(command, "--max-new-tokens", 128, 1);
        config.temperature = float_option(command, "--temperature", 1);
        config.top_k = int_option(command, "--top-k", 1, 0);
        config.top_p = float_option(command, "--top-p", 1);
        config.min_p = float_option(command, "--min-p", 0);
        config.seed = int_option(command, "--seed", -1);
        config.repetition_penalty = float_option(command, "--repetition-penalty", 1);
        if (config.temperature < 0 || config.top_p < 0 || config.top_p > 1 || config.min_p < 0 ||
            config.min_p > 1 || config.repetition_penalty <= 0)
            throw std::invalid_argument("describe-video invalid sampling configuration");
        if (has_option(command, "--use-chat-template"))
            config.use_chat_template =
                parse_bool(command.options.at("--use-chat-template"), "--use-chat-template");
        if (has_option(command, "--generation-mode"))
            config.text_generation_mode = command.options.at("--generation-mode");
        if (has_option(command, "--system-prompt"))
            config.system_prompt = command.options.at("--system-prompt");
        write_json(output,
                   text_json(require_interface<IVideoLanguageGeneration>(task).generate_video(
                       prompt, {frames.data(), frames.size()}, config)));
        return EXIT_SUCCESS;
    }
    case CommandKind::kVideoSegment: {
        if (command.frames.empty())
            throw std::invalid_argument("video-segment requires at least one --frame");
        std::vector<io::LoadedImage> images;
        images.reserve(command.frames.size());
        for (const auto& path : command.frames)
            images.push_back(read_image(path));
        std::vector<VideoFrameView> frames;
        frames.reserve(images.size());
        for (const auto& image : images) {
            frames.push_back({image.pixels.data(), image.pixels.size(), image.height, image.width,
                              VideoFrameFormat::kRgbFloat32});
        }
        auto session =
            require_interface<IVideoSegmentation>(task).create_video_segmentation_session();
        if (session == nullptr)
            throw std::runtime_error("video segmentation family returned a null session");
        const std::string prompt =
            has_option(command, "--prompt") ? command.options.at("--prompt") : std::string{};
        const auto result = session->segment({std::move(frames), prompt});
        nlohmann::json output_frames = nlohmann::json::array();
        for (const auto& frame : result.frames) {
            require_finite(frame.detection_scores, "video detection scores");
            require_finite(frame.tracking_scores, "video tracking scores");
            require_finite(frame.boxes, "video boxes");
            output_frames.push_back({{"masks", frame.masks},
                                     {"object_ids", frame.object_ids},
                                     {"detection_scores", frame.detection_scores},
                                     {"tracking_scores", frame.tracking_scores},
                                     {"boxes", frame.boxes},
                                     {"num_objects", frame.num_objects},
                                     {"height", frame.height},
                                     {"width", frame.width}});
        }
        write_json(output, {{"frames", std::move(output_frames)}});
        return EXIT_SUCCESS;
    }
    case CommandKind::kEncodeAudio: {
        auto& codec = require_interface<IAudioCodec>(task);
        const auto audio =
            io::read_wav_interleaved(require_option(command, "--input"), kMaxCodecInputBytes);
        const auto tokens = codec.encode({{audio.samples.data(), audio.samples.size()},
                                          audio.sample_rate,
                                          audio.channels,
                                          int_option(command, "--num-codebooks", 0, 0)});
        write_encoded_packet(require_option(command, "--output"), codec_packet_view(tokens),
                             output);
        return EXIT_SUCCESS;
    }
    case CommandKind::kDecodeAudio: {
        auto& codec = require_interface<IAudioCodec>(task);
        const auto tokens = read_codec_packet(require_option(command, "--input"));
        const auto audio = codec.decode(tokens);
        const auto path = require_option(command, "--output");
        write_codec_output(path, [&](std::ostream& file) { io::write_wav(audio, file); });
        write_json(output, {{"output", path},
                            {"sample_rate", audio.sample_rate},
                            {"channels", audio.num_channels},
                            {"num_samples", audio.num_samples}});
        return EXIT_SUCCESS;
    }
    case CommandKind::kGenerateAudio: {
        AudioGenerationConfig config;
        config.max_new_tokens = int_option(command, "--max-new-tokens", 128, 1);
        config.talker_max_new_tokens = int_option(command, "--talker-max-new-tokens", 0, 0);
        config.seed = int_option(command, "--seed", -1);
        if (has_option(command, "--description"))
            config.description = command.options.at("--description");
        const bool streaming = has_option(command, "--stream") &&
                               parse_bool(command.options.at("--stream"), "--stream");
        if (!streaming && has_option(command, "--chunk-frames"))
            throw std::invalid_argument("--chunk-frames requires --stream true");
        const std::string path = require_option(command, "--output");
        if (streaming) {
            const int32_t chunk_frames = int_option(command, "--chunk-frames", 32, 1);
            auto* multichannel = dynamic_cast<IMultichannelStreamingAudioGeneration*>(&task);
            auto* mono = dynamic_cast<IStreamingAudioGeneration*>(&task);
            if (multichannel == nullptr && mono == nullptr)
                throw std::invalid_argument("task does not support streaming audio generation");
            std::ofstream stream(path, std::ios::binary | std::ios::trunc);
            if (!stream)
                throw std::runtime_error("unable to open streaming audio output: " + path);
            int32_t sample_rate = 0;
            int32_t num_channels = 0;
            std::int64_t observed_samples = 0;
            const auto write_chunk = [&](const AudioChunkView& chunk) {
                if (chunk.samples == nullptr || chunk.num_samples <= 0 || chunk.sample_rate <= 0 ||
                    chunk.num_channels <= 0 || chunk.num_samples % chunk.num_channels != 0)
                    throw std::runtime_error("streaming audio family returned an invalid chunk");
                if ((sample_rate != 0 && sample_rate != chunk.sample_rate) ||
                    (num_channels != 0 && num_channels != chunk.num_channels))
                    throw std::runtime_error("streaming audio format changed mid-stream");
                for (int32_t index = 0; index < chunk.num_samples; ++index)
                    if (!std::isfinite(chunk.samples[index]))
                        throw std::runtime_error("streaming audio contains non-finite samples");
                if (observed_samples > std::numeric_limits<std::int64_t>::max() - chunk.num_samples)
                    throw std::runtime_error("streaming audio sample count overflow");
                sample_rate = chunk.sample_rate;
                num_channels = chunk.num_channels;
                stream.write(reinterpret_cast<const char*>(chunk.samples),
                             static_cast<std::streamsize>(chunk.num_samples) * sizeof(float));
                if (!stream)
                    throw std::runtime_error("failed to write streaming audio output: " + path);
                observed_samples += chunk.num_samples;
            };
            const auto& prompt = require_option(command, "--prompt");
            const std::int64_t total =
                multichannel != nullptr
                    ? multichannel->generate_audio_streaming(prompt, config, write_chunk,
                                                             chunk_frames)
                    : mono->generate_audio_streaming(
                          prompt, config,
                          [&](const float* samples, int32_t count, int32_t rate) {
                              write_chunk({samples, count, rate, 1});
                          },
                          chunk_frames);
            stream.close();
            if (!stream)
                throw std::runtime_error("failed to close streaming audio output: " + path);
            if (total <= 0 || observed_samples == 0)
                throw std::runtime_error("streaming audio family produced no samples");
            if (total != observed_samples)
                throw std::runtime_error("streaming audio sample count does not match chunks");
            write_json(output, {{"output", path},
                                {"format", "float32le"},
                                {"sample_rate", sample_rate},
                                {"num_channels", num_channels},
                                {"num_samples", total}});
            return EXIT_SUCCESS;
        }
        const auto result = require_interface<IAudioGeneration>(task).generate_audio(
            require_option(command, "--prompt"), config);
        require_finite(result.samples, "generated audio");
        io::write_wav(result, path);
        write_json(output, {{"output", path},
                            {"sample_rate", result.sample_rate},
                            {"num_samples", result.samples.size()}});
        return EXIT_SUCCESS;
    }
    case CommandKind::kGenerateAudioDiffusion: {
        AudioDiffusionConfig config;
        config.num_steps = int_option(command, "--num-steps", config.num_steps, 0);
        config.duration_seconds =
            float_option(command, "--duration-seconds", config.duration_seconds);
        config.guidance_scale = float_option(command, "--guidance-scale", config.guidance_scale);
        config.seed = int_option(command, "--seed", config.seed, -1);
        if (has_option(command, "--negative-prompt"))
            config.negative_prompt = command.options.at("--negative-prompt");
        if (has_option(command, "--initial-latents-raw")) {
            config.initial_latents =
                read_float32_file(command.options.at("--initial-latents-raw"), kMaxRawLatentBytes);
        }
        const auto path = require_option(command, "--output");
        const auto result = require_interface<IAudioDiffusionGeneration>(task).generate_audio(
            require_option(command, "--prompt"), config);
        require_finite(result.samples, "generated audio");
        io::write_wav(result, path);
        write_json(output, {{"output", path},
                            {"sample_rate", result.sample_rate},
                            {"num_channels", result.num_channels},
                            {"num_samples", result.samples.size()}});
        return EXIT_SUCCESS;
    }
    case CommandKind::kTranscribe: {
        const AudioResult audio = read_audio(require_option(command, "--input"));
        auto& transcription = require_interface<ITranscription>(task);
        TranscriptionConfig config = transcription_config(command, audio.sample_rate);
        if (!has_option(command, "--max-output-tokens"))
            config.max_output_tokens = transcription.default_max_output_tokens();
        const auto result = transcription.transcribe(
            audio.samples.data(), checked_count(audio.samples.size(), "audio"), config);
        write_json(output, text_json(result));
        return EXIT_SUCCESS;
    }
    case CommandKind::kTranscribeBatch: {
        if (command.inputs.empty())
            throw std::invalid_argument("transcribe-batch requires at least one --input");
        std::vector<TranscriptionRequest> requests;
        requests.reserve(command.inputs.size());
        for (const auto& path : command.inputs) {
            AudioResult audio = read_audio(path);
            TranscriptionConfig config = transcription_config(command, audio.sample_rate);
            requests.push_back({std::move(audio.samples), std::move(config)});
        }
        const auto results =
            require_interface<IBatchTranscription>(task).transcribe_batch(requests);
        if (results.size() != requests.size())
            throw std::runtime_error("batch transcription returned the wrong result count");
        nlohmann::json payload = nlohmann::json::array();
        for (const auto& result : results)
            payload.push_back(text_json(result));
        write_json(output, {{"results", std::move(payload)}});
        return EXIT_SUCCESS;
    }
    case CommandKind::kTranscribeStreaming: {
        const AudioResult audio = read_audio(require_option(command, "--input"));
        TranscriptionStreamConfig config;
        config.input_sample_rate = audio.sample_rate;
        config.max_new_tokens = int_option(command, "--max-new-tokens", config.max_new_tokens, 1);
        config.att_context_left =
            int_option(command, "--att-context-left", config.att_context_left, 1);
        config.att_context_right =
            int_option(command, "--att-context-right", config.att_context_right, 0);
        if (has_option(command, "--language"))
            config.language = command.options.at("--language");
        auto stream =
            require_interface<IStreamingTranscription>(task).create_transcription_stream(config);
        if (stream == nullptr)
            throw std::runtime_error("streaming transcription family returned a null stream");
        const auto chunk_size =
            static_cast<std::size_t>(int_option(command, "--chunk-samples", audio.sample_rate, 1));
        nlohmann::json chunks = nlohmann::json::array();
        for (std::size_t offset = 0; offset < audio.samples.size(); offset += chunk_size) {
            const auto count = std::min(chunk_size, audio.samples.size() - offset);
            chunks.push_back(stream_result_json(stream->accept_audio(
                audio.samples.data() + offset, checked_count(count, "audio chunk"), false)));
        }
        const auto final_result = stream->finish();
        write_json(output,
                   {{"chunks", std::move(chunks)}, {"final", stream_result_json(final_result)}});
        return EXIT_SUCCESS;
    }
    case CommandKind::kSpeak: {
        const AudioResult audio = read_audio(require_option(command, "--input"));
        SpeechToSpeechConfig config;
        config.max_new_tokens = int_option(command, "--max-new-tokens", 128, 1);
        config.seed = int_option(command, "--seed", -1);
        config.tail_frames = int_option(command, "--tail-frames", 0, 0);
        const auto result = require_interface<ISpeechToSpeech>(task).speak(
            audio.samples.data(), checked_count(audio.samples.size(), "audio"), config,
            audio.sample_rate);
        require_finite(result.samples, "generated speech");
        const std::string path = require_option(command, "--output");
        io::write_wav(result, path);
        write_json(output, {{"output", path},
                            {"sample_rate", result.sample_rate},
                            {"num_samples", result.samples.size()}});
        return EXIT_SUCCESS;
    }
    case CommandKind::kSpeechSession: {
        const AudioResult audio = read_audio(require_option(command, "--input"));
        SpeechSessionConfig config;
        config.input_sample_rate = audio.sample_rate;
        if (has_option(command, "--system-prompt"))
            config.system_prompt = command.options.at("--system-prompt");
        auto session =
            require_interface<ISpeechSessionProvider>(task).create_speech_session(config);
        if (session == nullptr)
            throw std::runtime_error("speech family returned a null session");
        session->append_audio(audio.samples.data(), checked_count(audio.samples.size(), "audio"));
        session->finish_input();
        const auto timeout = int_option(command, "--timeout-ms", 30000, 0);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout);
        std::vector<SpeechSessionEvent> events;
        bool input_finished = false;
        while (!input_finished) {
            const auto now = std::chrono::steady_clock::now();
            if (now >= deadline)
                throw std::runtime_error("speech session timed out before input_finished");
            const auto remaining =
                std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
            const auto wait_ms = static_cast<std::int32_t>(std::min<std::int64_t>(remaining, 500));
            auto batch = session->wait_events(wait_ms);
            for (const auto& event : batch) {
                if (event.kind == SpeechSessionEventKind::kInputFinished)
                    input_finished = true;
                if (event.kind == SpeechSessionEventKind::kError)
                    throw std::runtime_error(event.text.empty() ? "speech session failed"
                                                                : event.text);
            }
            events.insert(events.end(), std::make_move_iterator(batch.begin()),
                          std::make_move_iterator(batch.end()));
        }
        auto remaining = session->take_events();
        events.insert(events.end(), std::make_move_iterator(remaining.begin()),
                      std::make_move_iterator(remaining.end()));
        nlohmann::json event_json = nlohmann::json::array();
        std::vector<float> agent_audio;
        std::int32_t agent_sample_rate = 0;
        for (const auto& event : events) {
            event_json.push_back({{"kind", event_kind_name(event.kind)},
                                  {"epoch", event.epoch},
                                  {"sequence", event.sequence},
                                  {"text", event.text},
                                  {"is_final", event.is_final},
                                  {"audio_samples", event.audio_samples.size()}});
            if (!event.audio_samples.empty()) {
                if (agent_sample_rate != 0 && event.sample_rate != agent_sample_rate)
                    throw std::runtime_error("speech session changed output sample rate");
                agent_sample_rate = event.sample_rate;
                agent_audio.insert(agent_audio.end(), event.audio_samples.begin(),
                                   event.audio_samples.end());
            }
        }
        nlohmann::json result{{"events", std::move(event_json)}};
        if (has_option(command, "--output")) {
            if (agent_audio.empty() || agent_sample_rate <= 0)
                throw std::runtime_error("speech session produced no agent audio");
            require_finite(agent_audio, "speech session audio");
            AudioResult generated{std::move(agent_audio), 0, agent_sample_rate};
            generated.num_samples = checked_count(generated.samples.size(), "speech session audio");
            const std::string& path = command.options.at("--output");
            io::write_wav(generated, path);
            result["output"] = path;
        }
        write_json(output, result);
        return EXIT_SUCCESS;
    }
    case CommandKind::kGenerateImage: {
        const std::string path = require_option(command, "--output");
        write_json(output, write_image(generate_image(command, task), path));
        return EXIT_SUCCESS;
    }
    case CommandKind::kGenerateImageBatch: {
        const auto prompts = read_nonempty_lines(require_option(command, "--prompts"));
        const auto seeds = parse_seeds(require_option(command, "--seeds"));
        if (seeds.size() != prompts.size())
            throw std::invalid_argument("--seeds count must match --prompts line count");
        const auto results = require_interface<IImageBatchGeneration>(task).generate_image_batch(
            prompts, seeds, image_config(command));
        if (results.size() != prompts.size())
            throw std::runtime_error("batch image task returned the wrong result count");
        const fs::path directory = require_option(command, "--output");
        fs::create_directories(directory);
        nlohmann::json outputs = nlohmann::json::array();
        for (std::size_t index = 0; index < results.size(); ++index) {
            const fs::path path = directory / (std::to_string(index) + ".png");
            outputs.push_back(write_image(results[index], path.string()));
        }
        write_json(output, {{"outputs", std::move(outputs)}});
        return EXIT_SUCCESS;
    }
    case CommandKind::kGenerateVideo: {
        if (has_option(command, "--audio")) {
            throw std::invalid_argument(
                "--audio requires an audio_image_text_to_video Task bundle");
        }
        if (has_option(command, "--num-frames")) {
            throw std::invalid_argument(
                "--num-frames is not supported on the legacy generate-video route");
        }
        const std::string directory = require_option(command, "--output");
        write_json(output, write_video(generate_image(command, task), directory));
        return EXIT_SUCCESS;
    }
    case CommandKind::kSolve: {
        const auto branch = read_float32_file(require_option(command, "--branch"));
        const auto trunk = read_float32_file(require_option(command, "--trunk"));
        const auto result = require_interface<INeuralOperator>(task).solve(
            branch.data(), checked_count(branch.size(), "branch input"), trunk.data(),
            checked_count(trunk.size(), "trunk input"));
        write_json(output, embedding_json(result));
        return EXIT_SUCCESS;
    }
    case CommandKind::kForecast: {
        const auto values = read_float32_file(require_option(command, "--input"));
        std::vector<float> mask;
        if (has_option(command, "--mask")) {
            mask = read_float32_file(command.options.at("--mask"));
            if (mask.size() != values.size())
                throw std::invalid_argument("--mask and --input must contain the same float count");
        } else {
            mask.assign(values.size(), 1.0F);
        }
        const auto frequency = int_option(command, "--frequency", 0, 0);
        const auto result = require_interface<ITimeSeriesForecast>(task).forecast(
            {{values.data(), values.size()}, {mask.data(), mask.size()}, frequency});
        require_finite(result.values, "forecast values");
        write_json(output, {{"values", result.values}, {"shape", result.shape}});
        return EXIT_SUCCESS;
    }
    case CommandKind::kForecastConditioned: {
        std::ifstream input(require_option(command, "--input"));
        if (!input)
            throw std::invalid_argument("cannot open conditioned forecast JSON");
        const auto json = nlohmann::json::parse(input);
        if (!json.is_object())
            throw std::invalid_argument("conditioned forecast input must be an object");
        const std::vector<std::string> fields{"past_values",
                                              "observed_mask",
                                              "past_time_features",
                                              "future_time_features",
                                              "static_categorical_features",
                                              "static_real_features"};
        for (const auto& item : json.items())
            if (std::find(fields.begin(), fields.end(), item.key()) == fields.end())
                throw std::invalid_argument("unknown conditioned forecast input: " + item.key());
        const auto numeric_array = [](const nlohmann::json& array, const char* name) {
            if (!array.is_array() || !std::all_of(array.begin(), array.end(), [](const auto& item) {
                    return item.is_number();
                }))
                throw std::invalid_argument(std::string(name) + " must contain only numbers");
            auto values = array.get<std::vector<float>>();
            require_finite(values, name);
            return values;
        };
        const auto values = numeric_array(json.at("past_values"), "past_values");
        const auto mask =
            numeric_array(json.value("observed_mask", nlohmann::json::array()), "observed_mask");
        const auto real = numeric_array(json.value("static_real_features", nlohmann::json::array()),
                                        "static_real_features");
        if (values.empty() || (!mask.empty() && mask.size() != values.size()))
            throw std::invalid_argument(
                "conditioned forecast past values and mask have incompatible sizes");
        std::vector<std::int32_t> categorical;
        const auto categories = json.value("static_categorical_features", nlohmann::json::array());
        if (!categories.is_array())
            throw std::invalid_argument("static categorical features must be an array");
        for (const auto& value : categories) {
            constexpr auto low = std::numeric_limits<std::int32_t>::min();
            constexpr auto high = std::numeric_limits<std::int32_t>::max();
            if (value.is_number_unsigned()) {
                if (value.get<std::uint64_t>() > static_cast<std::uint64_t>(high))
                    throw std::invalid_argument("static categorical features must be int32 values");
            } else if (!value.is_number_integer() || value.get<std::int64_t>() < low ||
                       value.get<std::int64_t>() > high) {
                throw std::invalid_argument("static categorical features must be int32 values");
            }
            categorical.push_back(value.get<std::int32_t>());
        }
        std::vector<float> past, future;
        auto matrix = [&](const char* name, std::vector<float>& data) {
            const auto& rows = json.at(name);
            if (!rows.is_array() || rows.empty() || !rows.at(0).is_array() || rows.at(0).empty())
                throw std::invalid_argument(std::string(name) + " must be a nonempty matrix");
            const auto columns = rows.at(0).size();
            for (const auto& row : rows) {
                if (!row.is_array() || row.size() != columns)
                    throw std::invalid_argument(std::string(name) + " must be rectangular");
                const auto values = numeric_array(row, name);
                data.insert(data.end(), values.begin(), values.end());
            }
            return ForecastFeatureMatrix{{data.data(), data.size()},
                                         checked_count(rows.size(), name),
                                         checked_count(columns, name)};
        };
        const auto past_matrix = matrix("past_time_features", past);
        const auto future_matrix = matrix("future_time_features", future);
        if (past_matrix.rows != checked_count(values.size(), "past values") ||
            past_matrix.columns != future_matrix.columns)
            throw std::invalid_argument("conditioned forecast time feature dimensions differ");
        const ConditionalForecastRequest request{{values.data(), values.size()},
                                                 {mask.data(), mask.size()},
                                                 past_matrix,
                                                 future_matrix,
                                                 {categorical.data(), categorical.size()},
                                                 {real.data(), real.size()}};
        const auto result =
            require_interface<IConditionalTimeSeriesForecast>(task).forecast(request);
        require_finite(result.values, "forecast values");
        write_json(output, {{"values", result.values}, {"shape", result.shape}});
        return EXIT_SUCCESS;
    }
    case CommandKind::kControl: {
        const auto image = read_image(require_option(command, "--image"));
        const auto state = read_float32_file(require_option(command, "--state"));
        const RobotObservation observation{
            {image.pixels.data(), image.pixels.size()},
            image.height,
            image.width,
            3,
            {state.data(), state.size()},
        };
        const auto result =
            require_interface<IRobotControl>(task).predict_action_chunk(observation);
        require_finite(result.actions, "robot actions");
        if (has_option(command, "--output"))
            write_binary(command.options.at("--output"), result.actions);
        write_json(output, {{"actions", result.actions},
                            {"num_actions", result.num_actions},
                            {"action_dim", result.action_dim},
                            {"within_training_bounds", result.within_training_bounds},
                            {"inference_ms", result.inference_ms}});
        return EXIT_SUCCESS;
    }
    case CommandKind::kGenerateWorld: {
        const io::LoadedImage image = read_image(require_option(command, "--image"));
        WorldModelRequest request;
        request.prompt = require_option(command, "--prompt");
        request.image = image.pixels;
        request.image_height = image.height;
        request.image_width = image.width;
        if (has_option(command, "--action"))
            request.action = command.options.at("--action");
        if (has_option(command, "--intrinsics"))
            request.camera_intrinsics = read_float32_file(command.options.at("--intrinsics"));
        request.num_frames = int_option(command, "--num-frames", 0, 1);
        request.generation = image_config(command);
        const auto result = require_interface<IWorldModelGeneration>(task).generate_world(request);
        const std::string directory = require_option(command, "--output");
        write_json(output, write_video(result, directory));
        return EXIT_SUCCESS;
    }
    case CommandKind::kHelp:
    case CommandKind::kVersion:
    case CommandKind::kInspect:
        break;
    }
    throw std::logic_error("non-execution command reached Task dispatch");
}

int dispatch(const Command& command, const Model& model, std::ostream& output) {
    const auto replay = replay_task_for_inputs(command);
    std::string id = command.selected_task;
    if (id.empty())
        id = replay;
    if (id.empty())
        id = audio_task_for_command(command, model);
    if (id.empty())
        id = image_task_for_command(command, model);
    if (id.empty())
        id = video_task_for_command(command, model);
    if (id.empty())
        id = numeric_task_for_command(command, model);
    if (id.empty())
        id = perception_task_for_command(command, model);
    if (id.empty())
        id = language_task_for_command(command, model);
    if (id.empty())
        id = structure_task_for_command(command);
    if (id.empty())
        id = model.info().bundle_task;
    std::optional<TextSource> text_input;
    if (command.kind == CommandKind::kRun) {
        if (id == TextContinuation::kTask || id == ConditionalTextGeneration::kTask ||
            id == StreamingTextContinuation::kTask)
            text_input = text_source(command, "--prompt");
        else if (has_option(command, "--token-ids"))
            throw std::invalid_argument("--token-ids is not accepted by this Task input");
    }
    const bool lora_path = has_option(command, "--lora-adapter");
    const bool lora_id = has_option(command, "--lora-adapter-id");
    if (lora_path != lora_id)
        throw std::invalid_argument(
            "--lora-adapter and --lora-adapter-id must be supplied together");
    if (lora_path)
        model.lora_adapters().load(require_option(command, "--lora-adapter-id"),
                                   require_option(command, "--lora-adapter"));
    auto emit = [&](const auto& task, const auto& request,
                    std::initializer_list<std::string_view> inputs) {
        auto config = task_config(command, task.config_fields(), inputs);
        write_json(output, text_json(task.run(request, config)));
        return EXIT_SUCCESS;
    };
    if (command.kind == CommandKind::kEncodeAudio && id == AudioToCodecTokens::kTask) {
        const auto audio =
            io::read_wav_interleaved(require_option(command, "--input"), kMaxCodecInputBytes);
        const auto task = model.task<AudioToCodecTokens>();
        const auto config = task_config(command, task.config_fields(), {"--input", "--output"});
        const AudioView view{{audio.samples.data(), audio.samples.size()},
                             static_cast<std::uint32_t>(audio.sample_rate),
                             static_cast<std::uint32_t>(audio.channels)};
        const auto encoded = task.run({view}, config);
        write_encoded_packet(require_option(command, "--output"), encoded.packet(), output);
        return EXIT_SUCCESS;
    }
    if (command.kind == CommandKind::kDecodeAudio && id == CodecTokensToAudio::kTask) {
        const auto packet = read_codec_packet(require_option(command, "--input"));
        const auto task = model.task<CodecTokensToAudio>();
        const auto config = task_config(command, task.config_fields(), {"--input", "--output"});
        const auto audio = task.run({codec_packet_view(packet)}, config);
        const auto path = require_option(command, "--output");
        write_codec_output(path, [&](std::ostream& stream) {
            io::write_wav_interleaved(audio.samples(), audio.sample_rate(), audio.channels(),
                                      stream);
        });
        write_json(output, {{"output", path},
                            {"sample_rate", audio.sample_rate()},
                            {"channels", audio.channels()},
                            {"num_samples", audio.samples().size()}});
        return EXIT_SUCCESS;
    }
    if (command.kind == CommandKind::kRun) {
        if (id == TextContinuation::kTask) {
            return emit(model.task<TextContinuation>(), TextContinuationRequest{*text_input},
                        {"--prompt", "--token-ids"});
        }
        if (id == ConditionalTextGeneration::kTask) {
            return emit(model.task<ConditionalTextGeneration>(),
                        ConditionalTextGenerationRequest{*text_input}, {"--prompt", "--token-ids"});
        }
        if (id == CorruptedTextReconstruction::kTask) {
            return emit(model.task<CorruptedTextReconstruction>(),
                        CorruptedTextReconstructionRequest{require_option(command, "--prompt")},
                        {"--prompt"});
        }
        if (id == UnconditionalTextGeneration::kTask) {
            const auto task = model.task<UnconditionalTextGeneration>();
            auto config = task_config(command, task.config_fields(), {});
            write_json(output, text_json(task.run(config)));
            return EXIT_SUCCESS;
        }
        if (id == TextTranslation::kTask) {
            TextTranslationRequest request{require_option(command, "--prompt")};
            if (has_option(command, "--source-language"))
                request.source_language = command.options.at("--source-language");
            if (has_option(command, "--target-language"))
                request.target_language = command.options.at("--target-language");
            return emit(model.task<TextTranslation>(), request,
                        {"--prompt", "--source-language", "--target-language"});
        }
        if (id == TextSummarization::kTask) {
            return emit(model.task<TextSummarization>(),
                        TextSummarizationRequest{require_option(command, "--prompt")},
                        {"--prompt"});
        }
        if (id == TextPrefixSuffixInfilling::kTask) {
            return emit(model.task<TextPrefixSuffixInfilling>(),
                        TextPrefixSuffixInfillingRequest{require_option(command, "--prefix"),
                                                         require_option(command, "--suffix")},
                        {"--prefix", "--suffix"});
        }
        if (id == ContextQuestionAnswering::kTask) {
            return emit(model.task<ContextQuestionAnswering>(),
                        ContextQuestionAnsweringRequest{require_option(command, "--prompt"),
                                                        require_option(command, "--context")},
                        {"--prompt", "--context"});
        }
        if (id == BatchTextContinuation::kTask) {
            const auto task = model.task<BatchTextContinuation>();
            const auto config = task_config(command, task.config_fields(), {"--prompts"});
            BatchTextContinuationRequest request;
            for (const auto& prompt : read_lines(require_option(command, "--prompts")))
                request.items.push_back({TextContinuationRequest{prompt}, config});
            const auto results = task.run(request);
            nlohmann::json items = nlohmann::json::array();
            for (std::size_t i = 0; i < results.size(); ++i)
                items.push_back(text_json(results[i]));
            write_json(output, {{"results", std::move(items)}});
            return EXIT_SUCCESS;
        }
        if (id == StreamingTextContinuation::kTask) {
            const auto task = model.task<StreamingTextContinuation>();
            const auto config =
                task_config(command, task.config_fields(), {"--prompt", "--token-ids"});
            auto stream = task.start({*text_input}, config);
            while (auto event = stream.next()) {
                if (event->kind() == StreamEventKind::Delta) {
                    write_json(output,
                               {{"event", "delta"}, {"text", std::string(event->text_delta())}});
                } else if (auto final = event->final_result()) {
                    auto value = text_json(*final);
                    value["event"] = "complete";
                    write_json(output, value);
                } else {
                    write_json(output, {{"event", "cancelled"}});
                }
                output.flush();
                if (!output)
                    throw std::runtime_error("failed to write stream event");
            }
            return EXIT_SUCCESS;
        }
    }
    if (dispatch_sdk_features(command, model, id, output))
        return EXIT_SUCCESS;
    if (dispatch_sdk_action(command, model, id, output))
        return EXIT_SUCCESS;
    if (dispatch_sdk_replay(command, model, id, output))
        return EXIT_SUCCESS;
    if (dispatch_sdk_audio(command, model, id, output))
        return EXIT_SUCCESS;
    if (dispatch_sdk_image(command, model, id, output))
        return EXIT_SUCCESS;
    if (dispatch_sdk_video(command, model, id, output))
        return EXIT_SUCCESS;
    if (dispatch_sdk_numeric(command, model, id, output))
        return EXIT_SUCCESS;
    if (dispatch_sdk_perception(command, model, id, output))
        return EXIT_SUCCESS;
    if (dispatch_sdk_language(command, model, id, output))
        return EXIT_SUCCESS;
    if (dispatch_sdk_structure(command, model, id, output))
        return EXIT_SUCCESS;
    throw std::invalid_argument("command '" + command.name + "' does not accept Task '" + id + "'");
}

void print_usage(std::ostream& output) {
    output << "Usage:\n"
              "  trtmc version\n"
              "  trtmc inspect BUNDLE\n"
              "  trtmc COMMAND BUNDLE [--runtime-root DIR] [OPTIONS]\n\n"
              "Execution commands:\n"
              "  run, encode, encode-document, embed, rerank, classify, detect, layout, "
              "extract-features,\n"
              "  classify-video, extract-audio-features, retrieve-embeddings, detect-keypoints,\n"
              "  embed-av, predict-structure, disparity, depth, geometry,\n"
              "  segment,\n"
              "  segment-prompted, describe-video, video-segment, generate-audio,\n"
              "  generate-audio-diffusion, transcribe,\n"
              "  encode-audio, decode-audio,\n"
              "  transcribe-batch, transcribe-streaming, speak, speech-session, generate-image,\n"
              "  generate-image-batch, generate-video,\n"
              "  solve, forecast, forecast-conditioned, control, generate-world\n\n"
              "Text diffusion replay options:\n"
              "  [--generation-mode MODE] [--block-length N] [--threshold S]\n"
              "  --initial-latents-raw PATH [--condition-latents-raw PATH\n"
              "  --condition-mask-raw PATH] [--sampling-steps-raw PATH]\n"
              "  [--sde-noise-raw PATH] [--num-steps N] [--guidance-scale S]\n"
              "  [--cfg-scale S] [--sde-gamma S]\n\n"
              "Text generation options:\n"
              "  [--source-language-token-id N] [--forced-bos-token-id N]\n\n"
              "Audio codec input and output:\n"
              "  encode-audio --input WAV --output CODES.json [--num-codebooks N]\n"
              "  decode-audio --input CODES.json --output WAV\n\n"
              "Offline transcription options:\n"
              "  [--beam-size N] [--length-penalty F] [--punctuation true|false]\n"
              "  [--max-input-seconds F] [--segment-length-seconds F]\n"
              "  [--segment-min-seconds F] [--segment-overlap-seconds F]\n"
              "  [--lcs-merge true|false]\n\n"
              "Molecular structure input:\n"
              "  predict-structure BUNDLE --input REQUEST [--input-encoding ENCODING]\n"
              "  .yaml/.yml, .json and .b2rq select their declared encodings.\n"
              "  SDK output defaults to prediction.cif or prediction.pdb.\n\n"
              "Audio classification input:\n"
              "  encode-document BUNDLE --input JSON encodes token IDs and page rectangles.\n"
              "  extract-audio-features BUNDLE --input WAV returns frame features and their sample "
              "stride.\n"
              "  detect-keypoints BUNDLE --image FILE [--regions JSON] returns source-image points "
              "and scores.\n"
              "  classify BUNDLE --audio WAV scores an audio model's own classes;\n"
              "  classify BUNDLE --image FILE stays the image path.\n\n"
              "Video classification input:\n"
              "  classify-video BUNDLE --frame FILE [--frame FILE ...]\n"
              "  Scores ordered RGB frames.\n\n"
              "BYOK options:\n"
              "  --byok-library DSO --byok-function FUNCTION --byok-name KERNEL\n\n"
              "Runtime-sized KV cache:\n"
              "  [--kv-cache-size BYTES|GB|GiB]\n\n"
              "TensorRT-RTX runtime options:\n"
              "  [--runtime-cache PATH] [--cuda-graphs]\n\n"
              "Task SDK options: [--task TASK_ID] [--set NAME=VALUE]...\n"
              "Without --runtime-root, plugins load from the installed runtime directory.\n";
}

int run(int argc, char** argv, std::ostream& output, std::ostream& error) {
    if (const auto status = run_family_cli(argc, argv, output, error))
        return *status;
    if (argc < 2 ||
        (argc == 2 && (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h"))) {
        print_usage(output);
        return EXIT_SUCCESS;
    }
    try {
        const Command command = parse_args(argc, argv);
        if (command.kind == CommandKind::kHelp) {
            print_usage(output);
            return EXIT_SUCCESS;
        }
        if (command.kind == CommandKind::kVersion) {
            output << "trtmc " << TRTMC_VERSION_STRING << '\n';
            return EXIT_SUCCESS;
        }
        if (command.kind == CommandKind::kInspect) {
            const auto bundle = trtmc::Bundle::open(command.bundle).info();
            nlohmann::json sections = nlohmann::json::object();
            for (const auto& section : bundle.sections)
                sections[section.name] = {{"offset", section.offset}, {"length", section.length}};
            write_json(output, {{"format", bundle.format},
                                {"family", bundle.family},
                                {"task", bundle.task},
                                {"backend", bundle.backend},
                                {"sections", std::move(sections)},
                                {"provenance", read_provenance(command.bundle)}});
            return EXIT_SUCCESS;
        }
        const bool has_byok_library = has_option(command, "--byok-library");
        const bool has_byok_function = has_option(command, "--byok-function");
        const bool has_byok_name = has_option(command, "--byok-name");
        if (has_byok_library || has_byok_function || has_byok_name) {
            if (!(has_byok_library && has_byok_function && has_byok_name)) {
                throw std::invalid_argument(
                    "--byok-library, --byok-function, and --byok-name must be used together");
            }
            load_byok_extension(command);
        }
        const auto primary_task = trtmc::Bundle::open(command.bundle).info().task;
        if (!app::uses_existing_task_runtime(primary_task)) {
            const LoadOptions options{command.runtime_root, command.kv_cache_size_bytes,
                                      command.runtime_cache_path, command.cuda_graphs};
            const auto model = Model::load(command.bundle, options);
            return dispatch(command, model, output);
        }
        // An empty runtime root selects the directory containing libtrtmc_runtime.
        std::unique_ptr<ITask> task =
            load_task(command.bundle, command.runtime_root, command.kv_cache_size_bytes,
                      command.runtime_cache_path, command.cuda_graphs);
        return dispatch(command, *task, output);
    } catch (const std::invalid_argument& exception) {
        error << "Error: " << exception.what() << "\n\n";
        print_usage(error);
        return 2;
    } catch (const std::exception& exception) {
        error << "Error: " << exception.what() << '\n';
        return EXIT_FAILURE;
    }
}

} // namespace trtmc::cli
