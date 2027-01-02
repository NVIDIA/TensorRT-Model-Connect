/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "audio_observation.h"
#include "cli/io.h"
#include "config.h"
#include "document_token_input.h"
#include "task_runtime.h"
#include "text_generation_config.h"
#include "trtmc/action.hpp"
#include "trtmc/audio.hpp"
#include "trtmc/control.hpp"
#include "trtmc/features.hpp"
#include "trtmc/image.hpp"
#include "trtmc/language.hpp"
#include "trtmc/mesh.hpp"
#include "trtmc/numeric.hpp"
#include "trtmc/perception.hpp"
#include "trtmc/point_cloud.hpp"
#include "trtmc/ranking.hpp"
#include "trtmc/runtime/engine_timing.h"
#include "trtmc/runtime/family_loader.h"
#include "trtmc/speech.hpp"
#include "trtmc/structure.hpp"
#include "trtmc/task.h"
#include "trtmc/text.hpp"
#include "trtmc/tracking.hpp"
#include "trtmc/video.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime_api.h>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <nlohmann/json.hpp>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

namespace {

using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;

struct Arguments {
    std::string request_path;
    std::string output_path;
    bool serve{false};
};

// Process start: a time budget counts engine load too, because the caller's
// timeout covers the whole worker process.
const Clock::time_point kProcessStart = Clock::now();

// The warm-up and timed calls a run made. A time budget can end both loops early.
struct CallCounts {
    int warmup{0};
    int iterations{0};
    bool time_limited{false};
    std::optional<Clock::time_point> call_started;
    double last_call_ms{0.0};
};

struct Timing {
    int warmup{0};
    int iterations{1};
    bool asset_loading_included{false};
    // Zero: no budget. Otherwise the worker starts no call that the previous
    // call's duration says would end after kProcessStart + time_budget_ms.
    double time_budget_ms{0.0};
    std::shared_ptr<CallCounts> counts{std::make_shared<CallCounts>()};

    // Loop conditions: `for (int i = 0; timing.warmup_call(i); ++i)`. Each check
    // also ends the previous call's clock, so a call's duration includes its
    // observation, which keeps the estimate on the safe side.
    bool warmup_call(int index) const {
        end_previous_call();
        if (index >= warmup)
            return false;
        // Always run the first warm-up call. Run another one only if the time
        // left still covers it and every timed call at the last call's duration.
        if (index > 0 && !fits(warmup - index + iterations)) {
            counts->time_limited = true;
            return false;
        }
        start_call();
        ++counts->warmup;
        return true;
    }

    bool timed_call(int index) const {
        end_previous_call();
        if (index >= iterations)
            return false;
        // Always run the first timed call: a result needs one sample.
        if (index > 0 && !fits(1)) {
            counts->time_limited = true;
            return false;
        }
        start_call();
        ++counts->iterations;
        return true;
    }

  private:
    bool fits(int calls) const {
        if (time_budget_ms <= 0.0)
            return true;
        const double left_ms = time_budget_ms - elapsed_since(kProcessStart);
        return counts->last_call_ms * calls <= left_ms;
    }

    void start_call() const { counts->call_started = Clock::now(); }

    void end_previous_call() const {
        if (counts->call_started) {
            counts->last_call_ms = elapsed_since(*counts->call_started);
            counts->call_started.reset();
        }
    }

    static double elapsed_since(Clock::time_point start) {
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    }
};

using Image = trtmc::cli::io::LoadedImage;
using Audio = trtmc::AudioResult; // Legacy task interfaces.
using trtmc::cli::io::read_wav;

Arguments parse_arguments(int argc, char** argv) {
    Arguments result;
    for (int index = 1; index < argc; ++index) {
        const std::string argument = argv[index];
        if (argument == "--help" || argument == "-h") {
            std::cout << "trtmc_benchmark_worker --request REQUEST.json --output RESULT.json\n"
                         "trtmc_benchmark_worker --serve SESSION.json   (JSONL on stdin/stdout)\n";
            std::exit(0);
        }
        if (argument != "--request" && argument != "--output" && argument != "--serve")
            throw std::invalid_argument("unknown argument: " + argument);
        if (++index >= argc)
            throw std::invalid_argument(argument + " requires a path");
        if (argument == "--serve") {
            result.serve = true;
            result.request_path = argv[index];
        } else {
            (argument == "--request" ? result.request_path : result.output_path) = argv[index];
        }
    }
    if (result.serve) {
        if (!result.output_path.empty())
            throw std::invalid_argument("--serve cannot be combined with --output");
        return result;
    }
    if (result.request_path.empty() || result.output_path.empty())
        throw std::invalid_argument("--request and --output are required");
    return result;
}

Json read_json(const std::string& path) {
    std::ifstream input(path);
    if (!input)
        throw std::runtime_error("cannot open " + path);
    Json result;
    input >> result;
    return result;
}

void write_json(const std::string& path, const Json& value) {
    std::ofstream output(path);
    if (!output)
        throw std::runtime_error("cannot write " + path);
    // Text cut inside a multi-byte character is invalid UTF-8: replace, do not throw.
    output << value.dump(2, ' ', false, Json::error_handler_t::replace) << '\n';
    output.close();
    if (!output)
        throw std::runtime_error("failed to write " + path);
}

template <typename T>
T optional_value(const Json& value, const char* name, T default_value) {
    return value.contains(name) ? value.at(name).get<T>() : default_value;
}

double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

// GPU time of the TensorRT engine launches made by one measured call, from the
// CUDA events the backend records around each launch. Create it just before the
// call: it drops earlier launches. add_to() runs after the call's clock stops.
class EngineGpuWindow {
  public:
    EngineGpuWindow() { (void)trtmc::take_engine_timing(); }

    void add_to(Json& observation) const {
        double total_ms = 0.0;
        std::uint64_t launches = 0;
        Json by_label = Json::object();
        for (const auto& timing : trtmc::take_engine_timing()) {
            total_ms += timing.execute_ms;
            launches += timing.launches;
            by_label[timing.label] = timing.execute_ms;
        }
        if (launches == 0)
            return; // No TensorRT engine launch, for example a complete network offload.
        observation["engine_gpu_ms"] = total_ms;
        observation["engine_launches"] = launches;
        observation["engine_gpu_ms_by_label"] = std::move(by_label);
    }
};

Timing parse_timing(const Json& value) {
    Timing result;
    result.warmup = value.at("warmup").get<int>();
    result.iterations = value.at("iterations").get<int>();
    result.asset_loading_included = optional_value<bool>(value, "asset_loading_included", false);
    result.time_budget_ms = 1000.0 * optional_value<double>(value, "time_budget_s", 0.0);
    if (result.warmup < 0 || result.iterations < 1)
        throw std::invalid_argument("warmup must be non-negative and iterations positive");
    if (!std::isfinite(result.time_budget_ms) || result.time_budget_ms < 0.0)
        throw std::invalid_argument("time_budget_s must be a non-negative number");
    if (optional_value<std::string>(value, "timing_scope", "public_task_call_wall") !=
        "public_task_call_wall") {
        throw std::invalid_argument("only public_task_call_wall is supported");
    }
    return result;
}

template <typename Interface>
Interface& require_interface(trtmc::ITask& task, const char* name) {
    auto* value = dynamic_cast<Interface*>(&task);
    if (value == nullptr)
        throw std::runtime_error(std::string("loaded task does not implement ") + name);
    return *value;
}

Image read_image(const std::string& path) {
    auto image = trtmc::cli::io::read_image(path);
    if (image.empty())
        throw std::runtime_error("cannot read image " + path);
    return image;
}

std::vector<float> read_float32(const std::string& path) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input)
        throw std::runtime_error("cannot read float32 input " + path);
    const auto end = input.tellg();
    if (end <= 0 || end % static_cast<std::streamoff>(sizeof(float)) != 0)
        throw std::runtime_error("invalid float32 input " + path);
    const auto bytes = static_cast<std::uint64_t>(end);
    std::vector<float> values(static_cast<std::size_t>(bytes / sizeof(float)));
    input.seekg(0);
    input.read(reinterpret_cast<char*>(values.data()), static_cast<std::streamsize>(bytes));
    if (!input)
        throw std::runtime_error("truncated float32 input " + path);
    return values;
}

trtmc::TextGenerationConfig text_config(const Json& request) {
    return trtmc::benchmark_worker::text_generation_config(request);
}

trtmc::ImageGenerationConfig image_config(const Json& request) {
    trtmc::ImageGenerationConfig config;
    config.num_samples = optional_value<std::int32_t>(request, "batch_size", 1);
    config.seed = optional_value<std::int32_t>(request, "seed", -1);
    config.guidance_scale = optional_value<float>(request, "guidance_scale", -1.0F);
    config.cfg_scale = optional_value<float>(request, "cfg_scale", -1.0F);
    config.num_steps = optional_value<std::int32_t>(request, "num_steps", -1);
    config.negative_prompt = optional_value<std::string>(request, "negative_prompt", "");
    config.height = optional_value<std::int32_t>(request, "height", 0);
    config.width = optional_value<std::int32_t>(request, "width", 0);
    // Latent replay, as the CLI's --initial-latents-raw: raw float32 in the loaded family's latent
    // layout; without it the family draws its own noise.
    if (request.contains("initial_latents_path")) {
        const auto path = request.at("initial_latents_path").get<std::string>();
        if (path.empty())
            throw std::invalid_argument("initial_latents_path must name a raw float32 file");
        config.initial_latents = read_float32(path);
    }
    return config;
}

template <typename Invoke, typename Observe>
Json measure(const Timing& timing, Invoke&& invoke, Observe&& observe) {
    using Result = decltype(invoke());
    std::optional<Result> last;
    for (int index = 0; timing.warmup_call(index); ++index)
        last = invoke();
    Json observations = Json::array();
    Json summary = Json::object();
    for (int index = 0; timing.timed_call(index); ++index) {
        last.reset(); // Previous-result destruction is not part of this call.
        const EngineGpuWindow engine_gpu;
        const auto started = Clock::now();
        auto result = invoke();
        const auto wall_ms = elapsed_ms(started);
        last.emplace(std::move(result));
        Json observation = observe(*last);
        summary = observation;
        observation["runtime_e2e_wall_ms"] = wall_ms;
        engine_gpu.add_to(observation);
        observations.push_back(std::move(observation));
    }
    return {{"observations", std::move(observations)}, {"output_summary", std::move(summary)}};
}

Json run_generate(trtmc::ITask& task, const Json& request, const Timing& timing) {
    if (request.contains("token_ids"))
        throw std::invalid_argument("token_ids requires a semantic TextSource Task");
    const std::string prompt = request.at("prompt").get<std::string>();
    auto config = text_config(request);
    if (!request.contains("image_path")) {
        auto& interface = require_interface<trtmc::ITextGeneration>(task, "ITextGeneration");
        return measure(
            timing, [&]() { return interface.generate(prompt, config); },
            [](const trtmc::TextResult& result) {
                return Json{{"output_tokens", result.token_ids.size()},
                            {"token_ids", result.token_ids},
                            {"prefill_ms", result.prefill_ms},
                            {"decode_ms", result.decode_ms},
                            {"text", result.text}};
            });
    }
    auto& interface =
        require_interface<trtmc::IVisionLanguageGeneration>(task, "IVisionLanguageGeneration");
    if (!request.contains("max_new_tokens"))
        config.max_new_tokens = interface.default_vision_max_new_tokens(config.max_new_tokens);
    const std::string path = request.at("image_path").get<std::string>();
    std::optional<Image> cached;
    if (!timing.asset_loading_included)
        cached = read_image(path);
    return measure(
        timing,
        [&]() {
            if (cached) {
                return interface.generate(prompt, cached->pixels.data(), cached->height,
                                          cached->width, config);
            }
            const Image image = read_image(path);
            return interface.generate(prompt, image.pixels.data(), image.height, image.width,
                                      config);
        },
        [](const trtmc::TextResult& result) {
            return Json{{"output_tokens", result.token_ids.size()},
                        {"token_ids", result.token_ids},
                        {"prefill_ms", result.prefill_ms},
                        {"decode_ms", result.decode_ms},
                        {"text", result.text}};
        });
}

Json image_observation(const std::vector<trtmc::ImageResult>& results) {
    std::size_t frames = 0;
    std::size_t pixels = 0;
    for (const auto& result : results) {
        frames += static_cast<std::size_t>(std::max(result.num_frames, 1));
        pixels += result.pixels.size();
    }
    Json value = {{"generated_images", results.size()},
                  {"batch_size", results.size()},
                  {"generated_frames", frames},
                  {"media_count", frames},
                  {"output_elements", pixels}};
    if (!results.empty()) {
        value["height"] = results.front().height;
        value["width"] = results.front().width;
        value["channels"] = results.front().channels;
        value["num_frames"] = results.front().num_frames;
        value["media_type"] = results.front().num_frames > 1 ? "video" : "image";
    }
    return value;
}

auto legacy_image_artifact_writer(std::string prefix) {
    return [prefix = std::move(prefix),
            iteration = std::uint64_t{0}](const std::vector<trtmc::ImageResult>& results) mutable {
        ++iteration;
        Json paths = Json::array();
        std::size_t artifact_index = 0;
        for (const auto& result : results) {
            if (result.height <= 0 || result.width <= 0 || result.channels <= 0 ||
                result.num_frames <= 0)
                throw std::runtime_error("generated media has invalid dimensions");
            const auto frame_elements =
                static_cast<std::uint64_t>(result.height) * result.width * result.channels;
            const auto expected = frame_elements * static_cast<std::uint64_t>(result.num_frames);
            if (expected != result.pixels.size())
                throw std::runtime_error("generated media has inconsistent pixel storage");
            for (int frame = 0; frame < result.num_frames; ++frame) {
                const auto path = prefix + "." + std::to_string(iteration) + "." +
                                  std::to_string(artifact_index++) + ".png";
                const auto offset = static_cast<std::size_t>(frame_elements) * frame;
                trtmc::cli::io::save_png(
                    path, {result.pixels.data() + offset, static_cast<std::size_t>(frame_elements)},
                    result.width, result.height, result.channels);
                paths.push_back(std::filesystem::path(path).filename().string());
            }
        }
        return paths;
    };
}

Json run_generate_image(trtmc::ITask& task, const Json& request, const Timing& timing) {
    const auto config = image_config(request);
    const bool batch_request = request.at("prompt").is_array();
    const std::string prompt = batch_request ? "" : request.at("prompt").get<std::string>();
    std::function<std::vector<trtmc::ImageResult>()> invoke;
    std::optional<Image> cached;

    if (batch_request) {
        if (request.contains("initial_latents_path"))
            throw std::invalid_argument("a scalar replay path does not define batch replay inputs");
        auto& batch =
            require_interface<trtmc::IImageBatchGeneration>(task, "IImageBatchGeneration");
        const auto prompts = request.at("prompt").get<std::vector<std::string>>();
        auto seeds = optional_value<std::vector<std::uint32_t>>(request, "seeds", {});
        if (seeds.empty())
            seeds.assign(prompts.size(), static_cast<std::uint32_t>(std::max(config.seed, 0)));
        invoke = [&batch, prompts, seeds, config]() {
            return batch.generate_image_batch(prompts, seeds, config);
        };
    } else if (request.contains("image_path") &&
               dynamic_cast<trtmc::IImageEditing*>(&task) != nullptr) {
        auto& edit = require_interface<trtmc::IImageEditing>(task, "IImageEditing");
        const std::string path = request.at("image_path").get<std::string>();
        if (!timing.asset_loading_included)
            cached = read_image(path);
        invoke = [&edit, prompt, path, config, &cached]() {
            if (cached) {
                return std::vector<trtmc::ImageResult>{edit.generate_image(
                    prompt, cached->pixels.data(), cached->height, cached->width, config)};
            }
            const Image image = read_image(path);
            return std::vector<trtmc::ImageResult>{edit.generate_image(
                prompt, image.pixels.data(), image.height, image.width, config)};
        };
    } else if (request.contains("image_path") &&
               dynamic_cast<trtmc::IWorldModelGeneration*>(&task) != nullptr) {
        auto& world =
            require_interface<trtmc::IWorldModelGeneration>(task, "IWorldModelGeneration");
        const std::string path = request.at("image_path").get<std::string>();
        if (!timing.asset_loading_included)
            cached = read_image(path);
        invoke = [&world, prompt, path, config, request, &cached]() {
            std::optional<Image> loaded;
            if (!cached)
                loaded = read_image(path);
            const Image& image = cached ? *cached : *loaded;
            trtmc::WorldModelRequest value;
            value.prompt = prompt;
            value.image = image.pixels;
            value.image_height = image.height;
            value.image_width = image.width;
            value.action = optional_value<std::string>(request, "action", "");
            value.camera_intrinsics =
                optional_value<std::vector<float>>(request, "camera_intrinsics", {});
            value.num_frames = optional_value<std::int32_t>(request, "num_frames", 0);
            value.generation = config;
            return std::vector<trtmc::ImageResult>{world.generate_world(value)};
        };
    } else {
        auto& image = require_interface<trtmc::IImageGeneration>(task, "IImageGeneration");
        invoke = [&image, prompt, config]() {
            return std::vector<trtmc::ImageResult>{image.generate_image(prompt, config)};
        };
    }
    auto write_images =
        legacy_image_artifact_writer(request.at("_artifact_prefix").get<std::string>());
    return measure(timing, invoke, [&](const auto& results) {
        auto output = image_observation(results);
        output[output.value("media_type", "image") == "video" ? "frame_artifacts"
                                                              : "image_artifacts"] =
            write_images(results);
        return output;
    });
}

Json run_generate_audio(trtmc::ITask& task, const Json& request, const Timing& timing) {
    auto& interface = require_interface<trtmc::IAudioGeneration>(task, "IAudioGeneration");
    trtmc::AudioGenerationConfig config;
    config.max_new_tokens = optional_value<std::int32_t>(request, "max_new_tokens", 128);
    config.talker_max_new_tokens =
        optional_value<std::int32_t>(request, "talker_max_new_tokens", 0);
    config.seed = optional_value<std::int32_t>(request, "seed", -1);
    const std::string prompt = request.at("prompt").get<std::string>();
    auto write_audio = [prefix = request.at("_artifact_prefix").get<std::string>(),
                        iteration = std::uint64_t{0}](const trtmc::AudioResult& result) mutable {
        const auto path = prefix + "." + std::to_string(++iteration) + ".wav";
        trtmc::cli::io::write_wav(result, path);
        return std::filesystem::path(path).filename().string();
    };
    return measure(
        timing, [&]() { return interface.generate_audio(prompt, config); },
        [&](const trtmc::AudioResult& result) {
            auto output = audio_observation(result);
            output["audio_artifact"] = write_audio(result);
            return output;
        });
}

Json run_speak(trtmc::ITask& task, const Json& request, const Timing& timing) {
    auto& interface = require_interface<trtmc::ISpeechToSpeech>(task, "ISpeechToSpeech");
    const std::string path = request.at("audio_path").get<std::string>();
    std::optional<Audio> cached;
    if (!timing.asset_loading_included)
        cached = read_wav(path);
    trtmc::SpeechToSpeechConfig config;
    config.max_new_tokens = optional_value<std::int32_t>(request, "max_new_tokens", 50);
    config.seed = optional_value<std::int32_t>(request, "seed", -1);
    config.tail_frames = optional_value<std::int32_t>(request, "tail_frames", 0);
    auto write_audio = [prefix = request.at("_artifact_prefix").get<std::string>(),
                        iteration = std::uint64_t{0}](const trtmc::AudioResult& result) mutable {
        const auto path = prefix + "." + std::to_string(++iteration) + ".wav";
        trtmc::cli::io::write_wav(result, path);
        return std::filesystem::path(path).filename().string();
    };
    return measure(
        timing,
        [&]() {
            std::optional<Audio> loaded;
            if (!cached)
                loaded = read_wav(path);
            const Audio& audio = cached ? *cached : *loaded;
            return std::pair<trtmc::AudioResult, double>{
                interface.speak(audio.samples.data(),
                                static_cast<std::int32_t>(audio.samples.size()), config,
                                audio.sample_rate),
                static_cast<double>(audio.samples.size()) / audio.sample_rate};
        },
        [&](const auto& value) {
            auto output = audio_observation(value.first);
            output["input_audio_seconds"] = value.second;
            output["audio_artifact"] = write_audio(value.first);
            return output;
        });
}

Json run_transcribe(trtmc::ITask& task, const Json& request, const Timing& timing) {
    const std::string path = request.at("audio_path").get<std::string>();
    std::optional<Audio> cached;
    if (!timing.asset_loading_included)
        cached = read_wav(path);
    const bool streaming = optional_value<bool>(request, "streaming", false);
    if (!streaming) {
        auto& interface = require_interface<trtmc::ITranscription>(task, "ITranscription");
        trtmc::TranscriptionConfig config;
        config.max_output_tokens = optional_value<std::int32_t>(
            request, "max_new_tokens", interface.default_max_output_tokens());
        config.source_language = optional_value<std::string>(request, "language", "en");
        return measure(
            timing,
            [&]() {
                std::optional<Audio> loaded;
                if (!cached)
                    loaded = read_wav(path);
                const Audio& audio = cached ? *cached : *loaded;
                config.input_sample_rate = audio.sample_rate;
                return std::pair<trtmc::TextResult, double>{
                    interface.transcribe(audio.samples.data(),
                                         static_cast<std::int32_t>(audio.samples.size()), config),
                    static_cast<double>(audio.samples.size()) / audio.sample_rate};
            },
            [](const auto& value) {
                return Json{{"input_audio_seconds", value.second},
                            {"output_tokens", value.first.token_ids.size()},
                            {"text", value.first.text}};
            });
    }

    auto& interface =
        require_interface<trtmc::IStreamingTranscription>(task, "IStreamingTranscription");
    return measure(
        timing,
        [&]() {
            std::optional<Audio> loaded;
            if (!cached)
                loaded = read_wav(path);
            const Audio& audio = cached ? *cached : *loaded;
            trtmc::TranscriptionStreamConfig config;
            config.input_sample_rate = audio.sample_rate;
            config.max_new_tokens = optional_value<std::int32_t>(request, "max_new_tokens", 224);
            config.language = optional_value<std::string>(request, "language", "");
            auto stream = interface.create_transcription_stream(config);
            const int chunk_ms = optional_value<int>(request, "chunk_ms", 160);
            const std::size_t chunk = std::max<std::size_t>(
                1, static_cast<std::size_t>(audio.sample_rate) * chunk_ms / 1000U);
            trtmc::TranscriptionStreamResult result;
            double first_partial = 0.0;
            const auto started = Clock::now();
            for (std::size_t offset = 0; offset < audio.samples.size(); offset += chunk) {
                const std::size_t count = std::min(chunk, audio.samples.size() - offset);
                result = stream->accept_audio(audio.samples.data() + offset,
                                              static_cast<std::int32_t>(count),
                                              offset + count == audio.samples.size());
                if (first_partial == 0.0 && !result.text.empty())
                    first_partial = elapsed_ms(started);
            }
            if (!result.is_final)
                result = stream->finish();
            return std::tuple<trtmc::TranscriptionStreamResult, double, double>{
                result, static_cast<double>(audio.samples.size()) / audio.sample_rate,
                first_partial};
        },
        [](const auto& value) {
            return Json{{"input_audio_seconds", std::get<1>(value)},
                        {"output_tokens", std::get<0>(value).token_ids.size()},
                        {"first_partial_ms", std::get<2>(value)},
                        {"text", std::get<0>(value).text}};
        });
}

template <class T>
void write_binary_artifact(const std::string& path, const T* values, std::uint64_t count) {
    if (count > static_cast<std::uint64_t>(std::numeric_limits<std::streamsize>::max()) / sizeof(T))
        throw std::runtime_error("binary artifact is too large");
    std::ofstream output(path, std::ios::binary);
    output.exceptions(std::ios::badbit | std::ios::failbit);
    output.write(reinterpret_cast<const char*>(values),
                 static_cast<std::streamsize>(count * sizeof(T)));
    output.close();
}

Json depth_values(const std::vector<float>& values) {
    auto result = Json::array();
    for (const float value : values) {
        if (!std::isfinite(value))
            throw std::runtime_error("benchmark output contains a non-finite value");
        result.push_back(value);
    }
    return result;
}

Json run_depth(trtmc::ITask& task, const Json& request, const Timing& timing) {
    auto& interface = require_interface<trtmc::IMonocularDepth>(task, "IMonocularDepth");
    const auto path = request.at("image_path").get<std::string>();
    std::optional<Image> cached;
    if (!timing.asset_loading_included)
        cached = read_image(path);
    return measure(
        timing,
        [&]() {
            std::optional<Image> loaded;
            if (!cached)
                loaded = read_image(path);
            const auto& image = cached ? *cached : *loaded;
            return interface.estimate_depth(image.pixels.data(), image.height, image.width);
        },
        [](const trtmc::MonocularDepthResult& result) {
            if (result.height <= 0 || result.width <= 0 ||
                result.depth.size() != static_cast<std::size_t>(result.height) * result.width)
                throw std::runtime_error("monocular depth returned inconsistent dimensions");
            return Json{{"depth_images", 1},
                        {"depth_pixels", result.depth.size()},
                        {"height", result.height},
                        {"width", result.width},
                        {"depth", depth_values(result.depth)}};
        });
}

Json run_geometry(trtmc::ITask& task, const Json& request, const Timing& timing) {
    auto& interface = require_interface<trtmc::IMonocularGeometry>(task, "IMonocularGeometry");
    const auto path = request.at("image_path").get<std::string>();
    std::optional<Image> cached;
    if (!timing.asset_loading_included)
        cached = read_image(path);
    auto invoke = [&]() {
        std::optional<Image> loaded;
        if (!cached)
            loaded = read_image(path);
        const auto& image = cached ? *cached : *loaded;
        return interface.estimate_geometry(image.pixels.data(), image.height, image.width);
    };
    std::optional<trtmc::GeometryResult> last;
    for (int index = 0; timing.warmup_call(index); ++index)
        last = invoke();
    Json observations = Json::array();
    for (int index = 0; timing.timed_call(index); ++index) {
        last.reset();
        const EngineGpuWindow engine_gpu;
        const auto started = Clock::now();
        auto result = invoke();
        const auto wall_ms = elapsed_ms(started);
        last.emplace(std::move(result));
        observations.push_back({{"runtime_e2e_wall_ms", wall_ms},
                                {"geometry_images", 1},
                                {"geometry_pixels", last->depth.size()}});
        engine_gpu.add_to(observations.back());
    }
    if (last->height <= 0 || last->width <= 0)
        throw std::runtime_error("monocular geometry returned invalid dimensions");
    const auto pixels = static_cast<std::size_t>(last->height) * last->width;
    if (last->points.size() != pixels * 3 || last->depth.size() != pixels ||
        last->mask.size() != pixels)
        throw std::runtime_error("monocular geometry returned inconsistent output shapes");
    const auto prefix = request.at("_artifact_prefix").get<std::string>();
    write_binary_artifact(prefix + ".points.f32", last->points.data(), last->points.size());
    write_binary_artifact(prefix + ".depth.f32", last->depth.data(), last->depth.size());
    write_binary_artifact(prefix + ".mask.u8", last->mask.data(), last->mask.size());
    Json intrinsics = Json::array();
    for (int row = 0; row < 3; ++row)
        intrinsics.push_back({last->intrinsics[row * 3], last->intrinsics[row * 3 + 1],
                              last->intrinsics[row * 3 + 2]});
    return {{"observations", std::move(observations)},
            {"output_summary",
             {{"geometry_images", 1},
              {"geometry_pixels", pixels},
              {"height", last->height},
              {"width", last->width},
              {"point_shape", {last->height, last->width, 3}},
              {"valid_pixels", std::count(last->mask.begin(), last->mask.end(), std::uint8_t{1})},
              {"normalized_intrinsics", std::move(intrinsics)},
              {"units", "meters"},
              {"camera_axes", {"right", "down", "forward"}},
              {"intrinsics_coordinates", "normalized_uv"},
              {"points_artifact", prefix + ".points.f32"},
              {"depth_artifact", prefix + ".depth.f32"},
              {"valid_mask_artifact", prefix + ".mask.u8"}}}};
}

Json run_segment(trtmc::ITask& task, const Json& request, const Timing& timing) {
    auto& interface = require_interface<trtmc::ISegmentation>(task, "ISegmentation");
    const Image image = read_image(request.at("image_path").get<std::string>());
    return measure(
        timing, [&]() { return interface.segment(image.pixels.data(), image.height, image.width); },
        [](const trtmc::SegmentResult& result) {
            return Json{{"segmented_images", 1},
                        {"num_masks", 1},
                        {"height", result.height},
                        {"width", result.width},
                        {"mask_pixels", result.mask.size()},
                        {"mask", result.mask}};
        });
}

Json run_segment_prompted(trtmc::ITask& task, const Json& request, const Timing& timing) {
    const Image image = read_image(request.at("image_path").get<std::string>());
    std::function<trtmc::PromptedSegmentationResult()> invoke;
    if (request.contains("prompt")) {
        auto& interface =
            require_interface<trtmc::ITextPromptedSegmentation>(task, "ITextPromptedSegmentation");
        const std::string prompt = request.at("prompt").get<std::string>();
        invoke = [&interface, &image, prompt]() {
            return interface.segment_prompted_text(image.pixels.data(), image.height, image.width,
                                                   prompt);
        };
    } else {
        auto& interface = require_interface<trtmc::IPointPromptedSegmentation>(
            task, "IPointPromptedSegmentation");
        const float x = optional_value<float>(request, "point_x", 0.5F);
        const float y = optional_value<float>(request, "point_y", 0.5F);
        const bool foreground = optional_value<bool>(request, "is_foreground", true);
        invoke = [&interface, &image, x, y, foreground]() {
            return interface.segment_prompted(image.pixels.data(), image.height, image.width, x, y,
                                              foreground);
        };
    }
    return measure(timing, invoke, [](const trtmc::PromptedSegmentationResult& result) {
        if (result.boxes.size() % 4U != 0U)
            throw std::runtime_error("prompted segmentation returned incomplete boxes");
        Json boxes = Json::array();
        for (std::size_t offset = 0; offset < result.boxes.size(); offset += 4U) {
            boxes.push_back({result.boxes[offset], result.boxes[offset + 1U],
                             result.boxes[offset + 2U], result.boxes[offset + 3U]});
        }
        return Json{
            {"segmented_images", 1},         {"generated_masks", result.num_masks},
            {"num_masks", result.num_masks}, {"height", result.height},
            {"width", result.width},         {"mask_pixels", result.masks.size()},
            {"masks", result.masks},         {"iou_scores", result.iou_scores},
            {"boxes", std::move(boxes)},     {"box_coordinates", "original_image_pixels_xyxy"}};
    });
}

Json run_classify(trtmc::ITask& task, const Json& request, const Timing& timing) {
    auto& interface = require_interface<trtmc::IImageClassification>(task, "IImageClassification");
    const Image image = read_image(request.at("image_path").get<std::string>());
    return measure(
        timing,
        [&]() { return interface.classify(image.pixels.data(), image.height, image.width); },
        [](const trtmc::ClassificationResult& result) {
            return Json{{"classified_images", 1},
                        {"top_class", result.top_class},
                        {"top_score", result.top_score}};
        });
}
Json run_detect(trtmc::ITask& task, const Json& request, const Timing& timing) {
    auto& interface = require_interface<trtmc::IObjectDetection>(task, "IObjectDetection");
    const Image image = read_image(request.at("image_path").get<std::string>());
    return measure(
        timing, [&]() { return interface.detect(image.pixels.data(), image.height, image.width); },
        [](const trtmc::ObjectDetectionResult& result) {
            Json boxes = Json::array(), scores = Json::array(), classes = Json::array();
            for (const auto& detection : result.boxes) {
                boxes.insert(boxes.end(),
                             {detection.x_min, detection.y_min, detection.x_max, detection.y_max});
                scores.push_back(detection.score);
                classes.push_back(detection.class_id);
            }
            return Json{{"detected_images", 1},
                        {"detections", result.boxes.size()},
                        {"image_height", result.image_height},
                        {"image_width", result.image_width},
                        {"boxes", std::move(boxes)},
                        {"scores", std::move(scores)},
                        {"class_ids", std::move(classes)},
                        {"shape", {result.boxes.size(), 4}},
                        {"coordinates", "xyxy"},
                        {"units", "pixels"}};
        });
}

Json run_extract_features(trtmc::ITask& task, const Json& request, const Timing& timing) {
    auto& interface =
        require_interface<trtmc::IImageFeatureExtractor>(task, "IImageFeatureExtractor");
    const Image image = read_image(request.at("image_path").get<std::string>());
    return measure(
        timing,
        [&]() {
            return interface.extract_image_features(image.pixels.data(), image.height, image.width);
        },
        [](const trtmc::ImageFeaturesResult& result) {
            return Json{{"processed_images", 1},
                        {"last_hidden_state", result.last_hidden_state},
                        {"last_hidden_state_shape", result.last_hidden_state_shape},
                        {"pooler_output", result.pooler_output},
                        {"pooler_output_shape", result.pooler_output_shape},
                        {"feature_elements",
                         result.last_hidden_state.size() + result.pooler_output.size()}};
        });
}

Json run_disparity(trtmc::ITask& task, const Json& request, const Timing& timing) {
    auto& interface = require_interface<trtmc::IStereoDisparity>(task, "IStereoDisparity");
    const Image left = read_image(request.at("left_image_path").get<std::string>());
    const Image right = read_image(request.at("right_image_path").get<std::string>());
    if (left.height != right.height || left.width != right.width)
        throw std::invalid_argument("stereo images must have identical dimensions");
    auto invoke = [&]() {
        return interface.estimate_disparity(left.pixels.data(), right.pixels.data(), left.height,
                                            left.width);
    };
    trtmc::StereoDisparityResult last;
    for (int index = 0; timing.warmup_call(index); ++index)
        last = invoke();
    Json observations = Json::array();
    for (int index = 0; timing.timed_call(index); ++index) {
        last = {};
        const EngineGpuWindow engine_gpu;
        const auto started = Clock::now();
        auto result = invoke();
        const auto wall_ms = elapsed_ms(started);
        last = std::move(result);
        observations.push_back({{"runtime_e2e_wall_ms", wall_ms},
                                {"stereo_pairs", 1},
                                {"disparity_pixels", last.disparity.size()}});
        engine_gpu.add_to(observations.back());
    }
    const std::string artifact = request.at("_artifact_path").get<std::string>();
    std::ofstream output(artifact, std::ios::binary);
    output.write(reinterpret_cast<const char*>(last.disparity.data()),
                 static_cast<std::streamsize>(last.disparity.size() * sizeof(float)));
    output.close();
    if (!output)
        throw std::runtime_error("cannot write disparity artifact " + artifact);
    return {{"observations", std::move(observations)},
            {"output_summary",
             {{"stereo_pairs", 1},
              {"disparity_pixels", last.disparity.size()},
              {"element_count", last.disparity.size()},
              {"height", last.height},
              {"width", last.width},
              {"disparity_artifact", artifact}}}};
}

Json run_rerank(trtmc::ITask& task, const Json& request, const Timing& timing) {
    auto& interface = require_interface<trtmc::IReranking>(task, "IReranking");
    const std::string query = request.at("query").get<std::string>();
    const auto documents = request.at("documents").get<std::vector<std::string>>();
    return measure(
        timing, [&]() { return interface.rerank_batch(query, documents); },
        [documents](const std::vector<float>& result) {
            return Json{{"documents", documents.size()}, {"scores", result}};
        });
}

Json run_decide(trtmc::ITask& task, const Json& request, const Timing& timing) {
    auto& interface = require_interface<trtmc::IStructuredDecision>(task, "IStructuredDecision");
    auto prepare = [&]() {
        trtmc::StructuredDecisionRequest value;
        value.document = request.at("document").get<std::string>();
        value.max_state_tokens = request.value("max_state_tokens", -1);
        auto load = [](const std::string& path) {
            const auto image = read_image(path);
            trtmc::ImageResult result;
            result.height = image.height;
            result.width = image.width;
            result.pixels.reserve(image.pixels.size());
            for (float pixel : image.pixels)
                result.pixels.push_back(std::nearbyint(pixel * 255.0F));
            return result;
        };
        for (const auto& path : request.value("image_paths", std::vector<std::string>{}))
            value.images.push_back(load(path));
        for (const auto& paths :
             request.value("video_frame_paths", std::vector<std::vector<std::string>>{})) {
            if (paths.empty())
                throw std::invalid_argument("video frames must not be empty");
            trtmc::ImageResult video;
            video.num_frames = 0;
            for (const auto& path : paths) {
                const auto frame = load(path);
                if (video.num_frames &&
                    (video.height != frame.height || video.width != frame.width))
                    throw std::invalid_argument("video frame dimensions must match");
                video.height = frame.height;
                video.width = frame.width;
                video.pixels.insert(video.pixels.end(), frame.pixels.begin(), frame.pixels.end());
                ++video.num_frames;
            }
            value.videos.push_back(std::move(video));
        }
        return value;
    };
    std::optional<trtmc::StructuredDecisionRequest> cached;
    if (!timing.asset_loading_included)
        cached = prepare();
    return measure(
        timing,
        [&]() {
            if (cached)
                return interface.decide(*cached);
            const auto value = prepare();
            return interface.decide(value);
        },
        [](const trtmc::StructuredDecisionResult& result) {
            Json scores = Json::array();
            std::size_t options = 0;
            for (const auto& score : result.scores) {
                options += score.option_ids.size();
                scores.push_back({{"question_id", score.question_id},
                                  {"option_ids", score.option_ids},
                                  {"logits", score.logits},
                                  {"probabilities", score.probabilities}});
            }
            return Json{{"questions", result.scores.size()},
                        {"options", options},
                        {"input_tokens", result.input_tokens},
                        {"scores", scores},
                        {"response", Json::parse(result.document)}};
        });
}

Json run_embedding(trtmc::ITask& task, const Json& request, const Timing& timing, bool pooled) {
    const std::string prompt = request.at("prompt").get<std::string>();
    std::function<trtmc::EmbeddingResult()> invoke;
    if (pooled) {
        auto& interface = require_interface<trtmc::IEmbedding>(task, "IEmbedding");
        invoke = [&interface, prompt]() { return interface.embed(prompt); };
    } else {
        auto& interface = require_interface<trtmc::IEncoding>(task, "IEncoding");
        invoke = [&interface, prompt]() { return interface.encode(prompt); };
    }
    return measure(timing, invoke, [pooled](const trtmc::EmbeddingResult& result) {
        return Json{{"embedding_vectors", 1},
                    {"embedding_elements", result.data.size()},
                    {"dim", result.dim},
                    {"values", result.data},
                    {"feature_kind", pooled ? "pooled" : "token"}};
    });
}

Json run_encode(trtmc::ITask& task, const Json& request, const Timing& timing) {
    return run_embedding(task, request, timing, false);
}

Json run_embed(trtmc::ITask& task, const Json& request, const Timing& timing) {
    return run_embedding(task, request, timing, true);
}

Json run_solve(trtmc::ITask& task, const Json& request, const Timing& timing) {
    auto& interface = require_interface<trtmc::ITimeSeriesForecast>(task, "ITimeSeriesForecast");
    const auto values = request.at("past_values").get<std::vector<float>>();
    auto mask = optional_value<std::vector<float>>(request, "observed_mask", {});
    if (mask.empty())
        mask.assign(values.size(), 1.0F);
    if (mask.size() != values.size())
        throw std::invalid_argument("observed_mask length must match past_values");
    const auto frequency = optional_value<std::int32_t>(request, "frequency", 0);
    return measure(
        timing,
        [&]() {
            return interface.forecast({trtmc::Span<const float>(values.data(), values.size()),
                                       trtmc::Span<const float>(mask.data(), mask.size()),
                                       frequency});
        },
        [](const trtmc::ForecastResult& result) {
            return Json{{"windows", 1},
                        {"forecast_elements", result.values.size()},
                        {"shape", result.shape},
                        {"values", result.values}};
        });
}

Json run_control(trtmc::ITask& task, const Json& request, const Timing& timing) {
    auto& interface = require_interface<trtmc::IRobotControl>(task, "IRobotControl");
    const std::string image_path = request.at("image_path").get<std::string>();
    const std::string state_path = request.at("state_path").get<std::string>();
    std::optional<Image> cached_image;
    std::optional<std::vector<float>> cached_state;
    if (!timing.asset_loading_included) {
        cached_image = read_image(image_path);
        cached_state = read_float32(state_path);
    }
    return measure(
        timing,
        [&]() {
            std::optional<Image> loaded_image;
            std::optional<std::vector<float>> loaded_state;
            if (!cached_image)
                loaded_image = read_image(image_path);
            if (!cached_state)
                loaded_state = read_float32(state_path);
            const Image& image = cached_image ? *cached_image : *loaded_image;
            const auto& state = cached_state ? *cached_state : *loaded_state;
            return interface.predict_action_chunk({{image.pixels.data(), image.pixels.size()},
                                                   image.height,
                                                   image.width,
                                                   3,
                                                   {state.data(), state.size()}});
        },
        [](const trtmc::RobotActionChunk& result) {
            return Json{{"action_steps", result.num_actions},
                        {"action_dim", result.action_dim},
                        {"action_values", result.actions.size()},
                        {"actions", result.actions},
                        {"within_training_bounds", result.within_training_bounds},
                        {"inference_ms", result.inference_ms}};
        });
}

// A bundle with the existing pose_hypothesis_refinement runtime (FoundationPose): the caller's
// crops (rendered and observed features, [N,H,W,6] float32 files) for each stage and iteration,
// served as the runtime asks for them; the poses it asks with are reported.
Json run_refine_pose_hypotheses(trtmc::ITask& task, const Json& request, const Timing& timing) {
    auto& refiner =
        require_interface<trtmc::IPoseHypothesisRefinement>(task, "IPoseHypothesisRefinement");
    static const std::unordered_set<std::string> known = {
        "candidate_poses_path", "hypothesis_count", "mesh_diameter_meters", "refinement_iterations",
        "crop_batches"};
    for (const auto& [name, value] : request.items())
        if (!known.count(name))
            throw std::invalid_argument("pose refinement does not accept '" + name + "'");
    const auto count = request.at("hypothesis_count").get<std::int32_t>();
    if (count <= 0)
        throw std::invalid_argument("hypothesis_count must be positive");
    struct Batch {
        trtmc::PoseCropStage stage;
        std::int32_t iteration;
        trtmc::PoseCropBatch crops;
    };
    auto read = [&]() {
        std::pair<std::vector<float>, std::vector<Batch>> inputs{
            read_float32(request.at("candidate_poses_path").get<std::string>()), {}};
        if (inputs.first.size() != static_cast<std::size_t>(count) * 16)
            throw std::invalid_argument("candidate poses must hold hypothesis_count 4x4 matrices");
        for (const auto& entry : request.at("crop_batches")) {
            const auto stage = entry.at("stage").get<std::string>();
            if (stage != "refinement" && stage != "scoring")
                throw std::invalid_argument("unknown crop stage");
            const auto shape = entry.at("shape").get<std::vector<std::int32_t>>();
            if (shape.size() != 4 || shape[0] != count || shape[1] <= 0 || shape[2] <= 0 ||
                shape[3] != 6)
                throw std::invalid_argument("crop shape must be [hypothesis_count,H,W,6]");
            Batch batch{stage == "refinement" ? trtmc::PoseCropStage::kRefinement
                                              : trtmc::PoseCropStage::kScoring,
                        entry.at("iteration").get<std::int32_t>(),
                        {read_float32(entry.at("rendered_path").get<std::string>()),
                         read_float32(entry.at("observed_path").get<std::string>()), shape[0],
                         shape[1], shape[2], shape[3]}};
            const auto values = static_cast<std::size_t>(shape[0]) * shape[1] * shape[2] * 6;
            if (batch.crops.rendered_features.size() != values ||
                batch.crops.observed_features.size() != values)
                throw std::invalid_argument("crop files do not match their shape");
            inputs.second.push_back(std::move(batch));
        }
        return inputs;
    };
    std::optional<decltype(read())> cached;
    if (!timing.asset_loading_included)
        cached = read();
    Json queries;
    return measure(
        timing,
        [&]() {
            std::optional<decltype(read())> loaded;
            if (!cached)
                loaded = read();
            const auto& inputs = cached ? *cached : *loaded;
            queries = Json::array();
            trtmc::PoseEstimationRequest input;
            input.candidate_poses = inputs.first;
            input.num_hypotheses = count;
            input.mesh_diameter = request.at("mesh_diameter_meters").get<float>();
            input.refinement_iterations = request.value("refinement_iterations", 1);
            input.use_tracked_pose = false;
            input.update_tracking_state = false;
            input.crop_provider = [&](const std::vector<float>& poses, trtmc::PoseCropStage stage,
                                      std::int32_t iteration) {
                queries.push_back(
                    {{"stage",
                      stage == trtmc::PoseCropStage::kRefinement ? "refinement" : "scoring"},
                     {"iteration", iteration},
                     {"poses", poses}});
                for (const auto& batch : inputs.second)
                    if (batch.stage == stage && batch.iteration == iteration)
                        return batch.crops;
                throw std::invalid_argument("no crops for the requested stage and iteration");
            };
            refiner.reset_pose_tracking();
            return refiner.estimate_pose_hypotheses(input);
        },
        [&](const trtmc::PoseEstimationResult& result) {
            return Json{{"refined_hypotheses", result.num_hypotheses},
                        {"refined_poses", result.refined_poses},
                        {"scores", result.scores},
                        {"best_index", result.best_index},
                        {"all_poses_rigid", result.all_poses_rigid},
                        {"refinement_ms", result.refinement_ms},
                        {"scoring_ms", result.scoring_ms},
                        {"crop_queries", queries}};
        });
}

// A bundle with the existing structure_prediction runtime (Boltz-2): the document is the bundle's
// embedded request or a family-prepared one; the structure and its metadata are written as files.
Json run_analyze_layout(trtmc::ITask& task, const Json& request, const Timing& timing) {
    auto& layout = require_interface<trtmc::IDocumentLayout>(task, "IDocumentLayout");
    const auto path = request.at("image_path").get<std::string>();
    std::optional<Image> cached;
    if (!timing.asset_loading_included)
        cached = read_image(path);
    return measure(
        timing,
        [&]() {
            std::optional<Image> loaded;
            if (!cached)
                loaded = read_image(path);
            const Image& image = cached ? *cached : *loaded;
            return layout.analyze_layout(image.pixels.data(), image.height, image.width);
        },
        [](const trtmc::DocumentLayoutResult& result) {
            Json boxes = Json::array(), scores = Json::array(), class_ids = Json::array();
            for (const auto& region : result.regions) {
                for (const float c :
                     {region.box.x_min, region.box.y_min, region.box.x_max, region.box.y_max})
                    boxes.push_back(c);
                scores.push_back(region.box.score);
                class_ids.push_back(region.box.class_id);
            }
            return Json{{"detected_images", 1},
                        {"detections", result.regions.size()},
                        {"boxes", std::move(boxes)},
                        {"scores", std::move(scores)},
                        {"class_ids", std::move(class_ids)},
                        {"coordinates", "xyxy"},
                        {"units", "pixels"},
                        {"image_height", result.image_height},
                        {"image_width", result.image_width}};
        });
}

Json run_encode_document_tokens(trtmc::ITask& task, const Json& request, const Timing& timing) {
    auto& encoder = require_interface<trtmc::IDocumentEncoding>(task, "IDocumentEncoding");
    trtmc::DocumentEncodingRequest req;
    req.token_ids = request.at("token_ids").get<std::vector<std::int32_t>>();
    const auto& raw_boxes = request.at("boxes");
    if (!raw_boxes.is_array() || raw_boxes.size() != req.token_ids.size())
        throw std::invalid_argument("document_encoding boxes must match token_ids length");
    req.boxes.reserve(raw_boxes.size());
    for (const auto& box : raw_boxes) {
        if (!box.is_array() || box.size() != 4)
            throw std::invalid_argument("document_encoding box must have 4 coordinates");
        req.boxes.push_back({box.at(0).get<float>(), box.at(1).get<float>(), box.at(2).get<float>(),
                             box.at(3).get<float>()});
    }
    if (request.contains("attention_mask"))
        req.attention_mask = request.at("attention_mask").get<std::vector<std::int32_t>>();
    if (request.contains("token_type_ids"))
        req.token_type_ids = request.at("token_type_ids").get<std::vector<std::int32_t>>();
    return measure(
        timing, [&]() { return encoder.encode(req); },
        [](const trtmc::DocumentEncodingResult& result) {
            return Json{{"encoded_documents", 1},
                        {"values", result.token_features},
                        {"pooled_features", result.pooled_features},
                        {"shape", {result.tokens, result.dim}}};
        });
}

Json run_codec_audio(trtmc::ITask& task, const Json& request, const Timing& timing) {
    auto& codec = require_interface<trtmc::IAudioCodec>(task, "IAudioCodec");
    const std::string path = request.at("audio_path").get<std::string>();
    const auto num_codebooks = optional_value<std::int32_t>(request, "num_codebooks", 0);
    std::optional<Audio> cached;
    if (!timing.asset_loading_included)
        cached = read_wav(path);
    auto write_audio = [prefix = request.at("_artifact_prefix").get<std::string>(),
                        iteration = std::uint64_t{0}](const trtmc::AudioResult& result) mutable {
        const auto out = prefix + "." + std::to_string(++iteration) + ".wav";
        trtmc::cli::io::write_wav(result, out);
        return std::filesystem::path(out).filename().string();
    };
    return measure(
        timing,
        [&]() {
            std::optional<Audio> loaded;
            if (!cached)
                loaded = read_wav(path);
            const Audio& audio = cached ? *cached : *loaded;
            trtmc::AudioCodecRequest req;
            req.samples = {audio.samples.data(), audio.samples.size()};
            req.sample_rate = audio.sample_rate;
            req.channels = 1;
            req.num_codebooks = num_codebooks;
            auto tokens = codec.encode(req);
            auto decoded = codec.decode(tokens);
            return std::tuple<trtmc::AudioResult, std::int32_t, std::int64_t, double>{
                std::move(decoded), tokens.codebooks, tokens.frames,
                static_cast<double>(audio.samples.size()) / audio.sample_rate};
        },
        [&](const auto& value) {
            const auto& [audio_out, codebooks, frames, input_seconds] = value;
            auto output = audio_observation(audio_out);
            output["input_audio_seconds"] = input_seconds;
            output["codebooks"] = codebooks;
            output["frames"] = frames;
            if (!audio_out.samples.empty() && audio_out.sample_rate > 0)
                output["audio_artifact"] = write_audio(audio_out);
            return output;
        });
}

Json run_classify_video(trtmc::ITask& task, const Json& request, const Timing& timing) {
    auto& cls = require_interface<trtmc::IVideoClassification>(task, "IVideoClassification");
    const auto load_frames = [&]() -> std::vector<Image> {
        std::vector<Image> frames;
        if (request.contains("frame_paths")) {
            for (const auto& entry : request.at("frame_paths"))
                frames.push_back(read_image(entry.get<std::string>()));
        } else {
            const auto path = request.at("image_path").get<std::string>();
            const auto count = request.value("num_frames", std::size_t{32});
            frames.push_back(read_image(path));
            frames.resize(count, frames.front());
        }
        return frames;
    };
    std::optional<std::vector<Image>> cached;
    if (!timing.asset_loading_included)
        cached = load_frames();
    return measure(
        timing,
        [&]() {
            std::optional<std::vector<Image>> loaded;
            if (!cached)
                loaded = load_frames();
            const auto& frames = cached ? *cached : *loaded;
            trtmc::VideoClassificationRequest req;
            req.frames.reserve(frames.size());
            for (const auto& frame : frames)
                req.frames.push_back({frame.pixels.data(), frame.pixels.size(), frame.height,
                                      frame.width, trtmc::VideoFrameFormat::kRgbFloat32});
            return cls.classify(req);
        },
        [](const trtmc::ClassificationResult& result) {
            return Json{{"classified_videos", 1},
                        {"top_class", result.top_class},
                        {"top_score", result.top_score},
                        {"logits", result.logits}};
        });
}

Json run_speech_session(trtmc::ITask& task, const Json& request, const Timing& timing) {
    auto& provider =
        require_interface<trtmc::ISpeechSessionProvider>(task, "ISpeechSessionProvider");
    const std::string path = request.at("audio_path").get<std::string>();
    std::optional<Audio> cached;
    if (!timing.asset_loading_included)
        cached = read_wav(path);
    auto write_audio = [prefix = request.at("_artifact_prefix").get<std::string>(),
                        iteration = std::uint64_t{0}](const trtmc::AudioResult& result) mutable {
        const auto out = prefix + "." + std::to_string(++iteration) + ".wav";
        trtmc::cli::io::write_wav(result, out);
        return std::filesystem::path(out).filename().string();
    };
    return measure(
        timing,
        [&]() {
            std::optional<Audio> loaded;
            if (!cached)
                loaded = read_wav(path);
            const Audio& audio = cached ? *cached : *loaded;
            trtmc::SpeechSessionConfig config;
            config.input_sample_rate = audio.sample_rate;
            config.seed = optional_value<std::int32_t>(request, "seed", 0);
            config.finish_tail_frames = optional_value<std::int32_t>(request, "tail_frames", -1);
            auto session = provider.create_speech_session(config);
            session->append_audio(audio.samples.data(),
                                  static_cast<std::int32_t>(audio.samples.size()));
            session->finish_input();
            trtmc::AudioResult output;
            std::string agent_text;
            for (int poll = 0; poll < 10000; ++poll) {
                const auto events = session->wait_events(60000);
                if (events.empty())
                    break;
                bool done = false;
                for (const auto& event : events) {
                    if (event.kind == trtmc::SpeechSessionEventKind::kAgentAudio) {
                        if (event.sample_rate > 0)
                            output.sample_rate = event.sample_rate;
                        output.samples.insert(output.samples.end(), event.audio_samples.begin(),
                                              event.audio_samples.end());
                    } else if (event.kind == trtmc::SpeechSessionEventKind::kAgentText) {
                        agent_text += event.text;
                    } else if (event.kind == trtmc::SpeechSessionEventKind::kTurnFinished ||
                               event.kind == trtmc::SpeechSessionEventKind::kCancelled) {
                        done = true;
                    } else if (event.kind == trtmc::SpeechSessionEventKind::kError) {
                        throw std::runtime_error("speech session error: " + event.text);
                    }
                }
                if (done)
                    break;
            }
            return std::tuple<trtmc::AudioResult, std::string, double>{
                std::move(output), std::move(agent_text),
                static_cast<double>(audio.samples.size()) / audio.sample_rate};
        },
        [&](const auto& value) {
            const auto& [audio_out, text_out, input_seconds] = value;
            auto output = audio_observation(audio_out);
            output["input_audio_seconds"] = input_seconds;
            output["text"] = text_out;
            if (!audio_out.samples.empty() && audio_out.sample_rate > 0)
                output["audio_artifact"] = write_audio(audio_out);
            return output;
        });
}

// A runtime may allow only one video session per loaded Task (SAM2 moves its engines into it).
// Each segment() call takes a whole clip, so the calls share one session: the worker Session
// keeps it, opened before the first call, for every request on this Task.
Json run_segment_video(trtmc::ITask& task,
                       std::unique_ptr<trtmc::IVideoSegmentationSession>& session,
                       const Json& request, const Timing& timing) {
    auto& seg = require_interface<trtmc::IVideoSegmentation>(task, "IVideoSegmentation");
    const std::string prompt = optional_value<std::string>(request, "prompt", "");
    const auto load_frames = [&]() -> std::vector<Image> {
        std::vector<Image> frames;
        if (request.contains("frame_paths")) {
            for (const auto& entry : request.at("frame_paths"))
                frames.push_back(read_image(entry.get<std::string>()));
        } else {
            const auto path = request.at("image_path").get<std::string>();
            const auto count = request.value("num_frames", std::size_t{2});
            frames.push_back(read_image(path));
            frames.resize(count, frames.front());
        }
        return frames;
    };
    std::optional<std::vector<Image>> cached;
    if (!timing.asset_loading_included)
        cached = load_frames();
    if (!session) {
        session = seg.create_video_segmentation_session();
        if (!session)
            throw std::runtime_error("the Task did not create a video segmentation session");
    }
    return measure(
        timing,
        [&]() {
            std::optional<std::vector<Image>> loaded;
            if (!cached)
                loaded = load_frames();
            const auto& frames = cached ? *cached : *loaded;
            trtmc::VideoSegmentationRequest seg_req;
            seg_req.text_prompt = prompt;
            seg_req.frames.reserve(frames.size());
            for (const auto& frame : frames)
                seg_req.frames.push_back({frame.pixels.data(), frame.pixels.size(), frame.height,
                                          frame.width, trtmc::VideoFrameFormat::kRgbFloat32});
            return session->segment(seg_req);
        },
        [](const trtmc::VideoSegmentationResult& result) {
            std::size_t total_objects = 0;
            for (const auto& frame : result.frames)
                total_objects += static_cast<std::size_t>(std::max(frame.num_objects, 0));
            return Json{{"segmented_videos", 1},
                        {"segmented_frames", result.frames.size()},
                        {"tracked_objects", total_objects}};
        });
}

Json run_predict_structure(trtmc::ITask& task, const Json& request, const Timing& timing) {
    auto& predictor = require_interface<trtmc::IStructurePrediction>(task, "IStructurePrediction");
    static const std::unordered_set<std::string> known = {
        "document_path",     "source_path", "recycling_steps", "sampling_steps",
        "diffusion_samples", "seed",        "_artifact_prefix"};
    for (const auto& [name, value] : request.items())
        if (!known.count(name))
            throw std::invalid_argument("structure prediction does not accept '" + name + "'");
    const auto path = request.at("document_path").get<std::string>();
    trtmc::StructurePredictionRequest input;
    input.source_path = request.value("source_path", path);
    input.config.recycling_steps = request.value("recycling_steps", input.config.recycling_steps);
    input.config.sampling_steps = request.value("sampling_steps", input.config.sampling_steps);
    input.config.diffusion_samples =
        request.value("diffusion_samples", input.config.diffusion_samples);
    input.config.seed = request.value("seed", input.config.seed);
    auto read = [&]() {
        std::ifstream stream(path, std::ios::binary);
        if (!stream)
            throw std::runtime_error("cannot read structure request " + path);
        return std::string{std::istreambuf_iterator<char>(stream),
                           std::istreambuf_iterator<char>()};
    };
    if (!timing.asset_loading_included)
        input.document = read();
    const auto prefix = request.at("_artifact_prefix").get<std::string>();
    return measure(
        timing,
        [&]() {
            if (!timing.asset_loading_included)
                return predictor.predict_structure(input);
            auto loaded = input;
            loaded.document = read();
            return predictor.predict_structure(loaded);
        },
        [&](const trtmc::StructurePredictionResult& result) {
            const bool pdb = result.format == trtmc::StructureFormat::kPdb;
            const auto structure_path = prefix + (pdb ? ".pdb" : ".cif");
            const auto metadata_path = prefix + ".metadata.json";
            write_binary_artifact(structure_path, result.structure.data(), result.structure.size());
            write_binary_artifact(metadata_path, result.metadata_json.data(),
                                  result.metadata_json.size());
            const auto& confidence = result.confidence;
            return Json{{"structures", 1},
                        {"structure_bytes", result.structure.size()},
                        {"format", pdb ? "pdb" : "mmcif"},
                        {"structure_artifact", structure_path},
                        {"metadata_artifact", metadata_path},
                        {"confidence",
                         {{"confidence_score", confidence.confidence_score},
                          {"ptm", confidence.ptm},
                          {"iptm", confidence.iptm},
                          {"complex_plddt", confidence.complex_plddt},
                          {"complex_iplddt", confidence.complex_iplddt},
                          {"plddt", confidence.plddt}}}};
        });
}

Json run_generate_audio_diffusion(trtmc::IAudioDiffusionGeneration& interface, const Json& request,
                                  const Timing& timing) {
    trtmc::AudioDiffusionConfig config;
    config.num_steps = optional_value<std::int32_t>(request, "num_steps", 0);
    config.duration_seconds = optional_value<float>(request, "duration_seconds", 0.0F);
    config.guidance_scale = optional_value<float>(request, "guidance_scale", -1.0F);
    config.seed = optional_value<std::int32_t>(request, "seed", -1);
    config.negative_prompt = optional_value<std::string>(request, "negative_prompt", "");
    if (request.contains("initial_latents_path"))
        config.initial_latents =
            read_float32(request.at("initial_latents_path").get<std::string>());
    const std::string prompt = request.at("prompt").get<std::string>();
    auto write_audio = [prefix = request.at("_artifact_prefix").get<std::string>(),
                        iteration = std::uint64_t{0}](const trtmc::AudioResult& result) mutable {
        const auto path = prefix + "." + std::to_string(++iteration) + ".wav";
        trtmc::cli::io::write_wav(result, path);
        return std::filesystem::path(path).filename().string();
    };
    return measure(
        timing, [&]() { return interface.generate_audio(prompt, config); },
        [&](const trtmc::AudioResult& result) {
            auto output = audio_observation(result);
            output["audio_artifact"] = write_audio(result);
            return output;
        });
}

// Text-to-audio generation, autoregressive or diffusion, whichever the loaded Task implements.
Json run_legacy_generate_audio(trtmc::ITask& task, const Json& request, const Timing& timing) {
    if (auto* diffusion = dynamic_cast<trtmc::IAudioDiffusionGeneration*>(&task))
        return run_generate_audio_diffusion(*diffusion, request, timing);
    return run_generate_audio(task, request, timing);
}

Json run_extract_audio_features(trtmc::ITask& task, const Json& request, const Timing& timing) {
    auto& interface =
        require_interface<trtmc::IAudioFeatureExtractor>(task, "IAudioFeatureExtractor");
    const std::string path = request.at("audio_path").get<std::string>();
    const auto load = [&]() {
        return trtmc::cli::io::read_wav_interleaved(path, std::numeric_limits<std::uint64_t>::max(),
                                                    interface.max_input_samples());
    };
    std::optional<trtmc::cli::io::LoadedAudio> cached;
    if (!timing.asset_loading_included)
        cached = load();
    return measure(
        timing,
        [&]() {
            std::optional<trtmc::cli::io::LoadedAudio> loaded;
            if (!cached)
                loaded = load();
            const auto& audio = cached ? *cached : *loaded;
            const double seconds = static_cast<double>(audio.samples.size()) /
                                   std::max(audio.channels, 1) / audio.sample_rate;
            return std::pair<trtmc::AudioFeatureResult, double>{
                interface.extract({{audio.samples.data(), audio.samples.size()},
                                   audio.sample_rate,
                                   audio.channels}),
                seconds};
        },
        [](const auto& value) {
            const auto& result = value.first;
            return Json{{"input_audio_seconds", value.second},
                        {"feature_frames", result.frames},
                        {"feature_elements", result.features.size()},
                        {"frames", result.frames},
                        {"dim", result.dim},
                        {"sample_rate", result.sample_rate},
                        {"hop_length", result.hop_length},
                        {"features", result.features}};
        });
}

Json run_embed_audio_video(trtmc::ITask& task, const Json& request, const Timing& timing) {
    auto& interface =
        require_interface<trtmc::IAudioVideoTextEmbedding>(task, "IAudioVideoTextEmbedding");
    const auto observe = [](const trtmc::EmbeddingResult& result) {
        return Json{{"embedding_vectors", 1},
                    {"embedding_elements", result.data.size()},
                    {"dim", result.dim},
                    {"values", result.data}};
    };
    const bool text_mode = request.contains("text");
    if (text_mode == request.contains("audio_path"))
        throw std::invalid_argument("embed_audio_video requires text or audio_path with frames");
    if (text_mode) {
        const std::string text = request.at("text").get<std::string>();
        return measure(timing, [&]() { return interface.embed_text(text); }, observe);
    }
    const auto& frame_paths = request.at("frame_paths");
    if (!frame_paths.is_array() || frame_paths.empty())
        throw std::invalid_argument("embed_audio_video requires nonempty frame_paths");
    const auto profile = interface.audio_profile();
    struct Media {
        trtmc::cli::io::LoadedAudio audio;
        std::vector<Image> images;
    };
    const auto load = [&]() {
        Media media{trtmc::cli::io::read_wav_interleaved(
                        request.at("audio_path").get<std::string>(),
                        std::numeric_limits<std::uint64_t>::max(), profile.sample_count),
                    {}};
        if (media.audio.channels != 1)
            throw std::invalid_argument("embed_audio_video requires mono audio");
        for (const auto& entry : frame_paths)
            media.images.push_back(read_image(entry.get<std::string>()));
        return media;
    };
    std::optional<Media> cached;
    if (!timing.asset_loading_included)
        cached = load();
    return measure(
        timing,
        [&]() {
            std::optional<Media> loaded;
            if (!cached)
                loaded = load();
            const auto& media = cached ? *cached : *loaded;
            std::vector<trtmc::VideoFrameView> frames;
            frames.reserve(media.images.size());
            for (const auto& image : media.images)
                frames.push_back({image.pixels.data(), image.pixels.size(), image.height,
                                  image.width, trtmc::VideoFrameFormat::kRgbFloat32});
            return interface.embed_audio_video(
                {media.audio.samples.data(), media.audio.samples.size()}, media.audio.sample_rate,
                {frames.data(), frames.size()});
        },
        observe);
}

Json run_conditional_forecast(trtmc::IConditionalTimeSeriesForecast& interface, const Json& request,
                              const Timing& timing) {
    const auto values = request.at("past_values").get<std::vector<float>>();
    const auto mask = optional_value<std::vector<float>>(request, "observed_mask", {});
    if (values.empty() || (!mask.empty() && mask.size() != values.size()))
        throw std::invalid_argument("observed_mask length must match past_values");
    const auto real = optional_value<std::vector<float>>(request, "static_real_features", {});
    const auto categorical =
        optional_value<std::vector<std::int32_t>>(request, "static_categorical_features", {});
    std::vector<float> past, future;
    const auto matrix = [&](const char* name, std::vector<float>& data) {
        const auto& rows = request.at(name);
        if (!rows.is_array() || rows.empty() || !rows.at(0).is_array() || rows.at(0).empty())
            throw std::invalid_argument(std::string(name) + " must be a nonempty matrix");
        const auto columns = rows.at(0).size();
        for (const auto& row : rows) {
            if (!row.is_array() || row.size() != columns)
                throw std::invalid_argument(std::string(name) + " must be rectangular");
            for (const auto& value : row)
                data.push_back(value.get<float>());
        }
        return trtmc::ForecastFeatureMatrix{{data.data(), data.size()},
                                            static_cast<std::int32_t>(rows.size()),
                                            static_cast<std::int32_t>(columns)};
    };
    const auto past_matrix = matrix("past_time_features", past);
    const auto future_matrix = matrix("future_time_features", future);
    const trtmc::ConditionalForecastRequest input{{values.data(), values.size()},
                                                  {mask.data(), mask.size()},
                                                  past_matrix,
                                                  future_matrix,
                                                  {categorical.data(), categorical.size()},
                                                  {real.data(), real.size()}};
    return measure(
        timing, [&]() { return interface.forecast(input); },
        [](const trtmc::ForecastResult& result) {
            return Json{{"windows", 1},
                        {"forecast_elements", result.values.size()},
                        {"shape", result.shape},
                        {"values", result.values}};
        });
}

// Forecast a series, with time and static covariates when the loaded Task is conditioned on them.
Json run_legacy_solve(trtmc::ITask& task, const Json& request, const Timing& timing) {
    if (auto* conditional = dynamic_cast<trtmc::IConditionalTimeSeriesForecast*>(&task))
        return run_conditional_forecast(*conditional, request, timing);
    return run_solve(task, request, timing);
}

Json run_detect_keypoints(trtmc::ITask& task, const Json& request, const Timing& timing) {
    auto& interface = require_interface<trtmc::IKeypointDetection>(task, "IKeypointDetection");
    const std::string path = request.at("image_path").get<std::string>();
    std::vector<std::array<float, 4>> regions;
    if (request.contains("regions"))
        regions = request.at("regions").get<std::vector<std::array<float, 4>>>();
    std::optional<Image> cached;
    if (!timing.asset_loading_included)
        cached = read_image(path);
    return measure(
        timing,
        [&]() {
            std::optional<Image> loaded;
            if (!cached)
                loaded = read_image(path);
            const Image& image = cached ? *cached : *loaded;
            trtmc::KeypointDetectionRequest input;
            input.pixels = {image.pixels.data(), image.pixels.size()};
            input.height = image.height;
            input.width = image.width;
            input.regions = regions;
            return interface.detect_keypoints(input);
        },
        [](const trtmc::KeypointDetectionResult& result) {
            std::size_t keypoints = 0;
            auto instances = Json::array();
            for (const auto& instance : result.instances) {
                auto points = Json::array();
                for (const auto& point : instance.keypoints) {
                    if (!std::isfinite(point.x) || !std::isfinite(point.y) ||
                        !std::isfinite(point.score))
                        throw std::runtime_error("benchmark output contains a non-finite value");
                    points.push_back({{"x", point.x},
                                      {"y", point.y},
                                      {"score", point.score},
                                      {"label", point.label}});
                }
                keypoints += instance.keypoints.size();
                instances.push_back({{"box", instance.box}, {"keypoints", std::move(points)}});
            }
            return Json{{"detected_images", 1},
                        {"keypoints", keypoints},
                        {"height", result.height},
                        {"width", result.width},
                        {"instances", std::move(instances)}};
        });
}

Json run_embed_multi_vector(trtmc::ITask& task, const Json& request, const Timing& timing) {
    auto& interface =
        require_interface<trtmc::IMultiVectorRetrieval>(task, "IMultiVectorRetrieval");
    const auto observe = [](const trtmc::MultiVectorEmbeddingResult& result) {
        if (result.num_vectors <= 0 || result.dim <= 0 ||
            static_cast<std::uint64_t>(result.num_vectors) * result.dim != result.data.size())
            throw std::runtime_error("retrieval returned invalid embedding geometry");
        return Json{{"embedding_vectors", result.num_vectors},
                    {"embedding_elements", result.data.size()},
                    {"num_vectors", result.num_vectors},
                    {"dim", result.dim},
                    {"values", result.data}};
    };
    if (request.contains("query") == request.contains("image_path"))
        throw std::invalid_argument(
            "embed_multi_vector requires exactly one of query or image_path");
    if (request.contains("query")) {
        const std::string query = request.at("query").get<std::string>();
        return measure(timing, [&]() { return interface.embed_query(query); }, observe);
    }
    const std::string path = request.at("image_path").get<std::string>();
    const auto [height, width] = interface.document_image_shape();
    const auto load = [&, height = height, width = width]() {
        auto image = trtmc::cli::io::read_image(path, height, width);
        if (image.empty())
            throw std::runtime_error("cannot read image " + path);
        return image;
    };
    std::optional<Image> cached;
    if (!timing.asset_loading_included)
        cached = load();
    return measure(
        timing,
        [&]() {
            std::optional<Image> loaded;
            if (!cached)
                loaded = load();
            const Image& image = cached ? *cached : *loaded;
            return interface.embed_document({image.pixels.data(), image.pixels.size()},
                                            image.height, image.width);
        },
        observe);
}

bool is_noop_implicit_text_control(std::string_view name, const Json& value) {
    // Strictly neutral greedy/non-thinking workload controls (matching dataset_benchmark.cpp).
    // Any non-default value (e.g. temperature=0.7, top_k=40, enable_thinking=true) or explicit
    // chat-template choice is never treated as a no-op and is rejected by the Task contract.
    if (name == "enable_thinking")
        return value.is_boolean() && !value.get<bool>();
    if (value.is_boolean())
        return false;
    if (name == "temperature" || name == "min_p")
        return value.is_number() && value.get<double>() == 0.0;
    if (name == "top_k")
        return value.is_number_integer() && value.get<std::int64_t>() == 1;
    if (name == "top_p" || name == "repetition_penalty")
        return value.is_number() && value.get<double>() == 1.0;
    return false;
}

trtmc::Config sdk_config(const Json& request, const std::vector<trtmc::ConfigField>& fields,
                         std::initializer_list<std::string_view> input_names,
                         bool allow_noop_text_controls = false) {
    trtmc::Config config;
    auto add = [&](const std::string& name, const Json& value, bool allow_noop_implicit) {
        const auto field = std::find_if(fields.begin(), fields.end(),
                                        [&](const auto& field) { return field.name == name; });
        if (field == fields.end()) {
            if (allow_noop_implicit && is_noop_implicit_text_control(name, value))
                return;
            throw std::invalid_argument("selected Task does not declare config '" + name + "'");
        }
        if (field->kind == trtmc::ConfigKind::String && !value.is_string())
            throw std::invalid_argument("config '" + name + "' must be a string");
        config.add(name, trtmc::app::parse_config_value(
                             value.is_string() && field->kind == trtmc::ConfigKind::String
                                 ? value.get<std::string>()
                                 : value.dump(),
                             *field));
    };
    for (const auto& [name, value] : request.items()) {
        if (std::find(input_names.begin(), input_names.end(), name) != input_names.end())
            continue;
        if (name == "config") {
            if (!value.is_object())
                throw std::invalid_argument("config must be an object");
            for (const auto& [key, item] : value.items())
                add(key, item, /*allow_noop_implicit=*/false);
        } else
            add(name, value, allow_noop_text_controls);
    }
    return config; // No model defaults; conflicting flat/nested keys stay duplicated.
}

Json transcript_observation(const trtmc::TextResultView& result) {
    Json tokens = Json::array(), segments = Json::array();
    for (auto id : result.token_ids)
        tokens.push_back(id);
    for (const auto& segment : result.segments) {
        Json ids = Json::array();
        for (auto id : segment.token_ids)
            ids.push_back(id);
        segments.push_back({{"start_seconds", segment.start_seconds},
                            {"end_seconds", segment.end_seconds},
                            {"text", std::string(segment.text)},
                            {"token_ids", std::move(ids)}});
    }
    return {{"output_tokens", result.token_ids.size()},
            {"token_ids", std::move(tokens)},
            {"segments", std::move(segments)},
            {"text", std::string(result.text)},
            {"setup_ms", result.setup_ms},
            {"prefill_ms", result.prefill_ms},
            {"decode_ms", result.decode_ms}};
}

Json text_observation(const trtmc::TextContinuationResult& result) {
    return transcript_observation({result.text(), result.token_ids(), result.setup_ms(),
                                   result.prefill_ms(), result.decode_ms(), result.segments()});
}

std::optional<std::string> language_input(const Json& request, const char* name) {
    if (!request.contains(name))
        return {};
    const auto& value = request.at(name);
    if (!value.is_string() || value.get_ref<const std::string&>().empty())
        throw std::invalid_argument(std::string(name) + " must be a non-empty string");
    return value.get<std::string>();
}

void check_streaming_input(const Json& request, bool expected) {
    if (request.contains("streaming") &&
        (!request.at("streaming").is_boolean() || request.at("streaming").get<bool>() != expected))
        throw std::invalid_argument("streaming must agree with the selected semantic Task");
}

trtmc::AudioView audio_view(const trtmc::cli::io::LoadedAudio& audio) {
    return {{audio.samples.data(), audio.samples.size()},
            static_cast<std::uint32_t>(audio.sample_rate),
            static_cast<std::uint32_t>(audio.channels)};
}

struct AudioInputSummary {
    std::size_t samples;
    std::uint32_t sample_rate, channels;
    void add_to(Json& value) const {
        value["input_samples"] = samples;
        value["input_frames"] = samples / channels;
        value["input_channels"] = channels;
        value["input_sample_rate"] = sample_rate;
        value["input_audio_seconds"] = static_cast<double>(samples) / channels / sample_rate;
    }
};
AudioInputSummary input_summary(const trtmc::cli::io::LoadedAudio& audio) {
    return {audio.samples.size(), static_cast<std::uint32_t>(audio.sample_rate),
            static_cast<std::uint32_t>(audio.channels)};
}

template <class Task>
Task task_for_operation(const trtmc::Model& model, std::string_view selected) {
    if (selected != Task::kTask)
        throw std::invalid_argument("operation cannot execute selected Task '" +
                                    std::string(selected) + "'");
    return model.task<Task>();
}

Json run_streaming_transcribe(const trtmc::Model& model, const Json& request, const Timing& timing,
                              const std::string& task_id) {
    check_streaming_input(request, true);
    if (request.contains("target_language"))
        throw std::invalid_argument("streaming speech translation is not implemented");
    const auto language = language_input(request, "language");
    const auto task = task_for_operation<trtmc::StreamingSpeechTranscription>(model, task_id);
    const auto config = sdk_config(request, task.config_fields(),
                                   {"audio_path", "language", "streaming", "chunk_ms"});
    const auto path = request.at("audio_path").get<std::string>();
    std::uint64_t chunk_ms = 160;
    if (request.contains("chunk_ms")) {
        const auto& value = request.at("chunk_ms");
        if (!value.is_number_integer() ||
            (!value.is_number_unsigned() && value.get<std::int64_t>() <= 0) ||
            value.get<std::uint64_t>() == 0)
            throw std::invalid_argument("chunk_ms must be a positive integer");
        chunk_ms = value.get<std::uint64_t>();
    }
    std::optional<trtmc::cli::io::LoadedAudio> cached;
    if (!timing.asset_loading_included)
        cached = trtmc::cli::io::read_wav_interleaved(path);
    return measure(
        timing,
        [&]() {
            std::optional<trtmc::cli::io::LoadedAudio> loaded;
            if (!cached)
                loaded = trtmc::cli::io::read_wav_interleaved(path);
            const auto& audio = cached ? *cached : *loaded;
            const auto rate = static_cast<std::uint32_t>(audio.sample_rate);
            const auto channels = static_cast<std::uint32_t>(audio.channels);
            if (chunk_ms > std::numeric_limits<std::uint64_t>::max() / rate)
                throw std::invalid_argument("chunk_ms overflows frame count");
            const auto frames = std::max<std::uint64_t>(1, rate * chunk_ms / 1000);
            if (frames > std::numeric_limits<std::size_t>::max() / channels)
                throw std::invalid_argument("chunk_ms overflows interleaved sample count");
            const auto chunk = static_cast<std::size_t>(frames * channels);
            auto stream = task.create({{rate, channels}, language}, config);
            std::optional<trtmc::SpeechTranscriptUpdate> result;
            std::optional<double> first_partial;
            const auto started = Clock::now(); // Same boundary as the existing stream benchmark.
            for (std::size_t offset = 0; offset < audio.samples.size();) {
                const auto count = std::min(chunk, audio.samples.size() - offset);
                result = stream.accept_audio({audio.samples.data() + offset, count},
                                             offset + count == audio.samples.size());
                offset += count;
                if (!first_partial && !result->transcript().text.empty())
                    first_partial = elapsed_ms(started);
            }
            if (!result || !result->is_final())
                result = stream.finish();
            if (!result->is_final())
                throw std::runtime_error("transcription stream did not finish its input epoch");
            // A fresh stream per invocation; its release is inside the measured call.
            stream.close();
            return std::make_tuple(std::move(*result), input_summary(audio),
                                   first_partial.value_or(0));
        },
        [](const auto& value) {
            const auto& update = std::get<0>(value);
            Json observation = transcript_observation(update.transcript());
            std::get<1>(value).add_to(observation);
            observation["first_partial_ms"] = std::get<2>(value);
            observation["is_final"] = update.is_final();
            observation["chunk_index"] = update.chunk_index();
            observation["accepted_samples"] = update.accepted_samples();
            return observation;
        });
}

Json run_batch_transcribe(const trtmc::Model& model, const Json& request, const Timing& timing,
                          const std::string& task_id) {
    if (!request.is_object() || request.size() != 1 || !request.contains("items") ||
        !request.at("items").is_array() || request.at("items").empty())
        throw std::invalid_argument("batch speech requires only a nonempty items array");
    const auto primary = task_id;
    const auto& items = request.at("items");
    struct Item {
        std::string path;
        std::optional<std::string> source, target;
        bool translation;
    };
    std::vector<Item> prepared;
    for (const auto& item : items) {
        bool translation = primary == trtmc::BatchSpeechTranslation::kTask;
        if (primary == trtmc::MixedBatchSpeechToText::kTask) {
            const auto kind = item.at("kind").get<std::string>();
            if (kind != "transcription" && kind != "translation")
                throw std::invalid_argument(
                    "mixed speech kind must be transcription or translation");
            translation = kind == "translation";
        } else if (item.contains("kind"))
            throw std::invalid_argument("kind is only accepted by mixed batch speech");
        if (!translation && item.contains("target_language"))
            throw std::invalid_argument("target_language requires a translation item");
        prepared.push_back({item.at("audio_path").get<std::string>(),
                            language_input(item, "source_language"),
                            language_input(item, "target_language"), translation});
    }
    auto read = [&]() {
        std::vector<trtmc::cli::io::LoadedAudio> loaded;
        loaded.reserve(prepared.size());
        for (const auto& item : prepared)
            loaded.push_back(trtmc::cli::io::read_wav_interleaved(item.path));
        return loaded;
    };
    auto batch = [&](const auto& task, auto prototype, auto make_input) {
        const auto fields = task.config_fields();
        std::vector<trtmc::Config> configs;
        for (const auto& item : items)
            configs.push_back(sdk_config(
                item, fields, {"audio_path", "source_language", "target_language", "kind"}));
        std::optional<std::vector<trtmc::cli::io::LoadedAudio>> cached;
        if (!timing.asset_loading_included)
            cached = read();
        return measure(
            timing,
            [&]() {
                std::optional<std::vector<trtmc::cli::io::LoadedAudio>> loaded;
                if (!cached)
                    loaded = read();
                const auto& audio = cached ? *cached : *loaded;
                auto input = prototype;
                std::vector<AudioInputSummary> summaries;
                for (std::size_t i = 0; i < audio.size(); ++i) {
                    input.items.push_back(
                        {make_input(audio_view(audio[i]), prepared[i]), configs[i]});
                    summaries.push_back(input_summary(audio[i]));
                }
                return std::make_pair(task.run(input), std::move(summaries));
            },
            [&](const auto& value) {
                if (value.first.size() != value.second.size())
                    throw std::runtime_error("batch speech result count differs from input count");
                Json outputs = Json::array();
                double seconds = 0;
                std::uint64_t tokens = 0;
                for (std::size_t i = 0; i < value.first.size(); ++i) {
                    auto item = transcript_observation(value.first[i]);
                    value.second[i].add_to(item);
                    item["kind"] = prepared[i].translation ? "translation" : "transcription";
                    seconds += item.at("input_audio_seconds").template get<double>();
                    tokens += item.at("output_tokens").template get<std::uint64_t>();
                    outputs.push_back(std::move(item));
                }
                return Json{{"transcribed_items", outputs.size()},
                            {"input_audio_seconds", seconds},
                            {"output_tokens", tokens},
                            {"items", std::move(outputs)}};
            });
    };
    if (primary == trtmc::BatchSpeechTranscription::kTask)
        return batch(task_for_operation<trtmc::BatchSpeechTranscription>(model, task_id),
                     trtmc::BatchSpeechTranscriptionRequest{}, [](auto audio, const auto& item) {
                         return trtmc::SpeechTranscriptionRequest{audio, item.source};
                     });
    if (primary == trtmc::BatchSpeechTranslation::kTask)
        return batch(task_for_operation<trtmc::BatchSpeechTranslation>(model, task_id),
                     trtmc::BatchSpeechTranslationRequest{}, [](auto audio, const auto& item) {
                         return trtmc::SpeechTranslationRequest{audio, item.target, item.source};
                     });
    return batch(task_for_operation<trtmc::MixedBatchSpeechToText>(model, task_id),
                 trtmc::MixedBatchSpeechToTextRequest{},
                 [](auto audio, const auto& item) -> trtmc::MixedSpeechTextRequest {
                     if (item.translation)
                         return trtmc::SpeechTranslationRequest{audio, item.target, item.source};
                     return trtmc::SpeechTranscriptionRequest{audio, item.source};
                 });
}

Json run_transcribe(const trtmc::Model& model, const Json& request, const Timing& timing,
                    const std::string& task_id) {
    const auto primary = task_id;
    if (primary == trtmc::BatchSpeechTranscription::kTask ||
        primary == trtmc::BatchSpeechTranslation::kTask ||
        primary == trtmc::MixedBatchSpeechToText::kTask)
        return run_batch_transcribe(model, request, timing, task_id);
    if (primary == trtmc::StreamingSpeechTranscription::kTask)
        return run_streaming_transcribe(model, request, timing, task_id);
    if (primary != trtmc::SpeechTranscription::kTask && primary != trtmc::SpeechTranslation::kTask)
        throw std::invalid_argument("transcribe requires a transcription or translation Task");
    check_streaming_input(request, false);
    const auto language = language_input(request, "language");
    if (primary == trtmc::SpeechTranscription::kTask && request.contains("target_language"))
        throw std::invalid_argument("target_language requires SpeechTranslation");
    const auto target = language_input(request, "target_language");
    const auto path = request.at("audio_path").get<std::string>();
    std::optional<trtmc::cli::io::LoadedAudio> cached;
    if (!timing.asset_loading_included)
        cached = trtmc::cli::io::read_wav_interleaved(path);
    auto run = [&](const auto& task, auto make_input) {
        const auto fields = task.config_fields();
        auto config = sdk_config(
            request, fields,
            {"audio_path", "language", "target_language", "streaming", "max_new_tokens"});
        // Preserve the existing worker spelling, without overwriting a nested key.
        if (request.contains("max_new_tokens")) {
            const auto name =
                std::any_of(fields.begin(), fields.end(),
                            [](const auto& field) { return field.name == "max_new_tokens"; })
                    ? "max_new_tokens"
                    : "max_output_tokens";
            const auto limit = sdk_config({{name, request.at("max_new_tokens")}}, fields, {});
            for (const auto& entry : limit.entries())
                config.add(entry.name, entry.value);
        }
        return measure(
            timing,
            [&]() {
                std::optional<trtmc::cli::io::LoadedAudio> loaded;
                if (!cached)
                    loaded = trtmc::cli::io::read_wav_interleaved(path);
                const auto& audio = cached ? *cached : *loaded;
                return std::make_pair(task.run(make_input(audio_view(audio)), config),
                                      input_summary(audio));
            },
            [](const auto& value) {
                const auto& result = value.first;
                Json observation = transcript_observation({result.text(), result.token_ids(),
                                                           result.setup_ms(), result.prefill_ms(),
                                                           result.decode_ms(), result.segments()});
                value.second.add_to(observation);
                return observation;
            });
    };
    if (primary == trtmc::SpeechTranscription::kTask)
        return run(task_for_operation<trtmc::SpeechTranscription>(model, task_id),
                   [&](auto audio) { return trtmc::SpeechTranscriptionRequest{audio, language}; });
    return run(task_for_operation<trtmc::SpeechTranslation>(model, task_id), [&](auto audio) {
        return trtmc::SpeechTranslationRequest{audio, target, language};
    });
}

Json audio_observation(const trtmc::AudioGenerationResult& result) {
    return {
        {"output_samples", result.samples().size()},
        {"num_samples", result.samples().size()},
        {"output_frames", result.frame_count()},
        {"channels", result.channels()},
        {"sample_rate", result.sample_rate()},
        {"output_audio_seconds", static_cast<double>(result.frame_count()) / result.sample_rate()},
        {"setup_ms", result.setup_ms()},
        {"inference_ms", result.inference_ms()}};
}

auto audio_artifact_writer(const Json& request) {
    return [prefix = request.at("_artifact_prefix").get<std::string>(),
            index = std::uint64_t{0}](trtmc::Span<const float> samples, std::uint32_t rate,
                                      std::uint32_t channels) mutable -> Json {
        ++index;
        if (samples.empty())
            return nullptr;
        const auto path = prefix + "." + std::to_string(index) + ".wav";
        trtmc::cli::io::write_wav_interleaved(samples, rate, channels, path);
        return std::filesystem::path(path).filename().string();
    };
}

Json run_generate_audio(const trtmc::Model& model, const Json& request, const Timing& timing,
                        const std::string& task_id) {
    const auto primary = task_id;
    const auto prompt = request.at("prompt").get<std::string>();
    const bool streaming = primary == trtmc::StreamingTextToSpeech::kTask;
    check_streaming_input(request, streaming);
    auto write_audio = audio_artifact_writer(request);
    auto observe = [&](const trtmc::AudioGenerationResult& result) {
        auto output = audio_observation(result);
        output["audio_artifact"] =
            write_audio(result.samples(), result.sample_rate(), result.channels());
        return output;
    };
    if (primary == trtmc::TextToAudio::kTask) {
        if (request.contains("language"))
            throw std::invalid_argument("typed synthesis language requires TextToSpeech");
        const auto task = task_for_operation<trtmc::TextToAudio>(model, task_id);
        const auto config =
            sdk_config(request, task.config_fields(), {"prompt", "streaming", "_artifact_prefix"});
        return measure(timing, [&]() { return task.run({prompt}, config); }, observe);
    }
    const auto language = language_input(request, "language");
    if (primary == trtmc::TextToSpeech::kTask) {
        const auto task = task_for_operation<trtmc::TextToSpeech>(model, task_id);
        const auto config = sdk_config(request, task.config_fields(),
                                       {"prompt", "language", "streaming", "_artifact_prefix"});
        return measure(timing, [&]() { return task.run({prompt, language}, config); }, observe);
    }
    if (!streaming)
        throw std::invalid_argument("generate_audio requires an audio generation Task");
    const auto task = task_for_operation<trtmc::StreamingTextToSpeech>(model, task_id);
    const auto config = sdk_config(request, task.config_fields(),
                                   {"prompt", "language", "streaming", "_artifact_prefix"});
    return measure(
        timing,
        [&]() {
            // Callback samples are borrowed. Retaining them is part of the public call;
            // WAV serialization happens later, in the untimed observer.
            std::vector<float> samples;
            const auto summary = task.run(
                {prompt, language},
                [&](const trtmc::AudioView& chunk) {
                    if (!chunk.samples.empty())
                        samples.insert(samples.end(), chunk.samples.data(),
                                       chunk.samples.data() + chunk.samples.size());
                },
                config);
            if (summary.outcome != trtmc::AudioDeliveryOutcome::Complete)
                throw std::runtime_error("streaming TTS did not complete");
            return std::make_pair(summary, std::move(samples));
        },
        [&](const auto& value) {
            const auto& result = value.first;
            return Json{
                {"output_samples", result.emitted_sample_count},
                {"num_samples", result.emitted_sample_count},
                {"output_frames", result.emitted_frame_count},
                {"channels", result.output.channels},
                {"sample_rate", result.output.sample_rate},
                {"output_audio_seconds",
                 static_cast<double>(result.emitted_frame_count) / result.output.sample_rate},
                {"audio_artifact", write_audio({value.second.data(), value.second.size()},
                                               result.output.sample_rate, result.output.channels)},
                {"streaming_pcm_copy_included", true},
                {"setup_ms", result.setup_ms},
                {"inference_ms", result.inference_ms}};
        });
}

template <class T>
Json json_values(trtmc::Span<const T> values);

Json speech_event_observation(const trtmc::SpeechDialogueEventView& event) {
    static constexpr const char* kinds[] = {"agent_audio",
                                            "agent_text",
                                            "user_transcript",
                                            "turn_started",
                                            "turn_finished",
                                            "yielded",
                                            "cancelled",
                                            "reset",
                                            "error",
                                            "input_finished",
                                            "user_speech_started",
                                            "user_speech_stopped",
                                            "function_call",
                                            "function_call_started",
                                            "function_response_finished",
                                            "input_cleared"};
    const auto kind = static_cast<std::uint32_t>(event.kind);
    if (kind == 0 || kind > sizeof(kinds) / sizeof(*kinds))
        throw std::runtime_error("unknown speech event kind");
    Json value{
        {"kind", kinds[kind - 1]},
        {"epoch", event.epoch},
        {"sequence", event.sequence},
        {"frame_index", event.frame_index},
        {"media_start_sample", event.media_start_sample},
        {"media_end_sample", event.media_end_sample},
        {"text", std::string(event.text)},
        {"is_final", event.is_final},
        {"audio_samples", event.audio.samples.size()},
        {"audio", json_values(event.audio.samples)},
        {"channels", event.audio.channels},
        {"sample_rate", event.audio.sample_rate ? Json(*event.audio.sample_rate) : Json(nullptr)}};
    if (event.tool_call) {
        static constexpr const char* states[] = {"unknown", "complete", "incomplete", "malformed"};
        const auto state = static_cast<std::uint32_t>(event.tool_call->state);
        if (state >= sizeof(states) / sizeof(*states))
            throw std::runtime_error("unknown speech tool-call state");
        value["tool_call"] = {{"call_id", event.tool_call->call_id},
                              {"name", event.tool_call->name},
                              {"arguments_json", event.tool_call->arguments_json},
                              {"state", states[state]}};
    }
    return value;
}

Json run_speech_dialogue(const trtmc::Model& model, const Json& request, const Timing& timing,
                         const std::string& task_id) {
    const auto primary = task_id;
    const bool tools_enabled = primary == trtmc::ToolSpeechDialogue::kTask;
    if (!tools_enabled && primary != trtmc::DuplexSpeechDialogue::kTask &&
        primary != trtmc::OfflineSpeechDialogue::kTask)
        throw std::invalid_argument("speech_dialogue requires a typed dialogue Task");
    const auto path = request.at("audio_path").get<std::string>();
    std::optional<std::string> system_prompt;
    if (request.contains("system_prompt"))
        system_prompt = request.at("system_prompt").get<std::string>();
    std::int64_t timeout_ms = 30000;
    if (request.contains("timeout_ms")) {
        const auto& value = request.at("timeout_ms");
        if (!value.is_number_integer() || value < 0 ||
            value > std::numeric_limits<std::int32_t>::max())
            throw std::invalid_argument("timeout_ms must be a nonnegative int32");
        timeout_ms = value.get<std::int64_t>();
    }
    std::optional<std::uint64_t> chunk_frames;
    if (request.contains("chunk_frames")) {
        const auto& value = request.at("chunk_frames");
        if (!value.is_number_integer() || value <= 0)
            throw std::invalid_argument("chunk_frames must be a positive integer");
        chunk_frames = value.get<std::uint64_t>();
    }
    struct Reply {
        std::string name, content;
        bool is_error;
    };
    std::vector<Reply> replies;
    trtmc::ToolSpeechDialogueRequest tool_request;
    if (tools_enabled) {
        const auto& definitions = request.at("tools");
        const auto& supplied_replies = request.at("tool_replies");
        if (!definitions.is_array() || definitions.empty() || !supplied_replies.is_array())
            throw std::invalid_argument(
                "tool dialogue requires nonempty tools and an explicit tool_replies array");
        for (const auto& tool : definitions)
            tool_request.tools.push_back({tool.at("name").get<std::string>(),
                                          tool.value("description", std::string{}),
                                          tool.at("parameters_schema_json").get<std::string>()});
        for (const auto& reply : supplied_replies)
            replies.push_back({reply.at("name").get<std::string>(),
                               reply.at("content_text").get<std::string>(),
                               reply.value("is_error", false)});
        if (request.contains("acknowledgements")) {
            if (!request.at("acknowledgements").is_array())
                throw std::invalid_argument("acknowledgements must be an array");
            for (const auto& ack : request.at("acknowledgements"))
                tool_request.acknowledgements.push_back(
                    {ack.at("tool_name").get<std::string>(),
                     ack.at("messages").get<std::vector<std::string>>()});
        }
        if (request.contains("default_acknowledgements"))
            tool_request.default_acknowledgements =
                request.at("default_acknowledgements").get<std::vector<std::string>>();
    } else {
        for (const auto* name :
             {"tools", "tool_replies", "acknowledgements", "default_acknowledgements"})
            if (request.contains(name))
                throw std::invalid_argument("preset tool interaction requires ToolSpeechDialogue");
    }
    struct Result {
        trtmc::SpeechSessionInfo info;
        AudioInputSummary input;
        std::vector<trtmc::SpeechEvents> batches;
        std::size_t replies{0}, input_chunks{0}, append_attempts{0};
        std::optional<trtmc::cli::io::LoadedAudio> loaded_audio{};
    };
    std::optional<trtmc::cli::io::LoadedAudio> cached;
    if (!timing.asset_loading_included)
        cached = trtmc::cli::io::read_wav_interleaved(path);
    auto write_audio = audio_artifact_writer(request);
    auto write_input = audio_artifact_writer(
        Json{{"_artifact_prefix", request.at("_artifact_prefix").get<std::string>() + ".input"}});
    auto perform = [&](auto create) {
        return measure(
            timing,
            [&]() {
                std::optional<trtmc::cli::io::LoadedAudio> loaded;
                if (!cached)
                    loaded = trtmc::cli::io::read_wav_interleaved(path);
                const auto& audio = cached ? *cached : *loaded;
                if (audio.samples.empty())
                    throw std::invalid_argument("speech dialogue requires nonempty input audio");
                const auto deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
                const trtmc::SpeechDialogueRequest input{
                    {static_cast<std::uint32_t>(audio.sample_rate),
                     static_cast<std::uint32_t>(audio.channels)},
                    system_prompt};
                auto session = create(input);
                Result result{session.info(), input_summary(audio), {}};
                if (result.info.input.sample_rate !=
                        static_cast<std::uint32_t>(audio.sample_rate) ||
                    result.info.input.channels != static_cast<std::uint32_t>(audio.channels))
                    throw std::runtime_error(
                        "speech session input format differs from supplied audio");
                bool input_finished = false, ended = false;
                auto consume = [&](trtmc::SpeechReadResult read) {
                    bool epoch_ended = read.status == trtmc::SpeechPollStatus::EpochEnd;
                    if (read.events) {
                        if (read.events->state() == trtmc::SpeechReadState::Failed)
                            throw std::runtime_error("speech dialogue failed");
                        epoch_ended = read.events->state() == trtmc::SpeechReadState::EpochEnded;
                        for (std::size_t i = 0; i < read.events->size(); ++i) {
                            const auto event = read.events->at(i);
                            if (event.kind == trtmc::SpeechEventKind::Cancelled)
                                throw std::runtime_error(
                                    "speech dialogue cancelled before normal completion");
                            if (event.tool_call) {
                                if (!tools_enabled || result.replies == replies.size())
                                    throw std::invalid_argument(
                                        "no preset reply for the emitted tool call");
                                const auto& reply = replies[result.replies];
                                if (reply.name != event.tool_call->name)
                                    throw std::invalid_argument(
                                        "preset reply does not match the emitted tool "
                                        "name");
                                // Reply text is input data. No tool, command or network
                                // action is executed.
                                session.tools().submit_tool_result(
                                    event.epoch,
                                    {event.tool_call->call_id, reply.content, reply.is_error});
                                ++result.replies;
                            }
                        }
                        result.batches.push_back(std::move(*read.events));
                    }
                    if (epoch_ended) {
                        if (!input_finished)
                            throw std::runtime_error(
                                "speech epoch ended before input was finished");
                        ended = true;
                    }
                };
                auto read = [&]() {
                    const auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(
                                               deadline - Clock::now())
                                               .count();
                    consume(session.wait_events(
                        std::max<std::int64_t>(0, std::min<std::int64_t>(remaining, 500))));
                    if (!ended && Clock::now() >= deadline)
                        throw std::runtime_error("speech dialogue timed out; input chunking and "
                                                 "preset tool replies must match the workload");
                };
                const auto frames = audio.samples.size() / static_cast<std::size_t>(audio.channels);
                const auto chunk = static_cast<std::size_t>(std::min<std::uint64_t>(
                                       chunk_frames.value_or(frames), frames)) *
                                   audio.channels;
                for (std::size_t offset = 0; offset < audio.samples.size(); offset += chunk) {
                    const trtmc::Span<const float> samples{
                        audio.samples.data() + offset,
                        std::min(chunk, audio.samples.size() - offset)};
                    ++result.append_attempts;
                    while (!session.append_audio(samples)) {
                        read(); // Backpressure accepts nothing: retry the same unchanged
                                // chunk.
                        ++result.append_attempts;
                    }
                    ++result.input_chunks;
                }
                if (tools_enabled) {
                    session.realtime().commit_input_turn();
                    consume(session.take_events());
                    while (result.replies < replies.size())
                        read();
                }
                session.finish_input();
                input_finished = true;
                while (!ended)
                    read();
                session.close(); // Create, execution, completion and release are all measured.
                result.loaded_audio = std::move(loaded);
                return result;
            },
            [&](const Result& result) {
                Json events = Json::array(), states = Json::array(), audio_paths = Json::array();
                double output_seconds = 0;
                for (const auto& batch : result.batches) {
                    states.push_back(static_cast<std::uint32_t>(batch.state()));
                    for (std::size_t i = 0; i < batch.size(); ++i) {
                        const auto event = batch.at(i);
                        if (event.kind == trtmc::SpeechEventKind::AgentAudio &&
                            !event.audio.samples.empty()) {
                            if (!event.audio.sample_rate || !*event.audio.sample_rate ||
                                !event.audio.channels)
                                throw std::runtime_error(
                                    "agent audio omitted its sample rate or channels");
                            output_seconds += static_cast<double>(event.audio.samples.size()) /
                                              event.audio.channels / *event.audio.sample_rate;
                        }
                        events.push_back(speech_event_observation(event));
                        audio_paths.push_back(write_audio(event.audio.samples,
                                                          event.audio.sample_rate.value_or(0),
                                                          event.audio.channels));
                    }
                }
                Json output{
                    {"events", std::move(events)},
                    {"event_audio_artifacts", std::move(audio_paths)},
                    {"read_states", std::move(states)},
                    {"output_audio_seconds", output_seconds},
                    {"submitted_tool_replies", result.replies},
                    {"input_chunks", result.input_chunks},
                    {"append_attempts", result.append_attempts},
                    {"system_prompt",
                     result.info.system_prompt ? Json(*result.info.system_prompt) : Json(nullptr)},
                    {"source_language", result.info.source_language
                                            ? Json(*result.info.source_language)
                                            : Json(nullptr)},
                    {"output_format", result.info.output
                                          ? Json{{"sample_rate", result.info.output->sample_rate},
                                                 {"channels", result.info.output->channels}}
                                          : Json(nullptr)},
                    {"lifecycle_scope",
                     tools_enabled ? "fresh_create_append_commit_preset_replies_finish_drain_close"
                                   : "fresh_create_append_finish_drain_close"}};
                result.input.add_to(output);
                const auto& audio = cached ? *cached : *result.loaded_audio;
                output["input_audio_artifact"] =
                    write_input({audio.samples.data(), audio.samples.size()}, audio.sample_rate,
                                audio.channels);
                return output;
            });
    };
    auto config_for = [&](const auto& task) {
        return sdk_config(request, task.config_fields(),
                          {"audio_path", "system_prompt", "chunk_frames", "timeout_ms", "tools",
                           "tool_replies", "acknowledgements", "default_acknowledgements",
                           "_artifact_prefix"});
    };
    if (tools_enabled) {
        const auto task = task_for_operation<trtmc::ToolSpeechDialogue>(model, task_id);
        const auto config = config_for(task);
        return perform([&](const auto& input) {
            tool_request.dialogue = input;
            return task.create(tool_request, config);
        });
    }
    if (primary == trtmc::OfflineSpeechDialogue::kTask) {
        const auto task = task_for_operation<trtmc::OfflineSpeechDialogue>(model, task_id);
        const auto config = config_for(task);
        return perform([&](const auto& input) { return task.create(input, config); });
    }
    const auto task = task_for_operation<trtmc::DuplexSpeechDialogue>(model, task_id);
    const auto config = config_for(task);
    return perform([&](const auto& input) { return task.create(input, config); });
}

Json run_speak(const trtmc::Model& model, const Json& request, const Timing& timing,
               const std::string& task_id) {
    if (task_id != trtmc::SpeechToSpeechResponse::kTask)
        throw std::invalid_argument("speak requires SpeechToSpeechResponse");
    const auto task = task_for_operation<trtmc::SpeechToSpeechResponse>(model, task_id);
    const auto config =
        sdk_config(request, task.config_fields(), {"audio_path", "_artifact_prefix"});
    auto write_audio = audio_artifact_writer(request);
    const auto path = request.at("audio_path").get<std::string>();
    std::optional<trtmc::cli::io::LoadedAudio> cached;
    if (!timing.asset_loading_included)
        cached = trtmc::cli::io::read_wav_interleaved(path);
    return measure(
        timing,
        [&]() {
            std::optional<trtmc::cli::io::LoadedAudio> loaded;
            if (!cached)
                loaded = trtmc::cli::io::read_wav_interleaved(path);
            const auto& audio = cached ? *cached : *loaded;
            return std::make_pair(task.run({audio_view(audio)}, config), input_summary(audio));
        },
        [&](const auto& value) {
            auto observation = audio_observation(value.first);
            observation["audio_artifact"] = write_audio(
                value.first.samples(), value.first.sample_rate(), value.first.channels());
            value.second.add_to(observation);
            return observation;
        });
}

trtmc::ImageInput sdk_image_view(const Image& image) {
    return {{image.pixels.data(), image.pixels.size()},
            static_cast<std::uint32_t>(image.height),
            static_cast<std::uint32_t>(image.width)};
}

// Some runtimes take 8-bit RGB only (Chrono SDNQ edit, ColPali relevance), as their SDK
// consumers send it. The request states it in image_format; float32 is the default.
bool uint8_image_format(const Json& request) {
    const auto image_format = request.value("image_format", std::string{"float32"});
    if (image_format != "float32" && image_format != "uint8")
        throw std::invalid_argument("image_format must be float32 or uint8");
    return image_format == "uint8";
}

std::vector<std::uint8_t> rgb8_pixels(const Image& image) {
    std::vector<std::uint8_t> values(image.pixels.size());
    for (std::size_t i = 0; i < values.size(); ++i)
        values[i] = static_cast<std::uint8_t>(
            std::lround(std::clamp(image.pixels[i], 0.0F, 1.0F) * 255.0F));
    return values;
}

trtmc::ImageInput sdk_image_view(const std::vector<std::uint8_t>& pixels, const Image& image) {
    return {trtmc::Span<const std::uint8_t>{pixels.data(), pixels.size()},
            static_cast<std::uint32_t>(image.height), static_cast<std::uint32_t>(image.width)};
}

template <class T>
Json json_values(const T* data, std::size_t count) {
    auto result = Json::array();
    for (std::size_t i = 0; i < count; ++i) {
        if constexpr (std::is_floating_point_v<T>)
            if (!std::isfinite(data[i]))
                throw std::runtime_error("benchmark output contains a non-finite value");
        result.push_back(data[i]);
    }
    return result;
}
template <class T>
Json json_values(trtmc::Span<const T> values) {
    return json_values(values.data(), values.size());
}
Json json_strings(trtmc_strings_view strings) {
    auto output = Json::array();
    for (std::uint64_t i = 0; i < strings.size; ++i)
        output.push_back(std::string(trtmc::detail::string_view(strings.data[i])));
    return output;
}
const char* score_kind(std::uint32_t kind) {
    switch (kind) {
    case TRTMC_SCORE_LOGIT:
        return "logit";
    case TRTMC_SCORE_PROBABILITY:
        return "probability";
    case TRTMC_SCORE_UNBOUNDED:
        return "unbounded";
    default:
        throw std::runtime_error("unknown score kind");
    }
}
void check_batch_size(const Json& request, std::size_t count) {
    if (!request.contains("batch_size"))
        return;
    const auto& value = request.at("batch_size");
    if (!value.is_number_integer() ||
        (!value.is_number_unsigned() && value.get<std::int64_t>() < 0) ||
        value.get<std::uint64_t>() != count)
        throw std::invalid_argument("batch_size must equal the actual request count");
}

Json run_document_layout_tokens(const trtmc::Model& model, const Json& request,
                                const Timing& timing, const std::string& selected) {
    const auto task =
        task_for_operation<trtmc::DocumentTokensToTokenAndPooledFeatures>(model, selected);
    const auto config =
        sdk_config(request, task.config_fields(),
                   {"token_ids", "boxes", "attention_mask", "token_type_ids", "_artifact_prefix"});
    const auto input = trtmc::app::document_tokens(request);
    for (int i = 0; timing.warmup_call(i); ++i)
        (void)task.run(input.view(), config);
    std::optional<trtmc::DocumentTokenAndPooledFeaturesResult> last;
    Json observations = Json::array();
    for (int i = 0; timing.timed_call(i); ++i) {
        last.reset();
        const auto started = Clock::now();
        last.emplace(task.run(input.view(), config));
        observations.push_back(
            {{"runtime_e2e_wall_ms", elapsed_ms(started)}, {"encoded_documents", 1}});
    }
    const auto rows = last->token_features();
    return {{"observations", std::move(observations)},
            {"output_summary",
             {{"encoded_documents", 1},
              {"values", json_values(rows.values)},
              {"pooled_features", json_values(last->pooled_features())},
              {"shape", {rows.rows, rows.columns}}}}};
}

Json run_encode_document(const trtmc::Model& model, const Json& request, const Timing& timing,
                         const std::string& task_id) {
    if (task_id != trtmc::DocumentWordsToTokenFeatures::kTask)
        throw std::invalid_argument("encode_document requires DocumentWordsToTokenFeatures");
    check_batch_size(request, 1);
    const auto task = task_for_operation<trtmc::DocumentWordsToTokenFeatures>(model, task_id);
    const auto config = sdk_config(request, task.config_fields(),
                                   {"image_path", "words", "normalized_boxes", "batch_size"});
    const auto path = request.at("image_path").get<std::string>();
    const bool normalized = request.value("normalized_boxes", false);
    const auto& raw_words = request.at("words");
    if (!raw_words.is_array() || raw_words.empty())
        throw std::invalid_argument("encode_document requires a nonempty words array");
    auto build_words = [&](float width, float height) {
        std::vector<trtmc::DocumentWord> words;
        words.reserve(raw_words.size());
        for (const auto& item : raw_words) {
            const auto& box = item.at("box");
            if (!box.is_array() || box.size() != 4)
                throw std::invalid_argument("document word box must have 4 coordinates");
            const float sx = normalized ? width : 1.0F;
            const float sy = normalized ? height : 1.0F;
            words.push_back({item.at("text").get<std::string>(),
                             {box.at(0).get<float>() * sx, box.at(1).get<float>() * sy,
                              box.at(2).get<float>() * sx, box.at(3).get<float>() * sy}});
        }
        return words;
    };
    std::optional<Image> cached;
    std::vector<trtmc::DocumentWord> cached_words;
    if (!timing.asset_loading_included) {
        cached = read_image(path);
        cached_words =
            build_words(static_cast<float>(cached->width), static_cast<float>(cached->height));
    }
    return measure(
        timing,
        [&]() {
            std::optional<Image> loaded;
            std::vector<trtmc::DocumentWord> loaded_words;
            if (!cached) {
                loaded = read_image(path);
                loaded_words = build_words(static_cast<float>(loaded->width),
                                           static_cast<float>(loaded->height));
            }
            const Image& image = cached ? *cached : *loaded;
            const auto& words = cached ? cached_words : loaded_words;
            return task.run({sdk_image_view(image), words}, config);
        },
        [](const trtmc::DocumentTokenFeaturesResult& result) {
            const auto matrix = result.features();
            return Json{{"encoded_documents", 1},
                        {"values", json_values(matrix.values)},
                        {"shape", {matrix.rows, matrix.columns}}};
        });
}

Json run_encode_video(const trtmc::Model& model, const Json& request, const Timing& timing,
                      const std::string& task_id) {
    if (task_id != trtmc::VideoToTokenFeatures::kTask)
        throw std::invalid_argument("encode_video requires VideoToTokenFeatures");
    check_batch_size(request, 1);
    const auto task = task_for_operation<trtmc::VideoToTokenFeatures>(model, task_id);
    const auto config = sdk_config(request, task.config_fields(),
                                   {"image_path", "frame_paths", "num_frames", "batch_size"});
    const auto load_frames = [&]() -> std::vector<Image> {
        std::vector<Image> frames;
        if (request.contains("frame_paths")) {
            for (const auto& entry : request.at("frame_paths"))
                frames.push_back(read_image(entry.get<std::string>()));
        } else {
            const auto path = request.at("image_path").get<std::string>();
            const auto count = request.value("num_frames", std::size_t{64});
            frames.push_back(read_image(path));
            frames.resize(count, frames.front());
        }
        return frames;
    };
    std::optional<std::vector<Image>> cached;
    if (!timing.asset_loading_included)
        cached = load_frames();
    auto invoke = [&]() {
        std::optional<std::vector<Image>> loaded;
        if (!cached)
            loaded = load_frames();
        const auto& frames = cached ? *cached : *loaded;
        trtmc::VideoInput video;
        video.frames.reserve(frames.size());
        for (const auto& frame : frames)
            video.frames.push_back(sdk_image_view(frame));
        return task.run({std::move(video)}, config);
    };
    for (int i = 0; timing.warmup_call(i); ++i)
        invoke();
    std::optional<trtmc::VideoTokenFeaturesResult> last;
    Json observations = Json::array();
    for (int i = 0; timing.timed_call(i); ++i) {
        last.reset();
        const EngineGpuWindow engine_gpu;
        const auto started = Clock::now();
        auto result = invoke();
        const auto wall_ms = elapsed_ms(started);
        last.emplace(std::move(result));
        observations.push_back({{"runtime_e2e_wall_ms", wall_ms}, {"encoded_videos", 1}});
        engine_gpu.add_to(observations.back());
    }
    const auto matrix = last->features();
    return {{"observations", std::move(observations)},
            {"output_summary",
             {{"encoded_videos", 1},
              {"values", json_values(matrix.values)},
              {"shape", {matrix.rows, matrix.columns}}}}};
}

Json run_video_relevance(const trtmc::Model& model, const Json& request, const Timing& timing,
                         const std::string& task_id) {
    if (task_id != trtmc::TextVideoToRelevance::kTask)
        throw std::invalid_argument("video_relevance requires TextVideoToRelevance");
    check_batch_size(request, 1);
    const auto task = task_for_operation<trtmc::TextVideoToRelevance>(model, task_id);
    const auto config = sdk_config(
        request, task.config_fields(),
        {"image_path", "frame_paths", "num_frames", "queries", "candidates", "batch_size"});
    const auto queries = request.contains("queries")
                             ? request.at("queries").get<std::vector<std::string>>()
                             : request.at("candidates").get<std::vector<std::string>>();
    const auto load_frames = [&]() -> std::vector<Image> {
        std::vector<Image> frames;
        if (request.contains("frame_paths")) {
            for (const auto& entry : request.at("frame_paths"))
                frames.push_back(read_image(entry.get<std::string>()));
        } else {
            const auto path = request.at("image_path").get<std::string>();
            const auto count = request.value("num_frames", std::size_t{32});
            frames.push_back(read_image(path));
            frames.resize(count, frames.front());
        }
        return frames;
    };
    std::optional<std::vector<Image>> cached;
    if (!timing.asset_loading_included)
        cached = load_frames();
    return measure(
        timing,
        [&]() {
            std::optional<std::vector<Image>> loaded;
            if (!cached)
                loaded = load_frames();
            const auto& frames = cached ? *cached : *loaded;
            trtmc::VideoInput video;
            video.frames.reserve(frames.size());
            for (const auto& frame : frames)
                video.frames.push_back(sdk_image_view(frame));
            return task.run({std::move(video), queries}, config);
        },
        [&](const trtmc::VideoRelevanceResult& result) {
            const auto scores = result.scores();
            Json output{{"scored_pairs", scores.size()},
                        {"scores", json_values(scores)},
                        {"queries", queries},
                        {"top_class", -1}};
            if (!scores.empty())
                output["top_class"] =
                    std::max_element(scores.begin(), scores.end()) - scores.begin();
            return output;
        });
}

Json run_masked_positions(const trtmc::Model& model, const Json& request, const Timing& timing,
                          const std::string& task_id) {
    if (task_id != trtmc::TextPredictionPositionsToTokenScores::kTask)
        throw std::invalid_argument(
            "masked_positions requires TextPredictionPositionsToTokenScores");
    check_batch_size(request, 1);
    const auto task =
        task_for_operation<trtmc::TextPredictionPositionsToTokenScores>(model, task_id);
    const auto config = sdk_config(request, task.config_fields(),
                                   {"token_ids", "attention_mask", "segment_ids",
                                    "blocked_attention", "prediction_positions", "batch_size"});
    auto token_ids = request.at("token_ids").get<std::vector<std::int64_t>>();
    // "none" blocks no query-key pair: an all-zero [L, L] matrix, made before the timed calls.
    const auto blocked = request.find("blocked_attention");
    auto blocked_attention = blocked == request.end() ? std::vector<std::uint8_t>{}
                             : blocked->is_string() && blocked->get<std::string>() == "none"
                                 ? std::vector<std::uint8_t>(token_ids.size() * token_ids.size(), 0)
                                 : blocked->get<std::vector<std::uint8_t>>();
    trtmc::TextPredictionPositionsToTokenScoresRequest input{
        std::move(token_ids), request.at("attention_mask").get<std::vector<std::uint8_t>>(),
        request.at("segment_ids").get<std::vector<std::int64_t>>(), std::move(blocked_attention),
        request.at("prediction_positions").get<std::vector<std::uint64_t>>()};
    return measure(
        timing, [&]() { return task.run(input, config); },
        [](const trtmc::VocabularyScoresResult& result) {
            const auto matrix = result.logits();
            return Json{{"scored_sequences", 1},
                        {"logits", json_values(matrix.values)},
                        {"logits_shape", {matrix.rows, matrix.columns}}};
        });
}

Json run_embed_points(const trtmc::Model& model, const Json& request, const Timing& timing,
                      const std::string& task_id) {
    if (task_id != trtmc::PointsToEmbedding::kTask)
        throw std::invalid_argument("embed_points requires PointsToEmbedding");
    check_batch_size(request, 1);
    const auto task = task_for_operation<trtmc::PointsToEmbedding>(model, task_id);
    const auto config = sdk_config(request, task.config_fields(),
                                   {"points_path", "num_points", "input_dim", "batch_size"});
    const auto path = request.at("points_path").get<std::string>();
    const auto num_points = request.at("num_points").get<std::uint32_t>();
    const auto input_dim = request.at("input_dim").get<std::uint32_t>();
    std::optional<std::vector<float>> cached;
    if (!timing.asset_loading_included)
        cached = read_float32(path);
    return measure(
        timing,
        [&]() {
            std::optional<std::vector<float>> loaded;
            if (!cached)
                loaded = read_float32(path);
            const auto& points = cached ? *cached : *loaded;
            return task.run({{points.data(), points.size()}, num_points, input_dim}, config);
        },
        [](const trtmc::SemanticEmbeddingResult& result) {
            const auto values = result.values();
            return Json{{"embedded_clouds", 1},
                        {"values", json_values(values)},
                        {"dimensions", values.size()}};
        });
}

Json run_spatial_scores(const trtmc::Model& model, const Json& request, const Timing& timing,
                        const std::string& task_id) {
    if (task_id != trtmc::SpatialFeaturesToClassScores::kTask)
        throw std::invalid_argument("spatial_scores requires SpatialFeaturesToClassScores");
    check_batch_size(request, 1);
    const auto task = task_for_operation<trtmc::SpatialFeaturesToClassScores>(model, task_id);
    const auto config = sdk_config(request, task.config_fields(), {"feature_maps", "batch_size"});
    const auto& specs = request.at("feature_maps");
    if (!specs.is_array() || specs.empty())
        throw std::invalid_argument("spatial_scores requires nonempty feature_maps");
    struct LoadedMap {
        std::string name;
        std::uint64_t channels{0}, height{0}, width{0};
        std::vector<float> values;
    };
    const auto load_maps = [&]() -> std::vector<LoadedMap> {
        std::vector<LoadedMap> maps;
        maps.reserve(specs.size());
        for (const auto& item : specs)
            maps.push_back(
                {item.at("name").get<std::string>(), item.at("channels").get<std::uint64_t>(),
                 item.at("height").get<std::uint64_t>(), item.at("width").get<std::uint64_t>(),
                 read_float32(item.at("values_path").get<std::string>())});
        return maps;
    };
    std::optional<std::vector<LoadedMap>> cached;
    if (!timing.asset_loading_included)
        cached = load_maps();
    return measure(
        timing,
        [&]() {
            std::optional<std::vector<LoadedMap>> loaded;
            if (!cached)
                loaded = load_maps();
            const auto& maps = cached ? *cached : *loaded;
            std::vector<trtmc::SpatialFeatureInput> inputs;
            inputs.reserve(maps.size());
            for (const auto& m : maps)
                inputs.push_back(
                    {m.name, {m.values.data(), m.values.size()}, m.channels, m.height, m.width});
            return task.run({std::move(inputs)}, config);
        },
        [](const trtmc::SpatialClassScoresResult& result) {
            const auto& view = result.view();
            return Json{
                {"scored_maps", 1},
                {"values", json_values(trtmc::Span<const float>{
                               view.values.data, static_cast<std::size_t>(view.values.size)})},
                {"shape", {view.classes, view.height, view.width}}};
        });
}

Json run_rank_structured(const trtmc::Model& model, const Json& request, const Timing& timing,
                         const std::string& task_id) {
    if (task_id != trtmc::StructuredRanking::kTask)
        throw std::invalid_argument("rank_structured requires StructuredRanking");
    const auto task = task_for_operation<trtmc::StructuredRanking>(model, task_id);
    const auto config = sdk_config(request, task.config_fields(), {"features", "batch_size"});
    const auto& specs = request.at("features");
    if (!specs.is_array() || specs.empty())
        throw std::invalid_argument("rank_structured requires nonempty features");
    struct LoadedFeature {
        std::string name;
        trtmc::RankingFeatureType type{trtmc::RankingFeatureType::Float32};
        std::vector<std::int64_t> shape;
        std::vector<std::uint8_t> bytes;
    };
    const auto parse_type = [](const std::string& name) {
        if (name == "float32")
            return trtmc::RankingFeatureType::Float32;
        if (name == "int32")
            return trtmc::RankingFeatureType::Int32;
        if (name == "int64")
            return trtmc::RankingFeatureType::Int64;
        throw std::invalid_argument("unsupported ranking feature type: " + name);
    };
    const auto load_features = [&]() -> std::vector<LoadedFeature> {
        std::vector<LoadedFeature> features;
        features.reserve(specs.size());
        for (const auto& item : specs) {
            std::ifstream in(item.at("values_path").get<std::string>(), std::ios::binary);
            if (!in)
                throw std::runtime_error("cannot read ranking feature: " +
                                         item.at("values_path").get<std::string>());
            std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(in)),
                                            std::istreambuf_iterator<char>());
            features.push_back(
                {item.at("name").get<std::string>(), parse_type(item.at("type").get<std::string>()),
                 item.at("shape").get<std::vector<std::int64_t>>(), std::move(bytes)});
        }
        return features;
    };
    std::optional<std::vector<LoadedFeature>> cached;
    if (!timing.asset_loading_included)
        cached = load_features();
    return measure(
        timing,
        [&]() {
            std::optional<std::vector<LoadedFeature>> loaded;
            if (!cached)
                loaded = load_features();
            const auto& features = cached ? *cached : *loaded;
            std::vector<trtmc::RankingFeatureView> views;
            views.reserve(features.size());
            for (const auto& f : features)
                views.push_back({f.name,
                                 f.type,
                                 {f.shape.data(), f.shape.size()},
                                 {f.bytes.data(), f.bytes.size()}});
            return task.run({{views.data(), views.size()}}, config);
        },
        [](const trtmc::StructuredRankingResult& result) {
            const auto outputs = result.outputs();
            auto tensors = Json::array();
            for (const auto& output : outputs) {
                Json tensor{{"name", std::string(trtmc::detail::string_view(output.name))},
                            {"shape", json_values(output.shape, output.rank)}};
                const auto values = [&](auto* data) {
                    return json_values(data, output.byte_size / sizeof(*data));
                };
                switch (output.type) {
                case TRTMC_RANKING_FLOAT32:
                    tensor["type"] = "float32";
                    tensor["score_kind"] = output.score_kind;
                    tensor["values"] = values(static_cast<const float*>(output.data));
                    break;
                case TRTMC_RANKING_INT32:
                    tensor["type"] = "int32";
                    tensor["values"] = values(static_cast<const std::int32_t*>(output.data));
                    break;
                case TRTMC_RANKING_INT64:
                    tensor["type"] = "int64";
                    tensor["values"] = values(static_cast<const std::int64_t*>(output.data));
                    break;
                default:
                    throw std::runtime_error("unknown ranking output type");
                }
                tensors.push_back(std::move(tensor));
            }
            Json summary{{"ranked_batches", 1}};
            // Both AIPerf vector graders read the full score vector at the top level.
            // A multi-output result has no implicit choice of score head.
            if (outputs.size() == 1 && outputs[0].type == TRTMC_RANKING_FLOAT32) {
                summary["values"] = tensors.front().at("values");
                summary["shape"] = tensors.front().at("shape");
            }
            summary["outputs"] = std::move(tensors);
            return summary;
        });
}

Json run_classify(const trtmc::Model& model, const Json& request, const Timing& timing,
                  const std::string& task_id) {
    if (task_id != trtmc::ImageToClassScores::kTask)
        throw std::invalid_argument("classify requires ImageToClassScores");
    check_batch_size(request, 1);
    const auto task = task_for_operation<trtmc::ImageToClassScores>(model, task_id);
    const auto config = sdk_config(request, task.config_fields(), {"image_path", "batch_size"});
    const auto path = request.at("image_path").get<std::string>();
    std::optional<Image> cached;
    if (!timing.asset_loading_included)
        cached = read_image(path);
    return measure(
        timing,
        [&]() {
            std::optional<Image> loaded;
            if (!cached)
                loaded = read_image(path);
            return task.run({sdk_image_view(cached ? *cached : *loaded)}, config);
        },
        [](const trtmc::LabelScoresResult& result) {
            const auto scores = result.scores();
            auto labels = Json::array();
            for (auto label : result.labels())
                labels.push_back(std::string(label));
            Json output{{"classified_images", 1},
                        {"scores", json_values(scores)},
                        {"score_kind", score_kind(result.kind())},
                        {"labels", std::move(labels)},
                        {"vocabulary_id", std::string(result.vocabulary_id())},
                        {"top_class", -1},
                        {"top_score", nullptr}};
            if (!scores.empty()) {
                const auto best = std::max_element(scores.begin(), scores.end());
                output["top_class"] = best - scores.begin();
                output["top_score"] = *best;
            }
            return output;
        });
}

Json run_diarize(const trtmc::Model& model, const Json& request, const Timing& timing,
                 const std::string& task_id) {
    if (task_id != trtmc::AudioToTimedLabels::kTask)
        throw std::invalid_argument("diarize requires AudioToTimedLabels");
    const auto task = task_for_operation<trtmc::AudioToTimedLabels>(model, task_id);
    const auto config = sdk_config(request, task.config_fields(), {"audio_path"});
    const auto path = request.at("audio_path").get<std::string>();
    std::optional<trtmc::cli::io::LoadedAudio> cached;
    if (!timing.asset_loading_included)
        cached = trtmc::cli::io::read_wav_interleaved(path);
    return measure(
        timing,
        [&]() {
            std::optional<trtmc::cli::io::LoadedAudio> loaded;
            if (!cached)
                loaded = trtmc::cli::io::read_wav_interleaved(path);
            return task.run({audio_view(cached ? *cached : *loaded)}, config);
        },
        [](const trtmc::TimedLabelsResult& result) {
            auto labels = Json::array();
            for (auto label : result.labels())
                labels.push_back(std::string(label));
            auto intervals = Json::array();
            for (const auto& item : result.intervals())
                intervals.push_back({{"start_seconds", item.start_seconds},
                                     {"end_seconds", item.end_seconds},
                                     {"label", item.label}});
            const auto scores = result.frame_scores();
            return Json{{"diarized_clips", 1},
                        {"labels", std::move(labels)},
                        {"intervals", std::move(intervals)},
                        {"values", json_values(scores.values)},
                        {"shape", {scores.rows, scores.columns}}};
        });
}

Json run_vocode(const trtmc::Model& model, const Json& request, const Timing& timing,
                const std::string& task_id) {
    if (task_id != trtmc::SpectrogramToAudio::kTask)
        throw std::invalid_argument("vocode requires SpectrogramToAudio");
    const auto task = task_for_operation<trtmc::SpectrogramToAudio>(model, task_id);
    const auto config = sdk_config(request, task.config_fields(),
                                   {"spectrogram_path", "frames", "mel_bins", "_artifact_prefix"});
    const auto path = request.at("spectrogram_path").get<std::string>();
    const auto frames = request.at("frames").get<std::uint64_t>();
    const auto mel_bins = request.value("mel_bins", std::uint64_t{80});
    auto write_audio = audio_artifact_writer(request);
    std::optional<std::vector<float>> cached;
    if (!timing.asset_loading_included)
        cached = read_float32(path);
    return measure(
        timing,
        [&]() {
            std::optional<std::vector<float>> loaded;
            if (!cached)
                loaded = read_float32(path);
            const auto& values = cached ? *cached : *loaded;
            if (values.size() != frames * mel_bins)
                throw std::invalid_argument(
                    "spectrogram_path length does not match frames*mel_bins");
            return task.run({{{values.data(), values.size()}, frames, mel_bins}}, config);
        },
        [&](const trtmc::AudioGenerationResult& result) {
            auto output = audio_observation(result);
            output["audio_artifact"] =
                write_audio(result.samples(), result.sample_rate(), result.channels());
            return output;
        });
}

std::vector<std::int32_t> read_int32(const std::string& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input)
        throw std::runtime_error("cannot read int32 binary file " + path);
    const std::string bytes{std::istreambuf_iterator<char>(input),
                            std::istreambuf_iterator<char>()};
    if (input.bad() || bytes.size() % sizeof(std::int32_t) != 0)
        throw std::runtime_error("invalid int32 binary file " + path);
    std::vector<std::int32_t> values(bytes.size() / sizeof(std::int32_t));
    if (!values.empty())
        std::memcpy(values.data(), bytes.data(), bytes.size());
    return values;
}

Json run_decode_audio_codes(const trtmc::Model& model, const Json& request, const Timing& timing,
                            const std::string& task_id) {
    if (task_id != trtmc::AudioCodebookTokensToAudio::kTask)
        throw std::invalid_argument("decode_audio_codes requires AudioCodebookTokensToAudio");
    const auto task = task_for_operation<trtmc::AudioCodebookTokensToAudio>(model, task_id);
    const auto config = sdk_config(request, task.config_fields(),
                                   {"codes_path", "codebooks", "frames", "_artifact_prefix"});
    const auto path = request.at("codes_path").get<std::string>();
    const auto codebooks = request.at("codebooks").get<std::uint64_t>();
    const auto frames = request.at("frames").get<std::uint64_t>();
    auto write_audio = audio_artifact_writer(request);
    std::optional<std::vector<std::int32_t>> cached;
    if (!timing.asset_loading_included)
        cached = read_int32(path);
    return measure(
        timing,
        [&]() {
            std::optional<std::vector<std::int32_t>> loaded;
            if (!cached)
                loaded = read_int32(path);
            const auto& codes = cached ? *cached : *loaded;
            if (codes.size() != codebooks * frames)
                throw std::invalid_argument("codes_path length does not match codebooks*frames");
            return task.run({{{codes.data(), codes.size()}, codebooks, frames}}, config);
        },
        [&](const trtmc::AudioGenerationResult& result) {
            auto output = audio_observation(result);
            output["audio_artifact"] =
                write_audio(result.samples(), result.sample_rate(), result.channels());
            return output;
        });
}

Json run_encode_spectrogram(const trtmc::Model& model, const Json& request, const Timing& timing,
                            const std::string& task_id) {
    if (task_id != trtmc::SpectrogramToFrameFeatures::kTask)
        throw std::invalid_argument("encode_spectrogram requires SpectrogramToFrameFeatures");
    const auto task = task_for_operation<trtmc::SpectrogramToFrameFeatures>(model, task_id);
    const auto config =
        sdk_config(request, task.config_fields(), {"spectrogram_path", "frames", "mel_bins"});
    const auto path = request.at("spectrogram_path").get<std::string>();
    const auto frames = request.at("frames").get<std::uint64_t>();
    const auto mel_bins = request.value("mel_bins", std::uint64_t{160});
    std::optional<std::vector<float>> cached;
    if (!timing.asset_loading_included)
        cached = read_float32(path);
    return measure(
        timing,
        [&]() {
            std::optional<std::vector<float>> loaded;
            if (!cached)
                loaded = read_float32(path);
            const auto& values = cached ? *cached : *loaded;
            if (values.size() != frames * mel_bins)
                throw std::invalid_argument(
                    "spectrogram_path length does not match frames*mel_bins");
            return task.run({{{values.data(), values.size()}, frames, mel_bins}}, config);
        },
        [](const trtmc::SpectrogramFrameFeaturesResult& result) {
            const auto matrix = result.features();
            return Json{{"encoded_spectrograms", 1},
                        {"values", json_values(matrix.values)},
                        {"shape", {matrix.rows, matrix.columns}}};
        });
}

Json run_matte(const trtmc::Model& model, const Json& request, const Timing& timing,
               const std::string& task_id) {
    if (task_id != trtmc::ImageTrimapToAlpha::kTask)
        throw std::invalid_argument("matte requires ImageTrimapToAlpha");
    check_batch_size(request, 1);
    const auto task = task_for_operation<trtmc::ImageTrimapToAlpha>(model, task_id);
    const auto config =
        sdk_config(request, task.config_fields(), {"image_path", "trimap_path", "batch_size"});
    const auto path = request.at("image_path").get<std::string>();
    auto make_trimap = [&](std::uint32_t height, std::uint32_t width) -> std::vector<std::uint8_t> {
        if (request.contains("trimap_path")) {
            const auto trimap_img = read_image(request.at("trimap_path").get<std::string>());
            if (static_cast<std::uint32_t>(trimap_img.height) != height ||
                static_cast<std::uint32_t>(trimap_img.width) != width)
                throw std::invalid_argument("trimap dimensions must match image dimensions");
            std::vector<std::uint8_t> states(static_cast<std::size_t>(height) * width, 1U);
            for (std::size_t i = 0; i < states.size(); ++i) {
                const float px = trimap_img.pixels[i * 3U];
                states[i] = px < 0.25F ? 0U : (px > 0.75F ? 2U : 1U);
            }
            return states;
        }
        // Deterministic default trimap matching
        // families/vitmatte/tests/test_e2e.py: top band background (0),
        // central foreground box (2), unknown border (1).
        std::vector<std::uint8_t> states(static_cast<std::size_t>(height) * width, 1U);
        const auto bg_rows = height / 8U;
        for (std::uint32_t r = 0; r < bg_rows; ++r)
            std::fill_n(states.data() + static_cast<std::size_t>(r) * width, width,
                        std::uint8_t{0});
        const auto fg_r0 = (height * 3U) / 8U, fg_r1 = (height * 5U) / 8U;
        const auto fg_c0 = (width * 3U) / 8U, fg_c1 = (width * 5U) / 8U;
        for (std::uint32_t r = fg_r0; r < fg_r1; ++r)
            std::fill_n(states.data() + static_cast<std::size_t>(r) * width + fg_c0, fg_c1 - fg_c0,
                        std::uint8_t{2});
        return states;
    };
    std::optional<Image> cached;
    std::vector<std::uint8_t> cached_trimap;
    if (!timing.asset_loading_included) {
        cached = read_image(path);
        cached_trimap = make_trimap(static_cast<std::uint32_t>(cached->height),
                                    static_cast<std::uint32_t>(cached->width));
    }
    return measure(
        timing,
        [&]() {
            std::optional<Image> loaded;
            std::vector<std::uint8_t> loaded_trimap;
            if (!cached) {
                loaded = read_image(path);
                loaded_trimap = make_trimap(static_cast<std::uint32_t>(loaded->height),
                                            static_cast<std::uint32_t>(loaded->width));
            }
            const Image& image = cached ? *cached : *loaded;
            const auto& trimap = cached ? cached_trimap : loaded_trimap;
            return task.run({sdk_image_view(image),
                             {{trimap.data(), trimap.size()},
                              static_cast<std::uint32_t>(image.height),
                              static_cast<std::uint32_t>(image.width)}},
                            config);
        },
        [](const trtmc::AlphaMatteResult& result) {
            const auto& view = result.view().alpha;
            return Json{{"matted_images", 1},
                        {"height", view.rows},
                        {"width", view.columns},
                        {"values", json_values(view.data, view.count)}};
        });
}

Json run_classify_audio(const trtmc::Model& model, const Json& request, const Timing& timing,
                        const std::string& task_id) {
    if (task_id != trtmc::AudioToClassScores::kTask)
        throw std::invalid_argument("classify_audio requires AudioToClassScores");
    const auto task = task_for_operation<trtmc::AudioToClassScores>(model, task_id);
    const auto config = sdk_config(request, task.config_fields(), {"audio_path"});
    const auto path = request.at("audio_path").get<std::string>();
    std::optional<trtmc::cli::io::LoadedAudio> cached;
    if (!timing.asset_loading_included)
        cached = trtmc::cli::io::read_wav_interleaved(path);
    return measure(
        timing,
        [&]() {
            std::optional<trtmc::cli::io::LoadedAudio> loaded;
            if (!cached)
                loaded = trtmc::cli::io::read_wav_interleaved(path);
            return task.run({audio_view(cached ? *cached : *loaded)}, config);
        },
        [](const trtmc::LabelScoresResult& result) {
            const auto scores = result.scores();
            auto labels = Json::array();
            for (auto label : result.labels())
                labels.push_back(std::string(label));
            Json output{{"classified_clips", 1},
                        {"scores", json_values(scores)},
                        {"score_kind", score_kind(result.kind())},
                        {"labels", std::move(labels)},
                        {"top_class", -1}};
            if (!scores.empty())
                output["top_class"] =
                    std::max_element(scores.begin(), scores.end()) - scores.begin();
            return output;
        });
}

// Every query against the one image (a zero-shot choice scores the image against each class
// prompt): one TextImageToRelevance call per query inside the timed call.
Json run_relevance(const trtmc::Model& model, const Json& request, const Timing& timing,
                   const std::string& task_id) {
    if (task_id != trtmc::TextImageToRelevance::kTask)
        throw std::invalid_argument("relevance requires TextImageToRelevance");
    const auto task = task_for_operation<trtmc::TextImageToRelevance>(model, task_id);
    const auto config =
        sdk_config(request, task.config_fields(), {"image_path", "queries", "image_format"});
    const auto path = request.at("image_path").get<std::string>();
    const auto queries = request.at("queries").get<std::vector<std::string>>();
    if (queries.empty())
        throw std::invalid_argument("relevance requires at least one query");
    // Multi-vector document runtimes (ColPali) take 8-bit RGB only; the 8-bit copy belongs to
    // asset loading.
    const bool uint8 = uint8_image_format(request);
    std::optional<Image> cached;
    std::vector<std::uint8_t> cached_bytes;
    if (!timing.asset_loading_included) {
        cached = read_image(path);
        if (uint8)
            cached_bytes = rgb8_pixels(*cached);
    }
    return measure(
        timing,
        [&]() {
            std::optional<Image> loaded;
            std::vector<std::uint8_t> loaded_bytes;
            if (!cached) {
                loaded = read_image(path);
                if (uint8)
                    loaded_bytes = rgb8_pixels(*loaded);
            }
            const Image& image = cached ? *cached : *loaded;
            const auto view = uint8 ? sdk_image_view(cached ? cached_bytes : loaded_bytes, image)
                                    : sdk_image_view(image);
            std::vector<float> scores;
            scores.reserve(queries.size());
            for (const auto& query : queries)
                scores.push_back(task.run({query, view}, config).score());
            return scores;
        },
        [&queries](const std::vector<float>& scores) {
            for (const float score : scores)
                if (!std::isfinite(score))
                    throw std::runtime_error("benchmark output contains a non-finite "
                                             "value");
            return Json{
                {"scored_pairs", scores.size()},
                {"scores", scores},
                {"queries", queries},
                {"top_class", std::max_element(scores.begin(), scores.end()) - scores.begin()}};
        });
}

trtmc::TextSource read_text_source(const Json& request);

// One audio clip for the audio Tasks: a WAV file (max_samples keeps its first frames, sample_rate
// resamples it linearly) or a deterministic synthetic chirp of synthetic_samples frames at
// sample_rate, for E2E cases that synthesize their signal. Loading is outside the timed call.
trtmc::cli::io::LoadedAudio load_audio_clip(const Json& request) {
    trtmc::cli::io::LoadedAudio audio;
    const auto rate =
        request.contains("sample_rate")
            ? std::optional<std::uint32_t>(request.at("sample_rate").get<std::uint32_t>())
            : std::nullopt;
    if (rate && *rate == 0)
        throw std::invalid_argument("sample_rate must be positive");
    if (request.contains("audio_path")) {
        audio = trtmc::cli::io::read_wav_interleaved(request.at("audio_path").get<std::string>());
        if (audio.channels <= 0 || audio.sample_rate <= 0)
            throw std::runtime_error("invalid audio input");
        const auto channels = static_cast<std::size_t>(audio.channels);
        if (request.contains("max_samples")) {
            const auto frames = request.at("max_samples").get<std::size_t>();
            if (frames == 0)
                throw std::invalid_argument("max_samples must be positive");
            if (audio.samples.size() > frames * channels)
                audio.samples.resize(frames * channels);
        }
        if (rate && static_cast<std::int32_t>(*rate) != audio.sample_rate) {
            const auto frames = audio.samples.size() / channels;
            const auto count =
                static_cast<std::size_t>(static_cast<double>(frames) * *rate / audio.sample_rate);
            if (frames == 0 || count == 0)
                throw std::invalid_argument("audio input is too short to resample");
            const double step = static_cast<double>(audio.sample_rate) / *rate;
            std::vector<float> resampled(count * channels);
            for (std::size_t i = 0; i < count; ++i) {
                const double position = static_cast<double>(i) * step;
                const auto left = std::min(static_cast<std::size_t>(position), frames - 1);
                const auto right = std::min(left + 1, frames - 1);
                const auto weight = static_cast<float>(position - static_cast<double>(left));
                for (std::size_t c = 0; c < channels; ++c)
                    resampled[i * channels + c] =
                        audio.samples[left * channels + c] * (1.0F - weight) +
                        audio.samples[right * channels + c] * weight;
            }
            audio.samples = std::move(resampled);
            audio.sample_rate = static_cast<std::int32_t>(*rate);
        }
        return audio;
    }
    const auto count = request.at("synthetic_samples").get<std::size_t>();
    if (count == 0 || !rate)
        throw std::invalid_argument("synthetic audio requires positive synthetic_samples and "
                                    "sample_rate");
    audio.sample_rate = static_cast<std::int32_t>(*rate);
    audio.channels = 1;
    audio.samples.resize(count);
    constexpr double kPi = 3.14159265358979323846;
    for (std::size_t i = 0; i < count; ++i) {
        const double t = static_cast<double>(i) / *rate;
        audio.samples[i] =
            static_cast<float>(0.2 * std::sin(2.0 * kPi * (220.0 * t + 340.0 * t * t)));
    }
    return audio;
}

constexpr std::initializer_list<std::string_view> kAudioClipFields = {
    "audio_path", "max_samples", "sample_rate", "synthetic_samples"};

Json run_transform_audio(const trtmc::Model& model, const Json& request, const Timing& timing,
                         const std::string& task_id) {
    if (task_id != trtmc::AudioToAudio::kTask)
        throw std::invalid_argument("transform_audio requires AudioToAudio");
    const auto task = task_for_operation<trtmc::AudioToAudio>(model, task_id);
    const auto config = sdk_config(request, task.config_fields(), kAudioClipFields);
    const auto audio = load_audio_clip(request);
    const auto input = input_summary(audio);
    return measure(
        timing, [&]() { return task.run({audio_view(audio)}, config); },
        [&](const trtmc::AudioGenerationResult& result) {
            auto output = audio_observation(result);
            input.add_to(output);
            return output;
        });
}

Json run_encode_audio_frames(const trtmc::Model& model, const Json& request, const Timing& timing,
                             const std::string& task_id) {
    if (task_id != trtmc::AudioToFrameFeatures::kTask)
        throw std::invalid_argument("encode_audio_frames requires AudioToFrameFeatures");
    const auto task = task_for_operation<trtmc::AudioToFrameFeatures>(model, task_id);
    const auto config = sdk_config(request, task.config_fields(), kAudioClipFields);
    const auto audio = load_audio_clip(request);
    const auto input = input_summary(audio);
    return measure(
        timing, [&]() { return task.run({audio_view(audio)}, config); },
        [&](const trtmc::AudioFrameFeaturesResult& result) {
            const auto matrix = result.features();
            Json output{{"encoded_clips", 1},
                        {"feature_frames", matrix.rows},
                        {"values", json_values(matrix.values)},
                        {"shape", {matrix.rows, matrix.columns}},
                        {"sample_rate", result.sample_rate()},
                        {"frame_stride_samples", result.frame_stride_samples()}};
            input.add_to(output);
            return output;
        });
}

// Every clip of the case, one public call per clip inside the timed call.
Json run_embed_speaker(const trtmc::Model& model, const Json& request, const Timing& timing,
                       const std::string& task_id) {
    if (task_id != trtmc::AudioToSpeakerEmbedding::kTask)
        throw std::invalid_argument("embed_speaker requires AudioToSpeakerEmbedding");
    const auto task = task_for_operation<trtmc::AudioToSpeakerEmbedding>(model, task_id);
    const auto config = sdk_config(request, task.config_fields(), {"clips"});
    const auto& specs = request.at("clips");
    if (!specs.is_array() || specs.empty())
        throw std::invalid_argument("embed_speaker requires a nonempty clips array");
    std::vector<trtmc::cli::io::LoadedAudio> clips;
    double seconds = 0.0;
    for (const auto& spec : specs) {
        clips.push_back(load_audio_clip(spec));
        const auto& clip = clips.back();
        seconds += static_cast<double>(clip.samples.size()) / clip.channels / clip.sample_rate;
    }
    return measure(
        timing,
        [&]() {
            std::vector<trtmc::SemanticEmbeddingResult> results;
            results.reserve(clips.size());
            for (const auto& clip : clips)
                results.push_back(task.run({audio_view(clip)}, config));
            return results;
        },
        [&](const std::vector<trtmc::SemanticEmbeddingResult>& results) {
            Json embeddings = Json::array();
            std::uint64_t elements = 0;
            for (const auto& result : results) {
                embeddings.push_back(json_values(result.values()));
                elements += result.values().size();
            }
            return Json{{"embedding_vectors", results.size()},
                        {"embedding_elements", elements},
                        {"input_audio_seconds", seconds},
                        {"embeddings", std::move(embeddings)}};
        });
}

Json run_answer_context(const trtmc::Model& model, const Json& request, const Timing& timing,
                        const std::string& task_id) {
    if (task_id != trtmc::ContextQuestionAnswering::kTask)
        throw std::invalid_argument("answer_context requires ContextQuestionAnswering");
    const auto task = task_for_operation<trtmc::ContextQuestionAnswering>(model, task_id);
    const auto config = sdk_config(request, task.config_fields(), {"question", "context"});
    const trtmc::ContextQuestionAnsweringRequest input{request.at("question").get<std::string>(),
                                                       request.at("context").get<std::string>()};
    return measure(
        timing, [&]() { return task.run(input, config); },
        [](const trtmc::ContextQuestionAnsweringResult& result) {
            return text_observation(result);
        });
}

Json run_generate_protein_text(const trtmc::Model& model, const Json& request, const Timing& timing,
                               const std::string& task_id) {
    if (task_id != trtmc::ProteinTextToText::kTask)
        throw std::invalid_argument("generate_protein_text requires ProteinTextToText");
    const auto task = task_for_operation<trtmc::ProteinTextToText>(model, task_id);
    const auto config =
        sdk_config(request, task.config_fields(),
                   {"amino_acids", "prompt", "structure_encoding", "structure_tokens"});
    trtmc::ProteinTextToTextRequest input{{request.at("amino_acids").get<std::string>(), {}},
                                          request.at("prompt").get<std::string>()};
    if (request.contains("structure_tokens") != request.contains("structure_encoding"))
        throw std::invalid_argument("structure_tokens and structure_encoding go together");
    if (request.contains("structure_tokens"))
        input.protein.structure =
            trtmc::ProteinStructureInput{request.at("structure_encoding").get<std::string>(),
                                         request.at("structure_tokens").get<std::string>()};
    return measure(
        timing, [&]() { return task.run(input, config); },
        [](const trtmc::TextContinuationResult& result) { return text_observation(result); });
}

struct TokenSequenceInput {
    std::vector<std::int32_t> token_ids;
    std::vector<std::uint8_t> attention_mask;
    trtmc::LanguageTokenSequence view() const {
        return {{token_ids.data(), token_ids.size()},
                {attention_mask.data(), attention_mask.size()}};
    }
};

TokenSequenceInput token_sequence(const Json& value, const char* name) {
    TokenSequenceInput result;
    result.token_ids = value.at("token_ids").get<std::vector<std::int32_t>>();
    if (result.token_ids.empty())
        throw std::invalid_argument(std::string(name) + " requires nonempty token_ids");
    if (value.contains("attention_mask")) {
        result.attention_mask = value.at("attention_mask").get<std::vector<std::uint8_t>>();
        if (result.attention_mask.size() != result.token_ids.size())
            throw std::invalid_argument(std::string(name) + " attention_mask must match token_ids");
    }
    return result;
}

Json token_axis_observation(const trtmc_token_axis_states_view_v1& axis) {
    const auto& states = axis.last_hidden_state;
    return {{"shape", {states.rows, states.columns}},
            {"values", json_values(states.data, states.count)},
            {"token_ids", json_values(axis.token_ids.data, axis.token_ids.size)},
            {"attention_mask", json_values(axis.attention_mask.data, axis.attention_mask.count)}};
}

Json run_encode_decode_states(const trtmc::Model& model, const Json& request, const Timing& timing,
                              const std::string& task_id) {
    if (task_id != trtmc::TextEncoderDecoderHiddenStates::kTask)
        throw std::invalid_argument("encode_decode_states requires TextEncoderDecoderHiddenStates");
    const auto task = task_for_operation<trtmc::TextEncoderDecoderHiddenStates>(model, task_id);
    const auto config = sdk_config(request, task.config_fields(), {"source", "decoder"});
    const auto source = token_sequence(request.at("source"), "source");
    const auto decoder = token_sequence(request.at("decoder"), "decoder");
    return measure(
        timing, [&]() { return task.run({source.view(), decoder.view()}, config); },
        [](const trtmc::EncoderDecoderStatesResult& result) {
            const auto view = result.view();
            return Json{{"encoded_pairs", 1},
                        {"state_tokens",
                         view.encoder.last_hidden_state.rows + view.decoder.last_hidden_state.rows},
                        {"encoder", token_axis_observation(view.encoder)},
                        {"decoder", token_axis_observation(view.decoder)}};
        });
}

Json run_token_scores(const trtmc::Model& model, const Json& request, const Timing& timing,
                      const std::string& task_id) {
    if (task_id != trtmc::MaskedTextToTokenScores::kTask)
        throw std::invalid_argument("token_scores requires MaskedTextToTokenScores");
    const auto task = task_for_operation<trtmc::MaskedTextToTokenScores>(model, task_id);
    const auto config = sdk_config(request, task.config_fields(), {"prompt", "token_ids"});
    const auto text = read_text_source(request);
    return measure(
        timing, [&]() { return task.run({text}, config); },
        [](const trtmc::VocabularyScoresResult& result) {
            const auto logits = result.logits();
            return Json{{"scored_sequences", 1},
                        {"logits", json_values(logits.values)},
                        {"logits_shape", {logits.rows, logits.columns}},
                        {"vocabulary_id", std::string(result.vocabulary_id())}};
        });
}

// One point cloud (row-major float32 [num_points, input_dim]) to one class per point.
Json embedding_observation(const trtmc::SemanticEmbeddingResult& result) {
    return Json{{"embedding_vectors", 1},
                {"embedding_elements", result.values().size()},
                {"dim", result.values().size()},
                {"values", json_values(result.values())},
                {"embedding_space", std::string(result.embedding_space())},
                {"pooling", std::string(result.pooling())},
                {"normalization", std::string(result.normalization())}};
}

Json run_embed_image(const trtmc::Model& model, const Json& request, const Timing& timing,
                     const std::string& task_id) {
    check_batch_size(request, 1);
    const auto path = request.at("image_path").get<std::string>();
    std::optional<Image> cached;
    if (!timing.asset_loading_included)
        cached = read_image(path);
    auto with_image = [&](auto make_input, const auto& task, const trtmc::Config& config) {
        return measure(
            timing,
            [&]() {
                std::optional<Image> loaded;
                if (!cached)
                    loaded = read_image(path);
                return task.run(make_input(sdk_image_view(cached ? *cached : *loaded)), config);
            },
            embedding_observation);
    };
    if (task_id == trtmc::ImageTextToEmbedding::kTask) {
        const auto task = task_for_operation<trtmc::ImageTextToEmbedding>(model, task_id);
        const auto config =
            sdk_config(request, task.config_fields(), {"image_path", "text", "batch_size"});
        const auto text = request.at("text").get<std::string>();
        return with_image(
            [&](trtmc::ImageInput image) {
                return trtmc::ImageTextToEmbeddingRequest{std::move(image), text};
            },
            task, config);
    }
    if (request.contains("text"))
        throw std::invalid_argument("embedding text requires ImageTextToEmbedding");
    const auto task = task_for_operation<trtmc::ImageToEmbedding>(model, task_id);
    const auto config = sdk_config(request, task.config_fields(), {"image_path", "batch_size"});
    return with_image(
        [](trtmc::ImageInput image) { return trtmc::ImageToEmbeddingRequest{std::move(image)}; },
        task, config);
}

Json run_match_keypoints(const trtmc::Model& model, const Json& request, const Timing& timing,
                         const std::string& task_id) {
    const auto task = task_for_operation<trtmc::ImagesToKeypointMatches>(model, task_id);
    const auto config =
        sdk_config(request, task.config_fields(), {"first_image_path", "second_image_path"});
    const auto first_path = request.at("first_image_path").get<std::string>();
    const auto second_path = request.at("second_image_path").get<std::string>();
    auto read = [&]() { return std::make_pair(read_image(first_path), read_image(second_path)); };
    std::optional<std::pair<Image, Image>> cached;
    if (!timing.asset_loading_included)
        cached = read();
    return measure(
        timing,
        [&]() {
            std::optional<std::pair<Image, Image>> loaded;
            if (!cached)
                loaded = read();
            const auto& images = cached ? *cached : *loaded;
            return task.run({sdk_image_view(images.first), sdk_image_view(images.second)}, config);
        },
        [](const trtmc::KeypointMatchesResult& result) {
            const auto& view = result.view();
            Json matches = Json::array();
            for (std::uint64_t i = 0; i < view.count; ++i) {
                const auto& match = view.matches[i];
                matches.push_back({{"first", {match.first.x, match.first.y}},
                                   {"second", {match.second.x, match.second.y}},
                                   {"first_index", match.first_index},
                                   {"second_index", match.second_index},
                                   {"score", match.score}});
            }
            return Json{{"image_pairs", 1},
                        {"keypoint_matches", view.count},
                        {"first_keypoint_count", view.first_keypoint_count},
                        {"second_keypoint_count", view.second_keypoint_count},
                        {"matches", std::move(matches)}};
        });
}

// Exemplar class IDs: a raw little-endian int32 map (.i32) with the exemplar image's
// dimensions, or a label image whose first channel holds each pixel's class ID.
std::vector<std::int32_t> read_exemplar_labels(const std::string& path, const Image& exemplar) {
    const auto pixels =
        static_cast<std::size_t>(exemplar.height) * static_cast<std::size_t>(exemplar.width);
    if (std::filesystem::path(path).extension() == ".i32") {
        std::ifstream input(path, std::ios::binary | std::ios::ate);
        if (!input)
            throw std::runtime_error("cannot read exemplar labels " + path);
        if (static_cast<std::uint64_t>(input.tellg()) != pixels * sizeof(std::int32_t))
            throw std::invalid_argument("exemplar labels must match the exemplar image size");
        std::vector<std::int32_t> labels(pixels);
        input.seekg(0);
        input.read(reinterpret_cast<char*>(labels.data()),
                   static_cast<std::streamsize>(pixels * sizeof(std::int32_t)));
        if (!input)
            throw std::runtime_error("truncated exemplar labels " + path);
        return labels;
    }
    const auto image = read_image(path);
    if (image.height != exemplar.height || image.width != exemplar.width)
        throw std::invalid_argument("exemplar labels must match the exemplar image size");
    std::vector<std::int32_t> labels(pixels);
    for (std::size_t i = 0; i < pixels; ++i)
        labels[i] = static_cast<std::int32_t>(std::lround(image.pixels[i * 3] * 255.0F));
    return labels;
}

Json run_segment_exemplar(const trtmc::Model& model, const Json& request, const Timing& timing,
                          const std::string& task_id) {
    check_batch_size(request, 1);
    const auto task =
        task_for_operation<trtmc::ImageMaskExemplarToSemanticSegmentation>(model, task_id);
    const auto config =
        sdk_config(request, task.config_fields(),
                   {"image_path", "exemplar_image_path", "exemplar_mask_path", "batch_size"});
    struct Inputs {
        Image image, exemplar;
        std::vector<std::int32_t> labels;
    };
    auto read = [&]() {
        Inputs inputs{read_image(request.at("image_path").get<std::string>()),
                      read_image(request.at("exemplar_image_path").get<std::string>()),
                      {}};
        inputs.labels = read_exemplar_labels(request.at("exemplar_mask_path").get<std::string>(),
                                             inputs.exemplar);
        return inputs;
    };
    std::optional<Inputs> cached;
    if (!timing.asset_loading_included)
        cached = read();
    return measure(
        timing,
        [&]() {
            std::optional<Inputs> loaded;
            if (!cached)
                loaded = read();
            const auto& inputs = cached ? *cached : *loaded;
            return task.run({sdk_image_view(inputs.image),
                             sdk_image_view(inputs.exemplar),
                             {{inputs.labels.data(), inputs.labels.size()},
                              static_cast<std::uint32_t>(inputs.exemplar.height),
                              static_cast<std::uint32_t>(inputs.exemplar.width)}},
                            config);
        },
        [](const trtmc::SemanticSegmentationResult& result) {
            const auto& view = result.view();
            return Json{{"segmented_images", 1},
                        {"mask_pixels", view.pixel_count},
                        {"height", view.height},
                        {"width", view.width},
                        {"mask", json_values(view.labels, view.pixel_count)},
                        {"class_ids", json_values(view.class_ids.data, view.class_ids.size)},
                        {"class_names", json_strings(view.class_names)}};
        });
}

template <class T>
std::vector<T> optional_values(const Json& request, const char* name) {
    return request.contains(name) ? request.at(name).get<std::vector<T>>() : std::vector<T>{};
}

// Seeded standard-normal or uniform rows for cases whose E2E draws synthetic inputs.
std::vector<float> seeded_values(std::mt19937_64& generator, std::size_t count, bool normal,
                                 float low = 0.0F, float high = 1.0F) {
    std::vector<float> values(count);
    std::normal_distribution<float> gaussian;
    std::uniform_real_distribution<float> uniform(low, high);
    for (auto& value : values)
        value = normal ? gaussian(generator) : uniform(generator);
    return values;
}

Json run_region_pretraining_scores(const trtmc::Model& model, const Json& request,
                                   const Timing& timing, const std::string& task_id) {
    const auto task =
        task_for_operation<trtmc::TextRegionFeaturesToPretrainingScores>(model, task_id);
    const auto config =
        sdk_config(request, task.config_fields(),
                   {"token_ids", "text_attention_mask", "text_segment_ids", "region_attention_mask",
                    "region_segment_ids", "alignment", "region_count", "region_width",
                    "region_seed", "region_features_path"});
    const auto token_ids = request.at("token_ids").get<std::vector<std::int64_t>>();
    const auto text_mask = optional_values<std::uint8_t>(request, "text_attention_mask");
    const auto text_segments = optional_values<std::int64_t>(request, "text_segment_ids");
    const auto region_mask = optional_values<std::uint8_t>(request, "region_attention_mask");
    const auto region_segments = optional_values<std::int64_t>(request, "region_segment_ids");
    std::vector<std::int64_t> alignment;
    std::uint64_t alignment_columns = 0;
    if (request.contains("alignment")) {
        for (const auto& row : request.at("alignment")) {
            const auto values = row.get<std::vector<std::int64_t>>();
            alignment_columns = values.size();
            alignment.insert(alignment.end(), values.begin(), values.end());
        }
    }
    const auto rows = request.at("region_count").get<std::uint64_t>();
    const auto columns = request.at("region_width").get<std::uint64_t>();
    auto read = [&]() {
        if (request.contains("region_features_path"))
            return read_float32(request.at("region_features_path").get<std::string>());
        std::mt19937_64 generator(request.value("region_seed", std::uint64_t{0}));
        return seeded_values(generator, static_cast<std::size_t>(rows * columns), true);
    };
    std::optional<std::vector<float>> cached;
    if (!timing.asset_loading_included)
        cached = read();
    return measure(
        timing,
        [&]() {
            std::optional<std::vector<float>> loaded;
            if (!cached)
                loaded = read();
            const auto& features = cached ? *cached : *loaded;
            if (features.size() != rows * columns)
                throw std::invalid_argument("region features must have region_count rows of "
                                            "region_width values");
            trtmc::TextRegionFeaturesToPretrainingScoresRequest input;
            input.token_ids = {token_ids.data(), token_ids.size()};
            input.text_attention_mask = {text_mask.data(), text_mask.size()};
            input.text_segment_ids = {text_segments.data(), text_segments.size()};
            input.region_features = {{features.data(), features.size()}, rows, columns};
            input.region_attention_mask = {region_mask.data(), region_mask.size()};
            input.region_segment_ids = {region_segments.data(), region_segments.size()};
            input.alignment = {alignment.data(), alignment.size()};
            input.alignment_columns = alignment_columns;
            return task.run(input, config);
        },
        [](const trtmc::RegionPretrainingScoresResult& result) {
            const auto logits = result.token_logits();
            Json labels = Json::array();
            for (const auto label : result.relation_labels())
                labels.push_back(std::string(label));
            return Json{{"scored_sequences", 1},
                        {"token_logits_shape", {logits.rows, logits.columns}},
                        {"relation_scores", json_values(result.relation_scores())},
                        {"relation_labels", std::move(labels)}};
        });
}

Json run_predict_trajectory(const trtmc::Model& model, const Json& request, const Timing& timing,
                            const std::string& task_id) {
    const auto task = task_for_operation<trtmc::TrajectoryToControlPredictions>(model, task_id);
    const auto config =
        sdk_config(request, task.config_fields(),
                   {"states", "actions", "returns_to_go", "timesteps", "attention_mask", "length",
                    "state_dim", "action_dim", "seed", "start_timestep"});
    struct Matrix {
        std::vector<float> values;
        std::uint64_t rows{0}, columns{0};
        trtmc::FloatMatrixView view() const {
            return {{values.data(), values.size()}, rows, columns};
        }
    };
    auto rows_of = [&](const char* name) {
        Matrix matrix;
        for (const auto& row : request.at(name)) {
            const auto values = row.get<std::vector<float>>();
            if (matrix.rows && values.size() != matrix.columns)
                throw std::invalid_argument(std::string(name) + " rows must have equal widths");
            matrix.columns = values.size();
            matrix.values.insert(matrix.values.end(), values.begin(), values.end());
            ++matrix.rows;
        }
        return matrix;
    };
    Matrix states, actions, returns;
    std::vector<std::int64_t> timesteps;
    if (request.contains("states")) {
        states = rows_of("states");
        actions = rows_of("actions");
        returns = rows_of("returns_to_go");
        timesteps = request.at("timesteps").get<std::vector<std::int64_t>>();
    } else {
        // Seeded rows with the E2E's distributions: normal states, uniform actions and returns.
        const auto length = request.at("length").get<std::uint64_t>();
        const auto state_dim = request.at("state_dim").get<std::uint64_t>();
        const auto action_dim = request.at("action_dim").get<std::uint64_t>();
        std::mt19937_64 generator(request.value("seed", std::uint64_t{0}));
        states = {seeded_values(generator, length * state_dim, true), length, state_dim};
        actions = {seeded_values(generator, length * action_dim, false, -1.0F, 1.0F), length,
                   action_dim};
        returns = {seeded_values(generator, length, false, 0.0F, 5.0F), length, 1};
        const auto start = request.value("start_timestep", std::int64_t{0});
        for (std::uint64_t i = 0; i < length; ++i)
            timesteps.push_back(start + static_cast<std::int64_t>(i));
    }
    const auto mask = optional_values<std::uint8_t>(request, "attention_mask");
    const trtmc::TrajectoryToControlPredictionsRequest input{states.view(),
                                                             actions.view(),
                                                             returns.view(),
                                                             {timesteps.data(), timesteps.size()},
                                                             {mask.data(), mask.size()}};
    return measure(
        timing, [&]() { return task.run(input, config); },
        [](const trtmc::TrajectoryControlPredictionsResult& result) {
            const auto shape = [](const trtmc::FloatMatrixView& matrix) {
                return Json::array({matrix.rows, matrix.columns});
            };
            const auto predicted = result.actions();
            return Json{{"trajectory_rows", predicted.rows},
                        {"actions", json_values(predicted.values)},
                        {"actions_shape", shape(predicted)},
                        {"states_shape", shape(result.states())},
                        {"returns_to_go_shape", shape(result.returns_to_go())}};
        });
}

Json run_segment_points(const trtmc::Model& model, const Json& request, const Timing& timing,
                        const std::string& task_id) {
    const auto task = task_for_operation<trtmc::PointsToSemanticSegmentation>(model, task_id);
    const auto config =
        sdk_config(request, task.config_fields(), {"points_path", "num_points", "input_dim"});
    const auto path = request.at("points_path").get<std::string>();
    const auto num_points = request.at("num_points").get<std::uint32_t>();
    const auto input_dim = request.value("input_dim", std::uint32_t{9});
    std::optional<std::vector<float>> cached;
    if (!timing.asset_loading_included)
        cached = read_float32(path);
    return measure(
        timing,
        [&]() {
            std::optional<std::vector<float>> loaded;
            if (!cached)
                loaded = read_float32(path);
            const auto& points = cached ? *cached : *loaded;
            return task.run({{points.data(), points.size()}, num_points, input_dim}, config);
        },
        [](const trtmc::PointsToSemanticSegmentationResult& result) {
            const auto view = result.view();
            if (!view.labels && view.num_points)
                throw std::runtime_error("point-cloud segmentation returned no labels");
            return Json{{"segmented_points", view.num_points},
                        {"num_classes", view.num_classes},
                        {"labels", json_values(view.labels, view.num_points)}};
        });
}

template <class Result>
Json image_token_observation(const Result& result) {
    const auto matrix = result.features();
    auto tokens = Json::array();
    for (const auto& token : result.tokens()) {
        Json item;
        if (token.role == TRTMC_IMAGE_TOKEN_CLASS)
            item["role"] = "class";
        else if (token.role == TRTMC_IMAGE_TOKEN_REGISTER)
            item["role"] = "register";
        else if (token.role == TRTMC_IMAGE_TOKEN_GLOBAL_POOLED)
            item["role"] = "global_pooled";
        else if (token.role == TRTMC_IMAGE_TOKEN_PATCH)
            item = {
                {"role", "patch"},
                {"grid_row", token.grid_row},
                {"grid_column", token.grid_column},
                {"source_normalized_box", {token.x_min, token.y_min, token.x_max, token.y_max}}};
        else
            throw std::runtime_error("unknown image token role");
        tokens.push_back(std::move(item));
    }
    return {{"processed_images", 1},
            {"feature_elements", matrix.values.size()},
            {"last_hidden_state", json_values(matrix.values)},
            {"last_hidden_state_shape", {1, matrix.rows, matrix.columns}},
            {"axes", {"batch", "token", "feature"}},
            {"tokens", std::move(tokens)},
            {"grid_shape", {result.grid_rows(), result.grid_columns()}}};
}
Json image_feature_observation(const trtmc::ImageTokenFeaturesResult& result) {
    return image_token_observation(result);
}
Json image_feature_observation(const trtmc::ImageTokenAndPooledFeaturesResult& result) {
    auto output = image_token_observation(result);
    output["feature_elements"] = result.features().values.size() + result.pooled_values().size();
    output["pooler_output"] = json_values(result.pooled_values());
    output["pooler_output_shape"] = {1, result.pooled_values().size()};
    output["pooling"] = std::string(result.pooling());
    output["normalization"] = std::string(result.normalization());
    return output;
}
Json image_feature_observation(const trtmc::PooledFeaturesResult& result) {
    return {{"processed_images", 1},
            {"feature_elements", result.values().size()},
            {"pooler_output", json_values(result.values())},
            {"pooler_output_shape", {1, result.values().size()}},
            {"pooling", std::string(result.pooling())},
            {"normalization", std::string(result.normalization())}};
}
Json image_feature_observation(const trtmc::SpatialFeaturesResult& result) {
    auto maps = Json::array();
    std::uint64_t elements = 0;
    for (const auto& map : result.maps()) {
        elements += map.count;
        maps.push_back({{"name", std::string(trtmc::detail::string_view(map.name))},
                        {"values", json_values(map.values, map.count)},
                        {"shape", {map.channels, map.height, map.width}},
                        {"axes", {"channel", "y", "x"}},
                        {"stride_y", map.stride_y},
                        {"stride_x", map.stride_x}});
    }
    const auto transform = result.source_to_processed();
    return {{"processed_images", 1},
            {"feature_elements", elements},
            {"maps", std::move(maps)},
            {"processed_image_height", result.processed_image_height()},
            {"processed_image_width", result.processed_image_width()},
            {"source_to_processed",
             {{"scale_x", transform.scale_x},
              {"scale_y", transform.scale_y},
              {"offset_x", transform.offset_x},
              {"offset_y", transform.offset_y},
              {"coordinates", "image_edges"}}}};
}

Json run_extract_features(const trtmc::Model& model, const Json& request, const Timing& timing,
                          const std::string& task_id) {
    check_batch_size(request, 1);
    const auto path = request.at("image_path").get<std::string>();
    std::optional<Image> cached;
    if (!timing.asset_loading_included)
        cached = read_image(path);
    auto run = [&](const auto& task) {
        const auto config = sdk_config(request, task.config_fields(), {"image_path", "batch_size"});
        return measure(
            timing,
            [&]() {
                std::optional<Image> loaded;
                if (!cached)
                    loaded = read_image(path);
                return task.run({sdk_image_view(cached ? *cached : *loaded)}, config);
            },
            [](const auto& result) { return image_feature_observation(result); });
    };
    const auto primary = task_id;
    if (primary == trtmc::ImageToTokenAndPooledFeatures::kTask)
        return run(task_for_operation<trtmc::ImageToTokenAndPooledFeatures>(model, task_id));
    if (primary == trtmc::ImageToTokenFeatures::kTask)
        return run(task_for_operation<trtmc::ImageToTokenFeatures>(model, task_id));
    if (primary == trtmc::ImageToPooledFeatures::kTask)
        return run(task_for_operation<trtmc::ImageToPooledFeatures>(model, task_id));
    if (primary == trtmc::ImageToSpatialFeatures::kTask)
        return run(task_for_operation<trtmc::ImageToSpatialFeatures>(model, task_id));
    throw std::invalid_argument("extract_features requires an image feature Task");
}

trtmc::TextSource read_text_source(const Json& request) {
    if (request.contains("prompt") == request.contains("token_ids"))
        throw std::invalid_argument("text source requires exactly one prompt or token_ids "
                                    "input");
    trtmc::TextSource source;
    if (request.contains("prompt")) {
        source = request.at("prompt").get<std::string>();
    } else {
        const auto& raw = request.at("token_ids");
        if (!raw.is_array())
            throw std::invalid_argument("token_ids must be an int32 array");
        std::vector<int32_t> ids;
        for (const auto& value : raw) {
            if (!value.is_number_integer() ||
                (value.is_number_unsigned() && value.get<uint64_t>() > INT32_MAX) ||
                (!value.is_number_unsigned() &&
                 (value.get<int64_t>() < INT32_MIN || value.get<int64_t>() > INT32_MAX)))
                throw std::invalid_argument("token_ids must contain int32 values");
            ids.push_back(value.get<int32_t>());
        }
        source = std::move(ids);
    }
    return source;
}

Json run_head_scores(const trtmc::Model& model, const Json& request, const Timing& timing,
                     const std::string& task_id) {
    check_batch_size(request, 1);
    const auto source = read_text_source(request);
    const auto task = task_for_operation<trtmc::TextToHeadScores>(model, task_id);
    const auto config =
        sdk_config(request, task.config_fields(), {"prompt", "token_ids", "batch_size"});
    return measure(
        timing, [&]() { return task.run({source}, config); },
        [](const trtmc::HeadScoresResult& result) {
            return Json{{"head_score_tensors", 1},
                        {"head_score_values", result.values().size()},
                        {"values", json_values(result.values())},
                        {"shape", json_values(result.shape())},
                        {"score_kind", score_kind(result.kind())},
                        {"pooling", std::string(result.pooling())},
                        {"normalization", std::string(result.normalization())}};
        });
}

Json run_encode(const trtmc::Model& model, const Json& request, const Timing& timing,
                const std::string& task_id) {
    check_batch_size(request, 1);
    const auto source = read_text_source(request);
    const auto primary = task_id;
    if (primary == trtmc::TextToPooledFeatures::kTask) {
        const auto task = task_for_operation<trtmc::TextToPooledFeatures>(model, task_id);
        const auto config =
            sdk_config(request, task.config_fields(), {"prompt", "token_ids", "batch_size"});
        return measure(
            timing, [&]() { return task.run({source}, config); },
            [](const trtmc::PooledFeaturesResult& result) {
                return Json{{"embedding_vectors", 1},
                            {"embedding_elements", result.values().size()},
                            {"dim", result.values().size()},
                            {"values", json_values(result.values())},
                            {"feature_kind", "pooled"},
                            {"pooling", std::string(result.pooling())},
                            {"normalization", std::string(result.normalization())}};
            });
    }
    if (primary != trtmc::TextToTokenFeatures::kTask)
        throw std::invalid_argument("encode requires a pooled or token feature Task");
    const auto task = task_for_operation<trtmc::TextToTokenFeatures>(model, task_id);
    const auto config =
        sdk_config(request, task.config_fields(), {"prompt", "token_ids", "batch_size"});
    return measure(
        timing, [&]() { return task.run({source}, config); },
        [](const trtmc::TokenFeaturesResult& result) {
            const auto matrix = result.features();
            auto tokens = Json::array();
            for (const auto& token : result.tokens()) {
                Json item{{"token_id", token.token_id},
                          {"input_index", token.input_index},
                          {"token_index", token.token_index}};
                item["byte_offsets"] = token.has_byte_offsets
                                           ? Json::array({token.byte_begin, token.byte_end})
                                           : Json(nullptr);
                tokens.push_back(std::move(item));
            }
            return Json{
                {"embedding_vectors", 1},       {"embedding_elements", matrix.values.size()},
                {"dim", matrix.columns},        {"shape", {matrix.rows, matrix.columns}},
                {"axes", {"token", "feature"}}, {"values", json_values(matrix.values)},
                {"tokens", std::move(tokens)},  {"feature_kind", "token"}};
        });
}

Json run_embed(const trtmc::Model& model, const Json& request, const Timing& timing,
               const std::string& task_id) {
    if (task_id != trtmc::TextToEmbedding::kTask)
        throw std::invalid_argument("embed requires TextToEmbedding");
    check_batch_size(request, 1);
    const auto task = task_for_operation<trtmc::TextToEmbedding>(model, task_id);
    const auto config = sdk_config(request, task.config_fields(), {"prompt", "role", "batch_size"});
    const auto prompt = request.at("prompt").get<std::string>();
    auto role = trtmc::EmbeddingRole::Default;
    if (request.contains("role")) {
        const auto name = request.at("role").get<std::string>();
        if (name == "query")
            role = trtmc::EmbeddingRole::Query;
        else if (name == "document")
            role = trtmc::EmbeddingRole::Document;
        else if (name != "default")
            throw std::invalid_argument("invalid embedding role");
    }
    return measure(
        timing, [&]() { return task.run({prompt, role}, config); },
        [](const trtmc::SemanticEmbeddingResult& result) {
            return Json{{"embedding_vectors", 1},
                        {"embedding_elements", result.values().size()},
                        {"dim", result.values().size()},
                        {"values", json_values(result.values())},
                        {"embedding_space", std::string(result.embedding_space())},
                        {"pooling", std::string(result.pooling())},
                        {"normalization", std::string(result.normalization())}};
        });
}

Json run_rerank(const trtmc::Model& model, const Json& request, const Timing& timing,
                const std::string& task_id) {
    if (task_id != trtmc::TextQueryDocumentsToRelevance::kTask)
        throw std::invalid_argument("document-list rerank requires "
                                    "TextQueryDocumentsToRelevance");
    const auto task = task_for_operation<trtmc::TextQueryDocumentsToRelevance>(model, task_id);
    const auto config = sdk_config(request, task.config_fields(), {"query", "documents"});
    const auto query = request.at("query").get<std::string>();
    const auto documents = request.at("documents").get<std::vector<std::string>>();
    return measure(
        timing, [&]() { return task.run({query, documents}, config); },
        [&](const trtmc::DocumentRelevanceResult& result) {
            return Json{{"documents", documents.size()},
                        {"scores", json_values(result.scores())},
                        {"score_kind", score_kind(result.kind())},
                        {"order", "input_documents"}};
        });
}

Json action_sequence_observation(const trtmc_action_sequence_view_v1& view) {
    const auto& schema = view.schema;
    Json spans = Json::array();
    for (std::uint64_t i = 0; i < view.frame_span_count; ++i)
        spans.push_back({{"begin", view.frame_spans[i].begin}, {"end", view.frame_spans[i].end}});
    return {
        {"action_steps", view.values.rows},
        {"action_dim", view.values.columns},
        {"action_values", view.values.count},
        {"actions", json_values(view.values.data, view.values.count)},
        {"axes", {"step", "action_component"}},
        {"schema",
         {{"domain", std::string(trtmc::detail::string_view(schema.domain))},
          {"component_names", json_strings(schema.component_names)},
          {"units", json_strings(schema.units)},
          {"coordinate_frame", std::string(trtmc::detail::string_view(schema.coordinate_frame))},
          {"normalization", std::string(trtmc::detail::string_view(schema.normalization))}}},
        {"timestamps_seconds",
         json_values(view.timestamps_seconds.data, view.timestamps_seconds.size)},
        {"frame_spans", std::move(spans)}};
}

Json run_control_queue(const trtmc::Model& model, const Json& request, const Timing& timing,
                       const std::string& task_id) {
    const auto task = task_for_operation<trtmc::ImageStateActionQueue>(model, task_id);
    const auto fields = task.config_fields();
    const auto config = sdk_config(request, fields, {"observations"});
    const auto& observations = request.at("observations");
    if (!observations.is_array() || observations.empty())
        throw std::invalid_argument("action queue requires nonempty observations");
    std::vector<trtmc::Config> step_config;
    for (const auto& item : observations)
        step_config.push_back(sdk_config(item, fields, {"image_path", "state_path"}));
    using Input = std::pair<Image, std::vector<float>>;
    auto read = [&]() {
        std::vector<Input> inputs;
        inputs.reserve(observations.size());
        for (const auto& item : observations)
            inputs.emplace_back(read_image(item.at("image_path").get<std::string>()),
                                read_float32(item.at("state_path").get<std::string>()));
        return inputs;
    };
    auto views = [](const std::vector<Input>& inputs) {
        std::vector<trtmc::ImageStateObservation> result;
        for (const auto& input : inputs)
            result.push_back(
                {sdk_image_view(input.first), {input.second.data(), input.second.size()}});
        return result;
    };
    std::optional<std::vector<Input>> cached;
    std::vector<trtmc::ImageStateObservation> cached_views;
    if (!timing.asset_loading_included) {
        cached = read();
        cached_views = views(*cached);
    }
    return measure(
        timing,
        [&]() {
            std::optional<std::vector<Input>> loaded;
            std::vector<trtmc::ImageStateObservation> loaded_views;
            if (!cached) {
                loaded = read();
                loaded_views = views(*loaded);
            }
            const auto& input = cached ? cached_views : loaded_views;
            // One observation sequence is one fresh session
            // lifecycle, including release.
            auto session = task.create(config);
            std::vector<trtmc::ActionStepResult> results;
            results.reserve(input.size());
            for (std::size_t i = 0; i < input.size(); ++i)
                results.push_back(session.act(input[i], step_config[i]));
            session.close();
            return results;
        },
        [](const auto& results) {
            Json steps = Json::array();
            for (const auto& result : results) {
                auto step = action_sequence_observation(result.view().action);
                step["within_training_bounds"] = result.within_training_bounds();
                step["started_new_chunk"] = result.started_new_chunk();
                step["inference_ms"] = result.inference_ms();
                steps.push_back(std::move(step));
            }
            return Json{{"action_steps", steps.size()},
                        {"steps", std::move(steps)},
                        {"lifecycle_scope", "fresh_create_act_all_close"}};
        });
}

Json run_control(const trtmc::Model& model, const Json& request, const Timing& timing,
                 const std::string& task_id) {
    if (task_id != trtmc::ImageStateToActionChunk::kTask)
        throw std::invalid_argument("control requires a stateless "
                                    "ImageStateToActionChunk Task");
    const auto task = task_for_operation<trtmc::ImageStateToActionChunk>(model, task_id);
    const auto config = sdk_config(request, task.config_fields(), {"image_path", "state_path"});
    const auto image_path = request.at("image_path").get<std::string>();
    const auto state_path = request.at("state_path").get<std::string>();
    auto read = [&]() { return std::make_pair(read_image(image_path), read_float32(state_path)); };
    std::optional<std::pair<Image, std::vector<float>>> cached;
    if (!timing.asset_loading_included)
        cached = read();
    return measure(
        timing,
        [&]() {
            std::optional<std::pair<Image, std::vector<float>>> loaded;
            if (!cached)
                loaded = read();
            const auto& inputs = cached ? *cached : *loaded;
            return task.run(
                {{sdk_image_view(inputs.first), {inputs.second.data(), inputs.second.size()}}},
                config);
        },
        [](const trtmc::ImageStateActionChunkResult& result) {
            auto output = action_sequence_observation(result.view().actions);
            output["within_training_bounds"] = result.within_training_bounds();
            output["inference_ms"] = result.inference_ms();
            return output;
        });
}

// Named camera images, the robot state and the instruction to one action chunk (LeRobot GR00T,
// pi0.5). Family Config (for example the flow ``noise``) travels as flat request fields.
Json run_control_chunk(const trtmc::Model& model, const Json& request, const Timing& timing,
                       const std::string& task_id) {
    const auto task = task_for_operation<trtmc::ImagesStateTextToActionChunk>(model, task_id);
    const auto config = sdk_config(request, task.config_fields(), {"images", "state", "prompt"});
    std::vector<std::string> names, paths;
    for (const auto& camera : request.at("images")) {
        names.push_back(camera.at("name").get<std::string>());
        paths.push_back(camera.at("image_path").get<std::string>());
    }
    if (names.empty())
        throw std::invalid_argument("control_chunk requires at least one named image");
    const auto state = request.at("state").get<std::vector<float>>();
    const auto prompt = request.value("prompt", std::string{});
    auto read = [&]() {
        std::vector<Image> images;
        for (const auto& path : paths)
            images.push_back(read_image(path));
        return images;
    };
    std::optional<std::vector<Image>> cached;
    if (!timing.asset_loading_included)
        cached = read();
    return measure(
        timing,
        [&]() {
            std::optional<std::vector<Image>> loaded;
            if (!cached)
                loaded = read();
            const auto& images = cached ? *cached : *loaded;
            std::vector<trtmc::NamedImage> named;
            for (std::size_t i = 0; i < images.size(); ++i)
                named.push_back({names[i], sdk_image_view(images[i])});
            return task.run({{{named.data(), named.size()}, {state.data(), state.size()}, prompt}},
                            config);
        },
        [](const trtmc::ImagesStateTextActionChunkResult& result) {
            auto output = action_sequence_observation(result.view().actions);
            output["within_training_bounds"] = result.within_training_bounds();
            output["inference_ms"] = result.inference_ms();
            return output;
        });
}

float input_float(const Json& request, const char* name, float default_value) {
    if (!request.contains(name))
        return default_value;
    const auto& value = request.at(name);
    if (!value.is_number())
        throw std::invalid_argument(std::string(name) + " must be a number");
    const auto number = value.get<double>();
    if (!std::isfinite(number) || std::abs(number) > std::numeric_limits<float>::max())
        throw std::invalid_argument(std::string(name) + " must be a finite float32 value");
    return static_cast<float>(number);
}

Json masks_observation(const trtmc_masks_view_v1& view) {
    const char* kind = view.kind == TRTMC_MASK_LOGITS        ? "logits"
                       : view.kind == TRTMC_MASK_PROBABILITY ? "probability"
                                                             : "binary";
    auto boxes = Json::array();
    for (std::uint64_t i = 0; i < view.box_count; ++i)
        boxes.push_back(
            {view.boxes[i].x_min, view.boxes[i].y_min, view.boxes[i].x_max, view.boxes[i].y_max});
    auto proposals = Json::array();
    for (std::uint64_t i = 0; i < view.proposal_count; ++i) {
        const auto& item = view.proposals[i];
        auto points = Json::array();
        for (std::uint64_t j = 0; j < item.seed_point_count; ++j)
            points.push_back({item.seed_points[j].x, item.seed_points[j].y});
        proposals.push_back(
            {{"area", item.area},
             {"crop_box",
              {item.crop_box.x_min, item.crop_box.y_min, item.crop_box.x_max, item.crop_box.y_max}},
             {"seed_points", std::move(points)}});
    }
    return {{"segmented_images", 1},
            {"generated_masks", view.mask_count},
            {"num_masks", view.mask_count},
            {"mask_pixels", view.value_count},
            {"height", view.height},
            {"width", view.width},
            {"mask_kind", kind},
            {"masks", json_values(view.masks, view.value_count)},
            {"iou_scores", json_values(view.predicted_iou, view.iou_count)},
            {"confidence", json_values(view.confidence, view.confidence_count)},
            {"stability_scores", json_values(view.stability, view.stability_count)},
            {"boxes", std::move(boxes)},
            {"box_coordinates", "original_image_pixels_xyxy"},
            {"object_ids", json_values(view.object_ids.data, view.object_ids.size)},
            {"low_res_logits", json_values(view.low_res_logits, view.low_res_count)},
            {"low_res_height", view.low_res_height},
            {"low_res_width", view.low_res_width},
            {"proposals", std::move(proposals)}};
}

Json run_segment(const trtmc::Model& model, const Json& request, const Timing& timing,
                 const std::string& task_id, bool prompted) {
    check_batch_size(request, 1);
    const auto primary = task_id;
    const auto path = request.at("image_path").get<std::string>();
    std::optional<Image> cached;
    if (!timing.asset_loading_included)
        cached = read_image(path);
    auto with_image = [&](const auto& task, const trtmc::Config& config, auto make_input,
                          auto observe) {
        return measure(
            timing,
            [&]() {
                std::optional<Image> loaded;
                if (!cached)
                    loaded = read_image(path);
                return task.run(make_input(cached ? *cached : *loaded), config);
            },
            observe);
    };
    if (!prompted && primary == trtmc::ImageToSemanticSegmentation::kTask) {
        const auto task = task_for_operation<trtmc::ImageToSemanticSegmentation>(model, task_id);
        const auto config = sdk_config(request, task.config_fields(), {"image_path", "batch_size"});
        return with_image(
            task, config,
            [](const auto& image) {
                return trtmc::ImageToSemanticSegmentationRequest{sdk_image_view(image)};
            },
            [](const trtmc::SemanticSegmentationResult& result) {
                const auto& view = result.view();
                return Json{
                    {"segmented_images", 1},
                    {"num_masks", 1},
                    {"mask_pixels", view.pixel_count},
                    {"height", view.height},
                    {"width", view.width},
                    {"mask", json_values(view.labels, view.pixel_count)},
                    {"class_ids", json_values(view.class_ids.data, view.class_ids.size)},
                    {"class_names", json_strings(view.class_names)},
                    {"vocabulary_id", std::string(trtmc::detail::string_view(view.vocabulary_id))},
                    {"ignore_label",
                     view.has_ignore_label ? Json(view.ignore_label) : Json(nullptr)},
                    {"background_label",
                     view.has_background_label ? Json(view.background_label) : Json(nullptr)},
                    {"class_scores", json_values(view.class_scores, view.score_count)},
                    {"score_height", view.score_height},
                    {"score_width", view.score_width},
                    {"score_kind", score_kind(view.score_kind)},
                    {"class_score_axes", {"class", "height", "width"}}};
            });
    }
    if (primary == trtmc::ImagePointsToMasks::kTask) {
        if (request.contains("prompt"))
            throw std::invalid_argument("text prompts require ImageTextToInstanceMasks");
        if (!prompted && (request.contains("point_x") || request.contains("point_y") ||
                          request.contains("is_foreground")))
            throw std::invalid_argument("explicit point controls require segment_prompted");
        const float x = input_float(request, "point_x", 0.5F);
        const float y = input_float(request, "point_y", 0.5F);
        if (request.contains("is_foreground") && !request.at("is_foreground").is_boolean())
            throw std::invalid_argument("is_foreground must be boolean");
        const bool foreground = request.value("is_foreground", true);
        const auto task = task_for_operation<trtmc::ImagePointsToMasks>(model, task_id);
        const auto config =
            sdk_config(request, task.config_fields(),
                       {"image_path", "batch_size", "point_x", "point_y", "is_foreground"});
        // This point lives through each synchronous call, including
        // its borrowed Span.
        trtmc::PointPrompt point{};
        return with_image(
            task, config,
            [&](const auto& image) {
                point = {{std::floor(x * image.width), std::floor(y * image.height)}, foreground};
                return trtmc::ImagePointsToMasksRequest{sdk_image_view(image), {&point, 1}};
            },
            [&](const trtmc::MasksResult& result) {
                const auto& view = result.view();
                auto output = masks_observation(view);
                output["point"] = {{"x", point.point.x},
                                   {"y", point.point.y},
                                   {"foreground", foreground},
                                   {"coordinates", "original_image_pixels"}};
                if (!prompted) {
                    const auto count =
                        view.mask_count ? static_cast<std::uint64_t>(view.height) * view.width : 0;
                    auto mask = Json::array();
                    for (std::uint64_t i = 0; i < count; ++i)
                        mask.push_back(view.masks[i] > 0 ? 1 : 0);
                    output["returned_mask_count"] = view.mask_count;
                    output["mask"] = std::move(mask);
                    output["num_masks"] = view.mask_count ? 1 : 0;
                    output["mask_pixels"] = count;
                    output["selected_mask_index"] = view.mask_count ? Json(0) : Json(nullptr);
                    output["selected_mask_kind"] = "binary";
                }
                return output;
            });
    }
    if (!prompted || primary != trtmc::ImageTextToInstanceMasks::kTask)
        throw std::invalid_argument("segmentation inputs do not match the selected Task");
    for (const auto* key : {"point_x", "point_y", "is_foreground"})
        if (request.contains(key))
            throw std::invalid_argument("text-instance masks do not accept point controls");
    const auto prompt = request.at("prompt").get<std::string>();
    const auto task = task_for_operation<trtmc::ImageTextToInstanceMasks>(model, task_id);
    const auto config =
        sdk_config(request, task.config_fields(), {"image_path", "batch_size", "prompt"});
    return with_image(
        task, config,
        [&](const auto& image) {
            return trtmc::ImageTextToInstanceMasksRequest{sdk_image_view(image), prompt};
        },
        [](const trtmc::MasksResult& result) { return masks_observation(result.view()); });
}

Json generated_image_observation(const trtmc::ImageResultView& image) {
    if (image.is_worker())
        throw std::runtime_error("worker-only completion has no "
                                 "produced image to benchmark");
    return {{"height", image.height},     {"width", image.width},
            {"channels", image.channels}, {"num_frames", 1},
            {"media_type", "image"},      {"output_elements", image.pixels.size()}};
}
Json generated_image_observation(const trtmc::ImageGenerationResult& image) {
    auto output = generated_image_observation(
        {image.pixels(), image.height(), image.width(), image.channels()});
    output["generated_images"] = 1;
    output["generated_frames"] = 1;
    output["batch_size"] = 1;
    return output;
}
Json generated_video_observation(const trtmc::VideoGenerationResult& video) {
    const auto frames = video.frames();
    if (frames.empty())
        throw std::runtime_error("worker-only completion has no "
                                 "produced video to benchmark");
    auto shapes = Json::array();
    std::uint64_t elements = 0;
    for (const auto& frame : frames) {
        elements += frame.pixel_count;
        shapes.push_back({frame.height, frame.width, frame.channels});
    }
    return {{"generated_images", 1},
            {"batch_size", 1},
            {"generated_frames", frames.size()},
            {"num_frames", frames.size()},
            {"output_elements", elements},
            {"media_type", "video"},
            {"height", frames[0].height},
            {"width", frames[0].width},
            {"channels", frames[0].channels},
            {"frame_shapes", std::move(shapes)},
            {"timestamps_seconds", json_values(video.timestamps_seconds())},
            {"conditioned_prefix_frames", video.conditioned_prefix_frames()},
            {"setup_ms", video.setup_ms()},
            {"inference_ms", video.inference_ms()}};
}

auto image_artifact_writer(std::string prefix) {
    return [prefix = std::move(prefix), iteration = std::uint64_t{0}](
               const std::vector<trtmc::ImageResultView>& images) mutable {
        ++iteration;
        Json paths = Json::array();
        for (std::size_t index = 0; index < images.size(); ++index) {
            const auto path =
                prefix + "." + std::to_string(iteration) + "." + std::to_string(index) + ".png";
            const auto& image = images[index];
            trtmc::cli::io::save_png(path, image.pixels, image.width, image.height, image.channels);
            paths.push_back(std::filesystem::path(path).filename().string());
        }
        return paths;
    };
}

Json run_generate_image(const trtmc::Model& model, const Json& request, const Timing& timing,
                        const std::string& task_id) {
    const auto primary = task_id;
    auto write_images = image_artifact_writer(request.at("_artifact_prefix").get<std::string>());
    auto write_inputs =
        image_artifact_writer(request.at("_artifact_prefix").get<std::string>() + ".input");
    const bool initial = primary == trtmc::InitialImageTextToVideo::kTask;
    const bool video_edit = primary == trtmc::VideoTextToVideoEdit::kTask;
    const bool masked_video = primary == trtmc::MaskedVideoTextToVideo::kTask;
    const bool audio_video = primary == trtmc::TextToAudioVideo::kTask;
    const bool initial_audio_video = primary == trtmc::InitialImageTextToAudioVideo::kTask;
    const bool video = primary == trtmc::TextToVideo::kTask ||
                       primary == trtmc::ImageTextActionToVideo::kTask || initial || video_edit ||
                       masked_video || audio_video || initial_audio_video;
    if (request.contains("media_type") &&
        (!request.at("media_type").is_string() ||
         request.at("media_type").get<std::string>() != (video ? "video" : "image")))
        throw std::invalid_argument("media_type must agree with the selected Task");
    if (primary == trtmc::BatchTextToImage::kTask) {
        const auto prompts = request.at("prompt").get<std::vector<std::string>>();
        if (prompts.empty())
            throw std::invalid_argument("image benchmark requires a nonempty prompt batch");
        check_batch_size(request, prompts.size());
        if (request.contains("initial_latents_path"))
            throw std::invalid_argument("a scalar replay path does not define batch replay "
                                        "inputs");
        const auto task = task_for_operation<trtmc::BatchTextToImage>(model, task_id);
        const auto fields = task.config_fields();
        const auto shared = sdk_config(
            request, fields,
            {"prompt", "seeds", "item_configs", "batch_size", "media_type", "_artifact_prefix"});
        const auto seeds = request.value("seeds", Json::array());
        if (!seeds.is_array() || (request.contains("seeds") && seeds.size() != prompts.size()))
            throw std::invalid_argument("seeds must contain one integer per prompt");
        const auto configs = request.value("item_configs", Json::array());
        if (!configs.is_array() ||
            (request.contains("item_configs") && configs.size() != prompts.size()))
            throw std::invalid_argument("item_configs must contain one object per prompt");
        std::vector<trtmc::BatchTextToImageItem> items;
        for (std::size_t i = 0; i < prompts.size(); ++i) {
            items.push_back({{prompts[i]}, shared});
            auto add = [&](const trtmc::Config& config) {
                for (const auto& entry : config.entries())
                    items.back().config.add(entry.name, entry.value);
            };
            if (!seeds.empty())
                add(sdk_config({{"seed", seeds[i]}}, fields, {}));
            if (!configs.empty())
                add(sdk_config({{"config", configs[i]}}, fields, {}));
        }
        return measure(
            timing, [&]() { return task.run(items); },
            [&](const trtmc::ImageBatchResult& result) {
                auto images = Json::array();
                std::vector<trtmc::ImageResultView> views;
                std::uint64_t elements = 0;
                for (std::uint64_t i = 0; i < result.size(); ++i) {
                    const auto image = result[i];
                    images.push_back(generated_image_observation(image));
                    views.push_back(image);
                    elements += image.pixels.size();
                }
                Json output{{"generated_images", result.size()},
                            {"batch_size", result.size()},
                            {"generated_frames", result.size()},
                            {"output_elements", elements},
                            {"media_type", "image"},
                            {"image_artifacts", write_images(views)},
                            {"images", std::move(images)}};
                if (result.size()) {
                    const auto first = result[0];
                    output["height"] = first.height;
                    output["width"] = first.width;
                    output["channels"] = first.channels;
                    output["num_frames"] = 1;
                }
                return output;
            });
    }
    check_batch_size(request, 1);
    const auto prompt = request.value("prompt", std::string{});
    if (!masked_video && !request.contains("prompt"))
        throw std::invalid_argument("generate_image requires prompt");
    std::vector<std::string> paths;
    if (request.contains("image_path") && request.contains("image_paths"))
        throw std::invalid_argument("use image_path or image_paths, not both");
    if (request.contains("image_path"))
        paths.push_back(request.at("image_path").get<std::string>());
    else if (request.contains("image_paths"))
        paths = request.at("image_paths").get<std::vector<std::string>>();
    else if (request.contains("frame_paths"))
        paths = request.at("frame_paths").get<std::vector<std::string>>();
    const bool edit = primary == trtmc::ImagesTextToImageEdit::kTask;
    const bool world = primary == trtmc::ImageTextActionToVideo::kTask;
    const bool single_image = world || initial || initial_audio_video;
    if ((!edit && !single_image && !video_edit && !masked_video && !paths.empty()) ||
        ((edit || video_edit || masked_video) && paths.empty()) ||
        (single_image && paths.size() != 1))
        throw std::invalid_argument("conditioning image count does "
                                    "not match the selected Task");
    const auto replay_path = request.value("initial_latents_path", std::string{});
    if (request.contains("initial_latents_path") && replay_path.empty())
        throw std::invalid_argument("initial_latents_path must name a raw float32 file");
    auto read = [&]() {
        std::pair<std::vector<Image>, std::vector<float>> assets;
        for (const auto& path : paths)
            assets.first.push_back(read_image(path));
        if (!replay_path.empty())
            assets.second = read_float32(replay_path);
        return assets;
    };
    using Assets = decltype(read());
    std::optional<Assets> cached;
    if (!timing.asset_loading_included)
        cached = read();
    auto run = [&](const auto& task, const trtmc::Config& config, auto make_input, auto observe) {
        return measure(
            timing,
            [&]() {
                std::optional<Assets> loaded;
                if (!cached)
                    loaded = read();
                auto result = task.run(make_input(cached ? *cached : *loaded), config);
                return std::make_pair(std::move(result), std::move(loaded));
            },
            [&](const auto& result) {
                auto output = observe(result.first);
                const auto& assets = cached ? *cached : *result.second;
                if (!assets.first.empty()) {
                    std::vector<trtmc::ImageResultView> inputs;
                    for (const auto& image : assets.first)
                        inputs.push_back({{image.pixels.data(), image.pixels.size()},
                                          static_cast<std::uint32_t>(image.height),
                                          static_cast<std::uint32_t>(image.width),
                                          3});
                    output["input_image_artifacts"] = write_inputs(inputs);
                }
                return output;
            });
    };
    auto observe_image = [&](const trtmc::ImageGenerationResult& result) {
        auto output = generated_image_observation(result);
        output["image_artifacts"] =
            write_images({{result.pixels(), result.height(), result.width(), result.channels()}});
        return output;
    };
    auto observe_video = [&](const trtmc::VideoGenerationResult& result) {
        auto output = generated_video_observation(result);
        std::vector<trtmc::ImageResultView> frames;
        for (const auto& frame : result.frames())
            frames.push_back({{frame.pixels, static_cast<std::size_t>(frame.pixel_count)},
                              frame.height,
                              frame.width,
                              frame.channels});
        output["frame_artifacts"] = write_images(frames);
        return output;
    };
    if (primary == trtmc::TextToImage::kTask) {
        // A Task that declares no height or width config makes the image size its
        // bundle was built for (Krea 2). A stated size must then be that size.
        const auto task = task_for_operation<trtmc::TextToImage>(model, task_id);
        const auto fields = task.config_fields();
        const auto declares = [&](std::string_view name) {
            return std::any_of(fields.begin(), fields.end(),
                               [&](const auto& field) { return field.name == name; });
        };
        Json inputs = request;
        std::vector<std::pair<std::string, std::int64_t>> expected;
        if (!declares("height") && !declares("width"))
            for (const char* name : {"height", "width"})
                if (inputs.contains(name)) {
                    expected.emplace_back(name, inputs.at(name).get<std::int64_t>());
                    inputs.erase(name);
                }
        const auto config = sdk_config(
            inputs, fields,
            {"prompt", "batch_size", "media_type", "initial_latents_path", "_artifact_prefix"});
        return run(
            task, config,
            [&](const auto& assets) {
                return trtmc::TextToImageRequest{prompt,
                                                 {assets.second.data(), assets.second.size()}};
            },
            [&](const trtmc::ImageGenerationResult& result) {
                auto output = observe_image(result);
                for (const auto& [name, value] : expected)
                    if (value > 0 && output.at(name).get<std::int64_t>() != value)
                        throw std::runtime_error("generated image does not have the stated " +
                                                 name);
                return output;
            });
    }
    if (edit) {
        // The 8-bit copy for uint8-only runtimes is made with the assets, outside the timed call.
        const bool uint8 = uint8_image_format(request);
        std::vector<std::vector<std::uint8_t>> bytes;
        auto to_bytes = [&](const std::vector<Image>& images) {
            bytes.clear();
            for (const auto& image : images)
                bytes.push_back(rgb8_pixels(image));
        };
        if (uint8 && cached)
            to_bytes(cached->first);
        const auto task = task_for_operation<trtmc::ImagesTextToImageEdit>(model, task_id);
        const auto config =
            sdk_config(request, task.config_fields(),
                       {"prompt", "image_path", "image_paths", "batch_size", "media_type",
                        "initial_latents_path", "image_format", "_artifact_prefix"});
        return run(
            task, config,
            [&](const auto& assets) {
                if (uint8 && !cached)
                    to_bytes(assets.first);
                trtmc::ImagesTextToImageEditRequest input{
                    {}, prompt, {assets.second.data(), assets.second.size()}};
                for (std::size_t i = 0; i < assets.first.size(); ++i) {
                    const auto& image = assets.first[i];
                    input.images.push_back(uint8 ? sdk_image_view(bytes[i], image)
                                                 : sdk_image_view(image));
                }
                return input;
            },
            observe_image);
    }
    if (primary == trtmc::TextToVideo::kTask) {
        const auto task = task_for_operation<trtmc::TextToVideo>(model, task_id);
        const auto config = sdk_config(
            request, task.config_fields(),
            {"prompt", "batch_size", "media_type", "initial_latents_path", "_artifact_prefix"});
        return run(
            task, config,
            [&](const auto& assets) {
                return trtmc::TextToVideoRequest{prompt,
                                                 {assets.second.data(), assets.second.size()}};
            },
            observe_video);
    }
    if (initial) {
        // The frame count is fixed by the bundle; a stated one must
        // be what it produced. So is the frame size of a Task that
        // declares no height or width config (Stable Video
        // Diffusion).
        const auto task = task_for_operation<trtmc::InitialImageTextToVideo>(model, task_id);
        const auto fields = task.config_fields();
        const auto declares = [&](std::string_view name) {
            return std::any_of(fields.begin(), fields.end(),
                               [&](const auto& field) { return field.name == name; });
        };
        const bool fixed_size = !declares("height") && !declares("width");
        Json inputs = request;
        std::vector<std::pair<std::string, std::int64_t>> expected{
            {"num_frames", request.value("num_frames", std::int64_t{0})}};
        if (fixed_size)
            for (const char* name : {"height", "width"})
                if (inputs.contains(name)) {
                    expected.emplace_back(name, inputs.at(name).get<std::int64_t>());
                    inputs.erase(name);
                }
        const auto config = sdk_config(inputs, fields,
                                       {"prompt", "image_path", "image_paths", "num_frames",
                                        "batch_size", "media_type", "_artifact_prefix"});
        return run(
            task, config,
            [&](const auto& assets) {
                return trtmc::InitialImageTextToVideoRequest{sdk_image_view(assets.first[0]),
                                                             prompt};
            },
            [&](const trtmc::VideoGenerationResult& result) {
                auto output = observe_video(result);
                for (const auto& [name, value] : expected)
                    if (value > 0 && output.at(name).get<std::int64_t>() != value)
                        throw std::runtime_error("generated video does not have the "
                                                 "stated " +
                                                 name);
                return output;
            });
    }
    auto observe_audio_video = [&](const trtmc::AudioVideoGenerationResult& result) {
        const auto frames = result.frames();
        if (frames.empty())
            throw std::runtime_error("audio-video completion produced no "
                                     "frames");
        auto shapes = Json::array();
        std::uint64_t elements = 0;
        std::vector<trtmc::ImageResultView> views;
        views.reserve(frames.size());
        for (const auto& frame : frames) {
            elements += frame.pixel_count;
            shapes.push_back({frame.height, frame.width, frame.channels});
            views.push_back({{frame.pixels, static_cast<std::size_t>(frame.pixel_count)},
                             frame.height,
                             frame.width,
                             frame.channels});
        }
        const auto audio = result.audio();
        const auto sample_rate = audio.sample_rate.value_or(0U);
        const double audio_seconds =
            sample_rate > 0
                ? static_cast<double>(audio.samples.size()) /
                      static_cast<double>(sample_rate * std::max<std::uint32_t>(audio.channels, 1U))
                : 0.0;
        return Json{{"generated_images", 1},
                    {"batch_size", 1},
                    {"generated_frames", frames.size()},
                    {"num_frames", frames.size()},
                    {"output_elements", elements},
                    {"media_type", "video"},
                    {"height", frames[0].height},
                    {"width", frames[0].width},
                    {"channels", frames[0].channels},
                    {"frame_shapes", std::move(shapes)},
                    {"timestamps_seconds", json_values(result.timestamps_seconds())},
                    {"frame_artifacts", write_images(views)},
                    {"audio_sample_rate", sample_rate},
                    {"audio_channels", audio.channels},
                    {"audio_seconds", audio_seconds}};
    };
    if (audio_video) {
        const auto task = task_for_operation<trtmc::TextToAudioVideo>(model, task_id);
        const auto config = sdk_config(
            request, task.config_fields(),
            {"prompt", "batch_size", "media_type", "initial_latents_path", "_artifact_prefix"});
        return run(
            task, config, [&](const auto&) { return trtmc::TextToAudioVideoRequest{prompt}; },
            observe_audio_video);
    }
    if (initial_audio_video) {
        const auto task = task_for_operation<trtmc::InitialImageTextToAudioVideo>(model, task_id);
        const auto config = sdk_config(request, task.config_fields(),
                                       {"prompt", "image_path", "image_paths", "batch_size",
                                        "media_type", "_artifact_prefix"});
        return run(
            task, config,
            [&](const auto& assets) {
                return trtmc::InitialImageTextToAudioVideoRequest{sdk_image_view(assets.first[0]),
                                                                  prompt};
            },
            observe_audio_video);
    }
    if (video_edit) {
        const auto task = task_for_operation<trtmc::VideoTextToVideoEdit>(model, task_id);
        const auto config =
            sdk_config(request, task.config_fields(),
                       {"prompt", "image_path", "image_paths", "frame_paths", "num_frames",
                        "batch_size", "media_type", "_artifact_prefix"});
        const auto count = request.value("num_frames", std::size_t{9});
        return run(
            task, config,
            [&](const auto& assets) {
                trtmc::VideoInput source;
                if (assets.first.size() > 1) {
                    source.frames.reserve(assets.first.size());
                    for (const auto& image : assets.first)
                        source.frames.push_back(sdk_image_view(image));
                } else {
                    source.frames.resize(count, sdk_image_view(assets.first[0]));
                }
                return trtmc::VideoTextToVideoEditRequest{std::move(source), prompt};
            },
            observe_video);
    }
    if (masked_video) {
        const auto task = task_for_operation<trtmc::MaskedVideoTextToVideo>(model, task_id);
        const auto config = sdk_config(request, task.config_fields(),
                                       {"prompt", "image_path", "image_paths", "frame_paths",
                                        "num_frames", "height", "width", "mask", "mask_path",
                                        "batch_size", "media_type", "_artifact_prefix"});
        const auto count = request.value("num_frames", std::size_t{16});
        std::vector<float> mask_values;
        return run(
            task, config,
            [&](const auto& assets) {
                trtmc::VideoInput source;
                if (assets.first.size() > 1) {
                    source.frames.reserve(assets.first.size());
                    for (const auto& image : assets.first)
                        source.frames.push_back(sdk_image_view(image));
                } else {
                    source.frames.resize(count, sdk_image_view(assets.first[0]));
                }
                const auto f = static_cast<std::uint64_t>(source.frames.size());
                const auto h = static_cast<std::uint64_t>(assets.first[0].height);
                const auto w = static_cast<std::uint64_t>(assets.first[0].width);
                if (request.contains("mask_path")) {
                    mask_values = read_float32(request.at("mask_path").get<std::string>());
                } else {
                    mask_values.assign(f * h * w, 0.0F);
                    std::uint64_t top = h / 4, left = w / 4, bh = h / 2, bw = w / 2;
                    if (request.contains("mask") && request.at("mask").is_object()) {
                        const auto& m = request.at("mask");
                        top = m.value("top", top);
                        left = m.value("left", left);
                        bh = m.value("height", bh);
                        bw = m.value("width", bw);
                    }
                    for (std::uint64_t t = 0; t < f; ++t)
                        for (std::uint64_t y = top; y < std::min(h, top + bh); ++y)
                            for (std::uint64_t x = left; x < std::min(w, left + bw); ++x)
                                mask_values[(t * h + y) * w + x] = 1.0F;
                }
                return trtmc::MaskedVideoTextToVideoRequest{
                    std::move(source), {{mask_values.data(), mask_values.size()}, f, h, w}, prompt};
            },
            observe_video);
    }
    if (!world)
        throw std::invalid_argument("generate_image inputs do not match an implemented "
                                    "image/video Task");
    const auto action = request.at("action").get<std::string>();
    const auto& raw = request.at("camera_intrinsics");
    if (!raw.is_array() || raw.empty())
        throw std::invalid_argument("camera_intrinsics must be a nonempty numeric array");
    std::vector<float> calibration;
    for (const auto& item : raw)
        calibration.push_back(input_float({{"value", item}}, "value", 0));
    if (calibration.size() == 4) {
        const auto matrix = trtmc::pinhole_intrinsics(calibration[0], calibration[1],
                                                      calibration[2], calibration[3]);
        calibration.assign(matrix.begin(), matrix.end());
    } else if (calibration.size() % 9 != 0)
        throw std::invalid_argument("camera_intrinsics requires fx,fy,cx,cy or row-major "
                                    "3x3 matrices");
    const auto task = task_for_operation<trtmc::ImageTextActionToVideo>(model, task_id);
    const auto config =
        sdk_config(request, task.config_fields(),
                   {"prompt", "image_path", "image_paths", "action", "camera_intrinsics",
                    "batch_size", "media_type", "initial_latents_path", "_artifact_prefix"});
    return run(
        task, config,
        [&](const auto& assets) {
            return trtmc::ImageTextActionToVideoRequest{
                sdk_image_view(assets.first[0]),
                prompt,
                action,
                {{calibration.data(), calibration.size()}, calibration.size() / 9, 9},
                {},
                {assets.second.data(), assets.second.size()}};
        },
        observe_video);
}

// Image and video generation Tasks whose conditioning is not a text prompt alone: a class
// label, an image embedding, a history clip, or a portrait with its speech audio.
bool conditioned_media_task(std::string_view task) {
    return task == trtmc::ClassIdToImage::kTask || task == trtmc::EmbeddingToImage::kTask ||
           task == trtmc::VideoTextToFutureVideo::kTask ||
           task == trtmc::AudioImageTextToVideo::kTask;
}

Json run_conditioned_media(const trtmc::Model& model, const Json& request, const Timing& timing,
                           const std::string& task_id) {
    const bool class_image = task_id == trtmc::ClassIdToImage::kTask;
    const bool embedding_image = task_id == trtmc::EmbeddingToImage::kTask;
    const bool future_video = task_id == trtmc::VideoTextToFutureVideo::kTask;
    const bool avatar_video = task_id == trtmc::AudioImageTextToVideo::kTask;
    const bool video = future_video || avatar_video;
    if (request.contains("media_type") &&
        (!request.at("media_type").is_string() ||
         request.at("media_type").get<std::string>() != (video ? "video" : "image")))
        throw std::invalid_argument("media_type must agree with the selected Task");
    check_batch_size(request, 1);
    std::vector<std::string_view> allowed{"initial_latents_path"};
    if (class_image)
        allowed.insert(allowed.end(), {"class_id"});
    if (embedding_image)
        allowed.insert(allowed.end(), {"embedding", "embedding_path", "negative_embedding",
                                       "negative_embedding_path"});
    if (future_video)
        allowed = {"prompt", "image_path", "frame_paths", "num_frames"};
    if (avatar_video)
        allowed.insert(allowed.end(), {"prompt", "image_path", "audio_path"});
    for (const char* name : {"class_id", "embedding", "embedding_path", "negative_embedding",
                             "negative_embedding_path", "initial_latents_path", "prompt",
                             "image_path", "frame_paths", "num_frames", "audio_path"}) {
        if (request.contains(name) &&
            std::find(allowed.begin(), allowed.end(), name) == allowed.end())
            throw std::invalid_argument(std::string(name) + " is not an input of Task '" + task_id +
                                        "'");
    }
    const auto require = [&](std::initializer_list<const char*> names) {
        for (const char* name : names)
            if (!request.contains(name))
                throw std::invalid_argument("Task '" + task_id + "' requires " + name);
    };
    if (class_image)
        require({"class_id"});
    if (future_video || avatar_video)
        require({"prompt"});
    if (avatar_video)
        require({"image_path", "audio_path"});
    if (future_video && !request.contains("frame_paths") && !request.contains("image_path"))
        throw std::invalid_argument("video continuation requires frame_paths or image_path");
    if (embedding_image && !request.contains("embedding") && !request.contains("embedding_path"))
        throw std::invalid_argument("embedding_to_image requires embedding or embedding_path");
    const auto replay_path = request.value("initial_latents_path", std::string{});
    if (request.contains("initial_latents_path") && replay_path.empty())
        throw std::invalid_argument("initial_latents_path must name a raw float32 file");
    const auto prompt = request.value("prompt", std::string{});

    struct Assets {
        std::vector<float> embedding, negative_embedding, initial_latents;
        std::vector<Image> frames;
        std::optional<trtmc::cli::io::LoadedAudio> audio;
    };
    const auto floats = [&](const char* name, const char* path_name) -> std::vector<float> {
        if (request.contains(name) && request.contains(path_name))
            throw std::invalid_argument(std::string("use ") + name + " or " + path_name +
                                        ", not both");
        if (request.contains(path_name))
            return read_float32(request.at(path_name).get<std::string>());
        if (!request.contains(name))
            return {};
        const auto& values = request.at(name);
        if (!values.is_array() || values.empty())
            throw std::invalid_argument(std::string(name) + " must be a nonempty numeric array");
        return values.get<std::vector<float>>();
    };
    const auto read = [&]() {
        Assets assets;
        assets.embedding = floats("embedding", "embedding_path");
        assets.negative_embedding = floats("negative_embedding", "negative_embedding_path");
        if (!replay_path.empty())
            assets.initial_latents = read_float32(replay_path);
        if (request.contains("frame_paths")) {
            for (const auto& entry : request.at("frame_paths"))
                assets.frames.push_back(read_image(entry.get<std::string>()));
            if (assets.frames.empty())
                throw std::invalid_argument("frame_paths must be a nonempty list");
        } else if (request.contains("image_path")) {
            assets.frames.push_back(read_image(request.at("image_path").get<std::string>()));
            // One still image repeated to the history clip length the family expects.
            if (future_video)
                assets.frames.resize(request.value("num_frames", std::size_t{33}),
                                     assets.frames.front());
        }
        if (request.contains("audio_path"))
            assets.audio =
                trtmc::cli::io::read_wav_interleaved(request.at("audio_path").get<std::string>());
        return assets;
    };
    std::optional<Assets> cached;
    if (!timing.asset_loading_included)
        cached = read();
    auto write_images = image_artifact_writer(request.at("_artifact_prefix").get<std::string>());
    auto run = [&](const auto& task, auto make_input, auto observe) {
        const auto config =
            sdk_config(request, task.config_fields(),
                       {"class_id", "embedding", "embedding_path", "negative_embedding",
                        "negative_embedding_path", "initial_latents_path", "prompt", "image_path",
                        "frame_paths", "num_frames", "audio_path", "batch_size", "media_type",
                        "_artifact_prefix"});
        return measure(
            timing,
            [&]() {
                std::optional<Assets> loaded;
                if (!cached)
                    loaded = read();
                auto result = task.run(make_input(cached ? *cached : *loaded), config);
                return std::make_pair(std::move(result), std::move(loaded));
            },
            [&](const auto& result) { return observe(result.first); });
    };
    const auto latents = [](const Assets& assets) {
        return trtmc::Span<const float>{assets.initial_latents.data(),
                                        assets.initial_latents.size()};
    };
    auto observe_image = [&](const trtmc::ImageGenerationResult& result) {
        auto output = generated_image_observation(result);
        output["image_artifacts"] =
            write_images({{result.pixels(), result.height(), result.width(), result.channels()}});
        return output;
    };
    auto observe_video = [&](const trtmc::VideoGenerationResult& result) {
        auto output = generated_video_observation(result);
        std::vector<trtmc::ImageResultView> frames;
        for (const auto& frame : result.frames())
            frames.push_back({{frame.pixels, static_cast<std::size_t>(frame.pixel_count)},
                              frame.height,
                              frame.width,
                              frame.channels});
        output["frame_artifacts"] = write_images(frames);
        return output;
    };
    if (class_image) {
        const auto& value = request.at("class_id");
        if (!value.is_number_integer() ||
            (!value.is_number_unsigned() && value.get<std::int64_t>() < 0))
            throw std::invalid_argument("class_id must be a non-negative integer");
        const auto class_id = value.get<std::uint64_t>();
        return run(
            task_for_operation<trtmc::ClassIdToImage>(model, task_id),
            [&](const Assets& assets) {
                return trtmc::ClassIdToImageRequest{class_id, latents(assets)};
            },
            observe_image);
    }
    if (embedding_image)
        return run(
            task_for_operation<trtmc::EmbeddingToImage>(model, task_id),
            [&](const Assets& assets) {
                return trtmc::EmbeddingToImageRequest{
                    {assets.embedding.data(), assets.embedding.size()},
                    {assets.negative_embedding.data(), assets.negative_embedding.size()},
                    latents(assets)};
            },
            observe_image);
    if (future_video)
        return run(
            task_for_operation<trtmc::VideoTextToFutureVideo>(model, task_id),
            [&](const Assets& assets) {
                trtmc::VideoInput history;
                history.frames.reserve(assets.frames.size());
                for (const auto& frame : assets.frames)
                    history.frames.push_back(sdk_image_view(frame));
                return trtmc::VideoTextToFutureVideoRequest{std::move(history), prompt};
            },
            observe_video);
    return run(
        task_for_operation<trtmc::AudioImageTextToVideo>(model, task_id),
        [&](const Assets& assets) {
            return trtmc::AudioImageTextToVideoRequest{audio_view(*assets.audio),
                                                       sdk_image_view(assets.frames.front()),
                                                       prompt, latents(assets)};
        },
        observe_video);
}

Json run_generate_mesh(const trtmc::Model& model, const Json& request, const Timing& timing,
                       const std::string& task_id) {
    if (task_id != trtmc::TextToMesh::kTask)
        throw std::invalid_argument("generate_mesh requires TextToMesh");
    check_batch_size(request, 1);
    const auto task = task_for_operation<trtmc::TextToMesh>(model, task_id);
    const auto config = sdk_config(request, task.config_fields(), {"prompt", "batch_size"});
    const trtmc::TextToMeshRequest input{request.at("prompt").get<std::string>()};
    return measure(
        timing, [&]() { return task.run(input, config); },
        [](const trtmc::TextToMeshResult& result) {
            const auto mesh = result.view();
            return Json{{"generated_meshes", 1},
                        {"vertices", mesh.vertices_xyz.size / 3},
                        {"triangles", mesh.triangle_index_count / 3},
                        {"colored_vertices", mesh.vertex_rgb.size / 3}};
        });
}

Json run_ground_video(const trtmc::Model& model, const Json& request, const Timing& timing,
                      const std::string& task_id) {
    if (task_id != trtmc::TextVideoToTemporalSpan::kTask)
        throw std::invalid_argument("ground_video requires TextVideoToTemporalSpan");
    check_batch_size(request, 1);
    const auto task = task_for_operation<trtmc::TextVideoToTemporalSpan>(model, task_id);
    const auto config = sdk_config(request, task.config_fields(),
                                   {"image_path", "frame_paths", "num_frames", "query",
                                    "duration_seconds", "timestamps_seconds", "batch_size"});
    const auto query = request.at("query").get<std::string>();
    const auto duration = request.at("duration_seconds").get<double>();
    const auto timestamps = request.value("timestamps_seconds", std::vector<double>{});
    const auto load_frames = [&]() -> std::vector<Image> {
        std::vector<Image> frames;
        if (request.contains("frame_paths")) {
            for (const auto& entry : request.at("frame_paths"))
                frames.push_back(read_image(entry.get<std::string>()));
        } else {
            const auto path = request.at("image_path").get<std::string>();
            const auto count = request.value("num_frames", std::size_t{48});
            frames.push_back(read_image(path));
            frames.resize(count, frames.front());
        }
        return frames;
    };
    std::optional<std::vector<Image>> cached;
    if (!timing.asset_loading_included)
        cached = load_frames();
    return measure(
        timing,
        [&]() {
            std::optional<std::vector<Image>> loaded;
            if (!cached)
                loaded = load_frames();
            const auto& frames = cached ? *cached : *loaded;
            trtmc::VideoInput video;
            video.frames.reserve(frames.size());
            for (const auto& frame : frames)
                video.frames.push_back(sdk_image_view(frame));
            video.timestamps_seconds = timestamps;
            return task.run({std::move(video), query, duration}, config);
        },
        [&](const trtmc::TemporalSpan& span) {
            return Json{{"grounded_queries", 1},
                        {"query", query},
                        {"start_seconds", span.start_seconds},
                        {"end_seconds", span.end_seconds}};
        });
}

Json run_relative_depth(const trtmc::Model& model, const Json& request, const Timing& timing,
                        const std::string& task_id) {
    const auto task = task_for_operation<trtmc::ImageToRelativeDepth>(model, task_id);
    const auto config = sdk_config(request, task.config_fields(), {"image_path"});
    const auto path = request.at("image_path").get<std::string>();
    std::optional<Image> cached;
    if (!timing.asset_loading_included)
        cached = read_image(path);
    auto invoke = [&]() {
        std::optional<Image> loaded;
        if (!cached)
            loaded = read_image(path);
        return task.run({sdk_image_view(cached ? *cached : *loaded)}, config);
    };
    for (int i = 0; timing.warmup_call(i); ++i)
        (void)invoke();

    std::optional<trtmc::RelativeDepthResult> last;
    Json observations = Json::array();
    for (int i = 0; timing.timed_call(i); ++i) {
        last.reset();
        const auto started = Clock::now();
        auto result = invoke();
        const auto wall_ms = elapsed_ms(started);
        last.emplace(std::move(result));
        observations.push_back({{"runtime_e2e_wall_ms", wall_ms},
                                {"depth_images", 1},
                                {"depth_pixels", last->view().depth.count}});
    }
    const auto& depth = last->view().depth;
    return {{"observations", std::move(observations)},
            {"output_summary",
             {{"depth_images", 1},
              {"depth_pixels", depth.count},
              {"height", depth.rows},
              {"width", depth.columns},
              {"depth", json_values(depth.data, depth.count)}}}};
}

Json run_disparity(const trtmc::Model& model, const Json& request, const Timing& timing,
                   const std::string& task_id) {
    if (task_id != trtmc::StereoImagesToDisparity::kTask)
        throw std::invalid_argument("disparity requires StereoImagesToDisparity");
    const auto task = task_for_operation<trtmc::StereoImagesToDisparity>(model, task_id);
    const auto config = sdk_config(request, task.config_fields(),
                                   {"left_image_path", "right_image_path", "_artifact_path"});
    const auto left_path = request.at("left_image_path").get<std::string>();
    const auto right_path = request.at("right_image_path").get<std::string>();
    auto read = [&]() {
        auto images = std::make_pair(read_image(left_path), read_image(right_path));
        if (images.first.height != images.second.height ||
            images.first.width != images.second.width)
            throw std::invalid_argument("stereo images must have identical dimensions");
        return images;
    };
    std::optional<std::pair<Image, Image>> cached;
    if (!timing.asset_loading_included)
        cached = read();
    auto invoke = [&]() {
        std::optional<std::pair<Image, Image>> loaded;
        if (!cached)
            loaded = read();
        const auto& images = cached ? *cached : *loaded;
        return task.run({sdk_image_view(images.first), sdk_image_view(images.second)}, config);
    };
    using Result = decltype(invoke());
    std::optional<Result> last;
    for (int i = 0; timing.warmup_call(i); ++i)
        last = invoke();
    Json observations = Json::array();
    for (int i = 0; timing.timed_call(i); ++i) {
        last.reset();
        const EngineGpuWindow engine_gpu;
        const auto started = Clock::now();
        auto result = invoke();
        const auto wall_ms = elapsed_ms(started);
        last.emplace(std::move(result));
        observations.push_back({{"runtime_e2e_wall_ms", wall_ms},
                                {"stereo_pairs", 1},
                                {"disparity_pixels", last->view().disparity.count}});
        engine_gpu.add_to(observations.back());
    }
    const auto& map = last->view().disparity;
    const auto path = request.at("_artifact_path").get<std::string>();
    if (map.count >
        static_cast<std::uint64_t>(std::numeric_limits<std::streamsize>::max()) / sizeof(float))
        throw std::runtime_error("disparity artifact is too large");
    std::ofstream output(path, std::ios::binary);
    output.write(reinterpret_cast<const char*>(map.data),
                 static_cast<std::streamsize>(map.count * sizeof(float)));
    output.close();
    if (!output)
        throw std::runtime_error("failed to write disparity artifact " + path);
    return {{"observations", std::move(observations)},
            {"output_summary",
             {{"stereo_pairs", 1},
              {"disparity_pixels", map.count},
              {"element_count", map.count},
              {"height", map.rows},
              {"width", map.columns},
              {"disparity_artifact", path},
              {"units", "pixels"},
              {"grid", "left_image"},
              {"convention", "x_left_minus_x_right"}}}};
}

void copy_track_mask(void* destination, const trtmc_track_frame_view_v1& frame) {
    if (!frame.mask_byte_size)
        return;
    if (frame.memory_kind == TRTMC_TRACK_HOST) {
        std::memcpy(destination, frame.masks, static_cast<std::size_t>(frame.mask_byte_size));
        return;
    }
    if (frame.memory_kind != TRTMC_TRACK_CUDA)
        throw std::runtime_error("unknown track mask memory domain");
    auto checked = [](cudaError_t status, const char* operation) {
        if (status != cudaSuccess)
            throw std::runtime_error(std::string("CUDA mask ") + operation + ": " +
                                     cudaGetErrorString(status));
    };
    cudaPointerAttributes attributes{};
    checked(cudaPointerGetAttributes(&attributes, frame.masks), "pointer query");
    if ((attributes.type != cudaMemoryTypeDevice && attributes.type != cudaMemoryTypeManaged) ||
        attributes.device != frame.device_ordinal)
        throw std::runtime_error("CUDA mask pointer does not match "
                                 "its declared device memory");
    int previous = 0;
    checked(cudaGetDevice(&previous), "get device");
    checked(cudaSetDevice(frame.device_ordinal), "set device");
    try {
        // The producer is ready at return; this synchronous copy
        // finishes before close/reuse.
        checked(cudaMemcpy(destination, frame.masks, static_cast<std::size_t>(frame.mask_byte_size),
                           cudaMemcpyDeviceToHost),
                "copy to host");
        checked(cudaSetDevice(previous), "restore device");
    } catch (...) {
        (void)cudaSetDevice(previous);
        throw;
    }
}

struct TrackSnapshot {
    trtmc::TrackClipResult owner;
    trtmc_track_clip_view_v1 metadata;
    std::vector<std::variant<std::vector<std::uint8_t>, std::vector<float>>> masks;
};
TrackSnapshot snapshot_tracks(trtmc::TrackClipResult result) {
    const auto view = result.view();
    TrackSnapshot snapshot{std::move(result), view, {}};
    for (std::uint64_t i = 0; i < view.frame_count; ++i) {
        const auto& frame = view.frames[i];
        if (frame.mask_byte_size > std::numeric_limits<std::size_t>::max())
            throw std::runtime_error("track mask exceeds host address space");
        if (frame.element_type == TRTMC_TRACK_UINT8) {
            std::vector<std::uint8_t> values(static_cast<std::size_t>(frame.mask_byte_size));
            copy_track_mask(values.data(), frame);
            snapshot.masks.emplace_back(std::move(values));
        } else if (frame.element_type == TRTMC_TRACK_FLOAT32 &&
                   frame.mask_byte_size % sizeof(float) == 0) {
            std::vector<float> values(
                static_cast<std::size_t>(frame.mask_byte_size / sizeof(float)));
            copy_track_mask(values.data(), frame);
            snapshot.masks.emplace_back(std::move(values));
        } else
            throw std::runtime_error("unknown or misaligned track mask element type");
    }
    return snapshot;
}
Json track_observation(const TrackSnapshot& snapshot, const std::vector<double>& timestamps) {
    const auto& clip = snapshot.metadata; // Metadata is owned by the retained
                                          // result, even after close.
    Json frames = Json::array(), detections = Json::array();
    std::uint64_t elements = 0;
    bool device_copy = false;
    for (std::uint64_t i = 0; i < clip.frame_count; ++i) {
        const auto& frame = clip.frames[i];
        Json masks = std::visit(
            [&](const auto& values) {
                elements += values.size();
                return json_values(values.data(), values.size());
            },
            snapshot.masks[i]);
        Json boxes = Json::array();
        for (std::uint64_t j = 0; j < frame.box_count; ++j)
            boxes.push_back({frame.boxes[j].x_min, frame.boxes[j].y_min, frame.boxes[j].x_max,
                             frame.boxes[j].y_max});
        const char* kind = frame.mask_kind == TRTMC_MASK_LOGITS        ? "logits"
                           : frame.mask_kind == TRTMC_MASK_PROBABILITY ? "probability"
                                                                       : "binary";
        device_copy |= frame.memory_kind == TRTMC_TRACK_CUDA;
        frames.push_back(
            {{"frame_index", frame.frame_index},
             {"height", frame.height},
             {"width", frame.width},
             {"timestamp_seconds", frame.frame_index < timestamps.size()
                                       ? Json(timestamps[frame.frame_index])
                                       : Json(nullptr)},
             {"masks", std::move(masks)},
             {"mask_kind", kind},
             {"mask_element_type", frame.element_type == TRTMC_TRACK_UINT8 ? "uint8" : "float32"},
             {"source_memory", frame.memory_kind == TRTMC_TRACK_HOST ? "host" : "cuda"},
             {"device_ordinal", frame.device_ordinal},
             {"mask_byte_size", frame.mask_byte_size},
             {"object_ids", json_values(frame.object_ids.data, frame.object_ids.size)},
             {"class_ids", json_values(frame.class_ids.data, frame.class_ids.size)},
             {"boxes", std::move(boxes)},
             {"box_coordinates", "original_image_pixels_xyxy"},
             {"detection_scores", json_values(frame.detection_scores, frame.detection_score_count)},
             {"tracking_scores", json_values(frame.tracker_scores, frame.tracker_score_count)},
             {"removed_object_ids",
              json_values(frame.removed_object_ids.data, frame.removed_object_ids.size)},
             {"suppressed_object_ids",
              json_values(frame.suppressed_object_ids.data, frame.suppressed_object_ids.size)}});
    }
    for (std::uint64_t i = 0; i < clip.detection_count; ++i) {
        const auto& value = clip.initial_detections[i];
        detections.push_back({{"frame_index", value.frame_index},
                              {"object_id", value.object_id},
                              {"class_id", value.class_id},
                              {"score", value.score},
                              {"prompt_box",
                               {value.prompt_box.x_min, value.prompt_box.y_min,
                                value.prompt_box.x_max, value.prompt_box.y_max}}});
    }
    return {{"tracked_frames", clip.frame_count},
            {"mask_elements", elements},
            {"frames", std::move(frames)},
            {"initial_detections", std::move(detections)},
            {"device_copy_included", device_copy}};
}

Json run_track_masks(const trtmc::Model& model, const Json& request, const Timing& timing,
                     const std::string& task_id) {
    const auto primary = task_id;
    const bool detected = primary == trtmc::FramesToDetectedMaskTracks::kTask;
    const bool prompt_frame = primary == trtmc::PromptFrameTextToMaskTracks::kTask;
    if (!detected && !prompt_frame && primary != trtmc::FramesTextToMaskTracks::kTask)
        throw std::invalid_argument("track_masks requires an exact tracking Task");
    if (detected && request.contains("prompt"))
        throw std::invalid_argument("detector tracking has no text prompt input");
    if (!detected && request.contains("device_masks"))
        throw std::invalid_argument("device_masks requires detector tracking");
    if (prompt_frame && request.contains("segment_config"))
        throw std::invalid_argument("prompt-frame Config belongs to creation only");
    const auto paths = request.at("frame_paths").get<std::vector<std::string>>();
    if (paths.empty())
        throw std::invalid_argument("tracking requires a nonempty complete clip");
    const auto prompt = detected ? std::string{} : request.at("prompt").get<std::string>();
    const bool device = request.value("device_masks", false);
    const auto timestamps = request.value("timestamps_seconds", std::vector<double>{});
    auto read = [&]() {
        std::vector<Image> images;
        for (const auto& path : paths)
            images.push_back(read_image(path));
        return images;
    };
    auto video = [&](const std::vector<Image>& images) {
        trtmc::VideoInput result;
        for (const auto& image : images)
            result.frames.push_back(sdk_image_view(image));
        result.timestamps_seconds = timestamps;
        return result;
    };
    std::optional<std::vector<Image>> cached;
    trtmc::VideoInput cached_clip;
    if (!timing.asset_loading_included) {
        cached = read();
        cached_clip = video(*cached);
    }
    if (detected) {
        const auto task = task_for_operation<trtmc::FramesToDetectedMaskTracks>(model, task_id);
        const auto fields = task.config_fields();
        const auto config = sdk_config(
            request, fields,
            {"frame_paths", "timestamps_seconds", "prompt", "device_masks", "segment_config"});
        const auto segment =
            request.contains("segment_config")
                ? sdk_config({{"config", request.at("segment_config")}}, fields, {})
                : trtmc::Config{};
        auto session = task.create(config);
        auto measured = measure(
            timing,
            [&]() {
                std::optional<std::vector<Image>> loaded;
                trtmc::VideoInput clip;
                if (!cached) {
                    loaded = read();
                    clip = video(*loaded);
                }
                const auto& input = cached ? cached_clip : clip;
                auto result = device ? session.device_masks().segment_device(input, segment)
                                     : session.segment(input, segment);
                // Copy every mask before the next call invalidates
                // borrowed device storage.
                return snapshot_tracks(std::move(result));
            },
            [&](const TrackSnapshot& result) {
                auto output = track_observation(result, timestamps);
                output["lifecycle_scope"] = "reused_session_segment_snapshot_create_close_"
                                            "excluded";
                return output;
            });
        session.close();
        return measured;
    }
    struct Result {
        TrackSnapshot final;
        std::optional<TrackSnapshot> prompt;
    };
    auto run = [&](const auto& task, auto invoke) {
        const auto fields = task.config_fields();
        const auto config = sdk_config(
            request, fields,
            {"frame_paths", "timestamps_seconds", "prompt", "device_masks", "segment_config"});
        const auto segment =
            request.contains("segment_config")
                ? sdk_config({{"config", request.at("segment_config")}}, fields, {})
                : trtmc::Config{};
        return measure(
            timing,
            [&]() {
                std::optional<std::vector<Image>> loaded;
                trtmc::VideoInput clip;
                if (!cached) {
                    loaded = read();
                    clip = video(*loaded);
                }
                return invoke(task, config, segment, cached ? cached_clip : clip);
            },
            [&](const Result& result) {
                auto output = track_observation(result.final, timestamps);
                if (result.prompt)
                    output["prompt_snapshot"] = track_observation(*result.prompt, timestamps);
                output["lifecycle_scope"] = prompt_frame ? "fresh_create_accept_first_frame_"
                                                           "continue_complete_clip_snapshot_close"
                                                         : "fresh_create_segment_snapshot_close";
                return output;
            });
    };
    if (prompt_frame)
        return run(task_for_operation<trtmc::PromptFrameTextToMaskTracks>(model, task_id),
                   [&](const auto& task, const auto& config, const auto&, const auto& clip) {
                       auto session = task.create(prompt, config);
                       auto first =
                           snapshot_tracks(session.accept_prompt_frame(clip.frames.front()));
                       auto consolidated =
                           snapshot_tracks(session.continue_borrowed(first.owner, clip));
                       session.close();
                       return Result{std::move(consolidated), std::move(first)};
                   });
    return run(task_for_operation<trtmc::FramesTextToMaskTracks>(model, task_id),
               [&](const auto& task, const auto& config, const auto& segment, const auto& clip) {
                   auto session = task.create(config);
                   auto result = snapshot_tracks(session.segment(clip, prompt, segment));
                   session.close();
                   return Result{std::move(result), {}};
               });
}

Json run_track_points(const trtmc::Model& model, const Json& request, const Timing& timing,
                      const std::string& task_id) {
    const auto task = task_for_operation<trtmc::FramesPointsToMaskTracks>(model, task_id);
    const auto config =
        sdk_config(request, task.config_fields(),
                   {"frame_paths", "points", "frame_index", "object_id", "timestamps_seconds"});
    const auto paths = request.at("frame_paths").get<std::vector<std::string>>();
    if (paths.empty())
        throw std::invalid_argument("point tracking requires a nonempty complete clip");
    const auto timestamps = request.value("timestamps_seconds", std::vector<double>{});
    std::vector<trtmc::PointPrompt> points;
    for (const auto& item : request.at("points")) {
        const auto values = item.get<std::vector<float>>();
        if (values.size() != 3)
            throw std::invalid_argument("each point prompt must be [x, y, label]");
        points.push_back({{values[0], values[1]}, values[2] != 0.0F});
    }
    const trtmc::FrameObjectPoints prompt{request.value("frame_index", std::uint64_t{0}),
                                          request.value("object_id", std::int64_t{1}),
                                          {points.data(), points.size()},
                                          trtmc::PointUpdate::Replace};
    if (prompt.frame_index >= paths.size())
        throw std::invalid_argument("frame_index must name a frame of the clip");
    auto read = [&]() {
        std::vector<Image> images;
        for (const auto& path : paths)
            images.push_back(read_image(path));
        return images;
    };
    auto video = [&](const std::vector<Image>& images) {
        trtmc::VideoInput result;
        for (const auto& image : images)
            result.frames.push_back(sdk_image_view(image));
        result.timestamps_seconds = timestamps;
        return result;
    };
    std::optional<std::vector<Image>> cached;
    trtmc::VideoInput cached_clip;
    if (!timing.asset_loading_included) {
        cached = read();
        cached_clip = video(*cached);
    }
    // One call: create the session with the prompt, propagate it forward through the whole
    // clip, snapshot every frame and close.
    return measure(
        timing,
        [&]() {
            std::optional<std::vector<Image>> loaded;
            trtmc::VideoInput clip;
            if (!cached) {
                loaded = read();
                clip = video(*loaded);
            }
            const auto& input = cached ? cached_clip : clip;
            auto started = task.create(input, prompt, config);
            std::vector<TrackSnapshot> snapshots;
            snapshots.push_back(snapshot_tracks(std::move(started.initial)));
            auto propagation = started.session.propagate({prompt.frame_index,
                                                          input.frames.size() - prompt.frame_index,
                                                          trtmc::PropagationDirection::Forward});
            while (auto step = propagation.next())
                snapshots.push_back(snapshot_tracks(std::move(*step)));
            propagation.close();
            started.session.close();
            return snapshots;
        },
        [&](const std::vector<TrackSnapshot>& snapshots) {
            Json frames = Json::array();
            std::uint64_t tracked = 0, elements = 0;
            for (std::size_t i = 1; i < snapshots.size(); ++i) {
                auto output = track_observation(snapshots[i], timestamps);
                tracked += output.at("tracked_frames").get<std::uint64_t>();
                elements += output.at("mask_elements").get<std::uint64_t>();
                for (auto& frame : output.at("frames"))
                    frames.push_back(std::move(frame));
            }
            return Json{
                {"tracked_frames", tracked},
                {"mask_elements", elements},
                {"frames", std::move(frames)},
                {"prompt_snapshot", track_observation(snapshots.front(), timestamps)},
                {"lifecycle_scope", "fresh_create_prompt_propagate_forward_snapshot_close"}};
        });
}

struct PreparedCrop {
    trtmc::PoseCropPhase stage;
    std::uint64_t iteration;
    std::optional<std::vector<float>> query_poses;
    trtmc::PoseCrops crops;
};
std::vector<PreparedCrop> read_crop_batches(const Json& input) {
    if (!input.is_array() || input.empty())
        throw std::invalid_argument("preprocessed crop_batches must be nonempty");
    std::vector<PreparedCrop> result;
    for (const auto& entry : input) {
        const auto stage = entry.at("stage").get<std::string>();
        if (stage != "refinement" && stage != "scoring")
            throw std::invalid_argument("unknown crop stage");
        const auto& iteration = entry.at("iteration");
        if (!iteration.is_number_integer() || iteration < 0)
            throw std::invalid_argument("crop iteration must be nonnegative");
        const auto& shape = entry.at("shape");
        if (!shape.is_array() || shape.size() != 4)
            throw std::invalid_argument("crop shape must be [N,H,W,6]");
        for (const auto& axis : shape)
            if (!axis.is_number_integer() || axis <= 0)
                throw std::invalid_argument("crop axes must be positive integers");
        if (shape[3] != 6 || shape[1] > UINT32_MAX || shape[2] > UINT32_MAX)
            throw std::invalid_argument("crop shape must use positive uint32 spatial axes "
                                        "and six channels");
        const bool independent = entry.value("pose_independent", false);
        if (independent == entry.contains("query_poses_path"))
            throw std::invalid_argument("crop batch requires either query_poses_path or an "
                                        "explicit pose_independent choice");
        PreparedCrop crop{stage == "refinement" ? trtmc::PoseCropPhase::Refinement
                                                : trtmc::PoseCropPhase::Scoring,
                          iteration.get<std::uint64_t>(),
                          std::nullopt,
                          {}};
        if (!independent)
            crop.query_poses = read_float32(entry.at("query_poses_path").get<std::string>());
        crop.crops = {read_float32(entry.at("rendered_path").get<std::string>()),
                      read_float32(entry.at("observed_path").get<std::string>()),
                      shape[0].get<std::uint64_t>(),
                      shape[1].get<std::uint32_t>(),
                      shape[2].get<std::uint32_t>(),
                      6};
        result.push_back(std::move(crop));
    }
    return result;
}
struct PreparedPose {
    std::vector<float> poses;
    std::uint64_t count;
    float diameter;
    std::vector<PreparedCrop> batches;
};
PreparedPose read_pose(const Json& input) {
    const auto& count = input.at("hypothesis_count");
    if (!count.is_number_integer() || count <= 0)
        throw std::invalid_argument("hypothesis_count must be positive");
    if (!input.contains("mesh_diameter_meters"))
        throw std::invalid_argument("pose input requires mesh_diameter_meters");
    return {read_float32(input.at("candidate_poses_path").get<std::string>()),
            count.get<std::uint64_t>(), input_float(input, "mesh_diameter_meters", 0),
            read_crop_batches(input.at("crop_batches"))};
}
struct CropQuery {
    trtmc::PoseCropPhase stage;
    std::uint64_t iteration, count;
    std::vector<float> poses;
};
trtmc::PoseCrops consume_crop(const std::vector<PreparedCrop>& batches, std::size_t& cursor,
                              std::vector<CropQuery>& queries, const trtmc::PoseCropQuery& query) {
    if (cursor == batches.size())
        throw std::invalid_argument("no preprocessed crop batch for provider query");
    const auto& batch = batches[cursor];
    if (query.stage != batch.stage || query.iteration != batch.iteration ||
        query.poses.count != batch.crops.count || query.poses.count > SIZE_MAX / 16 ||
        query.poses.values.size() != query.poses.count * 16 ||
        (batch.query_poses && (query.poses.values.size() != batch.query_poses->size() ||
                               !std::equal(query.poses.values.begin(), query.poses.values.end(),
                                           batch.query_poses->begin()))))
        throw std::invalid_argument("preprocessed crop query does not match stage, "
                                    "iteration or actual poses");
    queries.push_back({query.stage,
                       query.iteration,
                       query.poses.count,
                       {query.poses.values.begin(), query.poses.values.end()}});
    ++cursor;
    return batch.crops;
}
struct PoseSnapshot {
    trtmc::RefinedPosesResult result;
    std::vector<CropQuery> queries;
};
Json pose_observation(const PoseSnapshot& result) {
    const auto& view = result.result.view();
    Json queries = Json::array();
    for (const auto& query : result.queries)
        queries.push_back(
            {{"stage", query.stage == trtmc::PoseCropPhase::Refinement ? "refinement" : "scoring"},
             {"iteration", query.iteration},
             {"shape", {query.count, 4, 4}},
             {"poses", query.poses}});
    return {
        {"refined_hypotheses", view.refined_poses.count},
        {"shape", {view.refined_poses.count, 4, 4}},
        {"refined_poses", json_values(view.refined_poses.values, view.refined_poses.value_count)},
        {"scores", json_values(view.scores, view.score_count)},
        {"best_index", view.best_index},
        {"all_poses_rigid", view.all_poses_rigid != 0},
        {"refinement_ms", view.refinement_ms},
        {"scoring_ms", view.scoring_ms},
        {"crop_queries", std::move(queries)}};
}
Json run_refine_pose(const trtmc::Model& model, const Json& request, const Timing& timing,
                     const std::string& task_id) {
    const auto task = task_for_operation<trtmc::PoseHypothesesCropsToRefinedPoses>(model, task_id);
    const auto config = sdk_config(
        request, task.config_fields(),
        {"candidate_poses_path", "hypothesis_count", "mesh_diameter_meters", "crop_batches"});
    std::optional<PreparedPose> cached;
    if (!timing.asset_loading_included)
        cached = read_pose(request);
    return measure(
        timing,
        [&]() {
            std::optional<PreparedPose> loaded;
            if (!cached)
                loaded = read_pose(request);
            const auto& input = cached ? *cached : *loaded;
            std::size_t cursor = 0;
            std::vector<CropQuery> queries;
            auto result = task.run({{{input.poses.data(), input.poses.size()}, input.count},
                                    input.diameter,
                                    [&](const auto& query) {
                                        return consume_crop(input.batches, cursor, queries, query);
                                    }},
                                   config);
            if (cursor != input.batches.size())
                throw std::invalid_argument("unused preprocessed crop batches");
            return PoseSnapshot{std::move(result), std::move(queries)};
        },
        pose_observation);
}
Json run_track_pose(const trtmc::Model& model, const Json& request, const Timing& timing,
                    const std::string& task_id) {
    const auto task = task_for_operation<trtmc::CropPoseTracking>(model, task_id);
    const auto fields = task.config_fields();
    const auto config = sdk_config(request, fields, {"initialization", "updates"});
    const auto& initial = request.at("initialization");
    const auto& updates = request.at("updates");
    if (!updates.is_array() || updates.empty())
        throw std::invalid_argument("pose tracking requires nonempty updates");
    const auto initial_config = sdk_config(
        initial, fields,
        {"candidate_poses_path", "hypothesis_count", "mesh_diameter_meters", "crop_batches"});
    std::vector<trtmc::Config> update_config;
    for (const auto& item : updates)
        update_config.push_back(sdk_config(item, fields, {"crop_batches"}));
    struct Inputs {
        PreparedPose initial;
        std::vector<std::vector<PreparedCrop>> updates;
    };
    auto read = [&]() {
        Inputs input{read_pose(initial), {}};
        for (const auto& item : updates)
            input.updates.push_back(read_crop_batches(item.at("crop_batches")));
        return input;
    };
    std::optional<Inputs> cached;
    if (!timing.asset_loading_included)
        cached = read();
    return measure(
        timing,
        [&]() {
            std::optional<Inputs> loaded;
            if (!cached)
                loaded = read();
            const auto& input = cached ? *cached : *loaded;
            auto session = task.create(config);
            std::vector<PoseSnapshot> results;
            std::size_t cursor = 0;
            std::vector<CropQuery> queries;
            auto first = session.initialize(
                {{{input.initial.poses.data(), input.initial.poses.size()}, input.initial.count},
                 input.initial.diameter,
                 [&](const auto& query) {
                     return consume_crop(input.initial.batches, cursor, queries, query);
                 }},
                initial_config);
            if (cursor != input.initial.batches.size())
                throw std::invalid_argument("unused initialization crop batches");
            results.push_back({std::move(first), std::move(queries)});
            for (std::size_t i = 0; i < input.updates.size(); ++i) {
                cursor = 0;
                queries.clear();
                auto next = session.track(
                    [&](const auto& query) {
                        return consume_crop(input.updates[i], cursor, queries, query);
                    },
                    update_config[i]);
                if (cursor != input.updates[i].size())
                    throw std::invalid_argument("unused tracking crop batches");
                results.push_back({std::move(next), std::move(queries)});
            }
            session.close();
            return results;
        },
        [](const auto& results) {
            Json updates = Json::array();
            for (std::size_t i = 1; i < results.size(); ++i)
                updates.push_back(pose_observation(results[i]));
            return Json{{"initialization", pose_observation(results.front())},
                        {"pose_updates", updates.size()},
                        {"updates", std::move(updates)},
                        {"lifecycle_scope", "fresh_create_initialize_track_all_close"}};
        });
}

Json run_geometry(const trtmc::Model& model, const Json& request, const Timing& timing,
                  const std::string& task_id) {
    const auto task = task_for_operation<trtmc::ImageToMetricGeometry>(model, task_id);
    const auto config =
        sdk_config(request, task.config_fields(), {"image_path", "_artifact_prefix"});
    const auto path = request.at("image_path").get<std::string>();
    std::optional<Image> cached;
    if (!timing.asset_loading_included)
        cached = read_image(path);
    auto invoke = [&]() {
        std::optional<Image> loaded;
        if (!cached)
            loaded = read_image(path);
        return task.run({sdk_image_view(cached ? *cached : *loaded)}, config);
    };
    std::optional<trtmc::MetricGeometryResult> last;
    for (int i = 0; timing.warmup_call(i); ++i)
        last = invoke();
    Json observations = Json::array();
    for (int i = 0; timing.timed_call(i); ++i) {
        last.reset();
        const EngineGpuWindow engine_gpu;
        const auto started = Clock::now();
        auto result = invoke();
        const auto wall_ms = elapsed_ms(started);
        last.emplace(std::move(result));
        observations.push_back({{"runtime_e2e_wall_ms", wall_ms},
                                {"geometry_images", 1},
                                {"geometry_pixels", last->view().pixel_count}});
        engine_gpu.add_to(observations.back());
    }
    const auto& view = last->view();
    const auto prefix = request.at("_artifact_prefix").get<std::string>();
    write_binary_artifact(prefix + ".points.f32", view.points, view.point_value_count);
    write_binary_artifact(prefix + ".depth.f32", view.depth, view.pixel_count);
    write_binary_artifact(prefix + ".mask.u8", view.valid, view.pixel_count);
    Json intrinsics = Json::array();
    for (int row = 0; row < 3; ++row)
        intrinsics.push_back({view.normalized_intrinsics[row * 3],
                              view.normalized_intrinsics[row * 3 + 1],
                              view.normalized_intrinsics[row * 3 + 2]});
    return {{"observations", std::move(observations)},
            {"output_summary",
             {{"geometry_images", 1},
              {"geometry_pixels", view.pixel_count},
              {"height", view.height},
              {"width", view.width},
              {"point_shape", {view.height, view.width, 3}},
              {"valid_pixels", std::count(view.valid, view.valid + view.pixel_count, 1)},
              {"normalized_intrinsics", std::move(intrinsics)},
              {"units", "meters"},
              {"camera_axes", {"right", "down", "forward"}},
              {"intrinsics_coordinates", "normalized_uv"},
              {"points_artifact", prefix + ".points.f32"},
              {"depth_artifact", prefix + ".depth.f32"},
              {"valid_mask_artifact", prefix + ".mask.u8"}}}};
}

Json run_detect(const trtmc::Model& model, const Json& request, const Timing& timing,
                const std::string& task_id) {
    if (request.contains("prompt"))
        throw std::invalid_argument("image-only detection has no prompt input");
    const auto task = task_for_operation<trtmc::ImageToBoxes>(model, task_id);
    const auto config = sdk_config(request, task.config_fields(), {"image_path"});
    const auto path = request.at("image_path").get<std::string>();
    std::optional<Image> cached;
    std::optional<trtmc::ImageToBoxesRequest> cached_request;
    if (!timing.asset_loading_included) {
        cached = read_image(path);
        cached_request = trtmc::ImageToBoxesRequest{sdk_image_view(*cached)};
    }
    return measure(
        timing,
        [&]() {
            if (cached)
                return task.run(*cached_request, config);
            const auto input = read_image(path);
            return task.run({sdk_image_view(input)}, config);
        },
        [](const auto& result) {
            const auto& view = result.view();
            Json boxes = Json::array(), scores = Json::array(), classes = Json::array();
            for (std::uint64_t i = 0; i < view.count; ++i) {
                const auto& item = view.boxes[i];
                for (const float coordinate :
                     {item.box.x_min, item.box.y_min, item.box.x_max, item.box.y_max})
                    boxes.push_back(coordinate);
                scores.push_back(item.score);
                classes.push_back(item.class_id);
            }
            return Json{{"detected_images", 1},
                        {"detections", view.count},
                        {"image_height", view.image_height},
                        {"image_width", view.image_width},
                        {"boxes", std::move(boxes)},
                        {"scores", std::move(scores)},
                        {"class_ids", std::move(classes)},
                        {"shape", {view.count, 4}},
                        {"coordinates", "xyxy"},
                        {"units", "pixels"}};
        });
}

Json run_ground_boxes(const trtmc::Model& model, const Json& request, const Timing& timing,
                      const std::string& task_id) {
    check_batch_size(request, 1);
    const auto task = task_for_operation<trtmc::ImageTextToBoxes>(model, task_id);
    const auto config =
        sdk_config(request, task.config_fields(), {"image_path", "prompt", "batch_size"});
    const auto path = request.at("image_path").get<std::string>();
    const auto prompt = request.at("prompt").get<std::string>();
    std::optional<Image> cached;
    if (!timing.asset_loading_included)
        cached = read_image(path);
    // The grounded view carries no image size, so the observation
    // reports the size of the image whose pixels the boxes are
    // stated in.
    std::uint32_t height = 0, width = 0;
    return measure(
        timing,
        [&]() {
            std::optional<Image> loaded;
            if (!cached)
                loaded = read_image(path);
            const Image& image = cached ? *cached : *loaded;
            height = static_cast<std::uint32_t>(image.height);
            width = static_cast<std::uint32_t>(image.width);
            return task.run({sdk_image_view(image), prompt}, config);
        },
        [&](const auto& result) {
            const auto& view = result.view();
            Json boxes = Json::array(), scores = Json::array(), labels = Json::array();
            for (std::uint64_t i = 0; i < view.count; ++i) {
                const auto& item = view.boxes[i];
                for (const float coordinate :
                     {item.box.x_min, item.box.y_min, item.box.x_max, item.box.y_max})
                    boxes.push_back(coordinate);
                scores.push_back(item.has_confidence ? Json(item.confidence) : Json(nullptr));
                labels.push_back(std::string(trtmc::detail::string_view(item.label)));
            }
            return Json{
                {"detected_images", 1},
                {"detections", view.count},
                {"image_height", height},
                {"image_width", width},
                {"boxes", std::move(boxes)},
                {"scores", std::move(scores)},
                {"labels", std::move(labels)},
                {"shape", {view.count, 4}},
                {"coordinates", "xyxy"},
                {"units", "pixels"},
                {"raw_response", std::string(trtmc::detail::string_view(view.raw_response))},
                {"parse_complete", view.parse_complete != 0}};
        });
}

Json run_relation_scores(const trtmc::Model& model, const Json& request, const Timing& timing,
                         const std::string& task_id) {
    if (task_id != trtmc::TextEntityPairToRelationScores::kTask)
        throw std::invalid_argument("relation_scores requires "
                                    "TextEntityPairToRelationScores");
    check_batch_size(request, 1);
    const auto task = task_for_operation<trtmc::TextEntityPairToRelationScores>(model, task_id);
    const auto config = sdk_config(request, task.config_fields(),
                                   {"prompt", "text", "subject_span", "object_span", "batch_size"});
    const std::string text = request.contains("prompt") ? request.at("prompt").get<std::string>()
                                                        : request.at("text").get<std::string>();
    auto parse_span = [&](const char* key) -> trtmc::EntityByteSpan {
        const auto& span = request.at(key);
        if (!span.is_array() || span.size() != 2)
            throw std::invalid_argument(std::string(key) + " must be a [begin, end] byte span");
        return {span.at(0).get<std::uint64_t>(), span.at(1).get<std::uint64_t>()};
    };
    const trtmc::TextEntityPairToRelationScoresRequest input{text, parse_span("subject_span"),
                                                             parse_span("object_span")};
    return measure(
        timing, [&]() { return task.run(input, config); },
        [](const trtmc::LabelScoresResult& result) {
            const auto scores = result.scores();
            auto labels = Json::array();
            for (auto label : result.labels())
                labels.push_back(std::string(label));
            Json output{{"scored_relations", 1},
                        {"scores", json_values(scores)},
                        {"score_kind", score_kind(result.kind())},
                        {"labels", std::move(labels)},
                        {"vocabulary_id", std::string(result.vocabulary_id())},
                        {"top_class", -1},
                        {"top_score", nullptr}};
            if (!scores.empty()) {
                const auto best = std::max_element(scores.begin(), scores.end());
                output["top_class"] = best - scores.begin();
                output["top_score"] = *best;
            }
            return output;
        });
}

Json run_detect_points(const trtmc::Model& model, const Json& request, const Timing& timing,
                       const std::string& task_id) {
    check_batch_size(request, 1);
    const auto task = task_for_operation<trtmc::ImageTextToPoints>(model, task_id);
    const auto config =
        sdk_config(request, task.config_fields(), {"image_path", "prompt", "batch_size"});
    const auto path = request.at("image_path").get<std::string>();
    const auto prompt = request.value("prompt", std::string{});
    std::optional<Image> cached;
    if (!timing.asset_loading_included)
        cached = read_image(path);
    std::uint32_t height = 0, width = 0;
    return measure(
        timing,
        [&]() {
            std::optional<Image> loaded;
            if (!cached)
                loaded = read_image(path);
            const Image& image = cached ? *cached : *loaded;
            height = static_cast<std::uint32_t>(image.height);
            width = static_cast<std::uint32_t>(image.width);
            return task.run({sdk_image_view(image), prompt}, config);
        },
        [&](const auto& result) {
            const auto& view = result.view();
            Json points = Json::array(), scores = Json::array(), labels = Json::array();
            for (std::uint64_t i = 0; i < view.count; ++i) {
                const auto& item = view.points[i];
                points.push_back(item.point.x);
                points.push_back(item.point.y);
                scores.push_back(item.has_confidence ? Json(item.confidence) : Json(nullptr));
                labels.push_back(std::string(trtmc::detail::string_view(item.label)));
            }
            return Json{
                {"detected_images", 1},
                {"keypoints", view.count},
                {"image_height", height},
                {"image_width", width},
                {"points", std::move(points)},
                {"scores", std::move(scores)},
                {"labels", std::move(labels)},
                {"shape", {view.count, 2}},
                {"coordinates", "xy"},
                {"units", "pixels"},
                {"raw_response", std::string(trtmc::detail::string_view(view.raw_response))},
                {"parse_complete", view.parse_complete != 0}};
        });
}

Json run_structure(const trtmc::Model& model, const Json& request, const Timing& timing,
                   const std::string& task_id) {
    const auto task = task_for_operation<trtmc::MolecularDocumentToStructure>(model, task_id);
    const auto config =
        sdk_config(request, task.config_fields(),
                   {"document_path", "input_encoding", "source_path", "_artifact_prefix"});
    const auto path = request.at("document_path").get<std::string>();
    const auto source_path = request.value("source_path", path);
    std::string encoding;
    if (request.contains("input_encoding"))
        encoding = request.at("input_encoding").get<std::string>();
    else {
        const auto extension = std::filesystem::path(path).extension().string();
        if (extension == ".yaml" || extension == ".yml")
            encoding = "yaml";
        else if (extension == ".json")
            encoding = "json";
        else if (extension == ".b2rq")
            encoding = "b2rq";
        else
            throw std::invalid_argument("unknown structure request extension; specify "
                                        "input_encoding");
    }
    auto read = [&]() {
        std::ifstream input(path, std::ios::binary);
        if (!input)
            throw std::runtime_error("cannot read molecular document " + path);
        std::string document{std::istreambuf_iterator<char>(input),
                             std::istreambuf_iterator<char>()};
        if (input.bad())
            throw std::runtime_error("failed to read molecular document " + path);
        return document;
    };
    auto input_view = [&](const std::string& document) {
        return trtmc::MolecularDocumentToStructureRequest{
            {reinterpret_cast<const std::uint8_t*>(document.data()), document.size()},
            encoding,
            source_path};
    };
    std::optional<std::string> cached;
    std::optional<trtmc::MolecularDocumentToStructureRequest> cached_request;
    std::size_t document_size = 0;
    if (!timing.asset_loading_included) {
        cached = read();
        document_size = cached->size();
        cached_request = input_view(*cached);
    }
    auto invoke = [&]() {
        if (cached)
            return task.run(*cached_request, config);
        const auto document = read();
        document_size = document.size();
        return task.run(input_view(document), config);
    };
    std::optional<trtmc::MolecularStructureResult> last;
    for (int i = 0; timing.warmup_call(i); ++i)
        last = invoke();
    Json observations = Json::array();
    for (int i = 0; timing.timed_call(i); ++i) {
        last.reset();
        const EngineGpuWindow engine_gpu;
        const auto started = Clock::now();
        auto result = invoke();
        const auto wall_ms = elapsed_ms(started);
        last.emplace(std::move(result));
        observations.push_back({{"runtime_e2e_wall_ms", wall_ms},
                                {"structures", 1},
                                {"structure_bytes", last->structure().size()},
                                {"document_bytes", document_size}});
        engine_gpu.add_to(observations.back());
    }
    const bool pdb = last->format() == trtmc::MolecularStructureFormat::Pdb;
    const auto prefix = request.at("_artifact_prefix").get<std::string>();
    const auto structure_path = prefix + (pdb ? ".pdb" : ".cif");
    const auto metadata_path = prefix + ".metadata.json";
    // Both result views are written by byte count, including any
    // embedded NUL.
    write_binary_artifact(structure_path, last->structure().data(), last->structure().size());
    write_binary_artifact(metadata_path, last->metadata_json().data(),
                          last->metadata_json().size());
    Json confidence = nullptr;
    if (const auto values = last->confidence())
        confidence = {{"confidence_score", values->confidence_score},
                      {"ptm", values->ptm},
                      {"iptm", values->iptm},
                      {"ligand_iptm", values->ligand_iptm},
                      {"protein_iptm", values->protein_iptm},
                      {"complex_plddt", values->complex_plddt},
                      {"complex_iplddt", values->complex_iplddt},
                      {"plddt", json_values(values->plddt.data, values->plddt.size)}};
    return {{"observations", std::move(observations)},
            {"output_summary",
             {{"structures", 1},
              {"structure_bytes", last->structure().size()},
              {"document_bytes", document_size},
              {"metadata_bytes", last->metadata_json().size()},
              {"format", pdb ? "pdb" : "mmcif"},
              {"input_encoding", encoding},
              {"source_path", source_path},
              {"confidence", std::move(confidence)},
              {"structure_artifact", structure_path},
              {"metadata_artifact", metadata_path}}}};
}

Json run_translate(const trtmc::Model& model, const Json& request, const Timing& timing,
                   const std::string& task_id) {
    const auto task = task_for_operation<trtmc::TextTranslation>(model, task_id);
    const trtmc::TextTranslationRequest input{request.at("source_text").get<std::string>(),
                                              language_input(request, "target_language"),
                                              language_input(request, "source_language")};
    const auto config = sdk_config(request, task.config_fields(),
                                   {"source_text", "source_language", "target_language"});
    return measure(timing, [&]() { return task.run(input, config); }, text_observation);
}

std::vector<float> optional_float32(const Json& request, const char* name) {
    return request.contains(name) ? read_float32(request.at(name).get<std::string>())
                                  : std::vector<float>{};
}

Json run_latent_generate(const trtmc::Model& model, const Json& request, const Timing& timing,
                         const std::string& task_id) {
    const bool conditioned = task_id == trtmc::LatentConditionedTextGeneration::kTask;
    if (conditioned &&
        (!request.contains("condition_latents_path") || !request.contains("condition_mask_path")))
        throw std::invalid_argument("conditioned generation requires raw condition latents "
                                    "and mask");
    if (!conditioned &&
        (request.contains("condition_latents_path") || request.contains("condition_mask_path")))
        throw std::invalid_argument("raw condition inputs require "
                                    "the conditioned latent Task");
    const auto prompt = request.value("prompt", std::string{});
    struct Inputs {
        std::vector<float> condition, mask, initial, noise, steps;
    };
    auto read = [&]() {
        return Inputs{optional_float32(request, "condition_latents_path"),
                      optional_float32(request, "condition_mask_path"),
                      optional_float32(request, "initial_latents_path"),
                      optional_float32(request, "sde_noises_path"),
                      optional_float32(request, "sampling_steps_path")};
    };
    auto run = [&](const auto& task, auto make_input) {
        const auto fields = task.config_fields();
        const auto config =
            sdk_config(request, fields,
                       {"prompt", "condition_latents_path", "condition_mask_path",
                        "initial_latents_path", "sde_noises_path", "sampling_steps_path"});
        const bool explicit_steps = request.contains("sampling_steps_path");
        if (explicit_steps && std::none_of(fields.begin(), fields.end(), [](const auto& field) {
                return field.name == "sampling_steps" && field.kind == trtmc::ConfigKind::F64List;
            }))
            throw std::invalid_argument("selected Task does not declare sampling_steps as "
                                        "a float list");
        auto options_for = [&](const Inputs& input) {
            auto options = config;
            if (explicit_steps)
                options.add("sampling_steps",
                            std::vector<double>(input.steps.begin(), input.steps.end()));
            return options;
        };
        std::optional<Inputs> cached;
        std::optional<decltype(make_input(Inputs{}))> cached_request;
        trtmc::Config cached_config;
        if (!timing.asset_loading_included) {
            cached = read();
            cached_request = make_input(*cached);
            cached_config = options_for(*cached);
        }
        return measure(
            timing,
            [&]() {
                if (cached)
                    return task.run(*cached_request, cached_config);
                const auto input = read();
                return task.run(make_input(input), options_for(input));
            },
            text_observation);
    };
    auto view = [](const std::vector<float>& values) {
        return trtmc::Span<const float>{values.data(), values.size()};
    };
    if (conditioned)
        return run(task_for_operation<trtmc::LatentConditionedTextGeneration>(model, task_id),
                   [&](const auto& input) {
                       return trtmc::LatentConditionedTextGenerationRequest{
                           view(input.condition), view(input.mask), view(input.initial),
                           view(input.noise), prompt};
                   });
    return run(
        task_for_operation<trtmc::LatentReplayToText>(model, task_id), [&](const auto& input) {
            return trtmc::LatentReplayToTextRequest{view(input.initial), prompt, view(input.noise)};
        });
}

Json run_latent_step(const trtmc::Model& model, const Json& request, const Timing& timing,
                     const std::string& task_id, bool decoder) {
    const bool packed = request.contains("branch_path") || request.contains("trunk_path");
    if (packed) {
        if (!request.contains("branch_path") || !request.contains("trunk_path"))
            throw std::invalid_argument("native-packed input requires branch_path and "
                                        "trunk_path");
        for (const auto* key : {"latents_path", "shape", "timestep", "self_condition_path"})
            if (request.contains(key))
                throw std::invalid_argument("native-packed input cannot include logical "
                                            "latent operands");
    }
    struct Inputs {
        std::vector<float> latent, self;
        std::uint64_t rows{0}, columns{0};
        double timestep{0};
        std::optional<double> guidance;
        trtmc::FloatMatrixView latents() const {
            return {{latent.data(), latent.size()}, rows, columns};
        }
        trtmc::FloatMatrixView self_condition() const {
            return self.empty() ? trtmc::FloatMatrixView{}
                                : trtmc::FloatMatrixView{{self.data(), self.size()}, rows, columns};
        }
    };
    auto read = [&]() {
        Inputs input;
        if (packed) {
            input.latent = read_float32(request.at("branch_path").get<std::string>());
            const auto controls = read_float32(request.at("trunk_path").get<std::string>());
            if (controls.size() != 3 ||
                !std::all_of(controls.begin(), controls.end(),
                             [](float value) { return std::isfinite(value); }))
                throw std::invalid_argument("trunk must contain finite timestep, guidance "
                                            "and decoder selector");
            if ((controls[2] >= 0.5F) != decoder)
                throw std::invalid_argument("trunk decoder selector conflicts with the "
                                            "requested latent Task");
            input.timestep = controls[0];
            input.guidance = controls[1];
        } else {
            input.latent = read_float32(request.at("latents_path").get<std::string>());
            input.self = optional_float32(request, "self_condition_path");
            const auto& shape = request.at("shape");
            if (!shape.is_array() || shape.size() != 2 || !shape[0].is_number_integer() ||
                !shape[1].is_number_integer() || shape[0] <= 0 || shape[1] <= 0)
                throw std::invalid_argument("latent shape must be positive "
                                            "[position,latent_channel]");
            input.rows = shape[0].get<std::uint64_t>();
            input.columns = shape[1].get<std::uint64_t>();
            const auto& time = request.at("timestep");
            if (!time.is_number() || !std::isfinite(time.get<double>()))
                throw std::invalid_argument("timestep must be a finite number");
            input.timestep = time.get<double>();
        }
        return input;
    };
    auto run = [&](const auto& task, auto make_input, auto observe) {
        const auto fields = task.config_fields();
        const auto config = sdk_config(request, fields,
                                       {"branch_path", "trunk_path", "latents_path",
                                        "self_condition_path", "shape", "timestep"});
        if (packed && std::none_of(fields.begin(), fields.end(), [](const auto& field) {
                return field.name == "self_cond_cfg_scale" && field.kind == trtmc::ConfigKind::F64;
            }))
            throw std::invalid_argument("selected Task does not declare "
                                        "self_cond_cfg_scale as a float");
        auto options_for = [&](const Inputs& input) {
            auto options = config;
            if (input.guidance)
                options.add("self_cond_cfg_scale", *input.guidance);
            return options;
        };
        std::optional<Inputs> cached;
        std::optional<decltype(make_input(Inputs{}))> cached_request;
        trtmc::Config cached_config;
        if (!timing.asset_loading_included) {
            cached = read();
            cached_request = make_input(*cached);
            cached_config = options_for(*cached);
        }
        return measure(
            timing,
            [&]() {
                if (cached)
                    return task.run(*cached_request, cached_config);
                const auto input = read();
                return task.run(make_input(input), options_for(input));
            },
            observe);
    };
    auto matrix = [](const auto& value, const char* axis) {
        return Json{{"values", json_values(value.data, value.count)},
                    {"shape", {value.rows, value.columns}},
                    {"axes", {"position", axis}}};
    };
    if (decoder)
        return run(
            task_for_operation<trtmc::LatentToTokenLogits>(model, task_id),
            [](const auto& input) {
                return trtmc::LatentToTokenLogitsRequest{input.latents(), input.self_condition(),
                                                         input.timestep};
            },
            [&](const auto& result) {
                auto output = matrix(result.view().logits, "vocabulary_id");
                output["kind"] = "token_logits";
                output["logit_elements"] = result.view().logits.count;
                output["vocabulary_id"] =
                    std::string(trtmc::detail::string_view(result.view().vocabulary_id));
                return output;
            });
    return run(
        task_for_operation<trtmc::LatentDenoisingStep>(model, task_id),
        [](const auto& input) {
            return trtmc::LatentDenoisingStepRequest{input.latents(), input.self_condition(),
                                                     input.timestep};
        },
        [&](const auto& result) {
            auto output = matrix(result.view().latents, "latent_channel");
            output["kind"] = "denoised_latents";
            output["latent_elements"] = result.view().latents.count;
            return output;
        });
}

Json run_generate(const trtmc::Model& model, const Json& request, const Timing& timing,
                  const std::string& task_id) {
    // An image-video-text bundle (Cosmos3-Edge) asked without a
    // video, decided per request: the same bundle's image-text
    // Task, or its text continuation without an image (the SDK
    // image-video Task requires every modality in one request).
    if (task_id == trtmc::ImageVideoTextToText::kTask) {
        const bool image = request.contains("image_path");
        if (image && model.supports<trtmc::ImagesTextToText>())
            return run_generate(model, request, timing,
                                std::string(trtmc::ImagesTextToText::kTask));
        if (!image && model.supports<trtmc::TextContinuation>())
            return run_generate(model, request, timing,
                                std::string(trtmc::TextContinuation::kTask));
    }
    const auto primary = task_id;
    const bool source_task = primary == trtmc::TextContinuation::kTask ||
                             primary == trtmc::ConditionalTextGeneration::kTask;
    if (source_task) {
        check_batch_size(request, 1);
        const auto source = read_text_source(request);
        auto run = [&](const auto& task, const auto& input) {
            const auto fields = task.config_fields();
            // The completions route sends false for a raw prompt.
            // For a Task with no template option this already
            // matches the plain source input contract.
            const bool raw_source =
                request.contains("use_chat_template") && request.at("use_chat_template") == false &&
                std::none_of(fields.begin(), fields.end(),
                             [](const auto& field) { return field.name == "use_chat_template"; });
            const auto config =
                raw_source ? sdk_config(request, fields,
                                        {"prompt", "token_ids", "batch_size", "use_chat_template"})
                           : sdk_config(request, fields, {"prompt", "token_ids", "batch_size"});
            return measure(timing, [&]() { return task.run(input, config); }, text_observation);
        };
        if (primary == trtmc::ConditionalTextGeneration::kTask)
            return run(task_for_operation<trtmc::ConditionalTextGeneration>(model, task_id),
                       trtmc::ConditionalTextGenerationRequest{source});
        return run(task_for_operation<trtmc::TextContinuation>(model, task_id),
                   trtmc::TextContinuationRequest{source});
    }
    if (request.contains("token_ids"))
        throw std::invalid_argument("token_ids is not accepted by this Task input");
    if (primary == trtmc::UnconditionalTextGeneration::kTask) {
        if (request.contains("prompt"))
            throw std::invalid_argument("unconditional text generation has no prompt "
                                        "input");
        const auto task = task_for_operation<trtmc::UnconditionalTextGeneration>(model, task_id);
        const auto config = sdk_config(request, task.config_fields(), {});
        return measure(timing, [&]() { return task.run(config); }, text_observation);
    }
    if (primary == trtmc::LatentConditionedTextGeneration::kTask ||
        primary == trtmc::LatentReplayToText::kTask)
        return run_latent_generate(model, request, timing, task_id);
    const std::string prompt = request.at("prompt").get<std::string>();
    if (primary == trtmc::AudioTextToText::kTask) {
        const auto task = task_for_operation<trtmc::AudioTextToText>(model, task_id);
        const auto fields = task.config_fields();
        const bool templated = std::none_of(fields.begin(), fields.end(), [](const auto& field) {
            return field.name == "use_chat_template";
        });
        if (templated && request.contains("use_chat_template") &&
            !request.at("use_chat_template").get<bool>())
            throw std::invalid_argument(
                "the selected audio-text Task always applies its chat template; "
                "use_chat_template false is not supported");
        const auto config =
            templated ? sdk_config(request, fields, {"prompt", "audio_path", "use_chat_template"})
                      : sdk_config(request, fields, {"prompt", "audio_path"});
        const auto path = request.at("audio_path").get<std::string>();
        std::optional<trtmc::cli::io::LoadedAudio> cached;
        if (!timing.asset_loading_included)
            cached = trtmc::cli::io::read_wav_interleaved(path);
        return measure(
            timing,
            [&]() {
                std::optional<trtmc::cli::io::LoadedAudio> loaded;
                if (!cached)
                    loaded = trtmc::cli::io::read_wav_interleaved(path);
                return task.run(
                    trtmc::AudioTextToTextRequest::from_parts(
                        {audio_view(cached ? *cached : *loaded), trtmc::TextPart{prompt}}),
                    config);
            },
            text_observation);
    }
    if (primary == trtmc::VideoTextToText::kTask) {
        const auto task = task_for_operation<trtmc::VideoTextToText>(model, task_id);
        const auto fields = task.config_fields();
        const bool templated = std::none_of(fields.begin(), fields.end(), [](const auto& field) {
            return field.name == "use_chat_template";
        });
        if (templated && request.contains("use_chat_template") &&
            !request.at("use_chat_template").get<bool>())
            throw std::invalid_argument(
                "the selected video-text Task always applies its chat template; "
                "use_chat_template false is not supported");
        const auto config = templated
                                ? sdk_config(request, fields,
                                             {"prompt", "image_path", "frame_paths", "num_frames",
                                              "use_chat_template"})
                                : sdk_config(request, fields,
                                             {"prompt", "image_path", "frame_paths", "num_frames"});
        const auto load_frames = [&]() -> std::vector<Image> {
            std::vector<Image> frames;
            if (request.contains("frame_paths")) {
                for (const auto& entry : request.at("frame_paths"))
                    frames.push_back(read_image(entry.get<std::string>()));
            } else {
                const auto path = request.at("image_path").get<std::string>();
                const auto count = request.value("num_frames", std::size_t{4});
                frames.push_back(read_image(path));
                frames.resize(count, frames.front());
            }
            return frames;
        };
        std::optional<std::vector<Image>> cached;
        if (!timing.asset_loading_included)
            cached = load_frames();
        return measure(
            timing,
            [&]() {
                std::optional<std::vector<Image>> loaded;
                if (!cached)
                    loaded = load_frames();
                const auto& frames = cached ? *cached : *loaded;
                trtmc::VideoInput video;
                video.frames.reserve(frames.size());
                for (const auto& frame : frames)
                    video.frames.push_back(sdk_image_view(frame));
                return task.run(trtmc::VideoTextToTextRequest::from_parts(
                                    {std::move(video), trtmc::TextPart{prompt}}),
                                config);
            },
            text_observation);
    }
    if (primary == trtmc::AudioVideoTextToText::kTask) {
        const auto task = task_for_operation<trtmc::AudioVideoTextToText>(model, task_id);
        const auto fields = task.config_fields();
        const bool templated = std::none_of(fields.begin(), fields.end(), [](const auto& field) {
            return field.name == "use_chat_template";
        });
        const auto config =
            templated
                ? sdk_config(request, fields,
                             {"prompt", "image_path", "frame_paths", "audio_path", "num_frames",
                              "use_chat_template"},
                             /*allow_noop_text_controls=*/true)
                : sdk_config(request, fields,
                             {"prompt", "image_path", "frame_paths", "audio_path", "num_frames"},
                             /*allow_noop_text_controls=*/true);
        const auto load_media = [&]() -> std::pair<std::vector<Image>, Audio> {
            std::vector<Image> frames;
            if (request.contains("frame_paths")) {
                for (const auto& entry : request.at("frame_paths"))
                    frames.push_back(read_image(entry.get<std::string>()));
            } else {
                const auto path = request.at("image_path").get<std::string>();
                const auto count = request.value("num_frames", std::size_t{4});
                frames.push_back(read_image(path));
                frames.resize(count, frames.front());
            }
            return {std::move(frames), read_wav(request.at("audio_path").get<std::string>())};
        };
        std::optional<std::pair<std::vector<Image>, Audio>> cached;
        if (!timing.asset_loading_included)
            cached = load_media();
        return measure(
            timing,
            [&]() {
                std::optional<std::pair<std::vector<Image>, Audio>> loaded;
                if (!cached)
                    loaded = load_media();
                const auto& media = cached ? *cached : *loaded;
                trtmc::VideoInput video;
                video.frames.reserve(media.first.size());
                for (const auto& frame : media.first)
                    video.frames.push_back(sdk_image_view(frame));
                const trtmc::AudioView audio{
                    {media.second.samples.data(), media.second.samples.size()},
                    static_cast<std::uint32_t>(media.second.sample_rate),
                    1};
                return task.run(trtmc::AudioVideoTextToTextRequest::from_parts(
                                    {trtmc::AlignedAudioVideoInput{std::move(video), audio},
                                     trtmc::TextPart{prompt}}),
                                config);
            },
            text_observation);
    }
    if (request.contains("image_path")) {
        const auto task = task_for_operation<trtmc::ImagesTextToText>(model, task_id);
        const auto fields = task.config_fields();
        // An image-text runtime that always applies its own chat template declares no
        // use_chat_template. The serving chat route states it as true, which such a
        // runtime honours by construction; false asks for a raw prompt it cannot take.
        const bool templated = std::none_of(fields.begin(), fields.end(), [](const auto& field) {
            return field.name == "use_chat_template";
        });
        if (templated && request.contains("use_chat_template") &&
            !request.at("use_chat_template").get<bool>())
            throw std::invalid_argument(
                "the selected image-text Task always applies its chat template; "
                "use_chat_template false is not supported");
        const auto config =
            templated ? sdk_config(request, fields, {"prompt", "image_path", "use_chat_template"},
                                   /*allow_noop_text_controls=*/true)
                      : sdk_config(request, fields, {"prompt", "image_path"},
                                   /*allow_noop_text_controls=*/true);
        const auto path = request.at("image_path").get<std::string>();
        std::optional<Image> cached;
        if (!timing.asset_loading_included)
            cached = read_image(path);
        return measure(
            timing,
            [&]() {
                std::optional<Image> loaded;
                if (!cached)
                    loaded = read_image(path);
                const auto& image = cached ? *cached : *loaded;
                return task.run(trtmc::ImagesTextToTextRequest::from_parts(
                                    {trtmc::ImageInput{{image.pixels.data(), image.pixels.size()},
                                                       static_cast<std::uint32_t>(image.height),
                                                       static_cast<std::uint32_t>(image.width)},
                                     trtmc::TextPart{prompt}}),
                                config);
            },
            text_observation);
    }
    auto run = [&](const auto& task, const auto& input) {
        const auto config = sdk_config(request, task.config_fields(), {"prompt"},
                                       /*allow_noop_text_controls=*/true);
        return measure(timing, [&]() { return task.run(input, config); }, text_observation);
    };
    if (primary == trtmc::CorruptedTextReconstruction::kTask)
        return run(task_for_operation<trtmc::CorruptedTextReconstruction>(model, task_id),
                   trtmc::CorruptedTextReconstructionRequest{prompt});
    if (primary == trtmc::TextSummarization::kTask)
        return run(task_for_operation<trtmc::TextSummarization>(model, task_id),
                   trtmc::TextSummarizationRequest{prompt});
    throw std::invalid_argument("prompt alone is not a complete generate input for Task '" +
                                primary + "'");
}

struct ForecastHistory {
    std::vector<float> values;
    std::vector<std::uint8_t> mask;
    std::uint64_t rows{0}, columns{0};
    trtmc::SeriesHistory view() const {
        return {{{values.data(), values.size()}, rows, columns}, {mask.data(), mask.size()}};
    }
};

ForecastHistory forecast_history(const Json& request, bool shaped) {
    ForecastHistory history;
    const auto& values = request.at("past_values");
    if (!values.is_array() || values.empty())
        throw std::invalid_argument("past_values must be a nonempty array");
    if (request.contains("observed_mask")) {
        const auto& source = request.at("observed_mask");
        if (!source.is_array() || source.size() != values.size())
            throw std::invalid_argument("observed_mask length must match "
                                        "past_values");
        for (const auto& value : source) {
            if (!value.is_number() || (value != 0 && value != 1))
                throw std::invalid_argument("observed_mask must contain "
                                            "zero or one");
            history.mask.push_back(value == 0 ? 0 : 1);
        }
    }
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (values[i].is_null()) {
            if (history.mask.empty() || history.mask[i] != 0)
                throw std::invalid_argument("a null past value requires "
                                            "observed_mask zero");
            history.values.push_back(std::numeric_limits<float>::quiet_NaN());
        } else {
            if (!values[i].is_number())
                throw std::invalid_argument("past_values must contain "
                                            "numbers or masked nulls");
            const auto value = values[i].get<float>();
            if (!std::isfinite(value))
                throw std::invalid_argument("past_values must be finite or "
                                            "masked nulls");
            history.values.push_back(value);
        }
    }
    if (shaped) {
        const auto& shape = request.at("shape");
        if (!shape.is_array() || shape.size() != 2 || !shape[0].is_number_integer() ||
            !shape[1].is_number_integer() || shape[0] <= 0 || shape[1] <= 0)
            throw std::invalid_argument("shape must be positive "
                                        "[time,channel]");
        history.rows = shape[0].get<std::uint64_t>();
        history.columns = shape[1].get<std::uint64_t>();
        if (history.rows > history.values.size() ||
            history.columns > history.values.size() / history.rows ||
            history.rows * history.columns != history.values.size())
            throw std::invalid_argument("shape does not match past_values "
                                        "length");
    }
    return history;
}

Json run_regress(const trtmc::Model& model, const Json& request, const Timing& timing,
                 const std::string& task_id) {
    if (task_id == trtmc::SeriesToRegressionValues::kTask) {
        check_batch_size(request, 1);
        const auto task = task_for_operation<trtmc::SeriesToRegressionValues>(model, task_id);
        const auto history = forecast_history(request, request.contains("shape"));
        const auto config = sdk_config(request, task.config_fields(),
                                       {"past_values", "observed_mask", "shape", "batch_size"});
        return measure(
            timing, [&] { return task.run({history.view()}, config); },
            [](const auto& result) {
                const auto& view = result.view();
                return Json{{"kind", "regression_values"},
                            {"values", json_values(view.values.data, view.values.size)},
                            {"target_count", view.values.size},
                            {"regression_targets", view.values.size},
                            {"parameter_elements", 0},
                            {"axes", {"target"}},
                            {"target_names", json_strings(view.target_names)},
                            {"target_units", json_strings(view.target_units)}};
            });
    }
    const auto task = task_for_operation<trtmc::SeriesToRegressionDistribution>(model, task_id);
    const auto history = forecast_history(request, request.contains("shape"));
    const auto config =
        sdk_config(request, task.config_fields(), {"past_values", "observed_mask", "shape"});
    return measure(
        timing, [&]() { return task.run({history.view()}, config); },
        [](const auto& result) {
            const auto& view = result.view();
            const char* distribution = nullptr;
            switch (view.distribution) {
            case TRTMC_DISTRIBUTION_NORMAL:
                distribution = "normal";
                break;
            case TRTMC_DISTRIBUTION_STUDENT_T:
                distribution = "student_t";
                break;
            case TRTMC_DISTRIBUTION_NEGATIVE_BINOMIAL:
                distribution = "negative_binomial";
                break;
            default:
                throw std::runtime_error("unknown regression "
                                         "distribution");
            }
            Json parameters = Json::array();
            std::uint64_t elements = 0;
            for (std::uint64_t i = 0; i < view.parameter_count; ++i) {
                const auto& parameter = view.parameters[i];
                parameters.push_back(
                    {{"name", std::string(trtmc::detail::string_view(parameter.name))},
                     {"values", json_values(parameter.values, parameter.target_count)}});
                elements += parameter.target_count;
            }
            return Json{{"distribution", distribution},
                        {"target_count", view.target_count},
                        {"regression_targets", view.target_count},
                        {"parameter_elements", elements},
                        {"axes", {"target"}},
                        {"parameters", std::move(parameters)},
                        {"target_names", json_strings(view.target_names)},
                        {"target_units", json_strings(view.target_units)}};
        });
}

void forecast_axes(Json& output, const trtmc_forecast_axes_v1& axes) {
    output["horizon_steps"] = Json::array();
    for (std::uint64_t i = 0; i < axes.horizon_steps.size; ++i)
        output["horizon_steps"].push_back(axes.horizon_steps.data[i]);
    output["channel_names"] = json_strings(axes.channel_names);
    output["channel_units"] = json_strings(axes.channel_units);
}

Json run_solve(const trtmc::Model& model, const Json& request, const Timing& timing,
               const std::string& task_id) {
    const auto primary = task_id;
    auto point = [](const trtmc_point_forecast_view_v1& view) {
        Json output{{"windows", 1},
                    {"forecast_elements", view.values.count},
                    {"shape", {view.values.rows, view.values.columns}},
                    {"axes", {"horizon", "channel"}},
                    {"values", json_values(view.values.data, view.values.count)}};
        forecast_axes(output, view.axes);
        return output;
    };
    auto quantiles = [](const trtmc_quantile_forecast_view_v1& view) {
        Json output{
            {"windows", 1},
            {"forecast_elements", view.value_count},
            {"shape", {view.quantile_levels.size, view.horizon, view.channels}},
            {"axes", {"quantile", "horizon", "channel"}},
            {"quantile_levels", json_values(view.quantile_levels.data, view.quantile_levels.size)},
            {"values", json_values(view.values, view.value_count)}};
        forecast_axes(output, view.axes);
        return output;
    };
    auto joint = [&](const trtmc_point_and_quantile_forecast_view_v1& view) {
        return Json{{"windows", 1},
                    {"forecast_elements", view.point.values.count + view.quantiles.value_count},
                    {"point", point(view.point)},
                    {"quantiles", quantiles(view.quantiles)}};
    };
    auto batch = [&](const auto& task, auto input, auto observe) {
        if (!request.is_object() || request.size() != 1 || !request.contains("items") ||
            !request["items"].is_array() || request["items"].empty())
            throw std::invalid_argument("batch forecast requires only a "
                                        "nonempty items array");
        const auto& items = request["items"];
        std::vector<ForecastHistory> histories;
        histories.reserve(items.size());
        input.items.reserve(items.size());
        const auto fields = task.config_fields();
        for (std::size_t i = 0; i < items.size(); ++i) {
            try {
                histories.push_back(forecast_history(items[i], true));
                auto config =
                    sdk_config(items[i], fields, {"past_values", "observed_mask", "shape"});
                input.items.push_back({{histories.back().view()}, std::move(config)});
            } catch (const Json::exception& error) {
                throw std::invalid_argument("batch item[" + std::to_string(i) +
                                            "]: " + error.what());
            } catch (const std::invalid_argument& error) {
                throw std::invalid_argument("batch item[" + std::to_string(i) +
                                            "]: " + error.what());
            }
        }
        return measure(
            timing, [&]() { return task.run(input); },
            [&](const auto& result) {
                Json outputs = Json::array();
                std::uint64_t elements = 0;
                for (std::uint64_t i = 0; i < result.size(); ++i) {
                    auto output = observe(result[i]);
                    elements += output.at("forecast_elements").template get<std::uint64_t>();
                    outputs.push_back(std::move(output));
                }
                return Json{{"windows", result.size()},
                            {"forecast_elements", elements},
                            {"items", std::move(outputs)}};
            });
    };
    if (primary == trtmc::BatchSeriesToPointForecast::kTask)
        return batch(task_for_operation<trtmc::BatchSeriesToPointForecast>(model, task_id),
                     trtmc::BatchSeriesToPointForecastRequest{}, point);
    if (primary == trtmc::BatchSeriesToQuantileForecast::kTask)
        return batch(task_for_operation<trtmc::BatchSeriesToQuantileForecast>(model, task_id),
                     trtmc::BatchSeriesToQuantileForecastRequest{}, quantiles);
    if (primary == trtmc::BatchSeriesToPointAndQuantileForecast::kTask)
        return batch(
            task_for_operation<trtmc::BatchSeriesToPointAndQuantileForecast>(model, task_id),
            trtmc::BatchSeriesToPointAndQuantileForecastRequest{}, joint);
    if (request.contains("items"))
        throw std::invalid_argument("a forecast items array requires a "
                                    "native batch Task");
    const auto owned = forecast_history(request, request.contains("shape"));
    const auto history = owned.view();
    auto run = [&](const auto& task, const auto& input, auto observe) {
        const auto config =
            sdk_config(request, task.config_fields(), {"past_values", "observed_mask", "shape"});
        return measure(timing, [&]() { return task.run(input, config); }, observe);
    };
    if (primary == trtmc::SeriesToPointForecast::kTask)
        return run(task_for_operation<trtmc::SeriesToPointForecast>(model, task_id),
                   trtmc::SeriesToPointForecastRequest{history},
                   [&](const auto& result) { return point(result.view()); });
    if (primary == trtmc::SeriesToQuantileForecast::kTask)
        return run(task_for_operation<trtmc::SeriesToQuantileForecast>(model, task_id),
                   trtmc::SeriesToQuantileForecastRequest{history},
                   [&](const auto& result) { return quantiles(result.view()); });
    if (primary == trtmc::SeriesToPointAndQuantileForecast::kTask)
        return run(task_for_operation<trtmc::SeriesToPointAndQuantileForecast>(model, task_id),
                   trtmc::SeriesToPointAndQuantileForecastRequest{history},
                   [&](const auto& result) { return joint(result.view()); });
    throw std::invalid_argument("forecast history is not a complete solve "
                                "input for Task '" +
                                primary + "'");
}

void inject_artifact_paths(const std::string& operation, Json& operation_request,
                           const std::string& output_path) {
    if (operation == "generate_audio" || operation == "speak" || operation == "generate_image" ||
        operation == "speech_dialogue" || operation == "vocode" ||
        operation == "decode_audio_codes" || operation == "speech_session" ||
        operation == "codec_audio") {
        std::filesystem::path artifact(output_path);
        artifact.replace_extension(operation == "generate_image" ? ".image" : ".audio");
        operation_request["_artifact_prefix"] = artifact.string();
    }
    if (operation == "disparity") {
        std::filesystem::path artifact(output_path);
        artifact.replace_extension(".disparity.f32");
        operation_request["_artifact_path"] = artifact.string();
    }
    if (operation == "geometry") {
        std::filesystem::path artifact(output_path);
        artifact.replace_extension(".geometry");
        operation_request["_artifact_prefix"] = artifact.string();
    }
    if (operation == "predict_structure") {
        std::filesystem::path artifact(output_path);
        artifact.replace_extension(".structure");
        operation_request["_artifact_prefix"] = artifact.string();
    }
}

// A loaded bundle bound to one operation. The one-shot path measures a single
// request; serve mode keeps the session and dispatches every received request.
struct Session {
    std::string operation;
    std::string primary;
    std::string selected;
    std::string runtime_root;
    double load_ms{0};
    bool generate_with_optional_image{false};
    std::optional<trtmc::Model> model;
    std::unique_ptr<trtmc::ITask> task;
    // The segment_video session of task; declared after it so that it is destroyed first.
    mutable std::unique_ptr<trtmc::IVideoSegmentationSession> video_session;
};

Session open_session(const Json& request) {
    if (request.at("schema_version").get<int>() != 2)
        throw std::invalid_argument("unsupported worker request schema");
    const std::string bundle = request.at("bundle").get<std::string>();
    const std::string runtime_root = request.value("runtime_root", std::string{});
    const std::string operation = request.at("operation").get<std::string>();
    const Json& operation_request = request.at("request");

    const auto info = trtmc::Bundle::open(bundle).info();
    if (request.contains("expected_family") != request.contains("expected_task"))
        throw std::invalid_argument(
            "bundle identity requires both expected_family and expected_task");
    if (request.contains("expected_family")) {
        const auto family = request.at("expected_family").get<std::string>();
        const auto task = request.at("expected_task").get<std::string>();
        if (info.family != family || info.task != task)
            throw std::invalid_argument("bundle identity mismatch: expected family '" + family +
                                        "' and Task '" + task + "', found family '" + info.family +
                                        "' and Task '" + info.task +
                                        "'; rebuild the managed cache or select a matching bundle");
    }
    const auto& primary = info.task;
    const bool explicit_task = request.contains("selected_task");
    std::string selected = primary;
    if (explicit_task) {
        if (!request.at("selected_task").is_string() ||
            request.at("selected_task").get_ref<const std::string&>().empty())
            throw std::invalid_argument("selected_task must be a nonempty Task ID");
        selected = request.at("selected_task").get<std::string>();
    }
    Session session;
    session.operation = operation;
    session.primary = primary;
    session.runtime_root = runtime_root;
    // An explicitly selected public Task can also be bound by a compatible older bundle.
    // The stored primary was checked above; the loaded model verifies the selected interface.
    if (!trtmc::app::uses_existing_task_runtime(primary) ||
        (explicit_task && !trtmc::app::uses_existing_task_runtime(selected))) {
        trtmc::LoadOptions options;
        options.runtime_root = runtime_root;
        const auto load_started = Clock::now();
        try {
            session.model.emplace(trtmc::Model::load(bundle, options));
        } catch (const trtmc::Error& error) {
            if (explicit_task && trtmc::app::uses_existing_task_runtime(primary) &&
                error.code() == TRTMC_UNSUPPORTED)
                throw std::invalid_argument("selected_task '" + selected +
                                            "' is unavailable: " + error.what());
            throw;
        }
        const auto& model = *session.model;
        session.load_ms = elapsed_ms(load_started);
        if (!explicit_task) {
            // Serve requests may differ from the startup payload in whether they carry an image.
            // Keep the default for one-shot reports and select from the live request in dispatch.
            session.generate_with_optional_image = operation == "generate" &&
                                                   primary == trtmc::ImagesTextToText::kTask &&
                                                   model.supports<trtmc::TextContinuation>();
            if (operation == "encode" && primary == trtmc::TextToEmbedding::kTask &&
                model.supports<trtmc::TextToPooledFeatures>())
                selected = trtmc::TextToPooledFeatures::kTask;
            else if (session.generate_with_optional_image &&
                     !operation_request.contains("image_path"))
                selected = trtmc::TextContinuation::kTask;
            // These existing operations already selected a single typed contract
            // independently of the bundle primary; retain that behavior.
            else if (operation == "head_scores")
                selected = trtmc::TextToHeadScores::kTask;
            else if (operation == "translate")
                selected = trtmc::TextTranslation::kTask;
            else if (operation == "depth")
                selected = trtmc::ImageToRelativeDepth::kTask;
            else if (operation == "geometry")
                selected = trtmc::ImageToMetricGeometry::kTask;
            else if (operation == "detect")
                selected = trtmc::ImageToBoxes::kTask;
            else if (operation == "detect_prompted")
                selected = trtmc::ImageTextToBoxes::kTask;
            else if (operation == "detect_points")
                selected = trtmc::ImageTextToPoints::kTask;
            else if (operation == "relation_scores")
                selected = trtmc::TextEntityPairToRelationScores::kTask;
            else if (operation == "transform_audio")
                selected = trtmc::AudioToAudio::kTask;
            else if (operation == "encode_audio_frames")
                selected = trtmc::AudioToFrameFeatures::kTask;
            else if (operation == "embed_speaker")
                selected = trtmc::AudioToSpeakerEmbedding::kTask;
            else if (operation == "answer_context")
                selected = trtmc::ContextQuestionAnswering::kTask;
            else if (operation == "generate_protein_text")
                selected = trtmc::ProteinTextToText::kTask;
            else if (operation == "encode_decode_states")
                selected = trtmc::TextEncoderDecoderHiddenStates::kTask;
            else if (operation == "diarize")
                selected = trtmc::AudioToTimedLabels::kTask;
            else if (operation == "vocode")
                selected = trtmc::SpectrogramToAudio::kTask;
            else if (operation == "matte")
                selected = trtmc::ImageTrimapToAlpha::kTask;
            else if (operation == "decode_audio_codes")
                selected = trtmc::AudioCodebookTokensToAudio::kTask;
            else if (operation == "encode_spectrogram")
                selected = trtmc::SpectrogramToFrameFeatures::kTask;
            else if (operation == "encode_document_tokens")
                selected = trtmc::DocumentTokensToTokenAndPooledFeatures::kTask;
            else if (operation == "encode_document")
                selected = trtmc::DocumentWordsToTokenFeatures::kTask;
            else if (operation == "encode_video")
                selected = trtmc::VideoToTokenFeatures::kTask;
            else if (operation == "video_relevance")
                selected = trtmc::TextVideoToRelevance::kTask;
            else if (operation == "masked_positions")
                selected = trtmc::TextPredictionPositionsToTokenScores::kTask;
            else if (operation == "embed_points")
                selected = trtmc::PointsToEmbedding::kTask;
            else if (operation == "spatial_scores")
                selected = trtmc::SpatialFeaturesToClassScores::kTask;
            else if (operation == "rank_structured")
                selected = trtmc::StructuredRanking::kTask;
            else if (operation == "match_keypoints")
                selected = trtmc::ImagesToKeypointMatches::kTask;
            else if (operation == "segment_exemplar")
                selected = trtmc::ImageMaskExemplarToSemanticSegmentation::kTask;
            else if (operation == "region_pretraining_scores")
                selected = trtmc::TextRegionFeaturesToPretrainingScores::kTask;
            else if (operation == "track_points")
                selected = trtmc::FramesPointsToMaskTracks::kTask;
            else if (operation == "predict_trajectory")
                selected = trtmc::TrajectoryToControlPredictions::kTask;
            else if (operation == "predict_structure")
                selected = trtmc::MolecularDocumentToStructure::kTask;
            else if (operation == "control_queue")
                selected = trtmc::ImageStateActionQueue::kTask;
            else if (operation == "refine_pose")
                selected = trtmc::PoseHypothesesCropsToRefinedPoses::kTask;
            else if (operation == "track_pose")
                selected = trtmc::CropPoseTracking::kTask;
            else if (operation == "denoise")
                selected = trtmc::LatentDenoisingStep::kTask;
            else if (operation == "decode_logits")
                selected = trtmc::LatentToTokenLogits::kTask;
            else if (operation == "regress" && primary != trtmc::SeriesToRegressionValues::kTask)
                selected = trtmc::SeriesToRegressionDistribution::kTask;
        }
        const auto tasks = model.tasks();
        if (std::none_of(tasks.begin(), tasks.end(),
                         [&](const auto& task) { return task.id == selected; }))
            throw std::invalid_argument("selected Task is not bound by this model: " + selected);
    } else {
        if (explicit_task)
            throw std::invalid_argument("selected_task requires a family migrated to the Task SDK");
        if (runtime_root.empty())
            throw std::invalid_argument("runtime_root is required for an existing bundle mode");
        const auto load_started = Clock::now();
        session.task = trtmc::load_task(bundle, runtime_root);
        session.load_ms = elapsed_ms(load_started);
    }
    session.selected = selected;
    return session;
}

Json dispatch(const Session& session, const Json& operation_request, const Timing& timing) {
    const std::string& operation = session.operation;
    const std::string& selected = session.selected;
    Json measured;
    if (session.model) {
        const trtmc::Model& model = *session.model;
        if (operation == "generate") {
            const auto generation_task =
                session.generate_with_optional_image
                    ? (operation_request.contains("image_path") ? trtmc::ImagesTextToText::kTask
                                                                : trtmc::TextContinuation::kTask)
                    : std::string_view(selected);
            measured = run_generate(model, operation_request, timing, std::string(generation_task));
        } else if (operation == "translate")
            measured = run_translate(model, operation_request, timing, selected);
        else if (operation == "geometry")
            measured = run_geometry(model, operation_request, timing, selected);
        else if (operation == "regress")
            measured = run_regress(model, operation_request, timing, selected);
        else if (operation == "denoise" || operation == "decode_logits")
            measured = run_latent_step(model, operation_request, timing, selected,
                                       operation == "decode_logits");
        else if (operation == "solve")
            measured = run_solve(model, operation_request, timing, selected);
        else if (operation == "transcribe")
            measured = run_transcribe(model, operation_request, timing, selected);
        else if (operation == "generate_audio")
            measured = run_generate_audio(model, operation_request, timing, selected);
        else if (operation == "speak")
            measured = run_speak(model, operation_request, timing, selected);
        else if (operation == "speech_dialogue")
            measured = run_speech_dialogue(model, operation_request, timing, selected);
        else if (operation == "depth")
            measured = run_relative_depth(model, operation_request, timing, selected);
        else if (operation == "disparity")
            measured = run_disparity(model, operation_request, timing, selected);
        else if (operation == "classify")
            measured = run_classify(model, operation_request, timing, selected);
        else if (operation == "encode_document_tokens")
            measured = run_document_layout_tokens(model, operation_request, timing, selected);
        else if (operation == "encode_document")
            measured = run_encode_document(model, operation_request, timing, selected);
        else if (operation == "encode_video")
            measured = run_encode_video(model, operation_request, timing, selected);
        else if (operation == "video_relevance")
            measured = run_video_relevance(model, operation_request, timing, selected);
        else if (operation == "masked_positions")
            measured = run_masked_positions(model, operation_request, timing, selected);
        else if (operation == "embed_points")
            measured = run_embed_points(model, operation_request, timing, selected);
        else if (operation == "spatial_scores")
            measured = run_spatial_scores(model, operation_request, timing, selected);
        else if (operation == "rank_structured")
            measured = run_rank_structured(model, operation_request, timing, selected);
        else if (operation == "embed_image")
            measured = run_embed_image(model, operation_request, timing, selected);
        else if (operation == "match_keypoints")
            measured = run_match_keypoints(model, operation_request, timing, selected);
        else if (operation == "segment_exemplar")
            measured = run_segment_exemplar(model, operation_request, timing, selected);
        else if (operation == "region_pretraining_scores")
            measured = run_region_pretraining_scores(model, operation_request, timing, selected);
        else if (operation == "track_points")
            measured = run_track_points(model, operation_request, timing, selected);
        else if (operation == "predict_trajectory")
            measured = run_predict_trajectory(model, operation_request, timing, selected);
        else if (operation == "classify_audio")
            measured = run_classify_audio(model, operation_request, timing, selected);
        else if (operation == "diarize")
            measured = run_diarize(model, operation_request, timing, selected);
        else if (operation == "vocode")
            measured = run_vocode(model, operation_request, timing, selected);
        else if (operation == "matte")
            measured = run_matte(model, operation_request, timing, selected);
        else if (operation == "decode_audio_codes")
            measured = run_decode_audio_codes(model, operation_request, timing, selected);
        else if (operation == "encode_spectrogram")
            measured = run_encode_spectrogram(model, operation_request, timing, selected);
        else if (operation == "relevance")
            measured = run_relevance(model, operation_request, timing, selected);
        else if (operation == "transform_audio")
            measured = run_transform_audio(model, operation_request, timing, selected);
        else if (operation == "encode_audio_frames")
            measured = run_encode_audio_frames(model, operation_request, timing, selected);
        else if (operation == "embed_speaker")
            measured = run_embed_speaker(model, operation_request, timing, selected);
        else if (operation == "answer_context")
            measured = run_answer_context(model, operation_request, timing, selected);
        else if (operation == "generate_protein_text")
            measured = run_generate_protein_text(model, operation_request, timing, selected);
        else if (operation == "encode_decode_states")
            measured = run_encode_decode_states(model, operation_request, timing, selected);
        else if (operation == "token_scores")
            measured = run_token_scores(model, operation_request, timing, selected);
        else if (operation == "segment_points")
            measured = run_segment_points(model, operation_request, timing, selected);
        else if (operation == "detect")
            measured = run_detect(model, operation_request, timing, selected);
        else if (operation == "detect_prompted")
            measured = run_ground_boxes(model, operation_request, timing, selected);
        else if (operation == "detect_points")
            measured = run_detect_points(model, operation_request, timing, selected);
        else if (operation == "relation_scores")
            measured = run_relation_scores(model, operation_request, timing, selected);
        else if (operation == "predict_structure")
            measured = run_structure(model, operation_request, timing, selected);
        else if (operation == "extract_features")
            measured = run_extract_features(model, operation_request, timing, selected);
        else if (operation == "encode")
            measured = run_encode(model, operation_request, timing, selected);
        else if (operation == "head_scores")
            measured = run_head_scores(model, operation_request, timing, selected);
        else if (operation == "embed")
            measured = run_embed(model, operation_request, timing, selected);
        else if (operation == "rerank")
            measured = run_rerank(model, operation_request, timing, selected);
        else if (operation == "control")
            measured = run_control(model, operation_request, timing, selected);
        else if (operation == "control_chunk")
            measured = run_control_chunk(model, operation_request, timing, selected);
        else if (operation == "control_queue")
            measured = run_control_queue(model, operation_request, timing, selected);
        else if (operation == "track_masks")
            measured = run_track_masks(model, operation_request, timing, selected);
        else if (operation == "refine_pose")
            measured = run_refine_pose(model, operation_request, timing, selected);
        else if (operation == "track_pose")
            measured = run_track_pose(model, operation_request, timing, selected);
        else if (operation == "segment" || operation == "segment_prompted")
            measured = run_segment(model, operation_request, timing, selected,
                                   operation == "segment_prompted");
        else if (operation == "generate_image" && conditioned_media_task(selected))
            measured = run_conditioned_media(model, operation_request, timing, selected);
        else if (operation == "generate_image")
            measured = run_generate_image(model, operation_request, timing, selected);
        else if (operation == "generate_mesh")
            measured = run_generate_mesh(model, operation_request, timing, selected);
        else if (operation == "ground_video")
            measured = run_ground_video(model, operation_request, timing, selected);
        else
            throw std::invalid_argument("semantic benchmark operation is not implemented: " +
                                        operation);
    } else {
        if (operation_request.contains("token_ids") && operation != "encode_document_tokens")
            throw std::invalid_argument("token_ids requires a semantic TextSource Task");

        using Runner = Json (*)(trtmc::ITask&, const Json&, const Timing&);
        static const std::unordered_map<std::string, Runner> runners = {
            {"generate", run_generate},
            {"generate_image", run_generate_image},
            {"generate_audio", run_legacy_generate_audio},
            {"speak", run_speak},
            {"codec_audio", run_codec_audio},
            {"speech_session", run_speech_session},
            {"transcribe", run_transcribe},
            {"segment", run_segment},
            {"segment_prompted", run_segment_prompted},
            {"classify", run_classify},
            {"classify_video", run_classify_video},
            {"detect", run_detect},
            {"analyze_layout", run_analyze_layout},
            {"extract_features", run_extract_features},
            {"geometry", run_geometry},
            {"depth", run_depth},
            {"disparity", run_disparity},
            {"rerank", run_rerank},
            {"decide", run_decide},
            {"encode", run_encode},
            {"encode_document_tokens", run_encode_document_tokens},
            {"embed", run_embed},
            {"solve", run_legacy_solve},
            {"control", run_control},
            {"predict_structure", run_predict_structure},
            {"refine_pose", run_refine_pose_hypotheses},
            {"extract_audio_features", run_extract_audio_features},
            {"embed_audio_video", run_embed_audio_video},
            {"detect_points", run_detect_keypoints},
            {"embed_multi_vector", run_embed_multi_vector},
        };
        const auto runner = runners.find(operation);
        if (operation == "segment_video")
            measured =
                run_segment_video(*session.task, session.video_session, operation_request, timing);
        else if (runner == runners.end())
            throw std::invalid_argument("unsupported operation: " + operation);
        else
            measured = runner->second(*session.task, operation_request, timing);
    }
    return measured;
}

Json execute(const Json& request, const std::string& output_path) {
    const Session session = open_session(request);
    Json operation_request = request.at("request");
    inject_artifact_paths(session.operation, operation_request, output_path);
    const Timing timing = parse_timing(request.at("measurement"));
    Json measured = dispatch(session, operation_request, timing);
    const auto observed = measured.at("observations").size();
    return {
        {"schema_version", "trtmc.benchmark-worker-result/v2"},
        {"status", "completed"},
        {"case_name", request.at("case_name")},
        {"operation", session.operation},
        {"task", session.primary},
        {"selected_task", session.selected},
        {"timing_scope", "public_task_call_wall"},
        {"observation_serialization_included", false},
        {"asset_loading_included", timing.asset_loading_included},
        {"load_ms", session.load_ms},
        // The calls made: fewer than requested when the time budget ended the loops.
        {"warmup", timing.counts->iterations > 0 ? timing.counts->warmup : timing.warmup},
        {"iterations", observed},
        {"time_limited", timing.counts->time_limited},
        {"observations", std::move(measured.at("observations"))},
        {"output_summary", std::move(measured.at("output_summary"))},
    };
}

constexpr std::size_t kServeInlineArrayLimit = 64;

// Replace arrays longer than kServeInlineArrayLimit by their length. Whole masks
// or feature maps would otherwise dominate per-request serialization cost.
Json compact_observation(const Json& value) {
    if (value.is_array()) {
        if (value.size() > kServeInlineArrayLimit)
            return Json{{"$array_length", value.size()}};
        Json result = Json::array();
        for (const auto& item : value)
            result.push_back(compact_observation(item));
        return result;
    }
    if (value.is_object()) {
        Json result = Json::object();
        for (auto item = value.begin(); item != value.end(); ++item)
            result[item.key()] = compact_observation(item.value());
        return result;
    }
    return value;
}

// Persistent serving: load once from SESSION.json (the one-shot request schema;
// `measurement` is optional), then answer one JSONL request per stdin line:
//   {"id": "...", "request": {...operation request...}, "artifact_base": "/dir/name",
//    "full_observation": false}
//   {"id": "...", "type": "shutdown"}
// Observations are compacted unless full_observation is true.
// Every request runs exactly one call (no warmup) through the same dispatch and
// public_task_call_wall timing as the one-shot benchmark path.
int serve(const Arguments& arguments) {
    std::fflush(stdout);
    const int protocol_fd = ::dup(STDOUT_FILENO);
    if (protocol_fd < 0 || ::dup2(STDERR_FILENO, STDOUT_FILENO) < 0)
        throw std::runtime_error("cannot reserve the serve protocol stream");
    FILE* protocol = ::fdopen(protocol_fd, "w");
    if (protocol == nullptr)
        throw std::runtime_error("cannot open the serve protocol stream");
    const auto emit = [protocol](const Json& value) {
        // Text cut inside a multi-byte character is invalid UTF-8: replace, do not throw.
        const std::string line = value.dump(-1, ' ', false, Json::error_handler_t::replace) + "\n";
        std::fwrite(line.data(), 1, line.size(), protocol);
        std::fflush(protocol);
    };

    const Json startup = read_json(arguments.request_path);
    std::optional<Session> loaded;
    try {
        loaded.emplace(open_session(startup));
    } catch (const std::exception& error) {
        emit({{"event", "failed"}, {"error", error.what()}});
        return 1;
    }
    const Session& session = *loaded;
    Timing timing;
    if (startup.contains("measurement"))
        timing.asset_loading_included =
            optional_value<bool>(startup.at("measurement"), "asset_loading_included", false);
    emit({{"event", "ready"},
          {"schema_version", "trtmc.benchmark-worker-serve/v1"},
          {"operation", session.operation},
          {"task", session.primary},
          {"selected_task", session.selected},
          {"timing_scope", "public_task_call_wall"},
          {"asset_loading_included", timing.asset_loading_included},
          {"load_ms", session.load_ms}});

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty())
            continue;
        std::string id;
        try {
            const Json message = Json::parse(line);
            id = message.at("id").get<std::string>();
            if (message.value("type", std::string{"infer"}) == "shutdown") {
                emit({{"id", id}, {"ok", true}, {"event", "shutdown"}});
                break;
            }
            Json operation_request = message.at("request");
            if (message.contains("artifact_base"))
                inject_artifact_paths(session.operation, operation_request,
                                      message.at("artifact_base").get<std::string>());
            Json measured = dispatch(session, operation_request, timing);
            Json& observation = measured.at("observations").at(0);
            // The request's full output summary (shapes, artifacts, metadata) completes the
            // per-iteration observation, as the one-shot result carries both.
            if (measured.contains("output_summary") && measured.at("output_summary").is_object()) {
                for (const auto& [key, value] : measured.at("output_summary").items()) {
                    if (!observation.contains(key))
                        observation[key] = value;
                }
            }
            emit({{"id", id},
                  {"ok", true},
                  {"observation", message.value("full_observation", false)
                                      ? std::move(observation)
                                      : compact_observation(observation)}});
        } catch (const std::exception& error) {
            emit({{"id", id}, {"ok", false}, {"error", error.what()}});
        }
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    std::string output_path;
    try {
        const Arguments arguments = parse_arguments(argc, argv);
        if (arguments.serve)
            return serve(arguments);
        output_path = arguments.output_path;
        write_json(output_path, execute(read_json(arguments.request_path), output_path));
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "trtmc_benchmark_worker: " << error.what() << '\n';
        if (!output_path.empty()) {
            try {
                write_json(output_path, {{"schema_version", "trtmc.benchmark-worker-"
                                                            "result/v2"},
                                         {"status", "failed"},
                                         {"error", error.what()}});
            } catch (...) {
            }
        }
        return 1;
    }
}
