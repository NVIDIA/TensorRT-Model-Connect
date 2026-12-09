/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/musicflamingo/runtime/pipeline.h"

#include "families/musicflamingo/runtime/prompt.h"
#include "families/musicflamingo/runtime/stream_completion.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cuda_runtime_api.h>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace trtmc::musicflamingo {
namespace {

using Clock = std::chrono::steady_clock;

const internal::ConfigField kFields[] = {
    {"max_new_tokens", internal::ConfigKind::I64, std::nullopt,
     "Maximum generated tokens; defaults to the lesser of 128 and remaining context"},
};

double milliseconds_since(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

void checked(cudaError_t status, const char* what) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("musicflamingo ") + what + ": " +
                                 cudaGetErrorString(status));
}

std::vector<char> require_section(const BundleReader& reader, const char* name) {
    const auto* section = reader.find_section(name);
    if (section == nullptr || section->length == 0)
        throw std::runtime_error(std::string("musicflamingo bundle section is missing or empty: ") +
                                 name);
    return reader.read_section(name);
}

std::size_t element_size(DType dtype) {
    return dtype == DType::kFloat32 ? 4U : 2U;
}

std::string cache_name(const char* role, const char* stem, std::int64_t layer) {
    return std::string(role) + "_" + stem + "_" + std::to_string(layer);
}

std::vector<float> read_filters(const BundleReader& reader) {
    const auto bytes = require_section(reader, "mel_filters.f32");
    if (bytes.size() % sizeof(float) != 0)
        throw std::runtime_error("musicflamingo mel filter section is not float32");
    std::vector<float> filters(bytes.size() / sizeof(float));
    std::memcpy(filters.data(), bytes.data(), bytes.size());
    return filters;
}

std::int32_t argmax(const std::vector<float>& logits) {
    return static_cast<std::int32_t>(
        std::distance(logits.begin(), std::max_element(logits.begin(), logits.end())));
}

} // namespace

MusicFlamingoPipeline::MusicFlamingoPipeline(const FamilyContext& context)
    : config_(parse_runtime_config(require_section(context.reader, "runtime.json"))),
      embeddings_(require_section(context.reader, "embed_tokens.bin")),
      mel_filters_(read_filters(context.reader)) {
    const auto tokenizer = require_section(context.reader, "tokenizer.json");
    tokenizer_ = CreateBpeTokenizer(tokenizer.data(), tokenizer.size(),
                                    static_cast<std::int32_t>(config_.vocab_size));
    if (tokenizer_->id_for_token("<sound>") != config_.audio_token_id ||
        tokenizer_->id_for_token("<|sound_bos|>") != config_.audio_bos_token_id ||
        tokenizer_->id_for_token("<|sound_eos|>") != config_.audio_eos_token_id)
        throw std::invalid_argument("Music Flamingo tokenizer audio IDs differ from runtime.json");
    for (const char* marker : {"<|im_start|>", "<|im_end|>"}) {
        if (tokenizer_->id_for_token(marker) < 0)
            throw std::invalid_argument(std::string("Music Flamingo tokenizer is missing ") +
                                        marker);
    }
    for (const auto id : config_.eos_token_ids) {
        if (tokenizer_->token_for_id(id).empty())
            throw std::invalid_argument("Music Flamingo EOS ID has no tokenizer entry");
    }
    if (embeddings_.size() != static_cast<std::size_t>(config_.vocab_size) * row_bytes())
        throw std::invalid_argument("musicflamingo embedding table size differs from runtime.json");
    validate_frontend(config_.frontend, mel_filters_);
    const auto encoder_plan = require_section(context.reader, "encoder.plan");
    encoder_ = context.backend.create_module(encoder_plan.data(), encoder_plan.size(), {});
    if (!encoder_ || !encoder_->ok())
        throw std::runtime_error("musicflamingo encoder engine failed to load");
    encoder_->set_timing_label("musicflamingo_encoder");
    const auto decoder_plan = require_section(context.reader, "decoder.plan");
    auto modules =
        context.backend.create_dual_profile_modules(decoder_plan.data(), decoder_plan.size(), {});
    if (!modules.prefill || !modules.prefill->ok() || !modules.decode || !modules.decode->ok())
        throw std::runtime_error("musicflamingo decoder engine failed to load");
    prefill_ = std::move(modules.prefill);
    decode_ = std::move(modules.decode);
    prefill_->set_timing_label("musicflamingo_prefill");
    decode_->set_timing_label("musicflamingo_decode");
    validate_engines();
    // Both decoder contexts read and append to the decode context's caches.
    for (std::int64_t layer = 0; layer < config_.num_hidden_layers; ++layer) {
        for (const char* stem : {"k", "v"}) {
            const auto name = cache_name("cache", stem, layer);
            prefill_->bind_external(name, decode_->device_ptr(name));
        }
    }
    reset_caches();
}

std::size_t MusicFlamingoPipeline::row_bytes() const noexcept {
    return static_cast<std::size_t>(config_.hidden_size) * element_size(config_.dtype);
}

void MusicFlamingoPipeline::validate_engines() const {
    // Dynamic dimensions are checked against the optimization profiles; module
    // shapes of dynamic tensors are runtime shapes, not the engine declaration.
    auto require = [](bool condition, const std::string& name) {
        if (!condition)
            throw std::invalid_argument("musicflamingo engine binding differs from runtime.json: " +
                                        name);
    };
    auto profile_max = [](const ITrtModule& module, const std::string& name) {
        return module.input_profile_shape(name, module.profile_idx(), ProfileShapeSelector::kMax);
    };
    auto profile_min = [](const ITrtModule& module, const std::string& name) {
        return module.input_profile_shape(name, module.profile_idx(), ProfileShapeSelector::kMin);
    };
    const auto& frontend = config_.frontend;
    require(encoder_->tensor_dtype("input_features") == DType::kFloat32 &&
                encoder_->tensor_shape("input_features") ==
                    std::vector<int64_t>{1, frontend.num_mel_bins, frontend.mel_frames_per_chunk},
            "input_features");
    require(encoder_->tensor_dtype("encoder_mask") == DType::kInt32 &&
                encoder_->tensor_shape("encoder_mask") ==
                    std::vector<int64_t>{1, 1, frontend.mel_frames_per_chunk / 2},
            "encoder_mask");
    require(encoder_->tensor_dtype("window_index") == DType::kInt32 &&
                encoder_->tensor_shape("window_index") == std::vector<int64_t>{1},
            "window_index");
    require(encoder_->tensor_dtype("audio_embeds") == config_.dtype &&
                encoder_->tensor_shape("audio_embeds") ==
                    std::vector<int64_t>{config_.audio_tokens, config_.hidden_size},
            "audio_embeds");
    for (const auto& [module, rows] :
         {std::pair<const ITrtModule*, std::int64_t>{prefill_.get(), config_.prefill_rows},
          std::pair<const ITrtModule*, std::int64_t>{decode_.get(), 1}}) {
        require(module->tensor_dtype("inputs_embeds") == config_.dtype &&
                    profile_max(*module, "inputs_embeds") ==
                        std::vector<int64_t>{rows, config_.hidden_size} &&
                    profile_min(*module, "inputs_embeds") ==
                        std::vector<int64_t>{1, config_.hidden_size},
                "inputs_embeds");
        require(module->tensor_dtype("position_id") == DType::kInt32 &&
                    profile_max(*module, "position_id") == std::vector<int64_t>{rows} &&
                    profile_min(*module, "position_id") == std::vector<int64_t>{1},
                "position_id");
        require(module->tensor_dtype("attention_mask") == DType::kInt32 &&
                    profile_max(*module, "attention_mask") ==
                        std::vector<int64_t>{rows, config_.capacity} &&
                    profile_min(*module, "attention_mask") ==
                        std::vector<int64_t>{1, config_.capacity},
                "attention_mask");
        require(module->tensor_dtype("logits") == DType::kFloat32 &&
                    module->tensor_shape("logits") == std::vector<int64_t>{1, config_.vocab_size},
                "logits");
        for (std::int64_t layer = 0; layer < config_.num_hidden_layers; ++layer) {
            for (const char* stem : {"k", "v"}) {
                const auto cache = cache_name("cache", stem, layer);
                const auto present = cache_name("present", stem, layer);
                require(module->tensor_dtype(cache) == config_.dtype &&
                            module->tensor_shape(cache) ==
                                std::vector<int64_t>{config_.capacity, config_.kv_width},
                        cache);
                require(module->tensor_dtype(present) == config_.dtype &&
                            module->tensor_shape(present) ==
                                std::vector<int64_t>{rows, config_.kv_width},
                        present);
            }
        }
    }
    for (std::int64_t layer = 0; layer < config_.num_hidden_layers; ++layer) {
        for (const char* stem : {"k", "v"}) {
            if (decode_->device_ptr(cache_name("cache", stem, layer)) == nullptr)
                throw std::runtime_error("musicflamingo decoder owns no KV-cache buffer");
        }
    }
}

std::vector<internal::TaskInstance> MusicFlamingoPipeline::task_bindings() {
    return {internal::bind<internal::IAudioTextToText>(*this, kFields)};
}

void MusicFlamingoPipeline::reset_caches() {
    const auto bytes =
        static_cast<std::size_t>(config_.capacity * config_.kv_width) * element_size(config_.dtype);
    finish_stream(
        [&] {
            for (std::int64_t layer = 0; layer < config_.num_hidden_layers; ++layer) {
                for (const char* stem : {"k", "v"}) {
                    checked(cudaMemsetAsync(decode_->device_ptr(cache_name("cache", stem, layer)),
                                            0, bytes, decode_->stream()),
                            "KV-cache reset");
                }
            }
        },
        [&] { decode_->sync(); });
}

// Runs `rows` prompt or generated rows at positions [position, position + rows),
// appends their keys and values to the caches and returns the last row's logits.
std::vector<float> MusicFlamingoPipeline::run_rows(ITrtModule& module, const char* embeds,
                                                   std::int64_t rows, std::int64_t position) {
    if (rows < 1 || position < 0 || position + rows > config_.capacity)
        throw std::out_of_range("musicflamingo KV-cache position is out of range");
    std::vector<std::int32_t> positions(static_cast<std::size_t>(rows));
    std::iota(positions.begin(), positions.end(), static_cast<std::int32_t>(position));
    std::vector<std::int32_t> mask(static_cast<std::size_t>(rows * config_.capacity), 0);
    for (std::int64_t row = 0; row < rows; ++row) {
        auto begin = mask.begin() + static_cast<std::ptrdiff_t>(row * config_.capacity);
        std::fill(begin, begin + position + row + 1, 1);
    }
    TensorMap inputs{
        {"inputs_embeds", {const_cast<char*>(embeds), {rows, config_.hidden_size}, config_.dtype}},
        {"position_id", {positions.data(), {rows}, DType::kInt32}},
        {"attention_mask", {mask.data(), {rows, config_.capacity}, DType::kInt32}}};
    std::vector<float> logits(static_cast<std::size_t>(config_.vocab_size));
    finish_stream(
        [&] {
            module.forward_async(inputs);
            const auto kv_row =
                static_cast<std::size_t>(config_.kv_width) * element_size(config_.dtype);
            for (std::int64_t layer = 0; layer < config_.num_hidden_layers; ++layer) {
                for (const char* stem : {"k", "v"}) {
                    auto* cache =
                        static_cast<char*>(decode_->device_ptr(cache_name("cache", stem, layer)));
                    checked(cudaMemcpyAsync(cache + static_cast<std::size_t>(position) * kv_row,
                                            module.device_ptr(cache_name("present", stem, layer)),
                                            static_cast<std::size_t>(rows) * kv_row,
                                            cudaMemcpyDeviceToDevice, module.stream()),
                            "KV-cache append");
                }
            }
            checked(cudaMemcpyAsync(logits.data(), module.device_ptr("logits"),
                                    logits.size() * sizeof(float), cudaMemcpyDeviceToHost,
                                    module.stream()),
                    "logits copy");
        },
        [&] { module.sync(); });
    if (!std::all_of(logits.begin(), logits.end(),
                     [](float value) { return std::isfinite(value); }))
        throw std::runtime_error("musicflamingo decoder produced non-finite logits at position " +
                                 std::to_string(position + rows - 1));
    return logits;
}

TextResult MusicFlamingoPipeline::run(const internal::AudioTextToTextRequest& request,
                                      internal::ConfigView options) {
    internal::validate_config(kFields, options);
    const auto requested = internal::config_get<std::int64_t>(options, kFields, "max_new_tokens");
    const auto& frontend = config_.frontend;
    const auto setup_start = Clock::now();
    const auto prompt = make_prompt(request, config_, *tokenizer_);
    const auto prompt_length = static_cast<std::int64_t>(prompt.ids.size());
    const auto room = config_.capacity - prompt_length;
    const auto limit = requested.value_or(std::min<std::int64_t>(128, room));
    if (limit <= 0 || limit > room)
        throw std::invalid_argument("Music Flamingo max_new_tokens exceeds the remaining context");

    const auto setup_ms = milliseconds_since(setup_start);
    double frontend_ms = 0;

    std::lock_guard<std::mutex> lock(mutex_);
    const auto prefill_start = Clock::now();
    const auto width = row_bytes();
    std::vector<char> embeds(static_cast<std::size_t>(prompt_length) * width);
    const auto encoder_frames = frontend.mel_frames_per_chunk / 2;
    std::size_t index = 0;
    std::size_t next = 0;
    while (index < prompt.ids.size()) {
        const auto token = prompt.ids[index];
        if (token != config_.audio_token_id) {
            std::memcpy(embeds.data() + index * width,
                        embeddings_.data() + static_cast<std::size_t>(token) * width, width);
            ++index;
            continue;
        }

        const auto& clip = prompt.clips.at(next);
        auto window = static_cast<std::int32_t>(next);
        const auto& pcm = clip.view;
        const auto frontend_start = Clock::now();
        auto features = log_mel_features(
            downmix(pcm.samples.data(), pcm.samples.size(), pcm.channels), mel_filters_, frontend);
        frontend_ms += milliseconds_since(frontend_start);
        std::vector<std::int32_t> mask(static_cast<std::size_t>(encoder_frames), 0);
        std::fill_n(mask.begin(), clip.conv_frames, 1);
        const auto outputs = encoder_->forward({
            {"input_features",
             {features.data(),
              {1, frontend.num_mel_bins, frontend.mel_frames_per_chunk},
              DType::kFloat32}},
            {"encoder_mask", {mask.data(), {1, 1, encoder_frames}, DType::kInt32}},
            {"window_index", {&window, {1}, DType::kInt32}},
        });
        const auto& audio = outputs.at("audio_embeds");
        if (!audio.data || audio.dtype != config_.dtype ||
            audio.shape != std::vector<std::int64_t>{config_.audio_tokens, config_.hidden_size})
            throw std::runtime_error("Music Flamingo encoder returned invalid audio embeddings");
        const auto count = static_cast<std::size_t>(clip.tokens);
        std::memcpy(embeds.data() + index * width, audio.data, count * width);
        ++next;
        index += count;
    }

    reset_caches();
    std::vector<float> logits;
    for (std::int64_t start = 0; start < prompt_length; start += config_.prefill_rows) {
        const auto rows = std::min(config_.prefill_rows, prompt_length - start);
        logits = run_rows(*prefill_, embeds.data() + static_cast<std::size_t>(start) * width, rows,
                          start);
    }
    const double prefill_ms = milliseconds_since(prefill_start) - frontend_ms;

    const auto decode_start = Clock::now();
    std::vector<std::int32_t> tokens;
    std::int64_t position = prompt_length;
    while (true) {
        const auto token = argmax(logits);
        if (std::find(config_.eos_token_ids.begin(), config_.eos_token_ids.end(), token) !=
            config_.eos_token_ids.end())
            break;
        tokens.push_back(token);
        if (static_cast<std::int64_t>(tokens.size()) == limit)
            break;
        logits = run_rows(*decode_, embeddings_.data() + static_cast<std::size_t>(token) * width, 1,
                          position++);
    }
    TextResult result(tokenizer_->decode(tokens), tokens, prefill_ms,
                      milliseconds_since(decode_start));
    result.setup_ms = setup_ms + frontend_ms;
    return result;
}

} // namespace trtmc::musicflamingo
