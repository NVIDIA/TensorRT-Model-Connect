/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/audioflamingo3/runtime/decoder.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cuda_runtime_api.h>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>

namespace trtmc::audioflamingo3 {
namespace {

std::string layer_name(const char* stem, int32_t layer) {
    return std::string(stem) + "_" + std::to_string(layer);
}

void check_cuda(cudaError_t status, const char* what) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("Audio Flamingo 3 decoder: ") + what + ": " +
                                 cudaGetErrorString(status));
}

void expect_tensor(const ITrtModule& engine, const std::string& name,
                   const std::vector<int64_t>& shape, DType dtype) {
    if ((!engine.has_input(name) && !engine.has_output(name)) ||
        engine.tensor_shape(name) != shape || engine.tensor_dtype(name) != dtype)
        throw std::runtime_error("Audio Flamingo 3 decoder engine disagrees with runtime.json at " +
                                 name);
}

// A dynamic-row input: dtype, row width and the profile's 1 .. max_rows range.
void expect_rows(const ITrtModule& engine, const std::string& name, int64_t max_rows, int64_t width,
                 DType dtype) {
    const auto profile = engine.profile_idx();
    const auto low = engine.input_profile_shape(name, profile, ProfileShapeSelector::kMin);
    const auto high = engine.input_profile_shape(name, profile, ProfileShapeSelector::kMax);
    const std::vector<int64_t> expected_low =
        width > 0 ? std::vector<int64_t>{1, width} : std::vector<int64_t>{1};
    const std::vector<int64_t> expected_high =
        width > 0 ? std::vector<int64_t>{max_rows, width} : std::vector<int64_t>{max_rows};
    if (!engine.has_input(name) || engine.tensor_dtype(name) != dtype || low != expected_low ||
        high != expected_high)
        throw std::runtime_error(
            "Audio Flamingo 3 decoder profile disagrees with runtime.json at " + name);
}

double elapsed_ms(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
        .count();
}

} // namespace

int32_t sample_token(const std::vector<float>& logits, const SamplingOptions& sampling,
                     std::mt19937_64& rng) {
    if (logits.empty() || !std::all_of(logits.begin(), logits.end(),
                                       [](float logit) { return std::isfinite(logit); }))
        throw std::runtime_error("Audio Flamingo 3 decoder returned invalid logits");
    const auto argmax = [&] {
        return static_cast<int32_t>(std::max_element(logits.begin(), logits.end()) -
                                    logits.begin());
    };
    if (sampling.top_k == 1 || sampling.temperature <= 0.0 || sampling.top_p <= 0.0)
        return argmax();
    std::vector<int32_t> order(logits.size());
    std::iota(order.begin(), order.end(), 0);
    const auto keep_k =
        sampling.top_k > 0
            ? std::min<std::size_t>(static_cast<std::size_t>(sampling.top_k), order.size())
            : order.size();
    std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(keep_k),
                      order.end(), [&](int32_t a, int32_t b) {
                          return logits[static_cast<std::size_t>(a)] >
                                 logits[static_cast<std::size_t>(b)];
                      });
    order.resize(keep_k);
    std::vector<double> probabilities(keep_k);
    const double top = logits[static_cast<std::size_t>(order.front())];
    double total = 0.0;
    for (std::size_t i = 0; i < keep_k; ++i) {
        probabilities[i] =
            std::exp((logits[static_cast<std::size_t>(order[i])] - top) / sampling.temperature);
        total += probabilities[i];
    }
    std::size_t keep = keep_k;
    if (sampling.top_p < 1.0) {
        double cumulative = 0.0;
        for (keep = 0; keep < keep_k;) {
            cumulative += probabilities[keep++] / total;
            if (cumulative >= sampling.top_p)
                break;
        }
    }
    std::discrete_distribution<std::size_t> draw(
        probabilities.begin(), probabilities.begin() + static_cast<std::ptrdiff_t>(keep));
    return order[draw(rng)];
}

Decoder::Decoder(BackendDualProfileModules modules, DecoderGeometry geometry,
                 std::vector<int32_t> eos_token_ids)
    : prefill_(std::move(modules.prefill)), decode_(std::move(modules.decode)), geometry_(geometry),
      eos_token_ids_(std::move(eos_token_ids)) {
    const auto& g = geometry_;
    if (!prefill_ || !prefill_->ok() || !decode_ || !decode_->ok() || g.hidden_size <= 0 ||
        g.vocab_size <= 0 || g.num_layers <= 0 || g.kv_dim <= 0 || g.max_cache_length <= 0 ||
        g.prefill_chunk <= 0 || eos_token_ids_.empty() ||
        (g.dtype != DType::kBFloat16 && g.dtype != DType::kFloat32))
        throw std::runtime_error("Invalid Audio Flamingo 3 decoder geometry");
    stream_ = decode_->stream();
    if (prefill_->stream() != stream_)
        throw std::runtime_error("Audio Flamingo 3 decoder profiles must share one stream");
    // Cache row 0 is the engine's masked placeholder; row 1 + i holds position i.
    const int64_t cache_rows = static_cast<int64_t>(g.max_cache_length) + 1;
    for (auto* engine : {prefill_.get(), decode_.get()}) {
        expect_tensor(*engine, "logits", {1, g.vocab_size}, DType::kFloat32);
        if (engine->has_input("position"))
            throw std::runtime_error(
                "Audio Flamingo 3 decoder engine has an unexpected position input");
        for (int32_t i = 0; i < g.num_layers; ++i) {
            for (const auto* stem : {"cache_k", "cache_v"})
                expect_rows(*engine, layer_name(stem, i), g.max_cache_length, g.kv_dim, g.dtype);
            for (const auto* stem : {"present_k", "present_v"}) {
                const auto name = layer_name(stem, i);
                const auto shape = engine->tensor_shape(name);
                if (!engine->has_output(name) || engine->tensor_dtype(name) != g.dtype ||
                    shape.size() != 2 || shape[1] != g.kv_dim)
                    throw std::runtime_error(
                        "Audio Flamingo 3 decoder engine disagrees with runtime.json at " + name);
            }
        }
    }
    for (auto [engine, rows] :
         {std::pair{prefill_.get(), g.prefill_chunk}, std::pair{decode_.get(), 1}}) {
        expect_rows(*engine, "input_ids", rows, 0, DType::kInt32);
        expect_rows(*engine, "use_audio", rows, 0, DType::kInt32);
        expect_rows(*engine, "audio_embeds", rows, g.hidden_size, g.dtype);
    }
    // One key/value cache, shared by both profiles.
    for (int32_t i = 0; i < g.num_layers; ++i) {
        cache_k_.push_back(DeviceTensor::zeros({cache_rows, g.kv_dim}, g.dtype, stream_));
        cache_v_.push_back(DeviceTensor::zeros({cache_rows, g.kv_dim}, g.dtype, stream_));
        if (!cache_k_.back().ok() || !cache_v_.back().ok())
            throw std::runtime_error("Audio Flamingo 3 key/value cache allocation failed");
    }
    staging_ = DeviceTensor::zeros({g.prefill_chunk, g.hidden_size}, g.dtype, stream_);
    if (!staging_.ok())
        throw std::runtime_error("Audio Flamingo 3 audio staging allocation failed");
    logits_.resize(static_cast<std::size_t>(g.vocab_size));
    check_cuda(cudaStreamSynchronize(stream_), "decoder setup");
}

bool Decoder::is_eos(int32_t token) const {
    return std::find(eos_token_ids_.begin(), eos_token_ids_.end(), token) != eos_token_ids_.end();
}

void Decoder::stage_audio_rows(const int32_t* use_audio, int32_t count, int32_t position,
                               const DecoderPrompt& prompt) {
    const std::size_t row_bytes =
        static_cast<std::size_t>(geometry_.hidden_size) * dtype_size(geometry_.dtype);
    auto* staging = static_cast<uint8_t*>(staging_.data());
    const auto* source = static_cast<const uint8_t*>(prompt.audio_rows);
    // Copy each run of consecutive audio positions with one transfer.
    for (int32_t i = 0; i < count;) {
        if (use_audio[i] == 0) {
            ++i;
            continue;
        }
        const int64_t first = audio_index_[static_cast<std::size_t>(position + i)];
        int32_t run = 1;
        while (i + run < count && use_audio[i + run] != 0 &&
               audio_index_[static_cast<std::size_t>(position + i + run)] == first + run)
            ++run;
        check_cuda(cudaMemcpyAsync(staging + row_bytes * static_cast<std::size_t>(i),
                                   source + row_bytes * static_cast<std::size_t>(first),
                                   row_bytes * static_cast<std::size_t>(run),
                                   cudaMemcpyDeviceToDevice, stream_),
                   "audio row staging");
        i += run;
    }
}

const std::vector<float>& Decoder::append(ITrtModule& engine, const int32_t* token_ids,
                                          const int32_t* use_audio, int32_t count, int32_t position,
                                          const DecoderPrompt* prompt) {
    const auto& g = geometry_;
    if (count <= 0 || position < 0 || position + count > g.max_cache_length)
        throw std::invalid_argument(
            "Audio Flamingo 3 sequence exceeds the bundle's cache capacity");
    for (int32_t i = 0; i < count; ++i)
        if (token_ids[i] < 0 || token_ids[i] >= g.vocab_size)
            throw std::invalid_argument("Audio Flamingo 3 token id is outside the vocabulary");
    if (prompt != nullptr)
        stage_audio_rows(use_audio, count, position, *prompt);
    engine.bind_external("audio_embeds", staging_.data(), {count, g.hidden_size});
    // The engine reads the placeholder row and the `position` cached positions.
    const std::vector<int64_t> cached{static_cast<int64_t>(position) + 1, g.kv_dim};
    for (int32_t i = 0; i < g.num_layers; ++i) {
        engine.bind_external(layer_name("cache_k", i), cache_k_[static_cast<std::size_t>(i)].data(),
                             cached);
        engine.bind_external(layer_name("cache_v", i), cache_v_[static_cast<std::size_t>(i)].data(),
                             cached);
    }
    TensorMap inputs;
    inputs["input_ids"] = Tensor{const_cast<int32_t*>(token_ids), {count}, DType::kInt32};
    inputs["use_audio"] = Tensor{const_cast<int32_t*>(use_audio), {count}, DType::kInt32};
    engine.forward_async(inputs);
    // Append this call's key/value rows at cache rows 1 + position ..: the cache is row-major
    // [1 + capacity, kv_dim].
    const std::size_t row_bytes = static_cast<std::size_t>(g.kv_dim) * dtype_size(g.dtype);
    for (int32_t i = 0; i < g.num_layers; ++i) {
        for (auto [stem, cache] :
             {std::pair{"present_k", &cache_k_}, std::pair{"present_v", &cache_v_}}) {
            const void* present = engine.device_ptr(layer_name(stem, i));
            if (present == nullptr)
                throw std::runtime_error("Audio Flamingo 3 decoder engine has no " +
                                         layer_name(stem, i));
            auto* destination =
                static_cast<uint8_t*>((*cache)[static_cast<std::size_t>(i)].data()) +
                row_bytes * (static_cast<std::size_t>(position) + 1);
            check_cuda(cudaMemcpyAsync(destination, present,
                                       row_bytes * static_cast<std::size_t>(count),
                                       cudaMemcpyDeviceToDevice, stream_),
                       "cache append");
        }
    }
    const void* logits = engine.device_ptr("logits");
    if (logits == nullptr)
        throw std::runtime_error("Audio Flamingo 3 decoder engine has no logits output");
    check_cuda(cudaMemcpyAsync(logits_.data(), logits, logits_.size() * sizeof(float),
                               cudaMemcpyDeviceToHost, stream_),
               "logits copy");
    check_cuda(cudaStreamSynchronize(stream_), "decoder step");
    return logits_;
}

DecoderOutput Decoder::generate(const DecoderPrompt& prompt, const SamplingOptions& sampling,
                                int32_t max_new_tokens) {
    const auto& g = geometry_;
    if (!prefill_->ok() || !decode_->ok())
        throw std::runtime_error("Audio Flamingo 3 decoder profiles are unavailable");
    const auto length = static_cast<int64_t>(prompt.token_ids.size());
    if (length == 0 || max_new_tokens <= 0 || prompt.use_audio.size() != prompt.token_ids.size() ||
        (prompt.audio_row_count > 0 && prompt.audio_rows == nullptr))
        throw std::invalid_argument("Invalid Audio Flamingo 3 decoder prompt");
    if (length + max_new_tokens - 1 > g.max_cache_length)
        throw std::invalid_argument(
            "Audio Flamingo 3 prompt (" + std::to_string(length) +
            " tokens) plus max_new_tokens (" + std::to_string(max_new_tokens) +
            ") exceeds the bundle's sequence capacity (" + std::to_string(g.max_cache_length) +
            "); rebuild with a larger max_sequence_length");
    audio_index_.assign(static_cast<std::size_t>(length), -1);
    int64_t next = 0;
    for (int64_t i = 0; i < length; ++i)
        if (prompt.use_audio[static_cast<std::size_t>(i)] != 0)
            audio_index_[static_cast<std::size_t>(i)] = next++;
    if (next != prompt.audio_row_count)
        throw std::invalid_argument("Audio Flamingo 3 audio positions and audio rows disagree (" +
                                    std::to_string(next) + " vs " +
                                    std::to_string(prompt.audio_row_count) + ")");

    std::mt19937_64 rng(sampling.seed >= 0 ? static_cast<uint64_t>(sampling.seed)
                                           : static_cast<uint64_t>(std::random_device{}()));
    DecoderOutput output;
    try {
        const auto prefill_start = std::chrono::steady_clock::now();
        const std::vector<float>* logits = nullptr;
        for (int64_t start = 0; start < length; start += g.prefill_chunk) {
            const auto count =
                static_cast<int32_t>(std::min<int64_t>(g.prefill_chunk, length - start));
            auto& engine = count == 1 ? *decode_ : *prefill_;
            logits =
                &append(engine, prompt.token_ids.data() + start, prompt.use_audio.data() + start,
                        count, static_cast<int32_t>(start), &prompt);
        }
        output.prefill_ms = elapsed_ms(prefill_start);
        const auto decode_start = std::chrono::steady_clock::now();
        const int32_t text = 0;
        for (int32_t n = 0; n < max_new_tokens; ++n) {
            const int32_t token = sample_token(*logits, sampling, rng);
            output.token_ids.push_back(token);
            if (is_eos(token)) {
                output.stopped = true;
                break;
            }
            if (n + 1 < max_new_tokens)
                logits =
                    &append(*decode_, &token, &text, 1, static_cast<int32_t>(length + n), nullptr);
        }
        output.decode_ms = elapsed_ms(decode_start);
    } catch (...) {
        try {
            check_cuda(cudaStreamSynchronize(stream_), "decoder failure");
        } catch (...) {
        }
        throw;
    }
    return output;
}

} // namespace trtmc::audioflamingo3
