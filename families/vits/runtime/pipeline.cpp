/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/vits/runtime/pipeline.h"

#include "families/vits/runtime/noise.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace trtmc::vits {
namespace {
const internal::ConfigField kFields[] = {
    {"seed", internal::ConfigKind::I64, internal::ConfigValue{std::int64_t{0}},
     "Nonnegative seed for the request-local CPU normal stream."},
};
Span<const internal::ConfigField> fields() {
    return {kFields, 1};
}

Tensor tensor(void* data, std::vector<std::int64_t> shape, DType dtype = DType::kFloat32) {
    Tensor value;
    value.data = data;
    value.shape = std::move(shape);
    value.dtype = dtype;
    return value;
}

std::vector<float> output(const TensorMap& outputs, const std::string& name,
                          const std::vector<std::int64_t>& shape) {
    const auto found = outputs.find(name);
    if (found == outputs.end() || !found->second.data || found->second.dtype != DType::kFloat32 ||
        found->second.shape != shape)
        throw std::runtime_error("vits invalid engine output: " + name);
    const auto* first = static_cast<const float*>(found->second.data);
    std::vector<float> result(first, first + found->second.numel());
    if (!std::all_of(result.begin(), result.end(), [](float x) { return std::isfinite(x); }))
        throw std::runtime_error("vits nonfinite engine output: " + name);
    return result;
}
} // namespace

Pipeline::Pipeline(std::unique_ptr<ITrtModule> conditioning, std::unique_ptr<ITrtModule> synthesis,
                   Tokenizer tokenizer, Config config)
    : conditioning_(std::move(conditioning)), synthesis_(std::move(synthesis)),
      tokenizer_(std::move(tokenizer)), config_(config) {
    if (!conditioning_ || !conditioning_->ok() || !synthesis_ || !synthesis_->ok() ||
        config_.token_capacity < 3 || config_.flow_size <= 0 || config_.max_frames <= 0 ||
        config_.upsample_factor <= 0 || config_.sample_rate <= 0 ||
        static_cast<std::int64_t>(config_.max_frames) * config_.upsample_factor >
            std::numeric_limits<std::int32_t>::max())
        throw std::invalid_argument("vits invalid engine or synthesis geometry");
}

std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::ITextToSpeech>(*this, fields())};
}

TensorMap Pipeline::forward(ITrtModule& module, InputBuffers& buffers, const TensorMap& inputs) {
    for (const auto& [name, tensor] : inputs) {
        if (!module.has_input(name) || module.tensor_dtype(name) != tensor.dtype)
            throw std::runtime_error("vits invalid engine input: " + name);
        auto buffer = buffers.find(name);
        const bool dynamic = module.input_is_dynamic(name);
        if (!dynamic && module.tensor_shape(name) != tensor.shape)
            throw std::runtime_error("vits invalid engine input shape: " + name);
        if (buffer == buffers.end()) {
            auto shape = dynamic ? module.input_profile_shape(name, module.profile_idx(),
                                                              ProfileShapeSelector::kMax)
                                 : tensor.shape;
            if (shape.size() != tensor.shape.size() ||
                std::any_of(shape.begin(), shape.end(), [](auto extent) { return extent <= 0; }))
                throw std::runtime_error("vits invalid engine input profile: " + name);
            DeviceTensor allocated(std::move(shape), tensor.dtype, module.stream());
            if (!allocated.ok())
                throw std::runtime_error("vits could not allocate device input: " + name);
            buffer = buffers.try_emplace(name, std::move(allocated)).first;
        }
        auto& device = buffer->second;
        if (tensor.nbytes() > device.nbytes())
            throw std::runtime_error("vits missing device input capacity: " + name);
        module.bind_external(name, device.data(), tensor.shape);
        // The synchronous transfer consumes the host source before returning.
        // TensorRT only uses the device allocation, including on the error path.
        const auto status =
            cudaMemcpy(device.data(), tensor.data, tensor.nbytes(), cudaMemcpyHostToDevice);
        if (status != cudaSuccess)
            throw std::runtime_error("vits input upload failed for " + name + ": " +
                                     cudaGetErrorString(status));
    }
    // Synchronous H2D copies use the default stream and may still be staged there.
    const auto status = cudaStreamSynchronize(nullptr);
    if (status != cudaSuccess) {
        stream_failed_ = true;
        throw std::runtime_error(std::string("vits input stream failed: ") +
                                 cudaGetErrorString(status));
    }
    try {
        return module.forward({});
    } catch (...) {
        stream_failed_ = true;
        module.sync();
        stream_failed_ = false;
        throw;
    }
}

internal::AudioResult Pipeline::run(const internal::TextToSpeechRequest& request,
                                    internal::ConfigView supplied) {
    if (stream_failed_)
        throw std::runtime_error("vits TensorRT stream failed to synchronize");
    internal::validate_config(fields(), supplied);
    const auto seed = internal::config_get<std::int64_t>(supplied, fields(), "seed").value();
    if (seed < 0)
        throw std::invalid_argument("vits seed must be nonnegative");
    if (request.language && *request.language != "eng" && *request.language != "en")
        throw std::invalid_argument("vits selected checkpoint supports English speech");
    if (request.text.size() > 64 * 1024)
        throw std::invalid_argument("vits text exceeds the 64 KiB preprocessing limit");
    auto ids = tokenizer_.encode(request.text);
    if (ids.empty())
        throw std::invalid_argument("vits requires nonempty normalized text");
    const auto count = ids.size();
    const auto capacity = config_.token_capacity;
    Noise random(static_cast<std::uint64_t>(seed));
    const auto unpadded_noise = random.normal(2 * count);
    std::vector<float> noise(2 * capacity), mask(capacity);
    for (std::size_t i = 0; i < count; ++i) {
        mask[i] = 1;
        noise[i] = unpadded_noise[i];
        noise[capacity + i] = unpadded_noise[count + i];
    }
    ids.resize(capacity, 0);
    const auto encoded =
        forward(*conditioning_, conditioning_inputs_,
                {
                    {"input_ids", tensor(ids.data(), {1, capacity}, DType::kInt32)},
                    {"input_mask", tensor(mask.data(), {1, 1, capacity})},
                    {"duration_noise", tensor(noise.data(), {1, 2, capacity})},
                });
    const auto durations = output(encoded, "durations", {1, 1, capacity});
    const auto width = config_.flow_size;
    const auto means = output(encoded, "prior_means", {1, width, capacity});
    const auto logs = output(encoded, "prior_logs", {1, width, capacity});
    std::int64_t frames = 0;
    for (std::size_t i = 0; i < count; ++i) {
        if (durations[i] < 0 || durations[i] > config_.max_frames ||
            std::floor(durations[i]) != durations[i])
            throw std::invalid_argument(
                "vits predicted duration exceeds the bundle frame capacity");
        frames += static_cast<std::int64_t>(durations[i]);
        if (frames > config_.max_frames)
            throw std::invalid_argument(
                "vits predicted duration exceeds the bundle frame capacity");
    }
    frames = std::max<std::int64_t>(frames, 1);
    std::vector<float> expanded_means(width * frames), expanded_logs(width * frames);
    for (std::int32_t channel = 0; channel < width; ++channel) {
        std::int64_t position = 0;
        for (std::size_t i = 0; i < count; ++i) {
            const auto duration = static_cast<std::int64_t>(durations[i]);
            std::fill_n(expanded_means.begin() + channel * frames + position, duration,
                        means[channel * capacity + i]);
            std::fill_n(expanded_logs.begin() + channel * frames + position, duration,
                        logs[channel * capacity + i]);
            position += duration;
        }
    }
    auto acoustic_noise = random.transposed_normal(width, frames);
    std::vector<float> output_mask(frames, 1);
    const auto decoded = forward(*synthesis_, synthesis_inputs_,
                                 {
                                     {"means", tensor(expanded_means.data(), {1, width, frames})},
                                     {"logs", tensor(expanded_logs.data(), {1, width, frames})},
                                     {"noise", tensor(acoustic_noise.data(), {1, width, frames})},
                                     {"output_mask", tensor(output_mask.data(), {1, 1, frames})},
                                 });
    internal::AudioResult result;
    result.samples = output(decoded, "waveform", {1, 1, frames * config_.upsample_factor});
    result.sample_rate = config_.sample_rate;
    result.channels = 1;
    return result;
}
} // namespace trtmc::vits
