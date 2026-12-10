/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/udop/runtime/image_preprocess.h"
#include "families/udop/runtime/request.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cuda_runtime_api.h>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <utility>

namespace trtmc::udop {
namespace {

using Clock = std::chrono::steady_clock;
using Shape = std::vector<std::int64_t>;

double elapsed_ms(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

void check_cuda(cudaError_t result, const char* what) {
    if (result != cudaSuccess)
        throw std::runtime_error(std::string("UDOP ") + what + ": " + cudaGetErrorString(result));
}

std::vector<char> read_section(const BundleReader& reader, const char* name) {
    const auto* section = reader.find_section(name);
    if (!section || section->length == 0)
        throw std::runtime_error(std::string("UDOP bundle is missing ") + name);
    return reader.read_section(name);
}

std::int32_t read_capacity(const BundleReader& reader) {
    const auto serialized = read_section(reader, "runtime.json");
    if (std::find(serialized.begin(), serialized.end(), '\0') != serialized.end())
        throw std::runtime_error("UDOP runtime.json contains a NUL byte");
    const auto json = nlohmann::json::parse(serialized.begin(), serialized.end());
    const auto& value = json.at("decode_capacity");
    if (!value.is_number_unsigned() || value.get<std::uint64_t>() < 1 ||
        value.get<std::uint64_t>() > kMaxDecode)
        throw std::runtime_error("UDOP bundle decode capacity must be in [1, 512]");
    return value.get<std::int32_t>();
}

DeviceTensor device_buffer(Shape shape) {
    auto tensor = DeviceTensor::zeros(std::move(shape), DType::kFloat32, nullptr);
    if (!tensor.ok())
        throw std::runtime_error("UDOP could not allocate a decoder buffer");
    return tensor;
}

struct Buffers {
    explicit Buffers(std::int32_t capacity)
        : cross_key(device_buffer({kLayers, kHeads, kSource, kHeadDim})),
          cross_value(device_buffer({kLayers, kHeads, kSource, kHeadDim})),
          cache_key(device_buffer({kLayers, kHeads, capacity, kHeadDim})),
          cache_value(device_buffer({kLayers, kHeads, capacity, kHeadDim})),
          new_key(device_buffer({kLayers, kHeads, 1, kHeadDim})),
          new_value(device_buffer({kLayers, kHeads, 1, kHeadDim})) {
        check_cuda(cudaStreamSynchronize(nullptr), "initializing decode buffers");
    }

    DeviceTensor cross_key, cross_value, cache_key, cache_value, new_key, new_value;
};

ModuleExternalBinding external(const char* name, DeviceTensor& tensor) {
    return {name, tensor.data(), tensor.nbytes()};
}

std::unique_ptr<ITrtModule> load_engine(const FamilyContext& context, const char* name,
                                        const std::vector<ModuleExternalBinding>& bindings) {
    const auto plan = read_section(context.reader, name);
    auto engine = context.backend.create_module_prebound(plan.data(), plan.size(), {}, bindings);
    if (!engine || !engine->ok())
        throw std::runtime_error(std::string("UDOP could not load ") + name);
    return engine;
}

void check_tensor(const ITrtModule& engine, bool input, const char* name, const Shape& shape,
                  DType dtype) {
    if (!(input ? engine.has_input(name) : engine.has_output(name)) ||
        engine.tensor_shape(name) != shape || engine.tensor_dtype(name) != dtype)
        throw std::runtime_error(std::string("unexpected UDOP engine tensor ") + name);
}

void check_encoder(const ITrtModule& engine) {
    if (engine.input_info().size() != 7 || engine.output_info().size() != 2)
        throw std::runtime_error("unexpected UDOP encoder bindings");
    check_tensor(engine, true, "pixel_values", {1, 3, kImageSize, kImageSize}, DType::kFloat32);
    for (const char* name : {"source_ids", "patch_ids"})
        check_tensor(engine, true, name, {kSource}, DType::kInt32);
    check_tensor(engine, true, "cells", {4, kSource}, DType::kInt32);
    for (const char* name : {"horizontal", "vertical"})
        check_tensor(engine, true, name, {kSource, kSource}, DType::kInt32);
    check_tensor(engine, true, "source_mask", {kSource}, DType::kFloat32);
    for (const char* name : {"cross_key", "cross_value"})
        check_tensor(engine, false, name, {kLayers, kHeads, kSource, kHeadDim}, DType::kFloat32);
}

void check_decoder(const ITrtModule& engine, std::int32_t capacity) {
    if (engine.input_info().size() != 7 || engine.output_info().size() != 3)
        throw std::runtime_error("unexpected UDOP decoder bindings");
    for (const char* name : {"token_id", "position"})
        check_tensor(engine, true, name, {1}, DType::kInt32);
    check_tensor(engine, true, "source_mask", {kSource}, DType::kFloat32);
    for (const char* name : {"cross_key", "cross_value"})
        check_tensor(engine, true, name, {kLayers, kHeads, kSource, kHeadDim}, DType::kFloat32);
    for (const char* name : {"cache_key", "cache_value"})
        check_tensor(engine, true, name, {kLayers, kHeads, capacity, kHeadDim}, DType::kFloat32);
    for (const char* name : {"new_key", "new_value"})
        check_tensor(engine, false, name, {kLayers, kHeads, 1, kHeadDim}, DType::kFloat32);
    check_tensor(engine, false, "logits", {1, kVocabulary}, DType::kFloat32);
}

class Pipeline final : public internal::IModel, public internal::IImagesTextToText {
  public:
    Pipeline(const FamilyContext& context, std::int32_t capacity, Tokenizer tokenizer)
        : capacity_(capacity), tokenizer_(std::move(tokenizer)), buffers_(capacity) {
        encoder_ = load_engine(context, "encoder.plan",
                               {external("cross_key", buffers_.cross_key),
                                external("cross_value", buffers_.cross_value)});
        check_encoder(*encoder_);
        decoder_ = load_engine(context, "decoder.plan",
                               {external("cross_key", buffers_.cross_key),
                                external("cross_value", buffers_.cross_value),
                                external("cache_key", buffers_.cache_key),
                                external("cache_value", buffers_.cache_value),
                                external("new_key", buffers_.new_key),
                                external("new_value", buffers_.new_value)});
        check_decoder(*decoder_, capacity_);
    }

    const char* task() const noexcept override { return internal::IImagesTextToText::kTask.data(); }
    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<internal::IImagesTextToText>(*this, config_fields())};
    }

    TextResult run(const internal::ImagesTextToTextRequest& request,
                   internal::ConfigView config) override;

  private:
    void reset_cache();
    void save_cache(std::int32_t position);
    std::int32_t decode_step(std::int32_t token, std::int32_t position, float* source_mask);

    std::int32_t capacity_;
    Tokenizer tokenizer_;
    Buffers buffers_;
    std::unique_ptr<ITrtModule> encoder_, decoder_;
    std::mutex mutex_;
};

void Pipeline::reset_cache() {
    const auto stream = decoder_->stream();
    const auto clear_key =
        cudaMemsetAsync(buffers_.cache_key.data(), 0, buffers_.cache_key.nbytes(), stream);
    const auto clear_value =
        cudaMemsetAsync(buffers_.cache_value.data(), 0, buffers_.cache_value.nbytes(), stream);
    const auto drained = cudaStreamSynchronize(stream);
    check_cuda(clear_key, "clearing the key cache");
    check_cuda(clear_value, "clearing the value cache");
    check_cuda(drained, "synchronizing the cleared cache");
}

void Pipeline::save_cache(std::int32_t position) {
    constexpr auto row_size = kHeadDim * sizeof(float);
    constexpr auto rows = kLayers * kHeads;
    const auto pitch = row_size * capacity_;
    const auto offset = row_size * position;
    const auto stream = decoder_->stream();
    const auto copy = [&](DeviceTensor& destination, const DeviceTensor& source) {
        return cudaMemcpy2DAsync(static_cast<char*>(destination.data()) + offset, pitch,
                                 source.data(), row_size, row_size, rows, cudaMemcpyDeviceToDevice,
                                 stream);
    };
    const auto key_status = copy(buffers_.cache_key, buffers_.new_key);
    const auto value_status = copy(buffers_.cache_value, buffers_.new_value);
    const auto drained = cudaStreamSynchronize(stream);
    check_cuda(key_status, "committing decoder keys");
    check_cuda(value_status, "committing decoder values");
    check_cuda(drained, "synchronizing decoder cache writes");
}

std::int32_t Pipeline::decode_step(std::int32_t token, std::int32_t position, float* source_mask) {
    const auto output =
        decoder_->forward({{"token_id", {&token, {1}, DType::kInt32}},
                           {"position", {&position, {1}, DType::kInt32}},
                           {"source_mask", {source_mask, {kSource}, DType::kFloat32}}});
    const auto& logits = output.at("logits");
    if (!logits.data || logits.shape != Shape{1, kVocabulary} || logits.dtype != DType::kFloat32)
        throw std::runtime_error("UDOP decoder returned invalid logits");
    const auto* first = static_cast<const float*>(logits.data);
    if (!std::all_of(first, first + kVocabulary, [](float value) { return std::isfinite(value); }))
        throw std::runtime_error("UDOP decoder returned nonfinite logits");
    save_cache(position);
    return static_cast<std::int32_t>(std::max_element(first, first + kVocabulary) - first);
}

TextResult Pipeline::run(const internal::ImagesTextToTextRequest& request,
                         internal::ConfigView config) {
    const auto start = Clock::now();
    const auto input = read_document(request);
    const auto ocr =
        internal::config_get<std::string_view>(config, config_fields(), "ocr_words_json");
    if (!ocr)
        throw internal::ConfigError("UDOP requires the ocr_words_json task option");
    const auto limit = internal::config_get<std::int64_t>(config, config_fields(), "max_new_tokens")
                           .value_or(capacity_);
    if (limit < 1 || limit > capacity_)
        throw internal::ConfigError("UDOP max_new_tokens exceeds the supported decode range");
    auto layout = make_layout(encode_document(tokenizer_, input.prompt, *ocr));
    auto pixels = preprocess(*input.image, {});
    const auto preprocessed = Clock::now();

    std::lock_guard lock(mutex_);
    reset_cache();
    encoder_->forward({
        {"pixel_values", {pixels.data(), {1, 3, kImageSize, kImageSize}, DType::kFloat32}},
        {"source_ids", {layout.token_ids.data(), {kSource}, DType::kInt32}},
        {"patch_ids", {layout.patch_ids.data(), {kSource}, DType::kInt32}},
        {"cells", {layout.cells.data(), {4, kSource}, DType::kInt32}},
        {"horizontal", {layout.horizontal.data(), {kSource, kSource}, DType::kInt32}},
        {"vertical", {layout.vertical.data(), {kSource, kSource}, DType::kInt32}},
        {"source_mask", {layout.mask.data(), {kSource}, DType::kFloat32}},
    });

    std::vector<std::int32_t> generated;
    generated.reserve(static_cast<std::size_t>(limit));
    std::int32_t token = 0;
    auto first_token = preprocessed;
    for (std::int32_t position = 0; position < limit; ++position) {
        token = decode_step(token, position, layout.mask.data());
        generated.push_back(token);
        if (position == 0)
            first_token = Clock::now();
        if (token == 1)
            break;
    }
    auto text = tokenizer_.decode(generated);
    TextResult result(std::move(text), std::move(generated), elapsed_ms(preprocessed, first_token),
                      elapsed_ms(first_token, Clock::now()));
    result.setup_ms = elapsed_ms(start, preprocessed);
    return result;
}

} // namespace
} // namespace trtmc::udop

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    using namespace trtmc::udop;
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("udop does not support --kv-cache-size");
    if (context.reader.info().task != trtmc::internal::IImagesTextToText::kTask)
        throw std::invalid_argument("UDOP requires the images_text_to_text task");
    const auto serialized = read_section(context.reader, "tokenizer.json");
    return new Pipeline(context, read_capacity(context.reader),
                        Tokenizer({serialized.data(), serialized.size()}));
}
