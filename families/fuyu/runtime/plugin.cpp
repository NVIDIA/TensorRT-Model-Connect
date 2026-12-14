/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/fuyu/runtime/input.h"
#include "families/fuyu/runtime/tokenizer.h"
#include "trtmc/internal/language.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <mutex>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

namespace trtmc::fuyu {
namespace {
using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;
using namespace internal;

double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

void check_cuda(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

std::string read_text(const BundleReader& reader, const char* section) {
    const auto bytes = reader.read_section(section);
    return {bytes.data(), bytes.size()};
}

int bounded_int(const Json& data, const char* field, int minimum, int maximum) {
    const auto& value = data.at(field);
    if (!value.is_number_integer() || value < minimum || value > maximum)
        throw std::invalid_argument(std::string("Invalid Fuyu bundle field ") + field);
    return value.get<int>();
}

struct RuntimeConfig {
    int capacity, prefill_rows, heads, head_dim, layers, rotary, vocab, patch_size;
    int height, width, bos, eos, image, newline, answer;
    float theta;
};

RuntimeConfig parse_config(const BundleReader& reader) {
    const auto data = Json::parse(read_text(reader, "runtime.json"));
    bounded_int(data, "format", 1, 1);
    const int capacity = bounded_int(data, "capacity", 4, 16384);
    const int heads = bounded_int(data, "heads", 1, 8192);
    const int head_dim = bounded_int(data, "head_dim", 2, 8192 / heads);
    const int rotary = bounded_int(data, "rotary", 2, head_dim);
    const int vocab = bounded_int(data, "vocab", 1, 262144);
    const int patch_size = bounded_int(data, "patch_size", 1, 30);
    const int height = bounded_int(data, "target_height", patch_size, 1080);
    const int width = bounded_int(data, "target_width", patch_size, 1920);
    const auto& theta = data.at("theta");
    if (rotary % 2 || height % patch_size || width % patch_size || !theta.is_number() ||
        theta < 1 || theta > 1e12)
        throw std::invalid_argument("Invalid Fuyu runtime topology");
    return {
        capacity,
        bounded_int(data, "prefill_rows", 1, std::min(capacity, 128)),
        heads,
        head_dim,
        bounded_int(data, "layers", 1, 64),
        rotary,
        vocab,
        patch_size,
        height,
        width,
        bounded_int(data, "bos", 1, vocab - 1),
        bounded_int(data, "eos", 1, vocab - 1),
        bounded_int(data, "image", 1, vocab - 1),
        bounded_int(data, "newline", 1, vocab - 1),
        bounded_int(data, "answer", 1, vocab - 1),
        theta.get<float>(),
    };
}

Span<const ConfigField> fields() {
    static const ConfigField entries[]{
        {"max_new_tokens", ConfigKind::I64, int64_t{64},
         "Maximum new tokens for greedy generation"},
    };
    return {entries, 1};
}

struct Prompt {
    ImageView image;
    std::string_view text;
};

Prompt prompt_parts(const ImagesTextToTextRequest& request) {
    if (!request.tools.empty() || request.messages.size() != 1 ||
        request.messages[0].role != MessageRole::User)
        throw std::invalid_argument("Fuyu expects one user message without tools");
    Prompt prompt{};
    bool got_text = false, got_image = false;
    for (const auto& part : request.messages[0].parts) {
        if (const auto* text = std::get_if<TextPartView>(&part); text && !got_text) {
            prompt.text = text->text;
            got_text = true;
        } else if (const auto* image = std::get_if<ImageView>(&part); image && !got_image) {
            prompt.image = *image;
            got_image = true;
        } else {
            throw std::invalid_argument("Fuyu expects one image and one text part");
        }
    }
    if (!got_image || !got_text)
        throw std::invalid_argument("Fuyu expects one image and one text part");
    for (const std::string_view tag :
         {"<box>", "</box>", "<point>", "</point>", "<0x00>", "<0x01>", "<0x02>", "<0x03>"})
        if (prompt.text.find(tag) != std::string_view::npos)
            throw std::invalid_argument("Fuyu image-to-text does not accept grounding coordinates");
    return prompt;
}

class Pipeline final : public IModel, public IImagesTextToText {
  public:
    explicit Pipeline(const FamilyContext& context)
        : config_(parse_config(context.reader)),
          tokenizer_(read_text(context.reader, "tokenizer.json"), config_.vocab, config_.eos) {
        if (context.kv_cache_size_bytes != 0)
            throw std::invalid_argument("fuyu does not support --kv-cache-size");
        if (context.reader.info().task != IImagesTextToText::kTask)
            throw std::invalid_argument("Unsupported Fuyu task");
        const auto plan = context.reader.read_section("decoder.plan");
        engine_ = context.backend.create_module(plan.data(), plan.size(), {});
        if (!engine_ || !engine_->ok())
            throw std::runtime_error("Could not load the Fuyu TensorRT engine");
        engine_->set_timing_label("fuyu");
        validate_io();
        for (int layer = 0; layer < config_.layers; ++layer) {
            for (const std::string_view kind : {"k", "v"}) {
                const std::string suffix = std::string(kind) + "_" + std::to_string(layer);
                caches_.emplace_back(
                    Cache{"present_" + suffix,
                          DeviceTensor::zeros({config_.heads, config_.capacity, config_.head_dim},
                                              DType::kBFloat16, engine_->stream())});
                if (!caches_.back().storage.ok())
                    throw std::runtime_error("Could not allocate Fuyu KV cache");
                engine_->bind_external("cache_" + suffix, caches_.back().storage.data());
            }
        }
        for (int index = 0; index < config_.rotary / 2; ++index)
            frequencies_.push_back(1.0F /
                                   std::pow(config_.theta, float(2 * index) / config_.rotary));
    }

    const char* task() const noexcept override { return IImagesTextToText::kTask.data(); }
    std::vector<TaskInstance> task_bindings() override {
        return {bind<IImagesTextToText>(*this, fields())};
    }

    TextResult run(const ImagesTextToTextRequest& input, ConfigView given) override {
        validate_config(fields(), given);
        const auto requested = *config_get<int64_t>(given, fields(), "max_new_tokens");
        if (requested < 1 || requested > config_.capacity - 2)
            throw std::invalid_argument("Fuyu max_new_tokens exceeds the built sequence capacity");
        const auto setup = Clock::now();
        const auto prompt = prompt_parts(input);
        const auto patches =
            patchify(prompt.image, config_.height, config_.width, config_.patch_size);
        const auto ids = prompt_ids(tokenizer_, prompt.text, patches, config_.image,
                                    config_.newline, config_.bos, config_.answer,
                                    size_t(config_.capacity) - size_t(requested - 1));

        std::lock_guard guard(mutex_);
        for (auto& cache : caches_)
            check_cuda(cudaMemsetAsync(cache.storage.data(), 0, cache.storage.nbytes(),
                                       engine_->stream()));
        TextResult result;
        result.setup_ms = elapsed(setup);
        const auto prefill = Clock::now();
        std::vector<float> logits;
        for (size_t offset = 0; offset < ids.size();) {
            const auto count = std::min(size_t(config_.prefill_rows), ids.size() - offset);
            logits = step(ids.data() + offset, int(count), int(offset), &patches);
            offset += count;
        }
        result.prefill_ms = elapsed(prefill);
        const auto decode = Clock::now();
        for (int64_t i = 0; i < requested; ++i) {
            const auto token =
                int32_t(std::max_element(logits.begin(), logits.end()) - logits.begin());
            result.token_ids.push_back(token);
            if (token == config_.eos || i + 1 == requested)
                break;
            logits = step(&token, 1, int(ids.size()) + int(i), nullptr);
        }
        result.decode_ms = elapsed(decode);
        result.text = tokenizer_.decode(result.token_ids);
        return result;
    }

  private:
    struct Cache {
        std::string output;
        DeviceTensor storage;
    };

    RuntimeConfig config_;
    Tokenizer tokenizer_;
    std::vector<float> frequencies_;
    std::vector<Cache> caches_;
    // The engine holds bindings into the cache tensors.
    std::unique_ptr<ITrtModule> engine_;
    std::mutex mutex_;

    int patch_values() const { return config_.patch_size * config_.patch_size * 3; }

    void validate_io() const {
        using Shape = std::vector<int64_t>;
        const auto input = [&](const std::string& name, DType dtype, const Shape& shape) {
            if (!engine_->has_input(name) || engine_->tensor_dtype(name) != dtype ||
                engine_->tensor_shape(name) != shape)
                throw std::invalid_argument("Fuyu engine input mismatch: " + name);
        };
        const auto output = [&](const std::string& name, DType dtype, const Shape& shape) {
            if (!engine_->has_output(name) || engine_->tensor_dtype(name) != dtype ||
                engine_->tensor_shape(name) != shape)
                throw std::invalid_argument("Fuyu engine output mismatch: " + name);
        };
        const auto dynamic = [&](const std::string& name, DType dtype, const Shape& shape,
                                 const Shape& minimum, const Shape& maximum) {
            if (!engine_->has_input(name) || !engine_->input_is_dynamic(name) ||
                engine_->tensor_dtype(name) != dtype ||
                engine_->input_rank(name) != int(shape.size()))
                throw std::invalid_argument("Fuyu engine input rank or type mismatch: " + name);
            using Profile = ProfileShapeSelector;
            if (engine_->input_profile_shape(name, 0, Profile::kMin) != minimum ||
                engine_->input_profile_shape(name, 0, Profile::kMax) != maximum)
                throw std::invalid_argument("Fuyu engine profile mismatch: " + name);
        };
        const int max = config_.prefill_rows;
        const int keys = config_.capacity;
        const int rotary = config_.rotary;
        const int patch = patch_values();
        if (engine_->optimization_profile_count() != 1 ||
            engine_->input_info().size() != size_t(6 + 2 * config_.layers) ||
            engine_->output_info().size() != size_t(1 + 2 * config_.layers))
            throw std::invalid_argument("Unexpected Fuyu engine I/O count");
        dynamic("input_ids", DType::kInt32, {-1}, {1}, {max});
        dynamic("is_patch", DType::kInt32, {-1, 1}, {1, 1}, {max, 1});
        dynamic("patch_values", DType::kFloat32, {-1, patch}, {1, patch}, {max, patch});
        dynamic("rope_cos", DType::kFloat32, {-1, rotary}, {1, rotary}, {max, rotary});
        dynamic("rope_sin", DType::kFloat32, {-1, rotary}, {1, rotary}, {max, rotary});
        dynamic("causal_mask", DType::kInt32, {1, -1, -1}, {1, 1, keys + 1}, {1, max, keys + max});
        output("logits", DType::kFloat32, {1, config_.vocab});
        for (int layer = 0; layer < config_.layers; ++layer) {
            for (const std::string_view kind : {"k", "v"}) {
                const std::string suffix = std::string(kind) + "_" + std::to_string(layer);
                input("cache_" + suffix, DType::kBFloat16, {config_.heads, keys, config_.head_dim});
                output("present_" + suffix, DType::kBFloat16,
                       {config_.heads, max, config_.head_dim});
            }
        }
    }

    std::vector<float> step(const int32_t* ids, int count, int offset,
                            const ImagePatches* patches) {
        const int rotary = config_.rotary;
        const int total_keys = config_.capacity + count;
        const int patch_width = patch_values();
        std::vector<float> cosine(size_t(count) * rotary), sine(cosine.size());
        std::vector<float> pixels(size_t(count) * patch_width);
        std::vector<int32_t> is_patch(count), mask(size_t(count) * total_keys);
        for (int i = 0; i < count; ++i) {
            const int position = offset + i;
            for (int j = 0; j < rotary / 2; ++j) {
                const float phase = float(position) * frequencies_[j];
                const auto index = size_t(i) * rotary + j;
                cosine[index] = cosine[index + rotary / 2] = std::cos(phase);
                sine[index] = sine[index + rotary / 2] = std::sin(phase);
            }
            auto* row_mask = mask.data() + size_t(i) * total_keys;
            std::fill_n(row_mask, offset, 1);
            std::fill_n(row_mask + config_.capacity, i + 1, 1);
            if (patches != nullptr) {
                const int row = position / (patches->columns + 1);
                const int column = position % (patches->columns + 1);
                if (row < patches->rows && column < patches->columns) {
                    const size_t patch = size_t(row) * patches->columns + column;
                    std::copy_n(patches->values.data() + patch * patch_width, patch_width,
                                pixels.data() + size_t(i) * patch_width);
                    is_patch[i] = 1;
                }
            }
        }
        const TensorMap inputs{
            {"input_ids", {const_cast<int32_t*>(ids), {count}, DType::kInt32}},
            {"is_patch", {is_patch.data(), {count, 1}, DType::kInt32}},
            {"patch_values", {pixels.data(), {count, patch_width}, DType::kFloat32}},
            {"rope_cos", {cosine.data(), {count, rotary}, DType::kFloat32}},
            {"rope_sin", {sine.data(), {count, rotary}, DType::kFloat32}},
            {"causal_mask", {mask.data(), {1, count, total_keys}, DType::kInt32}},
        };
        std::vector<float> logits(size_t(config_.vocab));
        const auto stream = engine_->stream();
        try {
            engine_->forward_async(inputs);
            check_cuda(cudaMemcpyAsync(logits.data(), engine_->device_ptr("logits"),
                                       logits.size() * sizeof(float), cudaMemcpyDeviceToHost,
                                       stream));
            const size_t row = size_t(config_.head_dim) * dtype_size(DType::kBFloat16);
            for (auto& cache : caches_) {
                check_cuda(cudaMemcpy2DAsync(
                    static_cast<uint8_t*>(cache.storage.data()) + size_t(offset) * row,
                    size_t(config_.capacity) * row, engine_->device_ptr(cache.output),
                    size_t(count) * row, size_t(count) * row, size_t(config_.heads),
                    cudaMemcpyDeviceToDevice, stream));
            }
            engine_->sync();
        } catch (...) {
            // Keep all borrowed host buffers live until previously queued work finishes.
            cudaStreamSynchronize(stream);
            throw;
        }
        if (!std::all_of(logits.begin(), logits.end(),
                         [](float value) { return std::isfinite(value); }))
            throw std::runtime_error("Fuyu produced non-finite logits");
        return logits;
    }
};
} // namespace
} // namespace trtmc::fuyu

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    return new trtmc::fuyu::Pipeline(context);
}
