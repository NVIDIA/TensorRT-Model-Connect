/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/persimmon/runtime/tokenizer.h"
#include "trtmc/internal/language.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <mutex>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

namespace trtmc::persimmon {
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
        throw std::invalid_argument(std::string("Invalid Persimmon bundle field ") + field);
    return value.get<int>();
}

struct RuntimeConfig {
    int capacity, prefill_rows, heads, head_dim, layers, rotary, vocab, bos, eos;
    float theta;
};

RuntimeConfig parse_config(const BundleReader& reader) {
    const auto raw = read_text(reader, "runtime.json");
    if (raw.find('\0') != raw.npos)
        throw std::invalid_argument("Persimmon config contains a NUL byte");
    const auto data = Json::parse(raw);
    bounded_int(data, "format", 1, 1);
    const int capacity = bounded_int(data, "capacity", 4, 16384);
    const int heads = bounded_int(data, "heads", 1, 8192);
    const int head_dim = bounded_int(data, "head_dim", 2, 8192 / heads);
    const int rotary = bounded_int(data, "rotary", 2, head_dim);
    const int vocab = bounded_int(data, "vocab", 2, 262144);
    const auto& theta = data.at("theta");
    if (rotary % 2 || !theta.is_number() || theta < 1 || theta > 1e12)
        throw std::invalid_argument("Invalid Persimmon runtime topology");
    return {
        capacity,
        bounded_int(data, "prefill_rows", 1, std::min(capacity, 128)),
        heads,
        head_dim,
        bounded_int(data, "layers", 1, 64),
        rotary,
        vocab,
        bounded_int(data, "bos", 0, vocab - 1),
        bounded_int(data, "eos", 0, vocab - 1),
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

class Pipeline final : public IModel, public ITextContinuation {
  public:
    explicit Pipeline(const FamilyContext& context)
        : config_(parse_config(context.reader)),
          tokenizer_(read_text(context.reader, "tokenizer.model"), config_.vocab, config_.bos),
          reader_(context.reader) {
        if (context.kv_cache_size_bytes != 0)
            throw std::invalid_argument("persimmon does not support --kv-cache-size");
        if (context.reader.info().task != ITextContinuation::kTask)
            throw std::invalid_argument("Unsupported Persimmon task");
        const auto* weights = reader_.find_section("embeddings.bf16");
        if (weights == nullptr || weights->length != size_t(config_.vocab) * embedding_row_bytes())
            throw std::invalid_argument("Invalid Persimmon host embedding section");
        if (config_.bos != config_.eos)
            throw std::invalid_argument("Persimmon requires a common BOS and EOS token");
        std::vector<ModuleExternalBinding> bindings;
        for (int layer = 0; layer < config_.layers; ++layer) {
            for (const std::string_view kind : {"k", "v"}) {
                const std::string suffix = std::string(kind) + "_" + std::to_string(layer);
                DeviceTensor storage({config_.heads, config_.capacity, config_.head_dim},
                                     DType::kBFloat16, nullptr);
                if (!storage.ok())
                    throw std::runtime_error("Could not allocate Persimmon KV cache");
                bindings.push_back({"cache_" + suffix, storage.data(), storage.nbytes()});
                caches_.emplace_back(Cache{"present_" + suffix, std::move(storage)});
            }
        }
        const auto plan = context.reader.read_section("decoder.plan");
        engine_ = context.backend.create_module_prebound(plan.data(), plan.size(), {}, bindings);
        if (!engine_ || !engine_->ok())
            throw std::runtime_error("Could not load the Persimmon TensorRT engine");
        engine_->set_timing_label("persimmon");
        validate_io();
        for (int index = 0; index < config_.rotary / 2; ++index)
            frequencies_.push_back(1.0F /
                                   std::pow(config_.theta, float(2 * index) / config_.rotary));
    }

    const char* task() const noexcept override { return ITextContinuation::kTask.data(); }
    std::vector<TaskInstance> task_bindings() override {
        return {bind<ITextContinuation>(*this, fields())};
    }

    TextResult run(const TextContinuationRequest& input, ConfigView given) override {
        validate_config(fields(), given);
        const auto requested = *config_get<int64_t>(given, fields(), "max_new_tokens");
        if (requested < 1 || requested > config_.capacity)
            throw std::invalid_argument(
                "Persimmon max_new_tokens exceeds the built sequence capacity");
        const auto setup = Clock::now();
        const size_t budget = size_t(config_.capacity) - size_t(requested) + 1;
        std::vector<int32_t> ids;
        if (const auto* text = std::get_if<std::string_view>(&input.prefix)) {
            ids = tokenizer_.encode(*text, budget);
        } else {
            const auto tokens = std::get<Span<const int32_t>>(input.prefix);
            if (tokens.size() > budget)
                throw std::invalid_argument("Persimmon prefix exceeds the token budget");
            ids.assign(tokens.begin(), tokens.end());
        }
        if (ids.empty() || std::any_of(ids.begin(), ids.end(), [&](int32_t token) {
                return token < 0 || token >= config_.vocab;
            }))
            throw std::invalid_argument("Persimmon requires a nonempty in-range prefix");

        std::lock_guard guard(mutex_);
        try {
            for (auto& cache : caches_)
                check_cuda(cudaMemsetAsync(cache.storage.data(), 0, cache.storage.nbytes(),
                                           engine_->stream()));
            engine_->sync();
        } catch (...) {
            cudaStreamSynchronize(engine_->stream());
            throw;
        }
        TextResult result;
        result.setup_ms = elapsed(setup);
        const auto prefill = Clock::now();
        std::vector<float> logits;
        for (size_t offset = 0; offset < ids.size();) {
            const auto count = std::min(size_t(config_.prefill_rows), ids.size() - offset);
            logits = step(ids.data() + offset, int(count), int(offset));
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
            logits = step(&token, 1, int(ids.size()) + int(i));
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
    BundleReader reader_;
    std::vector<float> frequencies_;
    std::vector<Cache> caches_;
    // The engine holds bindings into the cache tensors.
    std::unique_ptr<ITrtModule> engine_;
    std::mutex mutex_;

    int width() const { return config_.heads * config_.head_dim; }
    size_t embedding_row_bytes() const { return size_t(width()) * dtype_size(DType::kBFloat16); }

    void validate_io() const {
        using Shape = std::vector<int64_t>;
        const auto input = [&](const std::string& name, DType dtype, const Shape& shape) {
            if (!engine_->has_input(name) || engine_->tensor_dtype(name) != dtype ||
                engine_->tensor_shape(name) != shape)
                throw std::invalid_argument("Persimmon engine input mismatch: " + name);
        };
        const auto output = [&](const std::string& name, DType dtype, const Shape& shape) {
            if (!engine_->has_output(name) || engine_->tensor_dtype(name) != dtype ||
                engine_->tensor_shape(name) != shape)
                throw std::invalid_argument("Persimmon engine output mismatch: " + name);
        };
        const auto dynamic = [&](const std::string& name, DType dtype, const Shape& shape,
                                 const Shape& minimum, const Shape& maximum) {
            if (!engine_->has_input(name) || !engine_->input_is_dynamic(name) ||
                engine_->tensor_dtype(name) != dtype ||
                engine_->input_rank(name) != int(shape.size()))
                throw std::invalid_argument("Persimmon engine input rank or type mismatch: " +
                                            name);
            using Profile = ProfileShapeSelector;
            if (engine_->input_profile_shape(name, 0, Profile::kMin) != minimum ||
                engine_->input_profile_shape(name, 0, Profile::kMax) != maximum)
                throw std::invalid_argument("Persimmon engine profile mismatch: " + name);
        };
        const int max = config_.prefill_rows;
        const int keys = config_.capacity;
        const int rotary = config_.rotary;
        if (engine_->optimization_profile_count() != 1 ||
            engine_->input_info().size() != size_t(4 + 2 * config_.layers) ||
            engine_->output_info().size() != size_t(1 + 2 * config_.layers))
            throw std::invalid_argument("Unexpected Persimmon engine I/O count");
        dynamic("embeddings", DType::kBFloat16, {-1, width()}, {1, width()}, {max, width()});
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

    std::vector<float> step(const int32_t* ids, int count, int offset) {
        const int rotary = config_.rotary;
        const int total_keys = config_.capacity + count;
        std::vector<float> cosine(size_t(count) * rotary), sine(cosine.size());
        const size_t row_bytes = embedding_row_bytes();
        std::vector<uint16_t> embeddings(size_t(count) * width());
        std::vector<int32_t> mask(size_t(count) * total_keys);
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
            const auto token = reader_.read_section_range("embeddings.bf16",
                                                          size_t(ids[i]) * row_bytes, row_bytes);
            std::memcpy(embeddings.data() + size_t(i) * width(), token.data(), row_bytes);
        }
        const TensorMap inputs{
            {"embeddings", {embeddings.data(), {count, width()}, DType::kBFloat16}},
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
            throw std::runtime_error("Persimmon produced non-finite logits");
        return logits;
    }
};
} // namespace
} // namespace trtmc::persimmon

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    return new trtmc::persimmon::Pipeline(context);
}
