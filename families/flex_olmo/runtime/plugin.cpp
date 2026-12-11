/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/flex_olmo/runtime/tokenizer.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/text.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"
#include "trtmc/task.h"

#include <algorithm>
#include <cmath>
#include <mutex>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace trtmc::flex_olmo {
namespace {

using Json = nlohmann::json;

const internal::ConfigField kFields[] = {
    {"max_new_tokens", internal::ConfigKind::I64, std::int64_t{16}, "Maximum generated tokens"},
};

void cuda_check(cudaError_t result) {
    if (result != cudaSuccess)
        throw std::runtime_error(std::string("FlexOlmo CUDA: ") + cudaGetErrorString(result));
}

class Stream {
  public:
    Stream() { cuda_check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking)); }
    ~Stream() { (void)cudaStreamDestroy(stream_); }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
    cudaStream_t get() const { return stream_; }

  private:
    cudaStream_t stream_{};
};

std::size_t require_section_size(const BundleReader& reader, const std::string& name,
                                 std::size_t maximum) {
    const auto* section = reader.find_section(name);
    if (!section || section->length == 0 || section->length > maximum)
        throw std::invalid_argument("invalid FlexOlmo bundle section " + name);
    return static_cast<std::size_t>(section->length);
}

Json read_runtime(const BundleReader& reader) {
    require_section_size(reader, "runtime.json", 4096);
    const auto data = reader.read_section("runtime.json");
    if (std::find(data.begin(), data.end(), '\0') != data.end())
        throw std::invalid_argument("FlexOlmo runtime JSON contains NUL");
    return Json::parse(data);
}

int integer(const Json& json, const char* key, int low, int high) {
    const auto& field = json.at(key);
    if (!field.is_number_unsigned() || field.get<std::uint64_t>() < static_cast<unsigned>(low) ||
        field.get<std::uint64_t>() > static_cast<unsigned>(high))
        throw std::invalid_argument(std::string("invalid FlexOlmo runtime field ") + key);
    return field.get<int>();
}

struct Config {
    int width;
    int vocab;
    int layers;
    int capacity;
    int bos;
    int eos;
};

Config load_config(const BundleReader& reader) {
    const auto json = read_runtime(reader);
    integer(json, "schema_version", 1, 1);
    const auto vocab = integer(json, "vocab_size", 1, 100352);
    return {
        integer(json, "width", 1, 4096),
        vocab,
        integer(json, "num_layers", 1, 32),
        integer(json, "max_sequence_length", 2, 4096),
        integer(json, "bos_token_id", 0, vocab - 1),
        integer(json, "eos_token_id", 0, vocab - 1),
    };
}

std::unique_ptr<Tokenizer> load_tokenizer(const BundleReader& reader, const Config& config) {
    require_section_size(reader, "tokenizer.json", 16U << 20);
    const auto data = reader.read_section("tokenizer.json");
    auto tokenizer =
        std::make_unique<Tokenizer>(std::string_view(data.data(), data.size()), config.vocab);
    if (!tokenizer->contains(config.bos) || !tokenizer->contains(config.eos))
        throw std::invalid_argument("missing FlexOlmo BOS or EOS tokenizer token");
    return tokenizer;
}

std::vector<char> load_embeddings(const BundleReader& reader, const Config& config) {
    static_assert(sizeof(float) == 4, "FlexOlmo requires a four-byte float");
    const auto bytes = static_cast<std::size_t>(config.vocab) * config.width * sizeof(float);
    if (require_section_size(reader, "embeddings.f32", bytes) != bytes)
        throw std::invalid_argument("invalid FlexOlmo embedding table size");
    return reader.read_section("embeddings.f32");
}

void* require_tensor(ITrtModule& engine, const char* name, bool input, DType dtype,
                     const std::vector<std::int64_t>& shape) {
    const bool found = input ? engine.has_input(name) : engine.has_output(name);
    if (!found || engine.tensor_dtype(name) != dtype || engine.tensor_shape(name) != shape)
        throw std::invalid_argument(std::string("invalid FlexOlmo engine binding ") + name);
    auto* address = engine.device_ptr(name);
    if (!address)
        throw std::invalid_argument(std::string("missing FlexOlmo engine buffer ") + name);
    return address;
}

struct Block {
    std::unique_ptr<ITrtModule> engine;
    void* hidden{};
    void* output{};
    void* past_key{};
    void* past_value{};
    void* present_key{};
    void* present_value{};
};

class Pipeline final : public internal::IModel, public internal::ITextContinuation {
  public:
    explicit Pipeline(const FamilyContext& context)
        : config_(load_config(context.reader)), tokenizer_(load_tokenizer(context.reader, config_)),
          embeddings_(load_embeddings(context.reader, config_)) {
        ModuleCreateOptions options;
        options.stream = stream_.get();
        auto load = [&](const std::string& name) {
            require_section_size(context.reader, name, 8ULL << 30);
            const auto plan = context.reader.read_section(name);
            auto module = context.backend.create_module(plan.data(), plan.size(), options);
            if (!module || !module->ok() || module->stream() != stream_.get())
                throw std::invalid_argument("failed to load FlexOlmo engine " + name);
            return module;
        };

        const std::vector<std::int64_t> hidden_shape{1, config_.width};
        const std::vector<std::int64_t> cache_shape{config_.capacity, config_.width};
        for (int index = 0; index < config_.layers; ++index) {
            Block block;
            block.engine = load("block_" + std::to_string(index) + ".plan");
            auto& engine = *block.engine;
            if (engine.input_info().size() != 4 || engine.output_info().size() != 3)
                throw std::invalid_argument("invalid FlexOlmo block binding count");
            block.hidden = require_tensor(engine, "hidden", true, DType::kFloat32, hidden_shape);
            block.output =
                require_tensor(engine, "next_hidden", false, DType::kFloat32, hidden_shape);
            require_tensor(engine, "position", true, DType::kInt32, {1});
            block.past_key = require_tensor(engine, "past_key", true, DType::kFloat32, cache_shape);
            block.past_value =
                require_tensor(engine, "past_value", true, DType::kFloat32, cache_shape);
            block.present_key =
                require_tensor(engine, "present_key", false, DType::kFloat32, cache_shape);
            block.present_value =
                require_tensor(engine, "present_value", false, DType::kFloat32, cache_shape);
            blocks_.push_back(std::move(block));
        }
        head_ = load("head.plan");
        if (head_->input_info().size() != 1 || head_->output_info().size() != 1)
            throw std::invalid_argument("invalid FlexOlmo head binding count");
        head_input_ = require_tensor(*head_, "hidden", true, DType::kFloat32, hidden_shape);
        logits_ = require_tensor(*head_, "logits", false, DType::kFloat32, {1, config_.vocab});
    }

    const char* task() const noexcept override { return "text_continuation"; }

    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<internal::ITextContinuation>(*this, kFields)};
    }

    internal::TextResult run(const internal::TextContinuationRequest& request,
                             internal::ConfigView supplied) override {
        internal::validate_config(kFields, supplied);
        const auto limit = *internal::config_get<std::int64_t>(supplied, kFields, "max_new_tokens");
        if (limit <= 0 || limit > config_.capacity)
            throw internal::ConfigError(
                "FlexOlmo generation length is outside the bundle capacity");

        const auto prefix_limit = static_cast<std::size_t>(config_.capacity - limit + 1);
        std::vector<std::int32_t> ids;
        if (const auto* text = std::get_if<std::string_view>(&request.prefix)) {
            if (text->size() > 16384)
                throw std::invalid_argument("FlexOlmo prompt exceeds tokenizer byte budget");
            ids = tokenizer_->encode(std::string(*text));
        } else {
            const auto tokens = std::get<Span<const std::int32_t>>(request.prefix);
            if (tokens.size() > prefix_limit)
                throw std::invalid_argument("FlexOlmo token prefix exceeds the bundle capacity");
            if (!tokens.empty())
                ids.assign(tokens.begin(), tokens.end());
        }
        if (ids.empty())
            ids.push_back(config_.bos);
        if (ids.size() > prefix_limit)
            throw std::invalid_argument(
                "FlexOlmo prompt and generation exceed the bundle capacity");
        if (std::any_of(ids.begin(), ids.end(),
                        [this](auto id) { return id < 0 || id >= config_.vocab; }))
            throw std::invalid_argument("FlexOlmo input token ID is outside the model vocabulary");

        std::lock_guard lock(mutex_);
        std::vector<std::int32_t> generated;
        std::vector<float> scores(config_.vocab);
        std::int32_t position = 0;
        try {
            reset_cache();
            for (auto id : ids) {
                step(id, position, scores);
                ++position;
            }
            for (int index = 0; index < limit; ++index) {
                const auto next = static_cast<std::int32_t>(
                    std::max_element(scores.begin(), scores.end()) - scores.begin());
                generated.push_back(next);
                if (next == config_.eos || index + 1 == limit)
                    break;
                step(next, position, scores);
                ++position;
            }
        } catch (...) {
            // Queued copies may still reference host buffers owned by this request.
            (void)cudaStreamSynchronize(stream_.get());
            throw;
        }
        return internal::TextResult(tokenizer_->decode(generated), generated);
    }

  private:
    std::size_t row_bytes() const {
        return static_cast<std::size_t>(config_.width) * sizeof(float);
    }

    void reset_cache() {
        for (const auto& block : blocks_) {
            cuda_check(
                cudaMemsetAsync(block.past_key, 0, config_.capacity * row_bytes(), stream_.get()));
            cuda_check(cudaMemsetAsync(block.past_value, 0, config_.capacity * row_bytes(),
                                       stream_.get()));
        }
    }

    void step(int token, std::int32_t& position, std::vector<float>& scores) {
        const auto stream = stream_.get();
        const auto bytes = row_bytes();
        const auto* embedding = embeddings_.data() + static_cast<std::size_t>(token) * bytes;
        const void* hidden = embedding;
        auto transfer = cudaMemcpyHostToDevice;
        for (const auto& block : blocks_) {
            cuda_check(cudaMemcpyAsync(block.hidden, hidden, bytes, transfer, stream));
            block.engine->forward_async({{"position", Tensor{&position, {1}, DType::kInt32}}});
            const auto offset = static_cast<std::size_t>(position) * bytes;
            cuda_check(cudaMemcpyAsync(static_cast<char*>(block.past_key) + offset,
                                       static_cast<const char*>(block.present_key) + offset, bytes,
                                       cudaMemcpyDeviceToDevice, stream));
            cuda_check(cudaMemcpyAsync(static_cast<char*>(block.past_value) + offset,
                                       static_cast<const char*>(block.present_value) + offset,
                                       bytes, cudaMemcpyDeviceToDevice, stream));
            hidden = block.output;
            transfer = cudaMemcpyDeviceToDevice;
        }
        cuda_check(cudaMemcpyAsync(head_input_, hidden, bytes, cudaMemcpyDeviceToDevice, stream));
        head_->forward_async({});
        cuda_check(cudaMemcpyAsync(scores.data(), logits_, scores.size() * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream));
        cuda_check(cudaStreamSynchronize(stream));
        if (!std::all_of(scores.begin(), scores.end(),
                         [](float value) { return std::isfinite(value); }))
            throw std::runtime_error("nonfinite FlexOlmo logits");
    }

    Config config_;
    std::unique_ptr<Tokenizer> tokenizer_;
    std::vector<char> embeddings_;
    Stream stream_;
    std::vector<Block> blocks_;
    std::unique_ptr<ITrtModule> head_;
    void* head_input_{};
    void* logits_{};
    std::mutex mutex_;
};

} // namespace
} // namespace trtmc::flex_olmo

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("flex_olmo does not support --kv-cache-size");
    return new trtmc::flex_olmo::Pipeline(context);
}
